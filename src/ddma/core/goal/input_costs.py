"""Expected total cost when the input is any vector from a box (theory page ``R-0289``).

:func:`~ddma.core.expected_cost` fills a table over (state, input) pairs, which needs numbered
inputs. Here the input is a vector :math:`a` from a box, its running cost
:math:`\\ell(q, a) \\ge 0` depends on it, and the best input is searched by splitting the box: over
a piece of the box no input is better than the best mean of the piece minus its smallest cost.

- :class:`InputCosts`: running costs of input vectors, terminal costs, and the states in which a
  run ends; :meth:`InputCosts.quadratic` for quadratic and linear costs;
- :func:`solve_input_costs`, called by :func:`~ddma.core.expected_cost`: bounds for the finite
  model, within :math:`N` steps or until the run ends;
- :class:`QuadraticCost` and :func:`expected_cost_bounds`: the same for the real system behind a
  model of :func:`~ddma.core.vector_input_abstraction`.

**Without a time limit** a run that never ends costs :math:`+\\infty`, as in
`reissig2019symbolic`, eq. (6b). Three numbers per state (``R-0289``, items 3, 4):

- ``upper``: a number :math:`U \\ge 0` with :math:`\\ell + \\overline m(U) + \\eta \\le U` under the
  controller found, for some :math:`\\eta > 0`. The run then ends with probability 1, and costs at
  most :math:`U` on average;
- ``limit``, ``lower``: numbers :math:`L` with :math:`L \\le \\ell + m(L)` for *every* input. As a
  run that never ends costs :math:`+\\infty`, no controller costs less. The cost of the first
  :math:`k` steps alone is such a number for every :math:`k`, which gives a start.

Every number is checked by one search over all inputs, so a bad candidate makes a bound loose,
never wrong. Computed in double precision without outward rounding.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..capability import has
from ..finite_model.random_abstraction import (
    KIND,
    CellOrOutside,
    FiniteStochasticModel,
    RefinedPolicy,
    _ask_probability,
    _covers_inputs,
    _masks,
    _steps,
)
from ..guarantee.abstractions import Abstraction
from ..guarantee.guarantees import Citation, ExpectedCost, Guarantee
from ..relation.goals import Goal
from ..relation.relations import SameInput
from .costs import ExpectedCostResult
from .unlimited import _avoidable, _layers, _mean, _solve

__all__ = ["CostBounds", "InputCosts", "QuadraticCost", "expected_cost_bounds", "solve_input_costs"]

_RESULT = "R-0289"
#: most steps of value iteration from 0 before a candidate is tried, and the relative change that
#: ends it
SWEEPS, SMALL = 60, 1e-3
#: rounds of improving the controller, and of repairing a candidate for a lower bound
ROUNDS = 30
#: amounts per step, relative to the costs, by which ``upper`` must pass its check
MARGINS = (1e-10, 1e-8, 1e-6)
#: relative gain below which another input does not count as better
GAIN = 1e-8


# ------------------------------------------------------------------ the costs
@dataclass(frozen=True, eq=False)
class InputCosts:
    """Costs on a finite model whose inputs are vectors.

    - ``terminal`` (|Q|,): :math:`\\ell_f(q) \\ge 0`, finite; paid where the run ends or stops, or
      after the last step;
    - ``value(states, inputs)``: the running cost :math:`\\ell(q, a) \\ge 0` of each input, arrays
      (k,) and (k, m) -> (k,), finite;
    - ``lowest(states, lo, hi)``: a number that no input of the box ``[lo[i], hi[i]]`` costs less
      than in state ``states[i]``; the closer to the smallest cost, the better;
    - ``ends`` (|Q|,) bool: a run that comes to one of these states ends there (default: none);
    - ``cheapest(states, lo, hi)``: an input with the smallest cost in each box, or None when it is
      not known. A hint for the search, no claim depends on it."""

    terminal: np.ndarray
    value: Callable
    lowest: Callable
    ends: np.ndarray | None = None
    cheapest: Callable | None = None

    def __post_init__(self):
        T = np.array(self.terminal, float).reshape(-1)
        if not np.all(np.isfinite(T)) or np.any(T < 0):
            raise ValueError(
                "terminal costs must be finite and >= 0: give missing a target a finite price, or "
                "let the run go on until it ends (horizon=None, may_stop=False)"
            )
        ends = np.zeros(T.size, bool) if self.ends is None else np.asarray(self.ends)
        if ends.dtype != bool or ends.shape != T.shape:
            raise ValueError("ends must hold one boolean per state")
        object.__setattr__(self, "terminal", T)
        object.__setattr__(self, "ends", ends)

    @classmethod
    def quadratic(cls, terminal, base=0.0, weight=0.0, center=0.0, linear=0.0, ends=None):
        """:math:`\\ell(q, a) = b(q) + \\sum_j [r_j (a_j - c_j)^2 + l_j a_j]` with ``base``
        :math:`b` (one number or one per state), ``weight`` :math:`r \\ge 0`, ``center`` :math:`c`
        and ``linear`` :math:`l` (one number or one per input coordinate). Its smallest value over
        a box is exact."""
        terminal = np.asarray(terminal, float).reshape(-1)
        base = np.broadcast_to(np.asarray(base, float), terminal.shape)
        r, c, linear = (np.asarray(v, float) for v in (weight, center, linear))
        if not all(np.all(np.isfinite(v)) for v in (base, r, c, linear)) or np.any(r < 0):
            raise ValueError("the numbers of a quadratic cost must be finite, the weights >= 0")

        def value(states, inputs):
            return base[states] + np.sum(r * (inputs - c) ** 2 + linear * inputs, axis=1)

        def cheapest(states, lo, hi):
            curved = np.where(r > 0, r, 1.0)
            flat = np.where(linear > 0, lo, np.where(linear < 0, hi, np.clip(c, lo, hi)))
            return np.where(r > 0, np.clip(c - linear / (2 * curved), lo, hi), flat)

        def lowest(states, lo, hi):
            return value(states, cheapest(states, lo, hi))

        return cls(terminal, value, lowest, ends, cheapest)


# ------------------------------------------------------------------ the finite model
def _not_negative(cost, size: float = 1.0) -> None:
    """Refuses running costs that are negative by more than rounding, or not finite."""
    if not np.all(np.isfinite(cost)) or np.any(cost < -1e-12 * size):
        raise ValueError("running costs must be finite and >= 0 for every input of the box")


class _Problem:
    """A model with its costs: the states where an input is needed, and the two questions."""

    def __init__(self, model, costs: InputCosts, may_stop: bool):
        n = model.n_states
        if costs.terminal.size != n:
            raise ValueError("costs must have one terminal cost per state")
        self.model, self.costs, self.may_stop = model, costs, bool(may_stop)
        self.T = costs.terminal
        self.act = np.flatnonzero(~costs.ends)
        if not np.all(np.asarray(model.can_act, bool)[self.act]):
            raise ValueError("a state without an enabled input must be one where the run ends")
        box = model.input_set
        if self.act.size and hasattr(box, "lo"):
            ends = (np.tile(v, (self.act.size, 1)) for v in (box.lo, box.hi))
            ends = list(ends)
            least = np.asarray(costs.lowest(self.act, *ends), float)
            size = max(1.0, *(np.max(np.abs(costs.value(self.act, a))) for a in ends))
            _not_negative(least, size)

    def stopped(self, cost) -> np.ndarray:
        """The value per state when ``cost`` is that of going on in the states ``act``."""
        out = self.T.copy()
        out[self.act] = np.minimum(cost, self.T[self.act]) if self.may_stop else cost
        return out

    def best(self, J, near=None, helped: bool = False) -> tuple:
        """``(inputs, cost, bound)`` in the states ``act``, for the costs ``J`` from the next state
        on: the input found, its worst (``helped``: best) mean cost, and a number below which no
        input comes."""
        b = self.model.priced_input(-J, self.act, self.costs, near, helped)
        return b.inputs, np.maximum(-b.mean, 0.0), np.maximum(-np.maximum(b.limit, b.mean), 0.0)

    def given(self, J, states, inputs, helped: bool = False) -> np.ndarray:
        """The worst (``helped``: best) mean cost of the inputs ``inputs``."""
        price = self.costs.value(states, inputs)
        _not_negative(price, max(1.0, float(np.max(np.abs(price), initial=0.0))))
        return price + self.model.input_mean(J, states, inputs, highest=not helped)


def solve_input_costs(
    model, costs: InputCosts, horizon=None, policy=None, may_stop=True, *, sides="both"
) -> ExpectedCostResult:
    """:func:`~ddma.core.expected_cost` for input vectors. ``horizon=None``: until the run ends,
    or, with ``may_stop``, until the controller stops it. ``sides``: ``"upper"`` or ``"lower"``
    computes only that number (the other one is then trivial). ``policy``: evaluate this controller:
    input vectors, NaN for stopping, shape (N, |Q|, m) or (|Q|, m)."""
    if not hasattr(model.input_set, "dim"):
        raise TypeError("InputCosts are for input vectors: give numbered inputs FiniteCosts")
    problem = _Problem(model, costs, may_stop)
    if horizon is not None:
        horizon = _steps(horizon)
    if policy is not None:
        policy = _given(problem, policy, horizon)
    solve = _until_the_end if horizon is None else _within
    upper, limit, lower, found = solve(problem, horizon, policy, sides)
    lower = np.minimum(lower, upper)
    if limit is not None:
        # what no controller undercuts with helpful distributions, none guarantees either
        limit = np.clip(limit, lower, upper)
    return ExpectedCostResult(lower, upper, found, horizon, limit)


def _given(problem, policy, horizon) -> np.ndarray:
    n, m = problem.model.n_states, int(problem.model.input_set.dim)
    policy = np.asarray(policy, float)
    shape = (n, m) if horizon is None else (horizon, n, m)
    if policy.shape == (n, m):
        policy = np.broadcast_to(policy, shape)
    if policy.shape != shape:
        raise ValueError(f"policy must hold input vectors, shape {shape} or {(n, m)}")
    policy = np.array(policy)
    policy[..., problem.costs.ends, :] = np.nan
    stops = np.isnan(policy).any(axis=-1)
    if not problem.may_stop and np.any(stops[..., problem.act]):
        raise ValueError("policy has no input for a state where a step has to be taken")
    policy[stops] = np.nan
    if not np.all(problem.model.input_set.contains(policy[~stops].reshape(-1, m))):
        raise ValueError("policy uses an input outside the input set")
    return policy


def _within(problem, N: int, policy, sides) -> tuple:
    """The recursions of ``R-0289``, item 2."""
    T, act, model = problem.T, problem.act, problem.model
    found = np.full((N, model.n_states, int(model.input_set.dim)), np.nan)
    if policy is not None:
        found = policy

    def follow(J, t, helped):
        go = np.flatnonzero(np.isfinite(found[t]).all(axis=1))
        new = T.copy()
        new[go] = problem.given(J, go, found[t, go], helped)
        return new

    J, limit, L = T.copy(), T.copy(), T.copy()
    for t in range(N - 1, -1, -1) if sides != "lower" else ():
        if policy is not None:
            J = follow(J, t, False)
            continue
        if not act.size:
            break
        near = found[t + 1, act] if t + 1 < N else None
        inputs, cost, bound = problem.best(J, near)
        go = cost < T[act] if problem.may_stop else np.ones(act.size, bool)
        found[t, act[go]] = inputs[go]
        if not np.array_equal(limit, J):
            bound = problem.best(limit, inputs)[2]
        J = problem.stopped(cost)
        limit = np.minimum(problem.stopped(bound), J)
    for t in range(N - 1, -1, -1) if sides != "upper" else ():
        if policy is not None:
            L = follow(L, t, True)
        elif act.size:
            near = found[t, act] if sides == "both" else None
            L = problem.stopped(problem.best(L, near, True)[2])
    if sides == "lower":
        J, limit = np.full(T.size, np.inf), np.full(T.size, np.inf)
    if sides == "upper":
        L = np.zeros(T.size)
    return J, None if policy is not None else limit, L, found


# ------------------------------------------------------------------ without a time limit
def _chain(problem, inputs, stops, helped: bool, start, extra: float = 0.0) -> tuple:
    """``(cost, steps)``: the mean cost and number of steps until the end when the
    controller applies ``inputs`` (one per state of ``act``) or stops, and the distributions are
    picked against it (``helped``: for it), with ``extra`` added to the cost of every step.
    ``inf`` where the run may never end. Only candidates: what is claimed is checked afterwards."""
    model, act, T = problem.model, problem.act, problem.T
    n = model.n_states
    cost, steps = T.copy(), np.zeros(n)
    go = act[~stops]
    if not go.size:
        return cost, steps
    a = inputs[~stops]
    finite = model.numbered(go, a)
    pairs = go * finite.n_inputs
    done = np.ones(n, bool)
    done[go] = False
    if helped:
        lost = ~done & (_layers(finite, pairs, done) < 0)
    else:
        Z = _avoidable(finite, pairs, done)
        lost = Z | (_layers(finite, pairs, Z) >= 0) & ~done if Z.any() else Z
    cost[lost] = steps[lost] = np.inf
    keep = ~lost[go]
    go, pairs = go[keep], pairs[keep]
    price = problem.costs.value(go, a[keep]) + extra
    if not go.size:
        return cost, steps
    var = np.full(n, -1)
    var[go] = np.arange(go.size)
    known = np.where(done, T, 0.0)
    # where the helpful distributions avoid the states that are lost, they do so at any price
    top = float(np.max(np.concatenate([T, start, price])))
    x = np.where(lost, 10 * (1 + top), np.where(done, T, start))
    rows = finite.extreme(x, not helped, pairs)
    best = None
    for _ in range(ROUNDS):
        y = _solve(rows, var, go.size, np.where(lost, 0.0, known), 0.0, price)
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            break
        if best is not None and helped and np.sum(y) >= np.sum(best[0]):
            break
        best = y, rows
        x[go] = y
        new = finite.extreme(x, not helped, pairs)
        gain = _mean(new, x) - _mean(rows, x)
        if np.max(np.abs(gain)) <= 1e-12 * (1 + top):
            break
        rows = new
    if best is None:
        cost[go] = steps[go] = np.inf
        return cost, steps
    cost[go] = best[0]
    count = _solve(best[1], var, go.size, np.zeros(n), 0.0, np.ones(go.size))
    steps[go] = np.where(np.isfinite(count) & (count >= 0), count, np.inf)
    return cost, steps


def _search_lower(problem, ask, inputs, helped: bool, L, stops=None) -> np.ndarray:
    """A function that passes :math:`L \\le \\ell + m(L)` for every input that ``ask`` covers
    (``R-0289``, item 4), from the valid one ``L``. ``inputs``: where to start; ``stops``: where a
    given controller stops."""
    act, T = problem.act, problem.T
    for _ in range(SWEEPS):
        inputs, cost, bound = ask(L, inputs)
        new = np.maximum(L, problem.stopped(bound))
        change, L = np.max(new - L), new
        if change <= SMALL * np.max(L):
            break
    if stops is None:
        stops = T[act] <= cost if problem.may_stop else np.zeros(act.size, bool)
    drop = 0.0  # how much of the cost of every step is given away
    cost, steps = _chain(problem, inputs, stops, helped, L)
    for _ in range(ROUNDS):
        fits = np.isfinite(cost) & np.isfinite(steps)
        y = np.where(fits, cost - drop * np.where(fits, steps, 0.0), L)
        y = np.minimum(y, T) if problem.may_stop else y
        M = np.maximum(L, y)
        M[problem.costs.ends] = T[problem.costs.ends]
        if not np.any(M > L):
            return L
        new_inputs, own, bound = ask(M, inputs)
        going = problem.stopped(bound)[act]
        # where M is the old bound nothing has to be shown
        gap = np.where(M[act] > L[act], M[act] - going, 0.0)
        if np.max(gap) <= 0.0:
            return M
        better = own < M[act] - drop - GAIN * (1 + M[act])
        if better.any():
            tried = np.where(better[:, None], new_inputs, inputs)
            left = stops & ~better
            c, s = _chain(problem, tried, left, helped, M)
            at = np.isfinite(cost) & np.isfinite(c)
            if np.sum(c[at]) < np.sum(cost[at]) - GAIN * (1 + np.sum(cost[at])):
                inputs, stops, cost, steps = tried, left, c, s
                continue
        drop += 1.25 * float(np.max(gap))
    # each further step from a valid function is valid too
    return np.maximum(L, problem.stopped(ask(L, inputs)[2]))


def _proven(problem, inputs, stops, start) -> np.ndarray:
    """``R-0289``, item 3: numbers that the controller does not exceed, ``inf`` where that is not
    proven."""
    go, a = problem.act[~stops], inputs[~stops]
    out = problem.T.copy()
    if not go.size:
        return out
    out[go] = np.inf
    scale = max(np.max(problem.costs.value(go, a)), np.max(problem.T)) or 1.0
    for margin in MARGINS:
        U = _chain(problem, inputs, stops, False, start, margin * scale)[0]
        fits = np.isfinite(U[go])
        if not fits.any():
            break
        # a run never moves to a state whose cost is not finite, or the check fails
        huge = 1e6 * (1 + np.max(U[np.isfinite(U)]))
        U[go[~fits]] = huge
        ok = fits.copy()
        while ok.any():  # states that fail take those with them that lead to them
            U[go[~ok]] = huge
            total = problem.given(U, go[ok], a[ok])
            bad = ~(total <= U[go[ok]] - 0.5 * margin * scale)
            if not bad.any():
                # the mean of a state from which a lost one can be reached would show it, unless
                # its probability is of the size of rounding: ask for that as well
                lost = np.zeros(U.size)
                lost[go[~ok]] = 1.0
                bad = problem.model.input_mean(lost, go[ok], a[ok], highest=True) > 0
                if not bad.any():
                    break
            ok[np.flatnonzero(ok)[bad]] = False
        out[go[ok]] = np.minimum(out[go[ok]], U[go[ok]])
        if ok.sum() == fits.sum():
            break
    return out


def _improved(problem, inputs, stops, start) -> tuple:
    """``(inputs, stops)`` of a controller for a small worst-case cost, by policy
    iteration from ``inputs``."""
    act, T, model = problem.act, problem.T, problem.model
    cost = _chain(problem, inputs, stops, False, start)[0]
    if np.isinf(cost).any() and problem.costs.ends.any():
        # the controller that ends the run most surely, where the other one may never end it
        sure = model.reach_avoid_probability(problem.costs.ends, horizon=None, upper=False).policy
        lost = np.isinf(cost[act]) & np.isfinite(sure[act]).all(axis=1)
        tried = np.where(lost[:, None], sure[act], inputs)
        for a in (tried, np.where(np.isfinite(sure[act]), sure[act], inputs)):
            c = _chain(problem, a, stops, False, start)[0]
            if np.isinf(c).sum() < np.isinf(cost).sum():
                inputs, cost = a, c
    for _ in range(ROUNDS):
        fine = np.isfinite(cost)
        if not fine[act].any():
            break
        huge = 10 * (1 + np.max(cost[fine]))
        W = np.where(fine, cost, huge)
        new, own, _ = problem.best(W, inputs)
        better = own < W[act] - GAIN * (1 + W[act])
        stop = stops & ~better
        if problem.may_stop:
            quit_ = T[act] < np.minimum(own, W[act]) - GAIN * (1 + T[act])
            better, stop = better | quit_, stop | quit_
        if not better.any():
            break
        tried = np.where((better & ~stop)[:, None], new, inputs)
        c = _chain(problem, tried, stop, False, start)[0]
        if np.any(np.isinf(c) & fine) or np.sum(np.where(np.isfinite(c), c, huge)) >= np.sum(W):
            break
        inputs, stops, cost = tried, stop, c
    return inputs, stops


def _until_the_end(problem, _, policy, sides) -> tuple:
    model, act, T = problem.model, problem.act, problem.T
    n, m = model.n_states, int(model.input_set.dim)
    trivial = T.copy()  # nothing is known yet: a run costs at least 0, and may never end
    trivial[act] = 0.0
    upper, found = T.copy(), np.full((n, m), np.nan)
    if not problem.may_stop:
        upper[act] = np.inf
    if not act.size:
        return T.copy(), None if policy is not None else T.copy(), T.copy(), found
    if policy is not None:
        stops = ~np.isfinite(policy[act]).all(axis=1)
        inputs, go = policy[act], act[~stops]
        upper = _proven(problem, inputs, stops, trivial)

        def fixed(J, near):
            cost = T[act].copy()
            cost[~stops] = problem.given(J, go, inputs[~stops], True)
            return inputs, cost, cost

        # this controller stops where it is told to, not where it would be better
        told = _Problem(model, problem.costs, False)
        lower = _search_lower(told, fixed, inputs, True, trivial, stops)
        return upper, None, lower, policy
    limit = lower = trivial
    inputs = None
    if sides != "lower":
        limit = _search_lower(problem, problem.best, None, False, trivial)
        inputs, cost, _ = problem.best(limit)
        stops = T[act] <= cost if problem.may_stop else np.zeros(act.size, bool)
        inputs, stops = _improved(problem, inputs, stops, limit)
        upper = _proven(problem, inputs, stops, limit)
        if problem.may_stop:  # stopping at once needs no proof
            stops = stops | (T[act] <= upper[act])
            upper = _proven(problem, inputs, stops, limit)
        go = act[~stops]
        found[go] = inputs[~stops]
    if sides != "upper":

        def helped(J, near):
            return problem.best(J, near, True)

        lower = _search_lower(problem, helped, inputs, True, trivial)
    return upper, limit, lower, found


# ------------------------------------------------------------------ the real system
@dataclass(frozen=True, eq=False)
class QuadraticCost:
    """The cost of one step of a real system,

    .. math:: c(x, u) = c_0 + \\sum_i w_i (x_i - \\bar x_i)^2
       + \\sum_j [r_j (u_j - \\bar u_j)^2 + l_j u_j],

    with ``constant`` :math:`c_0`, ``state_weight`` :math:`w \\ge 0`, ``state_center``
    :math:`\\bar x`, ``input_weight`` :math:`r \\ge 0`, ``input_center`` :math:`\\bar u` and
    ``input_linear`` :math:`l`. Every entry is one number or one per coordinate."""

    constant: float = 0.0
    state_weight: Any = 0.0
    state_center: Any = 0.0
    input_weight: Any = 0.0
    input_center: Any = 0.0
    input_linear: Any = 0.0

    def __post_init__(self):
        if np.any(np.asarray(self.state_weight) < 0) or np.any(np.asarray(self.input_weight) < 0):
            raise ValueError("the weights of a quadratic cost must be >= 0")

    def __call__(self, x, u) -> np.ndarray:
        """The cost at rows of states and inputs."""
        x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
        out = self.constant + np.sum(self.state_weight * (x - self.state_center) ** 2, axis=1)
        curved = self.input_weight * (u - self.input_center) ** 2
        return out + np.sum(curved + np.asarray(self.input_linear) * u, axis=1)

    def state_range(self, lo, hi) -> tuple:
        """The smallest and the largest value of the part without the input over the boxes
        ``[lo[k], hi[k]]``."""
        c = np.asarray(self.state_center, float)
        near = np.clip(c, lo, hi) - c
        far = np.maximum(np.abs(lo - c), np.abs(hi - c))
        return tuple(self.constant + np.sum(self.state_weight * d**2, axis=1) for d in (near, far))


@dataclass(frozen=True, eq=False)
class CostBounds:
    """What :func:`expected_cost_bounds` returns, per cell; the last entry is the outside of the
    grid.

    - ``upper``: from every state of the cell a run with ``controller`` costs at most this on
      average, whatever the disturbance does (``inf``: nothing is guaranteed);
    - ``lower``: no controller costs less on average, for any disturbance; for which controllers
      this holds is in ``guarantee.claim.conditions``;
    - ``limit``: no controller of the finite model *guarantees* less. ``upper - limit`` is what the
      search for the best inputs may have missed; it says nothing about the system;
    - ``horizon``: the number of steps, or None: until the run ends."""

    lower: np.ndarray
    upper: np.ndarray
    controller: RefinedPolicy
    guarantee: Guarantee
    horizon: int | None
    limit: np.ndarray

    def at(self, x) -> tuple:
        """``(lower, upper)`` at the state ``x`` (or at each row of ``x``)."""
        q = np.asarray(self.controller.model_state(x))
        return self.lower[q][()], self.upper[q][()]


def expected_cost_bounds(
    abstraction: Abstraction, horizon: int | None, cost: QuadraticCost, *, outside: float,
    target=None, final=0.0, name: str = "expected cost",
) -> CostBounds:  # fmt: skip
    """Bounds on the smallest expected total cost of a run of a random system, and a controller for
    the upper one, from a model of :func:`~ddma.core.vector_input_abstraction` (``R-0289``,
    item 5).

    A run pays ``cost`` at every step. It ends

    - in the ``target`` (a set of states, or a mask over the cells), without a further payment;
    - outside the grid, where it pays ``outside`` once, except in the target. For a target that
      reaches beyond the grid ``upper`` counts this price and ``lower`` does not;
    - after ``horizon`` steps, where it pays ``final``: a number, or a :class:`QuadraticCost` of
      the state. With ``horizon=None`` the run goes on until it ends in one of the other two ways,
      and a run that never ends costs :math:`+\\infty`.

    A cell that only partly lies in the target counts as outside it for ``upper`` and as inside for
    ``lower``; a cell that touches it with a side does too, so a target whose sides lie on grid
    lines is better given as a mask. The state part of a cost enters with its largest and smallest
    value over the cell. ``outside`` is also the price for doing without a grid that covers
    everything: with a large one the controller avoids leaving."""
    r = abstraction.relation
    if r is None or r.kind != KIND or not isinstance(r.witness, CellOrOutside):
        raise TypeError("expected_cost_bounds needs a model of vector_input_abstraction")
    model = abstraction.abstract.stochastic_model() if has(
        abstraction.abstract, FiniteStochasticModel
    ) else None  # fmt: skip
    if not isinstance(r.interface, SameInput) or not hasattr(model, "priced_input"):
        raise TypeError("expected_cost_bounds needs a model of vector_input_abstraction")
    if not isinstance(cost, QuadraticCost):
        raise TypeError("cost must be a QuadraticCost")
    # the cost of a run is paid until it ends, so the question is the one of reaching a set
    _ask_probability(Goal("reach_avoid", horizon=horizon), abstraction)
    if not np.isfinite(outside) or outside < 0:
        raise ValueError("outside must be a finite price >= 0")
    X = r.witness.partition
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    none = np.zeros(X.n_cells + 1, bool)
    inside, meeting = (none, none) if target is None else _masks(abstraction, target)
    last = np.zeros((2, X.n_cells))
    if isinstance(final, QuadraticCost):
        if np.any(final.input_weight) or np.any(final.input_linear):
            raise ValueError("final is paid without an input: leave out its input terms")
        last[:] = final.state_range(lo, hi)
    else:
        last[:] = float(final)

    def finite(side: int, reached) -> InputCosts:
        ends = reached.copy()
        ends[-1] = True
        terminal = np.where(reached, 0.0, np.append(last[side], outside))
        base = np.append(cost.state_range(lo, hi)[side], 0.0)
        return InputCosts.quadratic(
            terminal, base, cost.input_weight, cost.input_center, cost.input_linear, ends
        )

    high = solve_input_costs(model, finite(1, inside), horizon, None, False, sides="upper")
    low = solve_input_costs(model, finite(0, meeting), horizon, None, False, sides="lower")
    conditions = (
        "a run ends in the target"
        + (", outside the grid" if horizon is None else ", outside the grid or at the horizon")
        + "; lower bound: for "
        + (
            "every controller"
            if _covers_inputs(abstraction)
            else "controllers with inputs in the box of the model"
        )
    )
    guarantee = Guarantee(
        ExpectedCost(name, high.horizon, conditions),
        sources=(Citation("nilim2005robust", "Thms. 1, 2 (finitely many inputs, N steps)"),),
        depends_on=abstraction.guarantees,
        results=(_RESULT, "R-0269"),
        note="the controller sees the exact state; noise independent over time; not rounded "
        "outward",
    )
    # the problem of the lower side costs less on every run
    lower = np.minimum(low.lower, high.upper)
    limit = np.maximum(high.limit, lower)
    controller = RefinedPolicy(high.policy, abstraction, guarantee)
    return CostBounds(lower, high.upper, controller, guarantee, high.horizon, limit)
