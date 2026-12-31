"""Costs and cost bounds on finite abstractions (core change CR-5, requirement 4).

**Problem** (`reissig2019symbolic`, Def. III.3 and eqs. (6)-(9); Concepts page, notation
table). A system :math:`x^+ \\in F(x, u)` gets a *running cost* :math:`\\ell(x, x^+, u) \\ge 0`
and a *terminal cost* :math:`\\ell_f(x) \\ge 0`, both allowed to be :math:`+\\infty`. The
controller decides when to stop; a run stopped at step :math:`T` costs

.. math:: J = \\ell_f(x_T) + \\sum_{t < T} \\ell(x_t, x_{t+1}, u_t),

and a run that never stops costs :math:`+\\infty`. The value of a controller at :math:`x_0` is
the worst case of :math:`J` over its closed-loop runs (all disturbances; eq. (8)), and the value
function :math:`J^*` is the best such worst case over controllers (eq. (9)). A target
:math:`X_T` is :math:`\\ell_f = 0` on :math:`X_T` and :math:`+\\infty` elsewhere; an obstacle is
:math:`\\ell = +\\infty` on it; time to target is :math:`\\ell = \\tau` per step. (The source
writes :math:`g, G, V, L` for :math:`\\ell, \\ell_f, J^*` and a controller's value: ddma keeps
:math:`G` for transfer matrices and :math:`V` for simulation functions; notation table.)
These costs are worst case over the disturbance; for random systems see *Expected cost* below.

**Finite systems.** On a finite system (:class:`~ddma.core.FiniteTransitions`) the value
function is the maximal fixed point of the dynamic programming operator
:math:`P(W)(q) = \\min\\{\\ell_f(q),
\\min_p \\max_{q' \\in \\Delta(q, p)} [\\ell(q, p, q') + W(q')]\\}`
(`reissig2019symbolic`, eq. (11), Thm. IV.1), and the Dijkstra-like Algorithm 1 of the
source computes it together with an optimal controller: an input per state, or "stop" where
stopping is best (Thm. VII.3). :func:`optimal_stopping` implements Algorithm 1 in its
counter form (a pair is examined once, when its last successor is settled, which is the
moment the source's test :math:`F(p, u) \\subseteq E` first holds); :func:`value_iteration`
is the operator iterated from :math:`\\ell_f` (`reissig2019symbolic`, Cor. IV.2: the limit is
the value function), whose :math:`k`-th iterate is the best cost when the controller must stop
within :math:`k` steps [elementary], and a cross-check.

**Abstract costs** (:class:`FiniteCosts`): a terminal cost per abstract state and a running
cost per pair, or per transition :math:`(q, p, q')`. When they bound the concrete costs from
above on the cells (`reissig2019symbolic`, Prop. VI.2 (ii)-(iii)) and the cells form a
feedback refinement of the concrete system, the abstract value is an upper bound on the
cost of the refined closed loop (Def. V.3, Thm. V.6, Thm. VI.4; theory register R-0067).
ddma's abstract inputs are input *cells* and its controller may apply any point of an
allowed cell; the bound then needs the running cost bounded over the whole input cell as
well: R-0068 (new). Lower bounds (no controller does better than a number) need the
two-sided relations of Mazo and Tabuada (2011) and come later; the record keeps the side
(``"upper"``) so a lower bound is a sibling, not a change.

**Expected cost.** On a finite stochastic model
(:class:`~ddma.core.StochasticTransitions`: a set :math:`\\Gamma(q, p)` of distributions of the
next state per pair) the same :class:`FiniteCosts` can be averaged over the randomness instead
of taking the worst case: :func:`expected_cost` bounds the smallest expected *total* cost within
:math:`N` steps (not the long-run average per step) by the dynamic programming algorithm
(`bertsekas2017dynamic`, Prop. 1.3.1; worst case over :math:`\\Gamma`: `nilim2005robust`,
Thm. 1; stopping and infinite costs: R-0094). Its numbers are about the finite model; a bound for a
concrete random system also needs a relation between the two.

The record design is ddma's (no published source); the problem, the operator, the
algorithm and the bound are the cited ones.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

__all__ = [
    "CostProblem",
    "CostResult",
    "ExpectedCostResult",
    "FiniteCosts",
    "expected_cost",
    "optimal_stopping",
    "value_iteration",
]


def _rows2(x) -> np.ndarray:
    return np.atleast_2d(np.asarray(x, dtype=float))


def _inside(S, x) -> np.ndarray:
    """Per row of ``x``, whether it lies in the set ``S`` (any object with ``contains``, or
    a callable returning booleans)."""
    if hasattr(S, "contains"):
        return np.asarray(S.contains(x), bool).reshape(-1)
    return np.asarray(S(x), bool).reshape(-1)


@dataclass(frozen=True, eq=False)
class CostProblem:
    """A cost problem on a concrete system (`reissig2019symbolic`, Def. III.3): running
    cost :math:`\\ell(x, x^+, u) \\ge 0` and terminal cost :math:`\\ell_f(x) \\ge 0`, both may be
    ``inf``; the controller chooses when to stop (eq. (6)).

    ``terminal(x)``: rows of states (k, n) -> (k,) costs. ``running(x, x_next, u)``: rows
    (k, n), (k, n), (k, m) -> (k,) costs. ``name`` and ``description`` are free text; the
    guarantee of a controller names the problem by ``name``.
    """

    terminal: Callable[[np.ndarray], np.ndarray]
    running: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    name: str = "cost"
    description: str = ""

    @classmethod
    def reach_avoid(
        cls,
        target,
        avoid=None,
        running: Optional[Callable] = None,
        name: str = "reach_avoid_cost",
    ) -> CostProblem:
        """Reach ``target`` (terminal cost 0 there, ``inf`` elsewhere) without entering
        ``avoid`` (running cost ``inf`` from a state of ``avoid``), paying ``running``
        (default 0) on the way. Sets: anything with ``contains(x)`` or a callable on rows."""
        run = running if running is not None else (lambda x, y, u: np.zeros(len(_rows2(x))))

        def terminal(x):
            x = _rows2(x)
            ok = _inside(target, x)
            if avoid is not None:
                ok &= ~_inside(avoid, x)  # stopping in an obstacle is not reaching the target
            return np.where(ok, 0.0, np.inf)

        def g(x, y, u):
            x = _rows2(x)
            out = np.asarray(run(x, _rows2(y), _rows2(u)), float).reshape(-1)
            if avoid is not None:
                out = np.where(_inside(avoid, x), np.inf, out)
            return out

        return cls(terminal, g, name, "reach the target, avoid the obstacles, pay the running cost")

    @classmethod
    def minimum_time(cls, target, avoid=None, step: float = 1.0) -> CostProblem:
        """Time to target: running cost ``step`` per transition (the sampling period for
        time in seconds, 1 for a number of steps), terminal cost 0 on ``target``
        (`reissig2019symbolic`, Sec. VIII-A and VIII-C, minimum-time problems)."""
        step = float(step)
        if not step > 0:
            raise ValueError("step must be positive")
        p = cls.reach_avoid(
            target, avoid, lambda x, y, u: np.full(len(x), step), name="minimum_time"
        )
        object.__setattr__(p, "description", f"time to target, {step} per step")
        return p

    def run_cost(self, xs, us) -> float:
        """Cost of one run stopped at its last state: ``xs`` (T+1, n) states, ``us`` (T, m)
        inputs; :math:`\\ell_f(x_T) + \\sum_t \\ell(x_t, x_{t+1}, u_t)` (eq. (6a))."""
        xs = _rows2(xs)
        total = float(np.asarray(self.terminal(xs[-1:]), float).reshape(-1)[0])
        if len(xs) > 1:
            us = np.asarray(us, float).reshape(len(xs) - 1, -1)
            total += float(np.sum(np.asarray(self.running(xs[:-1], xs[1:], us), float)))
        return total


@dataclass(frozen=True, eq=False)
class FiniteCosts:
    """Costs on a finite system with :math:`|Q|` states and :math:`|P|` inputs.

    ``terminal`` (|Q|,): :math:`\\ell_f(q) \\in [0, \\infty]`. ``running``: either an (|Q|, |P|)
    array, the cost of every transition of the pair :math:`(q, p)` whatever the successor,
    or a callable ``running(q, p, successors) -> costs`` (one per successor) for costs that
    depend on the successor (`reissig2019symbolic`, :math:`g(p, q, u)`; ddma's
    :math:`\\ell(q, p, q')`). ``side``: which bound these costs are of the
    concrete ones on the cells, ``"upper"`` (the only side used so far).
    ``origin``: free text saying where the numbers come from (kept in the guarantee).
    ``checked``: True only when ddma built the numbers as bounds itself
    (:func:`ddma.cell_costs` without user arrays); hand-made costs leave it False, and a
    guarantee that rests on them is conditional. ``masks``: the terminal and obstacle costs
    come from target and avoid masks (:func:`ddma.cell_costs`), so the guarantee names them.
    """

    terminal: np.ndarray
    running: Any
    side: str = "upper"
    origin: str = ""
    checked: bool = False
    masks: bool = False

    def __post_init__(self):
        G = np.asarray(self.terminal, dtype=float).reshape(-1)
        if np.isnan(G).any() or (G < 0).any():
            raise ValueError("terminal costs must lie in [0, inf]")
        object.__setattr__(self, "terminal", G)
        r = self.running
        if not callable(r):
            r = np.asarray(r, dtype=float)
            if r.ndim != 2 or r.shape[0] != G.size:
                raise ValueError("running must be (n_states, n_inputs) or a callable")
            if np.isnan(r).any() or (r < 0).any():
                raise ValueError("running costs must lie in [0, inf]")
            object.__setattr__(self, "running", r)
        if self.side not in ("upper",):
            raise ValueError("side must be 'upper' (lower bounds are not implemented yet)")

    @property
    def n_states(self) -> int:
        """Number of states :math:`|Q|`."""
        return int(self.terminal.size)

    def step_costs(self, q: int, p: int, succ) -> np.ndarray:
        """Running costs of the transitions from ``(q, p)`` to each state of ``succ``."""
        succ = np.asarray(succ, np.int64)
        if callable(self.running):
            # a copy: the callable may reuse its array
            out = np.array(self.running(int(q), int(p), succ), float).reshape(-1)
            if out.size != succ.size or np.isnan(out).any() or (out < 0).any():
                raise ValueError("running(q, p, succ) must give one cost in [0, inf] per successor")
            return out
        return np.full(succ.size, self.running[q, p])


@dataclass(frozen=True, eq=False)
class CostResult:
    """Result of :func:`optimal_stopping`.

    ``value`` (|Q|,): the value function :math:`J^*` (``inf`` where the target cannot be reached at
    finite cost). ``policy`` (|Q|,): the input to use (-1: stop, or no finite value).
    ``stop`` (|Q|,): states with finite value where the controller stops. ``order``: the
    states in the order the algorithm settled them (successors of a chosen input are
    always settled earlier, so the closed loop stops within ``len(order)`` steps).
    """

    value: np.ndarray
    policy: np.ndarray
    stop: np.ndarray
    order: np.ndarray

    @property
    def finite(self) -> np.ndarray:
        """States with a finite value."""
        return np.isfinite(self.value)

    def allowed(self, n_inputs: int) -> np.ndarray:
        """(|Q|, |P|) bool: True at the chosen input of every state that does not stop."""
        out = np.zeros((self.value.size, int(n_inputs)), dtype=bool)
        go = np.flatnonzero(self.policy >= 0)
        out[go, self.policy[go]] = True
        return out


def _check(T, costs: FiniteCosts) -> None:
    if costs.n_states != T.n_states:
        raise ValueError("costs must have one terminal cost per state")
    if not callable(costs.running) and costs.running.shape != (T.n_states, T.n_inputs):
        raise ValueError("running costs must be (n_states, n_inputs)")


def optimal_stopping(T, costs: FiniteCosts) -> CostResult:
    """The value function and an optimal controller of the cost problem ``costs`` on the
    finite system ``T`` (:class:`~ddma.core.FiniteTransitions`), by the Dijkstra-like
    Algorithm 1 of `reissig2019symbolic` (Sec. VII; Thm. VII.3: the result is the value
    function, and the controller that applies the recorded input, or stops where none is
    recorded, attains it).

    Counter form: every enabled pair keeps the number of its successors not yet settled;
    when a state is settled (smallest tentative value first) the pairs listing it are
    counted down, and a pair whose count reaches 0 offers its state the value
    :math:`M = \\max_{q'} [\\ell(q, p, q') + W(q')]`, taken if it is smaller than the state's
    current value (the source's lines 10-15, where the test :math:`F(p, u) \\subseteq E`
    first holds when the last successor is settled). Ties keep the first input found.
    Runs on every form (it lists the transitions once).
    """
    _check(T, costs)
    n, n_p = T.n_states, T.n_inputs
    W = costs.terminal.copy()
    policy = np.full(n, -1, np.int64)
    ptr, succ = T._cached_rows()
    cptr, pair_of = T.reverse_rows()
    count = np.diff(ptr).astype(np.int64)
    settled = np.zeros(n, bool)
    heap = [(W[q], q) for q in np.flatnonzero(np.isfinite(W))]
    heapq.heapify(heap)
    order = []
    while heap:
        w, q = heapq.heappop(heap)
        if settled[q] or w > W[q]:
            continue
        settled[q] = True
        order.append(q)
        hit = pair_of[cptr[q] : cptr[q + 1]]
        if hit.size == 0:
            continue
        np.subtract.at(count, hit, 1)
        for pair in np.unique(hit[count[hit] == 0]):
            s, p = divmod(int(pair), n_p)
            if settled[s]:
                continue
            ys = succ[ptr[pair] : ptr[pair + 1]]
            M = float(np.max(costs.step_costs(s, p, ys) + W[ys]))
            if M < W[s]:
                W[s] = M
                policy[s] = p
                heapq.heappush(heap, (M, s))
    stop = np.isfinite(W) & (policy < 0)
    return CostResult(W, policy, stop, np.asarray(order, np.int64))


def value_iteration(T, costs: FiniteCosts, horizon: Optional[int] = None) -> np.ndarray:
    """:math:`P^k(\\ell_f)` for the operator of `reissig2019symbolic`, eq. (11): with
    ``horizon = k`` the best worst-case cost when the controller must stop within :math:`k`
    steps [elementary: induction on :math:`k`]; with ``horizon = None`` iterated until it no
    longer changes, which on a finite system is the value function (Cor. IV.2, whose
    assumption (A1) holds for finite sets with the discrete metric; it settles within
    :math:`|Q|` rounds because the controller of Algorithm 1 moves only to states settled
    earlier, so it stops within :math:`|Q|` steps [elementary]). A reference
    implementation: :func:`optimal_stopping` is faster."""
    _check(T, costs)
    ptr, succ = T._cached_rows()
    n, n_p = T.n_states, T.n_inputs
    W = costs.terminal.copy()
    en = np.asarray(T.enabled_mask, bool).ravel()
    pairs = np.flatnonzero(en & (np.diff(ptr) > 0))
    steps = [costs.step_costs(*divmod(int(k), n_p), succ[ptr[k] : ptr[k + 1]]) for k in pairs]
    if horizon is not None and (int(horizon) != horizon or horizon < 0):
        raise ValueError("horizon must be None or a non-negative integer")
    limit = n + 1 if horizon is None else int(horizon)
    for _ in range(limit):
        new = costs.terminal.copy()
        for k, g in zip(pairs, steps):
            s = int(k) // n_p
            M = float(np.max(g + W[succ[ptr[k] : ptr[k + 1]]]))
            if M < new[s]:
                new[s] = M
        if horizon is None and np.array_equal(new, W):
            break
        W = new
    return W


# ------------------------------------------------------------------ expected cost
#: a probability of an infinite cost at or below this counts as rounding, for ``lower`` only
_MASS_TOLERANCE = 1e-12


@dataclass(frozen=True, eq=False)
class ExpectedCostResult:
    """Bounds on the expected total cost within ``horizon`` steps, per initial state
    (:func:`expected_cost`). A smaller cost is better, so the guarantee is ``upper``.

    - ``upper`` (|Q|,): the controller ``policy`` has at most this expected cost, whatever
      distributions the adversary picks. When the solver chose the controller, no controller
      has a smaller guarantee.
    - ``lower`` (|Q|,): when the solver chose the controller, *no* controller has a smaller
      expected cost, even if the distributions are picked in its favour. When a policy was
      given, the same for this policy only.
    - ``policy`` (N, |Q|): the input to apply at step ``t`` in state ``q``; -1: stop and pay the
      terminal cost (or, when stopping was not allowed, no input is enabled).
    - ``horizon``: the number of steps :math:`N`, None without a time limit.
    - ``limit`` (|Q|,): for input vectors, no controller has a smaller *guarantee* than this;
      ``upper - limit`` is what the search for the best inputs may have missed. None when ``upper``
      is itself the smallest guarantee, or a policy was given.

    With input vectors (:class:`~ddma.core.InputCosts`) ``policy`` has the shape (N, |Q|, m), or
    (|Q|, m) without a time limit, and NaN where the run ends or stops.
    """

    lower: np.ndarray
    upper: np.ndarray
    policy: np.ndarray
    horizon: Optional[int]
    limit: Optional[np.ndarray] = None


def _mean_with_inf(model, W, highest: bool, pairs, charged, backend: str) -> np.ndarray:
    """``model.mean`` for values that may be ``inf`` (R-0094, item 3). ``charged``: per pair,
    whether some allowed distribution gives an infinite value a positive probability (used for
    the highest mean only)."""
    bad = np.isinf(W)
    if not bad.any():
        return model.mean(W, highest, pairs, backend)
    if highest:  # where no distribution reaches an infinite value, the filled one does not count
        out = model.mean(np.where(bad, 0.0, W), True, pairs, backend)
        out[charged] = np.inf
        return out
    # a value at least as large as all finite ones is avoided whenever it can be
    fill = float(np.max(W[~bad], initial=0.0))
    mass = model.mean(bad.astype(float), False, pairs, backend)
    out = model.mean(np.where(bad, fill, W), False, pairs, backend)
    left = mass > 0
    out[left] = np.maximum(out[left] - mass[left] * fill, 0.0)  # what rounding left on them
    out[mass > _MASS_TOLERANCE] = np.inf
    return out


def expected_cost(
    model, costs, horizon: Optional[int], policy=None, may_stop=True, backend: str = "auto"
) -> ExpectedCostResult:
    """Bounds on the smallest expected total cost of ``costs`` within :math:`N` = ``horizon``
    steps on the finite stochastic ``model`` (:class:`~ddma.core.StochasticTransitions`):

    .. math:: J_0 = \\ell_f, \\qquad J_k(q) = \\min\\Bigl\\{\\ell_f(q),\\;
       \\min_{p \\in \\operatorname{enab}(q)} \\max_{\\gamma \\in \\Gamma(q, p)}
       \\sum_{q'} \\gamma(q') [\\ell(q, p, q') + J_{k-1}(q')]\\Bigr\\}

    with ``upper`` :math:`= J_N`, and the same with :math:`\\min_\\gamma` for ``lower``
    (R-0094; one distribution per pair: `bertsekas2017dynamic`, Prop. 1.3.1; sets of
    distributions: `nilim2005robust`, Thm. 1).

    ``may_stop=True``: the controller may stop at any step and pay the terminal cost there, as in
    :func:`optimal_stopping`; the first term is this choice, and a tie stops. On a model
    without probabilities (``SetValuedTransitions.from_transitions(T)``) ``upper`` is then
    ``value_iteration(T, costs, horizon)``. ``may_stop=False``: exactly :math:`N` steps are
    taken and the terminal cost is paid after the last one (the first term is dropped); a state
    without an enabled input then costs ``inf`` when a step has to be taken from it.

    **Infinite costs.** An expected cost is infinite as soon as an infinite cost has a positive
    probability. With a terminal cost ``inf`` outside a target, ``upper`` is therefore finite
    only where the target is reached within :math:`N` steps for sure. Give missing the target a
    finite price instead where the noise makes it possible. In doubt about rounding ``upper``
    counts a probability as positive (:meth:`~ddma.core.StochasticTransitions.support`) and
    ``lower`` counts one of at most 1e-12 as 0, so with interval bounds whose sum misses 1 by
    rounding ``upper`` can be ``inf`` and ``lower`` finite.

    ``policy``: evaluate this controller instead of choosing one; ``(N, |Q|)`` inputs, or
    ``(|Q|,)`` for the same at every step, with -1 for stopping. ``backend``: as for ``mean``.
    A running cost given as an array per pair is much faster than a callable that depends on the
    successor, which asks the model one pair at a time. Double precision, not rounded outward.

    **Input vectors.** For a model whose inputs are vectors from a box
    (:func:`~ddma.core.vector_input_abstraction`) give the costs as
    :class:`~ddma.core.InputCosts`; ``horizon=None`` then means that the run goes on until it ends
    (:mod:`ddma.core.goal.input_costs`, R-0289). The numbers of this function are about the finite
    model; :func:`~ddma.core.expected_cost_bounds` gives them for the real system."""
    from .input_costs import InputCosts, solve_input_costs

    if isinstance(costs, InputCosts):
        return solve_input_costs(model, costs, horizon, policy, may_stop)
    if horizon is None:
        raise ValueError("without a time limit the costs must be InputCosts, for input vectors")
    if not hasattr(model, "mean"):
        if hasattr(model, "priced_input"):
            raise TypeError("the inputs of this model are vectors: give the costs as InputCosts")
        raise TypeError(
            "expected_cost needs a finite stochastic model; read a system without probabilities "
            "with SetValuedTransitions.from_transitions"
        )
    _check(model, costs)
    if horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    N, n, n_p = int(horizon), model.n_states, model.n_inputs
    enabled = np.asarray(model.enabled_mask, bool)
    if policy is not None:
        policy = _given_policy(policy, N, enabled, may_stop)
    pairs = np.flatnonzero(enabled)
    per_transition = callable(costs.running)
    support = []  # (ptr, succ) of the possible next states, listed when first needed

    def successors():
        if not support:
            support.extend(model.support()._cached_rows())
        return support

    if per_transition:
        ptr, succ = successors()
        rows = {int(k): succ[ptr[k] : ptr[k + 1]] for k in pairs}
        steps = {k: costs.step_costs(*divmod(k, n_p), ys) for k, ys in rows.items()}

    def totals(W, highest, ks):
        """Lowest or highest mean of running cost plus ``W``, per pair of ``ks``."""
        if not ks.size:
            return np.zeros(0)
        if not per_transition:
            bad, charged = np.isinf(W), None
            if highest and bad.any():
                ptr, succ = successors()
                count = np.concatenate([[0], np.cumsum(bad[succ])])
                charged = count[ptr[ks + 1]] > count[ptr[ks]]
            return costs.running.ravel()[ks] + _mean_with_inf(
                model, W, highest, ks, charged, backend
            )
        out = np.empty(ks.size)
        for i, k in enumerate(ks.tolist()):
            total = np.zeros(n)
            total[rows[k]] = steps[k] + W[rows[k]]
            charged = np.isinf(total).any()
            out[i] = _mean_with_inf(model, total, highest, ks[i : i + 1], charged, backend)[0]
        return out

    settled = costs.terminal if may_stop else np.full(n, np.inf)
    inputs = np.full((N, n), -1, np.int32) if policy is None else policy
    bounds = []
    for highest in (True, False):
        W = costs.terminal
        for t in range(N - 1, -1, -1):
            new = settled.copy()
            if policy is None:
                table = np.full(enabled.shape, np.inf)
                table.ravel()[pairs] = totals(W, highest, pairs)
                choice = table.argmin(axis=1)
                # where every total is inf, take an enabled input
                choice = np.where(np.isinf(table.min(axis=1)), enabled.argmax(axis=1), choice)
                best = table[np.arange(n), choice]
                go = (best < settled) if may_stop else enabled.any(axis=1)
                new[go] = best[go]
                if highest:
                    inputs[t, go] = choice[go]
            else:
                go = np.flatnonzero(inputs[t] >= 0)
                new[go] = totals(W, highest, go * n_p + inputs[t, go])
            W = new
        bounds.append(W.copy())
    return ExpectedCostResult(bounds[1], bounds[0], inputs, N)


def _given_policy(policy, N: int, enabled, may_stop: bool) -> np.ndarray:
    """``policy`` as (N, |Q|) inputs, checked: enabled inputs, or -1 where stopping is allowed or
    nothing is enabled."""
    n, n_p = enabled.shape
    policy = np.asarray(policy)
    if policy.shape == (n,):
        policy = np.broadcast_to(policy, (N, n))
    if policy.shape != (N, n) or not np.issubdtype(policy.dtype, np.integer):
        raise ValueError(f"policy must hold integers, shape ({N}, |Q|) or (|Q|,)")
    if policy.size and (policy.min() < -1 or policy.max() >= n_p):
        raise ValueError("policy must hold input numbers, or -1 to stop")
    t, q = np.nonzero(policy >= 0)
    if not enabled[q, policy[t, q]].all():
        raise ValueError("policy uses an input that is not enabled")
    if not may_stop and np.any((policy < 0) & enabled.any(axis=1)):
        raise ValueError("policy stops in a state where a step has to be taken")
    return policy.astype(np.int32)
