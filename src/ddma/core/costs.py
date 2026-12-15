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
The costs are worst case over the disturbance only; expected costs of stochastic systems are wave 6.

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
    "FiniteCosts",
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
            out = np.asarray(self.running(int(q), int(p), succ), float).reshape(-1)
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
