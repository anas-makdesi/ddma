"""Finite stochastic models: a set of probability distributions per state and input.

A finite stochastic model has numbered states :math:`Q = \\{0, \\dots, |Q| - 1\\}` and inputs
:math:`P = \\{0, \\dots, |P| - 1\\}`, and for every enabled pair :math:`(q, p)` a non-empty set
:math:`\\Gamma(q, p)` of probability distributions on :math:`Q`. In each step the controller
picks an enabled input, an adversary picks a distribution of :math:`\\Gamma(q, p)`, and the
next state is drawn from it (an uncertain Markov decision process: `gracia2025beyond`, Def. 2
and Sec. 3; `nilim2005robust`, Sec. 2). It is the sibling of
:class:`~ddma.core.FiniteTransitions`, whose successor set :math:`\\Delta(q, p)` says only
where the system can go; :meth:`StochasticTransitions.support` returns those successors.

**One question per form.** All solvers ask a model only for
:meth:`StochasticTransitions.mean`: given a value :math:`V(q')` for each next state, the
lowest or the highest mean

.. math:: \\min_{\\gamma \\in \\Gamma(q, p)} \\sum_{q'} \\gamma(q') V(q'), \\qquad
          \\max_{\\gamma \\in \\Gamma(q, p)} \\sum_{q'} \\gamma(q') V(q').

(infimum and supremum where a set does not contain its limits). A new form of
:math:`\\Gamma` (for example all distributions near a nominal one) is a subclass
that answers it; the solvers then work unchanged. The forms so far:

- :class:`MarkovTransitions`: one distribution per pair (a Markov decision process; with one
  input, a Markov chain);
- :class:`IntervalTransitions`: a lower and an upper bound on the probability of each next
  state (interval or bounded-parameter MDP, `givan2000bounded`);
- :class:`~ddma.core.FactoredTransitions`: one distribution per pair, kept as a product of small
  tables, one per part of a network (:mod:`ddma.core.finite_model.factored`);
- :class:`SetValuedTransitions`: a fixed probability per cluster of states, and any landing
  inside the cluster (MDP with set-valued transition probabilities, `gracia2025beyond`,
  Def. 6). For an abstraction, a cluster holds the cells that one piece of the noise can
  reach. :meth:`SetValuedTransitions.from_transitions` reads a model without probabilities
  this way: one cluster of probability 1, so :math:`\\Gamma(q, p)` is the set of *all*
  distributions on :math:`\\Delta(q, p)`.

**The sets are independent.** :math:`\\Gamma(q, p)` of different pairs, and at different steps,
are chosen independently of each other ("rectangular" uncertainty, `nilim2005robust`,
Sec. 2.2). Constraints that link states, such as one unknown mass that acts everywhere, are
not expressible: leaving them out enlarges the choice of the adversary, so lower bounds stay
valid and upper bounds too, but both may be pessimistic [elementary].

**Solvers**: :meth:`StochasticTransitions.safety_probability` and
:meth:`StochasticTransitions.reach_avoid_probability`, by robust dynamic programming
(R-0089; for the lower values `nilim2005robust`, Thm. 1). Without a time limit
(``horizon=None``) they return bounds that are proven after the computation
(:mod:`ddma.core.goal.unlimited`, R-0095), because stopping such an iteration early can claim too
much: a state that stays safe with probability 0.999 per step is safe for 100 steps with
probability 0.905, for ever with probability 0. A new form needs
:meth:`StochasticTransitions.extreme` and :meth:`StochasticTransitions.confined` for that.

**Inputs that are not numbered.** The N-step solvers do not ask for a mean per input number but
what the best input of a state is (:meth:`StochasticModel.best_input`).
:class:`StochasticTransitions` (numbered inputs) answers from the table of its means. A model whose
input is a vector from a continuous set answers by an optimisation, which may miss a little: it
also says how much no input exceeds, and the solvers carry that through all steps (R-0137).
:class:`StochasticModel` holds this contract and the N-step solvers. The first model with input
vectors is :class:`ddma.methods.continuous_inputs.ContinuousInputTransitions`. Without a
time limit it also says what it is with a few numbered inputs (:meth:`StochasticModel.numbered`;
:mod:`ddma.core.goal.unlimited_inputs`, R-0142). A finite model of a real system
with input vectors is :class:`~ddma.core.VectorInputTransitions` (R-0269). For goals of temporal
logic a model says what a piece of its input set can reach (:meth:`StochasticModel.input_pieces`,
R-0288), for costs :meth:`~StochasticModel.priced_input` (R-0289).

**What the numbers are about.** They are probabilities of the finite model. That they bound
those of a concrete system is the claim of a relation between the two, which this module does
not make. They are computed in double precision without outward rounding.

The class structure is a software design (new; no published source).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

import numpy as np

from ..geometry.sets import IndexSet
from ..goal.unlimited import centred_excess, solve_unlimited
from ..goal.unlimited_inputs import solve_unlimited_inputs
from .finite import ExplicitTransitions, FiniteTransitions, _gather_csr, _mask, _use_cpp

try:  # optional compiled kernel
    from ... import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "BestInput",
    "IntervalTransitions",
    "MarkovTransitions",
    "ProbabilityResult",
    "SetValuedTransitions",
    "StochasticModel",
    "StochasticTransitions",
]

#: how far the probabilities of a pair may miss the sum 1 and still count as rounding
SUM_TOLERANCE = 1e-9
#: mass that the lower bounds of an interval pair leave free, below which it counts as rounding
#: (0.1 added ten times misses 1 by 1e-16); used only without a time limit
FREE_MASS_TOLERANCE = 2e-15


def largest_flow(supply, demand, allowed) -> float:
    """The largest mass that can be moved from sources with ``supply`` (m,) to sinks with
    ``demand`` (n,) along the pairs marked in ``allowed`` (m, n): augmenting paths in the
    bipartite graph, each the shortest one. Used for the membership test of clusters and for
    the largest coupling of two distributions (:mod:`ddma.core.relation.probability_errors`)."""
    left, need = np.array(supply, float), np.array(demand, float)
    allowed = np.asarray(allowed, bool)
    moved = np.zeros(allowed.shape)
    # first the direct moves, which settle most of the mass
    for i, j in zip(*np.nonzero(allowed)):
        step = min(left[i], need[j])
        moved[i, j] = step
        left[i] -= step
        need[j] -= step
    while True:
        # breadth-first search: sources with mass left, through moves that can be undone
        came_from = np.full(allowed.shape[1], -1)
        parent = np.where(left > _FLOW_EPS, -2, -1)  # -2: a start, -1: not seen
        queue, end = list(np.flatnonzero(parent == -2)), -1
        while queue and end < 0:
            i = queue.pop(0)
            for j in np.flatnonzero(allowed[i] & (came_from < 0)):
                came_from[j] = i
                if need[j] > _FLOW_EPS:
                    end = j
                    break
                for k in np.flatnonzero((moved[:, j] > _FLOW_EPS) & (parent == -1)):
                    parent[k] = j
                    queue.append(k)
        if end < 0:
            return float(moved.sum())
        path, j = [], end
        while True:
            i = came_from[j]
            path.append((i, j))
            if parent[i] == -2:
                break
            j = parent[i]
        step = min(left[path[-1][0]], need[end])
        for (i, _), (_, j) in zip(path, path[1:]):
            step = min(step, moved[i, j])
        for i, j in path:
            moved[i, j] += step
        for (i, _), (_, j) in zip(path, path[1:]):
            moved[i, j] -= step
        left[path[-1][0]] -= step
        need[end] -= step


#: mass below this is rounding for :func:`largest_flow`
_FLOW_EPS = 1e-15


@dataclass(frozen=True)
class ProbabilityResult:
    """Bounds on the probability of a goal, per initial state.

    - ``lower`` (|Q|,): the controller ``policy`` succeeds with at least this probability,
      whatever distributions the adversary picks. When the solver chose the controller, there
      is a time limit and ``limit`` is None, no controller has a larger guarantee.
    - ``upper`` (|Q|,): when the solver chose the controller, *no* controller succeeds with a
      larger probability, even if the distributions are picked in its favour. When a policy
      was given, the same for this policy only. None if it was not asked for.
    - ``policy`` (N, |Q|): the input to apply at step ``t`` in state ``q``; -1 where none is
      needed (the goal is already decided) or none is enabled. For a model whose inputs are
      vectors (N, |Q|, m), with NaN there.
    - ``horizon``: the number of steps :math:`N`, or None without a time limit. Then ``policy``
      has the shape (|Q|,), or (|Q|, m) for vectors: the same input at every step.
    - ``limit`` (|Q|,): no controller (with a given policy: not this policy) guarantees more than
      this, so ``limit - lower`` is how much the solver may have missed. It is there without a
      time limit, and with one when the best inputs are found by a search that may miss a little
      (:class:`StochasticModel`). None: ``lower`` is itself the largest guarantee; with a given
      policy only that no other number was computed.
    """

    lower: np.ndarray
    upper: np.ndarray | None
    policy: np.ndarray
    horizon: int | None
    limit: np.ndarray | None = None


@dataclass(frozen=True)
class BestInput:
    """Answer to "what is the best input in these states?" (:meth:`StochasticModel.best_input`),
    one entry per state asked.

    - ``inputs``: input numbers (k,), or input vectors (k, m);
    - ``mean`` (k,): the lowest mean that these inputs guarantee;
    - ``limit`` (k,): no input guarantees a larger one. Equal to ``mean`` when the inputs are
      exactly the best."""

    inputs: np.ndarray
    mean: np.ndarray
    limit: np.ndarray


# ------------------------------------------------------------------ checks and helpers
def _pointer(ptr, name: str) -> np.ndarray:
    ptr = np.asarray(ptr)
    if ptr.ndim != 1 or ptr.size < 1 or not np.issubdtype(ptr.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    ptr = ptr.astype(np.int64)
    if ptr[0] != 0 or np.any(np.diff(ptr) < 0):
        raise ValueError(f"{name} must start at 0 and not decrease")
    return ptr


def _pair_pointer(ptr, n_inputs):
    """``(ptr, n_inputs, n_states)`` for row pointers over the pairs ``q * n_inputs + p``."""
    ptr, n_inputs = _pointer(ptr, "ptr"), int(n_inputs)
    if n_inputs < 1 or ptr.size < 2 or (ptr.size - 1) % n_inputs:
        raise ValueError("ptr must have n_states * n_inputs + 1 entries")
    return ptr, n_inputs, (ptr.size - 1) // n_inputs


def _successors(idx, ptr, n_states: int, name: str) -> np.ndarray:
    idx = np.asarray(idx)
    if idx.ndim != 1 or idx.size != ptr[-1]:
        raise ValueError(f"{name} must have {ptr[-1]} entries")
    if idx.size and not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"{name} must hold integers")
    idx = idx.astype(np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= n_states):
        raise ValueError(f"{name} must hold state numbers in 0..{n_states - 1}")
    inside = np.ones(idx.size, bool)
    inside[ptr[:-1][np.diff(ptr) > 0]] = False  # the first entry of a row has none before it
    if np.any(np.diff(idx, prepend=-1)[inside] <= 0):
        raise ValueError(f"{name} must be increasing within a row, without repeats")
    return idx


def _numbers(a, size: int, name: str) -> np.ndarray:
    a = np.array(a, dtype=float)
    if a.shape != (size,):
        raise ValueError(f"{name} must have {size} entries")
    if not np.all((a >= 0) & (a <= 1)):  # written so that a NaN fails
        raise ValueError(f"{name} must lie between 0 and 1")
    return a


def _rows_of(ptr) -> np.ndarray:
    """The row of each entry."""
    return np.repeat(np.arange(ptr.size - 1), np.diff(ptr))


def _sums(ptr, a) -> np.ndarray:
    """Sum of each row, added in stored order (as the compiled kernel adds)."""
    return np.bincount(_rows_of(ptr), weights=a, minlength=ptr.size - 1)


def _normalized(ptr, prob, n_inputs: int) -> np.ndarray:
    """``prob`` with every non-empty row divided by its sum, which may miss 1 by rounding."""
    s = _sums(ptr, prob)
    bad = (np.diff(ptr) > 0) & (np.abs(s - 1) > SUM_TOLERANCE)
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"the probabilities of state {k // n_inputs}, input {k % n_inputs} sum to "
            f"{s[k]:.12g}, not 1"
        )
    return prob / s[_rows_of(ptr)]


def _two_sum(a, b):
    """``(s, e)`` with ``s`` the rounded sum and ``s + e = a + b`` exactly (TwoSum)."""
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def _take(ptr, pairs):
    """``(row pointers, entry numbers)`` of the chosen rows, one after the other."""
    size = np.diff(ptr)[pairs]
    return np.concatenate([[0], np.cumsum(size)]), _gather_csr(ptr, np.arange(ptr[-1]), pairs)


def _dense(a, name: str) -> np.ndarray:
    a = np.asarray(a, float)
    if a.ndim != 3 or a.shape[0] != a.shape[2]:
        raise ValueError(f"{name} must have shape (states, inputs, states)")
    return a


# ------------------------------------------------------------------ the contract
class StochasticModel:
    """A finite set of states and, for each state :math:`q` and each input :math:`a` that is
    enabled in it, a non-empty set :math:`\\Gamma(q, a)` of distributions of the next state. The
    inputs can be of any kind; :class:`StochasticTransitions` is the case of numbered ones.

    A subclass implements :attr:`n_states`, :attr:`input_set`, :attr:`can_act` and the three
    questions of the N-step solvers: :meth:`best_input`, :meth:`highest_mean` and
    :meth:`input_mean`. What the solvers claim rests on these answers and on R-0137. An answer
    need not be exact, but it must be on the safe side: ``mean`` holds for the inputs that are
    returned, no input exceeds ``limit`` or :meth:`highest_mean`, and :meth:`input_mean` may be
    too small for the lowest and too large for the highest mean, never the other way round."""

    @property
    def n_states(self) -> int:  # pragma: no cover - abstract
        """:math:`|Q|`."""
        raise NotImplementedError

    @property
    def input_set(self):  # pragma: no cover - abstract
        """The set of all inputs: with ``dim`` and ``contains`` for input vectors, an
        :class:`~ddma.core.IndexSet` for numbered inputs."""
        raise NotImplementedError

    @property
    def can_act(self) -> np.ndarray:
        """(|Q|,) bool: the states with an enabled input (default: all)."""
        return np.ones(self.n_states, bool)

    def inputs_at(self, q: int):
        """The inputs that are enabled in the state ``q``, which can act (default: all)."""
        return self.input_set

    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """For each state :math:`q` in ``states`` (increasing, each with an enabled input), an
        input :math:`a` with a large lowest mean :math:`\\min_{\\gamma \\in \\Gamma(q, a)}
        \\sum_{q'} \\gamma(q') V(q')`, that mean, and a bound that no input exceeds. ``near``: one
        input per state where a search may start (it must not change what the answer means)."""
        raise NotImplementedError  # pragma: no cover - abstract

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """For each state in ``states`` a number that no input and no distribution of its set
        exceeds as the mean of ``V``: :math:`\\sup_a \\sup_{\\gamma \\in \\Gamma(q, a)}
        \\sum_{q'} \\gamma(q') V(q')`, or more."""
        raise NotImplementedError  # pragma: no cover - abstract

    def input_mean(
        self, V, states, inputs, highest: bool = False, backend: str = "auto"
    ) -> np.ndarray:
        """The lowest (``highest``: the highest) mean of ``V`` in each state of ``states`` under
        the input of the same position in ``inputs``. A state may be asked several times."""
        raise NotImplementedError  # pragma: no cover - abstract

    def priced_input(self, V, states, price, near=None, highest: bool = False) -> BestInput:
        """As :meth:`best_input` for the lowest mean of ``V`` minus the price of the input:
        ``mean`` is that difference for the inputs returned, and no input exceeds ``limit``.
        ``highest=True``: for the highest mean. ``price``: a :class:`~ddma.core.InputCosts`. Needed
        for costs of input vectors (:func:`~ddma.core.expected_cost`, R-0289)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not search for the best input at a price "
            "(`priced_input`), which costs of input vectors need"
        )

    # what goals without a time limit ask in addition
    def numbered(self, states, inputs) -> StochasticTransitions:
        """The model that has only the given inputs, one per entry of ``states``; a state may come
        several times. The first input given for a state gets the number 0, the next one 1, and
        so on; other inputs, and states that are not named, have none enabled. Needed for goals
        without a time limit (R-0142)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not say what it is with a few numbered inputs "
            "(`numbered`), which goals without a time limit need: give a horizon"
        )

    def input_pieces(self):
        """Pieces that cover the input set, and what the inputs of a piece have in common, as an
        object with the methods of :class:`~ddma.core.finite_model.input_vectors.InputPieces`.
        Needed for goals of temporal logic when the inputs are not numbered (R-0288)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not say what a piece of its input set can reach "
            "(`input_pieces`), which goals of temporal logic need"
        )

    def high_input(self, V, states) -> np.ndarray:
        """For each state an input with a large highest mean of ``V``. Only a hint where to
        search: no claim depends on it, but a poor hint can make ``upper`` loose without a time
        limit."""
        return self.best_input(V, states).inputs

    def sharper(self) -> StochasticModel:
        """The same model with its search made as accurate as it can be, asked in single states
        where a small error of the answer decides (default: the model itself)."""
        return self

    def tidy_inputs(self, inputs) -> np.ndarray:
        """The inputs that a search returned, moved where rounding seems to have kept it from a
        special point, such as a corner of the input set (default: as they are). Without a time
        limit an input that is 1e-16 off can leak for ever. No claim depends on it."""
        return inputs

    def enough_inputs(self, states):
        """``(states, inputs)``, entries as in :meth:`numbered`, when finitely many inputs per
        state are enough: for every ``V`` one of them has the largest lowest mean. None (the
        default) when no such list is known."""
        return None

    def _values(self, V) -> np.ndarray:
        V = np.asarray(V, float)
        if V.shape != (self.n_states,) or not np.all(np.isfinite(V)):
            raise ValueError(f"V must hold {self.n_states} finite numbers")
        return V

    # -------------------------------------------------------------- finite horizon
    def safety_probability(
        self,
        safe,
        horizon: int | None,
        policy=None,
        backend: str = "auto",
        *,
        upper: bool = True,
    ) -> ProbabilityResult:
        """Bounds on the probability that the states :math:`q_0, \\dots, q_N` all lie in
        ``safe`` (a mask), for :math:`N` = ``horizon``:

        .. math:: V_0 = \\mathbf 1_S, \\qquad V_k(q) = \\mathbf 1_S(q) \\max_{p \\in
           \\operatorname{enab}(q)} \\min_{\\gamma \\in \\Gamma(q, p)} \\sum_{q'} \\gamma(q')
           V_{k-1}(q')

        with ``lower`` :math:`= V_N`, and the same with :math:`\\max_\\gamma` for ``upper``. If
        the best inputs are found only approximately, ``lower`` :math:`\\le V_N \\le` ``limit`` and
        ``upper`` is at least that value (R-0137). Source: R-0089; for one distribution per pair
        the recursion of `abate2008probabilistic`, Thm. 1. A state without an enabled input fails
        as soon as a step has to be taken from it, as in :meth:`ddma.core.FiniteTransitions.safety`.

        ``policy``: evaluate this controller instead of choosing one; ``(N, |Q|)`` inputs, or
        ``(|Q|,)`` for the same inputs at every step (input vectors: ``(N, |Q|, m)`` or
        ``(|Q|, m)``). ``upper=False``: leave out ``upper`` (numbered inputs without a time limit
        compute it anyway).

        ``horizon=None``: safe for ever, with proven bounds (:mod:`ddma.core.goal.unlimited`,
        R-0095; for inputs that are not numbered :mod:`ddma.core.goal.unlimited_inputs`, R-0142)."""
        S = _mask(safe, self.n_states, "safe")
        return self._staying(S, np.zeros_like(S), horizon, policy, backend, upper)

    def _staying(self, S, done, horizon, policy=None, backend="auto", upper=True):
        """:meth:`safety_probability` for a run that has succeeded once it is in ``done``, a mask
        inside ``S``: these states have the value 1 and need no input."""
        free = S & ~done
        if horizon is None:
            return self._unlimited(~S, free, policy, True, upper)
        settled = done.astype(float)
        return self._probability(S.astype(float), settled, free, horizon, policy, backend, upper)

    def reach_avoid_probability(
        self,
        target,
        avoid=None,
        horizon: int | None = 1,
        policy=None,
        backend: str = "auto",
        *,
        upper: bool = True,
    ) -> ProbabilityResult:
        """Bounds on the probability that ``target`` is reached at some step
        :math:`k \\le N` = ``horizon`` with no state in ``avoid`` up to and including step
        :math:`k` (both masks; a state in both counts as avoid):

        .. math:: V_0 = \\mathbf 1_{T \\setminus A}, \\qquad V_k(q) = \\max_{p \\in
           \\operatorname{enab}(q)} \\min_{\\gamma \\in \\Gamma(q, p)} \\sum_{q'} \\gamma(q')
           V_{k-1}(q') \\quad (q \\notin T \\cup A),

        :math:`V_k = 1` on :math:`T \\setminus A` and 0 on :math:`A`, with ``lower``
        :math:`= V_N`, and the same with :math:`\\max_\\gamma` for ``upper``; for inputs found
        approximately see :meth:`safety_probability` (R-0089, R-0137; without
        an avoid set `mathiesen2024intervalmdp`, eq. (2)). A state outside the target without
        an enabled input fails. ``policy`` and ``upper``: as in :meth:`safety_probability`.

        ``horizon=None``: reached at any time, with proven bounds
        (:mod:`ddma.core.goal.unlimited`, R-0095, and :mod:`ddma.core.goal.unlimited_inputs`,
        R-0142)."""
        T = _mask(target, self.n_states, "target")
        A = np.zeros_like(T) if avoid is None else _mask(avoid, self.n_states, "avoid")
        if horizon is None:
            return self._unlimited(T & ~A, ~T & ~A, policy, False, upper)
        goal = (T & ~A).astype(float)
        return self._probability(goal, goal, ~T & ~A, horizon, policy, backend, upper)

    def _unlimited(self, goal, free, policy, safety: bool, upper: bool) -> ProbabilityResult:
        return solve_unlimited_inputs(self, goal, free, policy, safety, upper)

    def _probability(self, last, settled, free, horizon, policy, backend, upper):
        lower, limit, high, inputs = self._recursion(
            last, settled, free, horizon, policy, backend, upper=upper
        )
        return ProbabilityResult(lower, high, inputs, int(horizon), limit)

    def _recursion(
        self, last, settled, free, horizon, policy=None, backend="auto", *,
        upper=True, gain=1.0, reward=None, probability=True,
    ):  # fmt: skip
        """Backward recursion ``value = reward + gain * best mean`` from ``last``: ``(lower,
        limit, upper, inputs)``. ``free``: the states where an input matters; the other states,
        and free states without an enabled input, have the value ``settled`` at every step before
        the last. ``limit`` is None when ``lower`` is exact or the policy is given, ``upper`` when
        it is not asked for.
        ``probability``: the goal is a probability, so cut the values off at 0 and 1 (R-0137)."""
        if horizon != int(horizon) or horizon < 0:
            raise ValueError("horizon must be a non-negative integer")
        N = int(horizon)
        rows = np.flatnonzero(free & self.can_act)
        given = policy is not None
        inputs = self._policy(policy, N, rows) if given else self._no_inputs(N)
        gained = 0.0 if reward is None else reward[rows]

        def step(best):
            new = settled.copy()
            new[rows] = gained + gain * best
            if probability:
                new[rows] = np.clip(new[rows], 0.0, 1.0)
            return new

        exact = given or self._exact
        V, limit, slack = last, last, 0.0
        for t in range(N - 1, -1, -1):
            if not rows.size:
                V = limit = settled
                break
            if given:
                V = step(self.input_mean(V, rows, inputs[t, rows], False, backend))
                continue
            near = inputs[t + 1, rows] if t + 1 < N else None
            best = self.best_input(V, rows, near, backend)
            inputs[t, rows] = best.inputs
            V = step(best.mean)
            if not exact:
                # raising V by the slack raises every mean by at most that (R-0137)
                limit = np.maximum(step(np.maximum(best.limit, best.mean) + slack), V)
                slack = float((limit - V).max())
        W = last if upper else None
        for t in range(N - 1, -1, -1) if upper else ():
            if not rows.size:
                W = settled
                break
            if given:
                W = step(self.input_mean(W, rows, inputs[t, rows], True, backend))
            else:
                W = step(self.highest_mean(W, rows, inputs[t, rows], backend))
        return V.copy(), None if exact else limit.copy(), W.copy() if upper else None, inputs

    #: whether ``mean`` and ``limit`` of :meth:`best_input` are always equal
    _exact = False

    def _no_inputs(self, N: int) -> np.ndarray:
        """A controller for ``N`` steps without any input."""
        if isinstance(self.input_set, IndexSet):
            return np.full((N, self.n_states), -1, np.int32)
        return np.full((N, self.n_states, int(self.input_set.dim)), np.nan)

    def _policy(self, policy, N: int, rows) -> np.ndarray:
        """The given controller, checked, with inputs only in the states ``rows``."""
        policy, out = np.asarray(policy), self._no_inputs(N)
        if out.ndim == 2:  # numbered inputs
            if policy.shape == (self.n_states,):
                policy = np.broadcast_to(policy, out.shape)
            if policy.shape != out.shape or not np.issubdtype(policy.dtype, np.integer):
                raise ValueError(f"policy must hold integers, shape ({N}, |Q|) or (|Q|,)")
            used = policy[:, rows]
            if not np.all(self.input_set.contains(used)):
                raise ValueError("policy has no input for a state where one is needed")
            out[:, rows] = used
            return out
        policy = policy.astype(float)
        if policy.shape == out.shape[1:]:
            policy = np.broadcast_to(policy, out.shape)
        if policy.shape != out.shape:
            raise ValueError(
                f"policy must hold input vectors, shape {out.shape} or {out.shape[1:]}"
            )
        used = policy[:, rows]
        if not np.all(np.isfinite(used)):
            raise ValueError("policy has no input for a state where one is needed")
        if used.size and not np.all(self.input_set.contains(used.reshape(-1, out.shape[2]))):
            raise ValueError("policy uses an input outside the input set")
        out[:, rows] = used
        return out


class StochasticTransitions(StochasticModel):
    """A finite set :math:`\\Gamma(q, p)` of distributions per enabled pair, given implicitly
    (module docstring). The pair :math:`(q, p)` has the number ``q * n_inputs + p``.

    A subclass implements :attr:`n_states`, :attr:`n_inputs`, :attr:`enabled_mask`,
    :meth:`support` and :meth:`mean`. An input is enabled exactly when
    :math:`\\Gamma(q, p) \\ne \\emptyset`."""

    #: how a pair is read (:attr:`ddma.core.FiniteTransitions.kind` is "nondeterministic")
    kind = "stochastic"
    #: whether every :math:`\\Gamma(q, p)` holds one distribution, given by ``row(pair)``
    one_law = False

    @property
    def n_states(self) -> int:  # pragma: no cover - abstract
        """:math:`|Q|`."""
        raise NotImplementedError

    @property
    def n_inputs(self) -> int:  # pragma: no cover - abstract
        """:math:`|P|`."""
        raise NotImplementedError

    @property
    def enabled_mask(self) -> np.ndarray:  # pragma: no cover - abstract
        """(|Q|, |P|) bool: :math:`p \\in \\operatorname{enab}(q)`."""
        raise NotImplementedError

    def support(self) -> FiniteTransitions:  # pragma: no cover - abstract
        """The model without its probabilities: :math:`\\Delta(q, p)` holds the states that some
        distribution of :math:`\\Gamma(q, p)` gives a positive probability. Every solver for
        transition systems without probabilities runs on it."""
        raise NotImplementedError

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """The lowest (``highest``: the highest) mean of ``V`` (|Q|,) over
        :math:`\\Gamma(q, p)`, for each pair number in ``pairs``, which must be enabled
        (default: all enabled pairs, in order)."""
        raise NotImplementedError  # pragma: no cover - abstract

    def contains(self, pair: int, gamma, tol: float = SUM_TOLERANCE) -> bool:
        """Whether the distribution ``gamma`` (|Q|,) lies in :math:`\\Gamma(q, p)` for the pair
        number ``pair``, up to ``tol`` per state (for clusters: in total); False for a pair that
        is not enabled."""
        gamma = self._values(gamma)
        if not 0 <= pair < self.n_states * self.n_inputs:
            raise ValueError("a pair number is out of range")
        if not np.asarray(self.enabled_mask, bool).flat[pair]:
            return False
        if gamma.min() < -tol or abs(gamma.sum() - 1) > tol:
            return False
        return self._contains(int(pair), gamma, tol)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        raise NotImplementedError(f"{type(self).__name__} has no membership test")

    def extreme(self, V, highest: bool = False, pairs=None):
        """Distributions that attain :meth:`mean`: ``(ptr, idx, prob)``, where row ``i`` (states
        ``idx[ptr[i]:ptr[i + 1]]``, repeats and zeros allowed) belongs to ``pairs[i]``. Needed
        only without a time limit (:mod:`ddma.core.goal.unlimited`)."""
        raise NotImplementedError(
            f"{type(self).__name__} has no extreme(), which problems without a time limit need"
        )

    def confined(self, label, pairs=None):
        """For each pair :math:`(q, p)` in ``pairs`` (default: all enabled ones), can the next
        state keep the label of :math:`q` with certainty? ``label`` (|Q|,) holds integers.
        Returns ``(can, ptr, idx)``: a mask over ``pairs``, and for the pairs that can, in order,
        the states that the distributions of :math:`\\Gamma(q, p)` on that label reach.
        Needed only without a time limit (:mod:`ddma.core.goal.unlimited`)."""
        raise NotImplementedError(
            f"{type(self).__name__} has no confined(), which problems without a time limit need"
        )

    def excess(self, V, centre, pairs) -> np.ndarray:
        """For each pair number a bound from above on the highest mean of ``V`` minus the entry of
        ``centre``, also against the rounding of the sum. A pair that surely stays where ``V`` is
        ``centre`` gives 0, and a pair that leaves to larger values with probability 1e-17 gives a
        positive number: without a time limit the two differ (R-0095, Rounding). This default
        trusts the choice of :meth:`extreme`. A model that compares *sums* for this choice must
        have its own rule, because such a small difference is lost in a sum (R-0300)."""
        V = self._values(V)
        return centred_excess(self.extreme(V, True, pairs), V, np.asarray(centre, float))

    def _rough_excess(self, V, centre, pairs):
        """``(bound, near)``: :meth:`excess` from :meth:`mean` with a wide margin for rounding, and
        the positions where its sign is not settled by that."""
        rough = self.mean(V, True, pairs) - centre
        slack = 1e-7 * max(np.abs(V).max(initial=0.0), np.abs(centre).max(initial=0.0))
        return rough + slack, np.flatnonzero(np.abs(rough) <= slack)

    def _extreme_about(self, V, centre, highest: bool, pairs):
        """:meth:`extreme`, where a model that compares sums takes them relative to ``centre``, one
        number per pair (None: the value of the pair's own state)."""
        return self.extreme(V, highest, pairs)

    def _confined_to(self, label, want, pairs):
        """:meth:`confined` where the next state of ``pairs[i]`` must have the label ``want[i]``,
        whatever the label of its own state is. This default asks :meth:`embedded` for a copy in
        which the pairs start from new states with these labels, which nothing leads to."""
        pairs = np.asarray(pairs, np.int64)
        if not pairs.size:
            return np.zeros(0, bool), np.zeros(1, np.int64), np.zeros(0, np.int64)
        per = -(-pairs.size // self.n_states)  # new states beside each old one
        i = np.arange(pairs.size)
        start = i // per * (per + 1) + 1 + i % per
        big = np.zeros(self.n_states * (per + 1), np.int64)
        big[:: per + 1], big[start] = label, want
        model = self.embedded(1, start, pairs, per + 1, np.zeros(pairs.size, np.int64))
        can, ptr, idx = model.confined(big, start)
        return can, ptr, idx // (per + 1)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> StochasticTransitions:
        """A model of the same form with ``n_states * stride`` states and ``n_inputs`` inputs
        whose pair ``at[i]`` (increasing) holds the distributions of the pair ``pairs[i]`` of
        this model, with every next state :math:`q'` renamed ``q' * stride + shift[i]``; all
        other pairs are disabled. The product with an automaton is of this kind
        (:mod:`ddma.synthesis.stochastic`)."""
        raise NotImplementedError(
            f"{type(self).__name__} has no embedded(), which products with automata need"
        )

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """``(model, looser)``: an interval model with the same enabled inputs whose sets are the
        smallest that contain those of this model, and whether they may be larger. Its bounds
        are the lowest and the highest probability of each next state (the means of indicator
        functions; an interval model is returned as it is), so its lower values
        are at most and its upper values at least those of this model [elementary].

        This default asks :meth:`mean` once per state and side; it reports ``looser = True``
        because it cannot tell."""
        ptr, idx = self.support()._cached_rows()
        row = _rows_of(ptr)
        lower, upper = np.zeros(idx.size), np.zeros(idx.size)
        for q in np.unique(idx):
            at = np.flatnonzero(idx == q)
            V = np.zeros(self.n_states)
            V[q] = 1.0
            lower[at] = self.mean(V, False, row[at])
            upper[at] = self.mean(V, True, row[at])
        lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)
        return IntervalTransitions(self.n_inputs, ptr, idx, lower, upper), True

    def _pairs(self, pairs) -> np.ndarray:
        enabled = np.asarray(self.enabled_mask, bool).ravel()
        if pairs is None:
            return np.flatnonzero(enabled)
        pairs = np.asarray(pairs, np.int64).ravel()
        if pairs.size and (pairs.min() < 0 or pairs.max() >= enabled.size):
            raise ValueError("a pair number is out of range")
        if not enabled[pairs].all():
            raise ValueError("a pair is not enabled")
        return pairs

    # -------------------------------------------------------------- the solvers' questions
    _exact = True

    @property
    def input_set(self) -> IndexSet:
        """The input numbers :math:`P`."""
        return IndexSet(self.n_inputs)

    @property
    def can_act(self) -> np.ndarray:
        """(|Q|,) bool: the states with an enabled input."""
        return np.asarray(self.enabled_mask, bool).any(axis=1)

    def _means(self, V, states, highest: bool, backend: str) -> np.ndarray:
        """The table (states, inputs) of :meth:`mean`, -inf at disabled pairs."""
        states = np.asarray(states, np.int64)
        enabled = np.asarray(self.enabled_mask, bool)[states]
        row, p = np.nonzero(enabled)
        table = np.full(enabled.shape, -np.inf)
        table[row, p] = self.mean(V, highest, states[row] * self.n_inputs + p, backend)
        return table

    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """The input with the largest lowest mean, the first one on ties. Exact: ``limit`` is
        ``mean``."""
        table = self._means(V, states, False, backend)
        choice = table.argmax(axis=1)
        best = table[np.arange(choice.size), choice]
        return BestInput(choice, best, best)

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """The largest highest mean over the enabled inputs."""
        return self._means(V, states, True, backend).max(axis=1)

    def input_mean(
        self, V, states, inputs, highest: bool = False, backend: str = "auto"
    ) -> np.ndarray:
        """:meth:`mean` of the pairs (state, input number)."""
        pairs = np.asarray(states, np.int64) * self.n_inputs + np.asarray(inputs, np.int64)
        return self.mean(V, highest, pairs, backend)

    def _unlimited(self, goal, free, policy, safety: bool, upper: bool) -> ProbabilityResult:
        return solve_unlimited(self, goal, free, policy, safety)

    def _policy(self, policy, N: int, rows) -> np.ndarray:
        out = super()._policy(policy, N, rows)
        if not np.asarray(self.enabled_mask, bool)[rows, out[:, rows]].all():
            raise ValueError("policy uses an input that is not enabled")
        return out


class _TableTransitions(StochasticTransitions):
    """Forms stored as compressed rows over the pairs; an empty row is a disabled pair."""

    _ptr: np.ndarray
    _n_inputs: int
    _n_states: int

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._n_states

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return (np.diff(self._ptr) > 0).reshape(self._n_states, self._n_inputs)

    def _embed(self, n_inputs, at, pairs, stride):
        """``(ptr, entries, row)`` for :meth:`embedded`: the row pointers of the new model, the
        entries of this one that it takes, and the position in ``pairs`` of each entry."""
        at, pairs = np.asarray(at, np.int64), self._pairs(pairs)
        size = self._n_states * stride * n_inputs
        if at.shape != pairs.shape or np.any(np.diff(at) <= 0):
            raise ValueError("at must be increasing, with one entry per pair")
        if at.size and (at[0] < 0 or at[-1] >= size):
            raise ValueError("a pair number of the new model is out of range")
        ptr, e = _take(self._ptr, pairs)
        count = np.zeros(size, np.int64)
        count[at] = np.diff(ptr)
        return np.concatenate([[0], np.cumsum(count)]), e, _rows_of(ptr)

    def _confined(self, can, row, state):
        """:meth:`confined` from the mask and the transitions (``row``: position in the
        mask) of pairs that can."""
        keep = can[row]
        key = row[keep] * self._n_states + state[keep]
        if np.any(np.diff(key) <= 0):  # clusters may overlap
            key = np.unique(key)
        count = np.bincount(key // self._n_states, minlength=can.size)[can]
        return can, np.concatenate([[0], np.cumsum(count)]), key % self._n_states

    def _own_label(self, label, pairs):
        """``(label, want, pairs)``, checked, with the label of the state of each pair."""
        label, pairs = np.asarray(label), self._pairs(pairs)
        if label.shape != (self._n_states,):
            raise ValueError(f"label must have {self._n_states} entries")
        return label, label[pairs // self._n_inputs], pairs

    def _support(self, row, state) -> ExplicitTransitions:
        """The transitions (pair ``row[i]`` to ``state[i]``), repeats dropped."""
        key = np.unique(row * self._n_states + state)
        count = np.bincount(key // self._n_states, minlength=self._ptr.size - 1)
        ptr = np.concatenate([[0], np.cumsum(count)])
        return ExplicitTransitions(self.enabled_mask, ptr, key % self._n_states)


class MarkovTransitions(_TableTransitions):
    """One distribution per pair, a finite Markov decision process: the pair
    ``k = q * n_inputs + p`` goes to ``idx[ptr[k]:ptr[k + 1]]`` (increasing) with the
    probabilities ``prob`` at the same positions. An empty row is a disabled pair. A sum that
    misses 1 by at most 1e-9 is taken as rounding, and the row is divided by it.

    ``lower`` and ``upper`` of the solvers are then the same number."""

    one_law = True

    def __init__(self, n_inputs: int, ptr, idx, prob):
        self._ptr, self._n_inputs, self._n_states = _pair_pointer(ptr, n_inputs)
        self._idx = _successors(idx, self._ptr, self._n_states, "idx")
        prob = _numbers(prob, self._idx.size, "prob")
        self._prob = _normalized(self._ptr, prob, self._n_inputs)

    @classmethod
    def from_dense(cls, prob) -> MarkovTransitions:
        """From ``prob`` (states, inputs, states); a row of zeros is a disabled pair."""
        prob = _dense(prob, "prob")
        n, m, _ = prob.shape
        k, t = np.nonzero(prob.reshape(n * m, n))
        ptr = np.concatenate([[0], np.cumsum(np.bincount(k, minlength=n * m))])
        return cls(m, ptr, t, prob.reshape(n * m, n)[k, t])

    def table(self):
        """``(ptr, idx, prob)`` as in the constructor."""
        return self._ptr, self._idx, self._prob

    def support(self) -> ExplicitTransitions:
        """The successors with a positive probability."""
        keep = self._prob > 0
        return self._support(_rows_of(self._ptr)[keep], self._idx[keep])

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """The mean of ``V``, the same for both sides."""
        V, pairs = self._values(V), self._pairs(pairs)
        if _use_cpp(backend):
            return _core.mean_exact(self._ptr, self._idx, self._prob, V, pairs)
        ptr, e = _take(self._ptr, pairs)
        return _sums(ptr, self._prob[e] * V[self._idx[e]])

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        return bool(np.all(np.abs(gamma - self.row(pair)) <= tol))

    def row(self, pair: int) -> np.ndarray:
        """The distribution (|Q|,) of the pair number ``pair`` (all 0 for a disabled pair)."""
        at = slice(self._ptr[pair], self._ptr[pair + 1])
        return np.bincount(self._idx[at], self._prob[at], self._n_states)

    def probability(self, pair: int, state: int) -> float:
        """The probability of one next state (0 for a disabled pair)."""
        at = slice(self._ptr[pair], self._ptr[pair + 1])
        k = int(np.searchsorted(self._idx[at], state))
        found = k < self._idx[at].size and self._idx[at][k] == state
        return float(self._prob[at][k]) if found else 0.0

    def extreme(self, V, highest: bool = False, pairs=None):
        """The distribution itself."""
        self._values(V)
        ptr, e = _take(self._ptr, self._pairs(pairs))
        return ptr, self._idx[e], self._prob[e]

    def confined(self, label, pairs=None):
        """A pair can when all its successors with positive probability keep the label."""
        return self._confined_to(*self._own_label(label, pairs))

    def _confined_to(self, label, want, pairs):
        ptr, e = _take(self._ptr, pairs)
        row, state, on = _rows_of(ptr), self._idx[e], self._prob[e] > 0
        stays = label[state] == want[row]
        can = np.bincount(row[on & ~stays], minlength=pairs.size) == 0
        return self._confined(can, row[on], state[on])

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> MarkovTransitions:
        """See :meth:`StochasticTransitions.embedded`."""
        ptr, e, row = self._embed(n_inputs, at, pairs, stride)
        idx = self._idx[e] * stride + np.asarray(shift)[row]
        return MarkovTransitions(n_inputs, ptr, idx, self._prob[e])

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The same model with equal bounds (never looser)."""
        p = self._prob
        return IntervalTransitions(self._n_inputs, self._ptr, self._idx, p, p), False


class IntervalTransitions(_TableTransitions):
    """A lower and an upper bound on the probability of each next state (interval MDP,
    `givan2000bounded`; `lahijanian2015formal`, Def. 5): :math:`\\Gamma(q, p)` holds the
    distributions with ``lower <= gamma <= upper`` on ``idx[ptr[k]:ptr[k + 1]]`` (increasing;
    ``k = q * n_inputs + p``) and 0 on every other state. An empty row is a disabled pair.
    A non-empty row must admit a distribution: its lower bounds sum to at most 1 and its upper
    bounds to at least 1, up to a rounding error of 1e-9."""

    def __init__(self, n_inputs: int, ptr, idx, lower, upper):
        self._ptr, self._n_inputs, self._n_states = _pair_pointer(ptr, n_inputs)
        self._idx = _successors(idx, self._ptr, self._n_states, "idx")
        self._lower = _numbers(lower, self._idx.size, "lower")
        self._upper = _numbers(upper, self._idx.size, "upper")
        if np.any(self._lower > self._upper):
            raise ValueError("a lower bound exceeds its upper bound")
        lo, hi = _sums(self._ptr, self._lower), _sums(self._ptr, self._upper)
        bad = (np.diff(self._ptr) > 0) & ((lo > 1 + SUM_TOLERANCE) | (hi < 1 - SUM_TOLERANCE))
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"state {k // self._n_inputs}, input {k % self._n_inputs} admits no "
                f"distribution: the lower bounds sum to {lo[k]:.12g}, the upper to {hi[k]:.12g}"
            )

    @classmethod
    def from_dense(cls, lower, upper) -> IntervalTransitions:
        """From arrays (states, inputs, states); a pair whose upper bounds are all 0 is
        disabled."""
        lower, upper = _dense(lower, "lower"), _dense(upper, "upper")
        if lower.shape != upper.shape:
            raise ValueError("lower and upper must have the same shape")
        # checked here because an entry dropped below would hide it
        if not np.all(lower <= upper):
            raise ValueError("a lower bound exceeds its upper bound")
        if np.any(lower < 0):
            raise ValueError("lower must lie between 0 and 1")
        n, m, _ = lower.shape
        lower, upper = lower.reshape(n * m, n), upper.reshape(n * m, n)
        k, t = np.nonzero(upper)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(k, minlength=n * m))])
        return cls(m, ptr, t, lower[k, t], upper[k, t])

    def table(self):
        """``(ptr, idx, lower, upper)`` as in the constructor."""
        return self._ptr, self._idx, self._lower, self._upper

    def support(self) -> ExplicitTransitions:
        """The successors that some allowed distribution gives a positive probability: upper
        bound positive, and either the lower bound is positive or the other lower bounds leave
        mass for it (up to rounding, in doubt included)."""
        room = 1 - _sums(self._ptr, self._lower)[_rows_of(self._ptr)]
        keep = (self._upper > 0) & ((self._lower > 0) | (room > 0))
        return self._support(_rows_of(self._ptr)[keep], self._idx[keep])

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """Every successor gets its lower bound; the mass left goes to the successors in the
        order of ``V`` (smallest first for the lowest mean), each up to its upper bound
        (`givan2000bounded`, order-maximizing distributions; `mathiesen2024intervalmdp`,
        Sec. 4). Mass missing or in excess by rounding is counted against the side asked
        for."""
        V, pairs = self._values(V), self._pairs(pairs)
        rank = np.empty(self._n_states, np.int64)
        rank[np.argsort(-V if highest else V, kind="stable")] = np.arange(self._n_states)
        if _use_cpp(backend):
            return _core.mean_interval(
                self._ptr, self._idx, self._lower, self._upper, V, rank, pairs
            )
        ptr, e = _take(self._ptr, pairs)
        if not pairs.size:
            return np.zeros(0)
        e = e[np.lexsort((rank[self._idx[e]], _rows_of(ptr)))]  # each row best first
        v, gap = V[self._idx[e]], self._upper[e] - self._lower[e]
        stored = _take(self._ptr, pairs)[1]
        out = _sums(ptr, self._lower[stored] * V[self._idx[stored]])
        left = 1.0 - _sums(ptr, self._lower[stored])
        over = left < 0
        out[over] += left[over] * v[ptr[1:][over] - 1]
        size = np.diff(ptr)
        for j in range(int(size.max())):  # j-th best successor of every row that needs it
            r = np.flatnonzero((size > j) & (left > 0))
            if not r.size:
                break
            at = ptr[r] + j
            take = np.minimum(gap[at], left[r])
            out[r] += take * v[at]
            left[r] -= take
        short = left > 0
        out[short] += left[short] * v[ptr[:-1][short]]
        return out

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        at = slice(self._ptr[pair], self._ptr[pair + 1])
        lower, upper = np.zeros((2, self._n_states))
        lower[self._idx[at]], upper[self._idx[at]] = self._lower[at], self._upper[at]
        return bool(np.all((gamma >= lower - tol) & (gamma <= upper + tol)))

    def _free_mass(self) -> np.ndarray:
        """Per pair, 1 minus the sum of its lower bounds, rounded once, and what the rounding
        lost (two rows). Up to 2e-15 (either way)
        counts as 0: a smaller rest cannot be told from the rounding of the bounds, and without
        a time limit it would decide between 0 and 1."""
        if getattr(self, "_free", None) is None:
            low, ptr = self._lower.tolist(), self._ptr.tolist()
            rest = np.zeros((2, len(ptr) - 1))
            for k, (a, b) in enumerate(zip(ptr, ptr[1:], strict=False)):
                rest[0, k] = -fsum([-1.0, *low[a:b]])
                if abs(rest[0, k]) > FREE_MASS_TOLERANCE:
                    rest[1, k] = -fsum([-1.0, *low[a:b], rest[0, k]])
                else:
                    rest[0, k] = 0.0
            self._free = rest
        return self._free

    def extreme(self, V, highest: bool = False, pairs=None):
        """The distributions described in :meth:`mean`, for the bounds read as in
        :meth:`_free_mass`. Every probability is a bound as stored, or what the others leave, with a
        relative error of a few units of rounding however small it is: without a time limit the
        ratio of two tiny probabilities can decide the value."""
        V, pairs = self._values(V), self._pairs(pairs)
        ptr, e = _take(self._ptr, pairs)
        if not pairs.size:
            return ptr, self._idx[e], self._lower[e]
        key = -V if highest else V
        e = e[np.lexsort((self._idx[e], key[self._idx[e]], _rows_of(ptr)))]  # rows best first
        lower, upper = self._lower[e], self._upper[e]
        prob, (gap, gap_rest) = lower.copy(), _two_sum(upper, -lower)
        (left, rest), size = self._free_mass()[:, pairs], np.diff(ptr)  # mass left = left + rest
        prob /= np.maximum(1.0 - np.minimum(left, 0), 1.0)[_rows_of(ptr)]  # an excess by rounding
        for j in range(int(size.max())):  # as in mean(): the j-th best successor of every row
            r = np.flatnonzero((size > j) & (left > 0))
            if not r.size:
                break
            at = ptr[r] + j
            after, lost = _two_sum(left[r], -gap[at])
            after, lost = _two_sum(after, lost + (rest[r] - gap_rest[at]))
            full = after >= 0
            prob[at] = np.where(full, upper[at], lower[at] + left[r])
            left[r], rest[r] = np.where(full, after, 0.0), np.where(full, lost, 0.0)
        # upper bounds that miss 1 by rounding: against the side asked for, as in mean()
        prob[ptr[:-1]] += np.maximum(left, 0)
        return ptr, self._idx[e], prob

    def confined(self, label, pairs=None):
        """A pair can when every successor that changes the label has the lower bound 0 and the
        upper bounds of the others sum to at least 1 (up to a rounding error of 1e-9)."""
        return self._confined_to(*self._own_label(label, pairs))

    def _confined_to(self, label, want, pairs):
        ptr, e = _take(self._ptr, pairs)
        row, state, lower, upper = _rows_of(ptr), self._idx[e], self._lower[e], self._upper[e]
        stays = label[state] == want[row]
        must_leave = np.bincount(row[~stays & (lower > 0)], minlength=pairs.size)
        can = (must_leave == 0) & (_sums(ptr, upper * stays) >= 1 - SUM_TOLERANCE)
        on = stays & (upper > 0) & ((lower > 0) | (self._free_mass()[0, pairs][row] > 0))
        return self._confined(can, row[on], state[on])

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> IntervalTransitions:
        """See :meth:`StochasticTransitions.embedded`."""
        ptr, e, row = self._embed(n_inputs, at, pairs, stride)
        idx = self._idx[e] * stride + np.asarray(shift)[row]
        return IntervalTransitions(n_inputs, ptr, idx, self._lower[e], self._upper[e])

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """This model itself (never looser)."""
        return self, False


def _weight_table(lower, upper) -> IntervalTransitions:
    """Weights between ``lower`` and ``upper`` (k, M) that sum to 1 in each row, as an interval
    model whose pair ``i`` has the successors ``i * M, ..., i * M + M - 1``: choices among weights
    then follow the same rules for rounding as those among probabilities."""
    k, M = lower.shape
    ptr = np.minimum(np.arange(k * M + 1), k) * M
    return IntervalTransitions(1, ptr, np.arange(k * M), lower.ravel(), upper.ravel())


def _extreme_weights(inner, lower, upper, highest: bool) -> np.ndarray:
    """The weights (k, M) with the lowest (highest) sum of weight times ``inner`` in each row."""
    out = np.zeros(inner.size)
    if inner.size:
        table = _weight_table(lower, upper)
        _, idx, prob = table.extreme(inner.ravel(), highest, np.arange(len(inner)))
        out[idx] = prob
    return out.reshape(inner.shape)


def _highest_excess(inner, lower, upper) -> np.ndarray:
    """:meth:`StochasticTransitions.excess` of a mixture from bounds ``inner`` (k, M) for the parts:
    the largest sum of weight times ``inner``, rounded upwards. No sum is compared with another."""
    k = len(inner)
    if not k:
        return np.zeros(0)
    return _weight_table(lower, upper).excess(inner.ravel(), np.zeros(k), np.arange(k))


class SetValuedTransitions(_TableTransitions):
    """A fixed probability per cluster of states, and any landing inside the cluster (MDP
    with set-valued transition probabilities, `gracia2025beyond`, Def. 6): the pair
    ``k = q * n_inputs + p`` has the clusters ``c = ptr[k], ..., ptr[k + 1] - 1``; cluster
    ``c`` has the probability ``prob[c]`` and the states
    ``members[member_ptr[c]:member_ptr[c + 1]]`` (at least one, increasing).
    :math:`\\Gamma(q, p) = \\{\\sum_c \\mathrm{prob}_c\\, \\theta_c : \\theta_c` any distribution
    on cluster :math:`c\\}` (eqs. (5)-(6) of the source). Clusters may overlap. A pair without
    clusters is disabled; a sum of probabilities that misses 1 by at most 1e-9 is taken as
    rounding, and the row is divided by it."""

    def __init__(self, n_inputs: int, ptr, prob, member_ptr, members):
        self._ptr, self._n_inputs, self._n_states = _pair_pointer(ptr, n_inputs)
        self._prob = _numbers(prob, int(self._ptr[-1]), "prob")
        self._prob = _normalized(self._ptr, self._prob, self._n_inputs)
        self._mptr = _pointer(member_ptr, "member_ptr")
        if self._mptr.size != self._prob.size + 1 or np.any(np.diff(self._mptr) < 1):
            raise ValueError("member_ptr must give every cluster at least one state")
        self._members = _successors(members, self._mptr, self._n_states, "members")

    @classmethod
    def from_clusters(cls, clusters) -> SetValuedTransitions:
        """From nested lists: ``clusters[q][p]`` is a list of ``(probability, states)``, empty
        for a disabled pair."""
        n_inputs = {len(row) for row in clusters}
        if len(n_inputs) != 1:
            raise ValueError("every state needs the same number of inputs")
        rows = [pair for row in clusters for pair in row]
        flat = [c for pair in rows for c in pair]
        states = [np.unique(np.asarray(s, np.int64)) for _, s in flat]
        return cls(
            n_inputs.pop(),
            np.cumsum([0, *map(len, rows)]),
            [p for p, _ in flat],
            np.cumsum([0, *map(len, states)]),
            np.concatenate(states) if states else np.zeros(0, np.int64),
        )

    @classmethod
    def from_transitions(cls, transitions: FiniteTransitions) -> SetValuedTransitions:
        """A model without probabilities: every distribution on :math:`\\Delta(q, p)` is
        allowed (one cluster of probability 1). The lowest mean of ``V`` is then its smallest
        value over the successors, so ``lower`` for :math:`N` steps is 1 exactly on the
        states from which the controller wins within these :math:`N` steps against every
        successor choice, and 0 elsewhere
        [elementary; R-0089, step 4]."""
        n = transitions.n_states
        ptr, idx = transitions._cached_rows()
        key = np.unique(_rows_of(ptr) * n + idx)  # each row increasing, without repeats
        size = np.bincount(key // n, minlength=ptr.size - 1)
        size[~np.asarray(transitions.enabled_mask, bool).ravel()] = 0
        n_clusters = np.concatenate([[0], np.cumsum(size > 0)])
        rows = np.flatnonzero(size)
        member_ptr = np.concatenate([[0], np.cumsum(size[rows])])
        members = (key % n)[size[key // n] > 0]
        return cls(transitions.n_inputs, n_clusters, np.ones(rows.size), member_ptr, members)

    def table(self):
        """``(ptr, prob, member_ptr, members)`` as in the constructor."""
        return self._ptr, self._prob, self._mptr, self._members

    def _entries(self):
        """Per member of a cluster with positive probability: ``(pair, state, probability of
        the cluster, size of the cluster)``."""
        cluster = _rows_of(self._mptr)
        cluster_pair = _rows_of(self._ptr)
        keep = self._prob[cluster] > 0
        c = cluster[keep]
        return cluster_pair[c], self._members[keep], self._prob[c], np.diff(self._mptr)[c]

    def support(self) -> ExplicitTransitions:
        """The states of the clusters with a positive probability."""
        pair, state, _, _ = self._entries()
        return self._support(pair, state)

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """:math:`\\sum_c \\mathrm{prob}_c \\min_{q' \\in c} V(q')`, with max for the highest
        mean (`gracia2025beyond`, Thm. 5)."""
        V, pairs = self._values(V), self._pairs(pairs)
        if _use_cpp(backend):
            return _core.mean_clusters(
                self._ptr, self._prob, self._mptr, self._members, V, bool(highest), pairs
            )
        ptr, c = _take(self._ptr, pairs)
        if not c.size:
            return np.zeros(0)
        mptr, e = _take(self._mptr, c)
        best = (np.maximum if highest else np.minimum).reduceat(V[self._members[e]], mptr[:-1])
        return _sums(ptr, self._prob[c] * best)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        clusters = range(self._ptr[pair], self._ptr[pair + 1])
        allowed = np.zeros((len(clusters), self._n_states), bool)
        for row, c in enumerate(clusters):
            allowed[row, self._members[self._mptr[c] : self._mptr[c + 1]]] = True
        return bool(largest_flow(self._prob[clusters], gamma, allowed) >= 1 - tol)

    def extreme(self, V, highest: bool = False, pairs=None):
        """Every cluster lands on its best state (the first one on ties)."""
        V, pairs = self._values(V), self._pairs(pairs)
        ptr, c = _take(self._ptr, pairs)
        mptr, e = _take(self._mptr, c)
        key = -V if highest else V
        order = np.lexsort((self._members[e], key[self._members[e]], _rows_of(mptr)))
        return ptr, self._members[e[order[mptr[:-1]]]], self._prob[c]

    def confined(self, label, pairs=None):
        """A pair can when each of its clusters with positive probability holds a state with
        the label."""
        return self._confined_to(*self._own_label(label, pairs))

    def _confined_to(self, label, want, pairs):
        ptr, c = _take(self._ptr, pairs)
        mptr, e = _take(self._mptr, c)
        row, cluster, state = _rows_of(ptr), _rows_of(mptr), self._members[e]
        stays = label[state] == want[row[cluster]]
        stays &= self._prob[c][cluster] > 0
        holds = np.bincount(cluster[stays], minlength=c.size) > 0
        can = np.bincount(row[~holds & (self._prob[c] > 0)], minlength=pairs.size) == 0
        return self._confined(can, row[cluster[stays]], state[stays])

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> SetValuedTransitions:
        """See :meth:`StochasticTransitions.embedded`."""
        ptr, c, row = self._embed(n_inputs, at, pairs, stride)
        mptr, e = _take(self._mptr, c)
        members = self._members[e] * stride + np.asarray(shift)[row][_rows_of(mptr)]
        return SetValuedTransitions(n_inputs, ptr, self._prob[c], mptr, members)

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """Lower bound of a next state: the probability of the clusters that hold only this
        state; upper bound: of all clusters that contain it (`gracia2025beyond`, Lemma 1, for
        single states). Nothing is lost when every pair has at most one cluster with more than
        one state [elementary; R-0089, step 5]; otherwise ``looser`` is True."""
        pair, state, prob, size = self._entries()
        key, inverse = np.unique(pair * self._n_states + state, return_inverse=True)
        upper = np.minimum(np.bincount(inverse, weights=prob, minlength=key.size), 1.0)
        lower = np.bincount(inverse, weights=prob * (size == 1), minlength=key.size)
        lower = np.minimum(lower, upper)
        count = np.bincount(key // self._n_states, minlength=self._ptr.size - 1)
        ptr = np.concatenate([[0], np.cumsum(count)])
        wide = (np.diff(self._mptr) > 1) & (self._prob > 0)
        looser = bool(np.any(_sums(self._ptr, wide) > 1))
        model = IntervalTransitions(self._n_inputs, ptr, key % self._n_states, lower, upper)
        return model, looser


class ShiftedTransitions(StochasticTransitions):
    """What :meth:`StochasticTransitions.embedded` returns for a model that is not a table: pair
    ``at[i]`` holds the distributions of the pair ``pairs[i]`` of ``base`` with each next state
    :math:`q'` renamed ``q' * stride + shift[i]``. Nothing is copied: every question is put to
    ``base``, once per different shift. ``base`` needs ``extreme`` and ``_confined_to``."""

    def __init__(self, base: StochasticTransitions, n_inputs, at, pairs, stride, shift):
        self.base, self._n_inputs, self.stride = base, int(n_inputs), int(stride)
        self._at, self._pair = np.asarray(at, np.int64), base._pairs(pairs)
        self._shift = np.asarray(shift, np.int64)
        size = self.n_states * self._n_inputs
        if self._at.shape != self._pair.shape or np.any(np.diff(self._at) <= 0):
            raise ValueError("at must be increasing, with one entry per pair")
        if self._shift.shape != self._pair.shape:
            raise ValueError("shift needs one entry per pair")
        if self._at.size and (self._at[0] < 0 or self._at[-1] >= size):
            raise ValueError("a pair number of the new model is out of range")
        if self._shift.size and (self._shift.min() < 0 or self._shift.max() >= self.stride):
            raise ValueError("shift must lie in 0..stride - 1")
        self._place = np.full(size, -1)
        self._place[self._at] = np.arange(self._at.size)

    @property
    def n_states(self) -> int:
        """States of ``base`` times ``stride``."""
        return self.base.n_states * self.stride

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return (self._place >= 0).reshape(self.n_states, self._n_inputs)

    def _groups(self, pairs):
        """``(shift, positions in pairs, pairs of base)`` per different shift."""
        place = self._place[pairs]
        shift = self._shift[place]
        for z in np.unique(shift):
            i = np.flatnonzero(shift == z)
            yield int(z), i, self._pair[place[i]]

    def _joined(self, n: int, parts):
        """Rows given per group as ``(positions, ptr, idx, ...)``, put in the order of the pairs."""
        size = np.zeros(n, np.int64)
        for i, ptr, *_ in parts:
            size[i] = np.diff(ptr)
        out = np.append(0, np.cumsum(size))
        columns = []
        for c in range(len(parts[0]) - 2 if parts else 0):
            a = np.zeros(out[-1], parts[0][c + 2].dtype)
            for i, ptr, *rest in parts:
                a[np.repeat(out[i] - ptr[:-1], np.diff(ptr)) + np.arange(ptr[-1])] = rest[c]
            columns.append(a)
        return out, *columns

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """See :meth:`StochasticTransitions.mean`."""
        V, pairs = self._values(V), self._pairs(pairs)
        out = np.zeros(pairs.size)
        for z, i, k in self._groups(pairs):
            out[i] = self.base.mean(V[z :: self.stride], highest, k, backend)
        return out

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :meth:`StochasticTransitions.extreme`."""
        return self._extreme_about(V, None, highest, pairs)

    def _extreme_about(self, V, centre, highest: bool, pairs):
        V, pairs = self._values(V), self._pairs(pairs)
        centre = V[pairs // self._n_inputs] if centre is None else centre
        parts = []
        for z, i, k in self._groups(pairs):
            ptr, idx, prob = self.base._extreme_about(V[z :: self.stride], centre[i], highest, k)
            parts.append((i, ptr, idx * self.stride + z, prob))
        if not parts:
            return np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        return self._joined(pairs.size, parts)

    def excess(self, V, centre, pairs) -> np.ndarray:
        """See :meth:`StochasticTransitions.excess`."""
        V, pairs = self._values(V), self._pairs(pairs)
        out = np.zeros(pairs.size)
        for z, i, k in self._groups(pairs):
            out[i] = self.base.excess(V[z :: self.stride], centre[i], k)
        return out

    def confined(self, label, pairs=None):
        """See :meth:`StochasticTransitions.confined`."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        label = np.unique(label, return_inverse=True)[1].astype(np.int64)
        want = label[pairs // self._n_inputs]
        can, parts = np.zeros(pairs.size, bool), []
        for z, i, k in self._groups(pairs):
            ok, ptr, idx = self.base._confined_to(label[z :: self.stride], want[i], k)
            can[i] = ok
            parts.append((i[ok], ptr, idx * self.stride + z))
        if not can.any():
            return can, np.zeros(1, np.int64), np.zeros(0, np.int64)
        number = np.cumsum(can) - 1  # rows of the pairs that can
        ptr, idx = self._joined(int(can.sum()), [(number[i], *rest) for i, *rest in parts])
        return can, ptr, idx

    def support(self) -> ExplicitTransitions:
        """See :meth:`StochasticTransitions.support`."""
        every = np.zeros(self.n_states, np.int64)
        _, ptr, idx = self.confined(every, self._at)
        count = np.zeros(self._place.size, np.int64)
        count[self._at] = np.diff(ptr)
        return ExplicitTransitions(self.enabled_mask, np.append(0, np.cumsum(count)), idx)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        place = self._place[pair]
        mine = gamma[self._shift[place] :: self.stride]
        if abs(gamma.sum() - mine.sum()) > tol:
            return False
        return self.base._contains(int(self._pair[place]), mine, tol)
