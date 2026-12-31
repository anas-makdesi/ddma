"""Many identical systems under counting constraints (Nilsson and Ozay 2020).

Methods catalogue #247 (wave 12, roadmap M2.52). ``N`` subsystems follow the same dynamics
and never influence each other; only the specification couples them: *at every step at most*
``b`` *subsystems may be in a given set of state-input pairs* (for example: at most 6,000 of
20,000 air conditioners run at the same time, and no room leaves its temperature range).
Neither the dynamics nor the constraints ask which subsystem is which (permutation
symmetry), so it is enough to know **how many** subsystems are in each state of one finite
model of a single subsystem. The size of the problem does not grow with ``N``.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`q \\in Q`, :math:`p \\in P`: states and inputs of the finite model [:math:`\\mu \\in
  \\mathcal U`], :math:`\\Delta(q, p)` its single successor, :math:`k` the step [:math:`s`];
- :math:`n_q(k)`: number of subsystems in state :math:`q` [:math:`w_q(s)`];
  :math:`r_{q,p}(k)`: number of them that apply :math:`p` [:math:`r_q^\\mu(s)`];
- :math:`(M_l, b_l)`: counting constraint, :math:`\\sum_{(q,p) \\in M_l} r_{q,p}(k) \\le b_l`
  for every :math:`k` [:math:`(X_l, R_l)`];
- :math:`c`: a cycle of the finite model, :math:`a(i)`: number of subsystems at its position
  :math:`i` at the start [:math:`C`, :math:`\\alpha`]; after :math:`s` steps position
  :math:`i` holds :math:`a(i - s \\bmod |c|)`.

The method (theory register R-0163)
-----------------------------------

1. :func:`build_population_model`: a deterministic finite model of one subsystem that is
   :math:`\\varepsilon`-approximately bisimilar to every member of a family of slightly
   different, incrementally stable subsystems (source, Prop. 1).
   :meth:`PopulationModel.counting_set` moves the sets of the constraints by
   :math:`\\varepsilon` so that the counts carry over (Thms. 1 and 2).
2. :class:`CountingProblem`: the counts follow :math:`n(k + 1) = B r(k)`,
   :math:`\\sum_p r_{q,p}(k) = n_q(k)`. Several classes of subsystems, each with its own
   model, may share the constraints (Sec. VII).
3. :func:`solve_counting`: an integer program looks for ``T`` first steps that bring the
   subsystems onto given cycles, on which they then go round for ever (Sec. V, eq. (24)).
   A :class:`CountingPlan` is checked in whole numbers before it is returned (Thm. 3).
   :func:`round_assignment` is the source's rounding for larger problems (Sec. VI-C).
4. :func:`prove_no_plan` and :func:`least_bound`: a proof that no controller of any kind
   meets the constraints, checked in whole numbers. The source proves "no" by an infeasible
   program with very long horizons (Thms. 5 and 6); ddma uses the averages over all time that
   its proofs contain [elementary, R-0163 item 5].

What the answers mean: ``"yes"`` comes with a plan, ``"no"`` with a proof, everything else is
``"undecided"``. An integer-programming solver that reports "infeasible" is never taken as a
proof: it says something about one horizon and one set of cycles only, and SciPy's solver
HiGHS has been seen to be wrong.

The controllers are open loop in the finite model: they are computed for given first states,
and every subsystem can carry out its own schedule without communication
(:meth:`CountingPlan.schedules`; source, Remark 3).
"""

from __future__ import annotations

import math
import operator
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..core import Box
from ..core.finite_model.finite import DeterministicTransitions, as_finite
from ..core.guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
)
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation

__all__ = [
    "deviation_bound",
    "PopulationModel",
    "build_population_model",
    "CountingConstraint",
    "CountingProblem",
    "Cycle",
    "sample_cycles",
    "simple_cycles",
    "count_on_cycle",
    "CountingPlan",
    "CountingResult",
    "solve_counting",
    "round_assignment",
    "round_totals",
    "rounding_excess",
    "NoPlanProof",
    "prove_no_plan",
    "least_bound",
]

NO20 = "nilsson2020control"
_FACE = 1e-9  # in cells: a point this close below a face counts for the cell above it
_LCM_CHECK = 2_000_000  # largest joint period that is counted step by step in a check
_LARGEST = 10**12  # most subsystems: beyond it the solver loses single ones to its tolerance
_LP_SIZE = 1e7  # larger right-hand sides are scaled down: the interior-point method can hang


def _whole(x, name: str) -> np.ndarray:
    """``x`` as whole numbers (int64); ValueError for fractions, NaN and, unless they are
    signed integers already, numbers beyond 2^53."""
    a = np.asarray(x)
    if a.dtype.kind in "bi":
        return a.astype(np.int64)
    if a.dtype.kind == "u" and np.all(a <= 2**53):
        return a.astype(np.int64)
    if a.dtype.kind not in "fO":
        raise ValueError(f"{name} must be whole numbers")
    try:
        f = a.astype(float)
    except (OverflowError, TypeError) as e:
        raise ValueError(f"{name} must be whole numbers (at most 2^53)") from e
    if not np.all(np.abs(f) <= 2.0**53) or np.any(f != np.floor(f)) or np.any(a != f):
        raise ValueError(f"{name} must be whole numbers (at most 2^53)")
    return f.astype(np.int64)


def _yes_no(x) -> np.ndarray:
    """``x`` as a Boolean array; ValueError for entries other than 0 and 1."""
    a = np.asarray(x)
    b = a.astype(bool)
    if np.any(a != b):
        raise ValueError("pairs must be Boolean arrays (states, inputs)")
    return b


def _exact_sum(a: np.ndarray) -> int:
    """Sum of numbers >= 0 that cannot overflow."""
    return (int((a >> 32).sum()) << 32) + int((a & 0xFFFFFFFF).sum())


# ---------------------------------------------------------------- one model for all subsystems
def deviation_bound(delta: float, lipschitz: float, tau: float) -> float:
    """:math:`\\frac{\\delta}{K}(e^{K\\tau} - 1)`: how far a subsystem whose vector field
    differs by at most ``delta`` from the nominal one can be from the nominal trajectory after
    time ``tau``, with ``lipschitz`` :math:`K` the Lipschitz constant of the nominal field
    (infinity norm; source, Prop. 1). :math:`K = 0` gives :math:`\\delta\\tau`."""
    if delta < 0 or lipschitz < 0 or tau <= 0:
        raise ValueError("delta and lipschitz must be >= 0 and tau > 0")
    return delta * (math.expm1(lipschitz * tau) / lipschitz if lipschitz > 0 else tau)


@dataclass(eq=False)
class PopulationModel:
    """The finite model of one subsystem that stands for a whole family
    (:func:`build_population_model`).

    ``points`` (|Q|, n): centres of the cells; ``successor`` (|Q|, |P|): the cell that
    contains the nominal successor of the centre (``-1``: outside the grid). A real subsystem
    :math:`x` within ``eps`` of the centre :math:`q` (infinity norm) is again within ``eps`` of
    the successor after one step with the same input, for every deviation allowed in the
    family. ``slack``: :math:`\\varepsilon` minus the left side of the condition of
    Prop. 1."""

    points: np.ndarray
    successor: np.ndarray
    eta: float
    eps: float
    origin: np.ndarray
    shape: tuple
    slack: float
    deviation: tuple
    flow_error: float = 0.0
    tau: float | None = None

    @property
    def n_states(self) -> int:
        """Number of states :math:`|Q|`."""
        return len(self.points)

    @property
    def n_inputs(self) -> int:
        """Number of inputs (modes) :math:`|P|`."""
        return self.successor.shape[1]

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model in ddma's shared finite form (``successor_sets`` has no effect)."""
        return DeterministicTransitions(self.successor)

    def index_of(self, x) -> np.ndarray:
        """Index of the cell of each row of ``x`` (``-1`` outside the grid)."""
        x = np.asarray(x, float).reshape(-1, self.points.shape[1])
        i = np.floor(x / self.eta + _FACE).astype(np.int64) - self.origin
        ok = np.all((i >= 0) & (i < np.array(self.shape)), axis=1)
        out = np.full(len(x), -1, np.int64)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(i[ok].T), self.shape)
        return out

    def counts(self, x) -> np.ndarray:
        """:math:`n(0)`: how many rows of ``x`` lie in each cell (ValueError when one lies
        outside the grid)."""
        i = self.index_of(x)
        if np.any(i < 0):
            raise ValueError("a first state lies outside the grid")
        return np.bincount(i, minlength=self.n_states).astype(np.int64)

    def counting_set(
        self,
        states: Box | None = None,
        inputs: Sequence[int] | None = None,
        *,
        outside: bool = False,
        inner: bool = False,
    ) -> np.ndarray:
        """The pairs (|Q|, |P|) that stand for a counting set of the real subsystems.

        The real set is ``states`` (a closed box whose sides may be infinite; None: every
        state), or its complement with ``outside=True``, together with the input numbers
        ``inputs`` (None: all).

        - default: every state within ``eps`` of the set. A plan that respects the constraint
          with these pairs respects it for the real subsystems (source, Thm. 1).
        - ``inner=True``: the states whose whole ``eps``-ball lies in the set. If no
          controller meets the constraint with these pairs, none does for the real
          subsystems (source, Thm. 2, there with :math:`\\varepsilon + \\eta/2` because it
          rounds a set of points; ddma tests the centres). See R-0163, item 2, for the
          condition on the grid.

        For a lower bound (:meth:`CountingConstraint.at_least`) the roles are exchanged:
        ``inner=True`` for plans, the default for proofs that there is none."""
        q, tol = self.points, 1e-9 * (self.eta + np.abs(self.points).max())
        r = self.eps + tol  # a larger ball: more pairs by default, fewer with inner
        if states is None:
            s = np.full(self.n_states, not outside)
        else:
            lo, hi = np.asarray(states.lo, float), np.asarray(states.hi, float)
            if lo.shape != (q.shape[1],):
                raise ValueError("the box needs one interval per state coordinate")
            if outside != inner:  # the whole ball in the box, or not
                whole = np.all((q - r >= lo) & (q + r <= hi), axis=1)
                s = ~whole if outside else whole
            else:  # the ball meets the box, or not
                meets = np.all((q + r >= lo) & (q - r <= hi), axis=1)
                s = ~meets if outside else meets
        u = np.full(self.n_inputs, inputs is None)
        if inputs is not None:
            chosen = np.asarray(list(inputs))
            if chosen.dtype.kind == "b":
                raise ValueError("inputs are input numbers, not a mask")
            chosen = _whole(chosen, "inputs")
            if np.any((chosen < 0) | (chosen >= self.n_inputs)):
                raise ValueError("inputs must be input numbers of the model")
            u[chosen] = True
        return s[:, None] & u[None, :]

    def relation(self) -> Relation:
        """The relation :math:`\\|x - q\\|_\\infty \\le \\varepsilon` as a core
        :class:`~ddma.core.Relation`: an approximate alternating simulation with the model on
        the left and the input numbers as shared labels, for every deviation of the family;
        two-sided (the source's bisimulation) when no transition leaves the grid."""
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(float(self.eps)),
            witness=BallWitness(self.points, float(self.eps), norm="inf"),
            interface=InputPoints(np.arange(self.n_inputs, dtype=float)[:, None]),
            two_sided=bool(np.all(self.successor >= 0)),
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0163, item 1)."""
        assumptions = [
            Assumption(
                "incremental_stability",
                "two nominal trajectories that start r <= eps apart are at most beta(r) apart "
                "after one period, for every input, near the grid",
                certified=False,
            ),
            Assumption(
                "deviation",
                "one period of every member of the family ends within the stated distance of "
                "the nominal one",
                parameters={"deviation": self.deviation},
                certified=False,
            ),
            Assumption(
                "quantisation",
                f"beta(eps) + deviation + eta / 2 + flow error <= eps = {self.eps:.6g} "
                f"(slack {self.slack:.3g})",
            ),
        ]
        if self.flow_error > 0:
            assumptions.append(
                Assumption(
                    "flow_error",
                    f"the computed flow is within {self.flow_error:.3g} of the true one",
                    certified=False,
                )
            )
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(assumptions),
            sources=(Citation(NO20, "Prop. 1"),),
            results=("R-0163",),
            note="one finite model for a family of incrementally stable subsystems",
        )

    def as_abstraction(self, system, inputs=None):
        """The record view: a :class:`ddma.core.Abstraction` from the sampled subsystem
        ``system`` (discrete time, output = state) to this model, with :meth:`relation` and
        :attr:`guarantee`. ``inputs`` (|P|, k): the concrete input behind each input number
        (default: the numbers). Nothing is recomputed. The state box of ``system`` must
        contain all centres; they can lie up to ``eta / 2`` beyond a face of the domain."""
        from ..core.guarantee._views import lattice_as_abstraction

        u = np.arange(self.n_inputs, dtype=float)[:, None] if inputs is None else inputs
        return lattice_as_abstraction(
            self, system, points=self.points, inputs=u, name="ddma.counting_control",
            parameters={"eps": self.eps, "eta": self.eta, "n_states": self.n_states},
        )  # fmt: skip


def _per_input(value, m: int, name: str) -> list:
    v = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value] * m
    if len(v) != m:
        raise ValueError(f"{name} needs one entry per input")
    return v


def build_population_model(
    flows: Sequence[Callable],
    domain: Box,
    eta: float,
    eps: float,
    beta: Callable | Sequence[Callable],
    *,
    deviation: float | Sequence[float] = 0.0,
    flow_error: float = 0.0,
    tau: float | None = None,
) -> PopulationModel:
    """One deterministic finite model for a family of similar subsystems (source, Sec. IV).

    ``flows``: per input the nominal map over one period, rows of states to rows of states
    (:func:`ddma.methods.switched_symbolic.mode_flows` gives them for a
    :class:`~ddma.core.SwitchedSystem`). ``domain``: the box to cover with cells of side
    ``eta`` whose faces are multiples of ``eta``; as in the source every cell that meets the
    closed box is kept. ``beta``: per input (or one for all) a function with
    :math:`\\|F_p(x) - F_p(y)\\|_\\infty \\le \\beta_p(r)` when
    :math:`\\|x - y\\|_\\infty \\le r`, nondecreasing. ``deviation``: per input a bound on the
    distance between one period of a member of the family and the nominal one
    (:func:`deviation_bound`). ``flow_error``: bound on the numerical error of ``flows``.

    Raises ValueError unless, for every input (source, Prop. 1, eq. (11)),

    .. math:: \\beta_p(\\varepsilon) + \\text{deviation}_p + \\eta / 2 + \\text{flow error}
              \\le \\varepsilon .

    ``beta`` and ``deviation`` must hold within ``eps`` of the grid; ddma does not check them.
    """
    m = len(flows)
    if m == 0 or not (eta > 0 and eps > 0):
        raise ValueError("give at least one flow, and eta, eps > 0")
    lo, hi = np.asarray(domain.lo, float), np.asarray(domain.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(hi > lo)):
        raise ValueError("domain must be a bounded box with positive widths")
    dev = [float(d) for d in _per_input(deviation, m, "deviation")]
    if min(dev) < 0 or flow_error < 0:
        raise ValueError("deviation and flow_error must be >= 0")
    size = float(max(np.abs(lo).max(), np.abs(hi).max()))
    rounding = 1e-12 * (size + eps) + _FACE * eta
    used = [
        float(b(eps)) + d + eta / 2 + flow_error + rounding
        for b, d in zip(_per_input(beta, m, "beta"), dev)
    ]
    if not np.all(np.isfinite(used)):
        raise ValueError("beta and deviation must give finite numbers")
    if min(float(b(eps)) for b in _per_input(beta, m, "beta")) < 0:
        raise ValueError("beta must be >= 0")
    slack = eps - max(used)
    if not slack >= 0:
        raise ValueError(
            f"the condition of Prop. 1 fails: beta(eps) + deviation + eta/2 + flow error = "
            f"{max(used):.6g} > eps = {eps:.6g}"
        )
    first = np.floor(lo / eta + _FACE).astype(np.int64)
    last = np.floor(hi / eta + _FACE).astype(np.int64)
    shape = tuple(int(v) for v in last - first + 1)
    index = np.stack(np.unravel_index(np.arange(math.prod(shape)), shape), axis=1)
    points = (index + first + 0.5) * eta
    model = PopulationModel(
        points, np.empty((0, m)), float(eta), float(eps), first, shape, slack, tuple(dev),
        float(flow_error), tau,
    )  # fmt: skip
    succ = np.empty((len(points), m), np.int64)
    for p, F in enumerate(flows):
        y = np.asarray(F(points.copy()), float).reshape(points.shape)
        succ[:, p] = np.where(np.all(np.isfinite(y), axis=1), model.index_of(y), -1)
    model.successor = succ
    return model


# ---------------------------------------------------------------- the counting problem
@dataclass(frozen=True, eq=False)
class CountingConstraint:
    """At every step at most ``bound`` subsystems use a pair of ``pairs``.

    ``pairs``: a Boolean array (|Q|, |P|), or one per class of subsystems. :meth:`at_least`
    gives a lower bound."""

    pairs: tuple
    bound: int
    name: str = ""

    def __post_init__(self):
        M = self.pairs if isinstance(self.pairs, (list, tuple)) else (self.pairs,)
        M = tuple(_yes_no(m) for m in M)
        if any(m.ndim != 2 for m in M):
            raise ValueError("pairs must be Boolean arrays (states, inputs)")
        if not 0 <= self.bound < math.inf or int(self.bound) != self.bound:
            raise ValueError("bound must be a whole number >= 0")
        object.__setattr__(self, "pairs", M)
        object.__setattr__(self, "bound", int(self.bound))

    @classmethod
    def at_least(cls, pairs, bound: int, total: int, name: str = "") -> CountingConstraint:
        """At least ``bound`` of all ``total`` subsystems use a pair of ``pairs``: at most
        ``total - bound`` use another one (source, Example 2). With pairs from
        :meth:`PopulationModel.counting_set`, take ``inner=True`` for a plan."""
        M = pairs if isinstance(pairs, (list, tuple)) else (pairs,)
        n, b = int(_whole(total, "total")), int(_whole(bound, "bound"))
        return cls(tuple(~_yes_no(m) for m in M), n - b, name)


@dataclass(eq=False)
class CountingProblem:
    """The counting problem on finite models (source, Problems 1 and 2).

    ``models``: one deterministic finite system per class (a :class:`PopulationModel`, a
    :class:`~ddma.core.DeterministicTransitions`, or an array ``successor`` with ``-1`` for a
    missing pair); a single one may be given without a list. ``initial``: per class the
    number of subsystems in each state, whole numbers, at most 10^12 in all. ``constraints``:
    :class:`CountingConstraint` records whose pairs match the classes.

    ``usable``: per class the pairs that remain when pairs with bound 0 are removed, then the
    states without a pair, and so on (source, Sec. V-D; the largest controlled invariant
    set), restricted to states that can be reached from ``initial``."""

    models: tuple
    initial: tuple
    constraints: tuple
    usable: tuple = field(init=False, repr=False)

    def __post_init__(self):
        single = not isinstance(self.models, (list, tuple))
        models = (self.models,) if single else tuple(self.models)
        initial = (self.initial,) if single else tuple(self.initial)
        self.successor = tuple(self._successor(m) for m in models)
        self.models = models
        if not models:
            raise ValueError("give at least one model")
        self.initial = tuple(_whole(n, "initial") for n in initial)
        if any(np.any(n < 0) for n in self.initial):
            raise ValueError("initial needs whole numbers >= 0")
        if sum(_exact_sum(n) for n in self.initial) > _LARGEST:
            raise ValueError("at most 10^12 subsystems")
        if len(self.initial) != len(models) or any(
            n.shape != (len(S),) for n, S in zip(self.initial, self.successor)
        ):
            raise ValueError("initial needs one number per state, for every class")
        self.constraints = tuple(self.constraints)
        for c in self.constraints:
            if len(c.pairs) != len(models) or any(
                M.shape != S.shape for M, S in zip(c.pairs, self.successor)
            ):
                raise ValueError(f"constraint {c.name!r} does not match the models")
        self.usable = tuple(self._usable(h) for h in range(len(models)))

    @staticmethod
    def _successor(model) -> np.ndarray:
        S = getattr(model, "successor", None)
        if S is None:
            if isinstance(model, np.ndarray):
                S = model
            else:
                S = getattr(as_finite(model), "successor", None)
        if S is None:
            raise TypeError("the counting method needs a deterministic finite model")
        S = _whole(S, "successor")
        if S.ndim != 2 or S.max(initial=-1) >= len(S) or S.min(initial=0) < -1:
            raise ValueError("successor must be (states, inputs) with entries -1 .. |Q| - 1")
        return S

    @property
    def n_classes(self) -> int:
        """Number of classes of subsystems."""
        return len(self.successor)

    @property
    def sizes(self) -> tuple:
        """Number of subsystems per class."""
        return tuple(int(n.sum()) for n in self.initial)

    @property
    def total(self) -> int:
        """Number of subsystems :math:`N`."""
        return sum(self.sizes)

    def _usable(self, h: int) -> np.ndarray:
        S = self.successor[h]
        ok = S >= 0
        for c in self.constraints:
            if c.bound == 0:
                ok &= ~c.pairs[h]
        while True:
            alive = ok.any(axis=1)
            new = ok & alive[np.maximum(S, 0)]
            if np.array_equal(new, ok):
                break
            ok = new
        reach = self.initial[h] > 0
        while True:
            new = reach.copy()
            new[S[ok & reach[:, None]]] = True
            if np.array_equal(new, reach):
                break
            reach = new
        return ok & reach[:, None]

    def lost(self) -> list:
        """Per class the first states from which every infinite run breaks a constraint with
        bound 0 or has no next step (then no controller exists)."""
        return [np.flatnonzero((n > 0) & ~U.any(axis=1)) for n, U in zip(self.initial, self.usable)]


# ---------------------------------------------------------------- cycles
@dataclass(frozen=True)
class Cycle:
    """A cycle of the finite model of class ``cls``: ``inputs[i]`` leads from ``states[i]`` to
    ``states[i + 1]``, the last one back to ``states[0]`` (source, eq. (19))."""

    states: tuple
    inputs: tuple
    cls: int = 0

    def __post_init__(self):
        if len(self.states) == 0 or len(self.states) != len(self.inputs):
            raise ValueError("a cycle needs as many inputs as states, at least one")
        if min(self.states) < 0 or min(self.inputs) < 0 or self.cls < 0:
            raise ValueError("states, inputs and class of a cycle are numbers >= 0")
        for name in ("states", "inputs"):
            object.__setattr__(self, name, tuple(_whole(getattr(self, name), name).tolist()))
        object.__setattr__(self, "cls", int(_whole(self.cls, "cls")))

    def __len__(self) -> int:
        return len(self.states)

    def on(self, pairs: np.ndarray) -> np.ndarray:
        """Which positions of the cycle lie in ``pairs`` (|Q|, |P|)."""
        return np.asarray(pairs)[list(self.states), list(self.inputs)]

    def canonical(self) -> tuple:
        """The same cycle started at its smallest pair (to recognise repeats)."""
        w = list(zip(self.states, self.inputs))
        return (self.cls, min(tuple(w[i:] + w[:i]) for i in range(len(w)) if w[i] == min(w)))


def sample_cycles(
    problem: CountingProblem,
    number: int,
    rng: np.random.Generator,
    *,
    cls: int = 0,
    accept: Callable[[Cycle], bool] | None = None,
    max_length: int | None = None,
    max_tries: int = 100_000,
) -> list:
    """Up to ``number`` different simple cycles found by random walks on the usable pairs
    (the source samples its cycles at random, Sec. VIII). Each walk draws its own preference
    for the inputs, so that the cycles use them in different shares; it stops when it meets
    a state again. ``accept``: keep only cycles for which it returns True (for example
    cycles that visit two regions)."""
    S, U = problem.successor[cls], problem.usable[cls]
    starts = np.flatnonzero(U.any(axis=1))
    found: dict = {}
    if len(starts) == 0:
        return []
    choices: dict = {}
    for _ in range(max_tries):
        if len(found) >= number:
            break
        weight = rng.dirichlet(np.ones(S.shape[1]))
        q = int(rng.choice(starts))
        seen, states, inputs = {}, [], []
        while q not in seen:
            seen[q] = len(states)
            if q not in choices:
                choices[q] = np.flatnonzero(U[q])
            ps = choices[q]
            w = np.cumsum(weight[ps])
            p = int(ps[min(np.searchsorted(w, rng.random() * w[-1], "right"), len(ps) - 1)])
            states.append(q)
            inputs.append(p)
            q = int(S[q, p])
        i = seen[q]
        c = Cycle(tuple(states[i:]), tuple(inputs[i:]), cls)
        if max_length is not None and len(c) > max_length:
            continue
        if accept is not None and not accept(c):
            continue
        found.setdefault(c.canonical(), c)
    return list(found.values())


def simple_cycles(
    problem: CountingProblem, *, cls: int = 0, max_length: int | None = None, limit: int = 100_000
) -> list:
    """Every simple cycle on the usable pairs of a small model (at most ``max_length`` long);
    ValueError when there are more than ``limit``."""
    S, U = problem.successor[cls], problem.usable[cls]
    n = len(S) if max_length is None else max_length
    out = []
    for q0 in np.flatnonzero(U.any(axis=1)):
        stack = [(int(q0), (), ())]  # state, states and inputs so far; only states >= q0
        while stack:
            q, states, inputs = stack.pop()
            for p in np.flatnonzero(U[q]):
                q1 = int(S[q, p])
                if q1 == q0:
                    out.append(Cycle(states + (q,), inputs + (int(p),), cls))
                    if len(out) > limit:
                        raise ValueError(f"more than {limit} simple cycles")
                elif q1 > q0 and q1 != q and q1 not in states and len(states) + 1 < n:
                    stack.append((q1, states + (q,), inputs + (int(p),)))
    return out


def count_on_cycle(on: np.ndarray, a: np.ndarray) -> np.ndarray:
    """How many subsystems are at the positions ``on`` after :math:`s = 0, \\dots, |c| - 1`
    steps when ``a[i]`` start at position :math:`i` (source, Defs. 6 and 7)."""
    on, a = np.asarray(on, bool), np.asarray(a)
    a = a.astype(np.int64) if a.dtype.kind in "biu" else a
    i = np.arange(len(a))
    return np.array([a[(i[on] - s) % len(a)].sum() for s in i], dtype=a.dtype)


def _coprime_groups(lengths) -> list:
    """The different lengths in groups, such that lengths of different groups have no common
    divisor (source, eq. (25))."""
    groups: list = []
    for n in sorted(set(lengths)):
        near = [g for g in groups if any(math.gcd(n, m) > 1 for m in g)]
        groups = [g for g in groups if g not in near] + [sorted({n}.union(*near))]
    return groups


def _suffix_groups(lengths, limit: int) -> list:
    """(period, lengths) of the groups whose largest counts are added: coprime groups when
    their joint period is at most ``limit``, single lengths otherwise (safe but larger;
    source, Remark 2)."""
    out = []
    for g in _coprime_groups(lengths):
        period = math.lcm(*g)
        out += [(period, g)] if period <= limit else [(n, [n]) for n in g]
    return out


# ---------------------------------------------------------------- plans
@dataclass(eq=False)
class CountingPlan:
    """A solution: ``T`` first steps, then cycles for ever (source, Def. 9).

    ``prefix``: per class an array (T, |Q|, |P|) of whole numbers :math:`r_{q,p}(k)`;
    ``cycles`` and ``assignments``: the cycles and the number of subsystems that start at
    each of their positions at step ``T``. :meth:`violations` checks everything in whole
    numbers."""

    problem: CountingProblem
    prefix: tuple
    cycles: tuple
    assignments: tuple

    def __post_init__(self):
        self.prefix = tuple(_whole(r, "prefix") for r in self.prefix)
        self.assignments = tuple(_whole(a, "assignments") for a in self.assignments)
        self.cycles = tuple(self.cycles)
        if len(self.cycles) != len(self.assignments):
            raise ValueError("a plan needs one assignment per cycle")
        keep = [j for j, a in enumerate(self.assignments) if np.any(a != 0)]
        self.cycles = tuple(self.cycles[j] for j in keep)
        self.assignments = tuple(self.assignments[j] for j in keep)

    @property
    def horizon(self) -> int:
        """Number ``T`` of first steps."""
        return len(self.prefix[0])

    def pair_counts(self, k: int, cls: int = 0) -> np.ndarray:
        """:math:`r(k)` of a class (|Q|, |P|), for every step ``k >= 0``."""
        k, cls = operator.index(k), operator.index(cls)
        if k < 0 or not 0 <= cls < self.problem.n_classes:
            raise ValueError("there is no such step or class")
        if k < self.horizon:
            return self.prefix[cls][k].copy()
        r = np.zeros(self.problem.successor[cls].shape, np.int64)
        for c, a in zip(self.cycles, self.assignments):
            if c.cls == cls:
                i = np.arange(len(c))
                np.add.at(
                    r,
                    (list(c.states), list(c.inputs)),
                    a[(i - (k - self.horizon) % len(c)) % len(c)],
                )
        return r

    def counts(self, steps: int) -> np.ndarray:
        """Count of every constraint at the steps ``0 .. steps - 1`` (steps, L)."""
        P, T = self.problem, self.horizon
        out = np.zeros((steps, len(P.constraints)), np.int64)
        for k in range(min(steps, T)):
            for j, con in enumerate(P.constraints):
                out[k, j] = sum(int(r[k][M].sum()) for r, M in zip(self.prefix, con.pairs))
        if steps > T:
            for c, a in zip(self.cycles, self.assignments):
                for j, con in enumerate(P.constraints):
                    v = count_on_cycle(c.on(con.pairs[c.cls]), a)
                    out[T:, j] += v[np.arange(steps - T) % len(c)]
        return out

    def largest_suffix_counts(self) -> list:
        """Per constraint ``(value, exact)``: the largest count once the subsystems are on
        the cycles, over all time. ``exact=False``: only an upper bound, because the joint
        period is too long to go through."""
        groups = _suffix_groups([len(c) for c in self.cycles], _LCM_CHECK)
        exact = len(groups) == len(_coprime_groups([len(c) for c in self.cycles]))
        out = []
        for con in self.problem.constraints:
            value = 0
            for period, lengths in groups:
                v = np.zeros(period, np.int64)
                for n in lengths:
                    w = np.zeros(n, np.int64)
                    for c, a in zip(self.cycles, self.assignments):
                        if len(c) == n:
                            w += count_on_cycle(c.on(con.pairs[c.cls]), a)
                    v += np.tile(w, period // n)
                value += int(v.max())
            out.append((value, exact))
        return out

    def violations(self) -> list:
        """What is wrong with the plan, in words; an empty list proves that it solves the
        counting problem on the finite models for all time (source, Thm. 3). For cycles with a
        very long joint period it can also name a constraint that is only not shown to hold
        (:meth:`largest_suffix_counts`)."""
        P, bad = self.problem, []
        if len(self.prefix) != P.n_classes:
            return ["the plan needs a prefix per class"]
        T, now = self.horizon, [n.copy() for n in P.initial]
        for c in self.cycles:
            shape = P.successor[c.cls].shape if c.cls < P.n_classes else (0, 0)
            if max(c.states) >= shape[0] or max(c.inputs) >= shape[1]:
                return ["a cycle is not a cycle of the model"]
        if any(r.shape != (T,) + S.shape for r, S in zip(self.prefix, P.successor)):
            return ["the prefix has the wrong shape"]
        # exact totals first: with them and without negative numbers no later sum overflows
        if any(x.min(initial=0) < 0 for x in self.prefix + self.assignments):
            return ["a negative number"]
        for h, size in enumerate(P.sizes):
            if any(_exact_sum(self.prefix[h][k]) != size for k in range(T)):
                return [f"class {h}: the first steps do not count every subsystem once"]
            parts = [_exact_sum(a) for c, a in zip(self.cycles, self.assignments) if c.cls == h]
            if sum(parts) != size:
                return [f"class {h}: the cycles do not count every subsystem once"]
        for h, (r, S) in enumerate(zip(self.prefix, P.successor)):
            for k in range(T):
                if np.any(r[k][S < 0] != 0):
                    return [f"step {k}, class {h}: a missing pair"]
                if not np.array_equal(r[k].sum(axis=1), now[h]):
                    return [f"step {k}, class {h}: the inputs do not match the counts"]
                now[h] = np.zeros(len(S), np.int64)
                ok = S >= 0
                np.add.at(now[h], S[ok], r[k][ok])
        on_cycles = [np.zeros(len(S), np.int64) for S in P.successor]
        for c, a in zip(self.cycles, self.assignments):
            S = P.successor[c.cls]
            if a.shape != (len(c),):
                return ["an assignment has the wrong length"]
            if any(
                S[q, p] != c.states[(i + 1) % len(c)]
                for i, (q, p) in enumerate(zip(c.states, c.inputs))
            ):
                return ["a cycle is not a cycle of the model"]
            np.add.at(on_cycles[c.cls], list(c.states), a)
        for h in range(P.n_classes):
            if not np.array_equal(on_cycles[h], now[h]):
                bad.append(f"class {h}: the first steps do not end on the cycles")
        seen = self.counts(T)
        for j, (con, (value, exact)) in enumerate(zip(P.constraints, self.largest_suffix_counts())):
            top = int(seen[:, j].max(initial=0))
            if top > con.bound:
                bad.append(f"constraint {con.name or j}: {top} > {con.bound} in the first steps")
            if value > con.bound:
                note = "" if exact else " (upper bound; the joint period is too long to check)"
                bad.append(f"constraint {con.name or j}: {value} > {con.bound} on the cycles{note}")
        return bad

    def inputs_at(self, k: int, states, cls: int = 0) -> np.ndarray:
        """Inputs for the subsystems of a class whose model states at step ``k`` are
        ``states``, such that :math:`r_{q,p}(k)` of them use each pair (the switching
        protocol of the source, Algorithm 1)."""
        states = _whole(states, "states")
        r = self.pair_counts(k, cls)
        if not np.array_equal(np.bincount(states, minlength=len(r)), r.sum(axis=1)):
            raise ValueError("the states do not match the plan at this step")
        order = np.argsort(states, kind="stable")
        out = np.empty(len(states), np.int64)
        q, p = np.nonzero(r)
        out[order] = np.repeat(p, r[q, p])
        return out

    def schedules(self, cls: int = 0) -> list:
        """An own schedule for every subsystem, which it can follow without communication
        (source, Remark 3): tuples ``(state, first, cycle, position)``, ordered by the first
        state, with ``first`` the inputs of the first ``T`` steps, ``cycle`` a number in
        :attr:`cycles` and ``position`` where it enters it. The list is as long as the class
        has subsystems."""
        S = self.problem.successor[cls]
        start = np.repeat(np.arange(len(S)), self.problem.initial[cls])
        q, first = start, np.empty((len(start), self.horizon), np.int64)
        for k in range(self.horizon):
            first[:, k] = self.inputs_at(k, q, cls)
            q = S[q, first[:, k]]
        places = defaultdict(list)
        for j, (c, a) in enumerate(zip(self.cycles, self.assignments)):
            if c.cls == cls:
                for i, m in enumerate(a):
                    places[c.states[i]] += [(j, i)] * int(m)
        out = []
        for s, f, e in zip(start, first, q):
            j, i = places[int(e)].pop()
            out.append((int(s), f, j, i))
        return out

    def input_at(self, schedule, k: int) -> int:
        """Input at step ``k`` of a subsystem with this schedule (:meth:`schedules`)."""
        _, first, j, i = schedule
        k = operator.index(k)
        if k < 0:
            raise ValueError("there is no such step")
        if k < self.horizon:
            return int(first[k])
        c = self.cycles[j]
        return c.inputs[(i + k - self.horizon) % len(c)]

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of the plan: the counting constraints hold at every sampling
        instant. With :class:`PopulationModel` classes it is about the real subsystems that
        start in the counted cells, when the pairs of every constraint come from
        :meth:`PopulationModel.counting_set` (not checked); otherwise about the finite
        models."""
        bad = self.violations()
        if bad:
            raise ValueError("not a solution: " + "; ".join(bad))
        deps = tuple(m.guarantee for m in self.problem.models if isinstance(m, PopulationModel))
        assumptions = ()
        if deps:
            assumptions = (
                Assumption(
                    "counting_sets",
                    "the pairs of every constraint contain every (q, p) with a real state of "
                    "the counting set within eps of q (PopulationModel.counting_set)",
                    certified=False,
                ),
            )
        return Guarantee(
            SpecificationSatisfied("counting"),
            assumptions=assumptions,
            sources=(Citation(NO20, "Thm. 3" + (", Thm. 1" if deps else "")),),
            results=("R-0163",),
            depends_on=deps,
            note="open-loop plan for the given first states; nothing between sampling instants",
        )


@dataclass(eq=False)
class CountingResult:
    """Answer of :func:`solve_counting`: ``answer`` (``"yes"``, ``"no"``, ``"undecided"``),
    ``plan`` for a yes, ``proof`` for a no (:class:`NoPlanProof`), ``reason`` in words and
    ``size`` (variables, rows) of the program."""

    answer: str
    plan: CountingPlan | None = None
    proof: NoPlanProof | None = None
    reason: str = ""
    size: tuple = (0, 0)
    fractional: tuple | None = field(default=None, repr=False)


# ---------------------------------------------------------------- the integer program
class _Rows:
    """Sparse rows ``lo <= A x <= hi`` collected block by block."""

    def __init__(self):
        self.i, self.j, self.v, self.lo, self.hi, self.n = [], [], [], [], [], 0

    def add(self, rows, cols, values, lo, hi):
        """Rows numbered from 0 within the block."""
        lo = np.atleast_1d(np.asarray(lo, float))
        self.i.append(np.asarray(rows, np.int64).ravel() + self.n)
        self.j.append(np.asarray(cols, np.int64).ravel())
        self.v.append(np.broadcast_to(np.asarray(values, float), self.i[-1].shape))
        self.lo.append(lo)
        self.hi.append(np.broadcast_to(np.asarray(hi, float), lo.shape))
        self.n += len(lo)

    def matrix(self, n_vars):
        from scipy.sparse import coo_array

        i, j, v = (np.concatenate(z) for z in (self.i, self.j, self.v))
        return coo_array((v, (i, j)), shape=(self.n, n_vars)).tocsr()

    def solve(self, n_vars, integrality, options=None, cost=None):
        """A solution with ``x >= 0`` (the cheapest for ``cost``, else any): SciPy's result,
        ``x`` is None when there is none. The
        interior-point method does the linear programs: the simplex method needed more than
        80 s where it takes 5 to 25 s (example of the source with 20,000 subsystems)."""
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp

        A, options = self.matrix(n_vars), options or {}
        cost = np.zeros(n_vars) if cost is None else cost
        lo, hi = np.concatenate(self.lo), np.concatenate(self.hi)
        if np.any(integrality):
            return milp(
                cost, integrality=integrality, bounds=Bounds(0, np.inf),
                constraints=LinearConstraint(A, lo, hi), options=options,
            )  # fmt: skip
        e = lo == hi
        unit = max(1.0, float(np.abs(hi[np.isfinite(hi)]).max(initial=0)) / _LP_SIZE)
        res = linprog(
            cost, A_ub=A[~e], b_ub=hi[~e] / unit, A_eq=A[e], b_eq=lo[e] / unit,
            method="highs-ipm", options=options,
        )  # fmt: skip
        if res.x is not None:
            res.x = res.x * unit
        return res


class _Program:
    """The program (24) of the source, without the variables that must be zero."""

    def __init__(self, problem, horizon, cycles, joint_limit, fixed=None):
        P, T = problem, horizon
        self.problem, self.T, self.cycles = P, T, cycles
        self.fixed = fixed
        self.unreachable = None
        self.blocks = []  # (class, step, states, inputs, first variable)
        n = 0
        ends = [np.zeros(len(S), bool) for S in P.successor]
        for j, c in enumerate(cycles):
            use = np.ones(len(c), bool) if fixed is None else np.asarray(fixed[j]) > 0
            ends[c.cls][np.asarray(c.states)[use]] = True
        for h, (S, U) in enumerate(zip(P.successor, P.usable)):
            ahead = [P.initial[h] > 0]
            for _ in range(T):
                nxt = np.zeros(len(S), bool)
                nxt[S[U & ahead[-1][:, None]]] = True
                ahead.append(nxt)
            back = [ends[h]]
            for _ in range(T):
                back.append((U & back[-1][np.maximum(S, 0)]).any(axis=1))
            back = back[::-1]  # back[k]: a cycle can be reached in T - k steps
            if np.any(ahead[0] & ~back[0]):
                self.unreachable = h
                return
            for k in range(T):
                q, p = np.nonzero(U & (ahead[k] & back[k])[:, None] & back[k + 1][np.maximum(S, 0)])
                self.blocks.append((h, k, q, p, n))
                n += len(q)
        self.first_a = []
        if fixed is None:
            for c in cycles:
                self.first_a.append(n)
                n += len(c)
        self.n_whole = n
        R = self.rows = _Rows()
        by = {(h, k): (q, p, f) for h, k, q, p, f in self.blocks}
        for h, S in enumerate(P.successor):
            for k in range(T + 1):
                i, j, v = [], [], []
                rhs = np.zeros(len(S))
                if k < T:
                    q, p, f = by[h, k]
                    i, j, v = [q], [f + np.arange(len(q))], [np.ones(len(q))]
                else:
                    for m, c in enumerate(cycles):
                        if c.cls == h and fixed is None:
                            i.append(np.asarray(c.states))
                            j.append(self.first_a[m] + np.arange(len(c)))
                            v.append(np.ones(len(c)))
                        elif c.cls == h:
                            np.add.at(rhs, list(c.states), -np.asarray(fixed[m], float))
                if k > 0:
                    q, p, f = by[h, k - 1]
                    i.append(S[q, p])
                    j.append(f + np.arange(len(q)))
                    v.append(-np.ones(len(q)))
                else:
                    rhs = P.initial[h].astype(float)
                if not i:
                    continue
                i = np.concatenate(i)
                used = np.unique(np.concatenate([i, np.flatnonzero(rhs)]))
                R.add(np.searchsorted(used, i), np.concatenate(j), np.concatenate(v),
                      rhs[used], rhs[used])  # fmt: skip
        for con in P.constraints:
            if con.bound == 0 or con.bound >= P.total:
                continue
            for k in range(T):
                cols = []
                for h, M in enumerate(con.pairs):
                    q, p, f = by[h, k]
                    cols.append(f + np.flatnonzero(M[q, p]))
                cols = np.concatenate(cols)
                if len(cols):
                    R.add(np.zeros(len(cols), int), cols, 1.0, -np.inf, con.bound)
        if fixed is None:
            n = self._suffix_rows(n, joint_limit)
        self.n_vars = n

    def _suffix_rows(self, n, joint_limit):
        P, R = self.problem, self.rows
        groups = _suffix_groups([len(c) for c in self.cycles], joint_limit)
        for con in P.constraints:
            if con.bound == 0 or con.bound >= P.total:
                continue
            several = len(groups) > 1
            for period, lengths in groups:
                i, j = [], []
                for m, c in enumerate(self.cycles):
                    if len(c) not in lengths:
                        continue
                    on = np.flatnonzero(c.on(con.pairs[c.cls]))
                    if len(on) == 0:
                        continue
                    s = np.arange(period)
                    i.append(np.repeat(s, len(on)))
                    j.append(self.first_a[m] + ((on[None, :] - s[:, None]) % len(c)).ravel())
                i = np.concatenate(i) if i else np.empty(0, int)
                j = np.concatenate(j) if j else np.empty(0, int)
                v = np.ones(len(j))
                if several:  # count(s) <= the group's own variable
                    i = np.concatenate([i, np.arange(period)])
                    j = np.concatenate([j, np.full(period, n)])
                    v = np.concatenate([v, -np.ones(period)])
                    n += 1
                if len(j):
                    R.add(i, j, v, np.full(period, -np.inf), 0.0 if several else con.bound)
            if several:
                g = len(groups)
                R.add(np.zeros(g, int), np.arange(n - g, n), 1.0, -np.inf, con.bound)
        return n

    def solve(self, integer, options, weights=None):
        """``weights``: cost of a subsystem on each cycle."""
        whole, cost = np.zeros(self.n_vars), np.zeros(self.n_vars)
        whole[: self.n_whole] = int(integer)
        if weights is not None:
            for f, c, w in zip(self.first_a, self.cycles, weights):
                cost[f : f + len(c)] = w
        return self.rows.solve(self.n_vars, whole, options, cost)

    def read(self, x, whole=True):
        """(prefix, assignments) of a solution vector."""
        kind = np.int64 if whole else float
        x = np.rint(x) if whole else x
        prefix = [np.zeros((self.T,) + S.shape, kind) for S in self.problem.successor]
        for h, k, q, p, f in self.blocks:
            prefix[h][k, q, p] = x[f : f + len(q)]
        if self.fixed is not None:
            return tuple(prefix), tuple(self.fixed)
        a = tuple(x[f : f + len(c)].astype(kind) for f, c in zip(self.first_a, self.cycles))
        return tuple(prefix), a


def solve_counting(
    problem: CountingProblem,
    horizon: int,
    cycles: Sequence[Cycle],
    *,
    method: str = "integer",
    tries: int = 10,
    seed: int = 0,
    joint_limit: int = 5_000,
    time_limit: float | None = None,
    prove_no: bool = True,
) -> CountingResult:
    """Look for a plan with ``horizon`` first steps that ends on the given ``cycles`` (source,
    eq. (24)); needs SciPy.

    ``method``:

    - ``"integer"``: one integer program for everything;
    - ``"select"``: the linear program without the whole numbers, with a random weight on every
      cycle, picks a few of the cycles; then the integer program with these only, up to
      ``tries`` times with new weights from ``seed``. A heuristic of ddma for small numbers of
      subsystems, where the full integer program can take very long;
    - ``"round"``: the linear program without the whole numbers, then the source's rounding of
      the assignments (Sec. VI-C: :func:`round_totals`, :func:`round_assignment`), then an
      integer program for the first steps only. The rounded counts can exceed the bounds by
      :func:`rounding_excess`, so the linear program works with bounds lowered by that much
      first and by less when no plan is found; the result is checked against the true
      bounds.

    ``time_limit``: seconds for every single call of the solver. ``joint_limit``: groups of
    cycle lengths whose joint period is longer are treated length by length, which can only
    lose solutions (source, Remark 2).

    The answer is ``"yes"`` only after :meth:`CountingPlan.violations` found nothing in whole
    numbers, and ``"no"`` only with a :class:`NoPlanProof` (looked for when no plan was found
    and ``prove_no``). A solver that calls the program infeasible gives ``"undecided"``."""
    if method not in ("integer", "select", "round"):
        raise ValueError("method must be 'integer', 'select' or 'round'")
    horizon = operator.index(horizon)
    if horizon < 0 or tries < 1:
        raise ValueError("horizon must be >= 0 and tries >= 1")
    cycles = list(cycles)
    for c in cycles:
        if c.cls >= problem.n_classes:
            raise ValueError("a given cycle has a class that the problem does not have")
        U = problem.usable[c.cls]
        S = problem.successor[c.cls]
        if max(c.states) >= S.shape[0] or max(c.inputs) >= S.shape[1]:
            raise ValueError("a given cycle is not a cycle of the model")
        nxt = c.states[1:] + c.states[:1]
        if any(S[q, p] != r for q, p, r in zip(c.states, c.inputs, nxt)):
            raise ValueError("a given cycle is not a cycle of the model")
        if problem.sizes[c.cls] > 0 and not np.all(c.on(U)):
            raise ValueError(
                "a given cycle uses a pair that a bound of 0 forbids or that no first state "
                "reaches (see CountingProblem.usable)"
            )
    cycles = [c for c in cycles if problem.sizes[c.cls] > 0]
    limits = {} if time_limit is None else {"time_limit": float(time_limit)}

    def no_plan(reason, size=(0, 0)):
        proof = prove_no_plan(problem) if prove_no else None
        if proof is not None:
            return CountingResult("no", proof=proof, reason=proof.reason, size=size)
        return CountingResult("undecided", reason=reason, size=size)

    if problem.total == 0:
        nothing = tuple(np.zeros((horizon,) + S.shape, np.int64) for S in problem.successor)
        return _checked(problem, [], (nothing, ()), (0, 0), None, no_plan)
    if any(len(q) for q in problem.lost()):
        return no_plan("a first state cannot respect the constraints with bound 0")
    if not cycles:
        return no_plan("no cycles given")
    if method == "integer":
        prog = _Program(problem, horizon, cycles, joint_limit)
        if prog.unreachable is not None:
            return no_plan("a first state cannot reach the given cycles within the horizon")
        size = (prog.n_vars, prog.rows.n)
        res = prog.solve(True, limits)
        if res.x is None:
            return no_plan(
                f"no plan found for this horizon and these cycles (solver: {res.message})", size
            )
        return _checked(problem, cycles, prog.read(res.x), size, None, no_plan)
    result = None
    if method == "select":
        prog = _Program(problem, horizon, cycles, joint_limit)
        if prog.unreachable is not None:
            return no_plan("a first state cannot reach the given cycles within the horizon")
        size, rng = (prog.n_vars, prog.rows.n), np.random.default_rng(seed)
        for _ in range(tries):
            res = prog.solve(False, limits, rng.exponential(size=len(cycles)))
            if res.x is None:
                result = (
                    f"no plan found for this horizon and these cycles (solver: {res.message})",
                    size,
                )
                break
            a = prog.read(res.x, whole=False)[1]
            few = [c for c, v in zip(cycles, a) if v.sum() > 1e-6]
            got = solve_counting(
                problem, horizon, few,
                joint_limit=joint_limit, time_limit=time_limit, prove_no=False,
            )  # fmt: skip
            if got.answer == "yes":
                got.size = size
                return got
            result = (got.reason, size)
        return no_plan(*result)
    for share in (1, 4, 16, 0):  # the used cycles are few, so a smaller margin often does
        lowered = _lowered(problem, cycles, share)
        prog = _Program(lowered, horizon, cycles, joint_limit)
        if prog.unreachable is not None:
            return no_plan("a first state cannot reach the given cycles within the horizon")
        size = (prog.n_vars, prog.rows.n)
        res = prog.solve(False, limits)
        if res.x is None:
            result = (
                f"no plan found for this horizon and these cycles (solver: {res.message})",
                size,
            )
            continue
        fractional = prog.read(res.x, whole=False)
        if any(
            size_h > 0 and not sum(v.sum() for c, v in zip(cycles, fractional[1]) if c.cls == h) > 0
            for h, size_h in enumerate(problem.sizes)
        ):
            result = ("the solver's answer leaves out a class", size)
            continue
        a = _round_all(problem, cycles, fractional[1])
        prog = _Program(problem, horizon, cycles, joint_limit, fixed=a)
        if prog.unreachable is not None:
            result = ("the rounded cycles cannot be reached within the horizon", size)
            continue
        if horizon == 0:  # nothing left to choose; the check compares the first states
            found = prog.read(np.empty(0))
        else:
            res = prog.solve(True, limits)
            found = None if res.x is None else prog.read(res.x)
        if found is None:
            result = (f"no first steps to the rounded cycles (solver: {res.message})", size)
            continue
        got = _checked(
            problem, cycles, found, size, fractional, lambda *why: why
        )  # fmt: skip
        if isinstance(got, CountingResult):
            return got
        result = got
    return no_plan(*result)


def _lowered(problem, cycles, share: int):
    """The problem with every bound lowered by ``rounding_excess / share`` (0: not lowered)."""
    if share == 0:
        return problem
    cons = []
    for con in problem.constraints:
        e = -(-rounding_excess(cycles, con) // share)
        b = con.bound - e if con.bound > e else con.bound
        cons.append(CountingConstraint(con.pairs, b, con.name))
    return CountingProblem(problem.successor, problem.initial, cons)


def _checked(problem, cycles, found, size, fractional, no_plan):
    plan = CountingPlan(problem, found[0], tuple(cycles), found[1])
    bad = plan.violations()
    if bad:
        return no_plan("the solver's answer fails the check: " + "; ".join(bad), size)
    return CountingResult("yes", plan=plan, size=size, fractional=fractional,
                          reason="plan checked in whole numbers")  # fmt: skip


# ---------------------------------------------------------------- rounding
def round_totals(totals, size: int) -> np.ndarray:
    """Whole numbers with sum ``size``, each less than 1 from ``totals`` (whose sum is
    ``size``): the largest remainders are rounded up (source, Step 1 of Sec. VI-C)."""
    t = np.maximum(np.asarray(totals, float), 0.0)
    t = t * (size / t.sum()) if t.sum() > 0 else t
    out = np.floor(t).astype(np.int64)
    missing = size - int(out.sum())
    if not 0 <= missing <= len(t):
        raise ValueError("the totals do not add up to size")
    out[np.argsort(-(t - out), kind="stable")[:missing]] += 1
    return out


def round_assignment(number: int, length: int) -> np.ndarray:
    """``number`` subsystems spread as evenly as possible over a cycle of this ``length``:
    :math:`\\lfloor N / I \\rfloor` everywhere and one more at the positions
    :math:`\\lfloor I k / \\kappa \\rfloor`, :math:`k < \\kappa = N \\bmod I` (source,
    eq. (28))."""
    number, length = operator.index(number), operator.index(length)
    base, more = divmod(number, length)
    a = np.full(length, base, np.int64)
    a[[length * k // more for k in range(more)]] += 1
    return a


def rounding_excess(cycles: Sequence[Cycle], constraint: CountingConstraint) -> int:
    """:math:`J + \\sum_j s_j`: by how much the rounded assignments can exceed a bound that
    the fractional ones respect, with :math:`J` the number of cycles and :math:`s_j` the
    number of separate pieces of cycle :math:`j` in the counting set (source, Thm. 7; the
    proof needs a repair, R-0163 item 4)."""
    total = 0
    for c in cycles:
        on = c.on(constraint.pairs[c.cls])
        total += 1 + int(np.sum(on & ~np.roll(on, 1))) + int(on.all())
    return total


def _round_all(problem, cycles, a) -> list:
    out = [None] * len(cycles)
    for h, size in enumerate(problem.sizes):
        js = [j for j, c in enumerate(cycles) if c.cls == h]
        if js:
            for j, n in zip(js, round_totals([a[j].sum() for j in js], size)):
                out[j] = round_assignment(n, len(cycles[j]))
    return out


# ---------------------------------------------------------------- proofs of "no"
@dataclass(eq=False)
class NoPlanProof:
    """A proof that no controller of any kind respects the constraints on the finite models
    from the first states of ``problem`` (R-0163, item 5; ``usable`` holds only pairs that these
    first states can reach).

    ``weights``: whole numbers :math:`y_l \\ge 0`; ``potentials``: per class a whole number
    :math:`v(q)` per state. With :math:`\\lambda_h` the smallest value of
    :math:`\\sum_l y_l 1_{M_l}(q, p) + v(q) - v(\\Delta(q, p))` over the usable pairs of
    class :math:`h`, the sum over a long run shows that the weighted counts are on average at
    least :math:`\\sum_h \\lambda_h N_h`. When this is more than :math:`\\sum_l y_l b_l`, the
    constraints cannot hold for ever. Two simpler proofs: ``lost``, a first state (class,
    state) from which the constraints with bound 0 cannot be respected, and ``crowded``, the
    number of a constraint that is broken at step 0 whatever the inputs are."""

    problem: CountingProblem
    weights: tuple = ()
    potentials: tuple = ()
    lost: tuple | None = None
    crowded: int | None = None

    @property
    def average(self) -> int:
        """:math:`\\sum_h \\lambda_h N_h`, computed in whole numbers."""
        P, total, weights = self.problem, 0, [int(y) for y in self.weights]
        for h, (S, U, size) in enumerate(zip(P.successor, P.usable, P.sizes)):
            if size == 0:
                continue
            v = np.asarray(self.potentials[h], np.int64)
            if max(abs(int(v.max())), abs(int(v.min()))) + sum(weights) >= 2**61:
                raise ValueError("the numbers of the proof are too large")
            q, p = np.nonzero(U)
            value = v[q] - v[S[q, p]]
            for y, con in zip(weights, P.constraints):
                value = value + y * con.pairs[h][q, p].astype(np.int64)
            total += int(value.min()) * size
        return total

    def bound_for(self, constraint: int) -> Fraction:
        """No controller keeps the count of this constraint below or at a bound smaller than
        this for ever while it respects the others (needs a positive weight on it)."""
        y = int(self.weights[constraint])
        if y <= 0:
            raise ValueError("the proof puts no weight on this constraint")
        others = sum(
            int(w) * c.bound
            for j, (w, c) in enumerate(zip(self.weights, self.problem.constraints))
            if j != constraint
        )
        return Fraction(self.average - others, y)

    def check(self) -> bool:
        """Whether the numbers prove it (whole-number arithmetic; the removal of pairs with
        bound 0 is computed again)."""
        P = CountingProblem(self.problem.successor, self.problem.initial, self.problem.constraints)
        if self.lost is not None:
            h, q = self.lost
            return bool(P.initial[h][q] > 0 and not P.usable[h][q].any())
        if self.crowded is not None:
            return _forced(P, self.crowded) > P.constraints[self.crowded].bound
        if any(not 0 <= y < math.inf or int(y) != y for y in self.weights):
            return False
        if any(len(q) for q in P.lost()):
            return False
        limit = sum(int(y) * c.bound for y, c in zip(self.weights, P.constraints))
        return NoPlanProof(P, self.weights, self.potentials).average > limit

    @property
    def reason(self) -> str:
        """The proof in one sentence."""
        if self.lost is not None:
            return (
                f"from state {self.lost[1]} of class {self.lost[0]} every run breaks a "
                "constraint with bound 0 or ends"
            )
        if self.crowded is not None:
            c = self.problem.constraints[self.crowded]
            return (
                f"at step 0 at least {_forced(self.problem, self.crowded)} subsystems count "
                f"for constraint {c.name or self.crowded}, whose bound is {c.bound}"
            )
        used = [
            c.name or str(j)
            for j, (y, c) in enumerate(zip(self.weights, self.problem.constraints))
            if y > 0
        ]
        return "on average over time the counts must exceed the bounds of: " + ", ".join(used)


def _forced(problem, constraint: int) -> int:
    """Subsystems that count for the constraint at step 0 with every usable input."""
    con = problem.constraints[constraint]
    return sum(
        int(n[(M | ~U).all(axis=1)].sum())
        for n, M, U in zip(problem.initial, con.pairs, problem.usable)
    )


def _average_program(problem, target):
    """Smallest excess of the constraints over all average behaviours, as shares of N;
    returns (weights, potentials) in floating point, or None. ``target``: None (every
    constraint may be exceeded by the same amount) or the one constraint to minimise."""
    P, N = problem, problem.total
    R, n, blocks = _Rows(), 0, []
    for U in P.usable:
        q, p = np.nonzero(U)
        blocks.append((q, p, n))
        n += len(q)
    over = n  # the last two variables: excess = x[over] - x[over + 1]
    kinds = []
    for S, size, (q, p, f) in zip(P.successor, P.sizes, blocks):
        kinds.append(R.n)
        k = f + np.arange(len(q))
        if len(k):
            R.add(np.r_[q, S[q, p]], np.r_[k, k], np.r_[np.ones(len(k)), -np.ones(len(k))],
                  np.zeros(len(S)), 0.0)  # fmt: skip
            R.add(np.zeros(len(k), int), k, 1.0, size / N, size / N)
        else:
            R.add([], [], [], np.zeros(len(S) + 1), 0.0)
    first = R.n
    for j, con in enumerate(P.constraints):
        cols = np.concatenate(
            [f + np.flatnonzero(M[q, p]) for M, (q, p, f) in zip(con.pairs, blocks)]
        )
        give = 1.0 if target is None or target == j else 0.0
        R.add(np.zeros(len(cols) + 2, int), np.r_[cols, over, over + 1],
              np.r_[np.ones(len(cols)), -give, give], -np.inf,
              min(con.bound, 2 * N) / N)  # 2 N: finite, but never tight  # fmt: skip
    from scipy.optimize import linprog

    A = R.matrix(n + 2)
    cost = np.zeros(n + 2)
    cost[over], cost[over + 1] = 1.0, -1.0
    lo, hi = np.concatenate(R.lo), np.concatenate(R.hi)
    res = linprog(
        cost, A_ub=A[first:], b_ub=hi[first:], A_eq=A[:first], b_eq=lo[:first],
        bounds=(0, None), method="highs",
    )  # fmt: skip
    if res.x is None or getattr(res, "ineqlin", None) is None:
        return None
    y = np.maximum(-np.asarray(res.ineqlin.marginals), 0.0)
    eq = np.asarray(res.eqlin.marginals)
    v = [eq[i : i + len(S)] for i, S in zip(kinds, P.successor)]
    return y, v


def _best_proof(problem, target, scale=2**30):
    """The proof with whole numbers next to the solver's, or None when there is none."""
    got = _average_program(problem, target)
    if got is None or not (np.all(np.isfinite(got[0])) and got[0].sum() > 0):
        return None
    y = tuple(int(t) for t in np.rint(got[0] * scale))
    proofs = [
        NoPlanProof(problem, y, tuple(np.rint(sign * v * scale).astype(np.int64) for v in got[1]))
        for sign in (1, -1)
    ]
    return max(proofs, key=lambda c: c.average)


def prove_no_plan(problem: CountingProblem) -> NoPlanProof | None:
    """A checked proof that no controller of any kind respects the constraints for ever, or
    None when none was found (which proves nothing); needs SciPy.

    It looks at the first step and at averages over time only. It cannot see that whole
    subsystems cannot be split, nor that a graph with a period keeps groups of subsystems
    apart, so a problem without a solution can stay undecided."""
    for h, q in enumerate(problem.lost()):
        if len(q):
            return NoPlanProof(problem, lost=(h, int(q[0])))
    if problem.total == 0 or not problem.constraints:
        return None
    for j, con in enumerate(problem.constraints):
        if _forced(problem, j) > con.bound:
            return NoPlanProof(problem, crowded=j)
    proof = _best_proof(problem, None)
    return proof if proof is not None and proof.check() else None


def least_bound(problem: CountingProblem, constraint: int) -> tuple:
    """``(b, proof)``: every controller that respects the other constraints for ever exceeds
    ``b - 1`` subsystems in this one at some step, so no bound below ``b`` can be asked for.
    The bound given in the constraint does not matter unless it is 0 (pairs are then
    removed). ``(0, None)`` when nothing was found or there are no subsystems."""
    constraint = operator.index(constraint)
    if not 0 <= constraint < len(problem.constraints):
        raise ValueError("there is no constraint with this number")
    if problem.total == 0:
        return 0, None
    if any(len(q) for q in problem.lost()):
        raise ValueError("a first state cannot respect the constraints with bound 0")
    proof = _best_proof(problem, constraint)
    if proof is None or proof.weights[constraint] <= 0:
        return 0, None
    return max(0, math.ceil(proof.bound_for(constraint))), proof
