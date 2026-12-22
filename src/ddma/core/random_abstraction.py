"""Finite models of a system with random noise, and what they prove about it (roadmap M4;
theory page ``R-0096``).

:class:`~ddma.core.StochasticSystem` has random noise beside a worst-case disturbance;
:class:`~ddma.core.StochasticTransitions` has a set :math:`\\Gamma(q, p)` of distributions per
state and input. This module relates the two:

- :class:`FiniteStochasticSystem` is the system record of a finite model;
- :class:`CellOrOutside` relates a state to its cell, and every state outside the grid to one
  extra abstract state;
- the relation kind ``"probabilistic_alternating_simulation"`` (`badings2025probabilistic`,
  Def. 7, with several inputs per abstract input as in `riccardi2026temporal`,
  Def. 5) asks that for every related pair, every enabled abstract input, every concrete
  input that answers it and every disturbance, the law of the next cell lies
  in :math:`\\Gamma(q, p)`;
- :func:`interval_abstraction` builds such a model from the landing probabilities of a system;
- :func:`probability_bounds` bounds the probability of staying in a set, or of reaching one,
  within :math:`N` steps: ``lower`` holds for the controller it returns, ``upper`` for every
  controller whose inputs answer an abstract input.

The kind is not the one of `devonport2021symbolic` (``"pac_alternating_simulation"``), which
speaks of deterministic systems and holds for most states of a cell.

The bounds are stated for goals with a finite number of steps. Badings and Abate state the
transfer for every event with adversaries that see only the current step and state; for
events that depend on more of the past that needs adversaries with memory (``R-0096``,
item 3), so ddma does not claim it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .abstractions import Abstraction, Method
from .capability import has, register_capability
from .falsify import Counterexample, Game, _concrete_inputs, _subset
from .finite_stochastic import (
    IntervalTransitions,
    MarkovTransitions,
    StochasticTransitions,
)
from .guarantees import Citation, Guarantee, RelationHolds, ValueBounds
from .labels import box_tests
from .noise import BoxProbability
from .partitions import FinitePointPartition
from .rectangular import RectangularPartition
from .refinement import _pick_point
from .relations import (
    CellInputs,
    Distance,
    Equal,
    Precision,
    Relation,
    RelationError,
    _covers,
    _generic_check,
    _is_random,
    _partition_shape,
    _single_valued,
    functional_image,
)
from .sets import Box, EmptySet, FiniteSet, IndexSet, Sampleable, UnionSet, same_set
from .stochastic import LandingProbability, LandingRanges
from .systems import _SignatureMixin, with_output
from .timedomain import DiscreteTime

__all__ = [
    "CellOrOutside",
    "FiniteStochasticDynamics",
    "FiniteStochasticSystem",
    "ProbabilityBounds",
    "RefinedPolicy",
    "interval_abstraction",
    "probability_bounds",
]

KIND = "probabilistic_alternating_simulation"
APPROXIMATE = "stochastic_simulation"
_BADINGS = "badings2025probabilistic"
_HAESAERT = "haesaert2017verification"
_RESULT = "R-0096"


@register_capability
@runtime_checkable
class FiniteStochasticDynamics(Protocol):
    """Capability: a finite model with a set of distributions per state and input."""

    def stochastic_transitions(self) -> StochasticTransitions:
        """The model."""
        ...


@dataclass(frozen=True, eq=False)
class FiniteStochasticSystem(_SignatureMixin):
    """The system record of a finite random model: ``model`` is a
    :class:`~ddma.core.StochasticTransitions`; states and inputs are its numbers. It does not
    offer :class:`~ddma.core.FiniteDynamics`: methods for worst-case systems would read it
    without its probabilities (ask ``model.support()`` for that reading)."""

    model: StochasticTransitions = None
    state_space: Any = None
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Any = None
    name: str = "M_a"

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: a finite random model."""
        return (FiniteStochasticDynamics,)

    def __post_init__(self):
        if not isinstance(self.model, StochasticTransitions):
            raise TypeError("model must be a StochasticTransitions")
        for name, n in (("state_space", self.model.n_states), ("input_space", self.model.n_inputs)):
            if getattr(self, name) is None:
                object.__setattr__(self, name, IndexSet(n))
        super().__post_init__()

    def stochastic_transitions(self) -> StochasticTransitions:
        """The model."""
        return self.model

    def enabled(self, q) -> np.ndarray:
        """The enabled inputs at state ``q``."""
        return np.flatnonzero(self.model.enabled_mask[int(q)])

    def to_dict(self) -> dict:
        """Plain-data form; the model by its class name."""
        return {**self._signature_dict(), "model": type(self.model).__name__}


@dataclass(frozen=True, eq=False)
class CellOrOutside:
    """:math:`q(x)` is the cell of :math:`x` in ``partition``, or the extra state
    ``partition.n_cells`` when no cell contains :math:`x`. Functional and defined everywhere, as
    a random successor may land outside every grid."""

    partition: Any
    name: str = field(default="cell_or_outside", init=False)

    @property
    def outside(self) -> int:
        """The abstract state of the points outside the partition."""
        return int(self.partition.n_cells)

    def abstract_state(self, x_c):
        """The abstract state of each row of ``x_c`` (an int for one point)."""
        x = np.asarray(x_c, dtype=float)
        X = np.atleast_2d(x)
        q = np.full(X.shape[0], self.outside, dtype=np.intp)
        inside = _covers(self.partition, X)
        if inside.any():
            q[inside] = np.asarray(self.partition.index_of(X[inside])).reshape(-1)
        return int(q[0]) if x.ndim <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c`` (of every row)."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form; the partition by its shape."""
        return {"type": "witness", "name": self.name, "shape": _partition_shape(self.partition)}


# ------------------------------------------------------------------ the relation kind


def _check_random_kind(concrete, abstract, relation: Relation) -> None:
    """What both random kinds ask: the abstraction on the left and one-sided, a random concrete
    system, a finite random abstraction, a witness."""
    k = relation.kind
    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract" or relation.two_sided:
        raise RelationError(f"a {k} has the abstraction on the left and is one-sided")
    if not _is_random(concrete):
        raise RelationError(f"a {k} needs a concrete system with random successors")
    if not has(abstract, FiniteStochasticDynamics):
        raise RelationError(f"a {k} needs a finite random model (FiniteStochasticSystem)")
    if relation.witness is None:
        raise RelationError(f"a {k} needs its witness")
    if getattr(concrete, "measurement_noise", None) is not None:
        raise RelationError(
            f"a {k} refines controllers that see the exact state; the system has measurement noise"
        )


def _check_probabilistic(concrete, abstract, relation: Relation) -> None:
    """Probabilistic alternating simulation ([badings2025probabilistic], Def. 7): the side
    conditions that do not depend on the dynamics.

    - The abstraction is on the left, and the relation is one-sided and exact.
    - Related states have equal outputs, and each concrete state is related to one abstract state
      (the source's assumption that :math:`R` is single-valued, stated with Def. 7).
    - The concrete system is random and the abstraction is a finite random model.

    That the law of the next abstract state lies in :math:`\\Gamma(q, p)` is what the relation's
    guarantee asserts; :func:`ddma.core.check_relation` tests it at points."""
    _check_random_kind(concrete, abstract, relation)
    if not isinstance(relation.output_match, Equal):
        raise RelationError(f"a {KIND} compares outputs by Equal (Badings and Abate, Def. 7)")
    if not _single_valued(relation.witness):
        raise RelationError(
            f"a {KIND} relates each state to one abstract state: give a functional witness "
            "(e.g. CellOrOutside)"
        )


def _cell_targets(X: RectangularPartition):
    """``(lo, hi, inner_hi)`` of every cell and, last, of the whole grid: the closed box of a
    cell contains it, and the box up to ``inner_hi`` lies in it (cells are half-open, except at
    the upper end of the grid)."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    inner = np.where(hi < X.hi, np.maximum(np.nextafter(hi, -np.inf), lo), hi)
    return np.vstack([lo, X.lo]), np.vstack([hi, X.hi]), np.vstack([inner, X.hi])


def next_state_law(system, witness, x, u, w=None) -> np.ndarray:
    """The law of the abstract state after one step from the point ``x`` under ``u`` and ``w``,
    for a functional ``witness``: from the landing probabilities of the cells
    (:class:`CellOrOutside` on a grid), or from the row of a finite concrete model with one
    distribution per pair."""
    if has(system, FiniteStochasticDynamics):
        model = system.stochastic_transitions()
        if not isinstance(model, MarkovTransitions):
            raise TypeError("the concrete model has a set of distributions, not one law")
        row = model.row(int(np.ravel(x)[0]) * model.n_inputs + int(np.ravel(u)[0]))
        at = np.flatnonzero(row)
        return np.bincount([int(witness.abstract_state(s)) for s in at], row[at])
    X = getattr(witness, "partition", None)
    if not isinstance(witness, CellOrOutside) or not isinstance(X, RectangularPartition):
        raise TypeError("landing probabilities need a CellOrOutside witness on a grid")
    if not has(system, LandingProbability):
        raise TypeError(
            "the law of the next cell is not known at a point: the system offers no "
            "LandingProbability (noise known from samples, or no AffineNoise form)"
        )
    lo, _, inner = _cell_targets(X)
    p = np.array(system.landing_probability(np.ravel(x), np.ravel(u), (lo, inner), w), float)
    p[-1] = max(1.0 - p[-1], 0.0)
    return p


def _disturbances(system, rng, k: int) -> list:
    """The corners of a small disturbance box and ``k`` random disturbances, or ``[None]``."""
    if not getattr(system, "n_w", 0):
        return [None]
    support = getattr(system.disturbance, "support", None)
    if not has(support, Sampleable):
        raise TypeError("the disturbance set cannot be sampled")
    out = list(support.sample(rng, k))
    if isinstance(support, Box) and support.dim <= 4:
        out += [np.array(c) for c in itertools.product(*zip(support.lo, support.hi))]
    return out


def _moves_probabilistic(game: Game, x, x_a) -> None:
    """The move condition at one state: for each enabled abstract input, answering input and
    disturbance, the law of the next cell must lie in :math:`\\Gamma(q, p)`."""
    r, conc, abst = game.relation, game.abstraction.concrete, game.abstraction.abstract
    model = abst.stochastic_transitions()
    for p in _subset(abst.enabled(x_a), game.abstract_inputs, game.rng):
        answer = r.interface.concrete_inputs(x, x_a, p)
        if answer is None:
            game.violate(Counterexample("not_enabled", x, x_a, p))
            continue
        for u in _concrete_inputs(answer, game.concrete_inputs, game.rng):
            for w in _disturbances(conc, game.rng, game.successors):
                law = next_state_law(conc, r.witness, x, u, w)
                law = np.append(law, np.zeros(max(model.n_states - law.size, 0)))
                game.report.n_moves += 1
                if not model.contains(int(x_a) * model.n_inputs + int(p), law):
                    game.violate(Counterexample("distribution", x, x_a, p, u))


# ------------------------------------------------------------------ building a model


def _grid(X) -> RectangularPartition:
    if not isinstance(X, RectangularPartition):
        raise TypeError("the state partition must be a RectangularPartition")
    return X


def _landing_rows(system, X, U, enabled, betas, chunk: int):
    """Per block of pairs ``(pairs, lo, hi)``: bounds of the probability of each cell and, last,
    of the outside, over all states of the cell, inputs of the input cell and disturbances."""
    t_lo, t_hi, t_inner = _cell_targets(X)
    pairs = np.flatnonzero(enabled)
    step = max(1, int(chunk) // t_lo.shape[0])
    for at in range(0, pairs.size, step):
        k = pairs[at : at + step]
        boxes = (*X.cell_boxes(k // U.n_cells), *U.cell_boxes(k % U.n_cells))
        lo = np.array(system.landing_range(*boxes, (t_lo, t_inner), beta=betas).lo)
        hi = np.array(system.landing_range(*boxes, (t_lo, t_hi), beta=betas).hi)
        # the grid is one box, so leaving it is the complement of landing in it
        lo[:, -1], hi[:, -1] = 1.0 - hi[:, -1], 1.0 - lo[:, -1]
        yield k, np.clip(lo, 0.0, 1.0), np.clip(np.maximum(lo, hi), 0.0, 1.0)


def _enabled(enabled, X, U) -> np.ndarray:
    if enabled is None:
        return np.ones((X.n_cells, U.n_cells), bool)
    enabled = np.asarray(enabled, bool)
    if enabled.shape != (X.n_cells, U.n_cells):
        raise ValueError(f"enabled must have the shape ({X.n_cells}, {U.n_cells})")
    return enabled


def _record(system, X, U, kind, model, precision, guarantee, method) -> Abstraction:
    """The abstraction record of a finite model on the cells of ``X`` and one extra state."""
    witness = CellOrOutside(X)
    labels = IndexSet(X.n_cells + 1)
    relation = Relation(kind, "abstract", Equal(), precision, witness, CellInputs(U))
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee(relation),),
        method,
    )


def interval_abstraction(
    system, X: RectangularPartition, U, *, enabled=None, alpha: float | None = None,
    chunk: int = 2_000_000,
) -> Abstraction:  # fmt: skip
    """A finite model of a random system with a lower and an upper bound on the probability of
    each next cell, and the relation that carries its bounds over to the system.

    - ``system``: a :class:`~ddma.core.StochasticSystem` that offers
      :class:`~ddma.core.LandingRanges`;
    - ``X``: the grid of the states; ``U``: the partition of the inputs (cells, or a
      :class:`~ddma.core.FinitePointPartition` of input values). Every input of a cell answers
      it, so the bounds hold for all of them;
    - ``enabled`` (cells, inputs): which inputs may be used in which cell (default: all);
    - ``alpha``: for noise known only from samples, the probability over the samples that some
      bound of the model fails. It is split evenly over all bounds (union bound), and the
      guarantee has the confidence :math:`1 - \\alpha`. ``X``, ``U`` and ``enabled`` must be
      chosen without looking at the samples;
    - ``chunk``: how many (pair, cell) entries are computed at once.

    The model has the states :math:`0, \\dots, K - 1` for the cells and :math:`K` for everything
    outside the grid. In that state one input is enabled and every distribution is allowed: the
    run may come back, so nothing is assumed about it. The bounds come from
    :meth:`~ddma.core.StochasticSystem.landing_range` in double precision without outward
    rounding (``R-0090``). Intervals per cell are the bounds of `lahijanian2015formal` and
    `skovbekk2025formal`; the relation is checked in ``R-0096``, item 4."""
    X, enabled = _grid(X), _enabled(enabled, X, U)
    if not has(system, LandingRanges):
        raise TypeError("the system must offer LandingRanges (StochasticSystem.from_nominal)")
    K, P = X.n_cells, U.n_cells
    beta = None
    if has(system.law, BoxProbability):
        if alpha is not None:
            raise ValueError("alpha is for noise known from samples; this law is known")
    elif alpha is None or not 0.0 < alpha < 1.0:
        raise ValueError("noise known from samples needs alpha between 0 and 1")
    else:
        beta = alpha / (2 * (K + 1) * max(int(enabled.sum()), 1))
    count, idx, lower, upper = np.zeros((K + 1) * P, np.int64), [], [], []
    for pairs, lo, hi in _landing_rows(system, X, U, enabled, beta, chunk):
        row, col = np.nonzero(hi)
        count[pairs] = np.bincount(row, minlength=pairs.size)
        idx.append(col)
        lower.append(lo[row, col])
        upper.append(hi[row, col])
    count[K * P] = K + 1
    idx.append(np.arange(K + 1))
    lower.append(np.zeros(K + 1))
    upper.append(np.ones(K + 1))
    model = IntervalTransitions(
        P, np.append(0, np.cumsum(count)), *map(np.concatenate, (idx, lower, upper))
    )

    def guarantee(relation):
        return Guarantee(
            RelationHolds(relation),
            confidence=1.0 if beta is None else 1.0 - alpha,
            sources=(Citation(_BADINGS, "Def. 7"),),
            results=(_RESULT, "R-0090"),
            note="noise independent over time; the confidence is about the samples of the noise "
            "and is not multiplied with any probability",
        )

    method = Method("ddma.core.interval_abstraction", parameters={"alpha": alpha})
    return _record(system, X, U, KIND, model, Precision(), guarantee, method)


# ------------------------------------------------------------------ bounds and controller


@dataclass(frozen=True, eq=False)
class RefinedPolicy:
    """The controller for the concrete system that applies, at step ``t`` in state ``x``, an
    input that answers ``policy[t, q(x)]``. ``guarantee`` is that of the bounds it comes
    from."""

    policy: np.ndarray
    abstraction: Abstraction
    guarantee: Guarantee

    def choose(self, x, t: int, pick: str = "center", rng=None):
        """The input at state ``x`` and step ``t``, or None when none is needed (the goal is
        decided) or none is known (``R-0096``: any input of the answer keeps the bound)."""
        r = self.abstraction.relation
        q = functional_image(r.witness, x)
        p = -1 if q is None else int(self.policy[t, q])
        if p < 0:
            return None
        return np.atleast_1d(_pick_point(r.interface.concrete_inputs(x, q, p), pick, rng))

    def closed_loop(self, x0, rng, disturbance=None, pick: str = "center"):
        """One simulated run ``(states, inputs)`` from ``x0``: until the horizon, or until no
        input is given. ``disturbance(t, x, u)`` gives the disturbance of a step."""
        xs, us = [np.asarray(x0, float).ravel()], []
        for t in range(self.policy.shape[0]):
            u = self.choose(xs[-1], t, pick, rng)
            if u is None:
                break
            w = None if disturbance is None else disturbance(t, xs[-1], u)
            xs.append(np.ravel(self.abstraction.concrete.sample_step(rng, xs[-1], u, w)))
            us.append(u)
        return np.array(xs), np.array(us)


@dataclass(frozen=True, eq=False)
class ProbabilityBounds:
    """What :func:`probability_bounds` returns, per abstract state (the last one is the
    outside of the grid).

    - ``lower``: from every state of the cell, ``controller`` succeeds with at least this
      probability, whatever the disturbance does;
    - ``upper``: no controller of the class named in ``guarantee.claim.conditions`` succeeds
      with a larger probability, for any disturbance;
    - ``controller``: a :class:`RefinedPolicy`; ``guarantee``: a
      :class:`~ddma.core.ValueBounds` claim that depends on the relation's guarantee.
    """

    lower: np.ndarray
    upper: np.ndarray
    controller: RefinedPolicy
    guarantee: Guarantee
    horizon: int

    def at(self, x) -> tuple:
        """``(lower, upper)`` at the state ``x`` (or at each row of ``x``)."""
        q = self.controller.abstraction.relation.witness.abstract_state(x)
        return self.lower[q], self.upper[q]


def _steps(horizon) -> int:
    """A number of steps, or ValueError."""
    if horizon is None or not np.isfinite(horizon) or horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer (a goal with a time limit)")
    return int(horizon)


def _inside_box(A, lo, hi) -> bool:
    """Whether the set ``A`` surely lies in the box; False in doubt."""
    if isinstance(A, EmptySet):
        return True
    if isinstance(A, Box):
        return bool(np.all(A.lo >= lo) and np.all(A.hi <= hi))
    if isinstance(A, FiniteSet):
        return bool(np.all(A.points >= lo) and np.all(A.points <= hi))
    if isinstance(A, UnionSet):
        return all(_inside_box(m, lo, hi) for m in A.members)
    return False


def _masks(abstraction, A) -> tuple:
    """``(inside, meeting)`` per abstract state: whether every (some) concrete state related to
    it lies in ``A``; False (True) in doubt. A mask over the abstract states is taken as it
    is."""
    r, abst = abstraction.relation, abstraction.abstract
    n = abst.stochastic_transitions().n_states
    if isinstance(A, np.ndarray):
        mask = np.asarray(A)
        if mask.dtype != bool or mask.shape != (n,):
            raise ValueError(f"a mask must hold {n} booleans, one per abstract state")
        return mask, mask
    if isinstance(r.output_match, Distance):
        eps = np.asarray(r.precision.epsilon, float)
        if getattr(r.output_match.metric, "name", "") != "norm":
            raise NotImplementedError("sets need a norm as the distance of the outputs")
        y = np.atleast_2d(np.asarray([abst.output(q) for q in range(n)], float))
        # a ball of any p-norm lies in the box of the same radius
        return box_tests(A, y - eps, y + eps)
    X = getattr(r.witness, "partition", None)
    if not isinstance(r.witness, CellOrOutside) or not isinstance(X, RectangularPartition):
        raise TypeError("sets need a CellOrOutside witness on a grid; give masks instead")
    inside, meeting = box_tests(A, *X.cell_boxes(np.arange(X.n_cells)))
    return np.append(inside, False), np.append(meeting, not _inside_box(A, X.lo, X.hi))


def _covers_inputs(abstraction) -> bool:
    """Whether every input of the concrete system answers an enabled input in every state; in the
    outside state of :class:`CellOrOutside` one enabled input with every distribution is enough."""
    U = getattr(abstraction.relation.interface, "partition", None)
    space = abstraction.concrete.input_space
    model = abstraction.abstract.stochastic_transitions()
    if not isinstance(abstraction.relation.interface, CellInputs):
        return False
    if isinstance(U, FinitePointPartition):
        same = isinstance(space, FiniteSet) and same_set(U.set, space)
    else:
        same = isinstance(space, Box) and _inside_box(space, U.lo, U.hi)
    full = model.enabled_mask.all(axis=1)
    if isinstance(abstraction.relation.witness, CellOrOutside):
        full = np.delete(full, abstraction.relation.witness.outside)
    return bool(same and np.all(full))


def probability_bounds(
    abstraction: Abstraction, horizon: int, *, safe=None, target=None, avoid=None,
    specification: str = "",
) -> ProbabilityBounds:  # fmt: skip
    """Bounds on the probability of a goal within ``horizon`` steps for the concrete system of
    ``abstraction``, and the controller that reaches the lower one.

    With ``safe`` alone the goal is :math:`x_0, \\dots, x_N \\in S`. With ``target`` it is: some
    :math:`x_k \\in T`, :math:`k \\le N`, with :math:`x_0, \\dots, x_k` outside ``avoid`` and, if
    given, inside ``safe``. Each is a set of concrete states (outputs, when the relation compares
    outputs by a distance), or a mask over the abstract states that says exactly which ones
    belong to it. A cell that only partly lies in a set counts against the lower and for the
    upper bound.

    The relation may be a ``probabilistic_alternating_simulation`` (``R-0096``, item 2) or a
    ``stochastic_simulation`` with precision :math:`(\\varepsilon, \\delta)`; the second moves
    both bounds by :math:`1 - (1 - \\delta)^N` and shrinks and grows the sets by
    :math:`\\varepsilon` (item 6; `haesaert2017verification`, Thm. 3).

    ``upper`` holds for controllers whose input answers some abstract input that is enabled in
    the cell of the state. When these are all inputs of the system, the claim says so."""
    r = abstraction.relation
    if r is None or r.kind not in (KIND, APPROXIMATE):
        raise ValueError(f"probability_bounds needs a {KIND} or a {APPROXIMATE} relation")
    if target is None and (safe is None or avoid is not None):
        raise ValueError("give safe, or target with or without avoid and safe")
    if not _single_valued(r.witness):
        raise NotImplementedError("the controller needs one abstract state per concrete state")
    N, model = _steps(horizon), abstraction.abstract.stochastic_transitions()
    none = np.zeros(model.n_states, bool)
    S_in, S_out = (~none, ~none) if safe is None else _masks(abstraction, safe)
    if target is None:
        low, high = model.safety_probability(S_in, N), model.safety_probability(S_out, N)
    else:
        T_in, T_out = _masks(abstraction, target)
        A_in, A_out = (none, none) if avoid is None else _masks(abstraction, avoid)
        low = model.reach_avoid_probability(T_in, A_out | ~S_in, N)
        high = model.reach_avoid_probability(T_out, A_in | ~S_out, N)
    approximate = r.kind == APPROXIMATE
    gap = 1.0 - (1.0 - r.precision.delta) ** N if approximate else 0.0
    lower, upper = np.maximum(low.lower - gap, 0.0), np.minimum(high.upper + gap, 1.0)
    every = _covers_inputs(abstraction)
    conditions = "upper bound: for " + (
        "every controller"
        if every
        else "controllers whose input at each step answers an abstract input enabled in the cell"
    )
    if not model.enabled_mask.any(axis=1).all():
        conditions += "; a run that reaches a state without an enabled abstract input has failed"
    sources = (
        (Citation(_HAESAERT, "Def. 9, Thm. 3; exponent N and upper bound: R-0096, item 6"),)
        if approximate
        else (Citation(_BADINGS, "Def. 7 (the relation); the bounds: R-0096, item 2"),)
    )
    guarantee = Guarantee(
        ValueBounds(
            specification or ("safety" if target is None else "reach-avoid"), N, conditions
        ),
        sources=sources,
        depends_on=abstraction.guarantees,
        results=(_RESULT, "R-0089"),
        note="bounds elementary, proved in R-0096; the controller sees the exact state; noise "
        "independent over time; not rounded outward",
    )
    controller = RefinedPolicy(low.policy, abstraction, guarantee)
    return ProbabilityBounds(lower, upper, controller, guarantee, N)


def _refine_policy(controller, abstraction: Abstraction) -> RefinedPolicy:
    """The refinement rule of the two random kinds, called by :func:`ddma.core.refine`."""
    if not isinstance(controller, ProbabilityBounds):
        raise TypeError("a random relation refines the result of probability_bounds")
    if controller.controller.abstraction is not abstraction:
        raise ValueError("the bounds were computed on another abstraction")
    return controller.controller
