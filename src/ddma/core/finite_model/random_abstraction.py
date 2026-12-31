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
- :func:`interval_abstraction` builds such a model from the landing probabilities of a system, on
  a full grid or on boxes of different sizes (:class:`~ddma.core.AdaptiveBoxPartition`);
- :func:`probability_bounds` bounds the probability of staying in a set, or of reaching one,
  within :math:`N` steps or without a time limit: ``lower`` holds for the controller it returns,
  ``upper`` for every controller whose inputs answer an abstract input;
- :class:`RememberingPolicy` is the controller for a relation in which one state is related to
  several abstract states (`haesaert2017verification`, Alg. 3, Thm. 4): it carries the abstract
  state along, drawn so that the two systems stay related as often as the relation promises
  (:class:`CoupledWitness`). The abstract system may itself be continuous, with a finite model of
  its own (``R-0100``).

The kind is not the one of `devonport2021symbolic` (``"pac_alternating_simulation"``), which
speaks of deterministic systems and holds for most states of a cell.

Without a time limit the bounds carry over when the relation has no error per step (``R-0096``,
item 10). Badings and Abate state the transfer for every event with adversaries that see only the
current step and state; for events that depend on more of the past that needs adversaries with
memory (item 3).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..bound.dynamics import PointDynamics
from ..capability import has, register_capability
from ..controller.refinement import _pick_point
from ..geometry.sets import Box, EmptySet, FiniteSet, IndexSet, Sampleable, UnionSet, same_set
from ..goal.labels import box_tests
from ..guarantee.abstractions import Abstraction, Method
from ..guarantee.guarantees import Citation, Guarantee, RelationHolds, ValueBounds
from ..relation.falsify import Counterexample, Game, _concrete_inputs, _subset
from ..relation.goals import Goal, ask_carry_over
from ..relation.relations import (
    CellInputs,
    Distance,
    Equal,
    Precision,
    Relation,
    RelationError,
    SameInput,
    _covers,
    _generic_check,
    _is_random,
    _partition_shape,
    _single_valued,
    functional_image,
)
from ..system.noise import BoxProbability
from ..system.statespace import _LinearOutput
from ..system.stochastic import LandingProbability, LandingRanges
from ..system.systems import _SignatureMixin, identity_output, with_output
from ..system.timedomain import DiscreteTime
from .finite_stochastic import (
    IntervalTransitions,
    StochasticModel,
    StochasticTransitions,
)
from .multiresolution import _box_partition
from .partitions import FinitePointPartition
from .rectangular import RectangularPartition

__all__ = [
    "CellOrOutside",
    "CoupledWitness",
    "FiniteStochasticDynamics",
    "FiniteStochasticModel",
    "FiniteStochasticSystem",
    "ProbabilityBounds",
    "RefinedPolicy",
    "RememberingPolicy",
    "interval_abstraction",
    "probability_bounds",
]

KIND = "probabilistic_alternating_simulation"
APPROXIMATE = "stochastic_simulation"
_BADINGS = "badings2025probabilistic"
_HAESAERT = "haesaert2017verification"
_RESULT = "R-0096"
_MEMORY = "R-0100"
_INTERVAL = "ddma.core.interval_abstraction"


@register_capability
@runtime_checkable
class FiniteStochasticModel(Protocol):
    """Capability: a finite random model whose inputs are of any kind, numbers or vectors."""

    def stochastic_model(self) -> StochasticModel:
        """The model."""
        ...


@register_capability
@runtime_checkable
class FiniteStochasticDynamics(Protocol):
    """Capability: a finite model with a set of distributions per state and *numbered* input. A
    model with input vectors does not offer it, so that methods which run through the inputs
    refuse it (:class:`FiniteStochasticModel`)."""

    def stochastic_transitions(self) -> StochasticTransitions:
        """The model."""
        ...


@dataclass(frozen=True, eq=False)
class FiniteStochasticSystem(_SignatureMixin):
    """The system record of a finite random model: ``model`` is a
    :class:`~ddma.core.StochasticTransitions`; states and inputs are its numbers. Or it is another
    :class:`~ddma.core.StochasticModel`, whose inputs are the vectors of its ``input_set``. It does
    not offer :class:`~ddma.core.FiniteDynamics`: methods for worst-case systems would read it
    without its probabilities (ask ``model.support()`` for that reading)."""

    model: StochasticModel = None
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
        """What :func:`ddma.core.has` reports: a finite random model, and whether its inputs are
        numbered."""
        if isinstance(self.model, StochasticTransitions):
            return (FiniteStochasticModel, FiniteStochasticDynamics)
        return (FiniteStochasticModel,)

    def __post_init__(self):
        if not isinstance(self.model, StochasticModel):
            raise TypeError("model must be a StochasticTransitions or another StochasticModel")
        if self.state_space is None:
            object.__setattr__(self, "state_space", IndexSet(self.model.n_states))
        if self.input_space is None:
            object.__setattr__(self, "input_space", self.model.input_set)
        super().__post_init__()

    def stochastic_model(self) -> StochasticModel:
        """The model."""
        return self.model

    def stochastic_transitions(self) -> StochasticTransitions:
        """The model with numbered inputs; TypeError when its inputs are vectors."""
        if not isinstance(self.model, StochasticTransitions):
            raise TypeError("the inputs of this model are vectors, not numbers: stochastic_model()")
        return self.model

    def enabled(self, q):
        """The numbers of the enabled inputs at state ``q``. For input vectors the set of them, or
        an :class:`~ddma.core.EmptySet`."""
        if isinstance(self.model, StochasticTransitions):
            return np.flatnonzero(self.model.enabled_mask[int(q)])
        can = bool(self.model.can_act[int(q)])
        return self.model.inputs_at(int(q)) if can else EmptySet(int(self.model.input_set.dim))

    def sample_step(self, rng, q, p, w=None) -> int:
        """A random next state; for a model with one distribution per pair. There is no
        disturbance, so ``w`` must be None."""
        if w is not None:
            raise ValueError("a finite stochastic system has no disturbance")
        if not getattr(self.model, "one_law", False):
            raise TypeError("only a model with one distribution per pair can be simulated")
        q, p = int(np.ravel(q)[0]), int(np.ravel(p)[0])
        row = self.model.row(q * self.model.n_inputs + p)
        if not row.any():
            raise ValueError(f"input {p} is not enabled in state {q}")
        return int(rng.choice(row.size, p=row / row.sum()))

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


@register_capability
@runtime_checkable
class CoupledWitness(Protocol):
    """Capability of a witness: a relation :math:`R` between two random systems together with the
    joint law :math:`W(\\cdot \\mid u_a, x_a, x)` of the two next states
    (`haesaert2017verification`, Defs. 8, 9), read as the law of the abstract one given the
    concrete one (Alg. 3, line 8). A controller that remembers the abstract state needs it."""

    def contains(self, x_c, x_a) -> bool:
        """True when the two states are related."""
        ...

    def first_abstract_state(self, x_c):
        """The abstract state a run from ``x_c`` starts with, or None when there is none that is
        related to ``x_c``."""
        ...

    def next_abstract_state(self, rng, x_next, x_c, x_a, u_a, u_c):
        """A draw from :math:`W(dx_a^+ \\mid x^+, u_a, x_a, x)`. Over the concrete noise and this
        draw, the abstract next state has the law of the abstract system under ``u_a``, and it is
        related to ``x_next`` with probability at least :math:`1 - \\delta`."""
        ...


# ------------------------------------------------------------------ the relation kind


def _one_law(system) -> bool:
    """Whether the system has one law of the next state per state and input: random successors or
    a single successor, and no worst-case disturbance. A finite model with input vectors holds
    sets of distributions."""
    if has(system, FiniteStochasticModel) and not has(system, FiniteStochasticDynamics):
        return False
    return (_is_random(system) or has(system, PointDynamics)) and not (
        getattr(system, "n_w", 0) or getattr(system, "disturbance", None) is not None
    )


def _check_random_kind(concrete, abstract, relation: Relation, finite: bool = True) -> None:
    """What both random kinds ask: the abstraction on the left and one-sided, a random concrete
    system, a finite random abstraction (``finite=False``: any system with one law per state and
    input), a witness."""
    k = relation.kind
    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract" or relation.two_sided:
        raise RelationError(f"a {k} has the abstraction on the left and is one-sided")
    if not _is_random(concrete):
        raise RelationError(f"a {k} needs a concrete system with random successors")
    known = FiniteStochasticModel if finite else FiniteStochasticDynamics
    if not has(abstract, known) and (finite or not _one_law(abstract)):
        raise RelationError(
            f"a {k} needs a finite random model (FiniteStochasticSystem)"
            + ("" if finite else ", or a system with one law per state and input")
        )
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


def _grid(X):
    """``X``, a partition of one box into half-open boxes, closed at the upper end of that box
    (``cells_are_boxes``): a full grid, or boxes of different sizes; TypeError or ValueError
    otherwise."""
    _box_partition(X, "the state partition")
    if not isinstance(X, RectangularPartition):
        # the outside of the grid is read as the complement of [X.lo, X.hi]
        lo, hi = X.cell_boxes(np.arange(X.n_cells))
        whole = np.prod(np.subtract(X.hi, X.lo))
        if not np.isclose(np.prod(hi - lo, axis=1).sum(), whole, rtol=1e-9, atol=0.0):
            raise ValueError("the cells of the state partition do not fill the box [lo, hi]")
    return X


def _cell_targets(X):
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
        if not model.one_law:
            raise TypeError("the concrete model has a set of distributions, not one law")
        row = model.row(int(np.ravel(x)[0]) * model.n_inputs + int(np.ravel(u)[0]))
        at = np.flatnonzero(row)
        return np.bincount([int(witness.abstract_state(s)) for s in at], row[at])
    if callable(getattr(witness, "next_law", None)):  # a witness that sees more than the cell
        return witness.next_law(system, x, u, w)
    X = getattr(witness, "partition", None)
    if not isinstance(witness, CellOrOutside) or not getattr(X, "cells_are_boxes", False):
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


def _some_vectors(A, k: int | None, rng) -> list:
    """``k`` input vectors of the set ``A`` (default 10): random ones, and for a box first its two
    extreme corners."""
    if isinstance(A, EmptySet):
        return []
    if not has(A, Sampleable):
        raise TypeError("the set of input vectors cannot be sampled")
    k = 10 if k is None else int(k)
    ends = [A.lo, A.hi][:k] if isinstance(A, Box) else []
    return ends + (list(A.sample(rng, k - len(ends))) if k > len(ends) else [])


def _moves_probabilistic(game: Game, x, x_a) -> None:
    """The move condition at one state: for each enabled abstract input, answering input and
    disturbance, the law of the next cell must lie in :math:`\\Gamma(q, p)`."""
    r, conc, abst = game.relation, game.abstraction.concrete, game.abstraction.abstract
    model, vectors = abst.stochastic_model(), not has(abst, FiniteStochasticDynamics)
    if vectors:
        inputs = _some_vectors(abst.enabled(x_a), game.abstract_inputs, game.rng)
    else:
        inputs = _subset(abst.enabled(x_a), game.abstract_inputs, game.rng)
    for p in inputs:
        answer = r.interface.concrete_inputs(x, x_a, p)
        if answer is None:
            game.violate(Counterexample("not_enabled", x, x_a, p))
            continue
        for u in _concrete_inputs(answer, game.concrete_inputs, game.rng):
            for w in _disturbances(conc, game.rng, game.successors):
                law = next_state_law(conc, r.witness, x, u, w)
                law = np.append(law, np.zeros(max(model.n_states - law.size, 0)))
                game.report.n_moves += 1
                if vectors:  # the model with this one input, which gets the number 0
                    one = model.numbered(np.array([int(x_a)]), np.atleast_2d(p))
                    fits = one.contains(int(x_a), law)
                else:
                    fits = model.contains(int(x_a) * model.n_inputs + int(p), law)
                if not fits:
                    game.violate(Counterexample("distribution", x, x_a, p, u))


# ------------------------------------------------------------------ building a model


def _landing_rows(system, X, U, enabled, betas, chunk: int, known: _KnownRows | None = None):
    """Per block of pairs ``(pairs, lo, hi)``: bounds of the probability of each cell and, last,
    of the outside, over all states of the cell, inputs of the input cell and disturbances.
    What ``known`` already holds is copied from it."""
    targets = _cell_targets(X)
    pairs = np.flatnonzero(enabled)
    step = max(1, int(chunk) // targets[0].shape[0])

    def bounds(k, columns):
        t_lo, t_hi, t_inner = (t[columns] for t in targets)
        boxes = (*X.cell_boxes(k // U.n_cells), *U.cell_boxes(k % U.n_cells))
        lo = np.array(system.landing_range(*boxes, (t_lo, t_inner), beta=betas).lo)
        hi = np.array(system.landing_range(*boxes, (t_lo, t_hi), beta=betas).hi)
        if columns[-1] == X.n_cells:
            # the grid is one box, so leaving it is the complement of landing in it
            lo[:, -1], hi[:, -1] = 1.0 - hi[:, -1], 1.0 - lo[:, -1]
        return np.clip(lo, 0.0, 1.0), np.clip(np.maximum(lo, hi), 0.0, 1.0)

    every = np.arange(X.n_cells + 1)
    for at in range(0, pairs.size, step):
        k = pairs[at : at + step]
        if known is None:
            yield k, *bounds(k, every)
            continue
        lo, hi, old = known.rows(k)
        if not old.all():
            lo[~old], hi[~old] = bounds(k[~old], every)
        if old.any() and known.new_columns.size:
            at_new = np.ix_(old, known.new_columns)
            lo[at_new], hi[at_new] = bounds(k[old], known.new_columns)
        yield k, lo, hi


class _KnownRows:
    """The bounds of an earlier interval model that a model on the partition ``X`` may copy: those
    from a cell to a cell when both are cells of the two partitions, and those from such a cell to
    the outside, as the two partitions fill the same box."""

    def __init__(self, previous: Abstraction, system, X, U):
        if (
            not isinstance(previous, Abstraction)
            or previous.method is None
            or previous.method.name != _INTERVAL
        ):
            raise TypeError("previous must be a result of interval_abstraction")
        if (
            not _is_model_of(previous, system)
            or previous.concrete.disturbance is not system.disturbance
        ):
            raise ValueError("previous is a model of another system")
        Y, V = previous.relation.witness.partition, previous.relation.interface.partition
        if not (np.array_equal(X.lo, Y.lo) and np.array_equal(X.hi, Y.hi)):
            raise ValueError("previous has a partition of another box")
        if type(V) is not type(U) or not V.same_as(U):
            raise ValueError("previous has other inputs")
        self.model, self.P = previous.abstract.stochastic_transitions(), U.n_cells
        K = X.n_cells
        lo, hi = X.cell_boxes(np.arange(K))
        was = np.asarray(Y.index_of(lo), dtype=np.intp)  # half-open cells contain their corner
        lo_was, hi_was = Y.cell_boxes(was)
        same = np.all((lo == lo_was) & (hi == hi_was), axis=1)
        self.old_cell = np.where(same, was, -1)
        self.new_columns = np.flatnonzero(~same)
        self.column = np.full(Y.n_cells + 1, -1, dtype=np.intp)
        self.column[was[same]] = np.flatnonzero(same)
        self.column[-1] = K
        self.width = K + 1

    def rows(self, pairs) -> tuple:
        """``(lo, hi, old)``: dense rows with the known entries, and whether each pair is known."""
        q = self.old_cell[pairs // self.P]
        ptr, idx, lower, upper = self.model.table()
        before = q * self.P + pairs % self.P
        size = np.where(q >= 0, ptr[before + 1] - ptr[before], 0)  # 0: a disabled pair
        lo, hi = np.zeros((2, pairs.size, self.width))
        row = np.repeat(np.arange(pairs.size), size)
        e = np.repeat(ptr[before] - (np.cumsum(size) - size), size) + np.arange(row.size)
        to = self.column[idx[e]]
        kept = to >= 0
        lo[row[kept], to[kept]] = lower[e[kept]]
        hi[row[kept], to[kept]] = upper[e[kept]]
        return lo, hi, size > 0


def _enabled(enabled, X, U) -> np.ndarray:
    if enabled is None:
        return np.ones((X.n_cells, U.n_cells), bool)
    enabled = np.asarray(enabled, bool)
    if enabled.shape != (X.n_cells, U.n_cells):
        raise ValueError(f"enabled must have the shape ({X.n_cells}, {U.n_cells})")
    return enabled


def _check_inputs(U, space) -> None:
    """ValueError unless the input partition ``U`` lies in the input set ``space``: a controller
    found on the model would otherwise use inputs that do not exist."""
    lo, hi = (np.atleast_2d(v) for v in U.cell_boxes(np.arange(U.n_cells)))
    if isinstance(space, Box):
        ends = np.array([space.lo, space.hi])
        slack = 1e-9 * (1.0 + np.abs(np.where(np.isfinite(ends), ends, 0.0)))
        ok = np.all(lo >= space.lo - slack[0]) and np.all(hi <= space.hi + slack[1])
    elif isinstance(space, FiniteSet):
        gap = np.abs(lo[:, None] - space.points[None]) <= 1e-9 * (1.0 + np.abs(space.points[None]))
        ok = np.array_equal(lo, hi) and np.all(gap.all(axis=2).any(axis=1))
    else:
        return
    if not ok:
        raise ValueError("the input partition leaves the input set of the system")


def _record(system, X, U, kind, model, precision, guarantee, method) -> Abstraction:
    """The abstraction record of a finite model on the cells of ``X`` and one extra state. ``U``:
    the partition of the inputs, or an interface."""
    witness = CellOrOutside(X)
    labels = IndexSet(X.n_cells + 1)
    interface = U if hasattr(U, "concrete_inputs") else CellInputs(U)
    relation = Relation(kind, "abstract", Equal(), precision, witness, interface)
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee(relation),),
        method,
    )


def interval_abstraction(
    system, X, U, *, enabled=None, alpha: float | None = None, chunk: int = 2_000_000,
    previous: Abstraction | None = None,
) -> Abstraction:  # fmt: skip
    """A finite model of a random system with a lower and an upper bound on the probability of
    each next cell, and the relation that carries its bounds over to the system.

    - ``system``: a :class:`~ddma.core.StochasticSystem` that offers
      :class:`~ddma.core.LandingRanges`;
    - ``X``: the cells of the states: a :class:`~ddma.core.RectangularPartition`, or an
      :class:`~ddma.core.AdaptiveBoxPartition` in which single cells are split;
    - ``U``: the partition of the inputs (cells, or a :class:`~ddma.core.FinitePointPartition` of
      input values). Every input of a cell answers it, so the bounds hold for all of them;
    - ``enabled`` (cells, inputs): which inputs may be used in which cell (default: all);
    - ``alpha``: for noise known only from samples, the probability over the samples that some
      bound of the model fails. It is split evenly over all bounds (union bound), and the
      guarantee has the confidence :math:`1 - \\alpha`. ``X``, ``U`` and ``enabled`` must be
      chosen without looking at the samples;
    - ``chunk``: how many (pair, cell) entries are computed at once;
    - ``previous``: an interval model of the same system with the same inputs on another partition
      of the same box, such as the one before some cells were split. Bounds between cells that did
      not change are copied; the result is the same as without it, up to rounding.

    After a split the lower number of :func:`probability_bounds` can be smaller than before, also
    in cells that were not split: two bounds, one per half, say less than one bound on the whole
    cell. The earlier number still holds for its own controller, so keep the better of the two;
    for upper numbers this needs the same enabled inputs in both (``R-0096``, item 4).

    The model has the states :math:`0, \\dots, K - 1` for the cells and :math:`K` for everything
    outside the grid. In that state one input is enabled and every distribution is allowed: the
    run may come back, so nothing is assumed about it. The bounds come from
    :meth:`~ddma.core.StochasticSystem.landing_range` in double precision without outward
    rounding (``R-0090``). Intervals per cell are the bounds of `lahijanian2015formal` and
    `skovbekk2025formal`; the relation is checked in ``R-0096``, item 4."""
    X, enabled = _grid(X), _enabled(enabled, X, U)
    if previous is not None and alpha is not None:
        raise ValueError(
            "previous is for a known law: with noise from samples, cells chosen from an earlier "
            "result depend on the samples, and alpha would no longer hold"
        )
    if not has(system, LandingRanges):
        raise TypeError("the system must offer LandingRanges (StochasticSystem.from_nominal)")
    _check_inputs(U, system.input_space)
    K, P = X.n_cells, U.n_cells
    beta = None
    if has(system.law, BoxProbability):
        if alpha is not None:
            raise ValueError("alpha is for noise known from samples; this law is known")
    elif alpha is None or not 0.0 < alpha < 1.0:
        raise ValueError("noise known from samples needs alpha between 0 and 1")
    else:
        beta = alpha / (2 * (K + 1) * max(int(enabled.sum()), 1))
    known = None if previous is None else _KnownRows(previous, system, X, U)
    count, idx, lower, upper = np.zeros((K + 1) * P, np.int64), [], [], []
    for pairs, lo, hi in _landing_rows(system, X, U, enabled, beta, chunk, known):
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

    method = Method(_INTERVAL, parameters={"alpha": alpha})
    return _record(system, X, U, KIND, model, Precision(), guarantee, method)


# ------------------------------------------------------------------ bounds and controller


def _same_every_step(policy) -> bool:
    """Whether a table of inputs has no axis for the steps: (|Q|,) numbers or (|Q|, m) vectors."""
    return policy.ndim == (2 if np.issubdtype(policy.dtype, np.floating) else 1)


def _abstract_input(policy, t: int, q):
    """The abstract input at step ``t`` in state ``q``, a number or a vector, from a table with one
    row per step or with the same inputs at every step; None where there is none."""
    p = policy[q] if _same_every_step(policy) else policy[t, q]
    if np.ndim(p):
        return None if np.isnan(p).any() else np.array(p)
    return None if p < 0 else int(p)


def _abstract_states(witness, x):
    """The abstract state related to ``x`` (or to each row); -1 when there is none."""
    x = np.asarray(x)
    if x.ndim > 1:
        return np.array([_abstract_states(witness, row) for row in x], dtype=np.intp)
    q = functional_image(witness, x)
    return -1 if q is None else int(np.ravel(q)[0])


def _run_length(policy, steps) -> int:
    if steps is not None:
        if not _same_every_step(policy) and steps > policy.shape[0]:
            raise ValueError(f"the controller is for {policy.shape[0]} steps")
        return int(steps)
    if _same_every_step(policy):
        raise ValueError("give steps: the goal has no time limit")
    return policy.shape[0]


@dataclass(frozen=True, eq=False)
class RefinedPolicy:
    """The controller for the concrete system that applies, at step ``t`` in state ``x``, an
    input that answers ``policy[t, q(x)]``, or ``policy[q(x)]`` at every step when the goal has no
    time limit. For a model with input vectors the table has one more axis, with NaN where no input
    is needed. ``guarantee`` is that of the bounds it comes from."""

    policy: np.ndarray
    abstraction: Abstraction
    guarantee: Guarantee

    def model_state(self, x):
        """The state of the finite model whose bounds hold at ``x`` (or at each row); -1 when no
        abstract state is related to ``x``."""
        return _abstract_states(self.abstraction.relation.witness, x)

    def choose(self, x, t: int, pick: str = "center", rng=None):
        """The input at state ``x`` and step ``t``, or None when none is needed (the goal is
        decided) or none is known (``R-0096``: any input of the answer keeps the bound)."""
        r = self.abstraction.relation
        q = functional_image(r.witness, x)
        p = None if q is None else _abstract_input(self.policy, t, q)
        if p is None:
            return None
        return np.atleast_1d(_pick_point(r.interface.concrete_inputs(x, q, p), pick, rng))

    def closed_loop(self, x0, rng, disturbance=None, pick: str = "center", steps=None):
        """One simulated run ``(states, inputs)`` from ``x0``: ``steps`` steps (default: the
        horizon; needed when there is none), or until no input is given. ``disturbance(t, x, u)``
        gives the disturbance of a step."""
        xs, us = [np.asarray(x0, float).ravel()], []
        for t in range(_run_length(self.policy, steps)):
            u = self.choose(xs[-1], t, pick, rng)
            if u is None:
                break
            w = None if disturbance is None else disturbance(t, xs[-1], u)
            xs.append(np.ravel(self.abstraction.concrete.sample_step(rng, xs[-1], u, w)))
            us.append(u)
        return np.array(xs), np.array(us)


@dataclass(frozen=True, eq=False)
class RememberingPolicy:
    """The controller of `haesaert2017verification`, Alg. 3 and Thm. 4: it remembers the abstract
    state ``x_a`` beside the concrete state it measures.

    While the two are related it takes the abstract input ``u_a`` that the controller of the
    abstraction gives at ``x_a``, and applies the answer of the interface. After the step it draws
    the next abstract state from the relation's joint law, given the measured next state. Once the
    two are no longer related the guarantee has used up its failure probability, and any input is
    allowed: ``recovery(x, t)`` gives it (None: no input). It is also used when the abstract
    controller has no input, as the goal is then decided for the smaller sets, or lost. The run may
    still succeed after that, and an upper bound for controllers that answer abstract inputs does
    not cover it.

    - ``guarantee``: what is claimed for it (None for a controller put together by hand);
    - ``policy``: the abstract controller, ``policy[t, q]`` (``policy[q]`` without a time
      limit) when the abstraction is finite (``inner`` None), else ``inner``, a controller of the
      abstract system with ``choose(x_a, t, pick, rng)`` such as a :class:`RefinedPolicy`;
    - ``resume``: after the two have separated, start again from ``first_abstract_state`` as soon
      as there is one (the recovery of the source's first case study). This does not improve the
      guarantee, which counts the first separation.

    The memory is passed in and out, so one object serves any number of runs: :meth:`start`,
    :meth:`choose`, :meth:`update`; None stands for "not related"."""

    abstraction: Abstraction
    guarantee: Guarantee | None = None
    policy: np.ndarray | None = None
    inner: Any = None
    recovery: Any = None
    resume: bool = False

    def __post_init__(self):
        if (self.policy is None) == (self.inner is None):
            raise ValueError("give either policy (a finite abstraction) or inner")
        if not has(self.abstraction.relation.witness, CoupledWitness):
            raise TypeError("the relation's witness has no joint law (CoupledWitness)")

    def model_state(self, x):
        """The state of the finite model whose bounds hold at ``x`` (or at each row); -1 when no
        abstract state is related to ``x``."""
        x = np.asarray(x, float)
        if x.ndim > 1:
            return np.array([self.model_state(row) for row in x], dtype=np.intp)
        x_a = self.start(x)
        if x_a is None:
            return -1
        return int(np.ravel(x_a)[0]) if self.inner is None else int(self.inner.model_state(x_a))

    def start(self, x):
        """The first memory: an abstract state related to ``x``, or None."""
        w = self.abstraction.relation.witness
        x_a = w.first_abstract_state(x)
        return x_a if x_a is not None and w.contains(x, x_a) else None

    def choose(self, x, t: int, x_a, pick: str = "center", rng=None) -> tuple:
        """``(u, u_a)``: the input at step ``t`` with the memory ``x_a``, and the abstract input
        it answers (None when it comes from ``recovery``: the two have separated, the abstract
        controller has no input, or the horizon of the guarantee is over). ``u`` is None when no
        input is known."""
        limit = None if self.guarantee is None else self.guarantee.claim.horizon
        over = limit is not None and t >= limit
        if x_a is not None and not over:
            if self.inner is None:
                u_a = _abstract_input(self.policy, t, int(np.ravel(x_a)[0]))
            else:
                u_a = self.inner.choose(x_a, t, pick, rng)
            if u_a is not None:
                answer = self.abstraction.relation.interface.concrete_inputs(x, x_a, u_a)
                return np.atleast_1d(_pick_point(answer, pick, rng)), u_a
        return (None if self.recovery is None else np.atleast_1d(self.recovery(x, t))), None

    def update(self, rng, x_next, x, x_a, u_a, u):
        """The next memory after ``u`` was applied at ``x`` and ``x_next`` was measured."""
        w = self.abstraction.relation.witness
        if x_a is not None and u_a is not None:
            new = w.next_abstract_state(rng, x_next, x, x_a, u_a, u)
            if w.contains(x_next, new):
                return new
        return self.start(x_next) if self.resume else None

    def closed_loop(self, x0, rng, horizon: int | None = None, pick: str = "center") -> tuple:
        """One simulated run ``(states, memories, inputs)`` from ``x0``: ``horizon`` steps
        (default: that of the bounds), or until no input is given."""
        if horizon is None and (self.guarantee is None or self.guarantee.claim.horizon is None):
            raise ValueError("give horizon: this controller has no guarantee with a time limit")
        N = self.guarantee.claim.horizon if horizon is None else int(horizon)
        x = np.asarray(x0, float).ravel()
        xs, memory, us = [x], [self.start(x)], []
        for t in range(N):
            u, u_a = self.choose(x, t, memory[-1], pick, rng)
            if u is None:
                break
            x_next = np.ravel(self.abstraction.concrete.sample_step(rng, x, u))
            memory.append(self.update(rng, x_next, x, memory[-1], u_a, u))
            xs.append(x_next)
            us.append(u)
            x = x_next
        return np.array(xs), memory, np.array(us)


@dataclass(frozen=True, eq=False)
class ProbabilityBounds:
    """What :func:`probability_bounds` returns, per abstract state (the last one is the
    outside of the grid).

    - ``lower``: from every state of the cell, ``controller`` succeeds with at least this
      probability, whatever the disturbance does;
    - ``upper``: no controller of the class named in ``guarantee.claim.conditions`` succeeds
      with a larger probability, for any disturbance;
    - ``controller``: a :class:`RefinedPolicy`, or a :class:`RememberingPolicy` when it has to
      remember the abstract state; ``guarantee``: a
      :class:`~ddma.core.ValueBounds` claim that depends on the relation's guarantee;
    - ``limit``: no controller of the finite model guarantees more than this there, so
      ``limit - lower`` is what the search for the best inputs may have missed. It says nothing
      about the system. None when ``lower`` is itself the best guarantee of the model.
    """

    lower: np.ndarray
    upper: np.ndarray
    controller: Any
    guarantee: Guarantee
    horizon: int | None
    limit: np.ndarray | None = field(default=None, kw_only=True)

    def at(self, x) -> tuple:
        """``(lower, upper)`` at the state ``x`` (or at each row of ``x``); (0, 1) when no
        abstract state is related to it."""
        q = np.asarray(self.controller.model_state(x))
        known = q >= 0
        return np.where(known, self.lower[q], 0.0)[()], np.where(known, self.upper[q], 1.0)[()]


def _steps(horizon) -> int:
    """A number of steps, or ValueError."""
    if horizon is None or not np.isfinite(horizon) or horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer (a goal with a time limit)")
    return int(horizon)


def _ask_probability(goal, abstraction: Abstraction) -> None:
    """Refuse (:class:`~ddma.core.GoalRefused`) a goal whose probability is not known to carry over
    from the abstraction to its real system."""
    ask_carry_over(goal, abstraction, "control_with_probability")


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


def _doubtful(abstraction) -> int | None:
    """The number of the abstract state for the outside of a grid when it is related to every
    concrete state, else ``None``."""
    w = abstraction.relation.witness
    return None if isinstance(w, CellOrOutside) else getattr(w, "outside", None)


def _masks(abstraction, A) -> tuple:
    """``(inside, meeting)`` per abstract state: whether every (some) concrete state related to
    it lies in ``A``; False (True) in doubt. A mask over the abstract states is taken as it
    is, except in a state for the outside of a grid that is related to every concrete state (the
    witness has a number ``outside`` and is no :class:`CellOrOutside`): some of these states may
    lie in ``A`` and others not, whatever the mask says, so it is in doubt (R-0127, items 5, 6)."""
    r, abst = abstraction.relation, abstraction.abstract
    n = abst.stochastic_model().n_states
    if isinstance(A, np.ndarray):
        mask = np.asarray(A)
        if mask.dtype != bool or mask.shape != (n,):
            raise ValueError(f"a mask must hold {n} booleans, one per abstract state")
        outside = _doubtful(abstraction)
        if outside is None:
            return mask, mask
        inside, meeting = mask.copy(), mask.copy()
        inside[outside], meeting[outside] = False, True
        return inside, meeting
    if isinstance(r.output_match, Distance):
        eps = np.asarray(r.precision.epsilon, float)
        if getattr(r.output_match.metric, "name", "") != "norm":
            raise NotImplementedError("sets need a norm as the distance of the outputs")
        y = np.atleast_2d(np.asarray([abst.output(q) for q in range(n)], float))
        # a ball of any p-norm lies in the box of the same radius
        return box_tests(A, y - eps, y + eps)
    if callable(getattr(r.witness, "set_masks", None)):
        return r.witness.set_masks(A)
    X = getattr(r.witness, "partition", None)
    if not isinstance(r.witness, CellOrOutside) or not getattr(X, "cells_are_boxes", False):
        raise TypeError("sets need a CellOrOutside witness on a grid; give masks instead")
    inside, meeting = box_tests(A, *X.cell_boxes(np.arange(X.n_cells)))
    return np.append(inside, False), np.append(meeting, not _inside_box(A, X.lo, X.hi))


def _output_boxes(system, X) -> tuple:
    """Boxes that contain the outputs of ``system`` over each cell of ``X``: outputs equal to the
    state, or linear in it."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    H = system.output_map
    if H is identity_output:
        return lo, hi
    if isinstance(H, _LinearOutput):
        P, M = np.maximum(H.C, 0.0), np.minimum(H.C, 0.0)
        return lo @ P.T + hi @ M.T, hi @ P.T + lo @ M.T
    raise TypeError("the outputs of the abstract system are bounded only for y = x or y = C x")


def _model_masks(abstraction, model, A) -> tuple:
    """``(inside, meeting)`` per state of ``model``, a finite model of the abstract system of
    ``abstraction``: whether for every (some) abstract state of the cell the ball of radius
    :math:`\\varepsilon` around its output lies in (meets) ``A``. False (True) in doubt."""
    r = abstraction.relation
    n = model.abstract.stochastic_transitions().n_states
    if isinstance(A, np.ndarray):
        if np.any(np.asarray(r.precision.epsilon, float) > 0):
            raise TypeError("a mask cannot be shrunk and grown by epsilon: give a set of outputs")
        return _masks(model, A)
    eps = 0.0
    if isinstance(r.output_match, Distance):
        if getattr(r.output_match.metric, "name", "") != "norm":
            raise NotImplementedError("sets need a norm as the distance of the outputs")
        eps = np.asarray(r.precision.epsilon, float)
    X = getattr(model.relation.witness, "partition", None)
    if not isinstance(model.relation.witness, CellOrOutside) or n != X.n_cells + 1:
        raise TypeError("the inner model must be a grid model (interval_abstraction)")
    lo, hi = _output_boxes(abstraction.abstract, X)
    inside, meeting = box_tests(A, lo - eps, hi + eps)
    return np.append(inside, False), np.append(meeting, not isinstance(A, EmptySet))


def _is_model_of(model, system) -> bool:
    """Whether the abstraction ``model`` was built from ``system`` (up to its outputs)."""
    c = model.concrete
    return c is system or (
        type(c) is type(system)
        and getattr(c, "dynamics", c) is getattr(system, "dynamics", system)
        and getattr(c, "noise", c) is getattr(system, "noise", system)
    )


def _covers_inputs(abstraction) -> bool:
    """Whether every input of the concrete system answers an enabled input in every state; in the
    outside state of :class:`CellOrOutside` one enabled input with every distribution is enough."""
    U = getattr(abstraction.relation.interface, "partition", None)
    space = abstraction.concrete.input_space
    model = abstraction.abstract.stochastic_model()
    if isinstance(abstraction.relation.interface, SameInput) and isinstance(model.input_set, Box):
        A = model.input_set
        return bool(_inside_box(space, A.lo, A.hi) and np.all(model.can_act))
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


def _both(solve, inner, outer) -> tuple:
    """``(low, high)``: ``solve(sets, upper)`` for the lower number on the inner sets and for the
    upper number on the outer ones; once when they are the same sets."""
    if np.array_equal(inner, outer):
        result = solve(inner, True)
        return result, result
    return solve(inner, False), solve(outer, True)


def probability_bounds(
    abstraction: Abstraction, horizon: int | None, *, safe=None, target=None, avoid=None,
    specification: str = "", model: Abstraction | None = None, recovery=None,
) -> ProbabilityBounds:  # fmt: skip
    """Bounds on the probability of a goal within ``horizon`` steps for the concrete system of
    ``abstraction``, and the controller that reaches the lower one.

    With ``safe`` alone the goal is :math:`x_0, \\dots, x_N \\in S`. With ``target`` it is: some
    :math:`x_k \\in T`, :math:`k \\le N`, with :math:`x_0, \\dots, x_k` outside ``avoid`` and, if
    given, inside ``safe``. Each is a set of concrete states (outputs, when the relation compares
    outputs by a distance), or a mask over the abstract states that says exactly which ones
    belong to it. A cell that only partly lies in a set counts against the lower and for the
    upper bound.

    ``horizon=None`` is a goal without a time limit: safe for ever, or reaching the target at
    some time (``R-0096``, item 10; checked bounds of ``R-0095``, needs SciPy). It needs a
    relation without an error per step; one with :math:`\\delta > 0` is refused, because the
    error can add up to 1. The controller then uses the same table at every step. For temporal logic
    see :func:`ddma.synthesis.random_goals.automaton_bounds`. Before solving, the function asks
    whether the goal carries over (:func:`~ddma.core.ask_carry_over`), else
    :class:`~ddma.core.GoalRefused` is raised.

    The relation may be a ``probabilistic_alternating_simulation`` (``R-0096``, item 2) or a
    ``stochastic_simulation`` with precision :math:`(\\varepsilon, \\delta)`; the second moves
    both bounds by :math:`1 - (1 - \\delta)^N` and shrinks and grows the sets by
    :math:`\\varepsilon` (item 6; `haesaert2017verification`, Thm. 3).

    When a concrete state is related to several abstract ones, the controller must remember the
    abstract state: the witness of a ``stochastic_simulation`` then has to be a
    :class:`CoupledWitness`, and the controller is a :class:`RememberingPolicy` (``R-0100``) with
    the given ``recovery``. ``lower[q]`` and ``upper[q]`` then hold for runs whose first memory is
    ``q``; :meth:`ProbabilityBounds.at` looks it up. If the abstract system is not finite, give
    ``model``: a finite model of it, such as :func:`interval_abstraction` builds; the numbers are
    then per state of ``model``.

    A model with input vectors (:func:`~ddma.core.vector_input_abstraction`) gives a controller that
    holds vectors, and ``limit`` beside the two numbers (``R-0269``).

    ``upper`` holds for controllers whose input answers some abstract input that is enabled in
    the cell of the state. When these are all inputs of the system, the claim says so."""
    r = abstraction.relation
    if r is None or r.kind not in (KIND, APPROXIMATE):
        raise ValueError(f"probability_bounds needs a {KIND} or a {APPROXIMATE} relation")
    if target is None and (safe is None or avoid is not None):
        raise ValueError("give safe, or target with or without avoid and safe")
    memory = not _single_valued(r.witness)
    if memory and not (r.kind == APPROXIMATE and has(r.witness, CoupledWitness)):
        raise NotImplementedError(
            "several abstract states per concrete state: the controller must remember the abstract "
            f"state, which needs a {APPROXIMATE} whose witness has a joint law (CoupledWitness)"
        )
    if recovery is not None and not memory:
        raise ValueError("recovery is for a controller that remembers the abstract state")
    if model is not None:
        if not memory:
            raise ValueError("model is for a CoupledWitness; chain the abstractions otherwise")
        if model.relation is None or not _single_valued(model.relation.witness):
            raise NotImplementedError("model needs one abstract state per state")
        if model.relation.kind not in (KIND, APPROXIMATE):
            raise ValueError(f"model needs a {KIND} or a {APPROXIMATE} relation")
        if not _is_model_of(model, abstraction.abstract):
            raise ValueError("model is not a model of the abstract system of abstraction")
        if not isinstance(model.relation.interface, CellInputs):
            raise TypeError("model must answer its inputs by the cells of an input partition")
        # epsilon and delta hold for the inputs of the abstract system only
        _check_inputs(model.relation.interface.partition, abstraction.abstract.input_space)
    elif not has(abstraction.abstract, FiniteStochasticModel):
        raise ValueError("the abstract system is not finite: give a finite model of it")
    N = None if horizon is None else _steps(horizon)
    finite = abstraction if model is None else model
    levels = [a.relation for a in (abstraction, model) if a is not None]
    goal = Goal("safety" if target is None else "reach_avoid", horizon=N)
    for level in (abstraction, model):
        if level is not None:
            _ask_probability(goal, level)
    transitions = finite.abstract.stochastic_model()
    none = np.zeros(transitions.n_states, bool)

    def masks(A):
        return _masks(abstraction, A) if model is None else _model_masks(abstraction, model, A)

    S_in, S_out = (~none, ~none) if safe is None else masks(safe)
    if target is None:
        outside = _doubtful(finite)
        if outside is None:
            low, high = _both(
                lambda S, up: transitions.safety_probability(S, N, upper=up), S_in, S_out
            )
        else:  # it has no input, and the run may still be safe there for ever
            low = transitions.safety_probability(S_in, N, upper=False)
            done = none.copy()
            done[outside] = S_out[outside]
            high = transitions._staying(S_out, done, N)
    else:
        T_in, T_out = masks(target)
        A_in, A_out = (none, none) if avoid is None else masks(avoid)
        low, high = _both(
            lambda G, up: transitions.reach_avoid_probability(*G, N, upper=up),
            np.array([T_in, A_out | ~S_in]),
            np.array([T_out, A_in | ~S_out]),
        )
    approximate = r.kind == APPROXIMATE
    gap = 0.0
    if N is not None:
        gap = sum(1.0 - (1.0 - v.precision.delta) ** N for v in levels if v.kind == APPROXIMATE)
    lower, upper = np.maximum(low.lower - gap, 0.0), np.minimum(high.upper + gap, 1.0)
    if memory:
        cls = "the abstract input is enabled in the cell of the remembered abstract state"
        conditions = (
            "for runs that start in a pair of related states; upper bound: for controllers that "
            "remember the abstract state and, while the two are related, answer an abstract input "
            "through the interface, where " + cls + "; not for recovery inputs before that"
        )
    else:
        conditions = "upper bound: for " + (
            "every controller"
            if _covers_inputs(abstraction)
            else "controllers whose input at each step answers an abstract input enabled in the "
            "cell"
        )
    acts = transitions.can_act
    if (outside := _doubtful(finite)) is not None:
        acts = np.delete(acts, outside)
        conditions += "; leaving the grid counts as a failure in lower and a success in upper"
    if not np.all(acts):
        conditions += "; a run that reaches a state without an enabled abstract input has failed"
    item = "R-0100, items 1, 2" if memory else "R-0096, item 6"
    sources = (
        (Citation(_HAESAERT, f"Def. 9, Thm. 3, Thm. 4; exponent N and upper bound: {item}"),)
        if approximate
        else (Citation(_BADINGS, "Def. 7 (the relation); the bounds: R-0096, item 2"),)
    )
    if has(finite.abstract, FiniteStochasticDynamics):
        solver = ("R-0089",) if N is not None else ("R-0095",)
    else:
        solver = ("R-0269", "R-0137" if N is not None else "R-0142")
    guarantee = Guarantee(
        ValueBounds(
            specification or ("safety" if target is None else "reach-avoid"), N, conditions
        ),
        sources=sources,
        depends_on=abstraction.guarantees + (() if model is None else model.guarantees),
        results=((_MEMORY,) if memory else ()) + (_RESULT, *solver),
        note="bounds elementary, proved in R-0096; the controller sees the exact state; noise "
        "independent over time; not rounded outward",
    )
    if not memory:
        controller = RefinedPolicy(low.policy, abstraction, guarantee)
    elif model is None:
        controller = RememberingPolicy(abstraction, guarantee, low.policy, recovery=recovery)
    else:
        inner = RefinedPolicy(low.policy, model, guarantee)
        controller = RememberingPolicy(abstraction, guarantee, inner=inner, recovery=recovery)
    # what is guaranteed is also reached with helpful distributions
    limit = None if low.limit is None else np.clip(low.limit - gap, lower, upper)
    return ProbabilityBounds(lower, upper, controller, guarantee, N, limit=limit)


def _refine_policy(controller, abstraction: Abstraction) -> RefinedPolicy:
    """The refinement rule of the two random kinds, called by :func:`ddma.core.refine`."""
    if not isinstance(controller, ProbabilityBounds):
        raise TypeError("a random relation refines the result of probability_bounds")
    if controller.controller.abstraction is not abstraction:
        raise ValueError("the bounds were computed on another abstraction")
    return controller.controller
