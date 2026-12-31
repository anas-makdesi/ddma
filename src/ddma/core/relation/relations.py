"""Relations between two systems: kind, direction, output matching, precision, witness and
interface, with an open registry of kinds (roadmap M1.1).

Every relation is a set of (concrete, abstract) pairs :math:`R \\subseteq X_c \\times X_a`.
Each kind fills the same three conditions (start, outputs, moves) in its own way; the
definitions and their sources are on the Concepts page (Definitions). ``left`` records which
system the source writes on the left of the relation symbol, because the literature does not
put the abstraction on one fixed side (thesis Def. 10, 11; Saoud et al. 2026, Thm. 2).

The record design is new (core interface spec, 6 Dec 2026). The built-in kinds are read from
``relation_kinds.json``, the table that MATLAB reads too.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from importlib import resources
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..geometry.sets import BoxSubsets, IndexSet, same_set
from ..guarantee.guarantees import Citation, _results
from ..system.stepcount import StepCounted
from ..system.timedomain import is_discrete_time, is_static_map
from .coverage import MostStates
from .delays import Clocked, TimedError, TimedOutputs
from .energy import EnergyBound, EnergyDistance
from .metrics import ErrorRange, NormMetric, PerStep, _value, metric, value_exact, value_to_dict

__all__ = [
    "Precision",
    "OutputMatch",
    "Equal",
    "OutputInclusion",
    "Distance",
    "Deviation",
    "AtStep",
    "InputPoints",
    "StateInputPoints",
    "Witness",
    "FunctionalWitness",
    "Identity",
    "CellMembership",
    "CornerOrder",
    "OrderedInputPoints",
    "OrderedOutputs",
    "BoxMembership",
    "BallWitness",
    "ComposedWitness",
    "Interface",
    "SameInput",
    "CellInputs",
    "InputBox",
    "ComposedInterface",
    "Relation",
    "RelationKind",
    "RelationError",
    "Player",
    "ChainRule",
    "CHAIN_REQUIREMENTS",
    "chain_rule",
    "chain_rules",
    "register_chain_rule",
    "refused_chain_reason",
    "register_relation_kind",
    "register_transfer",
    "registered_transfers",
    "relation_kind",
    "relation_kinds",
    "PROBABILITY_ERRORS",
    "SIDES",
    "TRANSFERS",
]

#: values of :attr:`Relation.left`
SIDES = ("concrete", "abstract")
#: the built-in kinds of answer that may transfer from the abstract to the concrete system;
#: :func:`register_transfer` adds others (:func:`registered_transfers` lists all)
TRANSFERS = ("control", "verification", "negative", "control_most_states",
             "control_with_probability")  # fmt: skip

_TRANSFERS: dict[str, str] = {
    "control": "an abstract controller refines to a concrete one",
    "verification": "properties of all behaviours of the abstraction hold for the concrete system",
    "negative": "no abstract controller means no concrete controller",
    "control_most_states": "an abstract controller works from most states of a cell or from most "
    "first states, for the moves the coverage of the relation covers",
    "control_with_probability": "an abstract controller refines to a concrete one that "
    "succeeds with a bounded probability, never for sure",
    "verification_with_probability": "a bound on the probability that the abstract system "
    "violates a property gives one for the concrete system",
    "verification_in_energy": "what holds for the runs of the abstraction holds for the concrete "
    "system up to an error of bounded energy over a whole run, not at every instant",
    "control_in_energy": "an abstract controller refines to a concrete one whose outputs differ by "
    "an error of bounded energy over a whole run, not at every instant",
}

#: the transfers that an energy bound can give; every other built-in one speaks of instants
_IN_ENERGY = frozenset({"verification_in_energy", "control_in_energy"})
_AT_INSTANTS = frozenset(_TRANSFERS) - _IN_ENERGY


def register_transfer(name: str, meaning: str) -> str:
    """Add a kind of answer that may transfer from the abstract to the concrete system (open
    list; e.g. a probabilistic bound for a stochastic kind). ``meaning`` says in one
    sentence what transfers. Re-registering a built-in or another name with a different
    meaning raises. Returns ``name``."""
    if not name or not meaning:
        raise ValueError("a transfer needs a name and a meaning")
    if not name.isidentifier():
        raise ValueError(f"a transfer name must be an identifier (as in MATLAB): {name!r}")
    if name in _TRANSFERS and _TRANSFERS[name] != meaning:
        raise ValueError(f"transfer {name!r} is already registered with another meaning")
    _TRANSFERS[name] = meaning
    return name


#: how the probability of a goal can move between two random systems, by the name that a relation
#: kind states as ``probability_error``
PROBABILITY_ERRORS = {
    "none": "not at all",
    "per_step": "the systems separate with probability at most delta in every step, so by at "
    "most 1 - (1 - delta)^N for a goal decided within N moves",
    "whole_run": "the outputs get epsilon or more apart at some time of the run with "
    "probability at most delta, so by at most delta",
    "average": "only the average gap at each instant is bounded, so the error depends on the "
    "margin that is chosen for the sets of the goal",
}

#: transfers that speak of every state: a partial kind has none of them (R-0097)
_EVERY_STATE = frozenset({"control", "verification", "negative"})


def registered_transfers() -> dict[str, str]:
    """All registered transfers (built-in and added) with their meaning."""
    return dict(_TRANSFERS)


class RelationError(ValueError):
    """A relation does not meet the side conditions of its kind."""


# ----------------------------------------------------------------------------- precision


@dataclass(frozen=True, eq=False)
class Precision:
    """Precision :math:`(\\varepsilon, \\delta)` of a relation.

    ``epsilon`` is a scalar (with a distance, :class:`Distance`), a vector used componentwise
    (Tran et al. 2017, Def. 3), an :class:`~ddma.core.ErrorRange`
    (the deviation of the outputs lies in a box, possibly one-sided; :class:`Deviation`), a
    :class:`~ddma.core.PerStep` sequence of such values for systems with a step counter
    (:class:`AtStep`), a :class:`~ddma.core.TimedError` (one such value and how early or late the
    real system may be; :class:`~ddma.core.TimedOutputs`), or an :class:`~ddma.core.EnergyBound`
    (the gap of two whole runs measured against the energy of their inputs;
    :class:`~ddma.core.EnergyDistance`);
    ``delta`` is the probability error of a stochastic relation (Haesaert et al. 2017, Def. 9).
    An exact relation has both zero. ``delta`` is not the confidence
    :math:`1 - \\beta` of a learned model (that belongs to a Guarantee).

    A precision value is read with the distance and the output maps of its relation: the
    distance is part of the output match (:class:`Distance`, any
    :class:`~ddma.core.Metric`), the output maps belong to the systems, and a map applied to
    both outputs before comparing is a :class:`~ddma.core.PullbackMetric` (R-0050, Prop. 5:
    a precision is a metric, a value and an output map, never a bare number).
    """

    epsilon: Any = 0.0
    delta: float = 0.0

    def __post_init__(self):
        eps = self.epsilon
        if not isinstance(eps, (ErrorRange, PerStep, EnergyBound, TimedError)):
            eps = _value(eps)  # a copy: the caller's array can change
        object.__setattr__(self, "epsilon", eps)
        if not 0.0 <= float(self.delta) <= 1.0:
            raise ValueError("delta must lie in [0, 1]")

    @property
    def exact(self) -> bool:
        """True when :math:`\\varepsilon = 0` (at every step) and :math:`\\delta = 0`."""
        e = self.epsilon
        if isinstance(e, EnergyBound):
            return False
        ok = e.exact if isinstance(e, (PerStep, TimedError)) else value_exact(e)
        return bool(ok and self.delta == 0)

    @property
    def per_step(self) -> bool:
        """True for a step-indexed precision (:class:`~ddma.core.PerStep`)."""
        return isinstance(self.epsilon, PerStep)

    def at(self, k: int) -> Precision:
        """The precision at step ``k``: itself when it does not depend on the step."""
        if not self.per_step:
            return self
        return Precision(self.epsilon.at(k), self.delta)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        e = self.epsilon
        return {
            "type": "precision",
            "epsilon": e.to_dict()
            if isinstance(e, (PerStep, EnergyBound, TimedError))
            else value_to_dict(e),
            "delta": float(self.delta),
        }


# ----------------------------------------------------------------------------- output match


@runtime_checkable
class OutputMatch(Protocol):
    """Condition (ii) of a relation: when the outputs of a related pair match."""

    name: str

    def matches(self, y_left, y_right, precision: Precision) -> bool:
        """True if the output of the left system and that of the right one match."""
        ...


@dataclass(frozen=True)
class Equal:
    """Equal outputs, :math:`H_c(x_c) = H_a(x_a)` (thesis Def. 10, 11). Needs
    :math:`\\varepsilon = 0`."""

    name: str = field(default="equal", init=False)

    def matches(self, y_left, y_right, precision: Precision | None = None) -> bool:
        """Exact equality of the two outputs."""
        return bool(np.array_equal(np.asarray(y_left), np.asarray(y_right)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "output_match", "name": self.name}


@dataclass(frozen=True)
class OutputInclusion:
    """The concrete output lies in the abstract output, a set: :math:`H_c(x_c) \\subseteq
    H_a(x_a)` ([makdesi2026embeddings], Def. 1, condition (2), with :math:`T_1` the
    abstraction and set-valued output maps; there :math:`H(x) = \\{x\\}` and
    :math:`H'` the box of an embedding state). Needs :math:`\\varepsilon = 0`.

    The abstract output space must be :class:`~ddma.core.BoxSubsets` of the concrete
    output space (the relation check enforces it). A specification is then read on the
    abstract side with set outputs: a set output satisfies an atomic proposition when every
    point of it does ([makdesi2026embeddings], Prop. 2 for controlled invariance).
    :meth:`matches` takes the concrete output (a point) and the abstract one (a
    :class:`~ddma.core.Box` or a ``(lo, hi)`` pair), as :func:`ddma.core.check_relation`
    passes them.
    """

    name: str = field(default="inclusion", init=False)

    def matches(self, y_concrete, y_abstract, precision: Precision | None = None) -> bool:
        """True when the concrete output point lies in the abstract output box."""
        lo, hi = (y_abstract.lo, y_abstract.hi) if hasattr(y_abstract, "lo") else y_abstract
        y = np.asarray(y_concrete, dtype=float).reshape(-1)
        return bool(np.all(np.asarray(lo) <= y) and np.all(y <= np.asarray(hi)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "output_match", "name": self.name}


@dataclass(frozen=True, eq=False)
class Distance:
    """The outputs are within the precision of each other in a distance :math:`\\rho`:
    :math:`\\rho(H_c(x_c), H_a(x_a)) \\le \\varepsilon`, condition 2 of an approximate
    (alternating) (bi)simulation relation (Tabuada 2009, Def. 9.1, 9.2, 9.5, 9.6: the output
    set of a metric system carries a metric).

    ``metric`` is any :class:`~ddma.core.Metric` (a norm, a weighted or quadratic norm, a
    distance read through an output map, a discrete or product distance, a function);
    ``norm`` is the short form ``"inf"`` (default), ``"2"``, ``"1"`` or a number
    :math:`p \\ge 1` for the :math:`p`-norm metric. Give one of them.

    With a scalar :math:`\\varepsilon` the outputs must satisfy :math:`\\rho \\le
    \\varepsilon`. With a vector :math:`\\varepsilon` (only with a plain p-norm metric, whose
    p is then not used) the bound is per output,
    :math:`|y_{c,i} - y_{a,i}| \\le \\varepsilon_i` (the per-output error bound of Tran et
    al. 2017, Def. 3; equivalently the weighted max norm
    :math:`\\max_i |y_i - y'_i| / \\varepsilon_i` within 1 when every :math:`\\varepsilon_i > 0`
    [elementary]). Allows
    :math:`\\varepsilon > 0`; with :math:`\\varepsilon = 0` and a separating distance it is
    :class:`Equal`."""

    norm: Any = None
    metric: Any = None
    name: str = field(default="distance", init=False)

    def __post_init__(self):
        if self.norm is not None and self.metric is not None:
            if metric(self.norm) != metric(self.metric):
                raise ValueError("give a norm or a metric, not both (they differ)")
            object.__setattr__(self, "norm", None)
        m = self.metric if self.metric is not None else self.norm
        m = metric("inf" if m is None else m)
        object.__setattr__(self, "metric", m)
        short = None
        if isinstance(m, NormMetric) and m.p in (1.0, 2.0, float("inf")):
            short = "inf" if m.p == float("inf") else str(int(m.p))
        object.__setattr__(self, "norm", short)

    def matches(self, y_left, y_right, precision: Precision | None = None) -> bool:
        """True when the two outputs are within ``precision.epsilon`` (per output for a vector
        epsilon, in the distance for a scalar)."""
        eps = 0.0 if precision is None else precision.epsilon
        if isinstance(eps, (ErrorRange, PerStep, EnergyBound, TimedError)):
            raise ValueError(
                "a distance takes a scalar or vector epsilon; use Deviation for an error "
                "range, AtStep for a per-step precision, EnergyDistance for an energy bound and "
                "TimedOutputs for outputs with a clock"
            )
        eps = np.asarray(eps, dtype=float)
        if eps.ndim:
            if not isinstance(self.metric, NormMetric):
                raise ValueError("a vector epsilon is a per-output bound: use the default norm")
            d = np.asarray(y_left, dtype=float).reshape(-1) - np.asarray(
                y_right, dtype=float
            ).reshape(-1)
            if eps.shape != d.shape:
                raise ValueError(f"epsilon has shape {eps.shape}, the outputs {d.shape}")
            return bool(np.all(np.abs(d) <= eps))
        if isinstance(y_left, tuple) or isinstance(y_right, tuple):  # outputs with parts
            return bool(float(self.metric.distance(y_left, y_right)) <= float(eps))
        a = np.asarray(y_left, dtype=float).reshape(-1)
        b = np.asarray(y_right, dtype=float).reshape(-1)
        return bool(float(self.metric.distance(a, b)) <= float(eps))

    def __eq__(self, other) -> bool:
        return isinstance(other, Distance) and other.metric == self.metric

    def __hash__(self) -> int:
        return hash(("Distance", type(self.metric).__name__))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): the distance, and its short ``norm`` when it is
        the 1-, 2- or infinity-norm metric."""
        d = {"type": "output_match", "name": self.name, "metric": self.metric.to_dict()}
        if self.norm is not None:
            d["norm"] = self.norm
        return d


@dataclass(frozen=True, eq=False)
class OrderedOutputs:
    """The outputs are ordered up to the precision, in an orthant order
    :math:`y \\preceq y' \\iff \\sigma_i y_i \\le \\sigma_i y'_i`: the output of the
    ``lower`` system (``"concrete"`` or ``"abstract"``) is at most the other one plus
    :math:`\\varepsilon` (a vector, in the order's coordinates). Condition (ii) of Saoud et
    al. 2026, Def. 3 (:math:`H_1(x_1) \\le H_2(x_2) + \\varepsilon` for
    :math:`S_2 \\preccurlyeq^\\varepsilon_u S_1`): ``lower="concrete"`` for an upper
    abstraction (the abstraction on the left, as :math:`U_\\Sigma` in Thm. 2),
    ``lower="abstract"`` for a lower one (the system on the left, as :math:`L_\\Sigma`).
    With :math:`\\varepsilon = 0` the relation is exact. :meth:`matches` takes the concrete
    output first, as :func:`ddma.core.check_relation` passes it."""

    signs: tuple
    lower: str = "concrete"
    name: str = field(default="ordered", init=False)

    def __post_init__(self):
        if self.lower not in SIDES:
            raise ValueError(f"lower must be one of {SIDES}")
        s = np.asarray(self.signs, float).reshape(-1)
        if not np.all(np.isin(s, (-1.0, 1.0))):
            raise ValueError("signs must be +1 or -1")
        object.__setattr__(self, "signs", tuple(s.tolist()))

    def matches(self, y_concrete, y_abstract, precision: Precision | None = None) -> bool:
        """True when the ``lower`` output is below the other plus the precision."""
        s = np.asarray(self.signs, float)
        yc = s * np.asarray(y_concrete, dtype=float).reshape(-1)
        ya = s * np.asarray(y_abstract, dtype=float).reshape(-1)
        eps = 0.0 if precision is None else np.asarray(precision.epsilon, float)
        lo, hi = (yc, ya) if self.lower == "concrete" else (ya, yc)
        return bool(np.all(lo <= hi + eps))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "output_match",
            "name": self.name,
            "signs": list(self.signs),
            "lower": self.lower,
        }


@dataclass(frozen=True)
class Deviation:
    """The deviation of the outputs lies in an error range, :math:`H_c(x_c) - H_a(x_a) \\in
    [e^-, e^+]` (``precision.epsilon`` an :class:`~ddma.core.ErrorRange`, concrete minus
    abstract per output; Y a vector space).

    It is the output condition of R-0036, hypothesis (EB_N), and R-0038 (new, reviewed), whose
    error range is not centred at 0. A one-sided range :math:`(-\\infty, \\varepsilon]` is
    the ordered condition :math:`H_c(x_c) \\le H_a(x_a) + \\varepsilon` of Saoud et al. 2026,
    Def. 3; a symmetric range :math:`[-\\varepsilon, \\varepsilon]` is :class:`Distance`
    with a vector precision [elementary]. :meth:`matches` takes the concrete output first, as
    :func:`ddma.core.check_relation` passes it, whatever the relation's left side."""

    name: str = field(default="deviation", init=False)

    def matches(self, y_concrete, y_abstract, precision: Precision | None = None) -> bool:
        """True when ``y_concrete - y_abstract`` lies in the error range."""
        eps = None if precision is None else precision.epsilon
        if not isinstance(eps, ErrorRange):
            raise ValueError("a deviation needs an ErrorRange precision (at this step)")
        d = np.asarray(y_concrete, dtype=float).reshape(-1) - np.asarray(
            y_abstract, dtype=float
        ).reshape(-1)
        return eps.contains(d)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "output_match", "name": self.name}


@dataclass(frozen=True, eq=False)
class AtStep:
    """Output match of two systems with a step counter (:func:`ddma.core.with_step_counter`):
    their outputs are pairs :math:`(k, y)`; the steps must be equal and ``inner`` must match
    :math:`y_c, y_a` with the precision at step :math:`k` (a :class:`~ddma.core.PerStep`
    precision; a step-independent one applies at every step).

    This states a relation that holds only up to a horizon with a precision that changes from
    step to step: the relation pairs states with the same step count, and the counter stops at
    the horizon, so no condition is asked beyond it. Under R-0036's hypothesis (EB_N) the
    joint-run relation with the same-input interface is such an alternating simulation
    (ddma's reading, [elementary]; see :mod:`ddma.core.system.stepcount` for what it does and does
    not carry of R-0036, Theorem 1)."""

    inner: Any
    name: str = field(default="at_step", init=False)

    def __post_init__(self):
        if isinstance(self.inner, AtStep):
            raise ValueError("AtStep inside AtStep: one step counter is enough")
        if not callable(getattr(self.inner, "matches", None)):
            raise TypeError("inner must be an output match")

    def matches(self, y_concrete, y_abstract, precision: Precision | None = None) -> bool:
        """True when both outputs carry the same step :math:`k` and ``inner`` matches the rest
        at precision ``precision.at(k)``."""
        (kc, yc), (ka, ya) = y_concrete, y_abstract
        if int(kc) != int(ka):
            return False
        p = Precision() if precision is None else precision.at(int(kc))
        return bool(self.inner.matches(yc, ya, p))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "output_match", "name": self.name, "inner": self.inner.to_dict()}


# ----------------------------------------------------------------------------- witnesses


@runtime_checkable
class Witness(Protocol):
    """A representation of :math:`R` as (concrete, abstract) pairs."""

    name: str

    def contains(self, x_c, x_a) -> bool:
        """True if :math:`(x_c, x_a) \\in R`."""
        ...


@runtime_checkable
class FunctionalWitness(Witness, Protocol):
    """A relation that is a map from concrete to abstract states."""

    def abstract_state(self, x_c):
        """The abstract state related to ``x_c``."""
        ...


def _single_valued(witness) -> bool:
    """True when the witness relates each concrete state to at most one abstract state. Having
    ``abstract_state`` is not enough: :class:`BoxMembership` has it to name one of many."""
    if isinstance(witness, ComposedWitness):
        return _single_valued(witness.inner) and _single_valued(witness.outer)
    return isinstance(witness, FunctionalWitness) and getattr(witness, "single_valued", True)


def functional_image(witness, x_c):
    """The abstract state a functional witness relates to ``x_c``, or None when ``x_c`` is
    outside the witness's domain (no abstract state is related to it). Errors other than
    "outside the domain" (a point of the wrong dimension) are raised."""
    try:
        x_a = witness.abstract_state(x_c)
    except ValueError as e:
        if "outside" not in str(e):
            raise
        return None
    return x_a if witness.contains(x_c, x_a) else None


@dataclass(frozen=True)
class Identity:
    """:math:`R = \\{(x, x)\\}` (thesis Prop. 15, between :math:`T_{data}` and
    :math:`T_{sys}`)."""

    name: str = field(default="identity", init=False)

    def contains(self, x_c, x_a) -> bool:
        """True when the two states are equal."""
        return bool(np.array_equal(np.asarray(x_c), np.asarray(x_a)))

    def abstract_state(self, x_c):
        """The state itself."""
        return x_c

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "witness", "name": self.name}


def _covers(partition, x) -> np.ndarray:
    """Per row of ``x``: whether the partition has a cell containing it. Uses the
    partition's ``covers`` when it has one, else asks ``index_of`` row by row (a partition
    of the protocol raises ValueError outside its cells)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    d = getattr(partition, "ndim", None)
    if d is not None and x.shape[1] != int(d):
        raise ValueError(f"points have dimension {x.shape[1]}, partition has {int(d)}")
    f = getattr(partition, "covers", None)
    if f is not None:
        return np.asarray(f(x), dtype=bool).reshape(-1)
    out = np.ones(x.shape[0], dtype=bool)
    for i, row in enumerate(x):
        try:
            partition.index_of(row[None, :])
        except ValueError:
            out[i] = False
    return out


def _partition_shape(partition) -> list:
    """The partition's grid shape when it has one, else ``[n_cells]`` (one flat axis)."""
    shape = getattr(partition, "shape", None)
    return list(shape) if shape is not None else [int(partition.n_cells)]


@dataclass(frozen=True, eq=False)
class CellMembership:
    """:math:`R = \\{(x, q) : x \\in X_q\\}` for a partition of the state space (thesis,
    proof of Thm. 3, which writes the pairs as :math:`(q, x)`). Functional: :math:`q(x)` is
    the flat index of the cell of :math:`x` (C order for a grid), as the partition's
    ``index_of`` gives it, so a point on a cell boundary belongs to one cell only.

    Any partition of the protocol :class:`~ddma.core.Partition` works (M1 review D6):
    membership asks the partition's ``covers`` when it has one, else ``index_of``."""

    partition: Any
    name: str = field(default="cell_membership", init=False)

    def abstract_state(self, x_c):
        """Flat index of the cell of each row of ``x_c`` (an int for one point); a point no
        cell contains raises ValueError ("outside")."""
        x = np.asarray(x_c, dtype=float)
        single = x.ndim <= 1
        X = np.atleast_2d(x)
        if not np.all(_covers(self.partition, X)):
            raise ValueError("some points lie outside the partitioned set")
        idx = np.asarray(self.partition.index_of(X)).reshape(-1)
        return int(idx[0]) if single else idx

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in a cell of the partition and that cell is ``x_a``."""
        x = np.atleast_2d(np.asarray(x_c, dtype=float))
        if not np.all(_covers(self.partition, x)):
            return False
        return bool(np.all(self.abstract_state(x) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the partition by its shape (``[n_cells]`` for a
        partition with no grid shape)."""
        return {"type": "witness", "name": self.name, "shape": _partition_shape(self.partition)}


@dataclass(frozen=True, eq=False)
class CornerOrder:
    """:math:`R = \\{(x, q) : x \\preceq x^q_2\\}` (``corner="upper"``) or
    :math:`R = \\{(q, x) : x^q_1 \\preceq x\\}` (``corner="lower"``), for the cells of a
    partition with lower and upper corners :math:`x^q_1, x^q_2` in an orthant order
    :math:`x \\preceq y \\iff \\sigma_i x_i \\le \\sigma_i y_i` (``signs``): the relations
    of Saoud et al. 2026, proof of Thm. 2, eqs. (9) and (10). Not functional: a state is
    related to every cell whose corner lies above (below) it.

    The partition gives ``corner(q, which)`` (corners in the order, :math:`\\mp\\infty`
    where a cell is unbounded) and ``covers``/``index_of``. Every state of a cell lies
    below its upper corner and above its lower corner, so the relation contains cell
    membership (:attr:`includes_membership`): answers read per cell
    (:func:`ddma.core.answer_finite`) use only those pairs [elementary]."""

    partition: Any
    corner: str
    signs: tuple
    name: str = field(default="corner_order", init=False)
    includes_membership: bool = field(default=True, init=False)

    def __post_init__(self):
        if self.corner not in ("upper", "lower"):
            raise ValueError("corner must be 'upper' or 'lower'")
        object.__setattr__(self, "signs", tuple(np.asarray(self.signs, float).ravel().tolist()))

    def contains(self, x_c, x_a) -> bool:
        """True when the state ``x_c`` lies below the upper corner (above the lower corner)
        of cell ``x_a`` in the order."""
        x = np.asarray(x_c, dtype=float).reshape(-1)
        if not bool(np.all(_covers(self.partition, x.reshape(1, -1)))):
            return False
        c = np.asarray(self.partition.corner(int(x_a), self.corner), float).reshape(-1)
        s = np.asarray(self.signs, float)
        if self.corner == "upper":
            return bool(np.all(s * x <= s * c))
        return bool(np.all(s * c <= s * x))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "witness",
            "name": self.name,
            "corner": self.corner,
            "signs": list(self.signs),
            "shape": _partition_shape(self.partition),
        }


@dataclass(frozen=True, eq=False)
class PeriodicCellMembership(CellMembership):
    """:math:`R = \\{(x, q) : x \\in \\pi(X_q)\\}` for a grid with periodic axes
    ([reissig2017feedback], Thm. VIII.7): the coordinates on ``axes`` are reduced modulo the
    grid's extent on that axis before the cell is looked up, so a state is related to the
    cell that contains one of its shifted copies."""

    axes: tuple = ()
    name: str = field(default="periodic_cell_membership", init=False)

    def _wrap(self, x):
        x = np.array(x, dtype=float, copy=True)
        X = np.atleast_2d(x)
        lo, hi = np.asarray(self.partition.lo, float), np.asarray(self.partition.hi, float)
        for j in self.axes:
            X[:, j] = lo[j] + np.mod(X[:, j] - lo[j], hi[j] - lo[j])
        return X.reshape(x.shape)

    def abstract_state(self, x_c):
        """As :meth:`CellMembership.abstract_state`, after reducing the periodic
        coordinates."""
        return super().abstract_state(self._wrap(x_c))

    def contains(self, x_c, x_a) -> bool:
        """As :meth:`CellMembership.contains`, after reducing the periodic coordinates."""
        return super().contains(self._wrap(x_c), x_a)

    def to_dict(self) -> dict:
        """Plain-data form: the grid shape and the periodic axes."""
        d = super().to_dict()
        d["periodic_axes"] = [int(j) for j in self.axes]
        return d


@dataclass(frozen=True)
class BoxMembership:
    """:math:`R = \\{(x, (\\underline x, \\overline x)) : x \\in [\\underline x,
    \\overline x]\\}`: a concrete state and the embedding states whose box contains it
    ([makdesi2026embeddings], Sec. 4.2, relation :math:`R`, written with ordered pairs
    :math:`\\underline x \\le \\overline x` instead of the source's
    :math:`[\\min(x_1, x_2), \\max(x_1, x_2)]`).

    Not a function, but :meth:`abstract_state` returns one related state, the degenerate box
    :math:`(x, x)`, so :func:`ddma.core.check_relation` can play from there.
    """

    n: int
    name: str = field(default="box_membership", init=False)
    #: a state is related to many abstract states (every box that contains it)
    single_valued = False

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in the box ``x_a = concatenate([lo, hi])``."""
        x = np.asarray(x_c, dtype=float).reshape(-1)
        z = np.asarray(x_a, dtype=float).reshape(-1)
        if x.size != self.n or z.size != 2 * self.n:
            raise ValueError(f"expected a state of size {self.n} and a box of size {2 * self.n}")
        lo, hi = z[: self.n], z[self.n :]
        return bool(np.all(lo <= hi) and np.all(lo <= x) and np.all(x <= hi))

    def abstract_state(self, x_c):
        """The degenerate box :math:`(x, x)` (one related state per row)."""
        x = np.asarray(x_c, dtype=float)
        return np.concatenate([x, x], axis=-1)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "witness", "name": self.name, "n": self.n}


@dataclass(frozen=True, eq=False)
class BallWitness:
    """:math:`R = \\{(x_c, x_a) : \\|x_c - c(x_a)\\|_{(x_a)} \\le r(x_a)\\}`: a concrete state
    is related to an abstract state when it lies in a ball around the abstract state's centre.
    The relation of the lattice models (Pola-Girard-Tabuada 2008, Pola-Tabuada 2009,
    Girard-Pola-Tabuada 2010; theory register R-0042, R-0043, R-0044), where the abstract
    states are lattice points and the ball is a sublevel set of an incremental Lyapunov
    function or of a weighted infinity norm.

    ``centers`` (N, n): the lattice points in concrete coordinates. Abstract state ``s`` has
    centre ``centers[s // per_point]`` and sub-index ``j = s % per_point`` (``per_point`` > 1
    when the abstract state carries more than the point, e.g. the mode and dwell counter of
    Girard-Pola-Tabuada 2010, Thm. 4.2); ``radius`` (per_point,) gives :math:`r` per sub-index
    and ``which`` (per_point,) the index of its norm. ``norm``:

    - ``"quadratic"``: :math:`\\|e\\| = \\sqrt{e^\\top P_k e}` with ``P`` (K, n, n);
    - ``"inf"``: :math:`\\|e\\| = \\max_i |e_i| / s_{k,i}` with ``scale`` (K, n).

    Besides :meth:`contains`, :meth:`related` lists every abstract state related to a concrete
    state (a k-d tree over the centres, then the exact test), and :meth:`halfwidths` gives
    the half-widths of the bounding box of each ball, from which
    :func:`ddma.core.label_balls` makes conservative labels."""

    centers: Any
    radius: Any
    norm: str = "quadratic"
    P: Any = None
    scale: Any = None
    which: Any = None
    per_point: int = 1
    name: str = field(default="ball", init=False)

    def __post_init__(self):
        c = np.atleast_2d(np.asarray(self.centers, float))
        n = c.shape[1]
        k = int(self.per_point)
        r = np.broadcast_to(np.asarray(self.radius, float), (k,)).copy()
        w = np.zeros(k, np.int64) if self.which is None else np.asarray(self.which, np.int64)
        if w.shape != (k,):
            raise ValueError("which needs one entry per sub-index (per_point)")
        if self.norm == "quadratic":
            P = np.asarray(self.P, float)
            P = P[None] if P.ndim == 2 else P
            if P.shape[1:] != (n, n):
                raise ValueError("P must be (K, n, n) for states of dimension n")
            ev, V = np.linalg.eigh(P)
            if np.any(ev <= 0):
                raise ValueError("every P must be positive definite")
            object.__setattr__(self, "P", P)
            # P^(1/2), the Euclidean radius bound r / sqrt(lambda_min) and the bounding box
            object.__setattr__(self, "_root", np.einsum("kij,kj,klj->kil", V, np.sqrt(ev), V))
            object.__setattr__(self, "_euclid", r / np.sqrt(ev[w, 0]))
            diag = np.einsum("kii->ki", np.linalg.inv(P))
            object.__setattr__(self, "_half", r[:, None] * np.sqrt(diag[w]))
        elif self.norm == "inf":
            S = np.atleast_2d(
                np.asarray(self.scale if self.scale is not None else np.ones(n), float)
            )
            if S.shape[1] != n or np.any(S <= 0):
                raise ValueError("scale must be (K, n) with positive entries")
            object.__setattr__(self, "scale", S)
            object.__setattr__(self, "_half", r[:, None] * S[w])
            object.__setattr__(self, "_euclid", np.linalg.norm(self._half, axis=1))
        else:
            raise ValueError("norm must be 'quadratic' or 'inf'")
        object.__setattr__(self, "centers", c)
        object.__setattr__(self, "radius", r)
        object.__setattr__(self, "which", w)
        object.__setattr__(self, "per_point", k)
        object.__setattr__(self, "_tree", None)

    @property
    def n_states(self) -> int:
        """Number of abstract states (centres times ``per_point``)."""
        return len(self.centers) * self.per_point

    def distance(self, x_c, states) -> np.ndarray:
        """The ball's norm of :math:`x_c - c(s)` for each abstract state ``s`` of ``states``
        (``x_c`` one state, or one row per state)."""
        s = np.asarray(states, np.int64).reshape(-1)
        x = np.asarray(x_c, float)
        e = (x if x.ndim == 2 else x.reshape(1, -1)) - self.centers[s // self.per_point]
        k = self.which[s % self.per_point]
        if self.norm == "quadratic":
            v = np.einsum("sij,sj->si", self._root[k], e)
            return np.linalg.norm(v, axis=1)
        return np.max(np.abs(e) / self.scale[k], axis=1)

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in the ball of the abstract state ``x_a`` (an index)."""
        s = int(np.asarray(x_a).reshape(-1)[0])
        if not 0 <= s < self.n_states:
            return False
        r = self.radius[s % self.per_point]
        return bool(self.distance(x_c, [s])[0] <= r * (1 + 1e-12))

    def related(self, x_c) -> np.ndarray:
        """All abstract states related to the concrete state ``x_c``, as indices."""
        from scipy.spatial import cKDTree

        if self._tree is None:
            object.__setattr__(self, "_tree", cKDTree(self.centers))
        x = np.asarray(x_c, float).reshape(-1)
        pts = np.asarray(self._tree.query_ball_point(x, float(self._euclid.max()) * (1 + 1e-9)))
        if pts.size == 0:
            return np.zeros(0, np.int64)
        s = (pts[:, None] * self.per_point + np.arange(self.per_point)[None, :]).reshape(-1)
        d = self.distance(x, s)
        return np.sort(s[d <= self.radius[s % self.per_point] * (1 + 1e-12)])

    def halfwidths(self, states=None) -> np.ndarray:
        """Half-widths (len(states), n) of the bounding box of each ball (all states when
        ``states`` is None): exact for both norms (quadratic: :math:`r\\sqrt{(P^{-1})_{ii}}`)."""
        if states is None:
            states = np.arange(self.n_states)
        s = np.asarray(states, np.int64).reshape(-1)
        return self._half[s % self.per_point]

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "witness",
            "name": self.name,
            "norm": self.norm,
            "n_points": int(len(self.centers)),
            "per_point": int(self.per_point),
            "radius": [float(v) for v in self.radius],
        }


@dataclass(frozen=True, eq=False)
class ComposedWitness:
    """:math:`R_2 \\circ R_1 = \\{(x_c, x_a) : \\exists x_m, (x_c, x_m) \\in R_1, (x_m, x_a)
    \\in R_2\\}` for two functional witnesses (``inner`` from concrete to middle, ``outer``
    from middle to abstract); it is functional again."""

    inner: Any
    outer: Any
    name: str = field(default="composed", init=False)

    def abstract_state(self, x_c):
        """``outer.abstract_state(inner.abstract_state(x_c))``."""
        return self.outer.abstract_state(self.inner.abstract_state(x_c))

    def contains(self, x_c, x_a) -> bool:
        """True when the composed map sends ``x_c`` to ``x_a``."""
        return bool(np.array_equal(np.asarray(self.abstract_state(x_c)), np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "witness",
            "name": self.name,
            "inner": self.inner.to_dict(),
            "outer": self.outer.to_dict(),
        }


def compose_witnesses(inner, outer):
    """Composition of two witnesses, or None when it has no computable form.

    The identity is a unit; two functional witnesses compose to a :class:`ComposedWitness`.
    """
    if inner is None or outer is None:
        return None
    if isinstance(inner, Identity):
        return outer
    if isinstance(outer, Identity):
        return inner
    if isinstance(inner, FunctionalWitness) and isinstance(outer, FunctionalWitness):
        return ComposedWitness(inner, outer)
    return None


# ----------------------------------------------------------------------------- interfaces


@runtime_checkable
class Interface(Protocol):
    """The concrete inputs that answer an abstract input."""

    name: str

    def concrete_inputs(self, x_c, x_a, u_a):
        """One input, a set of inputs, or a distribution over inputs."""
        ...


@dataclass(frozen=True)
class SameInput:
    """:math:`u_c = u_a` (thesis Prop. 15; Reissig et al. 2017)."""

    name: str = field(default="same_input", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The abstract input itself."""
        return u_a

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "interface", "name": self.name}


@dataclass(frozen=True, eq=False)
class CellInputs:
    """Any :math:`u \\in U_p` answers the input cell :math:`p` (proof of thesis Thm. 3).

    :meth:`concrete_inputs` returns the cell :math:`U_p`: a :class:`~ddma.core.Box` for a
    :class:`ddma.RectangularPartition`, the one-point :class:`~ddma.core.FiniteSet`
    :math:`\\{u_p\\}` for a :class:`ddma.FinitePointPartition` (roadmap M1.3), and in general
    ``partition.cell(p)``.
    """

    partition: Any
    name: str = field(default="cell_inputs", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The input cell :math:`U_p` of the flat index ``u_a`` (a box for a rectangular
        partition, as ``partition.cell``)."""
        return self.partition.cell(int(u_a))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the partition by its shape (``[n_cells]`` for a
        partition with no grid shape)."""
        return {"type": "interface", "name": self.name, "shape": _partition_shape(self.partition)}


@dataclass(frozen=True, eq=False)
class InputPoints:
    """Abstract input :math:`p` is answered by the single concrete input :math:`u_p`, row
    ``p`` of ``points`` (k, m). Used for the lattice models: the constant inputs on the
    input lattice of Pola-Girard-Tabuada 2008 (Sec. 4-5), the modes of
    Girard-Pola-Tabuada 2010, and for Pola-Tabuada 2009 the input whose reach is nearest a
    control label (the labels of Def. 5.1 are state-space lattice points; answering label
    ``a`` with that input is ddma's choice, consistent with the proof of Thm. 5.2), and
    for other finite abstractions with a list of input points. Unlike
    :class:`CellInputs` with a :class:`ddma.FinitePointPartition`, the points need not be
    distinct. :meth:`concrete_inputs` returns the one-point :class:`~ddma.core.FiniteSet`
    :math:`\\{u_p\\}`."""

    points: Any
    name: str = field(default="input_points", init=False)

    def __post_init__(self):
        object.__setattr__(self, "points", np.atleast_2d(np.asarray(self.points, float)))

    def concrete_inputs(self, x_c, x_a, u_a):
        """:math:`\\{u_p\\}` for the index ``u_a``."""
        from ..geometry.sets import FiniteSet

        return FiniteSet(self.points[int(u_a)][None, :])

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "interface", "name": self.name, "n_inputs": int(len(self.points))}


@dataclass(frozen=True, eq=False)
class OrderedInputPoints(InputPoints):
    """:class:`InputPoints` whose inputs are compared in an orthant order ``signs``
    (:math:`u \\preceq u' \\iff \\sigma_i u_i \\le \\sigma_i u'_i`): abstract input
    :math:`p` is answered by :math:`u_p`. The interface of an
    ``upper_alternating_simulation`` (Saoud et al. 2026, Def. 3, which compares inputs in
    the input order in conditions (iii) and (iv))."""

    signs: Any = None
    name: str = field(default="ordered_input_points", init=False)

    def __post_init__(self):
        super().__post_init__()
        s = np.asarray(self.signs, float).reshape(-1)
        if s.size != self.points.shape[1] or not np.all(np.isin(s, (-1.0, 1.0))):
            raise ValueError("signs: one +1 or -1 per input coordinate")
        object.__setattr__(self, "signs", tuple(s.tolist()))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {**super().to_dict(), "signs": list(self.signs)}


@dataclass(frozen=True, eq=False)
class StateInputPoints:
    """The concrete input is fixed by the **abstract state**: at abstract state ``s`` every
    abstract input is answered by row ``which[s % per_point]`` of ``points`` (k, m). The
    abstract input then only chooses among abstract successors. Used for the dwell-counter
    model of Girard-Pola-Tabuada 2010 (Thm. 4.2) as ddma numbers it
    (:meth:`ddma.methods.switched_symbolic.SwitchedSymbolicModel.finite_transitions`): state
    :math:`(q, p, i)` flows with its mode :math:`p` and the abstract input is the mode of the
    next period. :meth:`concrete_inputs` returns the one-point
    :class:`~ddma.core.FiniteSet`. Since the applied input is not named by the abstract
    input, input propositions of an automaton goal have no exact labels here
    (``inputs_follow_abstract_input`` is False; :func:`ddma.core.tracking_controller`
    refuses them)."""

    inputs_follow_abstract_input = False
    points: Any
    which: Any
    per_point: int = 1
    name: str = field(default="state_input_points", init=False)

    def __post_init__(self):
        object.__setattr__(self, "points", np.atleast_2d(np.asarray(self.points, float)))
        object.__setattr__(self, "which", np.asarray(self.which, np.int64).reshape(-1))
        if self.which.shape != (int(self.per_point),):
            raise ValueError("which needs one entry per sub-index (per_point)")

    def concrete_inputs(self, x_c, x_a, u_a):
        """:math:`\\{u_{w(x_a)}\\}`, whatever ``u_a`` is."""
        from ..geometry.sets import FiniteSet

        s = int(np.asarray(x_a).reshape(-1)[0])
        return FiniteSet(self.points[self.which[s % self.per_point]][None, :])

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "interface", "name": self.name, "n_inputs": int(len(self.points)),
                "per_point": int(self.per_point)}  # fmt: skip


@dataclass(frozen=True)
class InputBox:
    """An abstract input is a box of inputs :math:`(\\underline u, \\overline u)` and any
    :math:`u` in it answers ([makdesi2026embeddings], eq. (7): the refinement input map
    :math:`\\rho(u_1, u_2) \\in [\\min(u_1, u_2), \\max(u_1, u_2)]`).
    :meth:`concrete_inputs` returns that box as a :class:`~ddma.core.Box`."""

    m: int
    name: str = field(default="input_box", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The box :math:`[\\underline u, \\overline u]` of ``u_a = concatenate([lo, hi])``."""
        from ..geometry.sets import Box

        v = np.asarray(u_a, dtype=float).reshape(-1)
        if v.size != 2 * self.m:
            raise ValueError(f"an abstract input has {2 * self.m} entries (lower, upper)")
        return Box(v[: self.m], v[self.m :])

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "interface", "name": self.name, "m": self.m}


@dataclass(frozen=True, eq=False)
class ComposedInterface:
    """Abstract input to middle inputs (``outer``), then to concrete inputs (``inner``).

    Only built when the middle answer is a single input; a set-valued middle answer needs a
    choice rule, which no cited result gives yet, so composition returns None then.
    """

    inner: Any
    outer: Any
    name: str = field(default="composed", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """``inner.concrete_inputs(x_c, x_m, outer.concrete_inputs(x_m, x_a, u_a))``; the
        middle state is not known here, so both parts must ignore it."""
        u_m = self.outer.concrete_inputs(None, x_a, u_a)
        return self.inner.concrete_inputs(x_c, None, u_m)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "interface",
            "name": self.name,
            "inner": self.inner.to_dict(),
            "outer": self.outer.to_dict(),
        }


def compose_interfaces(inner, outer):
    """Composition of two interfaces (``outer``: abstract to middle, ``inner``: middle to
    concrete), or None. :class:`SameInput` is a unit; other pairs give None for now."""
    if inner is None or outer is None:
        return None
    if isinstance(inner, SameInput):
        return outer
    if isinstance(outer, SameInput):
        return inner
    return None


# ----------------------------------------------------------------------------- relation


@dataclass(frozen=True, eq=False)
class Relation:
    """Which relation holds, in which direction, and how it is represented.

    - ``kind``: key of the relation-kind registry (:func:`relation_kinds`).
    - ``left``: ``"concrete"`` or ``"abstract"``, the system on the left of the symbol.
    - ``output_match``: condition (ii); None only for a kind with no output condition.
    - ``precision``: :class:`Precision` :math:`(\\varepsilon, \\delta)`.
    - ``witness``: :math:`R` as (concrete, abstract) pairs; None when a theorem asserts
      :math:`R` without a computable form.
    - ``interface``: abstract to concrete inputs; required by kinds that refine controllers.
    - ``two_sided``: the inverse relation holds with the roles of the systems swapped
      (a bisimulation of the kind).
    - ``coverage``: None when the move condition holds for every related pair; a
      :class:`~ddma.core.MostStates` when it may fail on a small part of each cell (only
      for a partial kind, :attr:`RelationKind.partial`).

    The relation does not hold its two systems: an :class:`~ddma.core.Abstraction` does.
    """

    kind: str
    left: str
    output_match: Any = None
    precision: Precision = field(default_factory=Precision)
    witness: Any = None
    interface: Any = None
    two_sided: bool = False
    coverage: Any = None

    def __post_init__(self):
        if self.left not in SIDES:
            raise ValueError(f"left must be one of {SIDES}")
        k = relation_kind(self.kind)  # raises for an unregistered kind
        if self.coverage is not None and not k.partial:
            raise RelationError(
                f"{self.kind} asks its move condition of every related pair; a relation that "
                "holds for most states is of another kind (e.g. pac_alternating_simulation)"
            )

    @property
    def kind_record(self) -> RelationKind:
        """The registry entry of :attr:`kind`."""
        return relation_kind(self.kind)

    @property
    def transfers(self) -> frozenset:
        """What transfers from the abstract to the concrete system for this kind and this
        value of ``left`` (registry; never from the kind alone). A two-sided relation also
        holds with the roles swapped, so it transfers what both sides give."""
        t = self.kind_record.transfers
        out = t.get(self.left, frozenset())
        if self.two_sided:
            other = "abstract" if self.left == "concrete" else "concrete"
            out = out | t.get(other, frozenset())
        return out

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "relation",
            "kind": self.kind,
            "left": self.left,
            "output_match": None if self.output_match is None else self.output_match.to_dict(),
            "precision": self.precision.to_dict(),
            "witness": None if self.witness is None else self.witness.to_dict(),
            "interface": None if self.interface is None else self.interface.to_dict(),
            "two_sided": bool(self.two_sided),
            **({} if self.coverage is None else {"coverage": self.coverage.to_dict()}),
        }


# ----------------------------------------------------------------------------- registry


@dataclass(frozen=True, eq=False)
class RelationKind:
    """An entry of the relation-kind registry.

    - ``key``, ``symbol`` (LaTeX), ``usual_left`` (the side the source writes on the left);
    - ``transfers``: per value of ``left``, what goes from the abstract to the concrete
      system (subset of :data:`TRANSFERS`);
    - ``start``: form of condition (i): ``"initial_states"``, ``"strict"`` (every concrete
      state related), ``"initial_distributions"``, ``"first_states_at_a_cost"`` (any pair, whose
      storage is added to the bound; :class:`~ddma.core.EnergyBound`) or ``"none"``;
    - ``output_condition``: whether condition (ii) exists for this kind;
    - ``needs_interface``: whether a relation of this kind must carry an interface;
    - ``sources``: citations of the definition and of each transfer result;
    - ``check``: ``check(concrete, abstract, relation)`` raises :class:`RelationError` when
      a side condition of the definition fails, or ``NotImplementedError`` while the kind's
      side conditions are not implemented (then no relation of the kind can be built);
    - ``stochastic``: whether relations of the kind may have :math:`\\delta > 0`
      (:class:`Precision`); only a stochastic kind has a probability error;
    - ``refine``: ``refine(controller, abstraction) -> RefinedController``, the kind's
      controller-refinement rule (called by :func:`ddma.core.refine` after it has checked
      that the relation transfers ``"control"``), or None if the kind has none;
    - ``play``: per value of ``left``, a :class:`Player` with the conditions the sampling
      falsifier :func:`ddma.core.check_relation` plays for the kind (empty: none);
    - ``compose``: ``compose(inner_abstraction, outer_abstraction) -> Relation | None``,
      the kind's cited composition rule, or None if it has none; ``compose_sources``
      cites that rule and ``compose_results`` gives its theory-register IDs;
    - ``transfer_conditions``: restrictions on what transfers (e.g. lower-closed
      specifications only), empty when there are none;
    - ``results``: theory-register IDs (``docs/theory/index.md``) of the transfer results;
    - ``partial``: the move condition is asked of most states only; every relation of the
      kind states how many (:attr:`Relation.coverage`), and the kind transfers none of
      ``"control"``, ``"verification"`` and ``"negative"``, which speak of every state;
    - ``goals``: per side and per transfer, the features of a goal the kind keeps (names in
      :func:`ddma.core.goal_features`), read by :func:`ddma.core.carry_over`. A transfer with no
      entry carries no goal: state one only with a citation in ``sources`` or ``goal_sources``;
    - ``goal_conditions``: per transfer, what must be true besides, as text; ``goal_sources``,
      ``goal_results``: citations and theory-register IDs of the transfer of goals (default
      ``sources`` and none);
    - ``probability_error``: for a kind that transfers with a probability, how far the
      probability of a goal can move (a name in
      :data:`ddma.core.relation.relations.PROBABILITY_ERRORS`); without it no goal is known to carry
      over with a probability.
    """

    key: str
    symbol: str
    usual_left: str
    transfers: Mapping
    start: str
    output_condition: bool
    needs_interface: bool
    sources: tuple
    check: Callable | None = None
    compose: Callable | None = None
    compose_sources: tuple = ()
    transfer_conditions: str = ""
    results: tuple = ()
    compose_results: tuple = ()
    stochastic: bool = False
    refine: Callable | None = None
    play: Mapping = field(default_factory=dict)
    partial: bool = False
    goals: Mapping = field(default_factory=dict)
    goal_conditions: Mapping = field(default_factory=dict)
    goal_sources: tuple = ()
    goal_results: tuple = ()
    probability_error: str = ""

    def to_dict(self) -> dict:
        """Plain-data form, the same fields as the JSON table (the hooks ``check``,
        ``refine`` and ``play`` are code and are not part of it)."""
        return {
            "key": self.key,
            "symbol": self.symbol,
            "usual_left": self.usual_left,
            "transfers": {k: sorted(v) for k, v in self.transfers.items()},
            "start": self.start,
            "output_condition": self.output_condition,
            "needs_interface": self.needs_interface,
            "compose": None
            if self.compose is None
            else {
                "rule": self.key,
                "sources": [s.to_dict() for s in self.compose_sources],
                "results": list(self.compose_results),
            },
            "sources": [s.to_dict() for s in self.sources],
            "transfer_conditions": self.transfer_conditions,
            "results": list(self.results),
            "stochastic": bool(self.stochastic),
            **({"partial": True} if self.partial else {}),
            "goals": {
                side: {t: sorted(v) for t, v in kept.items()} for side, kept in self.goals.items()
            },
            "goal_conditions": dict(self.goal_conditions),
            "goal_sources": [s.to_dict() for s in self.goal_sources],
            "goal_results": list(self.goal_results),
            **({"probability_error": self.probability_error} if self.probability_error else {}),
        }


_REGISTRY: dict[str, RelationKind] = {}


def register_relation_kind(kind: RelationKind, replace: bool = False) -> RelationKind:
    """Add a kind to the registry (open: a method module may add its own).

    A kind needs at least one source, ``transfers`` entries for both sides drawn from the
    registered transfers (:func:`registered_transfers`), and a ``check``; the keys of
    ``play`` must be sides. Re-registering a key raises unless ``replace``.
    """
    if kind.key in _REGISTRY and not replace:
        raise ValueError(f"relation kind {kind.key!r} is already registered")
    if not kind.sources:
        raise ValueError("a relation kind is registered only with a citation")
    if kind.usual_left not in SIDES or set(kind.transfers) - set(SIDES):
        raise ValueError(f"usual_left and the keys of transfers must be in {SIDES}")
    for v in kind.transfers.values():
        if set(v) - set(_TRANSFERS):
            raise ValueError(
                f"transfers must be drawn from {sorted(_TRANSFERS)} (register_transfer adds one)"
            )
    if set(kind.play) - set(SIDES):
        raise ValueError(f"the keys of play must be in {SIDES}")
    if kind.stochastic and any(kind.transfers.values()) and not kind.transfer_conditions:
        raise ValueError(
            "a stochastic kind transfers answers only up to its probability error: state that "
            "in transfer_conditions (e.g. Haesaert et al. 2017, Thm. 3)"
        )
    if kind.partial and set().union(*kind.transfers.values()) & _EVERY_STATE:
        raise ValueError(
            "a partial kind says nothing about the states it leaves out, so it cannot transfer "
            f"{sorted(_EVERY_STATE)} (R-0097)"
        )
    if kind.refine is not None and not callable(kind.refine):
        raise ValueError("refine must be callable(controller, abstraction)")
    if kind.check is None:
        raise ValueError("a relation kind needs a check of its side conditions")
    if kind.probability_error and kind.probability_error not in PROBABILITY_ERRORS:
        raise ValueError(f"probability_error must be one of {sorted(PROBABILITY_ERRORS)}")
    if kind.compose is not None and not kind.compose_sources:
        raise ValueError("a composition rule is registered only with a citation")
    for side, kept in kind.goals.items():
        extra = set(kept) - set(kind.transfers.get(side, ()))
        if extra:
            raise ValueError(
                f"goals of {kind.key!r} name {sorted(extra)}, which the kind does not transfer "
                f"with the {side} system on the left"
            )
    object.__setattr__(
        kind, "goals", {s: {t: frozenset(v) for t, v in g.items()} for s, g in kind.goals.items()}
    )
    object.__setattr__(kind, "goal_results", _results(kind.goal_results))
    object.__setattr__(kind, "results", _results(kind.results))
    object.__setattr__(kind, "compose_results", _results(kind.compose_results))
    _REGISTRY[kind.key] = kind
    return kind


def relation_kind(key: str) -> RelationKind:
    """The registered kind ``key`` (``KeyError`` with the known keys otherwise)."""
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown relation kind {key!r}; known: {sorted(_REGISTRY)}") from None


def relation_kinds() -> dict[str, RelationKind]:
    """All registered kinds by key."""
    return dict(_REGISTRY)


# --------------------------------------------------------------- side conditions and rules


def _generic_check(concrete, abstract, relation: Relation) -> None:
    """Side conditions every kind shares."""
    k = relation.kind_record
    if k.output_condition and relation.output_match is None:
        raise RelationError(f"{k.key} has an output condition: give an output_match")
    if not k.output_condition and relation.output_match is not None:
        raise RelationError(f"{k.key} has no output condition: output_match must be None")
    if k.needs_interface and relation.interface is None:
        raise RelationError(f"{k.key} refines controllers through an interface: give one")
    if relation.precision.delta != 0 and not k.stochastic:
        raise RelationError(
            f"delta != 0 is only meaningful for a stochastic relation; {k.key!r} is not one"
        )
    if k.partial and not isinstance(relation.coverage, MostStates):
        raise RelationError(f"{k.key} holds for most states only: give a coverage (MostStates)")
    if isinstance(relation.precision.epsilon, EnergyBound):
        wrong = sorted(set().union(*k.transfers.values()) & _AT_INSTANTS)
        if wrong:
            raise RelationError(
                f"{k.key} transfers {wrong}, which speak of single instants; an energy bound "
                "speaks of whole runs (kinds energy_similarity, energy_abstraction)"
            )
    exact = Precision(relation.precision.epsilon).exact  # delta is about the moves
    if isinstance(relation.output_match, (Equal, OutputInclusion)) and not exact:
        raise RelationError(f"output match {relation.output_match.name!r} needs epsilon = 0")
    _check_precision(concrete, abstract, relation)
    if isinstance(relation.output_match, OutputInclusion):
        # outputs of the two sides live in different sets: points and boxes of points
        # (see OutputInclusion.matches), whichever side is simulated
        ys = abstract.output_space
        if not (isinstance(ys, BoxSubsets) and same_set(ys.base, concrete.output_space)):
            raise RelationError(
                "output match 'inclusion' needs the abstract output space to be the boxes "
                "(BoxSubsets) of the concrete output space"
            )
    elif k.output_condition and relation.output_match is not None:
        if not same_set(concrete.output_space, abstract.output_space):
            raise RelationError(
                f"{k.key} with output match {relation.output_match.name!r} compares outputs "
                "in one common output set; the two systems have different output spaces"
            )


def _value_fits(match, value) -> str:
    """Why ``value`` (one step's precision value) does not fit the output match, or ``""``."""
    if isinstance(value, EnergyBound) != isinstance(match, EnergyDistance):
        return "an EnergyBound and the output match EnergyDistance go together"
    if isinstance(match, Deviation):
        return "" if isinstance(value, ErrorRange) else "a deviation needs an error range"
    if isinstance(match, Distance):
        if isinstance(value, ErrorRange):
            return "a distance takes a scalar or a vector epsilon, not an error range (Deviation)"
        if np.ndim(value) and not isinstance(match.metric, NormMetric):
            return "a vector epsilon is a per-output bound: it needs the default norm metric"
    return ""


#: kinds whose transfer needs of the output condition only that it holds at every related pair, so
#: also with a clock in the output (control: R-0236; runs: the same induction with Tabuada 2009,
#: Def. 9.2 [elementary])
_WITH_CLOCK = frozenset({"simulation", "alternating_simulation"})


def _check_precision(concrete, abstract, relation: Relation) -> None:
    """The precision value fits the output match: an error range only with :class:`Deviation`,
    a per-step precision only with :class:`AtStep` on systems with a step counter and the same
    horizon, a timed error only with :class:`~ddma.core.TimedOutputs` on systems with a clock,
    a vector epsilon only with a per-output norm."""
    m, eps = relation.output_match, relation.precision.epsilon
    if m is None:
        return
    if isinstance(eps, PerStep) and not isinstance(m, AtStep):
        raise RelationError("a per-step precision needs the output match AtStep")
    if isinstance(m, AtStep):
        for side in (concrete, abstract):
            if not isinstance(side, StepCounted):
                raise RelationError(
                    "AtStep compares outputs (k, y): both systems need a step counter "
                    "(ddma.core.with_step_counter)"
                )
        if concrete.horizon != abstract.horizon:
            raise RelationError("the two systems have different horizons")
        if isinstance(eps, PerStep) and eps.horizon != concrete.horizon:
            raise RelationError(
                f"the precision has values up to step {eps.horizon}, the systems stop at "
                f"step {concrete.horizon}"
            )
        m = m.inner
        if isinstance(m, (Equal, OutputInclusion)) and not relation.precision.exact:
            raise RelationError(f"output match {m.name!r} needs epsilon = 0 at every step")
    if isinstance(m, TimedOutputs) != isinstance(eps, TimedError):
        raise RelationError("a TimedError and the output match TimedOutputs go together")
    if isinstance(m, TimedOutputs):
        if relation.kind not in _WITH_CLOCK:
            raise RelationError(
                f"{relation.kind} is not known to carry anything over between systems with a "
                f"clock in the output; known: {sorted(_WITH_CLOCK)}"
            )
        if not (isinstance(concrete, Clocked) and isinstance(abstract, Clocked)):
            raise RelationError(
                "TimedOutputs compares outputs (t, y): both systems need a clock "
                "(ddma.core.with_clock)"
            )
        m, eps = m.inner, eps.value
        if isinstance(m, (Equal, OutputInclusion)) and not value_exact(eps):
            raise RelationError(f"output match {m.name!r} needs an output error of 0")
        if isinstance(m, OutputInclusion):
            raise RelationError("outputs that are sets are not built for systems with a clock")
    values = eps.values if isinstance(eps, PerStep) else (eps,)
    for v in values:
        why = _value_fits(m, v)
        if why:
            raise RelationError(why)
    if isinstance(m, Deviation) and not all(
        isinstance(v, ErrorRange) for v in values
    ):  # pragma: no cover - caught by _value_fits
        raise RelationError("a deviation needs an error range")


def _check_simulation_like(concrete, abstract, relation: Relation) -> None:
    """(Alternating) simulation: the shared conditions, and one common output set
    (Tabuada 2009, Def. 4.7, 4.19; thesis Def. 10, 11)."""
    _generic_check(concrete, abstract, relation)


def _one_input(answer):
    """The single concrete input of an interface answer (a point, a one-point
    :class:`~ddma.core.FiniteSet` or a degenerate :class:`~ddma.core.Box`), or None when the
    answer is a set of several inputs."""
    pts = getattr(answer, "points", None)
    if pts is not None:
        return np.asarray(pts, float)[0] if len(pts) == 1 else None
    lo, hi = getattr(answer, "lo", None), getattr(answer, "hi", None)
    if lo is not None and hi is not None:
        return np.asarray(lo, float) if np.array_equal(lo, hi) else None
    return np.atleast_1d(np.asarray(answer, float))


def _check_upper_alternating(concrete, abstract, relation: Relation) -> None:
    """Upper alternating simulation ([saoud2026complete], Def. 3, :math:`S_2
    \\preccurlyeq^\\varepsilon_u S_1` with :math:`S_2` the system on the left): the side
    conditions that do not depend on the dynamics.

    - The outputs are compared in an order (:class:`OrderedOutputs`) in one common output
      set, the left system's output being the upper one (condition (ii)).
    - The interface is :class:`OrderedInputPoints` (abstract input :math:`p` is the
      concrete input :math:`u_p`; the input order), and the concrete input set is a
      bounded box (compact, Sec. II-A).
    - Abstraction on the left (an upper abstraction): every :math:`u_p` lies in the
      concrete input set (Thm. 1 needs the abstract controller's inputs in it; this gives
      :math:`U_2 \\subseteq {\\uparrow} U_1` of condition (iii) too).
    - System on the left (a lower abstraction): :math:`U_1 \\subseteq {\\uparrow} U_2`
      of condition (iii) in ddma's reading for a box: the least concrete input in the order
      lies above some :math:`u_p`.

    The second half of (iii), condition (iv) and the enabled inputs involve the transition
    functions: the relation's guarantee asserts them, they are not checked here."""
    _generic_check(concrete, abstract, relation)
    om, itf = relation.output_match, relation.interface
    if not isinstance(om, OrderedOutputs):
        raise RelationError("an upper alternating simulation compares outputs in an order")
    other = "concrete" if relation.left == "abstract" else "abstract"
    if om.lower != other:
        raise RelationError(
            "the output of the system on the left must be the upper one (Def. 3 (ii)): "
            f"give OrderedOutputs(lower={other!r})"
        )
    if not isinstance(itf, OrderedInputPoints):
        raise RelationError("an upper alternating simulation needs OrderedInputPoints")
    U = getattr(concrete, "input_space", None)
    lo, hi = getattr(U, "lo", None), getattr(U, "hi", None)
    if lo is None or hi is None or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise RelationError("the concrete input set must be a bounded box (compact)")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.size != itf.points.shape[1]:
        raise RelationError("the input points and the concrete input set differ in dimension")
    s = np.asarray(itf.signs, float)
    if relation.left == "abstract":
        inside = np.all((itf.points >= lo) & (itf.points <= hi), axis=1)
        if not inside.all():
            raise RelationError("every abstract input must lie in the concrete input set")
    else:
        least = np.where(s > 0, lo, hi)
        if not np.any(np.all(s * itf.points <= s * least, axis=1)):
            raise RelationError(
                "some abstract input must lie below the least concrete input in the order "
                "(Def. 3 (iii))"
            )


def _check_inputs_are_concrete(concrete, abstract, relation: Relation, name: str, source: str):
    """:math:`U_a \\subseteq U_c`: every abstract input is one input of the concrete input set,
    through the interface if there is one."""
    U1 = getattr(concrete, "input_space", None)
    U2 = getattr(abstract, "input_space", None)
    if U1 is None or not hasattr(U1, "contains"):
        raise RelationError(f"{name} needs a concrete input set with 'contains'")
    elements = getattr(U2, "elements", None)
    if elements is None:
        raise RelationError(f"{name} needs an enumerable abstract input set")
    if relation.interface is None and isinstance(U2, IndexSet):
        raise RelationError(
            "the abstract inputs are indices: give an interface that maps them to inputs"
        )
    for u_a in elements():
        u_c = u_a
        if relation.interface is not None:
            u_c = _one_input(relation.interface.concrete_inputs(None, None, u_a))
            if u_c is None:
                raise RelationError(
                    f"abstract input {u_a!r} is answered by several concrete inputs: U_a must "
                    f"be a subset of U_c for a {name} ({source})"
                )
        try:
            inside = bool(np.all(U1.contains(u_c)))
        except ValueError as e:  # e.g. an input of another dimension
            raise RelationError(f"abstract input {u_a!r}: {e}") from e
        if not inside:
            raise RelationError(
                f"abstract input {u_a!r} is not in the concrete input set (U_a must be a subset "
                f"of U_c, {source})"
            )


def _check_feedback_refinement(concrete, abstract, relation: Relation) -> None:
    """Feedback refinement ([reissig2017feedback], Def. V.2): the side conditions that do not
    depend on the dynamics.

    - The concrete system is on the left (:math:`S_1 \\preccurlyeq_Q S_2`, concrete first).
    - :math:`U_2 \\subseteq U_1`: every abstract input is one concrete input of the concrete
      input set. With an interface, each abstract input (an element of the abstract input
      space) is answered by a single input (a point, a one-point set or a degenerate box)
      that lies in ``concrete.input_space``; without one, the abstract inputs themselves lie
      in it. An answer that is a set of several inputs (an input cell) is refused: Def. V.2
      needs :math:`u_1 = u_2` (Sec. V, discussion after Def. V.2).
    - :math:`Q` is strict: for a :class:`CellMembership` witness, the partition covers the
      concrete state space (its ``covers_set`` says so, or a box-bounded set lies inside the
      partition's closed box). Other witnesses are not checked here.

    Conditions (i) and (ii) of Def. V.2 involve the transition functions; they are what the
    relation's guarantee asserts, not checked here. Def. V.2 is stated for simple systems
    (all states initial, output the state); the relation has no output condition, so the
    output maps of the records are not read. That the concrete system's successors stay in
    its state space wherever an abstract input is enabled (condition (i)) is the builder's
    business: see :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`."""
    _generic_check(concrete, abstract, relation)
    if relation.left != "concrete":
        raise RelationError("a feedback refinement relation has the concrete system on the left")
    _check_inputs_are_concrete(concrete, abstract, relation, "feedback refinement",
                               "Reissig et al. 2017, Def. V.2")  # fmt: skip
    w = relation.witness
    if isinstance(w, CellMembership):
        X1 = concrete.state_space
        covers_set = getattr(w.partition, "covers_set", None)
        if covers_set is not None:
            if covers_set(X1):
                return
            raise RelationError(
                "the cell relation is not strict, or this cannot be decided: the cells do not "
                "cover the concrete state space, factor by factor"
            )
        lo, hi = getattr(X1, "lo", None), getattr(X1, "hi", None)
        p_lo, p_hi = getattr(w.partition, "lo", None), getattr(w.partition, "hi", None)
        if lo is None or hi is None or p_lo is None or p_hi is None:
            raise RelationError(
                "cannot check that the cell relation is strict: the concrete state space and "
                "the partition must be box-bounded (lo, hi)"
            )
        if np.any(np.asarray(lo) < np.asarray(p_lo)) or np.any(np.asarray(hi) > np.asarray(p_hi)):
            raise RelationError(
                "the cell relation is not strict: the partition does not cover the concrete "
                "state space (restrict the concrete system to the partitioned box)"
            )


def _is_random(system) -> bool:
    """Whether the system record has random successors."""
    from ..capability import has
    from ..finite_model.random_abstraction import FiniteStochasticModel
    from ..system.stochastic import StochasticDynamics

    return has(system, StochasticDynamics) or has(system, FiniteStochasticModel)


def _refuse_uncertain(concrete, name: str, source: str) -> None:
    """The concrete system must be deterministic: no recorded disturbance, measurement noise or
    random noise, and no record of successor sets only."""
    from ..bound.dynamics import BoxDynamics, FiniteDynamics, PointDynamics, SetDynamics
    from ..capability import has
    from ..system.stochastic_ct import Generator

    why = f"a {name} is defined for a deterministic system; this"
    for what in ("disturbance", "measurement_noise", "noise"):
        if getattr(concrete, what, None) is not None:
            raise RelationError(f"{why} one has {what} ({source})")
    set_valued = [c for c in (SetDynamics, BoxDynamics, FiniteDynamics) if has(concrete, c)]
    if set_valued and not has(concrete, PointDynamics):
        raise RelationError(f"{why} record gives sets of successors ({source})")
    if _is_random(concrete) or has(concrete, Generator):
        raise RelationError(f"{why} one has random successors ({source})")


def _check_pac_alternating(concrete, abstract, relation: Relation) -> None:
    """Approximate alternating simulation for most states ([devonport2021symbolic], Def. 4,
    "PAC approximate alternating simulation relation" from the abstraction to the system): the
    side conditions that do not depend on the dynamics.

    - The abstraction is on the left, and the relation is one-sided.
    - The concrete system is deterministic (the source's Sec. II): no recorded disturbance,
      measurement noise or random noise, and no record of successor sets only.
    - Outputs are compared by a :class:`Distance` (condition (ii)) or are :class:`Equal`.
    - :math:`U_a \\subseteq U_c`: every abstract input is one concrete input, the same in
      every state. Condition (iii) of the source lets the concrete input depend on the related
      pair; its Theorems 1 and 2 use :math:`u_1 = u_2`, and so does ddma.
    - The witness is functional: each concrete state is related to at most one abstract state
      (the source calls such a relation deterministic).
    - A :class:`~ddma.core.MostStates` coverage (shared conditions).

    Condition (iii), the probability on each cell and its confidence are what the relation's
    guarantee asserts."""
    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract" or relation.two_sided:
        raise RelationError(
            "a pac_alternating_simulation has the abstraction on the left and is one-sided"
        )
    _refuse_uncertain(concrete, "pac_alternating_simulation", "Devonport et al. 2021, Sec. II")
    if relation.coverage.start != "cell":
        raise RelationError("a pac_alternating_simulation has one law per cell (start = 'cell')")
    if not isinstance(relation.output_match, (Equal, Distance)):
        raise RelationError("a pac_alternating_simulation compares outputs by Equal or a Distance")
    if not _single_valued(relation.witness):
        raise RelationError(
            "a pac_alternating_simulation relates each state to at most one abstract state: give "
            "a functional witness (e.g. CellMembership)"
        )
    _check_inputs_are_concrete(concrete, abstract, relation, "pac_alternating_simulation",
                               "Devonport et al. 2021, Def. 4")  # fmt: skip


def _check_sampled_run(concrete, abstract, relation: Relation) -> None:
    """Alternating simulation until a horizon for most first states ([coppola2026datadriven],
    Def. 12, "probabilistic alternating simulation relation", from the abstraction to the
    system): the side conditions that do not depend on the dynamics.

    - The abstraction is on the left, and the relation is one-sided.
    - The concrete system is deterministic (Sec. 2.2 of the source).
    - Outputs are :class:`Equal`, and :math:`U_a \\subseteq U_c` (the source has
      :math:`U_a = U_c`).
    - A :class:`~ddma.core.MostStates` coverage with one law over all first states.

    No witness is asked: a state is related to the pasts that lead to it, which are not a
    function of the state (eq. (8) of the source). How many starts are missed is what the
    relation's guarantee asserts (R-0105)."""
    name, source = "sampled_run_alternating_simulation", "Coppola et al. 2026, Def. 12"
    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract" or relation.two_sided:
        raise RelationError(f"a {name} has the abstraction on the left and is one-sided")
    _refuse_uncertain(concrete, name, source)
    if relation.coverage.start != "all":
        raise RelationError(f"a {name} has one law over all first states (start = 'all')")
    if not isinstance(relation.output_match, Equal):
        raise RelationError(f"a {name} compares outputs by Equal")
    _check_inputs_are_concrete(concrete, abstract, relation, name, source)


def _check_simulation_function(concrete, abstract, relation: Relation) -> None:
    """Approximate simulation through a simulation function (Girard and Pappas 2009,
    Def. 1-2): the shared conditions, the abstract system on the left, a distance as output
    match."""
    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract":
        raise RelationError(
            "simulation_function: the abstract system is simulated (left = 'abstract')"
        )
    if not isinstance(relation.output_match, Distance):
        raise RelationError("simulation_function compares outputs by a distance")


def _check_stochastic_simulation_function(concrete, abstract, relation: Relation) -> None:
    """Stochastic simulation function (Julius and Pappas 2009, Defs. 2 and 5) as a relation with
    precision :math:`(\\varepsilon, \\delta)`: the shared conditions, two random systems, both in
    continuous time or both in discrete time (`lavaei2019compositional`, Def. 3.3; R-0115),
    outputs compared by a :class:`Distance`, one :math:`\\varepsilon` for all
    times and a witness (the pairs of starts it holds for). When the concrete system has to answer
    inputs of the abstract one (abstract on the left, or two-sided) an interface is needed."""
    from ..capability import has
    from ..system.stochastic import StochasticDynamics
    from ..system.stochastic_ct import Generator

    _generic_check(concrete, abstract, relation)
    if not any(has(concrete, c) and has(abstract, c) for c in (Generator, StochasticDynamics)):
        raise RelationError(
            "stochastic_simulation_function relates two random systems, both in continuous time "
            "or both in discrete time"
        )
    if not isinstance(relation.output_match, Distance):
        raise RelationError("stochastic_simulation_function compares outputs by a distance")
    if relation.precision.per_step or np.ndim(relation.precision.epsilon) != 0:
        raise RelationError("stochastic_simulation_function has one number epsilon for all times")
    if relation.witness is None:
        raise RelationError(
            "stochastic_simulation_function holds for some pairs of starts: give the witness"
        )
    answers = relation.left == "abstract" or relation.two_sided
    if answers and (concrete.n_u or abstract.n_u) and relation.interface is None:
        raise RelationError(
            "the concrete system has to answer the inputs of the abstract one: give an interface"
        )


def _check_behaviour_inclusion(concrete, abstract, relation: Relation) -> None:
    """Behaviour inclusion (Tabuada 2009, Def. 4.1, one common output set; approximate form:
    every behaviour within :math:`\\varepsilon` of one of the other system at every step,
    Girard and Pappas 2007, TAC, Sec. 4.1 and Def. 4.4): the shared conditions, outputs
    compared by :class:`Equal` or a :class:`Distance` with a scalar or per-output precision,
    and no witness or interface (the relation is between behaviours, not states). Whether
    the inclusion holds is what the guarantee asserts; for two finite systems
    :func:`ddma.core.behaviour_inclusion` decides it."""
    _generic_check(concrete, abstract, relation)
    if not isinstance(relation.output_match, (Equal, Distance)):
        raise RelationError(
            "behaviour inclusion compares outputs by Equal or a Distance (largest gap at the "
            "same instants)"
        )
    if relation.precision.per_step:
        raise RelationError("behaviour inclusion takes one precision for all steps")
    if relation.witness is not None or relation.interface is not None:
        raise RelationError(
            "behaviour inclusion relates behaviours, not states: no witness or interface"
        )


def _compose_behaviour_inclusion(inner, outer):
    """Behaviour inclusion is transitive; within :math:`\\varepsilon_1` and
    :math:`\\varepsilon_2` in one distance with the triangle inequality the chain is within
    :math:`\\varepsilon_1 + \\varepsilon_2` (R-0059: inclusion of sets [elementary], and
    the triangle inequality of the distance between signals, Girard and Pappas 2007, TAC,
    Prop. 4.3). An exact step (equal outputs) chained with a step within :math:`\\varepsilon`
    gives that step's precision [elementary]. Both steps have the concrete system on the left
    and one common output set. Returns None when a side condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None:
        return None
    if r1.kind != "behaviour_inclusion" or r2.kind != "behaviour_inclusion":
        return None
    if r1.left != "concrete" or r2.left != "concrete" or not _same_outputs(inner, outer):
        return None
    mp = _composed_precision(r1, r2)
    if mp is None:  # an exact step (equal outputs) with a distance step: the distance's
        exact = [r for r in (r1, r2) if isinstance(r.output_match, Equal) and r.precision.exact]
        other = [r for r in (r1, r2) if isinstance(r.output_match, Distance)]
        if len(exact) == 1 and len(other) == 1 and not other[0].precision.per_step:
            mp = (other[0].output_match, Precision(other[0].precision.epsilon))
    if mp is None:
        return None
    return Relation(kind="behaviour_inclusion", left="concrete", output_match=mp[0],
                    precision=mp[1])  # fmt: skip


def _check_time_abstract(concrete, abstract, relation: Relation) -> None:
    """Time-abstract simulation (R-0184): the shared conditions, equal outputs, no precision
    and no interface; the concrete system must have a time of its own (hybrid or continuous),
    since otherwise there are no delays to leave out."""
    _generic_check(concrete, abstract, relation)
    if not isinstance(relation.output_match, Equal):
        raise RelationError("time_abstract_simulation compares outputs by Equal only")
    if relation.interface is not None:
        raise RelationError("time_abstract_simulation refines no controller: no interface")
    if is_discrete_time(concrete) or is_static_map(concrete):
        raise RelationError(
            "time_abstract_simulation leaves out the length of the delays, but the concrete "
            "system has steps only: use 'simulation'"
        )


def _not_implemented(key: str, when: str):
    def check(concrete, abstract, relation):
        raise NotImplementedError(
            f"the side conditions of {key!r} are not implemented yet ({when}); a relation "
            "of this kind cannot be checked, so it is not built"
        )

    return check


def _composed_precision(r1: Relation, r2: Relation):
    """``(output_match, precision)`` of the composition of two relations, or None.

    Exact relations with :class:`Equal` stay exact (Tabuada 2009, Prop. 4.23). Two
    :class:`Distance` relations with one distance that satisfies the triangle inequality and
    scalar precisions compose with the sum of the precisions: conditions 1 and 3 as in the proof
    of Prop. 4.23, condition 2 by the triangle inequality, both distances read concrete first,
    :math:`\\rho(y_c, y_a) \\le \\rho(y_c, y_m) + \\rho(y_m, y_a)` [elementary]; Tabuada 2009,
    Sec. 9.1 states the same for approximate (bi)simulation. For outputs with a clock the
    limits on early and late add up too [elementary]. Anything else (vector, error-range or
    per-step precisions, different distances) has no registered rule here."""
    m1, m2 = r1.output_match, r2.output_match
    p1, p2 = r1.precision, r2.precision
    if p1.delta or p2.delta:
        return None
    if isinstance(m1, TimedOutputs) and isinstance(m2, TimedOutputs):
        e1, e2 = p1.epsilon, p2.epsilon
        inner = _add_precisions(m1.inner, Precision(e1.value), m2.inner, Precision(e2.value))
        if inner is None:
            return None
        error = TimedError(inner[1].epsilon, e1.time.then(e2.time))
        return TimedOutputs(inner[0]), Precision(error)
    return _add_precisions(m1, p1, m2, p2)


def _add_precisions(m1, p1, m2, p2):
    if isinstance(m1, Equal) and isinstance(m2, Equal) and p1.exact and p2.exact:
        return Equal(), Precision()
    if not (isinstance(m1, Distance) and isinstance(m2, Distance)) or m1 != m2:
        return None
    if not m1.metric.triangle:
        return None
    e1, e2 = p1.epsilon, p2.epsilon
    if not (isinstance(e1, float) and isinstance(e2, float)):
        return None
    return Distance(metric=m1.metric), Precision(e1 + e2)


def _compose_alternating(inner, outer):
    """Tabuada 2009, Prop. 4.23 (used in thesis Thm. 3): :math:`T_a \\preceq_{AS} T_m` and
    :math:`T_m \\preceq_{AS} T_c` give :math:`T_a \\preceq_{AS} T_c`, with one common output
    set; for approximate relations in one distance the precisions add (see
    :func:`_composed_precision`).
    ``inner`` relates (concrete, middle), ``outer`` (middle, abstract); both with the
    abstraction on the left. Returns None when a side condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None or r1.kind != r2.kind:
        return None
    if r1.left != "abstract" or r2.left != "abstract":
        return None
    if not (
        same_set(inner.concrete.output_space, inner.abstract.output_space)
        and same_set(outer.concrete.output_space, outer.abstract.output_space)
        and same_set(inner.concrete.output_space, outer.abstract.output_space)
    ):
        return None
    mp = _composed_precision(r1, r2)
    if mp is None:
        return None
    interface = compose_interfaces(r1.interface, r2.interface)
    if interface is None:
        return None
    return Relation(
        kind=r1.kind,
        left="abstract",
        output_match=mp[0],
        precision=mp[1],
        witness=compose_witnesses(r1.witness, r2.witness),
        interface=interface,
        two_sided=False,
    )


def _same_outputs(inner, outer) -> bool:
    """One common output set for the three systems of a chain."""
    Y = inner.concrete.output_space
    return (
        same_set(Y, inner.abstract.output_space)
        and same_set(Y, outer.concrete.output_space)
        and same_set(Y, outer.abstract.output_space)
    )


def _compose_simulation(inner, outer):
    """Tabuada 2009, Sec. 9.1 (p. 148): an :math:`\\varepsilon_1`-approximate simulation
    relation from :math:`T_c` to :math:`T_m` and an :math:`\\varepsilon_2`-approximate one from
    :math:`T_m` to :math:`T_a` compose to an :math:`(\\varepsilon_1 + \\varepsilon_2)`-approximate
    simulation relation from :math:`T_c` to :math:`T_a`, and two bisimulation relations to a
    bisimulation relation; :math:`\\varepsilon = 0` is the exact case (R-0055). Both steps have
    the concrete system on the left and one common output set; precisions as in
    :func:`_composed_precision`. Returns None when a side condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None or r1.kind != "simulation" or r2.kind != "simulation":
        return None
    if r1.left != "concrete" or r2.left != "concrete" or not _same_outputs(inner, outer):
        return None
    mp = _composed_precision(r1, r2)
    if mp is None:
        return None
    return Relation(
        kind="simulation",
        left="concrete",
        output_match=mp[0],
        precision=mp[1],
        witness=compose_witnesses(r1.witness, r2.witness),
        interface=None,
        two_sided=bool(r1.two_sided and r2.two_sided),
    )


def _compose_stochastic(inner, outer):
    """Haesaert et al. 2017, Thm. 5: relations with precisions :math:`(\\varepsilon_i,
    \\delta_i)` and one output distance compose with :math:`(\\varepsilon_1 + \\varepsilon_2,
    \\delta_1 + \\delta_2)` and the composed interface (R-0096, item 7). Returns None when a side
    condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None or r1.left != "abstract" or r2.left != "abstract":
        return None
    if r1.kind != r2.kind or not _same_outputs(inner, outer):
        return None
    if r1.precision.per_step or r2.precision.per_step:
        return None
    exact = [replace(r, precision=Precision(r.precision.epsilon)) for r in (r1, r2)]
    mp = _composed_precision(*exact)
    interface = compose_interfaces(r1.interface, r2.interface)
    if mp is None or interface is None:
        return None
    delta = min(1.0, r1.precision.delta + r2.precision.delta)
    return Relation(
        kind=r1.kind,
        left="abstract",
        output_match=mp[0],
        precision=Precision(mp[1].epsilon, delta),
        witness=compose_witnesses(r1.witness, r2.witness),
        interface=interface,
    )


def _compose_frr_interfaces(inner, outer):
    """``(ok, interface)`` for two feedback refinement relations. No interface means the
    abstract inputs are inputs of the concrete system itself (Reissig et al. 2017, Def. V.2,
    :math:`U_2 \\subseteq U_1`), so it is a unit, and so is :class:`SameInput`. Two other
    interfaces answer with sets (for example :class:`InputPoints` gives a one-point set), which
    the inner interface cannot read as a middle input, so no composition is offered
    (``ok`` False) and the chain is refused."""
    if inner is None or isinstance(inner, SameInput):
        return True, outer
    if outer is None or isinstance(outer, SameInput):
        return True, inner
    return False, None


def _compose_feedback_refinement(inner, outer):
    """Reissig et al. 2017, Prop. V.3(b): :math:`S_1 \\preccurlyeq_Q S_2` and
    :math:`S_2 \\preccurlyeq_R S_3` give :math:`S_1 \\preccurlyeq_{R \\circ Q} S_3` (R-0055).
    Both steps have the concrete system on the left and exact precision. The composed
    relation is checked again when the record is built (:math:`U_3 \\subseteq U_1` through the
    composed interface). Returns None when a side condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None:
        return None
    if r1.kind != "feedback_refinement" or r2.kind != "feedback_refinement":
        return None
    if r1.left != "concrete" or r2.left != "concrete":
        return None
    if not (r1.precision.exact and r2.precision.exact):
        return None
    ok, interface = _compose_frr_interfaces(r1.interface, r2.interface)
    if not ok:
        return None
    return Relation(
        kind="feedback_refinement",
        left="concrete",
        output_match=None,
        precision=Precision(),
        witness=compose_witnesses(r1.witness, r2.witness),
        interface=interface,
        two_sided=False,
    )


def _lazy(module: str, name: str) -> Callable:
    """A callable that imports ``module`` and calls its ``name`` on first use: the refinement
    and falsifier modules import this one, so the built-in hooks are bound lazily."""

    def hook(*args, **kwargs):
        from importlib import import_module

        return getattr(import_module(module, __package__), name)(*args, **kwargs)

    hook.__name__ = hook.__qualname__ = f"{module.rpartition('.')[2]}.{name}"
    return hook


_CHECKS = {
    "simulation": _check_simulation_like,
    "alternating_simulation": _check_simulation_like,
    "feedback_refinement": _check_feedback_refinement,
    "upper_alternating_simulation": _check_upper_alternating,
    "upper_simulation": _not_implemented("upper_simulation", "ordered outputs; roadmap M5"),
    "stochastic_simulation": _lazy(".probability_errors", "_check_stochastic"),
    "probabilistic_alternating_simulation": _lazy(
        "..finite_model.random_abstraction", "_check_probabilistic"
    ),
    "behaviour_inclusion": _check_behaviour_inclusion,
    "pac_alternating_simulation": _check_pac_alternating,
    "sampled_run_alternating_simulation": _check_sampled_run,
    "simulation_function": _check_simulation_function,
    "stochastic_simulation_function": _check_stochastic_simulation_function,
    "moment_simulation": _lazy(".moments", "_check_moment"),
    "energy_similarity": _lazy(".energy", "_check_similarity"),
    "energy_abstraction": _lazy(".energy", "_check_abstraction"),
    "time_abstract_simulation": _check_time_abstract,
}
_COMPOSE = {
    "alternating_simulation": _compose_alternating,
    "simulation": _compose_simulation,
    "feedback_refinement": _compose_feedback_refinement,
    "behaviour_inclusion": _compose_behaviour_inclusion,
    "stochastic_simulation": _compose_stochastic,
    "energy_similarity": _lazy(".energy", "_compose_similarity"),
}


@dataclass(frozen=True)
class Player:
    """The conditions the sampling falsifier (:func:`ddma.core.check_relation`) plays for one
    relation kind and one value of ``left``.

    - ``moves(game, x_c, x_a)``: plays the move condition at one related pair (and any other
      per-pair condition except outputs, which the falsifier checks for every kind);
    - ``start(game, states)``: plays the start condition on the drawn concrete states, or
      None when it cannot be refuted from samples;
    - ``requires(abstraction)``: raises when the player cannot play this abstraction (for
      the built-in players: an exact relation and finite abstract dynamics), or None;
    - ``needs_simulator``: False when the player asks the concrete system itself (random
      systems: the law of the successor, not one successor).

    ``game`` is the falsifier's :class:`ddma.core.relation.falsify.Game`: the abstraction, the
    simulator, the options, the random generator, and helpers to find related states and
    report violations.
    """

    moves: Callable
    start: Callable | None = None
    requires: Callable | None = None
    needs_simulator: bool = True


_REFINE = {
    "feedback_refinement": _lazy("..controller.refinement", "_refine_feedback"),
    "alternating_simulation": _lazy("..controller.refinement", "_refine_alternating"),
    "probabilistic_alternating_simulation": _lazy(
        "..finite_model.random_abstraction", "_refine_policy"
    ),
    "stochastic_simulation": _lazy("..finite_model.random_abstraction", "_refine_policy"),
}
_PLAY = {
    "alternating_simulation": {
        "abstract": Player(
            _lazy(".falsify", "_moves_alternating_abstract"),
            requires=_lazy(".falsify", "_requires_exact_finite"),
        )
    },
    "simulation": {
        "concrete": Player(
            _lazy(".falsify", "_moves_simulation_concrete"),
            _lazy(".falsify", "_start_simulation_concrete"),
            _lazy(".falsify", "_requires_exact_finite"),
        )
    },
    "probabilistic_alternating_simulation": {
        "abstract": Player(
            _lazy("..finite_model.random_abstraction", "_moves_probabilistic"),
            needs_simulator=False,
        )
    },
    "stochastic_simulation": {
        "abstract": Player(_lazy(".probability_errors", "_moves_stochastic"), needs_simulator=False)
    },
}


def builtin_table() -> dict:
    """The built-in table ``relation_kinds.json`` as read from the package."""
    text = resources.files("ddma.core.relation").joinpath("relation_kinds.json").read_text("utf-8")
    return json.loads(text)


def _load_builtin() -> None:
    for e in builtin_table()["kinds"]:
        rule = e["compose"]
        register_relation_kind(
            RelationKind(
                key=e["key"],
                symbol=e["symbol"],
                usual_left=e["usual_left"],
                transfers={k: frozenset(v) for k, v in e["transfers"].items()},
                start=e["start"],
                output_condition=bool(e["output_condition"]),
                needs_interface=bool(e["needs_interface"]),
                sources=tuple(Citation(s["key"], s["location"]) for s in e["sources"]),
                check=_CHECKS[e["key"]],
                compose=None if rule is None else _COMPOSE[rule["rule"]],
                compose_sources=()
                if rule is None
                else tuple(Citation(s["key"], s["location"]) for s in rule["sources"]),
                transfer_conditions=e.get("transfer_conditions", ""),
                results=tuple(e.get("results", ())),
                compose_results=() if rule is None else tuple(rule.get("results", ())),
                stochastic=bool(e.get("stochastic", False)),
                partial=bool(e.get("partial", False)),
                refine=_REFINE.get(e["key"]),
                play=dict(_PLAY.get(e["key"], {})),
                goals=e.get("goals", {}),
                goal_conditions=dict(e.get("goal_conditions", {})),
                goal_sources=tuple(
                    Citation(s["key"], s["location"]) for s in e.get("goal_sources", ())
                ),
                goal_results=tuple(e.get("goal_results", ())),
                probability_error=e.get("probability_error", ""),
            ),
            replace=True,
        )


# ----------------------------------------------------------------------------- chains


@dataclass(frozen=True, eq=False)
class ChainRule:
    """A cited rule for chaining two steps whose relations do not compose into one relation
    (relations of different kinds; ``docs/getting-started/chaining.md``).

    - ``key``: name of the rule;
    - ``inner``, ``outer``: ``(kind, left)`` of the relation of the inner step (concrete to
      middle) and of the outer step (middle to abstract);
    - ``transfers``: what goes from the abstract system of the outer step to the concrete
      system of the inner step (subset of the registered transfers);
    - ``conditions``: the hypotheses under which it transfers (stated on the guarantee);
    - ``sources``, ``results``: citations and theory-register IDs (a rule that cites a new
      result makes the chain's guarantee ``new_unproven``).

    A chain rule gives no relation: :func:`ddma.core.compose` records a guarantee with a
    :class:`~ddma.core.ChainTransfer` claim instead.
    """

    key: str
    inner: tuple
    outer: tuple
    transfers: frozenset
    conditions: str
    sources: tuple
    results: tuple = ()
    requires: tuple = ()

    def unmet(self, inner, outer) -> list[str]:
        """The side conditions in :attr:`requires` that the two steps (abstractions) fail,
        as readable reasons (:data:`CHAIN_REQUIREMENTS`); empty when the rule applies."""
        return [
            CHAIN_REQUIREMENTS[r][1]
            for r in self.requires
            if not CHAIN_REQUIREMENTS[r][0](inner, outer)
        ]

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "chain_rule",
            "key": self.key,
            "inner": {"kind": self.inner[0], "left": self.inner[1]},
            "outer": {"kind": self.outer[0], "left": self.outer[1]},
            "transfers": sorted(self.transfers),
            "conditions": self.conditions,
            "sources": [s.to_dict() for s in self.sources],
            "results": list(self.results),
            "requires": list(self.requires),
        }


def _deterministic_concrete(inner, outer) -> bool:
    """The concrete system of the chain is deterministic, as far as its record shows: point
    dynamics (discrete time) or a vector field (continuous time, unique solutions assumed),
    no disturbance and no measurement noise. An :class:`UnknownSystem` is not."""
    from ..bound.dynamics import PointDynamics, VectorField
    from ..capability import has

    c = inner.concrete
    if getattr(c, "disturbance", None) is not None:
        return False
    if getattr(c, "measurement_noise", None) is not None:
        return False
    return has(c, PointDynamics) or has(c, VectorField)


def _one_output_metric(inner, outer) -> bool:
    """One common output set, and the output matches of the two steps compare outputs in one
    distance with the triangle inequality (or equal outputs), so precisions add. A step with
    no output condition (feedback refinement) adds nothing."""
    if not _same_outputs(inner, outer):
        return False
    ms = [r.output_match for r in (inner.relation, outer.relation) if r.output_match is not None]
    dist = [m for m in ms if not isinstance(m, Equal)]
    if any(not isinstance(m, Distance) or not m.metric.triangle for m in dist):
        return False
    return all(m == dist[0] for m in dist)


def _continuous_middle(inner, outer) -> bool:
    """The middle system (abstract system of the inner step) is a continuous-time record."""
    from ..system.timedomain import is_continuous_time

    return bool(is_continuous_time(getattr(inner.abstract, "time", None)))


#: named side conditions of chain rules: ``name -> (test(inner, outer), reason if it fails)``
CHAIN_REQUIREMENTS: dict[str, tuple] = {
    "one_output_metric": (
        _one_output_metric,
        "the three systems need one output set and the two steps one output distance with the "
        "triangle inequality (precisions add)",
    ),
    "continuous_time_middle": (
        _continuous_middle,
        "the middle system must be the continuous-time system of the simulation function (the "
        "outer step is stated for its sampled transitions on the same record until sampling is "
        "a recorded link)",
    ),
    "inner_two_sided": (
        lambda inner, outer: bool(inner.relation.two_sided),
        "the inner relation must be two-sided (a bisimulation)",
    ),
    "deterministic_concrete": (
        _deterministic_concrete,
        "the concrete system must be deterministic (known point dynamics or vector field, no "
        "disturbance, no measurement noise)",
    ),
}


_CHAINS: dict[tuple, ChainRule] = {}
_REFUSED: list[tuple] = []


def register_chain_rule(rule: ChainRule, replace: bool = False) -> ChainRule:
    """Add a chain rule (open, like the kind registry). It needs a citation, registered kinds
    and sides, and registered transfers; re-registering a pair raises unless ``replace``."""
    pair = (tuple(rule.inner), tuple(rule.outer))
    if pair in _CHAINS and not replace:
        raise ValueError(f"a chain rule for {pair} is already registered")
    if not rule.sources:
        raise ValueError("a chain rule is registered only with a citation")
    for kind, left in pair:
        relation_kind(kind)  # raises for an unregistered kind
        if left not in SIDES:
            raise ValueError(f"left must be one of {SIDES}")
    if not rule.transfers or set(rule.transfers) - set(_TRANSFERS):
        raise ValueError(f"transfers must be drawn from {sorted(_TRANSFERS)}")
    unknown = set(rule.requires) - set(CHAIN_REQUIREMENTS)
    if unknown:
        raise ValueError(
            f"unknown requirements {sorted(unknown)}; known: {sorted(CHAIN_REQUIREMENTS)}"
        )
    object.__setattr__(rule, "requires", tuple(rule.requires))
    object.__setattr__(rule, "inner", pair[0])
    object.__setattr__(rule, "outer", pair[1])
    object.__setattr__(rule, "transfers", frozenset(rule.transfers))
    object.__setattr__(rule, "results", _results(rule.results))
    _CHAINS[pair] = rule
    return rule


def chain_rule(inner: Relation, outer: Relation) -> ChainRule | None:
    """The chain rule for an inner relation (concrete to middle) followed by an outer one
    (middle to abstract), or None."""
    return _CHAINS.get(((inner.kind, inner.left), (outer.kind, outer.left)))


def chain_rules() -> dict[tuple, ChainRule]:
    """All chain rules by ``((inner kind, left), (outer kind, left))``."""
    return dict(_CHAINS)


def refused_chain_reason(inner: Relation, outer: Relation) -> str:
    """Why an inner relation followed by an outer one has no chain rule: the reason recorded
    in ``relation_kinds.json`` ("refused"), else one derived from what each step transfers."""
    for i, o, reason in _REFUSED:
        if _matches(i, inner) and _matches(o, outer):
            return reason
    t1, t2 = inner.transfers, outer.transfers
    if not t1 or not t2:
        return "one step transfers nothing in its direction (see the kind's 'transfers')"
    if not (t1 & t2):
        return (
            f"the inner step transfers {sorted(t1)} and the outer step {sorted(t2)}: no known "
            "rule carries an answer of the outer step to the concrete system (open)"
        )
    return "no known rule chains these two relation kinds (see docs/getting-started/chaining.md)"


def _matches(pattern: dict, relation: Relation) -> bool:
    return relation.kind == pattern.get("kind", relation.kind) and relation.left == pattern.get(
        "left", relation.left
    )


def _load_chains() -> None:
    table = builtin_table()
    for e in table.get("chains", ()):
        register_chain_rule(
            ChainRule(
                key=e["key"],
                inner=(e["inner"]["kind"], e["inner"]["left"]),
                outer=(e["outer"]["kind"], e["outer"]["left"]),
                transfers=frozenset(e["transfers"]),
                conditions=e["conditions"],
                sources=tuple(Citation(s["key"], s["location"]) for s in e["sources"]),
                results=tuple(e.get("results", ())),
                requires=tuple(e.get("requires", ())),
            ),
            replace=True,
        )
    _REFUSED[:] = [(e["inner"], e["outer"], e["reason"]) for e in table.get("refused", ())]


_load_builtin()
_load_chains()
