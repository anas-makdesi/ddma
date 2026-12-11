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
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .guarantees import Citation, _results
from .sets import BoxSubsets, IndexSet, same_set

__all__ = [
    "Precision",
    "OutputMatch",
    "Equal",
    "OutputInclusion",
    "Distance",
    "InputPoints",
    "Witness",
    "FunctionalWitness",
    "Identity",
    "CellMembership",
    "BoxMembership",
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
    "register_relation_kind",
    "register_transfer",
    "registered_transfers",
    "relation_kind",
    "relation_kinds",
    "SIDES",
    "TRANSFERS",
]

#: values of :attr:`Relation.left`
SIDES = ("concrete", "abstract")
#: the built-in kinds of answer that may transfer from the abstract to the concrete system;
#: :func:`register_transfer` adds others (:func:`registered_transfers` lists all)
TRANSFERS = ("control", "verification", "negative")

_TRANSFERS: dict[str, str] = {
    "control": "an abstract controller refines to a concrete one",
    "verification": "properties of all behaviours of the abstraction hold for the concrete system",
    "negative": "no abstract controller means no concrete controller",
}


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


def registered_transfers() -> dict[str, str]:
    """All registered transfers (built-in and added) with their meaning."""
    return dict(_TRANSFERS)


class RelationError(ValueError):
    """A relation does not meet the side conditions of its kind."""


# ----------------------------------------------------------------------------- precision


@dataclass(frozen=True, eq=False)
class Precision:
    """Precision :math:`(\\varepsilon, \\delta)` of a relation.

    ``epsilon`` is a scalar (with a metric) or a vector used componentwise (Saoud et al.
    2026, Def. 3); ``delta`` is the probability error of a stochastic relation (Haesaert et
    al. 2017, Def. 9). An exact relation has both zero. ``delta`` is not the confidence
    :math:`1 - \\beta` of a learned model (that belongs to a Guarantee).
    """

    epsilon: Any = 0.0
    delta: float = 0.0

    def __post_init__(self):
        eps = np.array(self.epsilon, dtype=float)  # a copy: the caller's array can change
        if np.any(eps < 0) or not np.all(np.isfinite(eps)):
            raise ValueError("epsilon must be finite and non-negative")
        if eps.ndim == 0:
            eps = float(eps)
        else:
            eps.setflags(write=False)
        object.__setattr__(self, "epsilon", eps)
        if not 0.0 <= float(self.delta) <= 1.0:
            raise ValueError("delta must lie in [0, 1]")

    @property
    def exact(self) -> bool:
        """True when :math:`\\varepsilon = 0` and :math:`\\delta = 0`."""
        return bool(np.all(np.asarray(self.epsilon) == 0) and self.delta == 0)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        eps = np.asarray(self.epsilon, dtype=float)
        return {
            "type": "precision",
            "epsilon": float(eps) if eps.ndim == 0 else eps.tolist(),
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


@dataclass(frozen=True)
class Distance:
    """The outputs are within the precision of each other: :math:`|y_{c,i} - y_{a,i}| \\le
    \\varepsilon_i` for every output when :math:`\\varepsilon` is a vector (the per-output
    error bound of Tran et al. 2017, Def. 3; equivalently the metric
    :math:`\\max_i |y_i - y'_i| / \\varepsilon_i` within 1 [elementary]), and
    :math:`\\|y_c - y_a\\| \\le \\varepsilon` in the norm ``norm`` (``"inf"`` or ``"2"``)
    when it is a scalar: condition 2 of an approximate (bi)simulation relation,
    :math:`d(H_a(x_a), H_b(x_b)) \\le \\varepsilon` (Tabuada 2009, Def. 9.2, 9.5, with the
    metric of ``norm``). Allows :math:`\\varepsilon > 0`; with :math:`\\varepsilon = 0` it is
    :class:`Equal`."""

    norm: str = "inf"
    name: str = field(default="distance", init=False)

    def __post_init__(self):
        if self.norm not in ("inf", "2"):
            raise ValueError("norm must be 'inf' or '2'")

    def matches(self, y_left, y_right, precision: Precision | None = None) -> bool:
        """True when the two outputs are within ``precision.epsilon`` (componentwise for a
        vector epsilon, in the norm ``norm`` for a scalar)."""
        d = np.asarray(y_left, dtype=float).reshape(-1) - np.asarray(y_right, dtype=float).reshape(
            -1
        )
        eps = np.asarray(0.0 if precision is None else precision.epsilon, dtype=float)
        if eps.ndim:
            if eps.shape != d.shape:
                raise ValueError(f"epsilon has shape {eps.shape}, the outputs {d.shape}")
            return bool(np.all(np.abs(d) <= eps))
        size = np.max(np.abs(d), initial=0.0) if self.norm == "inf" else np.linalg.norm(d)
        return bool(size <= float(eps))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "output_match", "name": self.name, "norm": self.norm}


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
        from .sets import FiniteSet

        return FiniteSet(self.points[int(u_a)][None, :])

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "interface", "name": self.name, "n_inputs": int(len(self.points))}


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
        from .sets import Box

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

    The relation does not hold its two systems: an :class:`~ddma.core.Abstraction` does.
    """

    kind: str
    left: str
    output_match: Any = None
    precision: Precision = field(default_factory=Precision)
    witness: Any = None
    interface: Any = None
    two_sided: bool = False

    def __post_init__(self):
        if self.left not in SIDES:
            raise ValueError(f"left must be one of {SIDES}")
        relation_kind(self.kind)  # raises for an unregistered kind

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
        }


# ----------------------------------------------------------------------------- registry


@dataclass(frozen=True, eq=False)
class RelationKind:
    """An entry of the relation-kind registry.

    - ``key``, ``symbol`` (LaTeX), ``usual_left`` (the side the source writes on the left);
    - ``transfers``: per value of ``left``, what goes from the abstract to the concrete
      system (subset of :data:`TRANSFERS`);
    - ``start``: form of condition (i): ``"initial_states"``, ``"strict"`` (every concrete
      state related), ``"initial_distributions"`` or ``"none"``;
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
    - ``results``: theory-register IDs (``docs/theory/index.md``) of the transfer results.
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
    if kind.refine is not None and not callable(kind.refine):
        raise ValueError("refine must be callable(controller, abstraction)")
    if kind.check is None:
        raise ValueError("a relation kind needs a check of its side conditions")
    if kind.compose is not None and not kind.compose_sources:
        raise ValueError("a composition rule is registered only with a citation")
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
    if isinstance(relation.output_match, (Equal, OutputInclusion)) and not relation.precision.exact:
        raise RelationError(f"output match {relation.output_match.name!r} needs epsilon = 0")
    if isinstance(relation.output_match, OutputInclusion):
        # outputs of the two sides live in different sets: points and boxes of points
        a, c = (abstract, concrete) if relation.left == "abstract" else (concrete, abstract)
        ys = a.output_space
        if not (isinstance(ys, BoxSubsets) and same_set(ys.base, c.output_space)):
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
      concrete state space (a box-bounded set inside the partition's closed box). Other
      witnesses are not checked here.

    Conditions (i) and (ii) of Def. V.2 involve the transition functions; they are what the
    relation's guarantee asserts, not checked here. Def. V.2 is stated for simple systems
    (all states initial, output the state); the relation has no output condition, so the
    output maps of the records are not read. That the concrete system's successors stay in
    its state space wherever an abstract input is enabled (condition (i)) is the builder's
    business: see :meth:`ddma.symbolic.GridAbstraction.as_abstraction`."""
    _generic_check(concrete, abstract, relation)
    if relation.left != "concrete":
        raise RelationError("a feedback refinement relation has the concrete system on the left")
    U1 = getattr(concrete, "input_space", None)
    U2 = getattr(abstract, "input_space", None)
    if U1 is None or not hasattr(U1, "contains"):
        raise RelationError("feedback refinement needs a concrete input set with 'contains'")
    elements = getattr(U2, "elements", None)
    if elements is None:
        raise RelationError("feedback refinement needs an enumerable abstract input set")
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
                    "be a subset of U_c for a feedback refinement (Reissig et al. 2017, "
                    "Def. V.2)"
                )
        try:
            inside = bool(np.all(U1.contains(u_c)))
        except ValueError as e:  # e.g. an input of another dimension
            raise RelationError(f"abstract input {u_a!r}: {e}") from e
        if not inside:
            raise RelationError(
                f"abstract input {u_a!r} is not in the concrete input set (U_a must be a subset "
                "of U_c, Reissig et al. 2017, Def. V.2)"
            )
    w = relation.witness
    if isinstance(w, CellMembership):
        X1 = concrete.state_space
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


def _not_implemented(key: str, when: str):
    def check(concrete, abstract, relation):
        raise NotImplementedError(
            f"the side conditions of {key!r} are not implemented yet ({when}); a relation "
            "of this kind cannot be checked, so it is not built"
        )

    return check


def _compose_alternating(inner, outer):
    """Tabuada 2009, Prop. 4.23 (used in thesis Thm. 3): :math:`T_a \\preceq_{AS} T_m` and
    :math:`T_m \\preceq_{AS} T_c` give :math:`T_a \\preceq_{AS} T_c`, with one common output
    set. ``inner`` relates (concrete, middle), ``outer`` (middle, abstract); both with the
    abstraction on the left. Only exact relations are composed here: no approximate
    composition rule is registered yet. Returns None when a side condition fails."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None or r1.kind != r2.kind:
        return None
    if r1.left != "abstract" or r2.left != "abstract":
        return None
    if not (r1.precision.exact and r2.precision.exact):
        return None
    if not (
        same_set(inner.concrete.output_space, inner.abstract.output_space)
        and same_set(outer.concrete.output_space, outer.abstract.output_space)
        and same_set(inner.concrete.output_space, outer.abstract.output_space)
    ):
        return None
    if not isinstance(r1.output_match, Equal) or not isinstance(r2.output_match, Equal):
        return None
    interface = compose_interfaces(r1.interface, r2.interface)
    if interface is None:
        return None
    return Relation(
        kind=r1.kind,
        left="abstract",
        output_match=Equal(),
        precision=Precision(),
        witness=compose_witnesses(r1.witness, r2.witness),
        interface=interface,
        two_sided=False,
    )


_CHECKS = {
    "simulation": _check_simulation_like,
    "alternating_simulation": _check_simulation_like,
    "feedback_refinement": _check_feedback_refinement,
    "upper_alternating_simulation": _not_implemented(
        "upper_alternating_simulation", "input order, compact input sets; roadmap M5"
    ),
    "upper_simulation": _not_implemented("upper_simulation", "ordered outputs; roadmap M5"),
    "stochastic_simulation": _not_implemented(
        "stochastic_simulation", "lifting and measurable interface; roadmap M4"
    ),
    "behaviour_inclusion": _not_implemented("behaviour_inclusion", "behaviours; roadmap M5"),
    "simulation_function": _check_simulation_function,
}
_COMPOSE = {"alternating_simulation": _compose_alternating}


def _lazy(module: str, name: str) -> Callable:
    """A callable that imports ``module`` and calls its ``name`` on first use: the refinement
    and falsifier modules import this one, so the built-in hooks are bound lazily."""

    def hook(*args, **kwargs):
        from importlib import import_module

        return getattr(import_module(module, __package__), name)(*args, **kwargs)

    hook.__name__ = hook.__qualname__ = f"{module.lstrip('.')}.{name}"
    return hook


@dataclass(frozen=True)
class Player:
    """The conditions the sampling falsifier (:func:`ddma.core.check_relation`) plays for one
    relation kind and one value of ``left``.

    - ``moves(game, x_c, x_a)``: plays the move condition at one related pair (and any other
      per-pair condition except outputs, which the falsifier checks for every kind);
    - ``start(game, states)``: plays the start condition on the drawn concrete states, or
      None when it cannot be refuted from samples;
    - ``requires(abstraction)``: raises when the player cannot play this abstraction (for
      the built-in players: an exact relation and finite abstract dynamics), or None.

    ``game`` is the falsifier's :class:`ddma.core.falsify.Game`: the abstraction, the
    simulator, the options, the random generator, and helpers to find related states and
    report violations.
    """

    moves: Callable
    start: Callable | None = None
    requires: Callable | None = None


_REFINE = {"alternating_simulation": _lazy(".refinement", "_refine_alternating")}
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
}


def builtin_table() -> dict:
    """The built-in table ``relation_kinds.json`` as read from the package."""
    text = resources.files("ddma.core").joinpath("relation_kinds.json").read_text("utf-8")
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
                refine=_REFINE.get(e["key"]),
                play=dict(_PLAY.get(e["key"], {})),
            ),
            replace=True,
        )


_load_builtin()
