"""Compositional abstraction and safety control with overlapping subsystems (Meyer, Girard and
Witrant 2018).

The system is :math:`x^+ \\in f(x, u) + W` on a box :math:`X` that is also the safe set, with
inputs in a box :math:`U` ([meyer2018compositional], (1) and Assumption 1). It is split into
:math:`m` subsystems. Subsystem :math:`\\sigma`

- *controls* the states :math:`I_\\sigma^c` with the inputs :math:`J_\\sigma`. The sets
  :math:`I_\\sigma^c` form a partition of the states, the sets :math:`J_\\sigma` one of the inputs;
- *models* the states :math:`I_\\sigma \\supseteq I_\\sigma^c`. These sets may **overlap**: a
  subsystem may also look at states that another one controls (Sec. III-A).

All other states and inputs are only known to lie in :math:`X` and :math:`U`. With a box
:math:`\\overline F` around the next states, a cell :math:`q_\\sigma` of the modelled states and
an input point :math:`p_\\sigma`, (3) of the source is

.. math::

   \\Phi_\\sigma(q_\\sigma, p_\\sigma) = \\overline F\\big(X \\cap
   \\pi_{I_\\sigma}^{-1}(q_\\sigma),\\ U \\cap \\pi_{J_\\sigma}^{-1}(\\{p_\\sigma\\})\\big).

The successors of :math:`q_\\sigma` are the cells that meet :math:`\\Phi_\\sigma` (4). The pair may
leave the safe set when a *controlled* state may leave it, or when no cell is met (5). That another
state may leave is not counted: the subsystem that controls it takes care of it.

Every subsystem is a small safety game with a largest controller :math:`C_\\sigma^*`. The controller

.. math::

   C_c(x) = \\{u : u_{J_\\sigma} \\in C_\\sigma^*(q_\\sigma(x)) \\text{ for all } \\sigma\\}
   \\qquad (10)

keeps the whole system safe (Thms. 3 and 5). The composed abstraction is never built for this;
:meth:`OverlappingAbstraction.compose` builds it for small systems.

ddma's own steps are [elementary]: closed cells (a cell that is only touched counts as met, so
there may be more successors, never fewer), subsystems without inputs (one empty input point; the
proofs do not use :math:`J_\\sigma \\ne \\emptyset`), and the exact number of cells of the domain
(:meth:`OverlappingController.n_winning`), counted by eliminating one coordinate after the other.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core import Assumption, Box, Citation, Guarantee, RelationHolds, SpecificationSatisfied
from ..core.finite_model.finite import IndexBoxTransitions, SafetyResult
from .interval_reachability import DT_MM, POINTS, decomposition_points

__all__ = [
    "Decomposition",
    "MixedMonotoneImage",
    "OverlappingAbstraction",
    "OverlappingController",
    "Subsystem",
    "SubsystemAbstraction",
    "decompose_by_influence",
    "overlapping_abstraction",
]

MGW = "meyer2018compositional"
ABSTRACTION_SOURCE = Citation(MGW, "(3)-(7), Thm. 3 (composed abstraction, feedback refinement)")
CONTROLLER_SOURCE = Citation(MGW, "(10), Thm. 5 (controllers of the subsystems together)")
SAFETY_SOURCE = Citation("tabuada2009verification", "Thm. 6.6 (maximal fixed point)")
REFINE_SOURCE = Citation("reissig2017feedback", "Def. V.2, Thm. VI.3 (refined controller)")

_MARGIN = 1e-12  # relative outward margin of the box images (rounding)
_SLACK = 2e-12  # a box that leaves X by the margin alone does not leave it


# ---------------------------------------------------------------------------- decompositions


def _indices(a, n, name) -> tuple[int, ...]:
    out = tuple(sorted(int(i) for i in a))
    if len(set(out)) != len(out) or any(i < 0 or i >= n for i in out):
        raise ValueError(f"{name} must be distinct indices in 0..{n - 1}, got {tuple(a)}")
    return out


@dataclass(frozen=True)
class Subsystem:
    """The index sets of one subsystem, counted from 0: the states it controls
    (:math:`I_\\sigma^c`), the states it models (:math:`I_\\sigma \\supseteq I_\\sigma^c`) and its
    inputs (:math:`J_\\sigma`)."""

    controlled: tuple[int, ...]
    modelled: tuple[int, ...]
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class Decomposition:
    """A split of ``n_x`` states and ``n_u`` inputs into overlapping subsystems
    ([meyer2018compositional], Sec. III-A). The controlled states and the inputs of the
    subsystems must each form a partition. ``subsystems``: :class:`Subsystem` records or triples
    ``(controlled, modelled, inputs)``."""

    n_x: int
    n_u: int
    subsystems: tuple[Subsystem, ...]

    def __post_init__(self):
        subs = []
        for s in self.subsystems:
            c, i, j = (s.controlled, s.modelled, s.inputs) if isinstance(s, Subsystem) else s
            c = _indices(c, self.n_x, "controlled states")
            i = _indices(i, self.n_x, "modelled states")
            if not c or not set(c) <= set(i):
                raise ValueError(
                    "a subsystem controls at least one state and models what it controls"
                )
            subs.append(Subsystem(c, i, _indices(j, self.n_u, "inputs")))
        for what, n, parts in (
            ("states", self.n_x, [s.controlled for s in subs]),
            ("inputs", self.n_u, [s.inputs for s in subs]),
        ):
            if sorted(itertools.chain.from_iterable(parts)) != list(range(n)):
                raise ValueError(
                    f"every one of the {n} {what} must belong to exactly one subsystem"
                )
        object.__setattr__(self, "subsystems", tuple(subs))

    @classmethod
    def centralized(cls, n_x: int, n_u: int) -> Decomposition:
        """One subsystem with everything: the usual abstraction."""
        return cls(n_x, n_u, ((range(n_x), range(n_x), range(n_u)),))

    @property
    def overlaps(self) -> bool:
        """Whether some subsystem models a state that it does not control."""
        return any(s.controlled != s.modelled for s in self.subsystems)

    def without_overlap(self) -> Decomposition:
        """The same subsystems, each modelling only the states it controls (Sec. IV-A)."""
        return Decomposition(
            self.n_x,
            self.n_u,
            tuple((s.controlled, s.controlled, s.inputs) for s in self.subsystems),
        )

    def coarsening(self, other: Decomposition) -> tuple[int, ...] | None:
        """The map :math:`\\gamma` of [meyer2018compositional], Assumption 2, from the subsystems
        of ``self`` to those of ``other``: each index set of a subsystem of ``self`` lies in that
        of its image. ``None`` when there is none. Then the composed abstraction of ``other`` is at
        least as precise (Thm. 7, for box images that grow with their arguments, Assumption 3)."""
        if (self.n_x, self.n_u) != (other.n_x, other.n_u):
            return None
        gamma = []
        for s in self.subsystems:
            for k, t in enumerate(other.subsystems):
                if (
                    set(s.controlled) <= set(t.controlled)
                    and set(s.modelled) <= set(t.modelled)
                    and set(s.inputs) <= set(t.inputs)
                ):
                    gamma.append(k)
                    break
            else:
                return None
        return tuple(gamma)


def decompose_by_influence(J_lo, J_hi, X, U, max_modelled: int | None = None) -> Decomposition:
    """A decomposition read from bounds ``J_lo``, ``J_hi`` (n_x, n_x + n_u) on the derivatives in
    :math:`(x, u)`: a choice of ddma in the spirit of [meyer2018compositional], Remark 1 (one
    subsystem per component, which also models the states that act on it).

    The influence of a coordinate on a next state is the largest slope times the width of its
    range in ``X`` or ``U``. Each state goes to the input that influences it most. The states that
    no input influences follow one by one: always the one on which a state with a subsystem acts
    most, into that subsystem. States on which none of those acts join the first subsystem. An
    input that got no state joins the subsystem it influences most. Each subsystem then also
    models every state that acts on its controlled ones; ``max_modelled`` keeps only the strongest
    of them, up to this number of modelled states in all. Any decomposition is sound; this one is
    only a guess at a good one."""
    J = np.maximum(np.abs(np.asarray(J_lo, float)), np.abs(np.asarray(J_hi, float)))
    n = J.shape[0]
    m = J.shape[1] - n
    width = np.concatenate(
        [np.asarray(X.hi, float) - np.asarray(X.lo, float), np.asarray(U.hi, float) - U.lo]
    )
    if m < 1 or width.size != n + m:
        raise ValueError("J_lo, J_hi must be (n_x, n_x + n_u) for the boxes X and U, with n_u >= 1")
    S = J * width
    A, B = S[:, :n].copy(), S[:, n:]
    np.fill_diagonal(A, 0.0)
    group = np.where(B.max(axis=1) > 0, B.argmax(axis=1), -1)
    while np.any(group < 0):
        free = np.flatnonzero(group < 0)
        known = np.flatnonzero(group >= 0)
        links = A[np.ix_(free, known)]
        if links.size == 0 or links.max() == 0:
            group[free] = group[known[0]] if known.size else 0  # nothing acts on them
            break
        a, b = np.unravel_index(links.argmax(), links.shape)
        group[free[a]] = group[known[b]]
    owners = sorted(set(group.tolist()))
    inputs = {g: [g] for g in owners}
    for j in range(m):
        if j not in inputs:
            gains = [B[group == g, j].max() for g in owners]
            inputs[owners[int(np.argmax(gains))]].append(j)
    subs = []
    for g in owners:
        controlled = np.flatnonzero(group == g)
        pull = A[controlled].max(axis=0)
        pull[controlled] = 0.0
        others = [i for i in np.argsort(-pull, kind="stable") if pull[i] > 0]
        if max_modelled is not None:
            others = others[: max(0, int(max_modelled) - controlled.size)]
        subs.append((controlled, [*controlled, *others], inputs[g]))
    return Decomposition(n, m, tuple(subs))


# ------------------------------------------------------------------------------- box images


class MixedMonotoneImage:
    """A box around :math:`f([\\underline x, \\overline x], [\\underline u, \\overline u]) + W`
    from bounds on the derivatives of ``f`` in :math:`z = (x, u)`: two evaluations of a
    decomposition function per output ([meyer2021interval], Prop. 4.2, with the evaluation points
    of [meyer2019tira], (6) and (8); the inputs are treated as the disturbance there). The box is
    the smallest one when no derivative changes sign. The bounds are the same everywhere, so a
    larger argument gives a larger box (Assumption 3 of [meyer2018compositional]) [elementary: the
    decomposition function increases in its first and decreases in its second argument].

    - ``f(x, u) -> (k, n_x)``: the map, for rows.
    - ``J_lo``, ``J_hi`` (n_x, n_x + n_u): the bounds, valid on X times U.
    - ``w_lo``, ``w_hi``: the additive disturbance box, in state units.
    - ``origin``, ``certified``: where the bounds come from and whether they are known to hold.
    """

    sources = (DT_MM, POINTS)

    def __init__(self, f, J_lo, J_hi, w_lo=0.0, w_hi=0.0, origin="", certified=True):
        self.f = f
        self.J_lo, self.J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
        self.n_x = self.J_lo.shape[0]
        self._alpha, self._hat = decomposition_points(self.J_lo, self.J_hi)
        self.w_lo = np.broadcast_to(np.asarray(w_lo, float), (self.n_x,))
        self.w_hi = np.broadcast_to(np.asarray(w_hi, float), (self.n_x,))
        if np.any(self.w_lo > self.w_hi):
            raise ValueError("w_lo must be <= w_hi")
        self.origin, self.certified = origin, bool(certified)

    def _g(self, i, z, z_hat):
        p = np.where(self._hat[i], z_hat, z)
        y = np.asarray(self.f(p[:, : self.n_x], p[:, self.n_x :]), float)[:, i]
        return y + (z - z_hat) @ self._alpha[i]

    def box_image(self, lo, hi, u_lo, u_hi, outputs=None):
        """``(ylo, yhi)``: rows of boxes that contain the next states for rows of state boxes
        ``[lo, hi]`` and input boxes ``[u_lo, u_hi]``, widened by a relative 1e-12.
        ``outputs``: only these coordinates of the next state (default all)."""
        outputs = range(self.n_x) if outputs is None else outputs
        z_lo, z_hi = np.hstack([lo, u_lo]), np.hstack([hi, u_hi])
        ylo = np.stack([self._g(i, z_lo, z_hi) + self.w_lo[i] for i in outputs], axis=1)
        yhi = np.stack([self._g(i, z_hi, z_lo) + self.w_hi[i] for i in outputs], axis=1)
        if np.any(ylo > yhi + 1e-9 * (1 + np.abs(yhi))):
            raise ValueError("the box is empty: the derivative bounds do not hold on it")
        ylo, yhi = np.minimum(ylo, yhi), np.maximum(ylo, yhi)
        return ylo - _MARGIN * (1 + np.abs(ylo)), yhi + _MARGIN * (1 + np.abs(yhi))

    def assumption(self) -> Assumption:
        """That the derivative bounds hold on X times U and W bounds the disturbance."""
        return Assumption(
            name="jacobian_bounds",
            statement="x+ in f(x, u) + [w_lo, w_hi] with f known and its derivatives in (x, u) in "
            "[J_lo, J_hi] on X times U" + (f"; bounds from: {self.origin}" if self.origin else ""),
            origin="given",
            certified=self.certified,
            source=DT_MM,
        )


# ------------------------------------------------------------------------------ abstraction


@dataclass(frozen=True)
class SubsystemAbstraction:
    """One symbolic subsystem :math:`S_\\sigma` ([meyer2018compositional], Sec. III-B).

    ``shape``: cells per modelled state; ``points`` (p, number of its inputs): its input points;
    ``first``, ``last`` (cells, p, number of modelled states): the index box of the successors (4);
    ``controlled_leaves``, ``misses`` (cells, p): the two reasons of (5) for a step out of the safe
    set, a controlled state may leave it, and no cell is met. ``first`` and ``last`` mean nothing
    where ``misses`` is set."""

    index: Subsystem
    shape: tuple[int, ...]
    points: np.ndarray
    first: np.ndarray = field(repr=False)
    last: np.ndarray = field(repr=False)
    controlled_leaves: np.ndarray = field(repr=False)
    misses: np.ndarray = field(repr=False)

    @property
    def leaves(self) -> np.ndarray:
        """(cells, p): :math:`\\mathrm{Out}_\\sigma` is a successor (5)."""
        return self.controlled_leaves | self.misses

    @property
    def transitions(self) -> IndexBoxTransitions:
        """The finite system on the cells; a pair that may leave is not enabled, which changes
        nothing in a safety game."""
        return IndexBoxTransitions(self.shape, ~self.leaves, self.first, self.last)

    @property
    def n_states(self) -> int:
        """Number of cells :math:`|X_\\sigma^0|`."""
        return len(self.leaves)

    def safety(self, backend: str = "auto") -> SafetyResult:
        """The largest safety controller :math:`C_\\sigma^*` of the subsystem."""
        return self.transitions.safety(np.ones(self.n_states, bool), backend=backend)


def _axis_points(inputs, n_u):
    out = [np.unique(np.asarray(v, float).ravel()) for v in inputs]
    if len(out) != n_u or any(v.size == 0 for v in out):
        raise ValueError(f"inputs needs {n_u} non-empty lists of values, one per input coordinate")
    return out


def _grid(axes):
    """All combinations of the arrays ``axes`` as rows, the last one running fastest."""
    if not axes:
        return np.zeros((1, 0))
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))


def _met_cells(ylo, yhi, edges):
    """First and last closed cell of ``edges`` that ``[ylo, yhi]`` meets (up to a relative 1e-9 of
    the smallest cell); first > last when there is none."""
    tol = 1e-9 * float(np.min(np.diff(edges)))
    first = np.searchsorted(edges[1:], ylo - tol, side="left")
    last = np.searchsorted(edges[:-1], yhi + tol, side="right") - 1
    return first, last


def overlapping_abstraction(
    image, cells, U, inputs: Sequence, decomposition: Decomposition, max_pairs: float = 5e7
) -> OverlappingAbstraction:
    """The symbolic subsystems of ``decomposition`` ([meyer2018compositional], (3)-(5)).

    - ``image``: ``image.box_image(lo, hi, u_lo, u_hi)`` gives boxes that contain all next states
      from state boxes and input boxes, and ``image.assumption()`` says what they rest on; for
      example :class:`MixedMonotoneImage` or
      :class:`~ddma.methods.jacobian_image.JacobianBoundImage` (with input bounds).
    - ``cells``: a :class:`~ddma.RectangularPartition` of the safe box X, which is also the domain.
    - ``U``: the input box; ``inputs``: per input coordinate the values the controller may use.
    - ``max_pairs``: refuse a subsystem with more pairs of cell and input point than this."""
    d = decomposition
    edges = [np.asarray(e, float) for e in cells.edges]
    axes = _axis_points(inputs, d.n_u)
    X_lo, X_hi = np.array([e[0] for e in edges]), np.array([e[-1] for e in edges])
    U_lo, U_hi = np.asarray(U.lo, float).ravel(), np.asarray(U.hi, float).ravel()
    if len(edges) != d.n_x or U_lo.size != d.n_u:
        raise ValueError("cells and U must have the dimensions of the decomposition")
    if any(v[0] < U_lo[j] or v[-1] > U_hi[j] for j, v in enumerate(axes)):
        raise ValueError("the input values must lie in U")
    parts = []
    for s in d.subsystems:
        ix, jx = list(s.modelled), list(s.inputs)
        shape = tuple(edges[i].size - 1 for i in ix)
        k, p = math.prod(shape), math.prod(axes[j].size for j in jx)
        if k * p > max_pairs:
            raise ValueError(
                f"subsystem {s} has more than {max_pairs:.2g} pairs of cell and input point"
            )
        points = _grid([axes[j] for j in jx])
        lo, hi = np.tile(X_lo, (k, 1)), np.tile(X_hi, (k, 1))
        lo[:, ix] = _grid([edges[i][:-1] for i in ix])
        hi[:, ix] = _grid([edges[i][1:] for i in ix])
        first = np.zeros((k, p, len(ix)), np.int32)
        last = np.zeros((k, p, len(ix)), np.int32)
        exits, misses = np.zeros((k, p), bool), np.zeros((k, p), bool)
        for a, u in enumerate(points):
            u_lo, u_hi = np.tile(U_lo, (k, 1)), np.tile(U_hi, (k, 1))
            u_lo[:, jx] = u_hi[:, jx] = u
            if isinstance(image, MixedMonotoneImage):
                ylo, yhi = image.box_image(lo, hi, u_lo, u_hi, outputs=ix)
            else:
                ylo, yhi = (
                    np.asarray(y, float)[:, ix] for y in image.box_image(lo, hi, u_lo, u_hi)
                )
            if not np.all(ylo <= yhi):  # also refuses NaN
                raise ValueError("box_image returned an empty or undefined box")
            for c, i in enumerate(ix):
                if i in s.controlled:
                    exits[:, a] |= ylo[:, c] < X_lo[i] - _SLACK * (1 + abs(X_lo[i]))
                    exits[:, a] |= yhi[:, c] > X_hi[i] + _SLACK * (1 + abs(X_hi[i]))
                f, g = _met_cells(ylo[:, c], yhi[:, c], edges[i])
                misses[:, a] |= f > g
                first[:, a, c] = np.minimum(f, shape[c] - 1)
                last[:, a, c] = np.maximum(g, 0)
        parts.append(SubsystemAbstraction(s, shape, points, first, last, exits, misses))
    return OverlappingAbstraction(d, cells, U, tuple(axes), tuple(parts), image)


@dataclass(frozen=True)
class OverlappingAbstraction:
    """The symbolic subsystems of a decomposition (:func:`overlapping_abstraction`). ``cells``: the
    partition of the safe box; ``inputs``: the values per input coordinate; ``parts``: one
    :class:`SubsystemAbstraction` per subsystem; ``image``: the box images used."""

    decomposition: Decomposition
    cells: object
    U: object
    inputs: tuple
    parts: tuple[SubsystemAbstraction, ...]
    image: object = field(repr=False, default=None)

    @property
    def n_pairs(self) -> int:
        """Pairs of cell and input point over all subsystems, each one box image."""
        return sum(p.leaves.size for p in self.parts)

    def n_transitions(self) -> int:
        """Transitions of all subsystems between their cells."""
        return sum(p.transitions.n_transitions() for p in self.parts)

    def safety(self, backend: str = "auto") -> OverlappingController:
        """The controller :math:`C_c` of [meyer2018compositional], (10), from the largest safety
        controllers of the subsystems. It need not be the largest safety controller of the
        composed abstraction, except without overlap (Prop. 6), and its domain can be empty
        although every subsystem has a controller (Remark 5)."""
        return OverlappingController(self, tuple(p.safety(backend) for p in self.parts))

    def compose(self, max_pairs: float = 5e6, system=None):
        """The composed abstraction :math:`S_c` ((6), (7)) as a
        :class:`~ddma.methods.symbolic.GridAbstraction` on all cells of X, for small systems. The
        successors of a cell are again an index box, the intersection of those of the subsystems
        [elementary]. A pair that may leave X is not enabled; every other pair has a successor
        (Prop. 2). ``system``: the concrete system for the record."""
        from .. import FinitePointPartition
        from ..core.relation.relations import CellInputs, Relation
        from .symbolic import GridAbstraction, _cell_witness

        d, shape = self.decomposition, tuple(self.cells.shape)
        n_v = tuple(v.size for v in self.inputs)
        k, p = np.prod(shape, dtype=float), np.prod(n_v, dtype=float)
        if k * p > max_pairs:
            raise ValueError(
                f"the composed abstraction has {k * p:.2g} pairs, more than {max_pairs:.2g}"
            )
        k, p = int(k), int(p)
        q = np.stack(np.unravel_index(np.arange(k), shape), axis=1)
        v = np.stack(np.unravel_index(np.arange(p), n_v), axis=1)
        enabled = np.ones((k, p), bool)
        first = np.zeros((k, p, d.n_x), np.int32)
        last = np.broadcast_to(np.asarray(shape, np.int32) - 1, (k, p, d.n_x)).copy()
        for part in self.parts:
            ix, jx = list(part.index.modelled), list(part.index.inputs)
            a = np.ravel_multi_index(tuple(q[:, ix].T), part.shape)
            b = (
                np.ravel_multi_index(tuple(v[:, jx].T), tuple(n_v[j] for j in jx))
                if jx
                else np.zeros(p, np.intp)
            )
            at = np.ix_(a, b)
            enabled &= ~part.leaves[at]
            first[..., ix] = np.maximum(first[..., ix], part.first[at])
            last[..., ix] = np.minimum(last[..., ix], part.last[at])
        if np.any(enabled & np.any(first > last, axis=-1)):
            raise AssertionError("a pair that stays in X has no successor, against Prop. 2")
        points = FinitePointPartition(_grid(self.inputs))
        relation = Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=_cell_witness(self.cells, np.zeros(d.n_x, bool)),
            interface=CellInputs(points),
        )
        out = GridAbstraction(
            self.cells, points, enabled, first, last, None, None, relation, self.image.assumption(),
            f"composition of {len(self.parts)} overlapping subsystems",
            sources=self._sources, note=self._note,
        )  # fmt: skip
        out.method_name = "ddma.overlapping"
        out.input_set = self.U
        out.domain = Box(self.cells.lo, self.cells.hi)
        if system is not None:
            out.concrete, out.time = system, system.time
        return out

    @property
    def _sources(self):
        return (ABSTRACTION_SOURCE, *getattr(self.image, "sources", ()))

    _note = (
        "every state is related to the cell that contains it (Thm. 3); cells are closed, so cells "
        "that are only touched are successors too [elementary]; a pair that may leave X is "
        "not enabled"
    )

    @property
    def guarantee(self) -> Guarantee:
        """The composed abstraction is related to the system by a feedback refinement relation
        ([meyer2018compositional], Thm. 3), given the box images."""
        from ..core.relation.relations import Relation
        from .symbolic import _cell_witness

        witness = _cell_witness(self.cells, np.zeros(self.decomposition.n_x, bool))
        return Guarantee(
            RelationHolds(Relation("feedback_refinement", "concrete", None, witness=witness)),
            (self.image.assumption(),),
            sources=self._sources,
            note=self._note,
        )


# ------------------------------------------------------------------------------- controller


def _count(shape, factors) -> int:
    """Number of index vectors of the box ``shape`` that satisfy all ``factors``, pairs ``(axes,
    boolean table)``: eliminate one coordinate after the other, the one with the smallest table
    first."""
    dtype = np.int64 if np.prod(np.asarray(shape, float)) < 2.0**62 else object
    tables = [(tuple(a), np.asarray(t, bool).astype(np.int64).astype(dtype)) for a, t in factors]
    left = set(range(len(shape)))
    total = 1
    while left:
        joined = {i: {a for ax, _ in tables if i in ax for a in ax} | {i} for i in left}
        i = min(left, key=lambda j: (np.prod([float(shape[a]) for a in joined[j]]), j))
        axes = sorted(joined[i])
        table = np.ones([shape[a] for a in axes], dtype=np.int64).astype(dtype)
        for ax, t in tables:
            if i in ax:  # axes are sorted, so inserting length-1 axes aligns them
                table = table * t.reshape([shape[a] if a in ax else 1 for a in axes])
        table = table.sum(axis=axes.index(i))
        rest = tuple(a for a in axes if a != i)
        tables = [(ax, t) for ax, t in tables if i not in ax]
        if rest:
            tables.append((rest, table))
        else:
            total *= int(table)
        left.remove(i)
    return total


@dataclass(frozen=True)
class OverlappingController:
    """The controller :math:`C_c` of [meyer2018compositional], (10): each subsystem chooses its own
    inputs from the cell of the states it models. ``results``: per subsystem the
    :class:`~ddma.core.finite_model.finite.SafetyResult`."""

    abstraction: OverlappingAbstraction
    results: tuple[SafetyResult, ...]

    def local_cells(self, x) -> np.ndarray:
        """(k, m): the flat cell of every subsystem for the rows of ``x``, -1 outside X."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full((len(x), len(self.results)), -1, np.intp)
        ok = np.asarray(self.abstraction.cells.contains(x), bool)
        if ok.any():
            q = self.abstraction.cells.locate(x[ok])
            for s, part in enumerate(self.abstraction.parts):
                at = tuple(q[:, list(part.index.modelled)].T)
                out[ok, s] = np.ravel_multi_index(at, part.shape)
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in the domain of the controller."""
        q = self.local_cells(x)
        won = [(q[:, s] >= 0) & r.winning[q[:, s]] for s, r in enumerate(self.results)]
        return np.all(won, axis=0)

    def allowed_values(self, x) -> list[np.ndarray] | None:
        """Per subsystem the allowed input points (rows) at the state ``x``; any combination is
        allowed. ``None`` outside the domain."""
        if not self.contains(x)[0]:
            return None
        q = self.local_cells(x)[0]
        return [
            part.points[r.allowed[q[s]]]
            for s, (part, r) in enumerate(zip(self.abstraction.parts, self.results))
        ]

    def safe_inputs(self, x) -> tuple[np.ndarray, np.ndarray]:
        """``(u, has)``: for each row of ``x`` the first allowed input point of every subsystem, and
        whether the row lies in the domain (NaN where it does not)."""
        q, has = self.local_cells(x), self.contains(x)
        u = np.full((len(q), self.abstraction.decomposition.n_u), np.nan)
        for s, (part, r) in enumerate(zip(self.abstraction.parts, self.results)):
            jx = list(part.index.inputs)
            if jx:
                u[np.ix_(has, jx)] = part.points[r.allowed[q[has, s]].argmax(axis=1)]
        return u, has

    def safe_input(self, x) -> np.ndarray | None:
        """One allowed input at the state ``x``, or ``None`` outside the domain."""
        u, has = self.safe_inputs(np.asarray(x, float).reshape(1, -1))
        return u[0] if has[0] else None

    __call__ = safe_input

    def n_winning(self) -> int:
        """Exact number of cells of X in the domain, without listing them."""
        return _count(
            self.abstraction.cells.shape,
            [
                (p.index.modelled, r.winning.reshape(p.shape))
                for p, r in zip(self.abstraction.parts, self.results)
            ],
        )

    def winning_fraction(self) -> float:
        """Share of the cells of X in the domain."""
        n = 1
        for k in self.abstraction.cells.shape:
            n *= int(k)
        return self.n_winning() / n

    def domain(self, max_cells: float = 5e7) -> np.ndarray:
        """The domain as a boolean array over the grid of X, for small systems."""
        shape = tuple(self.abstraction.cells.shape)
        if np.prod(shape, dtype=float) > max_cells:
            raise ValueError(f"the grid of X has more than {max_cells:.2g} cells; use n_winning")
        out = np.ones(shape, bool)
        for p, r in zip(self.abstraction.parts, self.results):
            ix = p.index.modelled
            out &= r.winning.reshape([shape[i] if i in ix else 1 for i in range(len(shape))])
        return out

    @property
    def guarantee(self) -> Guarantee:
        """From every state of the domain, with any allowed inputs, the system stays in X for ever:
        [meyer2018compositional], Thm. 5, on the composed abstraction, and Reissig et al. 2017, Thm.
        VI.3, for the real system."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(CONTROLLER_SOURCE, SAFETY_SOURCE, REFINE_SOURCE),
            depends_on=(self.abstraction.guarantee,),
            note="static controller: every subsystem reads the states it models and picks any "
            "of its allowed input points; the safe set is the box that the cells cover; up to "
            "rounding "
            "(a step that ends exactly on its edge can be computed as slightly outside)",
        )
