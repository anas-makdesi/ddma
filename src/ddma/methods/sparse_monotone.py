"""Upper- and lower-sparse abstractions of monotone systems: a complete abstraction pair.

Source: Saoud, Makdesi, Maghenem, Girard and Arcak, "Complete abstractions of monotone
control systems: from model-based to data-driven systems", arXiv 2608.06689 (2026)
[saoud2026complete], Sec. IV-A, eqs. (6) and (7), Thm. 2; Def. 3 (the relation, an
:math:`\\varepsilon`-approximate strong upper alternating simulation, ASUAS) and Thm. 1
(controller refinement under lower-closed specifications); Thm. 3 (the gap between the two
abstractions, eq. (13)).

Setting (Sec. II-C): a discrete-time system :math:`x^+ = f(x, u, d)` that is monotone in an
orthant order :math:`x \\preceq y \\iff \\sigma_i x_i \\le \\sigma_i y_i` (Def. 2, ddma's
orthant form), a lower-closed state set X, the disturbance in a finite union of intervals
(Assumption 1) and a lower-closed specification. On a grid of boxes
:math:`q = [x^q_1, x^q_2]` (lower and upper corner in the order) and finitely many inputs
that include the smallest input of U (Sec. IV-A: :math:`u_0 = \\underline U`):

- the **upper-sparse** abstraction :math:`U_\\Sigma` (eq. (6)) moves from the image of the
  upper corner, :math:`q' \\in \\Delta_U(q, u) \\iff f(x^q_2, u, d^m_2) \\in q'` for some
  interval m, with output :math:`x^q_2`. It is above the system:
  :math:`U_\\Sigma \\preccurlyeq^0_u S_\\Sigma` (Thm. 2), so its controllers refine to the
  system (Thm. 1): its winning cells are **yes**;
- the **lower-sparse** abstraction :math:`L_\\Sigma` (eq. (7)) moves from the image of the
  lower corner, :math:`q' \\in \\Delta_L(q, u) \\iff f(x^q_1, u, d^m_2) \\in q'`, with output
  :math:`x^q_1`. It is below the system: :math:`S_\\Sigma \\preccurlyeq^0_u L_\\Sigma`
  (Thm. 2), so a concrete controller gives one of :math:`L_\\Sigma` and a cell that
  :math:`L_\\Sigma` loses is **no** (text after Thm. 2; the conditions of the claim are in
  the relation kind ``upper_alternating_simulation``).

:math:`d^m_2` is the top, in the order in which f increases, of the m-th disturbance
interval: the worst disturbance for a lower-closed specification. Both abstractions use it.

ddma's grid: a product grid of a box G, the cells closed boxes (a point on a shared face
moves to every cell that contains it, as the source's closed intervals do; its footnote 3
ignores the faces). The state set must be the lower closure :math:`X = \\downarrow G` of the
box (its top faces in the order are those of X, and X is unbounded below), which is the case
of the vehicle of Sec. VI (h >= 0, v <= v_max, every h above the grid safe). Points that the
dynamics move below G (in the order) are handled differently by the two abstractions:

- :class:`OpenBelowGrid` (upper abstraction): the cells on the lower faces of G extend to
  :math:`-\\infty` in the order, so the cells partition all of X; a successor below G lies in
  such a cell. Thm. 2 holds on this partition: its proof for :math:`U_\\Sigma` uses only
  the upper corners and :math:`q' \\subseteq X` [elementary: intervals unbounded below];
- :class:`GridAndBelow` (lower abstraction): the bounded cells of G plus one extra state
  for :math:`X \\setminus G`, which is safe and keeps every input (a winning sink). It makes
  the lower abstraction only more optimistic, so its losing cells are still losing for the
  system [elementary: the relation :math:`\\{(q, x) : x^q_1 \\preceq x\\} \\cup
  \\{(\\text{sink}, x)\\}` satisfies Def. 3 with output :math:`-\\infty` for the sink].

A pair is disabled when the image under *any* disturbance interval lies above the top faces
of G (outside X), in both abstractions. The source disables it only when every interval's
image does (eqs. (6), (7)); the two agree for one interval. ddma's rule matches its semantics,
in which a run that leaves X loses; for the upper abstraction it is what the proof of Thm. 2
needs with several intervals. For the no answer the source's rule would also be sound; ddma's
rule gives more no answers and R-0077 proves them.

**The no answer.** Read through the printed Thm. 1, a cell that :math:`L_\\Sigma` loses only
rules out controllers whose inputs are among the abstract inputs. R-0077 (new; decided with
Anas 2026-12-15) proves it for every controller (any input in U, any memory), from every state
above the cell's lower corner, by rounding the controller's input down to an abstract input
(the least input of U is one of them). The no pieces of :meth:`SparsePair.answers` carry that
claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..core.finite_model.families import AbstractionFamily, FamilyMember
from ..core.finite_model.finite import ExplicitTransitions, IndexBoxTransitions, SafetyResult
from ..core.finite_model.rectangular import RectangularPartition
from ..core.goal.answers import NO, YES, AnswerConflict, AnswerPiece, Answers, answer_finite
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, NoController, RelationHolds
from ..core.relation.goals import Goal, ask_carry_over
from ..core.relation.relations import CornerOrder, OrderedInputPoints, OrderedOutputs, Relation

__all__ = [
    "MonotoneMap",
    "OpenBelowGrid",
    "GridAndBelow",
    "SparseAbstraction",
    "SparsePair",
    "sparse_pair",
    "precision_from_cells",
]

SOURCE = "saoud2026complete"


def _signs(s, n, name):
    s = np.ones(n) if s is None else np.asarray(s, float).reshape(-1)
    if s.size != n or not np.all(np.isin(s, (-1.0, 1.0))):
        raise ValueError(f"{name} must hold {n} entries of +1 or -1")
    return s


@dataclass
class MonotoneMap:
    """A discrete-time system :math:`x^+ = f(x, u, d)` monotone in an orthant order
    ([saoud2026complete], Def. 2), with the disturbance in a union of intervals
    (Assumption 1).

    ``f(x, u, d)``: successors for rows ``x`` (k, n), ``u`` (k, m), ``d`` (k, p).
    ``state_signs`` :math:`\\sigma` and ``input_signs`` :math:`\\tau` (+1/-1): f is
    monotone, :math:`\\sigma \\odot f(x, u, d) \\le \\sigma \\odot f(y, v, d)` whenever
    :math:`\\sigma \\odot x \\le \\sigma \\odot y` and :math:`\\tau \\odot u \\le \\tau \\odot
    v`. ``worst`` (M, p): for each disturbance interval its top :math:`d^m_2` in the order in
    which f increases (the disturbance with the highest successor); one row with p = 0 for a
    system without disturbance. Every row must be a disturbance the system can take (a point
    of D): a point above D can disable pairs that should stay enabled and give a wrong no;
    :meth:`from_intervals` ensures it, a ``worst`` given directly is not checked.
    ``origin``: where the monotonicity comes from (stated in the
    guarantees' assumption). ``best`` (M, p), optional: for each interval its bottom
    :math:`d^m_1` in the same order (the disturbance with the lowest successor); only the
    lazy yes side (:meth:`SparsePair.lazy_answers`) reads it, for the box abstraction of
    :mod:`ddma.methods.lazy_monotone`; :meth:`from_intervals` sets it.
    """

    f: Callable
    n: int
    m: int
    state_signs: np.ndarray = None
    input_signs: np.ndarray = None
    worst: np.ndarray = None
    origin: str = "given"
    best: np.ndarray = None
    n_evaluations: int = field(default=0, init=False)

    def __post_init__(self):
        self.n, self.m = int(self.n), int(self.m)
        self.state_signs = _signs(self.state_signs, self.n, "state_signs")
        self.input_signs = _signs(self.input_signs, self.m, "input_signs")
        W = np.zeros((1, 0)) if self.worst is None else np.asarray(self.worst, float)
        self.worst = W.reshape(1, -1) if W.ndim < 2 else W
        if self.worst.shape[0] < 1:
            raise ValueError("worst needs one row per disturbance interval")
        if self.best is not None:
            B = np.asarray(self.best, float)
            self.best = B.reshape(1, -1) if B.ndim < 2 else B
            if self.best.shape != self.worst.shape:
                raise ValueError("best needs the shape of worst (one row per interval)")

    @classmethod
    def from_intervals(cls, f, n, m, intervals, disturbance_signs, **kw) -> "MonotoneMap":
        """The map with the disturbance in the union of the boxes ``intervals`` (a list of
        ``(lo, hi)``), f increasing in :math:`\\rho \\odot d` for ``disturbance_signs``
        :math:`\\rho` (+1/-1); ``worst`` is taken as the top corner of each box in that
        order (Assumption 1, :math:`d^m_2`)."""
        rows, low = [], []
        for lo, hi in intervals:
            lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
            rho = _signs(disturbance_signs, lo.size, "disturbance_signs")
            if np.any(lo > hi):
                raise ValueError("each disturbance interval needs lo <= hi")
            rows.append(np.where(rho > 0, hi, lo))
            low.append(np.where(rho > 0, lo, hi))
        return cls(f, n, m, worst=np.array(rows), best=np.array(low), **kw)

    def image(self, x, u, w, inflate=None) -> np.ndarray:
        """``f(x, u, w)`` for rows (k, n), (k, m) and one disturbance ``w`` (p,), moved up
        in the order by ``inflate`` :math:`\\varepsilon \\ge 0` (the perturbed system
        :math:`\\Sigma_\\varepsilon`, eq. (11), at its top: :math:`f + \\sigma \\odot
        \\varepsilon`)."""
        k = x.shape[0]
        self.n_evaluations += k
        y = np.asarray(self.f(x, u, np.broadcast_to(w, (k, w.size))), float).reshape(k, self.n)
        if inflate is not None:
            y = y + self.state_signs * np.asarray(inflate, float)
        return y


def _grid_axes(grid, signs):
    """Per axis: the edges and the side ('lo' or 'hi' end of the edges) that is the bottom
    in the order."""
    return [np.asarray(e, float) for e in grid.edges], np.asarray(signs, float)


class _OrderedGrid:
    """Shared parts of the two partitions: a product grid of boxes and the orthant order."""

    def __init__(self, grid: RectangularPartition, signs):
        if not isinstance(grid, RectangularPartition):
            raise TypeError("grid must be a ddma.RectangularPartition")
        self.grid = grid
        self.signs = _signs(signs, grid.ndim, "signs")
        self.edges = [np.asarray(e, float) for e in grid.edges]
        self.shape = tuple(int(s) for s in grid.shape)
        self.n_grid = int(grid.n_cells)
        self.ndim = grid.ndim
        self.lo = np.asarray(grid.lo, float)
        self.hi = np.asarray(grid.hi, float)
        #: per axis, the coordinate value of the top face of G in the order
        self.top = np.where(self.signs > 0, self.hi, self.lo)
        #: per axis, the coordinate value of the bottom face of G in the order
        self.bottom = np.where(self.signs > 0, self.lo, self.hi)

    def down_box(self):
        """:math:`\\downarrow G` as a :class:`~ddma.core.Box` (unbounded below in the order):
        the state set X both sparse abstractions cover."""
        from ..core import Box

        lo = np.where(self.signs > 0, -np.inf, self.lo)
        hi = np.where(self.signs > 0, self.hi, np.inf)
        return Box(lo, hi)

    def same_as(self, other) -> bool:
        """Same grid (edges) and order."""
        return (
            np.array_equal(self.signs, other.signs)
            and len(self.edges) == len(other.edges)
            and all(np.array_equal(a, b) for a, b in zip(self.edges, other.edges))
        )

    def in_closure(self, x) -> np.ndarray:
        """Per row: whether x lies in :math:`\\downarrow G` (at or below every top face)."""
        X = np.atleast_2d(np.asarray(x, float))
        return np.all(self.signs * X <= self.signs * self.top, axis=1)

    def below(self, x) -> np.ndarray:
        """Per row (k, n) bool: coordinates strictly below G in the order."""
        X = np.atleast_2d(np.asarray(x, float))
        return self.signs * X < self.signs * self.bottom

    def above(self, x) -> np.ndarray:
        """Per row (k, n) bool: coordinates strictly above G in the order (outside X)."""
        X = np.atleast_2d(np.asarray(x, float))
        return self.signs * X > self.signs * self.top

    def grid_corners(self, which: str) -> np.ndarray:
        """(n_grid, n): the lower or upper corner in the order of every bounded grid cell."""
        lo, hi = self.grid.cell_boxes(np.arange(self.n_grid))
        up = np.where(self.signs > 0, hi, lo)
        dn = np.where(self.signs > 0, lo, hi)
        return up if which == "upper" else dn

    def index_boxes(self, P):
        """For points P (k, n) inside G (closed): per axis the first and last index of the
        closed cells that contain the coordinate (two on a shared face), (k, n) each."""
        first = np.empty(P.shape, np.int64)
        last = np.empty(P.shape, np.int64)
        for i, e in enumerate(self.edges):
            K = e.size - 1
            a = np.searchsorted(e, P[:, i], side="left") - 1
            b = np.searchsorted(e, P[:, i], side="right") - 1
            first[:, i] = np.clip(a, 0, K - 1)
            last[:, i] = np.clip(b, 0, K - 1)
        return first, last


class OpenBelowGrid(_OrderedGrid):
    """The cells of the grid G, those on the lower faces of G (in the order) extended to
    :math:`-\\infty` in the order, so that they partition :math:`X = \\downarrow G`: the
    partition of the upper-sparse abstraction (module docstring). Cell numbering: the
    grid's (C order). ``index_of`` raises for a point above G (outside X)."""

    def __init__(self, grid: RectangularPartition, signs):
        super().__init__(grid, signs)
        self.n_cells = self.n_grid

    def covers(self, x) -> np.ndarray:
        """Per row: whether x lies in :math:`\\downarrow G`."""
        return self.in_closure(x)

    def clip(self, x) -> np.ndarray:
        """Points moved up onto G in the coordinates where they lie below it."""
        X = np.atleast_2d(np.asarray(x, float))
        return np.where(self.below(X), self.bottom, X)

    def index_of(self, x) -> np.ndarray:
        """Flat index of the cell of each row (the grid's rule after :meth:`clip`)."""
        X = np.atleast_2d(np.asarray(x, float))
        if not np.all(self.covers(X)):
            raise ValueError("some points lie outside the partitioned set (above the grid)")
        return np.asarray(self.grid.index_of(self.clip(X))).reshape(-1)

    def corner(self, q, which: str) -> np.ndarray:
        """Corners (k, n) of cells ``q`` in the order; a lower corner is :math:`-\\infty`
        (in the order) on an axis where the cell is open below."""
        q = np.atleast_1d(np.asarray(q, np.int64))
        c = self.grid_corners(which)[q]
        if which == "lower":
            mi = np.array(np.unravel_index(q, self.shape)).T
            bottom_idx = np.where(self.signs > 0, 0, np.asarray(self.shape) - 1)
            c = np.where(mi == bottom_idx, -self.signs * np.inf, c)
        return c

    def __repr__(self) -> str:
        return f"OpenBelowGrid(shape={self.shape}, signs={self.signs.tolist()})"


class GridAndBelow(_OrderedGrid):
    """The bounded cells of the grid G (flat indices ``0 .. n_grid - 1``, the grid's C order)
    plus one cell ``n_grid`` for :math:`\\downarrow G \\setminus G`, the points below G in the
    order in some coordinate: the partition of the lower-sparse abstraction (module
    docstring). ``index_of`` raises for a point above G (outside X)."""

    def __init__(self, grid: RectangularPartition, signs):
        super().__init__(grid, signs)
        self.n_cells = self.n_grid + 1
        self.sink = self.n_grid

    def covers(self, x) -> np.ndarray:
        """Per row: whether x lies in :math:`\\downarrow G`."""
        return self.in_closure(x)

    def index_of(self, x) -> np.ndarray:
        """Flat index of the cell of each row: the grid's cell, or ``n_grid`` below G."""
        X = np.atleast_2d(np.asarray(x, float))
        if not np.all(self.covers(X)):
            raise ValueError("some points lie outside the partitioned set (above the grid)")
        out = np.full(X.shape[0], self.sink, np.int64)
        inside = ~np.any(self.below(X), axis=1)
        if inside.any():
            out[inside] = np.asarray(self.grid.index_of(X[inside])).reshape(-1)
        return out

    def corner(self, q, which: str) -> np.ndarray:
        """Corners (k, n) of cells ``q`` in the order; the extra cell's lower corner is
        :math:`-\\infty` in the order and its upper corner the top of G."""
        q = np.atleast_1d(np.asarray(q, np.int64))
        out = np.empty((q.size, self.ndim))
        g = q < self.n_grid
        out[g] = self.grid_corners(which)[q[g]]
        out[~g] = -self.signs * np.inf if which == "lower" else self.top
        return out

    def parent_cells(self, other):
        """For an :class:`OpenBelowGrid` of the same grid and order: the cell of ``other``
        holding each cell of this partition (a bounded grid cell lies in the cell with the
        same index; the extra cell, unbounded below, in none: -1); None for any other
        partition. Lets :meth:`ddma.core.Answers.on` read the upper abstraction's answers
        on the lower one's cells [elementary]."""
        if type(other) is not OpenBelowGrid or not _OrderedGrid.same_as(self, other):
            return None
        out = np.arange(self.n_cells, dtype=np.intp)
        out[self.sink] = -1
        return out

    def __repr__(self) -> str:
        return f"GridAndBelow(shape={self.shape} + 1, signs={self.signs.tolist()})"


def precision_from_cells(alpha, eta) -> np.ndarray:
    """:math:`\\varepsilon_i = \\sum_j \\alpha_{ij} \\eta_j`, the smallest precision that
    eq. (13) of [saoud2026complete] (Thm. 3) allows for the largest cell widths ``eta``
    and the derivative bounds ``alpha`` of Assumption 5 (in the order's coordinates)."""
    return np.asarray(alpha, float) @ np.asarray(eta, float)


@dataclass
class SparseAbstraction:
    """One sparse abstraction (``kind`` ``"upper"`` or ``"lower"``) on its partition.

    ``transitions``: the finite system (:class:`~ddma.core.IndexBoxTransitions` for the
    upper one, :class:`~ddma.core.ExplicitTransitions` with the extra cell for the lower
    one); ``partition``: :class:`OpenBelowGrid` or :class:`GridAndBelow`; ``relation`` and
    ``guarantee``: the ASUAS of Thm. 2 (abstraction on the left for the upper one, the
    system on the left for the lower one) and the guarantee that it holds; ``inputs`` (P, m).
    """

    kind: str
    transitions: object
    partition: object
    relation: Relation
    guarantee: Guarantee
    inputs: np.ndarray
    inflate: Optional[np.ndarray] = None

    def safe_mask(self, safe_lo, safe_hi) -> np.ndarray:
        """The abstract safe set for a lower-closed safe box: the inner mask (cells whose
        states are all safe: the upper corner is safe) for the upper abstraction, the outer
        mask (cells with some safe state: the lower corner is safe; the extra cell is
        safe) for the lower one [elementary: the safe set is lower closed]."""
        P = self.partition
        lo, hi = np.asarray(safe_lo, float), np.asarray(safe_hi, float)
        open_below = np.where(P.signs > 0, lo == -np.inf, hi == np.inf)
        if not np.all(open_below):
            raise ValueError(
                "the safe box must be lower closed in the order: unbounded below on every "
                "axis (lo = -inf where the sign is +1, hi = +inf where it is -1)"
            )
        n = P.n_cells
        which = "upper" if self.kind == "upper" else "lower"
        c = P.corner(np.arange(n), which)
        with np.errstate(invalid="ignore"):
            inside = np.all((c >= lo) & (c <= hi), axis=1)
        # a corner at -inf in the order is inside a lower-closed box
        inf_ok = np.all(np.isfinite(c) | ((c >= lo) & (c <= hi)), axis=1)
        mask = inside & inf_ok
        if self.kind == "lower":
            mask[P.sink] = True
        return mask

    def member(self, name: str = "") -> FamilyMember:
        """This abstraction as a :class:`~ddma.core.FamilyMember` (answers yes for the upper
        abstraction, no for the lower one). Refused for a lower abstraction built with
        ``inflate`` (see :meth:`answers`)."""
        self._no_answers_allowed()
        return FamilyMember(
            name or f"{self.kind}-sparse",
            self.partition,
            finite=self.transitions,
            relation=self.relation,
            guarantee=self.guarantee,
            parameters={"kind": self.kind, "n_inputs": int(self.inputs.shape[0])},
        )

    def as_abstraction(self, system):
        """The record: a :class:`ddma.core.Abstraction` from ``system`` (the concrete system,
        whose state set must be :math:`\\downarrow G`, :meth:`_OrderedGrid.down_box`) to
        this abstraction as a :class:`ddma.core.FiniteTransitionSystem` whose output at
        cell :math:`q` is its corner in the relation (upper corner for the upper
        abstraction, lower corner for the lower one, :math:`-\\infty` in the order where the
        cell is open below), with the relation and guarantee of Thm. 2
        ([saoud2026complete], Def. 3, Sec. IV-A). The relation's side conditions are checked
        when the record is built (:func:`ddma.core.relation_kind` ``check``). Refused for a
        lower abstraction built with ``inflate`` (not related to ``system``)."""
        from ..core import Abstraction, Method
        from ..core.geometry.sets import same_set
        from ..core.system.systems import FiniteTransitionSystem, PointOutput

        self._no_answers_allowed()
        if not same_set(system.state_space, self.partition.down_box()):
            raise ValueError("the concrete state set must be the lower closure of the grid")
        P = self.partition
        corners = P.corner(np.arange(P.n_cells), "upper" if self.kind == "upper" else "lower")
        abstract = FiniteTransitionSystem(
            self.transitions,
            output_space=system.output_space,
            output_map=PointOutput(corners),
            time=system.time,
            name="U_Sigma" if self.kind == "upper" else "L_Sigma",
        )
        params = {
            "kind": self.kind,
            "cells": [int(v) for v in P.shape],
            "n_inputs": int(self.inputs.shape[0]),
        }
        if self.inflate is not None:
            params["inflate"] = self.inflate.tolist()
        method = Method(
            "ddma.sparse_monotone",
            (Citation(SOURCE, "Sec. IV-A eqs. (6)-(7), Thm. 2"),),
            params,
        )
        return Abstraction(system, abstract, self.relation, (self.guarantee,), method)

    def _no_answers_allowed(self):
        if self.kind == "lower" and self.inflate is not None:
            raise ValueError(
                "a lower abstraction of the perturbed system (inflate) gives no answer and no "
                "record about the system itself (it is not related to it); use safety() for "
                "Thm. 3 checks"
            )

    def safety(self, safe_lo, safe_hi, backend: str = "auto") -> SafetyResult:
        """Maximal safety controller of this abstraction for the lower-closed safe box."""
        if self.kind == "upper":  # the lower one is for the answer no
            ask_carry_over(Goal("safety", lower_closed=True), self.relation)
        return self.transitions.safety(self.safe_mask(safe_lo, safe_hi), backend=backend)

    def answers(self, safe_lo, safe_hi, name: str = "", backend: str = "auto"):
        """``(answers, result)``: yes on the winning cells of the upper abstraction, no on
        the cells the lower abstraction loses (:func:`ddma.core.answer_finite`). Refused for a
        lower abstraction built with ``inflate``: it is the abstraction of the perturbed
        system :math:`\\Sigma_\\varepsilon` (eq. (11)), which is harder to control than
        :math:`\\Sigma`, so its no says nothing about :math:`\\Sigma` (confirmation review
        of R-0077, 2026-12-15: :math:`x^+ = x` is safe everywhere, but with
        :math:`\\varepsilon = 1.5` every cell would answer no). Use :meth:`safety`."""
        self._no_answers_allowed()
        a, res = answer_finite(
            self.transitions,
            self.partition,
            "safety",
            relation=self.relation,
            guarantee=self.guarantee,
            safe=self.safe_mask(safe_lo, safe_hi),
            name=name or f"{self.kind}-sparse",
            backend=backend,
        )
        if self.kind == "lower":
            a = Answers(a.specification, [_every_controller(p) for p in a.pieces], a.system)
        return a, res


_NO_CONDITIONS = (
    "for every controller of the concrete system (any input in U, any memory, chosen before "
    "the disturbance), from every state of the cell (and every state above its lower corner "
    "in the order); runs that leave the state set lose; lower-closed safe set solved with "
    "lower-corner masks; closed cells; the abstract inputs contain the least input of U "
    "(R-0077, new; Saoud et al. 2026, Thm. 2 and the text after it)"
)


def _every_controller(piece):
    """The no piece of the lower abstraction with the claim of R-0077 (every controller)."""
    if piece.value != NO:
        return piece
    g = piece.guarantee
    g2 = Guarantee(
        NoController(g.claim.specification, _NO_CONDITIONS),
        assumptions=g.assumptions,
        sources=g.sources,
        depends_on=g.depends_on,
        note=g.note + "; every controller, not only those with abstract inputs (R-0077)",
        results=tuple(g.results) + ("R-0077",),
    )
    return AnswerPiece(piece.partition, piece.cells, NO, g2, piece.source, piece.system)


def _check_inputs(inputs, model, input_box):
    U = np.atleast_2d(np.asarray(inputs, float))
    if U.shape[1] != model.m:
        raise ValueError(f"inputs must have {model.m} columns")
    if input_box is None:
        raise ValueError("input_box (the input set U as (lo, hi)) is required")
    lo, hi = (np.atleast_1d(np.asarray(a, float)) for a in input_box)
    if np.any(U < lo) or np.any(U > hi):
        raise ValueError("the abstract inputs must lie in the input box")
    bottom = np.where(model.input_signs > 0, lo, hi)
    if not np.any(np.all(U == bottom, axis=1)):
        raise ValueError(
            "the abstract inputs must contain the smallest input of U in the order "
            f"({bottom.tolist()}): Sec. IV-A, u_0 = min U, used by Thm. 2 (iii) and R-0077"
        )
    return U


class SparsePair:
    """The upper- and lower-sparse abstractions of [saoud2026complete] (eqs. (6), (7)) on one
    grid, for a :class:`MonotoneMap` ``model`` whose state set is :math:`\\downarrow G`.

    ``grid``: a :class:`~ddma.RectangularPartition` of the box G. ``inputs`` (P, m): the
    abstract inputs, which must lie in ``input_box`` (lo, hi), the input set U, and contain its
    smallest input in the order (Sec. IV-A; needed by Thm. 2 (iii) and by R-0077).
    ``inflate`` :math:`\\varepsilon`: build the abstractions of the perturbed system
    :math:`\\Sigma_\\varepsilon` (eq. (11)) instead, as
    Thm. 3 uses for :math:`L_{\\Sigma_\\varepsilon}`.

    ``faces``: which cells an upper-corner image on a shared face moves to in the upper
    abstraction. ``"closed"`` (default): every closed cell that contains it, as the source's
    closed intervals do. ``"upper"``: only the cell that owns the face under the rule of
    :mod:`ddma.methods.lazy_monotone` (each cell owns its upper face in the order), so the
    upper abstraction is deterministic and is the upper-sparse abstraction on which the lazy
    algorithm of Ivanova et al. 2022 works (Sec. 7.3). Both satisfy Thm. 2 with the same
    relation [elementary]: its proof uses the image only twice, in X for condition (iii)
    (a pair whose image lies above G is disabled) and below the upper corner of the
    successor cell for (iv), which both rules give ([saoud2026complete] leaves the face rule
    open, footnote 3). The lower abstraction always uses closed cells. An undefined (NaN)
    image disables its pair under both rules.
    """

    def __init__(self, model: MonotoneMap, grid, inputs, input_box, inflate=None,
                 faces: str = "closed"):  # fmt: skip
        if faces not in ("closed", "upper"):
            raise ValueError("faces must be 'closed' or 'upper'")
        self.faces = faces
        self.input_box = tuple(np.atleast_1d(np.asarray(a, float)) for a in input_box)
        self.model = model
        self.grid = grid
        if grid.ndim != model.n:
            raise ValueError("the grid must have one axis per state")
        self.inputs = _check_inputs(inputs, model, input_box)
        self.inflate = None if inflate is None else np.asarray(inflate, float)
        if self.inflate is not None and np.any(self.inflate < 0):
            raise ValueError("inflate must be >= 0")
        self._upper = self._lower = None

    # ------------------------------------------------------------------ images
    def _images(self, corners):
        """Images (Q, P, M, n) of the corners under every input and worst disturbance."""
        Q, P = corners.shape[0], self.inputs.shape[0]
        x = np.repeat(corners, P, axis=0)
        u = np.tile(self.inputs, (Q, 1))
        out = [self.model.image(x, u, w, self.inflate) for w in self.model.worst]
        return np.stack(out, axis=1).reshape(Q, P, len(out), self.model.n)

    def _assumption(self):
        return Assumption(
            "monotone",
            f"f is monotone in the orthant order with state signs "
            f"{self.model.state_signs.tolist()} and input signs "
            f"{self.model.input_signs.tolist()}; each disturbance interval's top in that order "
            f"is listed in 'worst'; the state set is the lower closure of the grid box and the "
            f"specification is lower closed ({self.model.origin}); "
            f"[{SOURCE}] Def. 2, Assumption 1, Sec. II-B",
            source=Citation(SOURCE, "Def. 2, Assumption 1, Sec. II-B"),
            parameters={
                "sigma": self.model.state_signs.tolist(),
                "tau": self.model.input_signs.tolist(),
                "worst": self.model.worst.tolist(),
            },
        )

    def _relation(self, kind, partition):
        corner = "upper" if kind == "upper" else "lower"
        left = "abstract" if kind == "upper" else "concrete"
        rel = Relation(
            "upper_alternating_simulation",
            left,
            output_match=OrderedOutputs(
                tuple(partition.signs.tolist()), "concrete" if kind == "upper" else "abstract"
            ),
            witness=CornerOrder(partition, corner, tuple(partition.signs.tolist())),
            interface=OrderedInputPoints(self.inputs, signs=self.model.input_signs),
        )
        note = (
            "U_Sigma <=_u^0 S_Sigma (Thm. 2), relation {(x, q) : x <= x_2^q}; cells on the "
            "lower faces of the grid extended to -inf in the order [elementary]"
            if kind == "upper"
            else "S_Sigma <=_u^0 L_Sigma (Thm. 2), relation {(q, x) : x_1^q <= x}, plus a "
            "winning extra cell for the states below the grid, which only makes L_Sigma more "
            "optimistic (R-0077, under H7)"
        )
        if kind == "upper" and self.faces == "upper":
            note += (
                "; an image on a shared face moves only to the cell owning that face (upper "
                "faces, the cell rule of ddma.methods.lazy_monotone): it still lies below the "
                "successor's upper corner, all the proof of Thm. 2 uses [elementary]"
            )
        if self.inflate is not None:
            note += f"; built for the perturbed system Sigma_eps, eps = {self.inflate.tolist()}"
        g = Guarantee(
            RelationHolds(rel),
            assumptions=(self._assumption(),),
            sources=(Citation(SOURCE, "Def. 3, Sec. IV-A eqs. (6)-(7), Thm. 2"),),
            note=note,
            results=("R-0009",) if kind == "upper" else ("R-0009", "R-0077"),
        )
        return rel, g

    # ------------------------------------------------------------------ builders
    def upper(self) -> SparseAbstraction:
        """The upper-sparse abstraction :math:`U_\\Sigma` (eq. (6)) on :class:`OpenBelowGrid`."""
        if self._upper is not None:
            return self._upper
        part = OpenBelowGrid(self.grid, self.model.state_signs)
        img = self._images(part.grid_corners("upper"))  # (Q, P, M, n)
        Q, P, M, n = img.shape
        flat = img.reshape(-1, n)
        dead = np.any(part.above(flat), axis=1)
        # an undefined image (NaN) has no known successor: the pair is disabled (as
        # lazy_monotone); an image infinite below G is clipped onto it first
        y = part.clip(np.where(np.isnan(flat), 0.0, flat))
        dead |= np.any(np.isnan(flat), axis=1) | ~np.all(np.isfinite(y), axis=1)
        y = np.where(np.isfinite(y), y, 0.0)  # dead rows only; keeps the index search finite
        if self.faces == "upper":  # the one cell owning the image (lazy_monotone's rule)
            from .lazy_monotone import _upper_face_index

            c = _upper_face_index(part.edges, part.signs, part.shape, np.clip(y, part.lo, part.hi))
            first = last = np.array(np.unravel_index(c, part.shape)).T
        else:
            first, last = part.index_boxes(y)
        first = first.reshape(Q, P, M, n)
        last = last.reshape(Q, P, M, n)
        dead = dead.reshape(Q, P, M)
        enabled = ~np.any(dead, axis=2)  # every interval's image must lie in X
        if M == 1:
            T = IndexBoxTransitions(part.shape, enabled, first[:, :, 0], last[:, :, 0])
        else:
            T = IndexBoxTransitions(part.shape, enabled, first[:, :, 0], last[:, :, 0], first, last)
        rel, g = self._relation("upper", part)
        self._upper = SparseAbstraction("upper", T, part, rel, g, self.inputs, self.inflate)
        return self._upper

    def lower(self) -> SparseAbstraction:
        """The lower-sparse abstraction :math:`L_\\Sigma` (eq. (7)) on :class:`GridAndBelow`."""
        if self._lower is not None:
            return self._lower
        part = GridAndBelow(self.grid, self.model.state_signs)
        img = self._images(part.grid_corners("lower"))
        Q, P, M, n = img.shape
        flat = img.reshape(-1, n)
        dead = np.any(part.above(flat), axis=1).reshape(Q, P, M)
        sink = (np.any(part.below(flat), axis=1).reshape(Q, P, M)) & ~dead
        inside = ~dead & ~sink
        enabled_grid = ~np.any(dead, axis=2)
        first, last = part.index_boxes(np.where(part.below(flat), part.bottom, flat))
        first, last = first.reshape(Q, P, M, n), last.reshape(Q, P, M, n)
        # rows: union over the intervals of the cells containing the image (or the sink);
        # an image on shared faces lies in up to 2^n cells: enumerate the corner offsets
        offs = np.array(np.meshgrid(*[[0, 1]] * n, indexing="ij")).reshape(n, -1).T
        cand = first[:, :, :, None, :] + np.minimum(offs, (last - first)[:, :, :, None, :])
        flat_idx = np.ravel_multi_index(tuple(np.moveaxis(cand, -1, 0)), part.shape)
        flat_idx = np.where(sink[..., None], part.sink, flat_idx)
        flat_idx = np.where(inside[..., None] | sink[..., None], flat_idx, -1)
        rows = np.sort(flat_idx.reshape(Q * P, -1), axis=1)
        keep = rows >= 0
        keep[:, 1:] &= rows[:, 1:] != rows[:, :-1]
        keep &= enabled_grid.reshape(-1, 1)
        lens = keep.sum(axis=1)
        idx = np.concatenate([rows[keep], np.full(P, part.sink)])  # the extra cell stays
        lens = np.concatenate([lens, np.ones(P, np.int64)])
        ptr = np.concatenate([[0], np.cumsum(lens)])
        enabled = np.vstack([enabled_grid, np.ones((1, P), bool)])
        T = ExplicitTransitions(enabled, ptr.astype(np.int64), idx.astype(np.int64))
        rel, g = self._relation("lower", part)
        self._lower = SparseAbstraction("lower", T, part, rel, g, self.inputs, self.inflate)
        return self._lower

    def answers(self, safe_lo, safe_hi, backend: str = "auto"):
        """Yes from the upper abstraction, no from the lower one, combined
        (:class:`~ddma.core.Answers`; a state that is both raises
        :class:`~ddma.core.AnswerConflict`). Returns ``(answers, upper_result,
        lower_result)``."""
        a_up, r_up = self.upper().answers(safe_lo, safe_hi, backend=backend)
        a_lo, r_lo = self.lower().answers(safe_lo, safe_hi, backend=backend)
        return a_up | a_lo, r_up, r_lo

    def lazy_answers(self, safe_lo, safe_hi, backend: str = "auto"):
        """Yes from the lazy algorithm of Ivanova et al. 2022, no from the lower abstraction,
        about the same system (f on :math:`\\downarrow G`), combined. Returns ``(answers,
        lazy_result, lower_result)``: :class:`~ddma.core.Answers`, the
        :class:`~ddma.methods.lazy_monotone.MonotoneSafetyResult` and the lower
        abstraction's :class:`~ddma.core.SafetyResult`.

        **Yes.** [ivanova2022lazy] (Algs. 1-2, Thms. 3-4, Sec. 7.3) computes the domain of the
        maximal safety controller of the upper-sparse abstraction without building it: it
        evaluates f only at the upper corners it needs (often a small share of the pairs).
        With ddma's face rule that abstraction is this pair's upper abstraction with
        ``faces="upper"`` (same transitions; checked in the tests), which Thm. 2 relates to
        the system by :math:`\\{(x, q) : x \\preceq x^q_2\\}` on :math:`\\downarrow G`, the
        cells on the lower faces of G extended below it. So, by Thm. 1 with
        :math:`\\varepsilon = 0`, a winning cell is **yes** for f itself, from every state
        below its upper corner, also below the grid: no projection and no lower closure
        (R-0025) is needed, unlike :meth:`MonotoneSafetyResult.answers
        <ddma.methods.lazy_monotone.MonotoneSafetyResult.answers>`, which answers about
        :math:`p \\circ f` on the grid box. The yes piece is on :class:`OpenBelowGrid`: every
        state that :meth:`OpenBelowGrid.index_of` puts in a cell (the grid's own face rule)
        lies below that cell's upper corner, :math:`x \\preceq p(x) \\preceq x^q_2`.

        **No.** The cells the lower abstraction loses (:meth:`SparseAbstraction.answers`, every
        controller, R-0077).

        Needs one disturbance interval and no ``inflate``. The bottom of the interval
        (:attr:`MonotoneMap.best`, set by :meth:`MonotoneMap.from_intervals`) is not used by
        the domain, but the lazy solver's box-abstraction record reads it, so it is required
        to keep that record right. A cell that is both yes and
        no raises :class:`~ddma.core.AnswerConflict`."""
        from ..core.guarantee.guarantees import SpecificationSatisfied
        from .lazy_monotone import LazyMonotoneSafety, MonotoneCornerModel

        if self.inflate is not None:
            raise ValueError("lazy_answers is for the system itself (no inflate)")
        m = self.model
        if m.worst.shape[0] != 1:
            raise ValueError("the lazy algorithm takes one disturbance interval")
        p = m.worst.shape[1]
        if p and m.best is None:
            raise ValueError(
                "the lazy yes side needs the bottom of the disturbance interval "
                "(MonotoneMap.best; MonotoneMap.from_intervals sets it)"
            )
        corner = MonotoneCornerModel(
            m.f, m.n, m.m, state_signs=m.state_signs, input_signs=m.input_signs,
            w_lower=m.best[0] if p else None, w_upper=m.worst[0] if p else None,
            origin=m.origin,
        )  # fmt: skip
        solver = LazyMonotoneSafety(corner, self.grid, self.inputs, safe_lo, safe_hi)
        lazy = solver.solve()
        lp = self if self.faces == "upper" else self._with_upper_faces()
        part = OpenBelowGrid(self.grid, m.state_signs)
        rel, g = lp._relation("upper", part)
        kind = rel.kind_record
        yes_g = Guarantee(
            SpecificationSatisfied("safety"),
            sources=tuple(kind.sources)
            + (
                Citation(
                    "ivanova2022lazy",
                    "Algs. 1-2, Thms. 3-4, Sec. 7.3 (domain of the maximal safety controller "
                    "of the upper-sparse abstraction)",
                ),
            ),
            depends_on=(g,),
            note="cells in the domain the lazy algorithm computes on the upper-sparse "
            "abstraction with upper faces; its controller refines to f on the lower closure "
            "of the grid through the order relation (Thm. 1, eps = 0), from every state below "
            "a winning cell's upper corner",
            results=kind.results,
        )
        yes = AnswerPiece(part, lazy.domain, YES, yes_g, "lazy-monotone", "")
        a_lo, r_lo = self.lower().answers(safe_lo, safe_hi, backend=backend)
        answers = Answers("safety", (yes,) + tuple(a_lo.pieces))
        answers.on(self.lower().partition)  # raises AnswerConflict for a cell yes and no
        return answers, lazy, r_lo

    def _with_upper_faces(self) -> "SparsePair":
        return SparsePair(self.model, self.grid, self.inputs, self.input_box, faces="upper")

    def grid_answers(self, answers) -> np.ndarray:
        """Per bounded cell of the grid (C order): the answer of ``answers`` (from
        :meth:`answers` or :meth:`lazy_answers`) on the closed cell (int8, yes 1, no -1,
        undecided 0; :meth:`ddma.core.Answers.on` on the lower abstraction's cells)."""
        return answers.on(self.lower().partition)[: self.grid.n_cells]

    def family(self) -> AbstractionFamily:
        """Both abstractions as an :class:`~ddma.core.AbstractionFamily` (upper first). Solve
        it with ``family.answers("safety", lambda m: {"safe": masks[m.name]})``, the masks
        from :meth:`SparseAbstraction.safe_mask`."""
        return AbstractionFamily([self.upper().member(), self.lower().member()])

    def cell_answers(self, safe_lo, safe_hi, backend: str = "auto") -> np.ndarray:
        """Per cell of the grid (its C order): :data:`~ddma.core.YES` (1) where the upper
        abstraction wins, :data:`~ddma.core.NO` (-1) where the lower one loses,
        :data:`~ddma.core.UNDECIDED` (0) elsewhere. The same cells as
        :meth:`answers`, read on the bounded grid cells; raises
        :class:`~ddma.core.AnswerConflict` if a cell were both."""
        a, r_up, r_lo = self.answers(safe_lo, safe_hi, backend=backend)
        out = _grid_answers(self, r_up, r_lo)
        both = (
            np.asarray(r_up.winning, bool)[: self.grid.n_cells]
            & ~np.asarray(r_lo.winning, bool)[: self.grid.n_cells]
        )
        if both.any():
            raise AnswerConflict(f"{int(both.sum())} cells are both yes and no")
        return out


def _grid_answers(pair, r_up, r_lo) -> np.ndarray:
    n = pair.grid.n_cells
    out = np.zeros(n, np.int8)
    out[np.asarray(r_up.winning, bool)[:n]] = YES
    out[~np.asarray(r_lo.winning, bool)[:n]] = NO
    return out


def sparse_pair(model, grid, inputs, safe_lo, safe_hi, input_box, backend="auto"):
    """Build both sparse abstractions and return :meth:`SparsePair.answers` together with the
    pair: ``(pair, answers, upper_result, lower_result)``."""
    pair = SparsePair(model, grid, inputs, input_box=input_box)
    a, ru, rl = pair.answers(safe_lo, safe_hi, backend=backend)
    return pair, a, ru, rl
