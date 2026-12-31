"""Lazy safety synthesis for monotone systems and lower-closed safe sets.

Source: Ivanova, Saoud and Girard, "Lazy controller synthesis for monotone transition
systems and directed safety specifications", Automatica 135 (2022) 109993
[ivanova2022lazy] (conference version [saoud2019efficient]).

For a transition system that is lower state monotone (LSM, Def. 4) and a lower-closed safe
set, the predecessor set of a lower-closed set is lower closed (Lemma 2), so it is known
from its maximal elements, its basis (Def. 2). Whether a lower-closed set ``A`` lies in
``Pre(Z1, V, Z2)`` only needs the basis of ``A`` (Thm. 2, condition (2)). Algorithm 1
computes ``Pre`` by exploring the basis of ``Z1`` and moving down only below cells it
rules out; Algorithm 2 iterates it to the domain of the maximal safety controller. When the
system is also monotone in the input (LISM, Def. 5), the domain needs only the minimal
inputs (Thm. 4), and Algorithm 3 builds the maximal controller input by input, testing an
input only where every smaller input was safe (Lemma 3, Thm. 5). The allowed inputs at a
state are then lower closed (Prop. 3 (iii)), so the controller is stored by the maximal
allowed inputs (Sec. 5.2.3).

Transitions come from a box abstraction (Sec. 7.2.2) on a grid of the state box: for a
monotone system the successors of a cell and an input lie between the images of the cell's
two corners, and for a lower-closed safe set only the image of the upper corner matters
(the upper-sparse abstraction, Sec. 7.3, Prop. 8). A uniform or product grid satisfies the
paper's Assumptions 1 and 2. Transitions are computed on demand and cached.

ddma's setting (as :class:`ddma.SymbolicAbstraction` with ``projection``): states that would
leave the grid through a lower side (in the order) are projected onto it, so the
abstraction is one of :math:`p \\circ f` with :math:`p` raising each coordinate to the
grid's lower bound. For a state the dynamics never push below the grid this is f itself;
otherwise the step to f is the lower closure of R-0025 (new, unproven;
:class:`ddma.comparison.LowerClosure`). Leaving through an upper side disables the pair.
The order is an orthant order :math:`x \\preceq y \\iff \\sigma_i x_i \\le \\sigma_i y_i`.
Each cell contains its upper face in the order (the source's cells are closed intervals and its
footnote 3 ignores the shared faces), so the upper corner, whose image gives the
transition, is a point of the cell. With ddma's usual rule (cells closed at the lower face)
a state resting on a grid edge, such as a stopped car at v = 0, sits in a cell whose upper
corner moves, and the paper's cruise-control example certifies nothing (see the method
page).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..core import Citation
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.guarantees import Assumption, Guarantee, ModelContainment

__all__ = [
    "MonotoneCornerModel",
    "LazyMonotoneSafety",
    "MonotoneSafetyResult",
    "UpperFaceCells",
    "lazy_monotone_safety",
    "refine_lazy_monotone",
]

SOURCE = "ivanova2022lazy"


def _signs(s, n, name):
    s = np.ones(n) if s is None else np.asarray(s, float).reshape(-1)
    if s.size != n or not np.all(np.isin(s, (-1.0, 1.0))):
        raise ValueError(f"{name} must hold {n} entries of +1 or -1")
    return s


class MonotoneCornerModel:
    """Box dynamics of a system monotone in an orthant order (the box abstraction of
    [ivanova2022lazy], Sec. 7.2.2, one disturbance interval).

    ``f(x, u, w)``: the successor for rows ``x`` (k, n), ``u`` (k, m), ``w`` (k, n_w).
    ``state_signs`` :math:`\\sigma` and ``input_signs`` :math:`\\tau` (+1/-1): f is
    monotone, :math:`\\sigma \\odot f(x, u, w) \\le \\sigma \\odot f(y, v, w)` whenever
    :math:`\\sigma \\odot x \\le \\sigma \\odot y` and :math:`\\tau \\odot u \\le \\tau \\odot
    v`. ``w_lower``, ``w_upper``: disturbances with :math:`f(x, u, w_{lower}) \\preceq f(x,
    u, w) \\preceq f(x, u, w_{upper})` for every disturbance w (the ends of the interval in
    the order in which f increases; ``None`` when there is no disturbance).
    ``origin``: where the monotonicity comes from (stated in the assumption).

    :meth:`successor_box` returns, per row, the box between the images of the lower and
    upper corners (in the order) of the state and input boxes, which contains every
    successor by monotonicity [elementary]; it is the :class:`ddma.core.BoxDynamics` form,
    so the model works with :class:`ddma.SymbolicAbstraction`.
    """

    def __init__(
        self,
        f: Callable,
        n: int,
        m: int,
        state_signs=None,
        input_signs=None,
        w_lower=None,
        w_upper=None,
        origin: str = "given",
    ):
        self.f = f
        self.n, self.n_u = int(n), int(m)
        self.state_signs = _signs(state_signs, self.n, "state_signs")
        self.input_signs = _signs(input_signs, self.n_u, "input_signs")
        if (w_lower is None) != (w_upper is None):
            raise ValueError("give both w_lower and w_upper, or neither")
        self.w_lower = np.zeros(0) if w_lower is None else np.atleast_1d(np.asarray(w_lower, float))
        self.w_upper = np.zeros(0) if w_upper is None else np.atleast_1d(np.asarray(w_upper, float))
        if self.w_lower.shape != self.w_upper.shape:
            raise ValueError("w_lower and w_upper must have the same shape")
        self.origin = origin
        self.n_evaluations = 0  # rows passed to f

    def _f(self, x, u, w):
        k = x.shape[0]
        self.n_evaluations += k
        y = np.asarray(self.f(x, u, np.broadcast_to(w, (k, w.size))), float)
        return y.reshape(k, self.n)

    def upper_image(self, x_lo, x_hi, u):
        """Image of the upper corners (in the order) of the state boxes under the inputs
        ``u`` (points) and the upper disturbance: the largest successor of each row."""
        x = np.where(self.state_signs > 0, x_hi, x_lo)
        return self._f(np.atleast_2d(x), np.atleast_2d(u), self.w_upper)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """Rows ``(lo, hi)`` containing every successor of the box pairs (BoxDynamics)."""
        x_lo, x_hi, u_lo, u_hi = (
            np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi, u_lo, u_hi)
        )
        s, t = self.state_signs, self.input_signs
        a = self._f(np.where(s > 0, x_lo, x_hi), np.where(t > 0, u_lo, u_hi), self.w_lower)
        b = self._f(np.where(s > 0, x_hi, x_lo), np.where(t > 0, u_hi, u_lo), self.w_upper)
        return np.where(s > 0, a, b), np.where(s > 0, b, a)

    def assumption(self) -> Assumption:
        """The monotonicity the boxes rest on."""
        return Assumption(
            "monotone",
            "sigma * f(x, u, w) <= sigma * f(y, v, w') whenever sigma * x <= sigma * y, "
            "tau * u <= tau * v and w' is at least w in the order of the disturbance "
            "interval [w_lower, w_upper]; " + self.origin,
            parameters={
                "sigma": self.state_signs.tolist(),
                "tau": self.input_signs.tolist(),
                "w_lower": self.w_lower.tolist(),
                "w_upper": self.w_upper.tolist(),
            },
            source=Citation(SOURCE, "Sec. 7.1 (ISM system), Sec. 7.2.2"),
        )

    @property
    def guarantee(self) -> Guarantee:
        """:class:`ddma.core.ModelContainment`: the boxes contain every successor."""
        return Guarantee(
            ModelContainment(),
            assumptions=(self.assumption(),),
            sources=(Citation(SOURCE, "Sec. 7.2.2, Fig. 7"),),
            note="corner images of a monotone map; floating point, not outward-rounded",
        )


@dataclass
class MonotoneSafetyResult:
    """Result of :meth:`LazyMonotoneSafety.solve`: the maximal safety controller.

    ``domain`` (flat mask over the grid cells): the domain of the maximal safety controller
    :math:`C^*`. ``allowed`` ((cells, inputs) mask, or None when only the domain was asked):
    :math:`C^*` itself. ``compact``: per cell, the input indices kept by the compact
    representation (Sec. 5.2.3): the maximal allowed inputs in the input order for an
    input-monotone system (one per cell for a totally ordered input set), all allowed
    inputs otherwise. ``stats``: pairs evaluated, Pre calls, fixed-point rounds, times.

    The controller is static: at a state x it applies an allowed input of the cell of x
    (:meth:`LazyMonotoneSafety.cell_of`). :meth:`contains` and :meth:`safe_input` give the
    certified set and inputs (the capabilities the comparison harness reads).
    """

    solver: "LazyMonotoneSafety"
    domain: np.ndarray
    allowed: Optional[np.ndarray]
    compact: Optional[list]
    stats: dict = field(default_factory=dict)

    def winning_fraction(self) -> float:
        """Fraction of the grid cells in the domain."""
        return float(np.mean(self.domain))

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in a cell of the domain."""
        q = self.solver.cell_of(x)
        out = q >= 0
        out[out] = self.domain[q[out]]
        return out

    def allowed_inputs(self, x) -> np.ndarray:
        """The allowed input points (rows) at one state ``x`` (empty outside the domain)."""
        q = int(self.solver.cell_of(np.reshape(x, (1, -1)))[0])
        if q < 0 or not self.domain[q]:
            return self.solver.inputs[:0]
        if self.allowed is not None:
            return self.solver.inputs[self.allowed[q]]
        dom = self.domain
        P = [p for p in range(len(self.solver.inputs)) if self._safe(q, p, dom)]
        return self.solver.inputs[P]

    def _safe(self, q, p, dom) -> bool:
        c = int(self.solver.successor_cell(np.array([q]), p)[0])
        return c >= 0 and bool(dom[c])

    def safe_input(self, x):
        """A certified input at ``x``: the largest allowed input in the linear extension of
        the input order (for a totally ordered input set, the largest allowed input), or
        None outside the domain."""
        U = self.allowed_inputs(x)
        if len(U) == 0:
            return None
        t = self.solver.model.input_signs
        return U[np.argmax((U * t).sum(axis=1))]

    @property
    def guarantee(self) -> Guarantee:
        """``SpecificationSatisfied("safety")`` from every state of the domain, for the
        system :math:`p \\circ f` (projection across the grid's lower sides; f itself when
        the trajectories never leave the grid through them)."""
        from ..core.guarantee.guarantees import SpecificationSatisfied

        sol = self.solver
        proj = Assumption(
            "projection",
            "the guarantee is for p o f, p raising each coordinate to the grid's lower bound "
            "in the order (p o f = f on states whose successors stay in the grid); for f "
            "itself when the dynamics leave the grid through a lower side, use the lower "
            "closure of the domain (new, unproven, R-0025)",
            parameters={"lo": sol.projection[0].tolist(), "hi": sol.projection[1].tolist()},
        )
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(proj,),
            sources=(
                Citation(SOURCE, "Thm. 2, Algs. 1-3, Thms. 4-5, Props. 6, 8"),
                Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
            ),
            depends_on=(sol.model.guarantee,),
            note="box abstraction of a monotone system (corner images) with cells closed at "
            "their upper face in the order; feedback refinement by cell membership; "
            "maximal safety controller of the upper-sparse abstraction, equal to that of "
            "the box abstraction for a lower-closed safe set (Prop. 8)",
        )

    def answers(self, name: str = "lazy-monotone"):
        """The result as answers (:class:`ddma.core.Answers`, CR-8 families): **yes** on the
        domain's cells (with :attr:`guarantee`), undecided elsewhere. A cell outside the
        domain may still be safe on a finer grid, so this method never answers no
        (Anas's rule 2026-12-15: only lower abstractions do). The answers are about the
        record's concrete system :math:`p \\circ f` (:meth:`LazyMonotoneSafety.concrete_system`;
        :math:`f` itself where no successor leaves the grid through a lower side), so they
        do not combine with answers about :math:`f` on another state set (e.g. the sparse
        pair of :mod:`ddma.methods.sparse_monotone`, on :math:`\\downarrow G`): the pieces
        and the record name that system (:attr:`LazyMonotoneSafety.system_label`), so
        answers about :math:`f` never count them."""
        from ..core.goal.answers import YES, AnswerPiece, Answers

        label = self.solver.system_label
        piece = AnswerPiece(self.solver.cells, self.domain, YES, self.guarantee, name, label)
        return Answers("safety", (piece,), label)

    def as_abstraction(self, system=None):
        """The record: the solver's box abstraction (:meth:`LazyMonotoneSafety.as_abstraction`).
        The controller was synthesised on the upper-sparse abstraction, whose maximal safety
        controller is that of the box abstraction for a lower-closed safe set
        ([ivanova2022lazy], Prop. 8)."""
        return self.solver.as_abstraction(system)


def _upper_face_index(edges, sigma, shape, y) -> np.ndarray:
    """Flat index of the cell of each row of ``y`` (inside the grid box) with the cell rule
    of this method: a cell contains its upper face in the order (cells ``(lo, hi]`` where
    sigma_i = +1, ``[lo, hi)`` where sigma_i = -1); points on the grid's lower face in the
    order go to the first cell."""
    idx = np.empty(y.shape, dtype=np.intp)
    for i, e in enumerate(edges):
        side = "left" if sigma[i] > 0 else "right"
        idx[:, i] = np.clip(np.searchsorted(e, y[:, i], side) - 1, 0, e.size - 2)
    return np.ravel_multi_index(tuple(idx.T), shape)


class UpperFaceCells:
    """The grid cells of :class:`LazyMonotoneSafety` as a partition, with that method's cell
    rule (each cell owns its upper face in the order; :meth:`LazyMonotoneSafety.cell_of`):
    ``lo``, ``hi``, ``shape``, ``n_cells``, ``index_of`` and ``covers``, as
    :class:`ddma.core.CellMembership` reads them.

    Built from a solver (``UpperFaceCells(solver)``) or from a grid and the order's signs
    (``UpperFaceCells(grid=..., signs=...)``). For the refine step
    (:func:`ddma.core.refine_until_decided`) it also has :meth:`split` (a finer product grid,
    :func:`ddma.core.split_grid`), :meth:`same_as` and :meth:`parent_cells` (which cell of a
    coarser grid with the same rule holds each cell), so answers on coarser grids are read
    exactly on finer ones."""

    def __init__(self, solver: "LazyMonotoneSafety" = None, *, grid=None, signs=None):
        if solver is not None:
            grid, signs = solver.X, solver.sigma
        if grid is None or signs is None:
            raise ValueError("give a solver, or a grid and the order's signs")
        self.solver = solver
        self.grid = grid
        self.sigma = np.asarray(signs, dtype=int).reshape(-1)
        self.edges = [np.asarray(e, float) for e in grid.edges]
        self.lo = np.asarray(grid.lo, float)
        self.hi = np.asarray(grid.hi, float)
        self.shape = tuple(int(v) for v in grid.shape)
        self.n_cells = int(grid.n_cells)
        self.ndim = int(grid.ndim)
        if self.sigma.size != self.ndim:
            raise ValueError("one sign per state coordinate")

    def __repr__(self) -> str:
        return f"UpperFaceCells(shape={self.shape})"

    def covers(self, x) -> np.ndarray:
        """Whether each row lies in the grid's closed box."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.all((x >= self.lo) & (x <= self.hi), axis=1)

    def index_of(self, x) -> np.ndarray:
        """Flat cell index of each row (ValueError outside the grid box)."""
        x = np.atleast_2d(np.asarray(x, float))
        if not np.all(self.covers(x)):
            raise ValueError("some points lie outside the grid")
        return _upper_face_index(self.edges, self.sigma, self.shape, x)

    def cell_boxes(self, q):
        """Lower and upper bounds of cells ``q`` (closures of the cells)."""
        return self.grid.cell_boxes(q)

    def same_as(self, other) -> bool:
        """The same grid with the same cell rule."""
        return (
            isinstance(other, UpperFaceCells)
            and np.array_equal(self.sigma, other.sigma)
            and self.grid.same_as(other.grid)
        )

    def parent_cells(self, other):
        """For a coarser :class:`UpperFaceCells` of the same box and order whose grid lines
        are all grid lines of this one: the index of its cell holding each cell of this
        grid; None for any other partition. Each cell of this grid then lies in one cell of
        ``other`` (with its upper face, by the shared rule) [elementary]."""
        if not isinstance(other, UpperFaceCells) or not np.array_equal(self.sigma, other.sigma):
            return None
        if self.ndim != other.ndim or not (
            np.array_equal(self.lo, other.lo) and np.array_equal(self.hi, other.hi)
        ):
            return None
        if not all(np.isin(eo, es).all() for eo, es in zip(other.edges, self.edges)):
            return None
        lo, hi = self.cell_boxes(np.arange(self.n_cells))
        return other.index_of((lo + hi) / 2)

    def split(self, cells=None, axes=None) -> "UpperFaceCells":
        """A finer grid with the same rule: the intervals under ``cells`` halved along
        ``axes`` (:func:`ddma.core.split_grid`)."""
        from ..core.finite_model.families import split_grid

        return UpperFaceCells(grid=split_grid(self.grid, cells, axes), signs=self.sigma)


class LazyMonotoneSafety:
    """Lazy maximal safety controller for a monotone system and a lower-closed safe set
    ([ivanova2022lazy], Algs. 1-3).

    Parameters
    ----------
    model : :class:`MonotoneCornerModel` (its signs give the orders).
    partition : :class:`ddma.RectangularPartition` of the grid box G (any product grid:
        Assumptions 1 and 2 hold for the index order).
    inputs : (p, m) input points (the finite input set :math:`U_d`).
    safe_lo, safe_hi : the safe box; it must be lower closed in the order (infinite on the
        lower side of every coordinate: ``safe_lo[i] = -inf`` where sigma_i = +1,
        ``safe_hi[i] = +inf`` where sigma_i = -1). The safe cells are the cells inside it.
    input_monotone : use the input order (LISM, Thm. 4 and Alg. 3); False: state monotone
        only (LSM, Alg. 2 with all inputs and Thm. 3).
    """

    def __init__(self, model: MonotoneCornerModel, partition: RectangularPartition, inputs, safe_lo,
                 safe_hi, input_monotone: bool = True):  # fmt: skip
        self.model = model
        self.X = partition
        self.n = partition.ndim
        if model.n != self.n:
            raise ValueError("model and partition have different state dimensions")
        self.inputs = np.atleast_2d(np.asarray(inputs, float))
        if self.inputs.shape[1] != model.n_u:
            raise ValueError(f"inputs must have {model.n_u} columns")
        self.sigma = model.state_signs
        s_lo = np.broadcast_to(np.asarray(safe_lo, float), (self.n,))
        s_hi = np.broadcast_to(np.asarray(safe_hi, float), (self.n,))
        if not np.all(np.where(self.sigma > 0, np.isneginf(s_lo), np.isposinf(s_hi))):
            raise ValueError("the safe box must be lower closed in the order (unbounded on "
                             "the lower side of every coordinate)")  # fmt: skip
        self.safe_lo, self.safe_hi = s_lo, s_hi
        self.input_monotone = bool(input_monotone)
        # projection onto the grid across its lower sides (in the order)
        G_lo, G_hi = self.X.lo, self.X.hi
        self.projection = (
            np.where(self.sigma > 0, G_lo, -np.inf),
            np.where(self.sigma < 0, G_hi, np.inf),
        )
        self.shape = self.X.shape
        self._lo, self._hi = self.X.cell_bounds(self.X.all_indices())
        self._cache: dict[int, np.ndarray] = {}  # input -> successor cell per state (-2: unknown)
        self.n_evaluated = 0
        self.n_pre = 0
        # input order: leq[i, j] iff tau * u_i <= tau * u_j componentwise
        tu = self.inputs * model.input_signs
        self._leq = np.all(tu[:, None, :] <= tu[None, :, :], axis=2)
        strictly_below = self._leq & ~self._leq.T  # equal points are not strictly below
        self.u_min = np.flatnonzero(~strictly_below.any(axis=0))  # minimal inputs
        self.order = np.argsort(tu.sum(axis=1), kind="stable")  # a linear extension

    @property
    def cells(self) -> "UpperFaceCells":
        """The grid cells with this method's cell rule, as a partition (one object per
        solver)."""
        c = self.__dict__.get("_cells")
        if c is None:
            c = self.__dict__["_cells"] = UpperFaceCells(self)
        return c

    @property
    def system_label(self) -> str:
        """The label of the concrete system the answers are about
        (:attr:`ddma.core.AnswerPiece.system`): :math:`p \\circ f` on the grid box."""
        return f"p o f on the grid box [{self.X.lo.tolist()}, {self.X.hi.tolist()}]"

    def member(self, name: str = "lazy-monotone", system=None):
        """The box abstraction as a :class:`ddma.core.FamilyMember` (record
        :meth:`as_abstraction`; answers yes, as a feedback refinement). Solving it with the
        shared fixed point (``member.answers("safety", safe=solver.safe_cells())``) gives the
        domain of :meth:`solve` ([ivanova2022lazy], Prop. 8 and Cor. 4; tested). Its answers
        are always labelled :math:`p \\circ f` (:attr:`system_label`), also with ``system``
        given (the record's concrete system, see :meth:`as_abstraction`): the box
        abstraction is a feedback refinement of :math:`p \\circ f`, and nothing checks that a
        given system is that one."""
        from ..core.finite_model.families import FamilyMember

        rec = self.as_abstraction(system)
        return FamilyMember(
            name,
            rec.relation.witness.partition,
            finite=rec.abstract.finite_transitions(),
            abstraction=rec,
            system=self.system_label,
            parameters={"cells": [int(v) for v in self.shape], "n_inputs": len(self.inputs)},
        )

    # ------------------------------------------------------------------ transitions
    def safe_cells(self) -> np.ndarray:
        """Flat mask of the cells inside the safe box (lower closed in the order)."""
        return np.all((self._lo >= self.safe_lo) & (self._hi <= self.safe_hi), axis=1)

    def successor_cell(self, Q, p: int) -> np.ndarray:
        """Largest successor cell (in the order) of the cells ``Q`` under input ``p``: the
        cell of the upper-corner image, after projection (the transition of the upper-sparse
        abstraction, Sec. 7.3, Remark 2); -1 where the pair is disabled (the image leaves the
        grid through an upper side or is not finite). Evaluated on demand and cached."""
        Q = np.asarray(Q, dtype=np.intp)
        col = self._cache.get(p)
        if col is None:
            col = self._cache[p] = np.full(self.X.n_cells, -2, dtype=np.int64)
        new = Q[col[Q] == -2]
        if new.size:
            y = self.model.upper_image(
                self._lo[new],
                self._hi[new],
                np.broadcast_to(self.inputs[p], (new.size, self.model.n_u)),
            )
            p_lo, p_hi = self.projection
            y = np.clip(y, p_lo, p_hi)
            ok = np.all(np.isfinite(y), axis=1) & np.all(
                (y >= self.X.lo) & (y <= self.X.hi), axis=1
            )
            cell = np.full(new.size, -1, dtype=np.int64)
            if ok.any():
                cell[ok] = self._flat_cells(y[ok])
            col[new] = cell
            self.n_evaluated += new.size
        return col[Q]

    def _flat_cells(self, y) -> np.ndarray:
        """Flat index of the cell of each row of ``y`` (inside the grid box), with ddma's
        rule for this method: a cell contains its upper face in the order (cells
        ``(lo, hi]`` where sigma_i = +1, ``[lo, hi)`` where sigma_i = -1), so the upper
        corner of a cell lies in it; points on the grid's lower face in the order go to the
        first cell."""
        return _upper_face_index(self.X.edges, self.sigma, self.shape, y)

    def cell_of(self, x) -> np.ndarray:
        """Flat cell index of each row of ``x``, -1 outside the grid box (the cell rule of
        :meth:`_flat_cells`)."""
        x = np.atleast_2d(np.asarray(x, float))
        inside = np.all((x >= self.X.lo) & (x <= self.X.hi), axis=1)
        out = np.full(len(x), -1, dtype=np.intp)
        if inside.any():
            out[inside] = self._flat_cells(x[inside])
        return out

    def pair_boxes(self, Q, P):
        """Transitions of the box abstraction ([ivanova2022lazy], Sec. 7.2.2) for the pairs
        ``(Q[k], P[k])``: ``(enabled, first, last)``, the index box of the cells (with this
        method's cell rule) met by the box between the projected images of the cell's lower
        and upper corners (in the order) under the input point and the two disturbance ends
        (:meth:`MonotoneCornerModel.successor_box`, then :math:`p`). A pair is enabled iff
        its upper-sparse transition (:meth:`successor_cell`) is: the upper image is finite
        and in the grid box after projection (the projected lower image then lies below it
        and in the box). Evaluated on demand; not cached and not counted in
        :attr:`n_evaluated` (the record reads it after the run)."""
        Q = np.asarray(Q, dtype=np.intp).ravel()
        P = np.asarray(P, dtype=np.intp).ravel()
        m = self.model
        s = m.state_signs
        x_lo, x_hi = self._lo[Q], self._hi[Q]
        u = self.inputs[P]
        k = Q.size

        def f(x, w):
            return np.asarray(m.f(x, u, np.broadcast_to(w, (k, w.size))), float).reshape(k, self.n)

        a = f(np.where(s > 0, x_lo, x_hi), m.w_lower)  # lowest successor in the order
        b = f(np.where(s > 0, x_hi, x_lo), m.w_upper)  # largest successor in the order
        p_lo, p_hi = self.projection
        a, b = np.clip(a, p_lo, p_hi), np.clip(b, p_lo, p_hi)
        # as successor_cell: only the largest successor must be finite; an undefined lowest
        # successor leaves the box open downward in the order (more successors, still sound)
        a = np.where(np.isfinite(a), a, np.where(self.sigma > 0, -np.inf, np.inf))
        ok = np.all(np.isfinite(b), axis=1)
        ok &= np.all((b >= self.X.lo) & (b <= self.X.hi), axis=1)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        first = np.zeros((k, self.n), np.intp)
        last = np.zeros((k, self.n), np.intp)
        if ok.any():
            for i, e in enumerate(self.X.edges):
                side = "left" if self.sigma[i] > 0 else "right"
                first[ok, i] = np.clip(np.searchsorted(e, lo[ok, i], side) - 1, 0, e.size - 2)
                last[ok, i] = np.clip(np.searchsorted(e, hi[ok, i], side) - 1, 0, e.size - 2)
        return ok, first, last

    def concrete_system(self, U=None, time=None):
        """The system the box abstraction is related to: :math:`p \\circ f`, a
        :class:`ddma.core.DiscreteTimeSystem` on the grid box with
        :math:`x^+ = p(f(x, u, w))` (``model.f``), the disturbance box between the two
        ends ``w_lower``, ``w_upper`` (none when the model has none) and the input set
        ``U`` (default: the box hull of the input points) and the time axis ``time``
        (default: discrete time without a period)."""
        from ..core import Box, DiscreteTime, DiscreteTimeSystem, Uncertainty

        m = self.model
        p_lo, p_hi = self.projection
        n_w = m.w_lower.size

        def step(x, u, w):
            y = np.asarray(m.f(x, u, w if n_w else np.zeros((x.shape[0], 0))), float)
            return np.clip(y.reshape(x.shape[0], self.n), p_lo, p_hi)

        W = None
        if n_w:
            W = Uncertainty(Box(np.minimum(m.w_lower, m.w_upper), np.maximum(m.w_lower, m.w_upper)))
        if U is None:
            U = Box(self.inputs.min(axis=0), self.inputs.max(axis=0))
        return DiscreteTimeSystem(
            step,
            Box(self.X.lo, self.X.hi),
            U,
            disturbance=W,
            n_w=n_w,
            time=DiscreteTime() if time is None else time,
            name="p o f",
        )

    def as_abstraction(self, system=None):
        """The record: a :class:`ddma.core.Abstraction` from :math:`p \\circ f`
        (:meth:`concrete_system`, or ``system``, which must have the grid box as state
        space) to the box abstraction (:meth:`pair_boxes`, as a lazily evaluated
        :class:`ddma.core.FiniteTransitionSystem`), with the feedback refinement relation
        "x in the cell" (this method's cell rule, :class:`UpperFaceCells`) and the input
        points ([ivanova2022lazy], Sec. 7.2.2; [reissig2017feedback], Def. V.2). The
        upper-sparse abstraction the algorithms use has the same maximal safety controller
        for a lower-closed safe set (Prop. 8). With :math:`p` monotone, :math:`p \\circ f` is
        monotone and the projected corner images bound its successors [elementary]."""
        from ..core import Abstraction, Method
        from ..core.finite_model.finite import LazyIndexBoxTransitions
        from ..core.guarantee.guarantees import RelationHolds
        from ..core.relation.relations import CellMembership, InputPoints, Relation
        from ..core.system.systems import FiniteTransitionSystem

        concrete = self.concrete_system() if system is None else system
        X1 = concrete.state_space
        if not (np.array_equal(getattr(X1, "lo", None), self.X.lo)
                and np.array_equal(getattr(X1, "hi", None), self.X.hi)):  # fmt: skip
            raise ValueError("the concrete state space must be the grid box")
        abstract = FiniteTransitionSystem(
            LazyIndexBoxTransitions(self, self.shape, len(self.inputs)),
            time=concrete.time,
            name="T_box",
        )
        rel = Relation(
            "feedback_refinement",
            "concrete",
            None,
            witness=CellMembership(self.cells),
            interface=InputPoints(self.inputs),
        )
        sol = MonotoneSafetyResult(self, np.zeros(self.X.n_cells, bool), None, None)
        proj = sol.guarantee.assumptions
        g = Guarantee(
            RelationHolds(rel),
            assumptions=(self.model.assumption(),) + tuple(proj),
            sources=(
                Citation(SOURCE, "Sec. 7.2.2, Prop. 6"),
                Citation("reissig2017feedback", "Def. V.2"),
            ),
            note="box abstraction of a monotone system (corner images), cells closed at "
            "their upper face in the order; projection p across the grid's lower sides "
            "(p o f monotone) [elementary]; the upper-sparse abstraction used for synthesis "
            "has the same maximal safety controller for lower-closed safe sets (Prop. 8); "
            "floating point, not outward-rounded",
        )
        method = Method(
            "ddma.lazy_monotone",
            (Citation(SOURCE, "Sec. 7.2.2, Props. 6, 8"),),
            {"cells": [int(v) for v in self.shape], "n_inputs": int(len(self.inputs))},
        )
        return Abstraction(concrete, abstract, rel, (g,), method)

    # ------------------------------------------------------------------ order helpers
    def maximal(self, mask: np.ndarray) -> np.ndarray:
        """Maximal cells (in the order) of a flat mask: the basis of a lower-closed set
        (Def. 2); for a product grid, a cell is maximal when its next cell along every axis
        (in the order) is outside the set."""
        A = mask.reshape(self.shape)
        has_above = np.zeros_like(A)
        for i in range(self.n):
            sl_to = [slice(None)] * self.n
            sl_from = [slice(None)] * self.n
            if self.sigma[i] > 0:
                sl_to[i], sl_from[i] = slice(0, -1), slice(1, None)
            else:
                sl_to[i], sl_from[i] = slice(1, None), slice(0, -1)
            has_above[tuple(sl_to)] |= A[tuple(sl_from)]
        return (A & ~has_above).ravel()

    def is_lower_closed(self, mask: np.ndarray) -> bool:
        """Whether a flat mask is lower closed in the order (on a product grid: every cell
        of the set has its previous cell along every axis in the set, where that exists)."""
        A = np.asarray(mask, bool).reshape(self.shape)
        for i in range(self.n):
            a, b = [slice(None)] * self.n, [slice(None)] * self.n
            if self.sigma[i] > 0:
                a[i], b[i] = slice(1, None), slice(0, -1)
            else:
                a[i], b[i] = slice(0, -1), slice(1, None)
            if np.any(A[tuple(a)] & ~A[tuple(b)]):
                return False
        return True

    def _check_lower_closed(self, mask, name):
        if not self.is_lower_closed(mask):
            raise ValueError(f"{name} must be lower closed in the order (Thm. 2 needs it)")

    # ------------------------------------------------------------------ algorithms
    def _controllable(self, cells, V, Z2):
        """Per cell: some input of V (tried in turn, stopping at the first) keeps every
        successor in Z2 (condition (2) of Thm. 2)."""
        good = np.zeros(cells.size, bool)
        todo = np.arange(cells.size)
        for p in V:
            if todo.size == 0:
                break
            succ = self.successor_cell(cells[todo], int(p))
            ok = succ >= 0
            ok[ok] = Z2[succ[ok]]
            good[todo[ok]] = True
            todo = todo[~ok]
        return good

    def pre(self, Z1: np.ndarray, V, Z2: np.ndarray) -> np.ndarray:
        """``Pre(Z1, V, Z2)`` of eq. (1) for lower-closed Z1, Z2 (flat masks), by
        Algorithm 1: explore the basis of Z1, keep the controllable basis cells (B^c),
        remove the others (S^unc) and explore the new basis, until every basis cell is
        controllable. Z1 minus the removed cells stays lower closed (only maximal cells
        are removed), so at the end it equals the lower closure of B^c."""
        self.n_pre += 1
        cur = np.array(Z1, dtype=bool, copy=True)
        Bc = np.zeros_like(cur)
        V = np.atleast_1d(np.asarray(V, dtype=np.intp))
        while True:
            cand = np.flatnonzero(self.maximal(cur) & ~Bc)
            if cand.size == 0:
                return cur
            ok = self._controllable(cand, V, Z2)
            Bc[cand[ok]] = True
            cur[cand[~ok]] = False

    def domain(self, safe: Optional[np.ndarray] = None, max_iter: int = 100_000):
        """Domain of the maximal safety controller (Algorithm 2 with Algorithm 1 as Pre;
        with the inputs U_min only for an input-monotone system, Thm. 4). Returns
        ``(domain, rounds)``."""
        Z = self.safe_cells() if safe is None else np.asarray(safe, bool).ravel()
        self._check_lower_closed(Z, "safe")
        V = self.u_min if self.input_monotone else np.arange(len(self.inputs))
        for k in range(1, max_iter + 1):
            Zn = self.pre(Z, V, Z)
            if np.array_equal(Zn, Z):
                return Z, k
            Z = Zn
        raise RuntimeError("safety fixed point did not converge")

    def maximal_controller(self, dom: np.ndarray) -> np.ndarray:
        """The maximal safety controller on the domain ``dom``, as an (inputs, cells) mask
        K with ``K[i, q]`` iff input i is allowed at cell q. Input-monotone: Algorithm 3
        (an input is tested only on the cells where every smaller input is allowed, Lemma
        3); otherwise one Pre per input (Thm. 3)."""
        self._check_lower_closed(dom, "dom")
        P = len(self.inputs)
        K = np.zeros((P, dom.size), dtype=bool)
        if not self.input_monotone:
            for i in range(P):
                K[i] = self.pre(dom, [i], dom)
            return K
        below = self._leq & ~self._leq.T
        for i in self.order:
            S = dom.copy()
            for j in np.flatnonzero(below[:, i]):
                S &= K[j]
            K[i] = self.pre(S, [i], dom) if S.any() else S
        return K

    def compact(self, K: np.ndarray) -> list:
        """Per cell, the input indices of the compact controller (Sec. 5.2.3): the maximal
        allowed inputs in the input order (input-monotone), else all allowed inputs."""
        out = []
        below = self._leq & ~self._leq.T
        for q in range(K.shape[1]):
            a = np.flatnonzero(K[:, q])
            if self.input_monotone and a.size > 1:
                dominated = below[np.ix_(a, a)].any(axis=1)  # a_i below some other a_j
                a = a[~dominated]
            out.append(a)
        return out

    def classical(self):
        """The classical computation on the same abstraction, for comparison: every
        transition of the grid evaluated first (eager), then the textbook fixed point
        (Algorithm 2 with Pre of eq. (1): every cell of the current set, every input),
        then the maximal controller of eq. (3). Returns ``(domain, allowed, stats)``; the
        result equals :meth:`solve` (completeness of the lazy algorithms, Thms. 2-5)."""
        t0 = time.perf_counter()
        nq, P = self.X.n_cells, len(self.inputs)
        succ = np.empty((nq, P), dtype=np.int64)
        allq = np.arange(nq)
        for p in range(P):
            succ[:, p] = self.successor_cell(allq, p)
        t1 = time.perf_counter()
        Z = self.safe_cells()
        rounds = 0
        while True:
            rounds += 1
            ok = (succ >= 0) & Z[np.maximum(succ, 0)]
            Zn = Z & ok.any(axis=1)
            if np.array_equal(Zn, Z):
                break
            Z = Zn
        allowed = ((succ >= 0) & Z[np.maximum(succ, 0)]) & Z[:, None]
        t2 = time.perf_counter()
        stats = {"pairs_evaluated": nq * P, "rounds": rounds, "time_abstraction_s": t1 - t0,
                 "time_fixed_point_s": t2 - t1, "lookup_entries": int(allowed.sum())}  # fmt: skip
        return Z, allowed, stats

    def solve(self, controller: str = "maximal") -> MonotoneSafetyResult:
        """Domain (Alg. 2) and, with ``controller="maximal"``, the maximal safety
        controller (Alg. 3 / Thm. 3); ``controller="domain"`` stops after the domain."""
        if controller not in ("maximal", "domain"):
            raise ValueError("controller must be 'maximal' or 'domain'")
        t0 = time.perf_counter()
        dom, rounds = self.domain()
        t1 = time.perf_counter()
        ev_dom = self.n_evaluated
        K = compact = None
        if controller == "maximal":
            K = self.maximal_controller(dom)
            compact = self.compact(K)
        t2 = time.perf_counter()
        allowed = None if K is None else K.T.copy()
        stats = {
            "pairs_evaluated": int(self.n_evaluated),
            "pairs_evaluated_domain": int(ev_dom),
            "pairs_total": int(self.X.n_cells * len(self.inputs)),
            "pre_calls": int(self.n_pre),
            "rounds": int(rounds),
            "time_domain_s": t1 - t0,
            "time_controller_s": t2 - t1,
        }
        if compact is not None:
            stats["compact_entries"] = int(sum(len(a) for a in compact))
            stats["lookup_entries"] = int(K.sum())
        return MonotoneSafetyResult(self, dom, allowed, compact, stats)


def lazy_monotone_safety(model, partition, inputs, safe_lo, safe_hi, input_monotone: bool = True,
                         controller: str = "maximal") -> MonotoneSafetyResult:  # fmt: skip
    """Maximal safety controller by the lazy algorithms of [ivanova2022lazy]: see
    :class:`LazyMonotoneSafety` for the parameters and :class:`MonotoneSafetyResult` for the
    result."""
    solver = LazyMonotoneSafety(model, partition, inputs, safe_lo, safe_hi, input_monotone)
    return solver.solve(controller)


def refine_lazy_monotone(model, partition, inputs, safe_lo, safe_hi, input_monotone: bool = True,
                         *, axes=None, max_rounds: int = 5, max_cells: int | None = None,
                         max_seconds: float | None = None):  # fmt: skip
    """The refine step of the CR-8 families (:func:`ddma.core.refine_until_decided`) with
    this method: solve on ``partition`` (a :class:`ddma.RectangularPartition`), halve the
    grid intervals under the undecided cells (along ``axes``, default all; the grid stays a
    product grid, which this method needs, so neighbours of undecided cells are cut too,
    :func:`ddma.core.split_grid`), solve again, keeping every round's yes answers. The
    method answers only yes, so the loop ends on a budget (``max_rounds``, ``max_cells``,
    ``max_seconds``), never with every cell decided, unless every cell is won.

    Returns the :class:`ddma.core.RefinementRun`; its ``results`` hold each round's
    :class:`MonotoneSafetyResult`. Every round answers about :math:`p \\circ f` for the
    same grid box, so the rounds' answers are about one system and combine [elementary]."""
    from ..core.finite_model.families import refine_until_decided

    def solve(P):
        res = lazy_monotone_safety(model, P.grid, inputs, safe_lo, safe_hi, input_monotone)
        return res.answers(f"lazy-monotone {'x'.join(map(str, P.shape))}"), res

    sigma = np.asarray(model.state_signs, int)
    start = UpperFaceCells(grid=partition, signs=sigma)

    def split(P, undecided):
        return P.split(undecided, axes=axes)

    return refine_until_decided(start, solve, split=split, max_rounds=max_rounds,
                                max_cells=max_cells, max_seconds=max_seconds)  # fmt: skip
