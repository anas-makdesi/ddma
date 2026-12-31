"""Makdesi's data-driven monotone abstraction in a linear frame (a simplicial order cone).

The system is :math:`x^+ \\in f(x, u) + W` with :math:`f` unknown, :math:`W` a box, and
:math:`f` monotone for the order of the simplicial cone
:math:`\\mathcal K_x = \\{x : Mx \\ge 0\\}` on the states (and the componentwise order on the
inputs). In the new coordinates :math:`\\xi = Mx` the system reads
:math:`\\xi^+ \\in f'(\\xi, u) + MW` with :math:`f'(\\xi, u) = M f(M^{-1}\\xi, u)` monotone in
the componentwise order (R-0051 Prop. 3(b)), so the data-driven abstraction of thesis Ch. 4 /
TAC 2024 Sec. III runs there unchanged:

- the cells are the frame boxes :math:`B_q` of a uniform grid on the frame hull of
  :math:`MX + b`, cut to the state set: :math:`X_q = M^{-1}(B_q - b) \\cap X`
  (parallelograms cut by :math:`X`); cells not shown to meet :math:`X` get no enabled input,
  are never successors of an enabled pair and lie outside every safe set;
- :math:`\\sigma(q, p)` is the partitioned simulating map of the transformed data
  :math:`(Mx_k, u_k, Mx_k^+)` (TAC 2024 Thm. 2), with the disturbance box replaced by the
  interval hull of :math:`MW` (sound, not minimal: R-0056 Sec. 3.1, verdict (H)); its corners
  may lie outside :math:`MX` (R-0056 Lemma B);
- a pair is enabled when :math:`M^{-1}\\sigma(q, p) \\subseteq X` (enabling condition (22) of
  TAC 2024, read in the original coordinates), and its successors are the cells meeting
  :math:`\\sigma(q, p)`.

Thesis Thm. 3 needs only a partition into non-empty cells (R-0056 Lemma A), so the chain
:math:`T_{symb} \\preceq_{AS} T_{data} \\preceq_{AS} T_{sys}` holds with these cut cells, for
the abstraction restricted to the cells with a point of :math:`X`. The record's finite system
keeps all grid cells; the cells kept but with no point of :math:`X` (outside :math:`X`, or
meeting it only on their excluded boundary) have no related state, no enabled input and are
never reached from an enabled pair, so they change no controller [elementary]. The offset
:math:`b` of an affine frame only moves the grid: the order and the monotonicity are those of
:math:`M` [elementary; R-0051 and R-0056 state linear frames]. These
steps are new (R-0056, new, reviewed by an independent check, not yet read by a person), so
every guarantee here is ``new_unproven``. The tightness statement of TAC 2024 Thm. 2 part 2
does not carry over to cut cells (R-0056 Sec. 2.2), and minimality of the pointwise map of
TAC 2024 Thm. 1 holds only for disturbances given as order intervals of the cone.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..core.bound.data import as_transition_arrays
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.cones import OrderCone
from ..core.geometry.frames import Frame, FramePartition, cell_set_tests
from ..core.geometry.sets import Box, FiniteSet
from .data_abstraction import SymbolicAbstraction
from .partitioned import PartitionedSimulatingMap
from .symbolic import GridAbstraction

__all__ = ["FrameSymbolicAbstraction"]

TAC = "makdesi2024datadriven"
THESIS = "makdesi2023thesis"


def _as_set(X):
    """The state set: a :class:`Box` or a bounded :class:`Polytope` (a pair is a box)."""
    from ..core.geometry.polytope import Polytope

    if isinstance(X, (Box, Polytope)):
        return X
    lo, hi = X
    return Box(np.asarray(lo, float), np.asarray(hi, float))


def _as_polytope(S):
    from ..core.geometry.polytope import Polytope

    return S if isinstance(S, Polytope) else Polytope.from_box(S)


class FrameSymbolicAbstraction(GridAbstraction):
    """Data-driven monotone abstraction on a grid of a linear frame (see the module text).

    Build it with :meth:`from_data`. It is a form of the shared grid abstraction
    (:class:`ddma.methods.symbolic.GridAbstraction`), so :func:`ddma.safety`,
    :func:`ddma.reach_avoid` and :class:`ddma.Controller` work on it; the controller finds
    the cell of a concrete state through :meth:`cell_of` (the frame map, then the grid).

    Attributes
    ----------
    frame : the linear frame :math:`\\xi = Mx` (an invertible :class:`ddma.core.Frame`).
    order : the state order cone :math:`\\{x : Mx \\ge 0\\}` (an :class:`ddma.core.OrderCone`).
    domain : the state set :math:`X` (a :class:`ddma.core.Box` or bounded
        :class:`ddma.core.Polytope` of the original coordinates).
    X : the grid of the frame coordinates (a :class:`ddma.RectangularPartition` of the
        frame hull of :math:`MX`); cell :math:`q` stands for :math:`M^{-1}(B_q) \\cap X`.
    cells : the same grid read in the original coordinates (a
        :class:`ddma.core.FramePartition`).
    in_domain : per cell, whether it meets :math:`X` (cells that do not are no state:
        never enabled, never a successor of an enabled pair, outside every safe set).
    U : the input partition (a :class:`ddma.RectangularPartition` of the original input
        coordinates, componentwise order), or one point for a system without input.
    inner : the abstraction of the transformed system on the frame grid
        (:class:`ddma.SymbolicAbstraction`), before the cut to :math:`X` (on the flipped
        input grid when an input is non-increasing, see ``input_signs``).
    input_signs : per input +1 or -1 (the input order, R-0019), None without input.
    w_lo, w_hi : the disturbance box :math:`W` in the original coordinates.
    """

    method_name = "ddma.FrameSymbolicAbstraction"

    def __init__(
        self, frame, domain, inner, in_domain, enabled, w_lo, w_hi, autonomous, input_signs=None
    ):
        self.frame = frame
        self.order = OrderCone.simplicial(frame.matrix)
        self.domain = domain
        self.inner = inner
        self.X = inner.X
        self.U = inner.U
        self.cells = FramePartition(frame, inner.X)
        self.in_domain = in_domain
        self.enabled = enabled
        self.first, self.last = inner.first, inner.last
        self.w_lo, self.w_hi = w_lo, w_hi
        self.autonomous = autonomous
        self.input_signs = None if input_signs is None else np.asarray(input_signs, float)
        self.how = "data-driven monotone abstraction in a linear frame"

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_data(
        cls,
        frame: Frame,
        X,
        cells,
        data,
        w_lo,
        w_hi,
        inputs: Optional[RectangularPartition] = None,
        backend: str = "auto",
        input_signs=None,
    ) -> FrameSymbolicAbstraction:
        """Build the abstraction from transitions.

        ``frame``: an invertible linear frame (:meth:`ddma.core.Frame.linear`; an offset is
        allowed). Its rows define the cone: :math:`f` must be monotone for
        :math:`\\{x : Mx \\ge 0\\}` (equivalently, :math:`M f(M^{-1}\\cdot)` monotone), which
        data alone cannot confirm. ``X``: the state set, a box ``(lo, hi)``, a
        :class:`ddma.core.Box` or a bounded :class:`ddma.core.Polytope` of the original
        coordinates (for example a parallelogram given in the frame). ``cells``: number of
        grid cells per frame coordinate on the frame hull of :math:`MX`. ``data``: a
        :class:`ddma.core.TransitionData` or a tuple ``(X, U, Xnext)`` of arrays (``U`` may
        be None for a system without input). ``w_lo``, ``w_hi``: the disturbance box in the
        original coordinates. ``inputs``: the input partition (original coordinates,
        componentwise order); None for a system without input. ``input_signs``: per input
        coordinate +1 (f non-decreasing in it, the default) or -1 (non-increasing): the
        change of variables :math:`u_j \\to -u_j` of R-0019 (published, thesis Sec. 2.4)
        makes f monotone in the flipped input; the abstraction is built on the flipped
        input grid and its input cells are numbered back to ``inputs``.
        """
        if not (frame.is_affine and frame.bijective and frame.matrix.shape[0] == frame.n_in):
            raise ValueError("the frame must be an invertible linear (affine) map")
        box = _as_set(X)
        n = box.dim
        if frame.n_in != n:
            raise ValueError(f"the frame acts on {frame.n_in} coordinates, the state set has {n}")
        if isinstance(data, tuple):
            xs, us, xn = data
        else:
            xs, us, xn = as_transition_arrays(data)
        xs = np.asarray(xs, float).reshape(len(xs), -1)
        xn = np.asarray(xn, float).reshape(len(xn), -1)
        M, b = frame.matrix, frame.offset
        w_lo = np.broadcast_to(np.asarray(w_lo, float), (n,)).copy()
        w_hi = np.broadcast_to(np.asarray(w_hi, float), (n,)).copy()
        # hull of M W (R-0056 Sec. 3.1, verdict (H)): centre M c, radius |M| r
        c, r = 0.5 * (w_lo + w_hi), 0.5 * (w_hi - w_lo)
        mw_lo, mw_hi = M @ c - np.abs(M) @ r, M @ c + np.abs(M) @ r
        # frame hull of M X + b (exact: support function of X in the rows of M)
        hi = box.support(M) + b
        lo = -box.support(-M) + b
        # a relative margin, so that rounding cannot put M x + b of a point of X off the grid
        pad = 1e-9 * (1.0 + np.abs(lo) + np.abs(hi))
        lo, hi = lo - pad, hi + pad
        grid = RectangularPartition.uniform(lo, hi, np.broadcast_to(cells, (n,)))
        xi = xs @ M.T + b
        # data are the successors in frame coordinates without the offset of the frame
        # applied twice: xi+ = M x+ + b (the offset only moves the grid)
        yi = xn @ M.T + b
        autonomous = inputs is None
        if autonomous:
            U = FinitePointPartition(np.zeros((1, 1)))  # one input, the point 0
            sm = PartitionedSimulatingMap.from_data(
                xi, yi, grid, w_lo=mw_lo, w_hi=mw_hi, backend=backend
            )
            inner = SymbolicAbstraction(grid, U, sm, features=list(range(n)), backend=backend)
        else:
            if not isinstance(inputs, RectangularPartition):
                raise NotImplementedError("inputs must be a RectangularPartition (or None)")
            us = np.asarray(us, float).reshape(len(us), -1)
            m = inputs.ndim
            s_u = np.ones(m) if input_signs is None else np.asarray(input_signs, float)
            if s_u.shape != (m,) or not np.all(np.isin(s_u, (-1.0, 1.0))):
                raise ValueError(f"input_signs must hold {m} values, each +1 or -1")
            flip = s_u < 0
            if flip.any():
                # R-0019: u_j -> -u_j; the flipped grid has the mirrored edges, so its cell
                # i on a flipped axis is cell (N - 1 - i) of ``inputs`` [elementary]
                us = us * s_u
                inputs_f = RectangularPartition(
                    [-e[::-1] if f else e for e, f in zip(inputs.edges, flip)]
                )
            else:
                inputs_f = inputs
            joint = RectangularPartition.product(grid, inputs_f)
            sm = PartitionedSimulatingMap.from_data(
                np.hstack([xi, us]), yi, joint, w_lo=mw_lo, w_hi=mw_hi, backend=backend
            )
            inner = SymbolicAbstraction(grid, inputs_f, sm, backend=backend)
        # cut to X (R-0056 Lemma A): cells meeting X are the states
        flo, fhi = grid.cell_bounds(grid.all_indices())
        _, meeting = cell_set_tests(frame, flo, fhi, box)
        # enabling (22) read in the original coordinates: M^-1 sigma(q, p) inside X
        nq, npi = grid.n_cells, inner.U.n_cells
        enabled = np.array(inner.enabled, copy=True)
        Q, P = np.nonzero(enabled)
        if Q.size:
            s_lo, s_hi = inner._successor_boxes(Q, P)
            inside, _ = cell_set_tests(frame, s_lo, s_hi, box)
            enabled[Q[~inside], P[~inside]] = False
        enabled &= meeting[:, None]
        assert enabled.shape == (nq, npi)
        signs = None
        if not autonomous:
            signs = s_u
            if flip.any():
                # number the input cells back to ``inputs``: reverse the flipped axes
                order = np.arange(npi).reshape(inputs.shape)
                order = np.flip(order, axis=tuple(np.flatnonzero(flip))).reshape(-1)
                enabled = enabled[:, order]
                out = cls(frame, box, inner, meeting, enabled, w_lo, w_hi, autonomous, signs)
                out.first, out.last = inner.first[:, order], inner.last[:, order]
                out.U = inputs
                return out
        return cls(frame, box, inner, meeting, enabled, w_lo, w_hi, autonomous, signs)

    # ------------------------------------------------------------------ geometry
    def cell_of(self, x) -> np.ndarray:
        """Flat index of the cell of each state of ``x`` (k, n): the grid cell of
        :math:`Mx + b`; -1 outside :math:`X`."""
        x = np.atleast_2d(np.asarray(x, float))
        q = np.full(len(x), -1, np.int64)
        ok = np.asarray(self.domain.contains(x), bool).reshape(-1)
        xi = self.frame.forward(x).reshape(len(x), -1)
        ok &= np.asarray(self.X.contains(xi), bool).reshape(-1)
        idx = np.flatnonzero(ok)
        if idx.size:
            q[idx] = np.ravel_multi_index(tuple(self.X.locate(xi[idx]).T), self.X.shape)
        return q

    def safe_cells(self, S) -> np.ndarray:
        """Flat mask of the cells whose part in :math:`X` lies in ``S`` (a
        :class:`ddma.core.Box` or :class:`ddma.core.Polytope` of the original coordinates),
        for :func:`ddma.safety`. Conservative: a cell is marked only when this is shown (a
        whole parallelogram inside ``S``, or one linear program on the cut cell, with a
        relative margin of 1e-6 against solver tolerance)."""
        S = _as_set(S)
        flo, fhi = self.X.cell_bounds(self.X.all_indices())
        inside, meeting = cell_set_tests(self.frame, flo, fhi, S)
        out = inside & self.in_domain
        P = _as_polytope(S)
        Xp = _as_polytope(self.domain)
        for q in np.flatnonzero(self.in_domain & meeting & ~inside):
            cell = self.cells.cell(int(q)).as_polytope().intersection(Xp)
            if cell.is_empty():
                continue
            s = cell.support(P.H)
            out[q] = bool(np.all(s <= P.k - 1e-6 * (1.0 + np.abs(P.k) + np.abs(s))))
        return out

    def cells_inside(self, box_lo, box_hi) -> np.ndarray:
        """Flat mask of the cells whose part in :math:`X` lies in the box
        ``[box_lo, box_hi]`` of the original coordinates (:meth:`safe_cells`; the grid's own
        boxes live in the frame and must not be compared with original boxes)."""
        return self.safe_cells(Box(np.asarray(box_lo, float), np.asarray(box_hi, float)))

    def wrap(self, x) -> np.ndarray:
        """No periodic axes: ``x`` unchanged (as an array of rows)."""
        return np.array(x, float, ndmin=2)

    def method_parameters(self) -> dict:
        """Plain parameters of the method (frame matrix, grid, inputs)."""
        return {
            "frame": self.frame.matrix.tolist(),
            "cells": [int(k) for k in self.X.shape],
            "cells_in_X": int(self.in_domain.sum()),
            "n_inputs": int(self.n_inputs),
            **(
                {"input_signs": self.input_signs.astype(int).tolist()}
                if self.input_signs is not None and np.any(self.input_signs < 0)
                else {}
            ),
        }

    # ------------------------------------------------------------------ record
    @property
    def guarantee(self):
        """The guarantee of :meth:`as_abstraction` (built on each call)."""
        return self._guarantee(self.relation)

    def _guarantee(self, relation):
        """Alternating simulation of the true system by the abstraction on the cut frame
        cells: thesis Thm. 3 / TAC 2024 Thm. 3 in the frame, with R-0056 Lemma A (cut cells)
        and Lemma B (corners outside :math:`MX`); new (R-0056), so ``new_unproven``."""
        from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds

        flipped = self.input_signs is not None and bool(np.any(self.input_signs < 0))
        inputs_text = (
            "the componentwise order on inputs"
            if not flipped
            else "the orthant order of signs "
            f"{self.input_signs.astype(int).tolist()} on inputs (u_j -> -u_j where -1, R-0019)"
        )
        mono = Assumption(
            "monotone",
            "f is monotone for the order of the cone {x : M x >= 0} on states and "
            f"{inputs_text} (M f(M^-1 xi, u) is monotone in (xi, s u))",
            frame=self.frame,
            order=self.order,
        )
        dist = Assumption(
            "disturbance_bounds",
            "x+ - f(x, u) lies in the box [w_lo, w_hi] (original coordinates); the frame uses "
            "the interval hull of M W",
            parameters={"w_lo": self.w_lo.tolist(), "w_hi": self.w_hi.tolist()},
        )
        return Guarantee(
            RelationHolds(relation),
            assumptions=(mono, dist),
            sources=(
                Citation(TAC, "Prop. 7, Thm. 1, 2, 3 (in the frame coordinates)"),
                Citation(THESIS, "Prop. 15, Thm. 3"),
            ),
            note=(
                "cells are frame boxes cut to X (R-0056 Lemma A); simulating-map corners may "
                "lie outside M X (R-0056 Lemma B); disturbance hull of M W (R-0056 Sec. 3.1); "
                "monotonicity transported by R-0051 Prop. 3(b); the relation is claimed for "
                "the abstraction restricted to cells with a point of X (the others have no "
                "enabled input and are never reached) [elementary]; the frame offset b only "
                "moves the grid [elementary]"
            ),
            results=("R-0001", "R-0002", "R-0023", "R-0024", "R-0051", "R-0056")
            + (("R-0019",) if flipped else ()),
        )

    @property
    def relation(self):
        """:math:`R = \\{(x, q) : x \\in X,\\ Mx + b \\in B_q\\}` (alternating simulation,
        abstract side the finite system; input cells answered by any input in the cell)."""
        from ..core.relation.relations import CellInputs, CellMembership, Equal, Relation, SameInput

        interface = SameInput() if self.autonomous else CellInputs(self.U)
        return Relation(
            "alternating_simulation",
            "abstract",
            Equal(),
            witness=CellMembership(self.cells),
            interface=interface,
            two_sided=False,
        )

    def as_abstraction(self, system=None):
        """The record: a :class:`ddma.core.Abstraction` from the system on :math:`X` (an
        :class:`ddma.core.UnknownSystem` unless ``system`` is given) to this finite
        abstraction, with :attr:`relation` and :attr:`guarantee`."""
        from ..core import DiscreteTime, Method, UnknownSystem
        from ..core.geometry.sets import IndexSet
        from ..core.guarantee.abstractions import Abstraction
        from ..core.relation.relations import CellMembership
        from ..core.system.systems import with_output
        from ..core.system.timedomain import Uncertainty

        if system is None:
            U = FiniteSet(np.zeros((1, 1))) if self.autonomous else Box(self.U.lo, self.U.hi)
            system = UnknownSystem(
                self.domain,
                U,
                time=DiscreteTime(),
                disturbance=Uncertainty(support=Box(self.w_lo, self.w_hi)),
                name="T_sys",
            )
        elif system.state_space != self.domain:
            raise ValueError(
                "the concrete state space must be the state set X of the abstraction: pairs "
                "are enabled when their successors lie in X"
            )
        # outputs Y = Q (the cell of the state), as in the record of thesis Thm. 3
        system = with_output(
            system, IndexSet(self.X.n_cells), CellMembership(self.cells).abstract_state
        )
        relation = self.relation
        g = self._guarantee(relation)
        method = Method(self.method_name, tuple(g.sources), self.method_parameters())
        return Abstraction(system, self.finite_system(), relation, (g,), method)
