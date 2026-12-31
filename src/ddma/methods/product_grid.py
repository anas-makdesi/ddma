"""Grid abstraction of a system in which some states are ranges and others are exact values.

**Example.** The small system of a heated rod (:func:`ddma.core.small_system`) has a number for the
slowest pattern, anywhere in [-6.37, 6.37], and the last three inputs, each exactly -5 or 5. A cell
is then an interval of the first state together with the three exact inputs: 1000 intervals and
:math:`2^3 = 8` lists of inputs give 8,000 cells. Intervals around the inputs would lose much more:
every point of a cell would count, also inputs that do not exist.

**Construction.** The state space is a :class:`~ddma.core.ProductSet` of boxes and finite sets. The
cells are the products of the cells of a grid on the boxes and the points of the finite sets
(:class:`~ddma.core.ProductPartition`). For every cell and input the box image of the system
(``successor_box``) gives all possible next states. The pair is kept when the boxes' part of it lies
in the boxes and every other part of it is exactly one point of its finite set. The next cells are
the closed cells that the image meets. "The state lies in the cell" is then a feedback refinement
relation ([reissig2017feedback], Def. V.2, as in Thm. VIII.4): every next state of every state of
the cell lies in one of the next cells [elementary].

**Limits.** A finite part whose next value depends on the place inside the cell is refused for that
pair, also when each next value would be allowed. For a linear system this is read from its
matrices; for another one a dependence below the rounding error can stay hidden. ``successor_box``
of the linear systems of ddma is computed in floating point; the boxes are widened by a relative
1e-12, which is not a proven bound. Python only.
"""

from __future__ import annotations

import numpy as np

from ..core.finite_model.partitions import FinitePointPartition, ProductPartition
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.products import ProductSet
from ..core.geometry.sets import Box, FiniteSet, boxes_inside, widen
from ..core.guarantee.guarantees import Assumption
from ..core.relation.relations import CellInputs, CellMembership, Relation
from .symbolic import FRR_SOURCE, GridAbstraction, _check_system, _with_record

__all__ = ["product_grid"]

#: relative widening of the box images against rounding
MARGIN = 1e-12


def _boxes_and_points(X) -> tuple:
    if not isinstance(X, ProductSet) or not X.flat:
        raise TypeError(
            "product_grid needs a system whose state space is a ProductSet of boxes and finite "
            "sets; for a plain box use build_box_abstraction"
        )
    for A in X.factors:
        if isinstance(A, FiniteSet):
            continue
        if not isinstance(A, Box) or not np.all(np.isfinite([A.lo, A.hi])):
            raise TypeError(f"every factor must be a bounded Box or a FiniteSet, got {A!r}")
    return X.factors


def _grids(factors, cells) -> list:
    """The partition of every factor. ``cells``: counts for all coordinates of the boxes, or one
    grid per box."""
    boxes = [A for A in factors if isinstance(A, Box)]
    if isinstance(cells, RectangularPartition):
        cells = [cells]
    cells = list(np.atleast_1d(cells)) if not isinstance(cells, (list, tuple)) else list(cells)
    if any(isinstance(c, RectangularPartition) for c in cells):
        grids = cells
        if len(grids) != len(boxes):
            raise ValueError(f"give one grid per box: {len(boxes)} boxes, {len(grids)} grids")
        for G, A in zip(grids, boxes):
            if not isinstance(G, RectangularPartition) or G.ndim != A.dim:
                raise ValueError("a grid does not fit its box")
            if np.any(G.lo > A.lo) or np.any(G.hi < A.hi):
                raise ValueError("a grid does not cover its box")
    else:
        if len(cells) != sum(A.dim for A in boxes):
            raise ValueError(f"cells must give {sum(A.dim for A in boxes)} counts")
        grids, at = [], 0
        for A in boxes:
            grids.append(RectangularPartition.uniform(A.lo, A.hi, cells[at : at + A.dim]))
            at += A.dim
    left = iter(grids)
    return [next(left) if isinstance(A, Box) else FinitePointPartition(A) for A in factors]


def _exact(system, s, boxes) -> bool:
    """False when a linear system is known to let the finite coordinates ``s`` depend on a
    coordinate in a box or on a disturbance, however weakly: rounding could hide that."""
    A, E = getattr(system, "A", None), getattr(system, "E", None)
    return not (
        (A is not None and np.any(np.asarray(A)[s][:, boxes])) or (E is not None and np.any(E[s]))
    )


def product_grid(system, cells, inputs=None) -> GridAbstraction:
    """The grid abstraction of ``system``, whose state space is a product of boxes and finite sets
    (module docstring).

    - ``system``: a discrete-time system with ``successor_box(x_lo, x_hi, u_lo, u_hi)``, such as a
      :class:`~ddma.core.LinearSystem`;
    - ``cells``: the numbers of intervals of the coordinates that lie in boxes, in order (``1000``
      or ``[40, 30]``), or one :class:`ddma.RectangularPartition` per box. Such a grid may stick
      out of its box; only the part inside counts;
    - ``inputs``: the input values to use, rows; default all, when the input set is finite.

    The result is a :class:`~ddma.methods.symbolic.GridAbstraction`: :func:`ddma.safety`,
    :func:`ddma.reach_avoid` and :meth:`~ddma.methods.symbolic.GridAbstraction.as_abstraction` work
    on it. Its cells are ``X``, a :class:`~ddma.core.ProductPartition`."""
    _check_system(system)
    if not callable(getattr(system, "successor_box", None)):
        raise TypeError("the system must offer successor_box (a box around all next states)")
    factors = _boxes_and_points(system.state_space)
    U = system.input_space
    if inputs is None:
        if not isinstance(U, FiniteSet):
            raise TypeError("the inputs are not a finite set: give the values to use (inputs=)")
        inputs = U
    Up = FinitePointPartition(inputs)
    if not np.all(U.contains(Up.points)):
        raise ValueError("some inputs are not inputs of the system")
    Xp = ProductPartition(*_grids(factors, cells))
    hull = system.state_space.box_hull()
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    lo, hi = np.maximum(lo, hull.lo), np.minimum(hi, hull.hi)
    empty = np.any(lo > hi, axis=1)  # cells of a wider grid that lie outside of the box
    lo, hi = np.where(empty[:, None], hull.lo, lo), np.where(empty[:, None], hull.lo, hi)
    n_q, n_p = Xp.n_cells, Up.n_cells
    boxes = np.concatenate([np.full(A.dim, isinstance(A, Box)) for A in factors])
    enabled = np.zeros((n_q, n_p), bool)
    first, last = (np.zeros((n_q, n_p, len(Xp.shape)), np.int32) for _ in range(2))
    for p, u in enumerate(Up.points):
        rows = np.tile(u, (n_q, 1))
        y_lo, y_hi = system.successor_box(lo, hi, rows, rows)
        ok, axis = ~empty, 0
        for A, part, s in zip(factors, Xp.factors, Xp.slices):
            a, b, axes = y_lo[:, s], y_hi[:, s], slice(axis, axis + len(part.shape))
            if isinstance(A, FiniteSet):
                at = A.index(a)
                ok = ok & np.all(a == b, axis=1) & (at >= 0) & _exact(system, s, boxes)
                f = g = np.maximum(at, 0)[:, None]
            else:
                a, b = widen(a, b, MARGIN)
                ok = ok & boxes_inside(a, b, A.lo, A.hi, MARGIN)
                f, g = part.closed_cells(a, b)
            first[:, p, axes], last[:, p, axes] = f, g
            axis = axes.stop
        enabled[:, p] = ok
    out = GridAbstraction(
        Xp,
        Up,
        enabled,
        first,
        last,
        None,
        None,
        Relation(
            "feedback_refinement",
            left="concrete",
            witness=CellMembership(Xp),
            interface=CellInputs(Up),
        ),
        Assumption(
            "box_image",
            "successor_box of the system contains every next state of a cell, up to rounding "
            "errors below a relative 1e-12",
            certified=False,
        ),
        "Cells: intervals of some states, exact values of the others",
        sources=(FRR_SOURCE,),
        note="Every state is related to its cell; a pair is kept when the box image lies in the "
        "boxes of the state space and the exact values stay in their finite sets [elementary]",
    )
    out.domain = system.state_space
    out.input_set = U
    return _with_record(out, system, "ddma.methods.product_grid")
