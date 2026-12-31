"""Partitions: finite covers of a set by disjoint cells (roadmap M1.3).

Design (core interface spec, 6 Dec 2026, with one renaming): a partition promises its number
of cells, the cell of a point, each cell as a set, and the cells that meet a set. Kernels that
work with boxes ask for the separate capability :class:`BoxCells` (a box per cell). Two
instances:

- :class:`ddma.RectangularPartition`: products of intervals; cells are boxes;
- :class:`FinitePointPartition`: a finite set of points; every cell is one point.

A point is not a degenerate grid cell (the edges of a rectangular partition must increase
strictly), so finite input sets get their own type rather than a special case of the grid.

Naming: the spec calls the cell lookup ``locate``. :meth:`ddma.RectangularPartition.locate`
already returns per-coordinate subscripts, so the protocol member that returns the flat cell
index is :meth:`Partition.index_of`; ``locate`` keeps its meaning (no existing call changes).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability
from ..geometry.sets import FiniteSet

__all__ = ["BoxCells", "FinitePointPartition", "Partition"]


@runtime_checkable
class Partition(Protocol):
    """A finite set of disjoint cells :math:`(X_q)_{q \\in Q}` that covers a set, with
    :math:`Q = \\{0, \\dots, n_{cells} - 1\\}` (flat indices)."""

    @property
    def n_cells(self) -> int:
        """The number of cells :math:`|Q|`."""
        ...

    def index_of(self, x) -> np.ndarray:
        """:math:`q(x)`: the flat index of the cell that contains each row of ``x``. Must raise
        ``ValueError`` for a point that no cell contains (consumers such as
        :class:`~ddma.core.CellMembership` rely on it when the partition has no ``covers``)."""
        ...

    def cell(self, q) -> Any:
        """The cell :math:`X_q` as a set (see the instance for closed or exact)."""
        ...

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices of the cells that meet the set ``S`` (the instance says whether the
        answer is exact or a superset)."""
        ...


# Optional member of a partition: ``covers(x)``, per row of ``x`` whether some cell contains
# it. Consumers (e.g. :class:`ddma.core.CellMembership`) use it when present and otherwise
# ask ``index_of``, which raises ValueError for a point no cell contains.


@register_capability
@runtime_checkable
class BoxCells(Protocol):
    """Capability: every cell lies in a box, given by its corners. This is what the box
    kernels of :class:`ddma.SymbolicAbstraction` evaluate models on."""

    @property
    def ndim(self) -> int:
        """Dimension of the partitioned space."""
        ...

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners (k, ndim) of boxes containing the cells ``q`` (flat)."""
        ...


class FinitePointPartition:
    """The partition of a finite set of points into its singletons (roadmap M1.3).

    Cell ``q`` is the point ``points[q]``. As the input partition of a
    :class:`ddma.SymbolicAbstraction`, abstract input ``q`` stands for the single concrete
    input ``points[q]``, so models are evaluated on the degenerate box
    :math:`[u_q, u_q]`.

    ``points``: an array (k, dim) of distinct points (a 1-D array is k scalars), or a
    :class:`ddma.core.FiniteSet`.
    """

    def __init__(self, points):
        self.set = points if isinstance(points, FiniteSet) else FiniteSet(points)

    # ------------------------------------------------------------------ basic info
    @property
    def points(self) -> np.ndarray:
        """The points, shape (n_cells, ndim), in cell order."""
        return self.set.points

    @property
    def ndim(self) -> int:
        """Dimension of the points."""
        return self.set.dim

    @property
    def n_cells(self) -> int:
        """Number of cells (points)."""
        return len(self.set)

    @property
    def shape(self) -> tuple[int]:
        """``(n_cells,)``: the cells form one flat axis."""
        return (self.n_cells,)

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the smallest box containing the points."""
        return self.points.min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the smallest box containing the points."""
        return self.points.max(axis=0)

    def same_as(self, other) -> bool:
        """Whether ``other`` is a point partition with the same points in the same order."""
        return isinstance(other, FinitePointPartition) and np.array_equal(self.points, other.points)

    def __repr__(self) -> str:
        return f"FinitePointPartition(n_cells={self.n_cells}, ndim={self.ndim})"

    # ------------------------------------------------------------------ protocol
    def covers(self, x) -> np.ndarray:
        """Per row of ``x``: whether it is one of the points (exact equality)."""
        return np.asarray(self.set.contains(x), dtype=bool).reshape(-1)

    def index_of(self, x) -> np.ndarray:
        """Flat index of each point of ``x``; a point that is not one of the cells raises
        ``ValueError`` (membership is exact equality, as in :class:`FiniteSet`)."""
        idx = self.set.index(x)
        if np.any(idx < 0):
            raise ValueError("some points are not points of the partition")
        return idx

    def cell(self, q) -> FiniteSet:
        """The cell :math:`\\{u_q\\}` as a one-point :class:`FiniteSet` (exact)."""
        q = int(q)
        if not 0 <= q < self.n_cells:
            raise ValueError(f"cell index {q} out of range 0..{self.n_cells - 1}")
        return FiniteSet(self.points[q][None, :])

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices of the points that lie in ``S`` (exact: uses ``S.contains``)."""
        return np.flatnonzero(np.asarray(S.contains(self.points), dtype=bool).reshape(-1))

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """The degenerate boxes :math:`[u_q, u_q]`: both corners are the points (k, ndim)."""
        q = np.asarray(q, dtype=np.intp).reshape(-1)
        if np.any((q < 0) | (q >= self.n_cells)):
            raise ValueError("cell index out of range")
        p = self.points[q]
        return p.copy(), p.copy()

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "finite_point_partition", "points": self.points.tolist()}
