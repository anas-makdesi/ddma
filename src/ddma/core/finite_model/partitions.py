"""Partitions: finite covers of a set by disjoint cells (roadmap M1.3).

Design (core interface spec, 6 Dec 2026, with one renaming): a partition promises its number
of cells, the cell of a point, each cell as a set, and the cells that meet a set. Kernels that
work with boxes ask for the separate capability :class:`BoxCells` (a box per cell). Three
instances:

- :class:`ddma.RectangularPartition`: products of intervals; cells are boxes;
- :class:`FinitePointPartition`: a finite set of points; every cell is one point;
- :class:`ProductPartition`: some coordinates in cells, others as points.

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
from ..geometry.products import ProductSet
from ..geometry.sets import FiniteSet

__all__ = ["BoxCells", "FinitePointPartition", "Partition", "ProductPartition"]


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
# ``covers_set(S)``: whether the cells cover the whole set ``S`` (True only when sure), for
# partitions of sets that are not boxes.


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


class ProductPartition:
    """The cells :math:`X_{q_1} \\times \\dots \\times X_{q_k}` of several partitions, one per group
    of coordinates, for example intervals of a temperature together with the exact last input.

    ``factors``: partitions with ``shape``, ``covers`` and ``cell_boxes``
    (:class:`ddma.RectangularPartition`, :class:`FinitePointPartition`), in the order of the
    coordinates. The numbering is in C order over all their axes (:attr:`shape`)."""

    def __init__(self, *factors):
        if not factors:
            raise ValueError("a product needs at least one partition")
        self.factors = tuple(factors)
        ends = np.cumsum([0, *(int(f.ndim) for f in self.factors)])
        #: per factor: its coordinates
        self.slices = tuple(slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:]))

    # ------------------------------------------------------------------ basic info
    @property
    def ndim(self) -> int:
        """Number of coordinates."""
        return self.slices[-1].stop

    @property
    def shape(self) -> tuple:
        """The axes of all factors, one after the other."""
        return tuple(int(k) for f in self.factors for k in f.shape)

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return int(np.prod(self._sizes, dtype=np.int64))

    @property
    def _sizes(self) -> tuple:
        return tuple(int(f.n_cells) for f in self.factors)

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the smallest box containing the cells."""
        return np.concatenate([np.asarray(f.lo, float) for f in self.factors])

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the smallest box containing the cells."""
        return np.concatenate([np.asarray(f.hi, float) for f in self.factors])

    def __repr__(self) -> str:
        return f"ProductPartition({', '.join(repr(f) for f in self.factors)})"

    def _split(self, x) -> list:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self.ndim:
            raise ValueError(f"points have dimension {x.shape[1]}, partition has {self.ndim}")
        return [x[:, s] for s in self.slices]

    def _parts(self, q) -> tuple:
        q = np.asarray(q, dtype=np.intp).reshape(-1)
        if np.any((q < 0) | (q >= self.n_cells)):
            raise ValueError("cell index out of range")
        return np.unravel_index(q, self._sizes)

    # ------------------------------------------------------------------ protocol
    def covers(self, x) -> np.ndarray:
        """Per row of ``x``: whether every group of coordinates lies in a cell of its factor."""
        ok = [np.asarray(f.covers(p), bool) for f, p in zip(self.factors, self._split(x))]
        return np.all(ok, axis=0)

    #: the name :meth:`ddma.RectangularPartition.contains` has for the same question
    contains = covers

    def covers_set(self, S) -> bool:
        """Whether the cells cover all of ``S``: True for a :class:`~ddma.core.ProductSet` with
        one factor per factor of the partition, each a box inside the box of a grid, or a finite
        set of points that all lie in cells. False when it cannot be decided."""
        if not isinstance(S, ProductSet) or len(S.factors) != len(self.factors):
            return False
        return all(_covers_factor(f, A) for f, A in zip(self.factors, S.factors))

    def index_of(self, x) -> np.ndarray:
        """Flat index of the cell of each row of ``x``; ValueError outside of all cells."""
        q = [np.asarray(f.index_of(p)) for f, p in zip(self.factors, self._split(x))]
        return np.ravel_multi_index(tuple(q), self._sizes)

    def cell(self, q) -> ProductSet:
        """The cell ``q`` as the product of the factors' cells."""
        parts = self._parts([q])
        return ProductSet([f.cell(int(p[0])) for f, p in zip(self.factors, parts)])

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners (k, ndim) of the cells ``q``; point coordinates have the same
        lower and upper corner."""
        boxes = [f.cell_boxes(p) for f, p in zip(self.factors, self._parts(q))]
        return np.hstack([b[0] for b in boxes]), np.hstack([b[1] for b in boxes])

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices (sorted) of the cells that meet ``S``: per factor for a
        :class:`~ddma.core.ProductSet` that is split as the partition is, otherwise the cells whose
        closure meets the box hull of ``S`` (a superset)."""
        if isinstance(S, ProductSet) and [(s.start, s.stop) for s in S.slices] == [
            (s.start, s.stop) for s in self.slices
        ]:
            meet = [f.cells_meeting(A) for f, A in zip(self.factors, S.factors)]
            grid = np.meshgrid(*meet, indexing="ij")
            return np.sort(np.ravel_multi_index(tuple(g.ravel() for g in grid), self._sizes))
        h = S.box_hull()
        lo, hi = self.cell_boxes(np.arange(self.n_cells))
        return np.flatnonzero(np.all((lo <= h.hi) & (hi >= h.lo), axis=1))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "product_partition",
            "factors": [
                f.to_dict() if hasattr(f, "to_dict") else {"shape": list(f.shape)}
                for f in self.factors
            ],
        }


def _covers_factor(partition, A) -> bool:
    """Whether a grid covers a box, or a partition every point of a finite set."""
    if isinstance(A, FiniteSet):
        return A.dim == partition.ndim and bool(np.all(partition.covers(A.points)))
    lo, hi = getattr(A, "lo", None), getattr(A, "hi", None)
    if lo is None or isinstance(partition, FinitePointPartition) or np.size(lo) != partition.ndim:
        return False
    return bool(np.all(lo >= partition.lo) and np.all(hi <= partition.hi))
