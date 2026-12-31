"""Rectangular partitions of boxes in R^n.

A partition is given, for every coordinate i, by strictly increasing edges

    lo_i = e_i[0] < e_i[1] < ... < e_i[K_i] = hi_i,

which define the K_i intervals [e_i[j], e_i[j+1]) (the last one closed). Cells are
products of such intervals and are indexed by integer tuples q = (q_1, ..., q_n), or by flat
indices in C order. A rectangular partition is an instance of the partition protocol
:class:`ddma.core.Partition` (roadmap M1.3), with the box capability
:class:`ddma.core.BoxCells`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

__all__ = ["ClippedGrid", "RectangularPartition", "UnboundedGrid"]


#: how far, in cell widths, the edges of an axis may lie from ``origin + j spacing`` for index
#: arithmetic: a quarter of the relative 1e-9 by which the builders widen successor boxes
LATTICE_FIT = 0.25e-9


def _spacing(e) -> tuple[float, bool]:
    """``(w, fits)`` of the edges ``e`` of one nearly even axis: the first width when all edges
    lie on ``e[0] + j w`` up to :data:`LATTICE_FIT`, else the mean width (the rounding of the
    first one adds up along the axis), and whether the edges lie on that lattice."""
    j = np.arange(e.size)
    # e - e[0] is nearly exact, while e[0] + j w would be rounded like the edges themselves
    for w in (e[1] - e[0], (e[-1] - e[0]) / (e.size - 1)):
        fits = bool(np.all(np.abs((e - e[0]) - j * w) <= LATTICE_FIT * w))
        if fits:
            break
    return w, fits


class RectangularPartition:
    """Product partition of the box [lo, hi] into rectangular cells.

    ``cells_are_boxes`` is True: each cell is exactly a half-open box (optional member of
    :class:`ddma.core.Partition`, used by :func:`ddma.core.cell_overlaps`).
    """

    cells_are_boxes = True

    def __init__(self, edges: Sequence[Iterable[float]]):
        self.edges = [np.asarray(e, dtype=float).copy() for e in edges]
        if not self.edges:
            raise ValueError("a partition needs at least one coordinate")
        for i, e in enumerate(self.edges):
            if e.ndim != 1 or e.size < 2:
                raise ValueError(f"edges[{i}] must be 1-D with at least two values")
            if not np.all(np.isfinite(e)):
                raise ValueError(f"edges[{i}] must be finite")
            if np.any(np.diff(e) <= 0):
                raise ValueError(f"edges[{i}] must be strictly increasing")
        # uniform axes allow O(1) cell lookup instead of a binary search
        self._uniform = [
            bool(np.allclose(np.diff(e), (e[-1] - e[0]) / (e.size - 1), rtol=1e-12, atol=0))
            for e in self.edges
        ]

    # ------------------------------------------------------------------ constructors
    @classmethod
    def uniform(cls, lo, hi, n_cells) -> RectangularPartition:
        """Uniform partition of [lo, hi] with ``n_cells[i]`` cells along coordinate i."""
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        hi = np.atleast_1d(np.asarray(hi, dtype=float))
        n_cells = np.broadcast_to(np.atleast_1d(n_cells), lo.shape)
        return cls([np.linspace(a, b, int(k) + 1) for a, b, k in zip(lo, hi, n_cells)])

    @classmethod
    def with_margins(cls, lo, hi, inner_lo, inner_hi, n_inner) -> RectangularPartition:
        """Uniform cells on [inner_lo, inner_hi] plus one margin cell on each side.

        Edges are [lo, linspace(inner_lo, inner_hi, n_inner + 1), hi] per coordinate; a
        margin cell is dropped where inner_lo == lo (or inner_hi == hi). This is the
        partition used in the experiments of the TAC and ADHS papers.
        """
        lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
        ilo = np.broadcast_to(np.asarray(inner_lo, float), lo.shape)
        ihi = np.broadcast_to(np.asarray(inner_hi, float), lo.shape)
        nin = np.broadcast_to(np.atleast_1d(n_inner), lo.shape)
        edges = []
        for a, b, c, d, k in zip(lo, hi, ilo, ihi, nin):
            inner = np.linspace(c, d, int(k) + 1)
            e = np.concatenate(([a] if a < c else [], inner, [b] if b > d else []))
            edges.append(e)
        return cls(edges)

    @classmethod
    def from_data(cls, Z, lo, hi) -> RectangularPartition:
        """Data-induced partition: one breakpoint per distinct data coordinate.

        On this partition the fixed-partition simulating map coincides with the
        minimal simulating map (almost everywhere). The number of cells is up to
        (|K| + 1)^n, so this is only practical for small data sets or low dimension.
        """
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        hi = np.atleast_1d(np.asarray(hi, dtype=float))
        edges = []
        for i in range(Z.shape[1]):
            inner = np.unique(Z[:, i])
            inner = inner[(inner > lo[i]) & (inner < hi[i])]
            edges.append(np.concatenate(([lo[i]], inner, [hi[i]])))
        return cls(edges)

    @classmethod
    def product(cls, *parts: RectangularPartition) -> RectangularPartition:
        """Cartesian product of partitions (coordinates concatenated in order)."""
        return cls([e for p in parts for e in p.edges])

    # ------------------------------------------------------------------ basic info
    @property
    def ndim(self) -> int:
        """Number of coordinates."""
        return len(self.edges)

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of cells along each coordinate."""
        return tuple(e.size - 1 for e in self.edges)

    @property
    def n_cells(self) -> int:
        """Total number of cells."""
        return int(np.prod(self.shape))

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the partitioned box."""
        return np.array([e[0] for e in self.edges])

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the partitioned box."""
        return np.array([e[-1] for e in self.edges])

    def project(self, dims: Sequence[int]) -> RectangularPartition:
        """Partition of the selected coordinates."""
        return RectangularPartition([self.edges[d] for d in dims])

    def same_as(self, other: RectangularPartition) -> bool:
        """Whether both partitions have the same edges."""
        return self.ndim == other.ndim and all(
            a.shape == b.shape and np.array_equal(a, b) for a, b in zip(self.edges, other.edges)
        )

    def __repr__(self) -> str:
        return f"RectangularPartition(shape={self.shape}, lo={self.lo}, hi={self.hi})"

    def lattice(self) -> tuple[np.ndarray, np.ndarray]:
        """``(origin, spacing)`` (n,) of the uniform lattice the cells come from: cell ``i``
        of axis ``j`` lies in ``[origin_j + i spacing_j, origin_j + (i + 1) spacing_j]``,
        up to small errors: index arithmetic finds the right cells only when
        :attr:`fits_lattice` is True (:meth:`closed_cells` decides that by itself). These are the
        first edge and the first width of every axis, or its mean width when the edges do not lie
        on the lattice of the first one; :class:`ClippedGrid` returns the lattice before
        clipping. Raises ValueError for a partition with a non-uniform axis."""
        for e in self.edges:  # a looser test than _uniform: linspace edges of fine grids
            d = np.diff(e)
            if not np.allclose(d, d[0], rtol=1e-9, atol=0):
                raise ValueError("the partition is not uniform: it has no lattice")
        return self._lattice_of(self.edges)

    @staticmethod
    def _lattice_of(edges):
        return np.array([e[0] for e in edges]), np.array([_spacing(e)[0] for e in edges])

    @property
    def axes_fit_lattice(self) -> np.ndarray:
        """:attr:`fits_lattice` per axis, (n,) bool."""
        return np.array([_spacing(e)[1] for e in getattr(self, "lattice_edges", self.edges)])

    @property
    def fits_lattice(self) -> bool:
        """Whether every edge lies on :meth:`lattice` up to a quarter of a relative 1e-9 of a
        width. Equal neighbouring widths are not enough: their errors add up along the axis, and
        far from 0 the edges themselves are rounded."""
        return bool(self.axes_fit_lattice.all())

    # ------------------------------------------------------------------ geometry
    def closed_cells(self, a, b) -> tuple[np.ndarray, np.ndarray]:
        """``(first, last)``: per axis the first and last closed cell that the boxes ``[a, b]``
        (..., n) meet. Cells that a box only touches count, up to a relative 1e-9 of the
        smallest width of the axis (so rounding can only add cells); results are cut to the
        grid. By index arithmetic where the edges allow it (:attr:`fits_lattice`), else by
        search in the edges. A side that is not a number gives the first cell: the caller has to
        leave such a box out."""
        a, b = (
            np.where(np.isnan(v), self.lo, v) for v in (np.asarray(a, float), np.asarray(b, float))
        )
        top = np.asarray(self.shape) - 1
        try:
            origin, width = self.lattice()
        except ValueError:
            origin = None
        if origin is not None and self.fits_lattice:
            tol = 1e-9 * width
            f = np.ceil((a - origin - tol) / width - 1)
            g = np.floor((b - origin + tol) / width)
            return np.clip(f, 0, top).astype(np.intp), np.clip(g, 0, top).astype(np.intp)
        f, g = np.empty(a.shape, np.intp), np.empty(b.shape, np.intp)
        for j, e in enumerate(getattr(self, "lattice_edges", self.edges)):
            tol = 1e-9 * float(np.min(np.diff(e)))
            f[..., j] = np.searchsorted(e[1:], a[..., j] - tol, side="left")
            g[..., j] = np.searchsorted(e[:-1], b[..., j] + tol, side="right") - 1
        return np.clip(f, 0, top), np.clip(g, 0, top)

    def search(self, i: int, values, side: str = "right") -> np.ndarray:
        """``np.searchsorted(self.edges[i], values, side)``, O(1) per value on uniform axes.

        On a uniform axis the index is computed arithmetically and then corrected by
        comparing with the actual edges, so the result is identical to searchsorted.
        """
        e = self.edges[i]
        v = np.asarray(values, dtype=float)
        if not self._uniform[i] or v.size < 64:
            return np.searchsorted(e, v, side=side)
        k = e.size - 1
        idx = np.floor((v - e[0]) * (k / (e[-1] - e[0]))).astype(np.intp) + 1
        np.clip(idx, 0, k + 1, out=idx)
        # exact correction: want e[idx-1] (<= or <) v (< or <=) e[idx]
        right = side == "right"
        while True:  # floating-point rounding can put idx one off; fix exactly
            left_edge = e[np.maximum(idx - 1, 0)]
            lo_bad = (idx > 0) & ((left_edge > v) if right else (left_edge >= v))
            right_edge = e[np.minimum(idx, k)]
            hi_bad = (idx <= k) & ((right_edge <= v) if right else (right_edge < v))
            if not (lo_bad.any() or hi_bad.any()):
                return idx
            idx += hi_bad.astype(np.intp) - lo_bad.astype(np.intp)

    def contains(self, Z) -> np.ndarray:
        """Boolean mask of points inside the closed box [lo, hi]."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        return np.all((Z >= self.lo) & (Z <= self.hi), axis=1)

    def locate(self, Z) -> np.ndarray:
        """Cell index (N, n) of each point. Points outside [lo, hi] raise ValueError."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if Z.shape[1] != self.ndim:
            raise ValueError(f"points have dimension {Z.shape[1]}, partition has {self.ndim}")
        if not np.all(self.contains(Z)):
            raise ValueError("some points lie outside the partitioned box")
        idx = np.empty(Z.shape, dtype=np.intp)
        for i, e in enumerate(self.edges):
            idx[:, i] = np.clip(self.search(i, Z[:, i], "right") - 1, 0, e.size - 2)
        return idx

    def cell_bounds(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners of the cells with index array ``idx`` (N, n)."""
        idx = np.atleast_2d(np.asarray(idx, dtype=np.intp))
        lo = np.stack([e[idx[:, i]] for i, e in enumerate(self.edges)], axis=1)
        hi = np.stack([e[idx[:, i] + 1] for i, e in enumerate(self.edges)], axis=1)
        return lo, hi

    def cell_centers(self, idx) -> np.ndarray:
        """Centres of the cells with subscripts ``idx`` (K, n)."""
        lo, hi = self.cell_bounds(idx)
        return 0.5 * (lo + hi)

    def all_indices(self) -> np.ndarray:
        """All cell indices in C order, shape (n_cells, n)."""
        return np.stack(np.unravel_index(np.arange(self.n_cells), self.shape), axis=1)

    def grid_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower/upper corners of all cells as arrays of shape (*shape, n)."""
        lo = np.stack(np.meshgrid(*[e[:-1] for e in self.edges], indexing="ij"), axis=-1)
        hi = np.stack(np.meshgrid(*[e[1:] for e in self.edges], indexing="ij"), axis=-1)
        return lo, hi

    # ------------------------------------------------------------------ partition protocol
    def covers(self, x) -> np.ndarray:
        """Per row of ``x``: whether some cell contains it, i.e. whether it lies in the closed
        box [lo, hi] (the cells cover the box). Optional member of
        :class:`ddma.core.Partition`. Points of another dimension raise ValueError."""
        Z = np.atleast_2d(np.asarray(x, dtype=float))
        if Z.shape[1] != self.ndim:
            raise ValueError(f"points have dimension {Z.shape[1]}, partition has {self.ndim}")
        return self.contains(Z)

    def index_of(self, x) -> np.ndarray:
        """Flat cell index (C order) of each point of ``x`` (N, n); points outside
        [lo, hi] raise ValueError. Protocol :class:`ddma.core.Partition`."""
        return np.ravel_multi_index(tuple(self.locate(x).T), self.shape)

    def cell(self, q):
        """The closure of cell ``q`` (flat index) as a :class:`ddma.core.Box`.

        The cell itself is half-open (see the module docstring); the box is its closed hull.
        """
        from ..geometry.sets import Box

        lo, hi = self.cell_boxes([q])
        return Box(lo[0], hi[0])

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners (k, n) of the cells with flat indices ``q``. Capability
        :class:`ddma.core.BoxCells`."""
        q = np.asarray(q, dtype=np.intp).reshape(-1)
        return self.cell_bounds(np.stack(np.unravel_index(q, self.shape), axis=1))

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices (sorted) of the cells that meet the box hull of ``S``.

        ``S`` needs a box hull (:class:`ddma.core.BoxBounded`, e.g. a
        :class:`ddma.core.Box`). Cells are half-open as in :meth:`box_to_cells`, so for a box
        the answer is exact; for other sets it is a superset of the cells meeting ``S``.
        """
        if not hasattr(S, "box_hull"):
            raise TypeError("cells_meeting needs a set with a box hull (BoxBounded)")
        h = S.box_hull()
        a = np.maximum(np.asarray(h.lo, float), self.lo)
        b = np.minimum(np.asarray(h.hi, float), self.hi)
        if np.any(a > b):
            return np.array([], dtype=np.intp)
        first, last = self.box_to_cells(a[None, :], b[None, :])
        ranges = [np.arange(f, g + 1) for f, g in zip(first[0], last[0])]
        grid = np.meshgrid(*ranges, indexing="ij")
        return np.sort(np.ravel_multi_index(tuple(m.ravel() for m in grid), self.shape))

    def box_to_cells(self, a, b) -> tuple[np.ndarray, np.ndarray]:
        """Index range of the cells that intersect the closed boxes [a, b].

        ``a`` and ``b`` are (N, n) arrays inside [lo, hi]. Returns (first, last)
        index arrays; the cells meeting [a_k, b_k] are exactly first_k <= q <= last_k.
        """
        a = np.atleast_2d(np.asarray(a, dtype=float))
        b = np.atleast_2d(np.asarray(b, dtype=float))
        first = np.empty(a.shape, dtype=np.intp)
        last = np.empty(b.shape, dtype=np.intp)
        for i, e in enumerate(self.edges):
            first[:, i] = np.clip(self.search(i, a[:, i], "right") - 1, 0, e.size - 2)
            last[:, i] = np.clip(self.search(i, b[:, i], "right") - 1, 0, e.size - 2)
        return first, last


class ClippedGrid(RectangularPartition):
    """A uniform grid cut to a box: the cells of the uniform partition with edges
    ``lattice_edges`` (one array per axis), each intersected with the box ``[lo, hi]``.
    The box must lie in the lattice's box and cut only its first and last cell on every
    axis (it may leave them whole), so every cell stays non-empty and the cells keep the
    lattice's numbering.

    This is the centred grid of [reissig2017feedback], Sec. IX-A (cell centres on both ends
    of every axis of the state set, so the lattice sticks out of it by half a cell) clipped
    to the state set (final pass FP-5, finding F-63): the cells are the compact cells
    :math:`\bar X_2` of Def. VIII.3 of that source (non-empty closed hyper-intervals covering
    the state set), so a growth bound is needed on the state set only (Thm. VIII.4: a
    growth bound on the union of the compact cells), and box images and data are taken
    inside it. Cells on the faces are smaller than the others, with their
    own centres.

    :meth:`lattice` returns the uniform lattice, whose index arithmetic finds the same cells
    as the clipped edges for every box inside ``[lo, hi]`` [elementary: a point of the box
    lies in a clipped cell exactly when it lies in the lattice cell]."""

    def __init__(self, lattice_edges, lo, hi):
        lat = [np.asarray(e, dtype=float).copy() for e in lattice_edges]
        lo = np.atleast_1d(np.asarray(lo, float))
        hi = np.atleast_1d(np.asarray(hi, float))
        if lo.shape != (len(lat),) or hi.shape != lo.shape:
            raise ValueError(f"lo and hi need {len(lat)} entries")
        edges = []
        for j, e in enumerate(lat):
            if e.ndim != 1 or e.size < 2:
                raise ValueError(f"lattice_edges[{j}] must be 1-D with at least two values")
            if not (e[0] <= lo[j] < e[1] and e[-2] < hi[j] <= e[-1]):
                raise ValueError(
                    f"axis {j}: the box [{lo[j]}, {hi[j]}] must cut only the first and last "
                    f"lattice cell [{e[0]}, {e[1]}] and [{e[-2]}, {e[-1]}]"
                )
            c = e.copy()
            c[0], c[-1] = lo[j], hi[j]
            edges.append(c)
        super().__init__(edges)
        self.lattice_edges = lat

    @classmethod
    def centred(cls, X, cells, centred=True) -> ClippedGrid:
        """The centred grid of ``cells`` per axis on the box ``X`` (cell centres on both
        ends of every axis where ``centred`` is True, spacing ``(hi - lo) / (cells - 1)``;
        aligned cells elsewhere) clipped to ``X``: the cells of
        :func:`ddma.methods.symbolic.grid_partition` intersected with ``X``."""
        cells = np.atleast_1d(np.asarray(cells, int))
        lo, hi = np.asarray(X.lo, float).ravel(), np.asarray(X.hi, float).ravel()
        c = np.broadcast_to(np.asarray(centred, bool), lo.shape)
        if cells.shape != lo.shape or np.any(cells < np.where(c, 2, 1)):
            raise ValueError(
                f"cells must give {lo.size} counts, each at least 1 (2 on a centred axis), "
                f"got {cells.tolist()}"
            )
        half = np.where(c, (hi - lo) / np.maximum(cells - 1, 1) / 2, 0.0)
        lat = RectangularPartition.uniform(lo - half, hi + half, cells)
        return cls(lat.edges, lo, hi)

    def project(self, dims) -> ClippedGrid:
        """The clipped grid of the coordinates ``dims`` (keeps the lattice). Note that
        :meth:`RectangularPartition.product` with a clipped grid gives a plain partition
        (the cut edges, no lattice)."""
        return ClippedGrid(
            [self.lattice_edges[d] for d in dims],
            [self.edges[d][0] for d in dims],
            [self.edges[d][-1] for d in dims],
        )

    def lattice(self) -> tuple[np.ndarray, np.ndarray]:
        """``(origin, spacing)`` of the lattice before clipping (of ``lattice_edges``)."""
        return self._lattice_of(self.lattice_edges)

    def __repr__(self) -> str:
        return f"ClippedGrid(shape={self.shape}, lo={self.lo}, hi={self.hi})"


class UnboundedGrid(RectangularPartition):
    """A rectangular partition whose outermost edges may be infinite, for example the timer
    cells :math:`[0, 1), [1, 2), [2, \\infty)` of ``UnboundedGrid([[0, 1, 2, np.inf]])``.

    A timer or counter that matters only up to a value then needs one last cell instead of an
    end at which its flow stops (the idea of the clock regions "greater than the largest
    constant" of Alur and Dill 1994, Def. 4.3, which are open below: :math:`x > c`).
    An unbounded cell has no centre and no width, so grids built on cell sizes or centres
    refuse it: :meth:`cell_centers` and :meth:`lattice` raise ValueError."""

    def __init__(self, edges):
        given = [np.asarray(e, dtype=float).copy() for e in edges]
        for i, e in enumerate(given):
            if e.ndim == 1 and np.any(np.isnan(e)):
                raise ValueError(f"edges[{i}] must be numbers")
        inner = []  # the checks of the base class, with the infinite ends set aside
        for e in given:
            f = e.copy()
            if e.ndim == 1 and e.size >= 2 and not np.all(np.isfinite(e)):
                if e[0] == -np.inf:
                    low = np.where(np.isfinite(e), e, 0.0)[1:].min()
                    f[0] = low - 1.0 - abs(low)
                if e[-1] == np.inf:
                    top = np.where(np.isfinite(e), e, 0.0)[:-1].max()
                    f[-1] = top + 1.0 + abs(top)
            inner.append(f)
        super().__init__(inner)
        self.edges = given
        self._uniform = [u and bool(np.all(np.isfinite(e))) for u, e in zip(self._uniform, given)]

    def project(self, dims) -> UnboundedGrid:
        """The grid of the coordinates ``dims``."""
        return UnboundedGrid([self.edges[d] for d in dims])

    def cell_centers(self, idx) -> np.ndarray:
        """Centres of bounded cells; ValueError when a cell is unbounded."""
        lo, hi = self.cell_bounds(idx)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("an unbounded cell has no centre")
        return 0.5 * (lo + hi)

    def lattice(self) -> tuple[np.ndarray, np.ndarray]:
        """As the base class; ValueError when an edge is infinite."""
        if not all(np.all(np.isfinite(e)) for e in self.edges):
            raise ValueError("a partition with infinite edges has no lattice")
        return super().lattice()

    def __repr__(self) -> str:
        return f"UnboundedGrid(shape={self.shape}, lo={self.lo}, hi={self.hi})"
