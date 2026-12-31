"""Partitions at several resolutions (roadmap M3.2): boxes of any size and place, relations
between two partitions, and hierarchies of partitions (layers).

The pieces, all on the partition protocol :class:`ddma.core.Partition`:

- :class:`AdaptiveBoxPartition`: the leaves of a tree of boxes. It starts from a
  :class:`ddma.RectangularPartition` (the roots) and any leaf can be cut again, so cells of
  different sizes live side by side (a non-uniform, non-product partition).
- :class:`BoxPartition`: any list of boxes that fills a box without overlap, also one that no
  sequence of cuts gives (a pinwheel).
- :func:`boxes_to_cells`: the cells that meet each of many boxes, for every partition whose
  cells are boxes; :func:`adjacent_cells`: the cells next to given ones.
- :func:`cell_overlaps` and :func:`refinement_map`: which cells of one partition meet which
  cells of another; when every cell of the first lies in one cell of the second, the first
  refines the second and :func:`refinement_map` gives the coarse cell of each fine cell.
- :class:`PartitionHierarchy`: layers of partitions of the same box, finest first, with the
  maps between layers of the multi-layered abstractions of [hsu2018lazy]
  (the relation :math:`\\hat R_{ll'}` and the under- and over-approximations
  :math:`\\Gamma^{\\downarrow}_{ll'}`, :math:`\\Gamma^{\\uparrow}_{ll'}` of a set of cells).

Cells are half-open boxes as in :class:`ddma.RectangularPartition`: per axis
:math:`[a_i, b_i)`, closed where :math:`b_i` is the upper bound of the partitioned box, so
every point of the box lies in exactly one cell. (The source's cells are closed and it
assigns boundary states by an unspecified deterministic rule; half-open cells are ddma's
choice of that rule. Its overflow cells outside the region of interest are not modelled:
the partitions cover the region only.) A partition whose cells are exactly such
boxes says so with ``cells_are_boxes = True`` (an optional member of the protocol); the
relations between partitions are exact only for those.

Sources: the layered setting (cell sizes :math:`\\eta_l = 2^{l-1}\\underline{\\eta}`, one
abstraction per layer, :math:`\\hat R_{ll'}`, :math:`\\Gamma^{\\downarrow}`,
:math:`\\Gamma^{\\uparrow}`) as stated in [hsu2018lazy] (Sec. 2.2-2.3, eqs. (6), (13), (18));
that paper names [hsu2018multilayered] as the origin of the multi-layered setting (the HSCC
text itself was not checked).
The tree of boxes and the protocol members are a software design (new, no source needed:
they compute sets, they claim no relation between systems).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..geometry.sets import Box
from .rectangular import RectangularPartition

__all__ = [
    "AdaptiveBoxPartition",
    "BoxPartition",
    "PartitionHierarchy",
    "adjacent_cells",
    "boxes_to_cells",
    "cell_overlaps",
    "refinement_map",
]


def _as_cells(cells, n_cells: int) -> np.ndarray:
    """Sorted unique flat indices from an index array or a boolean mask of length n_cells."""
    c = np.asarray(cells)
    if c.dtype == bool:
        if c.shape != (n_cells,):
            raise ValueError(f"a cell mask must have length {n_cells}")
        return np.flatnonzero(c)
    c = np.unique(c.astype(np.intp).reshape(-1))
    if c.size and (c[0] < 0 or c[-1] >= n_cells):
        raise ValueError(f"cell index out of range 0..{n_cells - 1}")
    return c


def _cell_list(q, n_cells: int, unique: bool = False) -> np.ndarray:
    """Flat indices in the caller's order from an index, an index array or a boolean mask;
    out-of-range indices (negative ones too) raise ValueError, and so do repeated ones when
    ``unique``."""
    c = np.asarray(q)
    if c.dtype == bool:
        if c.shape != (n_cells,):
            raise ValueError(f"a cell mask must have length {n_cells}")
        return np.flatnonzero(c)
    c = c.astype(np.intp).reshape(-1)
    if np.any((c < 0) | (c >= n_cells)):
        raise ValueError(f"cell index out of range 0..{n_cells - 1}")
    if unique and np.unique(c).size != c.size:
        raise ValueError("a cell is listed twice")
    return c


def _meets(lo, hi, a, b, top) -> np.ndarray:
    """Per row: whether the half-open box [lo, hi) (closed where hi == top) meets the closed
    box [a, b]."""
    upper = (a < hi) | ((hi >= top) & (a <= hi))
    return np.all((lo <= b) & upper, axis=-1)


def _pair_meets(lo, hi, a, b, open_hi, top, closed) -> np.ndarray:
    """Per row: whether the cell [lo, hi) (closed where hi == top; the closed cell when
    ``closed``) meets the box [a, b] (without its upper end on the axes where ``open_hi``)."""
    if closed:
        return np.all((lo <= b) & (a <= hi), axis=1)
    below = lo <= b if open_hi is None else np.where(open_hi, (lo < b) | (lo <= a), lo <= b)
    return np.all(below & ((a < hi) | ((hi >= top) & (a <= hi))), axis=1)


def _compress(row, cell, n_rows: int, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Compressed rows ``(ptr, idx)``, sorted, of distinct pairs (row, cell)."""
    key = np.sort(row.astype(np.int64) * n_cells + cell)
    row, idx = np.divmod(key, max(n_cells, 1))
    ptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n_rows))])
    return ptr.astype(np.intp), idx.astype(np.intp)


def _descend(tree, row, node, query) -> tuple[np.ndarray, np.ndarray]:
    """``(row, leaf node)`` of the leaves below the nodes ``node`` that meet box ``row`` of
    ``query`` = (a, b, open_hi, top, closed). ``tree`` = (lo, hi, left, right): the box of an
    inner node contains those of its children; ``left`` is -1 at a leaf."""
    lo, hi, left, right = tree
    a, b, open_hi, top, closed = query
    rows, leaves = [], []
    while node.size:
        o = None if open_hi is None else open_hi[row]
        ok = _pair_meets(lo[node], hi[node], a[row], b[row], o, top, closed)
        row, node = row[ok], node[ok]
        leaf = left[node] < 0
        rows.append(row[leaf])
        leaves.append(node[leaf])
        row, node = row[~leaf], node[~leaf]
        row, node = np.concatenate([row, row]), np.concatenate([left[node], right[node]])
    none = np.zeros(0, dtype=np.intp)
    return np.concatenate([none, *rows]), np.concatenate([none, *leaves])


def boxes_to_cells(P, a, b, *, open_hi=None, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The cells of the partition ``P`` that meet each of the boxes ``[a, b]`` (k, n).

    Returns compressed rows ``(ptr, idx)``: box ``i`` meets the cells
    ``idx[ptr[i]:ptr[i + 1]]`` (sorted). ``P``: any partition whose cells are exactly boxes
    (``cells_are_boxes``): a grid, an :class:`AdaptiveBoxPartition`, a :class:`BoxPartition`
    or another one, which is read cell by cell. The answer is exact:

    - default: the half-open cells of the partition (closed at the top of its box);
    - ``open_hi`` (k, n), boolean: axes on which the upper end ``b`` does not belong to the
      box (ignored where ``a == b``);
    - ``closed``: the closed cells, so that a cell that only touches the box counts, as in
      Def. VIII.3 of [reissig2017feedback]. Not together with ``open_hi``.

    A box outside the partitioned box, or with ``a > b`` on some axis, meets no cell."""
    _box_partition(P, "P")
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape != b.shape or a.shape[1] != P.ndim:
        raise ValueError(f"a and b must have the same shape (k, {P.ndim})")
    if np.any(np.isnan(a)) or np.any(np.isnan(b)):
        raise ValueError("a box has a corner that is not a number")
    if open_hi is not None:
        if closed:
            raise ValueError("open_hi and closed exclude each other")
        open_hi = np.broadcast_to(np.asarray(open_hi, bool), a.shape)
    top = np.asarray(P.hi, float)
    rows = np.flatnonzero(np.all(a <= b, axis=1))
    query = (a, b, open_hi, top, closed)
    if isinstance(P, RectangularPartition):
        row, cell = _grid_pairs(P, rows, query)
    elif isinstance(P, (AdaptiveBoxPartition, BoxPartition)):
        row, cell = P._meeting_pairs(rows, query)
    else:
        lo, hi = P.cell_boxes(np.arange(P.n_cells))
        pairs = [(rows[:0], rows[:0])]
        for q in range(P.n_cells):
            o = None if open_hi is None else open_hi[rows]
            r = rows[_pair_meets(lo[q], hi[q], a[rows], b[rows], o, top, closed)]
            pairs.append((r, np.full(r.size, q, dtype=np.intp)))
        row, cell = (np.concatenate(p) for p in zip(*pairs))
    return _compress(row, cell, a.shape[0], P.n_cells)


def _grid_pairs(G, rows, query) -> tuple[np.ndarray, np.ndarray]:
    """``(row, flat cell)``: the pairs of :func:`boxes_to_cells` for a grid ``G``."""
    a, b, open_hi, _, closed = query
    a, b = a[rows], b[rows]
    first, last = np.empty(a.shape, dtype=np.intp), np.empty(a.shape, dtype=np.intp)
    for i, e in enumerate(G.edges):
        if closed:
            first[:, i] = np.searchsorted(e[1:], a[:, i], side="left")
            last[:, i] = np.searchsorted(e[:-1], b[:, i], side="right") - 1
            continue
        at = G.search(i, a[:, i], "right") - 1
        first[:, i] = np.where(a[:, i] == e[-1], e.size - 2, np.maximum(at, 0))
        last[:, i] = np.minimum(G.search(i, b[:, i], "right") - 1, e.size - 2)
        if open_hi is not None:
            up = np.maximum(G.search(i, b[:, i], "left") - 1, at)
            last[:, i] = np.where(open_hi[rows, i], np.minimum(last[:, i], up), last[:, i])
    span = np.maximum(last - first + 1, 0)
    size = np.prod(span, axis=1)
    row = np.repeat(np.arange(rows.size), size)
    off = np.arange(row.size) - np.repeat(np.cumsum(size) - size, size)
    cell, step = np.zeros(row.size, dtype=np.intp), 1
    for i in range(G.ndim - 1, -1, -1):
        off, r = np.divmod(off, span[row, i])
        cell += (first[row, i] + r) * step
        step *= G.shape[i]
    return rows[row], cell


def adjacent_cells(P, cells) -> np.ndarray:
    """Mask of the cells of ``P`` whose closure touches the closure of a cell in ``cells``
    (a mask or indices), without ``cells`` themselves. Corners count. ``P`` as in
    :func:`boxes_to_cells`."""
    c = _as_cells(cells, P.n_cells)
    _, idx = boxes_to_cells(P, *P.cell_boxes(c), closed=True)
    out = np.zeros(P.n_cells, dtype=bool)
    out[idx] = True
    out[c] = False
    return out


def _check_fills(P, name: str):
    """ValueError unless the cells of ``P`` fill its box. The partitions of this module do
    by construction; the cells of others go through the exact check of
    :class:`BoxPartition`."""
    if isinstance(P, (RectangularPartition, AdaptiveBoxPartition, BoxPartition)):
        return
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    try:
        Q = BoxPartition(lo, hi)
    except ValueError as e:
        raise ValueError(f"the cells of {name} do not fill its box: {e}") from None
    if not (np.array_equal(Q.lo, P.lo) and np.array_equal(Q.hi, P.hi)):
        raise ValueError(f"the cells of {name} do not fill its box")


class BoxPartition:
    """A partition of a box into boxes of any size and place, given by their corners
    (roadmap M3.2).

    ``lo``, ``hi`` (K, n) of the constructor: the corners of the cells, in the order in which
    they are numbered. The cells must fill a box without overlap (ValueError otherwise; the
    check is exact, so neighbours must share the very same number as their common face). As
    everywhere in ddma a cell is half-open, closed at the top of the whole box, whose corners
    are the properties :attr:`lo` and :attr:`hi`.

    Any list is allowed, also one that no sequence of cuts gives (five boxes around each
    other like a pinwheel). For cells made by cutting, :class:`AdaptiveBoxPartition` needs no
    list. :meth:`split` cuts cells further and returns an :class:`AdaptiveBoxPartition` whose
    roots are this partition.
    """

    cells_are_boxes = True

    def __init__(self, lo, hi):
        lo = np.atleast_2d(np.array(lo, dtype=float))
        hi = np.atleast_2d(np.array(hi, dtype=float))
        if lo.shape != hi.shape or lo.ndim != 2 or 0 in lo.shape:
            raise ValueError("lo and hi must be arrays of the same shape (cells, coordinates)")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("the corners of the cells must be finite")
        if np.any(lo >= hi):
            bad = int(np.flatnonzero(np.any(lo >= hi, axis=1))[0])
            raise ValueError(f"cell {bad} is empty: it needs lo < hi on every axis")
        self._lo, self._hi = lo, hi
        self._box = lo.min(axis=0), hi.max(axis=0)
        for v in (lo, hi, *self._box):
            v.setflags(write=False)
        self._tree = self._build_tree()
        self._check_tiles()

    def _build_tree(self):
        """A tree of boxes over the cells (nodes 0..K-1 are the cells, the last is the top):
        each node is the hull of its two children, halves of a set of cells sorted by centre."""
        K = self._lo.shape[0]
        mid = 0.5 * self._lo + 0.5 * self._hi
        left, right = np.full((2, 2 * K - 1), -1, dtype=np.intp)
        lo = np.vstack([self._lo, np.empty((K - 1, self.ndim))])
        hi = np.vstack([self._hi, np.empty((K - 1, self.ndim))])
        nxt, stack = 2 * K - 2, []

        def node(c):
            nonlocal nxt
            if c.size == 1:
                return int(c[0])
            v, nxt = nxt, nxt - 1
            lo[v], hi[v] = self._lo[c].min(axis=0), self._hi[c].max(axis=0)
            stack.append((v, c))
            return v

        node(np.arange(K))
        while stack:
            v, c = stack.pop()
            m = mid[c]
            axis = int(np.argmax(m.max(axis=0) - m.min(axis=0)))
            c = c[np.argpartition(m[:, axis], c.size // 2)]
            left[v], right[v] = node(c[: c.size // 2]), node(c[c.size // 2 :])
        return lo, hi, left, right

    def _check_tiles(self):
        """No two cells share a point, and their volumes add up to that of the box. Then they
        fill it: a missed point would leave a small box next to it empty [elementary]."""
        top = self._box[1]
        last = np.where(self._hi >= top, self._hi, np.nextafter(self._hi, -np.inf))
        ptr, idx = boxes_to_cells(self, self._lo, last)
        if ptr[-1] != self.n_cells:
            q = int(np.flatnonzero(np.diff(ptr) != 1)[0])
            other = [int(i) for i in idx[ptr[q] : ptr[q + 1]] if i != q][0]
            raise ValueError(f"cells {q} and {other} overlap")

        def volume(lo, hi):
            out = Fraction(1)
            for x, y in zip(lo.tolist(), hi.tolist()):
                out *= Fraction(y) - Fraction(x)
            return out

        missing = volume(*self._box) - sum(map(volume, self._lo, self._hi))
        if missing != 0:
            raise ValueError(
                f"the cells do not fill the box [{self.lo.tolist()}, {self.hi.tolist()}]: a "
                f"volume of {float(missing):.3g} is missing (common faces must be the same number)"
            )

    # ------------------------------------------------------------------ basic info
    @property
    def ndim(self) -> int:
        """Dimension of the partitioned box."""
        return self._lo.shape[1]

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return self._lo.shape[0]

    @property
    def shape(self) -> tuple[int]:
        """``(n_cells,)``: the cells form one flat axis."""
        return (self.n_cells,)

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the partitioned box."""
        return self._box[0]

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the partitioned box."""
        return self._box[1]

    def same_as(self, other) -> bool:
        """Whether ``other`` is a box partition with the same cells in the same order."""
        return (
            isinstance(other, BoxPartition)
            and np.array_equal(self._lo, other._lo)
            and np.array_equal(self._hi, other._hi)
        )

    def __repr__(self) -> str:
        return f"BoxPartition(n_cells={self.n_cells}, lo={self.lo}, hi={self.hi})"

    def split(self, q, axes=None, at=None) -> AdaptiveBoxPartition:
        """This partition with the cells ``q`` cut (:meth:`AdaptiveBoxPartition.split`)."""
        return AdaptiveBoxPartition(self).split(q, axes=axes, at=at)

    # ------------------------------------------------------------------ protocol
    def contains(self, x) -> np.ndarray:
        """Per row of ``x``: whether it lies in the closed box [lo, hi]."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != self.ndim:
            raise ValueError(f"points have dimension {x.shape[1]}, partition has {self.ndim}")
        return np.all((x >= self.lo) & (x <= self.hi), axis=1)

    covers = contains

    def index_of(self, x) -> np.ndarray:
        """Flat index of the cell that contains each row of ``x`` (N, n); points outside
        [lo, hi] raise ValueError. Protocol :class:`ddma.core.Partition`."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if not np.all(self.contains(x)):
            raise ValueError("some points lie outside the partitioned box")
        return boxes_to_cells(self, x, x)[1]

    def cell(self, q) -> Box:
        """The closure of cell ``q`` as a :class:`ddma.core.Box`."""
        lo, hi = self.cell_boxes([int(q)])
        return Box(lo[0], hi[0])

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners (k, n) of the cells ``q``. Capability
        :class:`ddma.core.BoxCells`; the boxes are the cells' closures."""
        q = _cell_list(q, self.n_cells)
        return self._lo[q], self._hi[q]

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices (sorted) of the cells that meet the box hull of ``S`` (exact for a
        box, a superset for other sets)."""
        if not hasattr(S, "box_hull"):
            raise TypeError("cells_meeting needs a set with a box hull (BoxBounded)")
        h = S.box_hull()
        return boxes_to_cells(self, h.lo, h.hi)[1]

    def _meeting_pairs(self, rows, query):
        """The pairs of :func:`boxes_to_cells`, from the top of the tree."""
        return _descend(self._tree, rows, np.full(rows.size, 2 * self.n_cells - 2), query)

    def to_dict(self) -> dict:
        """Plain-data form: every cell's corners, in cell order."""
        return {
            "type": "box_partition",
            "cell_lo": self._lo.tolist(),
            "cell_hi": self._hi.tolist(),
        }


class AdaptiveBoxPartition:
    """A partition of a box into boxes of different sizes: the leaves of a tree of cuts
    (roadmap M3.2).

    The roots are the cells of a :class:`ddma.RectangularPartition` ``root`` (one root with
    ``RectangularPartition.uniform(lo, hi, 1)``) or of a :class:`BoxPartition`. A cut of a
    box :math:`[a, b)` along axis :math:`i` at :math:`a_i < s < b_i` gives the two boxes with
    :math:`x_i < s` and :math:`x_i \\ge s`. The cells are the leaves, numbered depth first,
    root by root in the root's flat (C) order; cutting a cell renumbers the cells after it
    (use :func:`refinement_map` to relate the old and the new partition).

    Instances are immutable: :meth:`split` returns a new partition. Protocol
    :class:`ddma.core.Partition` with ``covers``, and capability :class:`ddma.core.BoxCells`;
    ``cells_are_boxes`` is True.
    """

    cells_are_boxes = True

    def __init__(self, root):
        if not isinstance(root, (RectangularPartition, BoxPartition)):
            raise TypeError(
                "the roots of an AdaptiveBoxPartition are a RectangularPartition or a BoxPartition"
            )
        lo, hi = root.cell_boxes(np.arange(root.n_cells))
        n0 = root.n_cells
        self._init(
            root,
            lo,
            hi,
            np.full(n0, -1, dtype=np.intp),
            np.zeros(n0),
            np.full(n0, -1, dtype=np.intp),
            np.full(n0, -1, dtype=np.intp),
        )

    @classmethod
    def from_box(cls, lo, hi) -> AdaptiveBoxPartition:
        """The one-cell partition of the box [lo, hi], to be cut with :meth:`split`."""
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        return cls(RectangularPartition.uniform(lo, hi, np.ones(lo.size, dtype=int)))

    def _init(self, root, lo, hi, axis, at, left, right):
        self.root = root
        self._lo, self._hi = lo, hi
        self._axis, self._at, self._left, self._right = axis, at, left, right
        for a in (lo, hi, axis, at, left, right):
            a.setflags(write=False)
        # leaves depth first, root by root
        leaves = []
        for r in range(root.n_cells):
            stack = [r]
            while stack:
                v = stack.pop()
                if axis[v] < 0:
                    leaves.append(v)
                else:
                    stack.append(right[v])
                    stack.append(left[v])
        self._leaf = np.asarray(leaves, dtype=np.intp)
        self._leaf_of = np.full(lo.shape[0], -1, dtype=np.intp)
        self._leaf_of[self._leaf] = np.arange(self._leaf.size)
        self._top = root.hi

    # ------------------------------------------------------------------ basic info
    @property
    def ndim(self) -> int:
        """Dimension of the partitioned box."""
        return self.root.ndim

    @property
    def n_cells(self) -> int:
        """Number of cells (leaves)."""
        return int(self._leaf.size)

    @property
    def shape(self) -> tuple[int]:
        """``(n_cells,)``: the cells form one flat axis."""
        return (self.n_cells,)

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the partitioned box."""
        return self.root.lo

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the partitioned box."""
        return self.root.hi

    def depth(self, q) -> np.ndarray:
        """Number of cuts between the root cell and each cell ``q``."""
        q = _cell_list(q, self.n_cells)
        parent = np.full(self._lo.shape[0], -1, dtype=np.intp)
        inner = self._axis >= 0
        parent[self._left[inner]] = np.flatnonzero(inner)
        parent[self._right[inner]] = np.flatnonzero(inner)
        v = self._leaf[q].copy()
        d = np.zeros(v.size, dtype=np.intp)
        while np.any(parent[v] >= 0):
            up = parent[v] >= 0
            v[up] = parent[v[up]]
            d[up] += 1
        return d

    def root_of(self, q) -> np.ndarray:
        """Flat index in :attr:`root` of the root cell that contains each cell ``q``."""
        return self.root.index_of(self.cell_boxes(q)[0])  # a cell contains its lower corner

    def same_as(self, other) -> bool:
        """Whether ``other`` is an adaptive partition with the same cells in the same order."""
        if not isinstance(other, AdaptiveBoxPartition) or other.n_cells != self.n_cells:
            return False
        rects = [isinstance(P.root, RectangularPartition) for P in (self, other)]
        if rects[0] != rects[1] or not self.root.same_as(other.root):
            return False
        a, b = self.cell_boxes(np.arange(self.n_cells))
        c, d = other.cell_boxes(np.arange(other.n_cells))
        return bool(np.array_equal(a, c) and np.array_equal(b, d))

    def __repr__(self) -> str:
        return f"AdaptiveBoxPartition(n_cells={self.n_cells}, lo={self.lo}, hi={self.hi})"

    # ------------------------------------------------------------------ cutting
    def split(self, q, axes=None, at=None) -> AdaptiveBoxPartition:
        """A new partition in which each cell ``q`` is cut along every axis in ``axes``.

        ``q``: one flat index, an index array or a boolean mask. ``axes``: the axes to cut
        (default all, which halves a cell into :math:`2^n` cells, as one layer of
        [hsu2018lazy] halves the cells of the next coarser layer). ``at``: the cut
        positions, one per axis of ``axes``
        (for one cell) or an array (len(q), len(axes)); default the midpoints. A position
        must lie strictly inside the cell (ValueError otherwise). The new cells of a cut
        cell keep its place in the numbering, in depth-first order.
        """
        q = _cell_list(q, self.n_cells, unique=True)
        axes = np.arange(self.ndim) if axes is None else np.atleast_1d(np.asarray(axes, int))
        if axes.size == 0 or np.any((axes < 0) | (axes >= self.ndim)):
            raise ValueError(f"axes must be in 0..{self.ndim - 1}")
        if np.unique(axes).size != axes.size:
            raise ValueError("an axis may be cut only once per call")
        nodes = self._leaf[q]
        if at is None:
            pos = 0.5 * (self._lo[nodes][:, axes] + self._hi[nodes][:, axes])
        else:
            pos = np.broadcast_to(np.asarray(at, dtype=float), (q.size, axes.size))
        lo, hi = list(self._lo), list(self._hi)
        axis, cut = list(self._axis), list(self._at)
        left, right = list(self._left), list(self._right)
        for k, v in enumerate(nodes):
            frontier = [int(v)]
            for j, i in enumerate(axes):
                s = float(pos[k, j])
                if not np.isfinite(s) or not lo[frontier[0]][i] < s < hi[frontier[0]][i]:
                    raise ValueError(f"cut position {s} is not inside cell {q[k]} on axis {i}")
                nxt = []
                for w in frontier:
                    lhi, rlo = hi[w].copy(), lo[w].copy()
                    lhi[i] = s
                    rlo[i] = s
                    ids = len(lo)
                    lo += [lo[w], rlo]
                    hi += [lhi, hi[w]]
                    axis += [-1, -1]
                    cut += [0.0, 0.0]
                    left += [-1, -1]
                    right += [-1, -1]
                    axis[w], cut[w], left[w], right[w] = int(i), s, ids, ids + 1
                    nxt += [ids, ids + 1]
                frontier = nxt
        new = object.__new__(AdaptiveBoxPartition)
        new._init(
            self.root,
            np.array(lo, dtype=float),
            np.array(hi, dtype=float),
            np.array(axis, dtype=np.intp),
            np.array(cut, dtype=float),
            np.array(left, dtype=np.intp),
            np.array(right, dtype=np.intp),
        )
        return new

    # ------------------------------------------------------------------ protocol
    def covers(self, x) -> np.ndarray:
        """Per row of ``x``: whether it lies in the closed box [lo, hi] (the cells cover it).
        Optional member of :class:`ddma.core.Partition`."""
        return self.root.covers(x)

    contains = covers

    def index_of(self, x) -> np.ndarray:
        """Flat index of the cell that contains each row of ``x`` (N, n); points outside
        [lo, hi] raise ValueError. Protocol :class:`ddma.core.Partition`."""
        Z = np.atleast_2d(np.asarray(x, dtype=float))
        v = self.root.index_of(Z)
        rows = np.arange(Z.shape[0])
        inner = self._axis[v] >= 0
        while np.any(inner):
            r, w = rows[inner], v[inner]
            go_right = Z[r, self._axis[w]] >= self._at[w]
            v[inner] = np.where(go_right, self._right[w], self._left[w])
            inner = self._axis[v] >= 0
        return self._leaf_of[v]

    def cell(self, q) -> Box:
        """The closure of cell ``q`` as a :class:`ddma.core.Box` (the cell is half-open, see
        the module docstring)."""
        lo, hi = self.cell_boxes([int(q)])
        return Box(lo[0], hi[0])

    def cell_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners (k, n) of the cells ``q`` (flat). Capability
        :class:`ddma.core.BoxCells`; the boxes are the cells' closures."""
        v = self._leaf[_cell_list(q, self.n_cells)]
        return self._lo[v].copy(), self._hi[v].copy()

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices (sorted) of the cells that meet the box hull of ``S`` (exact for a
        box, a superset for other sets, as :meth:`ddma.RectangularPartition.cells_meeting`).
        """
        if not hasattr(S, "box_hull"):
            raise TypeError("cells_meeting needs a set with a box hull (BoxBounded)")
        h = S.box_hull()
        a = np.asarray(h.lo, float)
        b = np.asarray(h.hi, float)
        v = self.root.cells_meeting(h)
        found = []
        while v.size:
            v = v[_meets(self._lo[v], self._hi[v], a, b, self._top)]
            leaf = self._axis[v] < 0
            found.append(v[leaf])
            w = v[~leaf]
            v = np.concatenate([self._left[w], self._right[w]])
        out = np.concatenate(found) if found else np.array([], dtype=np.intp)
        return np.sort(self._leaf_of[out])

    def _meeting_pairs(self, rows, query):
        """The pairs of :func:`boxes_to_cells`: the roots met, then down the cuts."""
        if isinstance(self.root, RectangularPartition):
            row, node = _grid_pairs(self.root, rows, query)
        else:
            row, node = self.root._meeting_pairs(rows, query)
        row, node = _descend((self._lo, self._hi, self._left, self._right), row, node, query)
        return row, self._leaf_of[node]

    def to_dict(self) -> dict:
        """Plain-data form: the roots (their edges, or their corners for a
        :class:`BoxPartition`) and every cell's corners, in cell order."""
        lo, hi = self.cell_boxes(np.arange(self.n_cells))
        if isinstance(self.root, RectangularPartition):
            root = {"root_edges": [e.tolist() for e in self.root.edges]}
        else:
            root = {"root": self.root.to_dict()}
        return {
            "type": "adaptive_box_partition",
            **root,
            "cell_lo": lo.tolist(),
            "cell_hi": hi.tolist(),
        }


# ---------------------------------------------------------------------- relations
def _box_partition(P, name: str):
    if not getattr(P, "cells_are_boxes", False) or not hasattr(P, "cell_boxes"):
        raise TypeError(
            f"{name} must be a partition whose cells are exactly boxes "
            "(cells_are_boxes = True, e.g. RectangularPartition, AdaptiveBoxPartition, "
            "BoxPartition)"
        )


def cell_overlaps(A, B) -> tuple[np.ndarray, np.ndarray]:
    """Which cells of partition ``B`` meet each cell of partition ``A``.

    Returns compressed rows ``(ptr, idx)``: the cells of ``B`` that meet cell ``q`` of ``A``
    are ``idx[ptr[q]:ptr[q + 1]]`` (sorted). Both partitions must have cells that are exactly
    half-open boxes (``cells_are_boxes``); the answer is then exact: two cells meet when
    they share a point. For two partitions of the same box this means sharing an interior
    point (cells that only touch do not meet); a cell closed at the upper bound of its own
    box also meets the cells of the other partition that start there.

    With partitions as the quantizers :math:`\\hat Q` of two layers this is the
    relation :math:`\\hat R` of [hsu2018lazy] (eq. (6)): cell
    :math:`\\hat x` of ``B`` is related to cell :math:`\\hat x'` of ``A`` iff some state of
    :math:`\\hat x'` lies in :math:`\\hat x`.
    """
    _box_partition(A, "A")
    _box_partition(B, "B")
    if A.ndim != B.ndim:
        raise ValueError("the partitions have different dimensions")
    lo, hi = A.cell_boxes(np.arange(A.n_cells))
    top = np.asarray(A.hi, float)
    # the cell [lo, hi) meets the cells of B that meet the closed box [lo, hi^-]; where the
    # cell is closed (hi on the upper bound of A), the box [lo, hi]
    b = np.where(hi >= top, hi, np.nextafter(hi, -np.inf))
    return boxes_to_cells(B, lo, b)


def refinement_map(fine, coarse) -> np.ndarray:
    """For a partition ``fine`` that refines ``coarse``: the coarse cell of each fine cell.

    ``fine`` refines ``coarse`` when every fine cell lies in one coarse cell (and both cover
    the same box). Returns an array (fine.n_cells,) of coarse flat indices; raises
    ValueError when a fine cell meets no coarse cell or more than one. Exact for partitions
    whose cells are boxes (:func:`cell_overlaps`).
    """
    ptr, idx = cell_overlaps(fine, coarse)
    counts = np.diff(ptr)
    if np.any(counts != 1):
        bad = int(np.flatnonzero(counts != 1)[0])
        raise ValueError(
            f"not a refinement: fine cell {bad} meets {counts[bad]} coarse cells (needs 1)"
        )
    if not (np.array_equal(fine.lo, coarse.lo) and np.array_equal(fine.hi, coarse.hi)):
        raise ValueError("not a refinement: the partitions cover different boxes")
    return idx.copy()


class PartitionHierarchy:
    """Layers of partitions of one box, finest first, with the maps between layers of the
    multi-layered abstractions of [hsu2018lazy].

    ``layers[k]`` (index ``k = 0`` is the finest) is the source's layer :math:`l = k + 1`.
    Methods take layer indices ``k`` (for the source's :math:`l`) and ``kp`` (for
    :math:`l'`). Every
    layer must cover the same box and have cells that are exactly boxes. Cell sets are index
    arrays or boolean masks; results are sorted index arrays. With :math:`\\hat R_{ll'}` the
    overlap relation of :func:`cell_overlaps` ([hsu2018lazy], eq. (6)):

    - :meth:`related` ``(k, kp, cells)``: :math:`\\hat R_{ll'}(\\Upsilon)`, the cells of
      layer ``k`` that meet a cell of ``cells`` (in layer ``kp``);
    - :meth:`under` (eq. (13)): for ``k <= kp`` (to a finer or the same layer)
      :math:`\\hat R_{ll'}(\\Upsilon)`, else the cells of layer ``k`` all of whose related
      cells of layer ``kp`` lie in ``cells`` (an under-approximation);
    - :meth:`over` (eq. (18)): for ``k <= kp`` the same, else the cells of layer ``k`` with
      some related cell in ``cells`` (an over-approximation).

    The source's layers have cell sizes :math:`\\eta_l = 2^{l-1}\\underline{\\eta}`
    (:meth:`dyadic`); then each layer refines the next (``nested`` is True) and
    :meth:`parent` / :meth:`children` give the cells one layer up or down. Other layers
    (any partitions of the box, nested or not) are allowed; :meth:`under` and :meth:`over`
    are defined from :math:`\\hat R` alone. The source treats only its dyadic layers: on
    layers that are not nested, the map to a finer layer (``k < kp``) is
    :math:`\\hat R_{ll'}(\\Upsilon)`, which covers the set but is not an
    under-approximation of it.
    """

    def __init__(self, layers):
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("a hierarchy needs at least one layer")
        for k, P in enumerate(self.layers):
            _box_partition(P, f"layers[{k}]")
            if P.ndim != self.layers[0].ndim or not (
                np.array_equal(P.lo, self.layers[0].lo) and np.array_equal(P.hi, self.layers[0].hi)
            ):
                raise ValueError(f"layers[{k}] does not cover the box of layers[0]")
            if k and P.n_cells > self.layers[k - 1].n_cells:
                raise ValueError("layers must run finest first (cell counts may not increase)")
        self._rel: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._parent: list[np.ndarray] | None = None
        try:
            self._parent = [
                refinement_map(self.layers[k], self.layers[k + 1])
                for k in range(len(self.layers) - 1)
            ]
        except ValueError:
            self._parent = None
        self.scales = None

    @classmethod
    def dyadic(cls, lo, hi, eta, n_layers: int) -> PartitionHierarchy:
        """The layers of [hsu2018lazy] (Sec. 2.3): uniform grids of [lo, hi] with cell sizes
        :math:`\\eta_l = 2^{l-1}\\eta` for layers :math:`l = 1, \\dots, L` (index ``k = l - 1``).

        As in the source, the box must be a whole number of coarsest cells:
        :math:`(hi - lo) / \\eta_L` an integer per axis (ValueError otherwise). The layers
        are nested. ``scales[k]`` is :math:`2^{k}`, the factor of layer index ``k`` on the
        cell size and, in the source, on the sampling time :math:`\\tau_l`.
        """
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        hi = np.atleast_1d(np.asarray(hi, dtype=float))
        eta = np.broadcast_to(np.asarray(eta, dtype=float), lo.shape)
        n_layers = int(n_layers)
        if n_layers < 1 or np.any(eta <= 0) or np.any(hi <= lo):
            raise ValueError("need n_layers >= 1, eta > 0 and lo < hi")
        coarse = (hi - lo) / (eta * 2.0 ** (n_layers - 1))
        k = np.rint(coarse)
        if np.any(k < 1) or not np.allclose(coarse, k, rtol=1e-9, atol=0):
            raise ValueError("(hi - lo) must be a whole number of coarsest cells eta * 2^(L-1)")
        k = k.astype(int)
        layers = [
            RectangularPartition.uniform(lo, hi, k * 2 ** (n_layers - 1 - j))
            for j in range(n_layers)
        ]
        h = cls(layers)
        h.scales = 2.0 ** np.arange(n_layers)
        return h

    @property
    def n_layers(self) -> int:
        """Number of layers L."""
        return len(self.layers)

    @property
    def nested(self) -> bool:
        """Whether each layer refines the next coarser one (:func:`refinement_map`)."""
        return self._parent is not None

    def _check(self, k: int) -> int:
        k = int(k)
        if not 0 <= k < self.n_layers:
            raise ValueError(f"layer index {k} out of range 0..{self.n_layers - 1}")
        return k

    def relation(self, k: int, kp: int) -> tuple[np.ndarray, np.ndarray]:
        """Compressed rows of :math:`\\hat R_{ll'}`: row ``q`` (a cell of layer ``kp``) lists
        the cells of layer ``k`` that meet it (cached)."""
        key = (self._check(k), self._check(kp))
        if key not in self._rel:
            ptr, idx = cell_overlaps(self.layers[kp], self.layers[k])
            ptr.setflags(write=False)
            idx.setflags(write=False)
            self._rel[key] = (ptr, idx)
        return self._rel[key]

    def related(self, k: int, kp: int, cells) -> np.ndarray:
        """:math:`\\hat R_{ll'}(\\Upsilon)`: cells of layer ``k`` meeting a cell of ``cells``
        (cells of layer ``kp``)."""
        ptr, idx = self.relation(k, kp)
        c = _as_cells(cells, self.layers[kp].n_cells)
        if c.size == 0:
            return np.array([], dtype=np.intp)
        return np.unique(np.concatenate([idx[ptr[q] : ptr[q + 1]] for q in c]))

    def _coarser(self, k: int, kp: int, cells, need_all: bool) -> np.ndarray:
        ptr, idx = self.relation(kp, k)  # row x (layer k) -> cells of layer kp meeting it
        inside = np.zeros(self.layers[kp].n_cells, dtype=bool)
        inside[_as_cells(cells, self.layers[kp].n_cells)] = True
        sizes = np.diff(ptr)
        rows = np.repeat(np.arange(sizes.size), sizes)
        counts = np.bincount(rows, weights=inside[idx], minlength=sizes.size)
        ok = (counts == sizes) & (sizes > 0) if need_all else counts > 0
        return np.flatnonzero(ok)

    def under(self, k: int, kp: int, cells) -> np.ndarray:
        """:math:`\\Gamma^{\\downarrow}_{ll'}(\\Upsilon)` of [hsu2018lazy] (eq. (13)):
        ``cells`` of layer ``kp`` seen from layer ``k``,
        under-approximated."""
        if self._check(k) <= self._check(kp):
            return self.related(k, kp, cells)
        return self._coarser(k, kp, cells, need_all=True)

    def over(self, k: int, kp: int, cells) -> np.ndarray:
        """:math:`\\Gamma^{\\uparrow}_{ll'}(\\Upsilon)` ([hsu2018lazy], eq. (18)): as
        :meth:`under`, but a coarser cell is kept when some related cell is in ``cells``."""
        if self._check(k) <= self._check(kp):
            return self.related(k, kp, cells)
        return self._coarser(k, kp, cells, need_all=False)

    def parent(self, k: int, q) -> np.ndarray:
        """The cell of layer ``k + 1`` that contains each cell ``q`` of layer ``k`` (nested
        hierarchies only)."""
        if not self.nested:
            raise ValueError("parent needs nested layers")
        k = self._check(k)
        if k == self.n_layers - 1:
            raise ValueError("the coarsest layer has no parent layer")
        return self._parent[k][_cell_list(q, self.layers[k].n_cells)]

    def children(self, k: int, q) -> np.ndarray:
        """The cells of layer ``k - 1`` inside the cells ``q`` of layer ``k`` (sorted; nested
        hierarchies only)."""
        if not self.nested:
            raise ValueError("children needs nested layers")
        k = self._check(k)
        if k == 0:
            raise ValueError("the finest layer has no children")
        c = _as_cells(q if np.ndim(q) else [int(q)], self.layers[k].n_cells)
        return np.flatnonzero(np.isin(self._parent[k - 1], c))
