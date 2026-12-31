"""Merging symmetric cells and using them to guide reach-avoid synthesis (Sibai, Huriot,
Martin and Arcak, NFM 2024, [sibai2024symmetry], Algs. 3-5).

:mod:`ddma.core.system.symmetry` transports reachable sets between symmetric cells. The source goes
one step further. Seen from a frame attached to the vehicle, every cell has the same start
(or one of few), and only the target and the obstacles move. Two cells whose best input in
that frame is the same are likely to need the same inputs, so they share an entry of a table:

- **relative target** (Alg. 3; :func:`relative_target_points`): the target seen from the
  frames of a cell, and its point nearest to the representative start;
- **merged states** (Alg. 4; :func:`merge_cells`): each cell is mapped to the pair
  :math:`(j, a^*)` of its representative start :math:`j` and the input :math:`a^*` whose
  successor box is nearest to that point among the inputs that are not obstructed; a cell
  whose first :math:`M` inputs are all obstructed is mapped to the avoid state;
- **guided synthesis** (Alg. 5; :func:`guided_reach_avoid`): the reach-avoid fixed point on
  the *grid* abstraction, where the inputs of a cell are tried in the order of the scores
  kept for its merged state (how often each input has worked for cells of the same merged
  state), then in the order of distance to the relative target. Only cells near the last
  winning cells are tried again.

**What is and is not claimed.** The merged states have no transitions of their own: neither
the source nor ddma uses them as an abstraction to synthesise on. They only decide the order
of the inputs. The controller is a reach-avoid controller of the grid abstraction, so its
guarantee is the grid abstraction's, whatever the merging does [elementary]: a cell is added
only when every successor of the chosen input is already winning. If every input is tried,
the winning set equals that of :func:`ddma.reach_avoid`, because both compute the least fixed
point of the same monotone operator and the order of the updates does not matter
([elementary]; the source says the same, end of Sec. 4). With a limit on the inputs
(:math:`M < |P|`) it can be smaller, never larger. What is saved is the number of
(cell, input) pairs examined; most of the saving comes from trying only cells near the last
winning ones, the rest from the order (numbers on the method page).

ddma's reading differs from the authors' code in three places, listed on the method page:
headings are compared modulo :math:`2\\pi`, the neighbourhood of a winning cell is computed
from the abstraction's own successor boxes, and the controller's ``value`` is a proven number
of steps (the source's ``|Path|`` is the synthesis round in which a cell was added).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Citation
from ..core.finite_model.finite import FiniteTransitions, IndexBoxTransitions, as_finite
from ..core.system.symmetry import PlanarRigidSymmetry, SymmetricOracle

__all__ = [
    "MERGED_SOURCE",
    "GuidedSynthesis",
    "MergedCells",
    "OffsetBoxTransitions",
    "guided_reach_avoid",
    "merge_cells",
    "merge_symmetric_cells",
    "rank_inputs",
    "relative_target_points",
    "representative_images",
]

MERGED_SOURCE = Citation("sibai2024symmetry", "Sec. 3 (Algs. 3-4), Sec. 4 (Alg. 5)")

TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------- transitions
class OffsetBoxTransitions(FiniteTransitions):
    """Grid transitions stored once per class of cells: the successors of cell ``q`` with
    multi-index :math:`i(q)` under input ``p`` are the index box :math:`i(q) +
    [\\mathrm{first}, \\mathrm{last}]` with offsets that depend only on the class of ``q``.

    On a uniform grid of a system that is invariant under shifts by whole cells (a vehicle:
    position), every cell with the same heading cell has the same offsets, so a grid with
    117,340 cells and 729 inputs needs 50 x 729 boxes instead of 85 million.

    ``shape``: cells per axis; ``cls`` (\\|Q\\|,): class of each cell; ``first``, ``last``
    (n_classes, \\|P\\|, n): inclusive offsets; ``enabled`` (\\|Q\\|, \\|P\\|): allowed pairs
    (None: all); ``periodic``: axes that wrap around. A pair whose box leaves the grid on
    another axis is disabled, as in :class:`ddma.methods.symbolic.GridAbstraction`."""

    explicit = False

    def __init__(self, shape, cls, first, last, enabled=None, periodic=()):
        self.shape = tuple(int(s) for s in shape)
        n = len(self.shape)
        self.cls = np.asarray(cls, np.intp).ravel()
        self.first = np.array(first, np.int64)  # copies: periodic axes are cut below
        self.last = np.array(last, np.int64)
        self.periodic = tuple(sorted(int(a) for a in periodic))
        if any(not 0 <= a < n for a in self.periodic):
            raise ValueError(f"periodic axes must be in 0..{n - 1}")
        if self.cls.size != int(np.prod(self.shape)):
            raise ValueError("cls must have one entry per cell")
        if self.first.shape != self.last.shape or self.first.ndim != 3 or self.first.shape[2] != n:
            raise ValueError("first and last must be (n_classes, n_inputs, n) offsets")
        if np.any(self.last < self.first):
            raise ValueError("empty offset box (last < first)")
        for a in self.periodic:  # one turn covers every cell of the axis
            self.last[..., a] = np.minimum(
                self.last[..., a], self.first[..., a] + self.shape[a] - 1
            )
        en = np.ones((self.cls.size, self.first.shape[1]), bool)
        if enabled is not None:
            en &= np.asarray(enabled, bool)
        free = [a for a in range(n) if a not in self.periodic]
        sub = np.unravel_index(np.arange(self.cls.size), self.shape)
        for a in free:
            en &= sub[a][:, None] + self.first[self.cls, :, a] >= 0
            en &= sub[a][:, None] + self.last[self.cls, :, a] < self.shape[a]
        self._enabled = en

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.cls.size

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self.first.shape[1]

    @property
    def enabled_mask(self) -> np.ndarray:
        """(\\|Q\\|, \\|P\\|) bool."""
        return self._enabled

    @property
    def enabled_arr(self) -> np.ndarray:
        """Same as :attr:`enabled_mask` (the name used by the index-box form)."""
        return self._enabled

    def finite_transitions(self) -> FiniteTransitions:
        """Itself, so that synthesis accepts it where it accepts an abstraction."""
        return self

    def successors(self, q: int, p: int) -> np.ndarray:
        """:math:`\\Delta(q, p)`, sorted (empty for a disabled pair)."""
        q, p = int(q), int(p)
        if not self._enabled[q, p]:
            return np.zeros(0, np.intp)
        i = np.array(np.unravel_index(q, self.shape))
        lo, hi = i + self.first[self.cls[q], p], i + self.last[self.cls[q], p]
        axes = [np.arange(a, b + 1) % s for a, b, s in zip(lo, hi, self.shape)]
        return np.unique(np.ravel_multi_index(np.meshgrid(*axes, indexing="ij"), self.shape))

    def n_transitions(self) -> int:
        """:math:`\\sum_{q, p} |\\Delta(q, p)|`."""
        k = np.prod(self.last - self.first + 1, axis=-1)
        return int(sum((self._enabled[self.cls == c] @ k[c]).sum() for c in range(len(k))))

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """Rows of ``all_in`` for ``states`` by one summed-area table (periodic axes are
        unrolled over the range the offsets reach)."""
        W = np.asarray(W, bool).ravel()
        if W.size != self.n_states:
            raise ValueError("the mask must have one entry per cell")
        states = np.asarray(states, np.intp).ravel()
        out = np.zeros((states.size, self.n_inputs), bool)
        if not states.size:
            return out
        grid = _Padded(self.shape, self.periodic, self.first, self.last, W)
        table = _summed(~grid.array)
        for s in range(0, states.size, 2048):
            q = states[s : s + 2048]
            i = np.stack(np.unravel_index(q, self.shape), axis=1) + grid.pad
            lo = i[:, None, :] + self.first[self.cls[q]]
            hi = i[:, None, :] + self.last[self.cls[q]] + 1
            en = self._enabled[q]
            lo, hi = lo[en], hi[en]
            good = np.zeros(en.shape, bool)
            good[en] = _box_counts(table, lo, hi) == 0
            out[s : s + 2048] = good
        return out


def _summed(bad: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading zero layer on every axis."""
    t = np.zeros(tuple(s + 1 for s in bad.shape), np.int64)
    t[tuple(slice(1, None) for _ in bad.shape)] = bad
    for a in range(bad.ndim):
        np.cumsum(t, axis=a, out=t)
    return t


def _corners(n: int):
    """Corner choices of a box and their signs in the inclusion-exclusion sum."""
    pick = np.array(np.meshgrid(*[[0, 1]] * n, indexing="ij")).reshape(n, -1).T
    return pick, np.where((n - pick.sum(axis=1)) % 2, -1, 1)


def _corner_index(shape, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices (2^n, k) into a table of ``shape`` for the boxes ``[lo, hi)`` (k, n)."""
    strides = np.cumprod(np.concatenate([[1], np.asarray(shape[:0:-1], np.int64)]))[::-1]
    pick, sign = _corners(lo.shape[-1])
    return np.stack([np.where(c, hi, lo) @ strides for c in pick]), sign


def _box_counts(table, lo, hi) -> np.ndarray:
    idx, sign = _corner_index(table.shape, lo, hi)
    return sign @ table.ravel()[idx]


class _Padded:
    """A mask over the cells, padded so that every offset box of an enabled pair (and the
    hull of all of a class's boxes) can be read as one block: periodic axes are repeated,
    other axes padded with False."""

    def __init__(self, shape, periodic, first, last, W):
        self.shape = np.array(shape)
        self.pad = np.maximum(0, -first.reshape(-1, first.shape[-1]).min(axis=0))
        after = np.maximum(0, last.reshape(-1, last.shape[-1]).max(axis=0))
        width = [(int(a), int(b)) for a, b in zip(self.pad, after)]
        inner = np.arange(W.size).reshape(shape)
        for a in range(len(shape)):
            w = [(0, 0)] * len(shape)
            w[a] = width[a]
            if a in periodic:
                inner = np.pad(inner, w, mode="wrap")
            else:
                inner = np.pad(inner, w, constant_values=-1)
        self.array = np.concatenate([W, [False]])[inner]  # index -1: outside, never winning
        flat = inner.ravel()
        # the places where each cell appears, so that one cell can be updated
        inside = np.flatnonzero(flat >= 0)
        order = inside[np.argsort(flat[inside], kind="stable")]
        self._where = order
        self._ptr = np.concatenate([[0], np.cumsum(np.bincount(flat[inside], minlength=W.size))])

    def places(self, q: int) -> np.ndarray:
        return self._where[self._ptr[q] : self._ptr[q + 1]]


# ----------------------------------------------------------------- the relative target
def _wrap(d):
    """The representative of an angle in :math:`[-\\pi, \\pi)`."""
    return (np.asarray(d) + np.pi) % TWO_PI - np.pi


def _nearest_in_strips(lo, hi, ang, origin):
    """For each row, the point nearest to ``origin`` (k, 2) of the set
    :math:`\\{y : lo_f \\le R(ang_f) y \\le hi_f, f = 1..F\\}` (``lo``, ``hi`` (k, F, 2)): the
    nearest point of a convex polygon is the origin, its projection on an edge line, or a
    vertex [elementary], so these candidates are tested. NaN when the set is empty."""
    k, F = ang.shape
    c, s = np.cos(ang), np.sin(ang)
    N = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], axis=2).reshape(k, 2 * F, 2)
    # N y <= hi and -N y <= -lo: rows (k, 4F, 2), offsets relative to the origin point
    A = np.concatenate([N, -N], axis=1)
    b = np.concatenate([hi.reshape(k, -1), -lo.reshape(k, -1)], axis=1)
    b = b - np.einsum("kfi,ki->kf", A, origin)
    cand = [np.zeros((k, 1, 2)), A * b[..., None]]
    m = A.shape[1]
    i, j = np.triu_indices(m, 1)
    det = A[:, i, 0] * A[:, j, 1] - A[:, i, 1] * A[:, j, 0]
    ok = np.abs(det) > 1e-9
    d = np.where(ok, det, 1.0)
    v = np.stack(
        [
            (b[:, i] * A[:, j, 1] - b[:, j] * A[:, i, 1]) / d,
            (A[:, i, 0] * b[:, j] - A[:, j, 0] * b[:, i]) / d,
        ],
        axis=-1,
    )
    v[~ok] = np.inf
    cand = np.concatenate(cand + [v], axis=1)
    with np.errstate(invalid="ignore"):
        slack = np.einsum("kfi,kci->kcf", A, np.where(np.isfinite(cand), cand, 0.0))
        feasible = (slack <= b[:, None, :] + 1e-9).all(-1) & np.isfinite(cand).all(-1)
    dist = np.where(feasible, (np.where(np.isfinite(cand), cand, 0.0) ** 2).sum(-1), np.inf)
    best = dist.argmin(axis=1)
    row = np.arange(k)
    return np.where(np.isfinite(dist[row, best])[:, None], cand[row, best] + origin, np.nan)


def relative_target_points(symmetry: PlanarRigidSymmetry, lo, hi, target_lo, target_hi):
    """The point of each cell's *relative target* nearest to its representative start
    ([sibai2024symmetry], Alg. 3 line 4 and the first step of Alg. 4 line 9 as described in
    Sec. 3), for rigid motions of the plane.

    The relative target of a cell is :math:`\\bigcap_\\alpha \\phi_\\alpha^{-1}(T)` over the
    parameters :math:`\\alpha` that map the representative onto the cell
    (:meth:`~ddma.core.system.symmetry.PlanarRigidSymmetry.representative`). The turn is taken at
    the two end headings of the range, as in the source; the result only orders inputs, so
    nothing rests on it. When that set is empty (a target too small for the cell), the
    middle of the target seen from the cell is used on the axes where the target is narrower
    than the cell, and from the cell's middle heading if that is still empty [ddma's
    choice].

    ``lo``, ``hi`` (k, n): the cells; ``target_lo``, ``target_hi`` (n,): the target box
    (infinite ends: any value). Returns ``(points (k, n), empty (k,))``; ``empty`` marks
    the rows that used the fallback. The heading is the one nearest to the representative's,
    modulo :math:`2\\pi`."""
    if not isinstance(symmetry, PlanarRigidSymmetry):
        raise TypeError("relative targets are implemented for PlanarRigidSymmetry only")
    tl, th = np.asarray(target_lo, float), np.asarray(target_hi, float)
    rlo, rhi, a_lo, a_hi = symmetry.representative(lo, hi)
    start = (rlo + rhi) / 2
    pos, head = symmetry.pos, symmetry.head
    out = start.copy()
    big = 1e6 * (1.0 + np.abs(np.concatenate([a_lo[:, :2], a_hi[:, :2]])).max(initial=0.0))
    tl2, th2 = np.maximum(tl[pos], -big), np.minimum(th[pos], big)
    empty = np.zeros(len(out), bool)
    for s in range(0, len(out), 20_000):
        r = slice(s, s + 20_000)
        ang = np.stack([a_lo[r, 2], a_hi[r, 2]], axis=1)
        L, H = tl2 - a_lo[r, :2], th2 - a_hi[r, :2]
        mid = (tl2 + th2) / 2 - (a_lo[r, :2] + a_hi[r, :2]) / 2
        narrow = L > H
        L, H = np.where(narrow, mid, L), np.where(narrow, mid, H)
        p = _nearest_in_strips(np.stack([L, L], 1), np.stack([H, H], 1), ang, start[r][:, pos])
        bad = np.isnan(p[:, 0])
        if bad.any():
            p[bad] = _nearest_in_strips(
                L[bad][:, None], H[bad][:, None], ang[bad].mean(1, keepdims=True),
                start[r][bad][:, pos],
            )  # fmt: skip
        empty[r] = bad | narrow.any(axis=1)
        out[np.arange(len(out))[r][:, None], pos[None, :]] = p
    if np.isfinite(tl[head]) and np.isfinite(th[head]) and th[head] - tl[head] < TWO_PI:
        a, b = tl[head] - a_lo[:, 2], th[head] - a_hi[:, 2]
        m, r = (a + b) / 2, np.maximum((b - a) / 2, 0.0)
        d = _wrap(m - start[:, head])  # the middle of the range, seen from the start
        out[:, head] = start[:, head] + np.sign(d) * np.maximum(np.abs(d) - r, 0.0)
    for a in range(len(tl)):
        if a != head and a not in pos:
            out[:, a] = np.clip(start[:, a], tl[a], th[a])
    return out, empty


def representative_images(oracle: SymmetricOracle, lo, hi, inputs):
    """``(j, box_lo, box_hi)``: the representative start of each cell (index ``j``) and the
    successor boxes of every representative under every input, (J, p, n) in the
    representative's own frame: the source's table ``ReachDict`` (Alg. 2). ``inputs``: (p, m)
    or (p,) for scalar inputs. The representatives are asked from ``oracle`` itself, which
    keeps the boxes it has already computed. A union of boxes is replaced by its hull (it
    only orders inputs)."""
    rlo, rhi, _, _ = oracle.symmetry.representative(lo, hi)
    key = np.round(np.concatenate([rlo, rhi], axis=1), oracle.decimals)
    _, first, j = np.unique(key, axis=0, return_index=True, return_inverse=True)
    u = np.asarray(inputs, float)
    u = u[:, None] if u.ndim == 1 else u
    p, n = len(u), rlo.shape[1]
    ylo, yhi = oracle.box_image(
        np.repeat(rlo[first], p, axis=0), np.repeat(rhi[first], p, axis=0),
        np.tile(u, (len(first), 1)),
    )  # fmt: skip
    ylo, yhi = np.asarray(ylo, float), np.asarray(yhi, float)
    if ylo.ndim == 3:
        ylo, yhi = ylo.min(axis=0), yhi.max(axis=0)
    return j.ravel(), ylo.reshape(-1, p, n), yhi.reshape(-1, p, n)


def rank_inputs(points, j, box_lo, box_hi, heading_axis=None) -> np.ndarray:
    """(k, p): for each cell, the inputs ordered by the Euclidean distance from its relative
    target point to their successor boxes ``box_lo[j], box_hi[j]`` ([sibai2024symmetry],
    Alg. 4 line 9). ``heading_axis``: compared modulo :math:`2\\pi`. Distances equal up to
    1e-9 keep the order of the input list."""
    points, j = np.asarray(points, float), np.asarray(j, np.intp)
    p = box_lo.shape[1]
    out = np.empty((len(points), p), np.int32)
    for s in range(0, len(points), 4096):
        r = slice(s, s + 4096)
        lo, hi = box_lo[j[r]], box_hi[j[r]]
        d = np.abs(points[r][:, None, :] - (lo + hi) / 2)
        if heading_axis is not None:
            d[..., heading_axis] = np.abs(_wrap(d[..., heading_axis]))
        d = np.maximum(d - (hi - lo) / 2, 0.0)
        out[r] = np.argsort(np.round(np.sqrt((d**2).sum(-1)), 9), axis=1, kind="stable")
    return out


# ------------------------------------------------------------------------------ merging
@dataclass
class MergedCells:
    """The merged states of [sibai2024symmetry], Alg. 4, and the map from cells to them.

    - ``label`` (\\|Q\\|,): index into ``states``; :attr:`AVOID` for cells that meet the
      avoid set or whose tried inputs are all obstructed; :attr:`REACH` for target cells;
    - ``states`` (m, 2): the pairs :math:`(j, a^*)`;
    - ``blocked`` (\\|Q\\|,): the cells mapped to the avoid state because of their inputs
      (the source's #CAO, line 14);
    - ``order`` (\\|Q\\|, k) or None: the inputs of each cell in the order they are tried
      (None: the order of the input list); ``first`` (\\|Q\\|,): the place of :math:`a^*`
      in that order (-1 where there is none).
    """

    AVOID = -1
    REACH = -2

    label: np.ndarray
    states: np.ndarray
    blocked: np.ndarray
    first: np.ndarray
    order: np.ndarray | None = None

    @property
    def n_merged(self) -> int:
        """Number of pairs :math:`(j, a^*)`. The source's Table 1 counts one more, the avoid
        state."""
        return len(self.states)

    def cells_per_state(self) -> np.ndarray:
        """Number of cells mapped to each merged state."""
        return np.bincount(self.label[self.label >= 0], minlength=self.n_merged)


def merge_cells(usable, target, avoid, *, start=None, order=None, limit=None) -> MergedCells:
    """Map every cell to the avoid state, the reach state or a merged state :math:`(j, a^*)`
    ([sibai2024symmetry], Alg. 4).

    ``usable`` (\\|Q\\|, \\|P\\|): the inputs that are not obstructed (line 10); ``target``,
    ``avoid`` (\\|Q\\|,): cells inside the target and cells that meet the avoid set (avoid
    wins); ``start`` (\\|Q\\|,): the representative start :math:`j` of each cell (default 0
    for all); ``order`` (\\|Q\\|, k): the inputs from nearest to farthest
    (:func:`rank_inputs`; default: the input list as it is, the source's Strategies 3 and 6);
    ``limit``: the source's :math:`M`, how many inputs are tried (default all)."""
    usable = np.asarray(usable, bool)
    n_q, n_p = usable.shape
    avoid = np.asarray(avoid, bool).ravel()
    target = np.asarray(target, bool).ravel() & ~avoid
    start = np.zeros(n_q, np.intp) if start is None else np.asarray(start, np.intp).ravel()
    M = n_p if limit is None else int(limit)
    if M < 1:
        raise ValueError("limit must be at least 1")
    if order is None:
        seen = usable[:, :M]
    else:
        order = np.asarray(order)
        seen = np.take_along_axis(usable, order[:, :M], axis=1)
    has = seen.any(axis=1)
    first = np.where(has, seen.argmax(axis=1), -1)
    active = ~target & ~avoid
    free = active & has
    a = first[free] if order is None else order[free, first[free]]
    pairs = np.stack([start[free], a], axis=1).astype(np.intp)
    states, inv = np.unique(pairs, axis=0, return_inverse=True)
    label = np.full(n_q, MergedCells.AVOID, np.intp)
    label[target] = MergedCells.REACH
    label[free] = inv.ravel()
    return MergedCells(label, states, active & ~has, np.where(free, first, -1), order)


def merge_symmetric_cells(
    oracle: SymmetricOracle,
    abstraction,
    target,
    avoid,
    target_box,
    *,
    inputs=None,
    nearest: bool = True,
    limit=None,
) -> MergedCells:
    """The merged states of a grid abstraction built from ``oracle``
    (:func:`ddma.core.bound.oracles.build_oracle_abstraction`): :func:`representative_images`,
    :func:`relative_target_points`, :func:`rank_inputs` and :func:`merge_cells` in one call.

    ``target``, ``avoid``: cell masks; ``target_box``: ``(lo, hi)`` of the target. An input
    is obstructed when the pair is disabled or a successor cell meets the avoid set (the
    grid abstraction knows the successors at the sampling instants; disable pairs whose
    reachable tube meets the avoid set beforehand to include the times between them).
    ``nearest=False``: the inputs in the order of the list, without the relative target."""
    T = as_finite(abstraction)
    lo, hi = abstraction.X.cell_boxes(np.arange(T.n_states))
    u = abstraction.U.centers() if inputs is None else inputs
    avoid = np.asarray(avoid, bool).ravel()
    usable = T.all_in(~avoid)
    j, blo, bhi = representative_images(oracle, lo, hi, u)
    if blo.shape[1] != T.n_inputs:
        raise ValueError(f"{blo.shape[1]} inputs given, the abstraction has {T.n_inputs}")
    order = None
    if nearest:
        pts, _ = relative_target_points(oracle.symmetry, lo, hi, *target_box)
        order = rank_inputs(pts, j, blo, bhi, oracle.symmetry.head)
    return merge_cells(usable, target, avoid, start=j, order=order, limit=limit)


# --------------------------------------------------------------------------- synthesis
class _Tester:
    """Tests all inputs of one cell against a growing winning set (index-box forms: a
    summed-area table of the block around the cell; other forms: ``None``)."""

    def __init__(self, T, won):
        self.T = T
        self.won = won
        self.en = np.asarray(T.enabled_mask, bool)
        self.kind = "list"
        if isinstance(T, OffsetBoxTransitions):
            self.kind = "offset"
            first, last = T.first, T.last
            self.pad = _Padded(T.shape, T.periodic, first, last, won)
            self.grid = self.pad.array
            self.sub = np.stack(np.unravel_index(np.arange(T.n_states), T.shape), 1) + self.pad.pad
            self.lo, self.hi = first.min(axis=1), last.max(axis=1)
            self.idx = [
                _corner_index(self.hi[c] - self.lo[c] + 2, first[c] - self.lo[c],
                              last[c] - self.lo[c] + 1)
                for c in range(len(first))
            ]  # fmt: skip
        elif isinstance(T, IndexBoxTransitions) and T.parts_first is None:
            self.kind = "box"
            self.grid = won.reshape(T.shape)

    def add(self, q: int):
        self.won[q] = True
        if self.kind == "offset":
            self.grid.ravel()[self.pad.places(q)] = True

    def good(self, q: int):
        """(\\|P\\|,) bool: enabled and every successor winning (index-box forms)."""
        en = self.en[q]
        if self.kind == "offset":
            c = self.T.cls[q]
            lo, hi = self.sub[q] + self.lo[c], self.sub[q] + self.hi[c] + 1
            block = self.grid[tuple(slice(a, b) for a, b in zip(lo, hi))]
            idx, sign = self.idx[c]
        else:
            first, last = self.T.first[q], self.T.last[q]
            if not en.any():
                return en
            lo = first[en].min(axis=0)
            hi = last[en].max(axis=0) + 1
            block = self.grid[tuple(slice(a, b) for a, b in zip(lo, hi))]
            f = np.where(en[:, None], first - lo, 0).astype(np.int64)
            la = np.where(en[:, None], last - lo + 1, 0).astype(np.int64)
            idx, sign = _corner_index(np.array(block.shape) + 1, f, la)
        if not block.any():
            return np.zeros(en.shape, bool)
        return en & (sign @ _summed(~block).ravel()[idx] == 0)

    def ok(self, q: int, p: int) -> bool:
        """One pair (forms without index boxes)."""
        if not self.en[q, p]:
            return False
        return bool(self.won[self.T.successors(q, p)].all())

    def successors_max(self, value, q: int, p: int) -> float:
        return float(value[self.T.successors(q, p)].max())

    def hull_offsets(self):
        """Per cell, the index box around all its successors (``None``: not an index form)."""
        if self.kind == "offset":
            sub = self.sub - self.pad.pad
            return sub + self.lo[self.T.cls], sub + self.hi[self.T.cls], self.T.periodic
        if self.kind == "box":
            en = self.en[..., None]
            big = np.iinfo(np.int32).max
            lo = np.where(en, self.T.first, big).min(axis=1)
            hi = np.where(en, self.T.last, -1).max(axis=1)
            return lo.astype(np.int64), hi.astype(np.int64), ()
        return None


@dataclass
class GuidedSynthesis:
    """Result of :func:`guided_reach_avoid`.

    - ``controller``: a :class:`ddma.Controller` of the abstraction with one input per
      winning cell; its ``value`` is the largest number of steps to the target under that
      input (proven, see :meth:`ddma.Controller.steps_bound`);
    - ``rounds``: synthesis rounds that added cells; ``round_of`` (\\|Q\\|,): the round in
      which each cell was added (0 for target cells, -1 for cells not winning);
    - ``scores``: per merged state, the list of ``(score, input)`` at the end (the source's
      ``cache``), best first; ``None`` when no merged states were given;
    - ``pairs_examined``: (cell, input) pairs tested until the first that works, counted
      again in every round (the tests made while merging are not included);
      ``cells_examined``: cell visits, counted likewise;
    - ``explored_share``: per round, the cells to try next over the cells not winning
      yet, blocked ones included (the source's Exp is the mean).
    """

    controller: object
    rounds: int
    round_of: np.ndarray
    scores: list | None
    pairs_examined: int
    cells_examined: int
    explored_share: list = field(default_factory=list)

    def score_lengths(self) -> np.ndarray:
        """Number of inputs in each merged state's list."""
        return np.array([len(s) for s in self.scores or []], int)


def guided_reach_avoid(
    abstraction,
    target,
    avoid=None,
    *,
    merged: MergedCells | None = None,
    order=None,
    tries=None,
    extra_random: int = 0,
    near="successors",
    rng=None,
    max_rounds: int = 100_000,
) -> GuidedSynthesis:
    """Reach-avoid synthesis on a grid abstraction with the inputs of each cell tried in a
    learnt order ([sibai2024symmetry], Alg. 5).

    In each round every cell still to try is visited once. Its inputs are tried in this
    order: the inputs that worked for cells with the same merged state, most successful
    first (at the start: :math:`a^*`); then ``order[q]`` (default ``merged.order``, else the
    input list), only its first ``tries[q]`` entries if ``tries`` is given; then
    ``extra_random`` inputs drawn at random from the rest. The first input whose successors
    are all winning is taken, its score goes up by one, and the cell is winning at once, also
    for the cells visited later in the round. A round that adds nothing ends the synthesis.

    ``near``: which cells are tried in the next round: ``"successors"`` (cells whose
    successor boxes reach a new winning cell; the source's idea at the end of Sec. 4, read
    from the boxes of the abstraction), an array of cells per axis (all cells within that
    distance of a new winning cell, on ``periodic`` axes too, as the authors' code does), or
    None (every cell left). ``merged=None``: no scores, the plain algorithm in the given
    order (the source's Strategy 0).

    The winning set equals :func:`ddma.reach_avoid`'s when every input can be tried (module
    text) and ``near`` is ``"successors"``, None, or at least as far as any successor box
    reaches. With ``tries`` or a shorter distance it can be smaller. Forms whose successors
    are not index boxes are accepted; their pairs are then tested one by one."""
    from ..synthesis.controllers import Controller

    T = as_finite(abstraction)
    n_q, n_p = T.n_states, T.n_inputs
    avoid = np.zeros(n_q, bool) if avoid is None else np.asarray(avoid, bool).ravel()
    target = np.asarray(target, bool).ravel()
    if target.size != n_q or avoid.size != n_q:
        raise ValueError("target and avoid must have one entry per state cell")
    if extra_random < 0:
        raise ValueError("extra_random must not be negative")
    rng = np.random.default_rng(rng)
    won = target & ~avoid
    todo = ~won & ~avoid
    label = None
    if merged is not None:
        label = merged.label
        if label.size != n_q:
            raise ValueError("merged was made for another grid")
        if np.any(label[todo] == MergedCells.REACH):
            raise ValueError("merged was made for another target")
        if np.any((label == MergedCells.AVOID) & ~merged.blocked & todo):
            raise ValueError("merged was made for another avoid set")
        todo &= label >= 0
        order = merged.order if order is None else order
        lists = [[(0, int(a))] for a in merged.states[:, 1]]
    if order is not None:
        order = np.asarray(order)
        if order.ndim != 2 or order.shape[0] != n_q:
            raise ValueError("order must have one row per cell")
    tries = None if tries is None else np.broadcast_to(np.asarray(tries, int), (n_q,))
    listed = np.arange(n_p)
    test = _Tester(T, won)
    todo &= test.en.any(axis=1)
    hulls = test.hull_offsets() if near is not None else None
    left = int((~won & ~avoid).sum())
    value = np.where(won, 0.0, np.inf)
    round_of = np.where(won, 0, -1)
    choice = np.full(n_q, -1, np.intp)
    share, pairs, visits, rounds = [], 0, 0, 0
    cells = np.flatnonzero(todo)
    mark = np.zeros(n_p, bool)
    for _ in range(max_rounds):
        new = []
        for q in cells:
            visits += 1
            known = [a for _, a in lists[label[q]]] if label is not None else []
            row = listed if order is None else order[q]
            if tries is not None:
                row = row[: tries[q]]
            if known:
                mark[known] = True
                row = row[~mark[row]]
                mark[known] = False
            if test.kind == "list":
                seq = _with_random(known, row, extra_random, n_p, rng)
                hit = next((i for i, p in enumerate(seq) if test.ok(q, p)), -1)
            else:
                good = test.good(q)
                if not good.any():  # nothing works: every input of the sequence is tested
                    pairs += min(len(known) + len(row) + extra_random, n_p)
                    continue
                seq = _with_random(known, row, extra_random, n_p, rng)
                g = good[seq]
                hit = int(g.argmax()) if g.any() else -1
            if hit < 0:
                pairs += len(seq)
                continue
            pairs += hit + 1
            a = int(seq[hit])
            value[q] = 1.0 + test.successors_max(value, q, a)
            test.add(q)
            choice[q] = a
            new.append(q)
            if label is not None:
                _score(lists[label[q]], a, hit if hit < len(known) else -1)
        if not new:
            break
        rounds += 1
        new = np.array(new)
        round_of[new] = rounds
        todo[new] = False
        left -= len(new)
        nxt = todo
        if near is not None:
            nxt = todo & _near(T, new, near, hulls)
        share.append(float(nxt.sum()) / left if left else 1.0)
        cells = np.flatnonzero(nxt)
    else:
        raise RuntimeError(f"guided synthesis did not finish in {max_rounds} rounds")
    allowed = np.zeros((n_q, n_p), bool)
    w = np.flatnonzero(choice >= 0)
    allowed[w, choice[w]] = True
    ctrl = Controller(abstraction, allowed, won.copy(), value)
    return GuidedSynthesis(
        ctrl, rounds, round_of, lists if label is not None else None, pairs, visits, share
    )


def _with_random(known, row, k, n_p, rng):
    seq = np.concatenate([np.asarray(known, np.intp), np.asarray(row, np.intp)])
    if k:
        rest = np.setdiff1d(np.arange(n_p), seq)
        seq = np.concatenate([seq, rng.choice(rest, size=min(k, rest.size), replace=False)])
    return seq


def _score(entries, a, at):
    """Raise the score of ``a`` (place ``at`` in the list, -1: not there) and keep the list
    sorted, a raised entry after the ones with an equal score."""
    s = entries.pop(at)[0] + 1 if at >= 0 else 1
    i = len(entries)
    while i > 0 and entries[i - 1][0] < s:
        i -= 1
    entries.insert(i, (s, a))


def _near(T, new, near, hulls):
    """Cells with a successor box hull that meets ``new`` (or within ``near`` cells)."""
    n_q = T.n_states
    if isinstance(near, str):
        if near != "successors":
            raise ValueError('near must be "successors", an array of cell counts or None')
        if hulls is None:
            return np.ones(n_q, bool)
        lo, hi, periodic = hulls
        shape = T.shape
    else:
        shape = getattr(T, "shape", None)
        if shape is None:
            raise ValueError("cell distances need transitions on a grid")
        r = np.broadcast_to(np.asarray(near, int), (len(shape),))
        sub = np.stack(np.unravel_index(np.arange(n_q), shape), axis=1)
        lo, hi, periodic = sub - r, sub + r, getattr(T, "periodic", ())
    grid = np.zeros(n_q, bool)
    grid[new] = True
    grid = grid.reshape(shape)
    lo, hi = lo.copy(), hi.copy()
    for a, s in enumerate(shape):
        if a in periodic:
            hi[:, a] = np.minimum(hi[:, a] - lo[:, a], s - 1)
            lo[:, a] %= s
            hi[:, a] += lo[:, a]
            grid = np.concatenate([grid, grid], axis=a)
        else:
            lo[:, a] = np.clip(lo[:, a], 0, s)
            hi[:, a] = np.clip(hi[:, a], -1, s - 1)
    some = (hi >= lo).all(axis=1)
    out = np.zeros(n_q, bool)
    out[some] = _box_counts(_summed(grid), lo[some], hi[some] + 1) > 0
    return out
