"""Goals on finite runs for grids with tens of thousands of cells.

:func:`~ddma.methods.stochastic_network.trace_bounds` works on a model with a bound for every pair
of cells. With Gaussian noise every cell can be reached from every cell, and 20,000 cells with
seven inputs would need three billion bounds, almost all of them below :math:`10^{-9}`.
:func:`sparse_trace_bounds` answers the same question with a model that keeps the likely moves.
The probability of the others is not thrown away: for the lower bound it counts as failure, for the
upper bound as success (``R-0133``, item 6).

It also joins the cells of a region into one state (``merge``), as `reed2023promises` does for
obstacles and goals. The chance to land anywhere in the region is then bounded once, which is
closer than the sum of the bounds of its cells.

The result holds the bounds and the controller, not an :class:`~ddma.core.Abstraction` record.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite_stochastic import IntervalTransitions
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, FiniteSet
from ..core.goal.ltl import Formula, parse_ltl
from ..core.system.noise import coordinate_range
from ..core.system.stochastic import StochasticSystem
from ..synthesis.finite_traces import prefix_automaton, prefix_probability
from .formula_refinement import aligned_masks

__all__ = ["SparseTraceBounds", "sparse_trace_bounds"]

_INSIDE = "inside_cells"
_DECIDED = 1e-7
_CHUNK = 2000  # pairs of a cell and an input at once


@dataclass(frozen=True, eq=False)
class SparseTraceBounds:
    """What :func:`sparse_trace_bounds` returns. The states are cells first, then the merged
    regions; every array has one entry per state.

    - ``lo``, ``hi``: the boxes of the states;
    - ``lower``: with the controller the goal is met with at least this probability;
    - ``own_upper``: with the controller it is met with at most this one;
    - ``upper``: no controller that knows the cell of the state does better;
    - ``n_moves``: how many moves the last model keeps;
    - ``history``: per round (number of states, volume shares of yes, no and undecided)."""

    lo: np.ndarray
    hi: np.ndarray
    lower: np.ndarray
    own_upper: np.ndarray
    upper: np.ndarray
    n_moves: int
    history: list = field(repr=False)
    _policy: np.ndarray = field(repr=False)
    _letters: list = field(repr=False)
    _automaton: object = field(repr=False)
    _cells: _Cells = field(repr=False)

    @property
    def n_states(self) -> int:
        """Number of cells and merged regions."""
        return len(self.lo)

    def index_of(self, x) -> np.ndarray:
        """The state of each point (rows); -1 outside the grid."""
        return self._cells.index_of(np.atleast_2d(np.asarray(x, float)))

    def classify(self, p: float) -> tuple:
        """``(yes, no)`` masks: the controller succeeds with probability at least ``p``, or with a
        smaller one."""
        return self.lower >= p, self.own_upper < p

    def shares(self, p: float) -> tuple:
        """The shares of the volume that are yes, no and neither."""
        return _shares(self.lo, self.hi, self.lower, self.own_upper, p)

    def simulate(self, step: Callable, x0, rng, steps: int) -> tuple:
        """``(success, runs)`` for runs from the rows of ``x0`` with the controller:
        ``step(x, input number, rng)`` gives the successors of rows with one input each. A run
        ends when the goal is met, when it cannot be met any more, or after ``steps`` steps.
        ``runs`` is (steps + 1, k, n) and repeats the last state of a run that has ended."""
        x = np.array(x0, float, ndmin=2)
        done = self._automaton.n_states - 1
        next_memory = np.array([
            [next(iter(self._automaton.step(s, letter)), None) for s in range(done + 1)]
            for letter in (*self._letters, frozenset())
        ], dtype=object)  # fmt: skip
        next_memory = np.vectorize(lambda e: -1 if e is None else e.dst[0], otypes=[int])(
            next_memory
        )
        s, runs = np.zeros(len(x), int), [x.copy()]
        for t in range(int(steps) + 1):
            q = self.index_of(x)
            use = s.copy()
            alive = (s >= 0) & (s < done)
            s[alive] = next_memory[q[alive], s[alive]]
            alive = (s >= 0) & (s < done)
            if t == steps or not alive.any():
                break
            a = np.maximum(self._policy[q[alive], use[alive]], 0)
            x[alive] = step(x[alive], a, rng)
            runs.append(x.copy())
        return s == done, np.array(runs)


def _shares(lo, hi, lower, upper, p):
    size = np.prod(hi - lo, axis=1)
    size = size / size.sum()
    yes, no = lower >= p, upper < p
    return float(size[yes].sum()), float(size[no].sum()), float(size[~yes & ~no].sum())


class _Cells:
    """Boxes made by halving the cells of a grid, and regions of whole cells kept as one state."""

    def __init__(self, grid: RectangularPartition, regions):
        self.grid = grid
        self.regions_lo = np.array([b.lo for b in regions]).reshape(-1, grid.ndim)
        self.regions_hi = np.array([b.hi for b in regions]).reshape(-1, grid.ndim)
        region = np.full(grid.n_cells, -1)
        for i, b in enumerate(regions):
            mask = aligned_masks(grid, {"region": b})["region"]
            if np.any(region[mask] >= 0):
                raise ValueError("the merged regions overlap")
            region[mask] = i
        self.region_of_root = region
        root = np.flatnonzero(region < 0)
        self._set(*grid.cell_boxes(root), root)

    def _set(self, lo, hi, root):
        order = np.argsort(root, kind="stable")
        self.lo, self.hi, self.root = lo[order], hi[order], root[order]
        self.ptr = np.searchsorted(self.root, np.arange(self.grid.n_cells + 1))
        self.sides, self.side_of = [], np.empty(self.lo.shape, np.intp)
        for i in range(self.grid.ndim):  # the cells share few different intervals
            both, at = np.unique(
                np.stack([self.lo[:, i], self.hi[:, i]], axis=1), axis=0, return_inverse=True
            )
            self.sides.append(both)
            self.side_of[:, i] = at.reshape(-1)

    def split(self, q, axes):
        """Halve the cells ``q`` along one axis each."""
        lo, hi = self.lo[q], self.hi[q]
        r = np.arange(len(q))
        middle = 0.5 * (lo[r, axes] + hi[r, axes])
        a, b = hi.copy(), lo.copy()
        a[r, axes], b[r, axes] = middle, middle
        keep = np.ones(len(self.lo), bool)
        keep[q] = False
        self._set(
            np.vstack([self.lo[keep], lo, b]), np.vstack([self.hi[keep], a, hi]),
            np.concatenate([self.root[keep], self.root[q], self.root[q]]),
        )  # fmt: skip

    def boxes(self):
        return np.vstack([self.lo, self.regions_lo]), np.vstack([self.hi, self.regions_hi])

    def index_of(self, x):
        out = np.full(len(x), -1)
        inside = np.all((x >= self.grid.lo) & (x <= self.grid.hi), axis=1)
        for k in np.flatnonzero(inside):
            root = int(self.grid.index_of(x[k])[0])
            if self.region_of_root[root] >= 0:
                out[k] = len(self.lo) + self.region_of_root[root]
                continue
            at = np.arange(self.ptr[root], self.ptr[root + 1])
            # cells are half-open: on a common side the upper cell has the point
            below_top = (x[k] < self.hi[at]) | (self.hi[at] == self.grid.hi)
            out[k] = at[np.all((self.lo[at] <= x[k]) & below_top, axis=1)][0]
        return out


def _ranges(count):
    """``(row, number within the row)`` for rows with ``count`` entries."""
    row = np.repeat(np.arange(count.size), count)
    return row, np.arange(row.size) - np.repeat(np.cumsum(count) - count, count)


def _rows(system, cells: _Cells, laws, x_lo, x_hi, u, reach, drop):
    """The moves of k pairs: ``(row, state, lower, upper, lost, out_lo, out_hi)``."""
    form, grid, n = system.noise_form, cells.grid, cells.grid.ndim
    m_lo, m_hi = form.nominal_box(x_lo, x_hi, u, u)
    s_lo, s_hi = form.scale_bounds(x_lo, x_hi, u, u)
    if not np.all(s_lo > 0):
        raise ValueError("the noise scale must be positive in every coordinate")
    k, lost = len(x_lo), np.zeros(len(x_lo))
    first, last = np.empty((2, k, n), np.intp)
    tables = []
    for i, law in enumerate(laws):
        e = grid.edges[i]
        row = (m_lo[:, i], m_hi[:, i], s_lo[:, i], s_hi[:, i])
        # how far the noise reaches below and above its nominal value, before scaling
        down, up = law.lower, law.upper
        if hasattr(law, "std"):
            centre = min(max(law.mean, law.lower), law.upper)
            down = max(down, centre - reach * law.std)
            up = min(up, centre + reach * law.std)
        start = row[0] + np.minimum(down * row[2], down * row[3])
        end = row[1] + np.maximum(up * row[2], up * row[3])
        first[:, i] = np.clip(np.searchsorted(e, start, "right") - 1, 0, e.size - 2)
        last[:, i] = np.clip(np.searchsorted(e, end, "left") - 1, 0, e.size - 2)
        last[:, i] = np.maximum(last[:, i], first[:, i])
        # what lies in the grid but beyond the window is lost
        below = coordinate_range(law, e[0], e[first[:, i]], *row)[1]
        above = coordinate_range(law, e[last[:, i] + 1], e[-1], *row)[1]
        lost += np.where(first[:, i] > 0, below, 0) + np.where(last[:, i] < e.size - 2, above, 0)
        side = cells.sides[i]
        near = (side[:, 1] > e[first[:, i].min()]) & (side[:, 0] < e[last[:, i].max() + 1])
        lo, hi = np.zeros((2, k, len(side)))
        lo[:, near], hi[:, near] = coordinate_range(
            law, side[near, 0], side[near, 1], *(v[:, None] for v in row)
        )
        tables.append((lo, hi))
    # the cells of the grid in the window, then the parts they were cut into
    size = last - first + 1
    row, at = _ranges(size.prod(axis=1))
    root = np.zeros(row.size, np.intp)
    stride = 1
    for i in range(n - 1, -1, -1):
        at, j = np.divmod(at, size[row, i])
        root += stride * (first[row, i] + j)
        stride *= grid.shape[i]
    count = cells.ptr[root + 1] - cells.ptr[root]
    which, j = _ranges(count)
    row, state = row[which], cells.ptr[root[which]] + j
    p_lo = p_hi = 1.0
    for i, (lo, hi) in enumerate(tables):
        s = cells.side_of[state, i]
        p_lo, p_hi = p_lo * lo[row, s], p_hi * hi[row, s]
    eps = n * np.finfo(float).eps  # the products are rounded, as in IndependentNoise.box_range
    p_lo, p_hi = p_lo * (1 - eps), np.minimum(p_hi * (1 + eps), 1.0)
    small = p_hi < drop
    lost += np.bincount(row[small], weights=p_hi[small], minlength=k)
    row, state, p_lo, p_hi = (v[~small] for v in (row, state, p_lo, p_hi))
    # regions, and the whole grid for the outside
    a, b = system.law.box_range(
        np.vstack([cells.regions_lo, grid.lo]), np.vstack([cells.regions_hi, grid.hi]),
        m_lo, m_hi, s_lo, s_hi,
    )  # fmt: skip
    r, c = np.nonzero(b[:, :-1])
    row, state = np.concatenate([row, r]), np.concatenate([state, len(cells.lo) + c])
    p_lo, p_hi = np.concatenate([p_lo, a[r, c]]), np.concatenate([p_hi, b[r, c]])
    return row, state, p_lo, p_hi, lost, 1 - b[:, -1], 1 - a[:, -1]


def _model(system, cells: _Cells, inputs, settled, reach, drop) -> IntervalTransitions:
    """The finite model: cells, regions, failure, success. ``settled``: the states whose moves do
    not matter; they and the regions may go to failure or success."""
    K, M, P = len(cells.lo), len(cells.regions_lo), len(inputs)
    fail, won, S = K + M, K + M + 1, K + M + 2
    laws = system.law.components
    open_cells = np.flatnonzero(~settled[:K])
    pair_q, pair_p = np.repeat(open_cells, P), np.tile(np.arange(P), open_cells.size)
    parts, count = [], np.full(S * P, 2, np.int64)
    parts_at = pair_q * P + pair_p
    for at in range(0, pair_q.size, _CHUNK):
        q, p = pair_q[at : at + _CHUNK], pair_p[at : at + _CHUNK]
        row, state, lo, hi, lost, out_lo, out_hi = _rows(
            system, cells, laws, cells.lo[q], cells.hi[q], inputs[p], reach, drop
        )
        k, every = len(q), np.arange(len(q))
        lost = np.minimum(lost * (1 + 1e-9), 1.0)
        row = np.concatenate([row, every, every])
        state = np.concatenate([state, np.full(k, fail), np.full(k, won)])
        lo = np.concatenate([lo, np.clip(out_lo, 0, 1), np.zeros(k)])
        hi = np.concatenate([hi, np.clip(out_hi + lost, 0, 1), lost])
        order = np.lexsort((state, row))
        parts.append((state[order].astype(np.int64), np.minimum(lo, hi)[order], hi[order]))
        count[parts_at[at : at + _CHUNK]] = np.bincount(row, minlength=k)
    ptr = np.append(0, np.cumsum(count))
    idx, lower, upper = np.empty(ptr[-1], np.int64), np.zeros(ptr[-1]), np.ones(ptr[-1])
    rest = np.ones(S * P, bool)
    rest[parts_at] = False
    for j, target in enumerate((fail, won)):
        idx[ptr[:-1][rest] + j] = target
    # failure stays failure: the label does that, whatever comes next
    parts.reverse()
    for at in range(0, pair_q.size, _CHUNK):  # the rows of one block are not next to each other
        k = parts_at[at : at + _CHUNK]
        row, j = _ranges(count[k])
        to = ptr[k][row] + j
        idx[to], lower[to], upper[to] = parts.pop()
    return IntervalTransitions(P, ptr, idx, lower, upper)


def _letters(automaton, names):
    """A letter after which the goal is met in whatever state the automaton is, or ValueError."""
    done = automaton.n_states - 1
    for r in range(len(names) + 1):
        for letter in itertools.combinations(names, r):
            ends = [automaton.step(s, set(letter)) for s in range(done)]
            if all(e and e[0].dst == (done,) for e in ends):
                return frozenset(letter)
    raise ValueError(
        "no single letter meets this goal from every point of a run, so lost probability cannot "
        "be counted as success; use trace_bounds"
    )


def _longest_side(cells: _Cells):
    root = cells.grid.cell_boxes(np.arange(cells.grid.n_cells))
    size = (root[1] - root[0]).mean(axis=0)
    return lambda lo, hi: ((hi - lo) / size).argmax(axis=1)


def sparse_trace_bounds(
    system: StochasticSystem, grid: RectangularPartition, formula, sets: Mapping, *, merge=(),
    rounds: int = 0, per_round: int = 1000, threshold: float = 0.95, score: str = "highest",
    split_axis: Callable | None = None, reach: float = 6.0, drop: float = 1e-10,
    tol: float = 1e-4,
) -> SparseTraceBounds:  # fmt: skip
    """A controller that makes the probability large that some prefix of the run satisfies the LTLf
    ``formula`` while the state stays in the grid, with bounds, as
    :func:`~ddma.methods.stochastic_network.trace_bounds`, for grids with many cells.

    - ``system``: finitely many inputs, and :math:`f_0 + s \\odot \\varsigma` with independent
      coordinates, a positive scale and bounds on boxes;
    - ``sets``: name -> list of boxes that are unions of cells of ``grid``;
    - ``merge``: the names of the sets whose boxes become one state each. Nothing is assumed about
      the moves of a run out of a merged region, so merge a set only if its first visit decides the
      goal, such as an obstacle, or the last region to reach;
    - ``rounds``: how often cells are halved. Each time the ``per_round`` cells that are undecided
      at ``threshold`` and have the highest score are cut: score = (gap between the two bounds) x
      (summed widths of the bounds of the moves out of the cell), the function beta of
      `reed2023promises`, Sec. V. ``score="lowest"`` cuts those with the smallest
      score first, which is what the authors' program does;
    - ``split_axis(lo, hi)``: the axis along which each box is cut
      (default: the longest side in units of the first cells); see
      :func:`ddma.methods.deep_kernel.split_axis` for the rule of the source;
    - ``reach``, ``drop``: a move is kept when it lands within ``reach`` standard deviations of a
      possible mean and has a probability of at least ``drop``. The rest is counted against the
      bound asked for. Smaller models, wider bounds, never wrong ones;
    - ``tol``: see :func:`~ddma.synthesis.finite_traces.prefix_probability`."""
    if not isinstance(system, StochasticSystem) or not isinstance(system.input_space, FiniteSet):
        raise TypeError("give a StochasticSystem with a finite input set")
    if system.noise_form is None or not system.noise_form.has_range:
        raise TypeError("the system must bound its shift and scale on boxes (from_nominal)")
    if getattr(system.law, "components", None) is None or system.noise_form.clip_to is not None:
        raise TypeError("the noise needs independent coordinates and must not be clipped")
    if score not in ("highest", "lowest") or rounds < 0 or per_round < 1:
        raise ValueError("score is 'highest' or 'lowest', rounds >= 0, per_round >= 1")
    if not isinstance(grid, RectangularPartition):
        raise TypeError("grid must be a RectangularPartition")
    f = parse_ltl(formula) if isinstance(formula, str) else formula
    sets = {k: [v] if isinstance(v, Box) else list(v) for k, v in sets.items()}
    if f.atoms() - set(sets) or set(merge) - set(sets) or _INSIDE in sets:
        raise ValueError("every name in formula and merge needs a set")
    automaton = prefix_automaton(Formula.make("and", Formula.make("G", Formula.ap(_INSIDE)), f))
    names, done = automaton.aps, automaton.n_states - 1
    success = _letters(automaton, names)
    cells = _Cells(grid, [b for name in merge for b in sets[name]])
    of_root = aligned_masks(grid, {k: v for k, v in sets.items() if k in names})
    if split_axis is None:
        split_axis = _longest_side(cells)
    region_root = [int(np.flatnonzero(cells.region_of_root == i)[0])
                   for i in range(len(cells.regions_lo))]  # fmt: skip
    for i in range(len(region_root)):
        for name, mask in of_root.items():
            if len(np.unique(mask[cells.region_of_root == i])) > 1:
                raise ValueError(f"the set {name!r} cuts through a merged region")
    inputs = np.asarray(system.input_space.points, float)
    history = []
    for left in range(rounds, -1, -1):
        root = np.concatenate([cells.root, region_root]).astype(int)
        labels = {k: np.append(m[root], [False, k in success]) for k, m in of_root.items()}
        labels[_INSIDE] = np.append(np.ones(root.size, bool), [False, _INSIDE in success])
        labels = {k: labels[k] for k in names}
        table = np.stack(list(labels.values()), axis=1)
        kinds, kind_of = np.unique(table, axis=0, return_inverse=True)
        letters = [frozenset(k for k, on in zip(labels, row) if on) for row in kinds]
        over = np.array([
            all(not e or e[0].dst == (done,) for e in (automaton.step(s, v) for s in range(done)))
            for v in letters
        ])  # fmt: skip
        kind_of = kind_of.reshape(-1)
        model = _model(system, cells, inputs, over[kind_of], reach, drop)
        best = prefix_probability(model, automaton, labels, tol=tol)
        own = prefix_probability(model, automaton, labels, policy=best.policy, tol=tol)
        size = root.size
        lower = best.lower[:size]
        own_upper = np.maximum(np.minimum(own.upper, best.upper)[:size], lower)
        lo, hi = cells.boxes()
        history.append((size, *_shares(lo, hi, lower, own_upper, threshold)))
        if not left:
            break
        ptr, _, a, b = model.table()
        width = np.add.reduceat(b - a, ptr[:-1]).reshape(-1, len(inputs)).sum(axis=1)[:size]
        gap = np.where((lower < threshold) & (own_upper >= threshold), own_upper - lower, 0.0)
        beta = np.where(gap > _DECIDED, gap * width, 0.0)[: len(cells.lo)]
        split = np.flatnonzero(beta > 0)
        if not split.size:
            break
        order = np.argsort(beta[split] if score == "lowest" else -beta[split], kind="stable")
        split = split[order][:per_round]
        cells.split(split, np.asarray(split_axis(cells.lo[split], cells.hi[split]), int))
    return SparseTraceBounds(
        lo, hi, lower, own_upper, np.maximum(best.upper[:size], lower), int(model.table()[1].size),
        history, best.policy[:size], [letters[k] for k in kind_of[:size]], automaton, cells,
    )  # fmt: skip
