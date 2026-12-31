"""Finite models of a random system that keep only a tube around a learned controller (Nazeri,
Badings, Katoen, Trimpe, Soudjani, Schmuck and Abate 2026, [nazeri2026learning]).

The system is :math:`x^+ = f(x, u) + \\varsigma` with known :math:`f` and independent noise with a
known law. A grid on all states and inputs grows exponentially with their number. The idea of the
source: train a controller first, in any way and without any guarantee (the *guide*), and build
the finite model only near the states it visits and the inputs it picks.

1. Simulate the guide and note the visited cells; add all cells within ``margin`` cells of them.
   These are the *active* cells. In each, keep the ``n_inputs`` grid inputs nearest to what the
   guide picks at the centre (:func:`guided_tube`).
2. Build the model on this tube. Everything outside the tube is one abstract state, from which
   nothing is known (:func:`guided_abstraction`).
3. Compute the controller with the largest guaranteed probability of reaching the target while
   avoiding the unsafe set, without a time limit (:func:`guided_reach_avoid`).

The result is proven for every tube, so a bad guide costs probability but never correctness
(Thm. 1 and Sect. 4.1 of the source), and a larger tube is never worse (Thm. 2).

The finite model has *set-valued* probabilities ([gracia2025beyond], Def. 6): the noise is cut
into boxes :math:`W_j` with probabilities :math:`\\mu(W_j)`, and for each of them the next
state lies in some cell that meets the box around :math:`f(X_q, u) + W_j`, eqs. (5), (6) of the
source. :class:`BoxNoiseTransitions` stores the box around :math:`f(X_q, u)` only and finds the
cells when they are needed, because lists of cells do not fit into memory.

**Read before use** (theory page ``R-0139``):

1. *The controller.* If one takes, in the end, the input with the best value in each cell, that
   controller can be much worse than the number, even 0, when two inputs tie (the source says so in
   footnote 2). ddma keeps for each cell the input that last *raised* the value; its probability
   is at least the number (item 3, after [chatterjee2013strategy], Sec. 4.2).
2. *The upper number* bounds what this finite model can prove, not what a controller of the system
   can reach.
3. *Boxes that end on an edge.* Cells hold their lower edges, not the upper ones. A box that ends
   exactly on the lower edge of a cell counts as meeting that cell, unless noise makes this
   impossible or ``open_axes`` says that the end is never taken. When inputs move a state by whole
   cells, this can decide whether anything is proven (item 5).
4. *Rounding.* Probabilities are rounded in the safe direction. The boxes around :math:`f` are not:
   an end, or a state, within 1e-9 of a cell width of an edge is read as on the edge.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite import _use_cpp
from ..core.finite_model.finite_stochastic import SetValuedTransitions, StochasticTransitions
from ..core.finite_model.random_abstraction import (
    KIND,
    FiniteStochasticSystem,
    RefinedPolicy,
    _ask_probability,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import FiniteSet, IndexSet
from ..core.goal.labels import box_tests
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds, ValueBounds
from ..core.relation.relations import Equal, Precision, Relation
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import with_output

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "BoxNoiseTransitions",
    "GuidedBounds",
    "Tube",
    "TubeInputs",
    "TubeState",
    "full_tube",
    "guided_abstraction",
    "guided_reach_avoid",
    "guided_tube",
    "inflate_cells",
    "nearest_inputs",
    "tube_masks",
    "visited_cells",
]

NAZERI = "nazeri2026learning"
GRACIA = "gracia2025beyond"
RESULT = "R-0139"

#: ends of boxes this close to an edge (in cells) are read as on the edge
SNAP = 1e-9
#: how often the inputs just chosen are used again before all inputs are tried
_REPEATS = 5
#: members that :meth:`BoxNoiseTransitions.explicit` may list
_LIMIT = 100_000_000


# ------------------------------------------------------------------ the tube
@dataclass(frozen=True, eq=False)
class Tube:
    """The part of a grid that the finite model keeps.

    - ``grid``: a uniform :class:`~ddma.core.RectangularPartition` of the states;
    - ``cells`` (K,): the numbers of the active cells in the grid, increasing;
    - ``points`` (M, m): the grid inputs;
    - ``choices`` (K, k): for each active cell the numbers of its inputs in ``points``. Input
      ``p`` of the finite model is ``points[choices[q, p]]`` in the active cell ``q``;
    - ``periodic``: the axes on which the grid wraps, such as an angle on
      :math:`[-\\pi, \\pi]`. A state is then read modulo the length of the grid on that axis."""

    grid: RectangularPartition
    cells: np.ndarray
    points: np.ndarray
    choices: np.ndarray
    periodic: tuple = ()

    def __post_init__(self):
        first, width = _lattice(self.grid)
        for e, a, w in zip(self.grid.edges, first, width):
            if np.any(np.abs(e - (a + w * np.arange(e.size))) > SNAP * w):
                raise ValueError(
                    "the grid must be uniform, with cells of one size also at its border "
                    "(up to 1e-9 of a cell)"
                )
        cells = np.asarray(self.cells, np.int64)
        points = np.atleast_2d(np.asarray(self.points, float))
        choices = np.asarray(self.choices, np.int64)
        if cells.ndim != 1 or not cells.size or np.any(np.diff(cells) <= 0):
            raise ValueError("cells must hold at least one number, increasing")
        if cells[0] < 0 or cells[-1] >= self.grid.n_cells:
            raise ValueError("a cell number is out of range")
        if choices.ndim != 2 or choices.shape[0] != cells.size or choices.shape[1] < 1:
            raise ValueError("choices needs one row of inputs per active cell")
        if choices.min() < 0 or choices.max() >= len(points):
            raise ValueError("an input number is out of range")
        periodic = _axes(self.periodic, self.grid.ndim)
        for name, v in zip(("cells", "points", "choices"), (cells, points, choices)):
            object.__setattr__(self, name, v)
        object.__setattr__(self, "periodic", periodic)

    @property
    def n_cells(self) -> int:
        """Number of active cells; the outside has this number as a state of the model."""
        return int(self.cells.size)

    @property
    def n_pairs(self) -> int:
        """Active cells times inputs per cell."""
        return int(self.choices.size)

    def cell_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """Corners (K, n) of the active cells."""
        return self.grid.cell_boxes(self.cells)

    def state_of(self, x) -> np.ndarray:
        """The abstract state per row of ``x``: the position of its cell in ``cells``, or
        ``n_cells`` outside the tube."""
        q = grid_cells(self.grid, x, self.periodic)
        at = np.minimum(np.searchsorted(self.cells, q), self.n_cells - 1)
        return np.where((q >= 0) & (self.cells[at] == q), at, self.n_cells)


def _axes(axes, n: int) -> tuple:
    out = tuple(sorted({int(i) for i in np.atleast_1d(np.asarray(axes, dtype=int))}))
    if out and (out[0] < 0 or out[-1] >= n):
        raise ValueError("a periodic axis is out of range")
    return out


def _lattice(grid) -> tuple:
    """First edge and cell width per axis; the width is that of the whole axis over its number
    of cells, which hits the last edge up to one rounding."""
    first = np.array([e[0] for e in grid.edges])
    return first, (np.array([e[-1] for e in grid.edges]) - first) / np.asarray(grid.shape)


def grid_cells(grid, x, periodic=()) -> np.ndarray:
    """The number of the grid cell of each row of ``x``, -1 outside the grid. A coordinate within
    1e-9 of a cell width of an edge is read as on the edge, as for the boxes of the model."""
    X = np.atleast_2d(np.asarray(x, float))
    if X.shape[1] != grid.ndim:
        raise ValueError(f"states need {grid.ndim} entries")
    first, width = _lattice(grid)
    n = np.asarray(grid.shape)
    v = (X - first) / width
    ok = np.isfinite(v).all(axis=1)
    at = np.floor(np.where(ok[:, None], v, -1.0) + SNAP)
    for i in range(n.size):
        if i in periodic:
            at[:, i] = np.mod(at[:, i], n[i])
        else:
            at[np.abs(v[:, i] - n[i]) <= SNAP, i] = n[i] - 1
    ok &= np.all((at >= 0) & (at < n), axis=1)
    out = np.full(len(X), -1, np.int64)
    if ok.any():
        out[ok] = np.ravel_multi_index(tuple(at[ok].astype(np.int64).T), grid.shape)
    return out


def full_tube(grid, points, periodic=()) -> Tube:
    """The tube with every cell and every input: the model without a guide (Sect. 3.1 of the
    source)."""
    points = np.atleast_2d(np.asarray(points, float))
    choices = np.broadcast_to(np.arange(len(points)), (grid.n_cells, len(points)))
    return Tube(grid, np.arange(grid.n_cells), points, choices, periodic)


def nearest_inputs(points, u, k: int) -> np.ndarray:
    """For each row of ``u`` the numbers of the ``k`` rows of ``points`` nearest to it, nearest
    first (the first one on ties), after scaling the box around ``points`` to a unit cube
    (Sect. 4 of the source)."""
    points = np.atleast_2d(np.asarray(points, float))
    u = np.atleast_2d(np.asarray(u, float))
    if not 1 <= k <= len(points):
        raise ValueError(f"the number of inputs must lie in 1..{len(points)}")
    size = np.ptp(points, axis=0)
    size = np.where(size > 0, size, 1.0)
    out = np.empty((len(u), k), np.int64)
    for start in range(0, len(u), 100_000):
        at = slice(start, start + 100_000)
        d = (((u[at, None] - points) / size) ** 2).sum(axis=2)
        # rounding must not decide a tie
        out[at] = np.argsort(np.round(d, 12), axis=1, kind="stable")[:, :k]
    return out


def inflate_cells(grid, cells, margin, periodic=()) -> np.ndarray:
    """All cells whose position differs by at most ``margin`` (one number per axis, or one for
    all) from that of one of ``cells``, increasing. On a periodic axis the count goes round;
    the source does not say so, its code does."""
    margin = np.broadcast_to(np.asarray(margin, int), (grid.ndim,))
    if np.any(margin < 0):
        raise ValueError("margin must not be negative")
    periodic = _axes(periodic, grid.ndim)
    near = np.zeros(grid.n_cells, bool)
    near[np.asarray(cells, np.int64)] = True
    near = near.reshape(grid.shape)
    for i, m in enumerate(margin):
        near = np.moveaxis(near, i, 0)
        n, done = near.shape[0], 0
        m = min(int(m), n - 1)
        while done < m:  # widen by 1, 2, 4, ... cells on both sides
            s = min(max(done, 1), m - done)
            wide = near.copy()
            wide[s:] |= near[:-s]
            wide[:-s] |= near[s:]
            if i in periodic:
                wide[:s] |= near[-s:]
                wide[-s:] |= near[:s]
            near, done = wide, done + s
        near = np.moveaxis(near, 0, i)
    return np.flatnonzero(near)


def _centres(grid, cells) -> np.ndarray:
    lo, hi = grid.cell_boxes(cells)
    return 0.5 * (lo + hi)


def visited_cells(
    system, grid, points, guide: Callable, starts, *, steps: int, rng, stop=None, periodic=(),
) -> np.ndarray:  # fmt: skip
    """The cells that simulated runs from the rows of ``starts`` visit, increasing.

    In each step the input is the row of ``points`` nearest to ``guide(centre of the cell)``, as a
    controller of the finite model would act. This follows the code of the authors; the text applies
    the guide at the state itself. A run ends after ``steps`` steps, when it leaves
    the grid, or in a cell of ``stop`` (a mask over the grid cells: target and unsafe cells),
    which still counts as visited."""
    periodic = _axes(periodic, grid.ndim)
    points = np.atleast_2d(np.asarray(points, float))
    x = np.atleast_2d(np.asarray(starts, float))
    seen = np.zeros(grid.n_cells, bool)
    for t in range(int(steps) + 1):
        q = grid_cells(grid, x, periodic)
        x, q = x[q >= 0], q[q >= 0]
        seen[q] = True
        if stop is not None:
            x, q = x[~stop[q]], q[~stop[q]]
        if t == steps or not len(x):
            break
        cells, back = np.unique(q, return_inverse=True)
        u = np.asarray(guide(_centres(grid, cells)), float).reshape(cells.size, -1)
        x = system.sample_step(rng, x, points[nearest_inputs(points, u, 1)[:, 0]][back])
    return np.flatnonzero(seen)


def guided_tube(
    system, grid, points, guide: Callable, starts, *, margin, n_inputs: int, steps: int, rng,
    stop=None, periodic=(),
) -> Tube:  # fmt: skip
    """The tube around a guide (Sect. 4 of the source): the cells :func:`visited_cells` finds,
    widened by ``margin`` cells per axis, and in each the ``n_inputs`` rows of ``points`` nearest to
    ``guide(centre)``.

    ``guide`` maps states (rows) to inputs (rows). It may be anything: a trained network
    (:func:`ddma.methods.policy_training.train_policy`), a formula, a planner."""
    seen = visited_cells(
        system, grid, points, guide, starts, steps=steps, rng=rng, stop=stop, periodic=periodic
    )
    if not seen.size:
        raise ValueError("no run starts inside the grid")
    cells = inflate_cells(grid, seen, margin, periodic)
    choices = np.empty((cells.size, n_inputs), np.int64)
    for start in range(0, cells.size, 200_000):
        at = slice(start, start + 200_000)
        u = np.asarray(guide(_centres(grid, cells[at])), float).reshape(len(cells[at]), -1)
        choices[at] = nearest_inputs(points, u, n_inputs)
    return Tube(grid, cells, points, choices, periodic)


# ------------------------------------------------------------------ the finite model
class BoxNoiseTransitions(StochasticTransitions):
    """Set-valued probabilities on a tube, for next states in a box moved by independent noise.

    Pair ``(q, p)`` has the box ``[lo[k], hi[k]]`` of the next state without noise, with
    ``k = q * n_inputs + p``. The noise of axis ``i`` lies in the interval
    ``[w_lo[i][j], w_hi[i][j]]`` with probability at least ``prob[i][j]``, independently of the
    other axes. For each product of such intervals the next state lies in some cell that meets the
    moved box; cells outside the tube are the last state. With the remaining probability anything
    may happen (the remainder :math:`j_{out}` of the source). From the last state anything may
    happen too.

    Only the boxes are stored. :meth:`mean` finds the cells on the fly with the compiled kernel.
    Everything else, and ``backend="numpy"``, goes through :meth:`explicit`, which lists all cells
    and is meant for small models."""

    def __init__(self, tube: Tube, lo, hi, w_lo, w_hi, prob):
        n, d = tube.n_pairs, tube.grid.ndim
        self.tube = tube
        self._lo, self._hi = (np.ascontiguousarray(a, float) for a in (lo, hi))
        if self._lo.shape != (n, d) or self._hi.shape != (n, d):
            raise ValueError(f"lo and hi must have the shape {(n, d)}")
        if not (np.all(np.isfinite(self._lo)) and np.all(np.isfinite(self._hi))):
            raise ValueError("the boxes must be finite")
        if np.any(self._lo > self._hi):
            raise ValueError("a box needs lo <= hi")
        if not len(w_lo) == len(w_hi) == len(prob) == d:
            raise ValueError("the noise needs one list of intervals per axis")
        self.w_lo, self.w_hi, self.prob = (
            [np.atleast_1d(np.asarray(v, float)) for v in a] for a in (w_lo, w_hi, prob)
        )
        for a, b, p in zip(self.w_lo, self.w_hi, self.prob):
            if not a.shape == b.shape == p.shape or a.ndim != 1 or not a.size:
                raise ValueError("w_lo, w_hi and prob need the same lengths")
            if np.any(a > b) or np.any(p < 0) or p.sum() > 1 + 1e-12:
                raise ValueError("not intervals with probabilities")
        self._explicit = None

    @property
    def n_states(self) -> int:
        """Active cells and the outside."""
        return self.tube.n_cells + 1

    @property
    def n_inputs(self) -> int:
        """Inputs per active cell."""
        return self.tube.choices.shape[1]

    @property
    def enabled_mask(self) -> np.ndarray:
        """Every input in the active cells, the first one outside."""
        mask = np.ones((self.n_states, self.n_inputs), bool)
        mask[-1, 1:] = False
        return mask

    @property
    def remainder(self) -> float:
        """The probability with which anything may happen (rounded up)."""
        kept = np.prod([p.sum() * (1.0 - 1e-14) if p.size > 1 else p[0] for p in self.prob])
        return float(np.clip(1.0 - kept, 0.0, 1.0))

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """Sum over the noise boxes of their probability times the smallest (``highest``: largest)
        value of ``V`` on the cells that the next state may hit."""
        V = self._values(V)
        if not _use_cpp(backend):
            return self.explicit().mean(V, highest, pairs, backend)
        n = self.tube.n_pairs
        if pairs is None:
            pairs = np.arange(n + 1)
        else:
            pairs = np.asarray(pairs, np.int64).ravel()
            if pairs.size and (pairs.min() < 0 or pairs.max() > n):
                raise ValueError("a pair is not enabled")
        anywhere = V.max() if highest else V.min()
        G = np.full(self.tube.grid.n_cells, V[-1])
        G[self.tube.cells] = V[:-1]
        origin, width = _lattice(self.tube.grid)
        wraps = np.zeros(origin.size, np.uint8)
        wraps[list(self.tube.periodic)] = 1
        out = np.full(pairs.size, float(anywhere))
        at = np.flatnonzero(pairs < n)
        out[at] = self.remainder * anywhere + _core.mean_box_noise(
            self._lo, self._hi, pairs[at], G, float(V[-1]), bool(highest), origin, width,
            np.asarray(self.tube.grid.shape, np.int64), wraps,
            np.cumsum([0, *map(len, self.prob)]), *map(np.concatenate,
            (self.w_lo, self.w_hi, self.prob)), SNAP,
        )  # fmt: skip
        return out

    # -------------------------------------------------------------- which values matter where
    def _reach(self) -> tuple:
        """Per active cell the first and the last grid cell per axis that any input and any noise
        interval can hit (a box of cells around them; on a periodic axis ``last`` may pass the
        end of the grid)."""
        origin, width = _lattice(self.tube.grid)
        shape, K = np.asarray(self.tube.grid.shape), self.tube.n_cells
        first, last = np.empty((2, K, shape.size), np.int64)
        for i, n in enumerate(shape):
            a = self._lo[:, i].reshape(K, -1).min(axis=1) + self.w_lo[i].min()
            b = self._hi[:, i].reshape(K, -1).max(axis=1) + self.w_hi[i].max()
            f = np.floor((a - origin[i]) / width[i] + SNAP)
            e = np.floor((b - origin[i]) / width[i] + SNAP)
            if i in self.tube.periodic:
                e = np.minimum(e - f, n - 1)
                f = np.mod(f, n)
                first[:, i], last[:, i] = f, f + e
            else:
                first[:, i], last[:, i] = np.clip(f, 0, n - 1), np.clip(e, 0, n - 1)
        return first, last

    def _reaching(self, reach, changed) -> np.ndarray:
        """Per active cell whether its box of ``_reach`` holds a cell of ``changed`` (a mask over
        the active cells): the values of all other cells stay as they are."""
        grid = self.tube.grid
        if changed.mean() > 0.5:
            return np.ones(self.tube.n_cells, bool)
        count = np.zeros(grid.n_cells, np.int32)
        count[self.tube.cells[changed]] = 1
        count = count.reshape(grid.shape)
        for i in range(grid.ndim):  # sums over all cells before a corner
            if i in self.tube.periodic:
                count = np.concatenate([count, count], axis=i)
            count = np.insert(np.cumsum(count, axis=i, dtype=np.int32), 0, 0, axis=i)
        total = np.zeros(self.tube.n_cells, np.int64)
        for corner in itertools.product((0, 1), repeat=grid.ndim):
            at = tuple(reach[1][:, i] + 1 if c else reach[0][:, i] for i, c in enumerate(corner))
            total += (1 if (grid.ndim - sum(corner)) % 2 == 0 else -1) * count[at]
        return total > 0

    # -------------------------------------------------------------- listing all cells
    def _ranges(self, k: int, i: int) -> list:
        """The cells of axis ``i`` per noise interval, for pair ``k``; None is the outside."""
        origin, width = _lattice(self.tube.grid)
        n, out = self.tube.grid.shape[i], []
        for a, b in zip(self.w_lo[i] + self._lo[k, i], self.w_hi[i] + self._hi[k, i]):
            s, t = (a - origin[i]) / width[i], (b - origin[i]) / width[i]
            if i in self.tube.periodic:
                f, e = int(np.floor(s + SNAP)), int(np.floor(t + SNAP))
                out.append(sorted({c % n for c in range(f, min(e, f + n - 1) + 1)}))
                continue
            f, e = (n - 1 if abs(v - n) <= SNAP else int(np.floor(v + SNAP)) for v in (s, t))
            inside = list(range(max(f, 0), min(e, n - 1) + 1))
            out.append(inside + [None] * (f < 0 or e >= n))
        return out

    def explicit(self) -> SetValuedTransitions:
        """The same model with all cells listed (for small models)."""
        if self._explicit is not None:
            return self._explicit
        grid, K, d = self.tube.grid, self.tube.n_cells, self.tube.grid.ndim
        noise = np.indices([p.size for p in self.prob]).reshape(d, -1).T
        weight = np.prod([self.prob[i][noise[:, i]] for i in range(d)], axis=0)
        number = np.full(grid.n_cells, K)
        number[self.tube.cells] = np.arange(K)
        everything, rows, used = np.arange(K + 1), [], 0
        for k in range(self.tube.n_pairs):
            ranges = [self._ranges(k, i) for i in range(d)]
            clusters = [(self.remainder, everything)]
            for j, w in zip(noise, weight):
                axes = [ranges[i][j[i]] for i in range(d)]
                inside = [[c for c in a if c is not None] for a in axes]
                states = np.zeros(0, np.int64)
                if all(inside):
                    at = np.ravel_multi_index(np.meshgrid(*inside, indexing="ij"), grid.shape)
                    states = np.unique(number[at])
                if any(None in a for a in axes):
                    states = np.union1d(states, [K])
                clusters.append((w, states))
            used += sum(len(s) for _, s in clusters)
            if used > _LIMIT:
                raise MemoryError(
                    "the model is too large to list all successor cells; use the compiled kernel "
                    "and guided_reach_avoid"
                )
            rows.append(clusters)
        P = self.n_inputs
        table = [rows[q * P : (q + 1) * P] for q in range(K)]
        table.append([[(1.0, everything)]] + [[]] * (P - 1))
        object.__setattr__(self, "_explicit", SetValuedTransitions.from_clusters(table))
        return self._explicit

    def support(self):
        """See :class:`BoxNoiseTransitions`."""
        return self.explicit().support()

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :class:`BoxNoiseTransitions`."""
        return self.explicit().extreme(V, highest, pairs)

    def confined(self, label, pairs=None):
        """See :class:`BoxNoiseTransitions`."""
        return self.explicit().confined(label, pairs)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> SetValuedTransitions:
        """See :class:`BoxNoiseTransitions`."""
        return self.explicit().embedded(n_inputs, at, pairs, stride, shift)

    def to_intervals(self):
        """See :class:`BoxNoiseTransitions`."""
        return self.explicit().to_intervals()

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        return self.explicit()._contains(pair, gamma, tol)


# ------------------------------------------------------------------ the relation
@dataclass(frozen=True, eq=False)
class TubeState:
    """The abstract state of :math:`x`: its active cell, or the outside of the tube."""

    tube: Tube
    name: str = field(default="tube_state", init=False)

    def abstract_state(self, x_c):
        """The abstract state of each row of ``x_c`` (an int for one point)."""
        q = self.tube.state_of(x_c)
        return int(q[0]) if np.ndim(x_c) <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c`` (of every row)."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form; the tube by its sizes."""
        shape = [int(n) for n in self.tube.grid.shape]
        return {"type": "witness", "name": self.name, "shape": shape, "active": self.tube.n_cells}


@dataclass(frozen=True, eq=False)
class TubeInputs:
    """Input ``p`` of the active cell ``q`` is the one concrete input
    ``points[choices[q, p]]``. Outside the tube every grid input answers."""

    tube: Tube
    name: str = field(default="tube_inputs", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The inputs that answer ``u_a``, as a :class:`~ddma.core.FiniteSet`."""
        t = self.tube
        if int(x_a) >= t.n_cells:
            return FiniteSet(t.points)
        return FiniteSet(t.points[t.choices[int(x_a), int(u_a)]][None])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_inputs": int(self.tube.choices.shape[1])}


def _noise_intervals(system, noise_cells, n_std: float) -> tuple:
    """Per axis the ends and the probabilities (rounded down) of the noise intervals."""
    laws = getattr(system.law, "components", None)
    if laws is None:
        raise TypeError("needs noise with independent coordinates and a known law")
    form = system.noise_form
    scale = np.broadcast_to(1.0 if form.scale is None else form.scale, (system.n_x,))
    count = np.broadcast_to(np.asarray(noise_cells, int), (system.n_x,))
    if np.any(count < 1):
        raise ValueError("every axis needs at least one noise cell")
    ends_lo, ends_hi, prob = [], [], []
    for law, s, n in zip(laws, scale, count):
        a, b = law.lower, law.upper
        point = a == b or getattr(law, "std", 1.0) == 0
        if hasattr(law, "std"):
            a, b = max(a, law.mean - n_std * law.std), min(b, law.mean + n_std * law.std)
        if s == 0 or point:
            value = 0.0 if s == 0 else s * (law.mean if hasattr(law, "std") else a)
            e, p = np.array([value, value]), np.ones(1)
        else:
            if not (np.isfinite(a) and np.isfinite(b)):
                raise ValueError("the noise of an axis has no finite range to cut into cells")
            if a >= b:
                raise ValueError("no noise lies within n_std standard deviations of the mean")
            e = np.linspace(a, b, n + 1)
            p, err = law.mass(e[:-1], e[1:])
            p, e = np.maximum(p - err, 0.0), s * e
        ends_lo.append(e[:-1])
        ends_hi.append(e[1:])
        prob.append(p)
    return ends_lo, ends_hi, prob


def guided_abstraction(
    system, tube: Tube, *, noise_cells, n_std: float = 4.0, open_axes=()
) -> Abstraction:
    """The finite model of ``system`` on ``tube`` and the relation that carries its probabilities
    over to the system (Sects. 3.1 and 4.1 of the source).

    - ``system``: :math:`x^+ = f(x, u) + s \\odot \\varsigma` from
      :meth:`~ddma.core.StochasticSystem.from_nominal`, with a box around :math:`f` over a cell
      (``nominal_box``) and noise with independent coordinates of a known law;
    - ``noise_cells``: into how many equal intervals the noise of each axis is cut (axes
      without noise need none), over the mean plus and minus ``n_std`` standard deviations, or over
      the whole range of a bounded law. The rest of the probability may land anywhere;
    - ``open_axes``: axes :math:`i` without noise for which you know that :math:`f_i(x, u)` is
      *strictly* below the upper end of the box around :math:`f` for every state :math:`x` of the
      cell with :math:`x_i` below the cell's upper edge, unless the box is a single point on this
      axis or ends at the end of the grid. This holds when :math:`f_i(x, u) = x_i + g(x, u)` and
      the box comes from interval arithmetic on this sum, also when the sum is then cut off at the
      ends of the grid (not inside it, and not on a periodic axis, where the end of the grid
      belongs to the first cell). A box that ends on an edge then does not meet the next
      cell. ddma does not check the claim. Axes with noise need no claim, because the law of the
      noise has a density (``R-0139``, item 5).

    On a periodic axis of the tube :math:`f` must respect the wrapping: moving :math:`x` by the
    length of the grid on that axis must not change the next state modulo that length. ddma does
    not check it. The system itself is *not* wrapped: its angle just grows.

    Each abstract input stands for one concrete input, and the finite model is on the abstract side
    of a ``probabilistic_alternating_simulation`` (``R-0096``), so
    :func:`~ddma.core.probability_bounds` works with the masks of :func:`tube_masks`; without a time
    limit :func:`guided_reach_avoid` is much faster."""
    if not isinstance(system, StochasticSystem):
        raise TypeError("needs a StochasticSystem")
    form = system.noise_form
    if form is None or form.nominal_box is None:
        raise TypeError(
            "needs x+ = f(x, u) + noise with a box around f over a cell "
            "(StochasticSystem.from_nominal with nominal_box)"
        )
    if callable(form.scale) or form.clip_to is not None:
        raise TypeError("the noise must be added with a constant scale and without clip_to")
    if system.measurement_noise is not None:
        raise TypeError("the controller needs the exact state: measurement noise is not covered")
    if system.n_x != tube.grid.ndim or system.n_u != tube.points.shape[1]:
        raise ValueError("the tube and the system have different dimensions")
    if not np.all(system.input_space.contains(tube.points)):
        raise ValueError("a grid input lies outside the input set of the system")
    open_axes = _axes(open_axes, tube.grid.ndim)
    noise = _noise_intervals(system, noise_cells, n_std)
    # an end moved down by twice SNAP is read as below the edge that it lies on
    down = 2 * SNAP * _lattice(tube.grid)[1]
    for i, (a, b) in enumerate(zip(*noise[:2])):
        noise[1][i] = np.where(b > a, np.maximum(b - down[i], a), b)
    lo, hi = np.empty((2, tube.n_pairs, tube.grid.ndim))
    P = tube.choices.shape[1]
    for start in range(0, tube.n_pairs, 1_000_000):
        k = np.arange(start, min(start + 1_000_000, tube.n_pairs))
        a, b = tube.grid.cell_boxes(tube.cells[k // P])
        u = tube.points[tube.choices[k // P, k % P]]
        lo[k], hi[k] = form.nominal_box(a, b, u, u)
        for i in open_axes:  # the last cell of an axis holds its upper edge, unless it wraps
            free = i in tube.periodic or a[:, i] < tube.grid.edges[i][-2]
            hi[k, i] = np.where(free, np.maximum(hi[k, i] - down[i], lo[k, i]), hi[k, i])
    model = BoxNoiseTransitions(tube, lo, hi, *noise)
    witness, labels = TubeState(tube), IndexSet(model.n_states)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, TubeInputs(tube))
    guarantee = Guarantee(
        RelationHolds(relation),
        sources=(
            Citation(NAZERI, "eqs. (5), (6), (8)"),
            Citation(GRACIA, "Def. 6 (the form of the model)"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        note="noise independent over time; boxes around f not rounded outward"
        + (f"; upper ends never taken on axes {list(open_axes)} (user's claim)" * bool(open_axes)),
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method(
            "ddma.methods.guided_abstraction",
            parameters={
                "noise_cells": np.asarray(noise_cells).tolist(),
                "n_std": n_std,
                "open_axes": list(open_axes),
            },
        ),
    )


def tube_masks(tube: Tube, target, avoid=None) -> tuple:
    """``(target, avoid)`` as masks over the states of the finite model: the active cells that
    lie in ``target``, and those that meet ``avoid`` together with the outside. Sets of states, such
    as a :class:`~ddma.core.Box`; a closed cell that only touches ``avoid`` meets it.

    On a periodic axis a state is in a set when its copy inside the grid is, so describe the sets
    there. A set that says something else about the next two turns on either side is refused.
    Both ends of such an axis are one point: a set that touches one end meets the cells at both.

    States and edges are told apart up to 1e-9 of a cell (:func:`grid_cells`). A cell this close to
    ``avoid`` meets it; a state this close outside ``target`` may be read as in a target cell."""
    lo, hi = tube.cell_boxes()
    axes = list(tube.periodic)
    turn = np.zeros(lo.shape[1])
    turn[axes] = [tube.grid.edges[i][-1] - tube.grid.edges[i][0] for i in axes]
    slack = np.zeros_like(lo)
    slack[:, axes] = 1e-6 * (hi - lo)[:, axes]  # to tell touching from reaching over the end
    grow = 4 * SNAP * _lattice(tube.grid)[1]  # more than what grid_cells reads as on an edge

    def copies(turns):
        for k in itertools.product(range(-turns, turns + 1), repeat=len(axes)):
            if any(k):
                by = np.zeros(lo.shape[1])
                by[axes] = k
                yield by * turn

    for S, k in ((target, 0), (avoid, 1)):
        for by in copies(2) if S is not None else ():
            there = box_tests(S, lo + slack + by, hi - slack + by)[k]
            if np.any(there > box_tests(S, lo, hi)[k]):
                raise ValueError(
                    "a set reaches beyond the grid on a periodic axis: describe it inside the grid"
                )
    T = np.append(box_tests(target, lo, hi)[0], False)
    A = np.zeros(tube.n_cells, bool)
    if avoid is not None:
        A = box_tests(avoid, lo - grow, hi + grow)[1]
        for by in copies(1):
            A = A | box_tests(avoid, lo - grow + by, hi + grow + by)[1]
        # sets without thickness on an edge, which the test above does not see
        if any(np.any(box_tests(avoid, lo + by, hi + by)[1] > A) for by in copies(2)):
            raise ValueError(
                "a set reaches beyond the grid on a periodic axis: describe it inside the grid"
            )
    return T, np.append(A, True)


# ------------------------------------------------------------------ the best controller
@dataclass(frozen=True, eq=False)
class GuidedBounds:
    """What :func:`guided_reach_avoid` returns, per state of the finite model.

    - ``lower``: with ``controller``, every run from the cell reaches the target without meeting
      the unsafe set with at least this probability;
    - ``model_upper``: the finite model cannot prove more than this, for any controller (None if
      not asked for). It says nothing about better controllers of the system;
    - ``policy``: the input number per state, -1 where none is needed or known;
    - ``controller``: the :class:`~ddma.core.RefinedPolicy` for the system; ``guarantee``: the
      claim about ``lower``;
    - ``sweeps``: how often all inputs were tried on average, for the lower and the upper number."""

    lower: np.ndarray
    model_upper: np.ndarray | None
    policy: np.ndarray
    controller: RefinedPolicy
    guarantee: Guarantee
    sweeps: tuple

    def at(self, x):
        """``lower`` at the state ``x`` (or at each row of ``x``)."""
        return self.lower[self.controller.model_state(x)][()]


def _best(model, V, rows, highest_side: float):
    """``(best value, input)`` per state of ``rows``, trying every enabled input."""
    P, enabled = model.n_inputs, model.enabled_mask[rows]
    best = np.full(rows.size, -np.inf)
    choice = np.full(rows.size, -1, np.int64)
    step = max(4_000_000 // P, 1)
    for start in range(0, rows.size, step):
        r, on = rows[start : start + step], enabled[start : start + step]
        table = np.full(on.shape, -np.inf)
        table[on] = model.mean(V, False, (r[:, None] * P + np.arange(P))[on]) * highest_side
        c = table.argmax(axis=1)
        choice[start : start + step] = c
        best[start : start + step] = table[np.arange(r.size), c]
    return best, choice


def _sweep(model, reach, rows, V, update, change, limit, done=None, first=None) -> float:
    """Call ``update`` on the states of ``rows`` whose value can have changed, until no value
    changes by more than ``change``; returns the work in full sweeps over ``rows``.

    A state is looked at again when a value in its box of possible next cells moved by more
    than a threshold since the last time. The threshold falls from 0.1 to ``change``, so the big
    changes come first. Skipping a state is always safe: its number stays a bound."""
    seen = np.zeros(V.size) if first is None else first.astype(float)
    free = np.zeros(V.size, bool)
    free[rows] = True
    level, work = max(0.1, change), 0.0
    todo = rows if first is not None else rows[:0]
    while work < limit * max(rows.size, 1):
        if todo.size:
            update(todo)
            work += todo.size
            if done is not None and done():
                break
        moved = np.abs(V - seen) > level
        if not moved.any():
            if level <= change:
                break
            level = max(0.1 * level, change)
            todo = rows[:0]
            continue
        seen[moved] = V[moved]
        todo = np.flatnonzero(np.append(model._reaching(reach, moved[:-1]), False) & free)
    return work / max(rows.size, 1)


def guided_reach_avoid(
    abstraction: Abstraction, target, avoid=None, *, start=None, tol: float = 1e-3,
    change: float = 1e-6, upper: bool = False, max_sweeps: int = 10_000,
) -> GuidedBounds:  # fmt: skip
    """The largest guaranteed probability of reaching ``target`` at some time without meeting
    ``avoid`` before, and a controller that has it (App. B of the source).

    ``target`` and ``avoid`` are sets of states, or masks over the states of the finite model.
    Leaving the tube counts as failure.

    The lower number is iterated from below: sweeps that try every input alternate with sweeps that
    use the current one. An input is replaced only when that raises the value. This makes the
    number at every moment a proven bound for the current controller, which uses one input
    per cell for ever (``R-0139``, item 3), so the iteration may stop at any time. It stops when no
    value rises by more than ``change``.

    ``upper=True`` also iterates from above with every input, until both numbers differ by at most
    ``tol`` in the state ``start`` (a state of the system, default: in every cell) or nothing
    changes any more. The upper number may stay too large when a run can stay in some set of cells
    for ever."""
    _ask_probability("reach_avoid", abstraction)
    model = abstraction.abstract.stochastic_transitions()
    tube = abstraction.relation.witness.tube
    n = model.n_states
    if isinstance(target, np.ndarray):
        T, A = target, np.zeros(n, bool) if avoid is None else np.asarray(avoid)
        if T.dtype != bool or A.dtype != bool or T.shape != (n,) or A.shape != (n,):
            raise ValueError(f"masks must hold {n} booleans, one per state of the finite model")
        A = A | (np.arange(n) == n - 1)
    else:
        T, A = tube_masks(tube, target, avoid)
    T = T & ~A
    rows = np.flatnonzero(~T & ~A)
    P = model.n_inputs
    # each mean is a sum of products; its relative rounding error is far below this
    terms = sum(p.size + 3 for p in model.prob) + 4
    eps = 4 * terms * np.finfo(float).eps
    V = T.astype(float)
    policy = np.full(n, -1, np.int64)
    reach = model._reach()

    def improve(r):
        best, choice = _best(model, V, r, 1.0 - eps)
        up = best > np.maximum(V[r], change * 1e-3)  # tiny numbers cost time and prove little
        policy[r[up]], V[r[up]] = choice[up], best[up]
        # again with the inputs just chosen, cheap because only one input is tried
        r = r[policy[r] >= 0]
        pairs = r * P + policy[r]
        for _ in range(_REPEATS):
            new = np.maximum(model.mean(V, False, pairs) * (1.0 - eps), V[r])
            gain, V[r] = float(np.max(new - V[r], initial=0.0)), new
            if gain <= change:
                break

    sweeps, more, W = _sweep(model, reach, rows, V, improve, change, max_sweeps), 0.0, None
    if upper:
        W = (~A).astype(float)
        at = rows if start is None else tube.state_of(start)

        def lower_it(r):
            W[r] = np.minimum(np.minimum(_best(model, W, r, 1.0 + eps)[0], 1.0), W[r])

        more = _sweep(
            model, reach, rows, W, lower_it, change, max_sweeps,
            lambda: rows.size == 0 or np.max(W[at] - V[at]) <= tol, first=np.ones(n, bool),
        )  # fmt: skip
    guarantee = Guarantee(
        ValueBounds(
            "reach-avoid", None,
            "lower number only: for the controller returned, with one input per cell for ever; "
            "leaving the tube counts as failure",
        ),
        sources=(Citation(NAZERI, "Thm. 1, Cor. 2, App. B"), Citation(GRACIA, "Thm. 5")),
        depends_on=abstraction.guarantees,
        results=(RESULT, "R-0096"),
        note="the controller sees the exact state; that it reaches the number: R-0139, item 3",
    )  # fmt: skip
    controller = RefinedPolicy(policy, abstraction, guarantee)
    return GuidedBounds(V, W, policy, controller, guarantee, (sweeps, more))
