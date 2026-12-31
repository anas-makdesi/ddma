"""Finite models of a noisy linear system whose inputs aim at *several* target points (Coppola,
Peruffo, Romao, Abate and Mazo 2024, [coppola2024bundled]).

The system is :math:`x^+ = A x + B u + q + \\varsigma` with noise whose law is unknown, as in
:mod:`ddma.methods.target_point_abstraction`. There, an abstract input means "steer the noise-free
successor to the target point :math:`d_a`", and it is enabled in a cell only if this is possible
from *every* state of the cell. With few inputs to choose from, or a grid that does not fit the
dynamics, no input may be enabled at all. The idea of the source: let an abstract input stand for a
small set of target points, a *bundle*. It is enabled in a cell when every state of the cell can
reach *some* point of the bundle. The controller applies

.. math:: u = B^+ (d_{a(x)} - q - A x), \\qquad a(x) = \\text{the first point of the bundle that }
          x \\text{ can reach}

(eqs. (8), (9)). Which point that is depends on the state inside the cell, so the finite model
only knows that *one of* the rows of the bundle applies.

- :func:`target_bundle_abstraction`: the finite model, with the relation that carries its bounds
  over to the system; use it with :func:`ddma.core.probability_bounds`;
- :func:`cell_blocks`: bundles of neighbouring cells;
- :class:`BundledRowTransitions`: the form of the model, a choice between rows.

**Where ddma departs from the source** (theory page ``R-0134``):

1. *One of the rows, not their hull.* The source replaces the rows of a bundle by one interval per
   next state that covers them all (eq. (17)), so that existing tools can solve the model, and
   leaves a better algorithm for future work. (Its own model before that step, eq. (16), already
   mixes the rows next state by next state.) ``combine="rows"`` keeps the rows: the adversary picks
   one of them, and the lowest mean is the lowest over the rows. ``combine="hull"`` is the source's
   model. Its lower values are never higher.
2. *Confidence.* Thm. 2 of the source counts one interval per cell, bundle and point of the bundle.
   But a row belongs to a target point, whatever bundles it is in, so bundles cost no confidence at
   all: the count is the one of the model with single target points.
3. *Cells without samples* and *interval*: as in :mod:`ddma.methods.target_point_abstraction`,
   whose rows are used here (``R-0101``).

The source allows any known dynamics :math:`f(x, u)`; here they are linear.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite import ExplicitTransitions
from ..core.finite_model.finite_stochastic import StochasticTransitions
from ..core.finite_model.random_abstraction import KIND, CellOrOutside, FiniteStochasticSystem
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, FiniteSet, IndexSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Equal, Precision, Relation
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import with_output
from .target_point_abstraction import (
    SharedRowTransitions,
    _check_options,
    _input_terms,
    _steered,
    _target_points,
    _target_rows,
)

__all__ = [
    "BundledRowTransitions",
    "TargetBundleInputs",
    "cell_blocks",
    "target_bundle_abstraction",
]

SOURCE = "coppola2024bundled"
RESULT = "R-0134"

#: an input may miss the input set by this many units (:func:`_units`) before it is moved back into
#: the set; the resulting error of the successor is added to the band around the cell boundaries
_TOL = 1e-9


# ------------------------------------------------------------------ the form of the model
class BundledRowTransitions(StochasticTransitions):
    """Every pair has several rows of bounds, and the adversary picks one of them and then a
    distribution within its bounds: :math:`\\Gamma(q, p)` is the *union* of the sets of the rows.

    - ``rows``: the rows, a :class:`~ddma.methods.target_point_abstraction.SharedRowTransitions`
      (only its table is used);
    - pair ``k = first[q] + p`` (input ``p < first[q + 1] - first[q]`` of state ``q``) has the rows
      ``member[ptr[k]:ptr[k + 1]]``, at least one.

    The lowest mean over a union is the smallest of the lowest means [elementary]. The union is
    not convex; for the goals of ddma's solvers it gives the same bounds as its convex hull, because
    a mean is linear in the distribution. :meth:`hull` is the coarser model with one row per
    pair."""

    def __init__(self, rows: SharedRowTransitions, first, ptr, member):
        self.rows = rows
        self._first, self._ptr = np.asarray(first, np.int64), np.asarray(ptr, np.int64)
        self._member = np.asarray(member, np.int64)
        n = rows.n_states
        if self._first.shape != (n + 1,) or self._first[0] != 0 or np.any(np.diff(self._first) < 0):
            raise ValueError(f"first must rise from 0 in {n + 1} entries")
        size = np.diff(self._ptr)
        if self._ptr.shape != (self._first[-1] + 1,) or self._ptr[0] != 0 or np.any(size < 1):
            raise ValueError("ptr must give every pair at least one row")
        if self._ptr[-1] != self._member.size:
            raise ValueError("ptr must end at the number of entries of member")
        if self._member.size and (self._member.min() < 0 or self._member.max() >= rows.n_rows):
            raise ValueError("member holds a number that is not a row")

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.rows.n_states

    @property
    def n_inputs(self) -> int:
        """The largest number of enabled inputs of a state."""
        return max(int(np.diff(self._first).max(initial=0)), 1)

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return np.arange(self.n_inputs) < np.diff(self._first)[:, None]

    def rows_of(self, pair: int) -> np.ndarray:
        """The rows of the pair number ``q * n_inputs + p`` (which must be enabled)."""
        k = int(self._local(self._pairs([pair]))[0])
        return self._member[self._ptr[k] : self._ptr[k + 1]]

    def _local(self, pairs) -> np.ndarray:
        q, p = np.divmod(pairs, self.n_inputs)
        return self._first[q] + p

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """The lowest (highest) of the means of the rows of each pair. ``backend`` has no
        effect."""
        V, every = self._values(V), pairs is None
        if not self._member.size:
            return np.zeros(0)
        # the enabled pairs in order are the pairs 0, 1, ... of the table
        pairs = self._pairs(pairs)
        used, back = np.unique(self._member, return_inverse=True)
        means = self.rows._row_means(V, highest, used)[back]
        out = (np.maximum if highest else np.minimum).reduceat(means, self._ptr[:-1])
        return out if every else out[self._local(pairs)]

    def support(self) -> ExplicitTransitions:
        """The states that some row of the pair can reach. For small models only."""
        n, reach = self.n_states, np.zeros((self.rows.n_rows, self.n_states), bool)
        for r in range(self.rows.n_rows):
            low, high = self.rows.row_bounds(r)
            reach[r] = np.minimum(high, low + max(0.0, 1.0 - low.sum())) > 0
        dense = np.zeros((n * self.n_inputs, n), bool)
        for k, pair in enumerate(np.flatnonzero(self.enabled_mask)):
            dense[pair] = reach[self._member[self._ptr[k] : self._ptr[k + 1]]].any(axis=0)
        out = np.concatenate([[0], np.cumsum(dense.sum(axis=1))])
        return ExplicitTransitions(self.enabled_mask, out, np.nonzero(dense)[1])

    def hull(self) -> SharedRowTransitions:
        """One row per pair that contains all its rows: the smallest lower and the largest upper
        bound of every next state (eq. (17) of [coppola2024bundled]). Pairs with the same rows
        share the new row."""
        sets: dict = {}
        row = np.empty(len(self._ptr) - 1, np.int64)
        for k in range(row.size):
            key = tuple(np.unique(self._member[self._ptr[k] : self._ptr[k + 1]]).tolist())
            row[k] = sets.setdefault(key, len(sets))
        if not sets:
            empty = np.zeros(0)
            return SharedRowTransitions(self.n_states, [0], empty, empty, empty, empty, self._first,
                                        [], self.rows.joint)  # fmt: skip
        size = np.array([len(key) for key in sets], np.int64)
        member = np.array([r for key in sets for r in key], np.int64)
        owner = np.repeat(np.arange(size.size), size)
        ptr, idx, lower, upper, rest = self.rows.table()
        count = np.diff(ptr)[member]
        entry = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        entry += np.repeat(ptr[member], count)
        of, by_rest = np.repeat(owner, count), np.repeat(rest[member], count)
        key = of * self.n_states + idx[entry]
        order = np.lexsort((by_rest, key))
        key, entry, by_rest = key[order], entry[order], by_rest[order]
        start = np.flatnonzero(np.diff(key, prepend=-1))
        times = np.diff(np.append(start, key.size))
        at, state = np.divmod(key[start], self.n_states)
        listed = times == size[at]  # in every row; elsewhere a row bounds the state by its rest
        low = np.where(listed, np.minimum.reduceat(lower[entry], start), 0.0)
        # the largest rest of the rows that do not list the state is at most the largest of all;
        # with two rows and one listing it is exactly the other one
        largest = np.maximum.reduceat(rest[member], np.cumsum(size) - size)
        missing = np.where(listed, 0.0, self._missing_rest(owner, member, rest, at, state, times))
        high = np.maximum(np.maximum.reduceat(upper[entry], start), missing)
        new_ptr = np.concatenate([[0], np.cumsum(np.bincount(at, minlength=size.size))])
        return SharedRowTransitions(
            self.n_states, new_ptr, state, low, high, largest, self._first, row, self.rows.joint
        )

    def _missing_rest(self, owner, member, rest, at, state, times) -> np.ndarray:
        """The largest ``rest`` among the rows of set ``at[e]`` that do not list ``state[e]``."""
        size = np.bincount(owner)
        begin = np.cumsum(size) - size
        first = begin[at]
        if np.ptp(rest[member]) == 0:  # equal in all rows, the usual case
            return rest[member[first]]
        ptr, idx, *_ = self.rows.table()
        listed = np.repeat(np.arange(ptr.size - 1), np.diff(ptr)) * self.n_states + idx
        out = np.zeros(at.size)
        for j in range(int(size.max())):
            here = np.flatnonzero(j < size[at])
            r = member[first[here] + j]
            want = r * self.n_states + state[here]
            place = np.minimum(np.searchsorted(listed, want), listed.size - 1)
            out[here] = np.maximum(out[here], np.where(listed[place] == want, 0.0, rest[r]))
        return out

    def to_intervals(self):
        """The interval model of :meth:`hull`, for goals without a time limit; looser than this
        model as soon as a pair has two rows."""
        model, looser = self.hull().to_intervals()
        return model, bool(looser or np.any(np.diff(self._ptr) > 1))

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        ptr, idx, _, _, rest = self.rows.table()
        for r in self.rows_of(pair):
            lower, upper = self.rows.row_bounds(r)
            others = np.delete(gamma, idx[ptr[r] : ptr[r + 1]]).sum()
            fits = np.all((gamma >= lower - tol) & (gamma <= upper + tol))
            if fits and not (self.rows.joint and others > rest[r] + tol):
                return True
        return False


# ------------------------------------------------------------------ the interface
@dataclass(frozen=True, eq=False)
class TargetBundleInputs:
    """The input that answers the ``p``-th enabled bundle of cell ``q`` at the state :math:`x`:
    :math:`u = B^+ (d - q_0 - A x)` for the first target point :math:`d` of the bundle for which it
    lies in the input set ([coppola2024bundled], eqs. (8), (9)). In the outside state of
    :class:`~ddma.core.CellOrOutside` every input answers."""

    A: np.ndarray
    B_inverse: np.ndarray
    c: np.ndarray
    targets: np.ndarray
    first: np.ndarray
    ptr: np.ndarray
    member: np.ndarray
    input_set: Box
    units: np.ndarray
    name: str = field(default="target_bundle_inputs", init=False)

    def points(self, q: int, p: int) -> np.ndarray:
        """The target points that input ``p`` of cell ``q`` may aim at, in order."""
        if not 0 <= p < self.first[q + 1] - self.first[q]:
            raise ValueError(f"input {p} is not enabled in cell {q}")
        k = self.first[q] + p
        return self.targets[self.member[self.ptr[k] : self.ptr[k + 1]]]

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one input as a :class:`~ddma.core.FiniteSet` (outside the grid: all inputs)."""
        q, U = int(x_a), self.input_set
        if q == self.first.size - 2:
            return U
        u = (self.points(q, int(u_a)) - self.c - self.A @ np.ravel(x_c)) @ self.B_inverse.T
        miss = (np.maximum(U.lo - u, u - U.hi) / self.units).max(axis=1)
        fits = np.flatnonzero(miss <= _TOL)
        best = fits[0] if fits.size else int(np.argmin(miss))
        return FiniteSet(np.clip(u[best], U.lo, U.hi)[None])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_targets": int(len(self.targets))}


def _units(U: Box, B, cell) -> np.ndarray:
    """The unit in which each input is measured: the width of the input set, but at most what moves
    the successor by the smallest cell width ``cell`` in some coordinate. So the tolerance stays
    small against the cells also for very wide and unbounded input sets."""
    with np.errstate(over="ignore"):
        width = np.asarray(U.hi, float) - np.asarray(U.lo, float)
    size = np.abs(B)
    moves = np.divide(cell[:, None], size, out=np.full(size.shape, np.inf), where=size > 0)
    unit = np.minimum(np.where(width > 0, width, np.inf), moves.min(axis=0))
    return np.where(np.isfinite(unit), unit, 1.0)


# ------------------------------------------------------------------ bundles
def cell_blocks(X: RectangularPartition, *shapes) -> list:
    """All blocks of neighbouring cells of the given shapes, as arrays (blocks, cells) of cell
    numbers, one array per shape. ``cell_blocks(X, (2, 1), (1, 2))`` are the pairs of adjacent
    cells of a plane grid, ``(1, 1)`` the single cells. Within a block the numbers increase, so the
    first cell that can be reached is that of the lowest number, as in eq. (8) of
    [coppola2024bundled]."""
    index = np.arange(X.n_cells).reshape(X.shape)
    out = []
    for shape in shapes:
        if len(shape) != X.ndim or min(shape) < 1:
            raise ValueError(f"a block needs {X.ndim} positive sizes")
        if any(s > r for s, r in zip(shape, X.shape)):
            out.append(np.empty((0, int(np.prod(shape))), np.int64))
            continue
        view = np.lib.stride_tricks.sliding_window_view(index, tuple(int(s) for s in shape))
        out.append(view.reshape(-1, int(np.prod(shape))).copy())
    return out


def _dual_value(b, h):
    """:math:`\\max_{|z| \\le 1} \\min_i (b_i + h_i z)` for pairs ``b`` (N, 2), ``h`` (N, 2, n): by
    minimax the least of :math:`\\lambda b_1 + (1 - \\lambda) b_2 + |\\lambda h_1 + (1 - \\lambda)
    h_2|_1` over :math:`\\lambda \\in [0, 1]`, a convex function that bends only where a coordinate
    of the last sum changes its sign."""
    d = h[:, 1] - h[:, 0]
    bend = np.divide(h[:, 1], d, out=np.zeros_like(d), where=d != 0)
    lam = np.concatenate([np.zeros((len(b), 1)), np.ones((len(b), 1)), np.clip(bend, 0, 1)], 1)
    mix = lam[:, :, None] * h[:, None, 0] + (1 - lam)[:, :, None] * h[:, None, 1]
    value = lam * b[:, :1] + (1 - lam) * b[:, 1:] + np.abs(mix).sum(axis=2)
    return value.min(axis=1)


def _lp_value(b, h) -> float:
    """An upper bound of :math:`\\max_{|z| \\le 1} \\min_i (b_i + h_i z)`, equal to it when the
    linear program is solved exactly. It is computed from the multipliers alone (any weights
    :math:`\\lambda` give a valid bound), so a wrong answer of the solver cannot make it too
    small."""
    from scipy.optimize import linprog

    m, n = h.shape
    # min over lambda of lambda b + |lambda h|_1, with s >= |lambda h|
    cost = np.concatenate([b, np.ones(n)])
    G = np.block([[h.T, -np.eye(n)], [-h.T, -np.eye(n)]])
    equal = np.concatenate([np.ones(m), np.zeros(n)])[None]
    best = linprog(cost, G, np.zeros(2 * n), equal, [1.0], bounds=(0, None), method="highs")
    lam = np.full(m, 1 / m) if best.x is None else np.maximum(best.x[:m], 0)
    lam = lam / lam.sum() if lam.sum() > 0 else np.full(m, 1 / m)
    values = np.append(h @ np.zeros(n) + b + np.abs(h).sum(axis=1), lam @ b + np.abs(lam @ h).sum())
    return float(values.min())


def _covered(low, high, slope, tol: float) -> bool:
    """Whether every :math:`|z| \\le 1` has a member :math:`i` with
    :math:`low_i \\le slope\\, z \\le high_i` up to ``tol`` (all coordinates). Members share the
    slope (m, n). A state that no member serves violates one side of each, so all choices of one
    side per member are tried, and dropped as soon as some of the sides exclude each other."""
    sides = np.vstack([slope, -slope])  # violated: slope z - high > 0 or low - slope z > 0
    offsets = np.hstack([-high, low])
    can = ~(offsets + np.abs(sides).sum(axis=1) <= tol)  # sides that some state violates
    open_ = [()]
    for i in range(len(low)):
        longer = []
        for chosen in open_:
            for side in np.flatnonzero(can[i]).tolist():
                pick = [*chosen, side]
                b = offsets[np.arange(i + 1), pick]
                if not _lp_value(b, sides[pick]) <= tol:
                    longer.append((*chosen, side))
        open_ = longer
    return not open_


def _enabled_bundles(X, targets, bundles, F, c, B_inv, U, units, chunk: int):
    """``(first, ptr, member)`` as in :class:`BundledRowTransitions`: the bundles for which every
    state of a cell reaches one of the points, each with the points that the rule of the interface
    can choose there (or a few more)."""
    K, k = X.n_cells, len(targets)
    lo, hi = X.cell_boxes(np.arange(K))
    slope = F / units[:, None]
    goal = (targets - c) @ (B_inv.T / units)
    with np.errstate(over="ignore"):
        U_lo, U_hi = U.lo / units, U.hi / units
    # member a answers x when goal_a - U_hi <= F x <= goal_a - U_lo
    middle, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    mid, reach = middle @ slope.T, half @ np.abs(slope).T
    found = []  # per block: cell, bundle number, members with -1 for those left out
    offset = 0
    widest = max(b.shape[1] for b in bundles)
    for group in bundles:
        m, s = group.shape
        step = max(1, int(chunk) // max(1, k + m * s))
        for a in range(0, K if m else 0, step):
            cells = np.arange(a, min(a + step, K))
            low = goal[None] - U_hi - mid[cells, None]  # (cells, k, inputs)
            high = goal[None] - U_lo - mid[cells, None]
            r = reach[cells, None]
            covers = np.all((low <= -r + _TOL) & (high >= r - _TOL), axis=2)
            meets = np.all((low <= r + _TOL) & (high >= -r - _TOL), axis=2)
            one, some = covers[:, group], meets[:, group]  # (cells, m, s)
            # points after the first that every state reaches are never chosen
            before = np.cumsum(one, axis=2) - one > 0
            some &= ~before
            sure = one.any(axis=2)
            maybe = ~sure & (some.sum(axis=2) >= 2)
            q, g = np.nonzero(maybe)
            ok = np.zeros(q.size, bool)
            count = some[q, g].sum(axis=1)
            two = np.flatnonzero(count == 2)
            if two.size:
                pair = group[g[two]][some[q[two], g[two]]].reshape(-1, 2)
                l2, h2 = low[q[two, None], pair], high[q[two, None], pair]
                ok[two] = _pairs_cover(l2, h2, slope, half[cells[q[two]]])
            for e in np.flatnonzero(count > 2):
                at = group[g[e]][some[q[e], g[e]]]
                ok[e] = _covered(low[q[e], at], high[q[e], at], slope * half[cells[q[e]]], _TOL)
            sure[q[ok], g[ok]] = True
            q, g = np.nonzero(sure)
            members = np.full((q.size, widest), -1, np.int64)
            members[:, :s] = np.where(some[q, g], group[g], -1)
            found.append((cells[q], offset + g, members))
        offset += m
    if not found:
        return np.zeros(K + 1, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64)
    q, g, members = (np.concatenate([f[i] for f in found]) for i in range(3))
    order = np.lexsort((g, q))
    q, members = q[order], members[order]
    first = np.concatenate([[0], np.cumsum(np.bincount(q, minlength=K))])
    ptr = np.concatenate([[0], np.cumsum((members >= 0).sum(axis=1))])
    return first, ptr, members[members >= 0]


def _pairs_cover(low, high, slope, half) -> np.ndarray:
    """:func:`_covered` for many cells and two members each: ``low``, ``high`` (N, 2, inputs),
    ``half`` (N, n)."""
    m = len(slope)
    sides = np.vstack([slope, -slope])[None] * half[:, None]  # (N, 2 m, n)
    # (N, 2, 2 m); a side without a bound is never violated
    offsets = np.maximum(np.concatenate([-high, low], axis=2), -1e30)
    ok = np.ones(len(low), bool)
    for i in range(2 * m):
        for j in range(2 * m):
            b = np.stack([offsets[:, 0, i], offsets[:, 1, j]], axis=1)
            ok &= _dual_value(b, np.stack([sides[:, i], sides[:, j]], axis=1)) <= _TOL
    return ok


def _bundle_arrays(bundles, X, k: int, centres: bool) -> list:
    """``bundles`` as arrays (bundles, points), one per size."""
    if bundles is None:
        if not centres:
            raise ValueError("give the bundles of your own target points")
        one = np.eye(X.ndim, dtype=int)
        return cell_blocks(X, *(1 + np.vstack([np.zeros((1, X.ndim), int), one])).tolist())
    out: dict = {}
    for b in bundles:
        b = np.asarray(b)
        if not np.issubdtype(b.dtype, np.integer) or b.ndim not in (1, 2) or not b.shape[-1]:
            raise ValueError("a bundle is a non-empty list of numbers of target points")
        b = np.atleast_2d(b).astype(np.int64)
        if b.size and (b.min() < 0 or b.max() >= k):
            raise ValueError(f"a bundle holds a number that is not in 0..{k - 1}")
        if np.any(np.diff(np.sort(b, axis=1), axis=1) == 0):
            raise ValueError("a bundle holds a target point twice")
        out.setdefault(b.shape[1], []).append(b)
    if not out:
        raise ValueError("no bundles given")
    return [np.concatenate(v) for v in out.values()]


# ------------------------------------------------------------------ the abstraction
def target_bundle_abstraction(
    system: StochasticSystem, X: RectangularPartition, *, targets=None, bundles=None,
    combine: str = "rows", alpha: float | None = None, beta: float | None = None,
    pilot: int = 0, interval: str = "clopper_pearson", unseen: str = "bounded",
    chunk: int = 20_000_000,
) -> Abstraction:  # fmt: skip
    """The finite model of [coppola2024bundled] and the relation that carries its bounds over.

    - ``system``, ``X``, ``targets``, ``alpha``, ``beta``, ``pilot``, ``interval``, ``unseen``:
      as in :func:`~ddma.methods.target_point_abstraction.target_point_abstraction`. The system is
      :math:`x^+ = A x + B u + q + \\varsigma` with noise samples or a law whose box probabilities
      are known, ``B`` has full row rank and the input set is a box;
    - ``bundles``: the sets of target points, each a list of numbers of target points (or an array
      with one bundle per row, such as those of :func:`cell_blocks`). From every state the first
      point in the list that can be reached is used. Default: all single cells and all pairs of
      adjacent cells. The source uses the pairs only. The grid and the target points may not depend
      on the samples that are counted for the probabilities; the bundles may (``R-0134``, item 4);
    - ``combine``: ``"rows"`` lets the adversary choose one of the target points that the rule can
      select in the cell; ``"hull"`` is the source's interval model (module docstring).

    A bundle is enabled in a cell when every state of the cell reaches one of its points with the
    input :math:`B^+ (d - q - A x) \\in U`. This is decided exactly, up to a
    tolerance of :math:`10^{-9}` of the width of the input set, or less if that would move the
    successor by more than :math:`10^{-9}` of a cell. An input that is off by so little is moved
    back into the set (``R-0134``, item 2), and the bounds cover the effect on the successor.

    The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed. The upper bound of
    :func:`~ddma.core.probability_bounds` is about the controllers that follow the rule above
    with the given bundles, not about all controllers."""
    if not isinstance(X, RectangularPartition):
        raise TypeError("the state partition must be a RectangularPartition")
    if combine not in ("rows", "hull"):
        raise ValueError("combine must be 'rows' or 'hull'")
    _check_options(pilot, interval, unseen)
    linear = A, B, B_inv, c = _steered(system, X)
    U, centres = system.input_space, targets is None
    targets = _target_points(X, targets)
    K, k = X.n_cells, len(targets)
    bundles = _bundle_arrays(bundles, X, k, centres)
    units = _units(U, B, np.array([np.diff(e).min() for e in X.edges]))
    first, ptr, member = _enabled_bundles(X, targets, bundles, B_inv @ A, c, B_inv, U, units, chunk)
    # The rule compares computed inputs. Their rounding errors, in units, can be above the tolerance
    # when an input is a small difference of large numbers, and then the point it selects may be
    # missed by as much, in any input.
    terms = _input_terms(X, targets, A, B_inv, c)
    error = float((8 * (sum(B.shape) + 3) * np.finfo(float).eps * terms / units).max(initial=0))
    slack = np.abs(B) @ (max(2 * _TOL, _TOL + error) * units)
    rows = _target_rows(
        X, targets, system.law, linear, alpha, beta, pilot, interval, unseen, chunk, slack
    )
    # the outside state has one input, whose row (the last) allows every distribution
    first, ptr = np.append(first, first[-1] + 1), np.append(ptr, ptr[-1] + 1)
    member = np.append(member, k)
    table = SharedRowTransitions(K + 1, rows.ptr, rows.state, rows.low, rows.high, rows.rest,
                                 np.zeros(K + 2, np.int64), [], joint=rows.joint)  # fmt: skip
    model = BundledRowTransitions(table, first, ptr, member)
    if combine == "hull":
        model = model.hull()
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    interface = TargetBundleInputs(A, B_inv, c, targets, first, ptr, member, U, units)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, interface)
    guarantee = Guarantee(
        RelationHolds(relation),
        confidence=rows.confidence,
        sources=(
            Citation(SOURCE, "eqs. (7) to (17), Thm. 2"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0101", "R-0096"),
        note=rows.note + "noise independent over time with one law; the confidence is about the "
        "samples and is not multiplied with any probability; not rounded outward",
    )
    parameters = {**rows.parameters, "combine": combine, "bundles": sum(len(b) for b in bundles)}
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method("ddma.methods.target_bundle_abstraction", parameters=parameters),
    )
