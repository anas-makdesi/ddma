"""Cuts of a rectangular partition placed where they make a data-driven monotone model tightest.

Method of [makdesi2026rectangular]. For data of a monotone map and a fixed rectangular
partition, the tightest interval-valued model ``sigma`` is known
(:class:`ddma.PartitionedSimulatingMap`; [makdesi2024datadriven], Thm. 2). Its quality depends
on where the cuts are. This module chooses them, for a given number of cells per coordinate,
to make the volume of the model

    sum_q Vol(Z_q) (sigma_hi(q) - sigma_lo(q))                    ([makdesi2026rectangular], (8))

small:

- **one coordinate** (Sec. IV): the best cuts are among the data coordinates (Prop. 2) and a
  dynamic programme finds them, :func:`optimal_cuts`. Its rows are computed by divide and
  conquer (Algorithm 1), which is exact by Lemma 1, in O(K log K) cost evaluations per cut
  instead of O(K^2);
- **several coordinates** (Sec. V): the cuts of one coordinate are optimised while the others
  stay fixed, coordinate after coordinate, until nothing improves (Algorithm 2),
  :func:`optimize_partition`. The volume never increases; the end point depends on the start
  and need not be the best partition.

The choice of cuts never touches soundness: the model fitted on any partition is a simulating
map (theory register R-0024).

Beyond the source:

- *Several outputs.* The source's reduction to one coordinate, eqs. (16)-(18), needs one output.
  For several, the sum over the outputs of the side lengths (each times its ``output_weights``
  entry) takes the place of the volume of the output box; for one output the two are the same.
- *Signs.* Each output may increase or decrease in each coordinate (``signs``). Reversing the
  axes where it decreases gives the source's setting for that output.
- Inequality (12) of the source, which Lemma 1 rests on, is linear in the bounds, so it holds
  for the sums over outputs as it does for the sums over tubes in (18) (theory register
  R-0210).
- *Cells without data on one side* have infinite bounds, and (8) is then infinite for every
  partition as soon as no data point lies at or below the lowest corner of the domain, or
  none at or above the highest one. For choosing the cuts, bounds are therefore cut to
  ``value_range``, by default the range of the shifted data (as in the authors' code; the
  source only assumes a finite cost). The fitted model keeps its infinite bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.finite_model.rectangular import RectangularPartition
from ..numerics._signs import normalize_signs
from .msm import _as_bounds, _as_data
from .partitioned import PartitionedSimulatingMap

__all__ = ["OptimizedPartition", "optimal_cuts", "optimize_partition", "partition_volume"]

#: points tested at once against the current bounds in the sweep along a coordinate
_CHUNK = 2048
#: relative gain below which two volumes count as equal
_ROUNDING = 1e-12


@dataclass(frozen=True)
class OptimizedPartition:
    """Result of :func:`optimize_partition`.

    - ``partition``: the :class:`ddma.RectangularPartition` with the smallest volume found.
    - ``volume``: its volume, eq. (8) of [makdesi2026rectangular], with the bounds cut to
      ``value_range`` (several outputs: the weighted sum of the side lengths).
    - ``history``: the volume of the start partition, then after every update of one
      coordinate, for the start that gave ``partition``; it never increases.
    - ``converged``: whether a whole round brought no further improvement (False: stopped by
      ``max_rounds``).
    - ``value_range``: the bounds ``(lo, hi)`` per output that the criterion used.
    """

    partition: RectangularPartition
    volume: float
    history: tuple[float, ...]
    converged: bool
    value_range: tuple[np.ndarray, np.ndarray]


# ------------------------------------------------------------------------- one coordinate


def optimal_cuts(x, right, left, cells: int, method: str = "divide"):
    """Best partition of ``[x[0], x[-1]]`` into ``cells`` intervals with ends among ``x``.

    The cost of the interval ``[x[j], x[i]]`` is ``(x[i] - x[j]) (right[i] - left[j])``, eqs.
    (10) and (18) of [makdesi2026rectangular]: ``right[i]`` is the (summed) upper bound of the
    map at the right end and ``left[j]`` the lower bound at the left end. ``x`` must be
    strictly increasing and ``right`` and ``left`` non-decreasing and finite, the hypotheses
    of Lemma 1.

    ``method="divide"`` computes each row of the dynamic programme (11) by divide and conquer
    (Algorithm 1), exact by Lemma 1; ``"full"`` tries every last cut, O(K^2) per row.

    Returns ``(cost, index, evaluations)``: the smallest total cost, the positions in ``x`` of
    the ``cells + 1`` ends, and the number of interval costs computed.
    """
    x, right, left = (np.asarray(a, float) for a in (x, right, left))
    n = x.size
    if x.ndim != 1 or right.shape != x.shape or left.shape != x.shape:
        raise ValueError("x, right and left must be 1-D of the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(right)) and np.all(np.isfinite(left))):
        raise ValueError("x, right and left must be finite")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    if np.any(np.diff(right) < 0) or np.any(np.diff(left) < 0):
        raise ValueError("right and left must be non-decreasing (hypothesis of Lemma 1)")
    cells = int(cells)
    if not 1 <= cells <= n - 1:
        raise ValueError(f"cells must be between 1 and {n - 1} (one less than the points in x)")
    if method not in ("divide", "full"):
        raise ValueError("method must be 'divide' or 'full'")
    row = _row_divide if method == "divide" else _row_full

    value = (x - x[0]) * (right - left[0])  # V_1(i): one interval [x_0, x_i]
    evaluations = n - 1
    last_cut = np.zeros((cells + 1, n), dtype=np.int32 if n < 2**31 else np.int64)
    for k in range(2, cells + 1):
        # V_k(i) for i = k, ..., n - 1; the last cut j runs over k - 1, ..., i - 1
        value, last_cut[k], count = row(x, right, left, value, k)
        evaluations += count
    index = [n - 1]
    for k in range(cells, 1, -1):
        index.append(int(last_cut[k, index[-1]]))
    index.append(0)
    return float(value[-1]), np.array(index[::-1], dtype=np.intp), int(evaluations)


def _row_full(x, right, left, previous, k):
    """Row k of the dynamic programme (11) by trying every last cut."""
    n = x.size
    value = np.full(n, np.inf)
    cut = np.zeros(n, dtype=np.intp)
    count = 0
    for i in range(k, n):
        j = np.arange(k - 1, i)
        total = previous[j] + (x[i] - x[j]) * (right[i] - left[j])
        best = int(np.argmin(total))
        value[i], cut[i] = total[best], j[best]
        count += j.size
    return value, cut, count


def _row_divide(x, right, left, previous, k):
    """Row k by divide and conquer ([makdesi2026rectangular], Algorithm 1), one level of the
    recursion at a time: the middle entry of every open block, then its two halves."""
    n = x.size
    value = np.full(n, np.inf)
    cut = np.zeros(n, dtype=np.intp)
    count = 0
    i0, i1 = np.array([k]), np.array([n - 1])  # entries still to compute, per block
    j0, j1 = np.array([k - 1]), np.array([n - 2])  # range of their last cuts, per block
    while i0.size:
        mid = (i0 + i1) // 2
        size = np.minimum(mid - 1, j1) - j0 + 1  # >= 1: a last cut lies left of its entry
        start = np.concatenate(([0], np.cumsum(size)[:-1]))
        total_size = int(size.sum())
        j = np.arange(total_size) + np.repeat(j0 - start, size)
        i = np.repeat(mid, size)
        total = previous[j] + (x[i] - x[j]) * (right[i] - left[j])
        best = np.minimum.reduceat(total, start)
        # the largest minimiser, the one Lemma 1 is about
        at = np.maximum.reduceat(np.where(total == np.repeat(best, size), j, -1), start)
        value[mid], cut[mid] = best, at
        count += total_size
        lower, upper = i0 <= mid - 1, mid + 1 <= i1
        i0, i1, j0, j1 = (
            np.concatenate((i0[lower], mid[upper] + 1)),
            np.concatenate((mid[lower] - 1, i1[upper])),
            np.concatenate((j0[lower], at[upper])),
            np.concatenate((at[lower], j1[upper])),
        )
    return value, cut, count


# ------------------------------------------------------------------- sums over the tubes


def _summed_upper(Z, order, values, signs, d, edges, points, cap):
    """``sum_t Vol(tube t) min(cap, min values of the points that bound tube t at c)`` for
    every ``c`` in ``points`` (the sums of [makdesi2026rectangular], eq. (17)).

    A tube is a product of cells of the coordinates other than ``d``. A data point bounds the
    map from above at a corner when the map, increasing in coordinate j for ``signs[j] > 0``,
    decreasing for ``< 0`` and constant for ``0``, is at most as large at the corner as at the
    point. ``order`` sorts the points along ``d``. One sweep along ``d`` keeps the bound of
    every tube and changes only the tubes whose bound drops.
    """
    others = [j for j in range(Z.shape[1]) if j != d]
    shape = tuple(edges[j].size - 1 for j in others)
    area = np.ones(shape)
    for axis, j in enumerate(others):
        width = np.diff(edges[j])
        area = area * width.reshape([-1 if a == axis else 1 for a in range(len(shape))])

    # process the points in the order in which they start to count as c moves
    if signs[d] > 0:  # points at or right of c: from the right
        seq = order[::-1]
        included = len(Z) - np.searchsorted(Z[order, d], points, side="left")
    elif signs[d] < 0:  # points at or left of c: from the left
        seq = order
        included = np.searchsorted(Z[order, d], points, side="right")
    else:
        seq = order
        included = np.full(len(points), len(Z))

    # tubes bounded by a point: a block of the tube grid that reaches one of its corners
    corner = np.zeros(len(Z), dtype=np.intp)
    keep = np.ones(len(Z), dtype=bool)
    index = np.zeros((len(Z), len(others)), dtype=np.intp)
    for axis, j in enumerate(others):
        last = shape[axis] - 1
        if signs[j] > 0:
            c = np.minimum(np.searchsorted(edges[j], Z[:, j], side="right") - 2, last)
            keep &= c >= 0
        elif signs[j] < 0:
            c = np.maximum(np.searchsorted(edges[j], Z[:, j], side="left"), 0)
            keep &= c <= last
        else:
            c = np.zeros(len(Z), dtype=np.intp)
        index[:, axis] = c
        corner = corner * shape[axis] + np.clip(c, 0, last)
    position = np.flatnonzero(keep[seq])
    seq = seq[position]
    corner, index, v = corner[seq], index[seq], values[seq]

    bound = np.full(shape, float(cap))
    flat = bound.reshape(-1)
    total = float(area.sum()) * float(cap)
    when, totals = [], [total]
    other_signs = [signs[j] for j in others]
    for a in range(0, len(seq), _CHUNK):
        b = min(a + _CHUNK, len(seq))
        # the bound at the corner is the largest of the block: nothing changes if it is <= v
        for p in a + np.flatnonzero(flat[corner[a:b]] > v[a:b]):
            if flat[corner[p]] <= v[p]:
                continue
            block = tuple(
                slice(None, c + 1) if s > 0 else slice(c, None) if s < 0 else slice(None)
                for c, s in zip(index[p].tolist(), other_signs)
            )
            old = bound[block]
            new = np.minimum(old, v[p])
            total -= float(np.sum(area[block] * (old - new)))
            bound[block] = new
            when.append(position[p])
            totals.append(total)
    return np.asarray(totals)[np.searchsorted(np.asarray(when, dtype=np.intp), included, "left")]


def _coordinate_problem(Z, order, upper, lower, signs, d, edges, points, cap, weights):
    """``(right, left)`` of :func:`optimal_cuts` for coordinate ``d``, summed over the tubes
    and the outputs ([makdesi2026rectangular], eqs. (15)-(18))."""
    right = np.zeros(len(points))
    left = np.zeros(len(points))
    for i in range(upper.shape[1]):
        s = signs[i]
        up = _summed_upper(Z, order, upper[:, i], s, d, edges, points, cap[1][i])
        # the lower bound of f is minus the upper bound of -f, which has the opposite signs
        lo = -_summed_upper(Z, order, -lower[:, i], -s, d, edges, points, -cap[0][i])
        # increasing in d: the largest value is at the right end, the smallest at the left;
        # decreasing: the other way round
        if s[d] >= 0:
            right += weights[i] * up
            left += weights[i] * lo
        else:
            right -= weights[i] * lo
            left -= weights[i] * up
    # exact sums are monotone; remove rounding
    return np.maximum.accumulate(right), np.maximum.accumulate(left)


# ------------------------------------------------------------------- several coordinates


def _value_range(value_range, upper, lower, m):
    if value_range is None:
        return lower.min(axis=0), upper.max(axis=0)
    lo, hi = (np.broadcast_to(np.asarray(a, float), (m,)).copy() for a in value_range)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
        raise ValueError("value_range must be finite with lo < hi for every output")
    return lo, hi


def _weights(output_weights, m):
    w = np.ones(m) if output_weights is None else np.asarray(output_weights, float)
    if w.shape != (m,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError(f"output_weights must be {m} positive numbers")
    return w


def _prepare(Z, R, w_lo, w_hi, signs, value_range, output_weights):
    Z, R = _as_data(Z, R)
    if len(Z) == 0:
        raise ValueError("at least one data point is needed")
    m = R.shape[1]
    w_lo, w_hi = _as_bounds(w_lo, w_hi, m)
    signs = normalize_signs(signs, m, Z.shape[1])
    upper, lower = R + (w_hi - w_lo), R - (w_hi - w_lo)
    cap = _value_range(value_range, upper, lower, m)
    # cutting the data cuts every bound to the range from both sides
    upper, lower = np.clip(upper, *cap), np.clip(lower, *cap)
    return Z, R, w_lo, w_hi, signs, upper, lower, cap, _weights(output_weights, m)


def partition_volume(
    Z, R, partition, w_lo=0.0, w_hi=0.0, signs=None, value_range=None, output_weights=None
) -> float:
    """Volume of the tightest model on ``partition``, eq. (8) of [makdesi2026rectangular].

    The model is :class:`ddma.PartitionedSimulatingMap` of the data ``(Z, R)``, with its
    bounds cut to ``value_range`` (see :func:`optimize_partition` for this and the other
    arguments). For several outputs, the weighted sum of the side lengths takes the place of
    the volume of the output box.
    """
    Z, R, w_lo, w_hi, signs, _, _, cap, weights = _prepare(
        Z, R, w_lo, w_hi, signs, value_range, output_weights
    )
    sigma = PartitionedSimulatingMap.from_data(Z, R, partition, w_lo, w_hi, signs, record=False)
    side = np.clip(sigma.upper, *cap) - np.clip(sigma.lower, *cap)
    total = side @ weights
    for e in reversed(partition.edges):
        total = total @ np.diff(e)
    return float(total)


def optimize_partition(
    Z,
    R,
    cells,
    lo=None,
    hi=None,
    w_lo=0.0,
    w_hi=0.0,
    signs=None,
    *,
    start="uniform",
    restarts: int = 0,
    seed=None,
    max_rounds: int = 20,
    tol: float = 1e-6,
    max_points: int | None = None,
    value_range=None,
    output_weights=None,
) -> OptimizedPartition:
    """Rectangular partition with a small volume of the data-driven model
    ([makdesi2026rectangular], Algorithm 2).

    Parameters
    ----------
    Z, R : data ``(K, n)`` and ``(K, m)`` of the unknown map, ``R = f(Z) + w``.
    cells : number of cells per coordinate (one number: the same for all).
    lo, hi : the box to partition; default: the smallest box around the data.
    w_lo, w_hi, signs : disturbance bounds and monotonicity signs, as in
        :meth:`ddma.PartitionedSimulatingMap.from_data`.
    start : ``"uniform"``, ``"quantile"`` (the same number of data points between two cuts) or
        a :class:`ddma.RectangularPartition` of ``[lo, hi]`` with ``cells`` cells.
    restarts : further starts from random data coordinates (drawn with ``seed``); the best
        result is returned.
    max_rounds, tol : stop after ``max_rounds`` passes over all coordinates, or when a pass
        lowers the volume by less than the factor ``tol``.
    max_points : try at most about this many data coordinates per coordinate as cuts, evenly
        spread in rank, and the present cuts (ddma's shortcut for large data sets: the bounds
        still use all data, but the best cuts of one coordinate are then only the best among
        those tried). Default: all, as in the source.
    value_range : ``(lo, hi)`` per output that the bounds are cut to in the criterion; default:
        the range of the data, widened by the disturbance. It only affects where the cuts go.
    output_weights : positive weight of each output in the criterion (default 1), for example
        one over its range when the outputs have different units.

    Returns an :class:`OptimizedPartition`. A coordinate with fewer distinct data coordinates
    inside the box than cuts gets all of them as cuts, so fewer cells, unless the start is as good.

    Example
    -------
    >>> import numpy as np
    >>> from ddma import PartitionedSimulatingMap
    >>> from ddma.methods.partition_optimization import optimize_partition
    >>> z = np.linspace(0, 1, 201)[:, None]
    >>> best = optimize_partition(z, z**8, cells=5)
    >>> bool(best.volume < 0.5 * best.history[0])  # against five equal cells
    True
    >>> model = PartitionedSimulatingMap.from_data(z, z**8, best.partition)
    """
    Z, R, w_lo, w_hi, signs, upper, lower, cap, weights = _prepare(
        Z, R, w_lo, w_hi, signs, value_range, output_weights
    )
    n = Z.shape[1]
    lo = Z.min(axis=0) if lo is None else np.broadcast_to(np.asarray(lo, float), (n,))
    hi = Z.max(axis=0) if hi is None else np.broadcast_to(np.asarray(hi, float), (n,))
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
        raise ValueError("the box [lo, hi] must be finite with lo < hi in every coordinate")
    cells = np.broadcast_to(np.asarray(cells), (n,))
    if np.any(cells < 1) or np.any(cells != np.floor(cells)):
        raise ValueError("cells must be positive whole numbers")
    cells = cells.astype(int)
    if max_rounds < 1 or restarts < 0:
        raise ValueError("max_rounds must be at least 1 and restarts at least 0")
    if max_points is not None and max_points < 1:
        raise ValueError("max_points must be at least 1")

    # Prop. 2: only cuts at data coordinates need to be tried
    points = []
    for j in range(n):
        inner = np.unique(Z[:, j])
        inner = inner[(inner > lo[j]) & (inner < hi[j])]
        if max_points is not None and inner.size > max_points:
            inner = inner[np.linspace(0, inner.size - 1, int(max_points)).astype(np.intp)]
        points.append(np.concatenate(([lo[j]], inner, [hi[j]])))
    order = [np.argsort(Z[:, j], kind="stable") for j in range(n)]
    data = (upper, lower, signs)
    rng = np.random.default_rng(seed)

    best = None
    for run in range(restarts + 1):
        edges = (
            _start(start, Z, lo, hi, cells, points)
            if run == 0
            else [_random_edges(p, k, rng) for p, k in zip(points, cells)]
        )
        volume = partition_volume(
            Z, R, RectangularPartition(edges), w_lo, w_hi, signs, value_range, weights
        )
        history, converged = [volume], False
        for _ in range(max_rounds):
            before = volume
            for d in range(n):
                x = points[d] if max_points is None else np.union1d(points[d], edges[d])
                right, left = _coordinate_problem(Z, order[d], *data, d, edges, x, cap, weights)
                cost, index, _ = optimal_cuts(x, right, left, min(cells[d], len(x) - 1))
                # a gain of rounding size must not move cuts that make no difference
                if cost < volume - _ROUNDING * abs(volume):
                    edges[d], volume = x[index], cost
                history.append(volume)
            if before - volume <= tol * abs(before):
                converged = True
                break
        if best is None or volume < best.volume:
            best = OptimizedPartition(
                RectangularPartition(edges), volume, tuple(history), converged, cap
            )
    return best


def _start(start, Z, lo, hi, cells, points):
    if isinstance(start, RectangularPartition):
        if start.shape != tuple(cells) or not (
            np.array_equal(start.lo, lo) and np.array_equal(start.hi, hi)
        ):
            raise ValueError("the start partition must have the given cells and box")
        return [e.copy() for e in start.edges]
    if start == "uniform":
        return [np.linspace(a, b, k + 1) for a, b, k in zip(lo, hi, cells)]
    if start == "quantile":
        edges = []
        for j, k in enumerate(cells):
            inside = np.sort(Z[(Z[:, j] > lo[j]) & (Z[:, j] < hi[j]), j])
            if inside.size == 0:
                edges.append(np.array([lo[j], hi[j]]))
                continue
            at = (np.arange(1, k) * inside.size) // k
            edges.append(np.concatenate(([lo[j]], np.unique(inside[at]), [hi[j]])))
        return edges
    raise ValueError("start must be 'uniform', 'quantile' or a RectangularPartition")


def _random_edges(points, k, rng):
    inner = points[1:-1]
    cuts = rng.choice(inner, size=min(k - 1, inner.size), replace=False)
    return np.concatenate(([points[0]], np.sort(cuts), [points[-1]]))
