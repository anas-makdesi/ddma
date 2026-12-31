"""Probabilities of boxes under a Gaussian law whose coordinates may depend on each other.

:class:`~ddma.core.GaussianNoise` has box probabilities for independent coordinates only. The
estimate of a Kalman filter (:class:`~ddma.core.GaussianFilter`) often jumps in several coordinates
at once: a correction of the position also corrects the speed. Here the coordinates are split into
**blocks** that do not depend on each other, and a block may have

- one coordinate: a difference of the normal distribution function;
- two coordinates: four values of the distribution function of a pair, :func:`pair_below`, from
  Owen's function (`owen1956tables`), or in closed form when both coordinates move
  together (one reading that corrects two states).

:class:`GridLanding` needs these probabilities exactly and refuses blocks of three or more
coordinates; :func:`set_probability_bounds` gives lower and upper bounds for any covariance.
All numbers are computed in double precision without outward rounding.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from ..geometry.sets import Box, UnionSet
from .noise import Normal1D, coordinate_range

__all__ = ["GridLanding", "pair_below", "set_probability_bounds"]


def _blocks(cov) -> list[np.ndarray]:
    """The groups of coordinates that depend on each other, in increasing order."""
    from scipy.sparse.csgraph import connected_components

    count, label = connected_components(cov != 0, directed=False)
    return [np.flatnonzero(label == b) for b in range(count)]


def _tidy(cov) -> np.ndarray:
    """The covariance with correlations up to 1e-14, which are rounding, set to zero."""
    std = np.sqrt(np.diag(cov))
    out = np.where(np.abs(cov) <= 1e-14 * np.outer(std, std), 0.0, cov)
    out[np.diag_indices(len(out))] = std**2
    return out


def pair_below(h, k, rho: float, rest: float) -> np.ndarray:
    """:math:`\\Pr(z_1 \\le h, z_2 \\le k)` for standard normal :math:`z_1, z_2` with correlation
    ``rho``; ``rest`` is :math:`\\sqrt{1 - \\rho^2}`, given separately because it cannot be computed
    accurately from a ``rho`` close to 1. Arrays are broadcast; infinite limits are allowed.

    For ``rest`` > 0 by Owen's function (`owen1956tables`); for ``rest`` = 0 the two are
    equal or opposite. Example: :math:`h = k = 0`, :math:`\\rho = 1/2` gives
    :math:`1/4 + \\arcsin(1/2) / (2 \\pi) = 1/3`."""
    from scipy.special import ndtr, owens_t

    h, k = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float))
    a, b = ndtr(h), ndtr(k)
    if rest < 1e-12:
        return np.minimum(a, b) if rho > 0 else np.maximum(a + b - 1.0, 0.0)
    finite = np.isfinite(h) & np.isfinite(k)
    x, y = np.where(finite, h, 0.0), np.where(finite, k, 0.0)

    def part(s, t):
        # T(s, (t - rho s) / (s rest)); the limit s -> 0 is a slope of plus or minus infinity
        top = t - rho * s
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            slope = np.where(s == 0.0, np.copysign(np.inf, top), top / (s * rest))
        return owens_t(s, slope)

    # signs instead of the product x y, which can underflow
    split = ((x < 0) & (y >= 0)) | ((x >= 0) & (y < 0))
    split &= (x != 0) & (y != 0) | (x + y < 0)
    p = 0.5 * (ndtr(x) + ndtr(y)) - part(x, y) - part(y, x) - 0.5 * split
    origin = (x == 0.0) & (y == 0.0)
    p = np.where(origin, 0.25 + np.arctan2(rho, rest) / (2 * np.pi), p)
    # with an infinite limit only the other coordinate counts, or nothing is below
    return np.clip(np.where(finite, p, np.minimum(a, b)), 0.0, np.minimum(a, b))


def _shape(factor) -> tuple:
    """Standard deviations, correlation and :math:`\\sqrt{1 - \\rho^2}` of two coordinates
    ``factor @ xi``."""
    s = np.linalg.norm(factor, axis=1)
    f = factor / s[:, None]
    # sqrt(1 - rho^2) is the part of the second row at a right angle to the first
    return (
        s,
        float(np.clip(f[0] @ f[1], -1.0, 1.0)),
        float(np.linalg.norm(f[1] - (f[0] @ f[1]) * f[0])),
    )


def _rectangles(a, b, rho, rest) -> np.ndarray:
    """Probabilities of the rectangles between neighbouring limits: ``a`` (I, m + 1) and ``b``
    (J, n + 1) hold the standardised limits; the result has shape (I, J, m, n)."""
    F = pair_below(a[:, None, :, None], b[None, :, None, :], rho, rest)
    return np.maximum(np.diff(np.diff(F, axis=2), axis=3), 0.0)


class GridLanding:
    """The landing probabilities of :math:`d + F \\xi`, :math:`\\xi` standard normal, in the boxes
    of a grid, for all points :math:`d` of another grid.

    - ``factor``: :math:`F` (n, m);
    - ``edges``: n increasing lists of edges; the boxes are half-open;
    - ``points``: n lists of coordinates; the points are all combinations.

    :meth:`mean` never builds the table of all pairs: it goes through the blocks one after the
    other, so six coordinates in three blocks of two cost little more than two.

    A coordinate that does not jump, at a point on an edge: rounding decides on which side it lands,
    so the lower of the two means is returned."""

    def __init__(self, factor, edges, points):
        from scipy.special import ndtr

        F = np.atleast_2d(np.asarray(factor, float))
        self.shape = tuple(len(e) - 1 for e in edges)
        self.points = tuple(len(p) for p in points)
        self.blocks = _blocks(_tidy(F @ F.T))
        self._weights = []
        for block in self.blocks:
            if block.size > 2:
                raise ValueError(
                    f"the coordinates {[int(i) for i in block]} of the jump depend on each other; "
                    "exact probabilities are available for at most two such coordinates"
                )
            e = [np.asarray(edges[i], float) for i in block]
            d = [np.asarray(points[i], float) for i in block]
            if block.size == 2:
                s, rho, rest = _shape(F[block])
                a, b = ((x - y[:, None]) / z for x, y, z in zip(e, d, s))
                W = _rectangles(a, b, rho, rest).reshape(len(d[0]) * len(d[1]), -1)
            else:
                s = np.linalg.norm(F[block[0]])
                away = e[0] - d[0][:, None]
                size = 1.0 + np.abs(e[0]).max() + np.abs(d[0]).max()
                if s <= 1e-10 * size:  # it stays where it is, up to rounding
                    sides = [
                        np.diff((away > t * size).astype(float), axis=1) for t in (-1e-9, 1e-9)
                    ]
                    self._weights.append(sides if np.any(sides[0] != sides[1]) else sides[:1])
                    continue
                # upper tails, so that far boxes keep their digits
                below, above = ndtr(away / s), ndtr(-away / s)
                W = np.where(away[:, :-1] > 0, -np.diff(above, axis=1), np.diff(below, axis=1))
            self._weights.append([np.maximum(W, 0.0)])

    def mean(self, value) -> np.ndarray:
        """The mean of ``value`` (one number per box, in the shape of the grid; zero outside) for
        every point, in the shape of the grid of points."""
        return np.minimum.reduce([self._mean(value, W) for W in product(*self._weights)])

    def _mean(self, value, weights) -> np.ndarray:
        order = np.concatenate(self.blocks)
        T = np.asarray(value, float).reshape(self.shape).transpose(order)
        for block, W in zip(self.blocks, weights):
            # the first axes are used up, the points are appended at the end
            T = np.tensordot(W, T.reshape(W.shape[1], *T.shape[block.size :]), axes=(1, 0))
            T = np.moveaxis(T, 0, -1).reshape(*T.shape[1:], *(self.points[i] for i in block))
        return T.transpose(np.argsort(order))


def _box_bounds(cov, box: Box, lo, hi) -> tuple:
    """Bounds of the probability of one box for a centre anywhere in ``[lo, hi]`` (rows)."""
    used = np.flatnonzero(np.isfinite(box.lo) | np.isfinite(box.hi))
    least, most = np.ones(len(lo)), np.ones(len(lo))
    if not used.size:
        return least, most
    C = _tidy(cov[np.ix_(used, used)])
    a, b, lo, hi = box.lo[used], box.hi[used], lo[:, used], hi[:, used]
    one = []
    for i in range(used.size):
        # the cells of a grid share their sides: compute each side once
        side, at = np.unique(np.stack([lo[:, i], hi[:, i]]), axis=1, return_inverse=True)
        law = Normal1D(0.0, np.sqrt(C[i, i]))
        p, q = coordinate_range(law, a[i], b[i], side[0], side[1], 1.0, 1.0)
        one.append((p[at.reshape(-1)], q[at.reshape(-1)]))
    for block in _blocks(C):
        # whatever the dependence: failing in one of the coordinates is no likelier than the sum
        low = np.maximum(1.0 - sum(1.0 - one[i][0] for i in block), 0.0)
        high = np.min([one[i][1] for i in block], axis=0)
        if block.size == 2:
            w, V = np.linalg.eigh(C[np.ix_(block, block)])
            s, rho, rest = _shape(V * np.sqrt(np.maximum(w, 0.0)))

            def inside(c, grow=0.0, block=block, s=s, rho=rho, rest=rest):
                # the rectangle seen from each centre; one pair of limits per row
                p, q = ((a[block] - grow - c) / s).T, ((b[block] + grow - c) / s).T
                at = [pair_below(x, y, rho, rest) for x in (p[0], q[0]) for y in (p[1], q[1])]
                return at[3] - at[1] - at[2] + at[0]

            x, y = lo[:, block], hi[:, block]
            corners = [np.stack([p[:, 0], q[:, 1]], axis=1) for p in (x, y) for q in (x, y)]
            low = np.maximum(low, np.min([inside(c) for c in corners], axis=0))
            high = np.minimum(high, inside(0.5 * (x + y), 0.5 * (y - x)))
        least, most = least * low, most * high
    return np.clip(least, 0.0, 1.0), np.clip(most, 0.0, 1.0)


def _parts(S) -> tuple:
    """The boxes of a :class:`~ddma.core.Box` or a :class:`~ddma.core.UnionSet` of boxes."""
    parts = S.members if isinstance(S, UnionSet) else (S,)
    if not all(isinstance(p, Box) for p in parts):
        raise TypeError("needs a Box or a UnionSet of boxes")
    return tuple(parts)


def _apart(boxes) -> bool:
    """Whether no two of the boxes touch."""
    return all(
        np.any((p.hi < q.lo) | (q.hi < p.lo)) for i, p in enumerate(boxes) for q in boxes[:i]
    )


def set_probability_bounds(cov, S, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """``(least, most)``: bounds of :math:`\\Pr(m + e \\in S)`, :math:`e \\sim N(0, \\text{cov})`,
    that hold for every centre :math:`m` in the box ``[lo, hi]`` (one box per row).

    ``S`` is a :class:`~ddma.core.Box` or a :class:`~ddma.core.UnionSet` of boxes; coordinates in
    which a box is infinite do not count. Per block of dependent coordinates of a box:

    - one coordinate: the exact range (R-0090);
    - two: the lowest value is at a corner of ``[lo, hi]``, because the probability is a
      log-concave function of the centre (`prekopa1973logarithmic`); the highest is at most the
      probability, from the middle, of the box made larger by half the size of ``[lo, hi]``;
    - any number: at least one minus the sum of the probabilities of missing in each coordinate,
      at most the smallest probability of a coordinate.

    Several boxes: at most the sum; at least the sum if no two of them touch, else the largest."""
    cov = np.atleast_2d(np.asarray(cov, float))
    lo, hi = (np.atleast_2d(np.asarray(v, float)) for v in (lo, hi))
    boxes = _parts(S)
    each = [_box_bounds(cov, p, lo, hi) for p in boxes]
    least = np.stack([p for p, _ in each])
    least = least.sum(axis=0) if _apart(boxes) else least.max(axis=0)
    return np.minimum(least, 1.0), np.minimum(sum(p for _, p in each), 1.0)
