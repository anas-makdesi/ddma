"""Markov chains with an error from the slope of the density (Soudjani and Abate 2013, #29, M4.6).

A random system :math:`x^+ \\sim t(\\cdot \\mid x)` without inputs is replaced by a finite Markov
chain with one representative state per cell of the safe set :math:`S`. The probability of staying
in :math:`S` for :math:`N` steps, computed on the chain, is wrong by at most

.. math:: E = N \\max_i \\sum_j k(i, j) \\, \\mathcal L(A_j), \\qquad
   k(i, j) \\ge |t(\\bar x \\mid x) - t(\\bar x \\mid x')| \\quad
   \\text{for } x, x' \\in A_i, \\ \\bar x \\in A_j

(`soudjani2013adaptive`, Thms. 3.3, 3.4 and eq. (3.13); theory page ``R-0102``). The grid is
refined where this error is large (Algs. 3 and 4 of the source).

- :class:`GaussianSlopes` bounds :math:`k(i, j)` for
  :math:`x^+ = f_0(x) + s(x) \\odot \\varsigma` with independent Gaussian noise, whose size may
  depend on the state. The source maximises the slope numerically; ddma bounds it in closed form,
  so the error is a bound also when a maximum is hard to find.
- :func:`cell_errors` gives the error of every cell, :func:`uniform_grid` (Alg. 2) and
  :func:`adaptive_grid` (Algs. 3, 4) a grid for a wanted error.
- :func:`density_abstraction` builds the chain and its guarantee;
  :meth:`DensityAbstraction.safety` the probability with its bounds.

The kinds of bound (``kind=``); ``"norm"`` and ``"cell"`` are not ordered, both are at least
``"directional"``, and that is at least ``"range"``:

``"norm"``
    largest :math:`\\|\\partial t / \\partial x\\|` times the diameter of the cell, (3.7), or with
    ``scaling`` :math:`P` its rescaled form (3.8);
``"cell"``
    (3.8) with :math:`P` proportional to the edges of the cell, as in (6.4);
``"directional"``
    the largest change along the cell, (3.9);
``"range"``
    largest minus smallest density, (3.12), where that is smaller than ``"directional"``;
``"variation"``
    half of the integral of :math:`|t(\\bar x \\mid x) - t(\\bar x \\mid x')|` in (3.14), taken
    over the whole space and not only over the safe set. Needs no volume and no slope. Good when
    the noise is small beside the safe set, worse than the others when it is large.

Modes that switch at random (Secs. 4 and 6.2.2 of the source): :func:`mode_density_abstraction`,
theory page ``R-0286``.

Not covered: inputs to choose (give one fixed input, or the closed loop as the system), worst-case
disturbances, a grid of its own for each random mode.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..core import (
    AdaptiveBoxPartition,
    Assumption,
    Box,
    Citation,
    Guarantee,
    LandingProbability,
    MarkovTransitions,
    Normal1D,
    ProbabilityError,
)
from ..core.finite_model.random_modes import (
    JumpSystem,
    ModeChances,
    ModeTransitions,
    _chance_assumptions,
    _table_chances,
    _weight_mean,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.builders import Scope
from ..core.relation.probability_errors import total_variation_bound

__all__ = [
    "KINDS",
    "DensityAbstraction",
    "GaussianSlopes",
    "ModeDensityAbstraction",
    "SafetyEstimate",
    "adaptive_grid",
    "cell_errors",
    "density_abstraction",
    "mode_density_abstraction",
    "uniform_grid",
]

SOURCE = "soudjani2013adaptive"
RESULT = "R-0102"
MODES = "R-0286"
KINDS = ("norm", "cell", "directional", "range", "variation")
SCOPE = Scope(disturbance="none", random_noise="any", needs=(LandingProbability,))

_C = 1.0 / np.sqrt(2.0 * np.pi)
_PAIRS = 2_000_000  # (cell, cell) pairs computed at once


# ------------------------------------------------------------------ one Gaussian coordinate


def _gauss(a, s):
    """Density of N(0, s^2) at distance ``a``."""
    return _C * np.exp(-0.5 * (a / s) ** 2) / s


def _distance(lo, hi):
    """Smallest and largest |r| for r in [lo, hi]."""
    a, b = np.abs(lo), np.abs(hi)
    return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(a, b)), np.maximum(a, b)


def _density_range(a1, a2, s1, s2):
    """Exact range of the density for a distance in [a1, a2] and a size in [s1, s2]. It falls
    with the distance; as a function of the size it rises up to size = distance, then falls."""
    return np.minimum(_gauss(a2, s1), _gauss(a2, s2)), _gauss(a1, np.clip(a1, s1, s2))


def _mean_slope(a1, a2, s1, s2):
    """Largest |d density / d mean| = a s^-2 density. No critical point inside the box
    (distance = s and s^2 = distance^2 / 3 exclude each other), so it lies on an edge."""

    def f(a, s):
        return a / s**2 * _gauss(a, s)

    r = 1.0 / np.sqrt(3.0)
    return np.maximum.reduce(
        [
            f(np.clip(s1, a1, a2), s1),
            f(np.clip(s2, a1, a2), s2),
            f(a1, np.clip(r * a1, s1, s2)),
            f(a2, np.clip(r * a2, s1, s2)),
        ]
    )


def _size_slope(a1, a2, s1, s2):
    """Largest |d density / d size| = |(a/s)^2 - 1| density / s, on an edge as well: critical
    for a = 0, a^2 = 3 s^2 (fixed size) and (a/s)^2 = (5 +- sqrt 17)/2 (fixed distance)."""

    def f(a, s):
        return np.abs((a / s) ** 2 - 1.0) * _gauss(a, s) / s

    out = [f(a, s) for s in (s1, s2) for a in (a1, a2, np.clip(np.sqrt(3.0) * s, a1, a2))]
    for q in ((5 - np.sqrt(17)) / 2, (5 + np.sqrt(17)) / 2):
        out += [f(a, np.clip(a / np.sqrt(q), s1, s2)) for a in (a1, a2)]
    return np.maximum.reduce(out)


class GaussianSlopes:
    """Bounds on how much the density of the next state changes over a cell, for
    :math:`x^+ = f_0(x, u) + s(x, u) \\odot \\varsigma` with independent Gaussian noise without a
    cut-off and a fixed input :math:`u`.

    - ``system``: a :class:`~ddma.core.StochasticSystem` from ``from_nominal`` with bounds of the
      noise-free part (and of the noise size) over a cell, no disturbance, no clipping;
    - ``mean_slope``: :math:`\\partial f_0 / \\partial x`, a matrix (n, n), or a function
      ``(x_lo, x_hi) -> (lo, hi)`` that bounds it over rows of boxes, arrays (k, n, n);
    - ``scale_slope``: the same for :math:`\\partial s / \\partial x`; required when the noise size
      is a function of the state, otherwise zero;
    - ``u``: the fixed input of a system with inputs.

    The slopes are taken from the caller and are an assumption of the guarantee."""

    def __init__(self, system, mean_slope, scale_slope=None, *, u=None):
        SCOPE.require(system)
        form = system.noise_form
        laws = getattr(system.law, "components", None)
        if form is None or form.clip_to is not None or not laws or not form.has_range:
            raise TypeError(
                "GaussianSlopes needs x+ = f0(x) + s(x) * noise without clipping, with bounds of "
                "f0 and s over a cell (StochasticSystem.from_nominal, nominal_box, scale_box)"
            )
        for c in laws:
            if not isinstance(c, Normal1D) or np.isfinite(c.lower) or np.isfinite(c.upper):
                raise TypeError("the noise must be Gaussian without a cut-off")
            if c.std == 0:
                raise ValueError("a coordinate without noise has no density")
        if callable(form.scale) and scale_slope is None:
            raise ValueError("the noise size depends on the state: give scale_slope")
        n = system.n_x
        if u is None and system.n_u:
            raise ValueError("a chain has no inputs: give one fixed input u, or the closed loop")
        self.system, self.n = system, n
        self.u = np.zeros(0) if u is None else np.ravel(np.asarray(u, float))
        if self.u.size != system.n_u:
            raise ValueError(f"u must have {system.n_u} entries")
        self._form = form
        self._m0 = np.array([c.mean for c in laws])
        self._s0 = np.array([c.std for c in laws])
        self.mean_slope = self._slope(mean_slope, "mean_slope")
        self.scale_slope = None if scale_slope is None else self._slope(scale_slope, "scale_slope")

    def _slope(self, J, name):
        if callable(J):
            return J
        J = np.asarray(J, float)
        if J.shape != (self.n, self.n) or not np.all(np.isfinite(J)):
            raise ValueError(f"{name} must be a finite matrix ({self.n}, {self.n}) or a function")
        return J

    def _slope_box(self, J, lo, hi):
        if not callable(J):
            J = np.broadcast_to(J, (len(lo), self.n, self.n))
            return J, J
        a, b = (np.asarray(v, float) for v in J(lo, hi))
        shape = (len(lo), self.n, self.n)
        if a.shape != shape or b.shape != shape or not np.all(a <= b):
            raise ValueError(f"a slope function must return lo <= hi of shape {shape}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("no finite bounds of the slope on some cell")
        return a, b

    def _cells(self, lo, hi):
        """Per cell: range of the mean, range of the standard deviation, and the largest absolute
        slopes of both, arrays (k, n) and (k, n, n)."""
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        u = np.broadcast_to(self.u, (len(lo), self.u.size))
        m1, m2 = self._form.nominal_box(lo, hi, u, u)
        s1, s2 = self._form.scale_bounds(lo, hi, u, u)
        a, b = s1 * self._m0, s2 * self._m0
        m1, m2 = m1 + np.minimum(a, b), m2 + np.maximum(a, b)
        if not all(np.all(np.isfinite(v)) for v in (m1, m2, s1, s2)):
            raise ValueError("no finite bounds of the mean and the noise size on some cell")
        if not np.all(s1 * self._s0 > 0):
            raise ValueError("the noise size must be positive on every cell (no density otherwise)")
        J1, J2 = self._slope_box(self.mean_slope, lo, hi)
        Q = None
        if self.scale_slope is not None:
            q1, q2 = self._slope_box(self.scale_slope, lo, hi)
            a, b = q1 * self._m0[:, None], q2 * self._m0[:, None]
            J1, J2 = J1 + np.minimum(a, b), J2 + np.maximum(a, b)
            Q = np.maximum(np.abs(q1), np.abs(q2)) * self._s0[:, None]
        exact = np.array_equal(J1, J2)  # keep the signs: the spectral norm below is then smaller
        J = J1 if exact else np.maximum(np.abs(J1), np.abs(J2))
        return m1, m2, s1 * self._s0, s2 * self._s0, J, Q

    def change(self, lo, hi, to_lo, to_hi, kind: str = "directional", scaling=None) -> np.ndarray:
        """:math:`k(i, j)`, shape (K, J): bounds on
        :math:`|t(\\bar x \\mid x) - t(\\bar x \\mid x')|` for all :math:`x, x'` in the box
        ``[lo, hi]`` (K rows) and all :math:`\\bar x` in ``[to_lo, to_hi]`` (J rows). ``kind`` and
        ``scaling`` as in the module; not for ``"variation"``, which is no bound per target
        (:meth:`variation`)."""
        P = _check_kind(kind, scaling, self.n)
        if kind == "variation":
            raise ValueError("'variation' is one number per cell: use the method variation")
        lo, hi, to_lo, to_hi = (np.atleast_2d(np.asarray(v, float)) for v in (lo, hi, to_lo, to_hi))
        out = np.empty((len(lo), len(to_lo)))
        step = max(1, _PAIRS // max(len(to_lo), 1))
        for at in range(0, len(lo), step):
            k = slice(at, at + step)
            out[k] = self._change(lo[k], hi[k], to_lo, to_hi, kind, P)
        return out

    def _change(self, lo, hi, to_lo, to_hi, kind, P):
        m1, m2, s1, s2, J, Q = self._cells(lo, hi)
        d, n = hi - lo, self.n
        # the targets are products of few different intervals: every exponential is computed once
        # per cell and interval, then looked up
        low, high, slope, size, near, far = ([] for _ in range(6))
        for i in range(n):
            ends, at = np.unique(np.stack([to_lo[:, i], to_hi[:, i]]), axis=1, return_inverse=True)
            at = np.ravel(at)
            a1, a2 = _distance(ends[0] - m2[:, i, None], ends[1] - m1[:, i, None])
            s = (s1[:, i, None], s2[:, i, None])
            p, q = _density_range(a1, a2, *s)
            high.append(q[:, at])
            slope.append(_mean_slope(a1, a2, *s)[:, at])
            if kind == "range":
                low.append(p[:, at])
            if Q is not None:
                size.append(_size_slope(a1, a2, *s)[:, at])
            else:
                near.append(((a1 / s[0]) ** 2)[:, at])
                far.append(((a2 / s[0]) ** 2)[:, at])
        # |dt/dx_k| <= sum_i prod_{m != i} max phi_m (|dmu_i/dx_k| D_i + |dsigma_i/dx_k| E_i)
        g = [np.zeros(high[0].shape) for _ in range(n)]
        for i in range(n):
            rest = np.ones(high[0].shape)
            for m in range(n):
                if m != i:
                    rest *= high[m]
            for k in range(n):
                if np.any(J[:, i, k]):
                    g[k] += rest * slope[i] * np.abs(J[:, i, k, None])
                if Q is not None and np.any(Q[:, i, k]):
                    g[k] += rest * size[i] * Q[:, i, k, None]
        scale = d if kind != "norm" else np.broadcast_to(P, d.shape)
        length = np.sqrt(np.sum((d / scale) ** 2, axis=1))
        norm = np.sqrt(sum((g[k] * scale[:, k, None]) ** 2 for k in range(n)))
        if Q is None:
            # constant noise size on the cell: |P J' z / sigma| t <= |J P / sigma| |z| t, and
            # |z| exp(-|z|^2/2) is largest at |z| = 1
            z = np.clip(1.0, np.sqrt(sum(near)), np.sqrt(sum(far)))
            peak = np.prod(_C / s1, axis=1)[:, None] * z * np.exp(-0.5 * z**2)
            M = J * scale[:, None, :] / s1[:, :, None]
            norm = np.minimum(norm, np.linalg.norm(M, 2, axis=(1, 2))[:, None] * peak)
        out = norm * length[:, None]
        if kind in ("directional", "range"):
            out = np.minimum(out, sum(g[k] * d[:, k, None] for k in range(n)))
        if kind == "range":
            out = np.minimum(out, np.prod(high, axis=0) - np.prod(low, axis=0))
        return out

    def variation(self, lo, hi) -> np.ndarray:
        """Per box a bound on the total variation distance
        :math:`\\frac12 \\int |t(\\bar x \\mid x) - t(\\bar x \\mid x')| \\, d\\bar x` over all
        :math:`x, x'` of the box: half of the integral in (3.14), here over the whole space.

        Let :math:`\\gamma_l` be the width of the mean's range divided by the smallest size
        :math:`\\sigma_1`, and :math:`w_l = 2\\varphi(1) \\ln(\\sigma_2/\\sigma_1)`. Moving the mean
        costs at most :math:`2\\Phi(\\|\\gamma\\| / 2) - 1` (`vanhuijgevoort2020similarity`,
        Lemma 6), changing the sizes at most :math:`1 - \\prod_l (1 - w_l)`. The bound is their
        sum or, where that is smaller,
        :math:`1 - \\prod_l (2 - 2\\Phi(\\gamma_l / 2) - w_l)`, every factor at least 0
        [elementary, R-0102]. For noise of constant size it is the first term alone."""
        from math import erf

        m1, m2, s1, s2, _, _ = self._cells(lo, hi)
        moved = np.vectorize(lambda g: erf(g / np.sqrt(8.0)), otypes=[float])  # 2 Phi(g/2) - 1
        g = (m2 - m1) / s1
        w = 2.0 * _C * np.exp(-0.5) * np.log(s2 / s1)

        def any_differs(v):  # independent coordinates, each differing with probability v_l
            return 1.0 - np.prod(1.0 - np.minimum(v, 1.0), axis=1)

        joint = moved(np.linalg.norm(g, axis=1)) + any_differs(w)
        return np.minimum(joint, any_differs(moved(g) + w))


def _check_kind(kind, scaling, n):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if scaling is None:
        return np.ones(n)
    if kind != "norm":
        raise ValueError("scaling belongs to kind='norm' (3.8); the others scale themselves")
    P = np.asarray(scaling, float)
    if P.shape != (n,) or not np.all(np.isfinite(P)) or np.any(P <= 0):
        raise ValueError(f"scaling must hold {n} positive numbers, the diagonal of P")
    return P


# ------------------------------------------------------------------ errors and grids


def _positive_steps(horizon) -> int:
    if horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    return int(horizon)


def _errors(slopes, lo, hi, S_lo, S_hi, kind, scaling, pairwise):
    """Error per step of the cells ``[lo, hi]`` when the targets are all cells (``S_lo``,
    ``S_hi`` arrays of boxes) or, for ``pairwise=False``, the one box they give."""
    if kind == "variation":
        return slopes.variation(lo, hi)
    if not pairwise:
        S_lo, S_hi = S_lo.min(axis=0, keepdims=True), S_hi.max(axis=0, keepdims=True)
    volume = np.prod(S_hi - S_lo, axis=1)
    out = np.empty(len(lo))
    step = max(1, _PAIRS // len(S_lo))
    for at in range(0, len(lo), step):
        k = slice(at, at + step)
        out[k] = slopes.change(lo[k], hi[k], S_lo, S_hi, kind, scaling) @ volume
    return out


def cell_errors(
    slopes: GaussianSlopes, partition, horizon: int, *, kind: str = "range", scaling=None,
    pairwise: bool = True,
) -> np.ndarray:  # fmt: skip
    """:math:`N \\sum_j k(i, j) \\mathcal L(A_j)` for every cell :math:`i` of ``partition``, whose
    cells make up the safe set. The largest entry bounds the error of the chain
    (`soudjani2013adaptive`, Thm. 3.4). ``pairwise=False`` takes one :math:`k(i)` for all targets
    (Assumption 3, Thm. 3.6): cheaper and larger. For ``kind="variation"`` it is :math:`N` times
    the total variation bound."""
    _check_kind(kind, scaling, slopes.n)
    N = _positive_steps(horizon)
    lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
    return N * _errors(slopes, lo, hi, lo, hi, kind, scaling, pairwise)


def _root(S) -> RectangularPartition:
    if isinstance(S, Box):
        return RectangularPartition.uniform(S.lo, S.hi, np.ones(S.dim, dtype=int))
    if isinstance(S, RectangularPartition):
        return S
    raise TypeError("the safe set must be a Box, or a RectangularPartition of it to start from")


def uniform_grid(
    slopes: GaussianSlopes, S: Box, horizon: int, eps: float, *, max_cells: int = 1_000_000
) -> RectangularPartition:
    """Alg. 2 of `soudjani2013adaptive`: equal cells, as close to cubes as ``S`` allows, with a
    diameter :math:`\\delta \\le \\epsilon / (N h \\mathcal L(S))`, :math:`h` one bound of
    :math:`\\|\\partial t / \\partial x\\|` for all of :math:`S` (Thm. 3.2)."""
    N, lo, hi = _positive_steps(horizon), S.lo[None], S.hi[None]
    if not eps > 0:
        raise ValueError("eps must be positive")
    side = hi[0] - lo[0]
    # kind "norm" is h times the diameter of S
    h = slopes.change(lo, hi, lo, hi, "norm")[0, 0] / np.linalg.norm(side)
    need = N * h * np.prod(side)
    edge = np.inf if need == 0 else eps / need / np.sqrt(side.size)
    cells = np.maximum(np.ceil(side / edge * (1 - 1e-12)), 1.0)
    if np.prod(cells) > max_cells:
        raise ValueError(f"the grid needs {np.prod(cells):.3g} cells, more than max_cells")
    return RectangularPartition.uniform(S.lo, S.hi, cells.astype(int))


def adaptive_grid(
    slopes: GaussianSlopes, S, horizon: int, eps: float, *, kind: str = "directional",
    scaling=None, pairwise: bool = True, cut: str = "worst", max_cells: int = 100_000,
) -> AdaptiveBoxPartition:  # fmt: skip
    """Cut the safe set where the error is large until every cell has an error of at most ``eps``.

    - ``S``: the safe set, a :class:`~ddma.core.Box`, or a grid of it to start from;
    - ``pairwise``, ``cut``: the defaults are Alg. 3: one constant per pair of cells (Assumption 2),
      and only the worst cell is cut in each round, which gives the fewest cells.
      ``pairwise=False, cut="above"`` is Alg. 4: one constant per cell (Assumption 3), and all
      cells above ``eps`` are cut, which is much faster. ``pairwise=True, cut="above"`` is the
      mixture the source suggests at the end of Sec. 6.1.1;
    - ``kind``, ``scaling``: the bound, as in the module. A cell is halved along its longest edge,
      measured after dividing by ``scaling``; for coordinates with very different units use
      ``kind="norm"`` with ``scaling`` the half edges of ``S``, as the source does.

    ValueError when ``max_cells`` cells are not enough (`soudjani2013adaptive`, Algs. 3, 4)."""
    P = _check_kind(kind, scaling, slopes.n)
    if cut not in ("worst", "above"):
        raise ValueError("cut must be 'worst' or 'above'")
    N, root = _positive_steps(horizon), _root(S)
    if not eps > 0:
        raise ValueError("eps must be positive")
    if root.ndim != slopes.n:
        raise ValueError(f"the safe set must have dimension {slopes.n}")
    tree = _Tree(root, max_cells)
    if cut == "above":
        _all_above(tree, slopes, N, eps, kind, scaling, P, pairwise)
    else:
        _worst_first(tree, slopes, N, eps, kind, scaling, P, pairwise)
    return tree.partition()


class _Tree:
    """Boxes and cuts while a grid grows; node numbers never change."""

    def __init__(self, root, max_cells):
        lo, hi = root.cell_boxes(np.arange(root.n_cells))
        if len(lo) > max_cells:
            raise ValueError(f"the start grid has more than max_cells = {max_cells} cells")
        size = 2 * int(max_cells) + 2
        self.root, self.max_cells, self.n = root, int(max_cells), len(lo)
        self.lo, self.hi = np.empty((size, root.ndim)), np.empty((size, root.ndim))
        self.lo[: self.n], self.hi[: self.n] = lo, hi
        self.axis = np.full(size, -1)
        self.child, self.second = np.full(size, -1), np.full(size, -1)
        self.n_leaves = self.n

    def cut(self, v, P):
        """Halve the nodes ``v`` along the longest edge; the numbers of the two halves."""
        if self.n_leaves + v.size > self.max_cells:
            raise ValueError(f"the wanted error needs more than max_cells = {self.max_cells} cells")
        axis = np.argmax((self.hi[v] - self.lo[v]) / P, axis=1)
        a = self.n + np.arange(v.size)
        b = a + v.size
        for c in (a, b):
            self.lo[c], self.hi[c] = self.lo[v], self.hi[v]
        mid = 0.5 * (self.lo[v, axis] + self.hi[v, axis])
        self.hi[a, axis] = self.lo[b, axis] = mid
        self.axis[v], self.child[v], self.second[v] = axis, a, b
        self.n += 2 * v.size
        self.n_leaves += v.size
        return a, b

    def partition(self) -> AdaptiveBoxPartition:
        """The leaves as a partition: the cuts are repeated, all cells of one axis at a time."""
        out, node = AdaptiveBoxPartition(self.root), np.arange(self.root.n_cells)
        while np.any(self.axis[node] >= 0):
            for i in range(self.root.ndim):
                q = self.axis[node] == i
                if not q.any():
                    continue
                out = out.split(np.flatnonzero(q), axes=[i])
                wide = np.repeat(node, 1 + q)
                first = np.cumsum(np.append(0, 1 + q))[:-1][q]
                wide[first], wide[first + 1] = self.child[node[q]], self.second[node[q]]
                node = wide
        return out


def _all_above(tree, slopes, N, eps, kind, scaling, P, pairwise):
    """The cut of Alg. 4. With one constant per cell only new cells need a new error; with one per
    pair the targets of every cell have changed."""
    S_lo, S_hi = tree.root.lo[None], tree.root.hi[None]
    v = np.arange(tree.n)
    while True:
        lo, hi = tree.lo[v], tree.hi[v]
        to = (lo, hi) if pairwise else (S_lo, S_hi)
        above = N * _errors(slopes, lo, hi, *to, kind, scaling, pairwise) > eps
        if not above.any():
            return
        new = np.concatenate(tree.cut(v[above], P))
        v = np.concatenate([v[~above], new]) if pairwise else new


def _worst_first(tree, slopes, N, eps, kind, scaling, P, pairwise):
    """The cut of Alg. 3. Cutting cell i changes column i of k(i, j), so every error is updated by
    the difference; at the end the errors are computed afresh, and the loop goes on if one is above
    eps."""
    leaves = np.empty(tree.max_cells + 1, dtype=np.intp)
    err = np.empty(tree.max_cells + 1)
    m = tree.n
    leaves[:m] = np.arange(m)
    columns = pairwise and kind != "variation"

    def errors(v):
        w = leaves[:m]
        to = (tree.lo[w], tree.hi[w]) if columns else (tree.root.lo[None], tree.root.hi[None])
        return _errors(slopes, tree.lo[v], tree.hi[v], *to, kind, scaling, pairwise)

    err[:m] = errors(leaves[:m])
    fresh = True
    while True:
        i = int(np.argmax(err[:m]))
        if not N * err[i] > eps:
            if fresh:
                return
            err[:m] = errors(leaves[:m])
            fresh = True
            continue
        new = np.concatenate(tree.cut(leaves[i : i + 1], P))
        if columns:
            v, w = leaves[:m], np.array([leaves[i], *new])
            k = slopes.change(tree.lo[v], tree.hi[v], tree.lo[w], tree.hi[w], kind, scaling)
            k = k * np.prod(tree.hi[w] - tree.lo[w], axis=1)
            err[:m] += k[:, 1] + k[:, 2] - k[:, 0]
            fresh = False
        leaves[i], leaves[m] = new
        m += 1
        err[[i, m - 1]] = errors(new)


# ------------------------------------------------------------------ the chain


@dataclass(frozen=True, eq=False)
class SafetyEstimate:
    """The probability of staying in the safe set for ``horizon`` steps, per cell.

    ``value`` is that of the chain; the system's, from every state of the cell, lies in
    ``[lower, upper]``. ``error`` is the bound the two come from (it can exceed 1; it then says
    nothing)."""

    value: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    error: float
    horizon: int
    guarantee: Guarantee


@dataclass(frozen=True, eq=False)
class DensityAbstraction:
    """The Markov chain of `soudjani2013adaptive`, Alg. 1, and its error.

    - ``partition``: the cells of the safe set; ``representatives`` (K, n): the state each cell is
      represented by, its centre;
    - ``chain``: a :class:`~ddma.core.MarkovTransitions` with one input, states
      :math:`0, \\dots, K - 1` for the cells and :math:`K` for everything outside the safe set,
      where the chain stays;
    - ``cell_error``: the error per step of each cell; ``dropped``: the largest probability per
      step that was moved to the outside state because of ``drop_below``."""

    system: object
    partition: object
    representatives: np.ndarray
    chain: MarkovTransitions
    cell_error: np.ndarray
    dropped: float
    kind: str
    assumptions: tuple

    def error(self, horizon: int) -> float:
        """Bound on the error of the safety probability within ``horizon`` steps."""
        N = _positive_steps(horizon)
        return float(N * (np.max(self.cell_error) + self.dropped))

    def safety(self, horizon: int) -> SafetyEstimate:
        """The probability of staying in the safe set for ``horizon`` steps and its bounds."""
        N, K = _positive_steps(horizon), self.partition.n_cells
        value = self.chain.safety_probability(np.arange(K + 1) < K, N).lower[:K]
        e = self.error(N)
        half = self.kind == "variation"
        guarantee = Guarantee(
            ProbabilityError("safety", N, e),
            assumptions=self.assumptions,
            sources=(
                (
                    Citation(SOURCE, "eq. (3.14)"),
                    Citation("vanhuijgevoort2020similarity", "Lemma 6"),
                )
                if half
                else (Citation(SOURCE, "Thm. 3.4 with eq. (3.13)"),)
            ),
            results=(RESULT, "R-0096"),
            note="noise independent over time; the bound on the density in closed form is "
            "elementary (R-0102); not rounded outward",
        )  # fmt: skip
        return SafetyEstimate(
            value, np.maximum(value - e, 0.0), np.minimum(value + e, 1.0), e, N, guarantee
        )

    def index_of(self, x) -> np.ndarray:
        """The cell of each row of ``x`` (states of the safe set)."""
        return self.partition.index_of(np.atleast_2d(x))


def density_abstraction(
    slopes: GaussianSlopes, partition, *, kind: str = "range", scaling=None, pairwise: bool = True,
    drop_below: float = 0.0,
) -> DensityAbstraction:  # fmt: skip
    """The Markov chain with one representative state per cell of the safe set and the bound on its
    error (`soudjani2013adaptive`, Alg. 1, Thm. 3.4).

    - ``partition``: a grid whose cells make up the safe set exactly: a
      :class:`~ddma.core.RectangularPartition` or the result of :func:`adaptive_grid`;
    - ``kind``, ``scaling``, ``pairwise``: the bound (:func:`cell_errors`). ``"range"`` or
      ``"variation"`` is meant for this last step, after a grid was found with a cheaper one, as in
      the source;
    - ``drop_below``: transition probabilities below this number count as leaving the safe set
      (Sec. 5.2 of the source, which gives no error for it). The probability moved is added to the
      error."""
    if not 0.0 <= drop_below < 1.0:
        raise ValueError("drop_below must lie in [0, 1)")
    per_step = cell_errors(slopes, partition, 1, kind=kind, scaling=scaling, pairwise=pairwise)
    K = partition.n_cells
    lo, hi = partition.cell_boxes(np.arange(K))
    volume = np.sum(np.prod(hi - lo, axis=1))
    if volume > np.prod(hi.max(axis=0) - lo.min(axis=0)) * (1 + 1e-9):
        raise ValueError("the boxes of the partition overlap: its cells must be boxes")
    z = 0.5 * (lo + hi)
    count, idx, prob, dropped = np.empty(K + 1, np.int64), [], [], 0.0
    step = max(1, _PAIRS // K)
    for at in range(0, K, step):
        zs = z[at : at + step]
        u = np.broadcast_to(slopes.u, (len(zs), slopes.u.size))
        p = np.asarray(slopes.system.landing_probability(zs, u, (lo, hi)))
        keep = (p > 0) & (p >= drop_below)
        dropped = max(dropped, float(np.max(np.sum(np.where(keep, 0.0, p), axis=1))))
        p = np.where(keep, p, 0.0)
        out = np.maximum(1.0 - p.sum(axis=1), 0.0)
        p = np.column_stack([p, out])
        row, col = np.nonzero(p)
        count[at : at + len(zs)] = np.bincount(row, minlength=len(zs))
        idx.append(col)
        prob.append(p[row, col])
    count[K] = 1
    idx.append(np.array([K]))
    prob.append(np.ones(1))
    ptr = np.append(0, np.cumsum(count))
    chain = MarkovTransitions(1, ptr, np.concatenate(idx), np.concatenate(prob))
    assumptions = ()
    if kind != "variation":
        assumptions = (
            Assumption(
                "density_slope",
                "df0/dx and ds/dx lie in the given bounds on every cell of the safe set",
                parameters={
                    "mean_slope": "function" if callable(slopes.mean_slope) else slopes.mean_slope,
                    "scale_slope": "function" if callable(slopes.scale_slope)
                    else slopes.scale_slope,
                },
                source=Citation(SOURCE, "Assumption 2" if pairwise else "Assumption 3"),
            ),
        )  # fmt: skip
    return DensityAbstraction(
        slopes.system, partition, z, chain, per_step, dropped, kind, assumptions
    )


# ------------------------------------------------------------------ modes that switch at random


@dataclass(frozen=True, eq=False)
class ModeDensityAbstraction:
    """The Markov chain of a system with random modes (`soudjani2013adaptive`, Sec. 4) and its
    error.

    - ``partition``: the cells of the safe set, the same in every mode;
    - ``parts``: the :class:`DensityAbstraction` of each mode on its own;
    - ``chain``: a :class:`~ddma.core.ModeTransitions` with one input; the state :math:`(z, i)` has
      the number ``z * (K + 1) + i``, with :math:`i = K` for everything outside the safe set;
    - ``cell_error`` (M, K): the error per step of each mode and cell; ``dropped`` as in
      :class:`DensityAbstraction`."""

    system: JumpSystem
    partition: object
    parts: tuple
    chain: ModeTransitions
    cell_error: np.ndarray
    dropped: float
    kind: str
    assumptions: tuple

    def error(self, horizon: int) -> float:
        """Bound on the error of the safety probability within ``horizon`` steps."""
        return float(_positive_steps(horizon) * (np.max(self.cell_error) + self.dropped))

    def safety(self, horizon: int) -> SafetyEstimate:
        """The probability of staying in the safe set for ``horizon`` steps, in whatever modes, and
        its bounds: arrays (M, K), one entry per mode at the start and cell."""
        N, K, M = _positive_steps(horizon), self.partition.n_cells, len(self.parts)
        safe = np.tile(np.arange(K + 1) < K, M)
        value = self.chain.safety_probability(safe, N).lower.reshape(M, K + 1)[:, :K]
        e = self.error(N)
        guarantee = Guarantee(
            ProbabilityError("safety", N, e),
            assumptions=self.assumptions,
            sources=(Citation(SOURCE, "Thm. 4.1"),),
            results=(MODES, RESULT, "R-0096"),
            note="noise independent over time; the error of the landing is counted once, not once "
            "per next mode as in the source (R-0286); not rounded outward",
        )
        return SafetyEstimate(
            value, np.maximum(value - e, 0.0), np.minimum(value + e, 1.0), e, N, guarantee
        )

    def index_of(self, x) -> np.ndarray:
        """The cell of each row of ``x`` (continuous parts in the safe set)."""
        return self.partition.index_of(np.atleast_2d(x))


def mode_density_abstraction(
    system: JumpSystem, slopes: Sequence[GaussianSlopes], partition, *,
    resets: Mapping | None = None, kind: str = "range", scaling=None, pairwise: bool = True,
    drop_below: float = 0.0,
) -> ModeDensityAbstraction:  # fmt: skip
    """The Markov chain of a system whose mode is drawn at random, on one grid of the safe set, and
    its error (`soudjani2013adaptive`, Sec. 4, Thm. 4.1; ``R-0286``).

    - ``system``: a :class:`~ddma.core.JumpSystem` with one switching action and known chances of
      the next mode: a :class:`~ddma.core.MarkovTransitions`, or a :class:`~ddma.core.ModeChances`
      with a probability and bounds over a cell;
    - ``slopes``: the :class:`GaussianSlopes` of each mode, made from ``system.systems[z]``;
      ``resets``: ``{(z, z'): slopes}`` for those of the system;
    - the other arguments as in :func:`density_abstraction`.

    The error per step of a mode and a cell is that of the landing plus the distance by which the
    chances of the next mode can change over the cell. The source adds the error of the landing once
    for every next mode, which is :math:`M` times as much when there are no resets."""
    if not isinstance(system, JumpSystem):
        raise TypeError("needs a JumpSystem")
    law, M, K = system.switching, system.n_modes, partition.n_cells
    varies = isinstance(law, ModeChances)
    if law.n_inputs != 1:
        raise ValueError("a chain has no inputs: the system may have one switching action only")
    if not isinstance(law, MarkovTransitions) and not (varies and law.probability is not None):
        raise ValueError("the chances of the next mode must be known")
    slopes, resets = tuple(slopes), dict(resets or {})
    resets = {(system.modes.index(z), system.modes.index(to)): s for (z, to), s in resets.items()}
    if len(slopes) != M or set(resets) != set(system.resets):
        raise ValueError("give the slopes of every mode and of every reset of the system")
    pairs = [*zip(slopes, system.systems), *((s, system.resets[k]) for k, s in resets.items())]
    if any(s.system is not own for s, own in pairs):
        raise ValueError("the slopes must be made from the systems of the modes")
    if any(not np.array_equal(s.u, slopes[z].u) for (z, _), s in resets.items()):
        raise ValueError("a reset needs the fixed input of the mode it leaves")
    options = dict(kind=kind, scaling=scaling, pairwise=pairwise, drop_below=drop_below)
    parts = tuple(density_abstraction(s, partition, **options) for s in slopes)
    after = {k: density_abstraction(s, partition, **options) for k, s in resets.items()}
    apart = np.zeros((M, K))
    if varies:
        lo, hi = np.zeros((M, 1, K + 1, 1, M)), np.ones((M, 1, K + 1, 1, M))
        middle = np.full(lo.shape, 1.0 / M)  # the outside state never returns
        x_lo, x_hi = partition.cell_boxes(np.arange(K))
        for z in range(M):
            u = np.broadcast_to(slopes[z].u, (K, slopes[z].u.size))
            lo[z, 0, :K, 0], hi[z, 0, :K, 0] = law.over(z, 0, x_lo, x_hi, u, u)
            middle[z, 0, :K, 0] = law.at(z, 0, parts[z].representatives, u)
        apart = total_variation_bound(middle, lo, hi)[:, 0, :K, 0]
    else:
        lo, hi = _table_chances(law)
        middle = lo
    error = np.empty((M, K))
    for z in range(M):
        landing = np.column_stack([after.get((z, to), parts[z]).cell_error for to in range(M)])
        t = [np.broadcast_to(v[z, 0, :K, 0], (K, M)) for v in (lo, hi)]
        error[z] = _weight_mean(landing, *t, True) + apart[z]
    every = parts + tuple(after.values())
    chain = ModeTransitions(
        None, [p.chain for p in parts], "factored", chances=(middle, middle),
        actions=np.ones((M, 1), bool), resets={k: p.chain for k, p in after.items()},
    )  # fmt: skip
    return ModeDensityAbstraction(
        system, partition, parts, chain, error, max(p.dropped for p in every), kind,
        tuple(a for p in every for a in p.assumptions) + _chance_assumptions(system),
    )  # fmt: skip
