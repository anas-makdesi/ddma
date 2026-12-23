"""Gaussian process regression from data with random noise: error bounds with a confidence.

An unknown scalar function :math:`f` is observed at points :math:`x_t` with random errors,
:math:`y_t = f(x_t) + v_t`, where :math:`v_t` given the past is :math:`R`-sub-Gaussian (its tails
are no heavier than those of a normal law with standard deviation :math:`R`; a zero-mean error in
:math:`[-R, R]` is one). With a bound :math:`\\|f\\|_k \\le B` on the norm in the function space
(RKHS) of the kernel, posterior mean :math:`\\mu` and standard deviation :math:`\\sigma_T` for the
regulariser :math:`\\sigma^2`, with probability at least :math:`1 - \\delta` over the errors

.. math::

    |f(x) - \\mu(x)| \\le \\beta \\sigma_T(x) \\text{ for all } x, \\qquad
    \\beta = B + \\frac{R}{\\sigma}
    \\sqrt{2 \\ln(1/\\delta) + \\ln\\det(I + \\sigma^{-2} K_T)} .

This follows from [whitehouse2023sublinear], Cor. 1 (a simpler proof of [abbasiyadkori2013online],
Cor. 3.5) and holds for every :math:`\\sigma > 0`. [skovbekk2025formal], Prop. 1, uses the older
bound of [chowdhury2017kernelized], Thm. 2, with :math:`\\sigma^2 = 1 + 2/T` and the largest
possible value of the determinant; it is :meth:`ConfidentGaussianProcess.printed_beta`.

**One event for everything.** The inequality is proved for the function as a vector of the RKHS, so
on one event of probability :math:`1 - \\delta` it holds at all points *and* for all derivatives.
:meth:`ConfidentGaussianProcess.box_range` uses this for a second-order range over a box
(theory page R-0124, items 1 to 3).

**Functions outside the RKHS.** No polynomial except 0 is in the RKHS of the squared exponential
kernel ([karvonen2021bumps], Thm. 2.4), and no sine (R-0124, item 2), so no :math:`B` exists for
them. They are close to functions that are: with ``misfit`` :math:`= \\zeta` it is enough that some
:math:`g` with :math:`\\|g\\|_k \\le B` has :math:`|f - g| \\le \\zeta`. :func:`rkhs_approximation`
finds such pairs for a function that is known.

Computations are in floating point and are not outward-rounded.
"""

from __future__ import annotations

import numpy as np

from ..core import Assumption, Citation
from .rkhs_regression import _CHUNK, NoisyGaussianProcess, _solve

__all__ = ["ConfidentGaussianProcess", "rkhs_approximation"]


class ConfidentGaussianProcess(NoisyGaussianProcess):
    """Gaussian process regression of one scalar function from data with random errors.

    - ``kernel``: a :class:`~ddma.numerics.rkhs_regression.RadialKernel`;
    - ``x`` (T, n), ``y`` (T,): the data. The points may be chosen from earlier observations;
    - ``norm_bound``: B, prior knowledge that the data cannot prove;
    - ``noise_scale``: R, the sub-Gaussian constant of the errors (0: exact data);
    - ``delta``: probability over the errors that the bounds fail (all of them together);
    - ``regulariser``: :math:`\\sigma > 0`, chosen without looking at the values ``y`` (default: R,
      but at least :math:`10^{-3}\\sqrt{s}`);
    - ``misfit``: :math:`\\zeta \\ge 0`, how far the function may be from one with norm at most B.
    """

    def __init__(
        self, kernel, x, y, norm_bound, noise_scale, delta, regulariser=None, misfit: float = 0.0
    ):
        for name, v in (("noise_scale", noise_scale), ("misfit", misfit)):
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be a finite number >= 0")
        if not 0 < delta < 1:
            raise ValueError("delta must lie strictly between 0 and 1")
        if regulariser is None:
            regulariser = max(noise_scale, 1e-3 * np.sqrt(kernel.variance))
        # The parent checks the data and factors the matrix. Its own error bound is not used; it is
        # given errors as large as the values, which no data contradict (the function 0 fits).
        largest = float(np.max(np.abs(y), initial=0.0))
        # Points are measured from the first one: far from 0, differences of x / l lose digits.
        x = np.asarray(x, float)
        x = x.reshape(-1, 1) if x.ndim == 1 else x
        origin = x[:1] if len(x) else np.zeros((1, x.shape[1]))
        super().__init__(kernel, x - origin, y, norm_bound, largest, regulariser, bound="last")
        self._origin, self._near, self.x = origin, self.x, x
        self.noise_bound = np.inf  # random errors have no sure bound
        self.noise_scale, self.delta = float(noise_scale), float(delta)
        self.misfit = float(misfit)
        #: ln det(I + K / sigma^2), twice the information gain of the data
        self.log_det = float(
            2 * np.sum(np.log(np.diag(self._L))) - 2 * len(self) * np.log(self.regulariser)
        )
        self.log_det = max(self.log_det, 0.0) + self._dk / self.regulariser**2 * len(self)
        self._w = _solve(self._L.T, self._z, lower=False) if len(self) else np.zeros(0)

    def add(self, x, y) -> ConfidentGaussianProcess:
        """The process with more data after the present ones. The bounds hold for all numbers of
        data at once with the same ``delta``, also when the new points depend on the old data."""
        x = np.asarray(x, float).reshape(-1, self.dim)
        return ConfidentGaussianProcess(
            self.kernel,
            np.vstack([self.x, x]),
            np.concatenate([self.y, np.asarray(y, float).ravel()]),
            self.norm_bound,
            self.noise_scale,
            self.delta,
            self.regulariser,
            self.misfit,
        )

    @property
    def beta(self) -> float:
        """The factor :math:`\\beta` of the standard deviation."""
        ratio = self.noise_scale / self.regulariser
        return self.norm_bound + ratio * float(np.sqrt(2 * np.log(1 / self.delta) + self.log_det))

    def printed_beta(self, delta: float) -> float:
        """The factor of [skovbekk2025formal], Props. 1 and 3: :math:`B + R\\sqrt{2(\\Gamma + 1 +
        \\ln(1/\\delta))}` with :math:`\\Gamma = T\\ln(1 + s/\\sigma^2)`. It is stated only for
        :math:`\\sigma^2 = 1 + 2/T`, which is checked."""
        T = len(self)
        if not np.isclose(self.regulariser**2, 1 + 2 / T, rtol=1e-9):
            raise ValueError("Prop. 1 needs the regulariser sigma^2 = 1 + 2/T")
        gain = T * np.log1p(self.kernel.variance / self.regulariser**2)
        return self.norm_bound + self.noise_scale * float(
            np.sqrt(2 * (gain + 1 + np.log(1 / delta)))
        )

    # ------------------------------------------------------------------ at points
    def _cross(self, x):
        return self.kernel(self._near, x - self._origin)

    def _functionals(self, x, gradient: bool):
        """Mean, standard deviation and sum of the absolute data weights at the rows ``x``, of the
        value (index 0) and, with ``gradient``, of the partial derivatives (1..n)."""
        k, n, s = len(x), self.dim, self.kernel.variance
        m = 1 + (n if gradient else 0)
        ls = np.broadcast_to(np.asarray(self.kernel.lengthscale, float), (n,))
        prior = np.concatenate([[s], s / ls**2])[:m]
        mean, sd = np.zeros((k, m)), np.tile(np.sqrt(prior), (k, 1))
        weight = np.zeros((k, m))
        if len(self) == 0:
            return mean, sd, weight
        K = self._cross(x)  # (T, k)
        z, x = self._near, x - self._origin
        grow = 1 + self._dk / self.regulariser**2
        for j in range(m):
            c = K if j == 0 else K * (z[:, j - 1, None] - x[None, :, j - 1]) / ls[j - 1] ** 2
            mean[:, j] = self._w @ c
            a = _solve(self._L, c)
            var = prior[j] - np.einsum("tk,tk->k", a, a)
            sd[:, j] = np.sqrt(np.maximum(var, 0.0) * grow + self._dk * prior[j] / s)
            if self.misfit:
                weight[:, j] = np.abs(_solve(self._L.T, a, lower=False)).sum(axis=0)
        return mean, sd, weight

    def interval(self, x):
        """``(lo, hi)`` with :math:`f(x) \\in [lo, hi]` at the points ``x`` (k, n), all at once with
        probability at least :math:`1 - \\delta`."""
        x = self._points(x)
        lo, hi = np.empty(len(x)), np.empty(len(x))
        for i in range(0, len(x), _CHUNK):
            mean, sd, w = self._functionals(x[i : i + _CHUNK], False)
            r = self.beta * sd[:, 0] + self.misfit * (1 + w[:, 0])
            lo[i : i + _CHUNK], hi[i : i + _CHUNK] = mean[:, 0] - r, mean[:, 0] + r
        top = self.norm_bound * np.sqrt(self.kernel.variance) + self.misfit
        return self._cut(lo, hi, top)

    def _cut(self, lo, hi, top):
        """The intervals intersected with ``[-top, top]``."""
        lo, hi = np.maximum(lo, -top), np.minimum(hi, top)
        if np.any(lo > hi):
            raise ValueError(
                "the data contradict norm_bound, noise_scale or misfit (or the event of "
                f"probability {self.delta:g} has happened)"
            )
        return lo, hi

    # ------------------------------------------------------------------ over boxes
    def box_range(self, lo, hi, parts: int = 1):
        """``(rlo, rhi)`` with :math:`f(x) \\in [rlo, rhi]` for every x of the box ``[lo, hi]``, per
        row (k, n), on the same event as :meth:`interval`. Each box is cut into ``parts`` equal
        parts per axis; on a part with centre c and half-widths h, for the squared exponential
        kernel (R-0124, item 3),

        .. math::

            |f(x) - \\mu(c)| \\le \\beta\\sigma_T(c) + \\sum_i h_i (|\\partial_i\\mu(c)| +
            \\beta\\tau_i(c)) + \\tfrac{\\sqrt{3s}}{2} B \\sum_i (h_i/\\ell_i)^2 + \\zeta \\Big(1 +
            \\|w(c)\\|_1 + \\sum_i h_i \\|w_i(c)\\|_1\\Big),

        with :math:`\\tau_i` the posterior standard deviation of :math:`\\partial_i f` and
        :math:`w, w_i` the weights of the data in :math:`\\mu, \\partial_i\\mu`. Other
        kernels: the interval at c widened by B times the RKHS distance of h."""
        lo, hi = self._points(lo), self._points(hi)
        if lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("lo <= hi must have the same shape")
        parts = int(parts)
        if parts < 1:
            raise ValueError("parts must be at least 1")
        k, n = lo.shape
        cut = np.where(np.any(hi > lo, axis=0), parts, 1)  # axes without width are not cut
        grid = np.stack(np.meshgrid(*map(np.arange, cut), indexing="ij"), -1).reshape(-1, n)
        m = len(grid)
        smooth = self.kernel.name == "squared_exponential"
        ls = np.broadcast_to(np.asarray(self.kernel.lengthscale, float), (n,))
        s, B = self.kernel.variance, self.norm_bound
        rlo, rhi = np.empty(k), np.empty(k)
        step = max(1, min(_CHUNK, 40_000_000 // max(len(self), 1)) // m)
        for i in range(0, k, step):
            a, b = lo[i : i + step], hi[i : i + step]
            c = (a[:, None] + (grid[None] + 0.5) / cut * (b - a)[:, None]).reshape(-1, n)
            h = (b - a) / (2 * cut) * (1 + 1e-12) + 1e-15 * (1 + np.abs(a) + np.abs(b))
            h = np.repeat(h, m, axis=0)
            mean, sd, w = self._functionals(c, smooth)
            if smooth:
                H = np.hstack([np.ones((len(c), 1)), h])
                r = np.sum(H * (self.beta * sd + self.misfit * w), axis=1)
                r += np.sum(h * np.abs(mean[:, 1:]), axis=1)
                r += np.sqrt(3 * s) / 2 * B * np.sum((h / ls) ** 2, axis=1)
            else:
                r = self.beta * sd[:, 0] + self.misfit * w[:, 0] + B * self.kernel.distance(h)
            r += self.misfit
            rlo[i : i + step] = (mean[:, 0] - r).reshape(-1, m).min(axis=1)
            rhi[i : i + step] = (mean[:, 0] + r).reshape(-1, m).max(axis=1)
        return self._cut(rlo, rhi, B * np.sqrt(s) + self.misfit)

    # ------------------------------------------------------------------ records
    def assumption(self) -> Assumption:
        """What every interval rests on, with its confidence :math:`1 - \\delta`."""
        near = f" up to an error of {self.misfit:g}" if self.misfit else ""
        return Assumption(
            name="rkhs_norm_and_noise",
            statement=f"the unknown function has RKHS norm at most {self.norm_bound:g}{near} for "
            f"the kernel {self.kernel.name} (length scale {self.kernel.lengthscale}, variance "
            f"{self.kernel.variance:g}); the errors of its observations are "
            f"{self.noise_scale:g}-sub-Gaussian given the past; the regulariser was chosen without "
            "looking at the observed values",
            parameters={
                "kernel": self.kernel.name,
                "lengthscale": self.kernel.lengthscale,
                "variance": self.kernel.variance,
                "norm_bound": self.norm_bound,
                "noise_scale": self.noise_scale,
                "misfit": self.misfit,
                "delta": self.delta,
            },
            confidence=1.0 if self.noise_scale == 0 else 1 - self.delta,
            source=Citation("skovbekk2025formal", "Assumption 1, Prop. 1"),
            results=("R-0124",),
        )

    @property
    def sources(self) -> tuple:
        """Citations of the bound in use."""
        return (
            Citation("whitehouse2023sublinear", "Thm. 1, Cor. 1"),
            Citation("abbasiyadkori2013online", "Cor. 3.5"),
        )


def rkhs_approximation(
    kernel,
    f,
    slope,
    curvature,
    lo,
    hi,
    centres: int = 10,
    ridge: float = 1e-8,
    points: int | None = None,
):
    """``(B, zeta)``: a function g of the RKHS with norm at most B (a sum of kernels) and
    :math:`|f - g| \\le \\zeta` on the box ``[lo, hi]``, for a **known** function f and the squared
    exponential kernel. It says which ``norm_bound`` and ``misfit`` are true for f; for an unknown
    function they are assumptions.

    - ``f(x)`` (k, n) -> (k,); ``slope(x)`` (k, n) -> (k, n), its gradient;
    - ``curvature``: a bound on :math:`|v^\\top \\nabla^2 f(x) v|` over the box and all v with
      :math:`\\sum_i (v_i/\\ell_i)^2 \\le 1` (0 for an affine function);
    - ``centres`` per axis and ``ridge``: larger ridge gives smaller B and larger zeta (below
      about 1e-13 the allowance for rounding makes B large);
    - ``points`` per axis at which the gap is computed (default: 40,000 in all).

    zeta is checked on a grid with the second-order remainder of item 3 of R-0124, so it holds
    everywhere (up to rounding)."""
    if kernel.name != "squared_exponential":
        raise ValueError("only for the squared exponential kernel")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = lo.size
    ls = np.broadcast_to(np.asarray(kernel.lengthscale, float), (n,))

    def mesh(m):
        axes = [np.linspace(a, b, m) for a, b in zip(lo, hi)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, n)

    z = mesh(int(centres))
    K = kernel(z, z)
    c = np.linalg.solve(K + ridge * kernel.variance * np.eye(len(z)), np.asarray(f(z), float))
    # rounding: a kernel value is off by a few units, more for coordinates that are large in
    # length scales (their differences lose digits), and so is every sum of len(z) terms
    far = float(np.max(np.maximum(np.abs(lo), np.abs(hi)) / ls))
    rounding = 8 * (len(z) + 4 + far) * np.finfo(float).eps * kernel.variance
    size = float(np.abs(c).sum())
    unit = c / size if size > 0 else c  # so that squares of tiny weights do not become 0
    B = size * float(np.sqrt(max(unit @ K @ unit, 0.0) + rounding))
    m = max(3, int(round(40_000 ** (1 / n))) if points is None else int(points))
    x = mesh(m)
    h = (hi - lo) / (m - 1) / 2 + np.spacing(np.maximum(np.abs(lo), np.abs(hi)))
    r2 = float(np.sum((h / ls) ** 2))
    zeta = 0.0
    for i in range(0, len(x), _CHUNK):
        p = x[i : i + _CHUNK]
        k = kernel(p, z)
        gap = np.abs(np.asarray(f(p), float) - k @ c)
        grad = np.stack([(k * (z[None, :, j] - p[:, j, None])) @ c for j in range(n)], 1) / ls**2
        gap += np.sum(h * np.abs(np.asarray(slope(p), float) - grad), axis=1)
        zeta = float(np.maximum(zeta, gap.max()))  # keeps nan
    if not np.isfinite(zeta) or not np.isfinite(B):
        raise ValueError("f, its slope or the coefficients are not finite")
    zeta += rounding * size * (1 + float(np.sum(h * (hi - lo) / ls**2)))
    zeta += r2 / 2 * (float(curvature) + np.sqrt(3 * kernel.variance) * B)
    return B, zeta
