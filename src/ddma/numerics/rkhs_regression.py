"""Gaussian process regression with error bounds that hold for sure (no probability).

An unknown scalar function :math:`d` is observed at points :math:`x_t` with a bounded error,
:math:`y_t = d(x_t) + v_t`, :math:`|v_t| \\le \\bar v`. The prior knowledge about :math:`d` is a
kernel :math:`k` and a bound :math:`\\|d\\|_k \\le B` on its norm in the reproducing kernel
Hilbert space (RKHS) of :math:`k`. Then the posterior mean :math:`\\mu_T` and standard deviation
:math:`\\sigma_T` of Gaussian process regression,

.. math::

    \\mu_T(x) = k_T^\\top(x) (K_T + \\sigma^2 I)^{-1} Y_T, \\qquad
    \\sigma_T^2(x) = k(x, x) - k_T^\\top(x) (K_T + \\sigma^2 I)^{-1} k_T(x),

bound :math:`d` at every point ([hashimoto2022learning], Lemma 2, from the proof of
[srinivas2012information], Lemma 7.2):

.. math::

    |d(x) - \\mu_T(x)| \\le \\beta_T \\sigma_T(x), \\qquad
    \\beta_T^2 = B^2 - Y_T^\\top (K_T + \\sigma^2 I)^{-1} Y_T + T \\bar v^2 / \\sigma^2 .

[hashimoto2022learning] prints the case :math:`\\bar v = \\sigma` (last term :math:`T`); the
regulariser :math:`\\sigma > 0` is a free choice, the bound holds for all of them (theory page
R-0123, item 1).

What is here, for any method that learns a model with a Gaussian process:

- :class:`RadialKernel`: squared exponential, exponential and Matérn kernels with length
  scales, their RKHS distance :math:`\\sqrt{k(x,x) - 2k(x,y) + k(y,y)}` and the constant of
  [hashimoto2022learning], Lemma 1;
- :class:`NoisyGaussianProcess`: the posterior, the bounds above intersected over all prefixes of
  the data (so they only tighten when data are added), the bound of
  [reed2025error], Thm. 2, and the range over boxes of points;
- :func:`rkhs_norm_lower_bound` ([hashimoto2022learning], App. A) and
  :func:`polynomial_rkhs_norm`, the exact norm of a polynomial on an interval.

Computations are in floating point and are not outward-rounded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import Assumption, Citation

__all__ = [
    "NoisyGaussianProcess",
    "RadialKernel",
    "polynomial_rkhs_norm",
    "rkhs_norm_lower_bound",
]

SOURCE = "hashimoto2022learning"
KERNELS = ("squared_exponential", "exponential", "matern32", "matern52")
_CHUNK = 20_000  # query points per matrix product
#: rounding in K + sigma^2 I is taken as _ROUND * T * eps * k(x, x) (R-0123, last section)
_ROUND = 10.0


def _solve(L, b, lower=True):
    from scipy.linalg import solve_triangular  # optional dependency

    return solve_triangular(L, b, lower=lower)


@dataclass(frozen=True)
class RadialKernel:
    """The kernel :math:`k(x, y) = s\\,\\rho(r)`, :math:`r = \\|(x - y)/\\ell\\|_2`.

    - ``name``: ``"squared_exponential"`` :math:`\\rho = e^{-r^2/2}`, ``"exponential"``
      :math:`e^{-r}` (Matérn 1/2), ``"matern32"`` :math:`(1 + \\sqrt3 r)e^{-\\sqrt3 r}`,
      ``"matern52"`` :math:`(1 + \\sqrt5 r + 5r^2/3)e^{-\\sqrt5 r}`
      ([rasmussen2006gaussian], Sec. 4.2);
    - ``lengthscale``: :math:`\\ell`, one number or one per coordinate;
    - ``variance``: :math:`s = k(x, x)`.
    """

    name: str = "squared_exponential"
    lengthscale: float | tuple = 1.0
    variance: float = 1.0

    def __post_init__(self):
        if self.name not in KERNELS:
            raise ValueError(f"unknown kernel {self.name!r}; one of {KERNELS}")
        ls = np.asarray(self.lengthscale, float)
        if ls.ndim > 1 or not np.all(np.isfinite(ls)) or np.any(ls <= 0):
            raise ValueError("lengthscale must be positive, one number or one per coordinate")
        if np.any(ls < 1e-150) or np.any(ls > 1e150):  # its square is used
            raise ValueError("lengthscale must lie between 1e-150 and 1e150")
        if not (np.isfinite(self.variance) and self.variance > 0):
            raise ValueError("variance must be positive")
        object.__setattr__(self, "lengthscale", float(ls) if ls.ndim == 0 else tuple(ls.tolist()))

    def rho(self, r) -> np.ndarray:
        """The correlation :math:`\\rho(r)`, decreasing from 1."""
        r = np.asarray(r, float)
        if self.name == "squared_exponential":
            return np.exp(-(r**2) / 2)
        if self.name == "exponential":
            return np.exp(-r)
        if self.name == "matern32":
            s = np.sqrt(3) * r
            return (1 + s) * np.exp(-s)
        s = np.sqrt(5) * r
        return (1 + s + s**2 / 3) * np.exp(-s)

    def __call__(self, x, y) -> np.ndarray:
        """The matrix :math:`k(x_i, y_j)` for rows ``x`` (a, n) and ``y`` (b, n)."""
        from scipy.spatial.distance import cdist  # optional dependency

        x, y = np.asarray(x, float), np.asarray(y, float)
        # differences first, then lengths: x / l - y / l loses digits far from 0
        V = np.broadcast_to(np.asarray(self.lengthscale, float) ** 2, x.shape[1:])
        return self.variance * self.rho(cdist(x, y, "seuclidean", V=V))

    def distance(self, delta) -> np.ndarray:
        """The RKHS distance :math:`\\|k(x, \\cdot) - k(y, \\cdot)\\|_k =
        \\sqrt{2(k(x,x) - k(x,y))}` for rows ``delta = x - y`` (a, n). It grows with every
        :math:`|\\delta_j|`, and :math:`|d(x) - d(y)| \\le \\|d\\|_k` times it (the first step
        of the proof of [hashimoto2022learning], Lemma 1)."""
        r = np.linalg.norm(np.atleast_2d(delta) / np.asarray(self.lengthscale), axis=1)
        if self.name == "squared_exponential":  # no cancellation for small r
            gap = -np.expm1(-(r**2) / 2)
        elif self.name == "exponential":
            gap = -np.expm1(-r)
        else:
            gap = np.maximum(1 - self.rho(r), 0.0) + 4e-16
        return np.sqrt(2 * self.variance * gap)

    def slope(self, dim: int = 1) -> float:
        """:math:`\\sup \\sum_j |\\partial k(x, y)/\\partial x_j|` over all x, y in dimension
        ``dim``: the :math:`\\|\\partial k/\\partial x\\|_\\infty` of [hashimoto2022learning],
        Lemma 1. The exponential kernel is not differentiable at x = y, so it does not meet
        that paper's Assumption 2; its value is the Lipschitz constant, with which the lemma
        still holds (R-0123, item 2)."""
        if self.name == "squared_exponential":
            peak = np.exp(-0.5)
        elif self.name == "exponential":
            peak = 1.0
        elif self.name == "matern32":
            peak = np.sqrt(3) * np.exp(-1.0)
        else:
            s = (1 + np.sqrt(5)) / 2
            peak = np.sqrt(5) * s * (1 + s) * np.exp(-s) / 3
        inv = 1 / np.broadcast_to(np.asarray(self.lengthscale), (int(dim),))
        return float(self.variance * peak * np.linalg.norm(inv))

    def holder_constant(self, norm_bound: float, dim: int = 1) -> float:
        """:math:`L = B\\sqrt{2\\|\\partial k/\\partial x\\|_\\infty}` of
        [hashimoto2022learning], Lemma 1: :math:`|d(x) - d(y)| \\le L\\sqrt{\\|x-y\\|_\\infty}`.
        :meth:`distance` is never larger."""
        return float(norm_bound) * np.sqrt(2 * self.slope(dim))


class NoisyGaussianProcess:
    """Gaussian process regression of one scalar function from noisy data, with sure error
    bounds.

    - ``kernel``: a :class:`RadialKernel`;
    - ``x`` (T, n), ``y`` (T,): the data, in the order they came (the bounds use every prefix);
    - ``norm_bound``: B, a bound on the RKHS norm of the function (prior knowledge, not
      learnt from the data);
    - ``noise_bound``: :math:`\\bar v \\ge |y_t - d(x_t)|` for every observation;
    - ``regulariser``: :math:`\\sigma > 0` in :math:`K + \\sigma^2 I` (default: the noise bound,
      the choice of [hashimoto2022learning], but at least :math:`10^{-3}\\sqrt{s}`);
    - ``bound``: ``"prefixes"`` (default), the intersection of the intervals of Lemma 2 of
      [hashimoto2022learning] over all prefixes of the data; ``"last"``, all data only;
      ``"reed"``, the bound of [reed2025error], Thm. 2, on all data; ``"both"``, the
      intersection of ``"prefixes"`` and ``"reed"``.

    Raises ValueError when :math:`\\beta_t^2 < 0` for some prefix: it is the square of a norm,
    so the data then contradict ``norm_bound`` or ``noise_bound`` (R-0123, item 1).
    """

    def __init__(
        self, kernel, x, y, norm_bound, noise_bound=0.0, regulariser=None, bound="prefixes"
    ):
        x, y = np.asarray(x, float), np.asarray(y, float).ravel()
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x must be (T, n) with one value y per row")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("the data must be finite")
        if not (np.isfinite(norm_bound) and norm_bound >= 0):
            raise ValueError("norm_bound must be a finite number >= 0")
        if not (np.isfinite(noise_bound) and noise_bound >= 0):
            raise ValueError("noise_bound must be a finite number >= 0")
        if regulariser is None:
            regulariser = max(noise_bound, 1e-3 * np.sqrt(kernel.variance))
        if not (np.isfinite(regulariser) and regulariser > 0):
            raise ValueError("regulariser must be positive")
        if bound not in ("prefixes", "last", "reed", "both"):
            raise ValueError("bound must be 'prefixes', 'last', 'reed' or 'both'")
        self.kernel, self.x, self.y, self.bound = kernel, x, y, bound
        self.norm_bound, self.noise_bound = float(norm_bound), float(noise_bound)
        self.regulariser = float(regulariser)
        T = len(y)
        s2 = self.regulariser**2
        if s2 < 1e-13 * max(T, 1) * kernel.variance:
            raise ValueError(
                "regulariser too small for floating point: the posterior variance would be "
                "rounding error"
            )
        K = kernel(x, x)
        self._L = np.linalg.cholesky(K + s2 * np.eye(T))
        self._z = _solve(self._L, y) if T else np.zeros(0)
        t = np.arange(T + 1)
        fit = np.concatenate([[0.0], np.cumsum(self._z**2)])
        beta2 = self.norm_bound**2 - fit + t * self.noise_bound**2 / s2
        # rounding: relative to sigma^2 an error dK of the matrix changes fit by |dK| / sigma^2
        self._dk = _ROUND * np.finfo(float).eps * kernel.variance * (1 + T)
        slack = 1e-12 * (self.norm_bound**2 + fit) + self._dk / s2 * fit
        beta2 = beta2 + slack
        self._fit_low = max(fit[-1] - slack[-1], 0.0)
        if np.any(beta2 < 0):
            i = int(np.flatnonzero(beta2 < 0)[0])
            raise ValueError(
                f"the first {i} observations contradict the prior knowledge: no function with "
                f"RKHS norm <= {self.norm_bound:g} fits them within {self.noise_bound:g}"
            )
        self._beta = np.sqrt(beta2)
        if bound in ("reed", "both") and T:
            self._reed_beta = self._make_reed_beta()

    def __len__(self) -> int:
        return len(self.y)

    @property
    def dim(self) -> int:
        """Number of coordinates of a point."""
        return self.x.shape[1]

    @property
    def beta(self) -> float:
        """:math:`\\beta_T` of [hashimoto2022learning], Lemma 2, for all data."""
        return float(self._beta[-1])

    def add(self, x, y) -> NoisyGaussianProcess:
        """The process with more data after the present ones (same settings)."""
        x = np.asarray(x, float).reshape(-1, self.dim)
        return NoisyGaussianProcess(
            self.kernel,
            np.vstack([self.x, x]),
            np.concatenate([self.y, np.asarray(y, float).ravel()]),
            self.norm_bound,
            self.noise_bound,
            self.regulariser,
            self.bound,
        )

    def _points(self, x):
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[:, None] if self.dim == 1 else x[None]
        if x.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates")
        return x

    def posterior(self, x):
        """``(mean, variance)`` at the points ``x`` (k, n), given all data."""
        x = self._points(x)
        mean, var = np.zeros(len(x)), np.zeros(len(x))
        for i in range(0, len(x), _CHUNK):
            a = _solve(self._L, self.kernel(self.x, x[i : i + _CHUNK]))
            mean[i : i + _CHUNK] = a.T @ self._z
            var[i : i + _CHUNK] = self.kernel.variance - np.sum(a**2, axis=0)
        return mean, np.maximum(var, 0.0)

    def interval(self, x):
        """``(lo, hi)`` with :math:`d(x) \\in [lo, hi]` at the points ``x`` (k, n)."""
        x = self._points(x)
        lo, hi = np.empty(len(x)), np.empty(len(x))
        for i in range(0, len(x), _CHUNK):
            lo[i : i + _CHUNK], hi[i : i + _CHUNK] = self._interval(x[i : i + _CHUNK])
        if np.any(lo > hi + 1e-9 * (1 + np.abs(lo) + np.abs(hi))):
            raise ValueError(
                "the intervals of different data have no common point: the data contradict "
                "norm_bound or noise_bound"
            )
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def _interval(self, x):
        s = self.kernel.variance
        top = self.norm_bound * np.sqrt(s)  # no data: |d(x)| <= B sqrt(k(x, x))
        lo, hi = np.full(len(x), -top), np.full(len(x), top)
        if len(self) == 0:
            return lo, hi
        a = _solve(self._L, self.kernel(self.x, x))
        # one Cholesky factor holds the factors of all prefixes, so the sums over its first t
        # rows are the posterior given the first t data [elementary]
        if self.bound in ("prefixes", "both"):
            mean, var = np.cumsum(a * self._z[:, None], axis=0), s - np.cumsum(a**2, axis=0)
            beta = self._beta[1:, None]
        else:
            mean, var = (self._z @ a)[None], (s - np.sum(a**2, axis=0))[None]
            beta = self._beta[-1:, None]
        grow = 1 + self._dk / self.regulariser**2
        sd = np.sqrt(np.maximum(var, 0.0) * grow + self._dk)
        if self.bound != "reed":
            lo = np.maximum(lo, np.max(mean - beta * sd, axis=0))
            hi = np.minimum(hi, np.min(mean + beta * sd, axis=0))
        if self.bound in ("reed", "both"):
            w = _solve(self._L.T, a, lower=False)  # (K + s^2 I)^-1 k_T(x)
            r = self._reed_beta * sd[-1] + self.noise_bound * np.sum(np.abs(w), axis=0)
            lo, hi = np.maximum(lo, mean[-1] - r), np.minimum(hi, mean[-1] + r)
        return lo, hi

    def _make_reed_beta(self) -> float:
        """:math:`\\sqrt{B^2 - c}` of [reed2025error], Thm. 2, with :math:`c` a lower
        bound on :math:`d_T^\\top G d_T`, :math:`G = (K + \\sigma^2 I)^{-1}`, over all value
        vectors within the noise bound of the data: the triangle inequality in the norm of G
        and :math:`\\|v\\|_G^2 \\le \\bar v^2 \\sum_{ij}|G_{ij}|` [elementary]."""
        from scipy.linalg import cho_solve  # optional dependency

        G = cho_solve((self._L, True), np.eye(len(self)))
        noise = self.noise_bound * np.sqrt(np.abs(G).sum() * (1 + self._dk / self.regulariser**2))
        low = max(np.sqrt(self._fit_low) - noise, 0.0)
        if low > self.norm_bound * (1 + 1e-9):
            raise ValueError(
                "the data contradict the prior knowledge: every function that fits them within "
                f"{self.noise_bound:g} has RKHS norm at least {low:g} > {self.norm_bound:g}"
            )
        return float(np.sqrt(max(self.norm_bound**2 - low**2, 0.0)))

    def half_width(self, x) -> np.ndarray:
        """Half the width of :meth:`interval`: the :math:`\\Delta(x)` of
        [hashimoto2022learning], eq. (12)."""
        lo, hi = self.interval(x)
        return (hi - lo) / 2

    def box_range(self, lo, hi, parts: int = 4):
        """``(rlo, rhi)`` with :math:`d(x) \\in [rlo, rhi]` for every x of the box
        ``[lo, hi]``, per row (k, n): each box is cut into ``parts`` equal parts per axis, and
        on a part with centre c and half-widths h the interval at c is widened by
        :math:`B` times the RKHS distance of h; the whole box as one part is used as well, so
        more parts never give a larger range (R-0123, item 3 [elementary])."""
        lo, hi = self._points(lo), self._points(hi)
        if lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("lo <= hi must have the same shape")
        parts = int(parts)
        if parts < 1:
            raise ValueError("parts must be at least 1")
        k, n = lo.shape
        grid = np.stack(np.meshgrid(*[np.arange(parts)] * n, indexing="ij"), -1).reshape(-1, n)
        frac = (grid + 0.5) / parts  # (m, n)
        c = lo[:, None] + frac[None] * (hi - lo)[:, None]
        h = (hi - lo) / (2 * parts) * (1 + 1e-12) + 1e-15 * (1 + np.abs(lo) + np.abs(hi))
        a, b = self.interval(c.reshape(-1, n))
        r = self.norm_bound * self.kernel.distance(h)
        top = self.norm_bound * np.sqrt(self.kernel.variance)
        rlo = np.maximum(a.reshape(k, -1).min(axis=1) - r, -top)
        rhi = np.minimum(b.reshape(k, -1).max(axis=1) + r, top)
        if parts > 1:
            one = self.box_range(lo, hi, 1)
            rlo, rhi = np.maximum(rlo, one[0]), np.minimum(rhi, one[1])
        if np.any(rlo > rhi + 1e-9 * (1 + top)):
            raise ValueError("the data contradict norm_bound or noise_bound")
        return np.minimum(rlo, rhi), np.maximum(rlo, rhi)

    def assumption(self) -> Assumption:
        """What every interval rests on: the bounds on the RKHS norm and on the noise."""
        return Assumption(
            name="rkhs_norm_bound",
            statement=f"the unknown function has RKHS norm at most {self.norm_bound:g} for the "
            f"kernel {self.kernel.name} (length scale {self.kernel.lengthscale}, variance "
            f"{self.kernel.variance:g}), and every observation of it is within "
            f"{self.noise_bound:g}",
            parameters={
                "kernel": self.kernel.name,
                "lengthscale": self.kernel.lengthscale,
                "variance": self.kernel.variance,
                "norm_bound": self.norm_bound,
                "noise_bound": self.noise_bound,
            },
            source=Citation(SOURCE, "Assumption 2"),
        )

    @property
    def sources(self) -> tuple:
        """Citations of the bound in use."""
        out = ()
        if self.bound != "reed":
            out += (
                Citation(SOURCE, "Lemma 2"),
                Citation("srinivas2012information", "proof of Lemma 7.2"),
            )
        if self.bound in ("reed", "both"):
            out += (Citation("reed2025error", "Thm. 2"),)
        return out


def rkhs_norm_lower_bound(kernel, x, y, regulariser: float, noise_bound: float = 0.0) -> float:
    """A lower bound on the RKHS norm of every function that fits the data ``x`` (T, n), ``y``
    (T,) within ``noise_bound``:
    :math:`\\sqrt{Y^\\top(K + \\sigma^2 I)^{-1}Y - T\\bar v^2/\\sigma^2}` (0 when negative), any
    :math:`\\sigma > 0` (:math:`\\beta_T^2 \\ge 0`, R-0123, item 1).

    [hashimoto2022learning], App. A, uses the exact-data case with :math:`\\sigma = 0` as an
    estimate of the norm that converges from below as data fill the region. It is never an
    upper bound: a bound B taken from it needs a margin that nothing proves."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    y = np.asarray(y, float).ravel()
    L = np.linalg.cholesky(kernel(x, x) + float(regulariser) ** 2 * np.eye(len(y)))
    z = _solve(L, y)
    return float(np.sqrt(max(z @ z - len(y) * (noise_bound / regulariser) ** 2, 0.0)))


def polynomial_rkhs_norm(coefficients, lo: float, hi: float, kernel) -> float:
    """The RKHS norm of the polynomial :math:`\\sum_i c_i x^i` on the interval ``[lo, hi]``.

    With :math:`\\lambda = 1/\\ell` (exponential) or :math:`\\sqrt3/\\ell` (Matérn 3/2) and
    variance s (R-0123, item 4; the function is taken on the interval only):

    .. math::

        s\\|f\\|^2 = \\frac{1}{2\\lambda}\\int_a^b (f' + \\lambda f)^2 + f(a)^2, \\qquad
        s\\|f\\|^2 = \\frac{1}{4\\lambda^3}\\int_a^b (f'' + 2\\lambda f' + \\lambda^2 f)^2
        + f(a)^2 + \\frac{f'(a)^2}{\\lambda^2} .

    For the squared exponential kernel the answer is infinity for every polynomial except 0:
    its RKHS on a bounded set with interior points contains no other polynomial
    ([karvonen2021bumps], Thm. 2.4 (ii)), so no bound B exists for such a function."""
    if kernel.name not in ("squared_exponential", "exponential", "matern32"):
        raise ValueError(f"no formula for the kernel {kernel.name!r}")
    ls = np.asarray(kernel.lengthscale, float).ravel()
    if ls.size != 1:
        raise ValueError("polynomial_rkhs_norm is for functions of one variable")
    lo, hi = float(lo), float(hi)
    if not lo < hi:
        raise ValueError("lo < hi expected")
    p = np.polynomial.Polynomial(np.asarray(coefficients, float))
    if not np.any(p.coef):
        return 0.0
    if kernel.name == "squared_exponential":
        return float("inf")
    f = p(np.polynomial.Polynomial([lo, 1.0]))  # in t = x - lo
    d1, d2 = f.deriv(), f.deriv(2)
    if kernel.name == "exponential":
        lam = 1 / ls[0]
        q = (d1 + lam * f) ** 2 / (2 * lam)
        start = f(0.0) ** 2
    else:
        lam = np.sqrt(3) / ls[0]
        q = (d2 + 2 * lam * d1 + lam**2 * f) ** 2 / (4 * lam**3)
        start = f(0.0) ** 2 + d1(0.0) ** 2 / lam**2
    return float(np.sqrt((q.integ()(hi - lo) + start) / kernel.variance))
