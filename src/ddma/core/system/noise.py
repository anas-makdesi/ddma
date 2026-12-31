"""Laws of random noise and the probability of landing in a box (wave 6, random systems).

A random system :math:`x^+ = f(x, u, w, \\varsigma)` draws its noise :math:`\\varsigma`
independently at every step from one law. This module holds the laws and answers two
questions about :math:`x^+ = m + s \\odot \\varsigma` (a *shift* :math:`m`, for example the
noise-free successor, and a *scale* :math:`s \\ge 0` per coordinate):

- :meth:`IndependentNoise.box_probability`: how likely is it that :math:`x^+` lands in a box;
- :meth:`IndependentNoise.box_range`: the smallest and largest value of that probability when
  :math:`(m, s)` ranges over a box, for example over all states of a cell.

The laws:

- :class:`IndependentNoise`: independent coordinates, each a one-dimensional law with a
  log-concave density (:class:`Normal1D`, :class:`Uniform1D`, both possibly cut off to an
  interval, or any object with the same methods);
- :class:`GaussianNoise`: mean and covariance, possibly cut off to a set. With a diagonal
  covariance and no cut-off, or a box, it is an :class:`IndependentNoise`; otherwise it can
  be sampled, but has no closed-form box probability;
- :class:`UniformNoise`: uniform on a box;
- :class:`SampledNoise`: a law known only through independent samples. It never gives a
  probability, only an interval with a confidence level :math:`1 - \\beta`.

**The range** (theory register ``R-0090``). For one coordinate with a log-concave density,
:math:`(A, \\rho) \\mapsto \\Pr(\\varsigma \\in [A, A + \\rho (b - a)])` is log-concave
(`prekopa1973logarithmic`), and :math:`\\{((a - m)/s, 1/s)\\}` over a box of
:math:`(m, s)` is a convex quadrilateral, so the minimum is at one of the four corners of the
box; the maximum has a closed form. For a symmetric density with one peak and a fixed scale
this is Theorem 1 of Dutreix and Coogan 2021 (`dutreix2021specification`); for a Gaussian with
an interval of means and variances it is Blaas et al. 2020, Prop. 2 (`blaas2020adversarial`). The
coordinates are independent, so the ranges multiply (Dutreix and Coogan, Prop. 2).

**Rounding.** The two ends of a range are moved outwards by the error of the normal
distribution function, so the tails of a Gaussian without a cut-off never make a landing
probability exactly 0 or 1. The rounding of the shift, the scale and the target itself is not
directed, as elsewhere in ddma: a target that touches the support of the noise to within
rounding can be reported as missed or covered.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability
from ..geometry.sets import Box

__all__ = [
    "BoxProbability",
    "BoxProbabilityRange",
    "GaussianNoise",
    "IndependentNoise",
    "NoiseLaw",
    "Normal1D",
    "SampledNoise",
    "Uniform1D",
    "UniformNoise",
    "clopper_pearson",
]

#: relative error allowed for the normal distribution function (Cephes documents a peak
#: relative error of a few 1e-14)
_REL = 1e-13
_TINY = np.finfo(float).tiny


@runtime_checkable
class NoiseLaw(Protocol):
    """The law of a random vector: its dimension and independent draws."""

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        ...

    def sample(self, rng, n: int):
        """``n`` independent draws, shape (n, dim)."""
        ...


@register_capability
@runtime_checkable
class BoxProbability(Protocol):
    """Capability of a law: the probability that :math:`m + s \\odot \\varsigma` lands in a
    box, computed (not estimated)."""

    def box_probability(self, lo, hi, shift, scale):
        """Shape (K, J) for K rows of shift and scale and J boxes."""
        ...


@register_capability
@runtime_checkable
class BoxProbabilityRange(Protocol):
    """Capability of a law: bounds on the landing probability over boxes of shifts and
    scales."""

    def box_range(self, lo, hi, shift_lo, shift_hi, scale_lo, scale_hi, beta=None):
        """``(p_lo, p_hi)``, each (K, J); ``beta`` for laws known only from samples."""
        ...


# --------------------------------------------------------------------------- helpers
def _upper_tail(t):
    """:math:`\\Pr(Z \\ge t)` of a standard normal, accurate in both tails."""
    t = np.asarray(t, dtype=float)
    try:
        from scipy.special import ndtr
    except ImportError:  # SciPy is optional for ddma
        flat = [0.5 * math.erfc(v / math.sqrt(2.0)) for v in t.ravel()]
        return np.array(flat, dtype=float).reshape(t.shape)
    return ndtr(-t)


def beta_quantile_above(a, b, tail):
    """The number that a beta(``a``, ``b``) variable exceeds with probability ``tail``.

    Computed from ``tail`` itself: the quantile at ``1 - tail`` is the same number, but
    ``1 - tail`` is 1 in floating point for ``tail`` below about 1e-16, which gives 1 whatever
    the data. Where SciPy finds no value (tails below about 1e-100) it is 1, the safe side of an
    upper limit. Needs SciPy."""
    try:
        from scipy.special import betainccinv
    except ImportError:  # SciPy before 1.11
        from scipy.special import betaincinv

        # 1 minus a beta(a, b) variable has the law beta(b, a) [elementary]
        x = 1.0 - betaincinv(b, a, tail)
    else:
        x = betainccinv(a, b, tail)
    return np.where(np.isnan(x), 1.0, x)


def beta_quantile_below(a, b, tail):
    """The number below which a beta(``a``, ``b``) variable lies with probability ``tail``; 0, the
    safe side of a lower limit, where SciPy finds no value. Needs SciPy."""
    from scipy.special import betaincinv

    x = betaincinv(a, b, tail)
    return np.where(np.isnan(x), 0.0, x)


def clopper_pearson(k, n: int, beta: float):
    """Two-sided confidence interval for a success probability from ``k`` successes in ``n``
    independent trials: with probability at least :math:`1 - \\beta` over the trials it
    contains the true value (`clopper1934use`, in the usual form with quantiles of
    the beta distribution; :math:`\\beta / 2` on each side). ``k`` may be an array. Needs
    SciPy. Returns ``(lo, hi)``."""

    if not 0 < float(beta) < 1:
        raise ValueError("beta must lie strictly between 0 and 1")
    n = int(n)
    k = np.asarray(k, dtype=float)
    if n < 1 or np.any((k < 0) | (k > n)):
        raise ValueError("needs n >= 1 trials and 0 <= k <= n successes")
    a = 0.5 * float(beta)
    lo = np.where(k > 0, beta_quantile_below(np.maximum(k, 1), n - k + 1, a), 0.0)
    hi = np.where(k < n, beta_quantile_above(k + 1, np.maximum(n - k, 1), a), 1.0)
    return lo, hi


# --------------------------------------------------------------------------- 1-D laws
class _Interval1D:
    """Common part of the one-dimensional laws: a support ``[lower, upper]``."""

    lower: float
    upper: float

    def _split(self, a, b):
        """The window cut to the support, whether it misses it, whether it covers it."""
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        ca, cb = np.maximum(a, self.lower), np.minimum(b, self.upper)
        return ca, cb, ca > cb, (a <= self.lower) & (b >= self.upper)

    def _clip_rate(self, root, al, be):
        # 0 <= al < be: the mass of [al r, be r] does not decrease while al r < lower and
        # does not increase once be r > upper; between the two the density decides (root)
        low = np.zeros_like(al)
        if self.lower > 0:
            low = self.lower / al
        up = np.full_like(be, max(self.upper, 0.0)) / be
        up = np.where(np.isnan(up), np.inf, up)  # inf / inf: never past the support
        return np.where(low > up, low, np.minimum(np.maximum(root, low), up))


class Normal1D(_Interval1D):
    """The normal law :math:`N(\\text{mean}, \\text{std}^2)`, cut off to ``[lower, upper]``
    when given (the density is zero outside and rescaled inside, as in Lahijanian et al. 2015,
    Sec. VIII-A). ``mean`` and ``std`` are those before the cut-off. ``std = 0`` is allowed: a
    coordinate that always takes the value ``mean``."""

    def __init__(self, mean: float = 0.0, std: float = 1.0, lower=-np.inf, upper=np.inf):
        self.mean, self.std = float(mean), float(std)
        self.lower, self.upper = float(lower), float(upper)
        if not (np.isfinite(self.mean) and np.isfinite(self.std) and self.std >= 0):
            raise ValueError("a normal law needs a finite mean and a finite std >= 0")
        if not self.lower < self.upper:
            raise ValueError("the cut-off interval must satisfy lower < upper")
        if self.std == 0:
            if not self.lower <= self.mean <= self.upper:
                raise ValueError("a constant value must lie in the cut-off interval")
            self._total = 1.0
        else:
            self._total = float(self._raw(np.array(self.lower), np.array(self.upper))[0])
            if not self._total > 1e-290:
                raise ValueError("the cut-off interval has (numerically) no probability")

    def _raw(self, a, b):
        # Pr([a, b]) before the cut-off from the tails that do not cancel, and an error bound
        ta, tb = (a - self.mean) / self.std, (b - self.mean) / self.std
        right, left = ta > 0, tb < 0
        first = _upper_tail(np.where(left, -tb, ta))
        second = _upper_tail(np.where(left, -ta, tb))
        outside = _upper_tail(-ta) + _upper_tail(tb)
        one_side = right | left
        p = np.where(one_side, first - second, 1.0 - outside)
        # a rounding error of t changes the tail at t by about t^2 eps, relatively
        # (beyond 1e3 the tail itself is zero)
        t = np.minimum(np.abs(np.where(left, tb, ta)), 1e3)
        rel = _REL + 4 * np.finfo(float).eps * t**2
        return np.maximum(p, 0.0), np.where(one_side, rel * first, _REL)

    def mass(self, a, b):
        """``(p, err)``: the probability of ``[a, b]`` and a bound on its rounding error
        (zero where the probability is exactly 0 or 1)."""
        ca, cb, miss, cover = self._split(a, b)
        if self.std == 0:
            a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
            hit = (a <= self.mean) & (self.mean <= b)
            # an end within rounding of the value: undecided (a zero mean compares exactly)
            eps, c = 4 * np.finfo(float).eps, self.mean
            near = [np.abs(v - c) < eps * (np.abs(v) + abs(c)) for v in (a, b)]
            return hit.astype(float), (near[0] | near[1]).astype(float)
        cb = np.where(miss, ca, cb)
        p, err = self._raw(ca, cb)
        cut = np.isfinite(self.lower) or np.isfinite(self.upper)
        p, err = p / self._total, 2 * err / self._total + _TINY + (1e-15 if cut else 0.0)
        p = np.where(miss, 0.0, np.where(cover, 1.0, np.minimum(p, 1.0)))
        return p, np.where(miss | cover, 0.0, err)

    def best_start(self, length):
        """The start :math:`t` for which ``[t, t + length]`` has the largest probability."""
        t = np.maximum(self.mean - 0.5 * length, self.lower)
        return np.minimum(t, self.upper - length)

    def best_rate(self, al, be):
        """For :math:`0 \\le \\alpha < \\beta`: the rate :math:`\\rho \\ge 0` for which
        :math:`[\\alpha\\rho, \\beta\\rho]` has the largest probability."""
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(be == al, 1.0 / al, np.log(be / al) / (be - al))
            root = (self.mean + np.sqrt(self.mean**2 + 2 * self.std**2 * (be + al) * k)) / (be + al)
            root = np.where(np.isinf(be), 0.0, root)
            return self._clip_rate(np.maximum(np.nan_to_num(root, nan=0.0, posinf=np.inf), 0.0),
                                   al, be)  # fmt: skip

    def reflected(self) -> Normal1D:
        """The law of :math:`-\\varsigma`."""
        return Normal1D(-self.mean, self.std, -self.upper, -self.lower)

    def sample(self, rng, n: int):
        """``n`` independent draws."""
        n = int(n)
        if self.std == 0:
            return np.full(n, self.mean)
        if np.isinf(self.lower) and np.isinf(self.upper):
            return rng.normal(self.mean, self.std, n)
        if self._total >= 0.05:

            def draw(k):
                v = rng.normal(self.mean, self.std, k)
                return v[(v >= self.lower) & (v <= self.upper)]
        elif np.isfinite(self.lower) and np.isfinite(self.upper):
            peak = min(max(self.mean, self.lower), self.upper)

            def draw(k):
                v = rng.uniform(self.lower, self.upper, k)
                e = ((v - self.mean) ** 2 - (peak - self.mean) ** 2) / (2 * self.std**2)
                return v[rng.uniform(size=k) <= np.exp(-e)]
        else:
            raise ValueError("sampling this far into one tail of a normal law is not supported")
        return _fill(draw, n, 1)[:, 0]

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "normal_1d",
            "mean": self.mean,
            "std": self.std,
            "lower": self.lower,
            "upper": self.upper,
        }


class Uniform1D(_Interval1D):
    """The uniform law on ``[lower, upper]``."""

    def __init__(self, lower: float, upper: float):
        self.lower, self.upper = float(lower), float(upper)
        if not (np.isfinite(self.lower) and np.isfinite(self.upper) and self.lower < self.upper):
            raise ValueError("a uniform law needs finite bounds with lower < upper")

    def mass(self, a, b):
        """``(p, err)`` as :meth:`Normal1D.mass`."""
        ca, cb, miss, cover = self._split(a, b)
        p = np.clip((cb - ca) / (self.upper - self.lower), 0.0, 1.0)
        p = np.where(miss, 0.0, np.where(cover, 1.0, p))
        return p, np.where(miss | cover, 0.0, 1e-15)

    def best_start(self, length):
        """As :meth:`Normal1D.best_start` (one of the best starts; they are not unique)."""
        t = np.maximum(0.5 * (self.lower + self.upper) - 0.5 * length, self.lower)
        return np.minimum(t, self.upper - length)

    def best_rate(self, al, be):
        """As :meth:`Normal1D.best_rate`: the mass grows with the length until the window
        leaves the support."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._clip_rate(np.where(np.isinf(be), 0.0, np.inf), al, be)

    def reflected(self) -> Uniform1D:
        """The law of :math:`-\\varsigma`."""
        return Uniform1D(-self.upper, -self.lower)

    def sample(self, rng, n: int):
        """``n`` independent draws."""
        return rng.uniform(self.lower, self.upper, int(n))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "uniform_1d", "lower": self.lower, "upper": self.upper}


def _fill(draw, n: int, dim: int, max_rounds: int = 10_000):
    """``n`` accepted rows from ``draw(k)`` (rejection sampling)."""
    parts, have = [], 0
    for _ in range(max_rounds):
        if have >= n:
            break
        got = np.asarray(draw(max(64, 2 * (n - have)))).reshape(-1, dim)
        parts.append(got)
        have += got.shape[0]
    else:
        raise ValueError("the cut-off set has too little probability to sample by rejection")
    return np.vstack(parts)[:n] if parts else np.zeros((0, dim))


# --------------------------------------------------------------------------- the range
def _mass_at(law, a, b, m, s):
    """:math:`\\Pr(m + s\\varsigma \\in [a, b])` and its error bound; ``s = 0`` is the
    noise-free successor."""
    a, b, m, s = np.broadcast_arrays(a, b, m, s)
    still = s == 0
    d = np.where(still, 1.0, s)
    with np.errstate(over="ignore"):  # a scale near zero sends the window's ends to infinity
        lo, hi = (a - m) / d, (b - m) / d
    p, err = law.mass(lo, hi)
    return np.where(still, (a <= m) & (m <= b), p), np.where(still, 0.0, err)


def _best_scale(law, a, b, m, s_lo, s_hi):
    """The scale in ``[s_lo, s_hi]`` with the largest mass for a fixed shift ``m``."""
    al, be = np.broadcast_arrays(a - m, b - m)
    right, left = al >= 0, be <= 0
    r = np.where(right, law.best_rate(np.where(right, al, 1.0), np.where(right, be, 2.0)), np.inf)
    mirrored = law.reflected().best_rate(np.where(left, -be, 1.0), np.where(left, -al, 2.0))
    r = np.where(left & ~right, mirrored, r)  # al < 0 < be: the smaller the scale the better
    with np.errstate(divide="ignore"):
        return np.clip(1.0 / r, s_lo, s_hi)


def _best_shift(law, a, b, m_lo, m_hi, s):
    """The shift in ``[m_lo, m_hi]`` with the largest mass for a fixed scale ``s``."""
    a, b, s = np.broadcast_arrays(a, b, s)
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    a0, b0 = np.where(both, a, 0.0), np.where(both, b, 0.0)
    d = np.where(s == 0, 1.0, s)
    with np.errstate(over="ignore"):
        length = (b0 - a0) / d
    still = (s == 0) | np.isinf(length)  # so small a scale that the noise does not count
    start = law.best_start(np.where(still, 0.0, length))
    m = np.where(still, 0.5 * (a0 + b0), a0 - s * start)
    m = np.where(both, m, np.where(fb, -np.inf, np.where(fa, np.inf, 0.0)))
    return np.clip(m, m_lo, m_hi)


def coordinate_range(law, a, b, m_lo, m_hi, s_lo, s_hi):
    """Smallest and largest :math:`\\Pr(m + s\\varsigma \\in [a, b])` over
    :math:`m \\in [m_{lo}, m_{hi}]`, :math:`s \\in [s_{lo}, s_{hi}]` for a one-dimensional law
    with a log-concave density, moved outwards by the rounding error (``R-0090``)."""
    fixed = np.all(np.asarray(s_lo) == np.asarray(s_hi))
    lo, hi = np.inf, -np.inf
    for s in (s_lo,) if fixed else (s_lo, s_hi):
        for m in (m_lo, m_hi):
            p, err = _mass_at(law, a, b, m, s)
            lo = np.minimum(lo, p - err)
            hi = np.maximum(hi, p + err)
    best = [(_best_shift(law, a, b, m_lo, m_hi, s_lo), s_lo)]
    if not fixed:
        best += [(m, _best_scale(law, a, b, m, s_lo, s_hi)) for m in (m_lo, m_hi)]
    for m, s in best:
        p, err = _mass_at(law, a, b, m, s)
        hi = np.maximum(hi, p + err)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def coordinate_least(law, a, b, m_lo, m_hi, s):
    """The smallest value of :func:`coordinate_range` alone, for one scale ``s``: that of the
    worse end of ``[m_lo, m_hi]``."""
    ends = (_mass_at(law, a, b, m, s) for m in (m_lo, m_hi))
    return np.clip(np.minimum(*(p - err for p, err in ends)), 0.0, 1.0)


def _targets(lo, hi, n: int):
    lo, hi = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (lo, hi))
    if lo.shape != hi.shape or lo.shape[1] != n:
        raise ValueError(f"the target boxes need {n} columns, got {lo.shape} and {hi.shape}")
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("the target boxes must satisfy lo <= hi")
    return lo, hi


def _pairs(v, w, n: int, name: str, sign: bool = False):
    v, w = (np.atleast_2d(np.asarray(z, dtype=float)) for z in (v, w))
    if v.shape[1] != n or w.shape[1] != n:
        raise ValueError(f"the {name} needs {n} columns")
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(w))):
        raise ValueError(f"the {name} must be finite")
    if np.any(v > w):
        raise ValueError(f"the bounds of the {name} must satisfy lo <= hi")
    if sign and np.any(v < 0):
        raise ValueError("the noise scale must not be negative")
    return v, w


# --------------------------------------------------------------------------- vector laws
class IndependentNoise:
    """Noise with independent coordinates, each a one-dimensional law with a log-concave
    density.

    ``components`` are :class:`Normal1D`, :class:`Uniform1D` or any object with ``lower``,
    ``upper``, ``mass``, ``best_start``, ``best_rate``, ``reflected``, ``sample`` and
    ``to_dict`` as they define them. The density must be log-concave: :meth:`box_range` rests
    on it and cannot check it.
    """

    def __init__(self, components):
        self.components = tuple(components)
        if not self.components:
            raise ValueError("noise needs at least one coordinate")

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return len(self.components)

    @property
    def support(self) -> Box:
        """The smallest closed box that holds the noise with probability one (infinite
        bounds where a coordinate is not cut off)."""
        return Box([c.lower for c in self.components], [c.upper for c in self.components])

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` independent draws, shape (n, dim)."""
        return np.column_stack([c.sample(rng, int(n)) for c in self.components])

    def box_probability(self, lo, hi, shift=None, scale=None) -> np.ndarray:
        """:math:`\\Pr(m + s \\odot \\varsigma \\in [lo, hi])`, shape (K, J): ``lo``, ``hi``
        (J, n) boxes, ``shift`` and ``scale`` (K, n) (default 0 and 1). The product over the
        coordinates, which are independent."""
        n = self.dim
        lo, hi = _targets(lo, hi, n)
        m = np.zeros((1, n)) if shift is None else shift
        s = np.ones((1, n)) if scale is None else scale
        m, _ = _pairs(m, m, n, "shift")
        s, _ = _pairs(s, s, n, "noise scale", sign=True)
        out = 1.0
        for i, law in enumerate(self.components):
            p, _ = _mass_at(law, lo[None, :, i], hi[None, :, i], m[:, None, i], s[:, None, i])
            out = out * p
        return out

    def box_range(
        self, lo, hi, shift_lo, shift_hi, scale_lo=None, scale_hi=None, beta=None
    ) -> tuple:
        """``(p_lo, p_hi)``, each (K, J): the smallest and the largest landing probability
        when the shift ranges over the box ``[shift_lo, shift_hi]`` and the scale over
        ``[scale_lo, scale_hi]`` (K rows; default scale 1), both ends moved outwards by the
        rounding error (``R-0090``). Attained when shift and scale take every value of their
        boxes, otherwise a sound enclosure. ``beta`` is not used: the law is known."""
        n = self.dim
        lo, hi = _targets(lo, hi, n)
        m1, m2 = _pairs(shift_lo, shift_hi, n, "shift")
        s1 = np.ones((1, n)) if scale_lo is None else scale_lo
        s1, s2 = _pairs(s1, s1 if scale_hi is None else scale_hi, n, "noise scale", sign=True)
        p_lo = p_hi = 1.0
        possible = True  # no factor is exactly zero (a product may still underflow to zero)
        for i, law in enumerate(self.components):
            # the cells of a partition share their sides: compute each side once
            side, at = np.unique(np.stack([lo[:, i], hi[:, i]]), axis=1, return_inverse=True)
            a, b = coordinate_range(
                law, side[None, 0], side[None, 1],
                m1[:, None, i], m2[:, None, i], s1[:, None, i], s2[:, None, i],
            )  # fmt: skip
            a, b = a[:, at.reshape(-1)], b[:, at.reshape(-1)]
            p_lo, p_hi, possible = p_lo * a, p_hi * b, possible & (b > 0)
        if n > 1:  # n - 1 products, each rounded; 0 and 1 stay exact
            eps = n * np.finfo(float).eps
            p_lo = np.where(p_lo == 1.0, 1.0, p_lo * (1 - eps))
            p_hi = np.where(possible, np.maximum(p_hi * (1 + eps), _TINY), 0.0)
        return p_lo, np.minimum(p_hi, 1.0)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "independent_noise", "components": [c.to_dict() for c in self.components]}


class UniformNoise(IndependentNoise):
    """Noise uniform on a bounded box (a :class:`~ddma.core.Box`, or two corners)."""

    def __init__(self, lo, hi=None):
        box = lo if hi is None else Box(lo, hi)
        super().__init__([Uniform1D(a, b) for a, b in zip(box.lo, box.hi)])


class GaussianNoise:
    """Gaussian noise :math:`N(\\text{mean}, \\text{cov})`, cut off to ``support`` when given.

    Parameters
    ----------
    mean : vector (n,), or a number.
    cov : covariance (n, n), symmetric positive semidefinite (correlations up to 1e-14 are
        rounding and set to zero); or give ``std``, the standard
        deviations of independent coordinates.
    support : a set the noise is cut off to (density zero outside, rescaled inside; mean and
        covariance are those before the cut-off).

    With a diagonal covariance and no cut-off or a :class:`~ddma.core.Box`, the coordinates
    are independent and the law offers :class:`BoxProbability` and
    :class:`BoxProbabilityRange`. Otherwise it only samples: a Gaussian with correlated
    coordinates has no closed-form box probability. Changing the coordinates so that the
    covariance becomes diagonal (Cauchi et al. 2019, `cauchi2019efficiency`, Prop. 1 and Def. 11;
    :class:`~ddma.core.Frame`) makes it independent; :meth:`image` gives the law there.
    """

    def __init__(self, mean=0.0, cov=None, *, std=None, support=None):
        if (cov is None) == (std is None):
            raise ValueError("give the covariance cov or the standard deviations std")
        if cov is None:
            std = np.atleast_1d(np.asarray(std, dtype=float))
            if np.any(std < 0):
                raise ValueError("standard deviations must not be negative")
            n = max(std.size, np.size(mean))
            cov = np.diag(np.broadcast_to(std, (n,)) ** 2)
        cov = np.atleast_2d(np.asarray(cov, dtype=float)).copy()
        n = cov.shape[0]
        if cov.shape != (n, n) or not np.all(np.isfinite(cov)):
            raise ValueError("cov must be a finite square matrix")
        # off-diagonal rounding is judged relative to the standard deviations
        std = np.sqrt(np.maximum(np.diag(cov), 0.0))
        size = np.outer(std, std)
        if np.any(np.abs(cov - cov.T) > 1e-12 * size):
            raise ValueError("cov must be symmetric")
        self.mean = np.broadcast_to(np.asarray(mean, dtype=float), (n,)).copy()
        if not np.all(np.isfinite(self.mean)):
            raise ValueError("mean must be finite")
        cov = 0.5 * (cov + cov.T)
        cov[(np.abs(cov) <= 1e-14 * size) & ~np.eye(n, dtype=bool)] = 0.0
        self.cov = cov
        w, V = np.linalg.eigh(self.cov)
        if w.min() < -1e-12 * max(w.max(), 0.0) or np.any(np.diag(cov) < 0):
            raise ValueError("cov must be positive semidefinite")
        self._root = V * np.sqrt(np.maximum(w, 0.0))
        self.cut_off = support
        if support is not None and getattr(support, "dim", n) != n:
            raise ValueError(f"the cut-off set must have dimension {n}")
        diagonal = not np.any(self.cov - np.diag(np.diag(self.cov)))
        self._independent = None
        if diagonal and (support is None or isinstance(support, Box)):
            lo = np.full(n, -np.inf) if support is None else support.lo
            hi = np.full(n, np.inf) if support is None else support.hi
            self._independent = IndependentNoise(
                Normal1D(m, s, a, b)
                for m, s, a, b in zip(self.mean, np.sqrt(np.diag(self.cov)), lo, hi)
            )

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return int(self.mean.size)

    @property
    def support(self):
        """A closed set that holds the noise with probability one."""
        if self.cut_off is not None:
            return self.cut_off
        return Box(np.full(self.dim, -np.inf), np.full(self.dim, np.inf))

    @property
    def components(self) -> tuple | None:
        """The one-dimensional laws of independent coordinates, or None."""
        return None if self._independent is None else self._independent.components

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: box probabilities for independent
        coordinates."""
        return () if self._independent is None else (BoxProbability, BoxProbabilityRange)

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` independent draws, shape (n, dim) (by rejection for a cut-off law)."""
        if self._independent is not None:
            return self._independent.sample(rng, n)

        def draw(k):
            v = self.mean + rng.standard_normal((k, self.dim)) @ self._root.T
            return v if self.cut_off is None else v[np.asarray(self.cut_off.contains(v))]

        return _fill(draw, int(n), self.dim)

    def _need_independent(self) -> IndependentNoise:
        if self._independent is None:
            raise TypeError(
                "no closed-form box probability: the coordinates of this Gaussian are not "
                "independent (correlated, or cut off to a set that is not a box). Change the "
                "coordinates so that the covariance is diagonal, or estimate by simulation "
                "(StochasticSystem.estimate_landing)"
            )
        return self._independent

    def box_probability(self, lo, hi, shift=None, scale=None) -> np.ndarray:
        """As :meth:`IndependentNoise.box_probability`; TypeError when the coordinates are
        not independent."""
        return self._need_independent().box_probability(lo, hi, shift, scale)

    def box_range(self, lo, hi, shift_lo, shift_hi, scale_lo=None, scale_hi=None, beta=None):
        """As :meth:`IndependentNoise.box_range`; TypeError when the coordinates are not
        independent."""
        return self._need_independent().box_range(
            lo, hi, shift_lo, shift_hi, scale_lo, scale_hi, beta
        )

    def image(self, G) -> GaussianNoise:
        """The law of :math:`G \\varsigma`, :math:`N(G\\,\\text{mean}, G\\,\\text{cov}\\,G^\\top)`
        [elementary]; not for a cut-off law. Off-diagonal covariances below 1e-14 of the
        size of the terms they are summed from are rounding and set to zero."""
        if self.cut_off is not None:
            raise TypeError("the image of a cut-off Gaussian is not a Gaussian cut off to a box")
        G = np.atleast_2d(np.asarray(G, dtype=float))
        cov = G @ self.cov @ G.T
        d = np.sqrt(np.maximum(np.diag(cov), 0.0))
        size = np.sqrt(np.sum((np.abs(G) @ np.abs(self._root)) ** 2, axis=1))
        small = np.abs(cov) <= 1e-14 * np.outer(size, size)
        cov = np.where(small & ~np.eye(d.size, dtype=bool), 0.0, cov)
        return GaussianNoise(G @ self.mean, 0.5 * (cov + cov.T))

    def to_dict(self) -> dict:
        """Plain-data form."""
        s = self.cut_off
        return {
            "type": "gaussian_noise",
            "mean": self.mean.tolist(),
            "cov": self.cov.tolist(),
            "support": s.to_dict() if hasattr(s, "to_dict") else None,
        }


class SampledNoise:
    """Noise whose law is unknown; ``samples`` (N, n) are independent draws of it.

    :meth:`box_range` needs a confidence parameter ``beta``: sample ``j`` *surely* lands in
    the target when it does so for every shift and scale of the box, and *possibly* lands
    when it does so for some. The two counts are binomial, so their Clopper-Pearson bounds
    enclose the landing probability of every point of the cell with probability at least
    :math:`1 - \\beta` over the samples [elementary, from Clopper and Pearson 1934]. Badings
    et al. 2023 (`badings2023robust`, Def. 6) count the same way for a single shift, where
    the two counts agree, and bound the probability with the scenario approach (Thm. 1).
    The level holds for **one** cell and target; for a table of :math:`M` entries divide
    :math:`\\beta` by :math:`M` (union bound). The cells and targets must be
    chosen without looking at the samples.
    """

    def __init__(self, samples):
        s = np.array(samples, dtype=float)
        s = s.reshape(-1, 1) if s.ndim == 1 else s
        if s.ndim != 2 or s.shape[0] < 1 or s.shape[1] < 1 or not np.all(np.isfinite(s)):
            raise ValueError("samples must be a non-empty finite (N, n) array")
        s.setflags(write=False)
        self.samples = s

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return int(self.samples.shape[1])

    @property
    def support(self) -> None:
        """None: samples do not reveal the support."""
        return None

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: ranges with a confidence, no probability."""
        return (BoxProbabilityRange,)

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` draws with replacement from the samples (the empirical law, which only
        resembles the true one)."""
        return self.samples[rng.integers(0, self.samples.shape[0], int(n))]

    def counts(self, lo, hi, shift_lo, shift_hi, scale_lo=None, scale_hi=None) -> tuple:
        """``(sure, possible)``, each (K, J): how many samples land in the target for every,
        and for some, shift and scale of the box."""
        n = self.dim
        lo, hi = _targets(lo, hi, n)
        m1, m2 = _pairs(shift_lo, shift_hi, n, "shift")
        s1 = np.ones((1, n)) if scale_lo is None else scale_lo
        s1, s2 = _pairs(s1, s1 if scale_hi is None else scale_hi, n, "noise scale", sign=True)
        m1, m2, s1, s2 = np.broadcast_arrays(m1, m2, s1, s2)
        shape = (m1.shape[0], lo.shape[0])
        sure, possible = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)
        for k in range(shape[0]):
            a, b = s1[k] * self.samples, s2[k] * self.samples
            first, last = m1[k] + np.minimum(a, b), m2[k] + np.maximum(a, b)
            every = np.ones((self.samples.shape[0], shape[1]), dtype=bool)
            some = every.copy()
            for i in range(n):
                f, g = first[:, i, None], last[:, i, None]
                every &= (f >= lo[:, i]) & (g <= hi[:, i])
                some &= (g >= lo[:, i]) & (f <= hi[:, i])
            sure[k], possible[k] = every.sum(axis=0), some.sum(axis=0)
        return sure, possible

    def box_range(self, lo, hi, shift_lo, shift_hi, scale_lo=None, scale_hi=None, beta=None):
        """``(p_lo, p_hi)``, each (K, J), that enclose the landing probability with
        probability at least :math:`1 - \\beta` over the samples, for each entry on its own
        (see the class)."""
        if beta is None:
            raise ValueError("a law known from samples needs a confidence parameter beta")
        sure, possible = self.counts(lo, hi, shift_lo, shift_hi, scale_lo, scale_hi)
        N = self.samples.shape[0]
        return clopper_pearson(sure, N, beta)[0], clopper_pearson(possible, N, beta)[1]

    def to_dict(self) -> dict:
        """Plain-data form (the number of samples, not the samples)."""
        return {"type": "sampled_noise", "dim": self.dim, "n_samples": self.samples.shape[0]}
