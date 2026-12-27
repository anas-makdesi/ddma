"""Polynomials with exact coefficients and proven bounds of their values on a box.

A :class:`Polynomial` in :math:`n` variables keeps its coefficients as fractions. A number
given as a float stands for exactly that float, so sums, products and compositions have no
rounding error. A function written with ``+ - *`` and integer powers, called with
:func:`polynomial_variables`, returns the polynomials it computes.

:func:`polynomial_range` bounds the values of a polynomial on a box. On :math:`[0, 1]^n` a
polynomial of degree :math:`d_i` in variable :math:`i` is

.. math:: p(t) = \\sum_{j \\le d} b_j \\prod_i \\binom{d_i}{j_i} t_i^{j_i} (1 - t_i)^{d_i - j_i},
          \\qquad b_j = \\sum_{k \\le j} \\prod_i \\frac{\\binom{j_i}{k_i}}{\\binom{d_i}{k_i}} a_k

(:math:`a` the usual coefficients). The products are not negative and sum to 1, so
:math:`\\min_j b_j \\le p \\le \\max_j b_j`, and the :math:`b_j` at the corners are values of
:math:`p` [elementary]. The box is halved until both bounds are as close as asked. All of it is
exact; only the result is rounded, outwards.
"""

from __future__ import annotations

import heapq
import itertools
import math
from fractions import Fraction

import numpy as np

__all__ = [
    "Polynomial",
    "polynomial_variables",
    "as_polynomial",
    "polynomial_range",
    "round_down",
    "round_up",
]


def round_up(q) -> float:
    """The smallest float that is at least the fraction ``q``."""
    f = float(q)
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)


def round_down(q) -> float:
    """The largest float that is at most the fraction ``q``."""
    return -round_up(-q)


class Polynomial:
    """A polynomial in ``n`` variables: ``terms`` maps exponents (tuples of length ``n``) to
    coefficients (kept as fractions; zero coefficients are dropped)."""

    __slots__ = ("n", "terms")
    __array_ufunc__ = None  # a NumPy number or array on the left hands over to this class

    def __init__(self, n: int, terms):
        self.n = int(n)
        out = {}
        for e, c in dict(terms).items():
            e = tuple(int(k) for k in e)
            if len(e) != self.n or min(e, default=0) < 0:
                raise ValueError(f"an exponent needs {self.n} entries, none negative: {e}")
            c = _fraction(c)
            if c:
                out[e] = c
        self.terms = out

    def _other(self, q):
        if isinstance(q, Polynomial):
            if q.n != self.n:
                raise ValueError("the polynomials have different numbers of variables")
            return q
        return as_polynomial(q, self.n)

    def __add__(self, q):
        out = dict(self.terms)
        for e, c in self._other(q).terms.items():
            out[e] = out.get(e, 0) + c
        return Polynomial(self.n, out)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial(self.n, {e: -c for e, c in self.terms.items()})

    def __sub__(self, q):
        return self + (-self._other(q))

    def __rsub__(self, q):
        return self._other(q) - self

    def __mul__(self, q):
        out = {}
        for (e, c), (f, d) in itertools.product(self.terms.items(), self._other(q).terms.items()):
            k = tuple(a + b for a, b in zip(e, f, strict=True))
            out[k] = out.get(k, 0) + c * d
        return Polynomial(self.n, out)

    __rmul__ = __mul__

    def __truediv__(self, q):
        return self * (1 / _fraction(q))

    def __pow__(self, k):
        if isinstance(k, float) and k.is_integer():
            k = int(k)
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise TypeError("a polynomial has only powers 0, 1, 2, ...")
        out = as_polynomial(1, self.n)
        for _ in range(int(k)):
            out = out * self
        return out

    def compose(self, inner) -> Polynomial:
        """:math:`p(q_1, \\dots, q_n)` for polynomials ``inner`` in common variables."""
        inner = list(inner)
        if len(inner) != self.n or not all(isinstance(q, Polynomial) for q in inner):
            raise ValueError(f"compose needs {self.n} polynomials")
        m = inner[0].n
        out = as_polynomial(0, m)
        for e, c in self.terms.items():
            t = as_polynomial(c, m)
            for q, k in zip(inner, e, strict=True):
                t = t * q**k
            out = out + t
        return out

    def derivative(self, i: int) -> Polynomial:
        """The partial derivative in the variable with number ``i``."""
        out = {}
        for e, c in self.terms.items():
            if e[i]:
                out[(*e[:i], e[i] - 1, *e[i + 1 :])] = c * e[i]
        return Polynomial(self.n, out)

    @property
    def degree(self) -> int:
        """The largest sum of exponents (0 for a constant)."""
        return max((sum(e) for e in self.terms), default=0)

    def __call__(self, x) -> np.ndarray:
        """Values at the rows of ``x``, in floating point."""
        X = np.atleast_2d(np.asarray(x, float))
        if X.shape[1] != self.n:
            raise ValueError(f"points must have {self.n} coordinates")
        out = np.zeros(len(X))
        for e, c in self.terms.items():
            out += float(c) * np.prod(X ** np.array(e, float), axis=1)
        return out

    def exact(self, x) -> Fraction:
        """The exact value at one point (floats stand for exactly themselves)."""
        v = [_fraction(t) for t in x]
        return sum(
            (c * math.prod(t**k for t, k in zip(v, e, strict=True))
             for e, c in self.terms.items()), Fraction(0),
        )  # fmt: skip

    def __repr__(self) -> str:
        return f"Polynomial({self.n}, {{{', '.join(f'{e}: {c}' for e, c in self.terms.items())}}})"


def _fraction(c) -> Fraction:
    if isinstance(c, Fraction):
        return c
    if isinstance(c, (int, np.integer)):
        return Fraction(int(c))
    if isinstance(c, np.ndarray) and c.ndim:
        raise TypeError("a polynomial works with numbers, not arrays: take entries one by one")
    c = float(c)
    if not math.isfinite(c):
        raise ValueError("coefficients must be finite")
    return Fraction(c)


def as_polynomial(q, n: int) -> Polynomial:
    """``q`` itself, or the constant polynomial ``q`` in ``n`` variables."""
    if isinstance(q, Polynomial):
        return q
    return Polynomial(n, {(0,) * n: q})


def polynomial_variables(n: int) -> list[Polynomial]:
    """The polynomials :math:`x_1, \\dots, x_n`."""
    return [Polynomial(n, {tuple(int(i == j) for j in range(n)): 1}) for i in range(n)]


def _bernstein(p: Polynomial, lo, hi):
    """Integer array and positive denominator of the coefficients ``b_j`` on ``[lo, hi]``."""
    d = [max((e[i] for e in p.terms), default=0) for i in range(p.n)]
    a = np.full([k + 1 for k in d], Fraction(0), dtype=object)
    for e, c in p.terms.items():
        a[e] = c
    for i, k in enumerate(d):  # x_i = lo_i + w t, then to the basis, one variable at a time
        w = hi[i] - lo[i]
        M = np.full((k + 1, k + 1), Fraction(0), dtype=object)  # coefficients of x^r in t^s
        for r in range(k + 1):
            for s in range(r + 1):
                M[s, r] = math.comb(r, s) * lo[i] ** (r - s) * w**s
        B = np.full((k + 1, k + 1), Fraction(0), dtype=object)
        for j in range(k + 1):
            for s in range(j + 1):
                B[j, s] = Fraction(math.comb(j, s), math.comb(k, s))
        a = np.moveaxis(np.tensordot(B.dot(M), a, axes=(1, i)), 0, i)
    den = math.lcm(*(c.denominator for c in a.ravel()))
    return np.vectorize(lambda c: int(c * den), otypes=[object])(a), den


def _halve(b, axis: int):
    """The coefficients on both halves of the box along one axis, times ``2 ** degree``."""
    b = np.moveaxis(b, axis, 0)
    k = b.shape[0] - 1
    left, right = np.empty_like(b), np.empty_like(b)
    row = b
    for j in range(k + 1):
        left[j] = row[0] * 2 ** (k - j)
        right[k - j] = row[-1] * 2 ** (k - j)
        row = row[:-1] + row[1:]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def _largest(b, den, lo, hi, tol, max_boxes):
    """(proven upper bound, point, its value) of the polynomial with coefficients ``b / den``."""
    n = b.ndim
    corner = list(itertools.product(*[(0, -1) if s > 1 else (0,) for s in b.shape]))

    def item(b, den, lo, hi):
        c = max(corner, key=lambda j: b[j])
        point = [hi[i] if j else lo[i] for i, j in enumerate(c)]
        return Fraction(b.max(), den), Fraction(b[c], den), point

    up, best, point = item(b, den, lo, hi)
    boxes = 1
    heap = [(-up, boxes, b, den, lo, hi)]
    while -heap[0][0] - best > tol and boxes < max_boxes:
        _, _, b, den, lo, hi = heapq.heappop(heap)
        # the axis along which the coefficients change most
        i = max(range(n), key=lambda i: np.abs(np.diff(b, axis=i)).max(initial=0))
        mid = (lo[i] + hi[i]) / 2
        den = den * 2 ** (b.shape[i] - 1)
        for half, (a, z) in zip(_halve(b, i), ((lo[i], mid), (mid, hi[i])), strict=True):
            l2, h2 = list(lo), list(hi)
            l2[i], h2[i] = a, z
            up, val, pt = item(half, den, l2, h2)
            if val > best:
                best, point = val, pt
            boxes += 1
            heapq.heappush(heap, (-up, boxes, half, den, l2, h2))
    return max(-heap[0][0], best), point, best


def polynomial_range(p, lo, hi, tol: float = 1e-9, max_boxes: int = 20000, points: bool = False):
    """Proven bounds ``(a, b)`` with :math:`a \\le p(x) \\le b` for all :math:`x` in
    :math:`[lo, hi]` (module docstring).

    Each bound is within ``tol`` of a value of ``p`` in the box, unless ``max_boxes`` boxes were
    used up first; the bounds hold in any case. With ``points`` the result is
    ``(a, b, x_a, x_b)`` with points of the box where nearly those values are taken.
    """
    if not isinstance(p, Polynomial):
        raise TypeError("p must be a Polynomial")
    lo, hi = [_fraction(v) for v in np.ravel(lo)], [_fraction(v) for v in np.ravel(hi)]
    if len(lo) != p.n or len(hi) != p.n or any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError(f"the box needs {p.n} coordinates with lo <= hi")
    tol = _fraction(tol)
    b, den = _bernstein(p, lo, hi)
    up, x_up, _ = _largest(b, den, lo, hi, tol, max_boxes)
    down, x_down, _ = _largest(-b, den, lo, hi, tol, max_boxes)
    a, z = round_down(-down), round_up(up)
    if not points:
        return a, z
    return a, z, np.array([float(v) for v in x_down]), np.array([float(v) for v in x_up])
