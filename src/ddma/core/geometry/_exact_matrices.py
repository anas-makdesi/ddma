"""Exact arithmetic for symmetric matrices of stored numbers: is one positive semidefinite?

Every float is a whole number times a power of two, so sums and products of matrices of floats are
matrices of whole numbers with one common power of two (:class:`Dyadic`). The question "no negative
eigenvalue?" is then answered by elimination without a rounding error (:func:`schur_value`,
fraction-free elimination, known as the algorithm of Bareiss: every entry
is a minor of the matrix, so its divisions leave no rest; R-0307), or, faster for a matrix with some
room, by a rounded Cholesky factor :math:`L` whose remainder :math:`M - L L^\\top` is diagonally
dominant with a nonnegative diagonal, checked in whole numbers
(:func:`is_psd`) [elementary: Gershgorin]."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

__all__ = [
    "Dyadic",
    "combine",
    "is_definite",
    "is_psd",
    "quadratic_forms",
    "schur_value",
    "sqrt_up",
]


def _zeros(shape) -> np.ndarray:
    out = np.empty(shape, dtype=object)
    out.fill(0)
    return out


class Dyadic:
    """The matrix ``ints * 2**-e`` (``ints``: Python integers)."""

    __slots__ = ("e", "ints")

    def __init__(self, ints, e: int = 0):
        self.ints, self.e = ints, int(e)

    @classmethod
    def of(cls, X) -> Dyadic:
        """A matrix of finite floats, exactly."""
        X = np.atleast_2d(np.asarray(X, float))
        if not np.all(np.isfinite(X)):
            raise ValueError("the numbers must be finite")
        out = _zeros(X.shape)
        parts = {}
        for i, j in zip(*np.nonzero(X)):
            num, den = float(X[i, j]).as_integer_ratio()
            parts[i, j] = num, den.bit_length() - 1
        e = max((d for _, d in parts.values()), default=0)
        for at, (num, d) in parts.items():
            out[at] = num << (e - d)
        return cls(out, e)

    @property
    def shape(self) -> tuple:
        return self.ints.shape

    @property
    def T(self) -> Dyadic:
        return Dyadic(self.ints.T, self.e)

    def __matmul__(self, other: Dyadic) -> Dyadic:
        if 0 in (*self.shape, *other.shape):
            return Dyadic(_zeros((self.shape[0], other.shape[1])))
        return Dyadic(self.ints.dot(other.ints), self.e + other.e)

    def __add__(self, other: Dyadic) -> Dyadic:
        e = max(self.e, other.e)
        return Dyadic(self.ints * (1 << (e - self.e)) + other.ints * (1 << (e - other.e)), e)

    def __neg__(self) -> Dyadic:
        return Dyadic(-self.ints, self.e)

    def __sub__(self, other: Dyadic) -> Dyadic:
        return self + (-other)

    def half_sum(self) -> Dyadic:
        """The symmetric part."""
        return Dyadic(self.ints + self.ints.T, self.e + 1)

    def place(self, rows: int, cols: int, at: tuple) -> Dyadic:
        """This matrix as a block at ``at`` of a zero matrix."""
        out = _zeros((rows, cols))
        i, j = at
        out[i : i + self.shape[0], j : j + self.shape[1]] = self.ints
        return Dyadic(out, self.e)

    def row(self, i: int) -> list:
        """One row as fractions."""
        return [Fraction(int(a), 1 << self.e) for a in self.ints[i]]

    def floats(self) -> np.ndarray:
        """Nearest floats."""
        one = 1 << self.e
        return np.array([[int(a) / one for a in r] for r in self.ints], float).reshape(self.shape)


def combine(terms) -> tuple:
    """``(ints, scale)`` with ``ints / scale`` the sum of ``weight * matrix`` over the pairs
    ``(weight, matrix)`` of a :class:`~fractions.Fraction` and a :class:`Dyadic`."""
    terms = [(Fraction(w), M) for w, M in terms if w != 0]
    e = max(M.e for _, M in terms)
    den = math.lcm(*(w.denominator for w, _ in terms))
    total = 0
    for w, M in terms:
        total = total + M.ints * ((w.numerator * (den // w.denominator)) << (e - M.e))
    return total, den << e


def _eliminate(M, R) -> tuple | None:
    """Fraction-free elimination of the symmetric integer matrix ``M`` with right sides ``R``
    (k, n). None when ``M`` has a negative direction. Otherwise per row ``r`` of ``R`` the number
    :math:`r M^+ r^\\top` as a fraction, None where ``r`` is not in the range of ``M``."""
    M, R = np.array(M, dtype=object), np.array(R, dtype=object)
    n, k = M.shape[0], R.shape[0]
    out = [Fraction(0)] * k
    before = 1
    for i in range(n):
        p = int(M[i, i])
        if p < 0:
            return None
        rest = slice(i + 1, n)
        if p == 0:
            if any(M[i, rest]):
                return None
            for r in range(k):
                if R[r, i] != 0:
                    out[r] = None
            continue
        col, right = M[rest, i].copy(), R[:, i].copy()
        for r in range(k):
            if out[r] is not None and right[r] != 0:
                out[r] += Fraction(int(right[r]) ** 2, p * before)
        if i + 1 < n:
            M[rest, rest] = (M[rest, rest] * p - np.multiply.outer(col, col)) // before
            if k:
                R[:, rest] = (R[:, rest] * p - np.multiply.outer(right, col)) // before
        before = p
    return tuple(out)


def _scaled_floats(M) -> tuple:
    """``(X, shift)``: float entries of ``M`` after row and column ``i`` are divided by
    ``2**shift[i]``, so that the diagonal is near 1."""
    shift = [(int(d).bit_length() + 1) // 2 for d in np.diag(M)]
    n = len(shift)
    X = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            X[i, j] = X[j, i] = int(M[i, j]) / (1 << (shift[i] + shift[j]))
    return X, shift


def _dominant(M) -> bool:
    """A quick proof that the integer matrix ``M`` is positive definite, or False."""
    if any(int(d) <= 0 for d in np.diag(M)):
        return False
    n = len(M)
    try:
        X, shift = _scaled_floats(M)
        low = np.linalg.eigvalsh(X)[0]
        if not low > 1e-13 * n:
            return False
        L = np.linalg.cholesky(X - 0.5 * low * np.eye(n))
    except (np.linalg.LinAlgError, OverflowError):
        return False
    bits = 60
    F = _zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            F[i, j] = int(math.ldexp(L[i, j], bits))
    # in the scaled coordinates, times 2^(2 bits + 2 top): whole numbers again
    top = max(shift)
    S = np.array([1 << (top - s) for s in shift], dtype=object)
    A = (M * S[:, None] * S[None, :]) * (1 << (2 * bits))
    A = A - F.dot(F.T) * (1 << (2 * top))
    off = np.abs(A).sum(axis=1) - np.abs(np.diag(A))
    return all(d >= o for d, o in zip(np.diag(A), off))


def is_psd(ints, quick: bool = False) -> bool:
    """Whether the symmetric integer matrix has no negative eigenvalue (exact). ``quick``: only the
    fast proof is tried, which needs some room; then False can be wrong, True cannot."""
    M = np.array(ints, dtype=object)
    if any(int(d) < 0 for d in np.diag(M)):
        return False
    keep = [i for i in range(len(M)) if any(M[i])]
    M = M[np.ix_(keep, keep)]
    if not len(M) or _dominant(M):
        return True
    return not quick and _eliminate(M, _zeros((0, len(M)))) is not None


def is_definite(ints) -> bool:
    """Whether the symmetric integer matrix has only positive eigenvalues (exact)."""
    M = np.array(ints, dtype=object)
    if _dominant(M):
        return True
    q = _eliminate(M, Dyadic.of(np.eye(len(M))).ints)
    return q is not None and None not in q


def schur_value(ints, scale, quick: bool = False) -> Fraction | None:
    """The largest :math:`s` for which ``ints / scale`` minus :math:`s` in the entry (0, 0) has no
    negative eigenvalue; None when there is none. ``quick``: a slightly smaller :math:`s` by the
    fast proof, or None when that does not succeed."""
    first, rest = ints[:1, 1:], ints[1:, 1:]
    corner = Fraction(int(ints[0, 0]), scale)
    if not np.any(first != 0):
        return corner if is_psd(rest, quick) else None
    if quick:
        return _quick_schur(ints, scale)
    q = _eliminate(rest, first)
    if q is None or q[0] is None:
        return None
    return corner - q[0] / scale


def _quick_schur(ints, scale) -> Fraction | None:
    """A lower bound of :func:`schur_value` found in floats and then proven."""
    M = np.array(ints, dtype=object)
    keep = [0] + [i for i in range(1, len(M)) if any(M[i])]
    M = M[np.ix_(keep, keep)]
    if any(int(d) <= 0 for d in np.diag(M)[1:]):
        return None
    try:
        X, shift = _scaled_floats(M[1:, 1:])
        row = np.array([int(a) / (1 << t) for a, t in zip(M[0, 1:], shift)])
        cost = float(row @ np.linalg.solve(X, row))
    except (np.linalg.LinAlgError, OverflowError):
        return None
    if not math.isfinite(cost):
        return None
    M, scale = M * (1 << 64), scale << 64  # so that rounding to whole numbers costs nothing
    cost *= 2.0**64
    corner = int(M[0, 0])
    for more in (1e-9, 1e-6):
        # the corner less s is a little more than the cost, all as whole numbers
        M[0, 0] = math.ceil(Fraction(cost) * (1 + Fraction(more))) + 1
        if _dominant(M):
            return Fraction(corner - int(M[0, 0]), scale)
    return None


def _inverse_above(P: Dyadic) -> Dyadic | None:
    """A matrix :math:`Y \\succeq P^{-1}` close to it, proven by :math:`P Y P - P \\succeq 0`
    [elementary: multiply by :math:`P^{-1}` from both sides], or None."""
    X = P.floats()
    try:
        if not np.linalg.eigvalsh(X)[0] > 0:
            return None
        Y = np.linalg.inv(X)
    except np.linalg.LinAlgError:
        return None
    Y = 0.5 * (Y + Y.T)
    if not np.all(np.isfinite(Y)) or not _dominant(P.ints):
        return None
    for more in (1e-13, 1e-11, 1e-9):
        Z = Dyadic.of(Y * (1 + more))
        if _dominant((P @ Z @ P - P).ints):
            return Z
    return None


def quadratic_forms(P: Dyadic, R: Dyadic) -> list:
    """Per row ``r`` of ``R`` the number :math:`r P^+ r^\\top` (a fraction), None where ``r`` is not
    in the range of ``P``, that is where :math:`r z` has no bound on
    :math:`\\{z : z^\\top P z \\le 1\\}`. Raises ``ValueError`` when ``P`` has a negative
    eigenvalue. Above 12 coordinates the numbers are upper bounds, too large by a relative error of
    about 1e-13, where that can be proven (:func:`_inverse_above`)."""
    Y = _inverse_above(P) if P.shape[0] > 12 else None
    if Y is not None:
        half = R @ Y
        return [
            Fraction(int(sum(a * b for a, b in zip(x, y))), 1 << (half.e + R.e))
            for x, y in zip(half.ints, R.ints)
        ]
    out = _eliminate(P.ints, R.ints)
    if out is None:
        raise ValueError("the matrix has a negative eigenvalue")
    unit = Fraction(1 << P.e, 1 << (2 * R.e))
    return [None if q is None else q * unit for q in out]


def sqrt_up(q: Fraction) -> Fraction:
    """A fraction at least :math:`\\sqrt q`, equal to it when it is a fraction, else larger by a
    relative error below :math:`2^{-60}`."""
    if q < 0:
        raise ValueError("no root of a negative number")
    a, b = q.numerator, q.denominator
    root = math.isqrt(a * b)
    if root * root == a * b:
        return Fraction(root, b)
    more = max(0, 64 - (a * b).bit_length() // 2)
    return Fraction(math.isqrt((a * b) << (2 * more)) + 1, b << more)
