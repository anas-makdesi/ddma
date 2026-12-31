"""The matrix exponential and the integrals that go with it: the flow of a linear system, its
covariance and its drift. Every exponential in ddma is computed here (NumPy only).

Not ``scipy.linalg.expm``: SciPy 1.18.1 returns wrong entries (errors of up to 30 % were seen)
for triangular matrices with nearly, but not exactly, equal diagonal entries, for example
128.0 in place of :math:`8 e^3 = 160.68` for ``[[3, 8], [0, 3 + 4.4e-16]]``. Such matrices are
common: equal rates in a chain, and every augmented matrix ``[[A, b], [0, 0]]`` of a triangular
``A``.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["ExponentialOutOfRange", "linear_flow", "matrix_exponential", "rounding_margin"]

_TERMS = 24
_MAX_HALVINGS = 30
_TOO_LARGE = "the exponential of this matrix over this duration is too large for a number"


class ExponentialOutOfRange(OverflowError, ValueError):
    """A matrix exponential that floating-point numbers cannot hold, or that rounding would
    spoil: use a shorter time."""


def _halvings(F, t: float) -> int:
    """How often to halve ``t`` before the power series. The size of ``F`` is
    max(|F^4|^(1/4), |F^5|^(1/5)), which bounds |F^j|^(1/j) for all j >= 12 (Al-Mohy and Higham
    2009, proof of Thm. 4.2(a), `almohy2009new`) and, unlike |F|, is hardly blown up by a large
    entry off the diagonal blocks."""
    size = float(np.linalg.norm(F, 1)) if F.size else 0.0
    if size == 0 or t == 0:
        return 0
    N = F / size
    N4 = np.linalg.matrix_power(N, 4)
    root = float(max(np.linalg.norm(N4, 1) ** 0.25, np.linalg.norm(N4 @ N, 1) ** 0.2))
    if root < 1e-70 and np.linalg.matrix_power((F != 0).astype(float), 4).any():
        root = 1e-70  # the products underflow
    small = 4.0 * abs(t) * (root * size)
    if not math.isfinite(small):
        raise ExponentialOutOfRange(_TOO_LARGE)
    k = max(0, math.ceil(math.log2(small))) if small > 0 else 0
    if k > _MAX_HALVINGS:
        raise ExponentialOutOfRange(
            f"the exponential of this matrix over this duration needs {k} doublings, and the "
            "rounding of each is doubled by the next: the dynamics are too fast for the duration"
        )
    return k


def linear_flow(F, t: float, *, Q=None, c=None) -> tuple:
    """``(E, C, d)`` of :math:`\\dot x = F x + c` over the time ``t``: the flow
    :math:`E = e^{Ft}`, the covariance :math:`C = \\int_0^t e^{Fs} Q e^{F^\\top s} ds` of white
    noise of intensity ``Q`` (symmetric, n x n) and the drift
    :math:`d = \\int_0^t e^{Fs} c\\, ds`. ``c`` is a vector or a matrix with n rows (its columns
    are then integrated together; the identity gives :math:`\\int_0^t e^{Fs} ds`). ``C`` or ``d``
    is None when ``Q`` or ``c`` is not given.

    Power series over a short time ``s``, then doublings [elementary]:
    :math:`E(2s) = E(s)^2`, :math:`C(2s) = C(s) + E(s) C(s) E(s)^\\top`,
    :math:`d(2s) = d(s) + E(s) d(s)`. The same integrals as Van Loan 1978
    (`vanloan1978computing`), without his block matrix, which holds :math:`-F` and grows
    without bound for a fast stable system.

    Not outward rounded. The error is a few times (1 + t |F|) eps for slow modes among fast ones
    (:func:`rounding_margin`). It can be much larger, as with any method of this kind and with
    SciPy's, when large powers of ``F`` cancel: 4e-7 for [[7313, -6118], [8745, -7316]], and no
    digit is right for entries of about 7e6 of that kind. ``d``, and ``C`` for an indefinite
    ``Q``, can cancel to less than their errors. For small dense matrices: about 40 matrix
    products.

    Raises :class:`ExponentialOutOfRange` (an OverflowError and a ValueError) when an entry is
    too large for a floating-point number (an infinite or undefined entry could pass a later
    comparison unseen) and when t times the size of ``F`` is above about 2.7e8, where rounding
    could spoil more than the last digits."""
    F = np.asarray(F, dtype=float)
    t = float(t)
    if F.ndim != 2 or F.shape[0] != F.shape[1]:
        raise ValueError(f"F must be a square matrix, got shape {F.shape}")
    n = len(F)
    if not (np.all(np.isfinite(F)) and math.isfinite(t)):
        raise ValueError("F and t must be finite")
    if Q is not None:
        Q = np.asarray(Q, dtype=float)
        if Q.shape != (n, n):
            raise ValueError(f"Q must be {n} x {n}, got shape {Q.shape}")
    if c is not None:
        c = np.asarray(c, dtype=float)
        if c.ndim not in (1, 2) or c.shape[0] != n:
            raise ValueError(f"c must have {n} rows, got shape {c.shape}")
    with np.errstate(over="ignore", invalid="ignore"):  # checked in the end
        out = _series(F, t, Q, c)
    if not all(v is None or np.all(np.isfinite(v)) for v in out):
        raise ExponentialOutOfRange(_TOO_LARGE)
    return out


def rounding_margin(F, t: float) -> float:
    """A relative margin for the rounding of :func:`linear_flow` in bounds that must not be too
    small: 64 n eps (1 + t |F|). An estimate, not a proof: the largest error measured is about
    10 eps t |F| (up to 6 states, no cancellation of large powers of ``F``)."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    return float(64 * len(F) * np.finfo(float).eps * (1.0 + abs(t) * np.linalg.norm(F, 1)))


def _series(F, t, Q, c) -> tuple:
    n, k = len(F), _halvings(F, t)
    s = t / 2.0**k
    E, P = np.eye(n), np.eye(n)
    C = None if Q is None else np.zeros_like(Q)
    d = None if c is None else np.zeros_like(c)
    L = None if Q is None else s * Q
    v = None if c is None else s * c
    for j in range(1, _TERMS + 1):
        P = P @ F * (s / j)
        E = E + P
        if Q is not None:
            C = C + L
            L = (F @ L + L @ F.T) * (s / (j + 1))
        if c is not None:
            d = d + v
            v = F @ v * (s / (j + 1))
    for _ in range(k):
        if Q is not None:
            C = C + E @ C @ E.T
        if c is not None:
            d = d + E @ d
        E = E @ E
    return E, None if Q is None else 0.5 * (C + C.T), d


def matrix_exponential(M) -> np.ndarray:
    """:math:`e^M` of a square matrix (:func:`linear_flow` over the time 1). For
    :math:`\\int_0^t e^{As} ds\\, B` pass ``B`` as ``c`` of :func:`linear_flow` rather than an
    augmented matrix: it is as exact however large ``B`` is."""
    return linear_flow(M, 1.0)[0]
