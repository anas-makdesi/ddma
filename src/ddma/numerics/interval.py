"""Interval arithmetic on NumPy arrays: natural inclusion functions of NumPy code.

An :class:`Interval` holds two arrays of the same shape, ``lo <= hi``, and stands for the box
:math:`[lo, hi]`, element by element. Arithmetic, NumPy universal functions and a few array
functions act on it with their minimal inclusion functions (the tightest interval
containing the image of every argument interval, each argument taken independently), so a
function written with NumPy operations, called with intervals, returns an interval that
contains its values over the argument boxes. That is the *natural inclusion function* of
[harapanahalli2024immrax], Prop. 4 (composition of inclusion functions is one), there in
JAX, here in NumPy; it can be loose when a variable occurs more than once (the
"dependency" effect: ``x * x`` on :math:`[-1, 1]` gives :math:`[-1, 1]`, ``x ** 2`` gives
:math:`[0, 1]`).

Rounding. The bounds are computed in ordinary floating point, without outward rounding
(as in the source's toolbox). Each operation is usually off by at most a unit in the last
place, but errors accumulate, and cancellation can lose far more (``(x + 1e8) - 1e8``
loses about 1e-8 absolute). Code that turns these bounds into guarantees widens them by a
relative margin (:data:`ddma.methods.embedding.MARGIN`), a heuristic, not a proof; an
interval-verified (outward-rounded) evaluation is not available.

Supported: ``+ - * / **`` (integer and real exponents), unary minus, ``@`` (matrix
products of intervals and arrays), indexing and ``.T``, iteration over the first axis
(``x1, x2 = X.T``), ``np.sin``, ``cos``, ``tan``, ``arctan``, ``tanh``, ``exp``, ``log``,
``sqrt``, ``abs``, ``square``, ``minimum``, ``maximum``, and ``np.stack``, ``hstack``,
``vstack``, ``column_stack``, ``concatenate``, ``sum``, ``roll``, and ``np.array`` of
intervals. Anything else
raises ``TypeError``, so an unsupported operation never returns a wrong bound silently.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Interval", "as_interval", "natural_bounds"]

_PI = np.pi
_TWO_PI = 2.0 * np.pi


def _arr(a) -> np.ndarray:
    return np.asarray(a, dtype=float)


class Interval:
    """Element-wise closed intervals :math:`[lo, hi]` of NumPy arrays (``lo <= hi``).

    Build one with ``Interval(lo, hi)`` (``hi`` defaults to ``lo``: a degenerate interval).
    Mixed operations with plain arrays or numbers treat those as degenerate intervals.
    """

    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        lo = _arr(lo)
        hi = lo if hi is None else _arr(hi)
        lo, hi = np.broadcast_arrays(lo, hi)
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("interval bounds must not be NaN")
        if np.any(lo > hi):
            raise ValueError("an interval needs lo <= hi")
        self.lo = np.array(lo, dtype=float)
        self.hi = np.array(hi, dtype=float)

    # ------------------------------------------------------------------ array protocol
    @property
    def shape(self) -> tuple:
        """Shape of the bound arrays."""
        return self.lo.shape

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.lo.ndim

    @property
    def size(self) -> int:
        """Number of elements."""
        return self.lo.size

    @property
    def T(self) -> Interval:
        """Transpose."""
        return Interval(self.lo.T, self.hi.T)

    def reshape(self, *shape) -> Interval:
        """Reshaped interval."""
        return Interval(self.lo.reshape(*shape), self.hi.reshape(*shape))

    def ravel(self) -> Interval:
        """Flattened interval."""
        return Interval(self.lo.ravel(), self.hi.ravel())

    def __len__(self) -> int:
        return len(self.lo)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key) -> Interval:
        return Interval(self.lo[key], self.hi[key])

    def __setitem__(self, key, value):
        v = as_interval(value)
        self.lo[key] = v.lo
        self.hi[key] = v.hi

    def width(self) -> np.ndarray:
        """``hi - lo``."""
        return self.hi - self.lo

    def mid(self) -> np.ndarray:
        """Midpoint ``(lo + hi) / 2``."""
        return 0.5 * (self.lo + self.hi)

    def contains(self, x) -> np.ndarray:
        """Element-wise ``lo <= x <= hi``."""
        x = _arr(x)
        return (self.lo <= x) & (x <= self.hi)

    def sum(self, axis=None) -> Interval:
        """Sum of the elements (minimal: sums of the lower and of the upper bounds)."""
        return Interval(self.lo.sum(axis=axis), self.hi.sum(axis=axis))

    def __repr__(self) -> str:
        return f"Interval(lo={self.lo!r}, hi={self.hi!r})"

    # -------------------------------------------------------------------- arithmetic
    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __pos__(self) -> Interval:
        return self

    def __add__(self, other) -> Interval:
        o = as_interval(other)
        return Interval(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __sub__(self, other) -> Interval:
        o = as_interval(other)
        return Interval(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, other) -> Interval:
        return as_interval(other) - self

    def __mul__(self, other) -> Interval:
        return _mul(self, as_interval(other))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Interval:
        return _mul(self, _reciprocal(as_interval(other)))

    def __rtruediv__(self, other) -> Interval:
        return _mul(as_interval(other), _reciprocal(self))

    def __pow__(self, p) -> Interval:
        if isinstance(p, Interval):
            raise TypeError("interval exponents are not supported")
        return _power(self, p)

    def __matmul__(self, other) -> Interval:
        return _matmul(self, as_interval(other))

    def __rmatmul__(self, other) -> Interval:
        return _matmul(as_interval(other), self)

    # comparisons have no single interval answer: refuse rather than guess
    def _cmp(self, other):
        raise TypeError("comparisons of intervals are not defined (no single answer)")

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _cmp
    __hash__ = None

    def __bool__(self):
        raise TypeError("the truth value of an interval is not defined (no single answer)")

    # ------------------------------------------------------------------ NumPy hooks
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        f = _UFUNCS.get(ufunc)
        if f is None:
            raise TypeError(f"no inclusion function for numpy.{ufunc.__name__}")
        return f(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        f = _FUNCTIONS.get(func)
        if f is None:
            raise TypeError(f"no inclusion function for numpy.{func.__name__}")
        return f(*args, **kwargs)


def as_interval(a) -> Interval:
    """``a`` as an :class:`Interval` (a plain array or number becomes degenerate)."""
    if isinstance(a, Interval):
        return a
    if isinstance(a, (list, tuple)) and any(isinstance(v, Interval) for v in a):
        return _array(a)
    if isinstance(a, np.ndarray) and a.dtype == object:
        # np.array([...]) of intervals (np.array is not dispatched to intervals)
        return _array([as_interval(v) for v in a])
    return Interval(a)


def natural_bounds(f, *boxes):
    """``(lo, hi)`` of the natural inclusion function of ``f`` over the boxes.

    ``boxes`` are ``(lo, hi)`` pairs, one per argument of ``f``; ``f`` is called with
    :class:`Interval` arguments ([harapanahalli2024immrax], Prop. 4). The result may be an
    array (then ``f`` did not depend on its arguments) or an interval.
    """
    out = f(*[Interval(lo, hi) for lo, hi in boxes])
    out = as_interval(out)
    return out.lo, out.hi


# ----------------------------------------------------------------- minimal inclusions


def _mul(a: Interval, b: Interval) -> Interval:
    with np.errstate(invalid="ignore"):
        p = np.stack(np.broadcast_arrays(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi))
    # 0 * inf is nan: the product of a zero bound with an unbounded one contributes 0
    p = np.where(np.isnan(p), 0.0, p)
    return Interval(p.min(axis=0), p.max(axis=0))


def _reciprocal(b: Interval) -> Interval:
    lo, hi = b.lo, b.hi
    with np.errstate(divide="ignore"):
        rlo = np.where(hi == 0, -np.inf, 1.0 / np.where(hi == 0, 1.0, hi))
        rhi = np.where(lo == 0, np.inf, 1.0 / np.where(lo == 0, 1.0, lo))
    crosses = (lo < 0) & (hi > 0)
    zero = (lo == 0) & (hi == 0)
    rlo = np.where(crosses | zero, -np.inf, rlo)
    rhi = np.where(crosses | zero, np.inf, rhi)
    return Interval(rlo, rhi)


def _power(a: Interval, p) -> Interval:
    p = float(p)
    if p == int(p):
        k = int(p)
        if k == 0:
            return Interval(np.ones_like(a.lo))
        if k < 0:
            return _reciprocal(_power(a, -k))
        lo_k, hi_k = a.lo**k, a.hi**k
        if k % 2 == 1:
            return Interval(lo_k, hi_k)
        # even power: minimum 0 when the interval contains 0
        lo = np.where((a.lo <= 0) & (a.hi >= 0), 0.0, np.minimum(lo_k, hi_k))
        return Interval(lo, np.maximum(lo_k, hi_k))
    if np.any(a.lo < 0):
        raise ValueError("a real exponent needs a nonnegative base interval")
    with np.errstate(divide="ignore"):
        x, y = a.lo**p, a.hi**p
    return _sorted(x, y)  # increasing for p > 0, decreasing for p < 0


def _sorted(x: np.ndarray, y: np.ndarray) -> Interval:
    return Interval(np.minimum(x, y), np.maximum(x, y))


def _contains_point(lo, hi, phase, period):
    """Whether [lo, hi] contains a point phase + k * period (k integer)."""
    k = np.ceil((lo - phase) / period)
    return phase + k * period <= hi


def _cos(a) -> Interval:
    a = as_interval(a)
    lo, hi = a.lo, a.hi
    c_lo, c_hi = np.cos(lo), np.cos(hi)
    out_lo = np.minimum(c_lo, c_hi)
    out_hi = np.maximum(c_lo, c_hi)
    out_hi = np.where(_contains_point(lo, hi, 0.0, _TWO_PI), 1.0, out_hi)
    out_lo = np.where(_contains_point(lo, hi, _PI, _TWO_PI), -1.0, out_lo)
    wide = ~np.isfinite(lo) | ~np.isfinite(hi) | (hi - lo >= _TWO_PI)
    return Interval(np.where(wide, -1.0, out_lo), np.where(wide, 1.0, out_hi))


def _sin(a) -> Interval:
    a = as_interval(a)
    lo, hi = a.lo, a.hi
    s_lo, s_hi = np.sin(lo), np.sin(hi)
    out_lo = np.minimum(s_lo, s_hi)
    out_hi = np.maximum(s_lo, s_hi)
    out_hi = np.where(_contains_point(lo, hi, _PI / 2, _TWO_PI), 1.0, out_hi)
    out_lo = np.where(_contains_point(lo, hi, -_PI / 2, _TWO_PI), -1.0, out_lo)
    wide = ~np.isfinite(lo) | ~np.isfinite(hi) | (hi - lo >= _TWO_PI)
    return Interval(np.where(wide, -1.0, out_lo), np.where(wide, 1.0, out_hi))


def _tan(a) -> Interval:
    a = as_interval(a)
    # a pole (pi/2 + k pi) inside makes tan unbounded; between poles tan increases
    t_lo, t_hi = np.tan(a.lo), np.tan(a.hi)
    # tan(lo) > tan(hi) also reveals a pole that rounding of pi/2 + k pi hid
    pole = (
        _contains_point(a.lo, a.hi, _PI / 2, _PI)
        | ~np.isfinite(a.lo)
        | ~np.isfinite(a.hi)
        | (t_lo > t_hi)
        | (a.hi - a.lo >= _PI)
    )
    return Interval(np.where(pole, -np.inf, t_lo), np.where(pole, np.inf, t_hi))


def _increasing(fn):
    def f(a):
        a = as_interval(a)
        return Interval(fn(a.lo), fn(a.hi))

    return f


def _log(a) -> Interval:
    a = as_interval(a)
    if np.any(a.lo < 0):
        raise ValueError("log needs a nonnegative interval")
    with np.errstate(divide="ignore"):
        return Interval(np.log(a.lo), np.log(a.hi))


def _sqrt(a) -> Interval:
    a = as_interval(a)
    if np.any(a.lo < 0):
        raise ValueError("sqrt needs a nonnegative interval")
    return Interval(np.sqrt(a.lo), np.sqrt(a.hi))


def _abs(a) -> Interval:
    a = as_interval(a)
    lo = np.where((a.lo <= 0) & (a.hi >= 0), 0.0, np.minimum(np.abs(a.lo), np.abs(a.hi)))
    return Interval(lo, np.maximum(np.abs(a.lo), np.abs(a.hi)))


def _minimum(a, b) -> Interval:
    a, b = as_interval(a), as_interval(b)
    return Interval(np.minimum(a.lo, b.lo), np.minimum(a.hi, b.hi))


def _maximum(a, b) -> Interval:
    a, b = as_interval(a), as_interval(b)
    return Interval(np.maximum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _matmul(A: Interval, B: Interval) -> Interval:
    """Interval matrix product (sums of interval products, [harapanahalli2024immrax],
    notation item 3); works on stacks of matrices like ``np.matmul``."""
    a_lo, a_hi = A.lo, A.hi
    b_lo, b_hi = B.lo, B.hi
    vec_b = b_lo.ndim == 1
    vec_a = a_lo.ndim == 1
    if vec_b:
        b_lo, b_hi = b_lo[:, None], b_hi[:, None]
    if vec_a:
        a_lo, a_hi = a_lo[None, :], a_hi[None, :]
    # (..., i, k, 1) * (..., 1, k, j) -> sum over k
    P = _mul(Interval(a_lo[..., :, :, None], a_hi[..., :, :, None]),
             Interval(b_lo[..., None, :, :], b_hi[..., None, :, :]))  # fmt: skip
    out = P.sum(axis=-2)
    lo, hi = out.lo, out.hi
    if vec_b:
        lo, hi = lo[..., 0], hi[..., 0]
    if vec_a:  # the row axis of the lifted vector (the last axis once vec_b removed j)
        lo, hi = (lo[..., 0], hi[..., 0]) if vec_b else (lo[..., 0, :], hi[..., 0, :])
    return Interval(lo, hi)


def _join(parts, fn, **kw) -> Interval:
    parts = [as_interval(p) for p in parts]
    return Interval(fn([p.lo for p in parts], **kw), fn([p.hi for p in parts], **kw))


def _array(seq, dtype=None) -> Interval:
    if isinstance(seq, Interval):
        return seq
    parts = [_array(p) if isinstance(p, (list, tuple)) else as_interval(p) for p in seq]
    return _join(parts, np.stack)


_UFUNCS = {
    np.add: lambda a, b: as_interval(a) + b,
    np.subtract: lambda a, b: as_interval(a) - b,
    np.multiply: lambda a, b: as_interval(a) * b,
    np.true_divide: lambda a, b: as_interval(a) / b,
    np.negative: lambda a: -as_interval(a),
    np.positive: lambda a: as_interval(a),
    np.power: lambda a, p: as_interval(a) ** p,
    np.square: lambda a: as_interval(a) ** 2,
    np.matmul: lambda a, b: _matmul(as_interval(a), as_interval(b)),
    np.sin: _sin,
    np.cos: _cos,
    np.tan: _tan,
    np.arctan: _increasing(np.arctan),
    np.tanh: _increasing(np.tanh),
    np.exp: _increasing(np.exp),
    np.log: _log,
    np.sqrt: _sqrt,
    np.absolute: _abs,
    np.minimum: _minimum,
    np.maximum: _maximum,
}

_FUNCTIONS = {
    np.stack: lambda arrays, axis=0: _join(arrays, np.stack, axis=axis),
    np.hstack: lambda tup: _join(tup, np.hstack),
    np.vstack: lambda tup: _join(tup, np.vstack),
    np.column_stack: lambda tup: _join(tup, np.column_stack),
    np.concatenate: lambda arrays, axis=0: _join(arrays, np.concatenate, axis=axis),
    np.sum: lambda a, axis=None: as_interval(a).sum(axis=axis),
    np.roll: lambda a, shift, axis=None: Interval(
        np.roll(as_interval(a).lo, shift, axis), np.roll(as_interval(a).hi, shift, axis)
    ),
    np.shape: lambda a: as_interval(a).shape,
    np.ndim: lambda a: as_interval(a).ndim,
    np.atleast_2d: lambda a: (
        as_interval(a) if as_interval(a).ndim >= 2 else as_interval(a).reshape(1, -1)
    ),
}
