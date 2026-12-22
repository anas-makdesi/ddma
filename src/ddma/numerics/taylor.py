"""First-order Taylor models on boxes: a linear function plus a remainder interval.

A :class:`TaylorModel` stands, element by element, for the functions :math:`g` on a box
:math:`[c - \\delta, c + \\delta]` with

.. math:: g(c + \\delta \\odot t) \\in v + \\ell \\cdot t + [\\underline r, \\overline r],
          \\qquad t \\in [-1, 1]^n,

:math:`v` the value and :math:`\\ell` the gradient times :math:`\\delta` at the centre. It is
the certified first-order expansion of [mathiesen2025certified], Prop. 1, computed by the
chain rule of its App. D.1: arithmetic and NumPy functions act on models, so a function
written with NumPy operations, called with :func:`taylor_variables`, returns a model of its
values on every box (many boxes in one call, one per row).

Remainders. For an elementary function :math:`h` of a model with values in
:math:`[a, b]`, the source propagates the remainder through :math:`h'(v)` and adds the local
remainder of :math:`h` on :math:`[a, b]`, bounded by the Lagrange form or, for convex and
concave functions, by the end points. Here the local remainder is the exact range of
:math:`h(y) - h(v) - h'(v)(y - v)` on :math:`[a, b]`: its extrema are at :math:`a`,
:math:`b` or where :math:`h'(y) = h'(v)`, points known in closed form for every function
supported [elementary], so it is never wider than the source's. In a product, the quadratic
term :math:`(\\ell_1 \\cdot t)(\\ell_2 \\cdot t)` is bounded coefficient by coefficient with
:math:`t_i^2 \\in [0, 1]` [elementary], the other terms by interval products as in the
authors' code.

Where :math:`h` has no finite derivative at the centre (``sqrt``, ``cbrt`` at 0) the slope 0
is used, and the remainder is the range [elementary].

Rounding: ordinary floating point, not outward rounded (as :mod:`ddma.numerics.interval`).

Supported: ``+ - * /``, ``**`` with a constant exponent, ``@`` with a constant matrix,
indexing, ``.T``, iteration, ``np.sin, cos, exp, log, sqrt, cbrt, tanh, arctan, abs, square,
maximum, minimum``, ``np.stack, hstack, vstack, column_stack, concatenate, sum``. Anything
else raises ``TypeError``.
"""

from __future__ import annotations

import operator

import numpy as np

__all__ = ["EnclosureError", "TaylorModel", "taylor_variables"]


class EnclosureError(ValueError):
    """The enclosure of an argument leaves the domain of a function (a division, logarithm or
    root). A smaller box may work."""


def _iprod(alo, ahi, blo, bhi):
    p = np.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi])
    return p.min(axis=0), p.max(axis=0)


class TaylorModel:
    """An array of first-order models: ``value`` (shape S), ``linear`` (S + (n,), in the
    normalised variables :math:`t \\in [-1, 1]^n`), remainder ``r_lo <= r_hi`` (S)."""

    __array_priority__ = 1000

    def __init__(self, value, linear, r_lo, r_hi):
        self.value = np.asarray(value, float)
        self.linear = np.asarray(linear, float)
        self.r_lo = np.asarray(r_lo, float)
        self.r_hi = np.asarray(r_hi, float)

    # ---------------------------------------------------------------- array protocol
    @property
    def shape(self) -> tuple:
        """Shape of the array of models."""
        return self.value.shape

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.value.ndim

    @property
    def T(self) -> TaylorModel:
        """Transpose (of the array of models)."""
        ax = tuple(range(self.ndim))[::-1]
        return TaylorModel(
            self.value.T, self.linear.transpose((*ax, self.ndim)), self.r_lo.T, self.r_hi.T
        )

    def __len__(self) -> int:
        return len(self.value)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key) -> TaylorModel:
        k = key if isinstance(key, tuple) else (key,)
        if any(s is Ellipsis for s in k):
            i = next(j for j, s in enumerate(k) if s is Ellipsis)
            used = sum(s is not None and s is not Ellipsis for s in k)
            k = k[:i] + (slice(None),) * (self.ndim - used) + k[i + 1 :]
        return TaylorModel(self.value[k], self.linear[k], self.r_lo[k], self.r_hi[k])

    def reshape(self, *shape) -> TaylorModel:
        """Reshaped array of models."""
        v = self.value.reshape(*shape)
        return TaylorModel(
            v,
            self.linear.reshape(*v.shape, self.linear.shape[-1]),
            self.r_lo.reshape(v.shape),
            self.r_hi.reshape(v.shape),
        )

    def sum(self, axis=None) -> TaylorModel:
        """Sum of the elements."""
        # nonnegative axes, so that they never reach the last axis of ``linear``
        ax = range(self.ndim) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        ax = tuple(operator.index(a) for a in ax)
        if any(not -self.ndim <= a < self.ndim for a in ax):
            raise ValueError(f"axis {axis} is out of bounds for {self.ndim} axes")
        ax = tuple(a % self.ndim for a in ax)
        return TaylorModel(
            self.value.sum(ax), self.linear.sum(ax), self.r_lo.sum(ax), self.r_hi.sum(ax)
        )

    def range(self) -> tuple:
        """``(lo, hi)`` containing the values on the box."""
        rad = np.abs(self.linear).sum(axis=-1)
        return self.value - rad + self.r_lo, self.value + rad + self.r_hi

    def __repr__(self) -> str:
        return f"TaylorModel(shape={self.shape}, n={self.linear.shape[-1]})"

    # -------------------------------------------------------------------- arithmetic
    def _const(self, a) -> TaylorModel:
        a = np.asarray(a, float)
        z = np.zeros_like(a)
        return TaylorModel(a, np.zeros(a.shape + self.linear.shape[-1:]), z, z)

    def _pair(self, other):
        o = other if isinstance(other, TaylorModel) else self._const(other)
        if o.linear.shape[-1] != self.linear.shape[-1]:
            raise ValueError("Taylor models of different boxes cannot be combined")
        shape = np.broadcast_shapes(self.shape, o.shape)
        return self._broadcast(shape), o._broadcast(shape)

    def _broadcast(self, shape) -> TaylorModel:
        if self.shape == tuple(shape):
            return self
        lead = (1,) * (len(shape) - self.ndim)
        lin = self.linear.reshape(lead + self.linear.shape)
        return TaylorModel(
            np.broadcast_to(self.value, shape),
            np.broadcast_to(lin, tuple(shape) + self.linear.shape[-1:]),
            np.broadcast_to(self.r_lo, shape),
            np.broadcast_to(self.r_hi, shape),
        )

    def __neg__(self) -> TaylorModel:
        return TaylorModel(-self.value, -self.linear, -self.r_hi, -self.r_lo)

    def __pos__(self) -> TaylorModel:
        return self

    def __add__(self, other) -> TaylorModel:
        a, b = self._pair(other)
        return TaylorModel(a.value + b.value, a.linear + b.linear, a.r_lo + b.r_lo, a.r_hi + b.r_hi)

    __radd__ = __add__

    def __sub__(self, other) -> TaylorModel:
        return self + (-other)

    def __rsub__(self, other) -> TaylorModel:
        return (-self) + other

    def __mul__(self, other) -> TaylorModel:
        if not isinstance(other, TaylorModel):
            return self._scaled(np.asarray(other, float))
        a, b = self._pair(other)
        # (la.t)(lb.t): diagonal terms with t_i^2 in [0, 1], the others in [-1, 1]
        M = a.linear[..., :, None] * b.linear[..., None, :]
        d = np.einsum("...ii->...i", M)
        off = 0.5 * np.abs(M + np.swapaxes(M, -1, -2)).sum((-1, -2)) - np.abs(d).sum(-1)
        off = np.maximum(off, 0.0)
        lo = np.minimum(d, 0.0).sum(-1) - off
        hi = np.maximum(d, 0.0).sum(-1) + off
        ra, rb = np.abs(a.linear).sum(-1), np.abs(b.linear).sum(-1)
        for p in (
            _iprod(a.value - ra, a.value + ra, b.r_lo, b.r_hi),  # (v_a + l_a t) r_b
            _iprod(b.value - rb, b.value + rb, a.r_lo, a.r_hi),
            _iprod(a.r_lo, a.r_hi, b.r_lo, b.r_hi),
        ):
            lo, hi = lo + p[0], hi + p[1]
        lin = a.value[..., None] * b.linear + b.value[..., None] * a.linear
        return TaylorModel(a.value * b.value, lin, lo, hi)

    __rmul__ = __mul__

    def _scaled(self, k) -> TaylorModel:
        a = self._broadcast(np.broadcast_shapes(self.shape, k.shape))
        p, q = a.r_lo * k, a.r_hi * k
        return TaylorModel(a.value * k, a.linear * k[..., None], np.minimum(p, q), np.maximum(p, q))

    def __truediv__(self, other) -> TaylorModel:
        if isinstance(other, TaylorModel):
            return self * other**-1
        return self * (1.0 / np.asarray(other, float))

    def __rtruediv__(self, other) -> TaylorModel:
        return self**-1 * other

    def __pow__(self, p) -> TaylorModel:
        if isinstance(p, TaylorModel) or np.ndim(p) > 0:
            raise TypeError("only a constant scalar exponent is supported")
        return _power(self, float(p))

    def __matmul__(self, M) -> TaylorModel:
        if isinstance(M, TaylorModel):
            raise TypeError("a matrix product of two Taylor models is not supported")
        M = np.asarray(M, float)
        if M.ndim != 2:
            raise TypeError("@ needs a constant matrix (2-D)")
        P, Q = np.maximum(M, 0.0), np.minimum(M, 0.0)
        return TaylorModel(
            self.value @ M,
            np.einsum("...in,ij->...jn", self.linear, M),
            self.r_lo @ P + self.r_hi @ Q,
            self.r_hi @ P + self.r_lo @ Q,
        )

    def __rmatmul__(self, M) -> TaylorModel:
        if self.ndim > 2:
            raise TypeError("M @ model needs a 1-D or 2-D array of models")
        return (self.T @ np.asarray(M, float).T).T

    def _cmp(self, other):
        raise TypeError("comparisons of Taylor models are not defined (no single answer)")

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _cmp
    __hash__ = None

    def __bool__(self):
        raise TypeError("the truth value of a Taylor model is not defined")

    # ------------------------------------------------------------------ NumPy hooks
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        f = _UFUNCS.get(ufunc)
        if f is None:
            raise TypeError(f"no Taylor model for numpy.{ufunc.__name__}")
        return f(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        f = _FUNCTIONS.get(func)
        if f is None:
            raise TypeError(f"no Taylor model for numpy.{func.__name__}")
        return f(*args, **kwargs)


def taylor_variables(lo, hi) -> TaylorModel:
    """The identity function on the boxes ``[lo, hi]`` (rows, (k, n)): a (k, n) array of
    models to call a function with ([mathiesen2025certified], App. D.1). A function on rows
    ``f(z) -> (k, m)`` then returns the (k, m) models of its outputs on the k boxes."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or np.any(lo > hi):
        raise ValueError("boxes need lo <= hi of the same shape")
    rad = 0.5 * (hi - lo)
    z = np.zeros_like(lo)
    return TaylorModel(0.5 * (lo + hi), rad[..., None] * np.eye(lo.shape[1]), z, z)


# --------------------------------------------------------------------- elementary functions


def _compose(m, fn, slope, critical=()):
    """``fn`` of the models ``m``: ``slope`` its derivative at the centre values,
    ``critical`` points y (nan: none) where ``fn'(y)`` equals that slope; the local
    remainder is the exact range of fn(y) - fn(v) - slope (y - v) over the range of m."""
    a, b = m.range()
    v = m.value
    fv = fn(v)
    ok = np.isfinite(slope)
    s = np.where(ok, slope, 0.0)

    def rest(y):
        return fn(y) - fv - s * (y - v)

    ends = [rest(a), rest(b), np.zeros_like(v)]
    for y in critical:
        inside = ok & (y >= a) & (y <= b)
        ends.append(np.where(inside, rest(np.where(inside, y, v)), 0.0))
    ends = np.stack(ends)
    p, q = s * m.r_lo, s * m.r_hi
    return TaylorModel(
        fv,
        s[..., None] * m.linear,
        np.minimum(p, q) + ends.min(axis=0),
        np.maximum(p, q) + ends.max(axis=0),
    )


def _sin(m):
    v = m.value
    a, b = m.range()
    two_pi = 2.0 * np.pi
    crit = []
    # cos(y) = cos(v) at y = v + 2 k pi and y = (-v) + 2 k pi; the remainder is linear in k
    # along each family, so its extrema are at the smallest and largest k in range
    for base in (v, -v):
        crit += [
            base + two_pi * np.ceil((a - base) / two_pi),
            base + two_pi * np.floor((b - base) / two_pi),
        ]
    return _compose(m, np.sin, np.cos(v), crit)


def _need(m, positive, name):
    a, _ = m.range()
    if np.any(a <= 0) if positive else np.any(a < 0):
        raise EnclosureError(f"{name}: the enclosure of the argument leaves the domain")


def _root(m, fn, dfn, name):
    """An increasing concave function on y >= 0 with an infinite slope at 0. An enclosure
    that crosses 0 is cut at 0: the caller's function is defined on the box, so its
    argument is nonnegative there [elementary]."""
    a, b = m.range()
    if np.any(b < 0):
        raise EnclosureError(f"{name}: the argument is negative on a box")
    if np.any(m.value < 0):
        raise EnclosureError(f"{name}: the argument is negative at the centre of a box")
    with np.errstate(divide="ignore"):
        s = dfn(m.value)
    ok = np.isfinite(s)
    s = np.where(ok, s, 0.0)
    fv = fn(m.value)

    def rest(y):
        return fn(y) - fv - s * (y - m.value)

    ends = np.stack([rest(np.maximum(a, 0.0)), rest(b), np.zeros_like(b)])
    p, q = s * m.r_lo, s * m.r_hi
    return TaylorModel(
        fv,
        s[..., None] * m.linear,
        np.minimum(p, q) + ends.min(axis=0),
        np.maximum(p, q) + ends.max(axis=0),
    )


def _sqrt(m):
    return _root(m, np.sqrt, lambda y: 0.5 / np.sqrt(y), "sqrt")


def _log(m):
    _need(m, True, "log")
    return _compose(m, np.log, 1.0 / m.value)


def _cbrt(m):
    # the derivative is even in y and decreasing in |y|: equal slopes at +-v only
    with np.errstate(divide="ignore"):
        s = 1.0 / (3.0 * np.cbrt(m.value) ** 2)
    return _compose(m, np.cbrt, s, (-m.value,))


def _power(m, p):
    if p == int(p):
        k = int(p)
        if k == 0:
            return m._const(np.ones(m.shape))
        if k == 1:
            return m
        a, b = m.range()
        if k < 0 and np.any((a <= 0) & (b >= 0)):
            raise EnclosureError("division by an expression whose enclosure contains 0")
        # odd exponents: equal slopes at +-v; even ones: only at v (for k < 0 the range has
        # one sign, so -v is outside it)
        crit = (-m.value,) if k % 2 else ()
        return _compose(m, lambda y: y ** float(k), k * m.value ** float(k - 1), crit)
    if 0 < p < 1:
        return _root(m, lambda y: y**p, lambda y: p * y ** (p - 1.0), f"power {p:g}")
    _need(m, p < 0, f"power {p:g}")
    return _compose(m, lambda y: y**p, p * m.value ** (p - 1.0))


def _np_power(a, p):
    if not isinstance(a, TaylorModel):
        raise TypeError("only a constant scalar exponent is supported")
    return a**p


def _abs(m):
    return _compose(m, np.abs, np.where(m.value >= 0, 1.0, -1.0))


def _relu(m):
    return _compose(m, lambda y: np.maximum(y, 0.0), np.where(m.value >= 0, 1.0, 0.0))


def _as_model(a, b):
    return a if isinstance(a, TaylorModel) else b._const(a)


def _maximum(a, b):
    a = _as_model(a, b)
    return _relu(a - b) + b


def _minimum(a, b):
    return -_maximum(-a, -b)


def _join(parts, fn, axis):
    parts = list(parts)
    ref = next(p for p in parts if isinstance(p, TaylorModel))
    parts = [_as_model(p, ref) for p in parts]
    return TaylorModel(
        fn([p.value for p in parts], axis=axis),
        fn([p.linear for p in parts], axis=axis),
        fn([p.r_lo for p in parts], axis=axis),
        fn([p.r_hi for p in parts], axis=axis),
    )


def _stack(parts, axis=0):
    parts = list(parts)
    nd = next(p for p in parts if isinstance(p, TaylorModel)).ndim
    return _join(parts, np.stack, axis if axis >= 0 else axis + nd + 1)


def _concatenate(parts, axis=0):
    parts = list(parts)
    nd = next(p for p in parts if isinstance(p, TaylorModel)).ndim
    return _join(parts, np.concatenate, axis if axis >= 0 else axis + nd)


def _column_stack(parts):
    ref = next(p for p in parts if isinstance(p, TaylorModel))
    parts = [_as_model(p, ref) for p in parts]
    return _concatenate([p.reshape(-1, 1) if p.ndim == 1 else p for p in parts], 1)


def _vstack(parts):
    ref = next(p for p in parts if isinstance(p, TaylorModel))
    parts = [_as_model(p, ref) for p in parts]
    return _concatenate([p.reshape(1, -1) if p.ndim == 1 else p for p in parts], 0)


def _even_derivative(fn, dfn):
    """Functions whose derivative is even and strictly monotone in |y| (tanh, arctan)."""
    return lambda m: _compose(m, fn, dfn(m.value), (-m.value,))


_UFUNCS = {
    np.add: lambda a, b: b + a if isinstance(b, TaylorModel) else a + b,
    np.subtract: lambda a, b: a - b if isinstance(a, TaylorModel) else b.__rsub__(a),
    np.multiply: lambda a, b: b * a if isinstance(b, TaylorModel) else a * b,
    np.true_divide: lambda a, b: a / b if isinstance(a, TaylorModel) else b.__rtruediv__(a),
    np.matmul: lambda a, b: a @ b if isinstance(a, TaylorModel) else b.__rmatmul__(a),
    np.negative: lambda a: -a,
    np.positive: lambda a: a,
    np.power: _np_power,
    np.square: lambda a: a**2,
    np.sin: _sin,
    np.cos: lambda a: _sin(a + 0.5 * np.pi),
    np.exp: lambda a: _compose(a, np.exp, np.exp(a.value)),
    np.log: _log,
    np.sqrt: _sqrt,
    np.cbrt: _cbrt,
    np.tanh: _even_derivative(np.tanh, lambda y: 1.0 - np.tanh(y) ** 2),
    np.arctan: _even_derivative(np.arctan, lambda y: 1.0 / (1.0 + y * y)),
    np.absolute: _abs,
    np.maximum: _maximum,
    np.minimum: _minimum,
}

_FUNCTIONS = {
    np.stack: _stack,
    np.concatenate: _concatenate,
    np.column_stack: _column_stack,
    np.vstack: _vstack,
    np.hstack: lambda tup: _concatenate(
        tup, 0 if next(p for p in tup if isinstance(p, TaylorModel)).ndim == 1 else 1
    ),
    np.sum: lambda a, axis=None: a.sum(axis=axis),
    np.shape: lambda a: a.shape,
    np.ndim: lambda a: a.ndim,
}
