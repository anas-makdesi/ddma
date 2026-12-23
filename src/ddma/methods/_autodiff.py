"""A small reverse-mode differentiation for losses made of several networks (NumPy only).

A :class:`Var` holds an array and knows how to pass a gradient back to what it was computed from;
:func:`backward` walks the graph from a scalar. Only the operations that
:mod:`ddma.methods.latent_training` and :mod:`ddma.methods.latent_transport` need exist. Shapes
broadcast as in NumPy.
"""

from __future__ import annotations

import numpy as np


class Var:
    """An array in a computation; ``grad`` is filled by :func:`backward`."""

    __slots__ = ("constant", "grad", "parents", "value")
    __array_ufunc__ = None  # array * Var calls Var.__rmul__

    def __init__(self, value, parents=()):
        self.value = np.asarray(value)
        self.grad = None
        self.constant = False  # no gradient wanted
        self.parents = parents  # pairs (Var, function: gradient here -> gradient there)

    def __add__(self, other):
        o = _var(other, self.value.dtype)
        return Var(self.value + o.value, ((self, _keep), (o, _keep)))

    def __mul__(self, other):
        o = _var(other, self.value.dtype)
        a, b = self.value, o.value
        return Var(a * b, ((self, lambda g: g * b), (o, lambda g: g * a)))

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return Var(-self.value, ((self, np.negative),))

    def __sub__(self, other):
        return self + (-_var(other, self.value.dtype))

    def __rsub__(self, other):
        return _var(other, self.value.dtype) + (-self)

    def __getitem__(self, key):
        """Basic slices only (no repeated entries)."""

        def back(g):
            out = np.zeros_like(self.value)
            out[key] = g
            return out

        return Var(self.value[key], ((self, back),))

    def sum(self, axis=None):
        """Sum over ``axis`` (dropped)."""
        shape = self.value.shape

        def back(g):
            return np.broadcast_to(g if axis is None else np.expand_dims(g, axis), shape)

        return Var(self.value.sum(axis=axis), ((self, back),))

    def reshape(self, *shape):
        """The same entries in another shape."""
        old = self.value.shape
        return Var(self.value.reshape(*shape), ((self, lambda g: g.reshape(old)),))


def _keep(g):
    return g


def _var(x, dtype=None):
    """``x`` as a :class:`Var`; a constant takes the type of its partner, so that training in
    single precision stays there."""
    if isinstance(x, Var):
        return x
    x = Var(np.asarray(x, dtype))
    x.constant = True
    return x


def _fit(g, shape):
    """Sum a gradient over the axes along which the value was broadcast."""
    if g.shape == shape:
        return g
    g = g.sum(axis=tuple(range(g.ndim - len(shape))))
    return g.sum(axis=tuple(i for i, n in enumerate(shape) if n == 1 != g.shape[i]), keepdims=True)


def affine(x, W: Var, b: Var) -> Var:
    """``x W' + b`` for rows ``x`` (two axes)."""
    x = _var(x)
    X, M = x.value, W.value
    return Var(
        X @ M.T + b.value,
        ((x, lambda g: g @ M), (W, lambda g: g.T @ X), (b, lambda g: g.sum(axis=0))),
    )


def matmul(x: Var, W: Var) -> Var:
    """``x W`` for rows ``x``."""
    X, M = x.value, W.value
    return Var(X @ M, ((x, lambda g: g @ M.T), (W, lambda g: X.T @ g)))


def leaky_relu(x: Var, slope: float) -> Var:
    """``max(x, slope x)``."""
    d = np.where(x.value > 0, 1.0, slope).astype(x.value.dtype)
    return Var(x.value * d, ((x, lambda g: g * d),))


def tanh(x: Var) -> Var:
    """``tanh(x)``."""
    y = np.tanh(x.value)
    return Var(y, ((x, lambda g: g * (1 - y * y)),))


def norm(x: Var) -> Var:
    """Euclidean length of every row; its gradient at 0 is taken as 0."""
    v = x.value
    y = np.sqrt((v * v).sum(axis=1))
    unit = v / np.maximum(y, 1e-12)[:, None].astype(v.dtype)
    return Var(y, ((x, lambda g: g[:, None] * unit),))


def sigmoid(x: Var) -> Var:
    """``1 / (1 + exp(-x))``."""
    y = 0.5 + 0.5 * np.tanh(0.5 * x.value)
    return Var(y, ((x, lambda g: g * y * (1 - y)),))


def softplus(x: Var) -> Var:
    """``log(1 + exp(x))``."""
    x = _var(x)
    v = x.value
    y = np.maximum(v, 0) + np.log1p(np.exp(-np.abs(v)))
    return Var(y, ((x, lambda g: g * (0.5 + 0.5 * np.tanh(0.5 * v))),))


def exp(x: Var) -> Var:
    """``exp(x)``."""
    y = np.exp(x.value)
    return Var(y, ((x, lambda g: g * y),))


def logsumexp(x: Var, axis: int) -> Var:
    """``log sum exp(x)`` over ``axis`` (dropped)."""
    top = x.value.max(axis=axis, keepdims=True)
    e = np.exp(x.value - top)
    total = e.sum(axis=axis, keepdims=True)
    y = np.squeeze(top + np.log(total), axis=axis)
    return Var(y, ((x, lambda g: np.expand_dims(g, axis) * (e / total)),))


def concat(items, axis: int = -1) -> Var:
    """Join along ``axis``."""
    items = [_var(v) for v in items]
    ends = np.cumsum([0] + [v.value.shape[axis] for v in items])

    def part(i):
        return lambda g: np.take(g, range(ends[i], ends[i + 1]), axis=axis)

    return Var(
        np.concatenate([v.value for v in items], axis=axis),
        tuple((v, part(i)) for i, v in enumerate(items)),
    )


def backward(loss: Var) -> None:
    """Fill ``grad`` of every :class:`Var` that the scalar ``loss`` was computed from."""
    order, seen, stack = [], set(), [(loss, False)]
    while stack:
        v, ready = stack.pop()
        if ready:
            order.append(v)
        elif id(v) not in seen:
            seen.add(id(v))
            stack.append((v, True))
            stack.extend((p, False) for p, _ in v.parents if not p.constant)
    for v in order:
        v.grad = None
    loss.grad = np.ones_like(loss.value)
    for v in reversed(order):
        for p, back in v.parents:
            if p.constant:
                continue
            g = _fit(back(v.grad), p.value.shape)
            p.grad = g if p.grad is None else p.grad + g
