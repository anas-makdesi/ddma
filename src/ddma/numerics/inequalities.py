"""Proofs that functions written in NumPy are not positive on a box, by cutting it into pieces.

:func:`prove_nonpositive` shows :math:`g_i(z) \\le 0` for every :math:`z` of a box, or for those
with :math:`h(z) \\le 0` only. :math:`g` and :math:`h` are ordinary NumPy functions on rows, for
example a neural network after one step of a system. On each piece they are enclosed by first-order
Taylor models (:mod:`ddma.numerics.taylor`): an affine function plus an interval,

.. math:: g(c + \\delta \\odot t) \\le a_0 + a \\cdot t, \\qquad
          h(c + \\delta \\odot t) \\ge b_0 + b \\cdot t, \\qquad t \\in [-1, 1]^n .

For every :math:`\\lambda \\ge 0` a point with :math:`h \\le 0` has
:math:`g \\le g - \\lambda h`, so

.. math:: g \\le \\min_{\\lambda \\ge 0} \\; a_0 - \\lambda b_0 + \\sum_i |a_i - \\lambda b_i| .

The right side is convex and piecewise linear in :math:`\\lambda`, so one of the corners
:math:`\\lambda = 0` or :math:`a_i / b_i` is best [elementary: weak duality of a linear program with
one constraint]. A piece is done when this number is negative; otherwise it is cut in two. This is
the branch-and-bound scheme of dReal and of the verifiers of neural networks, written for few
dimensions.

*Example.* :math:`g(z) = z - 0.6` and :math:`h(z) = 2 z - 1` on :math:`[0, 1]`: alone
:math:`g \\le 0.4`; with :math:`\\lambda = 0.5`, :math:`g - \\lambda h = -0.1` everywhere.

Rounding: ordinary floating point, not outward rounded. A piece counts as proven only if it holds
with room of :data:`ROOM` times the size of the numbers in the final affine bounds. Larger numbers
that cancel on the way there are not counted: :math:`(10^8 + x)^2 - 10^{16}` loses all digits. An
equality is not proven.

The functions must be defined on the whole box. Each piece is tried at its centre, the box also at
its corners. A value that is not a number counts as a failure, whatever :math:`h` is; an undefined
place between these points is not noticed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .taylor import EnclosureError, TaylorModel, taylor_variables

__all__ = ["ROOM", "Proof", "largest_value", "prove_nonpositive"]

#: room left for rounding, relative to the size of the numbers in the affine bounds
ROOM = 1e-12
#: pieces looked at in one go, to need little memory
_AT_ONCE = 4096


class Proof(NamedTuple):
    """What :func:`prove_nonpositive` found.

    ``proven``: all inequalities hold. ``slacks``: per function a proven lower bound of
    :math:`-g_i` (``inf``: no point satisfies the side condition; ``-inf``: no bound).
    ``pieces``: how many boxes were looked at. ``point``: a point where an inequality fails, None
    when none was found, and ``failed``: the index of this inequality. Without a point nothing is
    refuted."""

    proven: bool
    slacks: np.ndarray
    pieces: int
    point: np.ndarray | None = None
    failed: int | None = None


def _models(f, z) -> TaylorModel | np.ndarray:
    y = f(z)
    if isinstance(y, TaylorModel):
        return y.reshape(len(y), 1) if y.ndim == 1 else y
    y = np.asarray(y, float)  # a function that does not depend on z
    return z._const(y.reshape(len(y), -1))


def _upper(g: TaylorModel, h: TaylorModel | None) -> tuple:
    """Per piece and function an upper bound of ``g`` where ``h <= 0`` (``-inf``: no such point)
    and the size of the numbers in it."""
    a0, a = g.value + g.r_hi, g.linear
    size = np.abs(g.value) + np.abs(g.r_hi) + np.abs(a).sum(-1)
    best = a0 + np.abs(a).sum(-1)
    if h is not None:
        b0, b = h.value + h.r_lo, h.linear  # (k, 1), (k, 1, n)
        size_h = np.abs(h.value) + np.abs(h.r_lo) + np.abs(b).sum(-1)
        with np.errstate(all="ignore"):
            lam = np.where(b != 0, a / b, 0.0)
            lam = np.where(np.isfinite(lam) & (lam > 0), lam, 0.0)  # (k, m, n)
            dual = (
                a0[..., None]
                - lam * b0[..., None]
                + np.abs(a[..., None, :] - lam[..., None] * b[..., None, :]).sum(-1)
                + ROOM * lam * size_h[..., None]
            )
            best = np.minimum(best, np.where(np.isnan(dual), np.inf, dual).min(-1))
            none = b0 - np.abs(b).sum(-1) > ROOM * size_h
        best = np.where(none, -np.inf, best)
    return np.where(np.isnan(best), np.inf, best), np.where(np.isfinite(size), size, 0.0)


def _never(when, lo, hi) -> bool:
    """Whether the side condition holds nowhere on this one box."""
    try:
        with np.errstate(all="ignore"):
            h = _models(when, taylor_variables(lo, hi))
            return bool(_upper(h, h)[0][0, 0] == -np.inf)
    except EnclosureError:
        return False


def _bound(goals, when, lo, hi, m) -> np.ndarray:
    """Per piece and function a proven slack; ``-inf`` where a function could not be enclosed."""
    try:
        with np.errstate(all="ignore"):
            z = taylor_variables(lo, hi)
            g = _models(goals, z)
            up, size = _upper(g, None if when is None else _models(when, z))
        return np.where(up == -np.inf, np.inf, -up - ROOM * size)
    except EnclosureError:
        if len(lo) == 1:
            none = when is not None and _never(when, lo, hi)
            return np.full((1, m), np.inf if none else -np.inf)
        k = len(lo) // 2
        return np.vstack([_bound(goals, when, lo[s], hi[s], m) for s in (slice(k), slice(k, None))])


def _violation(goals, when, Z):
    """The point of ``Z`` that breaks an inequality most, beyond rounding, with its index; a value
    that is not a number breaks it, also where ``when`` does not ask for it."""
    with np.errstate(all="ignore"):
        g = np.asarray(goals(Z), float).reshape(len(Z), -1)
        undefined = np.isnan(g)
        ok = np.ones(len(Z), bool)
        if when is not None:
            h = np.asarray(when(Z), float).reshape(len(Z))
            ok = ~(h > 0)
            undefined |= np.isnan(h)[:, None]
    bad = np.where(ok[:, None] & (g > 1e-9), g, -np.inf)
    bad = np.where(undefined, np.inf, bad)
    i, j = np.unravel_index(int(np.argmax(bad)), bad.shape)
    return None if bad[i, j] == -np.inf else (Z[i].copy(), int(j))


def prove_nonpositive(
    goals: Callable,
    lo,
    hi,
    *,
    when: Callable | None = None,
    max_pieces: int = 200_000,
    stop_at_point: bool = True,
) -> Proof:
    """Prove :math:`g(z) \\le 0` in every coordinate for all :math:`z \\in` ``[lo, hi]`` with
    :math:`h(z) \\le 0`.

    ``goals``: :math:`g`, from rows ``(k, n)`` to rows ``(k, m)``, written with the NumPy operations
    that :mod:`ddma.numerics.taylor` knows. ``when``: :math:`h`, to ``(k,)`` or ``(k, 1)``; None: no
    side condition. ``max_pieces``: after so many boxes the rest counts as it stands. The centres
    of the pieces and the corners of the box are also tried as points; with ``stop_at_point`` the
    search ends at the first one that fails."""
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.shape != hi.shape or not np.all(lo <= hi) or not np.all(np.isfinite(np.r_[lo, hi])):
        raise ValueError("the box must be finite with lo <= hi")
    n = lo.size
    first = 0.5 * (lo + hi)[None]
    if n <= 12:
        ends = np.array(np.meshgrid(*[(0.0, 1.0)] * n, indexing="ij")).reshape(n, -1).T
        first = np.vstack([first, lo + ends * (hi - lo)])
    m = np.asarray(goals(first), float).reshape(len(first), -1).shape[1]
    found = _violation(goals, when, first)
    slacks, seen = np.full(m, np.inf), 0
    if found and stop_at_point:
        return Proof(False, np.full(m, -np.inf), 0, *found)
    width = np.where(hi > lo, hi - lo, 1.0)
    todo = [(lo[None], hi[None])]
    while todo:
        a, b = todo.pop()
        if len(a) > _AT_ONCE:
            todo.append((a[_AT_ONCE:], b[_AT_ONCE:]))
            a, b = a[:_AT_ONCE], b[:_AT_ONCE]
        seen += len(a)
        slack = _bound(goals, when, a, b, m)
        done = np.all(slack > 0, axis=1)
        if found is None:
            found = _violation(goals, when, 0.5 * (a + b))
            if found and stop_at_point:
                return Proof(False, np.full(m, -np.inf), seen, *found)
        if seen >= max_pieces:
            left = [slack, *(np.full((1, m), -np.inf) for _ in todo)]
            slacks = np.minimum(slacks, np.vstack(left).min(axis=0))
            break
        tiny = np.all(b - a <= 1e-9 * width, axis=1)
        done |= tiny
        if done.any():
            slacks = np.minimum(slacks, slack[done].min(axis=0))
        a, b = a[~done], b[~done]
        if len(a):
            j = np.argmax((b - a) / width, axis=1)
            r = np.arange(len(a))
            mid = 0.5 * (a[r, j] + b[r, j])
            b1, a2 = b.copy(), a.copy()
            b1[r, j] = a2[r, j] = mid
            todo.append((np.vstack([a, a2]), np.vstack([b1, b])))
    if found:
        return Proof(False, slacks, seen, *found)
    return Proof(bool(np.all(slacks > 0)), slacks, seen)


def largest_value(f: Callable, lo, hi, *, tol: float = 1e-3, max_pieces: int = 50_000) -> float:
    """A proven number that :math:`f` is nowhere above on the box, for a function to one number;
    within ``tol`` times its range over the box of the largest value, if the budget suffices."""
    lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (lo, hi))
    width = np.where(hi > lo, hi - lo, 1.0)[0]
    best, top, seen, scale = -math.inf, -math.inf, 0, None
    while len(lo):
        seen += len(lo)
        up = -_bound(f, None, lo, hi, 1)[:, 0]
        v = np.asarray(f(0.5 * (lo + hi)), float).reshape(-1)
        best = max(best, float(np.max(v)))
        if scale is None and np.all(np.isfinite(up)):
            down = -_bound(lambda z: -f(z), None, lo, hi, 1)[:, 0]
            if np.all(np.isfinite(down)):
                scale = float(np.max(up) + np.max(down))
        close = up <= best + tol * (scale or 0.0)
        if seen >= max_pieces:
            close[:] = True
        top = max(top, float(np.max(up[close], initial=-math.inf)))
        lo, hi = lo[~close], hi[~close]
        if len(lo):
            j = np.argmax((hi - lo) / width, axis=1)
            r = np.arange(len(lo))
            mid = 0.5 * (lo[r, j] + hi[r, j])
            h1, l2 = hi.copy(), lo.copy()
            h1[r, j] = l2[r, j] = mid
            lo, hi = np.vstack([lo, l2]), np.vstack([h1, hi])
    return top
