"""Polynomial systems, functions and controllers with exact coefficients (R-0314).

:class:`PolynomialSystem` is :math:`x^+ = f(x, u, w)` with polynomials :math:`f_i`. What is not
known exactly is a disturbance :math:`w`, which may have a bound that depends on the state and the
input: ``limits`` are polynomials :math:`g(x, u, w) \\ge 0`. So a model learned from noisy data,
which is good where there were data and worse elsewhere, is a system of this kind too
(:mod:`ddma.methods.polynomial_certificates`).

:class:`PolynomialFunction` is a :math:`V`, :class:`PolynomialFeedback` a controller
:math:`u = k(x)`. Coefficients are kept as fractions
(:class:`ddma.numerics.polynomials.Polynomial`), so :math:`V(f(x, k(x), w))` is computed
without rounding."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np

from ...numerics.polynomials import Polynomial, as_polynomial, polynomial_variables
from ..bound.dynamics import BoxDynamics, PointDynamics, SetDynamics
from ..geometry._outward import outward
from ..geometry.sets import Box
from .statespace import DiscreteTimeSystem, LinearSystem, _as_uncertainty

__all__ = ["PolynomialFeedback", "PolynomialFunction", "PolynomialSystem"]


def _plain(p: Polynomial) -> dict:
    return {"n": p.n, "exponents": [list(e) for e in p.terms],
            "coefficients": [float(c) for c in p.terms.values()]}  # fmt: skip


def _lost(p: Polynomial, reach) -> np.ndarray:
    """Per row more than the products that are too small for a float can change the value, for
    coordinates up to ``reach``: each loses at most :math:`2^{-1074}`, and what is lost is then
    multiplied by the coefficient and by powers of the coordinates."""
    most = max((abs(float(c)) for c in p.terms.values()), default=0.0) + 1
    with np.errstate(over="ignore"):
        grown = np.max(reach, axis=1, initial=1.0) ** p.degree * most * (len(p.terms) + 4)
        return 1e-318 * 4.0 ** (p.degree + 4) * grown


def _interval(p: Polynomial, lo, hi) -> tuple:
    """Interval arithmetic term by term on rows of boxes, rounded outwards."""
    low, high = np.zeros(len(lo)), np.zeros(len(lo))
    size = np.zeros(len(lo))
    reach = np.maximum(np.abs(lo), np.abs(hi))
    ops = len(p.terms) + 4
    for e, c in p.terms.items():
        a, b = np.ones(len(lo)), np.ones(len(lo))
        r = np.ones(len(lo))
        for i, k in enumerate(e):
            if not k:
                continue
            s, t = lo[:, i] ** k, hi[:, i] ** k
            if k % 2 == 0:
                cross = (lo[:, i] <= 0) & (hi[:, i] >= 0)
                s, t = np.where(cross, 0.0, np.minimum(s, t)), np.maximum(s, t)
            with np.errstate(invalid="ignore"):
                ends = np.stack([a * s, a * t, b * s, b * t])
            ends = np.where(np.isnan(ends), 0.0, ends)  # 0 times an unbounded side
            a, b = ends.min(axis=0), ends.max(axis=0)
            r = r * reach[:, i] ** k
        c = float(c)
        low, high = (
            low + min(c, 0.0) * b + max(c, 0.0) * a,
            high + max(c, 0.0) * b + min(c, 0.0) * a,
        )
        size += abs(c) * r
    room = 2.3e-16 * (ops + 4 * p.degree) * size + _lost(p, reach)
    return low - room, high + room


@dataclass(frozen=True, eq=False)
class PolynomialFunction:
    """A polynomial :math:`V` as a certificate function, from a
    :class:`~ddma.numerics.polynomials.Polynomial`."""

    polynomial: Polynomial

    def __post_init__(self):
        if not isinstance(self.polynomial, Polynomial):
            raise TypeError("give a Polynomial (ddma.numerics.polynomials)")

    @classmethod
    def of(cls, f: Callable, n: int) -> PolynomialFunction:
        """From a Python function of ``n`` numbers with ``+ - *`` and whole powers, for example
        ``PolynomialFunction.of(lambda x, y: x**4 + y**2, 2)``."""
        return cls(as_polynomial(f(*polynomial_variables(n)), n))

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self.polynomial.n

    def at_most(self, z, level: float) -> np.ndarray:
        """Per row whether the exact value is at most ``level``."""
        z, level = np.atleast_2d(np.asarray(z, float)), float(level)
        p = self.polynomial
        with np.errstate(over="ignore", invalid="ignore"):
            value, size = np.asarray(self(z)).reshape(-1), np.zeros(len(z))
            for e, c in p.terms.items():
                size += np.abs(float(c)) * np.prod(np.abs(z) ** np.array(e, int), axis=1)
            room = 1e-15 * (len(p.terms) + p.degree + 4) * size + _lost(p, np.abs(z))
            out = value <= level
            near = ~(np.abs(value - level) > room)  # also when it is no number
        for i in np.flatnonzero(near):
            if not np.all(np.isfinite(z[i])) or not math.isfinite(level):
                out[i] = level == math.inf and bool(np.all(np.isfinite(z[i])))
                continue
            x = [Fraction(float(v)) for v in z[i]]
            out[i] = p.exact(x) <= Fraction(level)
        return out

    def __call__(self, z):
        """Values on rows (a number for one point), in floating point."""
        z = np.asarray(z, float)
        out = self.polynomial(np.atleast_2d(z))
        return out if z.ndim > 1 else float(out[0])

    def bounds(self, lo, hi) -> tuple:
        """Per row ``(low, high)`` with ``low`` :math:`\\le V \\le` ``high`` on the finite box
        :math:`[lo, hi]`: the better of interval arithmetic on :math:`V` and on its expansion
        around the centre of the box, rounded outwards [elementary]."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        low, high = _interval(self.polynomial, lo, hi)
        with np.errstate(invalid="ignore", over="ignore"):
            a, b = self._centred(lo, hi)
        return np.fmax(low, a), np.fmin(high, b)  # nan where a side has no end

    def _centred(self, lo, hi) -> tuple:
        n, mid = self.dim, 0.5 * (lo + hi)
        # a little wider, so that the true box is covered after rounding
        rad = 0.5 * (hi - lo) * (1 + 1e-15) + 2.3e-16 * (np.abs(lo) + np.abs(hi))
        parts: dict = {}  # exponents of the offset -> value of its coefficient at the centre
        size = np.zeros(len(lo))
        reach = np.abs(mid) + rad
        for e, c in self.polynomial.terms.items():
            size += abs(float(c)) * np.prod(reach ** np.array(e, float), axis=1)
            split = [((), Fraction(c))]
            for k in e:
                split = [(d + (j,), v * math.comb(k, j)) for d, v in split for j in range(k + 1)]
            for d, v in split:
                left = np.array([k - j for k, j in zip(e, d)], float)
                value = float(v) * np.prod(mid**left, axis=1)
                parts[d] = parts.get(d, 0.0) + value
        low, high = np.zeros(len(lo)), np.zeros(len(lo))
        for d, v in parts.items():
            r = np.prod(rad ** np.array(d, float), axis=1)
            even = all(j % 2 == 0 for j in d)
            if not any(d):
                low, high = low + v, high + v
            else:
                low = low + (np.minimum(v * r, 0.0) if even else -np.abs(v) * r)
                high = high + (np.maximum(v * r, 0.0) if even else np.abs(v) * r)
        ops = len(self.polynomial.terms) + len(parts) + 4 * (self.polynomial.degree + n)
        room = 2.3e-16 * ops * size + _lost(self.polynomial, reach)
        return low - room, high + room

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "polynomial_function", **_plain(self.polynomial)}


@dataclass(frozen=True, eq=False)
class PolynomialFeedback:
    """The answer :math:`u_i = k_i(z)`, one :class:`~ddma.numerics.polynomials.Polynomial` in the
    coordinates of the state (or pair) :math:`z` per input."""

    maps: tuple

    def __post_init__(self):
        maps = tuple(self.maps)
        if not maps or not all(isinstance(q, Polynomial) for q in maps):
            raise TypeError("give one Polynomial per input")
        if len({q.n for q in maps}) > 1:
            raise ValueError("all polynomials must have the same variables")
        object.__setattr__(self, "maps", maps)

    def answer(self, z, v=None) -> np.ndarray:
        """The input for rows (or one point) ``z``; ``v`` is not used."""
        z = np.asarray(z, float)
        out = np.stack([q(np.atleast_2d(z)) for q in self.maps], axis=1)
        return out if z.ndim > 1 else out[0]

    def bounds(self, z_lo, z_hi, v_lo=None, v_hi=None) -> tuple:
        """Per row a box around the answers on a finite box of states."""
        ends = [PolynomialFunction(q).bounds(z_lo, z_hi) for q in self.maps]
        return np.stack([a for a, _ in ends], axis=1), np.stack([b for _, b in ends], axis=1)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "polynomial_feedback", "maps": [_plain(q) for q in self.maps]}


def _range_of(p: Polynomial, lo, hi) -> tuple:
    """Bounds of a polynomial on rows of boxes; a constant that is a computer number is exact."""
    if any(any(e) for e in p.terms):
        return PolynomialFunction(p).bounds(lo, hi)
    exact = sum((Fraction(c) for c in p.terms.values()), Fraction(0))
    try:
        near = float(exact)
    except OverflowError:  # larger than every computer number
        near = math.inf if exact > 0 else -math.inf
        big = math.copysign(np.finfo(float).max, near)
        return np.full(len(lo), min(near, big)), np.full(len(lo), max(near, big))
    a = near if Fraction(near) <= exact else math.nextafter(near, -math.inf)
    b = near if Fraction(near) >= exact else math.nextafter(near, math.inf)
    return np.full(len(lo), a), np.full(len(lo), b)


@dataclass(frozen=True, eq=False)
class PolynomialSystem(DiscreteTimeSystem):
    """:math:`x^+ = f(x, u, w)` with polynomials.

    ``maps``: one :class:`~ddma.numerics.polynomials.Polynomial` per state, in the variables
    :math:`(x, u, w)` in this order (:meth:`of` builds them from a Python function).
    ``disturbance``: as in :class:`~ddma.core.DiscreteTimeSystem`; needed when there are
    disturbances. ``limits``: polynomials :math:`g(x, u, w)`; a disturbance is possible at
    :math:`(x, u)` only if all of them are :math:`\\ge 0`. ``guarantee``: for a model that was
    learned, what it says about the real system. The other fields are those of
    :class:`~ddma.core.DiscreteTimeSystem`."""

    maps: tuple = ()
    limits: tuple = ()
    guarantee: Any = None

    def capabilities(self) -> tuple:
        """Point dynamics and boxes of successors."""
        return (PointDynamics, BoxDynamics, SetDynamics)

    def __post_init__(self):
        maps, limits = tuple(self.maps), tuple(self.limits)
        if not maps or not all(isinstance(q, Polynomial) for q in (*maps, *limits)):
            raise TypeError("maps needs one Polynomial per state, limits Polynomials")
        object.__setattr__(self, "maps", maps)
        object.__setattr__(self, "limits", limits)
        object.__setattr__(self, "dynamics", self._values)  # always of these maps, also in a copy
        super().__post_init__()
        if len(maps) != self.n_x:
            raise ValueError(f"{len(maps)} polynomials for {self.n_x} states")
        n = self.n_x + self.n_u + self.n_w
        if any(q.n != n for q in (*maps, *limits)):
            raise ValueError(f"the polynomials need the {n} variables (x, u, w)")

    def _values(self, x, u, w) -> np.ndarray:
        z = np.hstack([x, u, w])
        return np.stack([q(z) for q in self.maps], axis=1)

    @classmethod
    def of(cls, f: Callable, state_space, input_space=None, disturbance=None, **fields):
        """From ``f(x, u, w)``, called once with lists of variables, that returns one expression
        per state in ``+ - *`` and whole powers. Without inputs leave ``input_space`` out. For a
        disturbance of which nothing is known give only ``n_w``, the number of its coordinates."""
        if input_space is None:
            input_space = Box(np.zeros(0), np.zeros(0))
        support = None if disturbance is None else _as_uncertainty(disturbance).support
        n, m = state_space.dim, input_space.dim
        k = int(fields.get("n_w") or 0) if support is None else support.dim
        z = polynomial_variables(n + m + k)
        out = f(z[:n], z[n : n + m], z[n + m :])
        maps = tuple(as_polynomial(q, n + m + k) for q in out)
        return cls(maps=maps, state_space=state_space, input_space=input_space,
                   disturbance=disturbance, **fields)  # fmt: skip

    @classmethod
    def from_linear(cls, s: LinearSystem) -> PolynomialSystem:
        """A discrete-time linear system as polynomials of degree 1, with the same numbers."""
        z = polynomial_variables(s.n_x + s.n_u + s.n_w)
        M = np.hstack([s.A, s.B, s.E])
        maps = [sum((v * a for v, a in zip(z, row) if a), as_polynomial(c, len(z)))
                for row, c in zip(M, s.c)]  # fmt: skip
        return cls(maps=tuple(maps), state_space=s.state_space, input_space=s.input_space,
                   disturbance=s.disturbance, n_w=s.n_w, time=s.time, name=s.name)  # fmt: skip

    def possible(self, x, u, w) -> np.ndarray:
        """Per row whether all ``limits`` allow this disturbance (its set is not checked)."""
        z = np.hstack([np.atleast_2d(np.asarray(a, float)) for a in (x, u, w)])
        ok = np.ones(len(z), bool)
        for g in self.limits:
            ok &= g(z) >= 0
        return ok

    def _disturbances(self, z_lo, z_hi) -> tuple:
        """Per row of boxes of (x, u) a box of the possible disturbances."""
        k = len(z_lo)
        if not self.n_w:
            return np.zeros((k, 0)), np.zeros((k, 0))
        support = None if self.disturbance is None else self.disturbance.support
        if support is None:
            raise TypeError("successor_box needs a disturbance support with a box hull")
        hull = outward(support).box_hull()
        lo, hi = np.tile(hull.lo, (k, 1)), np.tile(hull.hi, (k, 1))
        at = z_lo.shape[1]
        for g in self.limits:  # those of the form  size(x, u) - w_i^2
            outer = [e for e in g.terms if any(e[at:])]
            if len(outer) != 1 or sum(outer[0]) != 2 or max(outer[0]) != 2:
                continue
            i, c = outer[0].index(2) - at, g.terms[outer[0]]
            if i < 0 or c >= 0:
                continue
            size = Polynomial(at, {e[:at]: v / -c for e, v in g.terms.items() if e != outer[0]})
            most = np.maximum(PolynomialFunction(size).bounds(z_lo, z_hi)[1], 0.0)
            r = np.sqrt(most) * (1 + 1e-15)
            lo[:, i], hi[:, i] = np.maximum(lo[:, i], -r), np.minimum(hi[:, i], r)
        return lo, hi

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)``: a box around all successors of each box of states and inputs, by
        interval arithmetic with outward rounding (not the smallest box). Limits of the form
        :math:`\\rho(x, u) - w_i^2 \\ge 0` are used, other limits are left out."""
        x_lo, x_hi = (np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi))
        k = len(x_lo)
        u_lo, u_hi = (np.broadcast_to(np.asarray(a, float).reshape(-1, self.n_u) if self.n_u
                      else np.zeros((1, 0)), (k, self.n_u)) for a in (u_lo, u_hi))  # fmt: skip
        z_lo, z_hi = np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi])
        w_lo, w_hi = self._disturbances(z_lo, z_hi)
        z_lo, z_hi = np.hstack([z_lo, w_lo]), np.hstack([z_hi, w_hi])
        ends = [PolynomialFunction(q).bounds(z_lo, z_hi) for q in self.maps]
        return np.stack([a for a, _ in ends], axis=1), np.stack([b for _, b in ends], axis=1)

    def slope_box(self, lo, hi) -> tuple:
        """Limits of the partial derivatives on rows of boxes of :math:`(x, u)`, arrays of shape
        ``(rows, states, states + inputs)``, rounded outwards. For a system without a
        disturbance."""
        if self.n_w:
            raise ValueError("the slopes are for a system without a disturbance")
        n = self.n_x + self.n_u
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (lo, hi))
        ends = [[_range_of(d, lo, hi) for d in row] for row in self._derivatives]
        return tuple(
            np.stack([np.stack([row[j][e] for j in range(n)], axis=1) for row in ends], axis=1)
            for e in (0, 1)
        )

    @cached_property
    def _derivatives(self) -> list:
        return [[q.derivative(j) for j in range(self.n_x + self.n_u)] for q in self.maps]

    def rests_at_zero(self) -> bool:
        """Whether 0 with the input 0 is mapped to exactly 0."""
        zero = (0,) * (self.n_x + self.n_u + self.n_w)
        return all(zero not in q.terms for q in self.maps)

    def successors(self, x_set, u_set) -> Box:
        """A box around all successors of a set of states under a set of inputs."""
        from ..bound.dynamics import box_successors

        return box_successors(self, x_set, u_set)

    def sample_transitions(self, rng, n: int, *, states=None, inputs=None):
        """As in :class:`~ddma.core.DiscreteTimeSystem`; refused for a system with ``limits``,
        whose disturbance has no law."""
        if self.limits:
            raise ValueError("a disturbance with limits that depend on the state has no law")
        return super().sample_transitions(rng, n, states=states, inputs=inputs)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**super().to_dict(), "maps": [_plain(q) for q in self.maps],
                "limits": [_plain(q) for q in self.limits]}  # fmt: skip
