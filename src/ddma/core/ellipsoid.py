"""Ellipsoids and Euclidean balls as sets: :math:`\\{x : (x - c)^\\top S (x - c) \\le 1\\}`.

A disturbance with a bounded Euclidean length, :math:`\\|w\\|_2 \\le r`, lies in a ball, and the
level sets of a quadratic function (:class:`~ddma.core.Quadratic`) are ellipsoids. Matrix
inequalities work with such sets directly; methods that need a polytope use the box around them."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ._exact_matrices import Dyadic, is_definite, quadratic_forms, sqrt_up
from ._lp_bounds import _up
from .sets import Box

__all__ = ["Ellipsoid"]


class Ellipsoid:
    """The ellipsoid :math:`\\{x : (x - c)^\\top S (x - c) \\le 1\\}` with ``shape`` :math:`S`
    symmetric and positive definite (checked in exact arithmetic) and ``center`` :math:`c` (default
    0). Capabilities: contains, box hull, support function, uniform samples."""

    def __init__(self, shape, center=None):
        S = np.atleast_2d(np.asarray(shape, float))
        if S.ndim != 2 or S.shape[0] != S.shape[1] or not np.all(np.isfinite(S)):
            raise ValueError("shape must be a finite square matrix")
        S = 0.5 * (S + S.T)
        c = np.zeros(len(S)) if center is None else np.array(center, float).reshape(-1)
        if c.shape != (len(S),) or not np.all(np.isfinite(c)):
            raise ValueError("center needs one finite number per coordinate")
        if not is_definite(Dyadic.of(S).ints):
            raise ValueError("shape must be positive definite")
        S.setflags(write=False)
        c.setflags(write=False)
        self.shape, self.center = S, c

    @classmethod
    def ball(cls, center, radius: float = 1.0) -> Ellipsoid:
        """The ball :math:`\\|x - c\\|_2 \\le r`. The shape :math:`1 / r^2` is stored as a float;
        it is rounded down, so the stored ball is never smaller."""
        c = np.asarray(center, float).reshape(-1)
        if not (radius > 0 and math.isfinite(radius)):
            raise ValueError("radius must be positive")
        exact = 1 / Fraction(float(radius)) ** 2
        s = float(exact)
        if Fraction(s) > exact:
            s = math.nextafter(s, 0.0)
        return cls(s * np.eye(len(c)), c)

    @property
    def dim(self) -> int:
        """Dimension n."""
        return len(self.center)

    def contains(self, x):
        """Boolean per row of ``x`` (a single point gives a single boolean)."""
        a = np.asarray(x, float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        d = a - self.center
        out = np.sum((d @ self.shape) * d, axis=1) <= 1.0
        return bool(out[0]) if single else out

    def _support(self, D: Dyadic) -> list:
        """Per row of ``D`` a fraction at least the largest :math:`d^\\top x`, equal to it where the
        root is a fraction."""
        S, c = Dyadic.of(self.shape), [Fraction(float(v)) for v in self.center]
        return [
            sum((a * b for a, b in zip(D.row(i), c)), Fraction(0)) + sqrt_up(q)
            for i, q in enumerate(quadratic_forms(S, D))
        ]

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = d^\\top c + \\sqrt{d^\\top S^{-1} d}` for each
        row of ``D``, rounded upwards [elementary: Cauchy-Schwarz]."""
        D = np.atleast_2d(np.asarray(D, float))
        if D.shape[1] != self.dim:
            raise ValueError(f"directions must have {self.dim} coordinates")
        return np.array([_up(v) for v in self._support(Dyadic.of(D))])

    def box_hull(self) -> Box:
        """The smallest box around the set, rounded outwards."""
        n = self.dim
        ends = self.support(np.vstack([np.eye(n), -np.eye(n)]))
        return Box(-ends[n:], ends[:n])

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points drawn uniformly, shape (n, dim)."""
        g = rng.normal(size=(int(n), self.dim))
        g *= (rng.random(int(n)) ** (1 / self.dim) / np.linalg.norm(g, axis=1))[:, None]
        g *= 1 - 1e-12  # rounding does not put a point outside
        return self.center + np.linalg.solve(np.linalg.cholesky(self.shape).T, g.T).T

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Ellipsoid)
            and np.array_equal(self.shape, other.shape)
            and np.array_equal(self.center, other.center)
        )

    __hash__ = None

    def __reduce__(self):
        return (type(self), (np.array(self.shape), np.array(self.center)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "ellipsoid", "shape": self.shape.tolist(), "center": self.center.tolist()}

    def __repr__(self) -> str:
        return f"Ellipsoid(shape={self.shape.tolist()}, center={self.center.tolist()})"
