"""Sets that are stored without rows, as polytopes that contain them for certain.

A disturbance, a free input or a set of first states may be replaced by a larger set, never by a
smaller one. The corners :math:`c + G s` of a zonotope are rounded, so the rows made from them can
cut a little off, and so can the rows of a polytope made from its corners. :func:`outward` keeps the
directions of these rows and computes every right side from the stored numbers, rounded upwards."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ._lp_bounds import _up, largest_on_points, upper_bounds
from .constrained_zonotope import ConstrainedZonotope
from .ellipsoid import Ellipsoid
from .polytope import Polytope, as_polytope
from .products import ProductSet
from .sets import Box, FiniteSet, UnionSet
from .zonotope import Zonotope

__all__ = ["has_rows", "outward"]


def has_rows(S) -> bool:
    """Whether reading ``S`` as a polytope needs no rounding."""
    return not isinstance(S, (Zonotope, ConstrainedZonotope))


def outward(S):
    """A set that contains ``S``: ``S`` itself where its stored numbers say exactly what it is, a
    polytope for a (constrained) zonotope and for given corners, and for sets of other kinds a box a
    little larger than their box hull. Unions and products are treated part by part."""
    if isinstance(S, (Box, Ellipsoid, FiniteSet)):
        return S
    if isinstance(S, Polytope):
        return S if S._points is None else _with_corners(S)
    if isinstance(S, UnionSet):
        return UnionSet([outward(m) for m in S.members])
    if isinstance(S, ProductSet):
        return ProductSet([outward(f) for f in S.factors], S.names or None)
    if has_rows(S):
        if not hasattr(S, "box_hull"):
            return S
        hull = S.box_hull()
        ends = np.abs([hull.lo, hull.hi])
        more = 1e-14 * np.max(np.where(np.isfinite(ends), ends, 0.0), axis=0)  # infinite: stays
        return Box(hull.lo - more, hull.hi + more)
    one = np.eye(S.dim)
    H = np.vstack([one, -one])
    try:
        P = as_polytope(S)
        H = np.vstack([H, P.H, P.H_eq, -P.H_eq])
    except ValueError:
        pass  # too many generators: the box around the set
    if isinstance(S, Zonotope):
        return Polytope(H, _zonotope_tops(S, H))
    # the constraints hold up to the rounding with which the set was made
    p, A, b, e = S.n_generators, S.A, S.b, S._rounding
    zero = np.zeros((p, S.dim))
    rows = [np.hstack([zero, np.eye(p)]), np.hstack([zero, -np.eye(p)])]
    side = [np.ones(2 * p)]
    lift = np.hstack([np.zeros((len(A), S.dim)), A])
    for sign in (1.0, -1.0):
        rows.append(sign * lift)
        side.append([_up(Fraction(sign * float(v)) + Fraction(float(r))) for v, r in zip(b, e)])
    top = upper_bounds(
        np.hstack([H, np.zeros((len(H), p))]), np.vstack(rows), np.concatenate(side),
        np.hstack([one, -S.generators]), S.center,
    )  # fmt: skip
    return Polytope(H, top)


def _zonotope_tops(Z, H) -> np.ndarray:
    """:math:`h^\\top c + \\sum_i |h^\\top g_i|` per row, exact and then rounded upwards."""
    exact = lambda M: [[Fraction(float(v)) for v in r] for r in M]  # noqa: E731
    columns = exact(np.column_stack([Z.center, Z.generators]).T)
    out = []
    for h in exact(H):
        first, *rest = (sum((a * b for a, b in zip(h, g) if a), Fraction(0)) for g in columns)
        out.append(_up(first + sum(map(abs, rest), Fraction(0))))
    return np.array(out)


def _with_corners(P: Polytope) -> Polytope:
    """The polytope with its right sides moved out where a given corner lies outside, and without
    the corners: its box is then the box around the rows, which can reach further."""
    if not len(P._points):
        return Polytope(P.H, P.k, P.H_eq, P.k_eq)
    H = np.vstack([P.H, P.H_eq, -P.H_eq])
    k = np.concatenate([P.k, P.k_eq, -P.k_eq])
    top = largest_on_points(H, P._points) if len(H) else k
    if np.all(top <= k):
        return Polytope(P.H, P.k, P.H_eq, P.k_eq)
    return Polytope(H, np.maximum(top, k))
