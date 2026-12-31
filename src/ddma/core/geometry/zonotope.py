"""Zonotopes, the second instance of the core set protocol (roadmap M3.1, first part).

A zonotope is :math:`Z = \\{c + G a : a \\in [-1, 1]^p\\}` with centre :math:`c \\in
\\mathbb{R}^n` and generator matrix :math:`G \\in \\mathbb{R}^{n \\times p}`
([althoff2021set], Def. 3). Reachability tools such as
CORA and JuliaReach return zonotopes; ddma keeps them instead of their box hull where a kernel
can use them, here to decide which grid cells a set meets (:class:`MeetsBoxes`).

The grid abstractions use the box hull, a test whether the zonotope meets closed boxes,
membership of points, sampling and the plain-data form. For set propagation (roadmap M3.3,
Alanwar et al. 2023) there are linear and affine maps, Minkowski sums and Cartesian products,
all exact on the generators ([alanwar2023datadriven], Sec. II-A, eqs. (2)-(3)), and
intersections, which give a :class:`~ddma.core.ConstrainedZonotope`, and order reduction
(:meth:`Zonotope.reduce`, methods in :mod:`ddma.core.geometry.zonotope_reduction`). CORA and
LazySets serve as references, not as dependencies.
"""

from __future__ import annotations

import itertools
from typing import Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability
from .sets import Box

__all__ = ["MeetsBoxes", "Zonotope", "separating_directions"]

#: most separating directions a zonotope keeps (beyond it, a seeded random subset of the
#: candidate normals plus the coordinate axes; the test stays sound, only less tight)
MAX_DIRECTIONS = 4096


@register_capability
@runtime_checkable
class MeetsBoxes(Protocol):
    """Capability: whether the set meets each of a batch of closed boxes.

    The answer may err only towards True: False promises that the set and the box are
    disjoint, True promises nothing. Grid abstractions use it to drop cells that the
    (over-approximating) successor set cannot reach.
    """

    def meets_boxes(self, lo, hi):
        """One boolean per row of ``lo``, ``hi`` (k, n): False only if the set misses the
        closed box ``[lo[i], hi[i]]``."""
        ...


def _normals(V: np.ndarray) -> np.ndarray:
    """Normals of the hyperplanes spanned by each (n-1)-subset of the columns of ``V``
    (n, q), one row per subset (the generalized cross product: component k is
    :math:`(-1)^k` times the minor without row k); rows of zero length are dropped."""
    n, q = V.shape
    if n == 1:
        return np.ones((1, 1))
    combos = np.array(list(itertools.combinations(range(q), n - 1)), dtype=np.intp)
    if combos.size == 0:
        return np.zeros((0, n))
    M = V[:, combos]  # (n, c, n-1)
    M = np.moveaxis(M, 1, 0)  # (c, n, n-1)
    D = np.empty((M.shape[0], n))
    for k in range(n):
        minor = np.delete(M, k, axis=1)  # (c, n-1, n-1)
        D[:, k] = (-1) ** k * np.linalg.det(minor)
    norm = np.linalg.norm(D, axis=1)
    keep = norm > 1e-12 * max(1.0, float(norm.max(initial=0.0)))
    return D[keep] / norm[keep, None]


def separating_directions(G, max_directions: int = MAX_DIRECTIONS, seed: int = 0) -> np.ndarray:
    """Unit directions (rows) in which :meth:`Zonotope.meets_boxes` looks for a separating
    hyperplane: the coordinate axes and the normals of the hyperplanes spanned by every
    n-1 vectors among the generators and the axes. When there are more than
    ``max_directions`` such normals, a random subset (``seed``) of them is kept, plus the
    axes.

    These are the candidate facet normals of the Minkowski sum of the zonotope and an
    axis-aligned box (both zonotopes); with all of them the test is expected to be exact
    (tested against linear programming in ddma's tests), but ddma relies only on its
    soundness, which holds for any set of directions [elementary]."""
    G = np.asarray(G, float)
    n = G.shape[0]
    axes = np.eye(n)
    V = np.hstack([G, axes])
    q = V.shape[1]
    count = _n_choose(q, n - 1) if n > 1 else 1
    if count <= max_directions:
        D = _normals(V)
    else:
        rng = np.random.default_rng(seed)
        picks = {tuple(sorted(rng.choice(q, n - 1, replace=False))) for _ in range(max_directions)}
        D = np.vstack([_normals(V[:, list(c)]) for c in sorted(picks)] or [np.zeros((0, n))])
    D = np.vstack([axes, D])
    # one direction per line (d and -d test the same hyperplanes)
    s = np.sign(D[np.arange(len(D)), np.argmax(np.abs(D) > 1e-12, axis=1)])
    D = D * s[:, None]
    _, idx = np.unique(np.round(D, 12), axis=0, return_index=True)
    return D[np.sort(idx)]


def _n_choose(q: int, k: int) -> int:
    from math import comb

    return comb(q, k)


class Zonotope:
    """The zonotope :math:`\\{c + G a : a \\in [-1, 1]^p\\}` ([althoff2021set],
    Def. 3).

    - ``center``: :math:`c` (n,);
    - ``generators``: :math:`G` (n, p); ``p = 0`` (an empty matrix) is the point ``c``.

    Capabilities: :class:`~ddma.core.Euclidean`, :class:`~ddma.core.BoxBounded`,
    :class:`~ddma.core.Sampleable`, :class:`MeetsBoxes`.
    """

    def __init__(self, center, generators=None):
        c = np.atleast_1d(np.asarray(center, float)).reshape(-1)
        n = c.size
        G = np.zeros((n, 0)) if generators is None else np.asarray(generators, float)
        if G.ndim == 1 and n == 1:
            G = G.reshape(1, -1)
        if G.ndim != 2 or G.shape[0] != n:
            raise ValueError(f"generators must be a matrix with {n} rows, got shape {G.shape}")
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(G))):
            raise ValueError("a zonotope needs a finite centre and finite generators")
        self.center = c.copy()
        self.generators = G.copy()
        self.center.setflags(write=False)
        self.generators.setflags(write=False)
        self._dirs = None

    @property
    def dim(self) -> int:
        """Dimension n."""
        return int(self.center.size)

    @property
    def n_generators(self) -> int:
        """Number p of generators."""
        return int(self.generators.shape[1])

    @property
    def order(self) -> float:
        """p / n, the order of the zonotope."""
        return self.n_generators / self.dim

    def radius(self) -> np.ndarray:
        """Half widths of the box hull: :math:`\\sum_i |g_i|` componentwise."""
        return np.abs(self.generators).sum(axis=1)

    def box_hull(self) -> Box:
        """The smallest box containing the zonotope, :math:`c \\pm \\sum_i |g_i|`
        from the definition ([althoff2021set], Def. 3) [elementary]."""
        r = self.radius()
        return Box(self.center - r, self.center + r)

    def support(self, D) -> np.ndarray:
        """Support function :math:`h_Z(d) = d^\\top c + \\sum_i |d^\\top g_i|` for each row
        of ``D`` [elementary]."""
        D = np.atleast_2d(np.asarray(D, float))
        return D @ self.center + np.abs(D @ self.generators).sum(axis=1)

    def directions(self) -> np.ndarray:
        """The separating directions of :meth:`meets_boxes` (cached;
        :func:`separating_directions`)."""
        if self._dirs is None:
            self._dirs = separating_directions(self.generators)
        return self._dirs

    def meets_boxes(self, lo, hi) -> np.ndarray:
        """One boolean per row of the closed boxes ``[lo, hi]`` (k, n): False when a
        direction :math:`d` of :meth:`directions` separates the zonotope and the box, i.e.
        :math:`|d^\\top (b - c)| > \\sum_i |d^\\top g_i| + \\sum_j |d_j| r_j` with
        :math:`b`, :math:`r` the box's centre and half widths (a relative 1e-9 slack
        covers rounding; it only ever keeps more boxes). Sound for any directions: a
        separating hyperplane proves the sets disjoint [elementary]. Boxes with an infinite
        bound answer True."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.dim:
            raise ValueError(f"boxes must be rows of {self.dim} bounds")
        finite = np.all(np.isfinite(lo) & np.isfinite(hi), axis=1)
        out = np.ones(lo.shape[0], bool)
        if not finite.any():
            return out
        lo_f, hi_f = lo[finite], hi[finite]
        b, r = 0.5 * (lo_f + hi_f), 0.5 * (hi_f - lo_f)
        D = self.directions()
        hz = np.abs(D @ self.generators).sum(axis=1)  # (d,)
        gap = np.abs((b - self.center) @ D.T)  # (k, d)
        hb = r @ np.abs(D).T  # (k, d)
        scale = np.abs(b @ D.T) + np.abs(D @ self.center) + hz + hb
        out[finite] = np.all(gap <= hz + hb + 1e-9 * scale + 1e-300, axis=1)
        return out

    def contains(self, x, exact: bool = False):
        """Membership of points (one boolean per row; a single point gives one boolean).

        By default :meth:`meets_boxes` with the point as a box, so it errs only towards True
        (by the rounding slack, and when a facet normal is missing from :meth:`directions`).
        ddma has no source for exactness with all candidate normals; its tests find it exact
        against linear programming on small zonotopes (1 to 4 dimensions, up to 5
        generators). ``exact=True`` decides membership by a linear program instead
        (:meth:`ConstrainedZonotope.contains <ddma.core.ConstrainedZonotope.contains>`), exact
        up to a tolerance of about 1e-7, towards True."""
        if exact:
            return self.to_constrained().contains(x)
        a = np.asarray(x, float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        out = self.meets_boxes(a, a)
        return bool(out[0]) if single else out

    def is_empty(self) -> bool:
        """Always False: a zonotope contains its centre."""
        return False

    # ------------------------------------------------------------------ set operations
    @classmethod
    def from_box(cls, box) -> Zonotope:
        """The bounded box ``[lo, hi]`` as the zonotope with centre :math:`(lo + hi)/2`
        and generators :math:`\\mathrm{diag}((hi - lo)/2)` (exact; zero widths give no
        generator) [elementary]."""
        lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("only a bounded box is a zonotope")
        r = 0.5 * (hi - lo)
        G = np.diag(r)[:, r > 0]
        return cls(0.5 * (lo + hi), G)

    def linear_map(self, L) -> Zonotope:
        """:math:`L Z = \\langle L c, L G \\rangle` for a matrix ``L`` (m, n) or a scalar
        ([alanwar2023datadriven], Sec. II-A; exact)."""
        if np.ndim(L) == 0:
            return Zonotope(float(L) * self.center, float(L) * self.generators)
        L = np.atleast_2d(np.asarray(L, float))
        if L.shape[1] != self.dim:
            raise ValueError(f"the map must have {self.dim} columns")
        return Zonotope(L @ self.center, L @ self.generators)

    def affine_map(self, L, t=None) -> Zonotope:
        """:math:`L Z + t` (exact)."""
        out = self.linear_map(L)
        return out if t is None else out.translate(t)

    def translate(self, v) -> Zonotope:
        """:math:`Z + v` (exact); ``v`` must have ``dim`` entries."""
        v = np.asarray(v, float).reshape(-1)
        if v.size != self.dim:
            raise ValueError(f"the shift must have {self.dim} entries, got {v.size}")
        return Zonotope(self.center + v, self.generators)

    def reflect(self) -> Zonotope:
        """:math:`-Z`; [alanwar2023datadriven] writes :math:`Z_1 - Z_2` for
        :math:`Z_1 \\oplus (-1) Z_2`, i.e. ``Z1.minkowski_sum(Z2.reflect())`` (exact)."""
        return self.linear_map(-1.0)

    def minkowski_sum(self, other):
        """:math:`Z_1 \\oplus Z_2 = \\langle c_1 + c_2, [G_1\\ G_2] \\rangle`
        ([alanwar2023datadriven], eq. (2); exact). ``other``: a zonotope, a bounded box, a
        point (a translation), or a constrained zonotope (then the result is one)."""
        from .constrained_zonotope import ConstrainedZonotope

        if isinstance(other, ConstrainedZonotope):
            return self.to_constrained().minkowski_sum(other)
        if isinstance(other, Box):
            other = Zonotope.from_box(other)
        if not isinstance(other, Zonotope):
            if np.ndim(other) <= 1:
                return self.translate(other)
            raise TypeError(f"cannot add {type(other).__name__} to a zonotope")
        if other.dim != self.dim:
            raise ValueError(f"dimensions differ ({self.dim} and {other.dim})")
        return Zonotope(self.center + other.center, np.hstack([self.generators, other.generators]))

    def cartesian_product(self, other) -> Zonotope:
        """:math:`Z_1 \\times Z_2 = \\langle (c_1, c_2), \\mathrm{blkdiag}(G_1, G_2)
        \\rangle` ([alanwar2023datadriven], eq. (3); exact). ``other``: a zonotope, a
        bounded box, or a constrained zonotope (then the result is one)."""
        from .constrained_zonotope import ConstrainedZonotope

        if isinstance(other, ConstrainedZonotope):
            return self.to_constrained().cartesian_product(other)
        if isinstance(other, Box):
            other = Zonotope.from_box(other)
        if not isinstance(other, Zonotope):
            raise TypeError(f"cannot form the product with {type(other).__name__}")
        G1, G2 = self.generators, other.generators
        G = np.zeros((self.dim + other.dim, G1.shape[1] + G2.shape[1]))
        G[: self.dim, : G1.shape[1]] = G1
        G[self.dim :, G1.shape[1] :] = G2
        return Zonotope(np.concatenate([self.center, other.center]), G)

    def reduce(self, order=None, *, max_generators=None, method: str = "girard") -> Zonotope:
        """A zonotope containing this one with at most ``max_generators`` generators, or
        at most :math:`\\lfloor \\text{order} \\cdot n \\rfloor` (order reduction; see
        :func:`~ddma.core.geometry.zonotope_reduction.reduce_zonotope` for the methods and their
        sources; default ``"girard"``, [girard2005reachability], Sec. 3.4, in the general form of
        [kopetzki2017methods], Sec. II-A)."""
        from .zonotope_reduction import reduce_zonotope

        return reduce_zonotope(self, order, max_generators=max_generators, method=method)

    def volume(self) -> float:
        """Volume (:func:`~ddma.core.geometry.zonotope_reduction.zonotope_volume`; exact, the cost
        grows like :math:`\\binom{p}{n}`)."""
        from .zonotope_reduction import zonotope_volume

        return zonotope_volume(self)

    def to_constrained(self):
        """The same set as a :class:`~ddma.core.ConstrainedZonotope` (no constraints)."""
        from .constrained_zonotope import ConstrainedZonotope

        return ConstrainedZonotope.from_zonotope(self)

    def intersection(self, other, R=None):
        """The (generalized) intersection :math:`\\{z \\in Z : R z \\in Y\\}`, a
        :class:`~ddma.core.ConstrainedZonotope` (exact; see
        :meth:`ConstrainedZonotope.intersection
        <ddma.core.ConstrainedZonotope.intersection>`)."""
        return self.to_constrained().intersection(other, R)

    def intersect_halfspace(self, h, f):
        """:math:`Z \\cap \\{x : h^\\top x \\le f\\}`, a
        :class:`~ddma.core.ConstrainedZonotope` ([raghuraman2022setoperations], Thm. 1;
        exact)."""
        return self.to_constrained().intersect_halfspace(h, f)

    def to_polytope(self):
        """The same set as a :class:`~ddma.core.Polytope`
        (:meth:`Polytope.from_zonotope <ddma.core.Polytope.from_zonotope>`, exact)."""
        from .polytope import Polytope

        return Polytope.from_zonotope(self)

    def sample(self, rng, n: int):
        """``n`` points :math:`c + G a` with :math:`a` uniform in :math:`[-1, 1]^p` (points
        of the set, not uniform on it), shape (n, dim)."""
        a = rng.uniform(-1.0, 1.0, size=(int(n), self.n_generators))
        return self.center + a @ self.generators.T

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Zonotope)
            and np.array_equal(self.center, other.center)
            and np.array_equal(self.generators, other.generators)
        )

    __hash__ = None

    def __reduce__(self):
        return (type(self), (np.array(self.center), np.array(self.generators)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity: CORA's ``zonotope(c, G)``)."""
        return {
            "type": "zonotope",
            "center": self.center.tolist(),
            "generators": self.generators.tolist(),
        }

    @classmethod
    def from_dict(cls, d) -> Zonotope:
        """Inverse of :meth:`to_dict` (also reads ``{"c": ..., "G": ...}`` as the tool
        bridges write it). ``G`` is a matrix with one row per dimension; a flat list is read
        generator after generator (column-major), as :class:`ddma.tools.reach` reads it."""
        c = d.get("center", d.get("c"))
        G = d.get("generators", d.get("G"))
        c = np.atleast_1d(np.asarray(c, float)).reshape(-1)
        if G is None or (hasattr(G, "__len__") and len(G) == 0):
            G = np.zeros((c.size, 0))
        G = np.asarray(G, float)
        if G.ndim == 1:
            G = G.reshape(-1, c.size).T
        return cls(c, G)

    def __repr__(self) -> str:
        return f"Zonotope(dim={self.dim}, n_generators={self.n_generators})"
