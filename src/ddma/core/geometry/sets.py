"""Sets of the core: a membership test, plus optional capabilities (roadmap M1.1).

Design (new, from the core interface spec of 6 Dec 2026): a set promises one thing, a
membership test :meth:`SetLike.contains`. A dimension, a box hull, sampling and enumeration
are separate capabilities that a kernel asks for with ``isinstance`` when it needs them, so
that a hybrid state space or a function space can be a set later while boxes keep their fast
kernels. No set is required to have a box hull.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability

__all__ = [
    "SetLike",
    "Euclidean",
    "BoxBounded",
    "Sampleable",
    "Enumerable",
    "SupportFunction",
    "Box",
    "EmptySet",
    "FiniteSet",
    "IndexSet",
    "UnionSet",
    "IntervalPairs",
    "BoxSubsets",
    "same_set",
]


@runtime_checkable
class SetLike(Protocol):
    """A subset of some space. The only mandatory member is the membership test."""

    def contains(self, x) -> Any:
        """Membership of ``x`` (a boolean, or one boolean per row for arrays of points)."""
        ...


@register_capability
@runtime_checkable
class Euclidean(Protocol):
    """Capability: a subset of :math:`\\mathbb{R}^n`, with its dimension ``dim``."""

    @property
    def dim(self) -> int:
        """The dimension n of the ambient space."""
        ...


@register_capability
@runtime_checkable
class BoxBounded(Protocol):
    """Capability: a bounding box, which the compiled box kernels need."""

    def box_hull(self) -> Box:
        """A box containing the set."""
        ...


@register_capability
@runtime_checkable
class Sampleable(Protocol):
    """Capability: random points of the set."""

    def sample(self, rng, n: int):
        """``n`` points of the set drawn with ``rng``."""
        ...


@register_capability
@runtime_checkable
class Enumerable(Protocol):
    """Capability: a finite set whose elements can be listed."""

    def __len__(self) -> int: ...

    def elements(self):
        """All elements of the set."""
        ...


@register_capability
@runtime_checkable
class SupportFunction(Protocol):
    """Capability: the support function :math:`h_S(d) = \\sup_{s \\in S} d^\\top s`.

    Polytope operations that subtract or compare sets (Pontryagin difference, inclusion)
    ask a set only for this (roadmap M3.1b). :class:`Box`, :class:`~ddma.core.Zonotope`
    and :class:`~ddma.core.Polytope` offer it.
    """

    def support(self, D):
        """:math:`h_S(d)` for each row ``d`` of ``D`` (``+inf`` where unbounded, ``-inf``
        for the empty set)."""
        ...


def fixed_coordinates(S, hull) -> np.ndarray:
    """Per coordinate: whether the set ``S`` with box hull ``hull`` has one value there, that is
    ``lo == hi``. The proven box of a polytope is rounded outward, so a value that is no
    floating-point number, as :math:`x = 1/3`, leaves a tiny width; it counts as one value
    when the equality rows of the polytope fix it (in exact arithmetic)."""
    lo, hi = np.asarray(hull.lo, float), np.asarray(hull.hi, float)
    factors = getattr(S, "factors", None)
    if factors is not None and getattr(S, "slices", None) is not None:
        parts = zip(factors, S.slices, strict=True)
        return np.concatenate([fixed_coordinates(f, Box(lo[i], hi[i])) for f, i in parts])
    out = hi <= lo
    H_eq = getattr(S, "H_eq", None)
    if H_eq is not None and len(H_eq):
        with np.errstate(invalid="ignore", over="ignore"):
            thin = ~out & (hi - lo <= 2 * np.spacing(np.maximum(np.abs(lo), np.abs(hi))))
        if thin.any():
            from ._lp_bounds import fixed_by_equations

            out = out | (thin & fixed_by_equations(H_eq))
    return out


class Box:
    """The closed box :math:`[lo, hi] \\subseteq \\mathbb{R}^n`.

    Capabilities: :class:`Euclidean`, :class:`BoxBounded`, :class:`Sampleable`,
    :class:`SupportFunction`. It has the members of the former provisional
    ``ddma.benchmarks.Box`` (``lo``, ``hi``, ``dim``, ``contains``, ``sample``) plus
    :meth:`box_hull`; since roadmap M1.5
    ``ddma.benchmarks.Box`` is an alias of it.
    """

    def __init__(self, lo, hi):
        lo = np.atleast_1d(np.asarray(lo, dtype=float)).copy()
        hi = np.atleast_1d(np.asarray(hi, dtype=float)).copy()
        lo, hi = np.broadcast_arrays(lo, hi)
        if lo.ndim != 1:
            raise ValueError("box bounds must be vectors")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("box bounds must not be NaN")
        if np.any(lo > hi):
            raise ValueError("box bounds must satisfy lo <= hi")
        self.lo = lo.copy()
        self.hi = hi.copy()
        self.lo.setflags(write=False)
        self.hi.setflags(write=False)

    @property
    def dim(self) -> int:
        """Dimension n."""
        return int(self.lo.size)

    def contains(self, x):
        """Boolean per row of ``x`` (a single point gives a single boolean).

        A point must have ``dim`` coordinates: a vector or an array of rows of another length
        raises ``ValueError``. For a 1-D box a 1-D array of N values is N points (as for
        :class:`FiniteSet`).
        """
        a = np.asarray(x, dtype=float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        out = np.all((a >= self.lo) & (a <= self.hi), axis=1)
        return bool(out[0]) if single else out

    def sample(self, rng, n: int):
        """``n`` points drawn uniformly in the box, shape (n, dim) (bounds must be finite)."""
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi))):
            raise ValueError("cannot sample uniformly from an unbounded box")
        return rng.uniform(self.lo, self.hi, size=(int(n), self.dim))

    def box_hull(self) -> Box:
        """The box itself."""
        return self

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = \\sum_j \\max(d_j \\underline{x}_j, d_j
        \\overline{x}_j)` for each row of ``D`` (capability :class:`SupportFunction`)
        [elementary: the maximum of a linear function over a box is taken coordinate by
        coordinate]. Infinite bounds give ``+inf`` where the direction points to them."""
        D = np.atleast_2d(np.asarray(D, dtype=float))
        if D.shape[1] != self.dim:
            raise ValueError(f"directions must have {self.dim} coordinates")
        with np.errstate(invalid="ignore"):
            lo = np.where(D == 0, 0.0, D * self.lo)
            hi = np.where(D == 0, 0.0, D * self.hi)
        with np.errstate(invalid="ignore"):
            out = np.maximum(lo, hi).sum(axis=1)
        if np.any(np.isnan(out)):
            raise ValueError("support undefined: the box has infinite bounds of both signs")
        return out

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Box)
            and np.array_equal(self.lo, other.lo)
            and np.array_equal(self.hi, other.hi)
        )

    __hash__ = None  # mutable-looking numeric content: compare, do not hash

    def __reduce__(self):
        # rebuild through the constructor: copies and pickles keep read-only bounds (C14)
        return (type(self), (np.array(self.lo), np.array(self.hi)))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "box", "lo": self.lo.tolist(), "hi": self.hi.tolist()}

    def __repr__(self) -> str:
        return f"Box(lo={self.lo.tolist()}, hi={self.hi.tolist()})"


class EmptySet:
    """The empty subset of :math:`\\mathbb{R}^n` (M1 review C12).

    What a set-valued model returns when a pair of sets has no successor (the model
    contract writes an empty successor box as a row with ``lo > hi``). Capability:
    :class:`Euclidean`. It contains no point, has no box hull and cannot be sampled.
    """

    def __init__(self, dim: int):
        self._dim = int(dim)
        if self._dim < 0:
            raise ValueError("dim must be non-negative")

    @property
    def dim(self) -> int:
        """Dimension n of the ambient space."""
        return self._dim

    @property
    def is_empty(self) -> bool:
        """Always True."""
        return True

    def contains(self, x):
        """False for every point (one boolean per row; a single point gives one)."""
        a = np.asarray(x, dtype=float)
        if self._dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self._dim:
            raise ValueError(f"points must have {self._dim} coordinates, got shape {np.shape(x)}")
        return False if single else np.zeros(a.shape[0], dtype=bool)

    def __eq__(self, other) -> bool:
        return isinstance(other, EmptySet) and other.dim == self.dim

    __hash__ = None

    def __repr__(self) -> str:
        return f"EmptySet({self._dim})"

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "empty_set", "dim": self._dim}


class IndexSet:
    """The finite set :math:`\\{0, 1, \\dots, n-1\\}` of cell or symbol indices.

    The state and input spaces of a finite abstraction (flat cell indices, C order).
    Capabilities: :class:`Enumerable`, :class:`Sampleable`. :class:`FiniteSet` (roadmap M1.3)
    is the finite set of points of :math:`\\mathbb{R}^n`; this is the special case of indices.
    """

    def __init__(self, n: int):
        if int(n) < 0:
            raise ValueError("n must be non-negative")
        self.n = int(n)

    def contains(self, q):
        """Membership of integer indices (a boolean, or one per entry of an array)."""
        a = np.asarray(q)
        ok = (a == np.round(a)) & (a >= 0) & (a < self.n) if a.dtype.kind in "fiu" else False
        return bool(ok) if np.ndim(ok) == 0 else ok

    def __len__(self) -> int:
        return self.n

    def elements(self):
        """All indices, 0 to n - 1."""
        return np.arange(self.n)

    def sample(self, rng, n: int):
        """``n`` indices drawn uniformly."""
        return rng.integers(0, self.n, size=int(n))

    def __eq__(self, other) -> bool:
        return isinstance(other, IndexSet) and other.n == self.n

    def __hash__(self) -> int:
        return hash(("IndexSet", self.n))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "index_set", "n": self.n}

    def __repr__(self) -> str:
        return f"IndexSet({self.n})"


class FiniteSet:
    """A finite set of distinct points of :math:`\\mathbb{R}^n`, one per row of ``points``
    (roadmap M1.3).

    For finite input sets (the modes of a switched system, a chosen set of input values) and
    for the cells of a :class:`ddma.core.FinitePointPartition`. Capabilities:
    :class:`Euclidean`, :class:`Enumerable`, :class:`Sampleable`, :class:`BoxBounded`.
    Membership is exact equality of coordinates (no tolerance), so points are found when the
    same floating-point values are passed. The order of the rows is kept: element ``k`` is
    row ``k``. It has the members of the former provisional ``ddma.benchmarks.FiniteSet``
    (``points``, ``dim``, ``contains``, ``sample``); since roadmap M1.5 that name is an alias of
    it.
    """

    def __init__(self, points):
        pts = np.asarray(points, dtype=float)
        pts = (pts.reshape(-1, 1) if pts.ndim == 1 else pts).copy()
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
            raise ValueError("points must be a non-empty (k, dim) array")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points must be finite")
        if np.unique(pts, axis=0).shape[0] != pts.shape[0]:
            raise ValueError("points must be distinct")
        pts.setflags(write=False)
        self.points = pts

    def __reduce__(self):
        # rebuild through the constructor: copies and pickles keep read-only points (C14)
        return (type(self), (np.array(self.points),))

    @property
    def dim(self) -> int:
        """Dimension n of the space the points live in."""
        return int(self.points.shape[1])

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def elements(self) -> np.ndarray:
        """All points, shape (k, dim), in the order given."""
        return self.points

    def index(self, x) -> np.ndarray:
        """Row of each point of ``x`` in ``points`` (-1 where it is not an element).

        ``x``: shape (N, dim) or (dim,); for a one-dimensional set also a scalar or a 1-D
        array of N values. Returns an integer array of shape (N,).
        """
        a = np.asarray(x, dtype=float)
        if a.ndim == 0 or (a.ndim == 1 and self.dim == 1):
            a = a.reshape(-1, 1)
        a = np.atleast_2d(a)
        if a.shape[-1] != self.dim:
            raise ValueError(f"points have dimension {a.shape[-1]}, the set has {self.dim}")
        hit = np.all(a[:, None, :] == self.points[None, :, :], axis=-1)
        return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)

    def contains(self, x):
        """Whether each row of ``x`` is one of the points. A scalar or a 1-D array of length
        ``dim`` is one point and gives one boolean (as for :class:`Box`); otherwise one
        boolean per point (see :meth:`index` for the accepted shapes)."""
        a = np.asarray(x, dtype=float)
        single = a.ndim == 0 or (a.ndim == 1 and a.size == self.dim)
        out = self.index(a) >= 0
        return bool(out[0]) if single else out

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points drawn uniformly among the elements, shape (n, dim)."""
        return self.points[rng.integers(0, len(self), size=int(n))]

    def box_hull(self) -> Box:
        """The smallest box containing the points."""
        return Box(self.points.min(axis=0), self.points.max(axis=0))

    def __eq__(self, other) -> bool:
        pts = getattr(other, "points", None)
        return (
            type(other).__name__ == "FiniteSet"
            and isinstance(pts, np.ndarray)
            and np.array_equal(self.points, pts)
        )

    __hash__ = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "finite_set", "points": self.points.tolist()}

    def __repr__(self) -> str:
        return f"FiniteSet({self.points.tolist()})"


class UnionSet:
    """The finite union :math:`S_1 \\cup \\dots \\cup S_k` of sets of one dimension.

    Built for sets such as the obstacles of a path-planning problem (a union of boxes), but
    any member with a membership test fits (new, ddma design; no source needed: it is the
    set union). Capabilities: :class:`Euclidean` (all members must have the same ``dim``)
    and :class:`BoxBounded`: :meth:`box_hull` is the smallest box containing the members'
    hulls, and raises ``TypeError`` when a member has none. It cannot be sampled: uniform
    sampling of a union with overlaps needs more than the members offer. Two unions are
    equal when each member of one equals a member of the other (order and repeats do not
    matter; a union of other members that covers the same points compares unequal, the
    conservative answer of :func:`same_set`).

    >>> U = UnionSet([Box([0, 0], [1, 1]), Box([2, 0], [3, 1])])
    >>> U.contains([[0.5, 0.5], [1.5, 0.5]]).tolist()
    [True, False]
    >>> U.box_hull()
    Box(lo=[0.0, 0.0], hi=[3.0, 1.0])
    """

    def __init__(self, members):
        members = tuple(members)
        if not members:
            raise ValueError("a union needs at least one member (use EmptySet for none)")
        dims = {getattr(m, "dim", None) for m in members}
        if len(dims) != 1 or None in dims:
            raise ValueError("all members of a union must have the same dimension dim")
        self.members = members
        self._dim = int(dims.pop())

    @property
    def dim(self) -> int:
        """Dimension n of the ambient space."""
        return self._dim

    def __len__(self) -> int:
        return len(self.members)

    def contains(self, x):
        """Boolean per row of ``x``: the point lies in at least one member (a single point
        gives a single boolean)."""
        a = np.asarray(x, dtype=float)
        single = a.ndim <= 1 and not (self._dim == 1 and a.ndim == 1 and a.size != 1)
        out = None
        for m in self.members:
            hit = np.atleast_1d(np.asarray(m.contains(x), dtype=bool))
            out = hit if out is None else (out | hit)
        return bool(out[0]) if single else out

    def box_hull(self) -> Box:
        """The smallest box containing the box hulls of the members (raises ``TypeError`` if
        a member has none)."""
        hulls = []
        for m in self.members:
            if not isinstance(m, BoxBounded):
                raise TypeError(f"member {m!r} has no box hull")
            hulls.append(m.box_hull())
        return Box(np.min([h.lo for h in hulls], axis=0), np.max([h.hi for h in hulls], axis=0))

    def __eq__(self, other) -> bool:
        if not isinstance(other, UnionSet) or other.dim != self.dim:
            return False
        mine, theirs = self.members, other.members
        return all(any(same_set(a, b) for b in theirs) for a in mine) and all(
            any(same_set(b, a) for a in mine) for b in theirs
        )

    __hash__ = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): the members' plain-data forms, in order."""
        return {"type": "union", "members": [m.to_dict() for m in self.members]}

    def __repr__(self) -> str:
        return f"UnionSet({list(self.members)!r})"


class IntervalPairs:
    """:math:`\\mathcal T^{2n} = \\{(\\underline x, \\overline x) \\in \\mathbb R^{2n} :
    \\underline x \\le \\overline x\\}`, optionally with both halves in a set ``within``:
    the boxes :math:`[\\underline x, \\overline x]` written as points of
    :math:`\\mathbb R^{2n}` (state space of an embedding system,
    [harapanahalli2024immrax], Notation, the "upper triangle" :math:`\\mathcal T^{2n}_{\\ge 0}`).

    A point is ``concatenate([lo, hi])``. With ``within`` (a :class:`Box`), the point is in
    the set when :math:`[\\underline x, \\overline x] \\subseteq` ``within``.
    Capability: :class:`Euclidean` (``dim`` = 2n).
    """

    def __init__(self, n: int, within: Any = None):
        self.n = int(n)
        if self.n < 0:
            raise ValueError("n must be >= 0")
        if within is not None and getattr(within, "dim", self.n) != self.n:
            raise ValueError("'within' must have dimension n")
        self.within = within

    @property
    def dim(self) -> int:
        """Dimension 2n of the points."""
        return 2 * self.n

    def split(self, z):
        """``(lo, hi)``: the two halves of the rows of ``z`` (shape (k, 2n) or (2n,))."""
        z = np.asarray(z, dtype=float)
        return z[..., : self.n], z[..., self.n :]

    def contains(self, z):
        """Boolean per row: :math:`\\underline x \\le \\overline x` (and the box inside
        ``within``)."""
        a = np.asarray(z, dtype=float)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(z)}")
        lo, hi = self.split(a)
        out = np.all(lo <= hi, axis=1)
        if self.within is not None:
            w = self.within
            out &= np.all(lo >= w.lo, axis=1) & np.all(hi <= w.hi, axis=1)
        return bool(out[0]) if single else out

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, IntervalPairs)
            and other.n == self.n
            and same_set(self.within, other.within)
        )

    __hash__ = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "interval_pairs",
            "n": self.n,
            "within": None if self.within is None else self.within.to_dict(),
        }

    def __repr__(self) -> str:
        return f"IntervalPairs(n={self.n}, within={self.within!r})"


class BoxSubsets:
    """The boxes contained in a set ``base``: an output space whose elements are sets.

    The output space of a system whose outputs are boxes of another system's outputs, as the
    interval embedding system of [makdesi2026embeddings], Sec. 4.1 (there :math:`Y' = 2^X`,
    restricted here to boxes). :meth:`contains` takes a :class:`Box` (or a ``(lo, hi)``
    pair) and checks that it lies in ``base`` (``base`` None: any box).
    """

    def __init__(self, base: Any = None):
        self.base = base

    def contains(self, box) -> bool:
        """True when the box lies in ``base``."""
        lo, hi = (box.lo, box.hi) if hasattr(box, "lo") else box
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if np.any(lo > hi):
            return False
        if self.base is None:
            return True
        if hasattr(self.base, "lo"):
            return bool(np.all(lo >= self.base.lo) and np.all(hi <= self.base.hi))
        raise TypeError("BoxSubsets.contains needs a base with box bounds (lo, hi)")

    def __eq__(self, other) -> bool:
        return isinstance(other, BoxSubsets) and same_set(self.base, other.base)

    __hash__ = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        b = self.base
        return {"type": "box_subsets", "base": None if b is None else b.to_dict()}

    def __repr__(self) -> str:
        return f"BoxSubsets({self.base!r})"


def widen(lo, hi, margin: float) -> tuple:
    """The boxes ``[lo, hi]`` made wider on every side by ``margin * (1 + |bound|)``: how a
    successor oracle covers the rounding errors of its own evaluations."""
    return lo - margin * (1 + np.abs(lo)), hi + margin * (1 + np.abs(hi))


def unwiden(lo, hi, margin: float) -> tuple:
    """The boxes that :func:`widen` turned into ``[lo, hi]``: per bound the outermost number
    that :func:`widen` does not move past the given bound, so not less than the original box
    (up to about 1e-27 for bounds near 0, where ``1 + |bound|`` loses digits) and at most the
    last digit more. Infinite bounds stay. For small margins
    such as 1e-12 (needs ``margin`` below 1)."""

    def upper(w):
        w = np.asarray(w, float)
        r = np.where(np.isfinite(w), w, 0.0) - margin
        r = r / np.where(r >= 0, 1 + margin, 1 - margin)  # r + margin (1 + |r|) = w
        out, gap = np.full(w.shape, -np.inf), np.spacing(np.maximum(np.abs(r), margin))
        for k in range(-3, 4):
            c = r + k * gap
            out = np.where(c + margin * (1 + np.abs(c)) <= w, np.maximum(out, c), out)
        out = np.where(np.isfinite(out), out, r + 3 * gap)
        return np.where(np.isfinite(w), out, w)

    return -upper(-np.asarray(lo, float)), upper(hi)


def boxes_inside(lo, hi, X_lo, X_hi, margin: float = 0.0) -> np.ndarray:
    """Whether each successor box ``[lo, hi]`` (arrays (..., n)) lies in the state box
    ``[X_lo, X_hi]``: shape (...), False for a box with a bound that is not a number.

    The test with which the builders of grids from box images enable a pair. A state outside
    ``X`` lies in no cell, so no input is known there: a step that passes ``X`` by the last
    digit already breaks the relation (every successor needs a related cell).

    ``margin``: the relative rounding margin by which the box was widened (:func:`widen`), 0
    for a box that was not. The box as computed, before it was widened, must lie in ``X``.
    That is the same as comparing with ``X`` widened by the same formula, because the formula
    increases with the bound [elementary] (up to the rounding of the formula itself: at
    most about 1e-27 for bounds of ``X`` up to 1e-12, else no representable number past the
    bound passes). So a step that ends exactly on
    the border is kept, for example a constant coordinate at the end of its range, and one
    computed beyond it is not. What is left is the rounding error of the computed box."""
    if margin:
        X_lo, X_hi = widen(np.asarray(X_lo, float), np.asarray(X_hi, float), margin)
    return np.all((np.asarray(lo) >= X_lo) & (np.asarray(hi) <= X_hi), axis=-1)


def same_set(a, b) -> bool:
    """True when ``a`` and ``b`` are the same set object or compare equal.

    Used for side conditions such as "one common output set". It never decides equality of
    two different representations of the same set (it answers False then), which is the
    conservative direction for a side-condition check.
    """
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - arrays or exotic sets: not provably equal
        return False
