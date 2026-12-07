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

from .capability import register_capability

__all__ = [
    "SetLike",
    "Euclidean",
    "BoxBounded",
    "Sampleable",
    "Enumerable",
    "Box",
    "EmptySet",
    "FiniteSet",
    "IndexSet",
    "UnionSet",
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


class Box:
    """The closed box :math:`[lo, hi] \\subseteq \\mathbb{R}^n`.

    Capabilities: :class:`Euclidean`, :class:`BoxBounded`, :class:`Sampleable`. It has the
    members of the former provisional ``ddma.benchmarks.Box`` (``lo``, ``hi``, ``dim``,
    ``contains``, ``sample``) plus :meth:`box_hull`; since roadmap M1.5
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
