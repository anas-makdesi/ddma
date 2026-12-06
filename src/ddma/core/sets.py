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

__all__ = [
    "SetLike",
    "Euclidean",
    "BoxBounded",
    "Sampleable",
    "Enumerable",
    "Box",
    "IndexSet",
    "same_set",
]


@runtime_checkable
class SetLike(Protocol):
    """A subset of some space. The only mandatory member is the membership test."""

    def contains(self, x) -> Any:
        """Membership of ``x`` (a boolean, or one boolean per row for arrays of points)."""
        ...


@runtime_checkable
class Euclidean(Protocol):
    """Capability: a subset of :math:`\\mathbb{R}^n`, with its dimension ``dim``."""

    @property
    def dim(self) -> int:
        """The dimension n of the ambient space."""
        ...


@runtime_checkable
class BoxBounded(Protocol):
    """Capability: a bounding box, which the compiled box kernels need."""

    def box_hull(self) -> Box:
        """A box containing the set."""
        ...


@runtime_checkable
class Sampleable(Protocol):
    """Capability: random points of the set."""

    def sample(self, rng, n: int):
        """``n`` points of the set drawn with ``rng``."""
        ...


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
    members of the provisional ``ddma.benchmarks.Box`` (``lo``, ``hi``, ``dim``,
    ``contains``, ``sample``) plus :meth:`box_hull`, so that ``ddma.benchmarks.Box`` can
    become an alias of it in roadmap M1.5.
    """

    def __init__(self, lo, hi):
        lo = np.atleast_1d(np.asarray(lo, dtype=float)).copy()
        hi = np.atleast_1d(np.asarray(hi, dtype=float)).copy()
        lo, hi = np.broadcast_arrays(lo, hi)
        if lo.ndim != 1:
            raise ValueError("box bounds must be vectors")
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
        """Boolean per row of ``x`` (a single point gives a single boolean)."""
        a = np.asarray(x, dtype=float)
        single = a.ndim <= 1
        a = np.atleast_2d(a).reshape(-1, self.dim)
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

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "box", "lo": self.lo.tolist(), "hi": self.hi.tolist()}

    def __repr__(self) -> str:
        return f"Box(lo={self.lo.tolist()}, hi={self.hi.tolist()})"


class IndexSet:
    """The finite set :math:`\\{0, 1, \\dots, n-1\\}` of cell or symbol indices.

    The state and input spaces of a finite abstraction (flat cell indices, C order).
    Capabilities: :class:`Enumerable`, :class:`Sampleable`. Roadmap M1.3 brings the general
    ``FiniteSet`` of points; this is the special case of indices.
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
