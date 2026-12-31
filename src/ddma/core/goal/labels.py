"""Conservative labels of partition cells by named sets (roadmap MS.1).

A specification speaks about named sets; an abstraction about cells. To decide a
specification on cells, each proposition ``a`` (the set :math:`A`) and its negation are
turned into two *literals* that are labels of their own (the controller-synthesis design of
7 Dec 2026, decision 2):

- ``"a"`` holds on a cell :math:`X_q` only if :math:`X_q \\subseteq A`,
- ``"!a"`` holds on a cell only if :math:`X_q \\cap A = \\emptyset`.

On a cell that meets :math:`A` without lying inside it, *neither* literal holds. With a
formula in negation normal form, this makes every abstract run accepted under these labels a
guarantee for every concrete run through the same cells (Reissig, Weber, Rungger 2017 build
their abstract specification this way, `reissig2017feedback`, Sec. IX-A; the general
statement is elementary and proved on the Specifications page of the docs).

The cells that only partly lie in a set (:meth:`CellLabels.partly`) are kept as a third mask
**for display and diagnostics only**: no game, controller or guarantee reads it.

Cells are tested through their boxes (capability :class:`~ddma.core.BoxCells`), which
contain the cells: for a :class:`ddma.RectangularPartition` the closed cells. A cell is
inside a set when its whole closed box is, and disjoint from it when its closed box is; both
tests are therefore conservative, and they are the tests ddma already uses for safe and
target sets (``cells_inside``) and for obstacles (``cells_meeting``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability
from ..geometry.sets import Box, EmptySet, FiniteSet, UnionSet
from .ltl import Formula

__all__ = ["BoxTests", "CellLabels", "box_tests", "label_balls", "label_cells"]


@register_capability
@runtime_checkable
class BoxTests(Protocol):
    """Capability of a set :math:`A`: for boxes :math:`[lo_k, hi_k]`, which lie inside
    :math:`A` and which meet it. Any set that offers these two methods can name a
    proposition; ddma provides them for :class:`~ddma.core.Box`,
    :class:`~ddma.core.UnionSet`, :class:`~ddma.core.FiniteSet` and
    :class:`~ddma.core.EmptySet` (see :func:`box_tests`)."""

    def boxes_inside(self, lo, hi) -> np.ndarray:
        """Per row k: True only if the closed box :math:`[lo_k, hi_k] \\subseteq A` (False
        is allowed when unsure)."""
        ...

    def boxes_meeting(self, lo, hi) -> np.ndarray:
        """Per row k: False only if the closed box :math:`[lo_k, hi_k]` is disjoint from
        :math:`A` (True is allowed when unsure)."""
        ...


def box_tests(A, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """``(inside, meeting)`` for the closed boxes ``[lo[k], hi[k]]`` (arrays (K, n)) and
    the set ``A``: ``inside[k]`` is True only if the box lies in ``A``, ``meeting[k]`` is
    False only if the box is disjoint from ``A``.

    Exact for a :class:`~ddma.core.Box`, an :class:`~ddma.core.EmptySet` and a
    :class:`~ddma.core.FiniteSet`; for a :class:`~ddma.core.UnionSet` ``meeting`` is exact
    and ``inside`` asks for one member that contains the whole box (sound, but a box covered
    only by several members together counts as not inside). Other sets need the
    :class:`BoxTests` capability; anything else raises ``TypeError``.
    """
    lo = np.atleast_2d(np.asarray(lo, dtype=float))
    hi = np.atleast_2d(np.asarray(hi, dtype=float))
    if isinstance(A, BoxTests):
        inside = np.asarray(A.boxes_inside(lo, hi), dtype=bool).reshape(-1)
        meeting = np.asarray(A.boxes_meeting(lo, hi), dtype=bool).reshape(-1)
        return inside, meeting
    if isinstance(A, Box):
        _check_dim(A.dim, lo)
        inside = np.all((lo >= A.lo) & (hi <= A.hi), axis=1)
        meeting = np.all((hi >= A.lo) & (lo <= A.hi), axis=1)
        return inside, meeting
    if isinstance(A, EmptySet):
        _check_dim(A.dim, lo)
        z = np.zeros(lo.shape[0], dtype=bool)
        return z, z.copy()
    if isinstance(A, FiniteSet):
        _check_dim(A.dim, lo)
        P = A.points
        within = np.all(
            (P[None, :, :] >= lo[:, None, :]) & (P[None, :, :] <= hi[:, None, :]), axis=2
        )
        meeting = within.any(axis=1)
        # a finite set contains a box only if the box is one of its points
        inside = np.all(lo == hi, axis=1) & meeting
        return inside, meeting
    if isinstance(A, UnionSet):
        inside = np.zeros(lo.shape[0], dtype=bool)
        meeting = np.zeros(lo.shape[0], dtype=bool)
        for m in A.members:
            i, g = box_tests(m, lo, hi)
            inside |= i
            meeting |= g
        return inside, meeting
    raise TypeError(
        f"cannot label cells by a {type(A).__name__}: it needs the BoxTests capability "
        "(boxes_inside, boxes_meeting)"
    )


def _check_dim(dim: int, lo: np.ndarray) -> None:
    if lo.shape[1] != dim:
        raise ValueError(f"cells have dimension {lo.shape[1]}, the set has dimension {dim}")


@dataclass(frozen=True)
class CellLabels:
    """Conservative labels of the cells of a partition by named sets (see the module
    docstring).

    ``names``: the proposition names, in column order. ``inside`` (n_cells, n_names): cell
    ``q`` lies in the set of ``names[j]`` (literal ``"a"``). ``outside``: cell ``q`` is
    disjoint from it (literal ``"!a"``). Cells are the flat indices of the partition (C
    order for a :class:`ddma.RectangularPartition`).
    """

    names: tuple[str, ...]
    inside: np.ndarray
    outside: np.ndarray

    def __post_init__(self):
        inside = np.asarray(self.inside, dtype=bool)
        outside = np.asarray(self.outside, dtype=bool)
        if inside.ndim != 2 or inside.shape != outside.shape:
            raise ValueError("inside and outside must be (n_cells, n_names) arrays")
        if inside.shape[1] != len(self.names) or len(set(self.names)) != len(self.names):
            raise ValueError("one distinct name per column")
        if np.any(inside & outside):
            raise ValueError("a cell cannot be both inside and outside a set")
        for a in (inside, outside):
            a.setflags(write=False)
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "inside", inside)
        object.__setattr__(self, "outside", outside)

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return int(self.inside.shape[0])

    def _col(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no proposition named {name!r}; have {list(self.names)}") from None

    def mask(self, literal: str) -> np.ndarray:
        """Cells where the literal holds: ``"a"`` (inside the set of ``a``) or ``"!a"``
        (disjoint from it)."""
        if literal.startswith("!"):
            return self.outside[:, self._col(literal[1:])].copy()
        return self.inside[:, self._col(literal)].copy()

    def partly(self, name: str) -> np.ndarray:
        """Cells that meet the set of ``name`` without lying inside it (neither literal
        holds). **For display and diagnostics only**: this region never enters a game, a
        controller or a guarantee."""
        j = self._col(name)
        return ~self.inside[:, j] & ~self.outside[:, j]

    def literals(self, q: int) -> frozenset[str]:
        """The literals that hold on cell ``q`` (strings ``"a"``, ``"!a"``)."""
        q = int(q)
        out = {n for n, v in zip(self.names, self.inside[q]) if v}
        out |= {"!" + n for n, v in zip(self.names, self.outside[q]) if v}
        return frozenset(out)

    def holds(self, guard: Formula) -> np.ndarray:
        """Cells on which the Boolean formula ``guard`` holds at every point: the guard is
        put in negation normal form and evaluated as a positive formula over the literals
        (:meth:`Formula.holds`). Conservative: a cell that only partly meets a set may give
        False although the guard holds on part of it."""
        if not guard.is_boolean():
            raise ValueError("holds() evaluates Boolean formulas only")
        return _holds_mask(guard.nnf(), self)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): names and the masks as lists of 0/1 rows."""
        return {
            "names": list(self.names),
            "inside": self.inside.astype(int).tolist(),
            "outside": self.outside.astype(int).tolist(),
        }


def _holds_mask(f: Formula, labels: CellLabels) -> np.ndarray:
    n = labels.n_cells
    if f.op == "true":
        return np.ones(n, dtype=bool)
    if f.op == "false":
        return np.zeros(n, dtype=bool)
    if f.op == "ap":
        return labels.mask(f.name)
    if f.op == "not":
        return labels.mask("!" + f.args[0].name)
    a, b = _holds_mask(f.args[0], labels), _holds_mask(f.args[1], labels)
    return (a & b) if f.op == "and" else (a | b)


def label_cells(partition, propositions: Mapping[str, Any], names=None) -> CellLabels:
    """Conservative labels of every cell of ``partition`` by the named sets
    ``propositions`` (name -> set).

    ``partition`` needs cell boxes (:class:`~ddma.core.BoxCells`, e.g. a
    :class:`ddma.RectangularPartition`, whose boxes are the closed cells), or a member
    ``cell_tests(A)`` that returns the conservative ``(inside, meeting)`` masks itself (e.g. a
    :class:`~ddma.core.FramePartition`, whose cells are not boxes). ``names`` picks
    and orders the propositions (default: all, in the mapping's order). Each set must allow
    :func:`box_tests`. See the module docstring for what the labels mean.
    """
    tests = getattr(partition, "cell_tests", None)
    boxes = hasattr(partition, "cell_boxes") and hasattr(partition, "n_cells")
    if tests is None and not boxes:
        raise TypeError("label_cells needs a partition with cell boxes (BoxCells) or cell_tests")
    names = tuple(propositions) if names is None else tuple(names)
    missing = [n for n in names if n not in propositions]
    if missing:
        raise KeyError(f"no set for the propositions {missing}")
    if tests is None:
        lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
    inside = np.zeros((partition.n_cells, len(names)), dtype=bool)
    outside = np.zeros_like(inside)
    for j, n in enumerate(names):
        if tests is None:
            i, m = box_tests(propositions[n], lo, hi)
        else:
            i, m = tests(propositions[n])
        inside[:, j] = i
        outside[:, j] = ~m
    return CellLabels(names, inside, outside)


def label_balls(witness, propositions: Mapping[str, Any], names=None) -> CellLabels:
    """Conservative labels of the abstract states of a ball relation
    (:class:`~ddma.core.BallWitness`) by the named sets ``propositions`` (name -> set).

    Literal ``"a"`` holds on an abstract state only if every concrete state related to it
    lies in the set of ``a``, literal ``"!a"`` only if none does. Both are tested on the
    bounding box of the state's ball (:meth:`~ddma.core.BallWitness.halfwidths`), which
    contains every related concrete state, so the labels are conservative in the sense of
    the module docstring (and of theory register R-0058, Remark 1). This is how a
    specification is put on a lattice model of Pola-Girard-Tabuada 2008, Pola-Tabuada 2009
    or Girard-Pola-Tabuada 2010: :math:`\\varepsilon`-contraction of the sets, as in
    `girard2012controller` Def. 3.4 for the Euclidean ball. ``names`` as in
    :func:`label_cells`.
    """
    names = tuple(propositions) if names is None else tuple(names)
    missing = [n for n in names if n not in propositions]
    if missing:
        raise KeyError(f"no set for the propositions {missing}")
    k = int(witness.per_point)
    n_states = int(witness.n_states)
    inside = np.zeros((n_states, len(names)), dtype=bool)
    outside = np.zeros_like(inside)
    for j in range(k):  # one sub-index at a time: N boxes, not N * per_point
        h = witness.halfwidths([j])[0]
        lo, hi = witness.centers - h, witness.centers + h
        for col, n in enumerate(names):
            i, m = box_tests(propositions[n], lo, hi)
            inside[j::k, col] = i
            outside[j::k, col] = ~m
    return CellLabels(names, inside, outside)
