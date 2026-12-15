"""Yes, no or undecided: per-state answers to "is there a controller?" (core requirement 9,
CR-8).

For a specification (``"safety"``, ``"reach_avoid"``, ...) and a concrete start state
:math:`x_0`, ddma gives one of three answers:

- **yes** (:data:`YES`): a controller is proven to satisfy the specification from
  :math:`x_0` (claim :class:`~ddma.core.SpecificationSatisfied`);
- **no** (:data:`NO`): it is proven that no controller satisfies it from :math:`x_0`, within
  the conditions the claim states (claim :class:`~ddma.core.NoController`);
- **undecided** (:data:`UNDECIDED`): neither is proven.

Rule (Anas, 2026-12-15): **only an abstraction whose relation transfers the negative
answer may answer no.** That is the concrete system on the left of an *exact* alternating
simulation (a lower abstraction: Tabuada 2009, Prop. 8.7 with the roles swapped; Saoud et
al. 2026, Thm. 2 and the text after it), or a two-sided relation that includes it. An
abstraction that the concrete system only refines (feedback refinement, alternating
simulation with the abstraction on the left) answers yes or undecided: a cell it loses may
be won on a finer grid. Approximate relations (:math:`\\varepsilon > 0`) answer yes or
undecided too, because ddma has no cited negative transfer for them (relation registry,
``transfer_conditions``).

**Answers are statements about sets of concrete states**, so answers from different
abstractions (other cells, other relations, other periods) combine by union: a state is yes
when some piece says yes, no when some piece says no (:meth:`Answers.at`,
:meth:`Answers.on`). A state that one piece calls yes and another no means that one of
the guarantees is wrong (an assumption fails, or a member is unsound); :class:`AnswerConflict`
is raised instead of picking one [elementary: both claims cannot hold together].

:func:`answer_finite` solves a finite abstraction with ddma's fixed points and turns the
result into answers. The fixed points are complete for the finite abstraction: the safety
(reach) game is solvable from :math:`q` iff :math:`q` lies in the maximal (minimal) fixed
point (`tabuada2009verification`, Thms. 6.6 and 6.10, with :math:`X_{a0} = \\{q\\}`), so a
state outside the winning set has no abstract controller. ddma's reach-avoid operator is
the textbook one with an avoid set removed from every round [elementary], as in
:meth:`ddma.core.FiniteTransitions.reach_avoid`.

The record design (pieces, union, conflict check) is new software design; the transfers
are the cited ones above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .guarantees import Citation, Guarantee, NoController, RelationHolds, SpecificationSatisfied
from .relations import CellMembership, Relation

__all__ = [
    "YES",
    "NO",
    "UNDECIDED",
    "ANSWER_NAMES",
    "AnswerConflict",
    "AnswerPiece",
    "Answers",
    "answer_finite",
]

#: a controller is proven to work
YES = 1
#: neither proven
UNDECIDED = 0
#: proven that no controller works (within the conditions of the claim)
NO = -1
#: names of the three answers
ANSWER_NAMES = {YES: "yes", UNDECIDED: "undecided", NO: "no"}

SPECS = ("safety", "reach_avoid")

_SOLVED = {
    "safety": Citation(
        "tabuada2009verification",
        "Thm. 6.6 (the safety game is solvable from q iff q lies in the maximal fixed point)",
    ),
    "reach_avoid": Citation(
        "tabuada2009verification",
        "Thm. 6.10 (the reachability game is solvable from q iff q lies in the minimal fixed "
        "point; avoid set removed from every round [elementary])",
    ),
}


class AnswerConflict(ValueError):
    """Two pieces of answers call the same concrete state yes and no: one of their
    guarantees does not hold (an assumption fails or a member is unsound)."""


def _mask(m, n: int, name: str) -> np.ndarray:
    m = np.asarray(m, dtype=bool).reshape(-1)
    if m.size != n:
        raise ValueError(f"{name} needs one entry per cell ({n}), got {m.size}")
    return m


def _same_partition(a, b) -> bool:
    if a is b:
        return True
    same = getattr(a, "same_as", None)
    return bool(same is not None and type(a) is type(b) and same(b))


def _covers(partition, X) -> np.ndarray:
    f = getattr(partition, "covers", None)
    if f is not None:
        return np.asarray(f(X), dtype=bool).reshape(-1)
    out = np.ones(X.shape[0], dtype=bool)
    for i in range(X.shape[0]):
        try:
            partition.index_of(X[i : i + 1])
        except ValueError:
            out[i] = False
    return out


@dataclass(frozen=True, eq=False)
class AnswerPiece:
    """One proven answer on a set of cells: every concrete state in a cell of ``partition``
    with ``cells[q]`` True has the answer ``value`` (:data:`YES` or :data:`NO`), by
    ``guarantee`` (claim :class:`~ddma.core.SpecificationSatisfied` for yes,
    :class:`~ddma.core.NoController` for no, both for the same specification).
    ``source``: the name of the abstraction (family member) that gave it."""

    partition: object
    cells: np.ndarray
    value: int
    guarantee: Guarantee
    source: str = ""

    def __post_init__(self):
        if self.value not in (YES, NO):
            raise ValueError("a piece holds a yes or a no answer (undecided is the default)")
        object.__setattr__(self, "cells", _mask(self.cells, self.partition.n_cells, "cells"))
        claim = self.guarantee.claim
        want = SpecificationSatisfied if self.value == YES else NoController
        if not isinstance(claim, want):
            raise TypeError(
                f"a {ANSWER_NAMES[self.value]} piece needs a guarantee with claim "
                f"{want.__name__}, got {type(claim).__name__}"
            )

    @property
    def specification(self) -> str:
        """The specification the guarantee's claim names."""
        return self.guarantee.claim.specification

    def at(self, x) -> np.ndarray:
        """Per row of ``x``: whether this piece covers the state."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        inside = _covers(self.partition, X)
        out = np.zeros(X.shape[0], dtype=bool)
        if inside.any():
            q = np.asarray(self.partition.index_of(X[inside])).reshape(-1)
            out[inside] = self.cells[q]
        return out

    def on(self, partition) -> np.ndarray:
        """Per cell of ``partition``: whether the whole cell lies in this piece's cells.
        Exact for the same partition and for partitions whose cells are exactly boxes
        (:func:`ddma.core.cell_overlaps`); other pairs raise TypeError."""
        if _same_partition(partition, self.partition):
            return self.cells.copy()
        from .multiresolution import cell_overlaps

        ptr, idx = cell_overlaps(partition, self.partition)
        counts = np.diff(ptr)
        row = np.repeat(np.arange(partition.n_cells), counts)
        outside = np.bincount(row, weights=~self.cells[idx], minlength=partition.n_cells)
        # the cell must also lie in the region this piece's partition covers
        lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
        inside = np.all(lo >= np.asarray(self.partition.lo), axis=1) & np.all(
            hi <= np.asarray(self.partition.hi), axis=1
        )
        return (counts > 0) & (outside == 0) & inside


class Answers:
    """Answers yes, no or undecided for one specification, from any number of pieces
    (:class:`AnswerPiece`), possibly on different partitions.

    - :meth:`at`: the answer per concrete state;
    - :meth:`on`: the answer per cell of a partition (yes when the whole cell is covered by
      yes pieces, and so on);
    - :meth:`counts`, :meth:`undecided`: summaries on a partition;
    - :meth:`combine` (also ``|``): the union of the pieces of several answers.

    A state that is yes in one piece and no in another raises :class:`AnswerConflict`.
    """

    def __init__(self, specification: str, pieces=()):
        self.specification = str(specification)
        self.pieces = tuple(pieces)
        for p in self.pieces:
            if not isinstance(p, AnswerPiece):
                raise TypeError("pieces must be AnswerPiece records")
            if p.specification != self.specification:
                raise ValueError(
                    f"a piece for {p.specification!r} cannot answer {self.specification!r}"
                )

    def __repr__(self) -> str:
        n_yes = sum(p.value == YES for p in self.pieces)
        return (
            f"Answers({self.specification!r}, {n_yes} yes pieces, "
            f"{len(self.pieces) - n_yes} no pieces)"
        )

    @property
    def guarantees(self) -> tuple:
        """The guarantees of the pieces, each once."""
        seen, out = set(), []
        for p in self.pieces:
            if id(p.guarantee) not in seen:
                seen.add(id(p.guarantee))
                out.append(p.guarantee)
        return tuple(out)

    @staticmethod
    def _merge(yes, no, where: str) -> np.ndarray:
        both = yes & no
        if both.any():
            raise AnswerConflict(
                f"{int(both.sum())} {where} are both yes and no: one of the guarantees does "
                "not hold (check the assumptions of the abstractions)"
            )
        return np.where(yes, YES, np.where(no, NO, UNDECIDED)).astype(np.int8)

    def at(self, x) -> np.ndarray:
        """Per row of ``x`` (N, n): :data:`YES`, :data:`NO` or :data:`UNDECIDED` (int8)."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        yes = np.zeros(X.shape[0], dtype=bool)
        no = np.zeros(X.shape[0], dtype=bool)
        for p in self.pieces:
            (yes if p.value == YES else no)[...] |= p.at(X)
        return self._merge(yes, no, "states")

    def on(self, partition) -> np.ndarray:
        """Per cell of ``partition``: :data:`YES` when the cell lies in the union of the yes
        pieces' cells of some single piece, :data:`NO` likewise, else :data:`UNDECIDED`
        (int8). A cell covered only by the union of several pieces' cells, but by none alone,
        stays undecided here (:meth:`at` gives the per-state answer). Raises
        :class:`AnswerConflict` when a cell is both."""
        n = partition.n_cells
        yes = np.zeros(n, dtype=bool)
        no = np.zeros(n, dtype=bool)
        for p in self.pieces:
            (yes if p.value == YES else no)[...] |= p.on(partition)
        return self._merge(yes, no, "cells")

    def counts(self, partition) -> dict:
        """Number of cells of ``partition`` per answer: ``{"yes", "no", "undecided"}``."""
        a = self.on(partition)
        return {name: int(np.sum(a == v)) for v, name in ANSWER_NAMES.items()}

    def undecided(self, partition) -> np.ndarray:
        """Cells of ``partition`` that are neither yes nor no (bool mask)."""
        return self.on(partition) == UNDECIDED

    def combine(self, *others) -> Answers:
        """The answers of this record and ``others`` together (union of pieces). All must
        be for the same specification."""
        pieces = list(self.pieces)
        for o in others:
            if o.specification != self.specification:
                raise ValueError("answers for different specifications do not combine")
            pieces.extend(o.pieces)
        return Answers(self.specification, pieces)

    def __or__(self, other) -> Answers:
        return self.combine(other)

    def to_dict(self) -> dict:
        """Plain-data form: specification and, per piece, its value, source, number of
        cells and guarantee."""
        return {
            "type": "answers",
            "specification": self.specification,
            "pieces": [
                {
                    "value": ANSWER_NAMES[p.value],
                    "source": p.source,
                    "n_cells": int(p.cells.sum()),
                    "guarantee": p.guarantee.to_dict(),
                }
                for p in self.pieces
            ],
        }

    def describe(self, partition=None) -> str:
        """A short summary: the pieces (and the counts on ``partition`` if given)."""
        lines = [f"answers for {self.specification!r}:"]
        for p in self.pieces:
            lines.append(
                f"  {ANSWER_NAMES[p.value]} on {int(p.cells.sum())} cells of "
                f"{p.source or 'an abstraction'}: {p.guarantee.describe()}"
            )
        if partition is not None:
            c = self.counts(partition)
            lines.append(f"  on the partition: {c['yes']} yes, {c['no']} no, "
                         f"{c['undecided']} undecided")  # fmt: skip
        return "\n".join(lines)


def _relation_guarantee(abstraction, relation, guarantee):
    if abstraction is not None:
        relation = abstraction.relation if relation is None else relation
        if guarantee is None:
            for g in abstraction.guarantees:
                if isinstance(g.claim, RelationHolds) and g.claim.relation is relation:
                    guarantee = g
                    break
    if relation is None:
        raise ValueError("answer_finite needs the relation (or an Abstraction record with one)")
    if not isinstance(relation, Relation):
        raise TypeError("relation must be a ddma.core.Relation")
    if guarantee is None:
        raise ValueError("answer_finite needs the guarantee that the relation holds")
    if not (isinstance(guarantee.claim, RelationHolds) and guarantee.claim.relation is relation):
        raise ValueError("the guarantee must have the claim RelationHolds(relation)")
    return relation, guarantee


def answer_finite(
    finite,
    partition,
    specification: str,
    *,
    abstraction=None,
    relation=None,
    guarantee=None,
    safe=None,
    target=None,
    avoid=None,
    name: str = "",
    backend: str = "auto",
):
    """Solve a finite abstraction and give its answers for the concrete system.

    ``finite``: the abstraction's transitions (:class:`~ddma.core.FiniteTransitions`, any
    form), whose states are the cells of ``partition``. ``abstraction`` (an
    :class:`~ddma.core.Abstraction` record) or ``relation`` with ``guarantee`` (its
    :class:`~ddma.core.RelationHolds` guarantee) say how the abstraction is related to the
    concrete system; the relation's witness must be cell membership in ``partition``
    (:class:`~ddma.core.CellMembership`; other witnesses are refused for now).

    ``specification`` ``"safety"`` (mask ``safe``) or ``"reach_avoid"`` (masks ``target``,
    optional ``avoid``): masks on the cells of ``partition``, i.e. the *abstract*
    specification that the relation's output condition matches to the concrete one (as
    for every solver call; for a relation with precision :math:`\\varepsilon > 0` the
    caller tightens it). For an abstraction that answers yes, a cell is safe (in the target)
    when all its states are; for one that answers no, when some state of it is: then every
    cell a concrete run visits is safe (a target cell) whenever the concrete run is
    [elementary], so losing that enlarged game still means losing the concrete one.

    Returns ``(answers, result)``: the :class:`Answers` and the solver's result
    (:class:`~ddma.core.SafetyResult` or :class:`~ddma.core.ReachResult`).

    - When the relation transfers ``"control"``, the winning cells are **yes**.
    - When it transfers ``"negative"`` and is exact, the cells outside the winning set are
      **no**: no abstract controller exists from them (fixed points are complete,
      `tabuada2009verification`, Thms. 6.6, 6.10) and so none for the concrete system
      from any state of those cells, under the kind's ``transfer_conditions``.
    - A two-sided relation gives both. Every other cell is undecided.
    """
    if specification not in SPECS:
        raise ValueError(f"specification must be one of {SPECS}")
    relation, guarantee = _relation_guarantee(abstraction, relation, guarantee)
    w = relation.witness
    if not isinstance(w, CellMembership) or not _same_partition(w.partition, partition):
        raise ValueError(
            "answer_finite needs a relation whose witness is cell membership in the given "
            "partition (CellMembership(partition)); other witnesses are not supported yet"
        )
    n = finite.n_states
    if partition.n_cells != n:
        raise ValueError("the partition needs one cell per abstract state")
    if specification == "safety":
        if safe is None:
            raise ValueError("safety needs the mask safe")
        res = finite.safety(_mask(safe, n, "safe"), backend=backend)
    else:
        if target is None:
            raise ValueError("reach_avoid needs the mask target")
        res = finite.reach_avoid(
            _mask(target, n, "target"),
            None if avoid is None else _mask(avoid, n, "avoid"),
            backend=backend,
        )
    won = np.asarray(res.winning, dtype=bool)
    t = relation.transfers
    kind = relation.kind_record
    pieces = []
    if "control" in t:
        note = "winning cells of the abstraction; its controller refines to the concrete system"
        if not relation.precision.exact:
            note += " for the specification as the caller tightened it by the relation's precision"
        g = Guarantee(
            SpecificationSatisfied(specification),
            sources=tuple(kind.sources) + (_SOLVED[specification],),
            depends_on=(guarantee,),
            note=note,
            results=kind.results,
        )
        pieces.append(AnswerPiece(partition, won, YES, g, name))
    if "negative" in t and relation.precision.exact:
        g = Guarantee(
            NoController(specification, kind.transfer_conditions),
            sources=tuple(kind.sources) + (_SOLVED[specification],),
            depends_on=(guarantee,),
            note="cells the abstraction loses: no abstract controller from them (the fixed "
            "point is complete) and the negative answer transfers (concrete system on the "
            "left of an exact relation)",
            results=kind.results,
        )
        pieces.append(AnswerPiece(partition, ~won, NO, g, name))
    return Answers(specification, pieces), res
