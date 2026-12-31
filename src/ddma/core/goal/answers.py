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
simulation (a lower abstraction), or a two-sided relation that includes it. With cell
membership as the relation the negative transfer is Tabuada 2009, Prop. 8.7 with the roles
swapped, Prop. 6.3 and the paragraph after Prop. 8.7 (Sec. 8.2): a concrete controller from
:math:`x` gives an abstract one from :math:`q(x)`. Saoud et al. 2026 (text after Thm. 2)
state the same kind of answer for their order-based lower-sparse abstraction, which
:mod:`ddma.methods.sparse_monotone` builds; there the relation is the order relation of
:class:`~ddma.core.CornerOrder` (it contains cell membership) and its no pieces carry their own
conditions (every controller, R-0077). An abstraction that the concrete system only refines
(feedback refinement, alternating simulation with the abstraction on the left) answers yes or
undecided: a cell it loses may be won on a finer grid. Approximate relations
(:math:`\\varepsilon > 0`) answer yes or undecided too: ddma does not use approximate negative
transfers yet (the registry states one for ``upper_alternating_simulation``, for the deflated
specification :math:`\\Omega_\\varepsilon(\\varphi)`, which needs masks this function cannot
express).

**A no is about one concrete transition system**: its input set, its period or held steps,
and state-feedback controllers (with memory) as in Tabuada 2009, Ch. 6. A member that holds
each input for 2 base steps may have no controller where the base system has one, so its
no says nothing about the base system. Each piece therefore names the system it is about
(:attr:`AnswerPiece.system`, ``""`` for the base system), and :class:`Answers` counts a no
only from pieces about its own :attr:`Answers.system`. Answers about the base system also
count a yes from pieces about a held-input version of it (:func:`held_system`): a
controller that holds its inputs is a controller of the base system (its guarantee says
at which instants the specification is checked); the converse fails, so answers about a
held system count only its own pieces, and pieces about any other system (another input
set) never count for the base system.

**Answers are statements about sets of concrete states**, so answers from different
abstractions (other cells, other relations) combine by union: a state is yes when some
piece says yes, no when some counted piece says no (:meth:`Answers.at`,
:meth:`Answers.on`). A state that one piece calls yes and another no means that one of
the guarantees is wrong (an assumption fails, a member is unsound, or a member answers
about another system than it says); :class:`AnswerConflict` is raised instead of picking
one [elementary: both claims cannot hold together].

:func:`answer_finite` solves a finite abstraction with ddma's fixed points and turns the
result into answers. The fixed points are complete for the finite abstraction against
every controller, not only finite-state ones: for safety, every controller that solves the
game keeps its reachable states in a fixed point of :math:`F_W`, hence in the maximal one
(`tabuada2009verification`, Prop. 6.5 (2), whose proof does not use finiteness of the
controller); for reach-avoid, the states outside the attractor have a strategy of the
opponent that never reaches the target (`gradel2002automata`, Ch. 2, attractors and
determinacy of reachability games; ddma's reach-avoid operator removes the avoid set from
every round [elementary], as in :meth:`ddma.core.FiniteTransitions.reach_avoid`). Together
with Thms. 6.6 and 6.10 (the other direction), a state outside the winning set has no
abstract controller.

The record design (pieces, union, conflict check) is new software design; the transfers
are the cited ones above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..guarantee.guarantees import (
    Citation,
    Guarantee,
    NoController,
    RelationHolds,
    SpecificationSatisfied,
)
from ..relation.goals import Goal, ask_carry_over
from ..relation.relations import CellMembership, Relation

__all__ = [
    "held_system",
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
    "safety": (
        Citation(
            "tabuada2009verification",
            "Thm. 6.6; Prop. 6.5 (2), whose proof holds for any controller (the safety game "
            "is solvable from q iff q lies in the maximal fixed point)",
        ),
    ),
    "reach_avoid": (
        Citation(
            "tabuada2009verification",
            "Thm. 6.10 (a controller from every state of the minimal fixed point; avoid set "
            "removed from every round [elementary])",
        ),
        Citation(
            "gradel2002automata",
            "Ch. 2 (attractor: from outside it the opponent avoids the target for ever, "
            "against any controller)",
        ),
    ),
}

_NEGATIVE = (
    Citation(
        "tabuada2009verification",
        "Prop. 8.7 with the roles swapped, Prop. 6.3 and the paragraph after Prop. 8.7 "
        "(Sec. 8.2): a concrete controller from x gives an abstract one from q(x)",
    ),
)


def held_system(steps: int) -> str:
    """The label of the base system with each input held for ``steps`` base steps
    (``""``, the base system itself, for one step). A yes about such a system counts for
    the base system; any other label is a different system whose answers never do."""
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be a positive integer")
    return "" if steps == 1 else f"held for {steps} base steps"


def _is_held(label: str) -> bool:
    parts = label.split(" ")
    return (
        len(parts) == 5
        and parts[:2] == ["held", "for"]
        and parts[2].isdigit()
        and parts[3:] == ["base", "steps"]
    )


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
    ``source``: the name of the abstraction (family member) that gave it. ``system``: which
    concrete transition system the answer is about (``""``: the base system; e.g. ``"held
    for 2 base steps"``); a no counts only for that system (module docstring)."""

    partition: object
    cells: np.ndarray
    value: int
    guarantee: Guarantee
    source: str = ""
    system: str = ""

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
        Exact for the same partition, for a partition that says which cell of this piece's
        partition holds each of its cells (``partition.parent_cells(other)``, an index per
        cell, -1 for a cell in none, or None when it cannot tell; e.g. a refined grid with
        the same cell rule) and for partitions whose cells are exactly boxes
        (:func:`ddma.core.cell_overlaps`); other pairs raise TypeError."""
        if _same_partition(partition, self.partition):
            return self.cells.copy()
        parent = getattr(partition, "parent_cells", None)
        idx = None if parent is None else parent(self.partition)
        if idx is not None:
            idx = np.asarray(idx, dtype=np.intp).reshape(-1)
            out = np.zeros(partition.n_cells, dtype=bool)
            ok = idx >= 0
            out[ok] = self.cells[idx[ok]]
            return out
        from ..finite_model.multiresolution import cell_overlaps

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

    ``system``: the concrete transition system the answers are about (``""``: the base
    system); pieces that do not apply to it are kept but not counted (:meth:`counted`).

    A state that is yes in one piece and no in another raises :class:`AnswerConflict`.
    """

    def __init__(self, specification: str, pieces=(), system: str = ""):
        self.specification = str(specification)
        self.system = str(system)
        self.pieces = tuple(pieces)
        for p in self.pieces:
            if not isinstance(p, AnswerPiece):
                raise TypeError("pieces must be AnswerPiece records")
            # a proof of a goal answers "yes" to every goal that follows from it; a "no" does not
            follows = p.value == YES and p.guarantee.claim.proves(self.specification)
            if p.specification != self.specification and not follows:
                raise ValueError(
                    f"a piece for {p.specification!r} cannot answer {self.specification!r}"
                )

    def __repr__(self) -> str:
        n_yes = sum(p.value == YES for p in self.pieces)
        return (
            f"Answers({self.specification!r}, {n_yes} yes pieces, "
            f"{len(self.pieces) - n_yes} no pieces)"
        )

    def counted(self) -> tuple:
        """The pieces that count: those about :attr:`system`, and, for answers about the base
        system (``""``), also the yes pieces about a held-input version of it
        (:func:`held_system`: a controller that holds its inputs is a controller of the base
        system). Pieces about any other system never count."""
        return tuple(
            p
            for p in self.pieces
            if p.system == self.system
            or (p.value == YES and self.system == "" and _is_held(p.system))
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
        for p in self.counted():
            (yes if p.value == YES else no)[...] |= p.at(X)
        return self._merge(yes, no, "states")

    def on(self, partition) -> np.ndarray:
        """Per cell of ``partition``: :data:`YES` when the cell lies wholly in the yes cells of
        a single piece, :data:`NO` likewise for a counted no piece, else :data:`UNDECIDED`
        (int8). A cell covered only by the union of several pieces' cells, but by none alone,
        stays undecided here (:meth:`at` gives the per-state answer). Raises
        :class:`AnswerConflict` when a cell is both."""
        n = partition.n_cells
        yes = np.zeros(n, dtype=bool)
        no = np.zeros(n, dtype=bool)
        for p in self.counted():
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
        """The answers of this record and ``others`` together (union of pieces), about this
        record's :attr:`system`. All must be for the same specification."""
        pieces = list(self.pieces)
        for o in others:
            if o.specification != self.specification:
                raise ValueError("answers for different specifications do not combine")
            pieces.extend(o.pieces)
        return Answers(self.specification, pieces, self.system)

    def __or__(self, other) -> Answers:
        return self.combine(other)

    def to_dict(self) -> dict:
        """Plain-data form: specification and, per piece, its value, source, number of
        cells and guarantee."""
        return {
            "type": "answers",
            "specification": self.specification,
            "system": self.system,
            "pieces": [
                {
                    "value": ANSWER_NAMES[p.value],
                    "source": p.source,
                    "system": p.system,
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
            about = (
                f" (about the system {p.system!r}, not counted)" if p not in self.counted() else ""
            )
            lines.append(
                f"  {ANSWER_NAMES[p.value]} on {int(p.cells.sum())} cells of "
                f"{p.source or 'an abstraction'}{about}: {p.guarantee.describe()}"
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


def _solve(finite, specification, safe, target, avoid, backend):
    n = finite.n_states
    if specification == "safety":
        if safe is None:
            raise ValueError("safety needs the mask safe")
        return finite.safety(_mask(safe, n, "safe"), backend=backend)
    if target is None:
        raise ValueError("reach_avoid needs the mask target")
    return finite.reach_avoid(
        _mask(target, n, "target"),
        None if avoid is None else _mask(avoid, n, "avoid"),
        backend=backend,
    )


def _no_conditions(kind, system: str) -> str:
    base = (
        f"for the concrete transition system as modelled ({system or 'the base system'}: "
        "its input set, period or held steps, and its enabled inputs) and its state-feedback "
        "controllers (Tabuada 2009, Ch. 6); the abstraction solved with outer masks (a cell "
        "safe or in the target when some of its states is, avoid when all are); the concrete "
        "output read as the cell (cell membership, Def. 4.19 (2)); runs that leave the "
        "partitioned set count as losing (such inputs are disabled)"
    )
    extra = kind.transfer_conditions
    return base + (f". Relation kind: {extra}" if extra else "")


#: relation kinds whose transfers read one related abstract state per concrete state, so a
#: witness that contains cell membership answers per cell (Saoud et al. 2026, Thm. 1)
_ORDER_KINDS = frozenset({"upper_alternating_simulation"})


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
    outer=None,
    name: str = "",
    system: str = "",
    backend: str = "auto",
):
    """Solve a finite abstraction and give its answers for the concrete system.

    ``finite``: the abstraction's transitions (:class:`~ddma.core.FiniteTransitions`, any
    form), whose states are the cells of ``partition``. ``abstraction`` (an
    :class:`~ddma.core.Abstraction` record) or ``relation`` with ``guarantee`` (its
    :class:`~ddma.core.RelationHolds` guarantee) say how the abstraction is related to the
    concrete system; the relation's witness must be cell membership in ``partition``
    (:class:`~ddma.core.CellMembership`), or contain it (a witness with
    ``includes_membership``, such as the order relations
    :class:`~ddma.core.CornerOrder` of the sparse abstractions of Saoud et al. 2026:
    every state is related to its own cell, which is all the answers use [elementary]);
    other witnesses are refused for now. ``system``:
    which concrete transition system the answers are about (``""`` the base system; see
    the module docstring).

    ``specification`` ``"safety"`` (mask ``safe``) or ``"reach_avoid"`` (masks ``target``,
    optional ``avoid``): masks on the cells of ``partition``, i.e. the *abstract*
    specification, built from the concrete sets as follows (for a relation with precision
    :math:`\\varepsilon > 0` the caller also tightens them):

    - **inner masks** for an abstraction that answers yes: a cell is safe (in the target)
      when *all* its states are, and in ``avoid`` when *some* state is;
    - **outer masks** for an abstraction that answers no: a cell is safe (in the target)
      when *some* state is, and in ``avoid`` when *all* its states are. Every cell a
      concrete run visits is then safe (a target cell, not an avoid cell) whenever the
      concrete state is, so a concrete win gives an abstract win [elementary] and losing
      the abstract game still means losing the concrete one.

    The masks given are read in the direction the relation answers. A two-sided relation
    answers both, so it needs the inner masks as ``safe``/``target``/``avoid`` and the
    outer masks as ``outer`` (a dict with the same keys); pass the same masks twice when
    the concrete sets are unions of cells. Mixing them up gives wrong no answers.

    Returns ``(answers, result)``: the :class:`Answers` and the solver's result
    (:class:`~ddma.core.SafetyResult` or :class:`~ddma.core.ReachResult`; for a two-sided
    relation the one of the yes direction).

    - When the relation transfers ``"control"``, the winning cells are **yes**.
    - When it transfers ``"negative"`` and is exact, the cells outside the winning set are
      **no**: no abstract controller exists from them (the fixed points are complete,
      module docstring) and so none for the concrete system from any state of those cells
      (Tabuada 2009, Prop. 8.7 with the roles swapped, Prop. 6.3), under the conditions
      recorded in the claim (:class:`~ddma.core.NoController`).
    - Every other cell is undecided.
    """
    if specification not in SPECS:
        raise ValueError(f"specification must be one of {SPECS}")
    relation, guarantee = _relation_guarantee(abstraction, relation, guarantee)
    w = relation.witness
    # a witness that only contains membership is enough where the transfer is existential
    # (one related abstract state per concrete state: Saoud et al. 2026, Thm. 1), not for
    # kinds that need every related cell (feedback refinement: R(x) inside the domain)
    wider = bool(getattr(w, "includes_membership", False)) and relation.kind in _ORDER_KINDS
    member = isinstance(w, CellMembership) or wider
    if not member or not _same_partition(getattr(w, "partition", None), partition):
        raise ValueError(
            "answer_finite needs a relation whose witness is cell membership in the given "
            "partition (CellMembership(partition)) or, for an upper alternating simulation, "
            "contains it (a witness with includes_membership, such as "
            "CornerOrder(partition, ...)); other witnesses are not supported yet"
        )
    n = finite.n_states
    if partition.n_cells != n:
        raise ValueError("the partition needs one cell per abstract state")
    t = relation.transfers
    gives_yes = "control" in t
    gives_no = "negative" in t and relation.precision.exact
    if gives_yes and gives_no and outer is None:
        raise ValueError(
            "this relation answers yes and no, which need different masks: pass the outer "
            "masks as outer={...} (the same masks if the concrete sets are unions of cells)"
        )
    if outer is not None and not (gives_yes and gives_no):
        raise ValueError("outer masks are only for relations that answer both yes and no")
    goal = Goal(specification, lower_closed=relation.kind in _ORDER_KINDS)
    if gives_yes:
        ask_carry_over(goal, relation)
    if gives_no:
        ask_carry_over(goal, relation, "negative")
    res = _solve(finite, specification, safe, target, avoid, backend)
    kind = relation.kind_record
    pieces = []
    if gives_yes:
        note = "winning cells of the abstraction; its controller refines to the concrete system"
        if not relation.precision.exact:
            note += " for the specification as the caller tightened it by the relation's precision"
        g = Guarantee(
            SpecificationSatisfied(specification),
            sources=tuple(kind.sources) + _SOLVED[specification][:1],
            depends_on=(guarantee,),
            note=note,
            results=kind.results,
        )
        pieces.append(AnswerPiece(partition, res.winning, YES, g, name, system))
    if gives_no:
        won = res.winning
        if gives_yes:
            o = dict(outer)
            won = _solve(
                finite, specification, o.get("safe"), o.get("target"), o.get("avoid"), backend
            ).winning
        g = Guarantee(
            NoController(specification, _no_conditions(kind, system)),
            sources=tuple(kind.sources) + _NEGATIVE + _SOLVED[specification],
            depends_on=(guarantee,),
            note="cells the abstraction loses with the outer masks: no abstract controller "
            "from them (the fixed points are complete) and the negative answer transfers "
            "(concrete system on the left of an exact relation)",
            results=kind.results,
        )
        pieces.append(AnswerPiece(partition, ~np.asarray(won, bool), NO, g, name, system))
    return Answers(specification, pieces, system), res
