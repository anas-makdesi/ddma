"""Sets that are never left: the common view of certificates (R-0295, item 11).

A certificate is first a set, of states or of pairs of states, that no run has to leave. ddma has
four ways to describe one:

- a function :math:`V` with a level, :math:`\\{V \\le \\ell\\}` (a :class:`~ddma.core.Certificate`);
- the relation of an :class:`~ddma.core.Abstraction`, a set of pairs;
- a set of cells of a finite model, for example the result of a safety game;
- any of these again as the function that is 0 on the set and 1 outside, with level 0.

:func:`invariant_set` reads the first three as an :class:`InvariantSet`: who is in, what is proven
and in which order the choices of a step are made. It computes nothing new, and the results it
reads are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import singledispatch
from typing import Any

import numpy as np

from ..finite_model.finite import as_finite
from ..guarantee.abstractions import Abstraction
from ..guarantee.guarantees import Citation, Guarantee, RelationHolds, SpecificationSatisfied
from ..relation.goals import ask_carry_over
from .certificates import Certificate, SublevelWitness

__all__ = ["CellSet", "InvariantSet", "invariant_set"]

RESULT = "R-0295"
TAB = "tabuada2009verification"

#: The choices of one step for a pair, in their order, per relation kind and left side.
_PAIR_ORDER = {
    ("simulation", "concrete"): (
        ("every", "concrete input"),
        ("every", "concrete successor"),
        ("some", "abstract input"),
        ("some", "abstract successor"),
    ),
    ("alternating_simulation", "abstract"): (
        ("every", "abstract input"),
        ("some", "concrete input"),
        ("every", "concrete successor"),
        ("some", "abstract successor"),
    ),
}


def _swap(order: tuple) -> tuple:
    names = {"concrete": "abstract", "abstract": "concrete"}
    return tuple((q, names[c.split()[0]] + " " + c.split()[1]) for q, c in order)


_PAIR_ORDER[("simulation", "abstract")] = _swap(_PAIR_ORDER[("simulation", "concrete")])
_PAIR_ORDER[("alternating_simulation", "concrete")] = _swap(
    _PAIR_ORDER[("alternating_simulation", "abstract")]
)
# the concrete input is the abstract one, and even every related successor is allowed
_PAIR_ORDER[("feedback_refinement", "concrete")] = _PAIR_ORDER[
    ("alternating_simulation", "abstract")
]
#: Where the cells of the abstract system say something about the concrete one: whether its inputs
#: can be chosen, and the definition used.
_CELLS = {
    ("simulation", "concrete"): (False, Citation(TAB, "Def. 4.7, 9.2")),
    ("alternating_simulation", "abstract"): (True, Citation(TAB, "Def. 4.19, 9.6, Sec. 6.2")),
    ("feedback_refinement", "concrete"): (True, Citation("reissig2017feedback", "Def. V.2")),
}


@dataclass(frozen=True, eq=False)
class InvariantSet:
    """A set that is never left, when the choices of each step are made in the given order.

    ``of``: ``"states"`` or ``"pairs"`` (concrete, abstract). ``members``: the set, an object with
    ``contains``. ``order``: the choices of one step, first to last, as pairs of a quantifier
    (``"every"`` or ``"some"``) and a choice, for example ``(("every", "abstract input"), ("some",
    "concrete input"), ("every", "concrete successor"), ("some", "abstract successor"))``: whoever
    makes the ``"some"`` choices can stay in the set, whatever the others do. ``guarantee``: what is
    proven, with its assumptions. For a set of states it is a safety guarantee, for a set of pairs
    that the relation holds. ``source``: the object that was read."""

    of: str
    members: Any
    order: tuple
    guarantee: Guarantee
    source: Any = None

    def contains(self, x, x_abstract=None) -> bool:
        """Whether one state, or one pair of states, is in the set."""
        if (self.of == "pairs") != (x_abstract is not None):
            raise TypeError("a set of pairs takes two states, a set of states takes one")
        inside = self.members.contains
        return bool(inside(x) if x_abstract is None else inside(x, x_abstract))

    def value(self, x, x_abstract=None) -> float:
        """The function that is 0 on the set and 1 outside. With level 0 it satisfies the
        inequality of :func:`~ddma.core.barrier_decrease`, in the order of choices of the set."""
        return 0.0 if self.contains(x, x_abstract) else 1.0

    def in_words(self) -> str:
        """The order of choices as a sentence."""
        return "for " + ", ".join(f"{q} {c}" for q, c in self.order) + ": in the set again"

    def to_dict(self) -> dict:
        """Plain-data form."""
        members = self.members.to_dict() if hasattr(self.members, "to_dict") else None
        return {
            "type": "invariant_set",
            "of": self.of,
            "members": members,
            "order": [list(a) for a in self.order],
            "guarantee": self.guarantee.to_dict(),
        }


@dataclass(frozen=True, eq=False)
class CellSet:
    """The states related to a cell of ``mask`` (one flag per state of the finite model)."""

    witness: Any
    mask: np.ndarray

    def contains(self, x) -> bool:
        """Whether ``x`` is related to one of the cells."""
        return any(self.witness.contains(x, int(q)) for q in self._candidates(x))

    def _candidates(self, x):
        related = getattr(self.witness, "related", None)
        if related is not None:
            q = np.asarray(related(x)).reshape(-1)
            return q[self.mask[q]]
        return np.flatnonzero(self.mask)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "cell_set", "cells": np.flatnonzero(self.mask).tolist()}


class _LevelSet:
    """The states of a certificate up to a level."""

    def __init__(self, certificate, level):
        self.certificate, self.level = certificate, level

    def contains(self, x) -> bool:
        return self.certificate.contains(np.asarray(x, float).reshape(-1), self.level)

    def to_dict(self) -> dict:
        return {"type": "level_set", "level": float(self.level)}


@singledispatch
def invariant_set(source, **options) -> InvariantSet:
    """The set that ``source`` proves is never left, as an :class:`InvariantSet`.

    - A :class:`~ddma.core.Certificate`: the states, or the pairs, with :math:`V \\le` ``level``
      (default the level of its inequality).
    - An :class:`~ddma.core.Abstraction` with a simulation relation (also approximate or
      alternating) or a feedback refinement relation: the related pairs. The outputs of a pair also
      have to agree, up to the precision; this plays the part of a safe set, and is a condition of
      the relation itself.
    - The same with ``cells``, a mask over the states of its finite model: the concrete states
      related to one of these cells. The cells are checked first: each needs an input whose
      successors are all among the cells (all inputs, if the relation is a simulation with the
      concrete system on the left, because then the inputs are not chosen).

    Relations that hold only for most states or with a probability are refused: their pairs can be
    left."""
    raise TypeError(f"no set that is never left is known for a {type(source).__name__}")


@invariant_set.register
def _of_certificate(source: Certificate, level: float | None = None) -> InvariantSet:
    p = source.problem
    if p.is_pair:
        abstraction = source.as_abstraction(level)
        level = abstraction.relation.witness.level
        concrete_answers = p.system.answers == "concrete"
        free, answer = ("abstract", "concrete") if concrete_answers else ("concrete", "abstract")
        order = (
            ("every", f"{free} input"),
            ("some", f"{answer} input"),
            ("every", "concrete successor"),
            ("every", "abstract successor"),
        )
        members = SublevelWitness(p.V, level, p.domain, 0.0)
        return InvariantSet("pairs", members, order, abstraction.guarantee, source)
    g = source.safety(level=level)
    level = p.numbers.level if level is None else float(level)
    who = "every" if p.controller is None else "some"
    order = ((who, "input"), ("every", "successor"))
    return InvariantSet("states", _LevelSet(source, level), order, g, source)


@invariant_set.register
def _of_abstraction(source: Abstraction, cells=None) -> InvariantSet:
    r = source.relation
    if r is None:
        raise TypeError("the abstraction reports no relation")
    order = _PAIR_ORDER.get((r.kind, r.left))
    if order is None:
        raise TypeError(
            f"a relation of kind {r.kind!r} is not read as a set that is never left: only "
            f"{sorted({k for k, _ in _PAIR_ORDER})} are so far"
        )
    if r.witness is None:
        raise TypeError("the relation has no witness, so its pairs are not known")
    holds = next(
        g for g in source.guarantees if isinstance(g.claim, RelationHolds) and g.claim.relation is r
    )
    if cells is None:
        return InvariantSet("pairs", r.witness, order, holds, source)
    if (r.kind, r.left) not in _CELLS:
        raise TypeError("a safe set of cells says nothing about the concrete system in this "
                        "direction of the relation")  # fmt: skip
    model = as_finite(source.abstract)
    mask = np.array(cells, bool).reshape(-1)
    if mask.size != model.n_states:
        raise ValueError(f"cells needs one flag per state of the finite model ({model.n_states})")
    if not mask.any():
        raise ValueError("no cell is marked")
    good = np.asarray(model.all_in(mask), bool)
    chosen, definition = _CELLS[r.kind, r.left]
    ask_carry_over("safety", source, "control" if chosen else "verification")
    # an input that is not enabled leads out of the region of the model: no reason to call it safe
    stays = good.any(axis=1) if chosen else good.all(axis=1)
    if not np.all(stays[mask]):
        q = int(np.flatnonzero(mask & ~stays)[0])
        why = "every input" if chosen else "some input"
        raise ValueError(f"the cells can be left: from cell {q} {why} may lead outside")
    g = Guarantee(
        SpecificationSatisfied("safety"),
        sources=(definition,),
        results=(RESULT,),
        depends_on=(holds,),
        time_scope=source.time_scope,
        note=f"from every state related to one of {int(mask.sum())} cells",
    )
    order = (("some" if chosen else "every", "input"), ("every", "successor"))
    return InvariantSet("states", CellSet(r.witness, mask), order, g, source)
