"""Temporal specifications over named sets (roadmap MS.1).

A specification is a set of allowed runs (`reissig2017feedback`, Def. VI.1); ddma writes one
as an LTL formula or as an automaton whose propositions are *named sets*: proposition ``a``
holds at a state that lies in the set named ``a``. The record checks that every proposition
names a set, gives the negation normal form and its literals, and labels the cells of a
partition conservatively (:func:`~ddma.core.label_cells`). Solving games on the product with
an abstraction is roadmap MS.2.

The two specifications ddma solves today are written as formulas by
:meth:`TemporalSpecification.safety` (``G safe``) and
:meth:`TemporalSpecification.reach_avoid` (``!avoid U (target & !avoid)``); their literals
label exactly the cells that :func:`ddma.safety` and :func:`ddma.reach_avoid` are given
today (``cells_inside`` of the safe and target sets, the complement of ``cells_meeting`` of
the obstacles), so writing them as specifications changes no result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .automata import Automaton, read_hoa
from .labels import CellLabels, label_cells
from .ltl import Formula, parse_ltl

__all__ = ["TemporalSpecification"]


@dataclass(frozen=True)
class TemporalSpecification:
    """A specification over named sets, given by an LTL formula, an automaton, or both.

    ``propositions``: name -> set (any set that :func:`~ddma.core.box_tests` accepts, to
    label cells). ``formula``: a :class:`~ddma.core.Formula` or text in Spot's syntax
    (:func:`~ddma.core.parse_ltl`). ``automaton``: an :class:`~ddma.core.Automaton`, HOA
    text, or a path to an HOA file; when both are given the automaton should be a
    translation of the formula (recorded, not checked: the translation is roadmap MS.4).
    Every proposition of the formula and of the automaton must name a set. ``name`` and
    ``description`` are free text.
    """

    propositions: Mapping[str, Any]
    formula: Formula | None = None
    automaton: Automaton | None = None
    name: str = ""
    description: str = ""

    def __post_init__(self):
        props = MappingProxyType(dict(self.propositions))
        object.__setattr__(self, "propositions", props)
        f = self.formula
        if isinstance(f, str):
            f = parse_ltl(f)
        if f is not None and not isinstance(f, Formula):
            raise TypeError("formula must be a Formula or a string")
        object.__setattr__(self, "formula", f)
        a = self.automaton
        if a is not None and not isinstance(a, Automaton):
            a = read_hoa(a)
        object.__setattr__(self, "automaton", a)
        if f is None and a is None:
            raise ValueError("a specification needs a formula or an automaton")
        missing = sorted(self.atoms() - set(props))
        if missing:
            raise ValueError(f"propositions without a named set: {missing}")

    # ------------------------------------------------------------------ named shortcuts
    @classmethod
    def safety(cls, safe, name: str = "safe") -> TemporalSpecification:
        """Stay in ``safe`` forever: ``G safe`` (the safety problem of
        `tabuada2009verification`, Def. 6.4, solved by :func:`ddma.safety`)."""
        return cls({name: safe}, Formula.make("G", Formula.ap(name)), name="safety")

    @classmethod
    def reach_avoid(cls, target, avoid) -> TemporalSpecification:
        """Reach ``target`` without touching ``avoid`` on the way, the target cell
        included: ``!avoid U (target & !avoid)`` (ddma's formula for the problem
        :func:`ddma.reach_avoid` solves; a run that stops at the target counts, since a finite
        run satisfies a formula when it is a good prefix of it: see the Specifications
        page)."""
        return cls(
            {"target": target, "avoid": avoid},
            "!avoid U (target & !avoid)",
            name="reach_avoid",
        )

    # ------------------------------------------------------------------ queries
    def atoms(self) -> frozenset[str]:
        """Propositions used by the formula and the automaton."""
        out: frozenset[str] = frozenset()
        if self.formula is not None:
            out |= self.formula.atoms()
        if self.automaton is not None:
            out |= frozenset(self.automaton.aps)
        return out

    def nnf(self) -> Formula:
        """The formula in negation normal form (:meth:`Formula.nnf`)."""
        if self.formula is None:
            raise ValueError("this specification has no formula")
        return self.formula.nnf()

    def literals(self) -> frozenset[str]:
        """The literals of the negation normal form (``"a"``, ``"!a"``): the propositions
        an abstraction is labelled with."""
        return self.nnf().literals()

    def labels(self, partition) -> CellLabels:
        """Conservative labels of the cells of ``partition`` by the propositions the
        specification uses (:func:`~ddma.core.label_cells`), in sorted order."""
        return label_cells(partition, self.propositions, sorted(self.atoms()))

    def to_dict(self) -> dict:
        """Plain-data form: names, the formula text and its NNF, the automaton, and the
        sets (their ``to_dict`` where they have one)."""
        sets = {
            k: (v.to_dict() if hasattr(v, "to_dict") else repr(v))
            for k, v in self.propositions.items()
        }
        return {
            "name": self.name,
            "description": self.description,
            "formula": None if self.formula is None else self.formula.to_spot(),
            "nnf": None if self.formula is None else self.formula.nnf().to_spot(),
            "automaton": None if self.automaton is None else self.automaton.to_dict(),
            "propositions": sets,
        }
