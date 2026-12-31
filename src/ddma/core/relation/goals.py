r"""Which goals hold on the real system (roadmap MS.3).

A goal checked or enforced on an abstraction says something about the real system only if the
relation between the two keeps what the goal speaks of. For a level crossing modelled by its
clock regions, "the gate closes before the train arrives" speaks of the order of events, which
the relation keeps; "the gate closes within 5 minutes" speaks of durations, which it does not.

**Goals need, relations keep.** A goal *needs* a set of features (:func:`goal_needs`): the
order in which things happen, the number of steps, durations, inputs, and so on; the open list
is :func:`goal_features`. A relation kind states, per side and per transfer, the features it
*keeps* (:attr:`ddma.core.RelationKind.goals`, the table ``relation_kinds.json``).
:func:`carry_over` compares the two and returns a :class:`CarryOver`: yes with the conditions
and the margin, or no with the reasons. :func:`require_carry_over` raises :class:`GoalRefused`
instead of a no. A kind that states nothing about goals carries none, so a new kind cannot lead
to a claim nobody has justified. "No" means that ddma knows no result by which the goal carries
over; it does not mean that the real system misses the goal.

**Sources of the table.** If every run of one system has a run of the other with the same
outputs, every goal about single runs goes from the second to the first ([baier2008principles],
Thm. 3.15); a simulation gives such runs ([tabuada2009verification], Prop. 4.9; for runs that
stop, only what must never happen carries over, [baier2008principles], Thm. 7.67). A
simulation also keeps formulas over the tree of all runs with "for all runs" only (Thm. 7.76), and
a bisimulation those with "for some run" (Thm. 7.20). Controllers go through an alternating
simulation ([tabuada2009verification], Prop. 8.7) and, for every goal with an associated
abstract goal, inputs included, through a feedback refinement relation
([reissig2017feedback], Def. VI.2, Thm. VI.3). Order-based relations carry over lower-closed goals
([saoud2026complete], Thm. 1, Prop. 4). Regions of clocks keep the order of events
([alur1994theory], Def. 4.10, Lemma 4.13).

**Durations.** A relation compares moves. If both systems take one move per sampling period
:math:`\tau`, the same for both, the :math:`k`-th states of two related runs belong to the same
time :math:`k\tau`, so a goal "within :math:`T`" is the goal "within
:math:`\lfloor T/\tau \rfloor` moves" [elementary]. Between two systems in
continuous time that a kind compares at the same times (simulation functions), durations stay as
they are.

**The negative answer.** "No controller of the abstraction meets the goal, so none of the real
system does" is another question than whether the goal carries over, and has to be asked for by
name (``transfer="negative"``).

**Goals with a probability.** Between random systems a goal is met with a probability, not for
certain. What then carries over are bounds: if a controller of the abstraction meets the goal with
probability at least :math:`p`, the refined one meets it with probability at least :math:`p -
\gamma`, where :math:`\gamma` (:attr:`CarryOver.error`) comes from the relation (R-0096;
[haesaert2017verification], Thm. 3; [julius2009approximations], Thm. 7). The transfer is then
``"control_with_probability"`` or ``"verification_with_probability"``, never ``"control"``.
Some relations need a goal that is decided after a known number of moves (:attr:`Goal.horizon`):
with an error of 0.01 per step, 100 steps can cost 0.63, and without a limit nothing is left.

**Solvers ask first.** The solvers of ddma that read an abstraction call
:func:`ask_carry_over` before they solve and refuse a goal that is not known to carry over;
``model_only=True`` solves for the abstraction alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from ..certificate.supermartingale import LargestOutput
from ..goal.automata import Automaton
from ..goal.ltl import Formula, parse_ltl
from ..goal.specifications import TemporalSpecification
from ..goal.timed_goals import DeadlineTooShort, TimedFormula
from ..guarantee.abstractions import Abstraction
from ..guarantee.guarantees import (
    REACHED_AND_KNOWN,
    Assumption,
    ChainTransfer,
    Citation,
    Guarantee,
    SpecificationSatisfied,
)
from ..system.timedomain import ContinuousTime, DiscreteTime, TimeScope
from .delays import _DOWN, TimedError, TimedOutputs, _exact, _sum
from .metrics import PerStep
from .relations import (
    _WITH_CLOCK,
    AtStep,
    Distance,
    Equal,
    OrderedOutputs,
    OutputInclusion,
    Precision,
    Relation,
    RelationError,
)

__all__ = [
    "CarryOver",
    "Goal",
    "GoalFeature",
    "GoalRefused",
    "NAMED_GOALS",
    "ask_carry_over",
    "carry_over",
    "cell_controller_guarantee",
    "goal_features",
    "goal_needs",
    "register_goal_feature",
    "require_carry_over",
    "tree_goal_needs",
]

#: goals ddma solves under a name; all speak of the order of visits to sets of states
NAMED_GOALS = ("safety", "reach_avoid", REACHED_AND_KNOWN, "generalized_buchi")


class GoalRefused(RelationError):
    """The goal does not carry over from the abstraction to the real system. ``answer`` is the
    :class:`CarryOver` with the reasons."""

    def __init__(self, answer: CarryOver, hint: str = ""):
        super().__init__("; ".join(x for x in (answer.describe(), hint) if x))
        self.answer = answer


# ------------------------------------------------------------------------------- features


@dataclass(frozen=True)
class GoalFeature:
    """Something a goal can speak of.

    ``name``; ``meaning``: what a goal that needs it says, with an example; ``refusal``: the
    end of the sentence "the relation ..." when the relation does not keep it; ``rule``: None, or
    ``rule(features, relation, abstraction) -> (kept, reason)``, which decides for the relation
    and the abstraction at hand; ``features`` are those the kind keeps by the table,
    ``abstraction`` is None when only a relation was given, and an empty ``reason`` means
    ``refusal``."""

    name: str
    meaning: str
    refusal: str
    rule: Callable | None = field(default=None, compare=False)


_FEATURES: dict[str, GoalFeature] = {}


def register_goal_feature(feature: GoalFeature, *, replace: bool = False) -> GoalFeature:
    """Add a feature to the open list. No relation kind keeps it until its ``goals`` say so, so
    goals that need it are refused everywhere at first."""
    if not feature.name.isidentifier():
        raise ValueError("a feature name must be an identifier")
    if feature.name in _FEATURES and not replace:
        raise ValueError(f"goal feature {feature.name!r} is already registered")
    _FEATURES[feature.name] = feature
    return feature


def goal_features() -> MappingProxyType:
    """The registered features by name (read-only view)."""
    return MappingProxyType(_FEATURES)


def _fixed_period(abstraction) -> float | None:
    """The sampling period when both systems take one move per period of one known length."""
    if abstraction is None:
        return None
    times = [getattr(s, "time", None) for s in (abstraction.concrete, abstraction.abstract)]
    if any(not isinstance(t, DiscreteTime) or t.durations is not None for t in times):
        return None
    a, b = (t.period for t in times)
    return a if a is not None and a == b else None


def _continuous(abstraction, how=all) -> bool:
    """Whether both systems (``how=any``: one of them) are known to be in continuous time."""
    if abstraction is None:
        return False
    systems = (abstraction.concrete, abstraction.abstract)
    return how(isinstance(getattr(s, "time", None), ContinuousTime) for s in systems)


def _steps_rule(features, relation, abstraction):
    if "steps" in features and _continuous(abstraction, any):
        return False, "is between systems in continuous time, where no move is the next one"
    return "steps" in features, ""


def _delay(relation):
    """The :class:`~ddma.core.TimeTolerance` of a relation between systems with a clock."""
    e = relation.precision.epsilon
    return e.time if isinstance(e, TimedError) else None


def _time_rule(features, relation, abstraction):
    if _delay(relation) is not None:  # the clock is part of the outputs that are compared
        return "steps" in features, ""
    if ("time" in features and _continuous(abstraction)) or (
        "steps" in features and _fixed_period(abstraction) is not None
    ):
        return True, ""
    return False, (
        "does not compare how long the moves take, and the two systems are not known to take one "
        "move per sampling period of the same known length"
    )


def _between_rule(features, relation, abstraction):
    if "between" not in features:
        return False, ""
    if _delay(relation) is not None:
        return False, "compares the systems at their moves only"
    scope = None if abstraction is None else abstraction.time_scope
    if scope is None or scope.kind != "all_times":
        return False, "is not known to hold at all times: " + (
            "give the abstraction, which says where in time it holds"
            if abstraction is None
            else "no time is stated"
            if scope is None
            else f"it holds {scope.describe()}"
        )
    return True, ""


def _inputs_rule(features, relation, abstraction):
    kept = "inputs" in features
    if kept and not getattr(relation.interface, "inputs_follow_abstract_input", True):
        return False, (
            "answers an abstract input with an input that the abstract input does not name, so "
            "what the goal says about inputs cannot be read on the abstraction"
        )
    return kept, ""


def _direction_rule(features, relation, abstraction):
    return "any_direction" in features and not _outputs(relation).ordered, ""


def _some_run_rule(features, relation, abstraction):
    out = _outputs(relation)
    equal = not (out.close or out.ordered or out.sets)
    return "some_run" in features and relation.two_sided and equal, ""


def _probability_rule(features, relation, abstraction):
    if "probability" in features and relation.precision.delta != 0:
        return False, (
            "has an error per step, and a bound on a probability inside the goal is known to "
            "carry over only without one"
        )
    return "probability" in features, ""


@dataclass(frozen=True)
class _Outputs:
    """How the outputs of related states compare: ``close`` (not always equal), ``ordered``
    (compared in one direction), ``sets`` (an abstract output is a set of real ones),
    ``counted`` (as long as a step counter runs)."""

    close: bool
    ordered: bool
    sets: bool
    counted: bool


def _outputs(relation) -> _Outputs:
    m, eps = relation.output_match, relation.precision.epsilon
    counted = isinstance(m, AtStep) or isinstance(eps, PerStep)
    if isinstance(m, AtStep):
        m = m.inner
    if isinstance(m, TimedOutputs) and isinstance(eps, TimedError):
        m, eps = m.inner, eps.value
    exact = Precision(eps).exact
    ordered, sets = isinstance(m, OrderedOutputs), isinstance(m, OutputInclusion)
    if m is None or isinstance(m, Equal) or ordered or sets:
        close = not exact
    elif isinstance(m, Distance):  # distance 0 means equal only if the distance separates
        close = not (exact and m.metric.separating)
    else:
        close = True
    return _Outputs(close, ordered, sets, counted)


for _f in (
    GoalFeature(
        "order",
        "which sets the outputs lie in, move by move and in their order ('close the gate before "
        "the train arrives', 'visit A and B again and again')",
        "does not bound the outputs at single instants",
    ),
    GoalFeature(
        "steps",
        "the number of moves ('in the next step', 'within 3 steps')",
        "does not compare the number of moves",
        _steps_rule,
    ),
    GoalFeature(
        "time",
        "durations ('within 5 minutes')",
        "does not compare how long the moves take",
        _time_rule,
    ),
    GoalFeature(
        "between",
        "the times between two sampling instants ('at no time outside the lane')",
        "says nothing about the times between two moves",
        _between_rule,
    ),
    GoalFeature(
        "inputs",
        "the inputs applied, or the events ('never brake twice in a row')",
        "does not say that related moves have the same input",
        _inputs_rule,
    ),
    GoalFeature(
        "any_direction",
        "sets that are not closed downwards in the order of the outputs ('stay above 2')",
        "compares outputs in one direction of an order, so it carries over only goals that stay "
        "true when outputs get smaller (lower-closed goals)",
        _direction_rule,
    ),
    GoalFeature(
        "every_run",
        "every run, for certain, not most runs or runs with some probability",
        "bounds a probability or speaks of most states, so it gives no goal for certain (the "
        "guarantees of ddma for random systems and for most states state what it gives)",
    ),
    GoalFeature(
        "all_branches",
        "the tree of runs, with 'for all runs' inside the goal ('on every run, a state is reached "
        "from which every run avoids B')",
        "is known to keep goals about single runs only, not about the tree of runs",
    ),
    GoalFeature(
        "some_run",
        "the existence of a run ('from everywhere the machine can be reset')",
        "is not known to give the real system each run of the abstraction (an exact bisimulation "
        "does)",
        _some_run_rule,
    ),
    GoalFeature(
        "knowing",
        "that the controller can tell when the target was reached ('drop the parcel at the door')",
        "is not known to give the controller of the real system what the controller of the "
        "abstraction sees",
    ),
    GoalFeature(
        "margin",
        "the outputs of the two systems, which here are only close to each other",
        "is known to carry this over only when related outputs are equal",
    ),
    GoalFeature(
        "probability",
        "a bound on a probability inside the goal ('reach a state from which the gate closes with "
        "probability at least 0.9')",
        "is not known to keep a bound on a probability inside the goal",
        _probability_rule,
    ),
):
    register_goal_feature(_f)


# ---------------------------------------------------------------------------------- goals


@dataclass(frozen=True)
class Goal:
    """A goal with what its formula does not say.

    ``specification``: a :class:`~ddma.core.TemporalSpecification`, an LTL formula (record or
    text), an :class:`~ddma.core.Automaton`, a CTL or CTL* formula, a timed automaton, any object
    with ``goal_needs()``, or a name in :data:`NAMED_GOALS`. ``within``: the goal must be met
    within this time, in the time unit of the system. ``at_all_times``: the goal speaks of
    every time, not of the sampling instants only. ``lower_closed``: declares that a run stays in
    the goal when its outputs get smaller (Saoud et al. 2026, lower-closed specifications); it
    is not checked and becomes a condition of the answer. ``horizon``: the goal is decided by the
    first ``horizon`` moves of a run (declared, not checked: also a condition)."""

    specification: Any
    within: float | None = None
    at_all_times: bool = False
    lower_closed: bool = False
    horizon: int | None = None

    def __post_init__(self):
        if self.within is not None and not (0 < self.within < math.inf):
            raise ValueError("within must be a positive finite time")
        if self.horizon is not None and (self.horizon != int(self.horizon) or self.horizon < 0):
            raise ValueError("horizon must be a number of moves")
        _needs_of(self.specification)  # refuses what is no goal
        if self.horizon is not None and self.horizon < _next_depth(self.specification):
            raise ValueError("the goal looks further ahead (next, X) than the horizon")

    def goal_needs(self) -> frozenset:
        """The features the goal needs."""
        out = set(_needs_of(self.specification))
        if self.within is not None:
            out.add("time")
        if self.at_all_times:
            out.add("between")
        if self.lower_closed:
            out.discard("any_direction")
        return frozenset(out)

    def describe(self) -> str:
        """The goal in a few words."""
        s = self.specification
        if isinstance(s, TemporalSpecification):
            s = s.name or s.formula or s.automaton
        text = s if isinstance(s, str) else getattr(s, "name", "") or str(s)
        if isinstance(s, Automaton):
            text = f"automaton over {', '.join(s.aps)}" if s.aps else "automaton"
        elif len(text) > 80 and not isinstance(s, TimedFormula):  # its limits are never dropped
            text = type(s).__name__
        if self.within is not None:
            text += f", within {self.within:.15g} units of time"
        if self.horizon is not None:
            text += f", on the first {self.horizon} moves only"
        return text + (", at all times" if self.at_all_times else "")


_LINEAR = frozenset({"order", "any_direction", "every_run"})


def _uses_next(f: Formula) -> bool:
    return f.op == "X" or any(_uses_next(a) for a in f.args)


def _next_depth(s) -> int:
    """How many moves an LTL formula looks ahead with ``X`` (0 for goals of another form)."""
    if isinstance(s, TemporalSpecification):
        s = s.formula
    if isinstance(s, str) and s not in NAMED_GOALS:
        s = parse_ltl(s)
    if not isinstance(s, Formula):
        return 0
    return (s.op == "X") + max((_next_depth(a) for a in s.args), default=0)


def _needs_of(s) -> frozenset:
    if hasattr(s, "goal_needs"):
        out = frozenset(s.goal_needs())
        unknown = sorted(out - set(_FEATURES))
        if unknown:
            raise ValueError(f"unknown goal features {unknown} (register_goal_feature adds one)")
        return out
    if isinstance(s, TemporalSpecification):
        return _needs_of(s.formula if s.formula is not None else s.automaton)
    if isinstance(s, str):
        if s in NAMED_GOALS:
            return _LINEAR | {"knowing"} if s == REACHED_AND_KNOWN else _LINEAR
        s = parse_ltl(s)
    if isinstance(s, Formula):
        return _LINEAR | {"steps"} if _uses_next(s) else _LINEAR
    if isinstance(s, Automaton):  # reads one letter per move
        return _LINEAR | {"steps"}
    raise TypeError(f"{type(s).__name__} is no goal: give a specification or a goal_needs() method")


def _names(specification) -> set | None:
    """The names a goal uses, None for a goal known by its name only."""
    s = specification
    if isinstance(s, str):
        if s in NAMED_GOALS:
            return None
        s = parse_ltl(s)
    names, found = set(), False
    for attribute in ("atoms", "aps", "propositions", "events"):
        v = getattr(s, attribute, None)
        if v is not None:
            names |= set(v() if callable(v) else v)
            found = True
    return names if found else None


def goal_needs(goal, inputs=()) -> frozenset:
    """The features ``goal`` needs (a :class:`Goal` or anything it accepts as specification).
    ``inputs``: names of the propositions that speak of inputs; if there is one, the goal needs
    ``"inputs"``. A name the goal does not use is an error. Every goal needs ``"every_run"``.

    An automaton reads one letter per move, so it needs ``"steps"``; an LTL formula needs it only
    with the next operator ``X``, since without it a formula does not count moves."""
    goal = goal if isinstance(goal, Goal) else Goal(goal)
    if isinstance(inputs, str):
        raise TypeError("inputs must be a collection of names, not one string")
    inputs = set(inputs or ())
    unknown = inputs - (_names(goal.specification) or set())
    if unknown:
        raise ValueError(f"the goal does not use the inputs {sorted(unknown)}")
    return goal.goal_needs() | {"every_run"} | ({"inputs"} if inputs else set())


def tree_goal_needs(formula, every, some, nexts) -> frozenset:
    """The features of a formula over the tree of runs (CTL, CTL*), a node having ``op`` and
    ``args``. ``every`` and ``some`` are the operators that mean "for all runs" and "for some run",
    ``nexts`` those that count a step. One "for all runs" in front of a formula without
    others is a goal about single runs."""
    quantifiers = set(every) | set(some)
    out = set(_LINEAR)

    def quantified(f) -> bool:
        return f.op in quantifiers or any(quantified(a) for a in f.args)

    def visit(f, signs):  # signs: under an even number of negations, an odd one, or both
        if f.op in quantifiers:
            out.update("all_branches" if (f.op in every) == s else "some_run" for s in signs)
        if f.op in nexts:
            out.add("steps")
        for i, a in enumerate(f.args):
            if f.op == "not" or (f.op == "implies" and i == 0):
                visit(a, {not s for s in signs})
            else:
                visit(a, {True, False} if f.op in ("equiv", "xor") else signs)

    visit(formula, {True})
    top, positive = formula, True
    while top.op == "not":
        top, positive = top.args[0], not positive
    if (top.op in every and positive) or (top.op in some and not positive):
        if not any(quantified(a) for a in top.args):
            out.discard("all_branches")
    return frozenset(out)


# --------------------------------------------------------------------------------- answer


@dataclass(frozen=True, eq=False)
class CarryOver:
    """Whether a goal carries over from an abstraction to the real system.

    - ``holds``: the answer; ``bool(answer)`` gives it;
    - ``goal``, ``transfer`` (``"control"``: a controller that meets the goal on the
      abstraction refines to one that meets it on the real system; ``"verification"``: a goal
      that all runs of the abstraction meet; ``"negative"``: no controller of the abstraction
      meets the goal, so none of the real system does);
    - ``needs``: the features of the goal; ``reasons``: why not, empty when ``holds``;
    - ``conditions``: what has to be true besides the relation;
    - ``margin``: the :class:`~ddma.core.Precision` by which the sets of the goal have to be
      tightened on the abstraction, for ``"negative"`` relaxed; None when related outputs
      are equal, and when ``error`` is None for a probability: then a condition says by how much;
    - ``steps``: for a goal with a time bound, the number of moves in which the abstraction has
      to meet it, None when the bound is used as it is or there is none;
    - ``on_model``: the harder :class:`Goal` that the abstraction has to meet when the real
      system may be early or late (R-0237, new), None when it is the goal itself;
    - ``error``: for bounds on a probability (``transfer`` is ``"control_with_probability"`` or
      ``"verification_with_probability"``), how much smaller than on the abstraction the
      probability on the real system can be; None for the other transfers, and when it depends on
      a margin that has to be chosen (then a condition says how);
    - ``time_scope``: where in time the goal then holds; ``sources``, ``results``: citations
      and theory-register IDs of the transfer."""

    holds: bool
    goal: Goal
    transfer: str | None
    needs: frozenset
    reasons: tuple = ()
    conditions: tuple = ()
    margin: Any = None
    steps: int | None = None
    time_scope: Any = None
    on_model: Any = None
    sources: tuple = ()
    results: tuple = ()
    error: float | None = None

    def __bool__(self) -> bool:
        return self.holds

    def describe(self) -> str:
        """The answer as text, with every reason or condition."""
        head = f"the goal ({self.goal.describe()}) "
        if not self.holds:
            return (
                head
                + "is not known to carry over to the real system: "
                + "; ".join(self.reasons)
                + ". This means that ddma knows no result for it, not that the real system misses "
                "the goal"
            )
        out = head + "carries over to the real system"
        if self.transfer == "negative":
            out = (
                f"if no controller of the abstraction meets the goal ({self.goal.describe()}), "
                "none of the real system does"
            )
        elif self.transfer in _PROBABLE and "probability" not in self.needs:
            who = "a controller of" if self.transfer == "control_with_probability" else ""
            less = "" if self.error == 0 else " minus an error" if self.error is None else (
                f" - {self.error:.6g}"
            )  # fmt: skip
            out = (
                f"if {f'{who} the abstraction'.strip()} meets the goal ({self.goal.describe()}) "
                f"with probability at least p, the real system does with at least p{less}"
            )
        if self.time_scope is not None:
            out += " " + self.time_scope.describe()
        if self.on_model is not None:
            out += f"; the abstraction has to meet the harder goal ({self.on_model.describe()})"
        if self.steps is not None:
            out += f"; on the abstraction it has to be met within {self.steps} moves"
        return out + "".join("; " + c for c in self.conditions)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "carry_over",
            "holds": self.holds,
            "goal": self.goal.describe(),
            "transfer": self.transfer,
            "needs": sorted(self.needs),
            "reasons": list(self.reasons),
            "conditions": list(self.conditions),
            "margin": None if self.margin is None else self.margin.to_dict(),
            "steps": self.steps,
            "time_scope": None if self.time_scope is None else self.time_scope.to_dict(),
            "sources": [s.to_dict() for s in self.sources],
            "results": list(self.results),
            **({} if self.error is None else {"error": self.error}),
            **({} if self.on_model is None else {"on_model": self.on_model.describe()}),
        }

    def guarantee(
        self, abstraction: Abstraction, name: str, *, sources=(), assumptions=(), results=(),
        note: str = "",
    ) -> Guarantee:  # fmt: skip
        """The guarantee that the real system with the refined controller meets the goal, for a
        controller that meets it on ``abstraction.abstract`` (the caller's responsibility).
        ``name`` is the name of the specification in the claim; the other arguments add to
        those of the transfer. Only for a positive answer about ``"control"``; a condition of
        the answer stands in the note, a declared one is an assumption."""
        if not self.holds:
            raise GoalRefused(self)
        if self.transfer != "control":
            raise ValueError(f"the answer is about {self.transfer!r}, not about controllers")
        if self.goal.lower_closed:
            assumptions = (*assumptions, _LOWER_CLOSED)
        if self.goal.horizon is not None:
            text = f"the first {self.goal.horizon} moves of a run decide the goal"
            assumptions = (*assumptions, Assumption("horizon", text, certified=False))
        if self.steps is not None:
            note = "; ".join(x for x in (note, f"met within {self.steps} moves") if x)
        if self.on_model is not None:
            harder = f"the abstraction meets the harder goal: {self.on_model.describe()}"
            note = "; ".join(x for x in (note, harder) if x)
        return Guarantee(
            SpecificationSatisfied(name),
            assumptions=assumptions,
            sources=(*self.sources, *sources),
            depends_on=abstraction.guarantees,
            results=tuple(dict.fromkeys((*self.results, *results))),
            note="; ".join(x for x in (note, *self.conditions) if x),
            time_scope=self.time_scope,
        )


_LOWER_CLOSED = Assumption(
    "lower_closed",
    "a run stays in the goal when its outputs get smaller in the order of the relation",
    certified=False,
)

#: transfers a goal about every run can use; :func:`carry_over` tries the first two by itself
_CERTAIN = ("control", "verification", "negative")
#: transfers of bounds on the probability of a goal
_PROBABLE = ("control_with_probability", "verification_with_probability")


def _kept(relation: Relation, transfer: str):
    """The features the kind keeps for ``transfer`` on the relation's side (both sides when it
    is two-sided), or None when the kind states nothing."""
    goals = relation.kind_record.goals
    sides = ("concrete", "abstract") if relation.two_sided else (relation.left,)
    found = [goals[s][transfer] for s in sides if transfer in goals.get(s, {})]
    return frozenset().union(*found) if found else None


def _periods(within: float, period: float) -> int:
    """The largest k with ``k * period <= within``, for the two numbers as they are written."""
    return math.floor(Fraction(repr(float(within))) / Fraction(repr(float(period))))


def _ask(goal, needs, relation, abstraction, transfer, asked=None):
    """``(reasons, conditions)`` for one relation: whether it keeps ``needs`` for ``transfer``.
    ``asked``: the transfer the caller asked for, when the relation does not give it."""
    k = relation.kind_record
    who = f"the relation ({k.key})"
    reasons = []
    if asked is not None:
        given = ", ".join(sorted(relation.transfers)) or "nothing"
        reasons.append(f"{who} does not transfer {asked} in this direction (it transfers {given})")
        if transfer is None:
            return reasons, []
    kept = _kept(relation, transfer)
    if kept is None:
        return [*reasons, f"{who} does not state which goals it keeps for {transfer!r}"], []
    out = _outputs(relation)
    delay = _delay(relation)
    delayed = delay is not None and not delay.exact
    needs = set(needs) | ({"margin"} if out.close or delayed else set())
    if delayed and transfer == "negative":
        reasons.append(
            f"{who} lets the real system be early or late, and no result is known by which "
            "'no controller' then carries over"
        )
    for name in [n for n in _FEATURES if n in needs]:
        f = _FEATURES[name]
        ok, why = name in kept, ""
        if f.rule is not None:
            ok, why = f.rule(kept, relation, abstraction)
        if not ok:
            reasons.append(f"{who} {why or f.refusal}")
    if out.counted:
        moves = getattr(relation.precision.epsilon, "horizon", None)
        if moves is None and abstraction is not None:
            moves = getattr(abstraction.concrete, "horizon", None)
        if moves is None or goal.horizon is None or goal.horizon > moves:
            some = "a number of" if moves is None else str(moves)
            reasons.append(
                f"{who} compares the outputs for {some} moves only, and the goal is not known to "
                "be decided by then (Goal.horizon)"
            )
    conditions = []
    if out.close and transfer == "negative":
        conditions.append(
            "no controller of the abstraction meets even the goal relaxed by the precision of "
            "the relation: an output counts as inside a set as soon as one within the precision is"
        )
    elif out.close and not (transfer in _PROBABLE and k.probability_error == "average"):
        conditions.append(
            "the abstraction has to meet the goal with a margin: a state counts as inside "
            "(outside) a set of the goal only if every output within the precision of the "
            "relation is"
        )
    if delayed:
        conditions.append(
            f"move by move, the clock of the real system is {delay.describe()} against the clock "
            "of the abstraction, both start at 0, and all parts of the system share this one clock"
        )
        conditions.append(
            "the sets of the goal speak of the outputs y, not of the clock: times are written as "
            "limits of a timed formula (ddma.core.eventually, always)"
        )
    if out.sets:
        conditions.append(
            "an output of the abstraction is a set of real outputs: it counts as inside (outside) "
            "a set of the goal only if all of them are"
        )
    if "inputs" in needs:
        conditions.append(
            "what the goal says about inputs has the same truth value at an abstract input and at "
            "every real input that answers it"
        )
    if "probability" in needs:
        conditions.append(
            "the abstraction satisfies the formula surely: where a state is undecided, an inner "
            "formula is neither true nor false (R-0108, item 1; ddma.synthesis.pctl), and with "
            "several abstract states per real state the inner formulas speak of the controllers "
            "that follow the remembered one"
        )
    if "some_run" in needs:
        conditions.append("every state of both systems has a move")
    if transfer in k.goal_conditions:
        conditions.append(k.goal_conditions[transfer])
    return reasons, conditions


def _run_end(abstraction) -> tuple:
    """``(stated, end)``: whether a guarantee bounds the largest output gap, and the time up to
    which it does, None without an end."""
    todo, ends, stated = [] if abstraction is None else list(abstraction.guarantees), [], False
    while todo:
        g = todo.pop()
        todo += g.depends_on
        if isinstance(g.claim, LargestOutput):
            stated = True
            ends += [] if g.claim.horizon is None else [g.claim.horizon]
    return stated, min(ends, default=None)


def _probability_error(goal, relation, abstraction, steps):
    """``(error, reasons, conditions)``: how far the probability of ``goal`` can move
    (:data:`ddma.core.relation.relations.PROBABILITY_ERRORS`). ``steps``: the moves of a goal with a
    time limit."""
    k, delta = relation.kind_record, float(relation.precision.delta)
    who = f"the relation ({k.key})"
    moves = goal.horizon
    if steps is not None and _one_event(goal.specification):
        moves = max(steps, moves or 0)
    rule = k.probability_error
    if not rule:
        return None, [f"{who} does not state how far a probability can move"], []
    if rule == "none" or (rule == "per_step" and delta == 0):
        return 0.0, [], []
    if rule == "per_step":
        if moves is None:
            return None, [
                f"{who} has an error per step ({delta:.3g}), so without a time limit the two "
                "systems can separate at some time with probability 1 (R-0096, item 10): give a "
                "number of steps (a lower bound for reaching a target within it also holds "
                "without a limit), or use an interval model"
            ], []  # fmt: skip
        return 1.0 - (1.0 - delta) ** int(moves), [], []
    if rule == "average":
        if moves is None:
            return None, [f"{who} bounds the gap at single instants, so the goal needs a "
                          "number of moves (Goal.horizon)"], []  # fmt: skip
        return None, [], [
            "the sets of the goal are tightened by a distance l that is chosen, and the error is "
            f"at most {int(moves) + 1} (epsilon / l)^q: the goal reads {int(moves) + 1} instants, "
            "and at each the average (E|gap|^q)^(1/q) is at most epsilon"
        ]  # fmt: skip
    stated, end = _run_end(abstraction)
    if not stated:
        return delta, [], ["the bound on the output gap holds as long as the goal needs it"]
    if end is not None:
        period = _fixed_period(abstraction)
        if period is None and not _continuous(abstraction):
            times = [getattr(s, "time", None) for s in (abstraction.concrete, abstraction.abstract)]
            if any(getattr(t, "period", None) is not None for t in times):
                return None, [f"{who} bounds the output gap up to the time {end:g} only, and the "
                              "two systems are not known to take one move per period of the same "
                              "length"], []  # fmt: skip
            period = 1.0  # times are counted in steps
        last = None if moves is None else moves * period
        if _continuous(abstraction):
            last = goal.within
        if last is None or (_continuous(abstraction) and not _one_event(goal.specification)):
            return None, [f"{who} bounds the output gap up to the time {end:g} only, and the goal "
                          "is not known to be decided by then (Goal.horizon)"], []  # fmt: skip
        if last > end * (1 + 1e-12):
            return None, [f"{who} bounds the output gap up to the time {end:g} only, and the goal "
                          f"needs {last:g}"], []  # fmt: skip
    return delta, [], []


def carry_over(goal, abstraction, transfer: str | None = None, *, inputs=None) -> CarryOver:
    """Whether ``goal`` carries over from an abstraction to its real system.

    ``goal``: a :class:`Goal` or a specification it accepts. ``abstraction``: an
    :class:`~ddma.core.Abstraction`, or only its :class:`~ddma.core.Relation` (then nothing is
    known about time). ``transfer``: ``"control"`` or ``"verification"``, default the one that
    the relation gives; ``"negative"`` asks the other question, whether "no controller" carries
    over. Between random systems the relation gives ``"control_with_probability"`` or
    ``"verification_with_probability"``: bounds on the probability of the goal carry over, up to
    :attr:`CarryOver.error`. ``inputs``: names of the propositions of the goal that speak of
    inputs, ``()`` when none does; when it is not given, that none does is a condition of the
    answer.

    For a chain of two steps without a relation of its own (:func:`~ddma.core.compose`) every step
    must keep the goal and the rule of the chain must transfer. The rules speak of outputs, so
    goals about inputs are refused."""
    goal = goal if isinstance(goal, Goal) else Goal(goal)
    needs = goal_needs(goal, inputs or ())
    if isinstance(abstraction, Relation):
        relation, abstraction = abstraction, None
    elif isinstance(abstraction, Abstraction):
        relation = abstraction.relation
    else:
        raise TypeError("carry_over needs an Abstraction or a Relation")
    if transfer is not None and transfer not in _CERTAIN + _PROBABLE:
        raise ValueError(f"transfer must be one of {_CERTAIN + _PROBABLE}")
    declared = []
    if goal.lower_closed:
        declared.append("the goal is lower-closed, as declared")
    if goal.horizon is not None:
        declared.append(f"the first {goal.horizon} moves of a run decide the goal, as declared")
    if inputs is None and "inputs" not in needs and _names(goal.specification) is not None:
        declared.append("no name in the goal stands for an input (inputs=)")

    def answer(reasons, conditions=(), use=None, **known):
        return CarryOver(
            not reasons, goal, use or transfer, needs, tuple(dict.fromkeys(reasons)),
            () if reasons else tuple(dict.fromkeys((*conditions, *declared))), **known,
        )  # fmt: skip

    if relation is not None and _delay(relation) is not None:
        why = _clock_unfit(relation)
        if why:
            return answer([why])
    if relation is None:
        return _chain(goal, needs, abstraction, transfer, answer)
    asked, given = None, relation.transfers
    if transfer is None:
        transfer = next((t for t in (*_CERTAIN[:2], *_PROBABLE) if t in given), None)
        asked = "'control' or 'verification'" if transfer is None else None
    elif transfer not in given:
        asked = repr(transfer)
    if asked is None and transfer in _PROBABLE:
        needs = needs - {"every_run"}  # the answer is about a probability
    # without the transfer, ask one that is weaker by nature, so that its features explain the no
    weaker = min(given - set(_CERTAIN), default=None)
    reasons, conditions = _ask(
        goal, needs, relation, abstraction, transfer if asked is None else weaker, asked
    )
    if reasons:
        return answer(reasons)
    k = relation.kind_record
    average = transfer in _PROBABLE and k.probability_error == "average"
    steps, period, on_model, results = None, _fixed_period(abstraction), None, k.goal_results
    within, delay = goal.within, _delay(relation)
    if delay is not None:
        if transfer == "control":
            results = (*results, "R-0236")
        period = getattr(getattr(abstraction, "abstract", None), "period", None)
        if not delay.exact and "time" in needs:
            on_model, why = _harder_goal(goal, delay)
            if why:
                return answer([why])
            within, results = on_model.within, (*results, "R-0237")
    if within is not None and period is not None:
        steps = _periods(within, period)
    error = None
    if transfer in _PROBABLE:
        error, reasons, more = _probability_error(goal, relation, abstraction, steps)
        if reasons:
            return answer(reasons)
        conditions = [*conditions, *more]
    return answer(
        (), conditions, error=error,
        margin=relation.precision
        if (not average and _outputs(relation).close) or (delay is not None and not delay.exact)
        else None,
        steps=steps,
        time_scope=None if abstraction is None else abstraction.time_scope,
        on_model=on_model,
        sources=k.goal_sources or k.sources,
        results=results,
    )  # fmt: skip


def cell_controller_guarantee(
    goal, name: str, model, record: Abstraction | None = None, *, inputs=(), sources=(),
    assumptions=(), results=(), note: str = "",
) -> tuple:  # fmt: skip
    """``(answer, guarantee, reason)`` for a controller that meets ``goal`` on the grid model
    ``model`` and runs on the real system by reading the cell of the measured state.

    ``record``: the model's :class:`~ddma.core.Abstraction` (default ``model.as_abstraction()``).
    ``answer`` is the :class:`CarryOver`, None when the model has no such record. ``guarantee`` is
    None, with a ``reason``, when there is no record, when the goal does not carry over, or when
    reading the cell alone is not known to be enough: it is for a feedback refinement relation
    that relates a state to its cell ([reissig2017feedback], Thm. VI.3) and for the cells of
    :class:`ddma.SymbolicAbstraction` without an assumption or projection box (R-0029, new). A
    ``record`` of another model is an error. The other arguments add to the guarantee."""
    from ..controller.refinement import THESIS, _ddma_cells
    from .relations import CellMembership, PeriodicCellMembership

    if record is None:
        make = getattr(model, "as_abstraction", None)
        if make is None:
            return None, None, "the model states no relation to a real system"
        try:
            record = make()
        except (TypeError, ValueError, NotImplementedError) as e:
            return None, None, f"the model gives no record of its relation: {e}"
    elif getattr(record.abstract, "abstraction", record.abstract) is not model:
        raise ValueError("the record is of another abstraction than the controller's")
    answer = carry_over(goal, record, "control", inputs=inputs)
    if not answer:
        return answer, None, answer.describe()
    r = record.relation
    # the box of the thesis abstraction clips successors: the real state can then leave the cells
    boxed = any(getattr(model, box, None) is not None for box in ("_assumption", "projection"))
    of_cells = (
        r is not None
        and type(r.witness) in (CellMembership, PeriodicCellMembership)
        and r.witness.partition is getattr(model, "X", None)
    )
    if of_cells and r.kind == "feedback_refinement":
        pass
    elif of_cells and _ddma_cells(record, r) and not boxed:
        sources = (
            Citation(THESIS, "Thm. 3 and its proof"),
            Citation("reissig2017feedback", "Def. VI.2, Thm. VI.3"),
            *sources,
        )
        results = ("R-0001", "R-0002", "R-0029", *results)
    else:
        return (
            answer,
            None,
            (
                "a controller that only reads the cell of the state is known to be enough for a "
                "feedback refinement relation between states and their cells and for ddma's own "
                "cells without an assumption or projection box, not for this abstraction "
                "(ddma.core.tracking_controller follows the abstract state)"
            ),
        )
    if type(r.witness) is PeriodicCellMembership:
        note = "; ".join(x for x in (note, "states are read modulo the period of the grid") if x)
    g = answer.guarantee(
        record, name, sources=sources, assumptions=assumptions, results=results, note=note
    )
    return answer, g, ""


def _clock_unfit(relation) -> str:
    """Why a relation with a time tolerance compares no clocks or is of a kind without a result
    for them, or ``""`` (an :class:`~ddma.core.Abstraction` refuses such a relation itself)."""
    if relation.kind not in _WITH_CLOCK:
        return f"the relation ({relation.kind}) is not known to carry anything over with a clock"
    if not isinstance(relation.output_match, TimedOutputs):
        return f"the relation ({relation.kind}) has a time tolerance but compares no clocks"
    return ""


def _harder_goal(goal, delay):
    """``(goal for the model, "")`` when the real system may be early or late, or
    ``(None, reason)`` when no rule applies."""
    s = goal.specification
    if isinstance(s, TemporalSpecification) and s.formula is not None:
        s = s.formula
    within = goal.within
    if within is not None:
        if not _one_event(s):
            return None, (
                "it is not clear from which event the time limit of the goal counts: write it as a "
                "timed formula (ddma.core.eventually, always), where every limit says so"
            )
        if not _exact(within) > _exact(delay.late):
            return None, (
                f"the time limit {within:g} leaves the abstraction no time when the real system "
                f"may be {delay.describe()}"
            )
        within = _sum(within, -delay.late, toward=_DOWN)
    if isinstance(s, TimedFormula):
        try:
            return replace(goal, specification=s.harder(delay), within=within), ""
        except DeadlineTooShort as e:
            return None, f"a time limit of the goal is too short: {e}"
    if "time" in _needs_of(goal.specification):
        return None, (
            f"no rule is known for the time limits inside a {type(s).__name__} when the real "
            "system may be early or late: write the goal as a timed formula (ddma.core.eventually)"
        )
    return replace(goal, within=within), ""


def _one_event(s) -> bool:
    """Whether the goal is that one thing happens, counted from the start (``a U b``)."""
    if isinstance(s, str) and s in NAMED_GOALS:
        return s == "reach_avoid"
    try:
        f = TimedFormula.of(s)
    except TypeError:
        return False
    plain = ("true", "false", "ap", "not", "and", "or")
    return f.op == "U" and all(n.op in plain for a in f.args for n in a._nodes())


def _stated(model):
    """The :class:`~ddma.core.Relation` (or :class:`~ddma.core.Abstraction`) that ``model``
    states to a real system by itself, or None."""
    if model is None or isinstance(model, (Relation, Abstraction)):
        return model
    known = hasattr(type(model), "relation")
    try:
        relation = getattr(model, "relation", None)  # may build the whole record
        relation = relation() if callable(relation) else relation
    except (TypeError, ValueError, NotImplementedError):  # no record, or it needs the real system
        relation, known = None, False
    if isinstance(relation, Relation):
        return relation
    make = getattr(model, "as_abstraction", None)
    if known or make is None:
        return None
    try:
        return make()
    except (TypeError, ValueError, NotImplementedError):
        return None


def _inputs_of(model) -> int | None:
    """The number of inputs of a finite model, None when it is not known."""
    from ..finite_model.finite import as_finite

    n = getattr(model, "n_inputs", None)
    if n is not None:
        return int(n)
    try:
        return as_finite(model).n_inputs
    except (TypeError, ValueError, NotImplementedError):
        return None


def ask_carry_over(
    goal, model, transfer: str = "control", *, inputs=(), model_only: bool = False
) -> CarryOver | None:
    """The question a solver asks before it solves ``goal`` on ``model``: does the goal carry over
    to the real system?

    ``model``: an abstraction that states its relation (``relation`` or ``as_abstraction()``), a
    :class:`~ddma.core.Relation`, or an :class:`~ddma.core.Abstraction`. The answer is
    :func:`carry_over` for ``transfer``; None when the model states no relation, since then
    nothing is claimed about a real system. A no raises :class:`GoalRefused` with the reasons,
    unless ``model_only``: then the caller solves for the model alone and nothing is known about
    the real system. A no means that no result is known, not that the goal is missed.

    A model with a single input leaves nothing to choose: a goal that its controller meets is met
    by every run of the model, so a relation that gives ``"verification"`` is enough there."""
    relation = _stated(model)
    if relation is None:
        return None
    r = relation.relation if isinstance(relation, Abstraction) else relation
    given = () if r is None else r.transfers
    if transfer == "control" and "control" not in given and "verification" in given:
        if _inputs_of(model) == 1:
            transfer = "verification"
    out = carry_over(goal, relation, transfer, inputs=inputs)
    if not out and not model_only:
        hint = "" if transfer in _PROBABLE else "model_only=True solves it for the model alone"
        raise GoalRefused(out, hint)
    return out


def _chain(goal, needs, abstraction, transfer, answer) -> CarryOver:
    claims = [g for g in abstraction.guarantees if isinstance(g.claim, ChainTransfer)]
    if not claims or len(abstraction.steps) != 2:
        return answer(["the abstraction states no relation, so nothing carries over"])
    g = claims[0]
    rule = f"the chain rule {g.claim.rule}"
    use = transfer or next((t for t in _CERTAIN[:2] if t in g.claim.transfers), None)
    if use is None or use not in g.claim.transfers:
        return answer([f"{rule} does not transfer {use or 'any goal'!r}"])
    reasons, conditions = [], []
    if "inputs" in needs:
        reasons.append(f"{rule} is known for goals on outputs only, not on inputs")
    steps = abstraction.steps
    if any(step.relation is None for step in steps):
        return answer([*reasons, f"{rule} joins a step that is a chain itself: ask each step"])
    if any(_delay(step.relation) is not None for step in steps):
        return answer([*reasons, f"{rule} is not known for systems with a clock in the output"])
    sampled = steps[0].relation.kind == "simulation_function"
    for step in steps:
        # a two-sided simulation gives controllers by the rule of the chain, not by itself: what
        # it keeps is what it keeps of runs
        own = use if use in step.relation.transfers else "verification"
        # a simulation function compares all times, so also the instants of the next step
        asks = needs - {"steps"} if sampled and step is steps[0] else needs
        missing = None if own in step.relation.transfers else use
        why, more = _ask(
            goal, asks, step.relation, step, None if missing else own, missing and repr(missing)
        )
        reasons += why
        conditions += more
    close = any(_outputs(step.relation).close for step in steps)
    if close and g.claim.tightening is None:
        reasons.append(
            f"{rule} joins precisions that do not add up to one number, so no margin is known"
        )
    if reasons:
        return answer(reasons)
    kinds = [step.relation.kind_record for step in steps]
    scope = abstraction.time_scope
    if sampled:  # the rule speaks of the sampling instants of the second step
        scope = TimeScope(
            "sampling_instants", getattr(getattr(steps[1].abstract, "time", None), "period", None)
        )
    periods = [_fixed_period(step) for step in steps]
    count = None
    if goal.within is not None and periods[1] is not None:
        count = _periods(goal.within, periods[1])
    sources = [*g.sources, *(c for k in kinds for c in k.goal_sources or k.sources)]
    return answer(
        (), [*conditions, g.claim.conditions], use,
        margin=Precision(g.claim.tightening) if close else None,
        steps=count,
        time_scope=scope,
        sources=tuple(dict.fromkeys(sources)),
        results=tuple(dict.fromkeys([*g.results, *(r for k in kinds for r in k.goal_results)])),
    )  # fmt: skip


def require_carry_over(goal, abstraction, transfer: str | None = None, *, inputs=None) -> CarryOver:
    """:func:`carry_over`, but a no raises :class:`GoalRefused` with the reasons."""
    out = carry_over(goal, abstraction, transfer, inputs=inputs)
    if not out:
        raise GoalRefused(out)
    return out
