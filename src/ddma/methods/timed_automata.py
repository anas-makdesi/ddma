"""Timed automata: clocks, clock regions and the finite region automaton (Alur and Dill 1994).

Source: `alur1994theory` (Theoretical Computer Science 126, 1994), read in full; its numbering
is used here. Theory register: R-0184. The method *checks* a given system, it builds no
controller.

**System** (Defs. 3.6 to 3.10, :class:`TimedAutomaton`). A finite automaton with clocks. All
clocks run at rate 1. An edge reads an event, may be taken when its guard holds (a Boolean
combination of comparisons :math:`x \\le c`, :math:`x \\ge c` of one clock with one rational
number), and sets some clocks back to 0. A *timed word* gives each event the time at which it
happens; the times grow without bound (Def. 3.1). As in Sec. 7 of the source an event letter is
a nonempty *set* of events that happen at the same time.

**Regions** (Defs. 4.3, 4.6, :class:`Region`). Let :math:`c_x` be the largest number that clock
:math:`x` is compared with. Two clock readings are equivalent when they agree on the whole part
of every clock (up to :math:`c_x`, all larger values count as one), on which clocks are whole
numbers, and on the order of the parts behind the point. The finitely many classes are the
regions.

**Region automaton** (Def. 4.8, :meth:`TimedAutomaton.region_automaton`). Its states are pairs
of a location and a region. It reads the same orders of events as the timed automaton (Thm.
4.14), if only the runs are looked at in which time can grow without bound: those in which every
clock is 0 or above :math:`c_x` again and again (*progressive*, Def. 4.11, Lemma 4.13). So
whether there is any accepted timed word becomes a question about a finite graph (Thm. 4.16,
:meth:`RegionAutomaton.is_empty`).

**Checking** (Thm. 6.6 and Sec. 7, :func:`check`). A system, possibly put together from parts
(:func:`parallel`), meets a specification given as a *deterministic* timed automaton iff no run
of the system is rejected by it. For a nondeterministic specification the question is
undecidable (Thm. 5.2), and it is refused.

``strict=True`` (default) is the source's Def. 3.1: two letters never have the same time. With
``strict=False`` they may, which the source allows in a remark after that definition (ddma also
allows an event at time 0, which the source's Def. 3.1 excludes in both cases). Then
Def. 4.11 needs one more condition, that time moves again and again (elementary; known in another
form, `herbreteau2012efficient`, Sec. 2.2; R-0184, item 5).
"""

from __future__ import annotations

import ast
import itertools
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from math import factorial, lcm
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    AffineReset,
    Assumption,
    Box,
    Citation,
    Equal,
    ExplicitTransitions,
    FiniteTransitionSystem,
    Formula,
    Guarantee,
    HybridStep,
    HybridSystem,
    IndexSet,
    Method,
    ModeJump,
    ProgressFact,
    RateFlow,
    Relation,
    RelationHolds,
    SpecificationSatisfied,
    StepRule,
    TimeScope,
)
from ..core.goal.automata import Acceptance, Automaton, Edge
from ..synthesis.emptiness import Lasso, accepting_lasso, accepting_states

__all__ = [
    "ClockConstraint",
    "Region",
    "RegionAutomaton",
    "TimedAutomaton",
    "TimedCheck",
    "TimedEdge",
    "TimedRun",
    "check",
    "clock_regions",
    "next_region",
    "parallel",
    "region_bound",
    "region_of",
]

SOURCE = "alur1994theory"
THEORY = "R-0184"


# ---------------------------------------------------------------------- clock constraints

_COMPARE = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
_AST = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
}  # fmt: skip


@dataclass(frozen=True)
class ClockConstraint:
    """A clock constraint (Def. 3.6): ``op`` is ``"true"``, ``"false"``, ``"and"``, ``"or"``,
    ``"not"`` (with ``args``) or a comparison ``"<"``, ``"<="``, ``">"``, ``">="``, ``"=="``,
    ``"!="`` of ``clock`` with the rational number ``value`` :math:`\\ge 0`.

    :meth:`parse` reads text such as ``"x < 2 and y >= 1/2"`` or ``"2 < x <= 5"``. Comparing two
    clocks with each other or adding clocks is refused: with sums of clocks emptiness is
    undecidable (Thm. 5.9), and the regions used here do not decide ``x < y``."""

    op: str
    args: tuple = ()
    clock: str | None = None
    value: Fraction | None = None

    def __post_init__(self):
        need = {"true": 0, "false": 0, "not": 1, "and": 2, "or": 2}
        if self.op in need:
            if len(self.args) != need[self.op] or self.clock is not None:
                raise ValueError(f"{self.op!r} takes {need[self.op]} constraints and no clock")
        elif self.op in _COMPARE:
            if self.args or not isinstance(self.clock, str) or self.value is None:
                raise ValueError("a comparison needs a clock and a number")
            object.__setattr__(self, "value", _number(self.value))
            if self.value < 0:
                raise ValueError("clocks are compared with numbers >= 0")
        else:
            raise ValueError(f"unknown operator {self.op!r}")

    @classmethod
    def parse(cls, text) -> ClockConstraint:
        """A constraint from text (None, ``""`` and ``"true"``: always true). ``=`` may be
        written for ``==``; decimal numbers are read exactly (``0.1`` is 1/10)."""
        if isinstance(text, cls):
            return text
        if text is None or not str(text).strip():
            return cls("true")
        source = str(text).strip()
        code = []
        for i, ch in enumerate(source):  # a single = means ==
            single = ch == "=" and source[i - 1 : i] not in ("<", ">", "=", "!")
            code.append("==" if single and source[i + 1 : i + 2] != "=" else ch)
        try:
            tree = ast.parse("".join(code), mode="eval").body
        except SyntaxError as err:
            raise ValueError(f"cannot read the clock constraint {source!r}") from err
        return _from_ast(tree, "".join(code))

    def __and__(self, other: ClockConstraint) -> ClockConstraint:
        if "false" in (self.op, other.op):
            return ClockConstraint("false")
        if self.op == "true":
            return other
        return self if other.op == "true" else ClockConstraint("and", (self, other))

    def __or__(self, other: ClockConstraint) -> ClockConstraint:
        if "true" in (self.op, other.op):
            return ClockConstraint("true")
        if self.op == "false":
            return other
        return self if other.op == "false" else ClockConstraint("or", (self, other))

    def __invert__(self) -> ClockConstraint:
        swap = {"true": "false", "false": "true"}
        if self.op in swap:
            return ClockConstraint(swap[self.op])
        return self.args[0] if self.op == "not" else ClockConstraint("not", (self,))

    def evaluate(self, values: Mapping) -> Any:
        """Whether the constraint holds when each clock has the value ``values[clock]``: numbers
        (exact for whole numbers and fractions) or arrays of the same length."""
        if self.op in ("true", "false"):
            return self.op == "true"
        if self.op == "not":
            return np.logical_not(self.args[0].evaluate(values))
        if self.op in ("and", "or"):
            a, b = (c.evaluate(values) for c in self.args)
            return np.logical_and(a, b) if self.op == "and" else np.logical_or(a, b)
        v = values[self.clock]
        if isinstance(v, np.ndarray):
            return _COMPARE[self.op](v, float(self.value))
        return _COMPARE[self.op](v, self.value)

    def constants(self) -> dict[str, frozenset]:
        """The numbers each clock is compared with."""
        if self.clock is not None:
            return {self.clock: frozenset({self.value})}
        out: dict[str, frozenset] = {}
        for a in self.args:
            for x, c in a.constants().items():
                out[x] = out.get(x, frozenset()) | c
        return out

    def rename(self, names: Mapping) -> ClockConstraint:
        """The same constraint with other clock names."""
        return replace(
            self, args=tuple(a.rename(names) for a in self.args),
            clock=None if self.clock is None else names.get(self.clock, self.clock),
        )  # fmt: skip

    def satisfiable(self) -> bool:
        """Whether some values :math:`\\ge 0` of the clocks meet the constraint. For each clock
        the numbers it is compared with, one value between any two neighbours and one above all
        of them are tried, which is enough since no comparison changes in between."""
        return _satisfiable(self)

    def __str__(self) -> str:
        if self.op in ("true", "false"):
            return self.op
        if self.op == "not":
            return f"not ({self.args[0]})"
        if self.op in ("and", "or"):
            parts = [str(a) if a.op not in ("and", "or") or a.op == self.op else f"({a})"
                     for a in self.args]  # fmt: skip
            return f" {self.op} ".join(parts)
        return f"{self.clock} {self.op} {self.value}"


@lru_cache(maxsize=100_000)
def _satisfiable(c: ClockConstraint) -> bool:
    per_clock = c.constants()
    tries = []
    for values in per_clock.values():
        at = sorted(values | {Fraction(0)})
        tries.append(at + [(a + b) / 2 for a, b in itertools.pairwise(at)] + [at[-1] + 1])
    return any(bool(c.evaluate(dict(zip(per_clock, point)))) for point in itertools.product(*tries))


def _number(v) -> Fraction:
    """An exact number; a float is read as it is written."""
    if isinstance(v, (bool, np.bool_)):
        raise ValueError("a number is needed")
    if isinstance(v, (float, np.floating)):
        return Fraction(repr(float(v)))
    if isinstance(v, np.integer):
        return Fraction(int(v))
    return Fraction(v)


def _from_ast(node, text) -> ClockConstraint:
    bad = ValueError(
        f"cannot read {ast.unparse(node)!r} in a clock constraint: only comparisons of one clock "
        "with a number, joined by and, or, not"
    )

    def value(n):  # a clock name or a number
        if isinstance(n, ast.Name) and n.id not in ("true", "false"):
            return n.id
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return Fraction(ast.get_source_segment(text, n) or repr(n.value))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            a, b = value(n.left), value(n.right)
            if isinstance(a, Fraction) and isinstance(b, Fraction) and b:
                return a / b
        raise bad

    if isinstance(node, ast.BoolOp):
        parts = [_from_ast(v, text) for v in node.values]
        out = parts[0]
        for p in parts[1:]:
            out = out & p if isinstance(node.op, ast.And) else out | p
        return out
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ~_from_ast(node.operand, text)
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return ClockConstraint("true" if node.value else "false")
    if isinstance(node, ast.Name) and node.id in ("true", "false"):
        return ClockConstraint(node.id)
    if isinstance(node, ast.Compare):
        out = ClockConstraint("true")
        terms = [value(n) for n in (node.left, *node.comparators)]
        for a, op, b in zip(terms, node.ops, terms[1:]):
            sym = _AST.get(type(op))
            if sym is None:
                raise bad
            if isinstance(a, Fraction) and isinstance(b, str):
                a, b, sym = b, a, _FLIP[sym]
            if not (isinstance(a, str) and isinstance(b, Fraction)):
                raise bad
            out = out & ClockConstraint(sym, clock=a, value=b)
        return out
    raise bad


@dataclass(frozen=True)
class ClockSet:
    """The set of clock values (rows, in the order of ``clocks``) that meet ``constraint``: the
    guard of a jump of the hybrid system :meth:`TimedAutomaton.hybrid`."""

    constraint: ClockConstraint
    clocks: tuple

    @property
    def dim(self) -> int:
        """Number of clocks."""
        return len(self.clocks)

    def contains(self, x):
        """Membership of one point or of rows."""
        x = np.asarray(x, float)
        X = np.atleast_2d(x)
        r = self.constraint.evaluate({c: X[:, i] for i, c in enumerate(self.clocks)})
        r = np.broadcast_to(np.asarray(r, bool), (len(X),))
        return bool(r[0]) if x.ndim <= 1 else r.copy()

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "clock_set", "constraint": str(self.constraint),
                "clocks": list(self.clocks)}  # fmt: skip


# ---------------------------------------------------------------------- regions


@dataclass(frozen=True)
class Region:
    """A clock region (Def. 4.3). For each clock ``i``: ``whole[i]`` is its whole part, or
    :math:`c_i + 1` when the clock is above its largest constant :math:`c_i`; ``rank[i]`` is 0
    when the clock is a whole number, else its place (1, 2, ...) in the order of the parts
    behind the point, equal parts sharing a place; -1 above :math:`c_i`."""

    whole: tuple
    rank: tuple

    @property
    def is_open(self) -> bool:
        """Whether time can pass inside the region (no clock is a whole number)."""
        return 0 not in self.rank

    def point(self) -> tuple:
        """One reading of the clocks in the region (exact fractions)."""
        k = max(self.rank, default=0) + 1
        return tuple(
            Fraction(w) + (Fraction(r, k) if r > 0 else 0) for w, r in zip(self.whole, self.rank)
        )

    def describe(self, clocks) -> str:
        """The region as a text of equations and inequalities."""
        parts = []
        for x, w, r in zip(clocks, self.whole, self.rank):
            parts.append(f"{x} > {w - 1}" if r < 0 else f"{x} = {w}" if r == 0 else
                         f"{w} < {x} < {w + 1}")  # fmt: skip
        inner = [(r, x, w) for x, w, r in zip(clocks, self.whole, self.rank) if r > 0]
        if len(inner) > 1:
            text = [(r, x if w == 0 else f"{x} - {w}") for r, x, w in sorted(inner)]
            order = text[0][1]
            for (a, _), (b, t) in itertools.pairwise(text):
                order += (" = " if a == b else " < ") + t
            parts.append(order)
        return ", ".join(parts) if parts else "no clocks"


def _region(whole, rank) -> Region:
    """The region with the places made gapless."""
    place = {r: i + 1 for i, r in enumerate(sorted({r for r in rank if r > 0}))}
    return Region(tuple(whole), tuple(place.get(r, r) for r in rank))


def region_of(values, largest) -> Region:
    """The region of the clock reading ``values`` for the largest constants ``largest``
    (whole numbers :math:`c_x`, one per clock)."""
    values = [_number(v) for v in values]
    if len(values) != len(largest) or any(v < 0 for v in values):
        raise ValueError("one value >= 0 per clock")
    parts = sorted({v % 1 for v, c in zip(values, largest) if v <= c and v % 1})
    return Region(
        tuple(int(v) if v <= c else c + 1 for v, c in zip(values, largest)),
        tuple(-1 if v > c else parts.index(v % 1) + 1 if v % 1 else 0
              for v, c in zip(values, largest)),
    )  # fmt: skip


def next_region(region: Region, largest) -> Region | None:
    """The region that follows as time passes (Sec. 4.2), None when all clocks are above their
    largest constants: the first region other than this one that every reading enters."""
    if all(r < 0 for r in region.rank):
        return None
    whole, rank = list(region.whole), list(region.rank)
    if 0 in rank:  # whole numbers get the smallest part behind the point, or go above c_x
        for i, r in enumerate(rank):
            if r == 0:
                above = whole[i] == largest[i]
                whole[i], rank[i] = (whole[i] + 1, -1) if above else (whole[i], 1)
            elif r > 0:
                rank[i] = r + 1
    else:  # the largest parts behind the point reach the next whole number
        top = max(rank)
        for i, r in enumerate(rank):
            if r == top:
                whole[i], rank[i] = whole[i] + 1, 0
    return _region(whole, rank)


def _reset_region(region: Region, clocks) -> Region:
    """The region after the clocks (positions) are set to 0."""
    keep = [i not in clocks for i in range(len(region.whole))]
    return _region(
        [w if k else 0 for w, k in zip(region.whole, keep)],
        [r if k else 0 for r, k in zip(region.rank, keep)],
    )


def clock_regions(largest) -> tuple:
    """All regions for the largest constants ``largest`` (whole numbers, one per clock)."""
    largest = [int(c) for c in largest]
    if any(c < 0 for c in largest):
        raise ValueError("largest constants are >= 0")
    options = []
    for c in largest:
        options.append([(v, 0) for v in range(c + 1)] + [(v, 1) for v in range(c)] + [(c + 1, -1)])
    out = []
    for pick in itertools.product(*options):
        inside = [i for i, (_, kind) in enumerate(pick) if kind == 1]
        for order in _weak_orders(len(inside)):
            rank = [kind for _, kind in pick]
            for i, r in zip(inside, order):
                rank[i] = r
            out.append(Region(tuple(w for w, _ in pick), tuple(rank)))
    return tuple(out)


@lru_cache(maxsize=32)
def _weak_orders(n: int) -> tuple:
    """All ways to give ``n`` clocks gapless places 1, 2, ..., equal places allowed."""
    if n == 0:
        return ((),)
    return tuple(p for p in itertools.product(range(1, n + 1), repeat=n)
                 if set(p) == set(range(1, max(p) + 1)))  # fmt: skip


def region_bound(largest) -> int:
    """The bound :math:`|C|!\\, 2^{|C|} \\prod_x (2 c_x + 2)` on the number of regions (Lemma
    4.5)."""
    out = factorial(len(largest)) * 2 ** len(largest)
    for c in largest:
        out *= 2 * int(c) + 2
    return out


# ---------------------------------------------------------------------- automata


@dataclass(frozen=True)
class TimedEdge:
    """An edge :math:`\\langle s, s', a, \\lambda, \\delta \\rangle` (Def. 3.7).

    ``event``: a name, a set of names that happen together, or a Boolean
    :class:`~ddma.core.Formula` over names, which stands for every nonempty set of events that
    makes it true (as the labels of Sec. 7 of the source, e.g. ``!in & !down``). ``guard``:
    a :class:`ClockConstraint` or its text. ``resets``: the clocks set to 0. ``acc``: acceptance
    sets of the edge itself, beside those of its source (used by :func:`parallel`)."""

    source: Any
    target: Any
    event: Any
    guard: Any = None
    resets: Any = ()
    acc: frozenset = frozenset()

    def __post_init__(self):
        put = object.__setattr__
        ev = self.event
        if isinstance(ev, Formula):
            if not ev.is_boolean():
                raise ValueError("an edge label is a Boolean formula over events")
        else:
            ev = frozenset({ev}) if isinstance(ev, str) else frozenset(ev)
            if not ev or not all(isinstance(e, str) for e in ev):
                raise ValueError("an edge reads at least one event (names)")
        put(self, "event", ev)
        put(self, "guard", ClockConstraint.parse(self.guard))
        r = (self.resets,) if isinstance(self.resets, str) else self.resets
        put(self, "resets", frozenset(r))
        put(self, "acc", frozenset(int(i) for i in self.acc))

    def names(self) -> frozenset:
        """The events the label speaks of."""
        return self.event.atoms() if isinstance(self.event, Formula) else self.event

    def reads(self, letter: frozenset) -> bool:
        """Whether the edge reads this set of events."""
        if isinstance(self.event, Formula):
            return bool(letter) and self.event.evaluate(letter)
        return self.event == letter


@dataclass(frozen=True, eq=False)
class TimedAutomaton:
    """A timed automaton (Defs. 3.7, 3.10, 3.18).

    - ``locations``: names; ``initial``: one name or several; every clock starts at 0;
    - ``clocks``: names; ``edges``: :class:`TimedEdge` records;
    - ``events``: all event names (default: those on the edges);
    - which infinite runs are accepted, one of: ``accepting``, a set of locations of which one
      is visited infinitely often (Büchi, Def. 3.10); ``muller``, a family of sets of locations,
      one of which is exactly the set visited infinitely often (Def. 3.18); or neither: every
      infinite run is accepted;
    - ``strict``: letters have different times (Def. 3.1); False: they may have the same time.

    ``condition`` and ``marks`` hold this in one form: an :class:`~ddma.core.Acceptance` over
    numbered sets, and for each location the sets it belongs to; a run is judged by the edges it
    takes infinitely often, an edge belonging to the sets of its source and to its own
    (:attr:`TimedEdge.acc`). They may be given instead of ``accepting`` and ``muller``."""

    locations: tuple
    initial: Any
    clocks: tuple
    edges: tuple
    events: Any = None
    accepting: Any = None
    muller: Any = None
    strict: bool = True
    name: str = ""
    condition: Acceptance | None = None
    marks: Mapping | None = None

    def __post_init__(self):
        put = object.__setattr__
        locations, edges = tuple(self.locations), tuple(self.edges)
        clocks = (self.clocks,) if isinstance(self.clocks, str) else tuple(self.clocks)
        put(self, "locations", locations)
        put(self, "clocks", clocks)
        put(self, "edges", edges)
        if len(set(locations)) != len(locations) or len(set(clocks)) != len(clocks):
            raise ValueError("names of locations and of clocks must be different")
        known = set(locations)
        first = (self.initial,) if _is_in(self.initial, known) else tuple(self.initial)
        put(self, "initial", first)
        if not first or not set(first) <= known:
            raise ValueError("the initial locations must be locations")
        named = frozenset().union(*(e.names() for e in edges))
        events = named if self.events is None else frozenset(self.events)
        put(self, "events", events)
        for e in edges:
            if e.source not in known or e.target not in known:
                raise ValueError(f"edge {e.source!r} -> {e.target!r} has an unknown location")
            if not e.names() <= events:
                raise ValueError(f"unknown events {sorted(e.names() - events)}")
            used = set(e.guard.constants()) | e.resets
            if not used <= set(clocks):
                raise ValueError(f"unknown clocks {sorted(used - set(clocks))}")
        self._read_acceptance(known)

    def _read_acceptance(self, known):
        put = object.__setattr__
        given = [self.accepting is not None, self.muller is not None, self.condition is not None]
        if sum(given) > 1:
            raise ValueError("give one of accepting, muller and condition")
        if self.condition is not None:
            marks = {s: frozenset((self.marks or {}).get(s, ())) for s in self.locations}
            used = frozenset().union(*marks.values(), *(e.acc for e in self.edges))
            n = max(used | self.condition.sets(), default=-1) + 1
            put(self, "marks", marks)
            put(self, "n_sets", n)
            return
        if self.marks is not None or any(e.acc for e in self.edges):
            raise ValueError("marks and acceptance sets of edges need a condition")
        if self.accepting is not None:
            F = {self.accepting} if _is_in(self.accepting, known) else set(self.accepting)
            if not F <= known:
                raise ValueError("accepting locations must be locations")
            cond, n = Acceptance("Inf", set=0), 1
            marks = {s: frozenset({0} if s in F else ()) for s in self.locations}
        elif self.muller is not None:
            number = {s: i for i, s in enumerate(self.locations)}
            parts = []
            for F in self.muller:
                if not set(F) <= known:
                    raise ValueError("the Muller family must hold sets of locations")
                if F:
                    parts.append(_all(
                        Acceptance("Inf" if s in F else "Fin", set=i) for s, i in number.items()
                    ))  # fmt: skip
            cond, n = _any(parts), len(self.locations)
            marks = {s: frozenset({i}) for s, i in number.items()}
        else:
            cond, n, marks = Acceptance("t"), 0, {s: frozenset() for s in self.locations}
        put(self, "condition", cond)
        put(self, "marks", marks)
        put(self, "n_sets", n)

    def goal_needs(self) -> frozenset:
        """What a goal given by this automaton speaks of (:mod:`ddma.core.relation.goals`): the
        order of the events, and durations when a guard reads a clock."""
        timed = any(e.guard.constants() for e in self.edges)
        needs = {"order", "steps", "inputs", "any_direction", "every_run"}
        return frozenset(needs | ({"time"} if timed else set()))

    # ------------------------------------------------------------------ structure
    @cached_property
    def _out(self) -> dict:
        out: dict = {s: [] for s in self.locations}
        for i, e in enumerate(self.edges):
            out[e.source].append(i)
        return out

    @cached_property
    def scale(self) -> int:
        """The least number that makes every constant a whole number when multiplied by it
        (Lemma 4.1: this changes the unit of time, not the behaviour)."""
        return lcm(1, *(v.denominator for c in self._constants.values() for v in c))

    @cached_property
    def _constants(self) -> dict:
        out: dict = {x: frozenset() for x in self.clocks}
        for e in self.edges:
            for x, c in e.guard.constants().items():
                out[x] |= c
        return out

    @property
    def largest(self) -> tuple:
        """The largest constant :math:`c_x` of each clock, times :attr:`scale` (0 for a clock
        that no guard uses)."""
        return tuple(int(max(self._constants[x], default=0) * self.scale) for x in self.clocks)

    def is_deterministic(self) -> bool:
        """Def. 6.1: one initial location, and the guards of two edges that leave the same
        location and read the same letter never hold together."""
        if len(self.initial) != 1:
            return False
        for out in self._out.values():
            for i, j in itertools.combinations(out, 2):
                a, b = self.edges[i], self.edges[j]
                if (a.target, a.guard, a.resets, a.acc) == (b.target, b.guard, b.resets, b.acc):
                    continue  # the same move, listed twice
                if _common_letter(a, b, self.events) and (a.guard & b.guard).satisfiable():
                    return False
        return True

    def explicit(self, limit: int = 12) -> TimedAutomaton:
        """The same automaton with one edge per set of events in place of formulas (at most
        ``2**limit - 1`` letters)."""
        if not any(isinstance(e.event, Formula) for e in self.edges):
            return self
        if len(self.events) > limit:
            raise ValueError(f"labels over more than {limit} events are not listed")
        letters = _letters(self.events)
        edges = []
        for e in self.edges:
            if isinstance(e.event, Formula):
                edges += [replace(e, event=a) for a in letters if e.reads(a)]
            else:
                edges.append(e)
        return self._with(edges=tuple(edges))

    def _with(self, **changes) -> TimedAutomaton:
        base = {"locations": self.locations, "initial": self.initial, "clocks": self.clocks,
                "edges": self.edges, "events": self.events, "strict": self.strict,
                "name": self.name, "condition": self.condition, "marks": self.marks}  # fmt: skip
        return TimedAutomaton(**{**base, **changes})

    # ------------------------------------------------------------------ runs
    def run(self, word: Iterable) -> list:
        """All runs over a finite timed word (Def. 3.8): ``word`` lists pairs ``(event, time)``,
        an event being a name or a set of names. Returns one list per run with the
        configurations ``(location, clock values)`` from the start on; exact for whole numbers,
        fractions and decimals. No run: an empty list. Their number can double with every letter;
        :meth:`possible` answers whether there is one."""
        zero = tuple(Fraction(0) for _ in self.clocks)
        runs = [[(s, zero)] for s in self.initial]
        for letter, step in self._steps(word):
            runs = [[*r, z] for r in runs for z in self._next(r[-1], letter, step)]
        return runs

    def possible(self, word: Iterable) -> bool:
        """Whether some run reads the finite timed word (as :meth:`run`, one letter at a time)."""
        zero = tuple(Fraction(0) for _ in self.clocks)
        now = {(s, zero) for s in self.initial}
        for letter, step in self._steps(word):
            now = {y for z in now for y in self._next(z, letter, step)}
        return bool(now)

    def _steps(self, word):
        now = Fraction(0)
        for event, time in word:
            time = _number(time)
            if time < now or (self.strict and time == now):
                raise ValueError("times must grow" if self.strict else "times must not fall")
            yield frozenset({event}) if isinstance(event, str) else frozenset(event), time - now
            now = time

    def _next(self, z, letter, step) -> list:
        s, v = z
        v = tuple(x + step for x in v)
        values = dict(zip(self.clocks, v))
        edges = (self.edges[i] for i in self._out[s])
        return [(e.target, self._reset(v, e)) for e in edges
                if e.reads(letter) and e.guard.evaluate(values)]  # fmt: skip

    def _reset(self, values, edge) -> tuple:
        return tuple(
            Fraction(0) if x in edge.resets else v for x, v in zip(self.clocks, values)
        )  # fmt: skip

    # ------------------------------------------------------------------ constructions
    def region_automaton(self, max_states: int = 200_000) -> RegionAutomaton:
        """The region automaton (Def. 4.8), its reachable part."""
        return RegionAutomaton(self.explicit(), max_states)

    def is_empty(self) -> bool:
        """Whether no timed word is accepted (Thm. 4.16)."""
        return self.region_automaton().is_empty()

    def hybrid(self) -> HybridStep:
        """The automaton as a hybrid system of the core whose steps end with an event (step rule
        ``"until_event"``): one mode per location, all clocks at rate 1, one jump per edge, taken
        by the surroundings (Tabuada 2009, Sec. 7.2, reads a timed automaton this way). Clock
        values keep their unit. With ``strict`` a step must take a positive time, which the
        hybrid system itself does not say."""
        A = self.explicit()
        n = len(A.clocks)
        if n == 0:
            raise ValueError("a timed automaton without clocks is a finite automaton")
        region = Box(np.zeros(n), np.full(n, np.inf))
        flow = RateFlow(np.ones(n))
        number = {s: i for i, s in enumerate(A.locations)}
        jumps = tuple(
            ModeJump(
                number[e.source], number[e.target], ClockSet(e.guard, A.clocks),
                AffineReset.assign(n, {A.clocks.index(x): 0.0 for x in e.resets})
                if e.resets else None,
                chosen_by="environment", name=_letter_text(e.event),
            )
            for e in A.edges
        )  # fmt: skip
        k = len(A.locations)
        H = HybridSystem(
            modes=k, systems=(flow.system(region),) * k, jumps=jumps, flows=(flow.flow,) * k,
            initial=_Start(tuple(number[s] for s in A.initial), n), name=A.name or "timed",
        )  # fmt: skip
        return HybridStep(H, StepRule("until_event"))


def _is_in(x, names) -> bool:
    try:
        return x in names
    except TypeError:  # an unhashable collection of names
        return False


def _all(parts) -> Acceptance:
    out = Acceptance("t")
    for p in parts:
        out = p if out.op == "t" else out if p.op == "t" else Acceptance("and", (out, p))
    return out


def _any(parts) -> Acceptance:
    out = Acceptance("f")
    for p in parts:
        out = p if out.op == "f" else out if p.op == "f" else Acceptance("or", (out, p))
    return out


def _letters(events) -> list:
    names = sorted(events)
    return [frozenset(c) for k in range(1, len(names) + 1)
            for c in itertools.combinations(names, k)]  # fmt: skip


def _letter_text(letter) -> str:
    return "+".join(sorted(letter))


def _common_letter(a: TimedEdge, b: TimedEdge, events) -> bool:
    """Whether some nonempty set of events is read by both edges."""
    if not isinstance(a.event, Formula):
        return b.reads(a.event)
    if not isinstance(b.event, Formula):
        return a.reads(b.event)
    names = a.names() | b.names()
    if len(names) > 16:
        raise ValueError("labels over more than 16 events are not compared")
    # an event outside both formulas makes the empty choice a nonempty letter
    other = sorted(events - names)[:1]
    tries = _letters(names) + ([frozenset(other)] if other else [])
    return any(a.reads(v) and b.reads(v) for v in tries)


@dataclass(frozen=True)
class _Start:
    """The initial states of :meth:`TimedAutomaton.hybrid`: all clocks 0."""

    modes: tuple
    n: int

    def contains(self, z) -> bool:
        m, x = z
        return m in self.modes and bool(np.all(np.asarray(x) == 0))

    def to_dict(self) -> dict:
        return {"type": "clocks_zero", "modes": list(self.modes), "clocks": self.n}


# ---------------------------------------------------------------------- region automaton


@dataclass(frozen=True)
class TimedRun:
    """The start of an accepted run: ``word`` is the timed word as pairs (set of events, time),
    ``locations`` the locations visited (one more than events), ``repeats_from`` the number of
    letters after which the *order* of events repeats, with period ``period`` (the times do not
    repeat, but they grow without bound)."""

    word: tuple
    locations: tuple
    repeats_from: int
    period: int

    def __str__(self) -> str:
        letters = " ".join(f"{_letter_text(a)}@{float(t):g}" for a, t in self.word)
        return f"{letters} ... (repeats after {self.repeats_from}, period {self.period})"


class RegionAutomaton:
    """The reachable part of the region automaton (Def. 4.8) of ``automaton``, whose edges must
    read explicit sets of events (:meth:`TimedAutomaton.region_automaton` sees to it).

    ``states``: pairs (location, :class:`Region`), the initial ones first; regions are in the unit
    of time that makes every constant whole (:attr:`TimedAutomaton.scale`). ``src``, ``dst``:
    the ends of each edge; ``edge``: the edge of the timed automaton behind it; ``at``: the
    region in which it is taken, a time successor (Def. 4.6) of the source's region. Edges that
    differ only in ``at`` or ``edge`` are kept apart.

    ``colours`` (edges, sets): the acceptance sets of the automaton, then one per clock for
    "the clock is 0 or above its largest constant" at the source (Def. 4.11), then, unless the
    automaton is ``strict``, one for "time moves". ``progress`` asks for infinitely many visits
    to each of the latter ones."""

    def __init__(self, automaton: TimedAutomaton, max_states: int = 200_000):
        A = self.automaton = automaton
        self.largest = A.largest
        n = len(A.clocks)
        self.n_initial = len(A.initial)
        zero = Region((0,) * n, (0,) * n)
        # regions, guards and reset sets are numbered, so that each pair is worked out once
        regions, region_no = [zero], {zero: 0}

        def number(q):
            if q not in region_no:
                region_no[q] = len(regions)
                regions.append(q)
            return region_no[q]

        guards, resets = {}, {}
        moves: dict = {}
        for s, out in A._out.items():
            moves[s] = [
                (k, A.edges[k].target, guards.setdefault(A.edges[k].guard, len(guards)),
                 resets.setdefault(A.edges[k].resets, len(resets)))
                for k in out
            ]  # fmt: skip
        guards = list(guards)
        resets = [frozenset(A.clocks.index(x) for x in r) for r in resets]
        later: dict = {}
        holds: dict = {}
        after: dict = {}

        def met(b):  # which guards hold in region b
            point = dict(zip(A.clocks, (v / A.scale for v in regions[b].point())))
            return [bool(g.evaluate(point)) for g in guards]

        found = [(s, 0) for s in A.initial]
        index = {q: i for i, q in enumerate(found)}
        rows = []
        i = 0
        while i < len(found):
            s, alpha = found[i]
            if alpha not in later:
                later[alpha] = [number(q) for q in self.time_successors(regions[alpha])]
            for beta in later[alpha] if moves[s] else ():
                if beta not in holds:
                    holds[beta] = met(beta)
                ok = holds[beta]
                for k, target, g, r in moves[s]:
                    if not ok[g]:
                        continue
                    if (beta, r) not in after:
                        after[beta, r] = number(_reset_region(regions[beta], resets[r]))
                    q = (target, after[beta, r])
                    j = index.get(q)
                    if j is None:
                        if len(found) >= max_states:
                            raise MemoryError(f"more than {max_states} states (max_states)")
                        j = index[q] = len(found)
                        found.append(q)
                    rows.append((i, j, k, beta))
            i += 1
        states = [(s, regions[a]) for s, a in found]
        self.states = tuple(states)
        self._index = {q: i for i, q in enumerate(states)}
        self.src = np.array([r[0] for r in rows], np.int64)
        self.dst = np.array([r[1] for r in rows], np.int64)
        self.edge = np.array([r[2] for r in rows], np.int64)
        self.at = tuple(regions[r[3]] for r in rows)
        own = [sorted(A.marks[e.source] | e.acc) for e in A.edges]
        colours = np.zeros((len(rows), A.n_sets + n + (not A.strict)), bool)
        for r, k in enumerate(self.edge):
            colours[r, own[k]] = True
        free = np.array(
            [[k < 0 or (w == 0 and k == 0) for w, k in zip(q.whole, q.rank)] for _, q in states],
            bool,
        )
        self._free = free.reshape(len(states), n)
        colours[:, A.n_sets : A.n_sets + n] = self._free[self.src]
        if not A.strict:
            colours[:, -1] = [b != states[r[0]][1] or b.is_open for r, b in zip(rows, self.at)]
        self.colours = colours
        self.progress = _all(
            Acceptance("Inf", set=j) for j in range(A.n_sets, colours.shape[1])
        )  # fmt: skip

    @property
    def n_states(self) -> int:
        """Number of reachable states."""
        return len(self.states)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return self.src.size

    def time_successors(self, region: Region) -> tuple:
        """The regions that are entered as time passes, in this order (Def. 4.6). The region
        itself comes first when time can pass inside it, or when letters may have equal times."""
        out = [region] if region.is_open or not self.automaton.strict else []
        now = next_region(region, self.largest)
        while now is not None:
            out.append(now)
            now = next_region(now, self.largest)
        return tuple(out)

    def locate(self, location, values) -> int | None:
        """The state that holds the location with these clock values (None when that pair of
        location and region is not reachable)."""
        s = self.automaton.scale
        region = region_of([_number(v) * s for v in values], self.largest)
        return self._index.get((location, region))

    # ------------------------------------------------------------------ questions
    def lasso(self, condition: Acceptance | None = None) -> Lasso | None:
        """A progressive run (Def. 4.11) that satisfies ``condition`` (default: the automaton's
        own), as edge numbers, or None."""
        cond = self.automaton.condition if condition is None else condition
        return accepting_lasso(
            self.n_states, self.src, self.dst, self.colours, _all([cond, self.progress]),
            range(self.n_initial),
        )  # fmt: skip

    def is_empty(self) -> bool:
        """Whether the timed automaton accepts no timed word (Thm. 4.16)."""
        return self.lasso() is None

    def live(self, accepted: bool = False) -> np.ndarray:
        """(states,) bool: the states from which some run goes on for ever while time grows
        without bound; with ``accepted``, some accepted run (for a system from :func:`parallel`
        one in which every part takes part for ever). A reachable state outside has nowhere to
        go: the system is stuck, or can only go on with infinitely many events in finite time."""
        cond = _all([self.automaton.condition, self.progress]) if accepted else self.progress
        return accepting_states(self.n_states, self.src, self.dst, self.colours, cond)

    def timed_run(self, lasso: Lasso | None = None, letters: int | None = None) -> TimedRun | None:
        """A timed word behind a lasso (default: an accepted one; None when there is none), its
        first ``letters`` letters (default: the prefix and two rounds of the cycle).

        Lemma 4.13 says that times exist. ddma takes the middle of the delays that lead to the
        region wanted, or :math:`1` more than the least when there is no largest one; for a
        progressive lasso these times grow without bound (elementary, R-0184)."""
        lasso = self.lasso() if lasso is None else lasso
        if lasso is None:
            return None
        A = self.automaton
        n = len(lasso.prefix) + 2 * len(lasso.cycle) if letters is None else int(letters)
        values, now = [Fraction(0)] * len(A.clocks), Fraction(0)
        word, visited = [], [self.states[lasso.start][0]]
        for r in lasso.edges(n):
            e = A.edges[self.edge[r]]
            wait = _delay(values, self.at[r], self.largest, A.strict)
            now += wait
            values = [Fraction(0) if x in e.resets else v + wait
                      for x, v in zip(A.clocks, values)]  # fmt: skip
            word.append((e.event, now / A.scale))
            visited.append(e.target)
        return TimedRun(tuple(word), tuple(visited), len(lasso.prefix), len(lasso.cycle))

    # ------------------------------------------------------------------ core records
    @cached_property
    def letters(self) -> tuple:
        """The sets of events on the edges, sorted: the inputs of :meth:`finite_transitions`."""
        found = {e.event for e in self.automaton.edges}
        return tuple(sorted(found, key=lambda a: (len(a), sorted(a))))

    def finite_transitions(self) -> ExplicitTransitions:
        """The region automaton as a finite transition system: inputs are the letters
        (:attr:`letters`). Its ``progress`` slot says, for each clock, that no run stays for ever
        where that clock is running and not above its largest constant (Def. 4.11)."""
        n, m = self.n_states, len(self.letters)
        number = {a: i for i, a in enumerate(self.letters)}
        letter = np.array([number[self.automaton.edges[k].event] for k in self.edge], np.int64)
        rows = np.unique(np.stack([self.src * m + letter, self.dst], axis=1), axis=0)
        count = np.bincount(rows[:, 0], minlength=n * m)
        ptr = np.concatenate([[0], np.cumsum(count)])
        out = ExplicitTransitions((count > 0).reshape(n, m), ptr, rows[:, 1])
        out.progress = self.progress_facts()
        return out

    def progress_facts(self) -> tuple:
        """One fact for each clock that is ever seen strictly above 0 and at most :math:`c_x`
        (Def. 4.11): a clock that stays there from some event on is never set back, so less than
        :math:`c_x` time passes, which Def. 3.1 excludes. With equal times allowed (``strict`` is
        False) a run may obey all facts while time stands still; the condition "time moves" is about
        edges and not among the facts (:attr:`colours` has it)."""
        facts = []
        for i, x in enumerate(self.automaton.clocks):
            inside = ~self._free[:, i]
            if inside.any() and self.letters:
                c = Fraction(self.largest[i], self.automaton.scale)
                facts.append(ProgressFact(
                    inside, np.ones(len(self.letters), bool), "computed", True,
                    statement=f"no run in which time grows without bound stays for ever where "
                    f"0 < {x} <= {c}: {x} would never be set back to 0 and time would stay "
                    f"bounded ({SOURCE}, Def. 4.11)",
                    parameters={"clock": x, "largest_constant": str(c)}, source=SOURCE,
                ))  # fmt: skip
        return tuple(facts)

    def untimed(self) -> Automaton:
        """The finite automaton of Thm. 4.14 for the orders of events of the accepted timed
        words: the region automaton with the condition that the run is progressive added. Its
        propositions are the events, its edges ask for exactly one set of them."""
        aps = tuple(sorted(self.automaton.events))
        text = {a: _exactly(a, aps) for a in self.letters}
        merged: dict = {}
        for r, k in enumerate(self.edge):
            key = (int(self.src[r]), int(self.dst[r]), self.automaton.edges[k].event,
                   frozenset(np.flatnonzero(self.colours[r]).tolist()))  # fmt: skip
            merged[key] = None
        return Automaton(
            n_states=self.n_states, initial=tuple((i,) for i in range(self.n_initial)), aps=aps,
            n_sets=self.colours.shape[1],
            acceptance=_all([self.automaton.condition, self.progress]),
            edges=tuple(Edge(s, text[a], (t,), acc) for s, t, a, acc in merged),
            name=f"orders of events of {self.automaton.name or 'a timed automaton'}",
            state_names=tuple(f"{s}: {q.describe(self.automaton.clocks)}" for s, q in self.states),
        )  # fmt: skip

    def as_abstraction(self) -> Abstraction:
        """The region automaton as an abstraction of the timed automaton
        (:meth:`TimedAutomaton.hybrid`): each run of one has a run of the other with the same
        locations and events, whatever the times (relation kind ``time_abstract_simulation``,
        both ways). The output is the number of the location."""
        A = self.automaton
        number = {s: i for i, s in enumerate(A.locations)}
        Y = IndexSet(len(A.locations))
        concrete = replace(A.hybrid(), output_space=Y, output_map=_mode_of)
        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=Y, initial=IndexSet(self.n_initial),
            output_map=_LocationOf(np.array([number[s] for s, _ in self.states])),
            name="T_regions",
        )  # fmt: skip
        relation = Relation(
            "time_abstract_simulation", "concrete", Equal(), witness=RegionMembership(self),
            two_sided=True,
        )  # fmt: skip
        sources = (Citation(SOURCE, "Def. 4.3, 4.6, 4.8, Lemma 4.13"),)
        g = Guarantee(
            RelationHolds(relation), assumptions=(_delays(A.strict),), sources=sources,
            results=(THEORY,), time_scope=TimeScope("event_order"),
            note="about the order of events; an endless run of the region automaton has times "
            "that grow without bound only if it obeys the progress facts",
        )  # fmt: skip
        parameters = {"clocks": list(A.clocks), "scale": A.scale, "largest": list(self.largest),
                      "strict": A.strict}  # fmt: skip
        method = Method("ddma.methods.timed_automata", sources, parameters)
        return Abstraction(concrete, abstract, relation, (g,), method)


def _delays(strict: bool) -> Assumption:
    """What the model takes for granted about the times of two events, for the guarantees."""
    if strict:
        text = f"events that are not in one set never have the same time ({SOURCE}, Def. 3.1)"
        return Assumption("positive_delays", text, origin="given", certified=True)
    text = "events may have the same time"
    return Assumption("delays", text, origin="given", certified=True)


def _exactly(letter, aps) -> Formula:
    out = None
    for a in aps:
        f = Formula.ap(a) if a in letter else Formula("not", (Formula.ap(a),))
        out = f if out is None else Formula("and", (out, f))
    return out


def _delay(values, region: Region, largest, strict: bool) -> Fraction:
    """A delay that brings the clock values into ``region``, which must be a time successor of
    their region: the only one, else the middle of the possible ones, else (no largest one) the
    least plus 1."""
    lo, hi, exact = Fraction(0), None, None
    for v, w, r, c in zip(values, region.whole, region.rank, largest):
        if r == 0:
            exact = w - v
        elif r < 0:
            lo = max(lo, c - v)
        else:
            lo = max(lo, w - v)
            hi = w + 1 - v if hi is None else min(hi, w + 1 - v)
    wait = exact if exact is not None else lo + 1 if hi is None else (lo + hi) / 2
    if (
        wait < 0
        or (strict and wait == 0)
        or region_of([v + wait for v in values], largest) != region
    ):  # pragma: no cover - guards the construction
        raise RuntimeError("no delay leads to the region")
    return wait


def _mode_of(z) -> Any:
    return z[0]


@dataclass(frozen=True, eq=False)
class _LocationOf:
    location: np.ndarray

    def __call__(self, q):
        return self.location[q]


@dataclass(frozen=True, eq=False)
class RegionMembership:
    """The relation between a state :math:`(s, \\nu)` of a timed automaton (a mode number and
    clock values) and the state of the region automaton with the same location whose region holds
    :math:`\\nu`."""

    regions: RegionAutomaton
    name: str = field(default="region_membership", init=False)

    def abstract_state(self, z):
        """The number of the state related to ``z = (mode, clock values)``, None when it is not
        reachable."""
        m, x = z
        return self.regions.locate(self.regions.automaton.locations[int(m)], np.ravel(x))

    def contains(self, z, q) -> bool:
        """Whether ``z`` and state ``q`` are related."""
        found = self.abstract_state(z)
        return found is not None and found == int(q)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.regions.n_states}


# ---------------------------------------------------------------------- systems of parts


def _own_clocks(parts) -> list:
    """The parts with clock names made different: a name used twice gets the part's number."""
    count: dict = {}
    for A in parts:
        for x in A.clocks:
            count[x] = count.get(x, 0) + 1
    out = []
    taken = set(count)
    for i, A in enumerate(parts):
        names = {}
        for x in A.clocks:
            new = x
            if count[x] > 1:
                new = f"{x}_{i + 1}"
                while new in taken:
                    new += "_"
                taken.add(new)
            names[x] = new
        if all(k == v for k, v in names.items()):
            out.append(A)
            continue
        edges = tuple(replace(e, guard=e.guard.rename(names),
                              resets=frozenset(names[x] for x in e.resets))
                      for e in A.edges)  # fmt: skip
        out.append(A._with(clocks=tuple(names.values()), edges=edges))
    return out


def parallel(components, name: str = "") -> TimedAutomaton:
    """Timed automata that run side by side (Sec. 7.3 and 7.4 of the source; for equal event sets
    the intersection of Thm. 3.15).

    At each instant a nonempty set of events happens. A part that knows some of them must have an
    edge that reads exactly those it knows; the other parts wait. A timed word is accepted when
    each part accepts what it sees, and sees infinitely many events. Locations are tuples; clocks
    whose name is used by several parts get the part's number added (each part has its own)."""
    parts = _own_clocks([A.explicit() for A in components])
    if not parts:
        raise ValueError("at least one part is needed")
    if len({A.strict for A in parts}) > 1:
        raise ValueError("the parts must agree on strict")
    base, takes = [], 0
    for A in parts:
        base.append(takes)
        takes += A.n_sets + 1  # the last one: the part takes an edge
    first = list(itertools.product(*(A.initial for A in parts)))
    locations, edges = list(first), []
    seen = set(first)
    events = frozenset().union(*(A.events for A in parts))
    i = 0
    while i < len(locations):
        s = locations[i]
        i += 1
        for letter, picks in _joint_moves(parts, s):
            guard, resets, acc, target = ClockConstraint("true"), frozenset(), set(), list(s)
            for k, pick in enumerate(picks):
                acc |= {base[k] + j for j in parts[k].marks[s[k]]} if pick is not None else set()
                if pick is not None:
                    e = parts[k].edges[pick]
                    guard, resets, target[k] = guard & e.guard, resets | e.resets, e.target
                    acc |= {base[k] + j for j in e.acc} | {base[k] + parts[k].n_sets}
            if not guard.satisfiable():
                continue
            t = tuple(target)
            if t not in seen:
                seen.add(t)
                locations.append(t)
            edges.append(TimedEdge(s, t, letter, guard, resets, frozenset(acc)))
    condition = _all(
        c for A, b in zip(parts, base)
        for c in (A.condition.shifted(b), Acceptance("Inf", set=b + A.n_sets))
    )  # fmt: skip
    return TimedAutomaton(
        tuple(locations), tuple(first), tuple(x for A in parts for x in A.clocks), tuple(edges),
        events=events, strict=parts[0].strict, condition=condition, marks={},
        name=name or " || ".join(A.name or str(k + 1) for k, A in enumerate(parts)),
    )  # fmt: skip


def _joint_moves(parts, s):
    """The letters of the parts' joint moves from ``s`` with one edge number per part, None for
    a part that waits."""
    moves = [(frozenset(), frozenset(), ())]  # letter so far, events known so far, picks
    for A, loc in zip(parts, s):
        longer = []
        for letter, known, picks in moves:
            for k in (None, *A._out[loc]):
                mine = frozenset() if k is None else A.edges[k].event
                if letter & A.events == mine & known:
                    longer.append((letter | mine, known | A.events, (*picks, k)))
        moves = longer
    return [(a, p) for a, _, p in moves if a]


# ---------------------------------------------------------------------- verification


@dataclass(frozen=True, eq=False)
class TimedCheck:
    """What :func:`check` found. ``holds``; ``counterexample``: the start of a run of the system
    that the specification rejects (None when it holds), its locations being pairs (system,
    specification), with None for "the specification has no edge for this"; ``regions``: the
    region automaton searched; ``guarantee``: the claim when it holds, else None."""

    holds: bool
    counterexample: TimedRun | None
    regions: RegionAutomaton
    guarantee: Guarantee | None

    def __bool__(self) -> bool:
        return self.holds


def check(
    system: TimedAutomaton, specification: TimedAutomaton, max_states: int = 200_000
) -> TimedCheck:
    """Whether every timed word of ``system`` is accepted by the deterministic timed automaton
    ``specification`` (Thm. 6.6; Thm. 7.8 for a system from :func:`parallel`).

    The two run side by side; the specification is watched for a missing edge or a run that it
    does not accept, and the region automaton of the pair is searched for such a run. The
    specification may know fewer events than the system: it then does not see the others and waits
    where it is, and the location in which it waits for ever counts as visited infinitely often.
    An event that it knows and has no edge for is a violation, so list only the events it is
    about.

    A specification from :func:`parallel` accepts only timed words in which each of its parts sees
    infinitely many events, so it can reject a system that meets every part by itself. To ask for
    several properties, check them one by one. If such a specification knows fewer events than the
    system, it is refused, because waiting for ever would have no clear meaning.
    ``max_states``: as in :meth:`TimedAutomaton.region_automaton`."""
    S, P = _own_clocks([system.explicit(), specification])
    if S.strict != P.strict:
        raise ValueError("system and specification must agree on strict")
    if not P.is_deterministic():
        raise ValueError(
            "the specification is not deterministic: whether every run of the system meets it is "
            f"then undecidable in general ({SOURCE}, Thm. 5.2)"
        )
    if not P.events <= S.events:
        raise ValueError(f"the system never does {sorted(P.events - S.events)}")
    if P.events != S.events and any(e.acc for e in P.edges):
        raise ValueError(
            "a specification with acceptance sets on its edges (from parallel) must know all "
            "events of the system: check its parts one by one"
        )
    base, sink = S.n_sets, S.n_sets + P.n_sets
    first = [(s, P.initial[0]) for s in S.initial]
    locations, seen, edges = list(first), set(first), []
    i = 0
    while i < len(locations):
        s, p = locations[i]
        i += 1
        own = {sink} if p is None else {base + j for j in P.marks[p]}
        for k in S._out[s]:
            e = S.edges[k]
            seen_part = e.event & P.events
            marks = S.marks[s] | e.acc | own
            if p is None or not seen_part:
                options = [(p, e.guard, e.resets, frozenset())]
            else:
                options, missing = [], e.guard
                for j in P._out[p]:
                    f = P.edges[j]
                    if f.reads(seen_part):
                        acc = frozenset(base + a for a in f.acc)
                        options.append((f.target, e.guard & f.guard, e.resets | f.resets, acc))
                        missing = missing & ~f.guard
                options.append((None, missing, e.resets, frozenset()))
            for target, guard, resets, acc in options:
                if not guard.satisfiable():
                    continue
                t = (e.target, target)
                if t not in seen:
                    seen.add(t)
                    locations.append(t)
                edges.append(TimedEdge((s, p), t, e.event, guard, resets, marks | acc))
    rejected = _any([P.condition.negation().shifted(base), Acceptance("Inf", set=sink)])
    pair = TimedAutomaton(
        tuple(locations), tuple(first), S.clocks + P.clocks, tuple(edges), events=S.events,
        strict=S.strict, condition=_all([S.condition, rejected]), marks={},
        name=f"{S.name or 'system'} against {P.name or 'specification'}",
    )  # fmt: skip
    regions = pair.region_automaton(max_states)
    bad = regions.timed_run()
    guarantee = None
    if bad is None:
        guarantee = Guarantee(
            SpecificationSatisfied(P.name or "timed automaton"),
            assumptions=(_delays(S.strict),),
            sources=(Citation(SOURCE, "Thm. 6.6, Thm. 7.8"),), results=(THEORY,),
            time_scope=TimeScope("all_times"),
            note="no controller: every run of the given system in which time grows without bound",
        )  # fmt: skip
    return TimedCheck(bad is None, bad, regions, guarantee)
