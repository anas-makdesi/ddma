r"""Goals with deadlines, and the harder goal a model must meet when the real system may be a
little early or late (core part 11b).

"The gate is closed within 5 s after the alarm" is, at every move,
``alarm -> eventually(closed, 0, 5)``. A :class:`TimedFormula` is such a goal: a formula of
linear temporal logic whose until and release may carry an interval of times, read at the moves
of a run (:math:`t_i` is the time of move :math:`i`):

.. math:: \varphi\, U_{[a, b]}\, \psi \text{ at } i \iff \exists j \ge i:\ t_j - t_i \in [a, b],\
   \psi \text{ at } j,\ \varphi \text{ at all } k \text{ with } i \le k < j,

and release is its dual. With ``since="start"`` the interval bounds :math:`t_j` itself, the time
since the start of the run.

**The harder goal** (R-0237, new in part). Let the real system be at most :math:`e` early and
:math:`l` late against the clock of the model (:class:`~ddma.core.TimeTolerance`), move by move.
The clocks agree at the start, so a real run meets a goal if the model's run meets it with these
intervals instead of :math:`[a, b]`:

====================  =======================  =========================
interval counted      must happen (until)      must hold (release)
====================  =======================  =========================
from the start        [a + e, b - l]           [a - l, b + e]
from another event    [a + e + l, b - e - l]   [a - e - l, b + e + l]
====================  =======================  =========================

A lower end 0 stays 0, because time does not run backwards. Order and number of moves stay as
they are.

**What is published.** With one tolerance for both directions, :math:`e = l`: the rules from
another event, which take it off twice ([henzinger2005quantifying]; [florescu2006towards],
Sec. 2.3, after Huang, Voeten and Geilen 2003), and the rules from the start
([quesel2011crossing], Thm. 2; as harder goals in [quesel2013similarity], Remarks 4 and 5). That
theorem uses a single tolerance also for an interval counted from another event, which is too
little. Added here, by elementary steps: separate limits, both ways of counting in one goal, and
the count of moves. A system that is only late or only early then needs the smaller change.

The formulas speak of outputs. A set that reads the clock itself is not moved by these rules, so
write every time as a limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..relation.delays import _DOWN, _UP, TimeTolerance, _exact, _sum
from .ltl import Formula, parse_ltl

__all__ = ["DeadlineTooShort", "TimedFormula", "always", "eventually", "release", "until"]

_ARITY = {"true": 0, "false": 0, "ap": 0, "not": 0, "and": 2, "or": 2, "X": 1, "U": 2, "R": 2}
_DUAL = {"true": "false", "false": "true", "ap": "not", "not": "ap", "and": "or", "or": "and",
         "X": "X", "U": "R", "R": "U"}  # fmt: skip


class DeadlineTooShort(ValueError):
    """The tolerance is longer than the deadline leaves room for: the rules give no interval. The
    goal may still be possible; ddma then says nothing."""


@dataclass(frozen=True)
class TimedFormula:
    """A goal with deadlines (module docstring), always kept with negations at the names only.

    ``op``: ``"true"``, ``"false"``, ``"ap"`` and ``"not"`` (the set ``name``, or outside it),
    ``"and"``, ``"or"``, ``"X"``, ``"U"``, ``"R"``. ``U`` and ``R`` have the interval
    :math:`[` ``lo``, ``hi`` :math:`]`, counted ``since`` ``"now"`` or ``"start"``. Build goals
    with :func:`eventually`, :func:`always`, :func:`until`, :func:`release`, :meth:`of` and the
    operators ``&``, ``|``, ``~`` and :meth:`implies`."""

    op: str
    args: tuple = ()
    name: str | None = None
    lo: float = 0.0
    hi: float = math.inf
    since: str = "now"

    def __post_init__(self):
        if self.op not in _ARITY:
            raise ValueError(f"unknown operator {self.op!r}")
        if len(self.args) != _ARITY[self.op] or not all(
            isinstance(a, TimedFormula) for a in self.args
        ):
            raise TypeError(f"{self.op} takes {_ARITY[self.op]} timed formulas")
        if (self.op in ("ap", "not")) != bool(self.name):
            raise ValueError("exactly 'ap' and 'not' carry a name")
        if self.since not in ("now", "start"):
            raise ValueError("since must be 'now' or 'start'")
        lo, hi = float(self.lo), float(self.hi)
        if not (0 <= lo < math.inf and lo <= hi):
            raise ValueError("an interval [lo, hi] needs 0 <= lo <= hi and a finite lo")
        if self.op not in ("U", "R") and (lo, hi, self.since) != (0.0, math.inf, "now"):
            raise ValueError("only until and release carry an interval")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    # ------------------------------------------------------------------ building
    @classmethod
    def of(cls, goal) -> TimedFormula:
        """A goal without deadlines (LTL text or :class:`~ddma.core.Formula`) as a timed
        formula; a timed formula is returned as it is."""
        if isinstance(goal, TimedFormula):
            return goal
        f = parse_ltl(goal) if isinstance(goal, str) else goal
        if not isinstance(f, Formula):
            raise TypeError(f"cannot read {type(goal).__name__} as a timed formula")
        return _from_ltl(f.nnf())

    def __and__(self, other) -> TimedFormula:
        return TimedFormula("and", (self, TimedFormula.of(other)))

    def __or__(self, other) -> TimedFormula:
        return TimedFormula("or", (self, TimedFormula.of(other)))

    def __invert__(self) -> TimedFormula:
        """The negation, for runs without an end (on a run that stops, the next move of
        neither ``X a`` nor its negation exists)."""
        return replace(self, op=_DUAL[self.op], args=tuple(~a for a in self.args))

    def implies(self, other) -> TimedFormula:
        """``self -> other``."""
        return ~self | other

    # ------------------------------------------------------------------ reading
    def atoms(self) -> frozenset[str]:
        """The names the goal uses."""
        own = {self.name} if self.name else set()
        return frozenset(own.union(*(a.atoms() for a in self.args)))

    def _nodes(self):
        yield self
        for a in self.args:
            yield from a._nodes()

    @property
    def has_deadlines(self) -> bool:
        """Whether some interval bounds a time."""
        return any(n.op in ("U", "R") and (n.lo, n.hi) != (0.0, math.inf) for n in self._nodes())

    def goal_needs(self) -> frozenset:
        """What a relation must keep for this goal (:func:`ddma.core.goal_needs`)."""
        out = {"order", "any_direction", "every_run"}
        if any(n.op == "X" for n in self._nodes()):
            out.add("steps")
        if self.has_deadlines:
            out.add("time")
        return frozenset(out)

    def __str__(self) -> str:
        if self.op in ("true", "false"):
            return self.op
        if self.name:
            return ("!" if self.op == "not" else "") + self.name
        if self.op == "X":
            return f"X {self.args[0]}"
        op = {"and": "&", "or": "|"}.get(self.op, self.op)
        if (self.lo, self.hi) != (0.0, math.inf):
            op += f"[{self.lo:.15g},{self.hi:.15g}]" + (
                " from start" if self.since == "start" else ""
            )
        a, b = self.args
        if self.op == "U" and a.op == "true":
            return f"(F{op[1:]} {b})"
        if self.op == "R" and a.op == "false":
            return f"(G{op[1:]} {b})"
        return f"({a} {op} {b})"

    def holds(self, times, labels, at: int = 0) -> bool:
        """Whether a recorded run meets the goal at move ``at``. ``times``: the time of each
        move, not decreasing; ``labels``: for each move the names of the sets that contain the
        output. On a run that stops, what must happen has to happen before the end, and what must
        hold is asked up to the end."""
        t = [_exact(v) for v in times]
        if len(t) != len(labels) or any(b < a for a, b in zip(t, t[1:])):
            raise ValueError("one label set per time, and times that do not decrease")
        if not 0 <= at < len(t):
            raise ValueError("the run has no such move")
        return self._value(t, [frozenset(s) for s in labels])[at]

    def _value(self, t, labels) -> list:
        n = len(t)
        if self.op in ("true", "false"):
            return [self.op == "true"] * n
        if self.name:
            return [(self.name in s) == (self.op == "ap") for s in labels]
        vals = [a._value(t, labels) for a in self.args]
        if self.op == "X":
            return [*vals[0][1:], False]
        p, q = vals
        if self.op in ("and", "or"):
            return [(x and y) if self.op == "and" else (x or y) for x, y in zip(p, q)]
        if self.op == "R":  # not (not p U not q)
            p, q = [not x for x in p], [not x for x in q]
        lo, hi = _exact(self.lo), None if math.isinf(self.hi) else _exact(self.hi)
        out = []
        for i in range(n):
            zero, found = (0 if self.since == "start" else t[i]), False
            for j in range(i, n):
                d = t[j] - zero
                if hi is not None and d > hi:
                    break
                if d >= lo and q[j]:
                    found = True
                    break
                if not p[j]:
                    break
            out.append(found)
        return [not x for x in out] if self.op == "R" else out

    # ------------------------------------------------------------------ the harder goal
    def harder(self, tolerance: TimeTolerance) -> TimedFormula:
        """The goal the model must meet so that a real system within ``tolerance`` of its clock
        meets this one (table in the module docstring; R-0237, new). Raises
        :class:`DeadlineTooShort` when an interval has no time left."""
        return self._harder(tolerance, True)

    def _harder(self, tol, at_start) -> TimedFormula:
        if self.op in ("X", "U", "R"):
            args = tuple(a._harder(tol, False) for a in self.args)
        else:
            args = tuple(a._harder(tol, at_start) for a in self.args)
        if self.op not in ("U", "R") or tol.exact:
            return replace(self, args=args)
        # up to the first temporal operator "now" is the start, where the clocks agree
        if at_start or self.since == "start":
            early, late = tol.early, tol.late
        else:
            early = late = tol.width
        if self.op == "U":
            lo = _sum(self.lo, early, toward=_UP) if self.lo > 0 else 0.0
            hi = _sum(self.hi, -late, toward=_DOWN)
            if hi < lo:
                raise DeadlineTooShort(
                    f"[{self.lo:.15g}, {self.hi:.15g}] leaves the model no time when the real "
                    f"system may be {tol.describe()}"
                )
        else:
            lo = max(0.0, _sum(self.lo, -late, toward=_DOWN))
            hi = _sum(self.hi, early, toward=_UP)
        return replace(self, args=args, lo=lo, hi=hi)

    # ------------------------------------------------------------------ counting moves
    def in_moves(self, period: float, max_moves: int = 100) -> Formula:
        """The same goal as an LTL formula, for a model in which every move takes the time
        ``period``: :math:`[a, b]` becomes the moves :math:`\\lceil a/P \\rceil` to
        :math:`\\lfloor b/P \\rfloor`, written out with the next operator [elementary]. So a
        solver for LTL can find a controller, and the model stores no clock. The formula grows
        with the number of moves; more than ``max_moves`` is an error. On a run that stops, the next
        operator asks for a next move, so the result can ask for more than :meth:`holds`."""
        if not 0 < period < math.inf:
            raise ValueError("period must be a positive finite time")
        return self._in_moves(_exact(period), max_moves, True)

    def _in_moves(self, P, most, at_start) -> Formula:
        make = Formula.make
        if self.op in ("true", "false"):
            return make(self.op)
        if self.name:
            a = Formula.ap(self.name)
            return a if self.op == "ap" else make("not", a)
        if self.op in ("and", "or"):
            return make(self.op, *(a._in_moves(P, most, at_start) for a in self.args))
        p, *rest = (a._in_moves(P, most, False) for a in self.args)
        if self.op == "X":
            return make("X", p)
        q, until_ = rest[0], self.op == "U"
        bounded = (self.lo, self.hi) != (0.0, math.inf)
        if bounded and self.since == "start" and not at_start:
            raise ValueError(
                "a time counted from the start inside another temporal operator needs the clock; "
                "it cannot be written as a number of moves from now"
            )
        first = math.ceil(_exact(self.lo) / P)
        last = None if math.isinf(self.hi) else math.floor(_exact(self.hi) / P)
        if last is not None and last < first:  # no move falls into the interval
            return make("false" if until_ else "true")
        if max(first, last or 0) > most:
            raise ValueError(f"the interval spans more than max_moves={most} moves")
        # until: q now, or p now and the rest later; release: q now, and p now or the rest later
        inner, outer = ("and", "or") if until_ else ("or", "and")
        free = p.op == ("true" if until_ else "false")

        def later(f):
            return make("X", f) if free else make(inner, p, make("X", f))

        if last is None:
            f = make("F" if until_ else "G", q) if free else make(self.op, p, q)
            k = first
        else:
            f = q
            for _ in range(last - first):
                f = make(outer, q, later(f))
            k = first
        for _ in range(k):
            f = later(f)
        return f

    def to_dict(self) -> dict:
        """Plain-data form; an open end is the string ``"inf"``."""
        d: dict = {"op": self.op}
        if self.name:
            d["name"] = self.name
        if self.op in ("U", "R"):
            d["interval"] = [self.lo, "inf" if math.isinf(self.hi) else self.hi]
            d["since"] = self.since
        d["args"] = [a.to_dict() for a in self.args]
        return d


def _from_ltl(f: Formula) -> TimedFormula:
    if f.op in ("true", "false"):
        return TimedFormula(f.op)
    if f.op == "ap":
        return TimedFormula("ap", name=f.name)
    if f.op == "not":
        return TimedFormula("not", name=f.args[0].name)
    a = tuple(map(_from_ltl, f.args))
    if f.op == "F":
        return TimedFormula("U", (TimedFormula("true"), *a))
    if f.op == "G":
        return TimedFormula("R", (TimedFormula("false"), *a))
    if f.op == "W":  # p W q == q R (p | q)
        return TimedFormula("R", (a[1], a[0] | a[1]))
    if f.op == "M":  # p M q == q U (p & q)
        return TimedFormula("U", (a[1], a[0] & a[1]))
    return TimedFormula(f.op, a)


def until(p, q, lo: float = 0.0, hi: float = math.inf, *, since: str = "now") -> TimedFormula:
    """``q`` happens at some time in [``lo``, ``hi``], and ``p`` holds until then."""
    return TimedFormula("U", (TimedFormula.of(p), TimedFormula.of(q)), None, lo, hi, since)


def release(p, q, lo: float = 0.0, hi: float = math.inf, *, since: str = "now") -> TimedFormula:
    """``q`` holds at all times in [``lo``, ``hi``], up to and including a move with ``p`` if
    there is one."""
    return TimedFormula("R", (TimedFormula.of(p), TimedFormula.of(q)), None, lo, hi, since)


def eventually(q, lo: float = 0.0, hi: float = math.inf, *, since: str = "now") -> TimedFormula:
    """``q`` happens at some time in [``lo``, ``hi``]."""
    return until("true", q, lo, hi, since=since)


def always(q, lo: float = 0.0, hi: float = math.inf, *, since: str = "now") -> TimedFormula:
    """``q`` holds at all times in [``lo``, ``hi``]."""
    return release("false", q, lo, hi, since=since)
