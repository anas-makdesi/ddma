"""Timed automata checked with zones: which locations can be reached (Behrmann et al. 2006).

Source: `behrmann2006lower` (Int. J. Software Tools for Technology Transfer 8(3), 2006), read in
full in the authors' version; its numbering is used here. Theory register: R-0220. It answers a
smaller question than :mod:`ddma.methods.timed_automata` (Alur and Dill 1994), which locations can
be reached, and is much faster when there are many clocks or large constants. The method *checks* a
given system, it builds no controller.

**Zones** (Sec. 2, :class:`Zone`). A zone is the set of clock readings that meet some bounds
:math:`x_i - x_j \\le c` or :math:`< c`; :math:`x_0` stands for 0, so bounds on one clock are
included. Letting time pass, a guard and a reset turn a zone into a zone. So the readings with
which a location can be left are found step by step, for whole sets at once (Def. 3).

**Extrapolation** (Sec. 4, :func:`extrapolate`). There may be infinitely many such zones. A bound
beyond the largest number that the clock is compared with is therefore dropped or loosened. The
source's idea is to keep two numbers per clock: :math:`L(x)`, the largest one in a comparison from
below (:math:`x \\ge c`, :math:`x > c`), and :math:`U(x)`, the largest one in a comparison from
above. The readings that are added this way can do nothing that one of the old ones could not do
(Lemma 3, Prop. 2). So the locations found are exactly the reachable ones (Thm. 1).

**Numbers per location** (:func:`clock_bounds`). :math:`L` and :math:`U` may differ from location to
location: only comparisons that can still be met before the clock is set back to 0 count
(`behrmann2003static`; the source uses this in Sec. 7).

Only finite runs are looked at. A location counts as reachable also when no endless run with
growing time goes on from there; endless runs need the region automaton.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    Citation,
    Equal,
    ExplicitTransitions,
    FiniteTransitionSystem,
    Formula,
    Guarantee,
    IndexSet,
    Method,
    Relation,
    RelationHolds,
    SpecificationSatisfied,
    TimeScope,
)
from .timed_automata import (
    ClockConstraint,
    TimedAutomaton,
    _delays,
    _is_in,
    _letter_text,
    _letters,
    _LocationOf,
    _mode_of,
)

__all__ = [
    "EXTRAPOLATIONS",
    "ClockBounds",
    "Zone",
    "ZoneGraph",
    "ZoneMembership",
    "ZoneReach",
    "ZoneRun",
    "clock_bounds",
    "extrapolate",
    "reach",
    "simulated",
    "with_invariants",
]

SOURCE = "behrmann2006lower"
THEORY = "R-0220"

EXTRAPOLATIONS = ("M", "M+", "LU", "LU+")
"""The four operators of Sec. 4: one or two numbers per clock; ``+``: with the rule that also
drops the differences of a clock that is above its number in the whole zone."""

# A bound (c, <) is stored as 2 c, a bound (c, <=) as 2 c + 1: the smaller number is the tighter
# bound. No bound is INF, no comparison (L or U) is NEVER.
INF = 1 << 60
NEVER = -(1 << 50)
_LARGEST = 1 << 40
_ZERO = 1  # (0, <=)


# ---------------------------------------------------------------------- bound matrices


def _add(a, b):
    """The sum of two bounds (Sec. 2)."""
    return np.where((a >= INF) | (b >= INF), INF, a + b - ((a | b) & 1))


def _close(D):
    """The normal form (all shortest paths) of the matrices ``D`` (..., n + 1, n + 1); an empty
    zone gets a diagonal entry below (0, <=)."""
    D = D.copy()
    for k in range(D.shape[-1]):
        D = np.minimum(D, _add(D[..., :, k, None], D[..., None, k, :]))
    return D


def _empty(D):
    return (np.diagonal(D, axis1=-2, axis2=-1) < _ZERO).any(axis=-1)


def _meet(D, upper, lower):
    """Normal forms ``D`` with the bounds ``upper`` on :math:`x_i - x_0` and ``lower`` on
    :math:`x_0 - x_i` added; the result is in normal form. Returns it and which are nonempty.

    A shortest path passes through :math:`x_0` once at most, and all new bounds end or start
    there, so no search over all pairs is needed."""
    to_zero = _add(D, upper[..., None, :]).min(axis=-1)
    from_zero = _add(lower[..., :, None], D).min(axis=-2)
    round_trip = _add(lower, to_zero).min(axis=-1)
    out = np.minimum(D, _add(to_zero[..., :, None], from_zero[..., None, :]))
    return out, round_trip >= _ZERO


def _reset(D, source):
    """The clocks ``i`` with ``source[i] = 0`` set to 0 (``source[i] = i`` for the others)."""
    n = D.shape[-1]
    rows = np.broadcast_to(source[..., :, None], D.shape)
    out = np.take_along_axis(D, rows, axis=-2)
    return np.take_along_axis(out, np.broadcast_to(source[..., None, :], D.shape), axis=-1).reshape(
        *D.shape[:-2], n, n
    )


def _later(D, strict: bool):
    """All later readings; ``strict``: after a positive time."""
    D = D.copy()
    D[..., 1:, 0] = INF
    if strict:
        D[..., 0, 1:] &= ~1
    return D


def _extrapolate(D, L, U, kind: str):
    """Sec. 4 on normal forms ``D``; ``L``, ``U`` (..., n + 1) with 0 for :math:`x_0`. The result
    is in normal form again."""
    if kind not in EXTRAPOLATIONS:
        raise ValueError(f"extrapolation is one of {EXTRAPOLATIONS}")
    if kind[0] == "M":
        L = U = np.maximum(L, U)
    n = D.shape[-1]
    c = D >> 1  # the number of a bound
    row, col = L[..., :, None], U[..., None, :]
    loose = np.where(col == NEVER, INF, -2 * col)  # (-U, <)
    drop = c > row
    if kind[-1] == "+":
        low = -c[..., 0, :]  # what the whole zone stays above
        drop |= (low > L)[..., :, None]
        above = np.broadcast_to((low > U)[..., None, :], D.shape)
        first = np.zeros((n, n), bool)
        first[0] = True
        out = np.where(drop | (above & ~first), INF, np.where(above, loose, D))
    else:
        out = np.where(drop, INF, np.where(-c > col, loose, D))
    out = np.where(np.eye(n, dtype=bool), D, out)
    # clocks are never negative: the source's matrices forget it when U(x) does not exist
    out[..., 0, :] = np.minimum(out[..., 0, :], _ZERO)
    return _close(out)


@dataclass(frozen=True, eq=False)
class Zone:
    """A zone over ``clocks`` (Sec. 2): entry ``(i, j)`` of ``matrix`` bounds
    :math:`x_i - x_j`, :math:`x_0 = 0`, clocks being numbered from 1. The bound :math:`< c` is
    stored as :math:`2 c`, :math:`\\le c` as :math:`2 c + 1`, none as ``INF``. The matrix is in
    normal form; clocks are never negative. Numbers are whole; ``scale`` is the number of units per
    unit of time of the automaton."""

    clocks: tuple
    matrix: np.ndarray
    scale: int = 1

    @classmethod
    def where(cls, clocks, bounds: Iterable = ()) -> Zone:
        """The readings that meet all ``bounds``: rows ``(x, y, op, c)`` for :math:`x - y` op c with
        ``op`` one of ``<``, ``<=``, ``>``, ``>=``, ``==`` and a whole number c; None in place of a
        clock stands for 0."""
        clocks = tuple(clocks)
        place = {None: 0, **{x: i + 1 for i, x in enumerate(clocks)}}
        D = np.full((len(place),) * 2, INF, np.int64)
        np.fill_diagonal(D, _ZERO)
        D[0] = np.minimum(D[0], _ZERO)
        for x, y, op, c in bounds:
            i, j = place[x], place[y]
            if int(c) != c or abs(c) > _LARGEST:
                raise ValueError("bounds of a zone are whole numbers")
            c = int(c)
            if op not in ("<", "<=", ">", ">=", "=="):
                raise ValueError(f"unknown comparison {op!r}")
            if op in ("<", "<=", "=="):
                D[i, j] = min(D[i, j], 2 * c + (op != "<"))
            if op in (">", ">=", "=="):
                D[j, i] = min(D[j, i], -2 * c + (op != ">"))
        return cls(clocks, _close(D))

    @property
    def is_empty(self) -> bool:
        """Whether no reading meets the bounds."""
        return bool(_empty(self.matrix))

    def contains(self, values) -> bool:
        """Whether the reading ``values`` (one number per clock, exact) is in the zone."""
        v = [Fraction(0), *(Fraction(x) * self.scale for x in values)]
        if len(v) != len(self.matrix):
            raise ValueError("one value per clock")
        return all(_holds(v[i] - v[j], b) for (i, j), b in np.ndenumerate(self.matrix))

    def includes(self, other: Zone) -> bool:
        """Whether every reading in ``other`` is in this zone."""
        if self.clocks != other.clocks or self.scale != other.scale:
            raise ValueError("zones over the same clocks and unit are compared")
        return other.is_empty or bool((other.matrix <= self.matrix).all())

    def describe(self) -> str:
        """The bounds that do not follow from others at sight, as text."""
        if self.is_empty:
            return "empty"
        D, out = self.matrix, []

        def text(name, low, high):
            lo, hi = Fraction(-(low >> 1), self.scale), Fraction(high >> 1, self.scale)
            if low < INF and high < INF and lo == hi:
                return f"{name} = {lo}"
            left = f"{lo} {'<=' if low & 1 else '<'} " if low < INF else ""
            right = f" {'<=' if high & 1 else '<'} {hi}" if high < INF else ""
            return f"{left}{name}{right}" if left or right else None

        n = len(D)
        for i in range(1, n):
            low = INF if D[0, i] == _ZERO and D[i, 0] != _ZERO else int(D[0, i])
            out.append(text(self.clocks[i - 1], low, int(D[i, 0])))
        for i, j in itertools.combinations(range(1, n), 2):
            # differences that only repeat the bounds of the two clocks are left out
            high = INF if D[i, j] == _add(D[i, 0], D[0, j]) else int(D[i, j])
            low = INF if D[j, i] == _add(D[j, 0], D[0, i]) else int(D[j, i])
            out.append(text(f"{self.clocks[i - 1]} - {self.clocks[j - 1]}", low, high))
        return ", ".join(t for t in out if t) or "all readings"


def _holds(value, bound) -> bool:
    if bound >= INF:
        return True
    c = int(bound) >> 1
    return value <= c if bound & 1 else value < c


# ---------------------------------------------------------------------- numbers per clock


def _conjunctions(g: ClockConstraint, place: Mapping, scale: int, negate: bool = False) -> list:
    """The constraint as a list of conjunctions that can be met, each a pair (bounds from above,
    bounds from below) with one entry per clock. Repeated and unmeetable ones are left out at each
    step, so a long row of ``!=`` stays short."""
    n = len(place) + 1
    free = (_ZERO,) + (INF,) * (n - 1)
    if g.op in ("true", "false"):
        return [(free, free)] if (g.op == "true") != negate else []
    if g.op == "not":
        return _conjunctions(g.args[0], place, scale, not negate)
    if g.op in ("and", "or"):
        a, b = (_conjunctions(h, place, scale, negate) for h in g.args)
        if (g.op == "or") != negate:
            return list(dict.fromkeys(a + b))
        both = dict.fromkeys(
            (tuple(map(min, u, v)), tuple(map(min, w, z))) for u, w in a for v, z in b
        )
        return [c for c in both if _can_be_met(*c)]
    op, i, c = g.op, place[g.clock], int(g.value * scale)
    if c > _LARGEST:
        raise ValueError("the numbers in the guards are too large")
    if negate:
        op = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}[op]

    def one(op):
        upper, lower = list(free), list(free)
        if op in ("<", "<=", "=="):
            upper[i] = 2 * c + (op != "<")
        if op in (">", ">=", "=="):
            lower[i] = -2 * c + (op != ">")
        return tuple(upper), tuple(lower)

    return [b for b in map(one, ("<", ">") if op == "!=" else (op,)) if _can_be_met(*b)]


def _can_be_met(upper, lower) -> bool:
    """Whether each clock by itself, never negative, can meet its bounds."""
    return all(u >= INF or u + min(w, _ZERO) - ((u | min(w, _ZERO)) & 1) >= _ZERO
               for u, w in zip(upper, lower))  # fmt: skip


@dataclass(frozen=True)
class _Move:
    """An edge with one conjunction of its guard: bounds from above and below per clock."""

    edge: int
    upper: tuple
    lower: tuple


def _moves(A: TimedAutomaton) -> tuple:
    """The edges of ``A`` with their guards split into conjunctions that can be met."""
    place = {x: i + 1 for i, x in enumerate(A.clocks)}
    out = []
    for k, e in enumerate(A.edges):
        out += [_Move(k, u, w) for u, w in _conjunctions(e.guard, place, A.scale)]
    return tuple(out)


@dataclass(frozen=True, eq=False)
class ClockBounds:
    """The numbers :math:`L(x)` and :math:`U(x)` of Def. 4 for each location: ``lower`` and
    ``upper`` are arrays (locations, clocks), in the unit of time ``scale``; ``NEVER`` stands for
    :math:`-\\infty`, no such comparison."""

    clocks: tuple
    locations: tuple
    lower: np.ndarray
    upper: np.ndarray
    scale: int = 1

    def at(self, location) -> dict:
        """``{clock: (L, U)}`` at the location, None for :math:`-\\infty`."""
        s = self.locations.index(location)
        shown = [[None if v == NEVER else Fraction(int(v), self.scale) for v in row[s]]
                 for row in (self.lower, self.upper)]  # fmt: skip
        return dict(zip(self.clocks, zip(*shown)))


def clock_bounds(automaton: TimedAutomaton, by_location: bool = True) -> ClockBounds:
    """The numbers :math:`L` and :math:`U` of the clocks (Def. 4).

    ``by_location=False``: one pair per clock from all guards, as in Def. 4. True: at location
    :math:`s` the largest number over the edges that leave :math:`s` and, for a clock that such an
    edge does not set to 0, over its target; the least solution, found by repetition (Sec. 7;
    `behrmann2003static`). Lemma 3 stays true (R-0220, item 4)."""
    return _bounds(automaton, _moves(automaton), by_location)


def _bounds(A, moves, by_location) -> ClockBounds:
    n, number = len(A.clocks), {s: i for i, s in enumerate(A.locations)}
    B = np.full((2, len(number), n), NEVER, np.int64)
    if moves and n:
        src = np.array([number[A.edges[m.edge].source] for m in moves])
        dst = np.array([number[A.edges[m.edge].target] for m in moves])
        keep = np.array([[x not in A.edges[m.edge].resets for x in A.clocks] for m in moves])
        up = np.array([m.upper[1:] for m in moves], np.int64)
        low = np.array([m.lower[1:] for m in moves], np.int64)
        own = np.stack([np.where(low >= INF, NEVER, -(low >> 1)),
                        np.where(up >= INF, NEVER, up >> 1)])  # fmt: skip
        if not by_location:
            B[:] = own.max(axis=1, keepdims=True)
        else:
            for b, g in zip(B, own):
                np.maximum.at(b, src, g)
                while True:
                    new = b.copy()
                    np.maximum.at(new, src, np.where(keep, b[dst], NEVER))
                    if (new == b).all():
                        break
                    b[:] = new
    return ClockBounds(A.clocks, A.locations, B[0], B[1], A.scale)


def _numbers(zone: Zone, lower: Mapping, upper: Mapping) -> tuple:
    out = []
    for given in (lower, upper):
        if not set(given) <= set(zone.clocks):
            raise ValueError("a number for an unknown clock")
        row = [0]
        for x in zone.clocks:
            v = given.get(x)
            v = None if v is None else Fraction(v) * zone.scale
            if v is not None and (v.denominator != 1 or not 0 <= v <= _LARGEST):
                raise ValueError("L and U are whole numbers >= 0 in the unit of the zone, or None")
            row.append(NEVER if v is None else int(v))
        out.append(np.array(row, np.int64))
    return tuple(out)


def extrapolate(zone: Zone, lower: Mapping, upper: Mapping, kind: str = "LU+") -> Zone:
    """The zone made larger by one of the four operators of Sec. 4 (:data:`EXTRAPOLATIONS`).

    ``lower``, ``upper``: :math:`L(x)` and :math:`U(x)` per clock; None or a missing clock:
    :math:`-\\infty`. ``"M"`` and ``"M+"`` use the larger of the two. Unlike in the source, clocks
    stay :math:`\\ge 0` also where :math:`U(x) = -\\infty`."""
    L, U = _numbers(zone, lower, upper)
    if kind not in EXTRAPOLATIONS:
        raise ValueError(f"extrapolation is one of {EXTRAPOLATIONS}")
    return zone if zone.is_empty else replace(zone, matrix=_extrapolate(zone.matrix, L, U, kind))


def simulated(zone: Zone, values, lower: Mapping, upper: Mapping) -> bool:
    """Whether the reading ``values`` belongs to :math:`\\mathfrak{a}_{\\preccurlyeq LU}` of the
    zone (Def. 6): some :math:`\\nu'` in the zone can do all that :math:`\\nu` = ``values`` can.
    For each clock :math:`\\nu'(x) = \\nu(x)`, or :math:`L(x) < \\nu'(x) < \\nu(x)`, or :math:`U(x)
    < \\nu(x) < \\nu'(x)`.

    This set need not be a zone; the extrapolations stay inside it (Prop. 2). Decided as in the
    proof of Prop. 2: the wanted :math:`\\nu'` form a zone again."""
    L, U = _numbers(zone, lower, upper)
    v = [Fraction(x) * zone.scale for x in values]
    if len(v) != len(zone.clocks) or any(x < 0 for x in v):
        raise ValueError("one value >= 0 per clock")
    if zone.is_empty:
        return False
    unit = int(np.lcm.reduce([x.denominator for x in v], initial=1))
    if unit > 1 << 10:
        raise ValueError("a reading with denominators up to 1024 is needed")
    D = zone.matrix
    fine = np.where(D >= INF, INF, 2 * unit * (D >> 1) + (D & 1))
    up, low = np.full(len(D), INF, np.int64), np.full(len(D), INF, np.int64)
    up[0] = low[0] = _ZERO
    for i, x in enumerate(v, 1):
        at = int(x * unit)
        if x <= U[i]:
            up[i] = 2 * at + 1
        low[i] = -2 * at + 1 if x <= L[i] else INF if L[i] == NEVER else -2 * unit * int(L[i])
    return bool(_meet(fine, up, low)[1])


# ---------------------------------------------------------------------- invariants


def with_invariants(automaton: TimedAutomaton, invariants: Mapping) -> TimedAutomaton:
    """The automaton with the source's invariants (Def. 1): ``invariants[s]`` must hold for as long
    as the run is in location ``s``, for example ``{"heating": "x <= 5"}``; a conjunction of
    comparisons.

    :class:`~ddma.methods.timed_automata.TimedAutomaton` has guards only. An edge from :math:`s` to
    :math:`s'` gets the invariant of :math:`s`, and that of :math:`s'` with the clocks that it
    resets read as 0. The same runs remain, since a conjunction that holds at the start and at the
    end of a stay holds in between (`herbreteau2016better`, Sec. 2.1, for reachability)."""
    inv = {}
    for s, text in invariants.items():
        if s not in automaton.locations:
            raise ValueError(f"unknown location {s!r}")
        g = ClockConstraint.parse(text)
        if not _is_conjunction(g):
            raise ValueError("an invariant is a conjunction of comparisons (no or, not, !=)")
        if not set(g.constants()) <= set(automaton.clocks):
            raise ValueError("an invariant speaks of an unknown clock")
        inv[s] = g
    zero = dict.fromkeys(automaton.clocks, Fraction(0))
    true = ClockConstraint("true")
    if not all(inv.get(s, true).evaluate(zero) for s in automaton.initial):
        raise ValueError("the invariant of an initial location does not hold at the start")
    edges = tuple(
        replace(e, guard=e.guard & inv.get(e.source, true)
                & _at_zero(inv.get(e.target, true), e.resets))
        for e in automaton.edges
    )  # fmt: skip
    return automaton._with(edges=edges)


def _is_conjunction(g) -> bool:
    if g.op == "and":
        return all(_is_conjunction(a) for a in g.args)
    return g.op not in ("or", "not", "!=")


def _at_zero(g, clocks) -> ClockConstraint:
    if g.op == "and":
        return _at_zero(g.args[0], clocks) & _at_zero(g.args[1], clocks)
    if g.clock in clocks:
        return ClockConstraint("true" if g.evaluate({g.clock: Fraction(0)}) else "false")
    return g


# ---------------------------------------------------------------------- zone graph


@dataclass(frozen=True)
class ZoneRun:
    """A finite run: ``word`` lists pairs (set of events, time), ``locations`` the locations
    visited (one more than events)."""

    word: tuple
    locations: tuple

    def __str__(self) -> str:
        return " ".join(f"{_letter_text(a)}@{float(t):g}" for a, t in self.word) or "no event"


class ZoneGraph:
    """The zones that ``automaton`` can reach (Defs. 3 and 6, Thm. 1).

    A state is a location with a zone: the clock readings with which the location may be left. It
    holds all readings that are possible there and, through the extrapolation, others that can do no
    more than a possible one.

    - ``extrapolation``: one of :data:`EXTRAPOLATIONS`; ``"LU+"`` gives the fewest states;
    - ``by_location``: numbers per location (:func:`clock_bounds`);
    - ``subsumption``: a zone inside another one at the same location is not looked at again, as in
      UPPAAL; False: only an equal zone is not;
    - ``stop_at``: locations; the search ends when one of them is found;
    - ``max_states``: a larger graph raises ``MemoryError``.

    ``location`` (states,): number of the location; ``matrix`` (states, n + 1, n + 1): the zones as
    in :class:`Zone`; ``src``, ``dst``, ``edge``: the moves with the edge of :attr:`automaton`
    behind each; the initial states come first. With ``subsumption`` a move may end in a state
    whose zone is larger than the one reached. ``complete``: whether the search went to the end."""

    def __init__(
        self,
        automaton: TimedAutomaton,
        extrapolation: str = "LU+",
        by_location: bool = True,
        subsumption: bool = True,
        stop_at: Any = None,
        max_states: int = 1_000_000,
    ):
        if extrapolation not in EXTRAPOLATIONS:
            raise ValueError(f"extrapolation is one of {EXTRAPOLATIONS}")
        A = self.automaton = automaton
        self.extrapolation, self.by_location = extrapolation, bool(by_location)
        self.subsumption = bool(subsumption)
        known = set(A.locations)
        stop = () if stop_at is None else (stop_at,) if _is_in(stop_at, known) else tuple(stop_at)
        if not set(stop) <= known:
            raise ValueError("stop_at must name locations")
        self._moves = _moves(A)
        self.bounds = _bounds(A, self._moves, self.by_location)
        self.n_initial = len(set(A.initial))
        self._search({A.locations.index(s) for s in stop}, max_states)

    def _search(self, stop, max_states):
        A, moves = self.automaton, self._moves
        n = len(A.clocks) + 1
        number = {s: i for i, s in enumerate(A.locations)}
        of_edge = np.array([m.edge for m in moves], np.int64)
        upper = np.array([m.upper for m in moves], np.int64).reshape(-1, n)
        lower = np.array([m.lower for m in moves], np.int64).reshape(-1, n)
        target = np.array([number[A.edges[k].target] for k in of_edge], np.int64)
        source = np.array(
            [[0, *(0 if x in A.edges[k].resets else i for i, x in enumerate(A.clocks, 1))]
             for k in of_edge], np.int64,
        ).reshape(-1, n)  # fmt: skip
        out: list = [[] for _ in A.locations]
        for m, k in enumerate(of_edge):
            out[number[A.edges[k].source]].append(m)
        out = [np.array(o, np.int64) for o in out]
        zero = np.zeros((len(number), 1), np.int64)
        L = np.hstack([zero, self.bounds.lower])
        U = np.hstack([zero, self.bounds.upper])

        store = _Store(n, len(number), self.subsumption, self.n_initial)
        first = np.array([number[s] for s in dict.fromkeys(A.initial)], np.int64)
        start = np.full((n, n), _ZERO, np.int64)
        start = np.broadcast_to(_later(start, A.strict), (len(first), n, n))
        for s, D in zip(first, _extrapolate(start, L[first], U[first], self.extrapolation)):
            store.add(int(s), D, -1, -1)
        rows = []
        found = stop & set(first.tolist())
        done = 0
        while done < store.n and not found:
            # a batch of states that wait; those covered by a larger zone meanwhile are skipped
            wait = [i for i in range(done, min(store.n, done + 512)) if store.cover[i] < 0]
            done = min(store.n, done + 512)
            if not wait:
                continue
            store.explored.update(wait)
            loc = store.location[wait]
            at = np.repeat(wait, [len(out[s]) for s in loc])
            take = np.concatenate([out[s] for s in loc])
            if not len(take):
                continue
            D, ok = _meet(store.matrix[at], upper[take], lower[take])
            D, at, take = D[ok], at[ok], take[ok]
            t = target[take]
            D = _later(_reset(D, source[take]), A.strict)
            D = _extrapolate(D, L[t], U[t], self.extrapolation)
            for i, m, s, E in zip(at.tolist(), take.tolist(), t.tolist(), D):
                j = store.add(s, E, i, m)
                rows.append((i, j, m))
                if s in stop:
                    found = {s}
                    break
            if store.n - store.n_covered > max_states and not found:
                raise MemoryError(f"more than {max_states} states (max_states)")
        self.complete = not found
        self._compress(store, rows, of_edge)

    def _compress(self, store, rows, of_edge):
        """Leaves out the states that were covered by a larger zone before they were looked at."""
        cover = store.cover[: store.n]
        kept = np.flatnonzero(cover < 0)
        new = np.full(store.n, -1, np.int64)
        new[kept] = np.arange(len(kept))
        for i in range(store.n - 1, -1, -1):  # a cover was found later than what it covers
            if cover[i] >= 0:
                new[i] = new[cover[i]]
        self.location = store.location[kept].copy()
        self.matrix = store.matrix[kept].copy()
        table = np.array(rows, np.int64).reshape(-1, 3)
        table[:, 0], table[:, 1] = new[table[:, 0]], new[table[:, 1]]
        self.src, self.dst = table[:, 0], table[:, 1]
        self.edge = of_edge[table[:, 2]] if len(table) else table[:, 2]
        parent = store.parent[kept]
        self._parent = np.where(parent < 0, -1, new[parent])
        self._by = store.by[kept].copy()

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.location)

    @property
    def n_edges(self) -> int:
        """Number of moves."""
        return len(self.src)

    def zone(self, state: int) -> Zone:
        """The zone of a state."""
        return Zone(self.automaton.clocks, self.matrix[state], self.automaton.scale)

    def reachable(self) -> frozenset:
        """The locations that some finite run reaches (Thm. 1)."""
        if not self.complete:
            raise ValueError("the search ended early (stop_at): only find() may be asked")
        return frozenset(self.automaton.locations[s] for s in np.unique(self.location))

    def find(self, targets) -> int | None:
        """The first state at one of the locations ``targets``, None when there is none."""
        A = self.automaton
        names = (targets,) if _is_in(targets, set(A.locations)) else tuple(targets)
        numbers = [A.locations.index(s) for s in names]
        hit = np.flatnonzero(np.isin(self.location, numbers))
        if not len(hit):
            if not self.complete:
                raise ValueError("the search ended early (stop_at) at another location")
            return None
        return int(hit[0])

    def run(self, state: int) -> ZoneRun:
        """A run with times to the location of ``state``, the way it was found.

        The times solve the bounds that guards and resets put on the differences of two times
        (shortest paths; exact fractions). They exist because the extrapolation is sound (Thm. 1,
        R-0220, item 5)."""
        A = self.automaton
        path = []
        while self._parent[state] >= 0:
            path.append(self._moves[self._by[state]])
            state = int(self._parent[state])
        path.reverse()
        rows = []  # bounds (i, j, b) on t_i - t_j, t_0 being the start
        last = dict.fromkeys(range(1, len(A.clocks) + 1), 0)
        for i, m in enumerate(path, 1):
            rows.append((i - 1, i, 0 if A.strict else _ZERO))
            for x, j in last.items():
                rows += [(i, j, m.upper[x])] if m.upper[x] < INF else []
                rows += [(j, i, m.lower[x])] if m.lower[x] < INF else []
            resets = A.edges[m.edge].resets
            last = {x: i if A.clocks[x - 1] in resets else j for x, j in last.items()}
        times = _solve(len(path) + 1, rows)
        word = tuple(
            (_witness(A.edges[m.edge].event, A.events), t / A.scale)
            for m, t in zip(path, times[1:])
        )
        first = A.edges[path[0].edge].source if path else A.locations[self.location[state]]
        return ZoneRun(word, (first, *(A.edges[m.edge].target for m in path)))

    # ------------------------------------------------------------------ core records
    @cached_property
    def _letters_of_edges(self) -> list:
        """The sets of events that each edge reads, formulas listed."""
        A = self.automaton
        if not any(isinstance(e.event, Formula) for e in A.edges):
            return [[e.event] for e in A.edges]
        if len(A.events) > 12:
            raise ValueError("labels over more than 12 events are not listed")
        every = _letters(A.events)
        return [[a for a in every if e.reads(a)] if isinstance(e.event, Formula) else [e.event]
                for e in A.edges]  # fmt: skip

    @property
    def letters(self) -> tuple:
        """The sets of events on the edges, sorted: the inputs of :meth:`finite_transitions`."""
        found = {a for row in self._letters_of_edges for a in row}
        return tuple(sorted(found, key=lambda a: (len(a), sorted(a))))

    def finite_transitions(self) -> ExplicitTransitions:
        """The zone graph as a finite transition system whose inputs are :attr:`letters`."""
        if not self.complete:
            raise ValueError("the search ended early (stop_at)")
        n, letters = self.n_states, self.letters
        m = len(letters)
        number = {a: i for i, a in enumerate(letters)}
        reads = [[number[a] for a in row] for row in self._letters_of_edges]
        rows = np.array(
            [(i * m + a, j) for i, j, k in zip(self.src.tolist(), self.dst.tolist(), self.edge)
             for a in reads[k]], np.int64,
        ).reshape(-1, 2)  # fmt: skip
        rows = np.unique(rows, axis=0)
        count = np.bincount(rows[:, 0], minlength=n * m)
        ptr = np.concatenate([[0], np.cumsum(count)])
        return ExplicitTransitions((count > 0).reshape(n, m), ptr, rows[:, 1])

    def as_abstraction(self) -> Abstraction:
        """The zone graph as an abstraction of the timed automaton
        (:meth:`~ddma.methods.timed_automata.TimedAutomaton.hybrid`), relation kind
        ``time_abstract_simulation``: every run of the automaton has a run of the graph with the
        same locations and events. Not the other way round: a run of the graph may put together
        moves from different readings of one zone. That every state is reached by some run is Thm.
        1."""
        A = self.automaton
        Y = IndexSet(len(A.locations))
        concrete = replace(A.hybrid(), output_space=Y, output_map=_mode_of)
        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=Y, initial=IndexSet(self.n_initial),
            output_map=_LocationOf(self.location), name="T_zones",
        )  # fmt: skip
        relation = Relation(
            "time_abstract_simulation", "concrete", Equal(), witness=ZoneMembership(self)
        )
        sources = (Citation(SOURCE, "Def. 3, Sec. 4, Thm. 1"),)
        g = Guarantee(
            RelationHolds(relation), assumptions=(_delays(A.strict),), sources=sources,
            results=(THEORY,), time_scope=TimeScope("event_order"),
            note="about the order of events in finite runs; an endless run of the graph need not "
            "belong to a run in which time grows without bound",
        )  # fmt: skip
        parameters = {"clocks": list(A.clocks), "scale": A.scale, "strict": A.strict,
                      "extrapolation": self.extrapolation, "by_location": self.by_location,
                      "subsumption": self.subsumption}  # fmt: skip
        method = Method("ddma.methods.clock_zones", sources, parameters)
        return Abstraction(concrete, abstract, relation, (g,), method)


class _Store:
    """The states found so far, in growing arrays."""

    def __init__(self, n, locations, subsumption, n_initial):
        self.n, self.subsumption = 0, subsumption
        self.n_initial, self.n_covered = n_initial, 0  # the initial states always stay
        self.location = np.empty(64, np.int64)
        self.matrix = np.empty((64, n, n), np.int64)
        self.parent, self.by = np.empty(64, np.int64), np.empty(64, np.int64)
        self.cover = np.full(64, -1, np.int64)
        self.explored: set = set()
        self._index: dict = {}  # equal zones
        self._flat: list = [None] * locations  # per location: rows, numbers, count

    def add(self, s: int, D, parent: int, by: int) -> int:
        """The number of the state for zone ``D`` at location ``s``: an old one that includes it, or
        a new one."""
        key = (s, D.tobytes())
        j = self._index.get(key)
        if j is not None:
            while self.cover[j] >= 0:
                j = int(self.cover[j])
            return j
        inside = None
        if self.subsumption:
            if self._flat[s] is None:
                self._flat[s] = [np.empty((4, D.size), np.int64), np.empty(4, np.int64), 0]
            rows, numbers, count = self._flat[s]
            row = D.ravel()
            hit = (row <= rows[:count]).all(axis=1)
            if hit.any():
                return int(numbers[int(hit.argmax())])
            inside = (rows[:count] <= row).all(axis=1)
        j = self.n
        if j == len(self.location):
            for name in ("location", "matrix", "parent", "by", "cover"):
                a = getattr(self, name)
                b = np.full_like(a, -1, shape=(2 * len(a), *a.shape[1:]))
                b[: len(a)] = a
                setattr(self, name, b)
        self.location[j], self.matrix[j], self.parent[j], self.by[j] = s, D, parent, by
        self.n += 1
        self._index[key] = j
        if self.subsumption:
            if inside.any():
                # old zones inside the new one: those that still wait need no look of their own
                gone = np.array([bool(h) and q >= self.n_initial and int(q) not in self.explored
                                 for h, q in zip(inside, numbers[:count])])  # fmt: skip
                self.cover[numbers[:count][gone]] = j
                self.n_covered += int(gone.sum())
                left = int((~gone).sum())
                rows[:left], numbers[:left] = rows[:count][~gone], numbers[:count][~gone]
                count = left
            if count == len(rows):
                rows = np.concatenate([rows, np.empty_like(rows)])
                numbers = np.concatenate([numbers, np.empty_like(numbers)])
            rows[count], numbers[count] = row, j
            self._flat[s] = [rows, numbers, count + 1]
        return j


def _witness(event, events) -> frozenset:
    """A smallest set of events that the label reads."""
    if not isinstance(event, Formula):
        return event
    names = sorted(event.atoms())
    names += sorted(events - set(names))[:1]  # one that the formula does not speak of
    return next(
        frozenset(a)
        for k in range(1, len(names) + 1)
        for a in itertools.combinations(names, k)
        if event.evaluate(frozenset(a))
    )


def _solve(n: int, rows) -> list:
    """Exact times t_0 = 0 <= t_1 <= ... with t_i - t_j within the bounds of ``rows`` (i, j,
    bound), as early as possible up to the strict bounds."""
    # potentials p_i = (whole number, number of strict steps): the largest solution of the
    # mirrored system, that is the earliest times
    low = [(0, 0)] + [None] * (n - 1)
    pairs = [(i, j, b >> 1, 0 if b & 1 else 1) for i, j, b in rows]
    for _ in range(n + 1):
        changed = False
        for i, j, c, strict in pairs:  # t_j >= t_i - c, with > when strict
            if low[i] is not None:
                new = (low[i][0] - c, low[i][1] + strict)
                if low[j] is None or new > low[j]:
                    low[j], changed = new, True
        if not changed:
            break
    if changed or low[0] != (0, 0):  # pragma: no cover - guards the construction
        raise RuntimeError("no times fit the run")
    step = Fraction(1, max(k for _, k in low) + 1)
    return [c + k * step for c, k in low]


@dataclass(frozen=True, eq=False)
class ZoneMembership:
    """The relation between a state :math:`(s, \\nu)` of a timed automaton (a mode number and clock
    values, just after an event) and a state of its zone graph: the same location, and all readings
    with which the location may be left from :math:`\\nu` lie in the zone."""

    graph: ZoneGraph
    name: str = field(default="zone_membership", init=False)

    def contains(self, z, q) -> bool:
        """Whether ``z = (mode, clock values)`` and state ``q`` are related."""
        m, x = z
        G = self.graph
        if int(m) != int(G.location[q]):
            return False
        D = G.matrix[q]
        if G.automaton.strict:  # after any positive time: the ends from below count as inside
            D = D.copy()
            D[0] = np.where(D[0] >= INF, INF, D[0] | 1)
        return Zone(G.automaton.clocks, D, G.automaton.scale).contains(
            [Fraction(v) for v in np.ravel(x).tolist()]
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.graph.n_states}


# ---------------------------------------------------------------------- question


@dataclass(frozen=True, eq=False)
class ZoneReach:
    """What :func:`reach` found. ``reachable``; ``run``: a run with times that gets there, else
    None; ``graph``: the zone graph searched; ``guarantee``: the claim when no run gets there,
    else None."""

    reachable: bool
    run: ZoneRun | None
    graph: ZoneGraph
    guarantee: Guarantee | None

    def __bool__(self) -> bool:
        return self.reachable


def reach(
    automaton: TimedAutomaton,
    targets: Any,
    extrapolation: str = "LU+",
    by_location: bool = True,
    max_states: int = 1_000_000,
) -> ZoneReach:
    """Whether some finite run of ``automaton`` reaches one of the locations ``targets`` (Thm. 1).

    The answer is exact. A run that gets stuck afterwards counts too, unlike in
    :func:`ddma.methods.timed_automata.check`, which looks at endless runs. So "not reachable" is
    also true for endless runs, and "reachable" may be due to a run that cannot go on. The arguments
    are those of :class:`ZoneGraph`."""
    names = (targets,) if _is_in(targets, set(automaton.locations)) else tuple(targets)
    G = ZoneGraph(automaton, extrapolation, by_location, stop_at=names, max_states=max_states)
    hit = G.find(names)
    if hit is not None:
        return ZoneReach(True, G.run(hit), G, None)
    g = Guarantee(
        SpecificationSatisfied(f"never in {', '.join(map(str, names))}"),
        assumptions=(_delays(G.automaton.strict),),
        sources=(Citation(SOURCE, "Thm. 1"),), results=(THEORY,),
        time_scope=TimeScope("all_times"),
        note="no controller: every finite run of the given system, so every endless one too",
    )  # fmt: skip
    return ZoneReach(False, None, G, g)
