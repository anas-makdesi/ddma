"""Promises about a whole signal: timetables, deadlines, "back within" (core part 14b).

A **promise** :math:`P` says which histories :math:`z(0), z(1), \\dots` of a signal
:math:`z(k) \\in \\mathbb{R}^n` are kept. It is a **safety** promise: once broken, always broken
(the kept histories are closed under prefixes, and an endless history is kept when all its
beginnings are). :mod:`ddma.core.network.contracts` takes promises as the assumption and the
guarantee of a contract; "always in one box" (:meth:`Promise.always`) is the case that ddma had
before.

Three forms:

- :meth:`Promise.timetable`: one box per step, the last one for ever. "Between 15 and 25 degrees
  for the first 10 minutes, then between 19 and 21."
- :meth:`Promise.deadline`: "between 19 and 21 at some moment in the first 10 minutes". The clock
  starts once, at step 0.
- :meth:`Promise.back_within`: "whenever outside 19 to 21, back within 10 minutes". The clock
  starts anew each time. :meth:`Promise.at_most_once` is the promise that usually goes with it on
  the other side: "the door opens at most once in any 30 minutes".

Inside, every promise is a **monitor**: a finite automaton that reads the signal step by step.
State :math:`s` has an ordered list of guards :math:`(B_1, s_1), (B_2, s_2), \\dots`; reading the
value :math:`v`, the monitor moves to the :math:`s_j` of the first box :math:`B_j` that contains
:math:`v`, and the promise is broken when no box does. Deterministic automata of this kind
recognise the regular safety languages (``baier2008principles``, Sec. 4.2), so any promise of this
class can be given with :meth:`Promise.from_automaton`.

**"Some day" is refused.** "I am warm some day", with no limit, is never broken at any step, so it
is no safety promise, and promises of that kind may not be combined in a circle. The example of
Abadi and Lamport (1995, Sec. 2.2, ``abadi1995conjoining``): two rooms copy each other's last
temperature. "If my neighbour is warm some day, so am I" is true for both, but when both start cold
both stay cold.

A time limit in minutes becomes a number of steps, rounded down, with
:func:`ddma.core.steps_within`; this needs one known step length for all parts.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..geometry.sets import Box

__all__ = ["Promise", "steps_within"]

_TOL = 1e-12  # the tolerance of ddma.core.network.contracts

_SOME_DAY = (
    "a promise needs a time limit: 'some day' is never broken at any step, so promises of that "
    "kind cannot be combined in a circle (two rooms that copy each other's temperature both keep "
    "'if my neighbour is warm some day, so am I' and stay cold for ever; Abadi and Lamport 1995, "
    "Sec. 2.2). Give a number of steps."
)


# ------------------------------------------------------------- boxes with open or closed sides


@dataclass(frozen=True, eq=False)
class Region:
    """A box whose sides may be open: the values that one guard of a monitor catches after the
    guards before it (used inside :mod:`ddma.core.network.contracts`)."""

    lo: np.ndarray
    hi: np.ndarray
    lo_open: np.ndarray
    hi_open: np.ndarray

    @classmethod
    def of(cls, B: Box) -> Region:
        """The closed box ``B`` (infinite sides count as open)."""
        return cls(B.lo, B.hi, np.isinf(B.lo), np.isinf(B.hi))

    @property
    def box(self) -> Box:
        """The closed box around the region."""
        return Box(self.lo, self.hi)

    def empty(self) -> bool:
        """No value lies in the region."""
        thin = (self.lo == self.hi) & (self.lo_open | self.hi_open)
        return bool(np.any((self.lo > self.hi) | thin))

    def intersect(self, o: Region) -> Region:
        """The values in both regions."""
        lo, hi = np.maximum(self.lo, o.lo), np.minimum(self.hi, o.hi)
        lo_open = np.where(
            self.lo == o.lo,
            self.lo_open | o.lo_open,
            np.where(self.lo > o.lo, self.lo_open, o.lo_open),
        )
        hi_open = np.where(
            self.hi == o.hi,
            self.hi_open | o.hi_open,
            np.where(self.hi < o.hi, self.hi_open, o.hi_open),
        )
        return Region(lo, hi, lo_open, hi_open)

    def minus(self, R: Region) -> list[Region]:
        """The values outside the region ``R``, as at most :math:`2n` disjoint regions."""
        out, rest = [], self
        n = self.lo.size
        for j in range(n):
            for below in (True, False):
                if (R.lo[j] == -np.inf) if below else (R.hi[j] == np.inf):
                    continue
                lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
                lo_open, hi_open = np.isinf(lo), np.isinf(hi)
                if below:
                    hi[j], hi_open[j] = R.lo[j], not R.lo_open[j]
                else:
                    lo[j], lo_open[j] = R.hi[j], not R.hi_open[j]
                piece = rest.intersect(Region(lo, hi, lo_open, hi_open))
                if not piece.empty():
                    out.append(piece)
            lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
            lo_open, hi_open = np.isinf(lo), np.isinf(hi)
            lo[j], hi[j], lo_open[j], hi_open[j] = R.lo[j], R.hi[j], R.lo_open[j], R.hi_open[j]
            rest = rest.intersect(Region(lo, hi, lo_open, hi_open))
            if rest.empty():
                break
        return out

    def inside(self, R: Region, tol: float = 0.0) -> bool:
        """Every value lies in ``R``, whose closed sides are moved outwards by ``tol``. An open
        side borders on values that another guard catches or that are forbidden: it stays."""
        low = np.where(
            R.lo_open,
            (self.lo > R.lo) | ((self.lo == R.lo) & self.lo_open),
            self.lo >= R.lo - tol,
        )
        high = np.where(
            R.hi_open,
            (self.hi < R.hi) | ((self.hi == R.hi) & self.hi_open),
            self.hi <= R.hi + tol,
        )
        return bool(np.all(low & high))

    def holds(self, V: np.ndarray, tol: float = 0.0) -> np.ndarray:
        """Which rows of ``V`` lie in the region, closed sides moved outwards by ``tol``."""
        low = np.where(self.lo_open, V > self.lo, V >= self.lo - tol)
        high = np.where(self.hi_open, V < self.hi, V <= self.hi + tol)
        return np.all(low & high, axis=1)

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` values, among them values near the sides."""
        below = np.where(np.isfinite(self.hi), self.hi, 0.0) - 1e3
        lo = np.where(np.isfinite(self.lo), self.lo, below)
        hi = np.where(np.isfinite(self.hi), self.hi, lo + 2e3)
        pts = rng.uniform(lo, hi, size=(n, lo.size))
        side = rng.integers(0, 4, size=pts.shape)  # 0: low side, 1: high side, else inside
        gap = 1e-6 * (hi - lo)
        pts = np.where(side == 0, lo + np.where(self.lo_open, gap, 0.0), pts)
        return np.where(side == 1, hi - np.where(self.hi_open, gap, 0.0), pts)


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _as_box(B, what: str) -> Box:
    if isinstance(B, Box):
        return B
    if isinstance(B, Sequence) and len(B) == 2:
        return Box(*B)
    raise TypeError(f"{what} must be a box, got {type(B).__name__}")


def _steps(k, what: str) -> int:
    if k is None or (isinstance(k, float) and math.isinf(k)):
        raise ValueError(_SOME_DAY)
    if isinstance(k, bool) or int(k) != k or k < 0:
        raise ValueError(f"{what} must be a whole number of steps >= 0, got {k!r}")
    return int(k)


# --------------------------------------------------------------------------------- promises


@dataclass(frozen=True, eq=False)
class Promise:
    """Which histories of a signal are kept, as a monitor (module docstring).

    - ``guards``: per monitor state the ordered pairs ``(box, next state)``. The first box that
      contains the value read decides; no box: the promise is broken.
    - ``initial``: the state before the value of step 0 is read.
    - ``form``: ``"always"``, ``"timetable"``, ``"deadline"``, ``"back_within"``,
      ``"at_most_once"``, ``"both"``, ``"automaton"`` or ``"monitor"``, and ``text``, the promise in
      words.

    Use the constructors :meth:`always`, :meth:`timetable`, :meth:`deadline`,
    :meth:`back_within`, :meth:`at_most_once`, :meth:`both` and :meth:`from_automaton`.
    """

    guards: tuple
    initial: int = 0
    form: str = "monitor"
    text: str = ""
    dim: int = field(init=False)

    def __post_init__(self):
        guards = tuple(
            tuple((_as_box(B, "a guard"), int(t)) for B, t in state) for state in self.guards
        )
        object.__setattr__(self, "guards", guards)
        dims = {B.dim for state in guards for B, _ in state}
        if len(dims) != 1:
            raise ValueError("a promise needs guards, all of the same dimension")
        object.__setattr__(self, "dim", dims.pop())
        n = len(guards)
        if not 0 <= self.initial < n or any(not 0 <= t < n for s in guards for _, t in s):
            raise ValueError("a monitor state is out of range")
        object.__setattr__(self, "_pieces", {})

    # ------------------------------------------------------------------ constructors
    @classmethod
    def always(cls, box) -> Promise:
        """In ``box`` at every step."""
        B = _as_box(box, "box")
        return cls((((B, 0),),), form="always", text=f"always in {_show(B)}")

    @classmethod
    def timetable(cls, boxes, *, then=None) -> Promise:
        """In ``boxes[k]`` at step :math:`k`, and from step ``len(boxes)`` on in ``then``
        (default: the last box of the list)."""
        Bs = [_as_box(B, "a timetable entry") for B in boxes]
        if then is not None:
            Bs.append(_as_box(then, "then"))
        if not Bs:
            raise ValueError("a timetable needs at least one box")
        last = len(Bs) - 1
        return cls(
            tuple(((B, min(k + 1, last)),) for k, B in enumerate(Bs)),
            form="timetable",
            text=f"timetable of {last} step(s), then always in {_show(Bs[-1])}",
        )

    @classmethod
    def deadline(cls, target, within: int, *, before=None, then=None) -> Promise:
        """In ``target`` at some step :math:`k \\le` ``within``; the clock starts once, at step 0.

        ``before``: where the signal stays until it is in the target for the first time (default:
        anywhere). ``then``: where it stays after that step for ever (default: ``before``). With
        ``then=target`` it does not leave the target again."""
        T, D = _as_box(target, "target"), _steps(within, "within")
        X = _whole(T.dim) if before is None else _as_box(before, "before")
        after = X if then is None else _as_box(then, "then")
        waiting = [((T, D + 1), (X, k + 1)) for k in range(D)] + [((T, D + 1),)]
        return cls(
            tuple(waiting) + (((after, D + 1),),),
            form="deadline",
            text=f"in {_show(T)} at some step from 0 to {D}",
        )

    @classmethod
    def back_within(cls, target, within: int, *, limits=None) -> Promise:
        """Whenever outside ``target``, back in it at most ``within`` steps later: if
        :math:`z(k)` is outside, some :math:`z(j)` with :math:`k < j \\le k +` ``within`` is inside.
        So at most ``within`` steps in a row are outside. ``limits``: where the signal stays all
        the time (default: anywhere); of the target only the part inside the limits counts. The
        signal may start outside the target."""
        T, D = _as_box(target, "target"), _steps(within, "within")
        X = _whole(T.dim) if limits is None else _as_box(limits, "limits")
        lo, hi = np.maximum(T.lo, X.lo), np.minimum(T.hi, X.hi)
        if np.any(lo > hi):
            raise ValueError("the target lies outside the limits")
        T = Box(lo, hi)
        states = [((T, 0), (X, k + 1)) for k in range(D)] + [((T, 0),)]
        return cls(
            tuple(states),
            form="back_within",
            text=f"whenever outside {_show(T)}, back within {D} step(s)",
        )

    @classmethod
    def at_most_once(cls, usual, otherwise, every: int) -> Promise:
        """In ``usual``, except that in any ``every`` steps in a row one value may lie outside it,
        but in ``otherwise``. "The door opens at most once in 30 minutes" with one step a minute:
        ``every=30``."""
        U, E, N = _as_box(usual, "usual"), _as_box(otherwise, "otherwise"), _steps(every, "every")
        if N < 1:
            raise ValueError("every must be at least 1")
        # state 0: the exception is free; state k: k more steps without one
        states = [((U, 0), (E, N - 1))] + [((U, k - 1),) for k in range(1, N)]
        return cls(
            tuple(states),
            form="at_most_once",
            text=f"in {_show(U)}, but once in any {N} step(s) only in {_show(E)}",
        )

    def both(self, other) -> Promise:
        """This promise and ``other``, on the same signal."""
        Q = as_promise(other)
        if Q.dim != self.dim:
            raise ValueError("the two promises are about signals of different dimensions")
        index = {(self.initial, Q.initial): 0}
        todo, states = [(self.initial, Q.initial)], []
        for s, t in todo:
            row = []
            for R, s2 in self.regions(s):
                for R2, t2 in Q.regions(t):
                    both = R.intersect(R2)
                    if both.empty():
                        continue
                    if (s2, t2) not in index:
                        index[s2, t2] = len(todo)
                        todo.append((s2, t2))
                    row.append((both, index[s2, t2]))
            states.append(row)
        return _from_regions(states, "both", f"{self.text}; and {Q.text}", self.dim)

    @staticmethod
    def stack(promises) -> Promise:
        """One promise about a signal with several parts, :math:`v = (v_1, v_2, \\dots)`: part
        :math:`j` keeps ``promises[j]`` (a promise, or a box in which it always lies)."""
        return _Stacked([as_promise(P) for P in promises])

    @classmethod
    def from_automaton(cls, automaton, sets: Mapping) -> Promise:
        """The promise that a deterministic automaton (:class:`~ddma.core.Automaton`) over named
        boxes describes: proposition ``a`` holds at a value that lies in ``sets["a"]``.

        Only automata that accept every endless run (acceptance ``t``) are taken: they reject a
        history only by having no edge for the next value, which is "once broken, always broken".
        Any other acceptance condition says something about "some day" and is refused."""
        if automaton.acceptance_kind != "all":
            raise ValueError(
                f"the automaton has the acceptance condition {automaton.acceptance}; " + _SOME_DAY
            )
        if not automaton.is_deterministic() or len(automaton.initial) != 1:
            raise ValueError("a promise needs a deterministic automaton with one initial state")
        missing = sorted(set(automaton.aps) - set(sets))
        if missing:
            raise ValueError(f"propositions without a box: {missing}")
        boxes = {a: _as_box(sets[a], f"the set {a!r}") for a in sets}
        dims = {B.dim for B in boxes.values()}
        if len(dims) != 1:
            raise ValueError("the named boxes must have the same dimension (give at least one)")
        n = dims.pop()
        cells = [(Region.of(_whole(n)), frozenset())]
        for a in automaton.aps:
            B, cut = boxes[a], []
            for R, letter in cells:
                hit = R.intersect(Region.of(B))
                if not hit.empty():
                    cut.append((hit, letter | {a}))
                cut += [(piece, letter) for piece in R.minus(Region.of(B))]
            cells = cut
        states = [
            [
                (R, e.dst[0])
                for R, letter in cells
                for e in automaton.out_edges(s)
                if e.guard.evaluate(letter)
            ]
            for s in range(automaton.n_states)
        ]
        text = automaton.name or "the histories of an automaton"
        return _from_regions(states, "automaton", text, n, automaton.initial[0][0])

    # ------------------------------------------------------------------ reading histories
    @property
    def n_states(self) -> int:
        """Number of monitor states."""
        return len(self.guards)

    def guards_at(self, state: int) -> tuple:
        """The ordered pairs ``(box, next state)`` of one monitor state."""
        return self.guards[state]

    def read(self, states, values) -> np.ndarray:
        """The monitor states after reading one value (row of ``values``) in each of ``states``;
        -1 where that breaks the promise or ``states`` is already -1. A value within 1e-12 of the
        closed side of a guard counts as inside when no guard contains it."""
        S, V = np.asarray(states, dtype=int), np.atleast_2d(np.asarray(values, dtype=float))
        if V.shape != (S.size, self.dim):
            raise ValueError(f"give one value with {self.dim} coordinate(s) per state")
        out = np.full(S.size, -1)
        for s in np.unique(S[S >= 0]):
            rows = np.flatnonzero(S == s)
            for R, t in self.regions(s):
                rows = rows[out[rows] < 0]
                out[rows[R.holds(V[rows])]] = t
            for R, t in self.whole_guards(s):
                rows = rows[out[rows] < 0]
                out[rows[R.holds(V[rows], _TOL)]] = t
        return out

    def step(self, state: int, value) -> int | None:
        """The monitor state after reading ``value`` in ``state``; None when the promise breaks."""
        t = int(self.read([state], np.reshape(np.asarray(value, dtype=float), (1, -1)))[0])
        return None if t < 0 else t

    def first_break(self, history) -> int | None:
        """The first step at which ``history`` (one value per row) breaks the promise, or None."""
        H = np.asarray(history, dtype=float)
        H = H.reshape(-1, 1) if H.ndim == 1 and self.dim == 1 else np.atleast_2d(H)
        s = self.initial
        for k, v in enumerate(H if H.size else ()):
            s = self.step(s, v)
            if s is None:
                return k
        return None

    def keeps(self, history) -> bool:
        """Whether ``history`` (one value per row, from step 0) keeps the promise so far."""
        return self.first_break(history) is None

    # ------------------------------------------------------------------ used by the checks
    @property
    def _own(self) -> dict:
        return self.__dict__.get("_open", {})

    def regions(self, state: int) -> tuple:
        """The disjoint pairs ``(region, next state)`` of ``state``: each guard without the
        guards before it."""
        if state in self._own:
            return self._own[state]
        if state not in self._pieces:
            out, earlier = [], []
            for B, t in self.guards_at(state):
                left = [Region.of(B)]
                for E in earlier:
                    left = [p for R in left for p in R.minus(Region.of(E))]
                out += [(R, t) for R in left if not R.empty()]
                earlier.append(B)
            self._pieces[state] = tuple(out)
        return self._pieces[state]

    def whole_guards(self, state: int) -> tuple:
        """The pairs ``(region, next state)`` before they are made disjoint: the closed guards, or
        the given regions when a side of them is open. They hold the same values as
        :meth:`regions`."""
        if state in self._own:
            return self._own[state]
        return tuple((Region.of(B), t) for B, t in self.guards_at(state))

    def branches(self, state: int, value: Region) -> tuple[list, bool]:
        """How the monitor can move from ``state`` when the value read is somewhere in the region
        ``value``: the pairs ``(part of the region, next state)`` and whether every value of the
        region keeps the promise (up to 1e-12, as in :mod:`ddma.core.network.contracts`)."""
        out, rest = [], [value]
        for R, t in self.regions(state):
            left = []
            for p in rest:
                hit = p.intersect(R)
                if hit.empty():
                    left.append(p)
                    continue
                out.append((hit, t))
                left += p.minus(R)
            rest = left
        kept = True
        for p in rest:  # slivers from rounding belong to the guard next to them
            near = [t for R, t in self.whole_guards(state) if p.inside(R, _TOL)]
            if near:
                out += [(p, t) for t in dict.fromkeys(near)]
            else:
                kept = False
        return out, kept

    def reachable(self) -> list[int]:
        """The monitor states that kept histories can reach, the initial one first."""
        found = {self.initial: None}
        todo = [self.initial]
        for s in todo:
            for _, t in self.regions(s):
                if t not in found:
                    found[t] = None
                    todo.append(t)
        return todo

    def longest(self) -> float:
        """The length of the longest kept history: infinite unless every history ends in a state
        in which each next value breaks the promise."""
        now, n = {self.initial}, len(self.reachable())
        for k in range(n):
            now = {t for s in now for _, t in self.regions(s)}
            if not now:
                return k
        return math.inf

    def states_by_step(self) -> tuple[list, int]:
        """The sets of monitor states that are possible before step 0, 1, ... for someone who
        knows only the time, up to the step after which they repeat; and the step to which the
        list returns after its end."""
        seen, out, now = {}, [], frozenset({self.initial})
        while now not in seen:
            seen[now] = len(out)
            out.append(now)
            now = frozenset(t for s in now for _, t in self.regions(s))
        return out, seen[now]

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "promise",
            "form": self.form,
            "text": self.text,
            "initial": self.initial,
            "regions": [
                [
                    {
                        "lo": R.lo.tolist(),
                        "hi": R.hi.tolist(),
                        "lo_open": R.lo_open.tolist(),
                        "hi_open": R.hi_open.tolist(),
                        "next": t,
                    }
                    for R, t in self.regions(s)
                ]
                for s in range(self.n_states)
            ],
        }


def _from_regions(states, form: str, text: str, dim: int, initial: int = 0) -> Promise:
    """A promise whose guards are disjoint regions (sides may be open)."""
    nothing = Box(np.full(dim, np.inf), np.full(dim, np.inf))  # a state in which all values break
    P = Promise(
        tuple(tuple((R.box, t) for R, t in row) or ((nothing, 0),) for row in states),
        initial,
        form,
        text,
    )
    object.__setattr__(P, "_open", {s: tuple(row) for s, row in enumerate(states)})
    return P


class _Stacked(Promise):
    """A promise about each part of a signal (:meth:`Promise.stack`). Its monitor states number the
    combinations of the parts' states and are never listed all at once."""

    def __init__(self, factors):
        flat = [P for Q in factors for P in getattr(Q, "factors", (Q,))]
        if not flat:
            raise ValueError("stack needs at least one promise")
        sizes = [P.n_states for P in flat]
        if math.prod(sizes) > 2**62:
            raise ValueError("too many combinations of monitor states")
        put = object.__setattr__
        put(self, "factors", tuple(flat))
        put(self, "sizes", tuple(sizes))
        put(self, "dim", sum(P.dim for P in flat))
        put(self, "initial", self._number([P.initial for P in flat]))
        put(self, "form", "stack")
        put(self, "text", "; ".join(f"part {j}: {P.text}" for j, P in enumerate(flat)))

    @property
    def n_states(self) -> int:
        """Number of combinations of monitor states."""
        return math.prod(self.sizes)

    @property
    def guards(self) -> tuple:
        """All guards, written out."""
        return tuple(self.guards_at(s) for s in range(self.n_states))

    def _number(self, states):
        out = 0
        for s, n in zip(states, self.sizes):
            out = out * n + s
        return out

    def _states(self, number):
        out = []
        for n in reversed(self.sizes):
            number, s = divmod(number, n)
            out.append(s)
        return out[::-1]

    def guards_at(self, state: int) -> tuple:
        """The products of the parts' guards. The first one that contains a value consists of each
        part's first one."""
        rows = [P.guards_at(s) for P, s in zip(self.factors, self._states(state))]
        return tuple(
            (
                Box(np.concatenate([B.lo for B, _ in c]), np.concatenate([B.hi for B, _ in c])),
                self._number([t for _, t in c]),
            )
            for c in itertools.product(*rows)
        )

    def regions(self, state: int) -> tuple:
        """The products of the parts' regions."""
        return self._products([P.regions(s) for P, s in self._now(state)])

    def _now(self, state: int):
        return zip(self.factors, self._states(state))

    def _products(self, rows) -> tuple:
        return tuple(
            (
                Region(
                    *(
                        np.concatenate([getattr(R, k) for R, _ in c])
                        for k in ("lo", "hi", "lo_open", "hi_open")
                    )
                ),
                self._number([t for _, t in c]),
            )
            for c in itertools.product(*rows)
        )

    def whole_guards(self, state: int) -> tuple:
        """The products of the parts' guards, open sides included."""
        return self._products([P.whole_guards(s) for P, s in self._now(state)])

    def read(self, states, values) -> np.ndarray:
        """See :meth:`Promise.read`; every part reads its own coordinates."""
        S, V = np.asarray(states, dtype=int), np.atleast_2d(np.asarray(values, dtype=float))
        if V.shape != (S.size, self.dim):
            raise ValueError(f"give one value with {self.dim} coordinate(s) per state")
        now, after, at, broken = self._states(S), [], 0, S < 0
        for P, s in zip(self.factors, now):
            t = P.read(np.where(broken, -1, s), V[:, at : at + P.dim])
            after.append(t)
            broken = broken | (t < 0)
            at += P.dim
        return np.where(broken, -1, self._number([np.maximum(t, 0) for t in after]))


def _show(B: Box) -> str:
    if not np.any(np.isfinite(B.lo)) and not np.any(np.isfinite(B.hi)):
        return "the whole space"
    return " x ".join(f"[{a:.6g}, {b:.6g}]" for a, b in zip(B.lo, B.hi))


def steps_within(duration: float, period: float) -> int:
    """How many whole steps of length ``period`` fit into ``duration``, in the same unit: "within
    10 minutes" with a step of 3 minutes is "within 3 steps". The numbers are taken as written, so
    ``steps_within(0.3, 0.1)`` is 3."""
    from ..relation.goals import _periods

    if not (period > 0 and math.isfinite(period)):
        raise ValueError("period must be a positive number")
    if math.isinf(duration):
        raise ValueError(_SOME_DAY)
    if not duration >= 0:
        raise ValueError("duration must be >= 0")
    return _periods(duration, period)


def as_promise(P) -> Promise:
    """``P`` itself, or the promise "always in the box P"."""
    return P if isinstance(P, Promise) else Promise.always(P)
