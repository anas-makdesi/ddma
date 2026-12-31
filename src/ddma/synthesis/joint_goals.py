"""One goal about several parts together, proven from what each part promises (R-0379).

"Never both cars in the crossing" is about two cars, but each car has its own controller and can
only promise something about itself: "I am past the crossing from step 6 on", "I stay in front of it
until step 5". :func:`check_joint_goal` answers whether these promises together already rule out the
bad situation. :func:`prove_joint_goal` first proves that every part keeps its promise in the
network (:func:`ddma.core.check_contracts`) and then gives the guarantee for the joint goal.

That a goal of the whole follows when the promises of the parts imply it is published: the
Composition Theorem of Abadi and Lamport (1995, `abadi1995conjoining`), Thm. 3, hypothesis 2(b); for
tubes around one plan for all agents `majumdar2021symbolic`, Thm. 3.1. "Imply" is a question
about languages: is there a history that keeps every promise and misses the goal? The monitors of
the promises and the automaton of the goal run side by side (`baier2008principles`, Sec. 4.2), and
:mod:`ddma.synthesis.emptiness` looks for such a run [elementary; R-0379].

Three answers:

- *implied*: every history that can go on for ever while the promises are kept meets the goal;
- *the promises are too weak*: one history is shown that keeps every promise and misses the goal.
  The real parts need not ever do this. They only have not promised that they won't;
- *not decided*: there are too many cases, or none of the histories found could be written down in
  numbers.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..core.geometry.polytope import Polytope
from ..core.geometry.sets import Box
from ..core.goal.automata import Acceptance, Automaton, Edge
from ..core.goal.ltl import Formula, parse_ltl
from ..core.guarantee.guarantees import Citation, Guarantee, JointGoalKept
from ..core.network.contracts import ContractReport, _contracts_of, _signal_dims, _whole
from ..core.network.promises import Promise, Region, as_promise
from ..core.system.timedomain import time_scope
from .emptiness import accepting_lasso, accepting_states

__all__ = ["JointGoalAnswer", "check_joint_goal", "prove_joint_goal"]

#: combinations of cases looked at before the check gives up ("not decided")
MAX_CASES = 500_000
#: linear programs solved, and cases kept per edge, while looking for a history in numbers
MAX_PROGRAMS, KEPT = 2_000, 20

SOURCES = (Citation("abadi1995conjoining", "Thm. 3 (Composition Theorem), hypothesis 2(b)"),)


# ------------------------------------------------------------------------------------ the goal


def _goal_automaton(goal) -> Automaton:
    """The goal as a deterministic automaton; a formula without temporal operators is owed at every
    step."""
    if isinstance(goal, str):
        goal = parse_ltl(goal)
    if isinstance(goal, Formula):
        if not goal.is_boolean():
            raise ValueError(
                "a formula given as the goal holds at every step and has no temporal operators; "
                "give an automaton for anything else, for example from a translator such as Spot "
                "(ddma.core.read_hoa)"
            )
        names = tuple(sorted(goal.atoms()))
        edge = Edge(0, goal, (0,), frozenset())
        return Automaton(1, ((0,),), names, 0, Acceptance("t"), (edge,), name=f"always {goal}")
    if not isinstance(goal, Automaton):
        raise TypeError("the goal must be a formula or an Automaton (ddma.core.read_hoa)")
    if len(goal.initial) != 1 or not goal.is_deterministic():
        raise ValueError("the goal must be deterministic with exactly one initial state")
    return goal


class _Goal:
    """The moves of the goal's automaton by letter (cached), and its lost states."""

    def __init__(self, A: Automaton):
        self.A, self.start, self._moves = A, A.initial[0][0], {}
        if len(A.aps) > 16:  # a formula for every step; larger automata are refused before
            self.live = np.ones(1, bool)
            return
        edges = [e for e in A.edges if any(e.guard.evaluate(v) for v in A._valuations())]
        colours = np.array([[s in e.acc for s in range(A.n_sets)] for e in edges], bool)
        self.live = accepting_states(
            A.n_states,
            [e.src for e in edges],
            [e.dst[0] for e in edges],
            colours.reshape(len(edges), A.n_sets),
            A.acceptance,
        )

    def move(self, state: int, letter: frozenset):
        """``(next state, colours)``; next state -1 when the goal can't be met any more."""
        if (state, letter) not in self._moves:
            out = self.A.step(state, letter)
            to = (out[0].dst[0], out[0].acc) if out else (-1, frozenset())
            self._moves[state, letter] = to if to[0] >= 0 and self.live[to[0]] else (-1, to[1])
        return self._moves[state, letter]


# ------------------------------------------------------------------------------------ the sets


class _Sets:
    """The named sets, taken apart: per part the boxes that its own signal is compared with, and the
    polytopes that compare several parts."""

    def __init__(self, names: list, dims: list, sets: Mapping, used):
        self.names, self.dims = names, dims
        self.at = np.cumsum([0, *dims])
        self.boxes: list = [{} for _ in names]  # part -> proposition -> Box
        self.joint: dict = {}  # proposition -> _Rows
        missing = sorted(set(used) - set(sets))
        if missing:
            raise ValueError(f"propositions without a set: {missing}")
        for a in used:
            S = sets[a]
            if isinstance(S, Mapping):
                self._by_part(a, S)
            elif isinstance(S, Polytope):
                if S.dim != self.at[-1]:
                    raise ValueError(f"the set {a!r} must have dimension {self.at[-1]}")
                self.joint[a] = _Rows(S)
            elif isinstance(S, Box) and S.dim == self.at[-1]:
                parts = {
                    n: Box(S.lo[i:j], S.hi[i:j])
                    for n, i, j in zip(names, self.at[:-1], self.at[1:])
                }
                self._by_part(a, {n: B for n, B in parts.items() if not _is_whole(B)} or parts)
            else:
                raise TypeError(
                    f"the set {a!r} must be a dict part -> Box, or a Box or Polytope over the "
                    f"signals of all parts side by side (dimension {self.at[-1]})"
                )

    def _by_part(self, a, S):
        if not S:
            raise ValueError(f"the set {a!r} names no part")
        for n, B in S.items():
            if n not in self.names:
                raise ValueError(f"the set {a!r} names the unknown part {n!r}")
            i = self.names.index(n)
            if not isinstance(B, Box) or B.dim != self.dims[i]:
                raise ValueError(f"the set {a!r} needs a Box of dimension {self.dims[i]} for {n!r}")
            self.boxes[i][a] = B

    def needed(self) -> list:
        """The parts that the goal speaks about."""
        return sorted(self.compared() | {i for i, boxes in enumerate(self.boxes) if boxes})

    def compared(self) -> set:
        """The parts that appear in a polytope: there the exact region of a value matters."""
        used = {j for P in self.joint.values() for terms, _ in P.exact for j, _ in terms}
        return {int(np.searchsorted(self.at, j, side="right")) - 1 for j in used}

    def letter(self, v) -> frozenset:
        """The propositions that hold at the joint value ``v``."""
        out = {
            a
            for a in {a for boxes in self.boxes for a in boxes}
            if all(
                np.all((v[i:j] >= b[a].lo) & (v[i:j] <= b[a].hi))
                for b, i, j in zip(self.boxes, self.at[:-1], self.at[1:])
                if a in b
            )
        }
        return frozenset(out | {a for a, P in self.joint.items() if P.holds(v)})


def _is_whole(B: Box) -> bool:
    return bool(np.all(np.isneginf(B.lo)) and np.all(np.isposinf(B.hi)))


class _Rows:
    """The inequalities of a polytope: ``exact`` in fractions, which decide everything, and ``H``,
    ``k`` with rows of length about 1 for the linear program, which only proposes values.

    A comparison in floating point can be wrong at a border, and also by a lot when the numbers are
    very small or very large."""

    def __init__(self, P: Polytope):
        H, k = np.asarray(P.H, float), np.asarray(P.k, float)
        if P.H_eq is not None and len(P.H_eq):
            E, e = np.asarray(P.H_eq, float), np.asarray(P.k_eq, float)
            H, k = np.vstack([H, E, -E]), np.concatenate([k, e, -e])
        if not np.isfinite(H).all() or not np.isfinite(k).all():
            raise ValueError("a polytope in the goal needs finite numbers")
        self.exact = [
            ([(int(j), Fraction(float(h[j]))) for j in np.flatnonzero(h)], Fraction(float(b)))
            for h, b in zip(H, k)
        ]
        size = np.abs(H).max(axis=1, initial=0.0)
        size = np.where(size > 0, size, 1.0)
        with np.errstate(over="ignore", under="ignore"):
            self.H, self.k = H / size[:, None], np.clip(k / size, -1e300, 1e300)

    def holds(self, v) -> bool:
        """Is the value ``v`` in the polytope?"""
        return all(sum(h * Fraction(float(v[j])) for j, h in terms) <= k for terms, k in self.exact)

    def on(self, R: Region) -> bool | None:
        """True when every value of ``R`` is in the polytope, False when none is; None: open."""
        every = True
        for terms, k in self.exact:
            low = _extreme(terms, R, -1)
            if low is not None and (low[0] > k or (low[0] == k and not low[1])):
                return False
            high = _extreme(terms, R, 1)
            every = every and high is not None and high[0] <= k
        return True if every else None


def _extreme(terms, R: Region, sign: int):
    """The largest (``sign`` 1) or smallest (-1) value of a linear term on ``R``, and whether a
    value of ``R`` takes it; None when there is no limit."""
    total, taken = Fraction(0), True
    for j, h in terms:
        upper = (h > 0) == (sign > 0)
        end = float(R.hi[j] if upper else R.lo[j])
        if not math.isfinite(end):
            return None
        total += h * Fraction(end)
        taken = taken and not bool(R.hi_open[j] if upper else R.lo_open[j])
    return total, taken


# ------------------------------------------------------------------------------- cases of a part


@dataclass(frozen=True)
class _Case:
    """Values of one part that are treated alike: they lie in ``region``, move the monitor to
    ``to`` and lie in exactly the boxes ``inside`` of the propositions about this part."""

    region: Region
    to: int
    inside: frozenset


def _endless(P: Promise) -> set:
    """The monitor states from which the promise can be kept for ever."""
    after = {s: {t for _, t in P.regions(s)} for s in P.reachable()}
    out = set(after)
    while True:
        dead = {s for s in out if not after[s] & out}
        if not dead:
            return out
        out -= dead


def _cases(P: Promise, state: int, boxes: Mapping, keep_all: bool, usable: set) -> list:
    """The values that ``P`` allows in ``state`` on the way to a ``usable`` state, sorted by next
    state and by the boxes they lie in."""
    pieces = [_Case(R, t, frozenset()) for R, t in P.regions(state) if t in usable]
    for a, B in boxes.items():
        cut, S = [], Region.of(B)
        for c in pieces:
            hit = c.region.intersect(S)
            if not hit.empty():
                cut.append(_Case(hit, c.to, c.inside | {a}))
            cut += [_Case(R, c.to, c.inside) for R in c.region.minus(S)]
        pieces = cut
    if keep_all:
        return pieces
    return list({(c.to, c.inside): c for c in reversed(pieces)}.values())


def _point(R: Region) -> np.ndarray:
    """A value in the region, in the middle where it has one."""
    lo, hi = R.lo, R.hi
    low, high = np.isfinite(lo), np.isfinite(hi)
    lo0, hi0 = np.where(low, lo, 0.0), np.where(high, hi, 0.0)
    mid = lo0 + (hi0 - lo0) / 2
    far = np.maximum(1.0, np.abs(lo0 + hi0))
    one = np.where(low, lo0 + far, np.where(high, hi0 - far, 0.0))
    return np.where(low & high, mid, one)


def _find_point(sets: _Sets, R: Region, letter: frozenset, budget: list):
    """A joint value in ``R`` at which exactly the polytopes in ``letter`` hold, far from all
    borders, or None. The linear program only proposes it; the caller tests the numbers."""
    from ..core.geometry.polytope import _lp

    inside = [P for a, P in sets.joint.items() if a in letter]
    outside = [P for a, P in sets.joint.items() if a not in letter]
    n = R.lo.size
    flat = R.lo == R.hi
    rows, rhs = [], []
    for j in range(n):
        for sign, side in ((-1.0, R.lo[j]), (1.0, R.hi[j])):
            if np.isfinite(side):
                rows.append(np.r_[np.where(np.arange(n) == j, sign, 0.0), 0.0 if flat[j] else 1.0])
                rhs.append(sign * side)
    for choice in itertools.product(*(range(len(P.k)) for P in outside)):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        A, b = list(rows), list(rhs)
        for P in inside:
            A += [np.r_[h, 1.0] for h in P.H]
            b += list(P.k)
        for P, r in zip(outside, choice):
            A.append(np.r_[-P.H[r], 1.0])
            b.append(-P.k[r])
        A.append(np.r_[np.zeros(n), 1.0])
        b.append(1.0)
        try:
            status, x, _ = _lp(np.r_[np.zeros(n), -1.0], np.array(A), np.array(b))
        except RuntimeError:
            continue
        if status == 0:
            v = np.where(flat, R.lo, x[:n])
            if R.holds(v[None])[0] and sets.letter(v) == letter:
                return v
    return None


# ---------------------------------------------------------------------------------- the answer


@dataclass(eq=False)
class JointGoalAnswer:
    """What :func:`check_joint_goal` or :func:`prove_joint_goal` found.

    - ``implied``: every history that can go on for ever while all promises are kept meets the goal
      (a proof). From :func:`prove_joint_goal`, also no finite one loses it, where a run may stop
      or the promises are proven up to a step only.
    - ``history``: when the promises are too weak, one history that shows it: part name ->
      array with one value per step, for the parts that the goal speaks about. It keeps their
      promises.
    - ``broken_at``: the step at which the goal is lost in it; None when no single step breaks the
      goal, but it is never met: then the steps from ``repeats_from`` on are repeated for ever.
    - ``reason``: why nothing was decided, or why there is no guarantee.
    - ``report``: from :func:`prove_joint_goal`, the :class:`~ddma.core.ContractReport` of the
      promises; ``guarantee``: the :class:`~ddma.core.Guarantee` of the joint goal, or None."""

    goal: Automaton
    implied: bool
    history: dict | None = None
    broken_at: int | None = None
    repeats_from: int | None = None
    reason: str = ""
    report: ContractReport | None = None
    guarantee: Guarantee | None = None

    @property
    def proven(self) -> bool:
        """The joint goal is proven for the network itself (only :func:`prove_joint_goal`)."""
        return self.guarantee is not None

    def __bool__(self) -> bool:
        raise TypeError("ask .implied (from the promises alone) or .proven (for the network)")

    def in_words(self) -> str:
        """The answer in plain words."""
        what = self.goal.name or "the goal"
        if self.implied:
            out = [f"The promises together imply the goal ({what})."]
        elif self.history is not None:
            out = [f"The promises are too weak for the goal ({what})."]
            shown = "; ".join(
                f"{n}: " + ", ".join(_show(v) for v in H) for n, H in self.history.items()
            )
            if self.broken_at is not None:
                out.append(f"They allow this, and the goal is lost at step {self.broken_at}: ")
            else:
                out.append(
                    "They allow this, with the steps from "
                    f"{self.repeats_from} on repeated for ever, and the goal is never met: "
                )
            out[-1] += shown + "."
            out.append("The parts need not do this, but nothing they promised rules it out.")
        else:
            out = [f"Not decided: {self.reason}."]
        if self.guarantee is not None:
            c = self.guarantee.claim
            text = "Every part is proven to keep its promise, so the goal holds in the network"
            if c.probability is not None:
                text += f" with probability at least {c.probability:.6g}"
                text += "" if c.horizon is None else f" up to step {c.horizon}"
            out.append(text + ".")
        elif self.report is not None and self.implied:
            out.append(f"No guarantee for the network: {self.reason}.")
        return "\n".join(out)


def _show(v) -> str:
    v = np.round(np.atleast_1d(v), 6) + 0.0
    return f"{v[0]:g}" if v.size == 1 else "(" + ", ".join(f"{x:g}" for x in v) + ")"


# ----------------------------------------------------------------------------------- the check


def check_joint_goal(promises: Mapping, goal, sets: Mapping) -> JointGoalAnswer:
    """Do the ``promises`` of several parts together imply ``goal``?

    - ``promises``: part name -> :class:`~ddma.core.Promise` about this part's own signal (or a
      :class:`~ddma.core.Box`: always in it).
    - ``goal``: a formula without temporal operators, owed at every step, for example
      ``"!(a_inside & b_inside)"``; or a deterministic :class:`~ddma.core.Automaton` with any
      acceptance condition, for example "both are through some day".
    - ``sets``: proposition -> what it means. ``{"a": Box}``: part ``a`` lies in the box (several
      parts: all of them do). A :class:`~ddma.core.Polytope` or :class:`~ddma.core.Box` over the
      signals of all parts side by side, in the order of ``promises``, compares parts, for example
      the distance between two cars.

    This is about the promises only; that the parts keep them is a separate proof
    (:func:`prove_joint_goal` makes both). Only histories count that can go on for ever while the
    promises are kept. All comparisons are exact for the numbers as the computer stores them, with
    no tolerance. Without polytopes the answer is yes or no, unless there are too many cases or two
    borders are next to each other in floating point, or close to the largest number."""
    if not promises:
        raise ValueError("give at least one promise")
    return _check(promises, _goal_automaton(goal), sets, endless=True)


def _check(promises: Mapping, A: Automaton, sets: Mapping, endless: bool) -> JointGoalAnswer:
    """``endless``: only histories count that can go on for ever while the promises are kept.
    Without it every finite history counts, for promises that are only proven up to a step."""
    names = [str(n) for n in promises]
    if len(set(names)) < len(names):
        raise ValueError("two parts have the same name")
    Ps = [as_promise(P) for P in promises.values()]
    S = _Sets(names, [P.dim for P in Ps], sets, A.aps)
    for n, P in zip(names, Ps):
        if P.longest() < math.inf:
            raise ValueError(
                f"the promise of {n!r} can't be kept for more than {P.longest()} step(s), so "
                "everything would follow from it"
            )
    if not S.needed():
        raise ValueError("the goal says nothing about any part")
    G = _Goal(A)
    if not G.live[G.start]:
        raise ValueError("no history meets this goal")
    usable = [_endless(P) if endless else set(P.reachable()) for P in Ps]
    graph = _explore(Ps, S, G, usable)
    if graph is None:
        return JointGoalAnswer(A, False, reason=f"more than {MAX_CASES} cases to look at")
    src, dst, colours, cases, n = graph
    every = np.ones(len(src), bool)
    never, alive = A.acceptance.negation(), dst >= 0

    def unmet(edges):
        rows = np.flatnonzero(edges & alive)
        lasso = accepting_lasso(n, src[rows], dst[rows], colours[rows], never, 0)
        if lasso is None:
            return None
        return [rows[e] for e in (*lasso.prefix, *lasso.cycle)], len(lasso.prefix)

    if _first_loss(src, dst, every) is None and unmet(every) is None:
        return JointGoalAnswer(A, True)
    # something is not ruled out: show it with numbers
    budget = [MAX_PROGRAMS]
    values = [_value(S, kept, budget) for kept in cases]
    known = np.array([v is not None for v in values], bool)
    found, path = JointGoalAnswer(A, False), _first_loss(src, dst, known)
    if path is not None:
        found.broken_at = len(path) - 1
    else:
        run = unmet(known)
        if run is None:
            found.reason = (
                "the check does not prove the goal, but no history in numbers was found that "
                "keeps the promises and misses it"
            )
            return found
        path, found.repeats_from = run
    H = np.array([values[e] for e in path])
    found.history = {names[i]: H[:, S.at[i] : S.at[i + 1]] for i in S.needed()}
    return found


def _explore(Ps, S: _Sets, G: _Goal, usable: list):
    """All combinations of monitor states and goal states: ``(src, dst, colours, values, n)``, one
    entry per edge, or None when there are too many. ``dst`` is -1 where the goal is lost.
    ``values`` holds for each edge some of its cases ``(region, letter, sure)``."""
    need, exact = S.needed(), S.compared()
    options: dict = {}
    start = (*(Ps[i].initial for i in need), G.start)
    number, todo, edges, count = {start: 0}, [start], {}, 0
    for node in todo:
        *states, g = node
        for i, s in zip(need, states):
            if (i, s) not in options:
                options[i, s] = _cases(Ps[i], s, S.boxes[i], i in exact, usable[i])
        for cases in itertools.product(*(options[i, s] for i, s in zip(need, states))):
            R = _joint_region(S, need, cases)
            for letter, sure in _letters(S, need, cases, R):
                count += 1
                if count > MAX_CASES:
                    return None
                to, acc = G.move(g, letter)
                nxt = (*(c.to for c in cases), to)
                if to >= 0 and nxt not in number:
                    number[nxt] = len(number)
                    todo.append(nxt)
                key = (number[node], number[nxt] if to >= 0 else -1, acc)
                kept = edges.setdefault(key, [])
                if len(kept) < KEPT and not (kept and kept[0][2]):
                    kept.insert(0 if sure else len(kept), (R, letter, sure))
    colours = np.zeros((len(edges), G.A.n_sets), bool)
    for e, (_, _, acc) in enumerate(edges):
        colours[e, list(acc)] = True
    src, dst = (np.array([k[j] for k in edges], int) for j in (0, 1))
    return src, dst, colours, list(edges.values()), len(number)


def _joint_region(S: _Sets, need, cases) -> Region:
    """The values of all parts side by side; parts that the goal does not speak about: 0."""
    n = S.at[-1]
    R = Region(np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool))
    for i, c in zip(need, cases):
        at = slice(S.at[i], S.at[i + 1])
        R.lo[at], R.hi[at] = c.region.lo, c.region.hi
        R.lo_open[at], R.hi_open[at] = c.region.lo_open, c.region.hi_open
    return R


def _letters(S: _Sets, need, cases, R: Region):
    """The propositions that can hold together at a value in ``R``, as pairs ``(letter, sure)``:
    never too few, and exactly the possible ones when ``sure``."""
    held = {}
    for i, c in zip(need, cases):
        for a in S.boxes[i]:
            held[a] = held.get(a, True) and a in c.inside
    fixed, open_ = {a for a, yes in held.items() if yes}, []
    for a, P in S.joint.items():
        holds = P.on(R)
        if holds is None:
            open_.append(a)
        elif holds:
            fixed.add(a)
    for bits in itertools.product((False, True), repeat=len(open_)):
        yield frozenset(fixed | {a for a, b in zip(open_, bits) if b}), not open_


def _value(S: _Sets, kept: list, budget: list):
    """A joint value for one of the cases of an edge, tested number by number, or None (then the
    edge may not be real)."""
    for R, letter, sure in kept:
        v = _point(R) if sure else _find_point(S, R, letter, budget)
        if v is not None and R.holds(v[None])[0] and S.letter(v) == letter:
            return v
    return None


def _first_loss(src, dst, usable):
    """The edges of a shortest run over ``usable`` edges to the first one that loses the goal, or
    None."""
    out: dict = {}
    for e in np.flatnonzero(usable):
        out.setdefault(int(src[e]), []).append(int(e))
    came, todo = {0: None}, [0]
    for s in todo:
        for e in out.get(s, ()):
            t = int(dst[e])
            if t < 0:
                path = [e]
                while came[s] is not None:
                    path.append(came[s])
                    s = int(src[came[s]])
                return path[::-1]
            if t not in came:
                came[t] = e
                todo.append(t)
    return None


# --------------------------------------------------------------------------------- the network


def prove_joint_goal(
    net, goal, sets: Mapping, contracts=None, *, inputs=None, disturbances=None, **options
) -> JointGoalAnswer:
    """Prove ``goal`` for a :class:`~ddma.core.Network` from the contracts of its parts.

    First :func:`ddma.core.check_contracts` with ``contracts`` (default ``net.contracts``),
    ``inputs``, ``disturbances`` and ``options`` proves that every part keeps its promise. Then
    :func:`check_joint_goal` asks whether the promises imply the goal; ``goal`` and ``sets`` are
    described there, with the parts named as in the network and side by side in its order. A part
    without a contract promises nothing. Parts that do not influence each other are a network
    without couplings.

    With random parts the goal gets the probability with which all promises are kept
    (:func:`~ddma.core.check_contracts`). If that holds up to a step only, the goal must be one that
    a run loses at some step (acceptance ``t``), and it is proven up to that step.

    What the contracts assume about the outside may allow histories that can't go on. Then the goal
    must also not be lost in any finite history that keeps the promises."""
    A = _goal_automaton(goal)
    cs = _contracts_of(net, contracts)
    report = net.check_contracts(contracts, inputs=inputs, disturbances=disturbances, **options)
    promises = {
        name: as_promise(_whole(n) if c is None else c.guarantee)
        for name, n, c in zip(net.names, _signal_dims(net), cs, strict=True)
    }
    kept = None if report.guarantee is None else report.guarantee.claim
    # a run may stop when its outside can't go on; then finite histories count as well
    goes_on = kept is None or kept.horizon is None
    known = () if kept is None else (kept.inputs, kept.disturbances)
    for outside in (inputs, disturbances, *known):
        if isinstance(outside, Promise) and _endless(outside) != set(outside.reachable()):
            goes_on = False
    answer = _check(promises, A, sets, endless=goes_on)
    answer.report = report
    if not answer.implied:
        return answer
    if not report.proven or kept is None:
        failed = next(
            (c for c in (*report.compatibility, *report.components) if not c.proven), None
        )
        why = (
            ""
            if failed is None
            else f" ({failed.name}: {'; '.join(failed.failures) or failed.how})"
        )
        answer.reason = "it is not proven that every part keeps its promise" + why
        return answer
    for outside in (kept.inputs, kept.disturbances):
        if isinstance(outside, Promise) and outside.longest() < math.inf:
            answer.reason = (
                f"what is assumed about the outside can't hold for more than {outside.longest()} "
                "step(s), so nothing follows for longer runs"
            )
            return answer
    if kept.horizon is not None and A.acceptance_kind != "all":
        answer.reason = (
            f"the promises are proven up to step {kept.horizon} only, and this goal can't be "
            "decided after finitely many steps"
        )
        return answer
    answer.guarantee = Guarantee(
        JointGoalKept(
            A.name or "the goal",
            tuple(net.names),
            kept.inputs,
            kept.disturbances,
            kept.probability,
            kept.horizon,
        ),
        sources=SOURCES,
        depends_on=(report.guarantee,),
        results=("R-0379",),
        time_scope=time_scope(net.system),
        note="about the signals that the network reads from its parts, at the steps only; the "
        "contracts are checked with a tolerance of 1e-12 at every step (R-0239)",
    )
    return answer
