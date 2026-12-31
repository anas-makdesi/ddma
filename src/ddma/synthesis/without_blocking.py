"""Reach my goal on a real system without ever blocking the promises of the others (R-0400).

:func:`~ddma.synthesis.players.win_with_promises` asks whether the others can keep their promises
against *everything* I may do within my limits. That is strict: a car that may squeeze a gap by 2 m
per step could squeeze for ever, so nothing is proven, although a sensible driver squeezes once and
then waits. :func:`win_without_blocking` looks for the sensible controller itself: it reaches the
goal if the promises are kept, and **at every moment of every run the others still have a way to
keep them, against my controller and every disturbance**, unless they have broken one already.

For finite games this is the method of Majumdar, Piterman and Schmuck
(`majumdar2019environmentally`; :mod:`ddma.synthesis.friendly_games`). For a real system behind a
grid it needs more care: a grid model has moves that the real system can't make, and "the others can
still do it" must not rest on such a move. So two models of the same grid are used:

- ``mine``, my view: from a cell and my input, every cell that can follow *whatever the others do*;
- ``together``: from a cell, my input **and one input of the others**, every cell that can follow
  then. The controller only counts on the others being able to do something if one such input leads
  closer from every state of the cell, under every disturbance.

The step to the real system is new: theory register R-0400. Its assumptions on the two models are
those of the grid builder, so a next state within a few rounding errors of the outer border of the
grid is not covered.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.finite_model.finite import as_finite
from ..core.goal.automata import Acceptance, Automaton
from ..core.goal.labels import label_cells
from ..core.goal.promised_goals import goal_given_promises
from ..core.guarantee.guarantees import Citation, Guarantee, NeverBlocked
from ..core.system.players import Players
from ..core.system.timedomain import time_scope
from .friendly_games import GR1Solution, WitnessGame, _member, solve_gr1
from .players import _check_view, _live_states

__all__ = ["FriendlyController", "win_without_blocking"]

SOURCES = (
    Citation("majumdar2019environmentally", "Sec. 4, eqs. (15) and (18), Thm. 3 (finite games)"),
    Citation("reissig2017feedback", "Def. V.2 (states and their cells)"),
)


def _inf_sets(A: Automaton, what: str) -> list:
    """The acceptance sets a run has to visit again and again; only such conditions fit."""

    def parts(acc: Acceptance):
        if acc.op == "t":
            return []
        if acc.op == "Inf" and not acc.negated:
            return [acc.set]
        if acc.op == "and":
            return [s for a in acc.args for s in parts(a)]
        raise ValueError(
            f"{what} must ask for sets that are visited again and again (Inf(0) & Inf(1) ...), "
            f"not {A.acceptance}"
        )

    return sorted(set(parts(A.acceptance)))


class _Letters:
    """All automata side by side. A *memory* is a tuple of their states before the letter of the
    present state is read; an *effect* is what reading it does. Effects are numbered."""

    def __init__(self, promises, goal, always):
        self.parts = [*promises, goal] + ([] if always is None else [always])
        self.n_promises = len(promises)
        what = [f"promise {i + 1}" for i in range(len(promises))] + ["the goal", "always"]
        self.inf = [_inf_sets(A, w) for A, w in zip(self.parts, what)]
        if always is not None and self.inf[-1]:
            raise ValueError("always must be a safety condition (acceptance t): no Inf sets")
        self.live = [_live_states(A) for A in self.parts]
        self.aps = tuple(dict.fromkeys(a for A in self.parts for a in A.aps))
        self.start = tuple(A.initial[0][0] for A in self.parts)
        self.effects, self.number = [], {}
        self._read = {}
        self.assumed = [(i, s) for i in range(self.n_promises) for s in self.inf[i]]
        self.owed = [(self.n_promises, s) for s in self.inf[self.n_promises]]

    def read(self, memory, letter) -> int:
        """The number of the effect of ``letter`` (the names that are true)."""
        key = memory, letter
        if key not in self._read:
            self._read[key] = self._effect(memory, letter)
        return self._read[key]

    def _effect(self, memory, letter):
        after, seen, dead = [], [], []
        for i, (A, s) in enumerate(zip(self.parts, memory)):
            es = A.step(s, letter & set(A.aps)) if s >= 0 else ()
            ok = bool(es) and bool(self.live[i][es[0].dst[0]])
            after.append(int(es[0].dst[0]) if ok else -1)
            seen.append(frozenset(es[0].acc) if ok else frozenset())
            dead.append(not ok)
        k = self.n_promises
        broken = any(dead[:k])  # by the others: nothing but "always" is owed from now on
        lost = any(dead[k + 1 :]) or (dead[k] and not broken)
        if broken:
            after[: k + 1] = [-1] * (k + 1)
            seen = [frozenset()] * len(seen)
        if lost:
            after, seen = [-1] * len(after), [frozenset()] * len(seen)
        effect = (
            tuple(after),
            tuple(s in seen[i] for i, s in self.assumed),
            tuple(s in seen[i] for i, s in self.owed),
            broken and not lost,
            lost,
        )
        if effect not in self.number:
            self.number[effect] = len(self.effects)
            self.effects.append(effect)
        return self.number[effect]


def _letters_of(labels, aps):
    """``(class of each cell, letters each class allows)`` from conservative labels."""
    if not aps:
        return None, [[frozenset()]]
    cols = [labels.names.index(a) for a in aps]
    know = np.where(labels.inside[:, cols], 1, np.where(labels.outside[:, cols], 0, -1))
    kinds, cls = np.unique(know, axis=0, return_inverse=True)
    letters = [
        [
            frozenset(a for a, b in zip(aps, bits) if b)
            for bits in itertools.product(*((0, 1) if v < 0 else (v,) for v in row))
        ]
        for row in kinds
    ]
    return np.asarray(cls).reshape(-1), letters


def _build(L: _Letters, cls, letters, mine, together, pair_of):
    """The game: a node is a cell with an effect. Returns ``(game, node of (cell, effect), masks)``.

    ``pair_of``: (inputs of together,) the input of mine that each one contains."""
    # memories that can occur, and the effects each allows in each class of cells
    allowed, todo, known = {}, [L.start], {L.start}
    for m in todo:
        allowed[m] = [sorted({L.read(m, a) for a in ls}) for ls in letters]
        for e in {e for es in allowed[m] for e in es}:
            after, *_, lost = L.effects[e]
            if not lost and after not in known:
                known.add(after)
                todo.append(after)
    n_e, n_c = len(L.effects), len(letters)
    can = np.zeros((n_c, n_e), bool)  # some memory allows effect e in this class
    follow = np.zeros((n_e, n_c, n_e), bool)  # after effect e, in this class, effect e2
    for m, per_class in allowed.items():
        same = [e for e in range(n_e) if L.effects[e][0] == m and not L.effects[e][4]]
        for c, es in enumerate(per_class):
            can[c, es] = True
            for e in same:
                follow[e, c, es] = True
    F, Fw = as_finite(mine), as_finite(together)
    n_q, n_p = np.asarray(F.enabled_mask).shape
    n_v = np.asarray(Fw.enabled_mask).shape[1]
    cls = np.zeros(n_q, np.int64) if cls is None else cls
    node = np.full((n_q, n_e), -1, np.int64)
    at = can[cls]
    node[at] = np.arange(int(at.sum()))
    n = int(at.sum())
    q_of, e_of = np.nonzero(at)
    ptr, idx = (np.asarray(a, np.int64) for a in F.rows())
    ptw, idw = (np.asarray(a, np.int64) for a in Fw.rows())

    # a real step lies in both models, so a cell that my input rules out is left out
    row = np.repeat(np.arange(n_q * n_v), np.diff(ptw))
    mine_too = _member(
        (row // n_v * n_p + pair_of[row % n_v]) * n_q + idw,
        np.repeat(np.arange(n_q * n_p), np.diff(ptr)) * n_q + idx,
    )
    idw = idw[mine_too]
    ptw = np.concatenate([[0], np.cumsum(np.bincount(row[mine_too], minlength=n_q * n_v))])

    def expand(q, e, ptr, idx, row):
        """Successor nodes of the rows ``row`` from nodes with effect ``e``."""
        lens = ptr[row + 1] - ptr[row]
        first = np.repeat(ptr[row] - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        to = idx[first + np.arange(int(lens.sum()))]
        k = np.repeat(np.arange(row.size), lens)
        i, e2 = np.nonzero(follow[np.repeat(e, lens), cls[to]])
        # every row stays together: k[i] is sorted because i is
        return k[i], node[to[i], e2]

    # my moves: pairs (node, input) that keep the state in the grid whatever the others do
    size = np.diff(ptr).reshape(n_q, n_p)
    alive = np.array([not eff[4] for eff in L.effects], bool)
    nn = np.flatnonzero(alive[e_of])
    i, p = np.nonzero(np.asarray(F.enabled_mask, bool)[q_of[nn]] & (size[q_of[nn]] > 0))
    move_node, move_p = nn[i], p
    k, any_next = expand(q_of[move_node], e_of[move_node], ptr, idx, q_of[move_node] * n_p + move_p)
    any_ptr = np.concatenate([[0], np.cumsum(np.bincount(k, minlength=move_node.size))])
    number = np.full((n, n_p), -1, np.int64)
    number[move_node, move_p] = np.arange(move_node.size)
    # the answers: joint inputs whose own part is this move
    size = np.diff(ptw).reshape(n_q, n_v)
    i, v = np.nonzero(np.asarray(Fw.enabled_mask, bool)[q_of] & (size[q_of] > 0))
    wm = number[i, pair_of[v]]
    i, v, wm = i[wm >= 0], v[wm >= 0], wm[wm >= 0]
    k, wit_next = expand(q_of[i], e_of[i], ptw, idw, q_of[i] * n_v + v)
    wit_ptr = np.concatenate([[0], np.cumsum(np.bincount(k, minlength=i.size))])
    game = WitnessGame(n, move_node, any_ptr, any_next, wm, wit_ptr, wit_next)
    eff = L.effects
    masks = {
        "A": np.array([[eff[e][1][j] for e in e_of] for j in range(len(L.assumed))], bool),
        "G": np.array([[eff[e][2][j] for e in e_of] for j in range(len(L.owed))], bool),
        "free": np.array([eff[e][3] for e in e_of], bool),
        "lost": np.array([eff[e][4] for e in e_of], bool),
    }
    return game, node, masks, move_p, v


@dataclass(eq=False)
class FriendlyController:
    """What :func:`win_without_blocking` found: a controller with a small memory.

    The memory is ``(states of the automata, which goal is next)``; start with ``start`` and call
    ``decide(memory, x)`` at every step. ``solution``: the game's :class:`GR1Solution`.
    ``guarantee``: the :class:`~ddma.core.Guarantee` for the real system from the states of
    :meth:`contains`, or None; then ``no_guarantee`` says why."""

    players: Players
    player: str
    mine: object
    together: object
    propositions: dict
    solution: GR1Solution
    guarantee: Guarantee | None = None
    no_guarantee: str = ""
    _letters: _Letters = None
    _node: np.ndarray = None
    _move_input: np.ndarray = None
    _witness_input: np.ndarray = None
    _cells: np.ndarray = None

    @property
    def start(self) -> tuple:
        """The memory before the first state is read."""
        return self._letters.start, 0

    def _at(self, memory, x):
        """``(effect, node)`` of reading the state ``x``; node -1 outside the grid."""
        x = np.asarray(x, float).reshape(-1)
        L = self._letters
        letter = frozenset(a for a in L.aps if bool(np.all(self.propositions[a].contains(x))))
        e = L.read(memory[0], letter)
        q = int(np.asarray(self.mine.cell_of(x[None]))[0])
        return e, -1 if q < 0 or e >= self._node.shape[1] else int(self._node[q, e])

    def contains(self, x) -> np.ndarray:
        """Per state (rows of ``x``): the controller wins from here without blocking anyone. False
        means *not proven*. A state in which a promise is broken from the start is not counted."""
        x = np.atleast_2d(np.asarray(x, float))
        nodes = np.array([self._at(self.start, z)[1] for z in x], int)
        return (nodes >= 0) & self.solution.winning[np.maximum(nodes, 0)]

    def winning_cells(self) -> np.ndarray:
        """The cells of the grid in which every state is one of :meth:`contains`."""
        return self._cells.copy()

    def decide(self, memory, x) -> tuple:
        """``(u, others, next memory)`` in the state ``x``: my input, and an input of all the others
        together (in the order of the players and their coordinates) with which they would get
        closer to keeping their promises. They need not use it. ``others`` is None once a promise
        is broken for good."""
        e, k = self._at(memory, x)
        s, a = self.solution, memory[1]
        after, *_, broken, _ = self._letters.effects[e]
        if broken and k >= 0 and s.free[k]:
            return self._own(s.free_move[k]), None, (after, a)
        if k < 0 or not s.level[a, k]:
            raise ValueError("this state is not won with this memory")
        w, a = s.choose(k, a)
        others = np.array(self.together.U.points[self._witness_input[w]])
        _, rest, _ = self.players._split(self.player)
        return self._own(s.game.witness_move[w]), others[rest], (after, a)

    def _own(self, move):
        return np.array(self.mine.U.points[self._move_input[move]])


def _match(players, player, mine, together):
    """(inputs of together,) the number of the own input that each joint input contains."""
    record = getattr(together, "as_abstraction", lambda: None)()
    if record is None or record.concrete is not players.system:
        raise ValueError(
            "together must be an abstraction of players.system, with the inputs of all players: "
            "build it with system=players.system"
        )
    a, b = mine.X, together.X
    if a is not b and not (
        getattr(a, "shape", 0) == getattr(b, "shape", 1)
        and all(np.array_equal(x, y) for x, y in zip(a.cell_boxes(np.arange(a.n_cells)),
                                                     b.cell_boxes(np.arange(a.n_cells))))
    ):  # fmt: skip
        raise ValueError("mine and together must use the same grid")
    if getattr(mine, "periodic", ()) or getattr(together, "periodic", ()):
        raise ValueError("periodic grids are not supported here")
    for U in (mine.U, together.U):
        if not hasattr(U, "points"):
            raise ValueError("the inputs must be finitely many points")
    own, rest, others = players._split(player)
    P, V = np.asarray(mine.U.points, float), np.asarray(together.U.points, float)
    if np.any(V[:, rest] < others.lo) or np.any(V[:, rest] > others.hi):
        raise ValueError("together uses inputs of the others beyond their limits")
    same = (V[:, None, own] == P[None]).all(axis=2)
    if not same.any(axis=1).all():
        raise ValueError("the own part of every input of together must be an input of mine")
    return same.argmax(axis=1)


def win_without_blocking(
    players: Players,
    player: str,
    mine,
    together,
    goal: Automaton,
    promises: Mapping,
    propositions: Mapping,
    *,
    always: Automaton | None = None,
    pairs: str = "all",
    name: str = "goal given the promises",
) -> FriendlyController:
    """A controller that reaches ``goal`` if the others keep their promises, and that never makes it
    impossible for them (module docstring).

    - ``mine``: a grid abstraction of ``players.view(player)``.
    - ``together``: one of ``players.system`` on the same grid, whose inputs are joint inputs of all
      players: each contains an input of ``mine`` and an example of what the others may do. More
      examples can only help.
    - ``goal``, ``promises`` (player name -> automaton), ``always``: deterministic automata over
      sets of states. Goal and promises may ask for sets to be visited again and again and may
      forbid things for ever (missing edges); ``always`` only forbids, and is owed in any case.
    - ``propositions``: name -> set of states. ``pairs``: see
      :func:`~ddma.synthesis.friendly_games.solve_gr1`.

    Promises are kept by the others **together**: the way that stays open for them is one plan for
    all of them. Every player measures the whole state exactly."""
    from ..core.relation.goals import GoalRefused, cell_controller_guarantee

    if not isinstance(players, Players):
        raise TypeError("players must be a ddma.core.Players")
    promises = {str(p): A for p, A in promises.items()}
    if player in promises or set(promises) - set(players.names):
        raise ValueError("promises are made by the other players")
    _check_view(players, player, mine)
    pair_of = _match(players, player, mine, together)
    joined = goal_given_promises(list(promises.values()), goal, always)  # checks the automata
    missing = set(joined.automaton.aps) - set(propositions)
    if missing:
        raise ValueError(f"no set of states for {sorted(missing)}")
    note = "the controller reads the cell and the letter of the real state (R-0400)"
    found = [
        cell_controller_guarantee(joined.automaton, name, m, note=note) for m in (mine, together)
    ]
    for answer, _, _ in found:
        if answer is not None and not answer:
            raise GoalRefused(answer)
    L = _Letters(list(promises.values()), goal, always)
    labels = label_cells(mine.X, propositions, names=list(L.aps)) if L.aps else None
    cls, letters = _letters_of(labels, L.aps)
    game, node, masks, move_input, witness_input = _build(L, cls, letters, mine, together, pair_of)
    sol = solve_gr1(
        game, masks["A"], masks["G"], pairs=pairs, free=masks["free"], lost=masks["lost"]
    )
    n_q = mine.X.n_cells
    cls = np.zeros(n_q, int) if cls is None else cls
    first = [sorted({L.read(L.start, a) for a in ls}) for ls in letters]
    won = np.zeros((n_q, len(L.effects)), bool)
    won[node >= 0] = sol.winning[node[node >= 0]]
    cells = np.array([won[q, first[cls[q]]].all() for q in range(n_q)], bool)
    out = FriendlyController(
        players, player, mine, together, {a: propositions[a] for a in L.aps}, sol,
        _letters=L, _node=node, _move_input=move_input, _witness_input=witness_input, _cells=cells,
    )  # fmt: skip
    for _, g, why in found:
        if g is None:
            out.no_guarantee = f"nothing is known about the real system: {why}"
            return out
    out.guarantee = Guarantee(
        NeverBlocked(
            name,
            player,
            tuple(promises),
            {p: (B.lo.tolist(), B.hi.tolist()) for p, B in players.limits.items()},
        ),
        sources=SOURCES,
        depends_on=tuple(g for _, g, _ in found),
        results=("R-0400",),
        time_scope=time_scope(players.system),
        note="from the states of contains(x); every player measures the whole state exactly",
    )
    return out
