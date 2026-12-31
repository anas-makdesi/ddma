"""Win a game without ever making it impossible for the others to keep their promise.

"If the other robot visits its corners again and again, I visit mine" is true for a robot that
stands in the doorway for ever: the other one can't keep its promise. Majumdar, Piterman and Schmuck
(`majumdar2019environmentally`) ask for more. The controller has to satisfy

1. **the goal**: in every play in which all *assumptions* (sets of nodes the others promise to visit
   again and again) are met, all *guarantees* (sets I promise to visit again and again) are met;
2. **no blocking**: after every finite play under the controller, the others can still go on in such
   a way that all assumptions are met.

:func:`solve_gr1` computes the nodes from which this is possible, and the controller, with their
fixed point with four levels (their eq. (15)); with ``blocking=True`` it solves the usual game,
condition 1 only (`bloem2012synthesis`; their eq. (8), three levels). For every guarantee :math:`a`:

.. math::

   \\nu Z_a.\\; \\mu Y_a.\\; \\bigcup_b \\nu X_{ab}.\\; \\mu W_{ab}.\\;
   (G_a \\cap \\mathrm{Pre}(Z_{a+1})) \\cup \\mathrm{Pre}(Y_a) \\cup
   (\\overline{A_b} \\cap \\mathrm{CondPre}(W_{ab}, X_{ab} \\setminus A_b)).

In words: at a node of the last kind I avoid the assumption :math:`A_b` for as long as the others
want to stay, but one of *their* moves always leads one step closer to the guarantee. So a play that
stays there for ever breaks assumption :math:`b`, and the others can leave whenever they like.

**The game** (:class:`WitnessGame`) is a little more general than in the paper, for the step to real
systems (:mod:`ddma.synthesis.without_blocking`). At a node I choose a *move* and a *witness*: a
choice of the others that would lead closer. The others then do what they want: the play goes to any
node of ``any_next``, and to one of ``witness_next`` if they follow the witness, perhaps to several
because of a disturbance. In the paper every node belongs to one side and a witness is a single edge
(:func:`turn_based_game`); then both notions agree.

``lost`` nodes must never be visited. ``free`` nodes are those where the others have already broken
a promise that can't be repaired: nothing is owed there any more except to avoid ``lost`` nodes, and
a witness never leads there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.goal.automata import Acceptance
from .emptiness import accepting_states
from .games import _gather

__all__ = ["GR1Solution", "WitnessGame", "solve_gr1", "turn_based_game"]


def _rows(ptr, idx, n, what):
    ptr, idx = np.asarray(ptr, np.int64).reshape(-1), np.asarray(idx, np.int64).reshape(-1)
    if ptr.size == 0 or ptr[0] != 0 or ptr[-1] != idx.size or np.any(np.diff(ptr) <= 0):
        raise ValueError(f"{what}: every row needs at least one node")
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError(f"{what}: nodes must be 0..{n - 1}")
    return ptr, idx


def _reverse(ptr, idx, n):
    """``(ptr, row)``: the rows in which each node occurs."""
    row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    order = np.argsort(idx, kind="stable")
    return np.concatenate([[0], np.cumsum(np.bincount(idx, minlength=n))]), row[order]


def _distinct(a):
    """The different entries of nonnegative numbers, sorted (faster here than ``np.unique``)."""
    a = np.sort(a)
    return a[np.diff(a, prepend=-1) > 0]


def _member(a, pool):
    """(a,) bool: which entries occur in ``pool`` (faster here than ``np.isin``)."""
    pool = np.sort(pool)
    at = np.searchsorted(pool, a)
    return pool[np.minimum(at, pool.size - 1)] == a if pool.size else np.zeros(np.shape(a), bool)


def _inside(game, move, ptr, idx):
    """(idx,) bool: the node of each entry can follow the move of its row."""
    entry = np.repeat(np.asarray(move), np.diff(ptr)) * game.n + idx
    every = np.repeat(np.arange(game.move_node.size), np.diff(game.any_ptr)) * game.n
    return _member(entry, every + game.any_next)


@dataclass(eq=False)
class WitnessGame:
    """A finite game in which every decision names a move of mine and a possible answer.

    - ``n``: number of nodes.
    - ``move_node`` (moves,): the node of each move. ``any_ptr``, ``any_next``: the nodes that can
      follow move ``k``, whatever the others do, are ``any_next[any_ptr[k]:any_ptr[k + 1]]``.
    - ``witness_move`` (witnesses,): the move each witness belongs to. ``witness_ptr``,
      ``witness_next``: the nodes that can follow if the others follow the witness, some of those of
      the move.

    A node without a move, or whose moves have no witness, is lost."""

    n: int
    move_node: np.ndarray
    any_ptr: np.ndarray
    any_next: np.ndarray
    witness_move: np.ndarray
    witness_ptr: np.ndarray
    witness_next: np.ndarray
    _back: tuple = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.n = int(self.n)
        self.move_node = np.asarray(self.move_node, np.int64).reshape(-1)
        self.witness_move = np.asarray(self.witness_move, np.int64).reshape(-1)
        self.any_ptr, self.any_next = _rows(self.any_ptr, self.any_next, self.n, "any_next")
        self.witness_ptr, self.witness_next = _rows(
            self.witness_ptr, self.witness_next, self.n, "witness_next"
        )
        for a, top, ptr, what in (
            (self.move_node, self.n, self.any_ptr, "move_node"),
            (self.witness_move, self.move_node.size, self.witness_ptr, "witness_move"),
        ):
            if a.size != ptr.size - 1 or (a.size and (a.min() < 0 or a.max() >= top)):
                raise ValueError(f"{what}: one entry in 0..{top - 1} per row")

        if not np.all(_inside(self, self.witness_move, self.witness_ptr, self.witness_next)):
            raise ValueError("witness_next must be a part of any_next of the same move")

    @property
    def witness_node(self) -> np.ndarray:
        """(witnesses,) the node of each witness."""
        return self.move_node[self.witness_move]

    def back(self):
        """The rows of ``any_next`` and of ``witness_next`` in which each node occurs."""
        if self._back is None:
            self._back = (
                _reverse(self.any_ptr, self.any_next, self.n),
                _reverse(self.witness_ptr, self.witness_next, self.n),
            )
        return self._back

    def moves_into(self, S) -> np.ndarray:
        """(moves,) bool: whatever the others do, the next node lies in ``S``."""
        return np.logical_and.reduceat(S[self.any_next], self.any_ptr[:-1]) if len(
            self.move_node
        ) else np.zeros(0, bool)  # fmt: skip

    def witnesses_into(self, S) -> np.ndarray:
        """(witnesses,) bool: if the others follow the witness, the next node lies in ``S``."""
        return np.logical_and.reduceat(S[self.witness_next], self.witness_ptr[:-1]) if len(
            self.witness_move
        ) else np.zeros(0, bool)  # fmt: skip


def turn_based_game(mine, successors: Sequence) -> WitnessGame:
    """The game of the paper: node ``q`` belongs to me (``mine[q]``) or to the others, and its owner
    picks the next node among ``successors[q]``."""
    mine = np.asarray(mine, bool).reshape(-1)
    if len(successors) != mine.size:
        raise ValueError("one list of successors per node")
    node, any_rows, move, witness = [], [], [], []
    for q, out in enumerate(successors):
        out = [int(r) for r in out]
        if not out:
            continue
        for row in [[r] for r in out] if mine[q] else [out]:
            node.append(q)
            any_rows.append(row)
        first = len(node) - (len(out) if mine[q] else 1)
        for i, r in enumerate(out):
            move.append(first + i if mine[q] else first)
            witness.append(r)
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in any_rows])]).astype(np.int64)
    flat = [r for row in any_rows for r in row]
    return WitnessGame(mine.size, node, ptr, flat, move, np.arange(len(move) + 1), witness)


@dataclass(eq=False)
class GR1Solution:
    """What :func:`solve_gr1` found.

    - ``winning`` (n,) bool: the nodes from which I win (``free`` nodes are not counted).
    - ``free`` (n,) bool: the ``free`` nodes from which I can avoid ``lost`` for ever.
    - ``guarantees``: the sets the controller visits in turn: those given, then the assumptions that
      were added (``added``, their numbers) because the guarantees alone do not imply them.
    - ``level`` (guarantees, n): the paper's :math:`i`, how many times an assumption can still be
      met before guarantee ``a``; 0 where I do not win.
    - ``steps`` (guarantees, assumptions, n): the paper's :math:`j`, how many steps the others need
      at most to the next level if they follow the witnesses while assumption ``b`` is avoided; 0
      where ``b`` can't be avoided on this level. (``level``, ``steps``) is the rank of
      their eq. (16). With ``blocking=True`` it is 1 or 2 only: progress can be forced, or not.
    - ``witness`` (guarantees, assumptions, n): the number of the witness to use, -1 where none.
    - ``free_move`` (n,): the move to use in ``free`` nodes, -1 elsewhere."""

    game: WitnessGame
    winning: np.ndarray
    free: np.ndarray
    guarantees: np.ndarray
    added: tuple
    level: np.ndarray
    steps: np.ndarray
    witness: np.ndarray
    free_move: np.ndarray
    blocking: bool = False

    def avoided(self, a: int, q: int) -> int:
        """The assumption avoided at node ``q`` on the way to guarantee ``a``: the first possible.
        On one level it can only get smaller, so it stops changing: no memory is needed for it."""
        return int(np.argmax(self.steps[a, :, q] > 0))

    def choose(self, q: int, a: int = 0) -> tuple:
        """``(witness, next a)`` at node ``q`` on the way to guarantee ``a`` (start with 0): play
        the move ``game.witness_move[witness]``."""
        if not self.level[a, q]:
            raise ValueError(f"node {q} is not won on the way to guarantee {a}")
        b = self.avoided(a, q)
        reached = self.level[a, q] == 1 and self.steps[a, b, q] == 1
        return int(self.witness[a, b, q]), (a + 1) % len(self.guarantees) if reached else a


def _safe(game, S):
    """``(T, move)``: the nodes of ``S`` where the play can be kept in ``S`` for ever."""
    T = S.copy()
    while True:
        ok = game.moves_into(T)
        new = np.zeros(game.n, bool)
        new[game.move_node[ok]] = True
        new &= T
        if np.array_equal(new, T):
            break
        T = new
    move = np.full(game.n, -1, np.int64)
    k = np.flatnonzero(ok)[::-1]
    move[game.move_node[k]] = k
    return T, np.where(T, move, -1)


def _first(node, ok, n, wanted):
    """(n,) the first row of each node of ``wanted`` among the rows ``ok``; -1 where none."""
    out = np.full(n, -1, np.int64)
    k = np.flatnonzero(ok)[::-1]
    out[node[k]] = k
    return np.where(wanted, out, -1)


def _implied(game, A, G, inside) -> list:
    """The assumptions that some play in ``inside`` through all guarantees again and again can
    miss (the check of the paper at the end of its Sec. 4)."""
    src = np.repeat(game.move_node, np.diff(game.any_ptr))
    out = []
    for b, Ab in enumerate(A):
        stay = inside & ~Ab
        e = stay[src] & stay[game.any_next]
        acc = Acceptance("t")
        for a in range(len(G)):
            acc = Acceptance("and", (acc, Acceptance("Inf", set=a)))
        if accepting_states(game.n, src[e], game.any_next[e], G[:, src[e]].T, acc).any():
            out.append(b)
    return out


def _sets(sets, n, what):
    S = np.asarray(sets, bool)
    S = S.reshape(0, n) if S.size == 0 else np.atleast_2d(S)
    if S.shape[1] != n:
        raise ValueError(f"{what}: one bool per node")
    return S if len(S) else np.ones((1, n), bool)  # nothing asked: every node will do


def solve_gr1(
    game: WitnessGame,
    assumptions,
    guarantees,
    *,
    blocking: bool = False,
    pairs: str = "all",
    free=None,
    lost=None,
) -> GR1Solution:
    """Visit every set of ``guarantees`` again and again if the others visit every set of
    ``assumptions`` again and again, without ever blocking them (module docstring).

    - ``assumptions``, ``guarantees``: lists of (n,) bool.
    - ``blocking=True``: the usual game. The controller may then win by blocking the others.
    - ``pairs="same"``: the paper's heuristic (its Sec. 6): on the way to guarantee ``a`` only
      assumption ``a`` is avoided (modulo their number). Faster at times; it can miss winning nodes.
    - ``free``, ``lost``: (n,) bool, see the module docstring.

    No blocking is only certain when a play that meets all guarantees meets all assumptions. As the
    paper proposes, assumptions for which this fails are added to the guarantees; this changes
    nothing in condition 1. Without them the winning nodes are the same or more."""
    if pairs not in ("all", "same"):
        raise ValueError("pairs must be 'all' or 'same'")
    n = game.n
    A, G = _sets(assumptions, n, "assumptions"), _sets(guarantees, n, "guarantees")
    no = np.zeros(n, bool)
    lost = no if lost is None else np.asarray(lost, bool).reshape(n)
    free = no if free is None else np.asarray(free, bool).reshape(n)
    T, free_move = _safe(game, free & ~lost)
    arena = ~free & ~lost
    added = () if blocking else tuple(_implied(game, A, G, arena))
    G = np.concatenate([G, A[list(added)]])
    n_a, n_b = len(G), len(A)

    node_w = game.witness_node
    level = np.zeros((n_a, n), np.int32)
    steps = np.zeros((n_a, n_b, n), np.int32)
    witness = np.full((n_a, n_b, n), -1, np.int64)

    def pre(S):
        """Witnesses with which the next node surely lies in S (or the others break a promise)."""
        ok = game.moves_into(S | T)[game.witness_move]
        return ok if blocking else ok & game.witnesses_into(S)

    def nodes(rows):
        out = np.zeros(n, bool)
        out[node_w[rows]] = True
        return out & arena

    by_move = np.argsort(game.witness_move, kind="stable")
    of_move = np.concatenate(
        [[0], np.cumsum(np.bincount(game.witness_move, minlength=game.move_node.size))]
    )

    def closer(base, hold, may):
        """The least W: ``base``, and nodes of ``may`` with a witness into W and a move into
        W, ``hold`` or T. Returns the step at which each node enters, and its witness."""
        (any_ptr, any_row), (wit_ptr, wit_row) = game.back()
        good = hold | T
        left_any = np.add.reduceat(~good[game.any_next], game.any_ptr[:-1], dtype=np.int64)
        left_wit = np.diff(game.witness_ptr).copy()
        step = base.astype(np.int32)
        pick = np.full(n, -1, np.int64)
        new, j = np.flatnonzero(base), 1
        while new.size:
            j += 1
            rows = _gather(wit_ptr, wit_row, new)
            np.subtract.at(left_wit, rows, 1)
            fresh = _gather(any_ptr, any_row, new[~good[new]])
            np.subtract.at(left_any, fresh, 1)
            # only witnesses with a counter that changed can have become good
            fresh = _distinct(fresh[left_any[fresh] == 0])
            k = np.concatenate([rows, _gather(of_move, by_move, fresh)])
            k = k[(left_wit[k] == 0) & (left_any[game.witness_move[k]] == 0)]
            k = k[may[node_w[k]] & (step[node_w[k]] == 0)]
            k = np.sort(k)[::-1]  # the first witness of a node is written last
            pick[node_w[k]] = k
            step[node_w[k]] = j
            new = _distinct(node_w[k])
        return step, pick

    Z = np.broadcast_to(arena, (n_a, n)).copy()
    if not game.witness_move.size:
        Z[:] = False
    same = 0
    a = 0
    while same < n_a and game.witness_move.size:
        ahead = pre(Z[(a + 1) % n_a])
        D = nodes(ahead) & G[a]
        level[a], steps[a], witness[a] = 0, 0, -1
        Y, i = no, 0
        while True:
            i += 1
            back = pre(Y)
            E = nodes(back) & ~D
            base = D | E
            first = np.where(D, _first(node_w, ahead, n, D), _first(node_w, back, n, E))
            new = Y | base
            for b in [a % n_b] if pairs == "same" else range(n_b):
                X = arena
                while True:
                    may = arena & ~A[b] & ~base
                    if blocking:
                        ok = game.moves_into(X | base | T)[game.witness_move]
                        step = np.where(base, 1, np.where(nodes(ok) & may & X, 2, 0))
                        pick = _first(node_w, ok, n, step == 2)
                    else:
                        step, pick = closer(base, X & ~A[b], may)
                    W = step > 0
                    if np.array_equal(W, X):
                        break
                    X = W
                enter = W & ~Y
                steps[a, b][enter] = step[enter]
                witness[a, b][enter] = np.where(base, first, pick)[enter]
                new = new | W
            level[a][new & ~Y] = i
            if np.array_equal(new, Y):
                break
            Y = new
        # base nodes belong to every b, also to those that "same" leaves out
        one = (steps[a] == 1).any(axis=0)
        w1 = witness[a].max(axis=0, initial=-1, where=steps[a] == 1)
        steps[a][:, one], witness[a][:, one] = 1, w1[one]
        same = same + 1 if np.array_equal(Y, Z[a]) else 0
        Z[a] = Y
        a = (a + 1) % n_a
    return GR1Solution(
        game, Z[0].copy(), T, G, added, level, steps, witness, free_move, blocking
    )  # fmt: skip
