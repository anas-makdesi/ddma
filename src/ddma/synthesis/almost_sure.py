"""Temporal goals met with probability 1, from what is possible and what is sure to be possible.

A finite abstraction of a random system often comes with two successor sets per state :math:`q` and
input :math:`p` (`majumdar2024symbolic`, eq. (8)):

- :math:`\\overline F(q, p)` (*may*): the abstract states that can be reached from some state in
  :math:`q`;
- :math:`\\underline F(q, p)` (*must*): abstract states that every state in :math:`q` reaches with a
  probability of at least some common :math:`\\epsilon > 0`, whose value need not be known.

No other probabilities are used. Whether a goal can be met with probability 1 then depends only on
these sets (``R-0130``): the opponent of the controller picks one state :math:`q'` of
:math:`\\overline F(q, p)`, and chance picks the next state among
:math:`\\underline F(q, p) \\cup \\{q'\\}` (`majumdar2024symbolic`, Def. 4.2, a game with two and a
half players). A set of *must* successors cannot be avoided for ever, an extra successor can.

:func:`almost_sure` solves such a game for a deterministic automaton of any acceptance condition,
with the nested fixed point of `majumdar2024symbolic` (eq. (11), Thm. 4.5; first
`banerjee2023fast`). The gadget states of the game are not built: the two operators read the sets
directly. With ``helped=True`` the opponent helps the controller (Remark 3 there), which gives the
states that no controller at all can be proven not to win.

The two sets are given as index boxes on a grid (:class:`BoxSupport`, fast: a set is tested with
:math:`2^n` look-ups whatever its size) or as lists (:class:`ListedSupport`, also from any finite
random model of ddma)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.finite_model.finite import _bad_in_boxes, _summed_area
from ..core.finite_model.finite_stochastic import StochasticTransitions
from ..core.goal.automata import Automaton
from ..core.goal.labels import CellLabels
from .omega import letter_moves
from .stochastic import _checked_goal

__all__ = ["AlmostSure", "BoxSupport", "ListedSupport", "almost_sure"]


# ------------------------------------------------------------------ the two successor sets
class ListedSupport:
    """The two successor sets as compressed rows: pair ``q * n_inputs + p`` has the successors
    ``idx[ptr[pair]:ptr[pair + 1]]``, and ``sure`` marks those in the *must* set. A pair without a
    successor is not enabled."""

    def __init__(self, n_inputs: int, ptr, idx, sure):
        self.n_inputs = int(n_inputs)
        self.ptr, self.idx = np.asarray(ptr, np.int64), np.asarray(idx, np.int64)
        self.sure = np.asarray(sure, bool)
        self.n_states = (self.ptr.size - 1) // self.n_inputs
        if self.n_states * self.n_inputs != self.ptr.size - 1 or self.ptr[0] != 0:
            raise ValueError("ptr needs one entry per pair of state and input, plus one")
        if np.any(np.diff(self.ptr) < 0) or not (self.ptr[-1] == self.idx.size == self.sure.size):
            raise ValueError("ptr, idx and sure do not fit together")
        if self.idx.size and not (0 <= self.idx.min() and self.idx.max() < self.n_states):
            raise ValueError("a successor is not a state")
        disabled = np.diff(self.ptr) == 0
        #: pairs the controller may not use; pairs that are lost even with a helpful opponent
        self.closed = self.lost = disabled.reshape(self.n_states, self.n_inputs)
        self._row = np.repeat(np.arange(disabled.size), np.diff(self.ptr))
        #: pairs without a *must* successor
        self.none_sure = ~self.meets(True, np.ones(self.n_states, bool))

    @classmethod
    def of(cls, model: StochasticTransitions) -> ListedSupport:
        """The sets of a finite random model: *may* holds the states with a positive upper bound
        on the probability, *must* those with a positive lower bound. What the size of the bounds
        says beyond that is lost, so the answers are on the safe side for both kinds of
        :func:`almost_sure`."""
        table, _ = model.to_intervals()
        ptr, idx, lower, upper = table.table()
        keep = np.asarray(upper) > 0
        ptr = np.append(0, np.cumsum(keep))[ptr]
        return cls(table.n_inputs, ptr, idx[keep], np.asarray(lower)[keep] > 0)

    def meets(self, sure: bool, W) -> np.ndarray:
        """Per pair (states, inputs): does the *must* set (``sure``) or the *may* set hold a state
        of the mask ``W``?"""
        hit = W[self.idx] & self.sure if sure else W[self.idx]
        count = np.bincount(self._row[hit], minlength=self.n_states * self.n_inputs)
        return (count > 0).reshape(self.n_states, self.n_inputs)


class BoxSupport:
    """The two successor sets as boxes of cell indices on a grid of the given ``shape``.

    ``may`` and ``must`` are pairs ``(first, last)`` of index arrays (states, inputs, dimensions),
    both ends included; a box with ``last < first`` in some coordinate is empty. ``closed``: pairs
    the controller may not use, for example because the grid can be left; ``lost``: pairs that are
    lost even with a helpful opponent, for example because every state may leave the grid."""

    def __init__(self, shape, may, must, closed, lost):
        self.shape = tuple(int(n) for n in shape)
        self.closed, self.lost = np.asarray(closed, bool), np.asarray(lost, bool)
        self.n_states, self.n_inputs = self.closed.shape
        size = (self.n_states, self.n_inputs, len(self.shape))
        if self.n_states != int(np.prod(self.shape)) or self.lost.shape != self.closed.shape:
            raise ValueError("closed and lost need the shape (cells, inputs)")
        self._box, empty = [], []
        for first, last in (may, must):
            first, last = np.asarray(first, np.int64), np.asarray(last, np.int64)
            if first.shape != size or last.shape != size:
                raise ValueError(f"the index boxes need the shape {size}")
            none = np.any(last < first, axis=-1)
            inside = np.all((first >= 0) & (last < self.shape), axis=-1)
            if not np.all(inside | none):
                raise ValueError("an index box leaves the grid")
            # an empty box is read as a box of no cells
            hole = none[..., None]
            self._box.append((np.where(hole, 0, first), np.where(hole, -1, last)))
            empty.append(none)
        if np.any(empty[0] & ~self.closed) or np.any(empty[0] & ~self.lost):
            raise ValueError("a pair without a successor must be closed and lost")
        self.none_sure = empty[1]

    def meets(self, sure: bool, W) -> np.ndarray:
        """As :meth:`ListedSupport.meets`, with one summed-area table for all pairs."""
        return _bad_in_boxes(_summed_area(self.shape, ~W), *self._box[int(sure)]) > 0


# ------------------------------------------------------------------ the solver
@dataclass(frozen=True, eq=False)
class AlmostSure:
    """The result of :func:`almost_sure`.

    - ``won`` (states, automaton states): where the goal can be met with probability 1;
    - ``policy`` (same shape): an input for each of them, -1 elsewhere. The automaton state is the
      memory of the controller; it is updated with :meth:`next_memory`;
    - ``automaton``: the automaton with one level per edge that the memory refers to; it starts
      in 0;
    - ``helped``: whether the opponent helped. ``policy`` is then only one half of a plan."""

    won: np.ndarray
    policy: np.ndarray
    automaton: Automaton
    helped: bool

    @property
    def states(self) -> np.ndarray:
        """The states from which the goal is met when the automaton starts there (a mask)."""
        return self.won[:, 0]

    def next_memory(self, s: int, propositions) -> int:
        """The automaton state after reading the set of ``propositions`` that are true now (of the
        state and of the input chosen); -1 when the automaton refuses them."""
        edges = self.automaton.step(int(s), set(propositions))
        return int(edges[0].dst[0]) if edges else -1


class _Rows:
    """The rows (automaton state ``s``, open choice ``j``, state ``q``, input ``p``) of the product:
    where each leads, its priority, and the two operators of the fixed point."""

    def __init__(self, support, automaton, labels, input_labels, helped):
        self.support, self.helped = support, helped
        n_q, n_p, n_s = support.n_states, support.n_inputs, automaton.n_states
        cell, inp, moves = letter_moves(automaton, labels, input_labels, n_q, n_p)
        n_open = max(map(len, moves.values()), default=1)
        classes = int(cell.max(initial=0)) + 1, int(inp.max(initial=0)) + 1
        after = np.full((n_s, n_open, *classes), -2)
        level = np.zeros(after.shape, np.int64)
        for (c, i, s), options in moves.items():
            for j, (to, bits) in enumerate(options):
                after[s, j, c, i], level[s, j, c, i] = to, max(int(bits).bit_length() - 1, 0)
        top = 2 * (int(level.max(initial=0)) // 2 + 1)  # even, above every level
        at = np.ix_(np.arange(n_s), np.arange(n_open), cell, inp)
        after, self.priority = after[at], top - level[at]
        self.top, self.n_s = top, n_s
        self.unused = after == -2
        # where to look up a table with the axes (automaton state, state, input); the last entry
        # stands for a refused word
        pair = np.arange(n_q * n_p).reshape(n_q, n_p)
        self._look = np.where(after < 0, n_s * n_q * n_p, after * (n_q * n_p) + pair)
        self._known: dict = {}

    def _meets(self, sure, W, s):
        """``support.meets`` for the automaton state ``s``; the last answer is kept."""
        old = self._known.get((sure, W[1], s))
        mask = W[0][:, s]
        if old is None or not np.array_equal(old[0], mask):
            old = (mask.copy(), self.support.meets(sure, mask))
            self._known[sure, W[1], s] = old
        return old[1]

    def _table(self, f):
        table = np.stack([f(s) for s in range(self.n_s)])
        return np.append(table.ravel(), False)[self._look]

    def stay(self, Y):
        """Rows after which the run is in ``Y`` for sure (helped: can be made to be)."""
        g, out = self.support, (~Y, "out")
        if self.helped:
            return self._table(
                lambda s: ~g.lost & ~self._meets(True, out, s) & self._meets(False, (Y, "in"), s)
            )
        return self._table(lambda s: ~g.closed & ~self._meets(False, out, s))

    def progress(self, Y, X):
        """Rows after which the run is in ``Y`` for sure and in ``X`` with a positive
        probability, whatever the opponent does (helped: if it wants)."""
        g, out = self.support, (~Y, "out")
        if self.helped:
            both = (X & Y, "aim")
            return self._table(
                lambda s: ~g.lost & ~self._meets(True, out, s) & self._meets(False, both, s)
            )
        aim, miss = (X, "aim"), (~X, "miss")

        def table(s):
            hit = np.where(g.none_sure, ~self._meets(False, miss, s), self._meets(True, aim, s))
            return ~g.closed & ~self._meets(False, out, s) & hit

        return self._table(table)

    def choose(self, rows):
        """States with an input whose rows are all good (helped: one of them), and that input."""
        good = rows.any(axis=1) if self.helped else (rows | self.unused).all(axis=1)
        good = good.transpose(1, 0, 2)  # state, automaton state, input
        won = good.any(axis=2)
        return won, np.where(won, good.argmax(axis=2), -1)

    def solve(self, k, extra):
        """The fixed point for the priorities up to ``k`` (even); ``extra``: rows that are good
        already. An input is the one with which the state enters the least fixed point first, in the
        last round of the greatest one."""
        if k == 0:
            return self.choose(extra)
        below, here = self.priority < k, self.priority == k
        Y = np.ones((self.support.n_states, self.n_s), bool)
        while True:
            fixed = extra | (here & self.stay(Y)) if here.any() else extra
            if below.any():
                X, choice = np.zeros_like(Y), np.full(Y.shape, -1)
                while True:
                    Z, pick = self.solve(k - 2, fixed | (below & self.progress(Y, X)))
                    new = Z & ~X
                    if not new.any():
                        break
                    choice[new] = pick[new]
                    X = X | Z
            else:
                X, choice = self.solve(0, fixed)
            if np.array_equal(X, Y):
                return Y, choice
            Y = X


def almost_sure(
    support, automaton: Automaton, labels: CellLabels | Mapping | None = None,
    input_labels: Mapping | None = None, *, helped: bool = False,
) -> AlmostSure:  # fmt: skip
    """From which states can the goal ``automaton`` be met with probability 1, and with which
    inputs?

    - ``support``: a :class:`BoxSupport` or a :class:`ListedSupport`;
    - ``automaton``: deterministic, any acceptance condition. The word of a run starts with the
      letter of its first state;
    - ``labels``: the propositions per state (:class:`~ddma.core.CellLabels`, or name to mask);
      where one is open the opponent picks its value at every visit. ``input_labels``: name to mask
      over the inputs;
    - ``helped``: the opponent helps: it picks the extra successor and the open propositions in
      favour of the goal. States that are not won even so cannot be won with probability 1 in the
      real system, by any controller (``R-0130``, item 4).

    A run that comes to a state without an open input, or whose letter the automaton refuses, fails.
    The answer is exact for the given sets: only sets are computed, no numbers."""
    parity, labels, input_labels = _checked_goal(support, automaton, labels, input_labels)
    rows = _Rows(support, parity, labels, input_labels, bool(helped))
    won, policy = rows.solve(rows.top, np.zeros(rows.priority.shape, bool))
    return AlmostSure(won, policy, parity, bool(helped))
