"""Temporal-logic goals on finite random models whose inputs are not numbered.

:func:`ddma.synthesis.stochastic.automaton_probability` calls this module for a
:class:`ddma.core.StochasticModel` with input vectors, such as the one of
:func:`ddma.core.vector_input_abstraction`. Statements and proofs: R-0288. The results for numbered
inputs (R-0103) do the work, on three models with finitely many inputs:

- **lower**: the model that has only the inputs found so far. Its controller is one of the whole
  model, so its guarantee holds as it is.
- **upper**: one numbered input per *piece* of the input set, which allows every distribution that
  some input of the piece allows. Every run of the whole model is a run of this one, so what no
  controller exceeds here, none exceeds there. No best input has to be found.
- **limit**: again one input per piece, answered by a distribution that *every* input of the piece
  allows. Where the inputs of a piece have no distribution in common, the piece keeps its larger set
  and the choice is left to the controller, which can only raise the number.

Pieces that could still beat the best input found are halved until the numbers are close or the
budget is spent (branch and bound; discarding pieces of the input set by an upper bound is in
`dutreix2022abstraction`, Sec. 5.3). Stopping early makes the numbers looser, never wrong.
"""

from __future__ import annotations

import numpy as np

from ..core.finite_model.finite_stochastic import IntervalTransitions
from ..core.finite_model.input_vectors import numbered_intervals
from ..core.goal.unlimited import highest_reach
from ..core.goal.unlimited_inputs import _Listed

__all__ = ["solve_vector_inputs"]

#: most rounds of halving pieces, for each bound
MAX_ROUNDS = 40
#: pieces halved per pair (state, memory) and round
WIDTH = 4
#: rounds in a row that may bring (almost) nothing before the search stops
PATIENCE = 3
#: a round brings something when it reduces the sum of the open gaps by this factor
PROGRESS = 0.9
#: inputs closer than this (relative) to one on the list are not added
APART = 1e-3


class _Cover:
    """Pieces that cover the input set in every state, and the numbered model with one input per
    piece. ``common``: the adversary answers with what the inputs of a piece have in common."""

    def __init__(self, model, pieces, common: bool):
        self.n, self.pieces, self.common = model.n_states, pieces, common
        self.states, self.piece = pieces.start()
        can = np.asarray(model.can_act, bool)[self.states]
        self.states, self.piece = self.states[can], self.piece[can]

    def build(self):
        """The numbered model. ``slot[q * n_inputs + p]``: the entry of pair (q, p); ``loose``:
        the entries whose inputs have no distribution in common."""
        self.loose = np.zeros(self.states.size, bool)
        order = np.argsort(self.states, kind="stable")
        self.states, self.piece = self.states[order], self.piece[order]
        done = 0

        def rows(states, _):
            nonlocal done
            at = slice(done, done + states.size)
            done += states.size
            lo, hi = self.pieces.hull(states, self.piece[at])
            if self.common:
                a, b = self.pieces.common(states, self.piece[at])
                fits = np.all(a <= b, axis=1)
                fits &= (a.sum(axis=1) <= 1) & (b.sum(axis=1) >= 1)
                self.loose[at] = ~fits
                lo, hi = np.where(fits[:, None], a, lo), np.where(fits[:, None], b, hi)
            return lo, hi

        model = numbered_intervals(self.n, self.states, self.piece[:, None], rows)
        self.slot = np.full(self.n * model.n_inputs, -1)
        self.slot[self.states * model.n_inputs + _slots(self.states)] = np.arange(done)
        return model

    def halve(self, entries):
        """Halves the pieces of these entries."""
        entries = np.unique(entries)
        entries = entries[self.pieces.can_split(self.states[entries], self.piece[entries])]
        used = np.bincount(self.states, minlength=self.n)
        entries = entries[used[self.states[entries]] < self.pieces.budget]
        if not entries.size:
            return False
        new = self.pieces.halves(self.piece[entries]).reshape(-1)
        keep = np.ones(self.states.size, bool)
        keep[entries] = False
        self.states = np.concatenate([self.states[keep], np.repeat(self.states[entries], 2)])
        self.piece = np.concatenate([self.piece[keep], new])
        return True


class _Solver:
    def __init__(self, model, memory, labels):
        self.model, self.memory, self.labels = model, memory, labels
        self.pieces = model.input_pieces()
        self.n_q, self.n_s = model.n_states, memory.n_states
        self.n = self.n_q * self.n_s
        self.acting = np.flatnonzero(np.asarray(model.can_act, bool))
        # the moves of the memory that the letters of each state allow: (state, memory, next)
        from .omega import letter_moves

        cell, _, moves = letter_moves(memory, labels, {}, self.n_q, 1)
        after = {k[::2]: [s for s, _ in v] for k, v in moves.items()}
        self.after = [[after[c, s] for s in range(self.n_s)] for c in range(cell.max() + 1)]
        self.cell = cell

    def product(self, numbered):
        from .stochastic import _product

        return _product(numbered, self.memory, self.labels, {})

    # ---------------------------------------------------------------- the controller
    def add_better(self, listed, V, value, where=None, model=None) -> bool:
        """Lists, per state and memory, an input whose lowest mean of ``V`` (n_q, n_s) is larger
        than ``value``. Where several letters are possible the lowest value of each next state
        counts, which is a cautious guess. ``where`` (n_q, n_s): only these
        pairs; ``model``: who searches."""
        fresh = False
        for c, per_memory in enumerate(self.after):
            states = self.acting[self.cell[self.acting] == c]
            asked: dict = {}
            for s, after in enumerate(per_memory):
                if -1 not in after:
                    asked.setdefault(tuple(sorted(set(after))), []).append(s)
            for after, memories in asked.items():
                W = V[:, list(after)].min(axis=1)
                at = states
                if where is not None:
                    at = states[where[np.ix_(states, memories)].any(axis=1)]
                if not at.size or np.ptp(W) <= 1e-9:
                    continue
                best = (model or self.model).best_input(W, at)
                low = value[np.ix_(at, memories)].min(axis=1)
                k = np.flatnonzero(best.mean > low + 1e-7)
                if k.size:
                    fresh |= listed.add(at[k], best.inputs[k], APART if model is None else 1e-9)
        return fresh

    def controller(self, listed):
        """``(choice, lower)`` with the inputs on the list, which grows while that helps."""
        from .stochastic import _controller

        for _ in range(MAX_ROUNDS):
            prod = self.product(listed.finite)
            choice, risk = _controller(prod, prod.rows)
            lower = (1 - risk).reshape(self.n_q, self.n_s)
            if not self.add_better(listed, lower, lower):
                break
        else:
            prod = self.product(listed.finite)
            choice, risk = _controller(prod, prod.rows)
            lower = (1 - risk).reshape(self.n_q, self.n_s)
        return prod, choice, lower

    # ---------------------------------------------------------------- what no controller exceeds
    def halve(self, cover, bound, known, state, entry, mean) -> bool:
        """Halves the pieces that could still beat ``known``: ``mean`` is what the choice of the
        piece ``entry`` in ``state`` can reach at most for the values ``bound``."""
        best, tol = known.ravel()[state], self.pieces.tol
        k = np.flatnonzero((mean > best + tol) & (bound.ravel()[state] > best + tol))
        size = self.pieces.size(cover.piece[entry[k]])
        k = k[np.lexsort((-size, -np.round(mean[k], 6), state[k]))]
        rank = np.arange(k.size) - np.searchsorted(state[k], state[k])
        return cover.halve(entry[k[rank < WIDTH]])

    def entry(self, cover, prod, rows):
        """The entry of the cover that a row of the product comes from."""
        state, p = np.divmod(rows // prod.n_open, prod.n_p)
        return cover.slot[state // self.n_s * prod.n_p + p]

    def upper_of(self, prod):
        """The largest probability when the distributions are picked in favour of the goal."""
        from .stochastic import _ends

        rows = prod.all_rows
        good = _ends(prod.model, rows, prod.level, 0)
        return highest_reach(prod.model, rows, good).reshape(self.n_q, self.n_s)

    def helped(self, cover, prod):
        """:meth:`upper_of` for :meth:`refine`."""
        rows, bound = prod.all_rows, self.upper_of(prod)
        mean = prod.model.mean(bound.ravel(), True, rows)
        return bound, prod.state(rows), self.entry(cover, prod, rows), mean

    def refine(self, cover, solve, known, better):
        """Halves pieces until the bound of ``solve(cover, product)`` is close to ``known``;
        ``better(bound, known)`` may return a larger known value. Every bound of ``solve`` holds;
        the smallest counts. ``solve`` also says what each piece can reach (:meth:`halve`)."""
        bound, idle, last = np.ones((self.n_q, self.n_s)), 0, np.inf
        for _ in range(MAX_ROUNDS):
            prod = self.product(cover.build())
            new, *reach = solve(cover, prod)
            bound = np.minimum(bound, new)
            known = better(bound, known)
            gap = np.maximum(bound - known - self.pieces.tol, 0.0).sum()
            idle, last = (0, gap) if gap < PROGRESS * last else (idle + 1, last)
            if np.max(bound - known) <= self.pieces.tol or idle >= PATIENCE:
                break
            if not self.halve(cover, bound, known, *reach):
                break
        return bound, known

    def answered(self, cover, prod, lower):
        """A bound on what any controller guarantees, from an adversary who picks per piece a fixed
        letter, and a fixed distribution where the inputs of the piece have one in common; for
        :meth:`refine`."""
        from .stochastic import _answer, _ends

        choices, fixed, level, use = _answer(prod, lower.ravel(), prod.rows)
        entry = self.entry(cover, prod, use)
        rows = _mixed(prod.model, fixed, choices, use, cover.loose[entry])
        limit = highest_reach(rows, choices, _ends(rows, choices, level, 0))
        mean = rows.mean(limit, True, choices)
        return limit.reshape(self.n_q, self.n_s), choices // prod.n_p, entry, mean


def _slots(states) -> np.ndarray:
    """The number of each input within its state, as ``numbered`` counts."""
    order = np.argsort(states, kind="stable")
    out = np.empty(states.size, np.int64)
    out[order] = np.arange(states.size) - np.searchsorted(states[order], states[order])
    return out


def _mixed(big, fixed, choices, use, loose):
    """The model ``fixed`` (one distribution per choice) with the sets of the rows ``use`` of
    ``big`` for the choices that are ``loose``."""
    ptr, idx, prob = fixed.table()
    size = np.diff(ptr)
    row = np.repeat(np.arange(size.size), size)
    is_loose = np.zeros(size.size, bool)
    is_loose[choices[loose]] = True
    keep = ~is_loose[row]
    p, i, lo, hi = big.table()
    at = use[loose]
    count = p[at + 1] - p[at]
    e = np.repeat(p[at] - np.append(0, np.cumsum(count)[:-1]), count) + np.arange(count.sum())
    row = np.concatenate([row[keep], np.repeat(choices[loose], count)])
    idx = np.concatenate([idx[keep], i[e]])
    lower, upper = np.concatenate([prob[keep], lo[e]]), np.concatenate([prob[keep], hi[e]])
    order = np.lexsort((idx, row))
    ptr = np.append(0, np.cumsum(np.bincount(row, minlength=size.size)))
    return IntervalTransitions(fixed.n_inputs, ptr, idx[order], lower[order], upper[order])


def _helpful_inputs(solver, listed, V, where) -> bool:
    """Lists inputs whose highest mean of ``V`` (n_q, n_s) is large, for the pairs ``where``."""
    fresh, asked = False, set()
    for c, per_memory in enumerate(solver.after):
        states = solver.acting[solver.cell[solver.acting] == c]
        states = states[where[states].any(axis=1)]
        for after in {tuple(sorted(set(a) - {-1})) for a in per_memory} - {()}:
            W = V[:, list(after)].max(axis=1)
            if (c, after) in asked or not states.size or np.ptp(W) <= 1e-9:
                continue
            asked.add((c, after))
            fresh |= listed.add(states, solver.model.high_input(W, states), APART)
    return fresh


def solve_vector_inputs(model, memory, labels) -> tuple:
    """``(lower, upper, limit, policy)`` for the parity automaton ``memory``: three arrays
    (|Q|, |S|), and the controller's input vectors (|Q|, |S|, m), NaN where nothing can be
    guaranteed. ``labels``: a :class:`ddma.core.CellLabels` or None."""
    solver = _Solver(model, memory, labels)
    pieces, shape = solver.pieces, (solver.n_q, solver.n_s)
    listed, first = _Listed(model), _Cover(model, pieces, True)
    listed.add(first.states, pieces.point(first.piece), tidy=False)
    prod, choice, lower = solver.controller(listed)

    rounds, next_sharp, pause = 0, 0, 1

    def better(bound, known):
        nonlocal prod, choice, lower, rounds, next_sharp, pause
        open_ = bound > known + pieces.tol
        searches = [(bound, None)]
        if rounds >= next_sharp:
            # a narrow range of inputs can be all that works: then only a more accurate search finds
            # it. It is slow, so it pauses, longer each time, after a round where it brought little
            sharp = model.sharper()
            searches += [(known, sharp), (bound, sharp)]
        gain = 0.0
        for V, search in searches:
            if not solver.add_better(listed, V, known, open_, search):
                continue
            new = solver.controller(listed)
            if np.any(new[2] > lower + 1e-9) and np.all(new[2] >= lower - 1e-9):
                gain = np.max(new[2] - lower)
                prod, choice, lower = new
                break
        if gain <= pieces.tol and len(searches) > 1:
            next_sharp, pause = rounds + 1 + pause, 2 * pause
        rounds += 1
        return lower

    limit, _ = solver.refine(
        _Cover(model, pieces, True), lambda c, p: solver.answered(c, p, lower), lower, better
    )
    # the controller, read before the list grows again
    policy = np.full((*shape, listed.inputs.shape[1]), np.nan)
    q, s = np.nonzero(choice.reshape(shape) >= 0)
    p = choice.reshape(shape)[q, s] % prod.n_p
    slot = _slots(listed.states)
    at = {(a, b): i for i, (a, b) in enumerate(zip(listed.states.tolist(), slot.tolist()))}
    policy[q, s] = listed.inputs[[at[k] for k in zip(q.tolist(), p.tolist())]]

    def reached(bound, known):
        _helpful_inputs(solver, listed, bound, bound > known + pieces.tol)
        return np.maximum(known, solver.upper_of(solver.product(listed.finite)))

    known = np.maximum(lower, solver.upper_of(solver.product(listed.finite)))
    upper, _ = solver.refine(_Cover(model, pieces, False), solver.helped, known, reached)
    upper = np.maximum(upper, lower)
    return lower, upper, np.clip(limit, lower, upper), policy
