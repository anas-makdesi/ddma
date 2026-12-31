"""Temporal-logic goals on finite stochastic models: the best guaranteed probability.

Given a finite model with a set :math:`\\Gamma(q, p)` of distributions per state and input
(:class:`ddma.core.StochasticTransitions`) and a **deterministic** automaton
(:class:`ddma.core.Automaton`, any Emerson-Lei acceptance), :func:`automaton_probability` finds a
controller and bounds on the probability that the automaton accepts the run, whatever the
adversary does. Lower bounds of 0 are allowed. Statements and proofs: R-0103.

**Word of a run.** As in :mod:`ddma.synthesis.omega`: letter :math:`\\sigma_t` holds the state
propositions true at :math:`q_t` and the input propositions true at :math:`p_t`. Where a label is
unknown (a cell partly inside a set) the adversary picks it. A run that comes to a state without
an enabled input, or whose letter has no edge in the automaton, fails.

**Steps.**

1. :func:`parity_automaton` writes the acceptance condition as a parity condition, with the
   Zielonka tree of the condition (`casares2021optimal`, Def. 3.7, Prop. 3.9). No state is added for
   Rabin-like conditions whose tree has one branch (Büchi, co-Büchi, parity).
2. The product is again a finite model of the same form, whose adversary also picks the open
   labels. Each choice of the adversary carries a *level*; the smallest level seen infinitely often
   decides, and an even one wins.
3. The controller is improved as in `asadi2026quantitative` (Algs. 2 and 3): where some input has a
   larger guaranteed mean, and, if there is none, inside each class of states with equal value,
   where some inputs whose guaranteed mean equals this value win with certainty against every
   answer with this mean (`asadi2026qualitative`, Alg. 3).
4. **The claim does not rest on the search.** For the controller found, almost every run that fails
   comes to a state where nothing can be guaranteed or to a set of states in which the adversary
   can circle for ever with an odd smallest level; ``lower`` is 1 minus a *checked* upper bound on
   the probability of getting there (:func:`ddma.core.goal.unlimited.highest_reach`, R-0095).
   ``limit`` is the same kind of bound for one adversary and every controller.

"Find the states that are won with certainty, then reach them" is **not** used: it can be wrong
when the adversary can switch a transition off (`bahmani2026automata`, Example 1).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..core.finite_model.finite import _gather_csr
from ..core.finite_model.finite_stochastic import StochasticModel, StochasticTransitions
from ..core.goal.automata import Automaton, Edge, _parity_condition
from ..core.goal.labels import CellLabels
from ..core.goal.unlimited import (
    _best,
    _circles,
    _fixed,
    _mean,
    _replace,
    _rows_of,
    _select,
    highest_reach,
)
from .games import zielonka_tree
from .omega import _check_automaton, letter_moves

__all__ = [
    "AutomatonProbability",
    "CirclingSet",
    "ExtremeRuns",
    "automaton_probability",
    "extreme_runs",
    "parity_automaton",
]

#: a change of a probability below this is not counted as an improvement
GAIN = 1e-9
#: a larger mean after one step counts from here on. The second value finds inputs that win slowly,
#: with a small probability per step; whether they are better is decided with ``GAIN``
STEP_GAINS = (GAIN, 5e-13)
#: most rounds of the strategy iteration
MAX_ROUNDS = 200
#: most sweeps of the value iteration inside one round
MAX_SWEEPS = 1000
#: (values closer than this count as equal, weight of the test for moves that leave a class)
CLASS_SETTINGS = ((1e-9, 1e-3), (1e-7, 1e-3), (1e-9, 1e-6))
#: most answers of the adversary tried for ``limit``
MAX_ANSWERS = 3


# ------------------------------------------------------------------ the automaton
def parity_automaton(automaton: Automaton) -> Automaton:
    """A deterministic automaton for the same language with the condition ``parity min even``
    (the smallest acceptance set seen infinitely often is even), every edge in exactly one set:
    the composition with the Zielonka tree automaton of the condition (`casares2021optimal`,
    Def. 3.7 and Prop. 3.9; there the priority is the depth of a node, here too, shifted by one
    when the root rejects). A state is a pair (state of ``automaton``, branch of the tree); only
    pairs that can be reached are kept, and state 0 is the initial one."""
    if not automaton.is_deterministic() or len(automaton.initial) != 1:
        raise ValueError("the automaton must be deterministic, with one initial state")
    tree = zielonka_tree(automaton.acceptance)

    def leftmost(branch):
        while branch[-1][0].children:
            branch = (*branch, (branch[-1][0].children[0], 0))
        return branch

    def move(branch, colours):
        """Next branch and depth of the deepest node of the branch that holds ``colours``."""
        k = max(i for i, (node, _) in enumerate(branch) if colours & ~node.colours == 0)
        node = branch[k][0]
        if not node.children:
            return branch, k
        j = (branch[k + 1][1] + 1) % len(node.children)
        return leftmost((*branch[: k + 1], (node.children[j], j))), k

    def key(state, branch):
        return state, tuple(j for _, j in branch)

    first = (automaton.initial[0][0], leftmost(((tree, 0),)))
    number, queue, edges = {key(*first): 0}, [first], []
    for state, branch in queue:  # grows while it runs
        for e in automaton.out_edges(state):
            colours = sum(1 << a for a in e.acc) & tree.colours
            after, depth = move(branch, colours)
            k = key(e.dst[0], after)
            if k not in number:
                number[k] = len(queue)
                queue.append((e.dst[0], after))
            level = depth + tree.winner
            edges.append(
                Edge(number[key(state, branch)], e.guard, (number[k],), frozenset([level]))
            )
    n_sets = max((max(e.acc) for e in edges), default=0) + 1
    return Automaton(
        n_states=len(queue),
        initial=((0,),),
        aps=automaton.aps,
        n_sets=n_sets,
        acceptance=_parity_condition("parity min even", n_sets),
        edges=tuple(edges),
        acc_name=("parity", "min", "even", str(n_sets)),
        name=automaton.name,
    )


# ------------------------------------------------------------------ the product
@dataclass
class _Product:
    """The product model. State ``q * n_aut + s``; input ``p * n_open + j``, where ``j`` numbers
    the automaton moves that the open labels leave to the adversary. ``level``: per pair of the
    model (a *row* below), 0 where disabled. A *choice* of the controller is ``state * n_p + p``,
    so row ``r`` belongs to choice ``r // n_open``. ``rejected`` (mask over the rows): the
    adversary can also answer the choice with a letter for which the automaton has no edge.
    Such a choice guarantees nothing, and ``rows`` leaves it out; ``all_rows`` is for the
    helpful adversary, who does not pick that letter."""

    model: StochasticTransitions
    level: np.ndarray
    n_open: int
    n_p: int
    rejected: np.ndarray

    def __post_init__(self):
        self.all_rows = np.flatnonzero(np.asarray(self.model.enabled_mask, bool).ravel())
        self.rows = self.all_rows[~self.rejected[self.all_rows]]

    def state(self, rows):
        return rows // self.model.n_inputs

    def low(self, V, rows):
        """Per row the lowest mean of ``V``; and per choice (all of them; inf: none) the lowest
        over its rows."""
        value = self.model.mean(V, False, rows)
        table = np.full(self.model.n_states * self.n_p, np.inf)
        np.minimum.at(table, rows // self.n_open, value)
        return value, table

    def of_controller(self, choice):
        """The rows left to the adversary when the controller plays ``choice`` (per state)."""
        return self.rows[choice[self.state(self.rows)] == self.rows // self.n_open]


def _product(model, automaton, labels, input_labels) -> _Product:
    enabled = np.asarray(model.enabled_mask, bool)
    n_q, n_p = enabled.shape
    n_s = automaton.n_states
    cell, inp, moves = letter_moves(automaton, labels, input_labels, n_q, n_p)
    n_open = max((len(v) for v in moves.values()), default=1)
    n_inp = int(inp.max(initial=0)) + 1
    # next automaton state (-1: none) and level per (cell class, input class, state, j)
    after = np.full((int(cell.max(initial=0)) + 1, n_inp, n_s, n_open), -1)
    level = np.zeros(after.shape, np.int64)
    fails = np.zeros(after.shape[:3], bool)
    for k, options in moves.items():
        for j, (s, bits) in enumerate(options):
            after[k][j], level[k][j] = s, max(int(bits).bit_length() - 1, 0)
            fails[k] |= s < 0
    # only pairs (state, automaton state) that some run can reach
    ptr, idx = model.support()._cached_rows()
    q, p = np.nonzero(enabled)
    seen = np.zeros((n_q, n_s), bool)
    seen[:, automaton.initial[0][0]] = True
    new, parts = seen.copy(), []
    while new.any():
        k, s = np.nonzero(new[q])
        a = after[cell[q[k]], inp[p[k]], s]
        i, j = np.nonzero(a >= 0)
        pair, which = q[k[i]] * n_p + p[k[i]], (cell[q[k[i]]], inp[p[k[i]]], s[i])
        parts.append((pair, s[i], j, a[i, j], level[(*which, j)], fails[which]))
        size = ptr[pair + 1] - ptr[pair]
        reached = np.zeros_like(seen)
        reached[_gather_csr(ptr, idx, pair), np.repeat(a[i, j], size)] = True
        new = reached & ~seen
        seen |= new
    pair, s, j, a, lev, rej = (np.concatenate(x) for x in zip(*parts, strict=True))
    q, p = np.divmod(pair, n_p)
    at = ((q * n_s + s) * n_p + p) * n_open + j
    order = np.argsort(at)
    big = model.embedded(n_p * n_open, at[order], pair[order], n_s, a[order])
    levels = np.zeros(big.n_states * big.n_inputs, np.int64)
    levels[at] = lev
    rejected = np.zeros(levels.size, bool)
    rejected[at] = rej
    return _Product(big, levels, n_open, n_p, rejected)


# ------------------------------------------------------------------ where runs end
def _circling_sets(model, rows, level, parity: int) -> np.ndarray:
    """Per state the number of the set in which a run can circle for ever with ``rows`` and see
    a smallest level of the given parity again and again; -1 for no such set
    (`asadi2026quantitative`, Alg. 1: take the maximal such sets, drop the rows with the smallest
    level where its parity is wrong, repeat)."""
    n = model.n_states
    found, first = np.full(n, -1), 0
    while rows.size:
        free = np.zeros(n, bool)
        free[rows // model.n_inputs] = True
        label = _circles(model, rows, free)[0]
        rows = rows[model.confined(label, rows)[0]]
        state = rows // model.n_inputs
        lowest = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(lowest, label[state], level[rows])
        lowest = lowest[label[state]]
        hit = lowest % 2 == parity
        names, number = np.unique(label[state[hit]], return_inverse=True)
        found[state[hit]] = first + number
        first += names.size
        rows = rows[~hit & (level[rows] > lowest)]
    return found


def _ends(model, rows, level, parity: int) -> np.ndarray:
    """The states of all sets of :func:`_circling_sets`."""
    return _circling_sets(model, rows, level, parity) >= 0


def _risk(prod: _Product, choice) -> np.ndarray:
    """A proven upper bound on the probability that the run fails under ``choice``."""
    rows = prod.of_controller(choice)
    bad = _ends(prod.model, rows, prod.level, 1) | (choice < 0)
    return highest_reach(prod.model, rows, bad)


# ------------------------------------------------------------------ winning with certainty
class _CertainWins:
    """The states from which the controller meets the parity condition with probability 1, when
    the adversary may only use distributions that stay in the class ``label`` of the state
    (`asadi2026qualitative`, Algs. 1, 3, 6 and 7, with levels on the rows and the smallest level
    deciding). ``solve`` gives the states and an input for each of them; for the other states
    ``answers`` holds a row per choice and the values that single out a distribution of it."""

    def __init__(self, prod: _Product, label, values):
        self.prod, self.model, self.label, self.values = prod, prod.model, label, values
        self.n = prod.model.n_states
        self.potentials: list[np.ndarray] = []

    # ---- helpers. ``rows`` is always the list of live rows, each able to stay in ``X``
    def _confined(self, rows, X):
        return self.model.confined(np.where(X, self.label, -1), rows)

    def _state(self, rows):
        return rows // self.model.n_inputs

    def _choice(self, rows):
        return rows // self.prod.n_open

    def _count(self, rows):
        return np.bincount(self._choice(rows), minlength=self.n * self.prod.n_p)

    def _reach_c(self, X, rows, hit, T):
        """States from which the controller can force a positive chance of using a row of
        ``hit`` (a mask) or of entering ``T``; and an input per such state outside ``T``."""
        _, ptr, idx = self._confined(rows, X)
        row = _rows_of(ptr)
        state, group = self._state(rows), self._choice(rows)
        ok, inside = hit.copy(), T & X
        choice = np.full(self.n, -1)
        new, first = inside, True
        while first or new.any():
            first = False
            touched = np.zeros(rows.size, bool)
            touched[row[new[idx]]] = True
            ask = np.flatnonzero(touched & ~ok & ~inside[state])
            if ask.size:
                ok[ask] = ~self._confined(rows[ask], X & ~inside)[0]
            open_rows = np.bincount(group[~ok], minlength=self.n * self.prod.n_p)
            good = np.flatnonzero((open_rows[group] == 0) & ~inside[state])
            s, k = np.unique(state[good], return_index=True)
            choice[s] = group[good[k]]
            new = np.zeros(self.n, bool)
            new[s] = True
            inside = inside | new
        return inside, choice

    def _reach_a(self, X, rows, hit, T):
        """The same for the adversary: all inputs of a state must leave it such a row. Also
        the row per choice, and the number of the values that pick the distribution."""
        _, ptr, idx = self._confined(rows, X)
        row, group = _rows_of(ptr), self._choice(rows)
        distance = np.where(X, self.n + 1.0, 3.0 * self.n + 3)
        distance[T & X] = 0
        inside, done = T & X, hit.copy()
        used = np.full(self.n * self.prod.n_p, -1)
        used[group[hit][::-1]] = rows[hit][::-1]
        alive = self._count(rows) > 0
        new, first, step = inside, True, 0
        while first or new.any():
            first, step = False, step + 1
            touched = np.zeros(rows.size, bool)
            touched[row[new[idx]]] = True
            k = np.flatnonzero(touched & ~done)
            done[k] = True
            k = k[used[group[k]] < 0]
            used[group[k]] = rows[k]
            open_choice = (alive & (used < 0)).reshape(self.n, -1).any(axis=1)
            new = X & ~inside & ~open_choice
            distance[new] = step
            inside = inside | new
        # ties of the values are broken towards states that are closer to the goal
        self.potentials.append(self.values + 1e-9 * distance / (3 * self.n + 3))
        return inside, used, len(self.potentials) - 1

    def _nothing(self):
        size = self.n * self.prod.n_p
        return np.zeros(self.n, bool), np.full(self.n, -1), (np.full(size, -1), np.full(size, -1))

    def _put(self, answers, used, number, where):
        """Store the rows ``used`` for the choices of the states ``where``."""
        k = np.flatnonzero((used >= 0) & np.repeat(where, self.prod.n_p))
        answers[0][k], answers[1][k] = used[k], number

    def _copy(self, answers, new, where):
        k = np.flatnonzero((new[0] >= 0) & np.repeat(where, self.prod.n_p))
        answers[0][k], answers[1][k] = new[0][k], new[1][k]

    # ---- the recursion: ``d`` is the smallest level that still occurs
    def controller(self, X, rows, d):
        """States won by the controller with certainty (even ``d``), inputs, answers."""
        won, choice, answers = self._nothing()
        level = self.prod.level
        while X.any():
            near, choice = self._reach_c(X, rows, level[rows] == d, np.zeros(self.n, bool))
            B = X & ~near
            if not B.any():
                break
            sub = rows[B[self._state(rows)] & (level[rows] != d)]
            sub = sub[self._confined(sub, B)[0]]
            lost, inner, inner_answers = self.adversary(B, sub, d + 1)
            choice[B] = inner[B]
            if not lost.any():
                break
            G, used, number = self._reach_a(X, rows, np.zeros(rows.size, bool), lost)
            self._put(answers, used, number, G & ~lost)
            self._copy(answers, inner_answers, lost)
            X = X & ~G
            _, ptr, idx = self._confined(rows, X | G)
            hits = np.zeros(rows.size, bool)
            hits[_rows_of(ptr)[G[idx]]] = True
            spoiled = np.zeros(self.n * self.prod.n_p, bool)
            spoiled[self._choice(rows[hits])] = True
            # an input that lets the adversary back into G is answered by going there
            self._put(answers, np.where(spoiled, used, -1), number, X)
            rows = rows[X[self._state(rows)] & ~spoiled[self._choice(rows)]]
        won = X
        return won, np.where(won, choice, -1), answers

    def adversary(self, X, rows, d):
        """States where the adversary makes the run fail with certainty (odd ``d``); for the
        others an input with a positive chance."""
        _, choice, answers = self._nothing()
        level = self.prod.level
        while X.any():
            none = np.zeros(self.n, bool)
            near, used, number = self._reach_a(X, rows, level[rows] == d, none)
            self._put(answers, used, number, X)
            B = X & ~near
            if not B.any():
                break
            bad = np.zeros(self.n * self.prod.n_p, bool)
            bad[np.flatnonzero(used >= 0)] = True
            sub = rows[B[self._state(rows)] & ~bad[self._choice(rows)]]
            won, inner, inner_answers = self.controller(B, sub, d + 1)
            self._copy(answers, inner_answers, B)
            if not won.any():
                break
            G, to_won = self._reach_c(X, rows, np.zeros(rows.size, bool), won)
            choice[G & ~won], choice[won] = to_won[G & ~won], inner[won]
            X = X & ~G
            rows = rows[X[self._state(rows)]]
            rows = rows[self._confined(rows, X)[0]]
        return X, np.where(X, -1, choice), answers

    def solve(self, X, rows):
        """``rows``: the rows of the inputs the controller may use, all of them for each
        input. Rows that cannot stay in the class are left out: the adversary does not use
        them. States of ``X`` without an input are lost."""
        rows = rows[X[self._state(rows)]]
        rows = rows[self._confined(rows, X)[0]]
        has = np.zeros(self.n, bool)
        has[self._state(rows)] = True
        G, used, number = self._reach_a(X, rows, np.zeros(rows.size, bool), X & ~has)
        spoiled = used >= 0
        rows = rows[~G[self._state(rows)] & ~spoiled[self._choice(rows)]]
        won, choice, answers = self.controller(X & ~G, rows, 0)
        k = np.flatnonzero(spoiled & ~np.repeat(won, self.prod.n_p))
        answers[0][k], answers[1][k] = used[k], number
        return won, choice, answers


def _classes(prod: _Product, V, rows, tol, weight):
    """The states grouped by value, and what is won with certainty inside the classes below 1.
    Returns ``(search, won, choice, answers, value per state, rows that can leave)``."""
    state = prod.state(rows)
    order = np.argsort(V, kind="stable")
    number = np.zeros(V.size, np.int64)
    number[order] = np.cumsum(np.diff(V[order], prepend=V[order[0]]) > tol)
    value = V[order[np.unique(number[order], return_index=True)[1]]][number]
    _, table = prod.low(value, rows)
    # a move with the mean of the class that leaves the class has a smaller mean of
    # v - weight * v^2, because v^2 is strictly convex; one that gains enough has not
    bent = value - weight * value**2
    leaves = prod.model.mean(bent, False, rows) < bent[state] - max(weight * 1e-9, 4e-15)
    group = rows // prod.n_open
    bad = np.zeros(table.size, bool)
    bad[group[leaves]] = True
    bad |= table < np.repeat(value, prod.n_p) - 2 * tol
    search = _CertainWins(prod, number, value)
    won, choice, answers = search.solve(value < 1 - tol, rows[~bad[group]])
    return search, won, choice, answers, value, bent, leaves


# ------------------------------------------------------------------ the controller
def _improve_by_value(prod: _Product, V, choice, rows, gain=GAIN):
    """Value iteration from ``V``; an input is replaced only when the value grows."""
    V, choice = V.copy(), choice.copy()
    for _ in range(MAX_SWEEPS):
        table = prod.low(V, rows)[1].reshape(-1, prod.n_p)
        table = np.where(np.isfinite(table), table, -np.inf)
        k = table.argmax(axis=1)
        best = np.minimum(table[np.arange(V.size), k], 1.0)
        up = np.flatnonzero(best > V + gain)
        if not up.size:
            break
        new, change = np.any(V[up] == 0), np.max(best[up] - V[up])
        choice[up] = up * prod.n_p + k[up]
        V[up] = best[up]
        if change < 1e-6 and not new:
            break
    return choice


def _improve_by_step(prod: _Product, V, choice, rows, gain=GAIN):
    """One step: every state takes a better input if it has one."""
    table = prod.low(V, rows)[1].reshape(-1, prod.n_p)
    table = np.where(np.isfinite(table), table, -np.inf)
    k = table.argmax(axis=1)
    up = np.flatnonzero(table[np.arange(V.size), k] > V + gain)
    choice = choice.copy()
    choice[up] = up * prod.n_p + k[up]
    return choice


def _controller(prod: _Product, rows):
    """A choice per state (-1: stuck) and the proven bound on the probability to fail."""
    n = prod.model.n_states
    choice = np.full(n, -1)
    s, first = np.unique(prod.state(rows), return_index=True)
    choice[s] = rows[first] // prod.n_open
    # start: win with certainty where that is possible, and go there
    _, won, sure, *_ = _classes(prod, np.zeros(n), rows, *CLASS_SETTINGS[0])
    choice[won] = sure[won]
    choice = _improve_by_value(prod, won.astype(float), choice, rows)
    risk = _risk(prod, choice)

    def attempt(new):
        nonlocal choice, risk
        if np.array_equal(new, choice):
            return False
        bound = _risk(prod, new)
        if np.any(bound > risk + GAIN) or not np.any(bound < risk - GAIN):
            return False
        choice, risk = new, bound
        return True

    def by_class():
        for setting in CLASS_SETTINGS:
            search, won, better, *_ = _classes(prod, 1 - risk, rows, *setting)
            if not won.any():
                continue
            if attempt(np.where(won, better, choice)):
                return True
            for c in np.unique(search.label[won])[:20]:  # one of them may be a rounding error
                if attempt(np.where(won & (search.label == c), better, choice)):
                    return True
        return False

    for _ in range(MAX_ROUNDS):
        if any(
            attempt(improve(prod, 1 - risk, choice, rows, gain))
            for gain in STEP_GAINS
            for improve in (_improve_by_value, _improve_by_step)
        ):
            continue
        if not by_class():
            break
    return choice, risk


# ------------------------------------------------------------------ one adversary
def _answer(prod: _Product, V, rows):
    """An answer of the adversary per choice, good against the values ``V``: ``(choices, model
    with these answers, level per choice, row used per choice)``."""
    search, _, _, answers, value, bent, leaves = _classes(prod, V, rows, *CLASS_SETTINGS[0])
    group = rows // prod.n_open
    low = prod.model.mean(V, False, rows)
    choices, k = _best(group, low, False)
    use = rows[k]
    dist = prod.model.extreme(V, False, use)
    at = np.full(V.size * prod.n_p, -1)
    at[choices] = np.arange(choices.size)
    # moves that keep the mean but leave the class
    tight = leaves & (low <= value[prod.state(rows)] + CLASS_SETTINGS[0][0])
    todo = [(rows[tight][::-1], bent)]
    for number, potential in enumerate(search.potentials):
        todo.append((answers[0][answers[1] == number], potential))
    for r, values in todo:
        r = r[np.unique(r // prod.n_open, return_index=True)[1]]
        if r.size:
            where = at[r // prod.n_open]
            use[where] = r
            dist = _replace(dist, prod.model.extreme(values, False, r), where)
    shape = SimpleNamespace(n_states=V.size, n_inputs=prod.n_p)
    level = np.zeros(V.size * prod.n_p, np.int64)
    level[choices] = prod.level[use]
    return choices, _fixed(shape, dist, choices), level, use


def _limit(prod: _Product, lower, upper, rows):
    """A proven upper bound on what any controller guarantees: the best probability against
    one adversary, the smallest over a few of them."""
    limit, V = upper, lower
    for _ in range(MAX_ANSWERS):
        choices, fixed, level, _ = _answer(prod, V, rows)
        bound = highest_reach(fixed, choices, _ends(fixed, choices, level, 0))
        limit = np.minimum(limit, bound)
        if np.max(limit - lower, initial=0) < 1e-8:
            break
        V = limit
    return limit


# ------------------------------------------------------------------ the front end
@dataclass(frozen=True)
class AutomatonProbability:
    """Bounds on the probability that a run is accepted, per initial state, and a controller.

    - ``lower`` (|Q|,): the controller succeeds with at least this probability, whatever the
      adversary does.
    - ``limit`` (|Q|,): no controller guarantees more; ``limit - lower`` is how much the solver
      may have missed.
    - ``upper`` (|Q|,): no controller succeeds more often, even with a helpful adversary.
    - ``policy`` (|Q|, |S|): the input in state ``q`` when the memory is ``s``; -1 where
      nothing can be guaranteed (no input is enabled, or each may lead to a letter that the
      automaton rejects), or where the memory ``s`` cannot occur in ``q``. For a model with
      input vectors (|Q|, |S|, m), with NaN there.
    - ``automaton``: the memory of the controller, a parity automaton for the goal
      (:func:`parity_automaton`); it starts in state 0 and reads one letter per step
      (:meth:`next_memory`).
    - ``values`` (|Q|, |S|): ``lower`` for every memory state.

    With a given policy the three bounds are about this policy only."""

    lower: np.ndarray
    upper: np.ndarray
    limit: np.ndarray
    policy: np.ndarray
    values: np.ndarray
    automaton: Automaton
    input_labels: dict

    def next_memory(self, s: int, propositions, p: int) -> int:
        """The memory after a step from memory ``s``, with the state propositions
        ``propositions`` true before the step and the input ``p``."""
        letter = set(propositions) - set(self.input_labels)
        letter |= {a for a, v in self.input_labels.items() if v[p]}
        edges = self.automaton.step(s, letter)
        if not edges:
            raise RuntimeError("the automaton has no edge for this letter: the goal is violated")
        return int(edges[0].dst[0])


def _checked_goal(model, automaton, labels, input_labels):
    """The parity automaton and the labels in one form, after checking that they fit."""
    n_q = model.n_states
    if isinstance(labels, Mapping):
        masks = [np.asarray(v, bool).reshape(-1) for v in labels.values()]
        if any(m.size != n_q for m in masks):
            raise ValueError(f"a state proposition needs one value per state ({n_q})")
        inside = np.stack(masks, axis=1) if masks else np.zeros((n_q, 0), bool)
        labels = CellLabels(tuple(labels), inside, ~inside)
    if labels is not None and labels.n_cells != n_q:
        raise ValueError(f"labels have {labels.n_cells} cells, the model {n_q} states")
    input_labels = {k: np.asarray(v, bool).reshape(-1) for k, v in (input_labels or {}).items()}
    if (
        input_labels
        and isinstance(model, StochasticModel)
        and not isinstance(model, StochasticTransitions)
    ):
        raise ValueError("input propositions need a model with numbered inputs")
    for k, v in input_labels.items():
        if v.size != model.n_inputs:
            raise ValueError(
                f"input proposition {k!r} needs one value per input ({model.n_inputs})"
            )
    _check_automaton(automaton, labels, input_labels)
    memory = parity_automaton(automaton)
    return memory, labels, input_labels


def _with_vectors(model, memory, labels, policy) -> AutomatonProbability:
    """:func:`automaton_probability` for a model whose inputs are not numbered (R-0288)."""
    from .vector_inputs import solve_vector_inputs

    shape = (model.n_states, memory.n_states)
    if policy is None:
        lower, upper, limit, policy = solve_vector_inputs(model, memory, labels)
        return AutomatonProbability(
            lower[:, 0], upper[:, 0], limit[:, 0], policy, lower, memory, {}
        )
    policy = np.array(policy, float)
    if policy.shape != (*shape, model.input_set.dim):
        raise ValueError(f"policy must hold input vectors, shape {(*shape, model.input_set.dim)}")
    q, s = np.nonzero(~np.isnan(policy).any(axis=2) & np.asarray(model.can_act, bool)[:, None])
    if q.size and not np.all(model.input_set.contains(policy[q, s])):
        raise ValueError("policy uses an input outside the input set")
    number = np.full(shape, -1)
    number[q, s] = np.arange(q.size) - np.searchsorted(q, q)
    r = automaton_probability(model.numbered(q, policy[q, s]), memory, labels, policy=number)
    policy[r.policy < 0] = np.nan
    return AutomatonProbability(r.lower, r.upper, r.limit, policy, r.values, memory, {})


def automaton_probability(
    model: StochasticModel,
    automaton: Automaton,
    labels: CellLabels | Mapping | None = None,
    input_labels: Mapping | None = None,
    policy=None,
) -> AutomatonProbability:
    """The best guaranteed probability that the run of ``model`` is accepted by the deterministic
    ``automaton`` (module docstring; R-0103), without a time limit.

    ``labels``: the state propositions, as a :class:`ddma.core.CellLabels` (which may leave
    labels open) or a mapping from names to masks (|Q|,). ``input_labels``: name to mask (|P|,).
    ``policy`` (|Q|, |S|): evaluate this controller, with the memory
    ``parity_automaton(automaton)``.

    A model whose inputs are vectors (:func:`ddma.core.vector_input_abstraction`) gives a policy of
    vectors (|Q|, |S|, m), NaN where nothing can be guaranteed; ``input_labels`` needs numbered
    inputs. ``limit - lower`` is then larger, about the tolerance of the model at best (R-0288).

    The bounds are about the finite model. Needs SciPy."""
    memory, labels, input_labels = _checked_goal(model, automaton, labels, input_labels)
    if not isinstance(model, StochasticTransitions):
        return _with_vectors(model, memory, labels, policy)
    n_q, n_p = model.n_states, model.n_inputs
    n_s = memory.n_states
    if not np.any(model.enabled_mask):
        zero = np.zeros((n_q, n_s))
        return AutomatonProbability(
            zero[:, 0],
            zero[:, 0],
            zero[:, 0],
            zero.astype(np.int32) - 1,
            zero,
            memory,
            input_labels,
        )
    prod = _product(model, memory, labels, input_labels)
    rows, helped, n = prod.rows, prod.all_rows, prod.model.n_states
    if policy is None and n_p == 1:  # nothing to choose
        choice = np.full(n, -1)
        choice[prod.state(rows)] = prod.state(rows)
        risk = _risk(prod, choice)
    elif policy is None:
        choice, risk = _controller(prod, rows)
    else:
        policy = np.asarray(policy)
        if policy.shape != (n_q, n_s) or not np.issubdtype(policy.dtype, np.integer):
            raise ValueError(f"policy must hold integers, shape ({n_q}, {n_s})")
        given = policy.ravel()
        if given.max(initial=-1) >= n_p:
            raise ValueError("policy uses an input that does not exist")
        choice = np.where(given >= 0, np.arange(n) * n_p + given, -1)
        helped = helped[choice[prod.state(helped)] == helped // prod.n_open]
        rows = prod.of_controller(choice)
        live = np.zeros(n, bool)
        live[prod.state(rows)] = True
        choice[~live] = -1  # no such input, or the letter may be rejected: it fails
        risk = _risk(prod, choice)
    lower = 1 - risk
    upper = highest_reach(prod.model, helped, _ends(prod.model, helped, prod.level, 0))
    limit = _limit(prod, lower, upper, rows)
    inputs = np.where(choice >= 0, choice % n_p, -1).astype(np.int32).reshape(n_q, n_s)
    return AutomatonProbability(
        *(v.reshape(n_q, n_s)[:, 0] for v in (lower, upper, limit)),
        inputs,
        lower.reshape(n_q, n_s),
        memory,
        input_labels,
    )


# ------------------------------------------------------------------ where the bounds come from
@dataclass(frozen=True)
class CirclingSet:
    """A set of pairs (state, memory) in which the adversary can keep the run for ever, visiting
    all of it again and again, so that the run is accepted (``wins``) or not.

    - ``members`` (|Q|, |S|): the pairs of the set. The pairs where the run has to stop (no input,
      or no edge of the automaton) or that cannot occur form one losing set together;
    - ``basin`` (|Q|, |S|): the pairs from which one adversary brings the run into the set with
      probability 1, ``members`` included."""

    wins: bool
    members: np.ndarray
    basin: np.ndarray


@dataclass(frozen=True)
class ExtremeRuns:
    """What :func:`extreme_runs` returns, per pair (state ``q``, memory ``s``).

    - ``lower``, ``upper`` (|Q|, |S|): the bounds of :func:`automaton_probability` for every
      memory. ``lower`` is exactly 1 where no adversary can make the run fail, and ``upper``
      exactly 0 where none can make it succeed;
    - ``best``: the Markov chain ``(ptr, idx, prob)`` of an adversary who brings the run to the
      winning sets as often as possible (searched, not a proven bound), on the numbers
      ``q * |S| + s``; no successors where the run stops or the pair cannot occur. Inside a winning
      set it need not circle. Several adversaries can be equally good; this is one of them;
    - ``sets``: the largest circling sets, winning and losing ones. A state can lie in both."""

    lower: np.ndarray
    upper: np.ndarray
    best: tuple
    sets: tuple
    automaton: Automaton


def _basin(model, rows, members) -> np.ndarray:
    """The states from which one adversary reaches ``members`` with probability 1: drop the states
    without a path to it, then the rows that cannot stay among the others, and repeat (as in
    `dutreix2021specification`, Alg. 2, lines 6 to 10)."""
    n = model.n_states
    inside = members.copy()
    inside[rows // model.n_inputs] = True
    rows = rows[~members[rows // model.n_inputs]]
    while True:
        rows = rows[inside[rows // model.n_inputs]]
        can, ptr, idx = model.confined(np.where(inside, 0, -1), rows)
        rows = rows[can]
        source = (rows // model.n_inputs)[_rows_of(ptr)]
        near = members.copy()
        while True:
            new = np.zeros(n, bool)
            new[source[near[idx]]] = True
            if not np.any(new & ~near):
                break
            near |= new
        if np.array_equal(near, inside):
            return near
        inside = near


def _best_chain(prod: _Product, rows, upper, wins) -> tuple:
    """The Markov chain ``(ptr, idx, prob)`` over all states of an adversary who reaches ``wins``
    with the probabilities ``upper``. Moves with the best mean of ``upper`` are not enough: the run
    could circle for ever at equal values. So states with ``upper`` > 0 but no path to ``wins``
    change, one layer after the other, to an equally good move that has one. When all have a path,
    the run cannot stay outside for ever, except where ``upper`` is 0."""
    big, n = prod.model, upper.size

    def best(rows, V):
        chain = big.extreme(V, True, rows)
        state, k = _best(prod.state(rows), _mean(chain, V), True)
        return state, _select(chain, k)

    state, chain = best(rows, upper)
    top = _mean(chain, upper)
    at = np.full(n, -1)
    at[state] = np.arange(state.size)
    near = wins.copy()
    while True:
        source = state[_rows_of(chain[0])]
        while True:  # who has a path
            new = np.zeros(n, bool)
            new[source[near[chain[1]] & (chain[2] > 0)]] = True
            if not np.any(new & ~near):
                break
            near |= new
        lost = np.zeros(n, bool)
        lost[state] = (upper[state] > GAIN) & ~near[state]
        some = rows[lost[prod.state(rows)]]
        if not some.size:
            break
        who, other = best(some, upper + GAIN * near)
        good = (_mean(other, near.astype(float)) > 0) & (_mean(other, upper) >= top[at[who]] - GAIN)
        if not good.any():
            break
        chain = _replace(chain, _select(other, np.flatnonzero(good)), at[who[good]])
    size = np.zeros(n, np.int64)
    size[state] = np.diff(chain[0])
    return np.append(0, np.cumsum(size)), *chain[1:]


def extreme_runs(
    model: StochasticTransitions,
    automaton: Automaton,
    labels: CellLabels | Mapping | None = None,
    input_labels: Mapping | None = None,
    policy=None,
) -> ExtremeRuns:
    """The runs behind the two bounds of :func:`automaton_probability` for one controller: the
    chain of the most helpful adversary, and the sets in which the adversary can keep the run for
    ever. A method that refines a model uses them to find the states that keep the two bounds apart
    (`dutreix2021specification`, Secs. V and VI, for interval Markov chains; Alg. 2 there returns
    the unions of the basins here. Its Defs. 11 and 12 also contain the states from which the run
    is certain to end in one of several such sets, but not in which one).

    Arguments as in :func:`automaton_probability`; ``policy`` may be left out only when the model
    has one input."""
    if not isinstance(model, StochasticTransitions):
        raise TypeError("needs a model with numbered inputs")
    memory, labels, input_labels = _checked_goal(model, automaton, labels, input_labels)
    n_q, n_p, n_s = model.n_states, model.n_inputs, memory.n_states
    if policy is None and n_p > 1:
        raise ValueError("a model with several inputs needs a policy")
    policy = np.zeros((n_q, n_s), int) if policy is None else np.asarray(policy)
    if policy.shape != (n_q, n_s) or not np.issubdtype(policy.dtype, np.integer):
        raise ValueError(f"policy must hold integers, shape ({n_q}, {n_s})")
    if policy.max(initial=-1) >= n_p:
        raise ValueError("policy uses an input that does not exist")
    if not np.any(model.enabled_mask):
        stuck = np.ones((n_q, n_s), bool)
        zero = np.zeros((n_q, n_s))
        chain = np.zeros(n_q * n_s + 1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        return ExtremeRuns(zero, zero, chain, (CirclingSet(False, stuck, stuck),), memory)
    prod = _product(model, memory, labels, input_labels)
    big, n = prod.model, n_q * n_s
    choice = np.where(policy.ravel() >= 0, np.arange(n) * n_p + policy.ravel(), -1)
    played = choice[prod.state(prod.all_rows)] == prod.all_rows // prod.n_open
    helped, rows = prod.all_rows[played], prod.of_controller(choice)
    stuck = np.ones(n, bool)
    stuck[prod.state(helped)] = False
    # a letter without an edge is one of the adversary's answers
    stuck[prod.state(helped[prod.rejected[helped]])] = True
    wins, loses = (_circling_sets(big, r, prod.level, k) for r, k in ((helped, 0), (rows, 1)))
    lower = 1 - highest_reach(big, rows, (loses >= 0) | stuck)
    upper = highest_reach(big, helped, wins >= 0)
    chain = _best_chain(prod, helped, upper, wins >= 0)
    shape = (n_q, n_s)
    sets = [
        CirclingSet(good, m.reshape(shape), _basin(big, r, m).reshape(shape))
        for good, number, r in ((True, wins, helped), (False, loses, rows))
        for m in (number == i for i in range(number.max(initial=-1) + 1))
    ]
    if stuck.any():
        sets.append(
            CirclingSet(False, stuck.reshape(shape), _basin(big, rows, stuck).reshape(shape))
        )
    return ExtremeRuns(
        lower.reshape(shape),
        upper.reshape(shape),
        chain,
        tuple(sets),
        memory,
    )
