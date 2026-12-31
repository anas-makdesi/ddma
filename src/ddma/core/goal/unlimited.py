"""Reaching and staying safe without a time limit, on finite stochastic models.

The solver behind ``horizon=None`` of
:meth:`ddma.core.StochasticTransitions.reach_avoid_probability` and
:meth:`ddma.core.StochasticTransitions.safety_probability`. Statements and proofs: R-0095.

**Why not iterate until little changes.** The N-step recursion converges to the value without a
time limit, but a small change per step says nothing about the distance that is left
(`haddad2018interval`). ddma therefore computes a candidate in any way it likes and then
*checks* it. The check is one application of the one-step operator, and it is the only part a
claim rests on. For one side of the adversary fixed (highest or lowest), with ``goal`` the
states to reach:

- **upper bound** :math:`U` on the highest probability of reaching the goal: :math:`U \\ge 0`,
  :math:`U = 1` on the goal and no choice has :math:`\\sum_{q'} \\gamma(q') U(q') > U(q)`;
- **lower bound** :math:`L` on the lowest probability: :math:`L \\le 1`, :math:`L = 0` on every
  state off the goal that is not checked (or 1 where the goal is reached with certainty, below),
  and where :math:`L(q) > 0` off the goal every choice
  has :math:`\\sum_{q'} \\gamma(q') L(q') \\ge L(q) + \\eta` with one :math:`\\eta > 0`. Without
  :math:`\\eta` a run that circles for ever would count as a success.

Staying safe is not reaching the unsafe states, so its bounds are 1 minus these.

**Candidates.** :func:`highest_reach` and :func:`lowest_reach` run policy iteration on the
problem with a small amount ``delta`` added (subtracted) per step, which leaves the margin the
checks need, also against rounding. States where the run can circle for ever (end components)
are merged first for the highest probability, as in `haddad2018interval`, and states from which
the goal can be avoided for ever are set to 0 for the lowest; from states that cannot get to
those, the goal is reached with probability 1. The controller comes from strategy
iteration for the player who wants to reach (the controller for a target, the adversary for
safety), started from value iteration.

If a check fails, ``delta`` is raised; if it still fails, the trivial bound (0 or 1) is
returned, never an unproven one.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..finite_model.finite import _mask

__all__ = ["centred_excess", "highest_reach", "lowest_reach", "solve_unlimited"]

#: amounts added per step; the bounds lose this times the expected number of steps
DELTAS = (1e-12, 1e-10, 1e-8, 1e-6)
#: most rounds of a policy or strategy iteration
MAX_ROUNDS = 200
#: most sweeps of the value iteration that starts the strategy iteration
MAX_SWEEPS = 50

#: most answers of the adversary tried for ``limit``
MAX_ANSWERS = 5


def _sparse():
    try:
        import scipy.sparse as sp
        import scipy.sparse.csgraph as graph
        import scipy.sparse.linalg as linalg
    except ImportError as e:  # pragma: no cover
        raise ImportError("problems without a time limit need SciPy: pip install 'ddma[lp]'") from e
    return sp, graph, linalg


def _deltas(rows):
    """The amounts to try: those well above the rounding error of a mean over the rows."""
    longest = np.max(np.diff(rows[0]))
    return [d for d in DELTAS if d >= 8 * longest * np.finfo(float).eps]


def _rows_of(ptr):
    return np.repeat(np.arange(ptr.size - 1), np.diff(ptr))


def _mean(rows, V, start=None):
    """Mean of ``V`` over each row; with ``start`` (a state per row) the mean of
    ``V - V[start]``, which is exactly 0 for a row that stays where ``V`` is equal."""
    ptr, idx, prob = rows
    row = _rows_of(ptr)
    v = V[idx] if start is None else V[idx] - V[start][row]
    return np.bincount(row, weights=prob * v, minlength=ptr.size - 1)


def product_above(prob, value):
    """``prob * value`` (``prob >= 0``), except that a product below the smallest normal number,
    which may be lost, is replaced by that number when it is positive and by 0 when it is negative.
    So a positive product never counts as 0."""
    out, tiny = prob * value, np.finfo(float).tiny
    lost = (np.abs(out) < tiny) & (prob > 0)
    return np.where(lost, np.where(value > 0, tiny, 0.0), out)


def centred_excess(rows, V, centre):
    """The mean of ``V - centre[i]`` over the ``i``-th row, plus what its rounding cannot exceed:
    relative to the sum of the
    absolute terms, so 0 for a row that stays where ``V`` is ``centre``. A difference, a product
    and a probability of :meth:`~ddma.core.IntervalTransitions.extreme` are off by a few units of
    rounding each, the sum by one unit per term [elementary]. A model with its own ``extreme`` must
    keep the relative error of its probabilities as small."""
    ptr, idx, prob = rows
    row = _rows_of(ptr)
    v = V[idx] - centre[row]
    drift = np.bincount(row, weights=product_above(prob, v), minlength=ptr.size - 1)
    size = np.bincount(row, weights=prob * np.abs(v), minlength=ptr.size - 1)
    return drift + (np.diff(ptr) + 5) * np.finfo(float).eps * size


def _select(rows, keep):
    """The rows with the numbers ``keep``."""
    ptr, idx, prob = rows
    size = np.diff(ptr)[keep]
    new = np.concatenate([[0], np.cumsum(size)])
    e = np.arange(new[-1]) - np.repeat(new[:-1] - ptr[:-1][keep], size)
    return new, idx[e], prob[e]


def _best(group, value, highest: bool):
    """Position of the best value of each group: ``(groups, positions)``, first on ties."""
    order = np.lexsort((np.arange(value.size), -value if highest else value, group))
    g, first = np.unique(group[order], return_index=True)
    return g, order[first]


def _replace(old, new, at):
    """``old`` with the rows ``at`` replaced by the rows of ``new``, in this order."""
    n = old[0].size - 1
    both = (
        np.concatenate([old[0], old[0][-1] + new[0][1:]]),
        np.concatenate([old[1], new[1]]),
        np.concatenate([old[2], new[2]]),
    )
    pick = np.arange(n)
    pick[at] = n + np.arange(at.size)
    return _select(both, pick)


def _solve(rows, var, n_var, V, loss, gain, circling=None):
    """The unknowns ``x`` (one per row) of ``(1 + loss) x = mean of x over the row + gain``.
    ``var``: the unknown of each state, -1 where the value is known (``V``). For the rows
    ``circling`` (bool) moves back to the row's own unknown are left out, and ``loss`` and
    ``gain`` count per unit of mass that leaves."""
    sp, _, linalg = _sparse()
    ptr, idx, prob = rows
    row, col = _rows_of(ptr), var[idx]
    own = col == row
    out = np.bincount(row[~own], weights=prob[~own], minlength=n_var)  # 1 - mass that stays
    known = col < 0
    b = np.bincount(row[known], weights=prob[known] * V[idx[known]], minlength=n_var)
    unit = np.ones(n_var) if circling is None else np.where(circling, out, 1.0)
    inner = ~known & ~own
    A = sp.csc_matrix((-prob[inner], (row[inner], col[inner])), (n_var, n_var))
    A = sp.csc_matrix(A + sp.diags(out + loss * unit, format="csc"))
    with warnings.catch_warnings():  # a singular matrix gives NaN, which the callers handle
        warnings.simplefilter("ignore")
        return linalg.spsolve(A, b + gain * unit).reshape(n_var)


# ------------------------------------------------------------------ one-sided problems
def lowest_reach(model, pairs, goal, deltas=None, certain: bool = True) -> np.ndarray:
    """A proven lower bound, per state, on the lowest probability of reaching ``goal`` when the
    input among ``pairs`` (enabled pair numbers) and the distribution are both picked against
    it. States without a pair in ``pairs`` count as stuck. ``deltas``: the amounts per step to try
    (default: :data:`DELTAS`). ``certain=False``: also where the goal is reached for certain, the
    bound gains such an amount in every step, so it stays a little below 1."""
    n = model.n_states
    goal = _mask(goal, n, "goal")
    zero = goal.astype(float)
    state = pairs // model.n_inputs
    pairs = pairs[~goal[state]]
    Z = _avoidable(model, pairs, goal)
    # states that no move can take to Z reach the goal with probability 1
    sure = goal | ((_layers(model, pairs, Z) < 0) & ~Z) if certain else goal
    zero[sure] = 1.0
    pairs = pairs[~Z[pairs // model.n_inputs] & ~sure[pairs // model.n_inputs]]
    if not pairs.size:
        return zero
    state = pairs // model.n_inputs
    free, number = np.unique(state, return_inverse=True)
    start = model.extreme((~Z).astype(float), False, pairs)
    for delta in _deltas(start) if deltas is None else deltas:
        x = zero.copy()
        used = _select(start, _best(number, _mean(start, x), False)[1])
        # L = max(0, lowest mean - delta): without the 0 one slow state would pull all others down
        on = np.ones(free.size, bool)
        for _ in range(MAX_ROUNDS):
            var = np.full(n, -1)
            var[free[on]] = np.arange(on.sum())
            x[free] = 0.0
            if on.any():
                part = _select(used, np.flatnonzero(on))
                x[free[on]] = _solve(part, var, on.sum(), x, delta, -delta)
            if not np.all(np.isfinite(x)):
                x = zero.copy()
                break
            rows = model.extreme(x, False, pairs)
            _, k = _best(number, _mean(rows, x), False)
            rows = _select(rows, k)
            gain = _mean(rows, x, free) - delta * (1 + x[free])
            better = np.flatnonzero(on & (gain < -delta / 4))
            if better.size:
                used = _replace(used, _select(rows, better), better)
                continue
            # the input is settled: which states are worth more than 0?
            off, back = on & (x[free] < 0), ~on & (gain > delta / 4)
            if not off.any() and not back.any():
                break
            used = _replace(used, _select(rows, np.flatnonzero(back)), np.flatnonzero(back))
            on = (on & ~off) | back
        L = np.clip(x, 0.0, 1.0)
        L[Z], L[sure] = 0.0, 1.0
        rows = model.extreme(L, False, pairs)
        if np.all((_mean(rows, L, state) >= delta / 2) | (L[state] == 0)):
            return L
    return zero


def _avoidable(model, pairs, goal) -> np.ndarray:
    """The states from which ``goal`` can be avoided for ever with certainty, when the input among
    ``pairs`` (none of them in the goal) and the distribution are picked against it; states
    without a pair count."""
    n = model.n_states
    Z, has = ~goal, np.zeros(n, bool)
    has[pairs // model.n_inputs] = True
    while True:
        can = model.confined(Z.astype(np.int64), pairs)[0]
        stay = np.zeros(n, bool)
        stay[pairs[can] // model.n_inputs] = True
        new = Z & (stay | ~has)
        if np.array_equal(new, Z):
            return Z
        Z = new


def _layers(model, pairs, goal) -> np.ndarray:
    """Fewest moves to the states ``goal`` when every possible move with ``pairs`` may be used
    (-1: none)."""
    sp, graph, _ = _sparse()
    n = model.n_states
    _, ptr, idx = model.confined(np.zeros(n, np.int64), pairs)  # all possible moves
    src = (pairs // model.n_inputs)[_rows_of(ptr)]
    top = np.flatnonzero(goal)
    # reversed graph with one extra source in front of the goal
    r = np.concatenate([idx, np.full(top.size, n)])
    c = np.concatenate([src, top])
    G = sp.csr_matrix((np.ones(r.size), (r, c)), (n + 1, n + 1))
    d = graph.dijkstra(G, unweighted=True, indices=n)[:n]
    return np.where(np.isfinite(d), d - 1, -1).astype(np.int64)


def _circles(model, pairs, free):
    """Classes of states among which a run can circle for ever (maximal end components of the
    choices ``pairs``): ``(label, circling)`` per state; other states are alone."""
    sp, graph, _ = _sparse()
    n = model.n_states
    label = np.where(free, n, np.arange(n))
    while True:
        can, ptr, idx = model.confined(label, pairs)
        src = (pairs[can] // model.n_inputs)[_rows_of(ptr)]
        G = sp.csr_matrix((np.ones(src.size), (src, idx)), (n, n))
        new = graph.connected_components(G, connection="strong")[1]
        if np.unique(new).size == np.unique(label).size:  # the classes only get finer
            circling = np.zeros(n, bool)
            circling[src] = True
            return new, circling
        label = new


def highest_reach(model, pairs, goal, deltas=None) -> np.ndarray:
    """A proven upper bound, per state, on the highest probability of reaching ``goal`` when the
    input among ``pairs`` (enabled pair numbers) and the distribution are both picked for it.
    States without a pair in ``pairs`` count as stuck. ``deltas``: as in :func:`lowest_reach`.
    For interval rows read as in :meth:`~ddma.core.IntervalTransitions.extreme`: a rest of up to
    2e-15 that their lower bounds leave is not distributed (R-0095, Rounding)."""
    n = model.n_states
    goal = _mask(goal, n, "goal")
    pairs = pairs[~goal[pairs // model.n_inputs]]
    U = goal.astype(float)
    layer = _layers(model, pairs, goal)
    pairs = pairs[layer[pairs // model.n_inputs] > 0]
    if not pairs.size:
        return U
    state = pairs // model.n_inputs
    free = np.zeros(n, bool)
    free[state] = True
    label, circling = _circles(model, pairs, free)
    members = np.flatnonzero(free)
    names, number = np.unique(label[members], return_inverse=True)
    cls = np.full(n, -1)
    cls[members] = number
    group, loop = cls[state], circling[state]
    loops = np.zeros(names.size, bool)
    loops[group] = loop

    def gains(rows, x, delta):
        """What each row adds to the value of its class (moves inside it cost nothing), and
        the probability of a move that counts."""
        ptr, idx, prob = rows
        row = _rows_of(ptr)
        out = (cls[idx] != group[row]) | ~loop[row]
        here = x[state[row]]
        v = np.where(out, x[idx] - here + delta * (2 - here), 0.0)
        gain = np.bincount(row, weights=prob * v, minlength=ptr.size - 1)
        return gain, np.bincount(row, weights=prob * out, minlength=ptr.size - 1)

    # first choice: from the state of each class closest to the goal, one layer closer
    closest = np.where(layer < 0, n + 1, layer)
    first = model.extreme(-closest.astype(float), True, pairs)
    ptr, idx, prob = first
    row = _rows_of(ptr)
    nearer = np.bincount(
        row, weights=prob * (closest[idx] < closest[state[row]]), minlength=pairs.size
    )
    score = np.where(nearer > 0, -closest[state].astype(float), -np.inf)
    start = _select(first, _best(group, score, True)[1])
    for delta in _deltas(first) if deltas is None else deltas:
        x, used = U.copy(), start
        # U = min(1, highest mean + delta), so that a slow state does not lift all others
        on = np.ones(names.size, bool)
        for _ in range(MAX_ROUNDS):
            var = np.full(names.size, -1)
            var[on] = np.arange(on.sum())
            value = np.ones(names.size)
            x[members] = 1.0
            if on.any():
                known = np.where(cls < 0, -1, var[cls])
                part = _select(used, np.flatnonzero(on))
                value[on] = _solve(part, known, on.sum(), x, delta, 2 * delta, loops[on])
            x[members] = value[number]
            if not np.all(np.isfinite(x)):
                x = np.maximum(U, free)
                break
            rows = model.extreme(x - delta * circling, True, pairs)
            gain, moves = gains(rows, x, delta)
            _, k = _best(group, gain, True)
            rows, gain, moves = _select(rows, k), gain[k], moves[k]
            better = np.flatnonzero(on & (gain > delta / 4 * moves))
            if better.size:
                used = _replace(used, _select(rows, better), better)
                continue
            off, back = on & (value > 1), ~on & (gain < -delta / 4 * moves)
            if not off.any() and not back.any():
                break
            used = _replace(used, _select(rows, np.flatnonzero(back)), np.flatnonzero(back))
            on = (on & ~off) | back
        bound = np.clip(x, 0.0, 1.0)
        bound[goal], bound[~free & ~goal] = 1.0, 0.0
        rows = model.extreme(bound, True, pairs)
        drift = _mean(rows, bound, state)
        # where a run can circle, rounding upwards: only moves that leave count, however rare
        circle = np.ones(state.size, bool)
        circle[loop] = model.excess(bound, bound[state[loop]], pairs[loop]) <= 0
        if np.all(np.where(loop, circle, drift <= -delta / 2) | (bound[state] == 1)):
            return bound
    U[free] = 1.0
    return U


# ------------------------------------------------------------------ the controller
def _fixed(model, rows, pairs):
    """The model in which the adversary always answers with ``rows`` (one per pair)."""
    from ..finite_model.finite_stochastic import MarkovTransitions

    ptr, idx, prob = rows
    n, size = model.n_states, model.n_states * model.n_inputs
    key, inverse = np.unique(pairs[_rows_of(ptr)] * n + idx, return_inverse=True)
    prob = np.minimum(np.bincount(inverse, weights=prob, minlength=key.size), 1.0)
    count = np.bincount(key // n, minlength=size)
    new = np.concatenate([[0], np.cumsum(count)])
    return MarkovTransitions(model.n_inputs, new, key % n, prob)


def _reaching_controller(model, pairs, goal):
    """One pair per state, for the largest guaranteed probability of reaching ``goal``."""
    n, m = model.n_states, model.n_inputs
    state = pairs // m
    # value iteration from below; an input is replaced only when the value grows, so that the
    # controller never circles without progress
    V, choice = goal.astype(float), np.full(n, -1)
    _, first = np.unique(state, return_index=True)
    choice[state[first]] = pairs[first]
    sweeps, done = 0, False
    while not done:
        value = model.mean(V, False, pairs)
        s, k = _best(state, value, True)
        new = value[k]
        up = new > V[s]
        first_time = np.any(V[s[up]] == 0)
        sweeps += 1
        done = not first_time and (sweeps >= MAX_SWEEPS or np.max(new - V[s], initial=0) < 1e-6)
        V = V.copy()
        V[s[up]], choice[s[up]] = np.minimum(new[up], 1.0), pairs[k[up]]
    # strategy iteration
    best = lowest_reach(model, choice[choice >= 0], goal)
    for _ in range(MAX_ROUNDS):
        value = _mean(model.extreme(best, False, pairs), best, state)
        s, k = _best(state, value, True)
        mine = np.full(n, 0.0)
        own = np.flatnonzero(choice[state] == pairs)
        mine[state[own]] = value[own]
        up = value[k] > np.maximum(mine[s], 0) + DELTAS[0] / 2
        if not up.any():
            break
        new = choice.copy()
        new[s[up]] = pairs[k[up]]
        bound = lowest_reach(model, new[new >= 0], goal)
        if not np.any(bound > best + 1e-12):
            break
        choice, best = new, bound
    return choice, best


def _forcing_adversary(model, pairs, goal):
    """The adversary's answers (one distribution per pair) that force a large probability of
    reaching ``goal`` on every controller, and that probability (proven)."""
    state = pairs // model.n_inputs
    V, value = goal.astype(float), np.zeros(pairs.size)
    rows = model.extreme(V, True, pairs)
    done = False
    while not done:
        new_rows = model.extreme(V, True, pairs)
        new = _mean(new_rows, V)
        up = np.flatnonzero(new > value)
        rows, value[up] = _replace(rows, _select(new_rows, up), up), new[up]
        s, k = _best(state, value, False)
        W = V.copy()
        W[s] = np.minimum(value[k], 1.0)
        # until the adversary forces a chance to reach the goal wherever it can
        done = not np.any((V == 0) & (W > 0))
        V = W
    best = lowest_reach(_fixed(model, rows, pairs), pairs, goal)
    for _ in range(MAX_ROUNDS):
        new_rows = model.extreme(best, True, pairs)
        mine = np.maximum(_mean(rows, best, state), 0)
        up = np.flatnonzero(_mean(new_rows, best, state) > mine + DELTAS[0] / 2)
        if not up.size:
            break
        new_rows = _replace(rows, _select(new_rows, up), up)
        bound = lowest_reach(_fixed(model, new_rows, pairs), pairs, goal)
        if not np.any(bound > best + 1e-12):
            break
        rows, best = new_rows, bound
    return rows, best


def _avoiding_controller(model, pairs, goal):
    """One pair per state, for the smallest probability of reaching ``goal`` that the
    adversary can force; its proven upper bound; and the proven lower bound that the adversary
    found forces on every controller."""
    n, m = model.n_states, model.n_inputs
    state = pairs // m
    best = _forcing_adversary(model, pairs, goal)[1]
    s, k = _best(state, _mean(model.extreme(best, True, pairs), best, state), False)
    choice = np.full(n, -1)
    choice[s] = pairs[k]
    # where one step costs more than an input leaks, the bound from below cannot tell the leak
    # from none: improve the controller against its own bound from above
    U = highest_reach(model, choice[choice >= 0], goal)
    for _ in range(MAX_ROUNDS):
        value = _mean(model.extreme(U, True, pairs), U, state)
        s, k = _best(state, value, False)
        up = value[k] < -1e-9
        up &= pairs[k] != choice[s]
        if not up.any():
            break
        new = choice.copy()
        new[s[up]] = pairs[k[up]]
        bound = highest_reach(model, new[new >= 0], goal)
        if np.any(bound > U + 1e-9) or not np.any(bound < U - 1e-9):
            break
        choice, U = new, bound
    return choice, U, best


def solve_unlimited(model, goal, free, policy, safety: bool):
    """The :class:`~ddma.core.ProbabilityResult` without a time limit. ``goal``: the states to
    reach (for ``safety`` the unsafe states, not to be reached); ``free``: the states where an
    input matters. Free states without an enabled input fail."""
    from ..finite_model.finite_stochastic import ProbabilityResult

    n, m = model.n_states, model.n_inputs
    enabled = np.asarray(model.enabled_mask, bool)
    stuck = free & ~enabled.any(axis=1)
    if safety:
        goal = goal | stuck
    free = free & ~stuck
    if policy is None:
        pairs = np.flatnonzero((enabled & free[:, None]).ravel())
    else:
        if np.shape(policy) != (n,):
            raise ValueError(f"without a time limit policy must have the shape ({n},)")
        rows = np.flatnonzero(free)
        pairs = rows * m + model._policy(policy, 1, rows)[0, rows]
    if not safety:
        choice, lower = _reaching_controller(model, pairs, goal)
        chosen = choice[choice >= 0]
        upper = highest_reach(model, pairs, goal)
        # any answer of the adversary gives a valid limit: improve it while a gap is left
        limit, guess, gap = upper, lower, np.inf
        for _ in range(MAX_ANSWERS):
            answer = _fixed(model, model.extreme(guess, False, pairs), pairs)
            guess = highest_reach(answer, pairs, goal)
            limit = np.minimum(limit, guess)
            last, gap = gap, np.max(limit - lower)
            if gap < 1e-9 or gap > last / 2:
                break
    else:
        choice, risk, forced = _avoiding_controller(model, pairs, goal)
        chosen = choice[choice >= 0]
        lower = 1 - risk
        upper = 1 - lowest_reach(model, pairs, goal)
        limit = 1 - forced
    inputs = np.full(n, -1, np.int32)
    inputs[chosen // m] = chosen % m
    return ProbabilityResult(lower, upper, inputs, None, np.minimum(limit, upper))
