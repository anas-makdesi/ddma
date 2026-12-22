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

import numpy as np

__all__ = ["highest_reach", "lowest_reach", "solve_unlimited"]

#: amounts added per step; the bounds lose this times the expected number of steps
DELTAS = (1e-12, 1e-10, 1e-8, 1e-6)
#: most rounds of a policy or strategy iteration
MAX_ROUNDS = 200
#: most sweeps of the value iteration that starts the strategy iteration
MAX_SWEEPS = 1000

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
    """``old`` with the rows ``at`` replaced by those of ``new``."""
    n = old[0].size - 1
    both = (
        np.concatenate([old[0], old[0][-1] + new[0][1:]]),
        np.concatenate([old[1], new[1]]),
        np.concatenate([old[2], new[2]]),
    )
    pick = np.arange(n)
    pick[at] = n + at
    return _select(both, pick)


def _solve(rows, var, n_var, V, add, scale_out=None):
    """The unknowns ``x`` (one per row) of ``x = mean of x over the row + add``. ``var``: the
    unknown of each state, -1 where the value is known (``V``). With ``scale_out`` (bool per
    row) moves back to the row's own unknown are left out and ``add`` counts per unit of mass
    that leaves."""
    sp, _, linalg = _sparse()
    ptr, idx, prob = rows
    row, col = _rows_of(ptr), var[idx]
    own = col == row
    out = np.bincount(row[~own], weights=prob[~own], minlength=n_var)  # 1 - mass that stays
    known = col < 0
    b = np.bincount(row[known], weights=prob[known] * V[idx[known]], minlength=n_var)
    b += add if scale_out is None else np.where(scale_out, add * out, add)
    inner = ~known & ~own
    A = sp.csc_matrix((-prob[inner], (row[inner], col[inner])), (n_var, n_var))
    return linalg.spsolve(sp.csc_matrix(A + sp.diags(out, format="csc")), b).reshape(n_var)


# ------------------------------------------------------------------ one-sided problems
def lowest_reach(model, pairs, goal) -> np.ndarray:
    """A proven lower bound, per state, on the lowest probability of reaching ``goal`` when the
    input among ``pairs`` (enabled pair numbers) and the distribution are both picked against
    it. States without a pair in ``pairs`` count as stuck."""
    n = model.n_states
    zero = np.asarray(goal, float)
    state = pairs // model.n_inputs
    pairs = pairs[~goal[state]]
    # Z: the states from which the goal can be avoided for ever
    Z, has = ~goal, np.zeros(n, bool)
    has[state] = True
    while True:
        can = model.confined(Z.astype(np.int64), pairs)[0]
        stay = np.zeros(n, bool)
        stay[pairs[can] // model.n_inputs] = True
        new = Z & (stay | ~has)
        if np.array_equal(new, Z):
            break
        Z = new
    # states that no move can take to Z reach the goal with probability 1
    sure = goal | ((_layers(model, pairs, Z) < 0) & ~Z)
    zero[sure] = 1.0
    pairs = pairs[~Z[pairs // model.n_inputs] & ~sure[pairs // model.n_inputs]]
    if not pairs.size:
        return zero
    state = pairs // model.n_inputs
    free = np.unique(state)
    var = np.full(n, -1)
    var[free] = np.arange(free.size)
    start = model.extreme((~Z).astype(float), False, pairs)
    for delta in _deltas(start):
        x = zero.copy()
        used = _select(start, _best(var[state], _mean(start, x), False)[1])
        for _ in range(MAX_ROUNDS):
            x[free] = _solve(used, var, free.size, x, -delta)
            if not np.all(np.isfinite(x)):
                x = zero.copy()
                break
            rows = model.extreme(x, False, pairs)
            _, k = _best(var[state], _mean(rows, x), False)
            better = np.flatnonzero(_mean(_select(rows, k), x, free) - delta < -delta / 4)
            if not better.size:
                break
            used = _replace(used, _select(rows, k), better)
        L = np.clip(x, 0.0, 1.0)
        L[Z], L[sure] = 0.0, 1.0
        rows = model.extreme(L, False, pairs)
        if np.all((_mean(rows, L, state) >= delta / 2) | (L[state] == 0)):
            return L
    return zero


def _layers(model, pairs, goal) -> np.ndarray:
    """Fewest moves to the states ``goal`` when every possible move with ``pairs`` may be used
    (-1: none)."""
    sp, graph, _ = _sparse()
    n = model.n_states
    ptr, idx = model.support()._cached_rows()
    ptr, idx, _ = _select((ptr, idx, np.ones(idx.size)), pairs)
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


def highest_reach(model, pairs, goal) -> np.ndarray:
    """A proven upper bound, per state, on the highest probability of reaching ``goal`` when the
    input among ``pairs`` (enabled pair numbers) and the distribution are both picked for it.
    States without a pair in ``pairs`` count as stuck."""
    n = model.n_states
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
    var = np.full(n, -1)
    var[members] = number
    group, loop = var[state], circling[state]
    loops = np.zeros(names.size, bool)
    loops[group] = loop

    def gains(rows, x, delta):
        """What each row adds to the value of its class (moves inside it cost nothing), and
        the probability of a move that counts."""
        ptr, idx, prob = rows
        row = _rows_of(ptr)
        out = (var[idx] != group[row]) | ~loop[row]
        v = np.where(out, x[idx] - x[state[row]] + delta, 0.0)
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
    for delta in _deltas(first):
        x, used = U.copy(), start
        for _ in range(MAX_ROUNDS):
            x[members] = _solve(used, var, names.size, x, delta, loops)[number]
            if not np.all(np.isfinite(x)):
                x = np.maximum(U, free)
                break
            rows = model.extreme(x - delta * circling, True, pairs)
            gain, moves = gains(rows, x, delta)
            _, k = _best(group, gain, True)
            better = np.flatnonzero(gain[k] > delta / 4 * moves[k])
            if not better.size:
                break
            used = _replace(used, _select(rows, k), better)
        bound = np.clip(x, 0.0, 1.0)
        bound[goal], bound[~free & ~goal] = 1.0, 0.0
        drift = _mean(model.extreme(bound, True, pairs), bound, state)
        if np.all((drift <= np.where(loop, 0.0, -delta / 2)) | (bound[state] == 1)):
            return bound
    U[free] = 1.0
    return U


# ------------------------------------------------------------------ the controller
def _fixed(model, rows, pairs):
    """The model in which the adversary always answers with ``rows`` (one per pair)."""
    from .finite_stochastic import MarkovTransitions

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
    for _ in range(MAX_SWEEPS):
        s, k = _best(state, model.mean(V, False, pairs), True)
        new = model.mean(V, False, pairs[k])
        up = new > V[s]
        if not up.any():
            break
        done = not np.any(V[s[up]] == 0) and np.max(new - V[s]) < 1e-6
        V = V.copy()
        V[s[up]], choice[s[up]] = np.minimum(new[up], 1.0), pairs[k[up]]
        if done:
            break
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


def _avoiding_controller(model, pairs, goal):
    """One pair per state, for the smallest probability of reaching ``goal`` that the
    adversary can force; and the model of the adversary found, with its bound."""
    n, m = model.n_states, model.n_inputs
    state = pairs // m
    V, value = goal.astype(float), np.zeros(pairs.size)
    rows = model.extreme(V, True, pairs)
    for _ in range(MAX_SWEEPS):
        new_rows = model.extreme(V, True, pairs)
        new = _mean(new_rows, V)
        up = np.flatnonzero(new > value)
        if not up.size:
            break
        rows, value[up] = _replace(rows, new_rows, up), new[up]
        s, k = _best(state, value, False)
        W = V.copy()
        W[s] = np.minimum(value[k], 1.0)
        done = not np.any((V == 0) & (W > 0))
        V = W
        if done:  # the adversary forces a chance to reach the goal wherever it can
            break
    best = lowest_reach(_fixed(model, rows, pairs), pairs, goal)
    for _ in range(MAX_ROUNDS):
        new_rows = model.extreme(best, True, pairs)
        mine = np.maximum(_mean(rows, best, state), 0)
        up = np.flatnonzero(_mean(new_rows, best, state) > mine + DELTAS[0] / 2)
        if not up.size:
            break
        new_rows = _replace(rows, new_rows, up)
        bound = lowest_reach(_fixed(model, new_rows, pairs), pairs, goal)
        if not np.any(bound > best + 1e-12):
            break
        rows, best = new_rows, bound
    s, k = _best(state, _mean(model.extreme(best, True, pairs), best, state), False)
    choice = np.full(n, -1)
    choice[s] = pairs[k]
    return choice, best


def solve_unlimited(model, goal, free, policy, safety: bool):
    """The :class:`~ddma.core.ProbabilityResult` without a time limit. ``goal``: the states to
    reach (for ``safety`` the unsafe states, not to be reached); ``free``: the states where an
    input matters. Free states without an enabled input fail."""
    from .finite_stochastic import ProbabilityResult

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
        pairs = rows * m + model._policy(policy, 1, rows, enabled)[0, rows]
    if not safety:
        choice, _ = _reaching_controller(model, pairs, goal)
        chosen = choice[choice >= 0]
        lower = lowest_reach(model, chosen, goal)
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
        choice, forced = _avoiding_controller(model, pairs, goal)
        chosen = choice[choice >= 0]
        lower = 1 - highest_reach(model, chosen, goal)
        upper = 1 - lowest_reach(model, pairs, goal)
        limit = 1 - forced
    inputs = np.full(n, -1, np.int32)
    inputs[chosen // m] = chosen % m
    return ProbabilityResult(lower, upper, inputs, None, np.minimum(limit, upper))
