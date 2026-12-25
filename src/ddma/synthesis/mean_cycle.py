"""The cycle of smallest (or largest) average weight in a finite weighted graph.

The long-run average :math:`\\liminf_n \\frac{1}{n+1} \\sum_{i=0}^{n} v_i` of the weights along a
run is smallest on a run that repeats one cycle for ever (`chatterjee2010quantitative`, Thm. 3,
which rests on `karp1978characterization`), so the smallest long-run average of a finite graph is
the smallest average weight of a cycle. Karp's formula finds it from the smallest weights
:math:`D_k(q)` of the walks with :math:`k` edges that end in :math:`q`:

.. math:: \\min_q \\max_{0 \\le k < n} \\frac{D_n(q) - D_k(q)}{n - k},

and every cycle on a lightest walk with :math:`n` edges to the best :math:`q` has that average
(`chaturvedi2017note`). Cost :math:`O(nm)` time for :math:`n` states and :math:`m` edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MeanCycle", "largest_mean_cycle", "smallest_mean_cycle", "smallest_mean_cycles"]


@dataclass(frozen=True)
class MeanCycle:
    """A cycle ``states`` (:math:`q_0 \\to q_1 \\to \\dots \\to q_{m-1} \\to q_0`) and the average
    weight ``value`` of its edges."""

    value: float
    states: tuple


def smallest_mean_cycle(source, target, weight, n_states: int) -> MeanCycle | None:
    """The cycle of smallest average weight of the graph with the edges ``source[e]`` to
    ``target[e]`` of weight ``weight[e]`` (`karp1978characterization`, `chaturvedi2017note`), or
    None when the graph has no cycle. The graph need not be connected: walks may start in any
    state (the source state joined to every state by an edge of weight 0 [elementary])."""
    s, t = np.asarray(source, np.intp).reshape(-1), np.asarray(target, np.intp).reshape(-1)
    w, n = np.asarray(weight, float).reshape(-1), int(n_states)
    if not (len(s) == len(t) == len(w)):
        raise ValueError("source, target and weight need one entry per edge")
    if not np.isfinite(w).all():
        raise ValueError("weights must be finite")
    if len(s) and (min(s.min(), t.min()) < 0 or max(s.max(), t.max()) >= n):
        raise ValueError("an edge names a state outside 0 .. n_states - 1")
    if not len(s):
        return None
    order = np.argsort(t, kind="stable")
    s, t, w = s[order], t[order], w[order]
    first = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    ends = t[first]
    group = np.cumsum(np.r_[True, t[1:] != t[:-1]]) - 1
    D = np.full((n + 1, n), np.inf)
    D[0] = 0.0
    parent = np.full((n + 1, n), -1, np.intp)
    for k in range(1, n + 1):
        c = D[k - 1, s] + w
        best = np.minimum.reduceat(c, first)
        D[k, ends] = best
        hit = np.flatnonzero(c == best[group])
        parent[k, t[hit[::-1]]] = s[hit[::-1]]
    reach = np.flatnonzero(np.isfinite(D[n]))
    if not len(reach):
        return None
    with np.errstate(invalid="ignore"):
        means = (D[n, reach] - D[:n, reach]) / (n - np.arange(n))[:, None]
    q = int(reach[np.argmin(np.where(np.isfinite(D[:n, reach]), means, -np.inf).max(axis=0))])
    walk = [q]
    for k in range(n, 0, -1):
        q = int(parent[k, q])
        walk.append(q)
    walk.reverse()
    # every cycle on the walk is a best one; the lightest is taken against rounding
    lightest = {}
    for a, b, c in zip(s.tolist(), t.tolist(), w.tolist()):
        lightest[a, b] = min(c, lightest.get((a, b), np.inf))
    best_cycle, stack, place = None, [], {}
    for q in walk:
        if q in place:
            cycle = stack[place[q] :]
            value = sum(lightest[a, b] for a, b in zip(cycle, cycle[1:] + cycle[:1])) / len(cycle)
            if best_cycle is None or (value, len(cycle)) < (
                best_cycle.value,
                len(best_cycle.states),
            ):
                best_cycle = MeanCycle(value, tuple(cycle))
            for p in cycle[1:]:
                del place[p]
            del stack[place[q] + 1 :]
        else:
            place[q] = len(stack)
            stack.append(q)
    return best_cycle


def smallest_mean_cycles(
    source, target, weight, n_states: int, *, limit: int = 32, budget: int = 100_000
) -> list:
    """Several cycles of smallest average weight, the one of :func:`smallest_mean_cycle` first: at
    most ``limit`` simple cycles, found in at most ``budget`` steps of a depth-first search.

    Let :math:`\\mu` be the smallest average and :math:`p(q)` the smallest sum of
    :math:`w - \\mu` along a walk that ends in :math:`q`. For an edge from :math:`q` to :math:`r`
    the number :math:`p(q) + w - \\mu - p(r)` is nonnegative. Along a cycle these numbers add up
    to its weight minus :math:`\\mu` times its length, so the average is :math:`\\mu` exactly
    when all of them are zero [elementary]. Averages closer than rounding count as equal, and
    ``value`` is that of the first cycle."""
    best = smallest_mean_cycle(source, target, weight, n_states)
    if best is None or limit <= 1:
        return [] if best is None else [best]
    s, t = np.asarray(source, np.intp).reshape(-1), np.asarray(target, np.intp).reshape(-1)
    c = np.asarray(weight, float).reshape(-1) - best.value
    p = np.zeros(int(n_states))
    for _ in range(int(n_states)):
        new = p.copy()
        np.minimum.at(new, t, p[s] + c)
        if np.array_equal(new, p):
            break
        p = new
    tol = 1e-12 * (1 + int(n_states)) * (1 + np.abs(c).max())
    tight = np.flatnonzero(p[s] + c - p[t] <= tol)
    follow = {}
    for a, b in zip(s[tight].tolist(), t[tight].tolist()):
        follow.setdefault(a, set()).add(b)
    out, seen = [best], {_from_smallest(best.states)}
    for root in sorted(follow):
        path, on, stack = [root], {root}, [iter(sorted(follow[root]))]
        while stack:
            budget -= 1
            if budget < 0 or len(out) >= limit:
                return out
            q = next(stack[-1], None)
            if q is None:
                stack.pop()
                on.discard(path.pop())
            elif q == root:
                if tuple(path) not in seen:
                    seen.add(tuple(path))
                    out.append(MeanCycle(best.value, tuple(path)))
            elif q > root and q not in on and q in follow:
                path.append(q)
                on.add(q)
                stack.append(iter(sorted(follow[q])))
    return out


def _from_smallest(states) -> tuple:
    i = states.index(min(states))
    return tuple(states[i:] + states[:i])


def largest_mean_cycle(source, target, weight, n_states: int) -> MeanCycle | None:
    """The cycle of largest average weight (:func:`smallest_mean_cycle` of the negated
    weights), or None when the graph has no cycle."""
    c = smallest_mean_cycle(source, target, -np.asarray(weight, float), n_states)
    return None if c is None else MeanCycle(-c.value, c.states)
