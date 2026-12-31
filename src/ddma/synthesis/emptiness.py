"""Is there an accepting run? Emptiness of a finite graph with an acceptance condition.

A graph with numbered states and edges, acceptance sets on the edges and an
:class:`~ddma.core.Acceptance` condition over them (Emerson-Lei: any Boolean combination of
``Inf`` and ``Fin``) has an accepting run from a state iff that state reaches a cycle whose edges
satisfy the condition [standard; for Büchi acceptance Alur and Dill 1994 (`alur1994theory`),
proof of Thm. 4.16]. The condition is put in disjunctive form. For each part, the edges it
visits finitely often only are taken out, and a strongly connected part of what remains must
hold an edge of every set that is visited infinitely often. The time is linear in the graph for
each part of the disjunctive form; the number of parts can be exponential in the condition.

This is a question about *some* run (verification). Questions with an opponent are games
(:mod:`ddma.synthesis.games`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..core.goal.automata import Acceptance

__all__ = ["Lasso", "accepting_lasso", "accepting_states"]


@dataclass(frozen=True)
class Lasso:
    """A run that ends in a cycle repeated for ever: ``prefix`` and ``cycle`` are edge numbers
    (the prefix may be empty, the cycle is not); ``start`` is its first state."""

    start: int
    prefix: tuple
    cycle: tuple

    def edges(self, n: int) -> list:
        """The first ``n`` edges of the run."""
        out = list(self.prefix[:n])
        while len(out) < n:
            out.extend(self.cycle[: n - len(out)])
        return out


def _parts(acc: Acceptance) -> list:
    """Disjunctive form: pairs ``(inf, fin)`` of frozensets of acceptance sets."""
    if acc.op == "t":
        return [(frozenset(), frozenset())]
    if acc.op == "f":
        return []
    if acc.negated:
        raise ValueError("conditions on complemented sets (Inf(!x), Fin(!x)) are not supported")
    if acc.op == "Inf":
        return [(frozenset({acc.set}), frozenset())]
    if acc.op == "Fin":
        return [(frozenset(), frozenset({acc.set}))]
    a, b = (_parts(x) for x in acc.args)
    both = a + b if acc.op == "or" else [(i | k, f | g) for i, f in a for k, g in b]
    keep = []
    for inf, fin in dict.fromkeys(both):
        if not inf & fin:
            keep.append((inf, fin))
    # a part that asks for more than another one adds nothing
    return [
        p for p in keep if not any(q != p and q[0] <= p[0] and q[1] <= p[1] for q in keep)
    ]  # fmt: skip


def _graph(n, src, dst, colours, acceptance):
    src = np.asarray(src, np.int64).ravel()
    dst = np.asarray(dst, np.int64).ravel()
    colours = np.asarray(colours, bool)
    if src.size != dst.size or colours.ndim != 2 or colours.shape[0] != src.size:
        raise ValueError("one source, one target and one row of acceptance sets per edge")
    if src.size and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError("edges must join states 0..n-1")
    if any(s >= colours.shape[1] for s in acceptance.sets()):
        raise ValueError("the condition uses an acceptance set without a column")
    return src, dst, colours


def _good_cores(n, src, dst, colours, acceptance):
    """Per part of the condition that some cycle satisfies: ``(inf, edges)`` with ``edges`` the
    mask of the edges inside the strongly connected parts where it does."""
    for inf, fin in _parts(acceptance):
        ok = ~colours[:, sorted(fin)].any(axis=1)
        g = coo_matrix((np.ones(int(ok.sum()), np.int8), (src[ok], dst[ok])), (n, n)).tocsr()
        count, comp = connected_components(g, directed=True, connection="strong")
        inside = ok & (comp[src] == comp[dst])
        good = np.zeros(count, bool)
        good[comp[src[inside]]] = True
        for s in inf:
            has = np.zeros(count, bool)
            has[comp[src[inside & colours[:, s]]]] = True
            good &= has
        if good.any():
            yield inf, inside & good[comp[src]]


def _closure(n, src, dst, mask):
    """States from which ``mask`` can be reached."""
    order = np.argsort(dst, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=n))])
    seen = mask.copy()
    todo = deque(np.flatnonzero(mask).tolist())
    while todo:
        s = todo.popleft()
        for p in src[order[ptr[s] : ptr[s + 1]]]:
            if not seen[p]:
                seen[p] = True
                todo.append(int(p))
    return seen


def accepting_states(n: int, src, dst, colours, acceptance: Acceptance) -> np.ndarray:
    """(n,) bool: the states from which some infinite run satisfies ``acceptance``.

    ``src``, ``dst``: the ends of each edge; ``colours``: (edges, sets) bool, the acceptance
    sets of each edge."""
    src, dst, colours = _graph(n, src, dst, colours, acceptance)
    core = np.zeros(n, bool)
    for _, edges in _good_cores(n, src, dst, colours, acceptance):
        core[src[edges]] = True
    return _closure(n, src, dst, core)


def _path(starts, goal, src, dst, out, allowed):
    """A shortest path (edge numbers) from one of ``starts`` over ``allowed`` edges until
    ``goal(edge)`` holds for its last edge, or None."""
    came = {int(s): None for s in starts}
    todo = deque(came)
    while todo:
        s = todo.popleft()
        for e in out(s):
            if not allowed[e]:
                continue
            t = int(dst[e])
            if goal(e):
                path = [int(e)]
                while came[s] is not None:
                    path.append(came[s])
                    s = int(src[came[s]])
                return path[::-1]
            if t not in came:
                came[t] = int(e)
                todo.append(t)
    return None


def accepting_lasso(
    n: int, src, dst, colours, acceptance: Acceptance, initial
) -> Lasso | None:  # fmt: skip
    """A run from one of the states ``initial`` that satisfies ``acceptance``, as a
    :class:`Lasso`, or None when there is none (arguments as in :func:`accepting_states`)."""
    src, dst, colours = _graph(n, src, dst, colours, acceptance)
    initial = [int(s) for s in np.atleast_1d(np.asarray(initial, np.int64))]
    order = np.argsort(src, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])

    def out(s):
        return order[ptr[s] : ptr[s + 1]]

    every = np.ones(src.size, bool)
    best = None
    for inf, edges in _good_cores(n, src, dst, colours, acceptance):
        core = np.zeros(n, bool)
        core[src[edges]] = True
        at = [s for s in initial if core[s]]
        if at:
            prefix, here = [], at[0]
        else:
            prefix = _path(initial, lambda e, core=core: core[dst[e]], src, dst, out, every)
            if prefix is None:
                continue
            here = int(dst[prefix[-1]])
        start, cycle, now = here, [], here
        for s in sorted(inf):
            if any(colours[e, s] for e in cycle):
                continue
            step = _path([now], lambda e, s=s: colours[e, s], src, dst, out, edges)
            cycle += step
            now = int(dst[step[-1]])
        if now != start or not cycle:
            cycle += _path([now], lambda e, start=start: dst[e] == start, src, dst, out, edges)
        first = int(src[prefix[0]]) if prefix else start
        found = Lasso(first, tuple(prefix), tuple(cycle))
        if best is None or len(prefix) + len(cycle) < len(best.prefix) + len(best.cycle):
            best = found
    return best
