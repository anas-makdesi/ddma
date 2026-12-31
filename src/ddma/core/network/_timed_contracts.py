"""The checks of :mod:`ddma.core.network.contracts` for contracts with promises about whole signals
(:class:`~ddma.core.Promise`; theory register R-0239). Internal: use
:func:`~ddma.core.check_contracts` and its parts.

Both checks explore finitely many combinations of monitor states with boxes of values:

- **compatibility** of component :math:`i`: the monitors of the parts it hears, that of the
  outside, and that of its assumption run side by side. From every combination that can occur,
  whatever values the promises allow next, the assumption's monitor must accept what the coupling
  makes of them;
- **a component**: boxes of states, one list per combination of monitor states, closed under one
  step with every allowed received value (:func:`explore`).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping

import numpy as np

from ..geometry.sets import Box
from .promises import Promise, Region, as_promise

_TOL = 1e-12
#: combinations explored before a check gives up ("not decided")
MAX_STEPS = 200_000
MAX_BOXES = 20_000


# ----------------------------------------------------------------------------- compatibility


def _image(F: np.ndarray, R: Region) -> Region:
    """The range, coordinate by coordinate, of :math:`F v` for :math:`v` in ``R``. A side is open
    when a coordinate that is needed to reach it is open."""
    n = F.shape[0]
    lo, hi = np.zeros(n), np.zeros(n)
    lo_open, hi_open = np.zeros(n, bool), np.zeros(n, bool)
    for r, c in zip(*np.nonzero(F)):
        f, ends = F[r, c], ((R.lo[c], R.lo_open[c]), (R.hi[c], R.hi_open[c]))
        (a, a_open), (b, b_open) = ends if f > 0 else ends[::-1]
        lo[r] += f * a
        hi[r] += f * b
        lo_open[r] |= a_open
        hi_open[r] |= b_open
    return Region(lo, hi, lo_open, hi_open)


def _sum(parts) -> Region:
    first, *others = parts
    lo, hi, lo_open, hi_open = first.lo, first.hi, first.lo_open, first.hi_open
    for p in others:
        lo, hi = lo + p.lo, hi + p.hi
        lo_open, hi_open = lo_open | p.lo_open, hi_open | p.hi_open
    return Region(lo, hi, lo_open, hi_open)


def compatible(assumed: Promise, drivers, rng, samples: int, signals=()):
    """Whether every history that ``drivers`` can produce keeps the promise ``assumed``. A stacked
    promise is taken apart: each part of the assumption alone, with only the parts it hears.
    ``signals``: the promises of all parts and of the outside; when one of them allows only short
    histories, nothing after their end counts."""
    ends = [P for Q in signals for P in getattr(Q, "factors", (Q,))]
    horizon = min((P.longest() for P in ends), default=np.inf)
    pieces, row = [], 0
    for P in getattr(assumed, "factors", (assumed,)):
        heard = []
        for F, Q in drivers:
            col = 0
            for part in getattr(Q, "factors", (Q,)):
                block = np.asarray(F, dtype=float)[row : row + P.dim, col : col + part.dim]
                if np.any(block):
                    heard.append((block, part))
                col += part.dim
        pieces.append((P, heard))
        row += P.dim
    answers = [_compatible(P, heard, rng, samples, horizon) for P, heard in pieces]
    for verdict in (False, None):
        for ok, text in answers:
            if ok is verdict:
                return ok, text
    return True, None


def _compatible(assumed: Promise, drivers, rng, samples: int, horizon=np.inf):
    """:func:`compatible` for one part of the assumption.

    ``drivers``: pairs ``(F, promise)``; the received value is the sum of the :math:`F v`.
    Returns ``(True, None)`` when proven, ``(False, text)`` with a counterexample found, and
    ``(None, text)`` when neither."""
    if not drivers:  # nothing arrives: the received value is always 0
        zero = Box(np.zeros(assumed.dim), np.zeros(assumed.dim))
        drivers = [(np.eye(assumed.dim), Promise.always(zero))]
    moves = [
        {
            s: [(R, _image(np.asarray(F, dtype=float), R), t) for R, t in P.regions(s)]
            for s in range(P.n_states)
        }
        for F, P in drivers
    ]
    start = (assumed.initial, tuple(P.initial for _, P in drivers))
    parent, todo, steps, depth = {start: None}, [start], 0, {start: 0}
    for node in todo:  # in the order of the shortest history that leads there
        a, states = node
        if depth[node] >= horizon:
            break
        for choice in itertools.product(*(m[s] for m, s in zip(moves, states))):
            steps += 1
            if steps > MAX_STEPS:
                return None, f"more than {MAX_STEPS} combinations of promises to look at"
            received = _sum([c[1] for c in choice])
            next_states = tuple(c[2] for c in choice)
            where, kept = assumed.branches(a, received)
            if not kept:
                path = _path(parent, node) + [[c[0] for c in choice]]
                found = _witness(assumed, drivers, path, rng, samples)
                text = (
                    f"at step {len(path) - 1} it can receive values in {_text(received)}, not all "
                    f"allowed by the assumption ({assumed.text})"
                )
                if found is None:
                    return None, text
                return False, f"{text}; for example {found}"
            for b in {t for _, t in where}:
                new = (b, next_states)
                if new not in parent:
                    parent[new] = (node, [c[0] for c in choice])
                    depth[new] = depth[node] + 1
                    todo.append(new)
    return True, None


def _path(parent, node) -> list:
    out = []
    while parent[node] is not None:
        node, regions = parent[node]
        out.append(regions)
    return out[::-1]


def _witness(assumed, drivers, path, rng, samples):
    """A received history along ``path`` (regions per step and driver) that breaks ``assumed``."""
    state = np.full(samples, assumed.initial)
    history = []
    for regions in path:
        received = sum(
            R.sample(rng, samples) @ np.asarray(F).T for R, (F, _) in zip(regions, drivers)
        )
        history.append(received)
        before, state = state, assumed.read(state, received)
        bad = np.flatnonzero((before >= 0) & (state < 0))
        if bad.size:
            return f"it receives {[np.round(h[bad[0]], 6).tolist() for h in history]}"
    return None


def _text(R: Region) -> str:
    return " x ".join(f"[{a:.6g}, {b:.6g}]" for a, b in zip(R.lo, R.hi))


def draw(P: Promise, states, rng):
    """One allowed value of the signal for each monitor state in ``states`` (-1: ended), and the
    states after reading it (-1 when no value is allowed)."""
    S = np.asarray(states)
    values, after = np.zeros((S.size, P.dim)), np.full(S.size, -1)
    for s in np.unique(S[S >= 0]):
        rows, options = np.flatnonzero(S == s), P.regions(s)
        if not options:
            continue
        pick = rng.integers(0, len(options), size=rows.size)
        for j in np.unique(pick):
            mine = rows[pick == j]
            values[mine] = options[j][0].sample(rng, mine.size)
    after = P.read(S, values)
    return values, after


# -------------------------------------------------------------------------------- components


class _Undecided(Exception):
    pass


def explore(step, read, G: Promise, received, X0: Box, given, grow: bool) -> None:
    """Close lists of state boxes under one step (R-0239, item 3); return when no box is left to
    look at, raise :class:`_Undecided` with the reason otherwise.

    ``step(box, u_box, w_box)``: a box around the successors. ``read(box)``: the region of the read
    signal, and whether a part of that region is also a part of the box of states. ``received``: the
    promises on :math:`u` and :math:`w`. ``given``: per state of ``G`` a box to use as soon as it
    contains a reached box. ``grow``: widen boxes that keep coming back, more each time, so that
    the exploration of a contracting part ends."""
    Au, Aw = received
    kept: dict = {}
    visits: dict = {}
    todo = []

    def add(node, lo, hi):
        J = given.get(node[0])
        if J is not None and np.all(lo >= J.lo - _TOL) and np.all(hi <= J.hi + _TOL):
            lo, hi = J.lo, J.hi
        boxes = kept.setdefault(node, [])
        if any(np.all(lo >= a - _TOL) and np.all(hi <= b + _TOL) for a, b in boxes):
            return
        visits[node] = n = visits.get(node, 0) + 1
        if len(boxes) >= 8:
            a, b = np.min([c[0] for c in boxes], axis=0), np.max([c[1] for c in boxes], axis=0)
            if grow and n > 16:
                factor = 2.0 ** min(n - 16, 60)
                lo, hi = a - factor * np.maximum(a - lo, 0), b + factor * np.maximum(hi - b, 0)
            lo, hi = np.minimum(a, lo), np.maximum(b, hi)
            boxes.clear()
        boxes.append((lo, hi))
        todo.append((node, lo, hi))

    add((G.initial, Au.initial, Aw.initial), X0.lo, X0.hi)
    count = 0
    while todo:
        (g, a, b), lo, hi = todo.pop(0)
        if not any(lo is c[0] and hi is c[1] for c in kept[g, a, b]):
            continue  # replaced by a larger box
        z, same = read(Box(lo, hi))
        where, ok = G.branches(g, z)
        if not ok:
            raise _Undecided(
                f"the read signal can lie in {_text(z)} when the monitor of the guarantee is in "
                f"state {g}, which is not all allowed ({G.text})"
            )
        for part, g2 in where:
            B = part.box if same else Box(lo, hi)
            for (Ru, a2), (Rw, b2) in itertools.product(Au.regions(a), Aw.regions(b)):
                count += 1
                if count > MAX_BOXES:
                    raise _Undecided(f"more than {MAX_BOXES} boxes of states to look at")
                nlo, nhi = step(B, Ru.box, Rw.box)
                if not (np.all(np.isfinite(nlo)) or np.all(np.isfinite(nhi))) and grow:
                    raise _Undecided("the boxes of states grow without end")
                add((g2, a2, b2), np.asarray(nlo).reshape(-1), np.asarray(nhi).reshape(-1))


def _on_cycle(G: Promise) -> set:
    """The reachable states of the monitor that can come back to themselves."""
    states = G.reachable()
    at = {s: j for j, s in enumerate(states)}
    edges = np.array([(j, at[t]) for j, s in enumerate(states) for _, t in G.regions(s)])
    if not edges.size:
        return set()
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    graph = coo_array((np.ones(len(edges)), edges.T), shape=(len(states),) * 2)
    _, group = connected_components(graph.tocsr(), directed=True, connection="strong")
    size = np.bincount(group)
    loops = set(edges[edges[:, 0] == edges[:, 1], 0])
    return {s for j, s in enumerate(states) if size[group[j]] > 1 or j in loops}


def prove_component(step, read, G: Promise, received, X0: Box, invariant, reads: str):
    """``None`` when one of four ways of exploring proves the contract, else the reason why the
    first did not: with the user's boxes (else, when the state itself is read, the guard of every
    monitor state that has one guard only); with those of the states on cycles only; without them;
    and with growing boxes."""
    if isinstance(invariant, Mapping):
        given = {int(s): B for s, B in invariant.items()}
    elif invariant is not None:
        given = dict.fromkeys(G.reachable(), invariant)
    elif reads == "state":
        given = {s: G.guards_at(s)[0][0] for s in G.reachable() if len(G.guards_at(s)) == 1}
    else:
        given = {}
    cycles = _on_cycle(G)
    loops = {s: B for s, B in given.items() if s in cycles}
    reason = None
    for boxes, grow in ((given, False), (loops, False), (loops, True), ({}, True)):
        try:
            explore(step, read, G, received, X0, boxes, grow)
            return None
        except _Undecided as err:
            reason = reason or str(err)
    return reason


def break_component(comp, reads, G: Promise, received, X0: np.ndarray, rng):
    """Simulated runs from the states ``X0`` with allowed received values: the first violation
    ``(step, signal)`` of ``G``, or None."""
    xs, n = X0, len(X0)
    Au, Aw = received
    g, a, b = (np.full(n, P.initial) for P in (G, Au, Aw))
    for k in range(min(max(P.n_states for P in (G, Au, Aw)), 200) + 10):
        z = xs if reads == "state" else np.asarray(comp.output(xs), dtype=float).reshape(n, -1)
        before, g = g, G.read(g, z)
        bad = np.flatnonzero((before >= 0) & (g < 0))
        if bad.size:
            return k, np.round(z[bad[0]], 6).tolist()
        (u, a), (w, b) = draw(Au, a, rng), draw(Aw, b, rng)
        g = np.where((a < 0) | (b < 0), -1, g)
        if np.all(g < 0):
            break
        xs = np.asarray(comp.step(xs, u, w), dtype=float).reshape(n, -1)
    return None


def received_promises(U, W) -> tuple:
    """The assumption as two promises, on :math:`u` and on :math:`w`."""
    return as_promise(U), as_promise(W)
