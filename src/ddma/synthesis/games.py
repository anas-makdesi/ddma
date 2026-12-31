"""Two-player games on finite graphs with Emerson-Lei (Muller) winning conditions.

A *game arena* is a finite directed graph whose vertices belong to player 0 (the
controller) or player 1 (the environment); every edge carries a set of *colours*
(acceptance sets, numbered ``0, ..., k-1``). A play is an infinite path; player 0 wins when
the set of colours seen infinitely often satisfies an Emerson-Lei condition, given as an
:class:`ddma.core.Acceptance` (the acceptance formulas of the HOA format, `babiak2015hanoi`:
Boolean combinations of ``Inf(i)`` and ``Fin(i)``). Büchi, co-Büchi, generalized Büchi,
Rabin, Streett and parity conditions are all of this form, so one solver covers them.

**Algorithm.** :func:`solve_emerson_lei` is the recursive algorithm of McNaughton and
Zielonka for Muller games, organised by the *Zielonka tree* of the condition (`zielonka1998`,
`dziembowski1997memory`, Def. 2; colours sit on edges here, which is the vertex-coloured
game on the arena with every edge subdivided by a vertex carrying its colours [elementary]):
the root is the set of all colours; the children of a node with
colour set C are the maximal subsets of C whose winner differs from the winner of C. At a
node won by player s, the algorithm repeatedly removes from the game the region where the
other player wins a subgame that avoids, for some child D, every edge with a colour outside
D (and everything the other player can force into it), until no child gives the other
player anything; player s wins the rest. Attractors (forced reachability) are computed with
predecessor counters in time linear in the number of edges (`gradel2002automata`, Ch. 2).

**Strategies.** The strategy the recursion builds for a player is positional where every
node of the tree won by that player has at most one child (for player 0:
`dziembowski1997memory`, Thms. 6 and 14, for one colour per vertex: the memory player 0
needs is the largest number of leaves of a subtree that keeps one child at every node won
by player 1 and all children at nodes won by player 0; one leaf means no memory; for sets
of colours on edges the positional case follows from the composition argument on the Games
docs page [elementary]). Rabin conditions, hence parity, Büchi and co-Büchi
conditions, have this shape (`dziembowski1997memory`, remark after Thm. 6). For other
conditions (for example generalized Büchi) :func:`solve_emerson_lei` still returns both
winning regions but no strategy for player 0 (``strategy is None``); put the memory into the
automaton first (a deterministic parity or Rabin automaton, e.g. from Spot).

Vertices without outgoing edges lose for their owner (a blocked controller has failed, a
blocked environment cannot answer); they are removed by an attractor before the recursion.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..core.goal.automata import Acceptance

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "Arena",
    "GameSolution",
    "ZielonkaNode",
    "attractor",
    "solve_emerson_lei",
    "zielonka_tree",
]


# ----------------------------------------------------------------------------- arena


@dataclass
class Arena:
    """A finite game arena with coloured edges.

    ``owner`` (n_v,) int8: 0 or 1 per vertex. ``src``, ``dst`` (n_e,) int: the edges.
    ``colours`` (n_e,) unsigned int: bit i set when the edge carries colour i (colours
    0-63 can be stored; :func:`solve_emerson_lei` handles conditions on up to 20 of them).
    Parallel edges are allowed (they may carry different colours)."""

    owner: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    colours: np.ndarray
    _out: tuple = field(default=None, repr=False)
    _in: tuple = field(default=None, repr=False)

    def __post_init__(self):
        self.owner = np.asarray(self.owner, np.int8).reshape(-1)
        self.src = np.asarray(self.src, np.int64).reshape(-1)
        self.dst = np.asarray(self.dst, np.int64).reshape(-1)
        self.colours = np.asarray(self.colours, np.uint64).reshape(-1)
        if not (self.src.size == self.dst.size == self.colours.size):
            raise ValueError("src, dst and colours need one entry per edge")
        if not np.isin(self.owner, (0, 1)).all():
            raise ValueError("owner must be 0 or 1")
        n = self.owner.size
        if self.src.size and (
            min(self.src.min(), self.dst.min()) < 0 or max(self.src.max(), self.dst.max()) >= n
        ):
            raise ValueError("edge endpoint out of range")

    @property
    def n_vertices(self) -> int:
        """Number of vertices."""
        return int(self.owner.size)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return int(self.src.size)

    def _csr(self, key):
        order = np.argsort(key, kind="stable")
        ptr = np.zeros(self.n_vertices + 1, np.int64)
        np.add.at(ptr, key + 1, 1)
        return np.cumsum(ptr), order

    def out_edges(self):
        """``(ptr, edge_ids)``: the out-edges of vertex v are ``edge_ids[ptr[v]:ptr[v+1]]``."""
        if self._out is None:
            self._out = self._csr(self.src)
        return self._out

    def in_edges(self):
        """``(ptr, edge_ids)``: the in-edges of vertex v are ``edge_ids[ptr[v]:ptr[v+1]]``."""
        if self._in is None:
            self._in = self._csr(self.dst)
        return self._in


def _gather(ptr, ids, vertices):
    """Concatenated edge ids of the CSR rows ``vertices``."""
    if vertices.size == 0:
        return np.zeros(0, np.int64)
    starts, ends = ptr[vertices], ptr[vertices + 1]
    lens = ends - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return ids[np.arange(total) + offs]


def attractor(arena: Arena, player: int, vmask, emask, target_v, target_e=None):
    """Attractor of ``player`` in the subgame (vertices ``vmask``, edges ``emask``; every
    edge in ``emask`` must join two vertices of ``vmask``) to the target vertices
    ``target_v`` and target edges ``target_e`` (taking a target edge counts as reaching the
    target): the vertices from which ``player`` can force the play into the target
    (`gradel2002automata`, Ch. 2).

    Returns ``(attr, choice)``: ``attr`` the vertex mask (it contains the target vertices of
    the subgame), ``choice`` (n_v,) int64: for a vertex of ``player`` in ``attr`` outside
    the target, an edge that moves closer to the target (a target edge or an edge into a
    vertex attracted earlier); -1 elsewhere."""
    n = arena.n_vertices
    vmask = np.asarray(vmask, bool)
    emask = np.asarray(emask, bool)
    attr = np.asarray(target_v, bool) & vmask
    choice = np.full(n, -1, np.int64)
    # number of subgame out-edges not yet known to lead to the target, per vertex
    remaining = np.bincount(arena.src[emask], minlength=n).astype(np.int64)
    # an opponent vertex without subgame edges is attracted only if it is a target
    has_edges = remaining > 0
    in_ptr, in_ids = arena.in_edges()
    # edges that count as reaching the target by themselves
    frontier_edges = np.zeros(0, np.int64)
    if target_e is not None:
        frontier_edges = np.flatnonzero(np.asarray(target_e, bool) & emask)
    frontier = np.flatnonzero(attr)
    counted = np.zeros(arena.n_edges, bool)
    first = True
    while True:
        if first:
            first = False
            new_e = np.concatenate([frontier_edges, _gather(in_ptr, in_ids, frontier)])
            if frontier_edges.size:
                # a target edge can also enter a target vertex: list it once
                new_e = np.unique(new_e)
        else:
            # in-edges of distinct frontier vertices are disjoint: no repeats
            new_e = _gather(in_ptr, in_ids, frontier)
        new_e = new_e[emask[new_e] & ~counted[new_e]]
        counted[new_e] = True
        s = arena.src[new_e]
        keep = ~attr[s]
        new_e, s = new_e[keep], s[keep]
        if new_e.size == 0:
            break
        own = arena.owner[s] == player
        # player's vertices: one good edge suffices
        ps, pe = s[own], new_e[own]
        newly = np.zeros(n, bool)
        if ps.size:
            u, idx = np.unique(ps, return_index=True)
            choice[u] = pe[idx]
            newly[u] = True
        # opponent's vertices: every subgame edge must be good
        os_ = s[~own]
        if os_.size:
            remaining -= np.bincount(os_, minlength=n)
            newly |= (remaining <= 0) & has_edges & vmask & ~attr & (arena.owner != player)
        newly &= ~attr
        if not newly.any():
            break
        attr |= newly
        frontier = np.flatnonzero(newly)
    return attr, choice


# ----------------------------------------------------------------------------- Zielonka tree


@dataclass
class ZielonkaNode:
    """A node of the Zielonka tree: ``colours`` (bit mask), ``winner`` (0 or 1: who wins a
    play whose infinitely-often colours are exactly ``colours``) and ``children``."""

    colours: int
    winner: int
    children: list


def _accepts(acc: Acceptance, mask: int) -> bool:
    return acc.accepts({i for i in range(64) if mask >> i & 1})


def zielonka_tree(acc: Acceptance, colours: int | None = None) -> ZielonkaNode:
    """The Zielonka tree of the Emerson-Lei condition ``acc`` over the colour set
    ``colours`` (bit mask; default: the sets ``acc`` uses). Children of a node with colour
    set C: the maximal subsets of C whose winner differs from C's (`dziembowski1997memory`,
    Def. 2). Enumerates subsets: up to 20 colours."""
    if colours is None:
        colours = 0
        for i in acc.sets():
            colours |= 1 << i
    bits = [i for i in range(64) if colours >> i & 1]
    if len(bits) > 20:
        raise ValueError("more than 20 colours: the Zielonka tree is not enumerated")
    cache: dict[int, ZielonkaNode] = {}

    def build(c: int) -> ZielonkaNode:
        if c in cache:
            return cache[c]
        w = 0 if _accepts(acc, c) else 1
        cb = [i for i in bits if c >> i & 1]
        found: list[int] = []
        for r in range(len(cb) - 1, -1, -1):
            for sub in itertools.combinations(cb, r):
                m = sum(1 << i for i in sub)
                if any(m & f == m for f in found):
                    continue
                if (0 if _accepts(acc, m) else 1) != w:
                    found.append(m)
        node = ZielonkaNode(c, w, [build(m) for m in found])
        cache[c] = node
        return node

    return build(colours)


def _positional_for(node: ZielonkaNode, player: int) -> bool:
    """Whether every node won by ``player`` has at most one child (then the strategies the
    recursion builds for ``player`` are positional)."""
    if node.winner == player and len(node.children) > 1:
        return False
    return all(_positional_for(c, player) for c in node.children)


# ----------------------------------------------------------------------------- solver


@dataclass
class GameSolution:
    """Result of :func:`solve_emerson_lei`. ``win0``, ``win1``: vertex masks of the winning
    regions (a partition of the vertices). ``strategy`` (n_v,) int64: for every vertex of
    player 0 in ``win0``, an edge id of a positional winning strategy (-1 elsewhere); None
    when the condition needs memory for player 0 (see the module docstring).
    ``strategy1``: the same for player 1 on ``win1``, None when player 1 needs memory."""

    win0: np.ndarray
    win1: np.ndarray
    strategy: np.ndarray | None
    strategy1: np.ndarray | None
    tree: ZielonkaNode


def solve_emerson_lei(arena: Arena, acc: Acceptance, backend: str = "auto") -> GameSolution:
    """Winning regions of the game on ``arena`` where player 0 wins a play iff the set of
    colours its edges carry infinitely often satisfies ``acc`` (Emerson-Lei condition;
    negated sets ``Inf(!i)`` are refused). Recursive algorithm of McNaughton and Zielonka
    over the Zielonka tree (`zielonka1998`; see the module docstring), with positional
    strategies as described there.

    ``backend``: "auto" (compiled kernel ``ddma._core`` if installed, else NumPy), "cpp" or
    "numpy". Both return the same regions and the same strategy edges (the C++ code makes
    every choice in the order of the NumPy reference)."""
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    if backend == "cpp" and _core is None:
        raise RuntimeError("compiled kernel ddma._core is not installed")
    if _uses_negation(acc):
        raise ValueError("acceptance conditions on complemented sets are not supported")
    used = 0
    for i in acc.sets():
        used |= 1 << i
    tree = zielonka_tree(acc, used)
    small = max(arena.n_vertices, arena.n_edges) < 2**31 - 1  # the kernel's 32-bit ids
    if backend == "cpp" and not small:
        raise ValueError("the compiled solver takes fewer than 2^31 - 1 vertices and edges")
    if backend != "numpy" and _core is not None and small:
        return _solve_cpp(arena, used, tree)
    n = arena.n_vertices
    vmask = np.ones(n, bool)
    emask = np.ones(arena.n_edges, bool)
    strat = [np.full(n, -1, np.int64), np.full(n, -1, np.int64)]
    win = [np.zeros(n, bool), np.zeros(n, bool)]
    # blocked vertices lose for their owner
    deg = np.bincount(arena.src, minlength=n)
    for p in (0, 1):
        dead = (deg == 0) & (arena.owner == p)
        if dead.any():
            a, ch = attractor(arena, 1 - p, vmask, emask, dead)
            _merge(strat[1 - p], ch, a)
            win[1 - p] |= a
            vmask &= ~a
            emask &= vmask[arena.src] & vmask[arena.dst]
            deg = np.bincount(arena.src[emask], minlength=n)
    colours = arena.colours & np.uint64(used)
    w0, w1 = _solve(arena, colours, vmask, emask, tree, strat)
    win[0] |= w0
    win[1] |= w1
    s0 = np.where(win[0] & (arena.owner == 0), strat[0], -1) if _positional_for(tree, 0) else None
    s1 = np.where(win[1] & (arena.owner == 1), strat[1], -1) if _positional_for(tree, 1) else None
    return GameSolution(win[0], win[1], s0, s1, tree)


def _flatten_tree(tree: ZielonkaNode):
    """Arrays (colours, winner, child_ptr, child_idx) of the tree, root first; shared
    subtrees (the tree is built with a cache) get one index."""
    index: dict[int, int] = {}
    nodes: list[ZielonkaNode] = []
    stack = [tree]
    while stack:
        nd = stack.pop()
        if id(nd) in index:
            continue
        index[id(nd)] = len(nodes)
        nodes.append(nd)
        stack.extend(reversed(nd.children))
    colours = np.array([nd.colours for nd in nodes], np.uint64)
    winner = np.array([nd.winner for nd in nodes], np.int8)
    child_idx = np.array([index[id(c)] for nd in nodes for c in nd.children], np.int64)
    child_ptr = np.concatenate([[0], np.cumsum([len(nd.children) for nd in nodes])]).astype(
        np.int64
    )
    return colours, winner, child_ptr, child_idx


def _compact_bits(x, bits):
    """Move bit ``bits[j]`` of ``x`` (uint64 array) to bit j; other bits are dropped."""
    out = np.zeros_like(x)
    for j, b in enumerate(bits):
        out |= ((x >> np.uint64(b)) & np.uint64(1)) << np.uint64(j)
    return out


def _solve_cpp(arena: Arena, used: int, tree: ZielonkaNode) -> GameSolution:
    colours, winner, child_ptr, child_idx = _flatten_tree(tree)
    edge_colours = arena.colours
    if used >> 32:  # the kernel stores 32 colour bits: renumber the used sets 0, 1, ...
        bits = [i for i in range(64) if used >> i & 1]
        edge_colours = _compact_bits(arena.colours, bits)
        colours = _compact_bits(colours, bits)
        used = (1 << len(bits)) - 1
    win, s0, s1, _build = _core.solve_emerson_lei(
        arena.owner, arena.src, arena.dst, edge_colours, used, colours, winner, child_ptr, child_idx
    )
    win0 = win == 0
    win1 = win == 1
    s0 = np.where(win0 & (arena.owner == 0), s0, -1) if _positional_for(tree, 0) else None
    s1 = np.where(win1 & (arena.owner == 1), s1, -1) if _positional_for(tree, 1) else None
    _LAST_CPP_BUILD_SECONDS[0] = _build
    return GameSolution(win0, win1, s0, s1, tree)


_LAST_CPP_BUILD_SECONDS = [0.0]  # benchmarks: arena-row building time of the last C++ solve


def _uses_negation(acc: Acceptance) -> bool:
    if acc.op in ("Inf", "Fin"):
        return acc.negated
    return any(_uses_negation(a) for a in acc.args)


def _merge(target, choice, region):
    sel = region & (choice >= 0)
    target[sel] = choice[sel]


def _solve(arena, colours, vmask, emask, node, strat):
    """Winning regions (w0, w1) of the subgame (vmask, emask) whose edge colours lie in
    node.colours; writes strategy edges into strat[0], strat[1] on the regions it decides."""
    n = arena.n_vertices
    s = node.winner
    o = 1 - s
    vmask = vmask.copy()
    emask = emask.copy()
    w_other = np.zeros(n, bool)
    if not vmask.any():
        return np.zeros(n, bool), np.zeros(n, bool)
    if not node.children:
        _any_edge(arena, vmask, emask, s, strat[s])
        out = [None, None]
        out[s], out[o] = vmask, w_other
        return out[0], out[1]
    while True:
        progress = False
        last = []
        for child in node.children:
            bad_e = emask & ((colours & ~np.uint64(child.colours)) != 0)
            t, ch_t = attractor(arena, s, vmask, emask, np.zeros(n, bool), bad_e)
            sub_v = vmask & ~t
            sub_e = emask & ~bad_e & sub_v[arena.src] & sub_v[arena.dst]
            sub_strat = [strat[0].copy(), strat[1].copy()]
            r = _solve(arena, colours, sub_v, sub_e, child, sub_strat)
            if r[o].any():
                b, ch_b = attractor(arena, o, vmask, emask, r[o])
                _merge(strat[o], sub_strat[o], r[o])
                _merge(strat[o], ch_b, b & ~r[o])
                w_other |= b
                vmask &= ~b
                emask &= vmask[arena.src] & vmask[arena.dst]
                progress = True
                break
            last.append((t, ch_t, sub_v, sub_strat))
        if not progress:
            break
        if not vmask.any():
            break
    if vmask.any():
        # player s wins the rest; with one child the strategy is positional:
        # attract to a colour outside the child, else play the subgame strategy
        t, ch_t, sub_v, sub_strat = last[0]
        _merge(strat[s], sub_strat[s], sub_v)
        _merge(strat[s], ch_t, t)
    out = [None, None]
    out[s], out[o] = vmask, w_other
    return out[0], out[1]


def _any_edge(arena, vmask, emask, player, target):
    """For each vertex of ``player`` in vmask, some subgame edge (a leaf of the tree: every
    play in the subgame is won by the leaf's winner)."""
    ids = np.flatnonzero(emask)
    s = arena.src[ids]
    sel = (arena.owner[s] == player) & vmask[s]
    u, idx = np.unique(s[sel], return_index=True)
    target[u] = ids[sel][idx]
