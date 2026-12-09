"""Tests of ddma.games (Emerson-Lei games) and ddma.omega_synthesis (product with automata)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.core import Acceptance, Box, read_hoa
from ddma.games import Arena, attractor, solve_emerson_lei, zielonka_tree
from ddma.omega_synthesis import product_game, synthesize_omega

ROOT = Path(__file__).resolve().parents[1]


def Inf(i):
    return Acceptance("Inf", set=i)


def Fin(i):
    return Acceptance("Fin", set=i)


def And(a, b):
    return Acceptance("and", (a, b))


def Or(a, b):
    return Acceptance("or", (a, b))


CONDITIONS = {
    "buchi": Inf(0),
    "co_buchi": Fin(0),
    "rabin1": And(Fin(0), Inf(1)),
    "rabin2": Or(And(Fin(0), Inf(1)), And(Fin(2), Inf(3))),
    "parity": Or(Inf(0), And(Fin(1), Inf(2))),
    "gen_buchi": And(Inf(0), Inf(1)),
    "streett": And(Or(Fin(0), Inf(1)), Or(Fin(2), Inf(3))),
}


# ----------------------------------------------------------------------------- brute force


def _cycle_sets(arena, edges):
    """Colour masks of all strongly connected edge sets among ``edges``."""
    out = set()
    for r in range(1, len(edges) + 1):
        for sub in itertools.combinations(edges, r):
            srcs = {int(arena.src[e]) for e in sub}
            dsts = {int(arena.dst[e]) for e in sub}
            if srcs != srcs | dsts:
                continue
            g, rg = {}, {}
            for e in sub:
                g.setdefault(int(arena.src[e]), set()).add(int(arena.dst[e]))
                rg.setdefault(int(arena.dst[e]), set()).add(int(arena.src[e]))
            start = next(iter(srcs))
            ok = True
            for graph in (g, rg):
                seen, st = {start}, [start]
                while st:
                    v = st.pop()
                    for w in graph.get(v, ()):
                        if w not in seen:
                            seen.add(w)
                            st.append(w)
                ok &= seen == srcs
            if ok:
                m = 0
                for e in sub:
                    m |= int(arena.colours[e])
                out.add(m)
    return out


def _wins(arena, acc, choice, v0, player):
    """Does ``player`` win from v0 with the positional ``choice`` (vertex -> edge)?"""
    edges = [
        e
        for e in range(arena.n_edges)
        if arena.owner[arena.src[e]] != player or choice.get(int(arena.src[e])) == e
    ]
    adj = {}
    for e in edges:
        adj.setdefault(int(arena.src[e]), []).append(e)
    reach, st = {v0}, [v0]
    while st:
        v = st.pop()
        if v not in adj:
            if arena.owner[v] == player:
                return False
            continue
        for e in adj[v]:
            w = int(arena.dst[e])
            if w not in reach:
                reach.add(w)
                st.append(w)
    sub = [e for e in edges if int(arena.src[e]) in reach]
    for m in _cycle_sets(arena, sub):
        won0 = acc.accepts({i for i in range(8) if m >> i & 1})
        if won0 != (player == 0):
            return False
    return True


def _positional_winners(arena, acc, v, player):
    mine = [u for u in range(arena.n_vertices) if arena.owner[u] == player]
    opts = [[e for e in range(arena.n_edges) if arena.src[e] == u] or [None] for u in mine]
    return any(
        _wins(arena, acc, {u: e for u, e in zip(mine, c) if e is not None}, v, player)
        for c in itertools.product(*opts)
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_solver_against_brute_force(seed):
    """Random arenas (<= 5 vertices, <= 8 edges): every vertex where a player has a
    positional winning strategy is in that player's region; the regions partition the
    vertices; the returned positional strategies win from every vertex of their region."""
    rng = np.random.default_rng(seed)
    for trial in range(70):
        name = list(CONDITIONS)[trial % len(CONDITIONS)]
        acc = CONDITIONS[name]
        k = max(acc.sets()) + 1
        n = int(rng.integers(2, 6))
        owner = rng.integers(0, 2, n)
        src, dst, col = [], [], []
        for v in range(n):
            for _ in range(int(rng.integers(0 if rng.random() < 0.1 else 1, 3))):
                src.append(v)
                dst.append(int(rng.integers(0, n)))
                col.append(int(rng.integers(0, 2**k)) if rng.random() < 0.6 else 0)
        src, dst, col = src[:8], dst[:8], col[:8]
        ar = Arena(owner, src, dst, col)
        sol = solve_emerson_lei(ar, acc)
        assert np.all(sol.win0 ^ sol.win1), name
        for v in range(n):
            if _positional_winners(ar, acc, v, 0):
                assert sol.win0[v], (name, trial, v)
            if _positional_winners(ar, acc, v, 1):
                assert sol.win1[v], (name, trial, v)
            for p, strat, win in ((0, sol.strategy, sol.win0), (1, sol.strategy1, sol.win1)):
                if strat is not None and win[v]:
                    ch = {u: int(strat[u]) for u in range(n) if owner[u] == p and strat[u] >= 0}
                    assert _wins(ar, acc, ch, v, p), (name, trial, v, p)


def test_positional_strategies_by_condition():
    """Rabin, parity, Büchi: positional for the controller; generalized Büchi: not
    (`dziembowski1997memory`); Streett: positional for the environment only."""
    ar = Arena([0, 1], [0, 0, 1], [0, 1, 0], [1, 2, 0])
    for name in ("buchi", "co_buchi", "rabin1", "rabin2", "parity"):
        assert solve_emerson_lei(ar, CONDITIONS[name]).strategy is not None, name
    assert solve_emerson_lei(ar, CONDITIONS["gen_buchi"]).strategy is None
    s = solve_emerson_lei(ar, CONDITIONS["streett"])
    assert s.strategy1 is not None


def test_generalized_buchi_needs_memory():
    """Player 0 alternates between two self-loops with colours 0 and 1: wins GF0 & GF1 with
    memory only; the solver gives the region and refuses a positional strategy."""
    # vertex 0 (player 0): edge to 1 (colour 0) or 2 (colour 1); 1, 2 return to 0
    ar = Arena([0, 1, 1], [0, 0, 1, 2], [1, 2, 0, 0], [1, 2, 0, 0])
    sol = solve_emerson_lei(ar, CONDITIONS["gen_buchi"])
    assert sol.win0.all() and sol.strategy is None


def test_zielonka_tree_rabin_shape():
    """Fin(0) & Inf(1): root {0,1} won by 1, child {1} won by 0, its child {} won by 1."""
    t = zielonka_tree(CONDITIONS["rabin1"])
    assert (t.colours, t.winner) == (0b11, 1)
    assert [(c.colours, c.winner) for c in t.children] == [(0b10, 0)]
    assert [(c.colours, c.winner) for c in t.children[0].children] == [(0, 1)]


def test_attractor_and_blocked_vertices():
    """Player 0 can force 0 -> 2; player 1 at 1 can avoid 2 by looping; a blocked player-0
    vertex loses for player 0."""
    ar = Arena([0, 1, 0, 0], [0, 0, 1, 1, 2], [1, 2, 1, 2, 2], [0, 0, 0, 0, 0])
    attr, choice = attractor(
        ar, 0, np.ones(4, bool), np.ones(5, bool), np.array([0, 0, 1, 0], bool)
    )
    assert attr.tolist() == [True, False, True, False]
    assert choice[0] == 1
    sol = solve_emerson_lei(ar, Acceptance("t"))
    assert sol.win1[3] and sol.win0[:3].all()


# ----------------------------------------------------------------------------- product


class _LineAbstraction:
    """Cells 0..4 of [0, 5]; input 0 moves left, 1 right (clamped), 2 stays but the
    environment may also move it one right."""

    def __init__(self):
        self.X = RectangularPartition.uniform(np.zeros(1), np.full(1, 5.0), [5])
        self.enabled = np.ones((5, 3), bool)

    def successor_cells(self, q, p):
        if p == 0:
            return np.array([max(q - 1, 0)])
        if p == 1:
            return np.array([min(q + 1, 4)])
        return np.unique([q, min(q + 1, 4)])


def _buchi_hoa(ap):
    return (
        f'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 1 "{ap}"\n--BODY--\n'
        "State: 0\n[0] 0 {0}\n[!0] 0\n--END--\n"
    )


def test_product_buchi_on_states_and_inputs():
    """GF at_left is winning everywhere (move left); GF stay with the environment pushing
    right is winning too; a cell only partly in the goal set does not count."""
    a = _LineAbstraction()
    goal = {"g": Box(np.zeros(1), np.full(1, 1.0))}
    c = synthesize_omega(a, read_hoa(_buchi_hoa("g")), goal)
    assert c.winning_cells().all()
    assert c.input[1, 0] == 0  # move left towards the goal cell
    c2 = synthesize_omega(a, read_hoa(_buchi_hoa("st")), {}, {"st": [False, False, True]})
    assert c2.winning_cells().all()
    # goal [0, 0.5] lies only partly in cell 0: never certainly visited
    half = {"g": Box(np.zeros(1), np.full(1, 0.5))}
    c3 = synthesize_omega(a, read_hoa(_buchi_hoa("g")), half)
    assert not c3.winning_cells().any()


def test_product_rabin_fg():
    """FG right_end (Fin on leaving cell 4): reachable and keepable with input 1."""
    hoa = (
        'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 1 Fin(0)\nAP: 1 "r"\n--BODY--\n'
        "State: 0\n[0] 0\n[!0] 0 {0}\n--END--\n"
    )
    a = _LineAbstraction()
    c = synthesize_omega(a, read_hoa(hoa), {"r": Box(np.full(1, 4.0), np.full(1, 5.0))})
    assert c.winning_cells().all()
    assert c.input[4, 0] in (1, 2)


def test_product_refuses_bad_input():
    a = _LineAbstraction()
    with pytest.raises(ValueError, match="no labels"):
        product_game(a, read_hoa(_buchi_hoa("g")), None, {})
    nondet = (
        'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 1 "g"\n--BODY--\n'
        "State: 0\n[t] 0\n[t] 1\nState: 1\n[t] 1 {0}\n--END--\n"
    )
    with pytest.raises(ValueError, match="deterministic"):
        synthesize_omega(a, read_hoa(nondet), {"g": Box(np.zeros(1), np.ones(1))})


def test_blocked_letter_loses():
    """An automaton without an edge for 'g' (safety G !g): the controller must avoid g."""
    hoa = (
        'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 0 t\nAP: 1 "g"\n--BODY--\n'
        "State: 0\n[!0] 0\n--END--\n"
    )
    a = _LineAbstraction()
    c = synthesize_omega(a, read_hoa(hoa), {"g": Box(np.full(1, 4.0), np.full(1, 5.0))})
    # cell 4 lies in g; the closed cell 3 = [3, 4] touches g, so the environment may claim
    # g there (conservative labels); from cell 2 only input 0 avoids cell 3 for sure
    assert c.winning_cells().tolist() == [True, True, True, False, False]
    assert c.input[2, 0] == 0


# ----------------------------------------------------------------------------- traffic automaton


@pytest.fixture(scope="module")
def traffic():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import hscc2015_coogan_synthesis as m
    finally:
        sys.path.remove(str(ROOT / "reproductions"))
    return m


def test_traffic_hoa_file_is_current(traffic):
    assert traffic.HOA_PATH.read_text() == traffic.traffic_automaton_hoa()
    a = traffic.traffic_automaton()
    assert a.n_states == 16 and a.is_deterministic() and a.is_complete()


def _formula_on_lasso(u, v):
    """GF ns1 & GF ns2 & FG q23 & G(h1 -> F l1) & G(h4 -> F l4) on the word u v^omega."""
    w = u + v

    def gf(a):
        return any(a in x for x in v)

    def resp(h, lo):
        in_v = any(lo in x for x in v)
        return all(h not in w[i] or in_v or any(lo in x for x in w[i:]) for i in range(len(w)))

    return (
        gf("ns1") and gf("ns2") and all("q23" in x for x in v)
        and resp("h1", "l1") and resp("h4", "l4")
    )  # fmt: skip


def _automaton_on_lasso(a, u, v):
    s = a.initial[0][0]
    for x in u:
        s = a.step(s, x)[0].dst[0]
    seen = {}
    cols = []
    i = 0
    while (s, i % len(v)) not in seen:
        seen[s, i % len(v)] = len(cols)
        e = a.step(s, v[i % len(v)])[0]
        cols.append(e.acc)
        s = e.dst[0]
        i += 1
    cyc = cols[seen[s, i % len(v)] :]
    inf = set().union(*cyc)
    return a.acceptance.accepts(inf)


def test_traffic_automaton_accepts_the_formula(traffic):
    """On 3,000 random lasso words (h and l never together, as for the sets of ddma),
    the automaton accepts exactly the words satisfying the formula (the Spot job in CI
    checks full language equivalence)."""
    a = traffic.traffic_automaton()
    rng = np.random.default_rng(0)
    agree = 0
    for _ in range(3000):

        def letter():
            x = {p for p in ("ns1", "ns2", "q23") if rng.random() < 0.7}
            for h, lo in (("h1", "l1"), ("h4", "l4")):
                r = rng.random()
                x |= {h} if r < 0.3 else ({lo} if r < 0.7 else set())
            return frozenset(x)

        u = [letter() for _ in range(int(rng.integers(0, 4)))]
        v = [letter() for _ in range(int(rng.integers(1, 5)))]
        assert _automaton_on_lasso(a, u, v) == _formula_on_lasso(u, v), (u, v)
        agree += _formula_on_lasso(u, v)
    assert agree > 50  # both outcomes occur


def test_traffic_coordinates_and_signs(traffic):
    """z = 1 stands for an infinite queue; the change of coordinates is a bijection; the
    model in z coordinates keeps the sign pattern of Prop. 3 (finite differences)."""
    x = np.array([[10, 20, 30, 40, 0, 5, 50, np.inf]])
    assert np.allclose(traffic.from_z(traffic.to_z(x))[:, :7], x[:, :7])
    assert np.isinf(traffic.from_z(traffic.to_z(x))[0, 7])
    rng = np.random.default_rng(1)
    X = traffic.domain()
    z = X.lo + rng.uniform(0, 1, (2000, 8)) * (X.hi - X.lo) * 0.999
    m = traffic.MODES[rng.integers(0, 4, 2000)]
    S = traffic.signs()
    for k in range(8):
        e = np.zeros(8)
        e[k] = 1e-7
        J = (
            traffic.traffic_G(z + e, m, np.zeros((2000, 8)))
            - traffic.traffic_G(z - e, m, np.zeros((2000, 8)))
        ) / 2e-7
        assert (J * S[:, k]).min() >= -1e-5


def test_traffic_x_not_invariant(traffic):
    """Box 2 (8 vehicles on links 5 and 6) adds 8 per step, at most c5 = 5 leave: link 5
    grows by at least 3 per step whatever the signals do (why ddma extends links 5-8)."""
    x = np.zeros((1, 8))
    w = traffic.disturbance()[1][1][None]
    for _ in range(20):
        best = min(traffic.traffic_F(x, traffic.MODES[p][None], w)[0, 4] for p in range(4))
        assert best >= x[0, 4] + 3 - 1e-9
        x = traffic.traffic_F(x, traffic.MODES[0][None], w)
    assert x[0, 4] > 40
