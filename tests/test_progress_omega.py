"""Progress facts in the product game with an automaton (R-0062): the game is solved for
"the automaton accepts, or some fact is broken" (after sun2014efficient, Sec. III-C), the
facts entering as Fin conditions on new colours of the controller edges."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from test_progress import explicit, fact

from ddma.core import (
    Box,
    ProgressFact,
    affine_increment_bound,
    progress_from_increment_bound,
    read_hoa,
)
from ddma.core.labels import CellLabels
from ddma.methods.symbolic import build_box_abstraction
from ddma.synthesis.games import solve_emerson_lei
from ddma.synthesis.omega import product_game, synthesize_omega

EVENTUALLY = (  # F t: state 0 waits for t, state 1 has seen it (accepting for ever)
    'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 1 "t"\n--BODY--\n'
    "State: 0\n[!0] 0\n[0] 1 {0}\nState: 1\n[t] 1 {0}\n--END--\n"
)
ALWAYS_EVENTUALLY = (  # G F t
    'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 1 "t"\n--BODY--\n'
    "State: 0\n[0] 0 {0}\n[!0] 0\n--END--\n"
)
GEN_BUCHI = (  # G F a & G F b: needs memory beyond the automaton
    'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 2 Inf(0) & Inf(1)\nAP: 2 "a" "b"\n--BODY--\n'
    "State: 0\n[0&1] 0 {0 1}\n[0&!1] 0 {0}\n[!0&1] 0 {1}\n[!0&!1] 0\n--END--\n"
)


def _labels(mask, name="t"):
    """Exact cell labels for a finite system without geometry."""
    m = np.asarray(mask, bool)[:, None]
    return CellLabels((name,), m, ~m)


def _solve(T, mask, hoa, facts=()):
    game = product_game(T, read_hoa(hoa), _labels(mask), {}, progress=facts)
    sol = solve_emerson_lei(game.arena, game.acceptance)
    n = game.n_cells * game.n_aut
    win = sol.win0[:n].reshape(game.n_cells, game.n_aut)
    inp = np.full(n, -1, np.int64)
    ok = sol.strategy[:n] >= 0
    inp[ok] = (game.arena.dst[sol.strategy[:n][ok]] - game.off_label) % game.n_inputs
    return game, win, inp.reshape(game.n_cells, game.n_aut)


def test_ring_recurrence_needs_the_fact():
    """A ring 3 -> 2 -> 1 -> 0 -> 3 where every move in {1, 2, 3} may also stay put: G F 0
    is won nowhere without a fact and everywhere with "no run stays in {1, 2, 3}"."""
    succ = {(q, 0): [q - 1, q] for q in range(1, 4)}
    succ[0, 0] = [3]
    T = explicit(succ, 4, 1)
    goal = np.array([True, False, False, False])
    _, win, _ = _solve(T, goal, ALWAYS_EVENTUALLY)
    assert not win.any()
    f = fact({1, 2, 3}, {0}, 4, 1)
    game, win, inp = _solve(T, goal, ALWAYS_EVENTUALLY, [f])
    assert win.all() and (inp >= 0).all()
    assert game.progress == (f,) and game.fact_colours == (1,)
    assert str(game.acceptance) == "Inf(0) | Fin(1)"
    # a fact on {1, 2} only leaves the loop at 3
    _, win, _ = _solve(T, goal, ALWAYS_EVENTUALLY, [fact({1, 2}, {0}, 4, 1)])
    assert not win.any()


def _closed_loop_sound(T, game, win, inp, facts, accepting_aut_state):
    """Independent check of a winning strategy for F t under the facts: the closed loop
    (controller fixed, every successor) stays in the winning region, and every cycle that
    never reaches the target lies, in each strongly connected component of the waiting
    layer, inside G_j x V_j of one fact (so the fact forbids staying in it for ever)."""
    n_q, n_s = win.shape
    rows, cols = [], []
    for q in range(n_q):
        for s in range(n_s):
            if not win[q, s]:
                continue
            p = inp[q, s]
            assert p >= 0 and T.enabled_mask[q, p]
            for q2 in T.successors(q, p):
                # automaton state after reading the letter of q (exact labels here)
                s2 = accepting_aut_state if (s == accepting_aut_state or game.target[q]) else s
                assert win[q2, s2], "the closed loop leaves the winning region"
                if s == 0 and s2 == 0:
                    rows.append(q)
                    cols.append(q2)
    G = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_q, n_q))
    _, comp = connected_components(G, connection="strong")
    for c in np.unique(comp):
        members = np.flatnonzero(comp == c)
        inner = [(r, k) for r, k in zip(rows, cols) if comp[r] == c and comp[k] == c]
        if not inner:
            continue  # no cycle
        assert any(all(f.states[q] and f.inputs[inp[q, 0]] for q in members) for f in facts), (
            "a cycle that never reaches the target and breaks no fact"
        )


UNTIL = (  # !o U t, then anything: reach t without meeting o before
    'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 2 "t" "o"\n--BODY--\n'
    "State: 0\n[0&!1] 1 {0}\n[!0&!1] 0\nState: 1\n[t] 1 {0}\n--END--\n"
)


@pytest.mark.parametrize("seed", range(12))
def test_random_reach_under_facts_sound_and_contains_reach_avoid(seed):
    """Random systems with every pair enabled (so a won play never blocks and the game for
    F t is the reach game): (i) the strategy for F t under facts passes the independent
    closed-loop check; (ii) the game for !o U t wins every state the reach-avoid solver of
    R-0061 wins (its strategy is a winning one in the game); (iii) without facts both are
    the plain reach-avoid set. Observed: (ii) holds with equality (here and in
    test_random_reach_equals_game_many), which supports the completeness conjecture of
    R-0061 (evidence, not a proof). Containment needs every state to have an enabled input:
    the game asks for infinite plays."""
    rng = np.random.default_rng(seed)
    nq, npi = 25, 3
    succ = {}
    for q in range(nq):
        for p in range(npi):
            k = int(rng.integers(1, 4))
            loop = {q} if rng.random() < 0.5 else set()
            succ[q, p] = sorted(set(rng.integers(0, nq, k).tolist()) | loop)
    T = explicit(succ, nq, npi)
    target = rng.random(nq) < 0.15
    avoid = ~target & (rng.random(nq) < 0.1)
    facts = []
    for _ in range(int(rng.integers(1, 4))):
        s, v = rng.random(nq) < 0.5, rng.random(npi) < 0.6
        if s.any() and v.any():
            f = ProgressFact(s, v, "computed", True)
            if not T.progress_set(f, np.zeros(nq, bool))[0].any():
                facts.append(f)
    game, win, inp = _solve(T, target, EVENTUALLY, facts)
    game.target = target
    _closed_loop_sound(T, game, win, inp, facts, 1)

    m = np.stack([target, avoid], 1)
    lab = CellLabels(("t", "o"), m, ~m)
    for fs in ((), facts):
        g = product_game(T, read_hoa(UNTIL), lab, {}, progress=fs)
        sol = solve_emerson_lei(g.arena, g.acceptance)
        won = sol.win0[: nq * 2].reshape(nq, 2)[:, 0]
        r = T.reach_avoid(target, avoid, progress=fs).winning
        assert np.all(r <= won)
        if not np.array_equal(r, won):  # observed equal so far (see the docstring)
            warnings.warn(f"seed {seed}: counterexample to R-0061 completeness", stacklevel=1)


def test_random_reach_equals_game_many():
    """The comparison of the test above on 300 more random systems of random sizes."""
    strict = 0
    for seed in range(1000, 1300):
        rng = np.random.default_rng(seed)
        nq, npi = int(rng.integers(10, 40)), int(rng.integers(1, 4))
        succ = {
            (q, p): sorted(
                set(rng.integers(0, nq, int(rng.integers(1, 4))).tolist())
                | ({q} if rng.random() < 0.5 else set())
            )
            for q in range(nq)
            for p in range(npi)
        }
        T = explicit(succ, nq, npi)
        target = rng.random(nq) < 0.15
        avoid = ~target & (rng.random(nq) < 0.1)
        facts = []
        for _ in range(int(rng.integers(1, 5))):
            s, v = rng.random(nq) < 0.5, rng.random(npi) < 0.6
            if s.any() and v.any():
                f = ProgressFact(s, v, "computed", True)
                if not T.progress_set(f, np.zeros(nq, bool))[0].any():
                    facts.append(f)
        m = np.stack([target, avoid], 1)
        g = product_game(T, read_hoa(UNTIL), CellLabels(("t", "o"), m, ~m), {}, progress=facts)
        won = solve_emerson_lei(g.arena, g.acceptance).win0[: nq * 2].reshape(nq, 2)[:, 0]
        r = T.reach_avoid(target, avoid, progress=facts).winning
        assert np.all(r <= won), seed  # proved (R-0061 (b)); equality is the conjecture
        strict += not np.array_equal(r, won)
    if strict:  # 0 when this test was written: evidence for R-0061's completeness conjecture
        warnings.warn(f"{strict} counterexamples to R-0061 completeness", stacklevel=1)


def test_dead_target_is_won_by_reach_but_not_by_the_game():
    """The game asks for infinite plays: a target state without inputs wins reach-avoid but
    not F t (why containment needs every state to have an enabled input)."""
    T = explicit({(0, 0): [0, 1]}, 2, 1)
    target = np.array([False, True])
    f = fact({0}, {0}, 2, 1)
    assert T.reach_avoid(target, progress=[f]).winning.all()
    _, win, _ = _solve(T, target, EVENTUALLY, [f])
    assert not win.any()


def test_contradicted_fact_and_labels_are_refused():
    succ = {(0, 0): [0], (1, 0): [1], (1, 1): [0]}
    T = explicit(succ, 2, 2)
    with pytest.raises(ValueError, match="contradicts"):
        product_game(
            T, read_hoa(EVENTUALLY), _labels([True, False]), {}, progress=[fact({1}, {0}, 2, 2)]
        )
    with pytest.raises(ValueError, match="system has"):
        product_game(
            T, read_hoa(EVENTUALLY), _labels([True, False]), {}, progress=[fact({1}, {1}, 3, 2)]
        )
    a = _shuttle()
    f = ProgressFact(np.ones(a.n_states, bool), np.ones(a.n_inputs, bool), "computed", True)
    a.periodic = (0,)
    with pytest.raises(ValueError, match="periodic"):
        synthesize_omega(a, read_hoa(EVENTUALLY), {"t": Box([0.0], [1.0])}, progress=[f])
    a.periodic = ()
    many = (
        'HOA: v1\nStates: 1\nStart: 0\nAcceptance: 64 Inf(0)\nAP: 1 "t"\n--BODY--\n'
        "State: 0\n[0] 0 {0}\n[!0] 0\n--END--\n"
    )
    with pytest.raises(ValueError, match="no room"):
        synthesize_omega(a, read_hoa(many), {"t": Box([0.0], [1.0])}, progress=[f])
    with pytest.raises(ValueError, match="tracking controller"):
        synthesize_omega(
            a,
            read_hoa(EVENTUALLY),
            {"t": Box([0.0], [1.0])},
            labels=_labels(np.ones(a.n_states, bool)),
            progress=[f],
        )


def test_generalized_buchi_with_facts_still_needs_memory():
    """Fin disjuncts keep a Rabin or parity condition positional, not a generalized Büchi."""
    succ = {(q, 0): [q - 1, q] for q in range(1, 3)}
    succ[0, 0] = [2]
    T = explicit(succ, 3, 1)
    lab = CellLabels(
        ("a", "b"),
        np.array([[1, 0], [0, 1], [0, 0]], bool),
        np.array([[0, 1], [1, 0], [1, 1]], bool),
    )
    game = product_game(T, read_hoa(GEN_BUCHI), lab, {}, progress=[fact({1, 2}, {0}, 3, 1)])
    sol = solve_emerson_lei(game.arena, game.acceptance)
    assert sol.strategy is None and sol.win0[:3].all()


# ---------------------------------------------------------------- shuttle on a line
PATROL = (  # G F a & G F b as a deterministic Büchi automaton (memory: which end is next)
    'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 2 "a" "b"\n--BODY--\n'
    "State: 0\n[0] 1\n[!0] 0\nState: 1\n[1] 0 {0}\n[!1] 1\n--END--\n"
)
TAU, W = 0.3, 0.05


def _shuttle():
    """x+ = x + TAU u + w on [0, 10], u in {-1, 1}, |w| <= W, ten cells of width 1. Each
    step moves less than a cell, so every cell has a transition back to itself."""

    def box_image(lo, hi, u):
        return lo + TAU * u - W, hi + TAU * u + W

    return build_box_abstraction(box_image, Box([0.0], [10.0]), np.array([[-1.0], [1.0]]), (10,))


def test_shuttle_patrol_needs_progress_facts():
    """Patrol both ends (G F a & G F b, a: x <= 1, b: x >= 9) of a shuttle that moves at
    most 0.35 per step on 1-wide cells. The abstraction cannot see that the shuttle leaves a
    cell, so without facts the controller wins nowhere. The facts "u = 1 cannot be used for
    ever" (h = -x drops by TAU - W) and "u = -1 cannot be used for ever" (h = x), both
    computed from the exactly known dynamics, give every cell. Concrete closed loops visit
    both ends again and again."""
    a = _shuttle()
    aut = read_hoa(PATROL)
    sets = {"a": Box([0.0], [1.0]), "b": Box([9.0], [10.0])}
    every = np.ones(a.n_states, bool)
    up = np.array([False, True])
    down = ~up
    facts = [
        progress_from_increment_bound(
            a,
            every,
            up,
            affine_increment_bound([-1.0], [[1.0]], B=[[TAU]], extra_hi=W),
            TAU - W,
            certified=True,
            source="known dynamics",
        ),
        progress_from_increment_bound(
            a,
            every,
            down,
            affine_increment_bound([1.0], [[1.0]], B=[[TAU]], extra_hi=W),
            TAU - W,
            certified=True,
            source="known dynamics",
        ),
    ]
    assert not synthesize_omega(a, aut, sets).winning_cells().any()
    c = synthesize_omega(a, aut, sets, progress=facts)
    assert c.winning_cells().all() and c.winning.all()
    assert len(c.assumptions()) == 2 and all(x.certified for x in c.assumptions())

    rng = np.random.default_rng(3)
    for x0 in rng.uniform(0, 10, 10):
        x, s, visits = np.array([x0]), c.initial_state, 0
        for _ in range(2000):
            q = a.X.index_of(x[None])[0]
            assert c.winning[q, s]
            p = c.input[q, s]
            s2 = c.next_memory(s, x, p)
            visits += s == 1 and s2 == 0  # the accepting edge: both ends seen once more
            s = s2
            x = x + TAU * a.U.cell_boxes([p])[0][0] + rng.uniform(-W, W)
            assert 0.0 <= x[0] <= 10.0
        assert visits >= 10
