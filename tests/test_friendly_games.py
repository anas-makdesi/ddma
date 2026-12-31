"""Win without blocking the others, finite games (ddma.synthesis.friendly_games)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ddma.core.goal.automata import Acceptance as Ac
from ddma.synthesis.emptiness import accepting_states
from ddma.synthesis.friendly_games import WitnessGame, solve_gr1, turn_based_game
from ddma.synthesis.games import Arena, solve_emerson_lei

ROOT = Path(__file__).resolve().parents[1]


def every(parts):
    out = Ac("t")
    for p in parts:
        out = Ac("and", (out, p))
    return out


def some(parts):
    out = Ac("f")
    for p in parts:
        out = Ac("or", (out, p))
    return out


def inf(i):
    return Ac("Inf", set=i)


def fin(i):
    return Ac("Fin", set=i)


def exact(g, A, G, free, lost, blocking):
    """The winning nodes by another way: the game "I name a move and a witness, the others follow
    it or not" with the condition "goal if promises, and all promises if they follow it from some
    step on" (an obliging game), solved by the Emerson-Lei solver."""
    n, m, na, ng = g.n, g.witness_move.size, len(A), len(G)
    rows = [set(g.any_next[g.any_ptr[k] : g.any_ptr[k + 1]]) for k in range(g.move_node.size)]
    T = free & ~lost
    while True:
        stay = np.zeros(n, bool)
        for q, row in zip(g.move_node, rows):
            stay[q] |= all(T[r] for r in row)
        if np.array_equal(stay & T, T):
            break
        T = stay & T
    left, won, bad = na + ng, n + m, n + m + 1
    edges = [(won, won, 1 << (left + 1))]
    for w in range(m):
        q = g.witness_node[w]
        if lost[q] or free[q]:
            continue
        seen = sum(1 << i for i in range(na) if A[i, q])
        seen += sum(1 << (na + i) for i in range(ng) if G[i, q])
        edges.append((q, n + w, seen))
        follow = set(g.witness_next[g.witness_ptr[w] : g.witness_ptr[w + 1]])
        for r in rows[g.witness_move[w]]:
            to = (bad if r in follow and not blocking else won) if T[r] else r
            edges.append((n + w, to, 0 if r in follow else 1 << left))
    src, dst, colour = map(list, zip(*edges))
    kept = every(inf(i) for i in range(na))
    goal = some([*(fin(i) for i in range(na)), every(inf(na + i) for i in range(ng))])
    if not blocking:
        goal = every([goal, some([inf(left), kept])])
    owner = np.r_[np.zeros(n), np.ones(m), 1, 0]
    arena = Arena(owner, src, dst, np.array(colour, np.uint64))
    return solve_emerson_lei(arena, some([goal, inf(left + 1)])).win0[:n], T


def controller_ok(s, A):
    """The closed loop has no run with all promises and without a goal, and no run that follows the
    witnesses and misses a promise or a goal."""
    g = s.game
    todo = [(q, 0) for q in np.flatnonzero(s.winning)]
    number = {k: i for i, k in enumerate(todo)}
    all_e, wit_e = [], []
    for q, a in todo:
        w, a2 = s.choose(q, a)
        k = g.witness_move[w]
        assert g.move_node[k] == q
        for nxt, ptr, i, out in (
            (g.any_next, g.any_ptr, k, all_e),
            (g.witness_next, g.witness_ptr, w, wit_e),
        ):
            for r in nxt[ptr[i] : ptr[i + 1]]:
                if s.free[r]:
                    assert out is all_e
                    continue
                if (r, a2) not in number:
                    number[r, a2] = len(todo)
                    todo.append((r, a2))
                out.append((number[q, a], number[r, a2], q))
    if not todo:
        return True
    sets, na = np.concatenate([A, s.guarantees]), len(A)
    missed = some(fin(na + i) for i in range(len(s.guarantees)))

    def possible(edges, acc):
        src, dst, q = np.array(edges).reshape(-1, 3).T
        return accepting_states(len(todo), src, dst, sets[:, q].T, acc).any()

    return not possible(all_e, every([missed, *(inf(i) for i in range(na))])) and not possible(
        wit_e, some([missed, *(fin(i) for i in range(na))])
    )


def random_game(rng, n):
    """Several next nodes per move and per witness, nodes without moves, moves without witness."""
    node, any_rows, move, wit_rows = [], [], [], []
    for q in range(n):
        for _ in range(rng.integers(1, 4) if rng.random() < 0.9 else 0):
            row = rng.choice(n, min(n, rng.integers(1, 4)), replace=False)
            node.append(q)
            any_rows.append(row)
            for _ in range(rng.integers(1, 3) if rng.random() < 0.9 else 0):
                move.append(len(node) - 1)
                wit_rows.append(rng.choice(row, rng.integers(1, len(row) + 1), replace=False))
    if not move:
        return random_game(rng, n)

    def flat(rows):
        return np.r_[0, np.cumsum([len(r) for r in rows])], np.concatenate(rows)

    return WitnessGame(n, node, *flat(any_rows), move, *flat(wit_rows))


@pytest.mark.parametrize("seed", range(3))
def test_equals_an_exact_solution_on_random_games(seed):
    rng, won = np.random.default_rng(seed), 0
    for k in range(120):
        n = int(rng.integers(3, 10))
        if k % 3:
            g = random_game(rng, n)
        else:
            out = [rng.choice(n, rng.integers(1, 4), replace=False) for _ in range(n)]
            g = turn_based_game(rng.random(n) < 0.5, out)
        na, ng = rng.integers(1, 3, 2)
        A, G = rng.random((na, n)) < 0.35, rng.random((ng, n)) < 0.35
        free, lost = rng.random(n) < 0.1 * (k % 2), rng.random(n) < 0.1 * (k % 2)
        for blocking in (False, True):
            s = solve_gr1(g, A, G, free=free, lost=lost, blocking=blocking)
            win, T = exact(g, A, G, free, lost, blocking)
            assert np.array_equal(s.winning, win) and np.array_equal(s.free, T)
            if not blocking:
                assert controller_ok(s, A)
                won += win.sum()
                h = solve_gr1(g, A, G, free=free, lost=lost, pairs="same")
                assert controller_ok(h, A) and not (h.winning & ~win).any()
    assert won > 50


@pytest.fixture(scope="module")
def script():
    path = ROOT / "reproductions" / "tacas2019_majumdar.py"
    spec = importlib.util.spec_from_file_location("tacas2019_majumdar", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ranks_of_figure_5(script):
    g, A, G = script.figure_5()
    s = solve_gr1(g, A, G)
    assert s.winning.tolist() == [True] * 8 + [False] * 2 and s.added == ()
    assert s.level[0, :8].tolist() == [2, 1, 1, 1, 1, 3, 2, 3]
    assert s.steps[0, 0, :8].tolist() == [1, 3, 2, 3, 1, 1, 2, 1]
    # the usual game is won everywhere: at q8, q9 by blocking
    assert solve_gr1(g, A, G, blocking=True).winning.all()


def test_ranks_of_figure_6(script):
    g, A, G = script.figure_6()
    s = solve_gr1(g, A, G)
    assert s.winning.all() and s.added == ()

    def ranks(a, b):
        return {q: (s.level[a, q], s.steps[a, b, q]) for q in np.flatnonzero(s.steps[a, b])}

    assert ranks(0, 0) == {
        0: (1, 4), 1: (1, 3), 2: (1, 2), 3: (1, 1), 4: (2, 1), 5: (1, 5),
        6: (1, 7), 7: (1, 6), 8: (1, 5), 9: (1, 6), 10: (1, 5),
    }  # fmt: skip
    assert ranks(0, 1) == {3: (1, 1), 4: (2, 1)}
    assert ranks(1, 0) == {
        0: (1, 4), 1: (1, 3), 2: (2, 2), 3: (2, 2), 4: (2, 1), 5: (1, 5),
        6: (1, 3), 7: (1, 2), 8: (1, 1), 9: (1, 2), 10: (1, 1),
    }  # fmt: skip
    assert ranks(1, 1) == {2: (2, 2), 3: (2, 2), 4: (2, 1), 8: (1, 1), 10: (1, 1)}


@pytest.mark.parametrize("size", [(3, 2), (5, 2), (3, 4)])
def test_maze(script, size):
    # Table 1: the usual strategy blocks the obstacle, the other one never does
    usual = script.row(*size, "walk", "3FP")
    assert usual["states"] and usual["blocked"]
    for variant in ("walk", "jump", "share"):
        r = script.row(*size, variant, "4FP")
        assert r["states"] and r["blocked"] == 0
        # not as printed: for (5, 2) the paper reports no result of the heuristic
        assert script.row(*size, variant, "heuristic")["blocked"] == 0
    # jumping over the robot does not make the promise impossible to break, sharing its cell does
    assert script.row(*size, "jump", "3FP")["blocked"]
    assert script.row(*size, "share", "3FP")["blocked"] == 0


def test_script_runs(script, capsys, monkeypatch):
    monkeypatch.setattr(script, "TABLE_1", {(3, 2): script.TABLE_1[3, 2]})
    script.main(full=True)
    assert "3/2 walk  | 3FP 13* (10)" in capsys.readouterr().out


def test_added_guarantee():
    # goal at node 0 is met by waiting there for ever, the promise (node 1) would be missed
    g = turn_based_game([True, True], [[0, 1], [0]])
    s = solve_gr1(g, [[False, True]], [[True, False]])
    assert s.added == (0,) and len(s.guarantees) == 2 and s.winning.all()
    assert s.choose(0, 0)[1] == 1  # then on to node 1
    assert solve_gr1(g, [[False, True]], [[True, False]], blocking=True).added == ()


def test_nothing_asked_and_nothing_possible():
    g = turn_based_game([True, False, True], [[1], [0, 1], []])
    s = solve_gr1(g, [], [])
    assert s.winning.tolist() == [True, True, False]  # node 2 has no move
    with pytest.raises(ValueError, match="not won"):
        s.choose(2)
    stuck = WitnessGame(2, [0], [0, 1], [0], [], [0], [])  # a move without a witness
    assert not solve_gr1(stuck, [], []).winning.any()


def test_refusals():
    with pytest.raises(ValueError, match="one list"):
        turn_based_game([True], [])
    with pytest.raises(ValueError, match="part of any_next"):
        WitnessGame(2, [0], [0, 1], [0], [0], [0, 1], [1])
    with pytest.raises(ValueError, match="at least one node"):
        WitnessGame(2, [0], [0, 0], [], [], [0], [])
    with pytest.raises(ValueError, match="nodes must be"):
        WitnessGame(2, [0], [0, 1], [2], [], [0], [])
    with pytest.raises(ValueError, match="move_node"):
        WitnessGame(2, [2], [0, 1], [0], [], [0], [])
    g = turn_based_game([True], [[0]])
    with pytest.raises(ValueError, match="pairs"):
        solve_gr1(g, [], [], pairs="some")
    with pytest.raises(ValueError, match="one bool per node"):
        solve_gr1(g, [[True, True]], [])
