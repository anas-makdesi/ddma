"""Tests of ddma.tools.games.pgsolver (parity games, PGSolver format, Oink adapter)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from ddma.core import Acceptance
from ddma.synthesis.games import Arena, solve_emerson_lei
from ddma.tools.games import pgsolver


def Inf(i):
    return Acceptance("Inf", set=i)


def Fin(i):
    return Acceptance("Fin", set=i)


def And(a, b):
    return Acceptance("and", (a, b))


def Or(a, b):
    return Acceptance("or", (a, b))


def zielonka_reference(pg: pgsolver.ParityGame) -> np.ndarray:
    """Textbook recursive Zielonka algorithm for max-parity games with priorities on
    vertices (set-based, plain Python; reference for small games). Returns the winner."""
    n = pg.n_vertices
    succ = [set(pg.succ[pg.ptr[v] : pg.ptr[v + 1]].tolist()) for v in range(n)]
    pred = [set() for _ in range(n)]
    for v in range(n):
        for w in succ[v]:
            pred[w].add(v)

    def attr(V, p, T):
        A = set(T)
        stack = list(T)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if v in V and v not in A:
                    if pg.owner[v] == p or all(x in A for x in succ[v] if x in V):
                        A.add(v)
                        stack.append(v)
        return A

    def solve(V):
        if not V:
            return set(), set()
        d = max(pg.priority[v] for v in V)
        p = d % 2
        U = {v for v in V if pg.priority[v] == d}
        A = attr(V, p, U)
        W = solve(V - A)
        if not W[1 - p]:
            out = [set(), set()]
            out[p] = set(V)
            return out[0], out[1]
        B = attr(V, 1 - p, W[1 - p])
        W2 = solve(V - B)
        out = [set(), set()]
        out[p] = W2[p]
        out[1 - p] = W2[1 - p] | B
        return out[0], out[1]

    w0, _ = solve(set(range(n)))
    win = np.ones(n, np.int8)
    win[list(w0)] = 0
    return win


def random_arena(rng, n, n_col, p_dead=0.0):
    owner = rng.integers(0, 2, n)
    src, dst = [], []
    for v in range(n):
        if rng.random() < p_dead:
            continue
        for w in rng.choice(n, size=rng.integers(1, 4), replace=False):
            src.append(v)
            dst.append(w)
    cols = rng.integers(0, 2**n_col, len(src)).astype(np.uint64)
    cols[rng.random(len(src)) < 0.5] = 0
    return Arena(owner, src, dst, cols)


PARITY_TYPE = {
    "buchi": (Inf(0), 1),
    "co_buchi": (Fin(0), 1),
    "rabin1": (And(Fin(0), Inf(1)), 2),
    "streett1": (Or(Fin(0), Inf(1)), 2),
}


@pytest.mark.parametrize("name", sorted(PARITY_TYPE))
def test_parity_translation_keeps_winning_regions(name):
    acc, n_col = PARITY_TYPE[name]
    rng = np.random.default_rng(7)
    for _ in range(25):
        a = random_arena(rng, int(rng.integers(3, 14)), n_col, p_dead=0.15)
        pg = pgsolver.to_parity_game(a, acc)
        ref = zielonka_reference(pg)[: a.n_vertices]
        sol = solve_emerson_lei(a, acc)
        np.testing.assert_array_equal(sol.win0, ref == 0)


def test_parity_condition_translation():
    from ddma.core.goal.automata import _parity_condition

    rng = np.random.default_rng(3)
    for _ in range(15):
        pg, a, acc = pgsolver.random_parity_game(
            int(rng.integers(4, 30)), 5, seed=int(rng.integers(1e6))
        )
        ref = zielonka_reference(pg)
        np.testing.assert_array_equal(solve_emerson_lei(a, acc).win0, ref == 0)
        ref2 = zielonka_reference(pgsolver.to_parity_game(a, acc))[: a.n_vertices]
        np.testing.assert_array_equal(ref2, ref)
    assert acc == _parity_condition("parity max even", 5)


def test_priorities_of_rabin_pair():
    prio, _ = pgsolver.parity_priorities(And(Fin(0), Inf(1)))
    assert [prio(m) for m in (0, 0b10, 0b01, 0b11)] == [1, 2, 3, 3]


def test_non_parity_condition_refused():
    with pytest.raises(ValueError, match="not a parity"):
        pgsolver.parity_priorities(And(Inf(0), Inf(1)))


def test_pgsolver_round_trip(tmp_path):
    pg, _, _ = pgsolver.random_parity_game(50, 4, seed=2)
    p = pgsolver.write_pgsolver(pg, tmp_path / "g.pg")
    lines = p.read_text().splitlines()
    assert lines[0] == "parity 49;"
    v, pr, ow, succ = lines[1].rstrip(";").split()
    assert (int(v), int(pr), int(ow)) == (0, pg.priority[0], pg.owner[0])
    assert [int(s) for s in succ.split(",")] == pg.succ[pg.ptr[0] : pg.ptr[1]].tolist()
    (tmp_path / "s.sol").write_text("paritysol 2;\n0 1;\n1 0 3;\n")
    np.testing.assert_array_equal(pgsolver.read_solution(tmp_path / "s.sol", 3), [1, 0, -1])


@pytest.mark.tools
def test_oink_agrees_with_ddma():
    if pgsolver.oink_binary() is None:
        if os.environ.get("DDMA_REQUIRE_TOOLS"):
            pytest.fail("oink not found")
        pytest.skip("oink not installed")
    rng = np.random.default_rng(11)
    for name, (acc, n_col) in sorted(PARITY_TYPE.items()):
        a = random_arena(rng, 200, n_col, p_dead=0.05)
        res = pgsolver.solve_with_oink(pgsolver.to_parity_game(a, acc), "zlk")
        np.testing.assert_array_equal(res.win0, solve_emerson_lei(a, acc).win0, err_msg=name)
    pg, a, acc = pgsolver.random_parity_game(5000, 8, seed=4)
    for s in ("zlk", "tl", "fpi", "npp"):
        np.testing.assert_array_equal(
            pgsolver.solve_with_oink(pg, s).win0, solve_emerson_lei(a, acc).win0, err_msg=s
        )
