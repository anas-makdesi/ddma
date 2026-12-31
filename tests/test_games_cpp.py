"""The compiled Emerson-Lei solver and product construction give exactly the NumPy results:
same winning regions, same strategy edges for both players, same product arena."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Acceptance
from ddma.synthesis import games
from ddma.synthesis.games import Arena, solve_emerson_lei

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_games import CONDITIONS, _random_condition  # noqa: E402

pytestmark = pytest.mark.skipif(games._core is None, reason="compiled kernel not installed")


def _same(a, b):
    assert np.array_equal(a.win0, b.win0)
    assert np.array_equal(a.win1, b.win1)
    for x, y in ((a.strategy, b.strategy), (a.strategy1, b.strategy1)):
        assert (x is None) == (y is None)
        if x is not None:
            assert np.array_equal(x, y)


def _random_arena(rng, n, m, colours=16, p_col=0.6):
    owner = rng.integers(0, 2, n)
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    col = np.where(rng.random(m) < p_col, rng.integers(0, colours, m), 0)
    return Arena(owner, src, dst, col)


@pytest.mark.parametrize("seed", range(4))
def test_cpp_equals_numpy_on_small_random_games(seed):
    """Random arenas (parallel edges, dead ends, several colours per edge) with the named
    conditions and random Emerson-Lei formulas."""
    rng = np.random.default_rng(seed)
    conds = list(CONDITIONS.values())
    for trial in range(400):
        if trial % 2:
            acc = conds[trial % len(conds)]
        else:
            acc = _random_condition(rng, int(rng.integers(1, 5)), int(rng.integers(1, 4)))
        n = int(rng.integers(1, 60))
        arena = _random_arena(rng, n, int(rng.integers(0, 4 * n + 1)))
        _same(
            solve_emerson_lei(arena, acc, backend="numpy"),
            solve_emerson_lei(arena, acc, backend="cpp"),
        )


def test_cpp_equals_numpy_on_larger_parity_games():
    from ddma.tools.games import pgsolver

    for n, d, seed in ((2_000, 6, 0), (20_000, 8, 1), (5_000, 12, 2)):
        _, arena, acc = pgsolver.random_parity_game(n, d, seed=seed)
        _same(
            solve_emerson_lei(arena, acc, backend="numpy"),
            solve_emerson_lei(arena, acc, backend="cpp"),
        )


def test_cpp_equals_numpy_with_many_colours():
    """Streett-like condition over 8 colours (a deep Zielonka tree with several children)."""
    rng = np.random.default_rng(5)
    acc = None
    for i in range(0, 8, 2):
        pair = Acceptance("or", (Acceptance("Fin", set=i), Acceptance("Inf", set=i + 1)))
        acc = pair if acc is None else Acceptance("and", (acc, pair))
    for _ in range(20):
        arena = _random_arena(rng, 300, 1_000, colours=256, p_col=0.8)
        _same(
            solve_emerson_lei(arena, acc, backend="numpy"),
            solve_emerson_lei(arena, acc, backend="cpp"),
        )


def test_backend_argument():
    arena = Arena([0], [0], [0], [1])
    with pytest.raises(ValueError):
        solve_emerson_lei(arena, Acceptance("Inf", set=0), backend="fortran")
    sol = solve_emerson_lei(arena, Acceptance("Inf", set=0), backend="cpp")
    assert sol.win0.tolist() == [True] and sol.strategy.tolist() == [0]


def test_empty_and_edgeless_games():
    acc = Acceptance("Inf", set=0)
    for owner in ([], [0], [1], [0, 1, 1, 0]):
        arena = Arena(owner, [], [], [])
        _same(
            solve_emerson_lei(arena, acc, backend="numpy"),
            solve_emerson_lei(arena, acc, backend="cpp"),
        )


def test_traffic_product_and_solution_equal():
    """Coogan and Arcak 2015, Sec. 5.2 (as in the reproduction): the product built with the
    compiled successor listing is the NumPy one, and both solvers agree on it."""
    sys.path.insert(0, str(ROOT / "reproductions"))
    import hscc2015_coogan_synthesis as C

    from ddma.core.goal.labels import label_cells
    from ddma.synthesis.omega import product_game

    abst = C.abstraction()
    aut, props, il = C.traffic_automaton(), C.propositions(), C.input_labels()
    il = {k: np.asarray(v, bool).reshape(-1) for k, v in il.items()}
    names = [a for a in aut.aps if a not in il]
    labels = label_cells(abst.X, dict(props), names=names)
    g_np = product_game(abst, aut, labels, il, backend="numpy")
    g = product_game(abst, aut, labels, il, backend="cpp")
    for f in ("owner", "src", "dst", "colours"):
        assert np.array_equal(getattr(g.arena, f), getattr(g_np.arena, f)), f
    sol = solve_emerson_lei(g.arena, aut.acceptance, backend="cpp")
    _same(solve_emerson_lei(g.arena, aut.acceptance, backend="numpy"), sol)
    w = sol.win0[: g.n_cells * g.n_aut].reshape(g.n_cells, g.n_aut)
    assert int(w[:, int(aut.initial[0][0])].sum()) == 3480


def test_successor_listing_paths_agree():
    """Successor rows of a grid abstraction: compiled box listing, the same boxes given as
    one-box parts (listed row by row by ``successor_cells``), and stored rows (kept in their
    stored order) all agree with the row-by-row listing."""
    import copy

    from ddma.synthesis import omega as om

    sys.path.insert(0, str(ROOT / "reproductions"))
    import hscc2015_coogan_synthesis as C

    class Rows:  # duck-typed abstraction: forces the row-by-row path
        def __init__(self, a):
            self.enabled = a.enabled
            self.successor_cells = a.successor_cells

    def check(a, ref):
        for backend in ("cpp", "numpy"):
            got = om._successors(a, backend)
            assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])

    abst = C.abstraction()
    ref = om._successors(Rows(abst))
    check(abst, ref)
    parts = copy.copy(abst)
    parts.parts_first = abst.first[:, :, None, :]
    parts.parts_last = abst.last[:, :, None, :]
    check(parts, ref)
    stored = copy.copy(abst)
    ptr, idx = ref[0], ref[1].copy()  # shuffled inside rows: the stored order is kept
    rng = np.random.default_rng(0)
    for r in range(ptr.size - 1):
        rng.shuffle(idx[ptr[r] : ptr[r + 1]])
    stored.succ_ptr, stored.succ_idx = ptr, idx
    check(stored, om._successors(Rows(stored)))


def test_high_colour_numbers():
    """Conditions on sets numbered 32 and above (the kernel renumbers the used sets)."""
    rng = np.random.default_rng(11)
    acc = Acceptance("or", (Acceptance("Inf", set=40), Acceptance("Fin", set=63)))
    for _ in range(50):
        n = 40
        m = 150
        col = rng.choice(
            np.array([0, 1 << 40, 1 << 63, (1 << 40) | (1 << 63), 1 << 5], np.uint64), m
        )
        arena = Arena(rng.integers(0, 2, n), rng.integers(0, n, m), rng.integers(0, n, m), col)
        _same(
            solve_emerson_lei(arena, acc, backend="numpy"),
            solve_emerson_lei(arena, acc, backend="cpp"),
        )


def test_product_backend_argument():
    from ddma.synthesis.omega import product_game

    with pytest.raises(ValueError):
        product_game(None, None, None, backend="cpu")


def test_kernel_refuses_bad_tree():
    from ddma import _core

    z = np.zeros(1, np.int64)
    with pytest.raises(ValueError):
        _core.solve_emerson_lei(
            np.zeros(1, np.int8),
            z,
            z,
            np.zeros(1, np.uint64),
            1,
            np.array([1], np.uint64),
            np.array([0], np.int8),
            np.array([0, 5]),
            np.zeros(1, np.int64),
        )
