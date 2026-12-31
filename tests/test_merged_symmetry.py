"""Merged symmetric cells and guided synthesis (Sibai, Huriot, Martin, Arcak 2024)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import reach_avoid
from ddma.core import PlanarRigidSymmetry, SymmetricOracle
from ddma.core.finite_model.finite import (
    FiniteTransitions,
    IndexBoxTransitions,
    OnDemandTransitions,
)
from ddma.methods.merged_symmetry import (
    MergedCells,
    OffsetBoxTransitions,
    guided_reach_avoid,
    merge_cells,
    merge_symmetric_cells,
    rank_inputs,
    relative_target_points,
    representative_images,
)

SHAPE = (9, 8, 7)
N = int(np.prod(SHAPE))
N_P = 12


def random_game(rng, periodic=()):
    """A random grid game with offsets per class of the last axis, target and avoid cells."""
    cls = np.unravel_index(np.arange(N), SHAPE)[2]
    first = rng.integers(-2, 3, (SHAPE[2], N_P, 3))
    last = first + rng.integers(0, 2, first.shape)
    T = OffsetBoxTransitions(SHAPE, cls, first, last, rng.random((N, N_P)) < 0.6, periodic)
    target = np.zeros(SHAPE, bool)
    target[3:6, 3:6] = True
    return T, target.ravel(), rng.random(N) < 0.05


def as_index_boxes(T):
    sub = np.stack(np.unravel_index(np.arange(N), SHAPE), axis=1)[:, None]
    return IndexBoxTransitions(
        SHAPE, T.enabled_mask, (sub + T.first[T.cls]).astype(np.int32),
        (sub + T.last[T.cls]).astype(np.int32),
    )  # fmt: skip


# ------------------------------------------------------------------------- transitions
@pytest.mark.parametrize("periodic", [(), (2,), (0, 2)])
def test_offset_transitions_match_their_successor_lists(periodic):
    rng = np.random.default_rng(1)
    T, _, _ = random_game(rng, periodic)
    W = rng.random(N) < 0.9
    lists = [[T.successors(q, p) for p in range(N_P)] for q in range(N)]
    want = np.array([[s.size > 0 and W[s].all() for s in row] for row in lists])
    assert np.array_equal(T.all_in(W), want)
    some = rng.integers(0, N, 40)
    assert np.array_equal(T.all_in_rows(some, W), want[some])
    assert T.n_transitions() == sum(s.size for row in lists for s in row)
    assert np.array_equal(T.enabled_mask, np.array([[s.size > 0 for s in r] for r in lists]))


def test_offset_transitions_equal_index_boxes_and_cover_a_long_period():
    T, _, _ = random_game(np.random.default_rng(2))
    boxes = as_index_boxes(T)
    W = np.random.default_rng(3).random(N) < 0.9
    assert np.array_equal(T.all_in(W), boxes.all_in(W))
    # an offset box longer than the period covers the axis once
    first, last = np.zeros((1, 1, 1), int) - 9, np.zeros((1, 1, 1), int) + 9
    P = OffsetBoxTransitions((4,), np.zeros(4, int), first, last, periodic=(0,))
    assert P.successors(1, 0).tolist() == [0, 1, 2, 3] and P.n_transitions() == 16


def test_offset_transitions_refuse_bad_input():
    z = np.zeros((1, 2, 1), int)
    with pytest.raises(ValueError, match="one entry per cell"):
        OffsetBoxTransitions((4,), np.zeros(3, int), z, z)
    with pytest.raises(ValueError, match="empty offset box"):
        OffsetBoxTransitions((4,), np.zeros(4, int), z, z - 1)
    with pytest.raises(ValueError, match="offsets"):
        OffsetBoxTransitions((4, 4), np.zeros(16, int), z, z)
    with pytest.raises(ValueError, match="mask"):
        OffsetBoxTransitions((4,), np.zeros(4, int), z, z).all_in_rows([0], np.ones(3, bool))
    with pytest.raises(ValueError, match="periodic"):
        OffsetBoxTransitions((4,), np.zeros(4, int), z, z, periodic=(-1,))
    last = z + 9  # the caller's array is not cut
    OffsetBoxTransitions((4,), np.zeros(4, int), z, last, periodic=(0,))
    assert (last == 9).all()


# --------------------------------------------------------------------------- synthesis
def check_controller(T, target, avoid, res):
    """Every winning cell's input leads to winning cells with a smaller step bound."""
    c = res.controller
    goal = target & ~avoid
    assert np.all(c.value[goal] == 0) and not np.any(c.domain & avoid)
    for q in np.flatnonzero(c.domain & ~goal):
        (p,) = np.flatnonzero(c.allowed[q])
        s = T.successors(q, p)
        assert s.size and c.domain[s].all()
        assert c.value[q] == 1 + c.value[s].max()
    assert not c.allowed[~c.domain | goal].any()


@pytest.mark.parametrize("periodic", [(), (2,)])
@pytest.mark.parametrize("seed", range(4))
def test_guided_synthesis_wins_the_same_cells(periodic, seed):
    rng = np.random.default_rng(seed)
    T, target, avoid = random_game(rng, periodic)
    ref = reach_avoid(T, target, avoid)
    order = np.argsort(rng.random((N, N_P)), axis=1)
    merged = merge_cells(T.all_in(~avoid), target, avoid, order=order)
    for m in (None, merged):
        for near in ("successors", None, [4, 4, 4]):
            res = guided_reach_avoid(T, target, avoid, merged=m, near=near)
            assert np.array_equal(res.controller.domain, ref.domain)
            assert np.all(res.controller.value >= ref.value)  # reach_avoid's are least
            check_controller(T, target, avoid, res)
            assert res.rounds == res.round_of.max() == len(res.explored_share)


def test_guided_synthesis_on_other_forms():
    rng = np.random.default_rng(5)
    T, target, avoid = random_game(rng)
    m = merge_cells(T.all_in(~avoid), target, avoid)
    ref = guided_reach_avoid(T, target, avoid, merged=m, near=None)
    lists = OnDemandTransitions(N, N_P, T.successors, T.enabled_mask)

    class Listed(FiniteTransitions):  # the plain contract, nothing fast
        n_states, n_inputs, enabled_mask = N, N_P, T.enabled_mask
        successors = staticmethod(T.successors)

    for S in (as_index_boxes(T), lists, Listed()):
        res = guided_reach_avoid(S, target, avoid, merged=m, near=None)
        assert np.array_equal(res.controller.allowed, ref.controller.allowed)
        assert res.pairs_examined == ref.pairs_examined and res.scores == ref.scores
    # a default neighbourhood on a form without boxes: every cell is tried again
    res = guided_reach_avoid(lists, target, avoid, merged=m)
    assert np.array_equal(res.controller.domain, ref.controller.domain)
    with pytest.raises(ValueError, match="grid"):
        guided_reach_avoid(lists, target, avoid, near=[1, 1, 1])


def test_scores_count_the_winning_cells():
    rng = np.random.default_rng(6)
    T, target, avoid = random_game(rng)
    m = merge_cells(T.all_in(~avoid), target, avoid)
    res = guided_reach_avoid(T, target, avoid, merged=m)
    won = res.round_of > 0
    for k, entries in enumerate(res.scores):
        s = [v for v, _ in entries]
        assert s == sorted(s, reverse=True)
        assert sum(s) == int((won & (m.label == k)).sum())
        used = np.flatnonzero(res.controller.allowed[won & (m.label == k)].any(axis=0))
        assert set(used) == {a for v, a in entries if v > 0}
        assert m.states[k, 1] in {a for _, a in entries}
    assert res.score_lengths().size == m.n_merged


def test_limited_tries_never_win_more():
    rng = np.random.default_rng(7)
    T, target, avoid = random_game(rng)
    ref = reach_avoid(T, target, avoid)
    m = merge_cells(T.all_in(~avoid), target, avoid, limit=4)
    res = guided_reach_avoid(T, target, avoid, merged=m, tries=2, extra_random=2, rng=0)
    assert np.all(ref.domain | ~res.controller.domain)
    check_controller(T, target, avoid, res)
    again = guided_reach_avoid(T, target, avoid, merged=m, tries=2, extra_random=2, rng=0)
    assert np.array_equal(again.controller.allowed, res.controller.allowed)
    # all inputs drawn at random: the full set again
    full = guided_reach_avoid(T, target, avoid, tries=0, extra_random=N_P, rng=1)
    assert np.array_equal(full.controller.domain, ref.domain)


def test_guided_synthesis_refuses_bad_input():
    T, target, avoid = random_game(np.random.default_rng(8))
    m = merge_cells(T.all_in(~avoid), target, avoid)
    with pytest.raises(ValueError, match="one entry per state cell"):
        guided_reach_avoid(T, target[:-1], avoid)
    with pytest.raises(ValueError, match="another target"):
        guided_reach_avoid(T, np.zeros(N, bool), avoid, merged=m)
    with pytest.raises(ValueError, match="another avoid set"):
        guided_reach_avoid(T, target, None, merged=m)
    with pytest.raises(RuntimeError, match="1 rounds"):
        guided_reach_avoid(T, target, avoid, max_rounds=1)
    with pytest.raises(ValueError, match="near"):
        guided_reach_avoid(T, target, avoid, near="all")
    with pytest.raises(ValueError, match="row per cell"):
        guided_reach_avoid(T, target, avoid, order=np.arange(N_P))
    with pytest.raises(ValueError, match="negative"):
        guided_reach_avoid(T, target, avoid, extra_random=-1)


# ----------------------------------------------------------------------------- merging
def test_merge_cells_by_hand():
    usable = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0], [1, 1, 1], [1, 1, 1]], bool)
    target = np.array([0, 0, 0, 0, 1, 1], bool)
    avoid = np.array([0, 0, 0, 0, 0, 1], bool)
    m = merge_cells(usable, target, avoid)
    A, R = MergedCells.AVOID, MergedCells.REACH
    assert m.states.tolist() == [[0, 0], [0, 1], [0, 2]]
    assert m.label.tolist() == [0, 1, 2, A, R, A]
    assert m.blocked.tolist() == [False, False, False, True, False, False]
    assert m.first.tolist() == [0, 1, 2, -1, -1, -1]
    assert m.cells_per_state().tolist() == [1, 1, 1]
    # nearest first: inputs in the order 2, 1, 0; two starts
    order = np.tile([2, 1, 0], (6, 1))
    m = merge_cells(usable, target, avoid, order=order, start=[0, 0, 1, 1, 0, 0])
    assert m.states.tolist() == [[0, 1], [0, 2], [1, 2]] and m.label[:3].tolist() == [0, 1, 2]
    # only one input tried: the first cell's nearest input is obstructed
    m = merge_cells(usable, target, avoid, order=order, limit=1)
    assert m.blocked.tolist() == [True, False, False, True, False, False]
    with pytest.raises(ValueError, match="limit"):
        merge_cells(usable, target, avoid, limit=0)


def test_relative_target_points_are_nearest():
    """Against a dense sample of the relative target of each cell."""
    rng = np.random.default_rng(9)
    lo = np.column_stack([rng.uniform(-6, 6, (30, 2)), rng.uniform(-3, 3, 30)])
    hi = lo + [0.3, 0.2, 0.2]
    t_lo, t_hi = np.array([1.0, -1.0, 0.3]), np.array([3.0, 1.5, 1.2])
    pts, empty = relative_target_points(PlanarRigidSymmetry(3), lo, hi, t_lo, t_hi)
    assert not empty.any()
    g = np.stack(np.meshgrid(*[np.linspace(-13, 13, 601)] * 2, indexing="ij"), -1).reshape(-1, 2)
    for a, b, p in zip(lo, hi, pts):
        inside = np.ones(len(g), bool)
        at_p = True
        for th in (a[2], b[2]):
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s], [s, c]])
            for corner in (a[:2], b[:2]):
                y = g @ R.T + corner
                inside &= ((y >= t_lo[:2]) & (y <= t_hi[:2])).all(axis=1)
                z = R @ p[:2] + corner
                at_p &= bool(((z >= t_lo[:2] - 1e-7) & (z <= t_hi[:2] + 1e-7)).all())
        assert at_p
        best = np.linalg.norm(g[inside], axis=1).min()
        assert best - 0.07 <= np.linalg.norm(p[:2]) <= best + 1e-9
        # the heading: the nearest value that brings every heading of the cell into the range
        turns = np.linspace(-np.pi, np.pi, 20001)
        ok = (np.mod(a[2] + turns - 0.3, 2 * np.pi) <= 0.9) & (
            np.mod(b[2] + turns - 0.3, 2 * np.pi) <= 0.9
        )
        assert abs(np.abs(turns[ok]).min() - abs(p[2])) < 1e-3


def test_relative_target_of_a_small_target_and_free_heading():
    lo, hi = np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 0.4]])
    inf = np.inf
    sym = PlanarRigidSymmetry(3)
    pts, empty = relative_target_points(sym, lo, hi, [4.0, 0.4, -inf], [4.2, 0.6, inf])
    assert empty.all()
    assert pts[0, 2] == 0 and np.isfinite(pts).all()
    assert np.allclose(np.linalg.norm(pts[0, :2]), 3.6, atol=0.1)
    with pytest.raises(TypeError):
        relative_target_points(object(), lo, hi, lo[0], hi[0])


def test_rank_inputs_compares_headings_modulo_a_turn():
    lo = np.array([[[1.0, 0.0, -0.2], [1.0, 0.0, 3.0]]])
    pts = np.array([[1.0, 0.0, 2 * np.pi - 0.1]])
    assert rank_inputs(pts, [0], lo, lo + 0.05, 2).tolist() == [[0, 1]]
    assert rank_inputs(pts, [0], lo, lo + 0.05).tolist() == [[1, 0]]


# ------------------------------------------------------------ on a vehicle and Table 1
class Car:
    """x' = turned step of length u1, heading + u2, exact boxes for zero-width starts."""

    name, sources = "car", ()

    def box_image(self, lo, hi, u):
        c, s = np.cos(lo[:, 2]), np.sin(lo[:, 2])
        y = np.stack([lo[:, 0] + c * u[:, 0], lo[:, 1] + s * u[:, 0], lo[:, 2] + u[:, 1]], 1)
        return y, y + (hi - lo)

    def assumption(self):
        from ddma.core import Assumption

        return Assumption("exact", "exact step", certified=True)


def test_merge_symmetric_cells_on_a_car():
    from ddma.core import Box
    from ddma.core.bound.oracles import build_oracle_abstraction

    u = np.array([(v, w) for v in (0.6, -0.6) for w in (0.0, 0.5, -0.5)])
    oracle = SymmetricOracle(Car(), PlanarRigidSymmetry(3))
    X = Box([0.0, 0.0, -2.0], [4.0, 4.0, 2.0])
    abst = build_oracle_abstraction(oracle, X, u, [16, 16, 16])
    assert oracle.n_computed == len(u)
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    t = (np.array([2.5, 2.5, -np.inf]), np.array([4.0, 4.0, np.inf]))
    target = ((lo >= t[0]) & (hi <= t[1])).all(axis=1)
    avoid = ((lo[:, :2] < 2.0) & (hi[:, :2] > 1.5)).all(axis=1)
    j, blo, bhi = representative_images(oracle, lo, hi, u)
    assert not j.any() and blo.shape == (1, 6, 3) and np.all(bhi >= blo)
    m = merge_symmetric_cells(oracle, abst, target, avoid, t, inputs=u)
    assert 1 < m.n_merged <= 6
    # facing the target from its left, the nearest input drives straight on
    q = np.ravel_multi_index((6, 13, 8), (16, 16, 16))
    assert m.states[m.label[q], 1] == 0
    res = guided_reach_avoid(abst, target, avoid, merged=m)
    ref = reach_avoid(abst, target, avoid)
    assert ref.domain.sum() > target.sum()
    assert np.array_equal(res.controller.domain, ref.domain)
    plain = guided_reach_avoid(abst, target, avoid, near=None)
    assert res.pairs_examined < plain.pairs_examined
    listed = merge_symmetric_cells(oracle, abst, target, avoid, t, inputs=u, nearest=False)
    assert listed.order is None
    assert oracle.n_computed == len(u)  # merging asks for nothing new
    with pytest.raises(ValueError, match="3 inputs given"):
        merge_symmetric_cells(oracle, abst, target, avoid, t, inputs=u[:3])


@pytest.fixture(scope="module")
def table1():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
    import nfm2024_sibai_table1 as t1

    return t1, t1.Grid(t1.GRIDS[1], t1.gray_inputs())


def test_table_1_coarsest_grid(table1):
    """[sibai2024symmetry], Table 1, resolution 1: |X*|, #CAO, #Ctr, |X_sym| (one more than
    the merged pairs), the lists' lengths, the synthesis rounds and Exp."""
    t1, g = table1
    assert t1.counts(g)[0] == t1.COUNTS[1] == (6580, 210, 1750)
    order = g.source_order()
    m, r, _ = t1.run(g, "4", order)
    assert m.n_merged + 1 == 143 and t1.lengths(r) == "1|1.5|1|13"
    assert m.blocked.sum() == 210
    rounds = r.round_of[r.round_of > 0]
    assert rounds.max() == 11 and round(rounds.mean(), 1) == 4.6
    assert round(float(np.mean(r.explored_share)), 2) == 0.40
    m, r, _ = t1.run(g, "6", order)
    assert m.n_merged + 1 == 35 and t1.lengths(r) == "1|2.9|2|17"


def test_table_1_with_enclosing_boxes(table1):
    """Boxes that contain every solution: no sampled solution escapes, and the same cells
    win; the source's boxes miss solutions (headings beyond 2 pi)."""
    t1, g = table1
    s = t1.Grid(t1.GRIDS[1], t1.gray_inputs(), whole=True, parts=True, wrap=True, slack=1e-9)
    (c, won), (_, won0) = t1.counts(s), t1.counts(g)
    assert c == (6580, 210, 1750) and np.array_equal(won, won0)
    assert t1.missed(s, 200_000) == (0, 0)
    assert t1.missed(g, 200_000)[0] > 1000


def test_harness_method_on_the_course():
    from ddma import comparison as cmp
    from ddma.benchmarks import get

    b = get("vehicle_reach_course")
    axis = [-0.9, -0.45, 0.0, 0.45, 0.9]
    budget = cmp.Budget(
        n_test=1000,
        options={"cells_per_axis": [21, 21, 17], "grid": "centred", "input_axes": [axis, axis]},
    )
    r = cmp.run_method("ddma.merged_symmetry.reach", b, budget)
    assert r.status == "ok", r.message
    assert r.metrics["winning_fraction"] > 0.5
    assert r.metrics["reach_violation_rate"] == 0.0
    assert r.message.startswith("25 reachability computations for 7,497 cells")
