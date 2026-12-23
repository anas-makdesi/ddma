"""Goals on finite runs for grids with many cells."""

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.benchmarks import switched_jackson as sj
from ddma.methods.formula_refinement import aligned_masks
from ddma.methods.sparse_traces import _Cells, sparse_trace_bounds
from ddma.methods.stochastic_network import trace_bounds

PHI = "G !o & F d1 & F d2"
GRID = RectangularPartition.uniform(sj.X.lo, sj.X.hi, [16, 16])


@pytest.fixture(scope="module")
def system():
    return sj.benchmark().system


@pytest.fixture(scope="module")
def dense(system):
    A = core.interval_abstraction(system, GRID, core.FinitePointPartition(system.input_space))
    sets = {k: np.append(v, False) for k, v in aligned_masks(GRID, sj.SETS).items()}
    return trace_bounds(A, PHI, sets)


def test_agrees_with_the_dense_model(system, dense):
    r = sparse_trace_bounds(system, GRID, PHI, sj.SETS)
    assert r.n_states == GRID.n_cells
    np.testing.assert_allclose(r.lower, dense.lower[:-1], atol=1e-5)
    np.testing.assert_allclose(r.upper, dense.upper[:-1], atol=1e-5)
    np.testing.assert_allclose(r.own_upper, dense.own_upper[:-1], atol=1e-5)
    yes, no = r.classify(0.5)
    size = np.prod(r.hi - r.lo, axis=1) / 16
    np.testing.assert_allclose(r.shares(0.5)[:2], [size[yes].sum(), size[no].sum()])


def test_dropped_moves_only_widen(system, dense):
    """With a crude cut the bounds stay on the right side and the model is smaller."""
    full = sparse_trace_bounds(system, GRID, PHI, sj.SETS)
    r = sparse_trace_bounds(system, GRID, PHI, sj.SETS, reach=2.0, drop=0.01)
    assert r.n_moves < 0.5 * full.n_moves
    assert np.all(r.lower <= dense.lower[:-1] + 1e-6)
    assert np.all(r.upper >= dense.upper[:-1] - 1e-6)
    assert r.lower.max() > 0.1  # still says something


def test_merged_obstacles(system, dense):
    r = sparse_trace_bounds(system, GRID, PHI, sj.SETS, merge=("o",))
    n = int(aligned_masks(GRID, sj.SETS)["o"].sum())
    assert r.n_states == GRID.n_cells - n + 5
    q = r.index_of(GRID.cell_centers(GRID.all_indices()))
    same = q < r.n_states - 5
    # one bound for the region is closer than the sum over its cells
    assert np.all(r.lower[q[same]] >= dense.lower[:-1][same] - 1e-4)
    assert np.all(r.upper[q[same]] <= dense.upper[:-1][same] + 1e-4)
    assert np.all(r.upper[-5:] == 0)


def test_refinement_and_controller(system):
    r = sparse_trace_bounds(
        system, GRID, PHI, sj.SETS, merge=("o",), rounds=2, per_round=60, threshold=0.5
    )
    sizes = [h[0] for h in r.history]
    assert sizes == [sizes[0], sizes[0] + 60, sizes[0] + 120]
    assert r.history[-1][3] < r.history[0][3]  # less is undecided
    assert np.prod(r.hi - r.lo, axis=1).sum() == pytest.approx(16)
    c = 0.5 * (r.lo + r.hi)
    np.testing.assert_array_equal(r.index_of(c), np.arange(r.n_states))
    assert r.index_of([[3.0, 0.0]])[0] == -1

    def step(x, a, rng):
        return sj.step(x, a[:, None] + 1.0) + 0.2 * rng.normal(size=x.shape)

    rng = np.random.default_rng(0)
    for q in (int(r.lower.argmax()), int(np.argsort(r.lower)[r.n_states // 2])):
        ok, runs = r.simulate(step, np.repeat(c[[q]], 3000, 0), rng, 300)
        assert r.lower[q] - 0.03 <= ok.mean() <= r.own_upper[q] + 0.03
        assert runs.shape[1:] == (3000, 2)
    low = sparse_trace_bounds(system, GRID, PHI, sj.SETS, merge=("o",), rounds=1, per_round=60,
                              threshold=0.5, score="lowest")  # fmt: skip
    assert low.history[0] == r.history[0] and low.history[1] != r.history[1]


def test_refuses(system):
    with pytest.raises(ValueError, match="needs a set"):
        sparse_trace_bounds(system, GRID, "F z", sj.SETS)
    with pytest.raises(ValueError, match="no single letter"):
        sparse_trace_bounds(system, GRID, "F (d1 & X d2)", sj.SETS)
    with pytest.raises(ValueError, match="overlap"):
        sparse_trace_bounds(system, GRID, "F d2", sj.SETS, merge=("d2", "d2"))
    with pytest.raises(ValueError, match="cuts through a merged"):
        big = {"a": core.Box([-2, -2], [0, 0]), "c": core.Box([-2, -2], [2, 0])}
        sparse_trace_bounds(system, GRID, "F a", big, merge=("c",))
    with pytest.raises(TypeError, match="finite input"):
        sparse_trace_bounds(None, GRID, "F d2", sj.SETS)
    with pytest.raises(ValueError, match="score is"):
        sparse_trace_bounds(system, GRID, "F d2", sj.SETS, score="any")


def test_points_on_sides_after_uneven_cuts():
    cells = _Cells(RectangularPartition.uniform([0.0, 0.0], [1.0, 1.0], [1, 1]), [])
    cells.split(np.array([0]), np.array([0]))
    left = np.flatnonzero(cells.lo[:, 0] == 0)
    cells.split(left, np.array([1]))
    q = cells.index_of(np.array([[0.5, 0.75], [0.25, 0.5], [1.0, 1.0], [0.0, 0.0]]))
    assert np.array_equal(cells.lo[q], [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0]])
