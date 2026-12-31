"""Finite models on a tube around a learned controller (Nazeri et al. 2026)."""

import itertools

import numpy as np
import pytest

from ddma import ClippedGrid, core
from ddma.core.finite_model.finite import _use_cpp
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise, SampledNoise, UniformNoise
from ddma.methods import guided_abstraction as ga
from ddma.numerics.interval import natural_bounds

needs_kernel = pytest.mark.skipif(not _use_cpp("auto"), reason="needs the compiled kernel")


def linear_system(noise, u=1.0, n=1, gain=0.9):
    """x+ = gain x + u + noise, one input per state."""

    def f(x, v):
        return gain * x + v

    nominal = core.DiscreteTimeSystem(
        lambda x, v, w: f(x, v), core.Box([-4.0] * n, [4.0] * n), core.Box([-u] * n, [u] * n)
    )
    return core.StochasticSystem.from_nominal(
        nominal, noise, nominal_box=lambda a, b, c, d: natural_bounds(f, (a, b), (c, d))
    )


def inputs(n, k=3, u=1.0):
    return np.array(list(itertools.product(np.linspace(-u, u, k), repeat=n)))


def small(cells=8, n=1, std=0.4, noise_cells=6, k=3):
    system = linear_system(GaussianNoise(std=[std] * n), n=n)
    grid = RectangularPartition.uniform([-4.0] * n, [4.0] * n, [cells] * n)
    tube = ga.full_tube(grid, inputs(n, k))
    return system, ga.guided_abstraction(system, tube, noise_cells=noise_cells)


# ------------------------------------------------------------------ the tube
@pytest.mark.parametrize("periodic", [(), (1,), (0, 1)])
@pytest.mark.parametrize("margin", [0, (1, 2), (3, 0), (9, 9)])
def test_inflate_cells_is_the_definition(periodic, margin):
    grid = RectangularPartition.uniform([0, 0], [1, 1], [7, 6])
    rng = np.random.default_rng(1)
    cells = np.sort(rng.choice(42, 3, replace=False))
    m = np.broadcast_to(margin, 2)
    at = grid.all_indices()
    want = []
    for q in range(42):
        d = np.abs(at[q] - at[cells])
        for i in periodic:
            d[:, i] = np.minimum(d[:, i], grid.shape[i] - d[:, i])
        if np.any(np.all(d <= m, axis=1)):
            want.append(q)
    np.testing.assert_array_equal(ga.inflate_cells(grid, cells, margin, periodic), want)
    with pytest.raises(ValueError, match="negative"):
        ga.inflate_cells(grid, cells, -1)


def test_nearest_inputs_scales_every_axis():
    points = np.array([[0.0, 0.0], [0.0, 100.0], [1.0, 0.0], [1.0, 100.0]])
    # 0.6 of the first range away from the first point, 0.3 of the second
    np.testing.assert_array_equal(ga.nearest_inputs(points, [[0.6, 30.0]], 2), [[2, 0]])
    np.testing.assert_array_equal(ga.nearest_inputs(points, [[0.5, 0.0]], 2), [[0, 2]])  # tie
    with pytest.raises(ValueError, match="number of inputs"):
        ga.nearest_inputs(points, [[0, 0]], 5)


def test_tube_follows_the_guide_and_stops_in_stop_cells():
    system = linear_system(GaussianNoise(std=0.0), gain=1.0)
    grid = RectangularPartition.uniform([-4], [4], [8])
    stop = np.arange(8) == 6
    tube = ga.guided_tube(
        system, grid, inputs(1), lambda x: np.ones_like(x), [[-2.5]],
        margin=0, n_inputs=2, steps=20, rng=np.random.default_rng(0), stop=stop,
    )  # fmt: skip
    np.testing.assert_array_equal(tube.cells, [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(tube.choices, [[2, 1]] * 6)
    np.testing.assert_array_equal(tube.state_of([[-2.5], [2.5], [3.5], [-9.0]]), [0, 5, 6, 6])
    without = ga.visited_cells(
        system, grid, inputs(1), lambda x: np.ones_like(x), [[-2.5]], steps=20,
        rng=np.random.default_rng(0),
    )  # fmt: skip
    assert without[-1] == 7
    with pytest.raises(ValueError, match="no run starts"):
        ga.guided_tube(system, grid, inputs(1), lambda x: x, [[9.0]], margin=0, n_inputs=1,
                       steps=2, rng=np.random.default_rng(0))  # fmt: skip


def test_periodic_axis_is_read_modulo_its_length():
    grid = RectangularPartition.uniform([-np.pi], [np.pi], [10])
    tube = ga.full_tube(grid, [[0.0]], periodic=(0,))
    x = np.linspace(-3, 3, 12)[:, None]
    for turns in (-2, 1, 5):
        np.testing.assert_array_equal(tube.state_of(x), tube.state_of(x + 2 * np.pi * turns))


def test_tube_checks_its_arguments():
    grid = RectangularPartition.uniform([0], [1], [4])
    ga.Tube(grid, [1, 2], [[0.0]], [[0], [0]])
    for cells, choices, periodic in [
        ([2, 1], [[0], [0]], ()),
        ([1, 4], [[0], [0]], ()),
        ([1, 2], [[0]], ()),
        ([1, 2], [[0], [1]], ()),
        ([], np.zeros((0, 1)), ()),
        ([1, 2], [[0], [0]], (1,)),
    ]:
        with pytest.raises(ValueError):
            ga.Tube(grid, cells, [[0.0]], choices, periodic)
    with pytest.raises(ValueError, match="uniform"):
        ga.full_tube(RectangularPartition([[0, 1, 3]]), [[0.0]])


# ------------------------------------------------------------------ the finite model
def random_model(rng, n):
    shape = rng.integers(3, 7, n)
    grid = RectangularPartition.uniform(np.zeros(n), shape.astype(float), shape)
    K = grid.n_cells
    cells = np.sort(rng.choice(K, max(K * 2 // 3, 1), replace=False))
    periodic = tuple(np.flatnonzero(rng.random(n) < 0.5))
    tube = ga.Tube(grid, cells, [[0.0], [1.0]], np.tile([0, 1], (cells.size, 1)), periodic)
    lo = rng.uniform(-2, shape + 1, (tube.n_pairs, n))
    size = rng.uniform(0, 1.5, (tube.n_pairs, n))
    size[rng.random(size.shape) < 0.1] = 9.0  # wider than the grid
    whole = rng.random(tube.n_pairs) < 0.4  # ends on the edges
    lo[whole], size[whole] = np.round(lo[whole]), np.round(size[whole])
    noise = []
    for _ in range(n):
        m = rng.integers(1, 4)
        e = np.sort(rng.choice(np.arange(-4, 5) / 2, m + 1, replace=False))
        noise.append((e[:-1], e[1:], rng.dirichlet(np.ones(m)) * rng.choice([1.0, 0.9])))
    return ga.BoxNoiseTransitions(tube, lo, lo + size, *zip(*noise))


@needs_kernel
@pytest.mark.parametrize("seed", range(12))
def test_kernel_agrees_with_the_listed_cells(seed):
    rng = np.random.default_rng(seed)
    model = random_model(rng, 1 + seed % 3)
    pairs = np.flatnonzero(model.enabled_mask)
    for V in (rng.random(model.n_states), rng.choice([0.0, 1.0], model.n_states)):
        for highest in (False, True):
            want = model.mean(V, highest, backend="numpy")
            np.testing.assert_allclose(model.mean(V, highest), want, atol=1e-12)
            some = rng.choice(pairs, 7)
            np.testing.assert_allclose(
                model.mean(V, highest, some), want[np.searchsorted(pairs, some)], atol=1e-12
            )
    with pytest.raises(ValueError, match="not enabled"):
        model.mean(V, pairs=[pairs[-1] + 1])


def test_listed_cells_by_hand():
    # box [1, 1.5] moved by [0, 1] or [1, 2] on cells of width 1; cell 2 is not active
    grid = RectangularPartition.uniform([0], [4], [4])
    tube = ga.Tube(grid, [0, 1, 3], [[0.0]], [[0]] * 3)
    lo = np.array([[1.0], [-0.5], [3.0]])
    model = ga.BoxNoiseTransitions(tube, lo, lo + 0.5, [[0.0, 1.0]], [[1.0, 2.0]], [[0.6, 0.3]])
    ptr, prob, mptr, members = model.explicit().table()
    rows = [
        [(round(prob[c], 12), members[mptr[c] : mptr[c + 1]].tolist()) for c in range(a, b)]
        for a, b in zip(ptr[:-1], ptr[1:])
    ]
    everything = [0, 1, 2, 3]
    assert rows[0] == [(0.1, everything), (0.6, [1, 3]), (0.3, [2, 3])]
    assert rows[1] == [(0.1, everything), (0.6, [0, 1, 3]), (0.3, [0, 1, 3])]
    # [3, 4.5] and [4, 5.5]: the upper end of the grid belongs to the last cell
    assert rows[2] == [(0.1, everything), (0.6, [2, 3]), (0.3, [2, 3])]
    assert rows[3] == [(1.0, everything)]


def test_law_of_the_next_cell_lies_in_the_model():
    system, a = small(cells=5, n=2, noise_cells=3)
    tube, model = a.relation.witness.tube, a.abstract.stochastic_transitions()
    lo, hi = tube.cell_boxes()
    rng = np.random.default_rng(3)
    for q in rng.choice(tube.n_cells, 12, replace=False):
        for x in np.vstack([lo[q], np.nextafter(hi[q], -9), rng.uniform(lo[q], hi[q], (3, 2))]):
            p = int(rng.integers(model.n_inputs))
            u = a.relation.interface.concrete_inputs(x, q, p).points[0]
            law = system.landing_probability(x, u, (lo, hi))
            law = np.append(law, 1 - law.sum())
            assert model.contains(q * model.n_inputs + p, law)
            wrong = np.roll(law, 7)
            assert not model.contains(q * model.n_inputs + p, wrong)


def test_noise_is_cut_as_the_source_says():
    _, a = small(noise_cells=10)
    m = a.abstract.stochastic_transitions()
    np.testing.assert_allclose([m.w_lo[0][0], m.w_hi[0][-1]], [-1.6, 1.6])
    assert m.remainder == pytest.approx(6.334e-5, rel=1e-3)  # beyond 4 standard deviations
    system = linear_system(UniformNoise([-0.5], [0.5]))
    tube = a.relation.witness.tube
    m = ga.guided_abstraction(system, tube, noise_cells=4).abstract.stochastic_transitions()
    np.testing.assert_allclose(m.prob[0], 0.25)
    assert m.remainder < 1e-12


def test_what_the_builder_refuses():
    system, a = small()
    tube = a.relation.witness.tube
    with pytest.raises(TypeError, match="StochasticSystem"):
        ga.guided_abstraction(None, tube, noise_cells=2)
    with pytest.raises(TypeError, match="known law"):
        ga.guided_abstraction(linear_system(SampledNoise([[0.0]])), tube, noise_cells=2)
    with pytest.raises(ValueError, match="noise cell"):
        ga.guided_abstraction(system, tube, noise_cells=0)
    with pytest.raises(ValueError, match="dimensions"):
        ga.guided_abstraction(linear_system(GaussianNoise(std=[1, 1]), n=2), tube, noise_cells=2)
    far = ga.full_tube(tube.grid, [[5.0]])
    with pytest.raises(ValueError, match="input set"):
        ga.guided_abstraction(system, far, noise_cells=2)
    plain = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, u, w: x + u, core.Box([-4], [4]), core.Box([-1], [1])),
        GaussianNoise(std=1.0),
    )
    with pytest.raises(TypeError, match="box around f"):
        ga.guided_abstraction(plain, tube, noise_cells=2)
    lo = np.zeros((tube.n_pairs, 1))
    for args in [
        (lo[1:], lo[1:], [[0.0]], [[0.0]], [[1.0]]),
        (lo + 1, lo, [[0.0]], [[0.0]], [[1.0]]),
        (lo, lo + np.inf, [[0.0]], [[0.0]], [[1.0]]),
        (lo, lo, [], [], []),
        (lo, lo, [[0.0]], [[0.0]], [[1.1]]),
        (lo, lo, [[0.0]], [[0.0, 1.0]], [[1.0]]),
    ]:
        with pytest.raises(ValueError):
            ga.BoxNoiseTransitions(tube, *args)


# ------------------------------------------------------------------ the best controller
TARGET, AVOID = core.Box([1.0], [3.0]), core.Box([-4.0], [-3.5])


@pytest.mark.parametrize("n", [1, 2])
def test_bounds_agree_with_the_general_solver(n):
    _, a = small(cells=8 if n == 1 else 6, n=n, noise_cells=6 if n == 1 else 3)
    tube, model = a.relation.witness.tube, a.abstract.stochastic_transitions()
    target = core.Box([0.0] * n, [3.0] * n)
    got = ga.guided_reach_avoid(a, target, upper=True, change=1e-10, tol=1e-9)
    T, A = ga.tube_masks(tube, target)
    want = model.reach_avoid_probability(T, A, None)
    assert np.all(got.lower <= want.upper + 1e-12)
    np.testing.assert_allclose(got.lower, want.lower, atol=1e-7)
    assert np.all(got.model_upper >= want.lower - 1e-12)
    np.testing.assert_allclose(got.model_upper, want.lower, atol=1e-6)
    assert got.lower.max() == 1 and 0 < got.lower[~T & ~A].max() < 1


def test_controller_has_the_reported_probability():
    for change in (0.05, 1e-3, 1e-9):  # also when stopped early
        for seed in range(6):
            rng = np.random.default_rng(seed)
            model = random_model(rng, 1 + seed % 2)
            T = np.append(rng.random(model.n_states - 1) < 0.3, False)
            a = _record(model)
            r = ga.guided_reach_avoid(a, T, change=change)
            A = np.arange(model.n_states) == model.n_states - 1
            policy = np.where(r.policy < 0, 0, r.policy)
            exact = model.reach_avoid_probability(T, A, None, policy=policy)
            assert np.all(r.lower <= exact.upper + 1e-12)
            assert np.all(exact.lower >= r.lower - 1e-8)


def _record(model):
    """An abstraction record around a model that comes from no system."""

    class Bare:
        abstract = core.FiniteStochasticSystem(model)
        guarantees = ()

        class relation:  # noqa: N801
            witness = ga.TubeState(model.tube)

    return Bare()


def test_best_value_input_can_fail_where_the_kept_one_does_not():
    """R-0139, item 3: with a tie, the input with the best value may stay where it is for ever."""
    system = linear_system(GaussianNoise(std=0.0), gain=1.0)
    grid = RectangularPartition.uniform([-4], [4], [8])
    # the source's image of a closed cell also touches the next one: shrink f's box a little
    f = system.noise_form
    shrunk = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(f.nominal, system.state_space, system.input_space),
        system.noise,
        nominal_box=lambda a, b, c, d: (a + c + 1e-3, b + c - 1e-3),
    )
    a = ga.guided_abstraction(shrunk, ga.full_tube(grid, [[0.0], [1.0]]), noise_cells=1)
    model = a.abstract.stochastic_transitions()
    T, A = ga.tube_masks(a.relation.witness.tube, core.Box([3.0], [4.0]))
    r = ga.guided_reach_avoid(a, T)
    np.testing.assert_allclose(r.lower[:-1], 1.0, atol=1e-11)
    V = np.where(A, 0.0, 1.0)
    Q = np.column_stack([model.mean(V, pairs=np.arange(8) * 2 + p) for p in (0, 1)])
    greedy = np.append(Q.argmax(axis=1), 0)
    at_start = 0
    assert model.reach_avoid_probability(T, A, None, policy=greedy).upper[at_start] == 0
    kept = np.where(r.policy < 0, 0, r.policy)
    assert model.reach_avoid_probability(T, A, None, policy=kept).lower[at_start] > 1 - 1e-9


def test_larger_tubes_are_never_worse():
    system, a = small(cells=16, noise_cells=6, k=5)
    full = a.relation.witness.tube
    last = None
    for margin, k in [(0, 1), (1, 1), (1, 3), (4, 3), (15, 5)]:
        tube = ga.guided_tube(
            system, full.grid, full.points, lambda x: 0.5 - 0.3 * x, np.full((3, 1), -2.2),
            margin=margin, n_inputs=k, steps=10, rng=np.random.default_rng(0),
        )  # fmt: skip
        b = ga.guided_abstraction(system, tube, noise_cells=6)
        r = ga.guided_reach_avoid(b, TARGET, AVOID, change=1e-9)
        now = r.at(full.cell_boxes()[0] + 0.1)
        if last is not None:
            assert np.all(now >= last - 1e-7)
        last = now
    everything = ga.guided_reach_avoid(a, TARGET, AVOID, change=1e-9)
    np.testing.assert_allclose(last, everything.lower[:-1], atol=1e-6)


def test_simulated_runs_keep_the_promise():
    system, a = small(cells=40, std=0.2, noise_cells=10)
    r = ga.guided_reach_avoid(a, TARGET, AVOID, start=[-2.0])
    p = r.at([-2.0])
    assert 0.5 < p < 1
    rng = np.random.default_rng(0)
    wins, runs = 0, 400
    for _ in range(runs):
        xs, _ = r.controller.closed_loop([-2.0], rng, steps=300)
        assert not np.any(xs[:-1] <= -3.5)
        wins += bool(TARGET.contains(xs[-1]))
    assert wins / runs >= p - 3 * np.sqrt(p * (1 - p) / runs)
    assert r.guarantee.claim.horizon is None and "R-0139" in r.guarantee.results


def test_time_limit_goes_through_the_core():
    _, a = small()
    T, A = ga.tube_masks(a.relation.witness.tube, TARGET, AVOID)
    short = core.probability_bounds(a, 3, target=T, avoid=A)
    long = ga.guided_reach_avoid(a, T, A, change=1e-9)
    assert np.all(short.lower <= long.lower + 1e-7) and short.lower[1] < long.lower[1]


def test_masks_and_touching_cells():
    _, a = small()
    tube = a.relation.witness.tube
    T, A = ga.tube_masks(tube, core.Box([1.0], [3.0]), core.Box([-4.0], [-3.0]))
    np.testing.assert_array_equal(np.flatnonzero(T), [5, 6])
    np.testing.assert_array_equal(np.flatnonzero(A), [0, 1, 8])  # cell 1 touches, 8 is outside
    with pytest.raises(ValueError, match="masks"):
        ga.guided_reach_avoid(a, T[:-1])
    # everything decided: nothing to do
    r = ga.guided_reach_avoid(a, np.ones(9, bool), upper=True)
    np.testing.assert_array_equal(r.lower, [1] * 8 + [0])


def test_plain_data():
    _, a = small()
    assert a.relation.witness.to_dict()["active"] == 8
    assert a.relation.interface.to_dict()["n_inputs"] == 3
    assert len(a.relation.interface.concrete_inputs([9.0], 8, 0)) == 3


def integrator(periodic=()):
    """x+ = x + u without noise on four cells of width 1; inputs 0 and 1."""
    box = core.Box([0.0], [4.0])
    nominal = core.DiscreteTimeSystem(lambda x, v, w: x + v, box, core.Box([0.0], [1.0]))
    noise = GaussianNoise(std=[1.0])
    system = core.StochasticSystem.from_nominal(
        nominal, noise, scale=[0.0], nominal_box=lambda a, b, c, d: (a + c, b + d)
    )
    grid = RectangularPartition.uniform([0], [4], [4])
    return system, ga.full_tube(grid, [[0.0], [1.0]], periodic)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cpp", marks=needs_kernel)])
def test_a_box_that_ends_on_an_edge(backend):
    """R-0139, item 5: states of [0, 1) go to [1, 2) under u = 1. Closed boxes also count [2, 3)."""
    V = np.array([1.0, 5, 2, 0, -9])  # four cells and the outside

    def means(open_axes, periodic=()):
        system, tube = integrator(periodic)
        a = ga.guided_abstraction(system, tube, noise_cells=1, open_axes=open_axes)
        return a.abstract.stochastic_transitions().mean(V, True, backend=backend)[:8]

    # per cell: u = 0, u = 1, largest value
    np.testing.assert_allclose(means(()), [5, 5, 5, 2, 2, 0, 0, 0])
    np.testing.assert_allclose(means((0,)), [1, 5, 5, 2, 2, 0, 0, 0])
    np.testing.assert_allclose(means((0,), (0,)), [1, 5, 5, 2, 2, 0, 0, 1])


def test_noise_never_ends_on_an_edge():
    """x+ = u + w, w uniform on [0, 1]: from u = 1 every run lands in the cell [1, 2)."""
    box, one = core.Box([0.0], [4.0]), core.Box([0.0], [1.0])
    nominal = core.DiscreteTimeSystem(lambda x, v, w: v, box, one)
    system = core.StochasticSystem.from_nominal(
        nominal, UniformNoise([0.0], [1.0]), nominal_box=lambda a, b, c, d: (c, d)
    )
    tube = ga.full_tube(RectangularPartition.uniform([0], [4], [4]), [[1.0]])
    a = ga.guided_abstraction(system, tube, noise_cells=2)
    V = np.array([0.0, 1, 0, 0, 0])
    assert a.abstract.stochastic_transitions().mean(V)[0] == pytest.approx(1, abs=1e-9)


def test_open_axes_keep_the_last_closed_cell_sound():
    """The upper edge of the grid belongs to the last cell and stays a possible state."""
    system, tube = integrator()
    shifted = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, v, w: x - v, *(system.state_space, system.input_space)),
        GaussianNoise(std=[1.0]), scale=[0.0], nominal_box=lambda a, b, c, d: (a - d, b - c),
    )  # fmt: skip
    a = ga.guided_abstraction(shifted, tube, noise_cells=1, open_axes=0)
    model = a.abstract.stochastic_transitions().explicit()
    # x = 4 goes to 3, which lies in the last cell
    q = tube.state_of([[4.0]])[0]
    V = np.array([0.0, 0, 0, 1, 0])
    assert q == 3 and tube.state_of([[3.0]])[0] == 3
    assert model.mean(V, True, pairs=np.array([q * 2 + 1]))[0] == 1


# ------------------------------------------------------------------ found in the reviews
@needs_kernel
@pytest.mark.parametrize("cells", [10, 50, 100, 128])
def test_states_cut_off_at_the_top_stay_in_the_last_cell(cells):
    """x+ = min(x + 0.2, 0.5): every run reaches the last cell, however edges are rounded."""
    box = core.Box([-0.5], [0.5])

    def f(x, v):
        return np.minimum(x + v, 0.5)

    system = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, v, w: f(x, v), box, box),
        GaussianNoise(std=[0.0]), nominal_box=lambda a, b, c, d: (f(a, c), f(b, d)),
    )  # fmt: skip
    tube = ga.full_tube(RectangularPartition.uniform([-0.5], [0.5], [cells]), [[0.2]])
    for open_axes in ((), 0):
        a = ga.guided_abstraction(system, tube, noise_cells=1, open_axes=open_axes)
        target = np.arange(cells + 1) == cells - 1
        r = ga.guided_reach_avoid(a, target)
        np.testing.assert_allclose(r.lower[:-1], 1)
        V = np.append(np.ones(cells), 0.0)
        model = a.abstract.stochastic_transitions()
        np.testing.assert_allclose(model.mean(V), model.explicit().mean(V), atol=1e-12)


def test_states_on_edges_follow_the_model():
    """0.5 + 0.1 is just below the stored edge 0.6: the state is still read as on the edge."""
    grid = RectangularPartition.uniform([0], [1], [10])
    cells = ga.grid_cells(grid, [[0.5 + 0.1], [1.0], [0.0], [1.001], [-0.001], [np.nan], [np.inf]])
    np.testing.assert_array_equal(cells, [6, 9, 0, -1, -1, -1, -1])
    np.testing.assert_array_equal(ga.grid_cells(grid, [[1.0], [2.05], [-0.05]], (0,)), [0, 0, 9])


def test_clipped_grid_is_refused():
    grid = core.finite_model.rectangular.ClippedGrid.centred(core.Box([0], [4]), [5])
    with pytest.raises(ValueError, match="border"):
        ga.full_tube(grid, [[1.0]])


def test_noise_range_must_hold_noise():
    system, _ = small()
    tube = ga.full_tube(RectangularPartition.uniform([-4], [4], [8]), inputs(1))
    with pytest.raises(ValueError, match="n_std"):
        ga.guided_abstraction(system, tube, noise_cells=4, n_std=0)


def test_sets_on_a_periodic_axis_are_described_inside_the_grid():
    grid = RectangularPartition.uniform([-np.pi, 0], [np.pi, 1], [32, 2])
    tube = ga.full_tube(grid, [[0.0]], periodic=(0,))
    with pytest.raises(ValueError, match="periodic axis"):
        ga.tube_masks(tube, core.Box([-1, 0], [0, 1]), core.Box([3.2, 0], [4, 1]))
    # up to the end of the grid, or free on that axis: fine
    T, A = ga.tube_masks(tube, core.Box([-1, 0], [np.pi, 1]), core.Box([-100, 0.7], [100, 0.9]))
    assert T.sum() > 0 and A[:-1].sum() == 32


def test_a_huge_box_of_one_input_does_not_hide_the_others():
    box = core.Box([0.0], [4.0])
    system = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, v, w: 0 * x + 1.2, box, core.Box([0.0], [1.0])),
        GaussianNoise(std=[0.0]),
        nominal_box=lambda a, b, c, d: (0 * a + 1, 1.5 + 1e20 * d),
    )  # fmt: skip
    tube = ga.full_tube(RectangularPartition.uniform([0], [4], [4]), [[0.0], [1.0]])
    r = ga.guided_reach_avoid(
        ga.guided_abstraction(system, tube, noise_cells=1), core.Box([1], [2])
    )
    np.testing.assert_allclose(r.lower[:-1], 1)


def test_sets_and_the_seam_of_periodic_axes():
    grid = RectangularPartition.uniform([0, 0], [4, 4], [4, 4])
    tube = ga.full_tube(grid, [[1.0]], periodic=(0, 1))
    with pytest.raises(ValueError, match="periodic axis"):  # beyond the grid on both axes at once
        ga.tube_masks(tube, core.Box([2, 2], [3, 3]), core.Box([5, 5], [6, 6]))
    # 4 is the same angle as 0
    A = ga.tube_masks(tube, core.Box([2, 0], [3, 1]), core.Box([3.5, 1.2], [4, 1.8]))[1]
    np.testing.assert_array_equal(np.flatnonzero(A), [1, 13, 16])


def test_fine_grids_and_wrong_dimensions():
    grid = RectangularPartition.uniform([-np.pi], [np.pi], [300_000])
    tube = ga.Tube(grid, [0, 299_999], [[0.0]], [[0], [0]])
    np.testing.assert_array_equal(tube.state_of([[-np.pi], [np.pi], [0.0]]), [0, 1, 2])
    with pytest.raises(ValueError, match="1 entries"):
        tube.state_of([[0.0, 1.0]])


def test_unsafe_sets_that_end_on_a_rounded_edge():
    # the edge between cells 2 and 3 is stored as 0.30000000000000004, and 0.3 is read as cell 3
    grid = RectangularPartition.uniform([0], [1], [10])
    tube = ga.full_tube(grid, [[1.0]])
    assert tube.state_of([[0.3]])[0] == 3
    A = ga.tube_masks(tube, core.Box([0.8], [0.9]), core.Box([0.25], [0.3]))[1]
    np.testing.assert_array_equal(np.flatnonzero(A), [2, 3, 10])
    for n in (10, 20, 50, 100):
        tube = ga.full_tube(RectangularPartition.uniform([0], [1], [n]), [[1.0]])
        for j in range(1, n):
            A = ga.tube_masks(tube, core.Box([2], [3]), core.Box([(j - 0.5) / n], [j / n]))[1]
            assert A[tube.state_of([[j / n]])[0]]


def test_unsafe_sets_at_the_rounded_seam():
    tube = ga.full_tube(RectangularPartition.uniform([-2], [-0.9], [4]), [[1.0]], periodic=(0,))
    target = core.Box([-1.6], [-1.5])
    A = ga.tube_masks(tube, target, core.Box([-0.95], [-0.9]))[1]
    assert A[tube.state_of([[-0.9]])[0]]
    # a point on an edge, two turns away
    tube = ga.full_tube(RectangularPartition.uniform([0], [4], [4]), [[1.0]], periodic=(0,))
    with pytest.raises(ValueError, match="periodic axis"):
        ga.tube_masks(tube, core.Box([1], [2]), core.Box([10], [10]))


def test_grids_with_cells_of_different_size_are_refused():
    grid = ClippedGrid([[0, 1, 1.5, 3, 4]], [0], [4])
    with pytest.raises(ValueError, match="uniform"):
        ga.full_tube(grid, [[1.0]])
