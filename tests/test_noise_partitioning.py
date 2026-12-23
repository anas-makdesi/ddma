"""Interval models by cutting the noise into pieces (Skovbekk, Laurenti, Frew, Lahijanian 2023)."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.benchmarks import random_linear
from ddma.methods.noise_partitioning import (
    Mixture1D,
    cluster_bounds,
    component_noise_system,
    piecewise_landing_range,
    possible_noise,
    sure_noise,
)

A = random_linear.A1
SQUARE = random_linear.X
TWO_PEAKS = Mixture1D([0.5, 0.5], [core.Uniform1D(-0.05, -0.01), core.Uniform1D(0.0, 0.04)])


@pytest.fixture(scope="module")
def paper():
    """The reproduction script as a module."""
    path = Path(__file__).resolve().parents[1] / "reproductions" / "lcss2023_skovbekk.py"
    spec = importlib.util.spec_from_file_location("lcss2023_skovbekk", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def linear(laws, enters="add", rule="pieces", M=A, X=SQUARE):
    """x+ = M x with noise; the box of M x is exact for any signs."""
    P, N = np.maximum(M, 0), np.minimum(M, 0)
    nominal = core.DiscreteTimeSystem(lambda x, u, w: x @ M.T, X, core.FiniteSet([[0.0]]))
    return component_noise_system(
        nominal, core.IndependentNoise(laws), enters=enters, rule=rule,
        nominal_box=lambda a, b, u, v: (a @ P.T + b @ N.T, b @ P.T + a @ N.T),
    )  # fmt: skip


def model_of(system, shape):
    grid = RectangularPartition.uniform(system.state_space.lo, system.state_space.hi, shape)
    return grid, core.interval_abstraction(
        system, grid, core.FinitePointPartition(system.input_space)
    )


# ------------------------------------------------------------------ the intervals of the noise
def intervals(rng, k):
    """Random intervals; many have an end at 0 or are a single point."""
    v = np.sort(rng.uniform(-2, 2, (k, 2)), axis=1)
    v[rng.random(k) < 0.2, 0] = 0.0
    v[rng.random(k) < 0.1] = 0.0
    return np.sort(v, axis=1)


@pytest.mark.parametrize("enters", ["add", "multiply"])
def test_noise_intervals_against_enumeration(enters):
    rng = np.random.default_rng(0)
    t, z = intervals(rng, 200), intervals(rng, 200)
    v = np.append(np.linspace(-9, 9, 901) + 1e-4, 0.0)
    # z + v and z v are monotone in z, so the image of [z_lo, z_hi] is the interval of its ends
    ends = [e[:, None] + v if enters == "add" else e[:, None] * v for e in z.T]
    low, high = np.minimum(*ends), np.maximum(*ends)
    a, b = t[:, :1], t[:, 1:]
    every, some = (low >= a) & (high <= b), (low <= b) & (high >= a)
    s = sure_noise(*t.T, *z.T, enters)
    p = possible_noise(*t.T, *z.T, enters)
    np.testing.assert_array_equal((v >= s[0][:, None]) & (v <= s[1][:, None]), every)
    inside = [(v >= lo[:, None]) & (v <= hi[:, None]) for lo, hi in p]
    np.testing.assert_array_equal(inside[0] | inside[1], some)
    assert not np.any(inside[0] & inside[1])


def test_the_printed_formulas_hold_for_positive_numbers():
    a, b, c, d = 1.0, 2.0, 0.5, 0.8
    np.testing.assert_allclose(sure_noise(a, b, c, d, "multiply"), (a / c, b / d))
    np.testing.assert_allclose(possible_noise(a, b, c, d, "multiply")[0], (a / d, b / c))
    np.testing.assert_allclose(sure_noise(a, b, c, d), (a - c, b - d))
    np.testing.assert_allclose(possible_noise(a, b, c, d)[0], (a - d, b - c))


def test_noise_intervals_refuse_wrong_arguments():
    with pytest.raises(ValueError, match="enters"):
        sure_noise(0, 1, 0, 1, "power")
    with pytest.raises(ValueError, match="lo <= hi"):
        possible_noise(1, 0, 0, 1)
    with pytest.raises(ValueError, match="bounded"):
        sure_noise(0, 1, 0, np.inf)


# ------------------------------------------------------------------ mixtures
def test_mixture():
    law = Mixture1D([0.25, 0.75], [core.Normal1D(-1.0, 0.1), core.Uniform1D(1.0, 2.0)])
    p, err = law.mass(np.array([-np.inf, 1.5, 5.0, -np.inf]), np.array([0.0, 9.0, 6.0, np.inf]))
    np.testing.assert_allclose(p, [0.25, 0.375, 0.0, 1.0], atol=1e-12)
    assert err[3] == 0.0 and np.all(err < 1e-12)
    draws = law.sample(np.random.default_rng(1), 20000)
    assert abs(np.mean(draws < 0) - 0.25) < 0.02
    assert law.reflected().mass(-2.0, -1.5)[0] == pytest.approx(0.375)
    assert (law.lower, law.upper) == (-np.inf, np.inf)
    assert law.to_dict()["weights"] == [0.25, 0.75]
    with pytest.raises(TypeError, match="one peak"):
        law.best_start(1.0)
    for bad in (([0.5, 0.6], law.components), ([1.0], law.components), ([], [])):
        with pytest.raises(ValueError):
            Mixture1D(*bad)


# ------------------------------------------------------------------ landing ranges
LAWS = {
    "gaussian": [core.Normal1D(0.1, 0.2)] * 2,
    "cut": [core.Normal1D(0.9, 0.3, 0.5, 1.2)] * 2,
    "two peaks": [
        TWO_PEAKS,
        Mixture1D([0.3, 0.7], [core.Normal1D(-1, 0.1), core.Normal1D(1, 0.2)]),
    ],
}


@pytest.mark.parametrize("laws", LAWS.values(), ids=LAWS)
@pytest.mark.parametrize("enters", ["add", "multiply", ("add", "multiply")])
def test_ranges_contain_the_probabilities_of_every_state(laws, enters):
    M, rng = np.array([[0.7, -0.4], [0.2, 0.9]]), np.random.default_rng(3)
    lo = rng.uniform(-2, 1.5, (12, 2))
    hi = lo + rng.uniform(0.0, 0.5, (12, 2))
    t_lo = rng.uniform(-2, 1.0, (15, 2))
    t_hi = t_lo + rng.uniform(0.1, 1.5, (15, 2))
    t_lo[0], t_hi[0] = -np.inf, np.inf
    u, got = np.zeros((12, 1)), {}
    for rule in ("pieces", "shift"):
        s = linear(laws, enters, rule, M)
        r = got[rule] = s.landing_range(lo, hi, u, u, (t_lo, t_hi))
        assert np.all((r.lo >= 0) & (r.lo <= r.hi) & (r.hi <= 1))
        np.testing.assert_array_equal([r.lo[:, 0], r.hi[:, 0]], 1.0)
        for i in range(12):
            x = np.vstack([rng.uniform(lo[i], hi[i], (200, 2)), lo[i], hi[i]])
            p = s.landing_probability(x, np.zeros((len(x), 1)), (t_lo, t_hi))
            assert np.all(p >= r.lo[i] - 1e-12) and np.all(p <= r.hi[i] + 1e-12)
    # R-0125, item 3
    assert np.all(got["shift"].lo >= got["pieces"].lo - 1e-12)
    assert np.all(got["shift"].hi <= got["pieces"].hi + 1e-12)
    assert np.any(got["shift"].hi < got["pieces"].hi - 1e-3)


def test_landing_probability_against_draws():
    s, rng = linear(LAWS["two peaks"], ("multiply", "add")), np.random.default_rng(4)
    x, target = np.array([-1.5, 0.7]), core.Box([-0.02, 0.0], [0.03, 1.4])
    y = s.dynamics(np.tile(x, (40000, 1)), None, None, s.law.sample(rng, 40000))
    share = np.mean(np.all((y >= target.lo) & (y <= target.hi), axis=1))
    assert s.landing_probability(x, [0.0], target) == pytest.approx(share, abs=0.01)


def test_the_rule_for_added_noise_agrees_with_the_existing_model():
    laws = LAWS["gaussian"]
    a = linear(laws, rule="shift")
    b = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, u, w: x @ A.T, SQUARE, core.FiniteSet([[0.0]])),
        core.IndependentNoise(laws),
        nominal_box=lambda lo, hi, u, v: (lo @ A.T, hi @ A.T),
    )
    tables = [model_of(s, [6, 6])[1].abstract.stochastic_transitions().table() for s in (a, b)]
    for one, other in zip(*tables):
        np.testing.assert_allclose(one, other, atol=1e-12)


def test_pieces_leave_a_fixed_share_open_on_every_grid():
    """R-0125, item 4: images half as wide as the cells leave 1 - 0.5^2 of the mass open."""
    laws = [core.Normal1D(0.0, np.sqrt(random_linear.VARIANCE), -0.4, 0.4)] * 2
    left = {}
    for rule in ("pieces", "shift"):
        s = linear(laws, rule=rule)
        for m in (32, 128):
            h = 4.0 / m
            edges = -2 + h * np.arange(m)
            t = np.stack(np.meshgrid(edges, edges, indexing="ij"), axis=-1).reshape(-1, 2)
            q, u = np.zeros((1, 2)), np.zeros((1, 1))
            left[rule, m] = 1 - s.landing_range(q, q + h, u, u, (t, t + h)).lo.sum()
    assert left["pieces", 32] == pytest.approx(0.75, abs=0.02)
    assert left["pieces", 128] == pytest.approx(0.75, abs=0.02)
    assert left["shift", 128] < 0.35 * left["shift", 32] < 0.1


# ------------------------------------------------------------------ any pieces
def test_any_cover_of_the_noise():
    """x+ = x + v + v^2 / 2 with v uniform on [0, 1]: neither a sum nor a product."""
    lo, hi, targets = (
        np.array([[0.0], [0.3]]),
        np.array([[0.1], [0.5]]),
        ([[0.2], [0.0]], [[0.9], [2.0]]),
    )
    before = None
    for m in (4, 16, 256):
        v = np.linspace(0, 1, m + 1)
        g = v + v**2 / 2
        a, b = piecewise_landing_range(
            lo[:, None] + g[None, :-1, None],
            hi[:, None] + g[None, 1:, None],
            np.full(m, 1 / m),
            targets,
        )
        x = lo + (hi - lo) * np.linspace(0, 1, 9)
        for j in range(2):
            ends = [np.sqrt(1 + 2 * np.clip(t[j][0] - x, 0, 1.5)) - 1 for t in targets]
            p = ends[1] - ends[0]
            assert np.all(p >= a[:, j, None] - 1e-12) and np.all(p <= b[:, j, None] + 1e-12)
        if before is not None:
            assert np.all(a >= before[0] - 1e-12) and np.all(b <= before[1] + 1e-12)
        before = a, b
    np.testing.assert_allclose(before[0][:, 1], 1.0, atol=1e-12)


def test_missing_mass_may_land_anywhere():
    post = np.zeros((1, 1, 1)), np.ones((1, 1, 1))
    lo, hi = piecewise_landing_range(*post, [0.9], ([[0.0], [2.0]], [[1.0], [3.0]]))
    np.testing.assert_allclose((lo[0], hi[0]), ((0.9, 0.0), (1.0, 0.1)), atol=1e-12)
    with pytest.raises(ValueError, match="complete"):
        piecewise_landing_range(*post, [0.9], ([[0.0]], [[1.0]]), complete=True)
    for bad in ([1.2], [-0.1], [0.5, 0.5]):
        with pytest.raises(ValueError):
            piecewise_landing_range(*post, bad, ([[0.0]], [[1.0]]))


# ------------------------------------------------------------------ several cells as one target
def shares(system, x, masks_, grid, steps, runs, rng):
    """The share of runs from each row of ``x`` that reach the goal before a bad cell."""
    y = np.repeat(x, runs, axis=0)
    state = np.zeros(len(y), int)
    for k in range(steps + 1):
        if k:
            y = system.dynamics(y, None, None, system.law.sample(rng, len(y)))
        inside = np.all((y >= grid.lo) & (y <= grid.hi), axis=1)
        q = np.where(inside, grid.index_of(np.clip(y, grid.lo, grid.hi)), grid.n_cells)
        for value, mask in zip((1, 2), masks_):
            state[(state == 0) & mask[q]] = value
    return (state == 1).reshape(-1, runs).mean(axis=1)


@pytest.mark.parametrize("horizon", [None, 3])
def test_cluster_bounds(paper, horizon):
    system = linear([core.Normal1D(0.0, 0.1)] * 2)
    grid, model = model_of(system, [8, 8])
    goal, bad = paper.masks(grid, paper.GOAL, paper.AVOID)
    r = cluster_bounds(system, model, horizon, target=goal, avoid=bad)
    assert np.all(r.lower >= r.start.lower) and np.all(r.upper <= r.start.upper)
    assert np.all(r.lower <= r.upper) and r.improved.sum() > 20
    if horizon is None:
        assert (np.sum(r.start.lower >= 0.9), np.sum(r.lower >= 0.9)) == (12, 16)
    assert r.guarantee.claim == r.start.guarantee.claim
    assert "R-0125" in r.guarantee.results
    x = np.random.default_rng(5).uniform(-2, 2, (1500, 2))
    p = shares(system, x, (goal, bad), grid, horizon or 25, 200, np.random.default_rng(6))
    q = grid.index_of(x)
    assert np.all(p >= r.lower[q] - 0.17) and np.all(p <= r.upper[q] + 0.17)
    # averages over many states are far more precise
    assert p.mean() >= r.lower[q].mean() - 0.01 and p.mean() <= r.upper[q].mean() + 0.01


def shift_by_one():
    """x+ = x - 1 + small noise on [0, 3]: cell 2 goes to cell 1, cell 1 to cell 0."""
    nominal = core.DiscreteTimeSystem(
        lambda x, u, w: x - 1, core.Box([0.0], [3.0]), core.FiniteSet([[0.0]])
    )
    return component_noise_system(
        nominal, core.UniformNoise([0.0], [1e-3]), nominal_box=lambda a, b, u, v: (a - 1, b - 1)
    )


def test_a_time_limit_counts_steps():
    """R-0125, item 5: two steps are needed from [2, 3], so with one step the bounds are 0. Used
    on the numbers of the last step, Alg. 1 would give 0.99."""
    system = shift_by_one()
    grid, model = model_of(system, [3])
    goal, bad = np.array([1, 0, 0, 0], bool), np.array([0, 0, 0, 1], bool)
    one = cluster_bounds(system, model, 1, target=goal, avoid=bad)
    assert one.lower[2] == one.upper[2] == 0.0
    two = cluster_bounds(system, model, 2, target=goal, avoid=bad)
    assert two.upper[2] == pytest.approx(1.0)


def test_clusters_for_safety(paper):
    system = linear([core.Normal1D(0.0, 0.4)] * 2)
    grid, model = model_of(system, [6, 6])
    r = cluster_bounds(system, model, 5, safe=np.append(np.ones(36, bool), False))
    x = np.random.default_rng(7).uniform(-2, 2, (800, 2))
    never = np.zeros(37, bool)
    left = np.append(np.zeros(36, bool), True)
    lost = shares(system, x, (left, never), grid, 5, 200, np.random.default_rng(8))
    q = grid.index_of(x)
    assert np.all(1 - lost >= r.lower[q] - 0.17) and np.all(1 - lost <= r.upper[q] + 0.17)
    assert r.improved.any()


# ------------------------------------------------------------------ what is refused
def test_refusals():
    laws = [core.Normal1D(0.0, 0.1)] * 2
    system = linear(laws)
    with pytest.raises(ValueError, match="enters"):
        linear(laws, enters="divide")
    with pytest.raises(ValueError, match="rule"):
        linear(laws, rule="best")
    with pytest.raises(TypeError, match="independent coordinates"):
        linear(laws[:1])
    with pytest.raises(TypeError, match="log-concave"):
        nested = Mixture1D([1.0], [TWO_PEAKS])
        linear([nested, nested], rule="shift")
    with pytest.raises(TypeError, match="already has random noise"):
        component_noise_system(system, core.IndependentNoise(laws))
    nominal = core.DiscreteTimeSystem(lambda x, u, w: x, SQUARE, core.FiniteSet([[0.0]]))
    dependent = core.GaussianNoise(0.0, cov=np.array([[1.0, 0.5], [0.5, 1.0]]))
    with pytest.raises(TypeError, match="independent coordinates"):
        component_noise_system(nominal, dependent, nominal_box=lambda a, b, u, v: (a, b))
    _, model = model_of(system, [4, 4])
    goal = np.append(np.arange(16) == 0, False)
    with pytest.raises(ValueError, match="not a model"):
        cluster_bounds(linear(laws), model, 3, target=goal)
    split = core.AdaptiveBoxPartition(RectangularPartition.uniform([-2, -2], [2, 2], [4, 4]))
    other = core.interval_abstraction(system, split, core.FinitePointPartition(system.input_space))
    with pytest.raises(TypeError, match="full grid"):
        cluster_bounds(system, other, 3, target=goal)


# ------------------------------------------------------------------ the paper
def test_answers_of_figure_4d(paper):
    """One round of splitting less than the reproduction script."""
    with np.load(paper.DATA) as f:
        theirs = f["fig4d"]
    system = paper.linear(A, SQUARE, [core.Normal1D(0.0, 0.1)] * 2)
    cells, r = paper.verify(system, paper.GOAL, paper.AVOID, [16, 16], 1)
    ours, read = paper.answers(cells, r, 64), theirs >= 0
    assert np.sum(read & (ours + theirs == 1)) <= 1
    assert np.mean(ours[read] == theirs[read]) > 0.9


def test_duffing_boxes_contain_runs(paper):
    rng = np.random.default_rng(9)
    lo = rng.uniform(-2, 1.9, (50, 2))
    a, b = paper.duffing_box(lo, lo + 0.1)
    for _ in range(20):
        y = paper.duffing(lo + 0.1 * rng.random((50, 2)))[0]
        assert np.all((y >= a) & (y <= b))


def test_boxes_of_the_car_contain_successors(paper):
    system, rng = paper.car("pieces"), np.random.default_rng(10)
    lo = rng.uniform([0, 0, -2], [0.8, 0.8, 1.5], (200, 3))
    hi = lo + rng.uniform(0, 0.8, (200, 3))
    a, b = system.nominal_box(lo, hi, None, None)
    for _ in range(20):
        y = system.dynamics.nominal(lo + (hi - lo) * rng.random((200, 3)), None, None)
        assert np.all((y >= a - 1e-12) & (y <= b + 1e-12))


@pytest.mark.parametrize("rule", ["pieces", "shift"])
@pytest.mark.parametrize("enters", ["add", "multiply"])
def test_wrong_boxes_and_successors_are_refused(rule, enters):
    X, noise = core.Box([-1.0], [2.0]), core.GaussianNoise(0.0, std=[0.02])
    nominal = core.DiscreteTimeSystem(
        lambda x, u, w: np.where(x > 1, np.nan, -0.5 * x), X, core.FiniteSet([[0.0]])
    )
    for box in (
        lambda a, b, u, v: (-0.5 * a, -0.5 * b),  # ends not swapped
        lambda a, b, u, v: (a * np.nan, b * np.nan),
        lambda a, b, u, v: (a - np.inf, b),
    ):
        s = component_noise_system(nominal, noise, enters=enters, rule=rule, nominal_box=box)
        with pytest.raises(ValueError, match="nominal_box"):
            s.landing_range([[0.5]], [[1.5]], [[0.0]], [[0.0]], core.Box([-0.55], [-0.45]))
    with pytest.raises(ValueError, match="finite"):
        s.landing_probability([1.5], [0.0], core.Box([-1.0], [1.0]))
    with pytest.raises(ValueError, match="lo <= hi"):
        s.landing_probability([1.0], [0.0], ([[1.0]], [[-1.0]]))


def test_clusters_refuse_a_model_for_other_disturbances():
    def system(size):
        nominal = core.DiscreteTimeSystem(
            step, core.Box([-1.0], [1.0]), core.FiniteSet([[0.0]]),
            disturbance=core.Uncertainty(core.Box([-size], [size])), n_w=1,
        )  # fmt: skip
        return component_noise_system(
            nominal, core.GaussianNoise(0.0, std=[0.1]),
            nominal_box=lambda a, b, u, v: (0.5 * a - size, 0.5 * b + size),
        )  # fmt: skip

    def step(x, u, w):
        return 0.5 * x + (0.0 if w is None else w)

    small, big = system(0.05), system(1.0)
    big = replace(small, disturbance=big.disturbance, nominal_box=big.nominal_box)
    _, model = model_of(small, [8])
    inside = np.append(np.ones(8, bool), False)
    r = cluster_bounds(small, model, 5, safe=inside)
    assert r.lower.max() > 0.9
    # constant disturbances lie between the worst and the best case
    rng, x = np.random.default_rng(11), np.linspace(-0.99, 0.99, 34)[:, None]
    q = model.relation.witness.partition.index_of(x)
    for w in (-0.05, 0.0, 0.05):
        y, stays = np.repeat(x, 3000, axis=0), np.ones(34 * 3000, bool)
        for _ in range(5):
            y = 0.5 * y + w + rng.normal(0, 0.1, y.shape)
            stays &= np.abs(y[:, 0]) <= 1
        p = stays.reshape(34, -1).mean(axis=1)
        assert np.all(p >= r.lower[q] - 0.02) and np.all(p <= r.upper[q] + 0.02)
    with pytest.raises(ValueError, match="not a model"):
        cluster_bounds(big, model, 5, safe=inside)


def test_exact_answers_only_for_a_complete_cover():
    """The sum of the probabilities may round to a value on either side of 1."""
    p = np.array([0.19845182472407605, 0.4335740054075339, 0.054978645563731,
                  0.30875072736001813, 0.004244796944640983])  # fmt: skip
    post = np.zeros((1, 5, 1)), np.ones((1, 5, 1))
    targets = ([[0.0], [2.0]], [[1.0], [3.0]])
    for scale in (1 - 3e-16, 1.0, 1 + 3e-16):
        lo, hi = piecewise_landing_range(*post, p * scale, targets, complete=True)
        assert (lo[0, 0], hi[0, 0], lo[0, 1], hi[0, 1]) == (1.0, 1.0, 0.0, 0.0)
        lo, hi = piecewise_landing_range(*post, p * scale, targets)
        assert 1 - 1e-14 < lo[0, 0] < 1 and 0 < hi[0, 1] < 1e-14


def test_weights_are_normalised():
    law = Mixture1D([0.5 + 4e-13] * 2, [core.Uniform1D(0, 1)] * 2)
    p, err = law.mass(0.0, 0.5)
    assert abs(p - 0.5) <= err + 1e-16
