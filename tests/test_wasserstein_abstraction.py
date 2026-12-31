"""Gracia et al. 2023/2025: noise laws in a Wasserstein ball (R-0128)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    IntervalTransitions,
    LinearSystem,
    SampledNoise,
    StochasticSystem,
    interval_abstraction,
    probability_bounds,
)
from ddma.core.finite_model.random_abstraction import CellOrOutside, next_state_law
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.wasserstein_abstraction import (
    EmpiricalNoise,
    TransportTransitions,
    WassersteinBall,
    wasserstein_abstraction,
)

linprog = pytest.importorskip("scipy.optimize").linprog

GRID = RectangularPartition([np.linspace(0, 1, 11), np.linspace(0, 1, 9)])
FINE = RectangularPartition([np.linspace(0, 1, 21)] * 2)
INPUTS = np.array([[0.4, 0.25], [0.1, 0.25], [0.25, 0.4]])
GOAL, SAFE = Box([0.6, 0.25], [1.0, 0.75]), Box([0.0, 0.0], [1.0, 1.0])
SAMPLES = np.random.default_rng(5).normal(0, 0.03, (7, 2))


def _nominal():
    return LinearSystem(np.eye(2) * 0.5, np.eye(2), SAFE,
                        FiniteSet(INPUTS))  # fmt: skip


def _system(noise):
    return StochasticSystem.from_nominal(_nominal(), noise)


def _abstraction(noise, X=GRID, **kw):
    return wasserstein_abstraction(_system(noise), X, FinitePointPartition(INPUTS), **kw)


def _masks():
    """The cells inside GOAL, and the outside state."""
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    inside = np.all((lo >= GOAL.lo - 1e-9) & (hi <= GOAL.hi + 1e-9), axis=1)
    return np.append(inside, False), np.append(np.zeros(GRID.n_cells, bool), True)


def _model(a):
    return a.abstract.stochastic_transitions()


def _random_model(rng, order, budget, shape=(4, 3), limited=False, sparse=0.5):
    """Random intervals on a small grid, two inputs."""
    X = RectangularPartition([np.sort(rng.random(k + 1)) for k in shape])
    n = X.n_cells + 1
    p = rng.random((n, 2, n)) * (rng.random((n, 2, n)) < sparse) + 1e-3 * np.eye(n)[:, None]
    p /= p.sum(2, keepdims=True)
    width = rng.random((n, 2, n)) * 0.3 * (p > 0)
    nominal = IntervalTransitions.from_dense(np.maximum(p - width, 0), np.minimum(p + width, 1))
    allowed = None
    if limited:
        mask = rng.random((n * 2, n)) < 0.3
        allowed = np.append(0, np.cumsum(mask.sum(1))), np.nonzero(mask)[1]
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    return TransportTransitions(nominal, lo, hi, X.lo, X.hi, order, budget, allowed)


def _distance(model, j, i):
    """c(j, i) from the definition, without the slack."""
    c = model.costs
    K = len(c.lo)
    if i == j:
        return 0.0
    if K in (i, j):
        q = min(i, j)
        return min((c.lo[q] - c.out_lo).min(), (c.out_hi - c.hi[q]).min()) ** c.order
    gap = np.maximum(np.maximum(c.lo[i] - c.hi[j], c.lo[j] - c.hi[i]), 0)
    return np.linalg.norm(gap) ** c.order


def _lowest_by_lp(model, V, pair):
    """[gracia2025efficient], Thm. 6.7: the linear program over all ways to move mass."""
    ptr, idx, lower, upper = model.nominal.table()
    at = slice(ptr[pair], ptr[pair + 1])
    n, own = model.n_states, idx[at]
    cost = np.array([[_distance(model, j, i) for i in range(n)] for j in own])
    gives = np.kron(np.eye(own.size), np.ones(n))
    bounds = np.tile([0.0, 1.0], (own.size * n, 1))
    if model._allowed is not None:
        ok = np.zeros(n, bool)
        ok[model._allowed[1][model._allowed[0][pair] : model._allowed[0][pair + 1]]] = True
        bounds[np.tile(~ok, own.size), 1] = 0.0
    r = linprog(
        np.tile(V, own.size),
        np.vstack([gives, -gives, cost.ravel()]),
        np.concatenate([upper[at], -lower[at], [model.budget]]),
        np.ones((1, own.size * n)), [1.0], bounds=bounds, method="highs",
    )  # fmt: skip
    assert r.status == 0
    return r.fun


# ------------------------------------------------------------------ the lowest mean
@pytest.mark.parametrize("order", [1, 2, 3.5])
@pytest.mark.parametrize("limited", [False, True])
def test_mean_equals_the_linear_program_of_theorem_6_7(order, limited):
    rng = np.random.default_rng(int(10 * order) + limited)
    for budget in (0.0, 1e-4, 0.003, 0.05, 5.0):
        model = _random_model(rng, order, budget, limited=limited)
        for V in (rng.random(model.n_states), rng.integers(0, 3, model.n_states) / 2.0):
            low, high = model.mean(V), model.mean(V, True)
            for pair in range(0, model.n_states * 2, 5):
                assert low[pair] == pytest.approx(_lowest_by_lp(model, V, pair), abs=1e-7)
                assert high[pair] == pytest.approx(-_lowest_by_lp(model, -V, pair), abs=1e-7)


@pytest.mark.parametrize("limited", [False, True])
def test_numpy_and_compiled_versions_agree(limited):
    pytest.importorskip("ddma._core")
    rng = np.random.default_rng(3)
    for budget in (0.0, 1e-3, 0.02, 3.0):
        model = _random_model(rng, 2, budget, limited=limited)
        V = np.round(rng.random(model.n_states), 1)  # with ties
        pairs = np.arange(model.n_states * 2)[::-1]
        for highest in (False, True):
            a, b = (model.mean(V, highest, pairs, backend) for backend in ("numpy", "cpp"))
            np.testing.assert_allclose(a, b, atol=1e-13)
            a, b = (model.extreme(V, highest, pairs, backend) for backend in ("numpy", "cpp"))
            np.testing.assert_array_equal(a[0], b[0])
            for (_, i, p), (_, j, q) in ((a, b),):
                np.testing.assert_allclose(p, q, atol=1e-12)
                np.testing.assert_array_equal(i[p > 1e-9], j[p > 1e-9])
        label = rng.integers(0, 3, model.n_states)
        want = label[pairs // 2]
        a, b = (model._label_costs(label, want, pairs, backend) for backend in ("numpy", "cpp"))
        np.testing.assert_allclose(a, b, atol=1e-13)


@pytest.mark.parametrize("limited", [False, True])
def test_extreme_distributions_attain_the_mean_and_belong_to_the_set(limited):
    rng = np.random.default_rng(8)
    for budget in (0.0, 0.004, 0.05):
        model = _random_model(rng, 2, budget, limited=limited)
        V, n = rng.random(model.n_states), model.n_states
        for highest in (False, True):
            ptr, idx, prob = model.extreme(V, highest)
            row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
            np.testing.assert_allclose(np.bincount(row, prob), 1, atol=1e-12)
            assert prob.min() >= 0
            mean = model.mean(V, highest)
            np.testing.assert_allclose(np.bincount(row, prob * V[idx]), mean, atol=1e-12)
            for pair in range(0, 2 * n, 7):
                gamma = np.bincount(idx[row == pair], prob[row == pair], n)
                assert model.contains(pair, gamma)


def test_membership_is_the_cheapest_way_to_move_the_mass():
    """One line of three cells of width 1 and a nominal law on the first: mass m moved to the third
    cell costs m * 1, to the second nothing."""
    X = RectangularPartition([np.array([0.0, 1.0, 2.0, 3.0])])
    dense = np.zeros((4, 1, 4))
    dense[:, 0, 0] = 1.0
    lo, hi = X.cell_boxes(np.arange(3))
    model = TransportTransitions(
        IntervalTransitions.from_dense(dense, dense), lo, hi, X.lo, X.hi, 2, 0.25
    )
    assert model.contains(0, [0.75, 0.0, 0.25, 0.0])
    assert model.contains(0, [0.0, 0.75, 0.25, 0.0])
    assert not model.contains(0, [0.74, 0.0, 0.26, 0.0])
    assert model.contains(0, [0.0, 0.0, 0.25, 0.75])  # the first cell touches the outside
    # a small radius does not give the nominal law back: the next cell is free
    tight = TransportTransitions(model.nominal, lo, hi, X.lo, X.hi, 2, 1e-12)
    np.testing.assert_allclose(tight.mean([1.0, 0.0, 1.0, 1.0], pairs=[0]), 0.0)
    np.testing.assert_allclose(tight.mean([1.0, 1.0, 0.0, 1.0], pairs=[0]), 1.0, atol=1e-11)


# ------------------------------------------------------------------ the abstraction
def test_every_law_in_the_ball_gives_a_distribution_of_the_model():
    """[gracia2025efficient], Prop. 5.2, for other samples at a known distance."""
    rng, radius = np.random.default_rng(1), 0.12
    a = _abstraction(WassersteinBall(SAMPLES, radius))
    model, witness = _model(a), CellOrOutside(GRID)
    tight = _model(_abstraction(WassersteinBall(SAMPLES, 0.0)))
    outside = 0
    for _ in range(12):
        move = rng.normal(size=SAMPLES.shape) * (rng.random((len(SAMPLES), 1)) < 0.5)
        size = np.sqrt((move**2).sum(1).mean())
        moved = _system(EmpiricalNoise(SAMPLES + move * radius / max(size, 1e-9)))
        for q in range(0, GRID.n_cells, 3):
            x = GRID.cell(q).sample(rng, 1)[0]
            for p in range(3):
                law = next_state_law(moved, witness, x, INPUTS[p])
                assert model.contains(3 * q + p, law)
                outside += not tight.contains(3 * q + p, law)
    assert outside > 40  # the test has teeth: without the radius it fails


def test_bounds_hold_for_simulated_runs_with_other_laws():
    rng, radius, first = np.random.default_rng(2), 0.04, np.array([0.11, 0.52])
    shift = np.array([[radius, 0.0]])  # a law on the edge of the ball
    a = _abstraction(WassersteinBall(SAMPLES * 0.4, radius), FINE)
    b = probability_bounds(a, 6, target=GOAL, safe=SAFE)
    lower, upper = b.at(first)
    assert 0.3 < lower < 0.7
    for noise in (SAMPLES * 0.4, SAMPLES * 0.4 + shift, SAMPLES * 0.4 - shift):
        plant, n, wins = _system(EmpiricalNoise(noise)), 1500, 0
        for _ in range(n):
            x = first
            for t in range(6):
                u = b.controller.choose(x, t)
                if u is None:
                    break
                x = plant.sample_step(rng, x, u)
                if not np.all((x >= 0) & (x <= 1)) or GOAL.contains(x):
                    break
            wins += bool(GOAL.contains(x))
        assert lower - 2 / np.sqrt(n) <= wins / n <= upper + 2 / np.sqrt(n)


def test_larger_balls_give_wider_bounds_that_contain_the_nominal_ones():
    target, safe = GOAL, SAFE
    known = interval_abstraction(
        _system(EmpiricalNoise(SAMPLES)), GRID, FinitePointPartition(INPUTS)
    )
    for horizon in (4, None):
        last = probability_bounds(known, horizon, target=target, safe=safe)
        for radius in (0.0, 0.02, 0.1):
            a = _abstraction(WassersteinBall(SAMPLES, radius))
            b = probability_bounds(a, horizon, target=target, safe=safe)
            assert np.all(b.lower <= last.lower + 1e-9) and np.all(b.upper >= last.upper - 1e-9)
            last = b


def test_known_support_of_the_noise_never_hurts():
    samples, W = np.clip(SAMPLES, -0.1, 0.1), Box([-0.1, -0.1], [0.1, 0.1])
    goal = dict(target=GOAL, safe=SAFE)
    free = _abstraction(WassersteinBall(samples, 0.04), FINE)
    held = _abstraction(WassersteinBall(samples, 0.04, support=W), FINE)
    for horizon in (5, None):
        a, b = (probability_bounds(m, horizon, **goal) for m in (free, held))
        assert np.all(a.lower <= b.lower + 1e-9) and np.all(b.upper <= a.upper + 1e-9)
        assert np.any(a.lower < b.lower - 0.01)
    # a law of the ball inside W still lies in the model
    model, rng = _model(held), np.random.default_rng(0)
    plant = _system(
        EmpiricalNoise(np.clip(samples + rng.normal(0, 0.03, samples.shape), -0.1, 0.1))
    )
    for q in range(FINE.n_cells):
        law = next_state_law(plant, CellOrOutside(FINE), FINE.cell(q).sample(rng, 1)[0], INPUTS[0])
        assert model.contains(3 * q, law)
    assert not model.contains(0, np.eye(FINE.n_cells + 1)[FINE.n_cells - 1])


def test_unlimited_horizon_is_the_limit_of_long_horizons():
    a = _abstraction(WassersteinBall(SAMPLES, 0.03))
    T, bad = _masks()
    model = _model(a)
    ever = model.reach_avoid_probability(T, bad, None)
    long = model.reach_avoid_probability(T, bad, 400)
    np.testing.assert_allclose(ever.lower, long.lower, atol=1e-6)
    np.testing.assert_allclose(ever.upper, long.upper, atol=1e-6)
    assert np.any((ever.lower > 0.01) & (ever.lower < 0.99))
    ever, long = model.safety_probability(~bad, None), model.safety_probability(~bad, 3000)
    np.testing.assert_allclose(ever.upper, long.upper, atol=1e-6)
    assert np.all(ever.lower <= long.lower + 1e-9)


def _line(lower, upper, n, budget, allowed=None):
    """``n`` cells of width 1 in a row with one input; intervals from dicts, other states stay."""
    X = RectangularPartition([np.arange(n + 1.0)])
    a = np.eye(n + 1)[:, None].copy()
    b = a.copy()
    for q in upper:
        a[q], b[q] = 0.0, 0.0
        for t, v in lower.items():
            a[q, 0, t] = v
        for t, v in upper[q].items():
            b[q, 0, t] = v
    lo, hi = X.cell_boxes(np.arange(n))
    nominal = IntervalTransitions.from_dense(a, b)
    return nominal, TransportTransitions(nominal, lo, hi, X.lo, X.hi, 2, budget, allowed)


@pytest.mark.parametrize("budget", [0.0, 1e-18, 1e-17])
def test_rounding_never_turns_an_avoidable_goal_into_a_certain_one(budget):
    """The adversary can keep all mass away from the goal; missing room or free mass of 1e-16 must
    not count as a move to it (R-0095, "Rounding")."""
    # ten times 0.1, and a goal state that only a rounding error could reach
    tenths = {t: 0.1 for t in range(10)}
    upper = {q: {**tenths, 11: 0.5} for q in range(10)}
    nominal, model = _line(tenths, upper, 12, budget)
    goal = np.arange(13) >= 10
    for m in (nominal, model):
        assert m.reach_avoid_probability(goal, None, None).lower[0] == 0
    # upper bounds 0.3 + 0.7 that leave no room
    row = {0: 0.3, 1: 0.7, 4: 0.6}
    ptr = np.array([0, 3, 6, 6, 6, 6, 6, 6])
    nominal, model = _line({1: 0.4}, {0: row, 1: row}, 6, budget, (ptr, [0, 1, 4] * 2))
    goal = np.arange(7) == 4
    for m in (nominal, model):
        np.testing.assert_array_equal(m.reach_avoid_probability(goal, None, None).lower[:2], 0)
    for backend in ("numpy", "auto"):
        cost = model._label_costs(goal.astype(int), np.zeros(1, int), np.array([0]), backend)
        assert cost[0] == 0


def test_lower_bounds_that_sum_to_a_little_more_than_one():
    lower = {t: v for t, v in enumerate([0.1] * 3 + [0.7 + 5e-10])}
    nominal, model = _line({**lower, 5: 0.0}, {0: {**lower, 5: 0.0}}, 6, 1e-3)
    for backend in ("numpy", "auto"):
        for highest in (False, True):
            _, _, prob = model.extreme(np.arange(7.0), highest, [0], backend)
            assert prob.min() >= 0 and prob.sum() == pytest.approx(1, abs=1e-15)


def test_safe_for_ever_with_noise_on_the_grid_lines():
    """Samples that are multiples of the cell width; the adversary's answers are distributions."""
    X = RectangularPartition([np.linspace(0, 1, 17)])
    plant = LinearSystem([[0.5]], [[1.0]], Box([0], [1]), FiniteSet([[0.25]]))
    noise = np.random.default_rng(0).integers(-2, 3, (20, 1)) / 16
    for radius, want in ((0.0, 1.0), (0.02, 0.0)):  # any radius > 0 lets a little mass leave
        system = StochasticSystem.from_nominal(plant, WassersteinBall(noise, radius))
        a = wasserstein_abstraction(system, X, FinitePointPartition([[0.25]]))
        b = probability_bounds(a, None, safe=Box([0], [1]))
        np.testing.assert_array_equal(b.lower[:-1], want)
        np.testing.assert_array_equal(b.upper[:-1], 1.0)
    held = WassersteinBall(noise, 0.02, support=Box([-0.125], [0.125]))
    system = StochasticSystem.from_nominal(plant, held)
    a = wasserstein_abstraction(system, X, FinitePointPartition([[0.25]]))
    np.testing.assert_array_equal(probability_bounds(a, None, safe=Box([0], [1])).lower[:-1], 1.0)


def test_product_gives_the_same_numbers_as_an_explicit_copy():
    """embedded() answers through the base model; checked against the linear program's data moved
    to the product by hand, and in a goal that needs memory."""
    from ddma.synthesis.finite_traces import prefix_automaton, prefix_probability

    model = _model(_abstraction(WassersteinBall(SAMPLES, 0.03)))
    n, rng = model.n_states, np.random.default_rng(4)
    pairs = np.array([4, 0, 7, 4])
    big = model.embedded(2, [1, 6, 8, 11], pairs, 3, [0, 2, 2, 1])
    V = rng.random(3 * n)
    for highest in (False, True):
        want = [model.mean(V[z::3], highest, [k])[0] for k, z in zip(pairs, [0, 2, 2, 1])]
        np.testing.assert_allclose(big.mean(V, highest), want)
        ptr, idx, prob = big.extreme(V, highest)
        row = np.repeat(np.arange(4), np.diff(ptr))
        np.testing.assert_allclose(np.bincount(row, prob * V[idx]), want, atol=1e-12)
        np.testing.assert_array_equal(idx % 3, np.array([0, 2, 2, 1])[row])
    gamma = np.bincount(idx[row == 1], prob[row == 1], 3 * n)
    assert big.contains(6, gamma) and not big.contains(6, np.roll(gamma, 1))
    can, ptr, idx = big.confined(np.zeros(3 * n, int))
    assert can.all() and ptr[-1] == idx.size
    np.testing.assert_array_equal(idx[ptr[1] : ptr[2]], np.arange(n) * 3 + 2)
    # reach-avoid as a formula on finite runs has the same value as the direct solver
    T, bad = _masks()
    direct = model.reach_avoid_probability(T, bad, None)
    got = prefix_probability(model, prefix_automaton("!bad U goal"), {"goal": T, "bad": bad})
    np.testing.assert_allclose(got.lower, direct.lower, atol=1e-6)
    np.testing.assert_allclose(got.upper, direct.upper, atol=1e-6)


def test_interval_model_of_remark_5_3_is_looser():
    model = _model(_abstraction(WassersteinBall(SAMPLES, 0.05)))
    loose, flag = model.to_intervals()
    slow = super(TransportTransitions, model).to_intervals()[0]
    for a, b in zip(loose.table(), slow.table()):
        np.testing.assert_allclose(a, b, atol=1e-13)
    assert flag
    V = np.random.default_rng(6).random(model.n_states)
    assert np.all(loose.mean(V) <= model.mean(V) + 1e-12)
    assert np.any(loose.mean(V) < model.mean(V) - 0.05)


def test_ball_around_a_gaussian_and_a_nonlinear_system():
    def step(x, u, w=None):
        return np.stack([x[:, 0] + 0.3 * np.cos(u[:, 0]), 0.5 * x[:, 1] + 0.25], 1)

    def box(xl, xh, ul, uh):
        return step(xl, ul), step(xh, uh)

    plant = DiscreteTimeSystem(step, SAFE, FiniteSet([[0.0], [np.pi]]))
    ball = WassersteinBall(GaussianNoise(0.0, std=[0.02, 0.02]), 0.01, order=1, confidence=0.9)
    system = StochasticSystem.from_nominal(plant, ball, nominal_box=box)
    a = wasserstein_abstraction(system, FINE, FinitePointPartition([[0.0], [np.pi]]))
    assert a.guarantees[0].confidence == 0.9
    b = probability_bounds(a, 5, target=GOAL, safe=SAFE)
    assert 0.3 < b.at([0.02, 0.5])[0] < 1
    assert b.guarantee.depends_on[0].confidence == 0.9


# ------------------------------------------------------------------ noise laws and refusals
def test_empirical_noise_counts_its_rows():
    noise = EmpiricalNoise([[0.0], [0.1], [0.2], [0.5]])
    np.testing.assert_allclose(noise.box_probability([[0.05]], [[0.3]], [[0.0]]), [[0.5]])
    lo, hi = noise.box_range([[0.05]], [[0.31]], [[0.0]], [[0.1]])
    np.testing.assert_allclose([lo[0, 0], hi[0, 0]], [0.5, 0.75])
    assert noise.to_dict()["type"] == "empirical_noise"


def test_empirical_noise_is_not_read_as_samples_of_an_unknown_law():
    from ddma.methods.target_point_abstraction import group_steps

    plant = LinearSystem([[0.5]], [[1.0]], Box([-1], [1]), Box([-1], [1]))
    system = StochasticSystem.from_nominal(plant, EmpiricalNoise(np.zeros((4, 1))))
    with pytest.raises(TypeError, match="noise samples"):
        group_steps(system, 2)


def test_empirical_noise_without_a_shift():
    law = EmpiricalNoise([[0.0], [1.0], [2.0], [3.0]])
    lo, hi = np.array([[0.5]]), np.array([[3.0]])
    np.testing.assert_array_equal(law.box_probability(lo, hi), [[0.75]])
    np.testing.assert_array_equal(law.box_probability(lo, hi, [[1.0]]), [[0.75]])
    np.testing.assert_array_equal(law.box_probability(lo, hi, [[2.0]]), [[0.5]])


def test_refusals():
    for bad in (dict(radius=-1), dict(radius=np.nan), dict(radius=1, order=0.5),
                dict(radius=1, confidence=0), dict(radius=1, support=Box([0], [1]))):  # fmt: skip
        with pytest.raises(ValueError):
            WassersteinBall(SAMPLES, **bad)
    ball = WassersteinBall(SampledNoise(SAMPLES), 0.1)
    assert isinstance(ball.nominal, EmpiricalNoise) and ball.budget == pytest.approx(0.01)
    assert ball.nominal.sample(np.random.default_rng(0), 3).shape == (3, 2)
    with pytest.raises(
        TypeError, match="set of laws"
    ):  # so no estimate for one law is taken for all
        _system(ball).estimate_landing(
            np.random.default_rng(0), [0.5, 0.5], INPUTS[0], GOAL, 9, 0.1
        )
    assert WassersteinBall(SAMPLES, 1e-170).budget > 0 == WassersteinBall(SAMPLES, 0).budget
    U = FinitePointPartition(INPUTS)
    with pytest.raises(TypeError, match="WassersteinBall"):
        wasserstein_abstraction(_system(SampledNoise(SAMPLES)), GRID, U)
    with pytest.raises(TypeError, match="LandingRanges"):  # not read as a known law
        interval_abstraction(_system(ball), GRID, U)
    scaled = StochasticSystem.from_nominal(_nominal(), ball, scale=[1.0, 2.0])
    with pytest.raises(TypeError, match="scale"):
        wasserstein_abstraction(scaled, GRID, U)
    model = _model(_abstraction(ball))
    ptr = model.nominal.table()[0]
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    with pytest.raises(ValueError, match="allowed"):
        TransportTransitions(model.nominal, lo, hi, GRID.lo, GRID.hi, 2, 1.0, (ptr[:-1], []))
    with pytest.raises(ValueError, match="one state per cell"):
        TransportTransitions(model.nominal, lo[1:], hi[1:], GRID.lo, GRID.hi, 2, 1.0)


def _leaving(p, room, budget, scale, allowed):
    """Eleven cells in a row; cell 5 leaves with the probabilities ``scale * p`` or a little more,
    and a budget of ``scale * budget``, for the states ``allowed``; every other state stays."""
    n, me = 11, 5
    lo = np.arange(n, dtype=float)[:, None]
    low, up = np.zeros((2, n + 1, 1, n + 1))
    q = np.arange(n + 1)
    low[q, 0, q] = up[q, 0, q] = 1
    low[me, 0], up[me, 0] = scale * p, scale * (p + room)
    low[me, 0, me], up[me, 0, me] = 1 - scale * (p + room).sum(), 1
    rows = [allowed if q == me else [q] for q in range(n + 1)]
    ptr = np.append(0, np.cumsum([len(r) for r in rows]))
    nominal = IntervalTransitions.from_dense(low, up)
    return TransportTransitions(
        nominal, lo, lo + 1, [0], [n], 2, scale * budget, (ptr, np.concatenate(rows))
    )


def test_a_tiny_way_out_decides_without_a_time_limit():
    """Only the ratio of the ways out matters in the end, so the upper number must not fall when
    all of them shrink to 1e-17 per step (F-1080, F-1186): it was 0.07 instead of 1."""
    rng, inner = np.random.default_rng(3), 0
    c = np.array([1, 3, 7, 9, 11])
    for _ in range(60):
        p, room = np.zeros((2, 12))
        p[c] = rng.random(5) * (rng.random(5) < 0.6)
        room[c] = rng.random(5) * (rng.random(5) < 0.5)
        budget = rng.choice([0, 0.1, 1.0, 3.0])
        allowed = np.union1d(np.append(rng.choice(c, 2), 5), np.flatnonzero(p + room))
        goal = np.arange(12) == rng.choice(c)
        upper = [
            _leaving(p, room, budget, s, allowed).reach_avoid_probability(goal, horizon=None).upper
            for s in (1e-3, 1e-17, 1e-19)
        ]
        inner += 0.01 < upper[0][5] < 0.99
        assert upper[1][5] >= upper[0][5] - 1e-6 and upper[2][5] >= upper[0][5] - 1e-6
    assert inner >= 20


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_relative_search_finds_tiny_gains(backend):
    p = np.zeros(12)
    p[[1, 9]] = 0.3, 0.2
    for scale in (1e-3, 1e-17):
        model = _leaving(p, 0 * p, 1.0, scale, [1, 5, 7, 9])
        V = np.zeros(12)
        V[[5, 7, 9]] = 0.5, 0.6, 1.0
        mean = model._plans(-V, np.array([5]), backend, True, np.array([-0.5]))[0]
        # 0.3 to the value 0 and 0.2 to 1, and the budget 1 lifts cell 1 (or cell 5) to 0.6 or 1
        again = model._plans(-V, np.array([5]), "numpy", True, np.array([-0.5]))[0]
        assert -mean[0] / scale == pytest.approx(-again[0] / scale, rel=1e-9)
        assert -mean[0] / scale > -0.05


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
@pytest.mark.parametrize("scale", [1, 1e-9])
@pytest.mark.parametrize("leak", [1e-6, 1e-17])
def test_large_moves_that_only_just_pay_do_not_hide_a_tiny_gain(backend, scale, leak):
    """The states 0 and 1 (value 1/2) go to each other or, with probability ``leak``, to 3 (value
    0). The budget 1.5 leak brings all of the leak back to 1 (cost 1) and with the rest 1/10 of it
    on to the goal 10 (cost 5 more): 1/20 leak above 1/2. A move from 1 to the goal pays less."""
    low = np.zeros((12, 1, 12))
    q = np.arange(12)
    low[q, 0, q] = 1
    low[0, 0, :] = 0
    low[0, 0, [0, 1, 3]] = 0.3 * (1 - leak), 0.7 * (1 - leak), leak
    lo = np.arange(11.0)[:, None]
    rows = [[0, 1, 3, 10]] + [[i] for i in range(1, 12)]
    reach = np.append(0, np.cumsum([len(r) for r in rows])), np.concatenate(rows)
    model = TransportTransitions(
        IntervalTransitions.from_dense(low, low), lo, lo + 1, [0], [11], 1, 1.5 * leak, reach
    )
    V = np.zeros(12)
    V[[0, 1, 10]] = 0.5 * scale, 0.5 * scale, scale
    mean = -model._plans(-V, np.array([0]), backend, False, -V[[0]])[0][0]
    assert mean == pytest.approx(leak * scale / 20, rel=1e-6, abs=0)
    assert mean >= leak * scale / 20 * (1 - 1e-9)
    assert model.excess(V, V[[0]], np.array([0]))[0] == pytest.approx(mean, rel=1e-6, abs=0)


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_a_gain_too_small_for_a_double_is_not_zero(backend):
    """A way out of probability 1e-200 to a value of 1e-150: their product is 0 as a float."""
    low, up = np.zeros((2, 10, 1, 10))
    q = np.arange(10)
    low[q, 0, q] = up[q, 0, q] = 1
    low[4, 0, 4], up[4, 0, 7] = 0, 1e-200
    lo = np.arange(9.0)[:, None]
    model = TransportTransitions(
        IntervalTransitions.from_dense(low, up), lo, lo + 1, [0], [9], 1, 0
    )
    V = np.where(q == 7, 1e-150, 0.0)
    (_, over) = model._highest_about(V, np.zeros(2), np.array([4, 5]), backend)
    assert over[0] > 0 and over[1] == 0
