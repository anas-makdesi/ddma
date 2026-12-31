"""Schoen et al. 2024: one finite model for all parameters of a credible set (R-0145)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    FinitePointPartition,
    FiniteSet,
    IntervalTransitions,
    interval_abstraction,
    probability_bounds,
)
from ddma.core.finite_model.random_abstraction import next_state_law
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.credible_set_abstraction import (
    OverlapTransitions,
    credible_assumption,
    credible_set_abstraction,
    credible_set_system,
    overlap_error,
)
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.numerics.bayesian_regression import BayesianLinearModel

linprog = pytest.importorskip("scipy.optimize").linprog

THETA = np.array([[0.6, 0.2], [0.3, 0.7], [1.2, 0.0], [0.0, 1.4]])
NOISE = np.sqrt(0.1) * np.eye(2)
LINEAR = MonomialBasis(np.eye(4, dtype=int), 2)
GRID = RectangularPartition([np.linspace(-6, 6, 13)] * 2)
INPUTS = np.array([[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])
GOAL = Box([2, -2], [6, 2])


def _learned(N=20_000, seed=0):
    rng = np.random.default_rng(seed)
    F = np.column_stack([rng.uniform(-6, 6, (N, 2)), rng.uniform(-1, 1, (N, 2))])
    Y = F @ THETA + rng.normal(0, np.sqrt(np.diag(NOISE)), (N, 2))
    return BayesianLinearModel.fit(F, Y, NOISE, prior_variance=10.0)


MODEL = _learned()


@pytest.fixture(scope="module")
def abstraction():
    return credible_set_abstraction(MODEL, LINEAR, GRID, FinitePointPartition(INPUTS), alpha=0.1)


def _transitions(a):
    return a.abstract.stochastic_transitions()


def _random_model(rng, n=9, share=None, sparse=0.6):
    p = rng.random((n, 2, n)) * (rng.random((n, 2, n)) < sparse) + 1e-3 * np.eye(n)[:, None]
    p /= p.sum(2, keepdims=True)
    width = rng.random((n, 2, n)) * 0.3 * (p > 0)
    nominal = IntervalTransitions.from_dense(np.maximum(p - width, 0), np.minimum(p + width, 1))
    share = rng.random((n, 2)) * 0.5 if share is None else np.full((n, 2), share)
    return OverlapTransitions(nominal, share)


def _by_lp(model, V, pair):
    """min gamma V over gamma, a in the intervals, |gamma - a|_1 <= 2 delta."""
    ptr, idx, low, up = model.nominal.table()
    n, at = model.n_states, slice(ptr[pair], ptr[pair + 1])
    lower, upper = np.zeros((2, n))
    lower[idx[at]], upper[idx[at]] = low[at], up[at]
    one, zero, eye = np.ones(n), np.zeros(n), np.eye(n)
    r = linprog(
        np.concatenate([V, zero, zero]),
        np.block([[eye, -eye, -eye], [-eye, eye, -eye], [zero, zero, one]]),
        np.concatenate([zero, zero, [2 * model.error.flat[pair]]]),
        np.block([[one, zero, zero], [zero, one, zero]]), [1, 1],
        bounds=[*[(0, 1)] * n, *zip(lower, upper), *[(0, None)] * n], method="highs",
    )  # fmt: skip
    assert r.status == 0
    return r.fun


# ------------------------------------------------------------------ the form of the model
@pytest.mark.parametrize("share", [None, 0.0, 1e-3, 0.3, 1.0])
def test_mean_equals_the_linear_program(share):
    rng = np.random.default_rng(1)
    model = _random_model(rng, share=share)
    for V in (rng.random(9), rng.integers(0, 3, 9) / 2.0):
        low, high = model.mean(V), model.mean(V, True)
        for pair in range(18):
            assert low[pair] == pytest.approx(_by_lp(model, V, pair), abs=1e-8)
            assert high[pair] == pytest.approx(-_by_lp(model, -V, pair), abs=1e-8)


@pytest.mark.parametrize("n, sparse", [(9, 0.6), (80, 0.05), (80, 0.9)])
def test_numpy_and_compiled_versions_agree(n, sparse):
    pytest.importorskip("ddma._core")
    rng = np.random.default_rng(2)
    for share in (None, 0.0, 1.0):
        model = _random_model(rng, n, share, sparse)
        V = np.round(rng.random(n), 1)  # with ties
        pairs = np.arange(2 * n)[::-1]
        for highest in (False, True):
            a, b = (model.mean(V, highest, pairs, backend) for backend in ("numpy", "cpp"))
            np.testing.assert_allclose(a, b, atol=1e-13)


def test_extreme_distributions_attain_the_mean_and_belong_to_the_set():
    rng = np.random.default_rng(3)
    for share in (None, 0.0, 1.0):
        model, V = _random_model(rng, share=share), rng.random(9)
        for highest in (False, True):
            ptr, idx, prob = model.extreme(V, highest)
            mean = model.mean(V, highest)
            for k in range(18):
                at = slice(ptr[k], ptr[k + 1])
                gamma = np.bincount(idx[at], prob[at], 9)
                assert gamma @ V == pytest.approx(mean[k], abs=1e-12)
                assert model.contains(k, gamma)


def test_membership_is_the_distance_to_the_intervals():
    rng = np.random.default_rng(4)
    model = _random_model(rng, share=0.1)
    for pair in range(18):
        ptr, idx, inside = model.nominal.extreme(rng.random(9), pairs=[pair])
        inside = np.bincount(idx, inside, 9)
        other = rng.dirichlet(np.ones(9))
        distance = 0.5 * np.abs(other - inside).sum()
        mix = min(1.0, 0.0999 / distance)
        assert model.contains(pair, inside + mix * (other - inside))
        assert not OverlapTransitions(model.nominal, model.error * 0).contains(
            pair, np.eye(9)[int(np.argmin(inside))]
        )


def _line(lower, upper, share):
    """State 0 with one input: stay, or the goal 1, or the trap 2."""
    lo, hi = np.zeros((2, 3, 1, 3))
    lo[0, 0], hi[0, 0] = lower, upper
    lo[1, 0, 1] = hi[1, 0, 1] = lo[2, 0, 2] = hi[2, 0, 2] = 1.0
    return OverlapTransitions(IntervalTransitions.from_dense(lo, hi), [[share], [0.0], [0.0]])


def test_goal_without_a_time_limit():
    # stay 0.5, goal 0.5; a share d moves to the trap or stays
    d = 0.1
    model = _line([0.5, 0.5, 0], [0.5, 0.5, 0], d)
    T, A = np.eye(3, dtype=bool)[1], np.eye(3, dtype=bool)[2]
    r = model.reach_avoid_probability(T, A, None)
    # worst: d from the goal to the trap, v = 0.5 v + 0.4; best: d from staying to the goal
    assert r.lower[0] == pytest.approx(0.4 / 0.5, abs=1e-6)
    assert r.upper[0] == pytest.approx(1.0, abs=1e-6)
    # with the share as large as the way out, staying for ever is possible
    trapped = _line([0.5, 0.5, 0], [0.5, 0.5, 0], 0.5)
    assert trapped.reach_avoid_probability(T, None, None).lower[0] == 0.0
    assert model.reach_avoid_probability(T, None, None).lower[0] == pytest.approx(0.8, abs=1e-6)
    free = _line([0.5, 0.5, 0], [0.5, 0.5, 0], 0.0)
    assert free.reach_avoid_probability(T, A, None).lower[0] == pytest.approx(1.0, abs=1e-6)


def test_share_equal_to_the_way_out_up_to_rounding():
    """In doubt the run may stay: 0.1 + 0.2 != 0.3."""
    model = _line([0.7, 0.1, 0.2], [0.7, 0.1, 0.2], 0.1 + 0.2 - 1e-17)
    can, ptr, idx = model.confined([0, 1, 1], [0])
    assert can[0] and idx.tolist() == [0]
    can, _, _ = _line([0.7, 0.1, 0.2], [0.7, 0.1, 0.2], 0.29).confined([0, 1, 1], [0])
    assert not can[0]


def test_unlimited_horizon_is_the_limit_of_long_horizons():
    rng = np.random.default_rng(5)
    for share in (0.0, 0.02, 0.2):
        model = _random_model(rng, share=share)
        T, A = np.eye(9, dtype=bool)[0], np.eye(9, dtype=bool)[1]
        long, ever = (model.reach_avoid_probability(T, A, N) for N in (3000, None))
        np.testing.assert_allclose(ever.lower, long.lower, atol=1e-6)
        np.testing.assert_allclose(ever.upper, long.upper, atol=1e-6)


def test_product_and_interval_model():
    rng = np.random.default_rng(6)
    for share in (0.0, 0.15, None):
        model = _random_model(rng, share=share)
        wide, looser = model.to_intervals()
        assert looser == (share != 0.0)
        V = rng.random(9)
        assert (wide.mean(V) <= model.mean(V) + 1e-12).all()
        for q in range(9):  # the bounds are attained
            one = np.eye(9)[q]
            np.testing.assert_allclose(wide.mean(one), model.mean(one), atol=1e-12)
            np.testing.assert_allclose(wide.mean(one, True), model.mean(one, True), atol=1e-12)
        at, shift = np.arange(0, 36, 2), rng.integers(0, 2, 18)
        product = model.embedded(2, at, np.arange(18), 2, shift)
        W = rng.random(18)
        np.testing.assert_allclose(
            product.mean(W),
            [model.mean(W[z::2], pairs=[k])[0] for k, z in enumerate(shift)],
            atol=1e-13,
        )
        label = rng.integers(0, 2, 18)
        can, ptr, idx = product.confined(label)
        row = 0
        for k, z in enumerate(shift):
            want = label[at[k] // 2]
            low = model.mean((label[z::2] != want) * 1.0, pairs=[k])[0]
            assert can[k] == (low <= 1e-9)
            if can[k]:
                states = idx[ptr[row] : ptr[row + 1]]
                assert (label[states] == want).all()
                row += 1


def test_goals_that_are_decided_at_the_start():
    """Nothing is left to compute: the solvers ask about no pair at all."""
    model, every = _random_model(np.random.default_rng(12)), np.ones(9, bool)
    can, ptr, idx = model.confined(np.zeros(9), [])
    assert can.size == 0 and ptr.tolist() == [0] and idx.size == 0
    assert (model.reach_avoid_probability(every, None, None).lower == 1).all()
    assert (model.safety_probability(~every, None).upper == 0).all()


def test_disabled_pairs_and_empty_questions():
    lo = np.zeros((2, 2, 2))
    lo[0, 0] = [0.5, 0.5]
    lo[1, 1] = [0, 1]
    model = OverlapTransitions(IntervalTransitions.from_dense(lo, lo), np.full((2, 2), 0.2))
    assert model.error[0, 1] == 0 and model.mean([0.0, 1.0]).tolist() == [0.3, 0.8]
    assert model.mean([0.0, 1.0], pairs=[]).size == 0
    assert model.mean([0.0, 1.0], pairs=[], backend="numpy").size == 0
    assert model.support().enabled_mask.tolist() == model.enabled_mask.tolist()


# ------------------------------------------------------------------ the systems
def test_overlap_error_is_the_total_variation_distance():
    x = np.linspace(-12, 12, 200_001)
    for r in (0.0, 0.3, 2.0, 5.0):
        a, b = (np.exp(-0.5 * (x - c) ** 2) / np.sqrt(2 * np.pi) for c in (0, r))
        distance = 0.5 * np.abs(a - b).sum() * (x[1] - x[0])
        assert overlap_error(r) == pytest.approx(distance, abs=1e-6)


def test_every_system_of_the_credible_set_gives_a_distribution_of_the_model(abstraction):
    rng = np.random.default_rng(7)
    a, model = abstraction, _transitions(abstraction)
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    for _ in range(60):
        q, p = rng.integers(GRID.n_cells), rng.integers(len(INPUTS))
        x = lo[q] + (hi - lo)[q] * rng.random(2)
        w = rng.normal(size=8)
        w /= np.abs(w).max()  # outside the ball: read as the point on its boundary
        gamma = next_state_law(a.concrete, a.relation.witness, x, INPUTS[p], w)
        assert model.contains(q * len(INPUTS) + p, np.ravel(gamma), 1e-9)


def test_family_runs_through_the_credible_set_only():
    family = credible_set_system(MODEL, LINEAR, Box([-6, -6], [6, 6]), FiniteSet(INPUTS), alpha=0.1)
    rng = np.random.default_rng(8)
    x, u = rng.uniform(-6, 6, (4, 2)), INPUTS[:4]
    for w in rng.uniform(-1, 1, (50, 8)):
        y = family.step(x, u, np.tile(w, (4, 1)), np.zeros((4, 2)))
        theta = np.linalg.lstsq(np.hstack([x, u]), y, rcond=None)[0]
        assert MODEL.contains(theta + 1e-9 * (MODEL.mean - theta), 0.1)
    np.testing.assert_allclose(family.step(x, u, np.zeros((4, 8)), np.zeros((4, 2))),
                               np.hstack([x, u]) @ MODEL.mean)  # fmt: skip


def test_bounds_hold_for_simulated_runs_of_extreme_parameters(abstraction):
    bounds = probability_bounds(abstraction, 6, target=GOAL)
    x0 = np.array([-3.5, 1.5])
    low, high = bounds.at(x0)
    assert 0.05 < low < high
    rng = np.random.default_rng(9)
    rho = MODEL.radius(0.1)
    for z in rng.normal(size=(3, 8)):
        theta = MODEL.at(rho * z / np.linalg.norm(z))[0]
        x, hit = np.tile(x0, (3000, 1)), np.zeros(3000, bool)
        for t in range(6):
            q = np.asarray(abstraction.relation.witness.abstract_state(x)).ravel()
            p = np.where(q < GRID.n_cells, bounds.controller.policy[t, q], 0)
            u = INPUTS[np.maximum(p, 0)]
            step = np.hstack([x, u]) @ theta + rng.normal(0, np.sqrt(np.diag(NOISE)), x.shape)
            x = np.where(hit[:, None], x, step)
            hit |= np.all((x >= GOAL.lo) & (x <= GOAL.hi), axis=1)
        assert low - 0.03 <= hit.mean() <= high + 0.03


def test_guarantee_keeps_the_two_probabilities_apart(abstraction):
    bounds = probability_bounds(abstraction, 6, target=GOAL)
    assert bounds.guarantee.overall_confidence() == 1.0
    assert "R-0145" in abstraction.guarantee.results
    assumption = credible_assumption(MODEL, 0.1)
    assert assumption.confidence == pytest.approx(0.9) and not assumption.certified
    assert not credible_set_abstraction(
        MODEL, LINEAR, GRID, FinitePointPartition(INPUTS[:1]), alpha=0.1
    ).guarantee.all_assumptions()


def test_unknown_parameter_as_a_disturbance_gives_other_valid_bounds(abstraction):
    """Both models contain every system of the set; the lower bound of one lies below the upper
    bound of the other."""
    family = credible_set_system(MODEL, LINEAR, Box([-6, -6], [6, 6]), FiniteSet(INPUTS), alpha=0.1)
    other = interval_abstraction(family, GRID, FinitePointPartition(INPUTS))
    a, b = (probability_bounds(m, 6, target=GOAL) for m in (abstraction, other))
    assert (a.lower <= b.upper + 1e-9).all() and (b.lower <= a.upper + 1e-9).all()


def test_more_data_and_exact_knowledge():
    U, cells = FinitePointPartition(INPUTS), slice(0, GRID.n_cells)
    few, many = (
        credible_set_abstraction(_learned(N), LINEAR, GRID, U, alpha=0.1) for N in (200, 200_000)
    )
    assert _transitions(many).error[cells].max() < 0.1 * _transitions(few).error[cells].max()
    known = BayesianLinearModel(THETA, np.zeros((0, 0)), NOISE, np.zeros((4, 2), bool))
    exact = credible_set_abstraction(known, LINEAR, GRID, U, alpha=0.1)
    assert _transitions(exact).error.max() == 0
    assert exact.concrete.disturbance is None


@pytest.mark.parametrize("scale", [1e-9, 1e8])
def test_units_of_the_states_do_not_matter(scale):
    """The same problem with x measured in other units (one state only), and cells to match."""
    size = np.array([scale, 1.0])
    rng = np.random.default_rng(10)
    F = np.column_stack([rng.uniform(-6, 6, (5000, 2)), rng.uniform(-1, 1, (5000, 2))])
    Y = F @ THETA + rng.normal(0, np.sqrt(np.diag(NOISE)), (5000, 2))
    grow = np.append(size, [1.0, 1.0])
    prior = 10.0 * size / grow[:, None] ** 2 * size
    a = credible_set_abstraction(
        BayesianLinearModel.fit(F, Y, NOISE, prior_variance=10.0), LINEAR, GRID,
        FinitePointPartition(INPUTS), alpha=0.1,
    )  # fmt: skip
    b = credible_set_abstraction(
        BayesianLinearModel.fit(F * grow, Y * size, NOISE * size**2, prior_variance=prior), LINEAR,
        RectangularPartition([np.linspace(-6, 6, 13) * s for s in size]),
        FinitePointPartition(INPUTS), alpha=0.1,
    )  # fmt: skip
    np.testing.assert_allclose(_transitions(a).error, _transitions(b).error, rtol=1e-6)
    x, y = (probability_bounds(m, 5, target=t) for m, t in (
        (a, GOAL), (b, Box(GOAL.lo * size, GOAL.hi * size))))  # fmt: skip
    np.testing.assert_allclose(x.lower, y.lower, atol=1e-6)
    np.testing.assert_allclose(x.upper, y.upper, atol=1e-6)


def test_very_wide_grid_far_from_the_data():
    """Far out the features are large, so nothing is known: the error reaches 1, not nan."""
    X = RectangularPartition([np.concatenate([[-1e200], np.linspace(-6, 6, 5), [1e200]])] * 2)
    a = credible_set_abstraction(MODEL, LINEAR, X, FinitePointPartition(INPUTS[:2]), alpha=0.1)
    error = _transitions(a).error
    assert np.isfinite(error).all() and error[0].min() == 1.0
    lower = probability_bounds(a, 3, target=GOAL).lower
    assert lower[0] == 0.0 and np.isfinite(lower).all()


def test_nonlinear_features_and_input_cells():
    features = MonomialBasis([[1, 0, 0], [0, 1, 0], [2, 1, 0], [0, 0, 1]], 2)
    theta = np.array([[1, -0.1], [0.1, 1.09], [0, -0.09], [0, 1]])
    rng = np.random.default_rng(11)
    z = rng.uniform(-1, 1, (4000, 3)) * [3, 3, 1]
    F = features.evaluate(z)
    Y = F @ theta + rng.normal(0, np.sqrt(0.2), (4000, 2))
    model = BayesianLinearModel.fit(F, Y, 0.2 * np.eye(2), prior_variance=10.0)
    X = RectangularPartition([np.linspace(-3, 3, 9)] * 2)
    a = credible_set_abstraction(
        model, features, X, RectangularPartition([np.linspace(-1, 1, 3)]), alpha=0.1
    )
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    for _ in range(30):
        q, p = rng.integers(X.n_cells), rng.integers(2)
        x, u = lo[q] + (hi - lo)[q] * rng.random(2), np.array([p - 1 + rng.random()])
        gamma = next_state_law(
            a.concrete, a.relation.witness, x, u, rng.choice([-1.0, 1.0], model.d)
        )
        assert _transitions(a).contains(q * 2 + p, np.ravel(gamma), 1e-9)


def test_refusals():
    U = FinitePointPartition(INPUTS)
    with pytest.raises(TypeError, match="BayesianLinearModel"):
        credible_set_abstraction(None, LINEAR, GRID, U, alpha=0.1)
    with pytest.raises(TypeError, match="features"):
        credible_set_abstraction(MODEL, None, GRID, U, alpha=0.1)
    with pytest.raises(ValueError, match="4 numbers"):
        credible_set_abstraction(
            MODEL, MonomialBasis(np.eye(4, dtype=int)[:3], 2), GRID, U, alpha=0.1
        )
    with pytest.raises(ValueError, match="alpha"):
        credible_set_abstraction(MODEL, LINEAR, GRID, U, alpha=0.0)
    skew = BayesianLinearModel(MODEL.mean, MODEL.covariance, [[0.3, 0.1], [0.1, 0.3]])
    with pytest.raises(ValueError, match="diagonal"):
        credible_set_abstraction(skew, LINEAR, GRID, U, alpha=0.1)
    with pytest.raises(TypeError, match="Interval"):
        OverlapTransitions(None, 0.1)
    model = _random_model(np.random.default_rng(0))
    with pytest.raises(ValueError, match="shape"):
        OverlapTransitions(model.nominal, 0.1)
    with pytest.raises(ValueError, match="between"):
        OverlapTransitions(model.nominal, model.error + 1)
    with pytest.raises(ValueError, match="label"):
        model.confined([0, 1])
