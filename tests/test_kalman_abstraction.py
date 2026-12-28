"""Controllers that act on the estimate of a Kalman filter (R-0235, R-0281): the filter against
Bayes' rule, the box probabilities against other formulas and samples, and proven numbers against
exact values and simulated runs."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.core import (
    Box,
    BoxMeasurement,
    FiniteSet,
    GaussianFilter,
    GaussianNoise,
    GridLanding,
    LinearSystem,
    NoisySensor,
    StochasticSystem,
    UnionSet,
    pair_below,
    set_probability_bounds,
)
from ddma.methods.kalman_abstraction import error_margin, kalman_bounds
from ddma.methods.target_point_abstraction import group_steps

pytest.importorskip("scipy")
from scipy.special import ndtr  # noqa: E402
from scipy.stats import multivariate_normal  # noqa: E402

GRID = RectangularPartition.uniform
INF = np.inf


def linear(A, B, W, U, c=None, **options):
    A, B = np.atleast_2d(A).astype(float), np.atleast_2d(B).astype(float)
    space = Box([-INF] * len(A), [INF] * len(A))
    return StochasticSystem.from_nominal(
        LinearSystem(A, B, space, U, c=c), GaussianNoise(0.0, np.atleast_2d(W)), **options
    )


def cart(bound=10.0, start=0.0, W=1.0, V=1.0):
    """x+ = x + u + w, y = x + v; all variances 1: the example of the module."""
    system = linear(1, 1, W, Box([-bound], [bound]))
    return GaussianFilter(
        system, NoisySensor(GaussianNoise(0.0, [[V]])), GaussianNoise(start, [[1.0]])
    )


def within(x):
    """Pr(|z| <= x) for a standard normal z."""
    return 2 * ndtr(x) - 1


# ------------------------------------------------------------------ the filter
def test_filter_example_by_hand():
    F = cart()
    one = F.step(1)
    assert one.cov[0, 0] == pytest.approx(2 / 3)
    assert one.gain[0, 0] == pytest.approx(2 / 3)
    assert one.spread[0, 0] == pytest.approx(4 / 3)
    # estimate 1, input 0.5: 1.5 is expected; the reading 3 pulls it two thirds of the way
    assert F.update(1, [1.0], [0.5], [3.0])[0] == pytest.approx(2.5)


def test_filter_is_bayes_rule():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 1))
    C, G = rng.normal(size=(2, 3)), rng.normal(size=(3, 2))
    V, S0 = np.diag([0.3, 0.5]), np.diag([1.0, 2.0, 0.5])
    q, w, v = np.array([1.0, 0, 2]), np.array([0.5, -1]), np.array([0.2, 0.1])
    space = Box([-INF] * 3, [INF] * 3)
    system = StochasticSystem.from_nominal(
        LinearSystem(A, B, space, Box([-1], [1]), c=q), GaussianNoise(w, np.eye(2)), noise_matrix=G
    )
    F = GaussianFilter(
        system, NoisySensor.linear(C, GaussianNoise(v, V)), GaussianNoise([1.0, 2, 3], S0)
    )
    u, y = np.array([0.7]), np.array([1.0, -1.0])
    # condition the joint law of (x_1, y_1) on y_1 = y
    P = A @ S0 @ A.T + G @ G.T
    ahead = A @ [1.0, 2, 3] + B @ u + q + G @ w
    gain = P @ C.T @ np.linalg.inv(C @ P @ C.T + V)
    assert np.allclose(F.update(1, F.start.mean, u, y), ahead + gain @ (y - C @ ahead - v))
    assert np.allclose(F.step(1).cov, P - gain @ C @ P)
    # what the estimate gains in spread the error loses
    assert np.allclose(F.step(1).cov + F.step(1).spread, P)
    assert F.step(1).factor.shape == (3, 2)
    assert np.allclose(F.mean_system(1).law.cov, F.step(1).spread)


def test_filter_refuses():
    ok, start = cart(), GaussianNoise(0.0, [[1.0]])
    with pytest.raises(TypeError, match="NoisySensor"):
        GaussianFilter(ok.system, BoxMeasurement(1, 0.1), start)
    with pytest.raises(TypeError, match="cut-off"):
        cut = GaussianNoise(0.0, [[1.0]], support=Box([-1], [1]))
        GaussianFilter(ok.system, NoisySensor(cut), start)
    with pytest.raises(ValueError, match="without any randomness"):
        still = linear(1, 1, 0.0, Box([-1], [1]))
        GaussianFilter(
            still, NoisySensor(GaussianNoise(0.0, [[0.0]])), GaussianNoise(0.0, [[0.0]])
        ).step(1)
    with pytest.raises(TypeError, match="linear"):
        GaussianFilter("no system", ok.seen, start)


# ------------------------------------------------------------------ box probabilities
def test_pair_below_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(60):
        rho = rng.choice([0.999, 0.5, 0.0, -0.5, -0.999])
        h, k = rng.choice([0.0, 1.0, -1.0, 0.3, -2.5], 2)
        expected = multivariate_normal.cdf(
            [h, k], [0, 0], [[1, rho], [rho, 1]], abseps=1e-10, releps=1e-10
        )
        assert pair_below(h, k, rho, np.sqrt(1 - rho**2)) == pytest.approx(expected, abs=1e-9)
    assert pair_below(0, 0, 0.5, np.sqrt(0.75)) == pytest.approx(1 / 3)
    assert pair_below(INF, 0.3, 0.5, np.sqrt(0.75)) == pytest.approx(ndtr(0.3))
    assert pair_below(-INF, 0.3, 0.5, np.sqrt(0.75)) == 0
    # tiny limits with different signs
    assert pair_below(1e-200, -1e-200, 0.5, np.sqrt(0.75)) == pytest.approx(1 / 3)
    # equal and opposite coordinates
    assert pair_below(0.3, 1.0, 1.0, 0.0) == pytest.approx(ndtr(0.3))
    assert pair_below(0.3, 0.1, -1.0, 0.0) == pytest.approx(ndtr(0.3) - ndtr(-0.1))


@pytest.mark.parametrize(
    "F",
    [
        [[1.0, 0], [0, 0], [0.5, 0.2]],  # a coordinate that never moves between two that do
        [[0.8, 0], [0, 0.6], [-0.3, 0]],  # one reading moves two coordinates, in one direction
    ],
)
def test_grid_landing_against_samples(F):
    X = RectangularPartition([np.linspace(-2, 2, 6), np.linspace(-1, 1, 4), np.linspace(-1, 2, 4)])
    points = [[0.0, 0.5], [-0.5, 0.5], [0.1]]
    value = np.random.default_rng(2).random(X.shape)
    means = GridLanding(F, X.edges, points).mean(value)
    jump = np.random.default_rng(3).standard_normal((200_000, 2)) @ np.transpose(F)
    for i, j in np.ndindex(2, 2):
        z = jump + [points[0][i], points[1][j], 0.1]
        z = z[X.contains(z)]
        assert means[i, j, 0] == pytest.approx(value.ravel()[X.index_of(z)].sum() / 2e5, abs=5e-3)


def test_grid_landing_refuses_three():
    with pytest.raises(ValueError, match="depend on each other"):
        GridLanding(np.ones((3, 1)), [[0, 1]] * 3, [[0.5]] * 3)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_set_bounds_contain_every_centre(n):
    rng = np.random.default_rng(n)
    root = rng.normal(size=(n, n))
    cov = root @ root.T
    S = UnionSet([Box([-1] * n, [1] * n), Box([2] + [-INF] * (n - 1), [3] * n)])
    lo = rng.uniform(-1, 1, (4, n))
    hi = lo + 0.4
    least, most = set_probability_bounds(cov, S, lo, hi)
    noise = rng.multivariate_normal(np.zeros(n), cov, 40_000)
    for q in range(4):
        for t in rng.random((8, n)):
            p = S.contains(noise + lo[q] + t * (hi[q] - lo[q])).mean()
            assert least[q] - 0.01 <= p <= most[q] + 0.01
    if n < 3:  # for a single centre and up to two coordinates the numbers are exact
        a, b = set_probability_bounds(cov, S, lo, lo)
        assert np.allclose(a, b, atol=1e-9)


def test_error_margin():
    assert error_margin([[1.0]], 0.95) == pytest.approx(1.95996, abs=1e-4)
    assert error_margin(np.eye(2), 0.95) == pytest.approx(2.2365, abs=1e-3)
    assert error_margin([[0.0]], 0.95) == 0.0
    # dependent coordinates: the margin is only larger than needed (Sidak)
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    e = error_margin(cov, 0.95)
    z = np.random.default_rng(0).multivariate_normal([0, 0], cov, 100_000)
    assert np.mean(np.all(np.abs(z) <= e, axis=1)) > 0.95
    with pytest.raises(ValueError):
        error_margin([[1.0]], 1.0)


# ------------------------------------------------------------------ proven numbers
def test_one_step_is_exact():
    """One step and a target: whatever the reading says, x_1 = u + x_0 + w has variance 2, so
    steering to the middle succeeds with probability Pr(|z| <= 1 / sqrt 2) = 0.5205."""
    r = kalman_bounds(cart(), GRID([-8], [8], [161]), 1, target=Box([-1], [1]), targets=[[0.0]])
    # at once: Pr(|x_0| <= 1) = 0.683 is better, and the controller stops
    assert r.proven == pytest.approx(within(1.0), abs=0.002)
    far = kalman_bounds(
        cart(start=5.0), GRID([-8], [8], [161]), 1, target=Box([-1], [1]), targets=[[0.0]]
    )
    exact = within(1 / np.sqrt(2))
    assert exact - 0.005 < far.proven <= exact
    assert far.guarantee.claim.specification == "reach-avoid-known"


def test_no_step_and_safety():
    safe = Box([-2], [2])
    r = kalman_bounds(cart(), GRID([-3], [3], [301]), 0, safe=safe)
    assert r.proven == pytest.approx(within(2.0), abs=1e-3)
    # steps 0 and 1 with a target for the estimate at 0: the two risks add up
    r = kalman_bounds(cart(), GRID([-9], [9], [301]), 1, safe=safe, targets=[[0.0]])
    both = 1 - (1 - within(2.0)) - (1 - within(np.sqrt(2)))
    assert both - 0.01 < r.proven <= both
    x, _, ended = r.controller.simulate(40_000, np.random.default_rng(0))
    assert np.mean(np.all(np.abs(x) <= 2, axis=(1, 2)) & (ended == 1)) >= r.proven


def test_target_inside_a_set_to_avoid_is_paid_for():
    """The target [-1, 1] overlaps the set to avoid [0, 3]: only [-1, 0) counts."""
    r = kalman_bounds(cart(), GRID([-6], [6], [301]), 0, target=Box([-1], [1]), avoid=Box([0], [3]))
    at = r.at([[-1.0], [0.0], [50.0]])
    true = ndtr(1.0) - ndtr(0.0)  # state in [-1, 0) when the estimate is -1; the same when it is 0
    assert 0 < at[0] <= true and 0 < at[1] <= true
    assert at[2] == 0.0


def test_finite_inputs_heater():
    nominal = LinearSystem(
        [[0.9833]], [[0.8]], Box([-INF], [INF]), FiniteSet([[0.0], [1.0]]), c=[0.1]
    )
    room = StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, std=[0.5]))
    F = GaussianFilter(
        room, NoisySensor(GaussianNoise(0.0, std=[1.0])), GaussianNoise(20.0, std=[0.5])
    )
    safe = Box([17.5], [22.0])
    r = kalman_bounds(F, GRID([15], [24.5], [95]), 4, safe=safe, inputs=[[0.0], [1.0]])
    x, _, _ = r.controller.simulate(20_000, np.random.default_rng(0))
    share = np.mean(np.all((x >= 17.5) & (x <= 22), axis=(1, 2)))
    assert 0.75 < r.proven <= share + 0.01


def drone(f=1.0):
    A = np.array([[1, 0.95], [0, 0.9]])
    one = linear(A, [[0.48], [0.94]], f * np.diag([0.1, 0.02]), Box([-4], [4]))
    return GaussianFilter(
        group_steps(one, 2),
        NoisySensor.linear([[1, 0]], GaussianNoise(0.0, [[0.1 * f]])),
        GaussianNoise([-8.0, 0.0], np.diag([2.0, 0.01])),
    )


@pytest.mark.parametrize("account", ["risk", "margins"])
def test_position_sensor_against_runs(account):
    """Only the position is read: the estimate of the speed jumps together with it."""
    target, avoid = Box([5, -INF], [11, INF]), Box([-2, -INF], [-1, INF])
    F = drone()
    assert np.linalg.matrix_rank(F.step(1).spread, tol=1e-12) == 1
    r = kalman_bounds(
        F, GRID([-11, -3.75], [11, 3.75], [22, 5]), 8, target=target, avoid=avoid, account=account
    )
    x, _, ended = r.controller.simulate(20_000, np.random.default_rng(0))
    good = ended >= 0
    good[good] = target.contains(x[good, ended[good]])
    good &= ~avoid.contains(np.nan_to_num(x, nan=99.0).reshape(-1, 2)).reshape(len(x), -1).any(1)
    assert 0.5 < r.proven <= good.mean() + 0.01
    assert (r.loss > 0) == (account == "margins")


def test_risk_beats_margins_on_fine_cells():
    """With fine parts the default proves at least as much as the source here (R-0281)."""
    F, X = drone(), GRID([-11, -3.75], [11, 3.75], [22, 5])
    goal = dict(target=Box([5, -INF], [11, INF]), avoid=Box([-2, -INF], [-1, INF]))
    old = kalman_bounds(F, X, 6, account="margins", **goal)
    values = [kalman_bounds(F, X, 6, pieces=m, **goal).proven for m in (1, 4, 16)]
    assert values[0] <= values[1] <= values[2]
    assert values[2] > old.proven


def test_input_set_of_the_system_counts():
    """The random system may have a smaller input set than the system it was made from."""
    wide = cart(start=5.0)
    small = replace(wide.system, input_space=Box([-0.1], [0.1]))
    F = GaussianFilter(small, wide.seen, wide.start)
    goal = dict(target=Box([-1], [1]), targets=[np.linspace(-8, 8, 161)])
    r = kalman_bounds(F, GRID([-8], [8], [161]), 3, **goal)
    assert r.proven < 0.05 < kalman_bounds(wide, GRID([-8], [8], [161]), 3, **goal).proven
    assert F.mean_system(1).input_space is small.input_space


def test_simulate_from_a_given_state():
    r = kalman_bounds(cart(), GRID([-6], [6], [61]), 2, safe=Box([-3], [3]))
    x, m, _ = r.controller.simulate(5, np.random.default_rng(0), x0=[0.5])
    assert x.shape == m.shape == (5, 3, 1) and np.all(x[:, 0] == 0.5)
    with pytest.raises(ValueError, match="x0"):
        r.controller.simulate(5, np.random.default_rng(0), x0=[[0.5], [1.0]])


def test_a_coordinate_that_stays_on_an_edge():
    """Rounding decides on which side it lands, so the worse side counts."""
    landing = GridLanding([[0.0]], [[0.0, 1.0, 2.0]], [[1.0, 1.5]])
    assert np.allclose(landing.mean([0.2, 0.7]), [0.2, 0.7])
    assert np.allclose(landing.mean([0.7, 0.2]), [0.2, 0.2])


def test_refusals():
    F, X = cart(), GRID([-3], [3], [6])
    for options, error in (
        ({}, ValueError),
        ({"target": Box([0, 0], [1, 1])}, ValueError),
        ({"safe": Box([0], [1]), "account": "margins"}, NotImplementedError),
        ({"safe": Box([0], [1]), "account": "x"}, ValueError),
        ({"safe": Box([0], [1]), "pieces": 0}, ValueError),
        ({"safe": Box([0], [1]), "inputs": [[0.0]], "targets": [[0.0]]}, ValueError),
    ):
        with pytest.raises(error):
            kalman_bounds(F, X, 2, **options)
    slow = GaussianFilter(
        linear([[1, 1], [0, 1]], [[0.5], [1]], np.eye(2), Box([-1], [1])),
        NoisySensor(GaussianNoise(0.0, np.eye(2))),
        GaussianNoise(0.0, np.eye(2)),
    )
    with pytest.raises(ValueError, match="group"):
        kalman_bounds(slow, GRID([-1, -1], [1, 1], [2, 2]), 2, safe=Box([-1, -1], [1, 1]))


# ------------------------------------------------------------------ without a time limit (R-0283)
def successes(r, target, avoid, runs=20_000, steps=300):
    """``(share of successful runs, share still going)`` in simulated runs."""
    x, _, ended = r.controller.simulate(runs, np.random.default_rng(0), steps=steps)
    good = ended >= 0
    good[good] = target.contains(x[good, ended[good]])
    there = np.isfinite(x[:, :, 0])
    hit = np.zeros(there.shape, bool)
    hit[there] = avoid.contains(x[there])
    good &= ~hit.any(axis=1)
    return good.mean(), np.mean((ended < 0) & np.isfinite(x[:, -1, 0]))


def test_late_steps_by_hand():
    """a = 1, all variances 1: the covariance ends at (sqrt(5) - 1)/2, the jump has variance 1."""
    late = cart().late_steps()
    assert late.cov[0, 0] == pytest.approx((np.sqrt(5) - 1) / 2, abs=1e-12)
    assert abs(late.factor[0, 0]) == pytest.approx(1.0, abs=1e-12)
    assert np.all(late.near == 0) and np.all(late.jump_near == 0)
    assert 0 < late.miss < 1e-11 and 0 < late.jump_miss < 1e-11


@pytest.mark.parametrize("tolerance", [1e-13, 1e-6, 1e-3])
def test_late_steps_cover_what_follows(tolerance):
    """The promised distance is at least the exact total variation distance (one coordinate), and
    in the case of distances at least 16 standard deviations of the difference."""
    F = cart()
    late = F.late_steps(tolerance)
    for k in range(late.first, late.first + 40):
        for exact, ours, miss in (
            (F.step(k).cov, late.cov, late.miss),
            (F.step(k + 1).spread, late.factor @ late.factor.T, late.jump_miss),
        ):
            a, b = np.sqrt(sorted([float(exact[0, 0]), float(ours[0, 0])]))
            if b - a > 1e-12:
                z = np.sqrt(2 * np.log(b / a) / (1 / a**2 - 1 / b**2))  # equal densities
                assert 2 * (ndtr(z / a) - ndtr(z / b)) <= miss
    F = drone()
    late = F.late_steps(tolerance)
    assert np.all(late.jump_near > 0) and late.jump_miss < 1e-13
    for k in range(late.first, late.first + 40):
        gap = np.abs(np.diag(F.step(k + 1).spread - late.factor @ late.factor.T))
        assert np.all(16 * np.sqrt(gap) <= late.jump_near)


@pytest.mark.parametrize("a, most", [(0.5, 60), (0.9, 300), (0.95, 700)])
def test_late_steps_without_process_noise(a, most):
    """The covariance shrinks to 0; what counts is the size of the start."""
    F = GaussianFilter(
        linear(a, 1, 0.0, Box([-1], [1])),
        NoisySensor(GaussianNoise(0.0, [[1.0]])),
        GaussianNoise(0.0, [[1.0]]),
    )
    late = F.late_steps()
    assert late.first < most and max(late.near.max(), late.jump_near.max()) < 1e-4


def test_late_steps_in_unmatched_units():
    big, small = 1e6, 1e-10
    cov = np.diag([big, small])
    F = GaussianFilter(
        linear(np.eye(2), np.eye(2), cov, Box([-1, -1], [1, 1])),
        NoisySensor(GaussianNoise(0.0, cov)),
        GaussianNoise(0.0, cov),
    )
    late = F.late_steps()
    limit = (np.sqrt(5) - 1) / 2
    np.testing.assert_allclose(np.diag(late.cov) / [big, small], limit, rtol=1e-10)
    assert late.miss < 1e-10 and np.all(late.near == 0)
    with pytest.raises(ValueError, match="range|settle"):
        GaussianFilter(
            linear(1, 1, 0.0, Box([-1], [1])),
            NoisySensor(GaussianNoise(0.0, [[1.0]])),
            GaussianNoise(0.0, [[1.0]]),
        ).late_steps(tolerance=0.5)


def test_unlimited_is_the_limit_of_long_times():
    F, X = cart(), GRID([-20], [20], [80])
    goal = dict(target=Box([5], [8]), avoid=UnionSet([Box([-INF], [-12]), Box([12], [INF])]))
    values = [kalman_bounds(F, X, n, **goal).proven for n in (5, 20, 80)]
    r = kalman_bounds(F, X, None, **goal)
    assert values == sorted(values)
    assert values[-1] - 1e-6 <= r.proven <= values[-1] + 2e-3
    long = kalman_bounds(F, X, 400, **goal).proven
    assert r.proven == pytest.approx(long, abs=1e-5)
    assert r.horizon is None and r.controller.endless
    assert "R-0283" in r.guarantee.results
    share, left = successes(r, goal["target"], goal["avoid"])
    assert r.proven <= share + 0.01 and left < 0.01


def test_unlimited_with_a_position_sensor():
    """The jump has rank 1: small distances pay for the late steps."""
    F, X = drone(), GRID([-11, -3.75], [11, 3.75], [22, 5])
    goal = dict(target=Box([5, -INF], [11, INF]), avoid=Box([-2, -INF], [-1, INF]))
    r = kalman_bounds(F, X, None, **goal)
    eight, long = (kalman_bounds(F, X, n, **goal).proven for n in (8, 60))
    assert eight < r.proven
    assert r.proven == pytest.approx(long, abs=1e-3)
    share, left = successes(r, goal["target"], goal["avoid"], steps=100)
    assert r.proven <= share + 0.01 and left < 0.01


def test_unlimited_heater():
    nominal = LinearSystem(
        [[0.9833]], [[0.8]], Box([-INF], [INF]), FiniteSet([[0.0], [1.0]]), c=[0.1]
    )
    room = StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, std=[0.5]))
    F = GaussianFilter(
        room, NoisySensor(GaussianNoise(0.0, std=[1.0])), GaussianNoise(17.0, std=[0.7])
    )
    goal = dict(target=Box([19.5], [22]), avoid=UnionSet([Box([-INF], [14]), Box([26], [INF])]))
    X = GRID([14], [26], [120])
    r = kalman_bounds(F, X, None, inputs=[[0.0], [1.0]], **goal)
    long = kalman_bounds(F, X, 80, inputs=[[0.0], [1.0]], **goal).proven
    assert r.proven == pytest.approx(long, abs=2e-3)
    # the controller waits for a very good estimate, which can take long
    share, left = successes(r, goal["target"], goal["avoid"], runs=4000, steps=1500)
    assert 0.5 < r.proven <= share + 0.01 and left < 0.01


def test_unlimited_refusals():
    F, X = cart(), GRID([-3], [3], [6])
    with pytest.raises(NotImplementedError, match="add up"):
        kalman_bounds(F, X, None, safe=Box([-3], [3]))
    with pytest.raises(NotImplementedError, match="margins"):
        kalman_bounds(F, X, None, target=Box([0], [1]), account="margins")
    r = kalman_bounds(F, X, None, target=Box([-1], [1]))
    with pytest.raises(ValueError, match="number of steps"):
        r.controller.simulate(5, np.random.default_rng(0))
    # a state that grows and is never read: its error never settles
    system = linear(np.diag([0.5, 1.2]), np.eye(2), np.eye(2), Box([-1, -1], [1, 1]))
    blind = GaussianFilter(
        system,
        NoisySensor.linear([[1, 0]], GaussianNoise(0.0, [[1.0]])),
        GaussianNoise(0.0, np.eye(2)),
    )
    with pytest.raises(ValueError, match="settle"):
        blind.late_steps()


# ------------------------------------------------------------------ the paper
def test_numbers_of_the_paper():
    sys.path.insert(0, str(Path(__file__).parents[1] / "reproductions"))
    try:
        import arxiv2023_badings_filter as paper
    finally:
        sys.path.pop(0)
    # package delivery with the rounding of the authors' code
    assert paper.like_the_code(16) == pytest.approx(0.028, abs=0.002)
    assert paper.like_the_code(20) == pytest.approx(0.952, abs=0.002)
    before, proven, runs, _, risk, risk_runs = paper.both(
        paper.flat_drone(1.0), paper.FLAT_CELLS, 12, paper.FLAT_TARGET, paper.FLAT_WALLS
    )
    assert before == pytest.approx(0.795, abs=0.002)  # paper 0.782
    assert risk == pytest.approx(0.969, abs=0.002)
    assert proven <= runs + 0.02 and risk <= risk_runs + 0.01
