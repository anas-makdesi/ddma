"""The gap between a random system and its noise-free copy (Jafarpour et al. 2025, R-0141)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.stats import chi2, norm

from ddma import core
from ddma.core import Box
from ddma.methods import moment_symbolic as ms
from ddma.methods import stochastic_deviation as sd

ROOT = Path(__file__).resolve().parents[1]
P = np.array([[35.68, 2.21], [2.21, 1.27]])
VERTICES = [np.array([[0.0, 1.0], [-10.0, -20.0]]), np.array([[0.0, 1.0], [-30.0, -20.0]])]


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import tac2025_jafarpour as module
    finally:
        sys.path.pop(0)
    return module


def free(n):
    return Box([-np.inf] * n, [np.inf] * n)


def linear(A, G, **kw):
    n = len(A)
    kw = {"state_space": free(n), "input_space": free(0), **kw}
    return core.LinearJumpDiffusion(A=np.array(A), G=np.array(G), **kw)


def pieces():
    """A bound with a rate and a noise size that change in time; the rate changes sign."""
    M = np.array([[2.0, 0.3], [0.3, 1.0]])
    return sd.DeviationBound(M, [0.8, -1.0, 0.0, -0.3], [0.5, 0.2, 0.0, 1.0], [0, 0.5, 1.2, 2.0])


# ---------------------------------------------------------------- the factor
@pytest.mark.parametrize("n", [1, 2, 3, 10, 40, 300])
def test_tail_lies_between_the_gaussian_tail_and_the_published_bounds(n):
    q = np.sqrt(n) * np.linspace(1.0, 3.0, 41) + np.linspace(0, 6, 41)
    tail = sd.deviation_tail(q, n)
    assert np.all(tail >= chi2.sf(q**2, n))  # Gaussian vectors meet the hypothesis
    assert np.all(np.diff(tail) <= 0) and tail[0] == 1.0
    with np.errstate(divide="ignore"):
        chernoff = np.minimum(1, np.exp(n / 2 * np.log(q**2 / n) + (n - q**2) / 2))
    assert np.all(tail <= chernoff * (1 + 1e-8))


def test_tail_in_one_dimension_is_the_cosh_bound():
    q = 3.0
    lam = np.linspace(0.1, 6, 200001)
    assert sd.deviation_tail(q, 1) == pytest.approx(np.min(np.exp(lam**2 / 2) / np.cosh(lam * q)))


def test_tail_in_three_dimensions_uses_the_average_over_the_sphere():
    q = 4.0  # the average of exp(s l_1) over the sphere in 3-D is sinh(s) / s
    lam = np.linspace(0.1, 8, 200001)
    best = np.min(np.exp(lam**2 / 2) * lam * q / np.sinh(lam * q))
    assert sd.deviation_tail(q, 3) == pytest.approx(best, rel=1e-6)


def test_the_hypothesis_is_sharp_enough_for_two_point_noise():
    # X = sum of +-1/sqrt(k) has E exp(lam X) = cosh(lam/sqrt k)^k <= exp(lam^2/2)
    x = np.random.default_rng(0).choice([-1.0, 1.0], size=(200000, 8)).sum(axis=1) / np.sqrt(8)
    for q in (1.5, 2.0, 2.8):
        assert np.mean(np.abs(x) >= q - 1e-12) <= sd.deviation_tail(q - 1e-12, 1)


@pytest.mark.parametrize("n", [1, 2, 7, 100, 2000])
@pytest.mark.parametrize("delta", [0.5, 0.1, 1e-3, 1e-12])
def test_factor_inverts_the_tail_and_beats_the_printed_ones(n, delta):
    q = sd.deviation_factor(n, delta)
    assert sd.deviation_tail(q, n) <= delta
    assert sd.deviation_tail(q * (1 - 1e-6), n) > delta
    for e in np.linspace(0.02, 0.98, 25):
        assert q <= sd.deviation_factor(n, delta, rule="liu2026", eps=e) * (1 + 1e-9)
        assert q <= sd.deviation_factor(n, delta, rule="jafarpour2025", eps=e)
    assert q >= chi2.isf(delta, n) ** 0.5


def test_printed_factors():
    e = 1 / 16
    want = np.sqrt((2 * np.log(33) * 2 + 2 * np.log(1000)) / (1 - e) ** 2)
    assert sd.deviation_factor(2, 1e-3, rule="jafarpour2025") == pytest.approx(want)
    want = np.sqrt((np.log(1 / 0.75) * 2 + 2 * np.log(1000)) / 0.25)
    assert sd.deviation_factor(2, 1e-3, rule="liu2026", eps=0.5) == pytest.approx(want)


def test_tail_of_extreme_arguments():
    assert np.array_equal(sd.deviation_tail([0.0, np.inf], 2), [1.0, 0.0])
    assert sd.deviation_tail(1e4, 3) == 0.0 and sd.deviation_tail(1e200, 2) == 0.0
    assert sd.deviation_tail(1e200, 500) == 0.0
    assert 0 <= sd.deviation_tail(60.0, 2000) < 1e-50


@pytest.mark.parametrize(
    "call",
    [
        lambda: sd.deviation_tail(-1.0, 2),
        lambda: sd.deviation_tail(np.nan, 2),
        lambda: sd.deviation_tail(1.0, 0),
        lambda: sd.deviation_tail(1.0, 1.5),
        lambda: sd.deviation_factor(2, 0.0),
        lambda: sd.deviation_factor(2, 1.0),
        lambda: sd.deviation_factor(2, 0.1, eps=0.5),
        lambda: sd.deviation_factor(2, 0.1, rule="liu2026"),
        lambda: sd.deviation_factor(2, 0.1, rule="liu2026", eps=1.0),
        lambda: sd.deviation_factor(2, 0.1, rule="other", eps=0.5),
    ],
)
def test_factor_refuses(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------- growth
def test_growth_solves_the_equations():
    b = pieces()
    t = np.linspace(0, 4, 33)
    k = lambda s: np.searchsorted(b.breaks, s, side="right") - 1  # noqa: E731
    psi = np.array([quad(lambda s: b.rate[k(s)], 0, v, points=b.breaks[1:])[0] for v in t])
    assert np.allclose(b.log_growth(t), psi, atol=1e-8)
    for v in (0.3, 1.0, 1.9, 4.0):
        cuts = [s for s in b.breaks[1:] if s < v] or None
        f = lambda s: b.noise[k(s)] ** 2 * np.exp(2 * (b.log_growth(v) - b.log_growth(s)))  # noqa
        assert b.spread(v) == pytest.approx(quad(f, 0, v, points=cuts)[0], rel=1e-7)
        g = lambda s: 0.3 * np.exp(b.log_growth(v) - b.log_growth(s))  # noqa: E731, B023
        want = 0.7 * np.exp(b.log_growth(v)) + quad(g, 0, v, points=cuts)[0]
        assert b.flow_gap(v, 0.7, 3.0, 0.1) == pytest.approx(want, rel=1e-7)


def test_growth_of_a_constant_rate():
    b = sd.DeviationBound(np.eye(3), -0.4, np.sqrt(2))
    assert b.spread(1.5) == pytest.approx(2 * (1 - np.exp(-1.2)) / 0.8)
    still = sd.DeviationBound(np.eye(3), 0.0, 2.0)
    assert still.spread(1.5) == pytest.approx(6.0)
    assert sd.DeviationBound(np.eye(1), 500.0, 0.0).spread(10.0) == 0.0
    assert sd.DeviationBound(np.eye(1), 500.0, 1.0).spread(10.0) == np.inf


# ---------------------------------------------------------------- one time
def test_radius_and_probability_belong_together():
    b = sd.DeviationBound(P, -0.5, 0.1127)
    r = b.radius(2.0, 1e-3)
    assert r == pytest.approx(np.sqrt(b.spread(2.0)) * sd.deviation_factor(2, 1e-3))
    assert b.probability_at(r, 2.0) == pytest.approx(1 - 1e-3, abs=1e-8)
    assert b.moment_radius(2.0, 1e-3) == pytest.approx(np.sqrt(2 * b.spread(2.0) / 1e-3))
    assert b.radius([1.0, 2.0], 1e-3).shape == (2,)
    assert sd.DeviationBound(np.eye(2), 0.0, 0.0).probability_at(1e-9, 5.0) == 1.0


def test_one_time_bound_covers_random_runs():
    s = linear([[-1.0, 2.0], [-1.0, -0.5]], [[0.4, 0.0], [0.1, 0.3]])
    b = sd.contraction_bound(s)
    rng = np.random.default_rng(3)
    x0 = np.array([1.0, -1.0])
    t, X = s.simulate(rng, x0, 2.0, 400, runs=4000)
    copy = solve_ivp(lambda _, x: s.A @ x, (0, 2), x0, t_eval=t, rtol=1e-9, atol=1e-9).y.T
    gap = b.norm(X - copy[:, None])
    for delta in (0.3, 0.05):
        r = b.radius(t[1:], delta)
        assert np.max(np.mean(gap[1:] > r[:, None], axis=1)) <= delta


# ---------------------------------------------------------------- whole runs
def test_tube_is_the_published_bound_with_one_piece():
    b = pieces()
    tube = b.tube(3.0, 0.01, parts=1)
    t = np.linspace(0, 3, 301)
    want = np.exp(b.log_growth(t) - b.log_growth(3.0)) * np.sqrt(b.spread(3.0))
    assert np.allclose(tube.radius(t), want * sd.deviation_factor(2, 0.01))
    assert tube.radius(t).max() <= tube.largest * (1 + 1e-12)


@pytest.mark.parametrize("parts", [1, 2, 7, 64, None])
def test_largest_radius_and_probability_agree(parts):
    b = pieces()
    tube = b.tube(3.0, 0.01, parts=parts)
    r = tube.radius(np.linspace(0, 3, 6001))
    assert r.max() <= tube.largest * (1 + 1e-9)
    assert r.max() >= tube.largest * (1 - 1e-2)
    # the level of the tube has at least the promised probability
    assert b.run_probability(tube.largest, 3.0, parts=parts) >= 0.99 - 1e-9


def test_pieces_help_and_never_lose_to_the_published_splitting():
    c, s2, T, delta = -0.5, 0.1, 5.0, 1e-3
    b = sd.DeviationBound(np.eye(1), c, np.sqrt(s2))
    for n in (5, 20, 100, 1000):
        dt = T / n
        t = np.linspace(0, T, 501)
        size = np.sqrt(1 - np.exp(2 * c * t)) + np.sqrt(np.exp(-2 * c * dt) - 1)
        theirs = np.sqrt(s2 / (-2 * c)) * size * sd.deviation_factor(1, delta / (2 * n))
        assert np.all(b.tube(T, delta, parts=n).radius(t) <= theirs * (1 + 1e-12))
    assert b.tube(T, delta).largest < b.tube(T, delta, parts=1).largest / 2
    assert b.tube(T, delta).largest > b.radius(T, delta)


def test_whole_run_bound_covers_random_runs_and_the_one_time_bound_does_not():
    b = sd.DeviationBound(np.eye(1), -1.0, np.sqrt(2))
    rng = np.random.default_rng(4)
    a = np.exp(-0.01)
    x = np.zeros(2000)
    top = np.zeros(2000)
    for _ in range(3000):  # exact samples of dX = -X dt + sqrt(2) dB up to 30
        x = a * x + np.sqrt(1 - a * a) * rng.standard_normal(2000)
        top = np.maximum(top, np.abs(x))
    delta = 0.2
    assert np.mean(top > b.tube(30.0, delta).largest) <= delta
    assert np.mean(top > b.radius(30.0, delta)) > 2 * delta


def test_whole_run_bound_with_changing_constants_covers_random_runs():
    b = sd.DeviationBound(np.eye(1), [1.0, -1.0], [0.3, 0.5], [0, 1.0])
    rng = np.random.default_rng(5)
    k, h = 4000, 0.002
    x, t = np.zeros(k), np.arange(1, 1501) * h
    r = b.tube(3.0, 0.2).radius(t)
    out = np.zeros(k, bool)
    for i, v in enumerate(t):
        j = int(v > 1.0)
        x = x + b.rate[j] * x * h + b.noise[j] * np.sqrt(h) * rng.standard_normal(k)
        out |= np.abs(x) > r[i]
    assert 0 < np.mean(out) <= 0.2


def test_run_probability_of_brownian_motion():
    b = sd.DeviationBound(np.eye(1), 0.0, 1.0)
    level = 3.0
    exact = 4 * norm.sf(level)  # an upper bound that is nearly exact: the reflection principle
    p = 1 - b.run_probability(level, 1.0)
    assert exact - 1e-4 < p <= sd.deviation_tail(level, 1) * (1 + 1e-9)


def test_a_rate_that_stops_growing_with_a_pause():
    # psi rises, stays and falls: its peak lies inside a single piece
    b = sd.DeviationBound(np.eye(1), [2, 0, -2], [1, 0, 0], [0, 1, 2])
    tube = b.tube(3.0, 0.1, parts=1)
    assert tube.largest == pytest.approx(tube.radius(np.linspace(0, 3, 3001)).max())
    # the state at time 1 is Gaussian with a known variance
    assert 1 - b.run_probability(3.0, 3.0) >= 2 * norm.sf(3.0 / np.sqrt(np.expm1(4) / 4))


@pytest.mark.parametrize("seed", range(20))
def test_radius_and_level_agree_for_random_rates(seed):
    rng = np.random.default_rng(seed)
    k = rng.integers(2, 7)
    breaks = np.r_[0, np.cumsum(rng.random(k - 1) + 0.1)]
    b = sd.DeviationBound(np.eye(2), rng.integers(-2, 3, k), rng.integers(0, 3, k), breaks)
    for parts in (1, 3, None):
        tube = b.tube(4.0, 0.1, parts=parts)
        top = tube.radius(np.r_[np.linspace(0, 4, 4001), b.breaks[b.breaks <= 4], tube.times])
        assert top.max() <= tube.largest * (1 + 1e-9)


def test_failure_probability_keeps_small_numbers():
    b = sd.DeviationBound(np.eye(1), -1.0, 1.0)
    assert 0 < b.whole_run(7.0, 1.0).claim.probability < 1e-15


@pytest.mark.parametrize("horizon", [300.0, 500.0, 1000.0, 1e5])
def test_long_runs_after_the_noise_stops(horizon):
    b = sd.DeviationBound(np.eye(1), -1.0, [1.0, 0.0], [0, 1.0])
    short = b.tube(1.0, 0.1, parts=1)
    one = b.tube(horizon, 0.1, parts=1)  # far in the noise-free part Psi(T) is below 1e-300
    assert one.radius(1.0) == pytest.approx(short.radius(1.0), rel=1e-6)
    assert one.largest == pytest.approx(short.largest, rel=1e-6)
    assert b.run_probability(0.01, horizon) == 0.0
    assert b.probability_at(1.0, horizon) == 1.0
    assert sd.DeviationBound(np.eye(1), -1.0, 0.0).tube(horizon, 0.1).largest == 0.0


def test_rounding_in_very_long_runs_stays_on_the_safe_side():
    for c, t in ((-1.0, 1e12), (-1e4, 1e10), (-1e3, 1e6), (-1e3, 1e8)):
        b = sd.DeviationBound(np.eye(1), c, 1.0)
        assert b.spread(t) >= 1 / (-2 * c)
    assert b.spread(1.0) == pytest.approx(1 / 2e3, rel=1e-9)
    tiny = sd.DeviationBound(np.eye(1), 0.0, 1e-170)
    assert tiny.radius(1.0, 0.1) / 1e-170 == pytest.approx(sd.deviation_factor(1, 0.1))


def test_a_given_noise_bound_is_an_unchecked_assumption():
    s = linear([[-1.0]], [[1.0]])
    checked = sd.contraction_bound(s, M=np.eye(1)).assumptions[0]
    given = sd.contraction_bound(s, M=np.eye(1), noise_bound=[[1e-6]]).assumptions[0]
    assert checked.certified and not given.certified


def test_constants_near_the_copy_are_not_used_elsewhere():
    b = sd.DeviationBound(np.eye(1), -1.0, 0.1, level=0.5, until=2.0)
    assert b.run_probability(0.5, 2.0) > 0.9 and b.tube(2.0, 0.1).largest <= 0.5
    for call in (
        lambda: b.radius(1.0, 0.1),
        lambda: b.at_time(1.0, 0.1),
        lambda: b.probability_at(0.1, 1.0),
        lambda: b.run_probability(0.6, 2.0),
        lambda: b.whole_run(0.6, 2.0),
        lambda: b.whole_run(0.4, 2.1),
        lambda: b.tube(2.0, 1e-9),
        lambda: b.spread(2.1),
        lambda: b.flow_gap(1.0, 0.1),
        lambda: sd.DeviationBound(np.eye(1), -1.0, 0.1, level=0.0),
        lambda: sd.DeviationBound(np.eye(1), -1.0, 0.1, [0, 1], until=1.0),
    ):
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- regions
def test_region_allows_whole_runs_only():
    b = sd.DeviationBound(np.eye(2), -1.0, 0.1, region=Box([-1, -1], [1, 1]))
    for call in (lambda: b.radius(1.0, 0.1), lambda: b.probability_at(1.0, 1.0),
                 lambda: b.moment_radius(1.0, 0.1), lambda: b.at_time(1.0, 0.1)):  # fmt: skip
        with pytest.raises(ValueError, match="region"):
            call()
    copy = np.array([[0.0, 0.0], [0.5, 0.2]])
    assert b.room(copy) == pytest.approx(0.5)
    assert b.room([[2.0, 0.0]]) < 0
    with pytest.raises(ValueError, match="noise-free run"):
        b.whole_run(0.4, 1.0)
    with pytest.raises(ValueError, match="leaves the region"):
        b.whole_run(0.6, 1.0, copy)
    for bad in ([[0.0, 0.0], [np.nan, np.nan]], np.zeros((5, 1))):
        with pytest.raises(ValueError, match="finite rows"):
            b.whole_run(0.4, 1.0, bad)
    g = b.whole_run(0.4, 1.0, copy)
    assert {a.name for a in g.assumptions} >= {"copy_in_region", "same_start_and_signals"}


def test_room_is_the_distance_in_the_norm_of_M():
    b = sd.DeviationBound(P, -1.0, 0.1, region=Box([-1, -2], [1, 2]))
    x = np.array([0.3, -0.5])
    r = b.room(x)
    a = np.linspace(0, 2 * np.pi, 4001)
    ball = x + r * np.linalg.solve(np.linalg.cholesky(P).T, [np.cos(a), np.sin(a)]).T
    assert np.max(np.abs(ball) / [1, 2]) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------- guarantees
def test_guarantees():
    b = sd.DeviationBound(np.eye(2), -1.0, 0.5)
    one = b.at_time(2.0, 0.01)
    assert isinstance(one.claim, sd.OutputAtTime) and one.claim.probability == 0.01
    assert one.claim.level == pytest.approx(b.radius(2.0, 0.01))
    run = b.whole_run(2.0, 5.0)
    assert isinstance(run.claim, core.LargestOutput)
    assert one.time_scope.kind == "one_time" and run.time_scope.kind == "all_times"
    assert run.claim.probability == pytest.approx(1 - b.run_probability(2.0, 5.0))
    for g in (one, run):
        assert g.results == ("R-0141",)
        json.dumps(g.to_dict())
    json.dumps(b.to_dict())


@pytest.mark.parametrize(
    "args",
    [
        ([[1.0, 0.5], [0.0, 1.0]], 0, 1),
        (np.diag([1.0, -1.0]), 0, 1),
        (np.eye(2), np.nan, 1),
        (np.eye(2), 0, -1),
        (np.eye(2), 0, np.inf),
        (np.eye(2), [0, 1], 1),
        (np.eye(2), 0, 1, [1.0]),
        (np.eye(2), 0, 1, [0.0, 0.0]),
        (np.eye(2), 0, 1, (0.0,), Box([0], [1])),
    ],
)
def test_bad_constants_are_refused(args):
    with pytest.raises(ValueError):
        sd.DeviationBound(*args)


def test_bad_times_and_levels_are_refused():
    b = sd.DeviationBound(np.eye(2), -1.0, 0.5)
    for call in (
        lambda: b.spread(-1.0),
        lambda: b.spread(np.inf),
        lambda: b.radius(1.0, 1.5),
        lambda: b.moment_radius(1.0, 0.0),
        lambda: b.probability_at(0.0, 1.0),
        lambda: b.tube(0.0, 0.1),
        lambda: b.tube(1.0, 0.1, parts=0),
        lambda: b.tube(1.0, 0.1).radius(1.1),
        lambda: b.run_probability(-1.0, 1.0),
        lambda: b.flow_gap(1.0, -1.0),
        lambda: b.at_time(0.0, 0.1),
    ):
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- sets
def test_enlarged_box():
    T = np.array([[1.0, 0.2], [1.0, 0.0]])
    s = sd.EnlargedBox(Box([-0.3, -0.2], [0.3, 0.2]), 0.4, P, T)
    rng = np.random.default_rng(6)
    y = rng.uniform(-1, 1, (300, 2)) * [0.3, 0.2]
    e = rng.normal(size=(300, 2))
    e *= 0.4 * rng.uniform(0, 1, (300, 1)) / np.sqrt(np.einsum("ki,ij,kj->k", e, P, e))[:, None]
    x = y @ np.linalg.inv(T).T + e
    assert np.all(s.contains(x))
    hull = s.box_hull()
    assert np.all((x >= hull.lo) & (x <= hull.hi))
    # the distance against a search over a fine grid of the box
    grid = np.stack(np.meshgrid(np.linspace(-0.3, 0.3, 301), np.linspace(-0.2, 0.2, 301)), -1)
    pts = grid.reshape(-1, 2) @ np.linalg.inv(T).T
    for p in rng.uniform(-1, 1, (10, 2)) * [0.6, 4]:
        d = np.sqrt(np.min(np.einsum("ki,ij,kj->k", p - pts, P, p - pts)))
        assert s.distance(p) == pytest.approx(d, abs=5e-3)
        assert s.distance(p) <= d + 1e-9
    # each side of the hull is reached
    flat = sd.EnlargedBox(Box([0.1, -0.2], [0.1, 0.2]), 0.0, np.eye(2))
    assert flat.contains([0.1, 0.0]) and not flat.contains([0.11, 0.0])
    assert flat.distance([0.4, 0.6]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        sd.EnlargedBox(Box([0], [1]), 0.1, P)
    with pytest.raises(ValueError):
        sd.EnlargedBox(Box([0, 0], [1, 1]), -0.1, P)


# ---------------------------------------------------------------- constants of a system
def check_constants(b, jacobians, noises):
    for J in jacobians:
        w = np.linalg.eigvalsh(2 * b.rate[0] * b.M - J.T @ b.M - b.M @ J)
        assert w[0] >= -1e-9 * np.linalg.norm(b.M)
    for g in noises:
        s = np.linalg.eigvalsh(g.T @ b.M @ g)[-1]
        assert s <= b.noise[0] ** 2 * (1 + 1e-8)


def test_constants_of_linear_systems():
    A, G = [[-1.0, 6.0], [0.0, -1.0]], [[0.1], [0.2]]
    s = linear(A, G)
    b = sd.contraction_bound(s)
    check_constants(b, [np.array(A)], [np.array(G)])
    assert -1.0 <= b.rate[0] < 0  # not contracting in the 2-norm
    with_eye = sd.contraction_bound(s, M=np.eye(2))
    assert with_eye.rate[0] == pytest.approx(2.0)
    # the gap is Gaussian with a known covariance: the bound has to be above its true quantile
    from scipy.linalg import solve_continuous_lyapunov as lyap

    cov = lyap(np.array(A), -np.array(G) @ np.array(G).T)
    limit = b.radius(60.0, 1e-3) / np.sqrt(np.linalg.eigvalsh(b.M)[0])
    assert limit >= 3.29 * np.sqrt(np.linalg.eigvalsh(cov)[-1])
    grows = linear([[1.0, 0.0], [0.0, -1.0]], [[1.0], [1.0]])
    with pytest.raises(ValueError, match="horizon"):
        sd.contraction_bound(grows)
    b = sd.contraction_bound(grows, horizon=1.0)
    check_constants(b, [grows.A], [grows.G])


def test_constants_of_a_nonlinear_system(paper):
    b = sd.contraction_bound(paper.pendulum(), jacobian=VERTICES)
    check_constants(b, VERTICES, [paper.G])
    assert b.at_time(1.0, 0.1).conditional()  # nobody checked the given Jacobians
    box = (np.minimum(*VERTICES), np.maximum(*VERTICES))
    c = sd.contraction_bound(paper.pendulum(), jacobian=box, M=P)
    assert c.rate[0] == pytest.approx(-0.5075, abs=1e-4)
    wide = sd.contraction_bound(paper.pendulum(), jacobian=box, M=P, noise_bound=0.04 * np.eye(2))
    assert wide.noise[0] == pytest.approx(np.sqrt(0.04 * np.linalg.eigvalsh(P)[-1]))


def test_noise_that_grows_with_the_state():
    F = np.array([[[0.0, 0.0], [0.3, 0.1]]])
    s = linear([[-1.0, 0.0], [0.0, -2.0]], [[0.1], [0.0]], F=F)
    with pytest.raises(ValueError, match="give a region"):
        sd.contraction_bound(s, M=np.eye(2))
    with pytest.raises(ValueError, match="bounded"):
        sd.contraction_bound(s, M=np.eye(2), region=free(2))
    box = Box([-1, -2], [2, 1])
    b = sd.contraction_bound(s, M=P, region=box)
    rng = np.random.default_rng(7)
    X = rng.uniform(box.lo, box.hi, (200, 2))
    check_constants(b, [s.A], [F[0] @ x[:, None] + s.G for x in X])
    assert b.region is box


def test_contraction_bound_refuses(paper):
    p = paper.pendulum()
    s = linear([[-1.0]], [[1.0]])
    jump = linear([[-1.0]], [[1.0]], jumps=(core.LinearJump(1.0, np.zeros((1, 1)), [1.0]),))
    nan = [np.full((2, 2), np.nan)]
    for call in (
        lambda: sd.contraction_bound(p),
        lambda: sd.contraction_bound(s, jacobian=[np.eye(1)]),
        lambda: sd.contraction_bound(jump),
        lambda: sd.contraction_bound(p, jacobian=[np.eye(3)], M=P),
        lambda: sd.contraction_bound(p, jacobian=nan, M=P),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, M=np.eye(3)),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, M=-P),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, M=P, region=Box([0], [1])),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, M=P, noise_bound=-np.eye(2)),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, M=P, noise_bound=np.eye(3)),
        lambda: sd.contraction_bound(p, jacobian=VERTICES, horizon=-1.0),
    ):
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------- plans of the grid method
A = np.array([[-1.0, 1.5], [-1.5, -1.2]])
F = np.array([[[0.3, 0.0], [0.1, 0.2]]])
GG = np.array([[0.02], [0.04]])
U = np.array([[-1.0], [0.0], [1.0]])


@pytest.fixture(scope="module")
def plan():
    s = core.LinearJumpDiffusion(A=A, B=[[0.0], [1.0]], F=0.4 * F, G=GG, state_space=free(2),
                                 input_space=Box([-1], [1]))  # fmt: skip
    cert = ms.moment_certificate(s)
    m = ms.build_moment_model(s, cert, U, Box([-1.5, -1.5], [1.5, 1.5]), tau=0.4, spacing=0.02)
    return m.plan([0.31, -0.2], [2, 2, 0, 1, 2])


def test_plan_probability_is_a_lower_bound(plan):
    s, cert = plan.model.system, plan.model.certificate
    rng = np.random.default_rng(8)
    k, sub = 4000, 40
    X = np.tile(plan.x0, (k, 1))
    far = np.linalg.norm(X - plan.points[0], axis=1)
    for u, q in zip(plan.inputs, plan.points[1:]):
        _, run = s.simulate(rng, X, plan.model.tau, sub, inputs=u)
        X = run[-1]
        far = np.maximum(far, np.linalg.norm(X - q, axis=1))
    got = [sd.plan_probability(plan, v) for v in (0.1, 0.2, 0.3, 0.5, 1.0)]
    seen = [np.mean(far < v) for v in (0.1, 0.2, 0.3, 0.5, 1.0)]
    assert np.all(np.array(got) <= np.array(seen) + 0.02)
    assert np.all(np.diff(got) >= 0) and got[-1] > 0.99
    assert got[-1] > plan.probability_all(1.0)
    assert cert.noise_share > 0


def test_bound_along_a_run_covers_the_noise_near_it(plan):
    cert = plan.model.certificate
    X = sd._noise_free(plan, 50, 0.01)
    t = np.linspace(0, plan.times[-1], len(X))
    b = sd.bound_along(cert, t, X, 0.3)
    root = np.linalg.cholesky(cert.M).T
    rng = np.random.default_rng(9)
    for i in range(0, len(X) - 1, 7):
        e = rng.normal(size=(50, 2))
        e *= 0.3 / b.norm(e)[:, None]
        g = np.einsum("iab,kb->kai", cert.F, X[i] + e) + cert.G
        assert np.max(np.linalg.norm(root @ g, 2, axis=(1, 2))) <= b.noise[i] * (1 + 1e-9)
    assert b.rate[0] == pytest.approx(-cert.kappa_flow / 2)
    assert b.level == 0.3 and b.until == plan.times[-1]
    for args in ((t[:-1], X, 0.3), (t + 1, X, 0.3), (t, X, 0.0), (t[:1], X[:1], 0.3)):
        with pytest.raises(ValueError):
            sd.bound_along(cert, *args)
    with pytest.raises(ValueError):
        sd.plan_probability(plan, 0.0)
    empty = plan.model.plan(plan.x0, [])
    assert sd.plan_probability(empty, 1.0) == 1.0 and sd.plan_probability(empty, 1e-9) == 0.0


def test_plan_probability_respects_the_region(plan):
    import dataclasses

    cert = dataclasses.replace(plan.model.certificate, region=Box([-0.35, -5], [0.35, 5]))
    near = dataclasses.replace(plan, model=dataclasses.replace(plan.model, certificate=cert))
    assert sd.plan_probability(near, 1.0) < sd.plan_probability(plan, 1.0)


def test_plan_probability_of_a_fast_system():
    s = core.LinearJumpDiffusion(A=[[-400.0]], B=[[400.0]], F=[[[2.0]]], G=[[1.0]],
                                 state_space=free(1), input_space=Box([-1], [1]))  # fmt: skip
    m = ms.build_moment_model(
        s, ms.moment_certificate(s), U, Box([-1.5], [1.5]), tau=0.4, spacing=0.02
    )
    p = m.plan([0.31], [2, 2, 0, 1, 2])
    got, fine = sd.plan_probability(p, 1.0), sd.plan_probability(p, 1.0, substeps=5000)
    assert got <= fine + 1e-6 and fine > 0.8
    assert got == pytest.approx(fine, abs=0.05)


def test_plan_probability_refuses_too_few_steps():
    s = core.JumpDiffusionSystem(
        lambda x, u, w: -300.0 * x + 300 * u,
        diffusion=lambda x, u, w: np.full((len(x), 1, 1), 0.1),
        n_brownian=1, state_space=free(1), input_space=Box([-1], [1]),
    )  # fmt: skip
    c = ms.moment_certificate(s, jacobian=([[-300.0]], [[-300.0]]))
    m = ms.build_moment_model(s, c, U, Box([-1.5], [1.5]), tau=0.4, spacing=0.02, substeps=400)
    p = m.plan([0.31], [2, 0, 2])
    assert sd.plan_probability(p, 1.0) > 0.99
    import dataclasses

    rough = dataclasses.replace(p, model=dataclasses.replace(m, substeps=40))
    with pytest.raises(ValueError, match="too few"):
        sd.plan_probability(rough, 1.0, substeps=40)


# ---------------------------------------------------------------- the paper
def test_paper_numbers(paper):
    b = sd.contraction_bound(paper.linear_example(2), M=np.eye(2))
    assert b.radius(1.5, 1e-3, rule="jafarpour2025") == pytest.approx(7.45, abs=0.05)
    b = sd.contraction_bound(paper.pendulum(), jacobian=VERTICES, M=P)
    assert b.rate[0] <= -0.5 and b.noise[0] == pytest.approx(0.113, abs=5e-4)
    corner = np.abs(paper.T) @ paper.X0.hi
    assert corner[0] > 1.04 * np.pi / 10  # the printed start set does not hold X0


def test_rate_and_noise_hold_in_exact_arithmetic_for_stretched_norms():
    """2 c M - (A' M + M A) and s^2 M^-1 - G G' stay positive semidefinite in fractions."""
    from fractions import Fraction as Fr

    rng = np.random.default_rng(0)
    for k in range(300):
        a = rng.uniform(0, np.pi)
        V = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        M = V @ np.diag([1.0, 10.0 ** -rng.uniform(0, 11.5)]) @ V.T
        M = (M + M.T) / 2
        A = rng.normal(size=(2, 2)) * 10.0 ** rng.uniform(-1, 2)
        if k % 2:
            A = (A + A.T) / 2
        g = rng.normal(size=(2, 1))
        s = core.LinearJumpDiffusion(A=A, G=g, state_space=free(2), input_space=Box([], []))
        b = sd.contraction_bound(s, M=M)
        m, a, h = ([[Fr(float(v)) for v in row] for row in X] for X in (M, A, g))
        c = Fr(float(b.rate[0]))
        Q = [
            [
                2 * c * m[i][j] - sum(m[i][k] * a[k][j] + a[k][i] * m[k][j] for k in range(2))
                for j in range(2)
            ]
            for i in range(2)
        ]
        assert Q[0][0] >= 0 and Q[1][1] >= 0 and Q[0][0] * Q[1][1] >= Q[0][1] ** 2
        size = sum(h[i][0] * m[i][j] * h[j][0] for i in range(2) for j in range(2))
        assert Fr(float(b.noise[0])) ** 2 >= size


def test_noise_near_a_run_keeps_the_rounding_for_a_stretched_norm():
    from fractions import Fraction as Fr

    from ddma.methods import moment_symbolic as ms

    M = np.array(
        [[0.3115573243989451, 0.4631299580153675], [0.4631299580153675, 0.6884426756025066]]
    )
    G = np.array([[-0.8297244576376271], [0.5581732028662301]])
    c = ms.MomentCertificate(M, 1.0, 1.0, 0.0, np.zeros((1, 2, 2)), G)
    b = sd.bound_along(c, [0.0, 1.0], np.zeros((2, 2)), 1e-30)
    m, g = [[Fr(float(v)) for v in row] for row in M], [Fr(float(v)) for v in G[:, 0]]
    exact = sum(g[i] * m[i][j] * g[j] for i in range(2) for j in range(2))
    assert Fr(float(b.noise[0])) ** 2 >= exact


def test_units_far_apart_do_not_spoil_the_rate():
    """The same system in other units: M has condition 1e11 and the rate stays the same."""
    from ddma.methods import moment_symbolic as ms

    d = np.array([1.0, 10**-5.5])
    A = np.array([[-1.0, 0.5], [-0.5, -1.0]]) * d / d[:, None]
    M = np.diag(d**2)
    s = core.LinearJumpDiffusion(
        A=A, G=(0.1 / d)[:, None], state_space=free(2), input_space=Box([], [])
    )
    b = sd.contraction_bound(s, M=M)
    assert b.rate[0] == pytest.approx(-1.0, rel=1e-9)
    assert b.noise[0] == pytest.approx(0.1 * np.sqrt(2), rel=1e-8)
    assert b.half_widths == pytest.approx(1 / d, rel=1e-9)
    assert ms.moment_certificate(s, M=M).kappa == pytest.approx(2.0, rel=1e-9)
