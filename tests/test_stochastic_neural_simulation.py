"""Nadali, Trivedi and Zamani 2025: the printed conditions, and a bound for some steps."""

import numpy as np
import pytest

from ddma.methods.stochastic_neural_simulation import (
    PrintedConditions,
    grid_slack,
    run_bound,
    samples_needed,
)

# App. B, as printed; e_input of the 3D-5D case is not printed (0 is the friendliest value)
CASES = {
    "1D-2D": PrintedConditions(
        0.001, 0.048, 0.01, 0.01, 0.5, 6.75e-5, (1.1, 0.1, 1), (1, 0.1, 1), (100, 100), 0.01, 0.01
    ),
    "3D-5D": PrintedConditions(
        0.03, 0.02, 0.002, 0.0, 4, 4.1, (1.1, 0.1, 1), (1.1, 0.1, 1), (200, 200), 0.1, 0.01
    ),
    "pendulum": PrintedConditions(
        0.01,
        0.01,
        0.001,
        0.1,
        1.2,
        5.9,
        (1.098, 0.39, 1),
        (1.098, 0.091, 1),
        (100, 100),
        0.005,
        0.01,
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_the_reported_numbers_break_the_conditions(name):
    s = CASES[name].slacks()
    assert s["grid minimum"] < 0 and s["12"] < 0 and s["11"] >= 0
    assert not CASES[name].possible()
    # (10) and the proof's form of (12) also fail in the first case
    assert (s["10"] < 0) == (s["12 (proof)"] < 0) == (name == "1D-2D")


def test_conditions_7_and_12_exclude_each_other():
    rng = np.random.default_rng(0)
    for _ in range(300):
        eta, delta, e, ei, lv, lk = 10 ** rng.uniform(-4, 1, 6)
        L = 10 ** rng.uniform(-2, 1, 6)
        p = PrintedConditions(eta, delta, e, ei, lv, lk, tuple(L[:3]), tuple(L[3:]), (9, 9), 1, 0.1)
        assert not p.possible()


def test_reported_probabilities_against_condition_2():
    # Thm. 10 can give at most 1 - alpha(gap) / level at the largest start gap that is named
    for name, gap, level, best, printed in [
        ("1D-2D", 0.01, 0.1, 0.9005, 0.9467),
        ("3D-5D", 0.1, 1.0, 0.9047, 0.9287),
    ]:
        p = CASES[name].best_probability(gap, level)
        assert p == pytest.approx(best, abs=1e-4)
        assert p < printed
    assert CASES["pendulum"].best_probability(0.01, 0.1) > 0.8567


def test_first_vehicle_case_leaves_the_band_without_noise():
    """Outputs equal at the start, target speed 0.3, source input -0.2: full braking is the best the
    target can do, and the gap reaches 0.25 > 0.1. All values lie in the printed sets."""
    s, v, source, gap = 2.0, 0.3, 2.0, 0.0
    for _ in range(10):
        s, v, source = s + 0.1 * v - 0.5 * 0.1**2 * 0.5, v - 0.05, source - 0.02
        gap = max(gap, s - source)
    assert gap == pytest.approx(0.25)


@pytest.mark.parametrize("kappa, c", [(0.9, 0.02), (0.9, 0.3), (1.0, 0.02), (1.0, 0.0)])
def test_run_bound_covers_simulated_runs(kappa, c):
    # V+ = (kappa V + c) times a positive variable with mean 1: the condition holds with equality
    rng = np.random.default_rng(1)
    v0, level, T, n = 0.2, 1.0, 30, 20000
    V, top = np.full(n, v0), np.full(n, v0)
    for _ in range(T):
        V = (kappa * V + c) * rng.exponential(size=n)
        top = np.maximum(top, V)
    share = np.mean(top >= level)
    assert share <= run_bound(v0, level, kappa, c, T) + 3 * np.sqrt(0.25 / n)


def test_run_bound_is_the_recursion_it_is_proved_by():
    # bound_T(v) >= bound_{T-1}(kappa v + c), and the larger formula is never smaller than v / level
    for kappa, c, level in [(0.9, 0.02, 1.0), (0.9, 0.3, 1.0), (1.0, 0.05, 2.0)]:
        v = np.linspace(0, level, 50, endpoint=False)
        for T in range(1, 20):
            after = np.minimum(kappa * v + c, level)
            assert np.all(
                run_bound(v, level, kappa, c, T) >= run_bound(after, level, kappa, c, T - 1) - 1e-12
            )
        assert np.all(run_bound(v, level, kappa, c, 0) >= v / level - 1e-12)


def test_run_bound_limits_and_errors():
    assert run_bound(0.1, 1.0, 1.0, 0.0) == pytest.approx(0.1)
    assert run_bound(0.1, 1.0, 0.5, 0.01) == 1.0
    assert run_bound(2.0, 1.0, 0.5, 0.0, 3) == 1.0
    for bad in [(-1, 1, 1, 0), (0, 0, 1, 0), (0, 1, 1.1, 0), (0, 1, 0, 0), (0, 1, 1, -1)]:
        with pytest.raises(ValueError):
            run_bound(*bad, 3)
    with pytest.raises(ValueError):
        run_bound(0, 1, 1, 0, 1.5)


def test_grid_slack_bounds_the_change_inside_a_cell():
    rng = np.random.default_rng(2)
    lv, lk, e, ei = 1.7, 2.0, 0.2, 0.5

    # V = lv * largest entry, f = 1.1 x + 0.4 K, K = lk * largest entry, source 0.8 x + 0.3 u
    def change(z, u):
        K = lk * np.abs(np.r_[z, u]).max()
        nxt = np.array([1.1 * z[0] + 0.4 * K, 0.8 * z[1] + 0.3 * u])
        return lv * np.abs(nxt).max() - 0.9 * lv * np.abs(z).max()

    slack = grid_slack(lv, (1.1, 0.4), (0.8, 0.3), lk, e, ei, kappa=0.9)
    for _ in range(500):
        z, u = rng.uniform(-1, 1, 2), rng.uniform(-1, 1)
        dz, du = rng.uniform(-e / 2, e / 2, 2), rng.uniform(-ei / 2, ei / 2)
        assert change(z + dz, u + du) - change(z, u) <= slack + 1e-12


def test_samples_needed():
    n = samples_needed(1.0, 0.1, 0.01, 1000)
    assert 1000 * np.exp(-2 * n * 0.1**2) <= 0.01 < 1000 * np.exp(-2 * (n - 1) * 0.1**2)
    with pytest.raises(ValueError):
        samples_needed(1.0, 0.0, 0.01, 10)
