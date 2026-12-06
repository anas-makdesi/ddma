"""The confidence of estimate_derivative_bounds (TAC 2024, Prop. 9) holds with N = floor(K''/2).

The toy is the one of the 2026-12-06 analysis: f = 0 and a constant input z, so a pair
(y, y') violates the bound w exactly when y - y' > 2 w. With y uniform on [-1, 1] the
difference has the triangular density on [-2, 2] and P(y - y' > t) = (2 - t)^2 / 8, so the
true violation of every estimate is known exactly.
"""

import warnings

import numpy as np
import pytest

from ddma import core, estimate_derivative_bounds, scenario_confidence


def _violation(w):
    t = np.clip(2.0 * np.asarray(w, float), 0.0, 2.0)
    return (2.0 - t) ** 2 / 8.0


def _failure_rate(K, beta, n_w_pairs, trials, seed):
    rng = np.random.default_rng(seed)
    Z = np.zeros((K, 1))
    fails = 0
    for _ in range(trials):
        Y = rng.uniform(-1, 1, K)
        _, _, w, info = estimate_derivative_bounds(
            Z, Y, n_lp_pairs=10, n_w_pairs=n_w_pairs, rng=rng, n_lp_points=20, full_output=True
        )
        eps = 1.0 - scenario_confidence(info["n_scenarios"], beta)
        fails += _violation(w[0]) > eps
    return fails / trials, info["n_scenarios"]


def test_confidence_holds_and_is_tight_with_the_matching_only():
    # Matching only: the scenario program is fully supported, so the bound of Campi and
    # Garatti (2008, Thm. 2.4) is attained: the failure rate is beta, not below it.
    rate, N = _failure_rate(K=200, beta=0.1, n_w_pairs=0, trials=1000, seed=1)
    assert N == 90
    assert 0.07 <= rate <= 0.13


def test_extra_pairs_keep_the_confidence():
    # Many extra pairs share points; the guarantee with the same N is new, unproven (R-0015).
    # A smoke test: the observed rate here is about 0.
    rate, N = _failure_rate(K=200, beta=0.1, n_w_pairs=20_000, trials=300, seed=2)
    assert N == 90
    assert rate <= 0.1


def test_old_scheme_with_n_w_pairs_as_n_fails():
    # What ddma did before: pairs with replacement from the same K points, confidence with
    # N = n_w_pairs. The claimed failure probability is 1e-3; the observed one is far above.
    rng = np.random.default_rng(3)
    K, n_pairs, beta, trials = 200, 100_000, 1e-3, 200
    eps = 1.0 - scenario_confidence(n_pairs, beta)
    fails = 0
    for _ in range(trials):
        Y = rng.uniform(-1, 1, K)
        d = Y[rng.integers(0, K, n_pairs)] - Y[rng.integers(0, K, n_pairs)]
        fails += _violation(max(0.5 * d.max(), 0.0)) > eps
    assert fails / trials > 0.3


def test_split_and_matching_layout():
    rng = np.random.default_rng(4)
    K = 1001
    Z = rng.uniform(-1, 1, (K, 2))
    Y = Z @ np.array([[1.0, -0.5]]).T
    for n_w_pairs in (0, 100, 5_000):
        *_, info = estimate_derivative_bounds(
            Z, Y, n_lp_pairs=200, n_w_pairs=n_w_pairs, rng=rng, full_output=True
        )
        a1, b1 = info["lp_pairs"]
        a2, b2 = info["w_pairs"]
        N = info["n_scenarios"]
        lp_points = set(a1) | set(b1)
        assert len(lp_points) <= 400  # default n_lp_points = min(K // 2, 2 * n_lp_pairs)
        assert N == (K - 400) // 2
        assert len(a2) == max(N, n_w_pairs)
        matching = np.concatenate([a2[:N], b2[:N]])
        assert len(set(matching)) == 2 * N  # disjoint pairs
        assert not lp_points & set(np.concatenate([a2, b2]))  # step 1 uses other points


def test_arguments_are_checked():
    Z = np.zeros((3, 1))
    with pytest.raises(ValueError):
        estimate_derivative_bounds(Z, np.zeros(3), n_lp_pairs=1, n_w_pairs=1)
    with pytest.raises(ValueError):
        estimate_derivative_bounds(Z, np.zeros(4), n_lp_pairs=1, n_w_pairs=1)
    with pytest.raises(ValueError):
        scenario_confidence(0, 0.1)
    with pytest.raises(ValueError):
        core.estimated_bounds_assumptions(0, 0.1, 1, [[0.0]], [[0.0]], [0.0])


def test_old_keyword_name_still_works():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert scenario_confidence(n_w_pairs=100, beta=0.5) == scenario_confidence(100, 0.5)
    assert any(issubclass(c.category, DeprecationWarning) for c in caught)
    (rec,) = core.estimated_bounds_assumptions(50, 0.01, 2, J_lo=[[0.0]], J_hi=[[1.0]], w=[0.1])
    assert rec.parameters["n_scenarios"] == 50
    assert rec.violation == pytest.approx(2 * (1 - 0.01 ** (1 / 50)))
