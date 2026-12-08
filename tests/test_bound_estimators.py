"""Other estimators of derivative, Lipschitz and disturbance bounds (ddma.bound_estimators)."""

from math import comb

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import bound_estimators as be  # noqa: E402


def _linear(K=400, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[1.0, -0.5, 0.2], [0.0, 0.8, -1.0]])
    Z = rng.uniform(-1, 1, (K, 3))
    R = Z @ A.T + rng.uniform(-noise, noise, (K, 2))
    return A, Z, R


def test_matching_pairs_are_disjoint():
    a, b = be.matching_pairs(11, np.random.default_rng(0))
    assert len(a) == len(b) == 5
    idx = np.concatenate([a, b])
    assert len(np.unique(idx)) == 10


def test_scenario_violation_one_variable_is_prop9():
    assert be.scenario_violation(1000, 1, 1e-3) == pytest.approx(1 - 1e-3 ** (1 / 1000))


@pytest.mark.parametrize("N, d", [(200, 3), (5000, 10)])
def test_scenario_violation_meets_the_binomial_tail(N, d):
    beta = 1e-3
    eps = be.scenario_violation(N, d, beta)

    def tail(e):
        return sum(comb(N, i) * e**i * (1 - e) ** (N - i) for i in range(d))

    assert tail(eps) <= beta * (1 + 1e-9)
    assert tail(eps * 0.99) > beta
    assert eps > be.scenario_violation(N, 1, beta)  # more decision variables, larger eps


def test_jacobian_box_of_exact_linear_data_is_the_matrix():
    A, Z, R = _linear()
    est = be.estimate_jacobian_box(Z, R, 0.0, rng=np.random.default_rng(1))
    assert np.allclose(est.J_lo, A, atol=1e-6) and np.allclose(est.J_hi, A, atol=1e-6)
    # no scenario statement: the cost weights come from the same pairs (math review)
    assert est.guarantee == "none" and est.violation(1e-3) is None


def test_jacobian_box_with_noise_contains_a_box_consistent_with_every_pair():
    A, Z, R = _linear(noise=0.05, seed=2)
    est = be.estimate_jacobian_box(Z, R, 0.05, rng=np.random.default_rng(3))
    a, b = est.info["pairs"]
    dz, dy = Z[a] - Z[b], R[a] - R[b]
    up = np.maximum(dz, 0) @ est.J_hi.T + np.minimum(dz, 0) @ est.J_lo.T + 2 * est.w
    dn = np.maximum(dz, 0) @ est.J_lo.T + np.minimum(dz, 0) @ est.J_hi.T - 2 * est.w
    assert np.all(dy <= up + 1e-7) and np.all(dy >= dn - 1e-7)
    assert np.all(est.J_lo <= est.J_hi)


def test_jacobian_box_rejects_data_that_falsify_the_noise_bound():
    Z = np.array([[0.0], [0.0], [1.0], [2.0]])
    R = np.array([0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="falsify"):
        be.estimate_jacobian_box(Z, R, 0.1, pairs=(np.array([0, 2]), np.array([1, 3])))


def test_max_slope_is_a_lower_bound_on_noise_free_data():
    rng = np.random.default_rng(4)
    Z = rng.uniform(-1, 1, (500, 2))
    R = 2.0 * np.abs(Z[:, 0]) + 0.5 * np.sin(3 * Z[:, 1])  # inf-norm Lipschitz <= 3.5
    est = be.max_slope_lipschitz(Z, R, pairs="all")
    assert 1.5 < est.info["L"][0] <= 3.5
    assert est.guarantee == "none"
    m = be.max_slope_lipschitz(Z, R, rng=rng)
    assert m.guarantee == "scenario" and m.n_decision == 1
    assert m.info["L"][0] <= est.info["L"][0]  # a matching sees fewer pairs
    assert np.allclose(m.J_hi, m.info["L"][0]) and np.allclose(m.J_lo, -m.info["L"][0])


def test_max_slope_about_a_linear_fit_recovers_linear_data():
    A, Z, R = _linear()
    est = be.max_slope_lipschitz(Z, R, center="least_squares", pairs="all")
    assert np.all(est.info["L"] < 1e-8)
    assert np.allclose(est.J_lo, A, atol=1e-6) and np.allclose(est.J_hi, A, atol=1e-6)
    assert est.guarantee == "none"  # the fit uses the matched points


def test_lipschitz_box_has_n_columns():
    lo, hi = be.lipschitz_jacobian_box([1.0, 2.0], n=3)
    assert lo.shape == hi.shape == (2, 3) and np.all(hi[1] == 2.0)


def test_max_slope_counts_only_pairs_with_distinct_points():
    Z = np.array([[0.0], [0.0], [1.0], [2.0]])
    R = np.array([0.0, 0.0, 1.0, 3.0])
    est = be.max_slope_lipschitz(Z, R, pairs=(np.array([0, 2]), np.array([1, 3])))
    assert est.info["L"][0] == pytest.approx(2.0)
    m = be.max_slope_lipschitz(Z, R, rng=np.random.default_rng(0))
    assert m.n_scenarios <= 2


def test_evt_refuses_radius_with_only_equal_points():
    Z = np.array([[0.0], [0.0], [5.0]])
    with pytest.raises(ValueError, match="distinct"):
        be.evt_lipschitz(Z, np.array([0.0, 1.0, 2.0]), 0.1)


def test_noise_margin_lowers_the_slope():
    A, Z, R = _linear(noise=0.05, seed=5)
    plain = be.max_slope_lipschitz(Z, R, 0.0, pairs="all")
    margin = be.max_slope_lipschitz(Z, R, 0.05, pairs="all")
    assert np.all(margin.info["L"] < plain.info["L"])


def test_evt_lipschitz_is_at_least_the_largest_batch_maximum():
    rng = np.random.default_rng(6)
    Z = rng.uniform(-1, 1, (2000, 2))
    R = np.sin(2 * Z[:, 0]) + Z[:, 1] ** 2
    est = be.evt_lipschitz(Z, R, 0.1, rng=np.random.default_rng(7))
    assert est.guarantee == "asymptotic" and est.violation(1e-3) is None
    a, b = be.near_pairs(Z, 0.1)
    s = be._slopes(Z, R[:, None], a, b, np.zeros(1), None)
    assert est.info["L"][0] <= max(s.max(), est.info["weibull_loc"][0]) + 1e-12
    assert est.info["L"][0] >= 0.5 * s.max()
    assert est.info["n_near_pairs"] == len(a)


def test_near_pairs_respect_the_radius():
    rng = np.random.default_rng(8)
    Z = rng.uniform(0, 1, (300, 3))
    r = np.array([0.1, 0.2, 0.3])
    a, b = be.near_pairs(Z, r)
    assert len(a) > 0
    assert np.all(np.abs(Z[a] - Z[b]) <= r + 1e-12)
    # brute force: same number of pairs
    d = np.abs(Z[:, None] - Z[None]) <= r
    assert len(a) == (np.triu(d.all(-1), 1)).sum()


def test_local_disturbance_of_linear_data_is_at_most_the_noise():
    A, Z, R = _linear(K=2000, noise=0.03, seed=9)
    est = be.local_disturbance(Z, R, A, A, 0.3, rng=np.random.default_rng(10))
    assert np.all(est.w <= 0.03 + 1e-12) and np.all(est.w > 0.02)
    assert est.guarantee == "none" and est.violation(1e-3) is None


def test_local_disturbance_is_smaller_than_the_global_one_for_narrow_bounds():
    # nonlinear map, Jacobian bounds too narrow: far pairs need a larger w than near pairs
    rng = np.random.default_rng(11)
    Z = rng.uniform(-2, 2, (3000, 1))
    R = Z[:, 0] ** 2
    J = np.array([[-1.0]]), np.array([[1.0]])  # true derivative range is [-4, 4]
    near = be.local_disturbance(Z, R, *J, 0.2, rng=rng)
    far = be.local_disturbance(Z, R, *J, 4.0, rng=rng)
    assert near.w[0] < far.w[0]


def test_cell_cone_boxes_contain_the_successors_for_true_bounds():
    # the cell-local model of the comparison harness, with the entry's true bounds
    from ddma import benchmarks
    from ddma.benchmarks import vehicle_maze as vm
    from ddma.comparison import knowledge, sampled_entry
    from ddma.comparison._bound_estimators import cell_cone_abstraction
    from ddma.comparison._reach_methods import reach_partition
    from ddma.growth_bound import growth_bound_samples

    b = sampled_entry(benchmarks.get("vehicle_reach_course"))
    k = knowledge(b)
    X = b.sets["X"]
    Xp = reach_partition(X, [5, 5, 4], centred=True)
    pts = [-0.9, 0.0, 0.9]
    inputs = np.array(np.meshgrid(pts, pts, indexing="ij")).reshape(2, -1).T
    rng = np.random.default_rng(12)
    W = b.noise.process

    def sim(x, u):
        return vm.flow(x, u, 0.3, rng.uniform(W.lo, W.hi, (len(x), 3)))

    abst = cell_cone_abstraction(
        X, Xp, inputs, growth_bound_samples(sim, Xp, inputs, 2, np.random.default_rng(13)),
        k.J_lo, k.J_hi, k.w_hi,
    )  # fmt: skip
    lo_c, hi_c = Xp.cell_boxes(np.arange(Xp.n_cells))
    checked = 0
    for q in rng.choice(Xp.n_cells, 15, replace=False):
        for p in range(len(inputs)):
            xs = rng.uniform(lo_c[q], hi_c[q], (100, 3))
            ws = rng.uniform(W.lo, W.hi, (100, 3))
            ws[:50] = np.where(rng.random((50, 3)) < 0.5, W.lo, W.hi)  # extreme w too
            nxt = vm.flow(xs, inputs[p], 0.3, ws)
            assert np.all(nxt >= abst.box_lo[q, p] - 1e-9), (q, p)
            assert np.all(nxt <= abst.box_hi[q, p] + 1e-9), (q, p)
            checked += 1
    assert checked == 15 * len(inputs)
    assert np.all(np.isfinite(abst.box_lo)) and np.all(abst.box_lo <= abst.box_hi)
