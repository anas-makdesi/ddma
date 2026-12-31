"""Other estimators of derivative, Lipschitz and disturbance bounds
(ddma.methods.bound_estimators)."""

from math import comb

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.methods import bound_estimators as be  # noqa: E402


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
    assert est.guarantee == "scenario" and est.n_scenarios == 250  # R-0039 via a matching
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
    from ddma.catalogue._reach import reach_partition
    from ddma.comparison import knowledge, sampled_entry
    from ddma.methods.bound_estimators_recipe import cell_cone_abstraction
    from ddma.methods.growth_bound import growth_bound_samples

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


# ----------------------------------------------------------------------------- guarantees
def _sine(K, rng):
    """f(z) = sin(3 z) on [-1, 1]: true Lipschitz constant 3, curvature defeats a narrow box."""
    Z = rng.uniform(-1, 1, (K, 1))
    return Z, np.sin(3 * Z)


def _fresh_violation(est, rng, n=20_000):
    """Monte Carlo violation level of a fresh pair for the estimate's own inequality."""
    Z, R = _sine(2 * n, rng)
    za, zb, ra, rb = Z[:n], Z[n:], R[:n], R[n:]
    dz = za - zb
    if est.inequality == "lipschitz":
        L = np.asarray(est.info["L"])
        bad = np.abs(ra - rb) > 2 * est.w + L * np.abs(dz).max(axis=1, keepdims=True)
    else:
        up = np.maximum(dz, 0) @ est.J_hi.T + np.minimum(dz, 0) @ est.J_lo.T + 2 * est.w
        bad = ra - rb > up + 1e-12
    return bad.any(axis=1).mean()


def test_max_slope_on_a_matching_has_a_published_guarantee():
    from ddma.core import PairInequality

    _, Z, R = _linear(K=301, noise=0.01, seed=5)
    est = be.max_slope_lipschitz(Z, R, 0.01, rng=np.random.default_rng(0))
    g = est.as_guarantee(1e-3)
    assert isinstance(g.claim, PairInequality) and g.claim.inequality == "lipschitz"
    assert g.status == "published" and g.results == ("R-0039",)
    assert g.sources[0].key == "campi2008exact"
    assert g.confidence == pytest.approx(1 - 2e-3)
    assert g.claim.violation == pytest.approx(2 * (1 - 1e-3 ** (1 / est.n_scenarios)))
    assert g.overall_confidence() == pytest.approx(1 - 2e-3)  # i.i.d. data: a given assumption
    a = est.as_assumption(1e-3)
    assert not a.certified and a.origin == "estimated" and a.results == ("R-0039",)
    assert a.violation == pytest.approx(g.claim.violation)


@pytest.mark.parametrize("which", ["jacobian_box", "centred", "evt", "local_w"])
def test_estimates_without_a_finite_sample_statement_say_so(which):
    _, Z, R = _linear(K=200, noise=0.01, seed=6)
    rng = np.random.default_rng(0)
    est = {
        "jacobian_box": lambda: be.estimate_jacobian_box(Z, R, 0.01, rng=rng),
        "centred": lambda: be.max_slope_lipschitz(Z, R, 0.01, center="least_squares", rng=rng),
        "evt": lambda: be.evt_lipschitz(Z, R, 0.5, 0.01, n_batch=20, m_batches=20, rng=rng),
        "local_w": lambda: be.local_disturbance(Z, R, -np.ones((2, 3)), np.ones((2, 3)), 0.3),
    }[which]()
    assert est.as_guarantee() is None
    a = est.as_assumption()
    assert a.confidence == 0.0 and a.violation == 1.0 and not a.certified
    why = "asymptotic" if which == "evt" else "heuristic"
    assert why in a.statement


def test_holdout_gives_any_estimate_the_tac_statement():
    rng = np.random.default_rng(1)
    Z, R = _sine(400, rng)
    i1, i2 = be.split_data(len(Z), 0.5, rng)
    assert not set(i1) & set(i2) and len(i1) + len(i2) == 400
    est = be.estimate_jacobian_box(Z[i1], R[i1], 0.0, rng=rng)
    val = be.validate_on_holdout(est, Z[i2], R[i2], rng)
    assert val.guarantee == "scenario" and val.n_scenarios == 100 and val.n_decision == 1
    assert np.all(val.w >= est.w) and np.array_equal(val.J_lo, est.J_lo)
    g = val.as_guarantee(1e-3)
    assert g.status == "published" and g.results == ("R-0008",)
    assert g.sources[0].key == "makdesi2024datadriven" and g.claim.inequality == "growth"
    assert val.method == "jacobian_box+holdout"
    with pytest.raises(ValueError, match="shape"):
        be.validate_on_holdout(est, np.hstack([Z[i2], Z[i2]]), R[i2])


@pytest.mark.parametrize("which", ["max_slope", "holdout"])
def test_stated_violation_holds_with_the_stated_confidence(which):
    """Monte Carlo over data sets: the violation of a fresh pair exceeds the stated level at
    most a beta share of the time (R-0039, R-0008), on a curved map where it is not 0."""
    beta, trials, fails = 0.2, 150, 0
    rng = np.random.default_rng(7)
    for _ in range(trials):
        Z, R = _sine(40, rng)
        if which == "max_slope":
            est = be.max_slope_lipschitz(Z, R, 0.0, rng=rng)
        else:
            i1, i2 = be.split_data(40, 0.5, rng)
            est = be.validate_on_holdout(
                be.estimate_jacobian_box(Z[i1], R[i1], 0.0, rng=rng), Z[i2], R[i2], rng
            )
        eps = est.violation(beta)
        fails += _fresh_violation(est, rng, 4000) > eps
    # binomial(150, 0.2): mean 30, sd 4.9; the bound is tight only for fully supported
    # problems, so the observed rate may be lower but must not be clearly higher
    assert fails <= trials * beta + 3 * np.sqrt(trials * beta * (1 - beta))


def test_pair_inequality_claim_to_dict():
    from ddma.core import PairInequality

    c = PairInequality("growth", 0.25, {"w": [0.1]})
    assert c.to_dict() == {
        "type": "claim", "kind": "pair_inequality", "inequality": "growth", "violation": 0.25,
        "parameters": {"w": [0.1]},
    }  # fmt: skip
    with pytest.raises(ValueError):
        PairInequality("growth", 1.5)
    with pytest.raises(ValueError):
        be.BoundEstimate(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1), "x", "scenario")


def test_all_pairs_keep_the_statement_of_a_matching():
    _, Z, R = _linear(K=101, noise=0.01, seed=8)
    rng = np.random.default_rng(0)
    full = be.max_slope_lipschitz(Z, R, 0.01, pairs="all", rng=rng)
    match = be.max_slope_lipschitz(Z, R, 0.01, rng=np.random.default_rng(0))
    assert full.guarantee == "scenario" and full.n_scenarios == 50
    assert np.all(full.info["L"] >= match.info["L"])
    assert full.as_guarantee().results == ("R-0039",)
    g = match.as_guarantee()
    assert g.claim.parameters["condition"] == "z != z'"
    given = be.max_slope_lipschitz(Z, R, 0.01, pairs=(np.arange(5), np.arange(5, 10)))
    assert given.as_guarantee() is None


@pytest.mark.parametrize("unit", [1e-6, 1e-8])
def test_jacobian_box_does_not_depend_on_the_unit_of_the_output(unit):
    """The solver may miss a row by 1e-7: outputs of size 1e-6 gave a box that did not explain
    the data (F-1073, F-1187)."""
    rng = np.random.default_rng(0)
    Z = rng.uniform(-1, 1, (200, 2))
    Y = np.sin(Z) @ [[1.0], [0.5]]
    pairs = be.matching_pairs(200, np.random.default_rng(1))
    one = be.estimate_jacobian_box(Z, Y, 1e-3, pairs)
    tiny = be.estimate_jacobian_box(Z, unit * Y, unit * 1e-3, pairs)
    np.testing.assert_allclose(tiny.J_lo / unit, one.J_lo, rtol=1e-9)
    np.testing.assert_allclose(tiny.J_hi / unit, one.J_hi, rtol=1e-9)
