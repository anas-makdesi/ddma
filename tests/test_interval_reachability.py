"""ddma.interval_reachability and ddma.oracles: interval reachability methods of TIRA
(Meyer, Devonport, Arcak 2019; book 2021) as successor oracles."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box  # noqa: E402
from ddma.interval_reachability import (  # noqa: E402
    GrowthBoundReachability,
    JacobianBounds,
    MixedMonotoneReachability,
    MonotoneReachability,
    SampledDataMixedMonotone,
    decomposition_points,
    ode_flow,
    orthant_signs,
    select_method,
    sensitivity_bounds_interval,
    sensitivity_bounds_sampled,
)
from ddma.mixed_monotone import sign_stable_decomposition  # noqa: E402
from ddma.oracles import SuccessorOracle, build_oracle_abstraction  # noqa: E402
from ddma.symbolic import (  # noqa: E402
    LipschitzGrowthBound,
    build_box_abstraction,
    lipschitz_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)


def contains(box, Y, tol=1e-9):
    lo, hi = box
    return bool(np.all(Y >= lo - tol) and np.all(Y <= hi + tol))


# --------------------------------------------------------------------- decomposition


def test_points_rule_matches_tira_eq6():
    lo = np.array([[-1.0, -3.0, 2.0, -np.inf, -2.0]])
    hi = np.array([[3.0, -1.0, 5.0, -0.5, np.inf]])
    alpha, hat = decomposition_points(lo, hi)
    # centre >= 0 -> x, alpha = max(0, -lo); centre < 0 -> x_hat, alpha = max(0, hi)
    assert hat.tolist() == [[False, True, False, True, False]]
    assert np.allclose(alpha, [[1.0, 0.0, 0.0, 0.0, 2.0]])


def test_points_unbounded_both_sides_raises_unless_diagonal():
    lo = np.array([[-np.inf, 0.0], [0.0, -np.inf]])
    hi = np.array([[np.inf, 1.0], [1.0, np.inf]])
    with pytest.raises(ValueError, match="unbounded on both sides"):
        decomposition_points(lo, hi)
    alpha, hat = decomposition_points(lo, hi, skip_diagonal=True)
    assert np.all(np.diag(alpha) == 0) and not np.any(np.diag(hat))


def test_book_eq_4_3_counterexample_is_handled():
    """F(x) = -1.5 x on [0, 1] with bounds [-2, -1]: App. A gives L = 0, the book's rule
    (x_j when L_ij >= 0) then gives g(x, x_hat) = -1.5 x and the inverted interval
    [0, -1.5]; the TIRA rule gives [-1.5, 0]."""
    o = MixedMonotoneReachability(
        lambda x, u, w: -1.5 * x, JacobianBounds(np.array([[-2.0]]), np.array([[-1.0]]))
    )
    lo, hi = o.box_image([[0.0]], [[1.0]])
    assert np.allclose(lo, [[-1.5]], atol=1e-9) and np.allclose(hi, [[0.0]], atol=1e-9)
    alpha, hat = decomposition_points(np.array([[-2.0]]), np.array([[-1.0]]))
    assert hat[0, 0] and alpha[0, 0] == 0  # the book's rule would take x, not x_hat


def test_dt_mixed_monotone_equals_coogan_on_sign_stable():
    def F(x, u, w):
        return np.stack(
            [0.5 * x[:, 0] - 0.2 * x[:, 1] ** 3 + w[:, 0], 0.3 * x[:, 0] + 0.8 * x[:, 1]], 1
        )

    # on [0, 1]^2: dF1/dx1 = 0.5, dF1/dx2 = -0.6 x2^2 in [-0.6, 0], dF2 = (0.3, 0.8)
    J = JacobianBounds(
        [[0.5, -0.6], [0.3, 0.8]], [[0.5, 0.0], [0.3, 0.8]], [[1.0], [0.0]], [[1.0], [0.0]]
    )
    W = ([-0.1], [0.1])
    o = MixedMonotoneReachability(F, J, W)
    D = sign_stable_decomposition(F, [[1, -1], [1, 1]], [[1], [0]], W=[W])
    lo, hi = RNG.random((50, 2)) * 0.5, None
    hi = lo + RNG.random((50, 2)) * 0.5
    a = o.box_image(lo, hi)
    b = D.box_image(lo, hi)
    assert np.allclose(a[0], b[0], atol=1e-10) and np.allclose(a[1], b[1], atol=1e-10)


def test_dt_mixed_monotone_contains_samples_with_mixed_signs():
    def F(x, u, w):
        return np.stack(
            [
                x[:, 0] + 0.3 * np.sin(3 * x[:, 1]) + w[:, 0],
                0.5 * x[:, 1] - 0.4 * x[:, 0] ** 2 + u[:, 0],
            ],
            1,
        )

    # on X = [-1, 1]^2: dF1/dx2 = 0.9 cos in [-0.9, 0.9]; dF2/dx1 = -0.8 x1 in [-0.8, 0.8]
    J = JacobianBounds([[1, -0.9], [-0.8, 0.5]], [[1, 0.9], [0.8, 0.5]], [[1], [0]], [[1], [0]])
    o = MixedMonotoneReachability(F, J, ([-0.05], [0.05]))
    assert isinstance(o, SuccessorOracle)
    for _ in range(20):
        lo = -1 + RNG.random(2) * 1.5
        hi = np.minimum(lo + RNG.random(2) * 0.5, 1)
        u = RNG.uniform(-1, 1, (1, 1))
        box = o.box_image(lo[None], hi[None], u)
        X0 = lo + (hi - lo) * RNG.random((500, 2))
        Y = F(X0, np.repeat(u, 500, 0), RNG.uniform(-0.05, 0.05, (500, 1)))
        assert contains(box, Y)


def test_dt_wrong_bounds_detected():
    o = MixedMonotoneReachability(lambda x, u, w: -x, JacobianBounds(np.eye(1), np.eye(1)))
    with pytest.raises(ValueError, match="do not hold"):
        o.box_image([[0.0]], [[1.0]])


# --------------------------------------------------------------------- continuous time

A = np.array([[-1.0, 2.0], [-0.5, -1.0]])
W2 = ([-0.1, -0.1], [0.1, 0.1])


def lin(x, u, w):
    return x @ A.T + w


def _tv_flow(lo, hi, tau, n=300, pieces=6):
    """Samples of the true reachable set with piecewise-constant disturbance signals."""
    flows = ode_flow(lin, tau / pieces)
    x = lo + (hi - lo) * RNG.random((n, 2))
    for _ in range(pieces):
        x = flows(x, None, RNG.uniform(-0.1, 0.1, (n, 2)))
    return x


def test_ct_mixed_monotone_contains_time_varying_disturbance():
    J = JacobianBounds(A, A, np.eye(2), np.eye(2))
    o = MixedMonotoneReachability(lin, J, W2, continuous=True, tau=1.0)
    lo, hi = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    box = o.box_image(lo[None], hi[None])
    assert contains(box, _tv_flow(lo, hi, 1.0))
    a = o.assumption()
    assert not a.certified and "integration" in a.statement  # integration error not bounded


def test_ct_mixed_monotone_diagonal_may_be_unbounded():
    lo = A.copy()
    hi = A.copy()
    lo[0, 0] = lo[1, 1] = -np.inf
    hi[0, 0] = hi[1, 1] = np.inf
    o = MixedMonotoneReachability(
        lin, JacobianBounds(lo, hi, np.eye(2), np.eye(2)), W2, continuous=True, tau=1.0
    )
    o2 = MixedMonotoneReachability(
        lin, JacobianBounds(A, A, np.eye(2), np.eye(2)), W2, continuous=True, tau=1.0
    )
    b1, b2 = o.box_image([[0, 0]], [[1, 1]]), o2.box_image([[0, 0]], [[1, 1]])
    assert np.allclose(b1[0], b2[0]) and np.allclose(b1[1], b2[1])


def test_ct_leaving_X_gives_box_around_X():
    J = JacobianBounds(A, A, np.eye(2), np.eye(2))
    X = Box([-0.2, -0.2], [1.0, 1.0])
    o = MixedMonotoneReachability(lin, J, W2, continuous=True, tau=1.0, X=X)
    lo, hi = o.box_image([[0.0, 0.0], [0.2, 0.2]], [[1.0, 1.0], [0.4, 0.4]])
    assert np.all(lo[0] < X.lo) and np.all(hi[0] > X.hi)  # left X: disabled by a builder
    assert np.all(lo[1] >= X.lo - 1e-9) and np.all(hi[1] <= X.hi + 1e-9)


def test_monotone_equals_ct_mixed_monotone_on_monotone_system():
    """TIRA Prop. 7: for a monotone system Prop. 6 gives the tight box of Prop. 13."""
    B = np.array([[-1.0, 0.5], [0.3, -2.0]])  # cooperative

    def f(x, u, w):
        return x @ B.T + 0.1 * np.sin(x) + w

    signs = orthant_signs(np.sign(B), np.eye(2), continuous=True)
    assert signs is not None
    eps, delta = signs
    J = JacobianBounds(B - 0.1, B + 0.1, np.eye(2), np.eye(2))
    mm = MixedMonotoneReachability(f, J, W2, continuous=True, tau=0.7)
    mono = MonotoneReachability(ode_flow(f, 0.7), eps, delta, W2, continuous=True, tau=0.7)
    lo, hi = np.array([[0.0, -1.0]]), np.array([[0.5, 0.2]])
    a, b = mm.box_image(lo, hi), mono.box_image(lo, hi)
    assert np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], atol=1e-6)


def test_orthant_signs():
    # x1 inhibits x2 and x2 inhibits x1: monotone for eps = (0, 1)
    e, d = orthant_signs([[1, -1], [-1, 1]], [[1], [-1]])
    assert (e[0] ^ e[1]) == 1 and (e[0] ^ d[0]) == 0
    assert orthant_signs([[0, 1], [-1, 0]], continuous=True) is None  # odd cycle
    assert orthant_signs([[-1, 0], [0, 1]]) is None  # discrete time: negative diagonal
    assert orthant_signs([[-1, 0], [0, 1]], continuous=True) is not None


def test_dt_monotone_is_tight():
    def F(x, u, w):
        return np.stack([x[:, 0] - 0.2 * x[:, 1] + w[:, 0], -0.3 * x[:, 0] + 0.5 * x[:, 1]], 1)

    eps, delta = orthant_signs([[1, -1], [-1, 1]], [[1], [0]])
    o = MonotoneReachability(F, eps, delta, ([-0.1], [0.1]))
    lo, hi = np.array([[0.0, 0.0]]), np.array([[1.0, 2.0]])
    box = o.box_image(lo, hi)
    corners = np.array([[a, b] for a in (0, 1) for b in (0, 2)], float)
    Y = np.vstack([F(corners, None, np.full((4, 1), s)) for s in (-0.1, 0.1)])
    assert np.allclose(box[0], Y.min(0)) and np.allclose(box[1], Y.max(0))


# --------------------------------------------------------------------- sampled data


def test_sensitivity_interval_encloses_expm():
    from scipy.linalg import expm

    J = JacobianBounds(A - 0.1, A + 0.1)
    S = sensitivity_bounds_interval(J, 0.8)
    for _ in range(20):
        M = A + RNG.uniform(-0.1, 0.1, A.shape)
        E = expm(M * 0.8)
        assert np.all(E >= S.x_lo - 1e-12) and np.all(E <= S.x_hi + 1e-12)
    with pytest.raises(ValueError, match="Taylor order"):
        sensitivity_bounds_interval(JacobianBounds(10 * A, 10 * A), 1.0, order=1)
    with pytest.raises(ValueError, match="finite"):
        sensitivity_bounds_interval(JacobianBounds(np.full((1, 1), -np.inf), np.zeros((1, 1))), 1.0)


def test_sampled_data_contains_constant_disturbance():
    J = JacobianBounds(A, A, np.eye(2), np.eye(2))
    flow = ode_flow(lin, 1.0)
    S = sensitivity_bounds_interval(J, 1.0)
    o = SampledDataMixedMonotone(flow, S, W2)
    lo, hi = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    box = o.box_image(lo[None], hi[None])
    X0 = lo + (hi - lo) * RNG.random((400, 2))
    Y = flow(X0, None, RNG.uniform(-0.1, 0.1, (400, 2)))
    assert contains(box, Y)
    assert not o.assumption().certified  # the integration


def test_sampled_sensitivity_is_estimated():
    flow = ode_flow(lin, 1.0)
    S = sensitivity_bounds_sampled(flow, [0, 0], [1, 1], None, W2, n_w=2, n_samples=10, rng=1)
    assert not S.certified
    # linear: every sample has the same sensitivity, e^{A tau}
    from scipy.linalg import expm

    assert np.allclose(S.x_lo, expm(A), atol=1e-5) and np.allclose(S.x_hi, expm(A), atol=1e-5)
    o = SampledDataMixedMonotone(flow, S, W2)
    a = o.assumption()
    assert a.origin == "estimated" and not a.certified


# --------------------------------------------------------------------- growth bound


def test_growth_bound_matches_reissig_radius():
    gb = LipschitzGrowthBound(lipschitz_matrix(A, A), 1.0, w_bar=[0.1, 0.1])
    flow = ode_flow(lin, 1.0)
    o = GrowthBoundReachability(flow, gb, W2, n_w=2)
    lo, hi = np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]])
    blo, bhi = o.box_image(lo, hi)
    r = gb(np.array([0.5, 0.5]))
    assert np.allclose((bhi - blo) / 2, r, rtol=1e-9)
    assert contains((blo, bhi), _tv_flow(lo[0], hi[0], 1.0))


def test_select_method():
    assert select_method(True, contraction=True, jacobian_bounds=True) == "growth_bound"
    assert select_method(True, jacobian_bounds=True) == "ct_mixed_monotone"
    assert select_method(True) == "sampled_data_sampling"
    assert select_method(False, jacobian_bounds=True) == "dt_mixed_monotone"
    with pytest.raises(ValueError):
        select_method(False)


# --------------------------------------------------------------------- abstraction


def test_oracle_abstraction_equals_box_abstraction_and_is_frr():
    def F(x, u, w):
        return np.stack(
            [0.9 * x[:, 0] + 0.1 * x[:, 1] + u[:, 0] + w[:, 0], 0.8 * x[:, 1] - 0.05 * x[:, 0]], 1
        )

    J = JacobianBounds(
        [[0.9, 0.1], [-0.05, 0.8]], [[0.9, 0.1], [-0.05, 0.8]], [[1], [0]], [[1], [0]]
    )
    o = MixedMonotoneReachability(F, J, ([-0.02], [0.02]))
    X = Box([0.0, 0.0], [1.0, 1.0])
    U = np.array([[-0.1], [0.0], [0.1]])
    a = build_oracle_abstraction(o, X, U, [8, 8])
    b = build_box_abstraction(o.box_image, X, U, [8, 8])
    assert np.array_equal(a.enabled, b.enabled) and np.array_equal(a.first, b.first)
    assert a._relation.kind == "feedback_refinement"
    keys = {c.key for c in a.guarantee.sources}
    assert {"meyer2021interval", "reissig2017feedback"} <= keys


# --------------------------------------------------------------------- reproductions


@pytest.fixture(scope="module")
def tira():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("hscc2019_tira")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_traffic_jacobian_bounds_hold_on_samples(tira):
    """The derived Jacobian bounds of the traffic network contain finite differences of f
    at random states (where f is differentiable)."""
    f, J = tira.traffic(5)
    x = RNG.uniform(0, 320, (300, 5))
    h = 1e-6
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        d = (f(x + e, None, np.zeros_like(x)) - f(x - e, None, np.zeros_like(x))) / (2 * h)
        assert np.all(d >= J.x_lo[:, j] - 1e-6) and np.all(d <= J.x_hi[:, j] + 1e-6)


def test_traffic_boxes_contain_samples(tira):
    res, flow, W = tira.methods(
        3, np.array([[150.0, 180.0, 100.0]]), np.array([[200.0, 300.0, 220.0]])
    )
    X0 = np.array([150, 180, 100]) + np.array([50, 120, 120]) * RNG.random((300, 3))
    P = W[0] + (W[1] - W[0]) * RNG.random((300, 3))
    Y = flow(X0, None, P)
    for lo, hi, _ in res.values():
        assert contains((lo, hi), Y)


def test_harness_local_ct_method_wins_part_of_the_course():
    """The CT method with local Jacobian bounds on the bicycle course (a grid finer than the
    quick preset's): a non-empty winning set, no sampled reach-avoid violation."""
    pytest.importorskip("scipy")
    from ddma import comparison as cmp
    from ddma.benchmarks import get
    from ddma.comparison._core import default_budget

    options = dict(default_budget("vehicle_reach_course").options)
    options["cells_per_axis"] = [19, 19, 15]
    budget = cmp.Budget(cells=19, n_test=2_000, options=options)
    r = cmp.run_method(
        "ddma.interval_reachability.ct_mixed_monotone.local.reach",
        get("vehicle_reach_course"),
        budget,
    )
    assert r.status == "ok", r.message
    assert r.metrics["winning_fraction"] > 0.1
    assert r.metrics["reach_violation_rate"] == 0.0
    assert r.metrics["reach_violation_rate_vertices"] == 0.0
    assert r.refuted is None and r.vacuous is None


def test_callable_bounds_are_uncertified_unless_marked():
    J = JacobianBounds(np.array([[0.5]]), np.array([[0.5]]), certified=False)

    def bounds(lo, hi, u):
        return J

    o = MixedMonotoneReachability(lambda x, u, w: 0.5 * x, bounds, n_w=0)
    assert not o.assumption().certified
    bounds.certified = True  # claims certified but returns uncertified bounds
    with pytest.raises(ValueError, match="certified"):
        o.box_image([[0.0]], [[1.0]])


def test_continuous_time_oracles_always_carry_the_integration_assumption():
    def flow(x, u, w):
        return 0.9 * np.asarray(x)

    o = MonotoneReachability(flow, [0], continuous=True, tau=1.0)
    assert not o.assumption().certified
    flow.exact = True
    assert MonotoneReachability(flow, [0], continuous=True, tau=1.0).assumption().certified


def test_sampled_sensitivity_infers_n_w_and_skips_corners_in_high_dimension():
    def flow(x, u, w):
        return np.asarray(x) + np.asarray(w)

    S = sensitivity_bounds_sampled(flow, [0.0], [1.0], None, ([0.0], [1.0]), n_samples=5)
    assert S.n_w == 1
    n = 20
    S = sensitivity_bounds_sampled(
        flow, np.zeros(n), np.ones(n), None, (np.zeros(n), np.ones(n)), n_samples=3
    )
    assert S.n == n and S.n_w == n


def test_interval_sensitivity_large_norm_does_not_overflow():
    A = 10.0 * np.eye(2)
    S = sensitivity_bounds_interval(JacobianBounds(A, A), 15.0)
    assert S.n == 2  # the Taylor-order search ran without an OverflowError


def test_local_ct_bounds_cite_r0037_and_global_ones_do_not():
    J = JacobianBounds(np.array([[-1.0]]), np.array([[-1.0]]))
    glob = MixedMonotoneReachability(lambda x, u, w: -x, J, continuous=True, tau=0.1)
    assert "R-0037" not in glob.assumption().results

    def local(lo, hi, u):
        return J

    local.certified = True
    loc = MixedMonotoneReachability(lambda x, u, w: -x, local, n_w=0, continuous=True, tau=0.1)
    assert "R-0037" in loc.assumption().results


def test_matlab_reference_is_current():
    """matlab/tests/reference_interval_reachability.json matches what Python computes now
    (run_interval_reachability_tests.m compares MATLAB with it); numbers to 1e-9."""
    import json
    from importlib import util
    from pathlib import Path

    ref = Path(__file__).resolve().parents[1] / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_interval_reachability", ref / "make_reference_interval_reachability.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_interval_reachability.json").read_text())

    def same(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
        if isinstance(a, float) or isinstance(b, float):
            return abs(a - b) <= 1e-9 * (1 + abs(b))
        return a == b

    assert same(new, saved)


def test_traffic_sdmm_cost_dominated_by_matrix_exponential(tira):
    """TIRA Sec. 5 claim, with the Jacobian bounds derived here: most of the time of the
    sampled-data method with interval arithmetic is the interval matrix exponential, and
    that part grows much faster with the dimension than the box image itself."""
    small, large = tira.sdmm_cost_split(15), tira.sdmm_cost_split(30)
    for c in (small, large):
        assert c["SDMM exp"] > 0.6 * (c["SDMM exp"] + c["SDMM image"])
    assert large["SDMM exp"] / small["SDMM exp"] > 2 * large["SDMM image"] / small["SDMM image"]
