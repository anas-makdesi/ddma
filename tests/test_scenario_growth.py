"""Scenario growth bounds (Kazemi et al. 2024; roadmap M2.3)."""

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import FiniteDynamics, has  # noqa: E402
from ddma.core.finite_model.rectangular import RectangularPartition  # noqa: E402
from ddma.methods.scenario_growth import (  # noqa: E402
    FlowLipschitz,
    ball_radius_for_probability,
    binomial_tail,
    build_scenario_abstraction,
    estimate_flow_lipschitz,
    fit_scenario_growth,
    pair_failure_bound,
    pair_sample_size,
    sample_cell,
    sample_dimension,
    scenario_margin,
    scenario_sample_size,
    scenario_violation_confidence,
)

A = np.array([[-0.5, 0.3], [0.1, -0.4]])
TAU = 0.3


def flow_matrices():
    from scipy.linalg import expm

    M = expm(np.block([[A, np.eye(2)], [np.zeros((2, 4))]]) * TAU)
    return M[:2, :2], M[:2, 2:]  # x' = P x + G (w + u)


def simulate(x, u, w):
    P, G = flow_matrices()
    return x @ P.T + (w + u[0]) @ G.T


def true_lipschitz():
    # ||P dx + G dw||_inf <= ||[P G]||_inf ||(dx, dw)||_inf, attained for linear maps
    P, G = flow_matrices()
    return float(np.abs(np.hstack([P, G])).sum(1).max())


def test_binomial_tail_matches_direct_sum():
    for N, z, q in [(10, 0.2, 3), (50, 0.05, 6), (7, 0.5, 7)]:
        direct = sum(math.comb(N, i) * z**i * (1 - z) ** (N - i) for i in range(q))
        assert binomial_tail(N, z, q) == pytest.approx(direct, rel=1e-10)
    assert binomial_tail(2, 0.1, 3) == 1.0
    assert scenario_violation_confidence(838, 0.01, 3) >= 0.99
    with pytest.raises(ValueError):
        binomial_tail(10, 0.0, 2)


def test_sample_size_matches_figures_11_and_12():
    # paper Figs. 11-12 (path planning, zeta = 0.01 or beta = 0.01) are reproduced with q
    # equal to the sample-space dimension (3 without, 6 with disturbance)
    assert scenario_sample_size(0.01, 0.01, 3) == 838
    assert scenario_sample_size(0.01, 0.01, 6) == 1307
    assert scenario_sample_size(0.01, 0.2, 6) == 790
    assert scenario_sample_size(0.02, 0.01, 6) == 652
    N = scenario_sample_size(0.05, 1e-6, 12)
    assert binomial_tail(N, 0.05, 12) <= 1e-6 < binomial_tail(N - 1, 0.05, 12)


def test_sample_dimension_drops_zero_disturbances():
    assert sample_dimension(3, [0.01, 0, 0]) == 4
    assert sample_dimension(2, [0, 0]) == 2


def test_ball_radius_closed_form_and_saturation():
    a = np.array([0.1, 0.2, 0.05])
    r_paper = ball_radius_for_probability(1e-3, a, "paper")
    assert r_paper == pytest.approx(2 * (1e-3 * a.prod()) ** (1 / 3))
    assert ball_radius_for_probability(1e-3, a) == pytest.approx(r_paper)
    # large probability: the closed form is invalid, the corrected radius still satisfies
    # prod min(1, rho / (2 a_i)) = prob
    with pytest.raises(ValueError):
        ball_radius_for_probability(0.5, a, "paper")
    rho = ball_radius_for_probability(0.5, a)
    assert np.prod(np.minimum(1, rho / (2 * a))) == pytest.approx(0.5, rel=1e-9)
    assert ball_radius_for_probability(0.5, [0.0, 0.0]) == 0.0


def test_margin_formulas():
    r, wb = np.array([0.01, 0.02]), np.array([0.005, 0.0])
    rho = 2 * (0.01 * 0.01 * 0.02 * 0.005) ** (1 / 3)
    assert scenario_margin(1.5, 0.01, r, wb, "paper") == pytest.approx(3.0 * rho)
    assert scenario_margin(1.5, 0.01, r, wb) == pytest.approx(1.5 * rho)
    assert scenario_margin(1.5, 0.01, r, wb, row_sum_cap=3.0) == pytest.approx(4.5 * rho)
    # with s = L_phi the corrected margin is the paper's
    assert scenario_margin(1.5, 0.01, r, wb, row_sum_cap=1.5) == pytest.approx(3.0 * rho)
    with pytest.raises(ValueError):
        scenario_margin(1.5, 0.01, r, wb, row_sum_cap=-1.0)
    with pytest.raises(ValueError):
        scenario_margin(1.5, 0.01, r, wb, row_sum_cap=None)
    with pytest.raises(ValueError, match="non-negative"):
        scenario_margin(1.5, 0.01, r, [-0.1, 0.0])
    with pytest.raises(ValueError):
        ball_radius_for_probability(5.0, [0.0, 0.0])


def test_fit_satisfies_constraints_and_cap():
    rng = np.random.default_rng(0)
    lo, hi, wb = np.array([0.0, 0.0]), np.array([0.2, 0.2]), np.array([0.05, 0.05])
    xs, ws = sample_cell(lo, hi, wb, 200, rng)
    assert np.all((xs >= lo) & (xs <= hi)) and np.all(np.abs(ws) <= wb)
    c = (lo + hi) / 2
    Xp, nom = simulate(xs, [0.0], ws), simulate(c[None], [0.0], np.zeros((1, 2)))[0]
    for cap in (None, 0.0, 0.5):
        th, of = fit_scenario_growth(xs, Xp, c, nom, 0.01, row_sum_cap=cap)
        assert np.all(th >= 0) and np.all(of >= 0)
        lhs = np.abs(Xp - nom) + 0.01
        assert np.all(lhs <= np.abs(xs - c) @ th.T + of + 1e-9)
        if cap is not None:
            assert np.all(th.sum(1) <= cap + 1e-9)
    assert np.all(fit_scenario_growth(xs, Xp, c, nom, 0.01)[0] == 0)  # default cap 0
    with pytest.raises(ValueError, match="infeasible"):
        fit_scenario_growth(xs, Xp, c, nom, 0.01, theta_max=1e-6)


def test_row_split_equals_joint_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(1)
    lo, hi, wb = np.array([0.0, 0.0]), np.array([0.5, 0.5]), np.array([0.1, 0.1])
    xs, ws = sample_cell(lo, hi, wb, 60, rng)
    c = (lo + hi) / 2
    Xp, nom = simulate(xs, [0.0], ws), simulate(c[None], [0.0], np.zeros((1, 2)))[0]
    th, of = fit_scenario_growth(xs, Xp, c, nom, 0.02, row_sum_cap=1.0)
    a = np.hstack([np.abs(xs - c), np.ones((60, 1))])
    b = np.abs(Xp - nom) + 0.02
    A_ub = np.vstack([np.kron(np.eye(2)[i], -a) for i in range(2)])
    A_cap = np.kron(np.eye(2), [1.0, 1.0, 0.0])
    res = linprog(
        np.ones(6),
        A_ub=np.vstack([A_ub, A_cap]),
        b_ub=np.concatenate([-b.T.ravel(), [1.0, 1.0]]),
        bounds=[(0, 1e6)] * 6,
    )
    assert th.sum() + of.sum() == pytest.approx(res.fun, rel=1e-6)


@pytest.mark.parametrize(
    "kind, cap, q", [("corrected", None, 2), ("corrected", 2.0, 6), ("paper", None, 6)]
)
def test_abstraction_contains_exact_reach_sets(kind, cap, q):
    P, G = flow_matrices()
    wb = np.array([0.05, 0.0])
    X = RectangularPartition.uniform([0, 0], [2, 2], [4, 4])
    inputs = np.array([[0.0], [0.5]])
    ab = build_scenario_abstraction(
        simulate, X, inputs, wb, TAU, FlowLipschitz(true_lipschitz()), 0.01, 0.01, kind,
        np.random.default_rng(0), row_sum_cap=cap,
    )  # fmt: skip
    assert ab.q == q and ab.n_samples == pair_sample_size(0.01, 0.01 / 32, 2, kind, cap or 0.0)
    # independent values: closed form for cap 0, row count n B(N, zeta, n + 1), Eq. (6)
    b = 0.01 / 32
    expected = {
        ("corrected", None): math.ceil(math.log(2 / b) / -math.log(0.99)),
        ("corrected", 2.0): next(N for N in range(3, 9999) if 2 * binomial_tail(N, 0.01, 3) <= b),
        ("paper", None): scenario_sample_size(0.01, b, 6),
    }
    assert ab.n_samples == expected[kind, cap]
    pars = g_pars = ab.guarantee.assumptions[2].parameters
    assert g_pars["N"] == ab.n_samples and 32 * pars["pair_failure_bound"] <= 0.01
    if kind == "corrected" and cap is None:
        assert np.all(ab.theta == 0)
    # exact reach radius of a cell around the nominal successor: |P| r + |G| w_bar
    exact = np.abs(P) @ np.array([0.25, 0.25]) + np.abs(G) @ wb
    assert np.all(ab.reach >= exact)
    T = ab.finite_system()
    assert has(T, FiniteDynamics) and ab.n_transitions() > 0
    g = ab.guarantee
    assert g.confidence == pytest.approx(0.99) and g.overall_confidence() == pytest.approx(0.99)
    assert g.status == ("new_unproven" if kind == "corrected" else "published")
    # the corrected variant rests on the reviewed result R-0028 (still a new result)
    assert g.results == (("R-0028",) if kind == "corrected" else ())
    assert "(open)" not in g.note  # cell half-widths 0.25 < 1: unique optimiser also for s > 0
    rng = np.random.default_rng(5)
    for _ in range(200):
        x = rng.uniform(0, 2, (1, 2))
        qx = int(X.index_of(x)[0])
        for p in T.enabled(qx):
            y = simulate(x, inputs[p], rng.uniform(-wb, wb, (1, 2)))
            assert int(X.index_of(y)[0]) in T.successors(qx, p)


def test_estimated_constant_makes_guarantee_conditional_and_fixed_n():
    X = RectangularPartition.uniform([0, 0], [1, 1], [2, 2])
    lip = FlowLipschitz(2.0, origin="estimated")
    assert lip.assumption().certified is False
    ab = build_scenario_abstraction(
        simulate, X, [[0.0]], [0.05, 0.05], TAU, lip, 0.05, 0.01,
        rng=np.random.default_rng(0), n_samples=100,
    )  # fmt: skip
    assert ab.n_samples == 100
    assert ab.beta == pytest.approx(4 * pair_failure_bound(100, 0.05, 2))
    assert ab.beta == pytest.approx(4 * 2 * 0.95**100)  # the row-by-row count is the smaller
    assert ab.guarantee.conditional() and ab.guarantee.overall_confidence() is None
    assert ab.time.period == TAU
    with pytest.raises(ValueError):
        FlowLipschitz(1.0, origin="guess")
    with pytest.raises(ValueError):
        build_scenario_abstraction(simulate, X, [[0.0]], 0.0, TAU, lip, 0.1, 0.1, kind="x")
    with pytest.raises(ValueError, match="corrected"):
        build_scenario_abstraction(
            simulate, X, [[0.0]], 0.0, TAU, lip, 0.1, 0.1, kind="paper", row_sum_cap=1.0
        )


def test_lipschitz_estimate_is_close_on_linear_flow():
    L = true_lipschitz()
    est = estimate_flow_lipschitz(
        simulate, [0, 0], [2, 2], [0.1, 0.1], [0.0], delta=0.05, n=200, m=40,
        rng=np.random.default_rng(2),
    )  # fmt: skip
    assert est.origin == "estimated" and est.certified is False
    assert 0.8 * L <= est.L <= 1.5 * L
    with pytest.raises(ValueError, match="delta"):
        estimate_flow_lipschitz(simulate, [0, 0], [2, 2], [0.1, 0.1], [0.0], delta=0.0)


def test_cap_zero_is_the_exact_maximum():
    rng = np.random.default_rng(3)
    xs = rng.uniform(0, 1e-3, (500, 2))
    Xp = 1e-6 * rng.standard_normal((500, 2))
    th, of = fit_scenario_growth(xs, Xp, [5e-4, 5e-4], [0.0, 0.0], 1e-7, 0.0)
    assert np.all(th == 0) and np.array_equal(of, np.abs(Xp).max(0) + 1e-7)
    # a cap with all |x_k - x_q| < 1: same exact optimum, no solver
    th, of2 = fit_scenario_growth(xs, Xp, [5e-4, 5e-4], [0.0, 0.0], 1e-7, 0.7)
    assert np.all(th == 0) and np.array_equal(of2, of)
    with pytest.raises(ValueError, match="at least one sample"):
        fit_scenario_growth(xs[:0], Xp[:0], [5e-4, 5e-4], [0.0, 0.0], 0.0, 0.0)
    bad = Xp.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_scenario_growth(xs, bad, [5e-4, 5e-4], [0.0, 0.0], 0.0, 0.0)
    with pytest.raises(ValueError, match="theta_max"):
        fit_scenario_growth(xs, Xp + 5.0, [5e-4, 5e-4], [0.0, 0.0], 0.0, 0.0, theta_max=1.0)


def test_large_cells_with_a_cap_keep_the_open_note():
    X = RectangularPartition.uniform([0, 0], [8, 8], [2, 2])  # half-widths 2 >= 1
    ab = build_scenario_abstraction(
        simulate, X, np.array([[0.0]]), np.zeros(2), TAU, FlowLipschitz(true_lipschitz()),
        0.1, 0.1, "corrected", np.random.default_rng(0), row_sum_cap=1.0,
    )  # fmt: skip
    g = ab.guarantee
    assert g.results == ("R-0028",) and g.status == "new_unproven" and "(open)" in g.note


def test_confidence_bound_of_r0028_is_met_and_tight():
    """Worst case of R-0028 (s = 0, one row): a peak of slope L at a corner of the cell.

    The growth bound fails exactly when no sample falls within rho of the corner, with
    probability (1 - zeta)^N; with half the margin it fails far more often.
    """
    L, zeta, N, trials = 2.0, 0.1, 15, 20000
    rho = ball_radius_for_probability(zeta, [0.5])
    gamma = scenario_margin(L, zeta, [0.5], [0.0])
    assert rho == pytest.approx(0.1) and gamma == pytest.approx(L * rho)
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 1, (trials, N))
    z = L * np.maximum(0.0, 2 * rho - x)  # |phi(x) - phi(centre)|, largest value 2 L rho
    fail = (z.max(1) + gamma < 2 * L * rho).mean()
    bound = (1 - zeta) ** N
    assert bound == pytest.approx(binomial_tail(N, zeta, 1))
    assert abs(fail - bound) < 0.01
    assert (z.max(1) + gamma / 2 < 2 * L * rho).mean() > 2 * bound


def test_pair_sample_size_row_by_row_counts():
    # DC-DC grid of the source: n = 2, 40,000 cells x 2 inputs, zeta = beta = 0.01
    b = 0.01 / 80_000
    assert pair_sample_size(0.01, b, 2) == 1651 == math.ceil(math.log(2 / b) / -math.log(0.99))
    assert pair_sample_size(0.01, b, 2, "corrected", 1.0) == 2209
    assert pair_sample_size(0.01, b, 2, "paper") == scenario_sample_size(0.01, b, 6) == 2784
    assert scenario_sample_size(0.01, b, 2) == 1880
    # the bound is the smaller of the joint and the row-by-row count
    for N in (1, 5, 8, 40, 400):
        joint, rows = binomial_tail(N, 0.1, 2), 2 * 0.9**N
        assert pair_failure_bound(N, 0.1, 2) == pytest.approx(min(joint, rows))
    assert pair_failure_bound(8, 0.1, 2) == pytest.approx(binomial_tail(8, 0.1, 2))  # joint wins
    assert pair_failure_bound(400, 0.1, 2) == pytest.approx(2 * 0.9**400)  # rows win
    with pytest.raises(ValueError):
        pair_failure_bound(10, 0.1, 2, "corrected", None)
    with pytest.raises(ValueError, match="corrected"):
        pair_failure_bound(10, 0.1, 2, "paper", 1.0)
    with pytest.raises(ValueError, match="state dimension"):
        pair_sample_size(0.01, 1e-3, 0)


@pytest.mark.parametrize("cap", [1.5, None])
def test_solver_rows_meet_the_constraints_exactly(cap):
    rng = np.random.default_rng(8)
    c = np.array([3.0, 3.0])
    xs = c + rng.uniform(-2, 2, (400, 2))  # entries of |x - c| above 1: the solver is used
    Xp = xs @ np.array([[0.9, 0.4], [0.2, 1.1]]) + 0.05 * rng.standard_normal((400, 2))
    nom = c @ np.array([[0.9, 0.4], [0.2, 1.1]])
    th, of = fit_scenario_growth(xs, Xp, c, nom, 0.03, cap)
    assert np.any(th > 0) and np.all(th >= 0) and np.all(of >= 0)
    if cap is not None:
        assert np.all(th.sum(1) <= cap)
    assert np.all(np.abs(xs - c) @ th.T + of >= np.abs(Xp - nom) + 0.03)  # no tolerance
