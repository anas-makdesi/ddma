"""Optimized cell shapes (Weber, Rungger, Reissig 2017; ddma.methods.cell_shape)."""

import itertools

import numpy as np
import pytest

from ddma.core import Box
from ddma.methods.cell_shape import (
    bordered_matrix,
    cells_for_widths,
    growth_bound_coefficients,
    has_unique_optimum,
    is_irreducible,
    optimal_cell_widths,
    predicted_successors,
    predicted_transitions,
    size_coefficients,
    unclipped_successor_counts,
    unique_optimum_from_growth,
)
from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction


def test_size_coefficients_eq_10():
    Phi = np.array([[1.0, 0.2], [0.0, 0.9]])
    A, p = size_coefficients(Phi, [0.1, 0.0], z=[0.01, 0.02])
    assert np.allclose(A, np.eye(2) + Phi)
    assert np.allclose(p, 2 * (A @ [0.01, 0.02] + [0.1, 0.0]))
    with pytest.raises(ValueError):
        size_coefficients(-Phi, [0, 0])


def test_expected_count_thm2_monte_carlo():
    """Thm. IV.1: E(eta) is the mean number of lattice points eta Z^n in c + [-R, R],
    R = (p + A eta) / 2, for c uniform on a cell."""
    rng = np.random.default_rng(0)
    A = np.eye(3) + rng.random((3, 3))
    p = rng.random(3)
    eta = np.array([0.3, 0.7, 1.1])
    R = (p + A @ eta) / 2
    c = rng.random((200_000, 3)) * eta
    k = np.prod(np.floor((c + R) / eta) - np.ceil((c - R) / eta) + 1, axis=1)
    assert k.mean() == pytest.approx(predicted_successors(eta, A, p), rel=5e-3)


def test_predicted_successors_formula_and_batch():
    A = np.array([[2.0, 0.5], [0.0, 1.5]])
    p = np.array([0.1, 0.2])
    eta = np.array([[0.5, 2.0], [1.0, 1.0]])
    want = [np.prod([(p[i] + A[i] @ e) / e[i] for i in range(2)]) for e in eta]
    assert np.allclose(predicted_successors(eta, A, p), want)
    assert predicted_transitions(eta[0], [(A, p), (A, p)], 10.0) == pytest.approx(20 * want[0])
    with pytest.raises(ValueError):
        predicted_successors([0.0, 1.0], A, p)


def test_irreducibility_definition():
    assert is_irreducible([[5.0]])
    assert is_irreducible([[1, 1, 0], [0, 1, 1], [1, 0, 1.0]])  # cycle
    assert not is_irreducible([[1, 1], [0, 1.0]])
    # negative off-diagonal entries are not edges, the diagonal plays no part
    assert not is_irreducible([[-1, 1], [-2, 0.0]])
    assert is_irreducible(bordered_matrix([[1, 0], [0, 1.0]], [1, 1]))
    assert not is_irreducible(bordered_matrix([[1, 0], [0, 1.0]], [1, 0]))


def test_unique_optimum_thm4_both_ways():
    A_irr = np.eye(2) + [[0, 0.3], [0.4, 0]]
    assert has_unique_optimum(A_irr, [0.0, 0.0])
    A_red = np.eye(2) + [[0, 0.0], [0.5, 0]]
    assert has_unique_optimum(A_red, [0.2, 0.0])  # bordered matrix irreducible
    assert not has_unique_optimum(A_red, [0.0, 0.3])
    with pytest.raises(ValueError):
        has_unique_optimum(np.zeros((2, 2)), [1.0, 1.0])
    # reducible case: the infimum is not attained, the minimiser runs to the width bounds
    lo = optimal_cell_widths([(A_red, [0.0, 0.3])], 0.3, lower=1e-6, upper=10.0)
    hi = optimal_cell_widths([(A_red, [0.0, 0.3])], 0.3, lower=1e-6, upper=1e3)
    assert lo.active[1] == 1 and hi.active[1] == 1  # the second width at its upper bound
    assert hi.predicted < lo.predicted
    assert lo.unique is False


def test_thm5_condition():
    L = np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, 0]])
    assert not unique_optimum_from_growth(L, [0, 0, 0])
    assert not unique_optimum_from_growth(L, [0.1, 0, 0])  # x3 reaches nothing
    assert unique_optimum_from_growth(L, [0, 0, 0], z=[0, 0, 0.01])  # z3 > 0 links 3
    assert unique_optimum_from_growth([[-1, 1], [1, -1.0]], [0, 0])
    with pytest.raises(ValueError):
        unique_optimum_from_growth([[0, -1], [0, 0.0]], [0, 0])


def _brute_force(coefs, volume, n, m=241):
    """Minimum of sum E over a fine grid of the plane sum log eta = log volume (n = 3)."""
    gamma = np.log(volume)
    best = (np.inf, None)
    t = np.linspace(-3, 3, m)
    for a, b in itertools.product(t, t):
        x = np.array([a, b, 0.0])
        x += (gamma - x.sum()) / n
        v = float(predicted_transitions(np.exp(x), coefs))
        if v < best[0]:
            best = (v, np.exp(x))
    return best


def test_optimal_widths_match_brute_force_and_are_scale_free():
    rng = np.random.default_rng(1)
    coefs = [(np.eye(3) + rng.random((3, 3)) * k, rng.random(3)) for k in (0.1, 1.0, 3.0)]
    res = optimal_cell_widths(coefs, 0.5)
    assert res.converged
    assert np.prod(res.widths) == pytest.approx(0.5)
    best, _ = _brute_force(coefs, 0.5, 3)
    assert res.predicted <= best * (1 + 1e-9)
    assert res.predicted == pytest.approx(best, rel=1e-3)
    assert res.unique is True  # A irreducible for every summand
    # with bounds: feasible, product kept, widths inside the bounds
    b = optimal_cell_widths(coefs, 0.5, lower=0.7, upper=1.2)
    assert np.prod(b.widths) == pytest.approx(0.5)
    assert np.all(b.widths >= 0.7 - 1e-9) and np.all(b.widths <= 1.2 + 1e-9)
    assert b.predicted >= res.predicted - 1e-9
    with pytest.raises(ValueError):
        optimal_cell_widths(coefs, 0.5, upper=0.6)  # 0.6^3 < 0.5


def test_uniqueness_from_a_p_when_the_l_condition_fails():
    """Thm. V.4's L-form condition (25) can fail with z > 0 while Thm. V.1 holds for the
    summand (A, p); the result checks both."""
    L = np.diag([-200.0, -200.0])
    z = np.array([0.01, 0.01])
    assert not unique_optimum_from_growth(L, [0, 0], z)
    gb = LipschitzGrowthBound(L, 0.1)
    coefs = growth_bound_coefficients(gb, [[0.0]], z=z)
    res = optimal_cell_widths(coefs, 1.0, growth_matrices=[(L, np.zeros(2), z)])
    assert res.unique is True


def test_input_checks():
    A = np.eye(2)
    with pytest.raises(ValueError):
        predicted_transitions([1.0, 1.0], [(A, np.zeros(2))] * 3, weights=[1.0])
    with pytest.raises(ValueError):
        optimal_cell_widths([(np.zeros((2, 2)), np.zeros(2))], 1.0)


def test_single_bound_reports_thm4():
    A = np.eye(2) + [[0, 0.3], [0.4, 0]]
    assert optimal_cell_widths([(A, [0.1, 0.1])], 1.0).unique is True


def test_cells_for_widths_rounding():
    lo, hi = [0.0, 0.0], [10.0, 3.0]
    c = cells_for_widths(lo, hi, [0.33, 0.4])  # 30.3 x 7.5 cells
    assert c.tolist() in ([30, 8], [31, 7], [30, 7], [31, 8])
    # the nearest cell count in log scale (30 x 8 = 240 vs target 227.25; 31 x 7 = 217)
    assert c.tolist() == [31, 7]
    A = np.eye(2) + [[0, 1.0], [0, 0]]
    c2 = cells_for_widths(lo, hi, [0.33, 0.4], [(A, np.zeros(2))])
    assert np.all(c2 >= 1)
    with pytest.raises(ValueError):
        cells_for_widths(lo, hi, [0.0, 1.0])


def _rotation_system():
    """x+ = rotation of x by 0.3 rad plus u (exact), growth bound Phi = |R| (componentwise
    bound of a linear map)."""
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

    def step(x, u, w):
        return x @ R.T + u

    class GB:
        def matrices(self, u=None):
            return np.abs(R), np.zeros(2)

        def __call__(self, r, u=None):
            return np.abs(R) @ np.asarray(r, float) * (1 + 1e-9)

    return step, GB()


def test_unclipped_counts_and_prediction_on_a_rotation():
    """On a map that spreads the successor centres over the cells, the predicted count is
    close to the actual one (the source's claim, Sec. VI, < 2 %)."""
    step, gb = _rotation_system()
    X = Box([-5.0, -5.0], [5.0, 5.0])
    inputs = np.array([[0.0, 0.0], [0.17, -0.05]])
    cells = np.array([80, 50])
    a = build_abstraction(step, X, inputs, cells, gb)
    k = unclipped_successor_counts(a)
    assert k.shape == (a.n_states, 2)
    # an enabled pair away from the border has exactly its index-box count
    kk = np.prod(a.last.astype(np.int64) - a.first + 1, axis=-1)
    assert np.all(k[a.enabled] == kk[a.enabled])
    coefs = growth_bound_coefficients(gb, inputs)
    pred = predicted_transitions((X.hi - X.lo) / cells, coefs, a.n_states)
    assert pred == pytest.approx(k.sum(), rel=0.02)


def test_growth_bound_coefficients_need_affine_bound():
    gb = LipschitzGrowthBound(np.array([[0.0, 1.0], [0.0, 0.0]]), 0.1, w_bar=[0.1, 0.0])
    ((A, p),) = growth_bound_coefficients(gb, [[0.0]])
    Phi, v = gb.matrices()
    assert np.allclose(A, np.eye(2) + Phi) and np.allclose(p, 2 * v)
    with pytest.raises(TypeError):
        growth_bound_coefficients(lambda r, u: r, [[0.0]])


def test_harness_method_on_the_course():
    from ddma import comparison as cmp
    from ddma.benchmarks import get

    b = get("vehicle_reach_course")
    budget = cmp.Budget(n_test=1000, options={"cells_per_axis": [24, 24, 20], "grid": "centred"})
    r = cmp.run_method("ddma.cell_shape.flow_bound", b, budget)
    ref = cmp.run_method("ddma.symbolic.flow_bound", b, budget)
    assert r.status == "ok", r.message
    assert r.metrics["n_transitions"] < ref.metrics["n_transitions"]
    assert r.metrics["reach_violation_rate"] in (0.0, None)
    assert "instead of [24, 24, 20]" in r.message
