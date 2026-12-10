"""ddma._small_lp: exact simplex for the small covering programs of the growth-bound fit."""

import numpy as np
import pytest

from ddma import _small_lp
from ddma._small_lp import INFEASIBLE, OPTIMAL, solve_rows, solve_rows_numpy
from ddma.growth_bound import fit_growth_matrix

HAS_CORE = _small_lp._core is not None and hasattr(_small_lp._core, "small_lp_rows")


def _instance(rng, degenerate=False):
    n = int(rng.integers(1, 5))
    N = int(3 ** rng.integers(1, 4)) if n < 4 else 27
    X = rng.uniform(size=(N, n))
    if degenerate:  # repeated distances: many ties and degenerate vertices
        X = np.round(X * 3) / 3
    M = rng.normal(size=(n, n)) * rng.choice([0.1, 2.0, 50.0])
    Xp = X @ M.T + 0.01 * rng.normal(size=(N, n))
    i, j = np.triu_indices(N)
    A = np.maximum(np.abs(X[i] - X[j]) - rng.choice([0.0, 0.05]), 0.0)
    A = A + rng.choice([0.0, 0.01, 1e-6])
    B = np.abs(Xp[i] - Xp[j]) + rng.choice([0.0, 0.05])
    return A, B, float(rng.choice([1e6, 1.0, 0.5]))


@pytest.mark.skipif(not HAS_CORE, reason="compiled kernel not built")
def test_backends_bit_identical():
    rng = np.random.default_rng(1)
    for t in range(300):
        A, B, T = _instance(rng, degenerate=t % 3 == 0)
        t1, s1 = solve_rows_numpy(A, B, T)
        t2, s2 = solve_rows(A, B, T, backend="cpp")
        assert np.array_equal(s1, s2)
        assert np.array_equal(t1.view(np.int64), t2.view(np.int64))


def test_optimal_value_and_status_match_highs():
    linprog = pytest.importorskip("scipy.optimize").linprog
    rng = np.random.default_rng(2)
    n_opt = n_inf = 0
    for t in range(200):
        A, B, T = _instance(rng, degenerate=t % 3 == 0)
        theta, status = solve_rows(A, B, T)
        n = A.shape[1]
        for r in range(B.shape[1]):
            res = linprog(np.ones(n), A_ub=-A, b_ub=-B[:, r], bounds=[(0.0, T)] * n,
                          method="highs")  # fmt: skip
            assert (res.status == 0) == (status[r] == OPTIMAL)
            if status[r] != OPTIMAL:
                assert status[r] == INFEASIBLE
                n_inf += 1
                continue
            n_opt += 1
            assert abs(theta[r].sum() - res.fun) <= 1e-9 * max(1.0, abs(res.fun))
            assert np.all(theta[r] >= -1e-12) and np.all(theta[r] <= T * (1 + 1e-12))
            viol = B[:, r] - A @ theta[r]
            assert viol.max() <= 1e-10 * max(1.0, B[:, r].max())
    assert n_opt > 100 and n_inf > 10  # both cases were exercised


def test_small_cases():
    # one variable: theta >= max b_j / a_j
    A = np.array([[1.0], [2.0], [0.5]])
    B = np.array([[1.0], [1.0], [1.0]])
    theta, status = solve_rows(A, B)
    assert status[0] == OPTIMAL and theta[0, 0] == pytest.approx(2.0, rel=1e-15)
    # the upper bound makes it infeasible
    theta, status = solve_rows(A, B, theta_max=1.5)
    assert status[0] == INFEASIBLE
    # a constraint without coefficients
    theta, status = solve_rows(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.0], [0.0]]))
    assert status[0] == INFEASIBLE
    # nothing to cover: theta = 0
    theta, status = solve_rows(np.array([[1.0, 2.0]]), np.array([[-1.0]]))
    assert status[0] == OPTIMAL and np.all(theta == 0.0)


def test_input_checks():
    with pytest.raises(ValueError):
        solve_rows(np.array([[-1.0]]), np.array([[1.0]]))
    with pytest.raises(ValueError):
        solve_rows(np.ones((2, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        solve_rows(np.ones((2, 1)), np.ones((2, 1)), backend="gurobi")


def test_fit_growth_matrix_solvers_agree():
    """The simplex and HiGHS give the same optimal row sums (the optimal points may differ
    when the optimum is not unique), and both satisfy every constraint exactly."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = int(rng.integers(2, 4))
        X = rng.uniform(-1, 1, size=(3**n, n))
        M = rng.normal(size=(n, n))
        Xp = X @ M.T + 0.05 * np.sin(5 * X)
        w_bar, tau, rho = np.full(n, 0.1), 0.2, np.full(n, 0.03)
        for d in (0.0, 0.05):
            t_s = fit_growth_matrix(X, Xp, w_bar, tau, rho, d, solver="simplex")
            t_h = fit_growth_matrix(X, Xp, w_bar, tau, rho, d, solver="highs")
            np.testing.assert_allclose(t_s.sum(1), t_h.sum(1), rtol=1e-7, atol=1e-12)
            i, j = np.triu_indices(X.shape[0])
            A = np.maximum(np.abs(X[i] - X[j]) - 2 * d, 0.0) + w_bar * tau
            Bm = np.abs(Xp[i] - Xp[j]) + rho
            for t in (t_s, t_h):
                # as the repair evaluates them, row by row
                assert all(np.all(A @ t[r] >= Bm[:, r]) for r in range(n)) and np.all(t >= 0)
    with pytest.raises(ValueError):
        fit_growth_matrix(X, Xp, w_bar, tau, rho, solver="cplex")


def test_fit_falls_back_to_highs_at_the_step_limit(monkeypatch):
    pytest.importorskip("scipy")
    rng = np.random.default_rng(6)
    X = rng.uniform(size=(9, 2))
    Xp = X @ np.array([[1.0, 0.3], [-0.2, 0.9]]).T
    args = (X, Xp, np.full(2, 0.1), 0.2, np.full(2, 0.01))
    ref = fit_growth_matrix(*args, solver="highs")

    def stuck(A, B, theta_max=1e6, backend="auto"):
        return np.zeros((B.shape[1], A.shape[1])), np.full(B.shape[1], _small_lp.ITERATION_LIMIT)

    monkeypatch.setattr(_small_lp, "solve_rows", stuck)
    np.testing.assert_array_equal(fit_growth_matrix(*args), ref)


def test_fit_reports_infeasible_rows():
    X = np.array([[0.0], [1.0]])
    Xp = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="infeasible"):
        fit_growth_matrix(X, Xp, [0.0], 0.1, [0.1])  # pairs l = l' need Theta 0 >= 0.1
