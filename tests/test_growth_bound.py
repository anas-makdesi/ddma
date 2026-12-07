"""Data-driven growth bounds (Ajeleye, Lavaei, Zamani 2023; roadmap M2.1)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import FiniteDynamics, has  # noqa: E402
from ddma.growth_bound import (  # noqa: E402
    LipschitzBounds,
    bias_term,
    build_growth_bound_abstraction,
    fit_growth_matrix,
    growth_bound,
    subcell_points,
)
from ddma.partition import RectangularPartition  # noqa: E402

A = np.array([[-0.5, 0.3], [0.1, -0.4]])
TAU = 0.2


def phi():
    from scipy.linalg import expm

    return expm(A * TAU)


def test_subcell_points_cover_box():
    pts = subcell_points([0, 1], [1, 3], 4)
    assert pts.shape == (16, 2)
    assert np.all((pts > [0, 1]) & (pts < [1, 3]))
    rnd = subcell_points([0, 1], [1, 3], 4, np.random.default_rng(1))
    # one point per sub-cell
    cells = np.floor((rnd - [0, 1]) / [0.25, 0.5]).astype(int)
    assert len({tuple(c) for c in cells}) == 16


def test_bias_term_matches_fig3():
    # Fig. 3 of the paper, with ||eta_x|| = 0.5 (inferred), N = 1000
    rho = bias_term(1.1697, 1.21, 0.5 / 10.0, [0.15, 0.15, 0.015], "paper")
    assert rho == pytest.approx([0.96] * 3, abs=1e-3)
    corr = bias_term(1.0, 1.0, 0.1, [0.2, 0.1], "corrected")
    assert corr == pytest.approx([2 * (0.1 + 0.4)] * 2)
    with pytest.raises(ValueError):
        bias_term(1, 1, 0.1, [0.1], "other")


def test_fit_is_bounded_by_true_matrix_without_disturbance():
    # x' = Phi x: Theta = |Phi| is feasible, so the optimum is at most sum |Phi|
    pts = subcell_points([0, 0], [1, 1], 6)
    th = fit_growth_matrix(pts, pts @ phi().T, [0.0, 0.0], TAU, 0.0)
    assert th.sum() <= np.abs(phi()).sum() + 1e-7
    i, j = np.triu_indices(len(pts), 1)
    lhs = np.abs((pts[i] - pts[j]) @ phi().T)
    assert np.all(lhs <= np.abs(pts[i] - pts[j]) @ th.T + 1e-7)


def test_row_split_equals_joint_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(0)
    pts = subcell_points([0, 0], [1, 1], 4)
    Xp = pts @ phi().T + rng.uniform(-0.01, 0.01, pts.shape)
    lam, rho = np.array([0.05, 0.05]), np.array([0.02, 0.02])
    th = fit_growth_matrix(pts, Xp, lam, TAU, rho)
    i, j = np.triu_indices(len(pts), 0)
    a = np.abs(pts[i] - pts[j]) + lam * TAU
    b = np.abs(Xp[i] - Xp[j]) + rho
    A_ub = np.vstack([np.kron(np.eye(2)[r], -a) for r in range(2)])
    res = linprog(np.ones(4), A_ub=A_ub, b_ub=-b.T.ravel(), bounds=[(0, 1e6)] * 4)
    assert th.sum() == pytest.approx(res.fun, rel=1e-6)


def test_infeasible_correction_raises():
    # no disturbance but a positive bias: the pairs l = l' ask Theta 0 >= rho
    pts = subcell_points([0, 0], [1, 1], 2)
    with pytest.raises(ValueError, match="infeasible"):
        fit_growth_matrix(pts, pts, [0.0, 0.0], TAU, 0.1)


def _simulate(rng, lam):
    P = phi()
    # exact flow of x' = A x + lambda for constant lambda
    G = np.linalg.solve(A, P - np.eye(2))

    def sim(x, u):
        lv = rng.uniform(-lam, lam, x.shape)
        return x @ P.T + lv @ G.T + u

    return sim, P, G


@pytest.mark.parametrize("bias", ["corrected", "paper"])
def test_abstraction_contains_true_successors(bias):
    rng = np.random.default_rng(3)
    lam = np.array([0.1, 0.1])
    sim, P, G = _simulate(rng, lam)
    X = RectangularPartition.uniform([-1, -1], [1, 1], [20, 20])
    inputs = np.array([[0.0, 0.0], [0.05, -0.05]])
    # flow Lipschitz constants in the inf norm: ||Phi||_inf, ||G||_inf
    lip = LipschitzBounds(np.abs(P).sum(1).max(), np.abs(G).sum(1).max())
    ab = build_growth_bound_abstraction(sim, X, inputs, lam, TAU, lip, k=4, bias=bias)
    T = ab.finite_system()
    assert has(T, FiniteDynamics)
    assert ab.enabled.any() and ab.n_transitions() > 0
    assert ab.guarantee.status == ("new_unproven" if bias == "corrected" else "published")
    # every true successor of a random state lies in a successor cell
    checked = 0
    for _ in range(300):
        x = rng.uniform(-1, 1, (1, 2))
        q = int(X.index_of(x)[0])
        for p in T.enabled(q):
            checked += 1
            y = sim(x, inputs[p])
            assert int(X.index_of(y)[0]) in T.successors(q, p)
    assert checked > 50


def test_growth_bound_formula():
    th = np.array([[1.0, 2.0], [0.0, 1.0]])
    assert growth_bound(th, [0.1, 0.2], [0.5, 0.0], 0.2) == pytest.approx([0.6, 0.2])


def test_records_time_and_assumption_status():
    from ddma.core import is_discrete_time

    rng = np.random.default_rng(0)
    lam = np.array([0.1, 0.1])
    sim, P, G = _simulate(rng, lam)
    X = RectangularPartition.uniform([-1, -1], [1, 1], [4, 4])
    lip = LipschitzBounds(2.0, 1.0, origin="estimated")
    assert lip.assumption().certified is False
    ab = build_growth_bound_abstraction(sim, X, [[0.0, 0.0]], lam, TAU, lip, k=2)
    assert is_discrete_time(ab.finite_system()) and ab.time.period == TAU
    assert ab.guarantee.conditional()
    assert LipschitzBounds(1.0, 1.0).assumption().certified is True
    with pytest.raises(ValueError):
        LipschitzBounds(1.0, 1.0, origin="guess")


def test_matlab_reference_is_current():
    """The reference values of matlab/tests/run_growth_bound_tests.m match this code.

    The minimiser of program (13) need not be unique, so Theta is compared by its row sums
    (the optimal values); everything else to rounding, transitions exactly.
    """
    import json
    from importlib import util
    from pathlib import Path

    ref = Path(__file__).resolve().parents[1] / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_growth_bound", ref / "make_reference_growth_bound.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_growth_bound.json").read_text())
    assert new.keys() == saved.keys()
    for key in new:
        a, b = new[key], saved[key]
        if key.startswith("fit_theta"):
            assert np.allclose(np.sum(a, 1), np.sum(b, 1), atol=1e-9)
        elif isinstance(a, dict):
            for k in ("enabled", "first", "last", "n_transitions", "n_samples", "status"):
                assert a[k] == b[k], (key, k)
            assert np.allclose(np.sum(a["theta"], -1), np.sum(b["theta"], -1), atol=1e-9)
            for k in ("reach", "center_succ"):
                assert np.allclose(a[k], b[k], atol=1e-9), (key, k)
        else:
            assert np.allclose(a, b, rtol=0, atol=1e-12), key
