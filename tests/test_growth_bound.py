"""Data-driven growth bounds (Ajeleye, Lavaei, Zamani 2023; roadmap M2.1)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import FiniteDynamics, has  # noqa: E402
from ddma.core.finite_model.rectangular import RectangularPartition  # noqa: E402
from ddma.methods.growth_bound import (  # noqa: E402
    LipschitzBounds,
    bias_term,
    build_growth_bound_abstraction,
    fit_growth_matrix,
    growth_bound,
    subcell_points,
)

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


def test_fitted_matrix_satisfies_the_constraints_exactly():
    # the repair step: no constraint is violated as evaluated, whatever the solver's tolerance
    for seed in range(20):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(1, 6))
        pts = subcell_points([0, 0], [1, 2], k, rng)
        Xp = pts @ phi().T * rng.uniform(0.5, 50) + rng.uniform(-0.3, 0.3, pts.shape)
        lam = rng.uniform(1e-4, 0.2, 2)
        d = float(rng.uniform(0, 0.2))
        rho = rng.uniform(0.01, 2.0)
        th = fit_growth_matrix(pts, Xp, lam, TAU, rho, d)
        i, j = np.triu_indices(len(pts), 0)
        a = np.maximum(np.abs(pts[i] - pts[j]) - 2 * d, 0) + lam * TAU
        b = np.abs(Xp[i] - Xp[j]) + rho
        assert np.all(th >= 0)
        assert all(np.all(a @ th[r] >= b[:, r]) for r in range(2))
    # no disturbance and no bias: the pairs l = l' have no coefficients and ask 0 >= 0
    pts = subcell_points([0, 0], [1, 1], 3)
    Xp = pts @ phi().T
    th = fit_growth_matrix(pts, Xp, [0.0, 0.0], TAU, 0.0)
    i, j = np.triu_indices(len(pts), 0)
    a, b = np.abs(pts[i] - pts[j]), np.abs(Xp[i] - Xp[j])
    assert all(np.all(a @ th[r] >= b[:, r]) for r in range(2))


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
    assert ab.guarantee.results == (("R-0027",) if bias == "corrected" else ())
    # the source covers sub-cell centres only: other sample points are unproven for its bias
    rnd = build_growth_bound_abstraction(
        sim, X, inputs, lam, TAU, lip, k=2, bias=bias, rng=np.random.default_rng(0)
    )
    assert not rnd.centre_samples and rnd.guarantee.status == "new_unproven"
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


def _worst_gap(theta, P, gain, x1, x2, w_bar, tau):
    """Largest value of sup_{w1, w2} |xi(x1, w1) - xi(x2, w2)| - Theta (|x1 - x2| + w_bar tau)
    over the given pairs, for a linear system: the sup is |P (x1 - x2)| + 2 gain w_bar with
    gain = int_0^tau |e^{As}| ds (bang-bang signals). Positive: Theta does not bound the
    distance of the successors of two points under two disturbance signals."""
    lhs = np.abs((x1 - x2) @ P.T) + 2.0 * gain @ w_bar
    return float((lhs - (np.abs(x1 - x2) + w_bar * tau) @ np.asarray(theta).T).max())


def _corner_pairs(lo, hi, rng, n):
    c = np.array([[a, b] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
    x1 = np.vstack([rng.uniform(lo, hi, (n, 2)), np.repeat(c, 4, 0)])
    x2 = np.vstack([rng.uniform(lo, hi, (n, 2)), np.tile(c, (4, 1))])
    return x1, x2


@pytest.mark.parametrize("seed", range(6))
def test_any_feasible_matrix_is_a_growth_bound(seed):
    """Numerical check of theory-register result R-0027 (corrected bias): every non-negative
    Theta that satisfies the constraints, optimal or not, bounds the distance of the
    successors of any two points of the cell under any two disturbance signals."""
    from scipy.optimize import linprog

    rng = np.random.default_rng(seed)
    P = phi()
    gain = np.linalg.solve(A, P - np.eye(2))  # A is Metzler: e^{As} >= 0, so this is the gain
    assert np.all(P >= 0) and np.all(gain >= 0)
    L_x, L_w = np.abs(P).sum(1).max(), gain.sum(1).max()
    w_bar = rng.uniform(0.01, 0.3, 2)
    lo = rng.uniform(-1, 1, 2)
    hi = lo + rng.uniform(0.05, 1, 2)
    k = int(rng.integers(1, 5))
    random_points = seed % 2 == 0
    pts = subcell_points(lo, hi, k, rng if random_points else None)
    d = ((hi - lo) / k).max() * (1.0 if random_points else 0.5)
    # data under extreme constant disturbances of random signs
    Xp = pts @ P.T + (w_bar * rng.choice([-1.0, 1.0], pts.shape)) @ gain.T
    rho = bias_term(L_x, L_w, d, w_bar, "corrected")
    th = fit_growth_matrix(pts, Xp, w_bar, TAU, rho, d)
    # two other feasible matrices: the optimum of another cost, and the optimum plus a
    # non-negative matrix (the coefficients of the constraints are non-negative)
    i, j = np.triu_indices(len(pts), 0)
    a = np.maximum(np.abs(pts[i] - pts[j]) - 2 * d, 0) + w_bar * TAU
    b = np.abs(Xp[i] - Xp[j]) + rho
    cost = rng.uniform(0.2, 5, 2)
    th2 = np.array(
        [linprog(cost, A_ub=-a, b_ub=-b[:, r], bounds=[(0, None)] * 2).x for r in range(2)]
    )
    th3 = th + rng.uniform(0, 1, (2, 2))
    x1, x2 = _corner_pairs(lo, hi, rng, 5000)
    for t in (th, th2, th3):
        slack = 1e-6 * (1.0 + np.abs(t).max())  # the solver's tolerance, scaled
        assert np.all(a @ t.T >= b - slack)
        assert _worst_gap(t, P, gain, x1, x2, w_bar, TAU) <= slack


def test_paper_bias_can_fail_with_points_off_the_subcell_centres():
    """Counterexample to inequality (3) of the paper for program (13) with the paper's bias
    when the sample points are arbitrary points of their sub-cells (found by the review of
    R-0027): a rotation, a small disturbance, and an optimal Theta with a zero column.
    The corrected program on the same data gives a growth bound."""
    from scipy.linalg import expm
    from scipy.optimize import linprog

    rot = np.array([[0.0, 3.0], [-3.0, 0.0]])
    tau = 0.5
    P = expm(rot * tau)
    # worst-case gain int_0^tau |e^{As}| ds of a rotation by 3 s, entries |cos|, |sin|
    s = np.linspace(0.0, tau, 20001)
    f = np.abs(np.stack([np.cos(3 * s), np.sin(3 * s)]))
    ds = s[1] - s[0]
    integ = (f[:, 1:] + f[:, :-1]).sum(1) * ds / 2.0
    gain = np.array([[integ[0], integ[1]], [integ[1], integ[0]]])
    L_x, L_w = np.abs(P).sum(1).max(), gain.sum(1).max()
    lo, hi, k = np.array([-0.5, -0.5]), np.array([0.5, 0.5]), 16
    w_bar = np.array([3e-5, 3e-5])
    pts = subcell_points(lo, hi, k, np.random.default_rng(0))
    Xp = pts @ P.T  # data with w = 0, an allowed disturbance
    eta_hat = 1.0 / k  # sub-cell side: |x - x_l| <= eta_hat on the sub-cell of x_l
    rho = bias_term(L_x, L_w, eta_hat, w_bar, "paper")
    i, j = np.triu_indices(len(pts), 0)
    a = np.abs(pts[i] - pts[j]) + w_bar * tau
    b = np.abs(Xp[i] - Xp[j]) + rho
    # among the optimal solutions of (13), one that uses the first column only
    cost = np.array([1.0, 1.0 + 1e-7])
    th = np.array(
        [linprog(cost, A_ub=-a, b_ub=-b[:, r], bounds=[(0, None)] * 2).x for r in range(2)]
    )
    best = fit_growth_matrix(pts, Xp, w_bar, tau, rho, 0.0, theta_max=1e9)
    assert np.all(a @ th.T >= b - 1e-6) and th.sum() == pytest.approx(best.sum(), rel=1e-5)
    assert np.abs(th[:, 1]).max() <= 1e-6 * th.max()  # all the weight in the first column
    assert np.abs(th).sum(1).max() > 1e4 * L_x  # Lemma 1 of the paper fails
    # x = (0, 0.5) against the cell centre, no disturbance at all
    x1, x2 = np.array([[0.0, 0.5]]), np.zeros((1, 2))
    gap = np.abs((x1 - x2) @ P.T) - (np.abs(x1 - x2) + w_bar * tau) @ th.T
    assert gap.max() > 0.2
    # the corrected program on the same data
    rho_c = bias_term(L_x, L_w, eta_hat, w_bar, "corrected")
    th_c = fit_growth_matrix(pts, Xp, w_bar, tau, rho_c, eta_hat, theta_max=1e9)
    y1, y2 = _corner_pairs(lo, hi, np.random.default_rng(1), 5000)
    y2[:2000] = 0.0  # also against the centre
    assert _worst_gap(th_c, P, gain, y1, y2, w_bar, tau) <= 1e-6
