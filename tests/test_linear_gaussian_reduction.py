"""Relations between linear Gaussian systems (Haesaert et al. 2017, Sec. 5.3; R-0100)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2, norm

import ddma
from ddma import benchmarks, core
from ddma.methods import linear_gaussian_reduction as lgr
from ddma.methods.linear_gaussian_reduction import (
    LinearGaussianSystem,
    decoupled,
    gaussian_norm_tail,
    matching_maps,
    reduced_relation,
)

OFFICE = benchmarks.get("office_building_haesaert")
PRINTED = OFFICE.setup["reduced_models"]


def _whole(n):
    return core.Box(np.full(n, -np.inf), np.full(n, np.inf))


def _system(A, B, C, G, bound=None):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    m = B.shape[1]
    U = _whole(m) if bound is None else core.Box([-bound] * m, [bound] * m)
    return LinearGaussianSystem(core.LinearSystem(A, B, _whole(len(A)), U, C=C), G)


CONCRETE = LinearGaussianSystem(OFFICE.setup["nominal"], OFFICE.setup["noise_matrix"])
SMALL = {k: _system(m["A"], m["B"], m["C"], m["G"], 0.2) for k, m in PRINTED.items()}


def _printed(name, **kw):
    m = PRINTED[name]
    return reduced_relation(CONCRETE, SMALL[name], K=m["K"], R=m["R"], M=m["M"], **kw)


@pytest.fixture(scope="module")
def best():
    """K, R and M computed for M2 in decoupled coordinates."""
    pytest.importorskip("cvxpy")
    small, _ = decoupled(SMALL["M2"])
    return reduced_relation(CONCRETE, small, delta=1e-3)


# ------------------------------------------------------------------ maps and coordinates


@pytest.mark.parametrize("name", sorted(PRINTED))
def test_matching_maps_agree_with_the_printed_ones(name):
    P, Q = matching_maps(CONCRETE, SMALL[name])
    A, B, C, _ = CONCRETE.matrices
    F, _, Ca, _ = SMALL[name].matrices
    np.testing.assert_allclose(P @ F, A @ P + B @ Q, atol=1e-9)
    np.testing.assert_allclose(C @ P, Ca, atol=1e-9)
    m = PRINTED[name]
    if name != "M1":  # M1's are sensitive to the printed digits: up to 1.2 apart
        np.testing.assert_allclose(P, m["P"], atol=0.01)
        np.testing.assert_allclose(Q, m["Q"], atol=0.01)
    residual = np.array(m["P"]) @ F - A @ m["P"] - B @ m["Q"]
    assert np.abs(residual).max() < 5e-3  # the printed ones solve the equation up to rounding


def test_no_matching_maps():
    small = _system([[2.0]], [[1.0]], [[1.0]], np.ones((1, 1)), 1.0)
    large = _system(np.diag([0.5, 0.2]), [[0.0], [1.0]], [[1.0, 0.0]], np.ones((2, 1)))
    with pytest.raises(ValueError, match="no P, Q"):
        matching_maps(large, small)


def test_decoupled_is_the_same_system():
    small = SMALL["M2"]
    z, T = decoupled(small)
    A, B, C, G = small.matrices
    Az, Bz, Cz, Gz = z.matrices
    np.testing.assert_array_equal(Cz, [[1.0, 0.0]])
    np.testing.assert_allclose(Cz @ T, C, atol=1e-12)
    for k in range(5):
        for left, right in ((B, Bz), (G, Gz)):
            old = C @ np.linalg.matrix_power(A, k) @ left
            np.testing.assert_allclose(Cz @ np.linalg.matrix_power(Az, k) @ right, old, atol=1e-12)
    cov = Gz @ Gz.T
    assert abs(cov[0, 1]) < 1e-15 and cov[1, 1] > 0
    assert z.system.law.components is not None  # landing probabilities have a closed form


def test_decoupled_refuses_correlated_outputs():
    s = _system(np.zeros((2, 2)), np.eye(2), np.eye(2), [[1.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="correlated"):
        decoupled(s)


# ------------------------------------------------------------------ epsilon and delta


def test_first_case_study():
    b = benchmarks.get("two_zone_heating_haesaert")
    c = LinearGaussianSystem(b.setup["nominal"], b.setup["noise_matrix"])
    A, B, C, _ = c.matrices
    a = LinearGaussianSystem(
        core.LinearSystem(A[:2, :2], B[:2], _whole(2), b.setup["abstract_inputs"], C=np.eye(2)),
        np.zeros((2, 3)),
    )
    maps = dict(P=np.eye(3, 2), Q=np.zeros((2, 2)), R=np.eye(2), M=C.T @ C)
    maps["K"] = -np.linalg.solve(B[:2], A[:2])
    ball = reduced_relation(c, a, epsilon=0.16, **maps)
    assert round(ball.delta, 3) == 0.073  # Fig. 2
    assert ball.delta == pytest.approx(np.exp(-(0.16**2) / (2 * 0.07**2)))
    exact = reduced_relation(c, a, epsilon=0.16, tail="exact", **maps)
    w = np.random.default_rng(0).standard_normal((400_000, 3))
    share = np.mean(np.linalg.norm(w @ c.noise_matrix[:2].T, axis=1) > 0.16)
    assert exact.delta == pytest.approx(share, abs=1e-3)
    # both answers agree with each other: epsilon for that delta
    back = reduced_relation(c, a, delta=ball.delta, **maps)
    assert back.epsilon == pytest.approx(0.16, rel=1e-6)
    report = core.check_relation(
        exact.as_abstraction(),
        states=np.random.default_rng(1).normal(20, 1, (50, 3)),
        successors=2000,
        abstract_inputs=1,
        rng=np.random.default_rng(0),
    )
    assert not report.refuted


def test_table_1_with_the_printed_matrices():
    """Column 10^-2; 3 degrees of freedom, not the 2 of the text."""
    for name, printed in (("M1", 0.9816), ("M2", 0.2014), ("M4", 0.415)):
        r = _printed(name, delta=0.01)
        assert r.epsilon == pytest.approx(printed, rel=0.015)
        again = _printed(name, epsilon=r.epsilon)
        assert again.delta == pytest.approx(0.01, rel=1e-4)
        assert _printed(name, delta=1e-3).epsilon > r.epsilon
    with pytest.raises(ValueError, match="M - C'C"):
        _printed("M3", delta=0.01)


def test_computed_matrices_improve_on_the_printed_ones(best):
    m = PRINTED["M1"]
    r = reduced_relation(CONCRETE, SMALL["M1"], delta=0.01, K=m["K"], R=m["R"])
    assert r.epsilon == pytest.approx(0.9816, rel=2e-3)
    assert best.epsilon < 0.01 * _printed("M2", delta=1e-3).epsilon * 2


def _worst_step(r):
    """The largest M-norm of the next error over related pairs, inputs and noise in the ball, by
    alternating maximisation from random starts (a lower estimate)."""
    A, B, _, G = r.concrete.matrices
    _, H, _, Ga = r.abstract.matrices
    L = np.linalg.cholesky(r.M).T
    S = L @ (A + B @ r.K) @ np.linalg.inv(L)
    D, U = L @ (G - r.P @ Ga), L @ (B @ r.R - r.P @ H)
    rank = np.linalg.matrix_rank(D, tol=1e-12 * np.linalg.norm(D))
    c = np.sqrt(chi2.isf(r.delta, rank))
    rng, best = np.random.default_rng(0), 0.0
    for _ in range(50):
        d = rng.standard_normal(len(L))
        for _ in range(200):
            v, w, u = S.T @ d, D.T @ d, U.T @ d
            step = (
                S @ v * r.epsilon / np.linalg.norm(v)
                + D @ w * c / np.linalg.norm(w)
                + U @ np.sign(u) * 0.2
            )
            d = step / np.linalg.norm(step)
        best = max(best, np.linalg.norm(step))
    return best


@pytest.mark.parametrize("name", ["M1", "M2", "M4"])
def test_the_ball_stays_in_the_relation(name):
    r = _printed(name, delta=0.01)
    worst = _worst_step(r)
    assert 0.8 * r.epsilon < worst <= r.epsilon * (1 + 1e-9)


def test_epsilon_is_the_optimum_of_the_matrix_inequality():
    """The same number from one semidefinite program per lambda."""
    cp = pytest.importorskip("cvxpy")
    from scipy.optimize import minimize_scalar

    r = _printed("M4", delta=0.01)
    A, B, _, G = CONCRETE.matrices
    _, H, _, Ga = SMALL["M4"].matrices
    M, D, U = r.M, G - r.P @ Ga, B @ r.R - r.P @ H
    whole = np.hstack([A + B @ r.K, D, U])
    c_w = chi2.isf(0.01, 3)

    def value(lam):
        a, b = cp.Variable(nonneg=True), cp.Variable(nonneg=True)
        blocks = [np.zeros((9, 9)) for _ in range(3)]
        blocks[0][:5, :5] = lam * M
        blocks[1][5:8, 5:8] = np.eye(3)
        blocks[2][8, 8] = 1
        problem = cp.Problem(
            cp.Minimize(a * c_w + b * 0.04),
            [blocks[0] + a * blocks[1] + b * blocks[2] - whole.T @ M @ whole >> 0],
        )
        problem.solve(solver="CLARABEL")
        return problem.value / (1 - lam) if problem.status == "optimal" else 1e3

    lam = r.multipliers[0]
    res = minimize_scalar(value, bounds=(lam - 0.02, min(lam + 0.02, 0.999)), method="bounded")
    assert np.sqrt(res.fun) == pytest.approx(r.epsilon, rel=2e-3)


def test_singular_m():
    """M sees part of the error only: allowed when that part evolves on its own."""
    A = np.array([[0.5, 0.0], [0.3, 0.9]])
    c = _system(A, [[1.0], [0.0]], [[1.0, 0.0]], [[1.0], [0.0]])
    a = _system([[0.5]], [[1.0]], [[1.0]], [[0.9]], 1.0)
    maps = dict(K=[[0.0, 0.0]], R=[[1.0]], M=np.diag([1.0, 0.0]))
    P = np.linalg.solve(0.5 * np.eye(2) - A + np.diag([1.0, 0.0]), [1.0, 0.0])[:, None]
    r = reduced_relation(c, a, delta=0.01, P=P, Q=[[0.0]], **maps)
    # e+ = 0.5 e + 0.1 w: epsilon = 0.1 c / (1 - 0.5)
    assert r.epsilon == pytest.approx(0.2 * np.sqrt(chi2.isf(0.01, 1)), rel=1e-3)
    bad = _system([[0.5, 0.1], [0.3, 0.9]], [[1.0], [0.0]], [[1.0, 0.0]], [[1.0], [0.0]])
    with pytest.raises(ValueError, match="kernel"):
        reduced_relation(bad, a, delta=0.01, **maps)


def test_gaussian_norm_tail():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((400_000, 4))
    for d in ([1.0], [1.0, 0.3], [1.0, 1.0, 1.0], [1.0, 0.8, 0.1], [1.0, 0.5, 0.4, 0.2]):
        for eps in (0.5, 1.5, 3.0):
            share = np.mean(np.linalg.norm(w[:, : len(d)] * d, axis=1) > eps)
            assert gaussian_norm_tail(np.diag(d), eps) == pytest.approx(share, abs=3.5e-3)
    for eps in (0.5, 2.0, 4.0):  # two weights: one integral

        def rest(t, eps=eps):
            return norm.pdf(t) * 2 * norm.sf(np.sqrt(eps**2 - (0.6 * t) ** 2))

        value, _ = quad(rest, -eps / 0.6, eps / 0.6, epsabs=1e-16, epsrel=1e-10)
        two = gaussian_norm_tail(np.diag([1.0, 0.6]), eps)
        assert two == pytest.approx(value + 2 * norm.sf(eps / 0.6), rel=1e-7)
        # a tiny weight is rounded up: slightly more, never less
        three = gaussian_norm_tail(np.diag([1.0, 0.6, 1e-5]), eps)
        assert two * (1 - 1e-9) <= three <= two * (1 + 1e-3 * (1 + eps**2))
    assert gaussian_norm_tail(np.zeros((2, 2)), 1.0) == 0.0
    assert gaussian_norm_tail(np.eye(2), 0.0) == 1.0


# ------------------------------------------------------------------ the joint law


def test_joint_law_of_the_next_states(best):
    """The abstract next state has its own law, and it is the one of the shared noise."""
    witness = best.as_abstraction().relation.witness
    n, rng = 200_000, np.random.default_rng(2)
    A, B, _, G = best.concrete.matrices
    F, H, _, Ga = best.abstract.matrices
    x_a, u_a, u = np.array([0.1, -0.02]), np.array([0.1]), np.array([0.3])
    x = best.P @ x_a
    x_next = A @ x + B @ u + rng.standard_normal((n, 3)) @ G.T
    new = witness.next_abstract_state(rng, x_next, x, x_a, u_a, u)
    scale = np.sqrt(np.diag(Ga @ Ga.T))
    np.testing.assert_allclose((new.mean(0) - F @ x_a - H @ u_a) / scale, 0, atol=0.01)
    both = np.vstack([Ga, G])
    cov = np.cov(np.hstack([new, x_next]).T)
    size = np.sqrt(np.diag(both @ both.T))
    np.testing.assert_allclose(cov / np.outer(size, size), both @ both.T / np.outer(size, size),
                               atol=0.02)  # fmt: skip
    # after one step the pair is related as often as promised
    u = best.R @ u_a + best.Q @ x_a
    x_next = A @ x + B @ u + rng.standard_normal((n, 3)) @ G.T
    new = witness.next_abstract_state(rng, x_next, x, x_a, u_a, u)
    left = np.mean(witness.distance(x_next, new) > witness.epsilon)
    assert left <= best.delta + 4 * np.sqrt(best.delta / n)


def test_the_joint_law_needs_a_draw_when_the_state_hides_part_of_the_noise():
    c = _system([[0.5]], [[1.0]], [[1.0]], [[1.0, 0.0]])
    a = _system([[0.5]], [[1.0]], [[1.0]], [[0.8, 0.6]], 1.0)
    r = reduced_relation(c, a, delta=0.01, K=[[0.0]], R=[[1.0]], M=[[1.0]])
    w = r.as_abstraction().relation.witness
    rng = np.random.default_rng(3)
    x_next = rng.standard_normal((200_000, 1))
    zero = np.zeros(1)
    new = w.next_abstract_state(rng, x_next, zero, zero, zero, zero)[:, 0]
    assert np.var(new) == pytest.approx(1.0, abs=0.02)
    assert np.mean(new * x_next[:, 0]) == pytest.approx(0.8, abs=0.02)


def test_first_state_and_random_related_states(best):
    w = best.as_abstraction().relation.witness
    rng = np.random.default_rng(4)
    z = np.array([0.2, 0.01])
    np.testing.assert_allclose(w.first_abstract_state(best.P @ z), z, atol=1e-9)
    assert w.first_abstract_state(best.P @ z + [0, 0, 0, 100.0, 0]) is None
    assert w.sample_related(rng, best.P @ z + [0, 0, 0, 100.0, 0]) is None
    d = [w.distance(best.P @ z, w.sample_related(rng, best.P @ z)) for _ in range(200)]
    assert max(d) <= w.epsilon * (1 + 1e-9) and max(d) > 0.99 * w.epsilon


def test_wrong_precisions_are_refuted():
    m = PRINTED["M2"]
    small, T = decoupled(SMALL["M2"])
    P, Q = matching_maps(CONCRETE, SMALL["M2"])
    Ti = np.linalg.inv(T)
    r = reduced_relation(CONCRETE, small, delta=0.01, P=P @ Ti, Q=Q @ Ti, K=m["K"], R=m["R"],
                         M=m["M"])  # fmt: skip
    states = np.array([r.P @ [0.1, 0.0], r.P @ [-0.2, 0.01]])

    def report(**change):
        a = lgr.replace(r, **change).as_abstraction()
        return core.check_relation(a, states=states, successors=4000, rng=np.random.default_rng(0))

    assert not report().refuted
    assert report(epsilon=0.05 * r.epsilon).refuted
    assert report(R=np.array([[3.0]])).refuted


# ------------------------------------------------------------------ bounds for the 5-state building


def test_bounds_for_the_building_hold_in_simulation(best):
    # grid lines just inside and outside the safe set: epsilon depends on the solver's rounding
    a, e = 0.2, 2 * best.epsilon
    y = np.r_[-3.0, -a - e, np.linspace(-a + e, a - e, 18), a + e, 3.0]
    grid = ddma.RectangularPartition([y, np.linspace(-0.3, 0.3, 11)])
    inputs = core.FinitePointPartition(np.linspace(-0.2, 0.2, 5)[:, None])
    model = core.interval_abstraction(best.abstract.system, grid, inputs)
    A = best.as_abstraction()
    safe = core.Box([-a], [a])
    with pytest.raises(ValueError, match="give a finite model"):
        core.probability_bounds(A, 4, safe=safe)
    b = core.probability_bounds(A, 4, safe=safe, model=model, recovery=lambda x, t: [0.0])
    # inside a cell: on a grid line, rounding picks one of two cells with other upper numbers
    x0 = best.P @ [0.02, -0.03]
    low, high = b.at(x0)
    assert 0.4 < low < high < 0.98
    assert b.at(np.array([0, 0, 0, 100.0, 0])) == (0.0, 1.0)  # related to nothing
    assert "R-0100" in b.guarantee.results
    rng, runs, ok = np.random.default_rng(5), 1500, 0
    for _ in range(runs):
        xs, _, _ = b.controller.closed_loop(x0, rng)
        ok += np.all(np.abs(xs[:, 1]) <= a)
    slack = 4 * np.sqrt(0.25 / runs)
    assert low - slack <= ok / runs <= high + slack
    other = core.interval_abstraction(decoupled(SMALL["M2"])[0].system, grid, inputs)
    with pytest.raises(ValueError, match="not a model of the abstract system"):
        core.probability_bounds(A, 4, safe=safe, model=other)


def test_wrong_calls():
    one = _system([[0.5]], [[1.0]], [[1.0]], [[1.0]], 1.0)
    full = _system([[0.5]], [[1.0]], [[1.0]], [[1.0]])
    maps = dict(K=[[0.0]], R=[[1.0]], M=[[1.0]])
    with pytest.raises(ValueError, match="either delta or epsilon"):
        reduced_relation(full, one, **maps)
    with pytest.raises(ValueError, match="unlimited inputs"):
        reduced_relation(one, one, delta=0.1, **maps)
    with pytest.raises(ValueError, match="share the noise"):
        reduced_relation(full, _system([[0.5]], [[1.0]], [[1.0]], np.ones((1, 2)), 1.0), delta=0.1)
    with pytest.raises(ValueError, match="do not hold"):
        reduced_relation(full, one, delta=0.1, P=[[2.0]], Q=[[0.0]], **maps)
    with pytest.raises(ValueError, match="noise alone"):
        reduced_relation(full, one, epsilon=0.1, tail="exact", **maps)
    with pytest.raises(ValueError, match="needs K, R and M"):
        reduced_relation(full, one, epsilon=0.1)
    with pytest.raises(ValueError, match="needs K and R"):
        reduced_relation(full, one, delta=0.1, M=[[1.0]])
    with pytest.raises(ValueError, match="strictly between|lie in"):
        reduced_relation(full, one, delta=0.0, **maps)
    with pytest.raises(ValueError, match="stable"):
        reduced_relation(full, one, delta=0.1, K=[[1.0]], R=[[1.0]], M=[[1.0]])
    with pytest.raises(TypeError, match="discrete-time"):
        LinearGaussianSystem(None, [[1.0]])


# ------------------------------------------------------------------ cases found in review


def _scalar(bound=None, noise=0.1):
    return _system([[0.5]], [[1.0]], [[1.0]], [[noise]], bound)


def test_a_grid_model_may_only_use_inputs_of_the_smaller_model():
    r = reduced_relation(_scalar(), _scalar(0.1), delta=0.01, K=[[0.0]], R=[[0.5]], M=[[1.0]])
    grid = ddma.RectangularPartition.uniform([-1.0], [7.0], [40])
    inputs = core.FinitePointPartition([[1.9], [2.0], [2.1]])
    with pytest.raises(ValueError, match="leaves the input set"):
        core.interval_abstraction(r.abstract.system, grid, inputs)
    # a model of the same dynamics with a larger input set
    loose = core.interval_abstraction(_wider(r.abstract.system), grid, inputs)
    with pytest.raises(ValueError, match="leaves the input set"):
        core.probability_bounds(r.as_abstraction(), 8, target=core.Box([3.0], [6.0]), model=loose)
    with pytest.raises(ValueError, match="leaves the input set"):
        core.markov_abstraction(r.abstract.system, grid, inputs)


def _wider(system):
    from dataclasses import replace

    return replace(system, input_space=_whole(1))


def test_equal_systems_stay_related_up_to_rounding():
    r = reduced_relation(_scalar(), _scalar(0.1), delta=0.01, K=[[0.1]], R=[[1.0]], M=[[1.0]])
    assert r.epsilon == 0.0
    w, rng = r.as_abstraction().relation.witness, np.random.default_rng(0)
    assert not w.contains([1.0], [1.0 + 1e-9])
    x = rng.normal(size=(1, 1))
    x_a = w.first_abstract_state(x[0])[None]
    for _ in range(2000):
        u_a = rng.uniform(-0.1, 0.1, (1, 1))
        u = u_a + 0.1 * (x - x_a)
        new = 0.5 * x + u + 0.1 * rng.standard_normal((1, 1))
        x_a = w.next_abstract_state(rng, new, x, x_a, u_a, u)
        x = new
        assert w.contains(x, x_a)


def test_unlimited_abstract_inputs():
    maps = dict(K=[[0.0]], M=[[1.0]])
    r = reduced_relation(_scalar(), _scalar(noise=0.05), delta=0.01, R=[[1.0]], **maps)
    assert r.epsilon == pytest.approx(0.1 * np.sqrt(chi2.isf(0.01, 1)), rel=1e-3)
    with pytest.raises(ValueError, match="bounded"):
        reduced_relation(_scalar(), _scalar(), delta=0.01, R=[[0.5]], **maps)
    pytest.importorskip("cvxpy")
    with pytest.raises(ValueError, match="bounded"):
        reduced_relation(_scalar(), _scalar(noise=0.05), delta=0.01)


def test_singular_m_must_see_every_output():
    A, B = np.diag([0.5, 0.9]), [[1.0], [0.0]]
    C = np.diag([1.0, 1e-5])
    c = _system(A, B, C, [[0.1], [0.0]])
    a = _system([[0.5]], [[1.0]], [[1.0], [0.0]], [[0.1]], 1.0)
    with pytest.raises(ValueError, match="M - C'C"):
        reduced_relation(c, a, delta=0.1, K=[[0.0, 0.0]], R=[[1.0]], M=np.diag([1.0, 0.0]))


def test_decoupled_noise_is_always_recognised():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 5))
        s = _system(
            rng.normal(size=(n, n)), rng.normal(size=(n, 1)), rng.normal(size=(1, n)),
            rng.normal(size=(n, 4)), 1.0,
        )  # fmt: skip
        z, T = decoupled(s)
        assert z.system.law.components is not None
        TG = T @ s.noise_matrix
        np.testing.assert_allclose(z.noise_matrix @ z.noise_matrix.T, TG @ TG.T, atol=1e-8)


def test_no_mask_with_a_positive_epsilon():
    small, _ = decoupled(SMALL["M4"])
    m = PRINTED["M4"]
    r = reduced_relation(CONCRETE, small, delta=0.01, K=m["K"], R=m["R"], M=m["M"])
    grid = ddma.RectangularPartition.uniform([-1.0], [1.0], [8])
    model = core.interval_abstraction(small.system, grid, core.FinitePointPartition([[0.0]]))
    with pytest.raises(TypeError, match="mask"):
        core.probability_bounds(r.as_abstraction(), 2, safe=np.ones(9, bool), model=model)


def test_a_relation_without_joint_law_is_refused_by_the_falsifier():
    s = _scalar().system
    r = core.Relation("stochastic_simulation", "abstract", core.Equal(), core.Precision(),
                      core.Identity(), core.SameInput())  # fmt: skip
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("x"),))
    A = core.Abstraction(s, s, r, (g,), core.Method("test"))
    with pytest.raises(NotImplementedError, match="joint law"):
        core.check_relation(A, states=np.zeros((2, 1)))
