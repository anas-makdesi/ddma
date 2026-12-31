"""Reduced models from data with a proven error bound (``ddma.methods.data_reduced_models``,
theory register R-0155; Samari et al. 2025, 2026)."""

import numpy as np
import pytest

from ddma.core import Box, DiscreteTime, FiniteSet
from ddma.core.system.statespace import LinearSystem
from ddma.numerics.certificates import CertificateError

pytest.importorskip("cvxpy")

from ddma.methods.data_reduced_models import (  # noqa: E402
    FreeRunController,
    certified_reduced_model,
    consistent_systems,
)

A3 = np.array([[-1.0, 0.5, 0.0], [0.0, -2.0, 1.0], [0.3, 0.0, -3.0]])
B3 = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
FIRST = np.eye(3)[:1]


def _boundary_systems(cs, rng, count):
    """Systems on the boundary of the consistent set (R-0155, item 2)."""

    def root(M):
        w, V = np.linalg.eigh(M)
        return (V * np.sqrt(np.maximum(w, 0))) @ V.T

    left, right = root(cs.slack), root(cs.gram_inv)
    for _ in range(count):
        D = rng.normal(size=cs.center.shape)
        if rng.random() < 0.5:  # rank one: often the worst case
            D = np.outer(D[:, 0], rng.normal(size=cs.center.shape[1]))
        yield cs.center + left @ (D / np.linalg.norm(D, 2)) @ right


def _ball(rng, n, size):
    v = rng.normal(size=n)
    return size * v / np.linalg.norm(v)


# --------------------------------------------------------------------- the consistent systems


def test_the_true_system_is_consistent_and_boundary_systems_explain_the_data():
    rng = np.random.default_rng(0)
    S, eps = rng.normal(size=(3, 5)), 0.05
    H = rng.normal(size=(5, 30))
    E = np.array([_ball(rng, 3, eps) for _ in range(30)]).T
    X1, Phi = S @ H + E, 30 * eps**2 * np.eye(3)
    cs = consistent_systems(H, X1, Phi)
    HH = np.linalg.inv(cs.gram_inv)

    def inside(M):
        return np.linalg.eigvalsh(cs.slack - (M - cs.center) @ HH @ (M - cs.center).T)[0]

    assert inside(S) >= -1e-12
    for M in _boundary_systems(cs, rng, 20):  # the residual energy meets the noise bound exactly
        R = X1 - M @ H
        assert abs(np.linalg.eigvalsh(Phi - R @ R.T)[0]) < 1e-9


def test_consistent_systems_refuses_poor_or_contradictory_data():
    rng = np.random.default_rng(1)
    H = rng.normal(size=(3, 10))
    with pytest.raises(ValueError, match="independent"):
        consistent_systems(np.vstack([H, H[:1]]), H, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="exactly"):
        consistent_systems(H, H + rng.normal(size=H.shape), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="too small"):
        consistent_systems(H, H + rng.normal(size=H.shape), 1e-6 * np.eye(3))
    big = np.array([1e9, 1.0, 1.0])[:, None]  # one state in small units hides nothing
    with pytest.raises(ValueError, match="exactly"):
        X1 = H + np.array([0.0, 1e-3, 0.0])[:, None] * rng.normal(size=H.shape)
        consistent_systems(H * big, X1 * big, np.zeros((3, 3)))


# -------------------------------------------------------------- continuous time, exact data


def _exact(T=12, seed=0, **kw):
    rng = np.random.default_rng(seed)
    X, U = rng.uniform(-1, 1, (T, 3)), rng.uniform(-1, 1, (T, 2))
    args = dict(anchor=(FIRST, [[1.0]]), x_hat_max=2.0, u_hat_max=1.0, feedback_max=50.0)
    args.update(kw)
    return certified_reduced_model(X, U, X @ A3.T + U @ B3.T, [[-0.1]], [[1.0]], **args)


def test_exact_data_give_the_equalities_and_the_decrease_of_the_simulation_function():
    m = _exact()
    f, P = m.interface, m.P
    np.testing.assert_allclose(A3 @ m.R + B3 @ f.Xi, m.R @ m.abstract.A, atol=1e-9)
    np.testing.assert_allclose(FIRST @ m.R, [[1.0]], atol=1e-9)
    rng = np.random.default_rng(3)
    Acl = A3 + B3 @ f.K
    for _ in range(200):  # V' <= -rate V + rate level^2, with |u_hat| at its bound
        e, v = _ball(rng, 3, 10 ** rng.uniform(-3, 1)), rng.choice([-1.0, 1.0], 1)
        de = Acl @ e + (B3 @ f.Psi - m.R @ m.abstract.B) @ v
        V = e @ P @ e
        assert 2 * e @ P @ de <= m.rate * (m.level**2 - V) + 1e-9 * (1 + V)


def test_the_printed_bound_of_the_first_source_is_false_and_the_corrected_one_is_attained():
    """R-0155, item 1: x' = -x (no input), x_hat' = -x_hat - c u_hat, V = (x - x_hat)^2, so
    e' = -e + c u_hat; kappa_hat = 2, eps = 1."""
    c, kappa_hat, eps = 0.1, 2.0, 1.0
    alpha, rho, kappa = 1.0, c**2 / eps, kappa_hat - eps  # the source's constants
    e = c * (1 - np.exp(-20.0))  # solution at t = 20 with u_hat = 1
    assert e > 5 * rho / (alpha * kappa)  # printed: 0.01
    assert e <= np.sqrt(rho / (alpha * kappa))
    assert e > 0.99 * np.sqrt(rho / (alpha * kappa))


def test_more_noise_gives_a_larger_bound():
    rng = np.random.default_rng(5)
    X, U = rng.uniform(-1, 1, (60, 3)), rng.uniform(-1, 1, (60, 2))
    got = []
    for eps in (0.0, 1e-3, 1e-2):
        m = certified_reduced_model(
            X, U, X @ A3.T + U @ B3.T, [[-0.1]], [[1.0]],
            anchor=(FIRST, [[1.0]]), x_hat_max=2.0, u_hat_max=1.0, noise=eps, feedback_max=20.0,
        )  # fmt: skip
        got.append(m.output_bound())
    assert got[0] < got[1] < got[2]


# ------------------------------------------------- continuous time, basis, noise, missing terms


def _basis(x):
    return np.sin(x[:, [2]])


def _rhs(x, u, extra):
    return A3 @ x + B3 @ u + np.array([0.0, 0.4 * np.sin(x[2]), 0.0]) + extra


@pytest.fixture(scope="module")
def nonlinear():
    rng = np.random.default_rng(7)
    eps, miss = 2e-3, 1e-2
    X, U = rng.uniform(-2, 2, (80, 3)), rng.uniform(-2, 2, (80, 2))
    D = np.array([_rhs(x, u, _ball(rng, 3, eps) + _ball(rng, 3, miss)) for x, u in zip(X, U)])
    m = certified_reduced_model(
        X, U, D, [[-0.1]], [[1.0]], anchor=(FIRST, [[1.0]]), x_hat_max=2.0, u_hat_max=1.0,
        noise=eps, missing=miss, basis=_basis, basis_max=1.0, feedback_max=5.0,
    )  # fmt: skip
    return m, miss


def test_simulated_runs_stay_within_the_bounds(nonlinear):
    m, miss = nonlinear
    rng = np.random.default_rng(8)
    u_box = m.input_box(Box([-2], [2]), Box([-1], [1]))
    fast = np.abs(np.linalg.eigvals(A3 + B3 @ m.interface.K)).max()
    steps = int(5 * fast)  # Euler steps per unit of time
    h, worst = 1 / steps, 0.0
    z, v = rng.uniform(-1, 1, 1), np.zeros(1)
    x, extra = m.predicted_state(z), np.zeros(3)
    for k in range(4 * steps):
        if k % (steps // 2) == 0:
            v, extra = rng.choice([-1.0, 1.0], 1), _ball(rng, 3, miss)
            if abs(z[0] + 0.5 * v[0]) > 1.9:
                v = -v
        u = m.interface.concrete_inputs(x, z, v)
        assert np.all((u >= u_box.lo) & (u <= u_box.hi))
        x, z = x + h * _rhs(x, u, extra), z + h * (-0.1 * z + v)
        worst = max(worst, m.value(x, z)) if k % 100 == 0 else worst
    assert worst <= m.level * 1.01  # Euler steps
    assert worst > 1e-3 * m.level


def test_the_bound_holds_for_every_consistent_system(nonlinear):
    m, miss = nonlinear
    f, P, rng = m.interface, m.P, np.random.default_rng(9)
    for S in _boundary_systems(m.systems, rng, 60):
        B, A, G = S[:, :2], S[:, 2:5], S[:, 5:]
        for _ in range(20):
            e = np.linalg.cholesky(m.Pi) @ _ball(rng, 3, m.level)  # sqrt V = level
            z, v, N = rng.uniform(-2, 2, 1), rng.choice([-1.0, 1.0], 1), rng.uniform(-1, 1, 1)
            x = m.R @ z + e
            u = f.K @ e + f.G @ N + f.Xi @ z + f.Psi @ v
            dx = A @ x + B @ u + G @ N + _ball(rng, 3, miss)
            de = dx - m.R @ (m.abstract.A @ z + m.abstract.B @ v)
            assert 2 * e @ P @ de <= 1e-9


def test_sets_of_states_and_the_domain_check(nonlinear):
    m, _ = nonlinear
    box = m.state_box(Box([-1], [1]))
    np.testing.assert_allclose(box.hi, np.abs(m.R[:, 0]) + m.coordinate_bounds())
    assert m.stays_inside(Box([-9] * 3, [9] * 3), Box([-1], [1]))
    assert not m.stays_inside(box, Box([-1], [1]))
    with pytest.raises(ValueError, match="bounds hold up to"):
        m.state_box(Box([-3], [3]))
    with pytest.raises(ValueError, match="bounds hold up to"):
        m.input_box(Box([-1], [1]), Box([-2], [2]))
    rho, eta = m.rho_eta()
    assert rho >= 0 and eta >= 0
    assert (rho * m.u_hat_max**2 + eta) / m.rate == pytest.approx(m.level**2)


# --------------------------------------------------------------------------- discrete time

AD = np.array([[1.0, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, -0.1, 0.8]])
BD = np.array([[0.1, 0.0], [0.0, 0.1], [0.1, 0.1]])
DD = np.array([0.02, -0.01, 0.03])


@pytest.fixture(scope="module")
def discrete():
    rng = np.random.default_rng(11)
    eps = 5e-4
    X, U = rng.uniform(-1, 1, (150, 3)), rng.uniform(-1, 1, (150, 2))
    W = np.array([_ball(rng, 3, eps) for _ in X])
    m = certified_reduced_model(
        X, U, X @ AD.T + U @ BD.T + DD + W, [[0.99]], [[0.01]], anchor=(FIRST, [[1.0]]),
        x_hat_max=1.0, u_hat_max=0.1, noise=eps, time="discrete", period=0.1,
        operating_point=(FIRST, [0.5]), feedback_max=2.0,
    )  # fmt: skip
    return m, eps


def test_discrete_time_with_an_operating_point(discrete):
    m, eps = discrete
    f, rng = m.interface, np.random.default_rng(12)
    assert f.x_s[0] == pytest.approx(0.5)
    assert np.linalg.norm(AD @ f.x_s + BD @ f.u_s + DD - f.x_s) < 5e-3  # nearly steady
    c, worst = m.coordinate_bounds(), 0.0
    for _ in range(5):
        z = rng.uniform(-0.5, 0.5, 1)
        x = m.predicted_state(z)
        for _ in range(300):
            v = rng.choice([-0.1, 0.1], 1)
            x = AD @ x + BD @ f.concrete_inputs(x, z, v) + DD + _ball(rng, 3, eps)
            z = m.abstract.A @ z + m.abstract.B @ v
            assert np.all(np.abs(x - m.predicted_state(z)) <= c)
            worst = max(worst, m.value(x, z))
    assert 0.01 * m.level < worst <= m.level


def test_the_step_bound_holds_for_every_consistent_system(discrete):
    m, eps = discrete
    f, rng = m.interface, np.random.default_rng(13)
    L = np.linalg.cholesky(m.Pi)
    for S in _boundary_systems(m.systems, rng, 60):
        B, A, d = S[:, :2], S[:, 2:5], S[:, 5]
        for size in (1.0, 5.0):
            e = L @ _ball(rng, 3, size * m.level)
            z, v = rng.choice([-1.0, 1.0], 1), rng.choice([-0.1, 0.1], 1)
            x = m.predicted_state(z) + e
            y = A @ x + B @ f.concrete_inputs(x, z, v) + d + _ball(rng, 3, eps)
            nxt = m.value(y, m.abstract.A @ z + m.abstract.B @ v)
            assert nxt <= (m.rate * size + 1 - m.rate) * m.level * (1 + 1e-9)


def test_the_free_run_controller_keeps_certified_starts_safe(discrete):
    m, eps = discrete
    safe, U = Box([0.2], [0.8]), Box([-3, -3], [3, 3])
    ctrl = FreeRunController(m, FIRST, safe, U, 40)
    rng = np.random.default_rng(14)
    x0 = m.interface.x_s + rng.uniform(-0.4, 0.4, (200, 3))
    ok = ctrl.certified(x0)
    assert 0 < ok.sum() < len(ok)
    assert not np.any(ok[(x0[:, 0] < 0.2) | (x0[:, 0] > 0.8)])
    for x in x0[ok][:20]:
        mem = ctrl.start(x)
        for _ in range(40):
            u, a = ctrl.choose(x, mem)
            assert U.contains(u)
            x = AD @ x + BD @ u + DD + _ball(rng, 3, eps)
            assert 0.2 <= x[0] <= 0.8
            mem = ctrl.update(mem, a, x)
        assert ctrl.choose(x, mem) == (None, None)
    assert ctrl.start(x0[~ok][0]) is None


def test_the_free_run_controller_needs_discrete_time():
    with pytest.raises(ValueError, match="discrete"):
        FreeRunController(_exact(rates=[1.0]), FIRST, Box([0], [1]), Box([-1] * 2, [1] * 2), 3)


# ------------------------------------------------------------------------------ core and errors


def test_the_relation_between_the_systems(discrete):
    m, _ = discrete
    ab = m.as_abstraction()
    assert ab.relation.kind == "simulation_function"
    assert ab.relation.left == "abstract"
    assert ab.relation.precision.epsilon == pytest.approx(m.output_bound())
    assert "R-0155" in ab.guarantees[0].results
    assert m.to_dict()["interface"]["basis"] is None


def test_the_relation_with_a_given_system_needs_matching_outputs(discrete):
    from ddma.core import ContinuousTime, DiscreteTime, UnknownSystem
    from ddma.core.system.statespace import LinearSystem

    whole = {"state_space": Box([-9] * 3, [9] * 3), "input_space": Box([-9] * 2, [9] * 2)}
    whole["time"] = ContinuousTime()
    with pytest.raises(ValueError, match="operating point"):
        discrete[0].as_abstraction(system=LinearSystem(A=AD, B=BD, C=np.eye(3), **whole))
    m = _exact()
    with pytest.raises(ValueError, match="C = I"):
        m.as_abstraction(system=LinearSystem(A=A3, B=B3, C=FIRST, **whole))
    with pytest.raises(ValueError, match="C = I"):
        m.as_abstraction(system=LinearSystem(A=A3, B=B3, C=np.eye(3), D=np.ones((3, 2)), **whole))
    with pytest.raises(ValueError, match="kind of time"):
        discrete_time = LinearSystem(A=A3, B=B3, C=np.eye(3), **{**whole, "time": DiscreteTime()})
        m.as_abstraction(system=discrete_time)
    with pytest.raises(ValueError, match="2 inputs"):
        one = {**whole, "input_space": Box([-9], [9])}
        m.as_abstraction(system=LinearSystem(A=A3, B=B3[:, :1], C=np.eye(3), **one))
    ab = m.as_abstraction(system=LinearSystem(A=A3, B=B3, C=np.eye(3), **whole))
    assert ab.relation.precision.epsilon == pytest.approx(m.output_bound())
    x_s = discrete[0].interface.x_s
    assert np.any(x_s != 0)
    with pytest.raises(ValueError, match="operating point"):
        discrete[0].as_abstraction(system=UnknownSystem(whole["state_space"], whole["input_space"]))


@pytest.mark.parametrize("time", ["continuous", "discrete"])
@pytest.mark.parametrize("factor", [1e-3, 1e3])
def test_the_bound_does_not_depend_on_the_units(time, factor):
    A, B = (AD, BD) if time == "discrete" else (A3, B3)
    A_hat, rates = ([[0.9]], [0.8, 0.95]) if time == "discrete" else ([[-0.1]], [1.0, 3.0])
    rng = np.random.default_rng(21)
    X, U = rng.uniform(-1, 1, (40, 3)), rng.uniform(-1, 1, (40, 2))
    X1 = X @ A.T + U @ B.T
    got = []
    for unit in (1.0, factor):
        S = np.array([1.0, unit, 1.0])
        m = certified_reduced_model(
            X * S, U, X1 * S, A_hat, [[1.0]], anchor=(FIRST, [[1.0]]), x_hat_max=2.0,
            u_hat_max=1.0, noise=np.diag((1e-3 * S) ** 2), outputs=FIRST, rates=rates, time=time,
        )  # fmt: skip
        got.append(m.output_bound(C=FIRST))
    assert got[1] == pytest.approx(got[0], rel=0.05)


def test_the_comparison_skips_the_method_without_a_solver(monkeypatch):
    from ddma.comparison import compare
    from ddma.methods import data_reduced_models_recipe as recipe

    monkeypatch.setattr(recipe, "sdp_available", lambda: False)
    name = "ddma.data_reduced_models.free_run"
    run = compare(benchmarks=["six_state_samari"], methods=[name], preset="quick").runs[0]
    assert run.status == "not_applicable" and "CVXPY" in run.message


def test_wrong_arguments_are_refused():
    ok = dict(anchor=(FIRST, [[1.0]]))
    with pytest.raises(ValueError, match="rank r"):
        _exact(anchor=(FIRST, [[0.0]]))
    with pytest.raises(ValueError, match="positive"):
        _exact(rates=[-1.0])
    with pytest.raises(ValueError, match="finite"):
        _exact(x_hat_max=np.inf)
    with pytest.raises(ValueError, match="basis_max"):
        _exact(T=20, basis=_basis, **ok)
    with pytest.raises(ValueError, match="too small"):
        _exact(T=20, basis=_basis, basis_max=0.1, **ok)
    with pytest.raises(ValueError, match="noise"):
        _exact(noise=-1.0)
    with pytest.raises(ValueError, match="feedback_max"):
        _exact(feedback_max=[1.0, 0.0])
    m = _exact(feedback_max=[1.0, np.inf], rates=[1.0])
    assert m.coordinate_bounds(C=m.interface.K)[0] <= 1.0 + 1e-6
    with pytest.raises(ValueError, match="independent"):
        _exact(T=4)


@pytest.mark.parametrize("seed", range(4))
def test_the_feedback_stays_below_its_limit(seed):
    rng = np.random.default_rng(seed)
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 2))
    X, U = rng.uniform(-1, 1, (40, 3)), rng.uniform(-1, 1, (40, 2))
    C = np.linalg.svd(B)[0][:, :1].T  # a direction the inputs reach
    try:
        m = certified_reduced_model(
            X, U, X @ A.T + U @ B.T, [[-0.1]], [[1.0]], anchor=(C, [[1.0]]),
            x_hat_max=1.0, u_hat_max=1.0, noise=1e-3, feedback_max=[2.0, 3.0],
        )  # fmt: skip
    except CertificateError:
        return  # refusing is allowed, a wrong promise is not
    assert np.all(m.coordinate_bounds(C=m.interface.K) <= np.array([2.0, 3.0]) * (1 + 1e-6))


def test_an_impossible_reduced_model_is_refused_or_gets_an_honest_bound():
    A, B = np.diag([-1.0, -2.0]), np.array([[0.0], [1.0]])  # x1 cannot be slowed down
    rng = np.random.default_rng(0)
    X, U = rng.uniform(-1, 1, (40, 2)), rng.uniform(-1, 1, (40, 1))
    args = dict(anchor=([[1.0, 0.0]], [[1.0]]), x_hat_max=1.0, u_hat_max=0.01, rates=[0.5])
    X1 = X @ A.T + U @ B.T
    with pytest.raises(ValueError, match="no reduced model"):
        certified_reduced_model(X, U, X1, [[-0.1]], [[1.0]], **args)
    X1 = X1 + rng.uniform(-7e-4, 7e-4, X1.shape)
    m = certified_reduced_model(X, U, X1, [[-0.1]], [[1.0]], noise=1e-3, **args)
    # x_hat = 1 for long (u_hat = 0.1 is not allowed, but t = 2 is enough): exp(-0.2) - exp(-2)
    assert m.output_bound() > np.exp(-0.2) - np.exp(-2.0)


def test_too_much_noise_gives_no_certificate():
    rng = np.random.default_rng(15)
    X, U = rng.uniform(-1, 1, (12, 3)), rng.uniform(-1, 1, (12, 2))
    with pytest.raises(CertificateError):
        certified_reduced_model(
            X, U, X @ A3.T + U @ B3.T, [[-0.1]], [[1.0]], anchor=(FIRST, [[1.0]]),
            x_hat_max=1.0, u_hat_max=1.0, noise=2.0, rates=[1.0],
        )  # fmt: skip


def test_the_shared_benchmark_is_certified_from_data_alone():
    from ddma.comparison import compare

    runs = compare(
        benchmarks=["six_state_samari"],
        methods=["ddma.data_reduced_models.free_run"],
        preset="quick",
    ).runs
    assert runs[0].metrics["certified_fraction"] > 0.8
    assert runs[0].metrics["violation_rate"] == 0.0


@pytest.mark.parametrize("limit", [1e-3, 5.0])
def test_a_loose_feedback_limit_never_refuses_what_a_tight_one_allows(limit):
    """Exact data, second state in units 1e3 times smaller: the limit's row was badly scaled."""
    rng = np.random.default_rng(13)
    A, B = 0.4 * rng.normal(size=(3, 3)), rng.normal(size=(3, 2))
    X, U = rng.uniform(-1, 1, (40, 3)), rng.uniform(-1, 1, (40, 2))
    S = np.array([1.0, 1e3, 1.0])
    model = certified_reduced_model(
        X * S,
        U,
        (X @ A.T + U @ B.T) * S,
        [[0.9]],
        [[0.1]],
        anchor=(np.eye(3)[:1], [[1.0]]),
        x_hat_max=1.0,
        u_hat_max=1.0,
        time="discrete",
        feedback_max=limit,
        rates=[0.8],
    )
    assert np.max(model.coordinate_bounds() / S) < 1e-6


def test_a_given_system_with_another_period_or_input_count_is_refused():
    A = np.diag([0.8, 0.6])
    rng = np.random.default_rng(0)
    X, U = rng.uniform(-1, 1, (30, 2)), rng.uniform(-1, 1, (30, 2))
    model = certified_reduced_model(
        X,
        U,
        X @ A + U,
        [[0.9]],
        [[0.1]],
        anchor=([[1.0, 0.0]], [[1.0]]),
        x_hat_max=1.0,
        u_hat_max=1.0,
        rates=[0.8],
        time="discrete",
        period=0.1,
    )
    box = Box([-9.0, -9.0], [9.0, 9.0])

    def system(B, inputs, period):
        return LinearSystem(
            A=A, B=B, C=np.eye(2), state_space=box, input_space=inputs, time=DiscreteTime(period)
        )

    model.as_abstraction(system=system(np.eye(2), box, 0.1))
    with pytest.raises(ValueError, match="period"):
        model.as_abstraction(system=system(np.eye(2), box, 0.5))
    one = FiniteSet(np.array([[0.0], [1.0]]))
    with pytest.raises(ValueError, match="2 inputs"):
        model.as_abstraction(system=system(np.ones((2, 1)), one, 0.1))


@pytest.mark.parametrize("unit", [1.0, 1e4, 1e8])
def test_a_noise_bound_too_small_for_one_state_is_refused_in_any_units(unit):
    rng = np.random.default_rng(1)
    S, H = rng.normal(size=(2, 3)), rng.normal(size=(3, 30))
    D = np.array([1.0, unit])
    X1 = (S @ H + rng.uniform(-0.01, 0.01, (2, 30))) * D[:, None]
    H = H * np.array([1.0, 1.0, unit])[:, None]
    right = 60 * 0.01**2 * np.diag(D**2)
    consistent_systems(H, X1, right)
    with pytest.raises(ValueError, match="too small"):
        consistent_systems(H, X1, right * np.diag([0.01, 1.0]))


@pytest.mark.parametrize("dependence", [1e-2, 1e-6, 1e-8])
@pytest.mark.parametrize("noise", [1e-3, 1e-6])
def test_the_true_system_stays_consistent_when_the_recordings_are_nearly_dependent(
    dependence, noise
):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        S, H, E = rng.normal(size=(2, 3)), rng.normal(size=(3, 6)), rng.normal(size=(2, 6))
        H[2] = H[1] + dependence * H[2]
        E *= noise / np.linalg.norm(E, 2)
        cs = consistent_systems(H, S @ H + E, noise**2 * np.eye(2))
        off = (S - cs.center) @ H
        T = np.linalg.inv(np.linalg.cholesky(cs.slack))
        assert np.linalg.norm(T @ off, 2) <= 1 + 1e-6


def test_a_row_without_noise_may_be_rounded_when_another_row_is_noisy():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        H = rng.normal(size=(2, 20))
        X1 = np.vstack([H[0] + 0.1 * H[1], H[1] + rng.uniform(-0.01, 0.01, 20)]).round(10)
        Phi = np.diag([0.0, 20 * 1e-4])
        cs = consistent_systems(H, X1, Phi)
        assert np.linalg.eigvalsh(cs.slack)[0] >= -1e-30 and cs.slack[0, 0] < 1e-17
        X1[0, 0] += 1e-4
        with pytest.raises(ValueError, match="too small"):
            consistent_systems(H, X1, Phi)


def test_a_state_that_never_moves_keeps_an_exact_row():
    rng = np.random.default_rng(0)
    H, e = rng.normal(size=(3, 8)), rng.normal(size=8)
    v = np.array([1.0, -0.7, 0.0])
    X1 = np.array([[0.5, 0.1, 0], [0.1, 0.4, 0], [0, 0, 0]]) @ H
    X1 += 1e-3 * np.outer(v, e / np.linalg.norm(e))
    cs = consistent_systems(H, X1, 1e-6 * np.outer(v, v))
    assert not np.any(cs.slack[2]) and not np.any(cs.center[2])
