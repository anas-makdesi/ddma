"""Nonlinear implicit equations of index 1 (CR-3b): SemiExplicitSystem."""

import pickle

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTime,
    ContinuousTimeSystem,
    DiscreteTime,
    DiscreteTimeSystem,
    LinearDescriptorSystem,
    NotIndexOneError,
    PointDynamics,
    Scope,
    SemiExplicitSystem,
    VectorField,
    has,
    unique_algebraic_solution,
)

# ---------------------------------------------------------------- the diode circuit
# A source u charges a capacitor C through a resistor R and a diode in series.
# State: capacitor voltage v. Algebraic variable: diode voltage v_D.
#   C v' = i(v_D),  0 = u - v - v_D - R i(v_D),  i(v_D) = I_s (exp(v_D / V_T) - 1)
C_F, R_OHM, V_T, I_S = 1e-6, 100.0, 0.025, 1e-12


def diode_current(vd):
    return I_S * np.expm1(vd / V_T)


def diode_f(x, xi, u, w):
    return diode_current(xi) / C_F


def diode_g(x, xi, u, w):
    return u - x - xi - R_OHM * diode_current(xi)


def diode_dg(x, xi, u, w):
    return (-1.0 - R_OHM * I_S / V_T * np.exp(xi / V_T))[:, :, None]


def loaded_f(x, xi, u, w):
    """Capacitor with a 100-ohm load in parallel: C v' = i - v / R_L."""
    return (diode_current(xi) - x / 100.0) / C_F


def diode_euler(x, xi, u, w):
    return x + 2e-5 * diode_current(xi) / C_F


def closed_form_current(v, u):
    """Current of the series resistor and diode by the Lambert W function (independent of
    ddma's solver): i + I_s = (V_T / R) W((R I_s / V_T) exp((u - v + R I_s) / V_T))."""
    lambertw = pytest.importorskip("scipy.special").lambertw
    arg = R_OHM * I_S / V_T * np.exp((u - v + R_OHM * I_S) / V_T)
    return V_T / R_OHM * np.real(lambertw(arg)) - I_S


def diode(time=None, jac=True, xi_space=None):
    return SemiExplicitSystem(
        dynamics=diode_f if time is None or isinstance(time, ContinuousTime) else diode_euler,
        constraint=diode_g,
        state_space=Box([0.0], [5.0]),
        input_space=Box([0.0], [5.0]),
        algebraic_space=Box([-10.0], [1.0]) if xi_space is None else xi_space,
        constraint_jacobian=diode_dg if jac else None,
        time=ContinuousTime() if time is None else time,
        name="diode_rc",
        state_names=("v",),
        input_names=("u",),
        algebraic_names=("v_D",),
    )


def grid_points(n=41):
    v, u = np.meshgrid(np.linspace(0, 5, n), np.linspace(0, 5, n))
    return v.reshape(-1, 1), u.reshape(-1, 1)


@pytest.mark.parametrize("jac", [True, False])
def test_diode_vector_field_matches_lambert_w(jac):
    sys = diode(jac=jac)
    V, U = grid_points()
    i_ref = closed_form_current(V, U)
    dv = sys.rhs(V, U)
    assert dv.shape == V.shape
    np.testing.assert_allclose(dv * C_F, i_ref, rtol=1e-7, atol=1e-12)
    # the algebraic variable solves the constraint
    vd = sys.solve(V, U)
    assert np.max(np.abs(sys.residual(V, vd, U))) < 1e-8
    assert np.all(sys.is_consistent(V, U))
    assert np.all(sys.index_one_at(V, U))


def test_diode_one_point_and_names():
    sys = diode()
    assert sys.n_x == 1 and sys.n_u == 1 and sys.n_xi == 1 and sys.n_w == 0
    assert sys.algebraic_names == ("v_D",)
    vd = sys.solve([1.0], [3.0])
    assert vd.shape == (1,)
    assert sys.rhs([1.0], [3.0]).shape == (1,)
    assert sys.implicit is True
    assert has(sys, VectorField) and not has(sys, PointDynamics)


def test_diode_index_one_certificate():
    # dg/dv_D = -1 - (R I_s / V_T) exp(v_D / V_T), bounded on Xi = [-10, 1]
    lo = -1.0 - R_OHM * I_S / V_T * np.exp(1.0 / V_T)
    hi = -1.0 - R_OHM * I_S / V_T * np.exp(-10.0 / V_T)
    assert unique_algebraic_solution([[lo]], [[hi]])
    # an interval containing 0 proves nothing
    assert not unique_algebraic_solution([[-1.0]], [[1.0]])


def test_certificate_matrices_are_invertible():
    rng = np.random.default_rng(3)
    lo = np.array([[2.0, -0.5], [-0.4, 3.0]])
    hi = np.array([[3.0, 0.5], [0.4, 4.0]])
    assert unique_algebraic_solution(lo, hi)
    for _ in range(2000):
        J = rng.uniform(lo, hi)
        assert abs(np.linalg.det(J)) > 1e-6
    # widen an off-diagonal entry until a singular matrix fits: the test refuses
    assert not unique_algebraic_solution(lo, np.array([[3.0, 9.0], [9.0, 4.0]]))
    assert not unique_algebraic_solution(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        unique_algebraic_solution(hi, lo)


def test_discrete_time_diode_matches_closed_form():
    sys = diode(time=DiscreteTime(period=2e-5))
    assert has(sys, PointDynamics)
    V, U = grid_points(11)
    want = V + 2e-5 * closed_form_current(V, U) / C_F
    np.testing.assert_allclose(sys.step(V, U), want, rtol=1e-7, atol=1e-9)
    traj = sys.simulate([0.0], np.full((50, 1), 5.0))
    assert traj.shape == (51, 1) and np.all(np.diff(traj[:, 0]) >= 0) and traj[-1, 0] < 5.0
    with pytest.raises(TypeError):
        sys.rhs([1.0], [1.0])


def test_explicit_form_and_scope():
    sys = diode()
    assert "implicit equations" in Scope(time=("continuous",)).check(sys)
    assert Scope(time=("continuous",), equations="any").check(sys) is None
    ode = sys.as_explicit_system()
    assert isinstance(ode, ContinuousTimeSystem)
    assert Scope(time=("continuous",)).check(ode) is None
    V, U = grid_points(9)
    np.testing.assert_allclose(ode.rhs(V, U), sys.rhs(V, U))
    assert ode.state_names == ("v",) and ode.name == "diode_rc"
    # the explicit system pickles (module-level functions) and discretizes
    again = pickle.loads(pickle.dumps(ode))
    np.testing.assert_allclose(again.rhs(V, U), ode.rhs(V, U))
    dt = sys.discretize(2e-5)
    assert isinstance(dt, DiscreteTimeSystem) and dt.time.period == 2e-5
    dsys = diode(time=DiscreteTime())
    assert isinstance(dsys.as_explicit_system(), DiscreteTimeSystem)
    with pytest.raises(TypeError):
        dsys.discretize(1.0)


def test_no_solution_in_algebraic_space():
    # with v_D at most 0.1 V the forward current is at most I_s (e^4 - 1), far below what a
    # large u - v drives through R: no consistent v_D
    sys = diode(xi_space=Box([-10.0], [0.1]))
    with pytest.raises(ValueError, match="no solution"):
        sys.solve([0.0], [5.0])
    ok = sys.is_consistent(np.array([[0.0], [0.0]]), np.array([[5.0], [0.05]]))
    assert ok.tolist() == [False, True]


def test_data_driven_safety_on_the_diode():
    """Every existing method runs on the explicit form: Makdesi's data-driven monotone
    abstraction and safety synthesis on samples of the sampled diode circuit (with a load
    resistor across the capacitor, so a low source voltage lets it discharge)."""
    from dataclasses import replace

    from ddma import PartitionedSimulatingMap, RectangularPartition, SymbolicAbstraction, safety

    sampled = replace(diode(), dynamics=loaded_f).discretize(5e-5, substeps=8)
    rng = np.random.default_rng(0)
    data = sampled.sample_transitions(rng, 8000)
    # the sampled circuit is monotone: v+ increases with v and with u
    Xp = RectangularPartition.uniform([0.0], [5.0], 50)
    Up = RectangularPartition.uniform([0.0], [5.0], 11)
    sigma = PartitionedSimulatingMap.from_data(
        np.hstack([data.states, data.inputs]),
        data.successors,
        RectangularPartition.product(Xp, Up),
        signs=np.array([[1, 1]]),
    )
    A = SymbolicAbstraction(Xp, Up, sigma)
    safe = A.state_mask(lambda lo, hi: np.all(hi <= 4.0, axis=1))
    ctrl = safety(A, safe)
    assert 0.5 < ctrl.winning_fraction() <= safe.mean() + 1e-12
    # the controller's input keeps the true circuit below 4 V
    v = np.array([3.5])
    for _ in range(50):
        u = ctrl(v)
        v = sampled.step(v, np.atleast_1d(u)[:1])
        assert v[0] <= 4.0


# ---------------------------------------------------------------- linear cross-check
RNG = np.random.default_rng(7)
A11, A12, A21 = RNG.normal(size=(2, 2)), RNG.normal(size=(2, 2)), RNG.normal(size=(2, 2))
A22 = RNG.normal(size=(2, 2)) + 3 * np.eye(2)
B1, B2, E1, E2 = (RNG.normal(size=(2, 1)) for _ in range(4))


def lin_f(x, xi, u, w):
    return x @ A11.T + xi @ A12.T + u @ B1.T + w @ E1.T


def lin_g(x, xi, u, w):
    return x @ A21.T + xi @ A22.T + u @ B2.T + w @ E2.T


def _linear(B2_, E2_):
    def g(x, xi, u, w):
        return x @ A21.T + xi @ A22.T + u @ B2_.T + w @ E2_.T

    return SemiExplicitSystem(
        dynamics=lin_f,
        constraint=g,
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1], [1]),
        algebraic_space=Box([-np.inf] * 2, [np.inf] * 2),
        disturbance=Box([-0.1], [0.1]),
        time=ContinuousTime(),
    )


def test_linear_case_is_the_schur_complement():
    """xi = -A22^{-1}(A21 x + B2 u + E2 w), so x' = (A11 - A12 A22^{-1} A21) x + ..."""
    sys = _linear(B2, E2)
    Q = np.linalg.inv(A22)
    for _ in range(20):
        x, u, w = RNG.uniform(-1, 1, 2), RNG.uniform(-1, 1, 1), RNG.uniform(-0.1, 0.1, 1)
        xi = sys.solve(x, u, w)
        np.testing.assert_allclose(xi, -Q @ (A21 @ x + B2 @ u + E2 @ w), atol=1e-10)
        want = (A11 - A12 @ Q @ A21) @ x + (B1 - A12 @ Q @ B2) @ u + (E1 - A12 @ Q @ E2) @ w
        np.testing.assert_allclose(sys.rhs(x, u, w), want, atol=1e-10)


def test_linear_case_agrees_with_the_descriptor_record():
    """With input and disturbance only in the differential rows, the descriptor record of
    CR-3 on the state (x, xi) has consistent subspace {A21 x + A22 xi = 0} and the same
    velocities. (With B2 != 0 its consistent subspace is empty: an algebraic equation that
    ties xi to the current input admits no continuous solution for jumping inputs,
    Megawati and van der Schaft 2018, Example 1; the semi-explicit record lets xi jump.)"""
    zero = np.zeros((2, 1))
    sys = _linear(zero, zero)
    desc = LinearDescriptorSystem(
        M=np.diag([1.0, 1.0, 0.0, 0.0]),
        A=np.block([[A11, A12], [A21, A22]]),
        B=np.vstack([B1, zero]),
        E=np.vstack([E1, zero]),
        state_space=Box([-np.inf] * 4, [np.inf] * 4),
        input_space=Box([-1], [1]),
        disturbance=Box([-0.1], [0.1]),
        time=ContinuousTime(),
    )
    assert desc.consistent_basis().shape == (4, 2)
    for _ in range(20):
        x, u, w = RNG.uniform(-1, 1, 2), RNG.uniform(-1, 1, 1), RNG.uniform(-0.1, 0.1, 1)
        xi = sys.solve(x, u, w)
        full = np.concatenate([x, xi])
        assert desc.is_consistent(full)
        move = desc.moves(full, u, w)
        np.testing.assert_allclose(move.lo[:2], sys.rhs(x, u, w), atol=1e-9)


# ---------------------------------------------------------------- several algebraic variables
def two_g(x, xi, u, w):
    a, b = xi[:, 0], xi[:, 1]
    return np.column_stack([a + a**3 + b - x[:, 0], b + 2 * b**3 - a + u[:, 0]])


def two_f(x, xi, u, w):
    return x + 0.1 * xi[:, :1]


def test_two_algebraic_variables_newton():
    sys = SemiExplicitSystem(
        dynamics=two_f,
        constraint=two_g,
        state_space=Box([-3], [3]),
        input_space=Box([-2], [2]),
        algebraic_space=Box([-5, -5], [5, 5]),
    )
    X = np.linspace(-3, 3, 31)[:, None]
    U = np.linspace(-2, 2, 31)[:, None]
    xi = sys.solve(X, U)
    assert np.max(np.abs(sys.residual(X, xi, U))) < 1e-8
    np.testing.assert_allclose(sys.step(X, U), X + 0.1 * xi[:, :1])
    assert np.all(sys.index_one_at(X, U))


# ---------------------------------------------------------------- higher index refused
def flat_g(x, xi, u, w):
    return np.column_stack([xi[:, 0] - x[:, 0], xi[:, 0] - x[:, 0]])


def flat_g1(x, xi, u, w):
    return x - 1.0


def test_higher_index_is_refused():
    sys = SemiExplicitSystem(
        dynamics=lambda x, xi, u, w: x,
        constraint=flat_g,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        algebraic_space=Box([-2, -2], [2, 2]),
    )
    with pytest.raises(NotIndexOneError):
        sys.solve([0.5], [0.0])
    assert not sys.index_one_at([0.5], [0.0], xi=[0.5, 0.0])
    scalar = SemiExplicitSystem(
        dynamics=lambda x, xi, u, w: x,
        constraint=flat_g1,
        state_space=Box([0], [2]),
        input_space=Box([-1], [1]),
        algebraic_space=Box([-2], [2]),
    )
    with pytest.raises(NotIndexOneError):
        scalar.solve([1.0], [0.0])  # g = 0 for every xi: xi not fixed
    with pytest.raises(NotIndexOneError):  # g does not depend on xi at all
        scalar.solve([0.5], [0.0])
    assert not scalar.is_consistent([0.5], [0.0])
    assert not scalar.index_one_at([0.5], [0.0])


def test_constructor_checks_and_to_dict():
    with pytest.raises(TypeError):
        SemiExplicitSystem(
            dynamics=diode_f,
            constraint=None,
            state_space=Box([0], [1]),
            input_space=Box([0], [1]),
            algebraic_space=Box([0], [1]),
        )
    with pytest.raises(TypeError):
        SemiExplicitSystem(
            dynamics=diode_f,
            constraint=diode_g,
            state_space=Box([0], [1]),
            input_space=Box([0], [1]),
            algebraic_space=(0, 1),
        )
    d = diode().to_dict()
    assert d["implicit"] is True and d["n_xi"] == 1 and d["algebraic_space"]["hi"] == [1.0]


# ---------------------------------------------------------------- solver robustness (review)
def quad_g(x, xi, u, w):
    return xi**2 - x - 1.0


def two_roots_g(x, xi, u, w):
    return (xi - 0.3) * (xi - 0.7) - x


def log_g(x, xi, u, w):
    return np.log(xi) - x


def _scalar(g, xi_space):
    return SemiExplicitSystem(
        dynamics=lambda x, xi, u, w: x,
        constraint=g,
        state_space=Box([-20], [20]),
        input_space=Box([-1], [1]),
        algebraic_space=xi_space,
    )


def test_singular_start_is_not_reported_as_higher_index():
    sys = _scalar(quad_g, Box([0.0], [np.inf]))  # dg/dxi = 0 at the start xi = 0
    np.testing.assert_allclose(sys.solve([0.5], [0.0]), [np.sqrt(1.5)], rtol=1e-10)
    assert sys.index_one_at([0.5], [0.0])


def test_roots_without_a_sign_change_are_found():
    sys = _scalar(two_roots_g, Box([0.0], [1.0]))  # g(0) = g(1) > 0, roots 0.3 and 0.7
    xi = sys.solve([0.0], [0.0])
    assert min(abs(xi[0] - 0.3), abs(xi[0] - 0.7)) < 1e-9
    assert sys.is_consistent([0.0], [0.0])
    assert abs(sys.solve([0.0], [0.0], guess=[0.75])[0] - 0.7) < 1e-9


def test_finite_differences_stay_inside_the_algebraic_space():
    sys = _scalar(log_g, Box([1e-12], [10.0]))  # log undefined below 0
    # accuracy is ftol (1 + |xi|) in absolute terms
    np.testing.assert_allclose(sys.solve([-15.0], [0.0]), [np.exp(-15.0)], rtol=0, atol=1e-10)


def test_steep_constraint_at_the_box_end_is_index_one():
    sys = diode(xi_space=Box([-10.0], [1.5]))  # g is about -1e16 at v_D = 1.5
    np.testing.assert_allclose(
        sys.rhs([1.0], [3.0]) * C_F,
        closed_form_current(np.array([1.0]), np.array([3.0])),
        rtol=1e-7,
    )
