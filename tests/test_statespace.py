"""State-space system classes (roadmap M1.5): DiscreteTimeSystem, ContinuousTimeSystem,
LinearSystem, python-control conversion, data from a model, and one abstraction code path for
a system known from a model and a system known only from data."""

import json
from pathlib import Path

import numpy as np
import pytest

from ddma import MinimalSimulatingMap, RectangularPartition, SymbolicAbstraction
from ddma.core import (
    BoxDynamics,
    ContinuousTime,
    ContinuousTimeSystem,
    DataDrivenSystem,
    DiscreteTime,
    DiscreteTimeSystem,
    LinearSystem,
    PointDynamics,
    SetDynamics,
    System,
    TransitionData,
    Uncertainty,
    UnknownSystem,
    VectorField,
    check_relation,
    rk4_step,
)
from ddma.core.sets import Box

REF = Path(__file__).resolve().parents[1] / "matlab" / "tests" / "reference_statespace.json"

X = Box([0.0, 0.0], [1.0, 1.0])
U = Box([0.0], [1.0])
W = Box([-0.01, -0.01], [0.01, 0.01])
A = np.array([[0.5, 0.1], [0.0, 0.6]])
B = np.array([[0.2], [0.3]])
c = np.array([0.3, 0.2])


def linear():
    return LinearSystem(A, B, X, U, E=np.eye(2), c=c, disturbance=W, name="lin")


def grids():
    Xp = RectangularPartition.uniform([0, 0], [1, 1], [6, 5])
    Up = RectangularPartition.uniform([0], [1], [4])
    return Xp, Up


def test_signature_and_capabilities():
    L = linear()
    assert isinstance(L, System) and isinstance(L, BoxDynamics) and isinstance(L, SetDynamics)
    assert isinstance(L, PointDynamics)
    assert (L.n_x, L.n_u, L.n_w) == (2, 1, 2)
    assert L.output_space == X and L.initial == X and isinstance(L.time, DiscreteTime)
    assert isinstance(L.disturbance, Uncertainty) and L.disturbance.support == W
    np.testing.assert_allclose(L.output([0.3, 0.4]), [0.3, 0.4])
    d = L.to_dict()
    assert d["class"] == "LinearSystem" and d["n_w"] == 2 and d["E"] == np.eye(2).tolist()
    json.dumps(d)


def test_step_single_and_batch_agree():
    L = linear()
    x = np.array([[0.1, 0.2], [0.7, 0.3]])
    u = np.array([[0.5], [1.0]])
    w = np.array([[0.01, -0.01], [0.0, 0.0]])
    batch = L.step(x, u, w)
    np.testing.assert_allclose(batch, x @ A.T + u @ B.T + w + c)
    for k in range(2):
        np.testing.assert_allclose(L.step(x[k], u[k], w[k]), batch[k])
    np.testing.assert_allclose(L.step(x[0], u[0]), x[0] @ A.T + u[0] @ B.T + c)  # w = 0
    xs = L.simulate([0.1, 0.2], [[0.5], [1.0]])
    assert xs.shape == (3, 2) and np.allclose(xs[1], L.step([0.1, 0.2], [0.5]))


def test_successor_box_is_tight_and_contains_successors():
    L = linear()
    xl, xh = np.array([[0.2, 0.1], [0.0, 0.5]]), np.array([[0.4, 0.3], [1.0, 0.5]])
    ul, uh = np.array([[0.0], [0.5]]), np.array([[1.0], [0.5]])
    lo, hi = L.successor_box(xl, xh, ul, uh)
    rng = np.random.default_rng(1)
    for k in range(2):
        xs = rng.uniform(xl[k], xh[k], (4000, 2))
        us = rng.uniform(ul[k], uh[k], (4000, 1))
        ws = rng.uniform(W.lo, W.hi, (4000, 2))
        ys = L.step(xs, us, ws)
        assert np.all(ys >= lo[k] - 1e-12) and np.all(ys <= hi[k] + 1e-12)
        # tight: every bound is attained at a vertex of the box of (x, u, w)
        verts = np.array(np.meshgrid(*[[0, 1]] * 5, indexing="ij")).reshape(5, -1).T
        zl = np.r_[xl[k], ul[k], W.lo]
        zh = np.r_[xh[k], uh[k], W.hi]
        Z = zl + verts * (zh - zl)
        vals = L.step(Z[:, :2], Z[:, 2:3], Z[:, 3:])
        np.testing.assert_allclose(vals.min(0), lo[k], atol=1e-12)
        np.testing.assert_allclose(vals.max(0), hi[k], atol=1e-12)
    b = L.successors(Box([0.2, 0.1], [0.4, 0.3]), Box([0.0], [1.0]))
    np.testing.assert_allclose(b.lo, lo[0])
    with pytest.raises(ValueError, match="lo <= hi"):
        L.successor_box(xh[:1], xl[:1], ul[:1], uh[:1])


def test_sample_transitions_follow_the_model():
    L = linear()
    d = L.sample_transitions(np.random.default_rng(2), 300)
    assert isinstance(d, TransitionData) and len(d) == 300
    Xs, Us, Xn = d.arrays()
    assert np.all(X.contains(Xs)) and np.all(U.contains(Us))
    w = Xn - L.step(Xs, Us)
    assert np.all(np.abs(w) <= 0.01 + 1e-12) and np.abs(w).max() > 0.005
    # given domains are used; a law replaces the uniform draw on the support
    sub = Box([0.5, 0.5], [0.6, 0.6])
    assert np.all(
        sub.contains(L.sample_transitions(np.random.default_rng(3), 50, states=sub).arrays()[0])
    )

    class Zero:
        def sample(self, rng, n):
            return np.zeros((n, 2))

    L0 = LinearSystem(A, B, X, U, E=np.eye(2), disturbance=Uncertainty(W, Zero()))
    Xs, Us, Xn = L0.sample_transitions(np.random.default_rng(4), 20).arrays()
    np.testing.assert_allclose(Xn, L0.step(Xs, Us))
    noisy = DiscreteTimeSystem(lambda x, u, w: x, X, U, measurement_noise=W)
    with pytest.raises(NotImplementedError, match="M4.1"):
        noisy.sample_transitions(np.random.default_rng(0), 3)
    with pytest.raises(ValueError, match="no disturbance set"):
        DiscreteTimeSystem(lambda x, u, w: x, X, U, n_w=1).sample_transitions(
            np.random.default_rng(0), 3
        )


def test_nonlinear_discrete_time_system():
    def f(x, u, w):
        return np.c_[x[:, 0] + 0.1 * np.sin(x[:, 1]), 0.9 * x[:, 1] + u[:, 0] + w[:, 0]]

    def g(x, u):
        return x

    S = DiscreteTimeSystem(f, X, U, disturbance=Box([-0.1], [0.1]), known_part=g, name="nl")
    assert (S.n_x, S.n_u, S.n_w) == (2, 1, 1)
    assert isinstance(S, PointDynamics) and not isinstance(S, BoxDynamics)
    np.testing.assert_allclose(S.step([0.0, np.pi / 2], [0.0]), [0.1, 0.9 * np.pi / 2])
    assert S.to_dict()["known_part"] is True
    with pytest.raises(TypeError, match="callable"):
        DiscreteTimeSystem(None, X, U)
    with pytest.raises(TypeError, match="DiscreteTime"):
        DiscreteTimeSystem(f, X, U, time=ContinuousTime())


def test_continuous_time_sampling():
    # x' = -x + u: exact sampled solution x(tau) = e^{-tau} x + (1 - e^{-tau}) u
    one = Box([-1.0], [1.0])
    S = ContinuousTimeSystem(lambda x, u, w: -x + u, one, one, name="decay")
    assert isinstance(S, VectorField) and isinstance(S.time, ContinuousTime)
    np.testing.assert_allclose(S.rhs([0.5], [0.0]), [-0.5])
    T = S.discretize(0.5, substeps=20)
    assert isinstance(T, DiscreteTimeSystem) and T.time == DiscreteTime(period=0.5)
    x, u = np.array([[0.8], [-0.4]]), np.array([[0.1], [0.3]])
    exact = np.exp(-0.5) * x + (1 - np.exp(-0.5)) * u
    np.testing.assert_allclose(T.step(x, u), exact, atol=1e-9)
    np.testing.assert_allclose(rk4_step(lambda a, b, c: -a + b, x, u, None, 0.5, 20), T.step(x, u))
    with pytest.raises(ValueError, match="positive"):
        S.discretize(0.0)
    # a continuous-time linear system: rhs, and sampling through the same integrator
    Lc = LinearSystem([[-1.0]], [[1.0]], one, one, time=ContinuousTime())
    np.testing.assert_allclose(Lc.rhs([0.5], [0.0]), [-0.5])
    np.testing.assert_allclose(Lc.discretize(0.5, 20).step(x, u), T.step(x, u))
    with pytest.raises(TypeError, match="discrete time"):
        Lc.successor_box([[0.0]], [[1.0]], [[0.0]], [[1.0]])
    with pytest.raises(TypeError, match="continuous time"):
        linear().rhs([0.0, 0.0], [0.0])


def test_linear_outputs_and_checks():
    L = LinearSystem(A, B, X, U, C=[[1.0, 0.0]], D=[[0.5]])
    np.testing.assert_allclose(L.output([0.3, 0.4], [1.0]), [0.8])
    with pytest.raises(TypeError, match="give u"):
        L.output([0.3, 0.4])
    with pytest.raises(TypeError, match="H\\(x\\) is not defined"):
        L.output_map(np.array([0.3, 0.4]))
    assert L.output_space is None and L.n_w == 0
    # C != I, D = 0: H(x) = C x; the output space stays unset through conversions
    Lc = LinearSystem(-np.eye(2), B, X, U, C=[[1.0, 0.0]], time=ContinuousTime())
    np.testing.assert_allclose(Lc.output_map(np.array([[0.3, 0.4]])), [[0.3]])
    assert Lc.output_space is None and Lc.discretize(0.1).output_space is None
    # C = I and D = 0 given explicitly: outputs are the states, as with the defaults
    assert LinearSystem(A, B, X, U, C=np.eye(2), D=np.zeros((2, 1))).output_space == X
    with pytest.raises(ValueError, match="give E"):
        LinearSystem(A, B, X, U, disturbance=W)
    with pytest.raises(ValueError, match="n_w"):
        LinearSystem(A, B, X, U, E=np.ones((2, 1)), disturbance=W)

    def bad(x, u, w):  # returns (n_x, k) instead of (k, n_x)
        return np.vstack([x[:, 1], -x[:, 0], x[:, 0]])

    with pytest.raises(ValueError, match="returned shape"):
        DiscreteTimeSystem(bad, X, U).step(np.zeros((2, 2)), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="square"):
        LinearSystem(np.ones((2, 3)), B, X, U)
    with pytest.raises(ValueError, match="n_u"):
        LinearSystem(A, np.ones((2, 2)), X, U)
    with pytest.raises(ValueError, match="columns"):
        LinearSystem(A, B, X, U, C=np.ones((1, 3)))


def test_from_control_state_space_and_transfer_function():
    control = pytest.importorskip("control")
    sys = control.ss(A, np.c_[B, np.eye(2)], np.eye(2), np.zeros((2, 3)), 0.1)
    L = LinearSystem.from_control(sys, X, U, disturbance_inputs=[1, 2], disturbance=W)
    assert L.time == DiscreteTime(period=0.1) and L.n_w == 2 and L.n_u == 1
    np.testing.assert_array_equal(L.B, B)
    np.testing.assert_array_equal(L.E, np.eye(2))
    assert L.output_space == X  # C = I, D = 0: outputs are the states
    # a transfer function through a realization: the input-output map is kept
    tf = control.tf([1.0], [1.0, 3.0, 2.0])  # 1 / ((s + 1)(s + 2)), continuous time
    Lt = LinearSystem.from_control(tf, Box([-5, -5], [5, 5]), Box([-1], [1]))
    assert isinstance(Lt.time, ContinuousTime) and Lt.n_x == 2
    np.testing.assert_allclose(sorted(np.linalg.eigvals(Lt.A).real), [-2.0, -1.0])
    # DC gain of the realization: -C A^{-1} B + D = 1/2
    dc = -Lt.C @ np.linalg.solve(Lt.A, Lt.B) + Lt.D
    np.testing.assert_allclose(dc, [[0.5]])
    np.testing.assert_allclose(Lt.output(np.zeros(2), [1.0]), [0.0])
    # sampled exactly by python-control, then converted
    Ld = LinearSystem.from_control(control.c2d(control.ss(tf), 0.2), Lt.state_space, Lt.input_space)
    assert Ld.time == DiscreteTime(period=0.2)
    with pytest.raises(ValueError, match="input indices"):
        LinearSystem.from_control(sys, X, U, disturbance_inputs=[5])
    with pytest.raises(ValueError, match="unspecified timebase"):
        LinearSystem.from_control(control.ss(A, B, np.eye(2), 0, None), X, U)
    Lu = LinearSystem.from_control(control.ss(A, B, np.eye(2), 0, None), X, U, time=DiscreteTime())
    assert Lu.time == DiscreteTime()
    with pytest.raises(ValueError, match="give E"):
        LinearSystem.from_control(control.ss(A, B, np.eye(2), 0, 0.1), X, U, disturbance=W)
    with pytest.raises(TypeError, match="StateSpace"):
        LinearSystem.from_control(object(), X, U)


def test_model_and_data_abstracted_by_the_same_code():
    """Roadmap M1.5 "done when": one system known from a model, one known only from data,
    abstracted by the same SymbolicAbstraction code (its generic model-contract path)."""
    L = linear()
    Xp, Up = grids()
    # known from a model: the linear system's own box dynamics
    A_model = SymbolicAbstraction(Xp, Up, L)
    # known only from data: an UnknownSystem, its transitions, a learned model
    real = UnknownSystem(X, U, disturbance=Uncertainty(W))
    data = L.sample_transitions(np.random.default_rng(5), 3000)
    Z, R = data.regression()
    msm = MinimalSimulatingMap(Z, R, -0.01, 0.01)
    T_data = DataDrivenSystem(real.state_space, real.input_space, model=msm)
    A_data = SymbolicAbstraction(Xp, Up, T_data)
    for a in (A_model, A_data):
        assert a.enabled.any() and not a.enabled.all()
    # the learned model over-approximates f + W (monotone map), so every transition of the
    # model abstraction is in the data abstraction where both are enabled
    both = A_model.enabled & A_data.enabled
    assert np.all(A_model.enabled[A_data.enabled])
    assert both.any()
    assert np.all(A_data.first[both] <= A_model.first[both])
    assert np.all(A_data.last[both] >= A_model.last[both])

    def true_step(x, u, r):
        return L.step(x, u, r.uniform(W.lo, W.hi))

    for a in (A_model, A_data):
        rec = a.as_abstraction()
        assert rec.relation.kind == "alternating_simulation"
        rep = check_relation(rec, true_step, np.random.default_rng(6), n=150)
        assert not rep.refuted and rep.n_moves > 0


def test_matlab_reference_is_current():
    """The reference values of matlab/tests/run_statespace_tests.m match this code."""
    from importlib import util

    spec = util.spec_from_file_location(
        "make_reference_statespace", REF.parent / "make_reference_statespace.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert json.loads(REF.read_text()) == json.loads(json.dumps(mod.reference()))
