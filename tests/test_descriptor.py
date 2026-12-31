"""Tests of ddma.core.system.descriptor: linear systems given by implicit equations (CR-3)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTime,
    DiscreteTime,
    EmptySet,
    LinearDescriptorSystem,
    LinearSystem,
    PointDynamics,
    Scope,
    consistent_subspace,
    has,
)

ROOT = Path(__file__).resolve().parent.parent


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _sys(M, A, B=None, E=None, time=None, **kw):
    A = np.atleast_2d(np.asarray(A, float))
    n = A.shape[1]
    m = 0 if B is None else np.asarray(B, float).reshape(A.shape[0], -1).shape[1]
    return LinearDescriptorSystem(
        M=M, A=A, B=B, E=E, state_space=kw.pop("state_space", _free(n)),
        input_space=_free(m) if m else Box(np.zeros(0), np.zeros(0)),
        time=ContinuousTime() if time is None else time, **kw,
    )  # fmt: skip


#: the RLC circuit of the guide page: x = (v, i_L, i_C, i_R); C v' = i_C, L i_L' = u - v,
#: 0 = i_L - i_C - i_R (Kirchhoff's current law), 0 = v - R i_R (Ohm)
CAP, IND, RES = 1e-3, 0.5, 10.0
CIRCUIT_M = np.diag([CAP, IND, 0.0, 0.0])
CIRCUIT_A = np.array([[0.0, 0, 1, 0], [-1, 0, 0, 0], [0, 1, -1, -1], [1, 0, 0, -RES]])
CIRCUIT_B = np.array([[0.0], [1], [0], [0]])


def circuit(time=None, **kw):
    return _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, time=time, **kw)


def _span_equal(U, V, tol=1e-9):
    if U.shape[1] != V.shape[1]:
        return False
    return np.linalg.norm(U - V @ (V.T @ U)) < tol and np.linalg.norm(V - U @ (U.T @ V)) < tol


# ---------------------------------------------------------------------- consistent subspace
def test_invertible_m_gives_every_state():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    V = consistent_subspace(M, rng.normal(size=(3, 3)), rng.normal(size=(3, 2)))
    assert np.array_equal(V, np.eye(3))


def test_circuit_consistent_subspace_is_ohm_and_kirchhoff():
    V = circuit().consistent_basis()
    assert V.shape == (4, 2)
    # the two algebraic equations hold on V*: i_R = v / R and i_C = i_L - v / R
    expected = np.array([[1.0, 0], [0, 1], [-1 / RES, 1], [1 / RES, 0]])
    Q, _ = np.linalg.qr(expected)
    assert _span_equal(V, Q)


def _planted(rng, k, n):
    """A random system whose consistent subspace is known: an ODE block of size k and a
    nilpotent block (M = shift, A = I, consistent subspace {0}), mixed by random P, T."""
    N = np.diag(np.ones(n - k - 1), 1) if n - k > 0 else np.zeros((0, 0))
    M0 = np.zeros((n, n))
    A0 = np.zeros((n, n))
    M0[:k, :k] = np.eye(k)
    A0[:k, :k] = rng.normal(size=(k, k))
    M0[k:, k:] = N
    A0[k:, k:] = np.eye(n - k)
    P, T = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    # x = T^{-1} x~: equations P M0 T x' = P A0 T x; consistent x = T^{-1} [R^k; 0]
    V_true = np.linalg.qr(np.linalg.solve(T, np.eye(n)[:, :k]))[0][:, :k]
    return P @ M0 @ T, P @ A0 @ T, V_true


def test_consistent_subspace_of_planted_systems():
    """Quasi-Kronecker-type blocks: an ODE part and a nilpotent part (Berger and Trenn 2012):
    the recursion finds exactly the ODE part."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(2, 7))
        k = int(rng.integers(0, n + 1))
        M, A, V_true = _planted(rng, k, n)
        V = consistent_subspace(M, A)
        assert V is not None and V.shape[1] == k
        if k:
            assert _span_equal(V, V_true, tol=1e-7)


def test_small_physical_constants():
    """A capacitance of 1e-12 and an inductance of 1e-9 are not taken for zeros."""
    M = np.diag([1e-12, 1e-9, 0.0, 0.0])
    A = CIRCUIT_A.copy()
    A[3, 3] = -50.0
    sys = _sys(M, A, CIRCUIT_B)
    assert sys.consistent_basis().shape == (4, 2)
    assert sys.has_unique_moves() and sys.is_regular()
    assert sys.as_linear_system().n_x == 2


def test_empty_when_input_enters_an_algebraic_row():
    # Megawati and van der Schaft 2018, Example 1, system 1: 0 = x2 + u
    assert consistent_subspace(np.diag([1.0, 0]), np.eye(2), [[0.0], [1.0]]) is None


def test_disturbance_in_kirchhoff_row_relaxes_it():
    # a free disturbance current in the node equation: only Ohm's law stays
    E = np.array([[0.0], [0], [1], [0]])
    sys = _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, E=E)
    V = sys.consistent_basis()
    assert V.shape == (4, 3)
    assert np.allclose(V[0] - RES * V[3], 0.0)


def test_zero_subspace_and_rectangular():
    # q = 3 equations, n = 2 unknowns: 0 = x1, 0 = x2, x1' = x2 -> V* = {0}
    M = np.array([[0.0, 0], [0, 0], [1, 0]])
    A = np.array([[1.0, 0], [0, 1], [0, 1]])
    sys = _sys(M, A)
    assert sys.consistent_basis().shape == (2, 0)
    assert bool(sys.is_consistent([0.0, 0.0])) and not sys.is_consistent([1.0, 0.0])
    assert sys.moves([0.0, 0.0], np.zeros(0)) == Box(np.zeros(2), np.zeros(2))
    assert not sys.is_regular()


# ---------------------------------------------------------------------- sets and moves
def test_consistent_set_and_membership():
    sys = circuit()
    V = sys.consistent_basis()
    x = V @ np.array([0.3, -1.2])
    assert sys.is_consistent(x)
    assert not sys.is_consistent(x + np.array([0, 0, 1.0, 0]))
    S = sys.consistent_set()
    assert bool(S.contains(x)) and not bool(S.contains(x + np.array([0, 0, 1.0, 0])))
    assert list(sys.is_consistent(np.vstack([x, x + 1]))) == [True, False]
    assert isinstance(_sys(np.diag([1.0, 0]), np.eye(2), [[0.0], [1]]).consistent_set(), EmptySet)


def test_circuit_moves_match_the_reduced_ode():
    sys = circuit()
    assert sys.has_unique_moves()
    V = sys.consistent_basis()
    x = V @ np.array([0.7, 0.2])
    v, iL = x[0], x[1]
    f = sys.moves(x, [3.0])
    assert isinstance(f, Box)
    # C v' = i_L - v / R, L i_L' = u - v
    assert np.isclose(f.lo[0], (iL - v / RES) / CAP) and np.isclose(f.lo[1], (3.0 - v) / IND)
    assert sys.is_consistent(f.lo)


def test_non_unique_moves_give_an_affine_set():
    # x1' = x1, and x2 free (no equation on it): q = 1, n = 2
    sys = _sys(np.array([[1.0, 0]]), np.array([[1.0, 0]]))
    assert sys.consistent_basis().shape == (2, 2) and not sys.has_unique_moves()
    S = sys.moves([2.0, 5.0], np.zeros(0))
    assert bool(S.contains([2.0, 123.0])) and not bool(S.contains([1.0, 0.0]))
    assert sys.capabilities() == ()


def test_moves_refuse_inconsistent_states():
    with pytest.raises(ValueError, match="consistent"):
        circuit().moves(np.ones(4), [0.0])


# ---------------------------------------------------------------------- discrete time
def test_discrete_time_step_and_simulate():
    sys = circuit(time=DiscreteTime())
    assert has(sys, PointDynamics)
    V = sys.consistent_basis()
    x0 = V @ np.array([1.0, -1.0])
    traj = sys.simulate(x0, [[1.0], [0.5], [0.0]])
    assert traj.shape == (4, 4)
    for k in range(3):
        assert sys.is_consistent(traj[k + 1])
        lhs = CIRCUIT_M @ traj[k + 1]
        rhs = CIRCUIT_A @ traj[k] + CIRCUIT_B[:, 0] * [1.0, 0.5, 0.0][k]
        assert np.allclose(lhs, rhs)
    rows = sys.step(np.vstack([x0, 2 * x0]), [[1.0], [2.0]])
    assert np.allclose(rows[1], 2 * rows[0])


def test_discrete_time_every_input_has_a_successor():
    """[elementary] from a state in V*, every input has a successor in V* (some w)."""
    rng = np.random.default_rng(1)
    E = np.array([[0.0], [0], [1], [0]])
    sys = _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, E=E, time=DiscreteTime())
    V = sys.consistent_basis()
    MV = np.hstack([CIRCUIT_M @ V, E])
    for _ in range(20):
        x = V @ rng.normal(size=V.shape[1])
        r = CIRCUIT_A @ x + CIRCUIT_B[:, 0] * rng.normal()
        sol = np.linalg.lstsq(MV, r, rcond=None)[0]
        assert np.allclose(MV @ sol, r)


def test_step_refuses_continuous_time_and_bad_disturbance():
    with pytest.raises(TypeError):
        circuit().step(np.zeros(4), [0.0])
    E = np.array([[0.0], [0], [1], [0]])
    sys = _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, E=E, time=DiscreteTime())
    x = np.array([RES, 2.0, 0.5, 1.0])  # v = R i_R: consistent
    assert sys.is_consistent(x)
    # the node row reads 0 = i_L - i_C - i_R + w: only w = -0.5 gives a successor
    assert isinstance(sys.moves(x, [0.0], [0.0]), EmptySet)
    S = sys.moves(x, [0.0], [-0.5])
    assert not isinstance(S, EmptySet)
    assert not sys.has_unique_moves()  # i_C is free at the next step


# ---------------------------------------------------------------------- explicit form
def test_invertible_m_turns_into_the_ordinary_system():
    rng = np.random.default_rng(2)
    M = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    A, B, E = rng.normal(size=(3, 3)), rng.normal(size=(3, 1)), rng.normal(size=(3, 1))
    sys = _sys(M, A, B, E=E, time=DiscreteTime(), disturbance=Box([-1.0], [1.0]))
    lin = sys.as_linear_system()
    assert isinstance(lin, LinearSystem) and lin.is_discrete_time
    Mi = np.linalg.inv(M)
    assert np.allclose(lin.A, Mi @ A) and np.allclose(lin.B, Mi @ B) and np.allclose(lin.E, Mi @ E)
    x, u, w = rng.normal(size=3), rng.normal(size=1), rng.normal(size=1)
    assert np.allclose(lin.step(x, u, w), sys.step(x, u, w))


def test_circuit_explicit_form_has_the_rlc_poles():
    lin = circuit().as_linear_system()
    rlc = np.array([[-1 / (RES * CAP), 1 / CAP], [-1 / IND, 0]])
    assert np.allclose(np.sort(np.linalg.eigvals(lin.A)), np.sort(np.linalg.eigvals(rlc)))
    assert lin.n_x == 2 and lin.C.shape == (4, 2)


def test_explicit_form_state_space_is_the_preimage():
    X = Box([-1.0, -2, -np.inf, -np.inf], [1.0, 2, np.inf, np.inf])
    lin = circuit(state_space=X).as_linear_system()
    V = circuit().consistent_basis()
    z = np.array([0.1, 0.1])
    assert bool(lin.state_space.contains(z)) == bool(X.contains(V @ z))
    assert not bool(lin.state_space.contains(np.array([50.0, 0.0])))


def test_explicit_form_refused_when_not_unique():
    with pytest.raises(ValueError):
        _sys(np.array([[1.0, 0]]), np.array([[1.0, 0]])).as_linear_system()
    with pytest.raises(ValueError, match="empty"):
        _sys(np.diag([1.0, 0]), np.eye(2), [[0.0], [1]]).as_linear_system()


# ---------------------------------------------------------------------- pencil, record
def test_transfer_matrix_matches_ordinary_system():
    lin = circuit().as_linear_system()
    sys = circuit()
    s = 2.0 + 1.0j
    G_lin = lin.C @ np.linalg.solve(s * np.eye(2) - lin.A, lin.B)
    assert np.allclose(sys.transfer_matrix(s), G_lin)


def test_scope_refuses_implicit_systems():
    sys = circuit(time=DiscreteTime())
    assert "implicit" in Scope().check(sys)
    assert Scope(time=("discrete",), equations="any").check(sys) is None
    assert "implicit equations allowed" in Scope(equations="any").describe()
    with pytest.raises(ValueError):
        Scope(equations="maybe")


def test_every_catalogue_method_refuses_implicit_systems():
    from ddma import catalogue

    for t in (DiscreteTime(), ContinuousTime()):
        sys = circuit(time=t)
        for m in catalogue.methods():
            assert m.scope.check(sys) is not None, m.name


def test_shape_checks_and_dict():
    with pytest.raises(ValueError):
        _sys(np.eye(2), np.ones((3, 2)))
    d = circuit().to_dict()
    assert d["implicit"] is True and len(d["M"]) == 4 and d["class"] == "LinearDescriptorSystem"
    sys = circuit(C=[[1.0, 0, 0, 0]])
    assert np.allclose(sys.output(np.arange(4.0)), [0.0])


# ---------------------------------------------------------------------- reproduction
@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("ijc2018_megawati")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_megawati_example_1(repro):
    out = repro.example_1()
    assert out["consistent_empty"] == [True, True]
    assert out["regular"] == [True, True]
    assert np.allclose(out["transfer"], -1.0)
    assert out["bisimulation"] is None  # Thm. 2 / Algorithm 1 (M5.11)


def test_input_set_with_smaller_hull_can_keep_states_outside_v_star():
    """Example 1, system 1, in discrete time with u = 0: x2 = 0 is never stuck, though the
    consistent subspace (all inputs) is empty [elementary, guide page]."""
    sys = _sys(np.diag([1.0, 0]), np.eye(2), [[0.0], [1]], time=DiscreteTime())
    assert sys.consistent_basis() is None
    fixed = _sys(np.diag([1.0, 0]), np.eye(2), None, time=DiscreteTime())  # input removed
    assert fixed.is_consistent([3.0, 0.0]) and not fixed.is_consistent([3.0, 1.0])


def test_replace_rebuilds_the_output_map():
    import dataclasses

    s = _sys(np.eye(2), np.eye(2), [[1.0], [0]])
    s2 = dataclasses.replace(s, C=[[1.0, 1.0]], D=None)
    assert np.allclose(s2.output(np.array([1.0, 2.0])), [3.0])
    assert s2.output_space is None
    s3 = dataclasses.replace(s2, C=None, D=None)
    assert np.allclose(s3.output(np.array([1.0, 2.0])), [1.0, 2.0])


def test_explicit_form_keeps_a_user_output_map():
    Y = Box([-np.inf], [np.inf])

    def H(x):
        return 10 * np.asarray(x)[..., :1]

    s = _sys(np.eye(2), np.eye(2), [[1.0], [0]], output_map=H, output_space=Y)
    assert np.allclose(s.as_linear_system().output(np.array([1.0, 2.0])), [10.0])
    c = circuit(output_map=H, output_space=Y)
    lin = c.as_linear_system()
    V = c.consistent_basis()
    z = np.array([0.4, -0.3])
    assert np.allclose(lin.output(z), H(V @ z))


def test_moves_takes_one_state_and_m_is_required():
    V = circuit().consistent_basis()
    x = V @ np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="one state"):
        circuit().moves(np.vstack([x, x]), [0.0])
    with pytest.raises(ValueError, match="give M"):
        LinearDescriptorSystem(A=[[2.0]], B=[[1.0]], state_space=_free(1), input_space=_free(1))


def test_simulate_without_inputs():
    M = np.array([[1.0, 0], [0, 0]])
    A = np.array([[0.5, 0], [1, -1]])  # x1+ = x1 / 2, 0 = x1 - x2
    sys = _sys(M, A, time=DiscreteTime())
    traj = sys.simulate(np.array([2.0, 2.0]), np.zeros((3, 0)))
    assert np.allclose(traj[:, 0], [2.0, 1.0, 0.5, 0.25]) and np.allclose(traj[:, 0], traj[:, 1])


def test_point_dynamics_need_a_free_disturbance():
    # disturbance in the Ohm row: some w admit no successor, so no point dynamics
    E = np.array([[0.0], [0], [0], [1]])
    sys = _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, E=E, time=DiscreteTime())
    assert not has(sys, PointDynamics)
    # disturbance in the coil row: free, point dynamics offered
    E2 = np.array([[0.0], [1], [0], [0]])
    sys2 = _sys(CIRCUIT_M, CIRCUIT_A, CIRCUIT_B, E=E2, time=DiscreteTime())
    assert has(sys2, PointDynamics)
    x = sys2.consistent_basis() @ np.array([1.0, 2.0])
    assert sys2.is_consistent(sys2.step(x, [0.0], [5.0]))
