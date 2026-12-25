"""Tests of ddma.methods.hierarchical_control (Girard and Pappas 2009) and its reproduction."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, ContinuousTime, DiscreteTime, LinearSystem, relation_kind  # noqa: E402
from ddma.methods.hierarchical_control import (  # noqa: E402
    LinearInterface,
    abstract_system,
    abstraction_map_conditions,
    invariant_abstraction_map,
    invariant_reduction,
    matching_residuals,
    simulate,
    simulation_function,
)
from ddma.numerics.certificates import CertificateError, sdp_available  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("automatica2009_girard")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _ct(A, B, C):
    A = np.atleast_2d(np.asarray(A, float))
    B, C = np.atleast_2d(B), np.atleast_2d(C)
    return LinearSystem(
        A=A, B=B, C=C, state_space=_free(A.shape[0]), input_space=_free(B.shape[1]),
        time=ContinuousTime(),
    )  # fmt: skip


def _random_ct(seed=0, n=6, m=2, k=1):
    rng = np.random.default_rng(seed)
    return _ct(rng.normal(size=(n, n)), rng.normal(size=(n, m)), rng.normal(size=(k, n)))


def test_robot_abstraction_thm4(repro):
    s, P, am = repro.robot()
    assert np.allclose(am.F, 0) and am.invariant and np.allclose(am.H, np.eye(2))
    assert am.G.shape == (2, 2) and np.linalg.matrix_rank(am.G) == 2
    # (16) and Pi P = I, C D = 0
    assert np.allclose(am.P @ am.Pi + am.D @ am.E, np.eye(6))
    assert np.allclose(am.Pi @ am.P, np.eye(2)) and np.allclose(s.C @ am.D, 0)
    lam, gc = repro.general_chain()
    assert np.allclose(gc.F, lam * np.eye(2)) and gc.invariant


def test_pi_related_on_random_system():
    """Thm. 4: Pi (A x + B u) = F Pi x + G T(...) for random x, u, and C = H Pi (12);
    also for a P that is only (A, B)-controlled invariant (Q != 0)."""
    rng = np.random.default_rng(1)
    # controlled invariant, not invariant: n = 3, P = [b1, A b1] (im P + im B = R^3)
    s3 = _random_ct(1, n=3, m=2, k=1)
    P = np.column_stack([s3.B[:, 0], s3.A @ s3.B[:, 0]])
    cond = abstraction_map_conditions(s3.A, s3.B, s3.C, P)
    assert cond["(13)"] and cond["(14)"] and not cond["invariant"]
    am = abstract_system(s3, P)
    assert not am.invariant and am.residuals["(8)"] < 1e-9
    for _ in range(5):
        x, u = rng.normal(size=3), rng.normal(size=2)
        v = am.abstract_input(x, u)
        assert np.allclose(s3.A @ P, P @ am.F - s3.B @ am.Q)
        assert np.allclose(am.Pi @ (s3.A @ x + s3.B @ u), am.F @ am.Pi @ x + am.G @ v)
    assert np.allclose(s3.C, am.H @ am.Pi)
    s = _random_ct(1, n=5, m=2, k=1)
    A, B, C = s.A, s.B, s.C
    # an invariant one: real span of two eigenvectors
    P2 = invariant_abstraction_map(A, C, 2, B=B, select="slowest")
    am2 = abstract_system(s, P2)
    assert am2.invariant
    for _ in range(5):
        x, u = rng.normal(size=5), rng.normal(size=2)
        assert np.allclose(
            am2.Pi @ (A @ x + B @ u), am2.F @ am2.Pi @ x + am2.G @ am2.abstract_input(x, u)
        )


def test_conditions_reject():
    s = _ct([[0, 1], [0, 0.0]], [[0], [1.0]], [[1, 0.0]])
    with pytest.raises(ValueError, match="injective"):
        abstract_system(s, np.array([[1, 2], [0, 0.0]]))
    with pytest.raises(ValueError, match="Lemma 2"):
        abstract_system(s, np.array([[0], [1.0]]))  # A P = e1 not in im P + im B
    s3 = _ct(np.zeros((3, 3)), [[0], [0], [1.0]], [[1, 0, 0.0]])
    with pytest.raises(ValueError, match="ker"):
        abstract_system(s3, np.array([[0], [1.0], [0]]))  # C P = 0: misses (14)


def test_simulation_function_bound_holds_in_simulation(repro):
    s, P, am = repro.robot()
    d = simulation_function(s, am.system, P, am.Q, K=np.kron(repro.PAPER_K, np.eye(2)))
    f = d.function
    assert f.gain > 0 and d.method == "lyapunov" and len(d.tried) >= 1
    nu = 0.3
    r = repro.run_path(d, nu=nu)
    err = np.linalg.norm(r["y"] - r["y_hat"], axis=1)
    assert err.max() <= f.output_bound(nu) + 1e-6
    assert np.all(r["V"] <= f.output_bound(nu) + 1e-6)  # level set invariant (proof of Thm. 1)
    assert np.all(err <= r["V"] + 1e-9)  # (1)
    assert np.linalg.norm(r["u"], axis=1).max() <= f.input_bound(nu) + 1e-6  # Prop. 2


def test_prop1_R_minimises_gain(repro):
    s, P, am = repro.robot()
    K = np.kron(repro.PAPER_K, np.eye(2))
    d = simulation_function(s, am.system, P, am.Q, K=K)
    f = d.function
    for R in (np.eye(2) * 10, np.eye(2) * 50, f.interface.R + 0.1):
        dd = simulation_function(s, am.system, P, am.Q, K=K, M=f.M, rate=f.rate, R=R)
        assert dd.function.gain >= f.gain - 1e-12


def test_random_ct_system_lqr_design_and_simulation():
    s = _random_ct(3, n=6, m=2, k=2)
    P = invariant_abstraction_map(s.A, s.C, 3, B=s.B, select="dominant")
    am = abstract_system(s, P)
    d = simulation_function(s, am.system, am.P, am.Q)
    rng = np.random.default_rng(0)
    q = am.G.shape[1]
    W = rng.normal(size=(3, q))

    def u_hat(t, xh):
        return 0.5 * np.tanh(np.sin(t * np.arange(1, q + 1)) + W.T @ np.ones(3) * 0.1)

    nu = 0.5 * np.sqrt(q)
    x0 = rng.normal(size=6) * 0.1
    xh0 = am.Pi @ x0
    v0 = d.function.value(x0, xh0)
    r = simulate(d, x0, xh0, u_hat, 4.0, n_eval=801)
    err = np.linalg.norm(r["y"] - r["y_hat"], axis=1)
    assert err.max() <= d.function.output_bound(nu, v0) * (1 + 1e-6) + 1e-9


def test_matching_checked():
    s = _random_ct(4)
    F = np.zeros((1, 1))
    with pytest.raises(ValueError, match="do not hold"):
        simulation_function(s, _ct(F, [[1.0]], s.C[:, :1]), np.ones((6, 1)))
    r = matching_residuals(s.A, s.B, s.C, F, [[1.0]], s.C @ np.ones((6, 1)), np.ones((6, 1)),
                           np.zeros((2, 1)))  # fmt: skip
    assert r["(9)"] < 1e-12 and r["(8)"] > 1e-3


def test_rejects_discrete_time_and_bad_certificate(repro):
    s, P, am = repro.robot()
    dt = LinearSystem(A=s.A, B=s.B, C=s.C, state_space=_free(6), input_space=_free(2),
                      time=DiscreteTime())  # fmt: skip
    with pytest.raises(ValueError, match="continuous time"):
        simulation_function(dt, am.system, P)
    with pytest.raises(CertificateError):
        simulation_function(s, am.system, P, K=np.zeros((2, 6)))  # A not Hurwitz
    with pytest.raises(CertificateError):
        simulation_function(
            s, am.system, P, K=np.kron(repro.PAPER_K, np.eye(2)), M=np.eye(6), rate=1.0
        )


def test_as_abstraction_records(repro):
    s, P, am = repro.robot()
    d = simulation_function(s, am.system, P, am.Q, K=np.kron(repro.PAPER_K, np.eye(2)))
    ab = d.as_abstraction(0.2, v0=0.01)
    rel = ab.relation
    assert rel.kind == "simulation_function" and rel.left == "abstract"
    assert "control" in rel.transfers
    eps = float(rel.precision.epsilon)
    assert eps == pytest.approx(max(0.01, d.function.gain * 0.2))
    assert all(g.status == "published" for g in ab.guarantees)
    assert isinstance(rel.interface, LinearInterface)
    x, xh = np.r_[0.1, 0, 0, 0, 0, 0], np.zeros(2)
    u = rel.interface.concrete_inputs(x, xh, np.ones(2))
    assert np.allclose(u, d.function.interface.R @ np.ones(2) + d.function.interface.K @ x)
    assert rel.witness.contains(x, np.r_[0.1, 0.0])
    k = relation_kind("simulation_function")
    assert k.needs_interface and "R-0041" in k.results


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY")
def test_sdp_design_and_paper_interface(repro):
    d, ok = repro.paper_interface()
    assert ok and min(g for _, g in ok) <= repro.PAPER_GAIN  # (17) is consistent with Thm. 2
    ds, oks = repro.paper_interface(repro.SWAPPED_K, rates=np.linspace(0.45, 0.5, 6))
    assert oks  # so is the swapped reading that reproduces Fig. 3
    assert ds.function.gain >= 1 / ds.function.rate - 1e-6  # gamma >= 1/lambda (CB = 0)
    t = repro.tighter()
    assert t["sdp"].function.gain <= t["lyapunov"].function.gain + 1e-6
    assert t["sdp"].function.gain < 0.8  # far below the paper's 2.128 with the same K
    s, P, am = repro.robot()
    free = simulation_function(s, am.system, P, am.Q, method="sdp", rate=1.0, input_gain=50.0)
    assert free.function.input_factor <= 50.0 * (1 + 1e-4)


def test_reproduction_numbers(repro, capsys):
    repro.main([])
    out = capsys.readouterr().out
    assert "steady ||y - w|| on a leg 0.119; max ||y - w|| = 0.119" in out  # printed (17)
    assert "steady ||y - w|| on a leg 0.465; max ||y - w|| = 0.465" in out  # swapped gains


def test_invariant_reduction_on_building():
    from ddma.benchmarks.building_control import ENTRIES
    from ddma.methods.reduced_control import control_through_reduction_measured

    bas = ENTRIES["bas7_control"]()
    s, U, W = bas.system, bas.sets["U"], bas.sets["W"]
    m = invariant_reduction(s, 2, 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi))
    P = m.reference["P"]
    # the abstract model is the exact restriction: A P = P F (deviation coordinates)
    assert np.allclose(s.A @ P, P @ m.system.A, atol=1e-10)
    assert np.allclose(m.M @ P, np.eye(2))
    res = control_through_reduction_measured(
        s, bas.sets["X0"], U, W, bas.spec.sets["safe_output"], 6, order=2, cells=(20, 20),
        inputs=8, model=m,
    )  # fmt: skip
    assert res.info["reduction"].startswith("A-invariant")
    with pytest.raises(ValueError, match="ReducedModel of this plant"):
        control_through_reduction_measured(
            s, bas.sets["X0"], U, W, bas.spec.sets["safe_output"], 6, order=3, cells=(5,) * 3,
            inputs=8, model=m,
        )  # fmt: skip


def test_controlled_invariant_interface_with_Q():
    """Q != 0 (im P only (A, B)-controlled invariant): Thm. 2 still bounds the outputs."""
    s3 = _random_ct(1, n=3, m=2, k=1)
    P = np.column_stack([s3.B[:, 0], s3.A @ s3.B[:, 0]])
    am = abstract_system(s3, P)
    d = simulation_function(s3, am.system, am.P, am.Q)
    assert np.any(d.function.interface.Q)
    with pytest.raises(ValueError, match="Q = 0"):
        d.function.input_bound(1.0)
    q = am.G.shape[1]

    def u_hat(t, xh):
        return np.cos(t * (1 + np.arange(q))) / np.sqrt(q)

    x0 = np.array([0.2, -0.1, 0.05])
    xh0 = np.zeros(2)
    v0 = d.function.value(x0, xh0)
    r = simulate(d, x0, xh0, u_hat, 3.0, n_eval=601)
    err = np.linalg.norm(r["y"] - r["y_hat"], axis=1)
    assert err.max() <= d.function.output_bound(1.0, v0) * (1 + 1e-6) + 1e-9


def test_argument_checks(repro):
    s, P, am = repro.robot()
    K = np.kron(repro.PAPER_K, np.eye(2))
    with pytest.raises(ValueError, match="positive"):
        simulation_function(s, am.system, P, am.Q, K=K, rate=-0.5)
    with pytest.raises(ValueError, match="shape"):
        simulation_function(s, am.system, P, am.Q, K=K.T)
    with pytest.raises(ValueError, match="input_gain"):
        simulation_function(s, am.system, P, am.Q, K=K, input_gain=1.0)
    d = simulation_function(s, am.system, P, am.Q, K=K)
    with pytest.raises(ValueError, match="t_end"):
        simulate(d, np.zeros(6), np.zeros(2), lambda t, xh: np.zeros(2), 0.0)
    A = np.diag([-1.0, -2.0, -3.0])
    assert invariant_abstraction_map(A, [[1.0, 1.0, 1.0]], 2).shape == (3, 2)  # no B


def test_a_small_miss_of_the_solver_is_repaired(repro):
    """A matrix that misses (4) and (5) by 1e-5 is moved inside, one inside is not touched."""
    from ddma.methods.hierarchical_control import _with_margins
    from ddma.numerics.certificates import check_quadratic_decay, quadratic_decay_certificate

    s, _, _ = repro.robot()
    A = s.A + s.B @ np.kron(repro.SWAPPED_K, np.eye(2))
    M = quadratic_decay_certificate(A, s.C, 0.5).M
    assert np.allclose(_with_margins(1.001 * M, A, s.C, 0.5), 1.001 * M, rtol=1e-6)
    bad = M - 1e-5 * np.eye(6)
    assert not check_quadratic_decay(bad, A, s.C, 0.5, "continuous")[0]
    good = _with_margins(bad, A, s.C, 0.5)
    assert check_quadratic_decay(good, A, s.C, 0.5, "continuous", tol=1e-12)[0]


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY")
def test_no_rate_is_lost_when_the_solver_misses_by_a_little(repro, monkeypatch):
    """On Windows the solution at the best rate missed the check, and the gain was 0.799."""
    from ddma.methods import hierarchical_control as hc
    from ddma.numerics.certificates import check_quadratic_decay

    s, P, am = repro.robot()
    K = np.kron(repro.PAPER_K, np.eye(2))
    best = simulation_function(s, am.system, P, am.Q, K=K, method="sdp").function
    design, missed = hc._design_sdp, []

    def misses(A, B, C, P, G, rate, **kw):
        M, Kv = design(A, B, C, P, G, rate, **kw)
        low, v = np.linalg.eigh(M - C.T @ C)
        M = M - (low[0] + 1e-5) * np.outer(v[:, 0], v[:, 0])  # (4) fails by 1e-5
        missed.append(not check_quadratic_decay(M, A + B @ Kv, C, rate, "continuous")[0])
        return M, Kv

    monkeypatch.setattr(hc, "_design_sdp", misses)
    d = simulation_function(s, am.system, P, am.Q, K=K, method="sdp")
    assert all(missed) and len(d.tried) == len(missed) == 10
    assert best.gain <= d.function.gain < 0.76  # 0.799 without the best rate
    M, rate = d.function.M, d.function.rate
    assert check_quadratic_decay(M, s.A + s.B @ K, s.C, rate, "continuous")[0]


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY")
@pytest.mark.parametrize(
    "A, rate",
    [
        ([[-5.0, -4, 3], [3, -4, 3], [-6, -2, -2]], 4.5),
        ([[-4.0, -4, 2], [-1, -4, -3], [2, 1, -6]], 6.5),
    ],
)
def test_no_certificate_above_the_stability_margin(A, rate):
    """Two eigenvalues add up to -2 rate: the Lyapunov equation of the repair is singular, and
    its computed solution is a huge matrix that a relative tolerance would let through."""
    s = _ct(A, np.eye(3)[:, :1], np.eye(3)[:1])
    am = abstract_system(s, invariant_abstraction_map(s.A, s.C, 2))
    with pytest.raises(CertificateError):
        simulation_function(
            s, am.system, am.P, am.Q, K=np.zeros((1, 3)), rate=rate, method="sdp"
        )  # fmt: skip


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY")
@pytest.mark.parametrize("miss", [1e-4, 1e-2, None])
def test_the_sdp_never_ends_above_the_lyapunov_equation(repro, monkeypatch, miss):
    """A solver that misses by more gave a valid but larger gain (0.875 for 1e-4, on Windows once
    0.7545 against 0.7535)."""
    from ddma.methods import hierarchical_control as hc

    s, P, am = repro.robot()
    K = np.kron(repro.PAPER_K, np.eye(2))
    design = hc._design_sdp

    def misses(*args, **kw):
        if miss is None:  # the solver fails
            return None
        M, Kv = design(*args, **kw)
        return M - miss * np.eye(6), Kv

    monkeypatch.setattr(hc, "_design_sdp", misses)
    d = simulation_function(s, am.system, P, am.Q, K=K, method="sdp")
    simple = simulation_function(s, am.system, P, am.Q, K=K, method="lyapunov")
    assert len(d.tried) == len(simple.tried) == 10
    for (rate, gain), (same, other) in zip(d.tried, simple.tried):
        assert rate == same and gain <= other * (1 + 1e-12)
