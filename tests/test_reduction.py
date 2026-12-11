"""Tests of ddma.methods.reduction (balanced truncation with peak error bounds, Tran et al.
2017)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la

from ddma.core import (
    Box,
    ContinuousTime,
    DiscreteTime,
    Distance,
    LinearSystem,
    Precision,
)
from ddma.methods.reduction import (
    balanced_truncation,
    hankel_singular_values,
    peak_error_bound,
    tran2017_bound,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("deds2017_tran")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _dt_system(seed=0, n=8, m=2, p=2, radius=0.9):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = radius * A / np.max(np.abs(np.linalg.eigvals(A)))
    return LinearSystem(
        A=A,
        B=rng.normal(size=(n, m)),
        C=rng.normal(size=(p, n)),
        state_space=_free(n),
        input_space=Box(-np.ones(m), np.ones(m)),
        time=DiscreteTime(),
    )


def _ct_system(seed=1, n=7, m=1, p=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = A - (np.max(np.linalg.eigvals(A).real) + 0.5) * np.eye(n)
    return LinearSystem(
        A=A,
        B=rng.normal(size=(n, m)),
        C=rng.normal(size=(p, n)),
        state_space=_free(n),
        input_space=Box(-np.ones(m), np.ones(m)),
        time=ContinuousTime(),
    )


def _attained(bt, X0, U, N):
    """Per output, the largest error some initial corner and input sequence reach at a time
    t <= N (constructed exactly, discrete time)."""
    Ab, Bb, Cb = bt.error_system()
    n = bt.concrete.n_x
    M = np.vstack([np.eye(n), bt.W.T])
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    zin = la.solve(np.eye(Ab.shape[0]) - Ab, Bb @ cu)
    d, zc = Cb @ zin, M @ cx - zin
    rows, best, acc = Cb.copy(), np.zeros(Cb.shape[0]), np.zeros(Cb.shape[0])
    for _ in range(N + 1):
        first = np.abs(rows @ zc + d) + np.abs(rows @ M) @ rx
        best = np.maximum(best, first + acc)
        acc = acc + np.abs(rows @ Bb) @ ru
        rows = rows @ Ab
    return best


# ----------------------------------------------------------------------------- Distance


def test_distance_componentwise_and_norms():
    m = Distance()
    assert m.matches([1.0, 2.0], [1.1, 2.0], Precision([0.2, 0.0]))
    assert not m.matches([1.0, 2.0], [1.1, 2.0], Precision([0.05, 1.0]))
    assert m.matches([0.0, 0.0], [0.3, 0.4], Precision(0.4))  # inf-norm
    assert not Distance("2").matches([0.0, 0.0], [0.3, 0.4], Precision(0.4))
    assert Distance("2").matches([0.0, 0.0], [0.3, 0.4], Precision(0.5))
    assert Distance("1").matches([0.0, 0.0], [0.3, 0.4], Precision(0.7))  # any p-norm now
    with pytest.raises(ValueError):
        Distance("0.5")  # not a norm
    with pytest.raises(ValueError):
        m.matches([1.0, 2.0], [1.0, 2.0], Precision([0.1, 0.1, 0.1]))
    assert m.to_dict()["name"] == "distance"


# ----------------------------------------------------------------------------- truncation


def test_ct_reduced_gramians_are_sigma_k():
    sysm = _ct_system()
    bt = balanced_truncation(sysm, 3)
    r = bt.reduced
    P = la.solve_continuous_lyapunov(r.A, -r.B @ r.B.T)
    Q = la.solve_continuous_lyapunov(r.A.T, -r.C.T @ r.C)
    assert np.allclose(P, np.diag(bt.hsv[:3]), atol=1e-9 * bt.hsv[0])
    assert np.allclose(Q, np.diag(bt.hsv[:3]), atol=1e-9 * bt.hsv[0])
    assert np.allclose(bt.W.T @ bt.V, np.eye(3), atol=1e-9)
    assert np.allclose(bt.hsv, hankel_singular_values(sysm))
    assert r.time == sysm.time and r.input_space is sysm.input_space


def test_truncation_keeps_feedthrough_and_pairs_initial_states():
    sysm = _dt_system()
    sysm = LinearSystem(
        A=sysm.A, B=sysm.B, C=sysm.C, D=np.ones((2, 2)), state_space=sysm.state_space,
        input_space=sysm.input_space, time=DiscreteTime(),
    )  # fmt: skip
    bt = balanced_truncation(sysm, 4)
    assert np.array_equal(bt.reduced.D, sysm.D)
    x0 = np.arange(8.0)
    assert np.allclose(bt.pairing(x0), bt.W.T @ x0)
    Ab, Bb, Cb = bt.error_system()
    assert Ab.shape == (12, 12) and Bb.shape == (12, 2) and Cb.shape == (2, 12)


def test_truncation_refuses_bad_input():
    sysm = _dt_system()
    with pytest.raises(ValueError):
        balanced_truncation(sysm, 0)
    with pytest.raises(ValueError):
        balanced_truncation(sysm, 8)
    unstable = LinearSystem(
        A=2 * sysm.A, B=sysm.B, C=sysm.C, state_space=sysm.state_space,
        input_space=sysm.input_space,
    )  # fmt: skip
    with pytest.raises(ValueError, match="stable"):
        balanced_truncation(unstable, 3)
    dist = LinearSystem(
        A=sysm.A, B=sysm.B, C=sysm.C, E=np.ones((8, 1)), state_space=sysm.state_space,
        input_space=sysm.input_space,
    )  # fmt: skip
    with pytest.raises(NotImplementedError):
        balanced_truncation(dist, 3)
    with pytest.raises(TypeError):
        balanced_truncation(object(), 3)


# ----------------------------------------------------------------------------- bounds


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_sum_bound_is_sound_and_tight(seed):
    sysm = _dt_system(seed)
    bt = balanced_truncation(sysm, 4)
    X0 = Box(np.full(8, -0.1), np.full(8, 0.2))
    U = Box(np.array([-1.0, 0.0]), np.array([1.0, 0.5]))
    b = peak_error_bound(bt, X0, U)
    assert b.method == "exact_sum"
    assert np.allclose(b.epsilon, b.initial_part + b.input_part)
    reached = _attained(bt, X0, U, b.steps)
    assert np.all(reached <= b.epsilon * (1 + 1e-9))
    assert np.all(reached >= 0.5 * b.epsilon)  # attained errors come close to the bound
    # random corner simulations never exceed it
    rng = np.random.default_rng(seed)
    c, r = bt.concrete, bt.reduced
    for _ in range(200):
        x = X0.lo + (X0.hi - X0.lo) * rng.integers(0, 2, 8)
        xr = bt.pairing(x)
        for _t in range(40):
            u = U.lo + (U.hi - U.lo) * rng.integers(0, 2, 2)
            assert np.all(np.abs(c.C @ x - r.C @ xr) <= b.epsilon * (1 + 1e-9))
            x, xr = c.A @ x + c.B @ u, r.A @ xr + r.B @ u


def _exact_sum_stepwise(bt, X0, U, rtol=1e-9, max_steps=1_000_000):
    """The exact-sum loop one step at a time (the form before steps were batched)."""
    from ddma.methods.reduction import _decay

    c, r = bt.concrete, bt.reduced
    A, Ar = c.A, r.A
    n, k = A.shape[0], Ar.shape[0]
    Ab, Bb, Cb = bt.error_system()
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    zin = np.concatenate([la.solve(np.eye(n) - A, c.B @ cu), la.solve(np.eye(k) - Ar, r.B @ cu)])
    d = Cb @ zin
    zc = np.concatenate([cx, bt.W.T @ cx]) - zin
    L1, rho1 = _decay(A)
    L2, rho2 = _decay(Ar)
    rho = max(rho1, rho2)

    def pnorm(z):
        return np.hypot(np.linalg.norm(L1.T @ z[:n], axis=0), np.linalg.norm(L2.T @ z[n:], axis=0))

    def dual(phi):
        a = la.solve_triangular(L1, phi[:, :n].T, lower=True)
        b = la.solve_triangular(L2, phi[:, n:].T, lower=True)
        return np.hypot(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))

    idx = np.flatnonzero(rx > 0)
    Mcols = np.vstack([np.eye(n)[:, idx], bt.W.T[:, idx]])
    R_init = float(pnorm(zc[:, None])[0]) + float(np.sum(rx[idx] * pnorm(Mcols)))
    nB = pnorm(Bb)
    phi1, phi2 = c.C.copy(), -r.C.copy()
    sup_init, S, steps = np.zeros(Cb.shape[0]), np.zeros((Cb.shape[0], Bb.shape[1])), 0
    while True:
        val = np.abs(phi1 @ zc[:n] + phi2 @ zc[n:] + d) + np.abs(phi1 + phi2 @ bt.W.T) @ rx
        sup_init = np.maximum(sup_init, val)
        S += np.abs(phi1 @ c.B + phi2 @ r.B)
        phi1, phi2 = phi1 @ A, phi2 @ Ar
        steps += 1
        q = dual(np.hstack([phi1, phi2]))
        tail_sum = np.outer(q, nB) / (1.0 - rho)
        init_part = np.maximum(sup_init, np.abs(d) + q * R_init)
        eps = init_part + (S + tail_sum) @ ru
        slack = (init_part - sup_init) + tail_sum @ ru
        if np.all(slack <= rtol * np.maximum(eps, np.finfo(float).tiny)) or steps >= max_steps:
            return eps, steps


@pytest.mark.parametrize("max_steps", [1, 7, 16, 17, 100, 1_000_000])
def test_exact_sum_blocks_match_the_stepwise_loop(max_steps):
    sysm = _dt_system(5, radius=0.97)
    bt = balanced_truncation(sysm, 3)
    X0 = Box(np.full(8, -0.1), np.full(8, 0.2))
    U = Box(np.array([-1.0, 0.0]), np.array([1.0, 0.5]))
    b = peak_error_bound(bt, X0, U, max_steps=max_steps)
    eps, steps = _exact_sum_stepwise(bt, X0, U, max_steps=max_steps)
    assert b.steps == steps
    assert np.allclose(b.epsilon, eps, rtol=1e-12, atol=0)
    if max_steps == 1_000_000:
        assert steps > 100  # the stopping step is found inside a later, larger block


def test_exact_sum_defaults_and_degenerate_boxes():
    sysm = _dt_system(3)
    bt = balanced_truncation(sysm, 5)
    b = bt.peak_error_bound()  # X0 = {0}, U = input space
    assert np.all(b.epsilon > 0)
    zero_u = peak_error_bound(bt, None, Box(np.zeros(2), np.zeros(2)))
    assert np.allclose(zero_u.epsilon, 0.0)  # no input, x0 = 0: no error
    with pytest.raises(ValueError):
        peak_error_bound(bt, None, Box(np.full(2, -np.inf), np.zeros(2)))
    with pytest.raises(ValueError):
        peak_error_bound(bt, method="tran2017")
    with pytest.raises(ValueError):
        peak_error_bound(bt, method="other")


def test_larger_order_gives_smaller_input_bound():
    sysm = _dt_system(4, n=10)
    U = sysm.input_space
    deltas = [peak_error_bound(balanced_truncation(sysm, k), None, U).epsilon for k in (2, 5, 8)]
    assert np.all(deltas[0] >= deltas[1]) and np.all(deltas[1] >= deltas[2])


def test_tran_bound_continuous_time():
    sysm = _ct_system()
    bt = balanced_truncation(sysm, 3)
    b = peak_error_bound(bt)  # auto: tran2017 in continuous time, X0 = {0}
    assert b.method == "tran2017"
    j = np.arange(4, 8)
    assert np.allclose(b.input_part, 2 * np.sum((4 * j - 3) * bt.hsv[3:]))  # Lam-Anderson
    assert not any(a.name == "l1_impulse_bound" for a in b.assumptions)
    bt_tran = peak_error_bound(bt, constant="tran2017")
    assert np.allclose(bt_tran.input_part, 2 * np.sum((2 * j - 1) * bt.hsv[3:]))
    assert any(a.name == "l1_impulse_bound" and not a.certified for a in bt_tran.assumptions)
    with pytest.raises(ValueError, match="constant"):
        tran2017_bound(bt, constant="other")
    # the L1 bound holds: sampled impulse-response error integral below it
    Ab, Bb, Cb = bt.error_system()
    ts = np.linspace(0, 40, 8001)
    g = np.array([abs((Cb @ la.expm(Ab * t) @ Bb).item()) for t in ts])
    assert float(np.sum((g[1:] + g[:-1]) / 2 * np.diff(ts))) <= b.input_part[0]
    assert np.allclose(b.initial_part, 0.0)
    X0 = Box(np.full(7, -0.1), np.full(7, 0.1))
    b1 = tran2017_bound(bt, X0)
    assert np.all(b1.initial_part > 0)
    # Theorem 1 (corrected): the free error never exceeds e1 (sampled check)
    Ab, _, Cb = bt.error_system()
    n = 7
    rng = np.random.default_rng(0)
    for _ in range(50):
        x0 = rng.uniform(X0.lo, X0.hi)
        z = np.concatenate([x0, bt.pairing(x0)])
        for t in np.linspace(0, 10, 41):
            assert np.all(np.abs(Cb @ la.expm(Ab * t) @ z) <= b1.initial_part + 1e-12)
    with pytest.raises(ValueError):
        peak_error_bound(bt, method="exact_sum")
    assert n == sysm.n_x


def test_tran_bound_refuses_discrete_time():
    bt = balanced_truncation(_dt_system(), 3)
    with pytest.raises(ValueError):
        tran2017_bound(bt)


# ----------------------------------------------------------------------------- abstraction


def test_as_abstraction_relation_and_guarantees():
    sysm = _dt_system(5)
    bt = balanced_truncation(sysm, 4)
    X0 = Box(np.full(8, -0.1), np.full(8, 0.1))
    ab = bt.as_abstraction(X0)
    r = ab.relation
    assert r.kind == "simulation" and r.left == "concrete" and r.two_sided
    assert isinstance(r.output_match, Distance)
    assert np.allclose(r.precision.epsilon, bt.peak_error_bound(X0).epsilon)
    assert r.witness is None
    g = ab.guarantee
    assert "R-0030" in g.results and g.status == "new_unproven"
    names = {a.name: a for a in ab.all_assumptions()}
    assert not names["floating_point"].certified
    assert {"stable", "initial_pairing", "shared_inputs"} <= set(names)
    assert ab.method.name == "ddma.reduction.balanced_truncation"
    assert ab.to_dict()["relation"]["output_match"]["name"] == "distance"
    # a continuous-time pair notes how the relation is read (sampled systems)
    ct = balanced_truncation(_ct_system(), 3).as_abstraction()
    assert any(a.name == "continuous_time" for a in ct.all_assumptions())
    assert any(s.key == "tran2017order" for s in ct.guarantee.sources)


# ----------------------------------------------------------------------------- reproduction


def test_reproduction_table4_theorem3_building_iss(repro):
    """Table 4 theoretical e2 (Theorem 3) depends only on the Hankel singular values."""
    for name, k, reported in [("building", 25, 0.0072), ("building", 6, 0.21), ("iss", 25, 0.47)]:
        sysm = repro._system(name)
        bt = balanced_truncation(sysm, k)
        j = np.arange(k + 1, sysm.n_x + 1)
        e2 = 2 * np.sum((2 * j - 1) * bt.hsv[k:])
        assert e2 == pytest.approx(reported, rel=0.02)


def test_reproduction_theorem1_needs_the_square_root(repro):
    sysm = repro._system("building")
    X0, U = repro._boxes("building", sysm.n_x)
    e1 = tran2017_bound(balanced_truncation(sysm, 25), X0, U).initial_part
    assert e1[0] == pytest.approx(0.083, rel=0.02)  # Table 4, with the root


def test_reproduction_simulation_e2_is_exceeded(repro):
    """A worst-case input exceeds the simulation-based e2 of Table 4 (building, k = 6)."""
    sysm = repro._system("building")
    U = repro._boxes("building", sysm.n_x)[1]
    bt = balanced_truncation(sysm, 6)
    worst, inputs = repro.worst_error_ct(bt, U, 0.05, 100.0)
    assert worst[0] > 1.5 * 2.5e-4
    assert repro.replay(bt, inputs[0], 0.05)[0] == pytest.approx(worst[0], rel=1e-6)


def test_as_abstraction_enforces_r0030_hypotheses():
    """Inputs restricted to U, initial sets X0 and W^T X0, unbounded state space."""
    from ddma.methods.reduction import BoxImage

    sysm = _dt_system(6)
    bt = balanced_truncation(sysm, 4)
    X0 = Box(np.full(8, -0.1), np.full(8, 0.1))
    U = Box(np.full(2, -0.5), np.full(2, 0.5))
    ab = bt.as_abstraction(X0, U)
    assert ab.concrete.input_space is U and ab.abstract.input_space is U
    assert ab.concrete.initial is X0
    init = ab.abstract.initial
    assert isinstance(init, BoxImage) and init.dim == 4
    x0 = np.full(8, 0.05)
    assert init.contains(bt.pairing(x0))
    assert not init.contains(bt.pairing(x0) + 10 * init.box_hull().hi)
    bounded = LinearSystem(
        A=sysm.A, B=sysm.B, C=sysm.C, state_space=Box(-np.ones(8), np.ones(8)),
        input_space=sysm.input_space,
    )  # fmt: skip
    with pytest.raises(ValueError, match="R\\^n"):
        balanced_truncation(bounded, 4).as_abstraction(X0, U)
    ct = balanced_truncation(_ct_system(), 3).as_abstraction(constant="tran2017")
    l1 = [a for a in ct.all_assumptions() if a.name == "l1_impulse_bound"]
    assert l1 and not l1[0].certified
    lam = balanced_truncation(_ct_system(), 3).as_abstraction()
    assert not [a for a in lam.all_assumptions() if a.name == "l1_impulse_bound"]


def test_code_review_refusals_and_defaults():
    """Bounds of another truncation, user output maps, non-box state spaces, and the
    system's own initial set as the default X0."""
    from dataclasses import replace

    from ddma.core import UnionSet

    sysm = _dt_system(7)
    bt2, bt3 = balanced_truncation(sysm, 2), balanced_truncation(sysm, 3)
    b2 = bt2.peak_error_bound()
    with pytest.raises(ValueError, match="another truncation"):
        bt3.as_abstraction(bound=b2)
    with pytest.raises(ValueError, match="not both"):
        bt2.as_abstraction(X0=Box(np.zeros(8), np.ones(8)), bound=b2)
    assert np.allclose(bt2.as_abstraction(bound=b2).relation.precision.epsilon, b2.epsilon)
    custom = replace(sysm, output_map=lambda x: 5 * np.asarray(x)[..., :1])
    with pytest.raises(NotImplementedError, match="output map"):
        balanced_truncation(custom, 2)
    union = replace(sysm, state_space=UnionSet([Box(-np.ones(8), np.ones(8))]))
    with pytest.raises(ValueError, match="R\\^n"):
        balanced_truncation(union, 2).as_abstraction(X0=Box(np.zeros(8), np.zeros(8)))
    X0 = Box(np.full(8, -0.2), np.full(8, 0.2))
    started = replace(sysm, initial=X0)
    bt = balanced_truncation(started, 3)
    b = bt.peak_error_bound()
    assert b.X0 is X0 and np.all(b.initial_part > 0)


def test_helicopter_table4_reproduced(repro):
    """Tran et al. Table 4, helicopter (matrices from ReachabilityModels.jl, outputs inferred
    as (x_2, x_3)): Thm. 3 e2 and Thm. 1 e1 match the printed values to two digits (k = 20:
    e2 0.0018 vs 0.0017), and the Thm. 3 bound is above the worst error reached."""
    sysm = repro._system("helicopter")
    X0, U = repro._boxes("helicopter", sysm.n_x)
    tab = repro.TABLE4["helicopter"]
    for k in (20, 16, 10):
        bt = balanced_truncation(sysm, k)
        j = np.arange(k + 1, sysm.n_x + 1)
        e2 = 2 * np.sum((2 * j - 1) * bt.hsv[k:])
        assert e2 == pytest.approx(tab["e2_thm3"][k], rel=0.1)
        worst, _ = repro.worst_error_ct(bt, U, 0.05, 20.0)
        assert np.all(worst <= e2)
        assert np.all(worst > np.asarray(tab["e2_sim"][k]))  # the simulation e2 is no bound
        # sigma_28 / sigma_1 is about 5e-9: on some LAPACK builds the factored Gramians come
        # out singular and Thm. 1 is refused (as for ISS, PDE and FOM); e1 is checked where
        # it is computed
        try:
            e1 = tran2017_bound(bt, X0, U).initial_part
        except ValueError:
            continue
        assert np.allclose(e1, tab["e1_thm1"][k], atol=0.01)
