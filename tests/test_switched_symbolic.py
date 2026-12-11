"""Tests of ddma.methods.switched_symbolic (Girard, Pola and Tabuada 2010)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box
from ddma.methods.switched_symbolic import (
    affine_flow,
    build_switched_model,
    switched_certificate,
    switched_safety_controller,
)
from ddma.numerics.certificates import sdp_available

ROOT = Path(__file__).resolve().parent.parent
needs_sdp = pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")
M_BOOST = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])
I_BOOST = Box([1.3, 5.7], [1.7, 5.8])

# Sec. 5.2 of the source
E_A = [np.array([[-0.25, 1.0], [-2.0, -0.25]]), np.array([[-0.25, 2.0], [-1.0, -0.25]])]
E_B = [np.array([-0.25, -2.0]), np.array([0.25, 1.0])]
E_M = [np.diag([2.0, 1.0]), np.diag([1.0, 2.0])]


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("tac2010_girard")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_affine_flow_matches_integration():
    from scipy.integrate import solve_ivp

    F = affine_flow(E_A[0], E_B[0], 0.5)
    x0 = np.array([1.0, -2.0])
    sol = solve_ivp(lambda t, x: E_A[0] @ x + E_B[0], (0, 0.5), x0, rtol=1e-11, atol=1e-12)
    assert np.allclose(F(x0)[0], sol.y[:, -1], atol=1e-9)


def test_boost_constants_and_rule():
    c = switched_certificate([A1, A2], P=M_BOOST)
    assert c.common and c.mu == 1.0 and c.min_dwell(0.5) == 1
    assert c.rates == pytest.approx([0.0142146, 0.0140013], abs=1e-6)
    assert c.alpha_hi == pytest.approx(1.0127, abs=1e-4)
    # (4.1) is (11.30) of Tabuada's book: the same as the incremental certificate's rule
    inc = c.incremental()
    assert c.max_eta(0.026, 0.5) == pytest.approx(inc.max_eta(0.026, 0.5))
    assert 1 / c.max_eta(1.0, 0.5) == pytest.approx(145.17, abs=0.01)
    assert c.min_epsilon(c.max_eta(0.3, 0.5), 0.5) == pytest.approx(0.3)


def test_multiple_functions_mu_dwell_and_levels():
    c = switched_certificate(E_A, P=E_M)
    assert not c.common
    assert c.mu == pytest.approx(np.sqrt(2))
    assert c.rates == pytest.approx([0.25, 0.25])
    assert c.min_dwell(0.5) == 3  # tau_d > log(sqrt 2) / 0.25 = 1.386
    assert c.max_eta(1.0, 0.5, 2) == -np.inf
    assert 1 / c.max_eta(1.0, 0.5, 4) == pytest.approx(47.085, abs=1e-3)
    d = c.levels(0.34, c.max_eta(0.34, 0.5, 4), 0.5, 4)
    assert np.all(np.diff(d) <= 0) and d[-1] <= d[0] / c.mu * (1 + 1e-12)
    with pytest.raises(ValueError, match="too short"):
        build_switched_model(
            [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)], c, Box([-1, -1], [1, 1]),
            eps=1.0, tau=0.5, dwell=2,
        )  # fmt: skip


def test_checks_refuse_bad_metrics():
    with pytest.raises(ValueError, match="contraction"):
        switched_certificate([np.array([[0.1, 0.0], [0.0, -1.0]])], P=np.eye(2))
    with pytest.raises(ValueError, match="one P"):
        switched_certificate(E_A, P=[np.eye(2)] * 3)


def _related_step_holds(model, levels, trials=4000, seed=0):
    """Random related pairs (x, q) at counter i stay related after one step of each mode:
    V_p(F_p(x), q') <= delta_{i+1} (the core inequality (4.5) of both theorems)."""
    rng = np.random.default_rng(seed)
    c = model.switched
    flows = model._flows
    ok = True
    for _ in range(trials):
        q = rng.integers(model.n_points)
        p = rng.integers(model.n_modes)
        i = rng.integers(len(levels) - 1)
        e = rng.normal(size=2)
        e *= levels[i] / c.norm(p, e) * rng.uniform(0, 1)
        x = model.points[q] + e
        qn = model.successor[q, p]
        if qn < 0:
            continue
        xn = flows[p](x[None])[0]
        ok &= c.norm(p, xn - model.points[qn]) <= levels[i + 1] * (1 + 1e-9)
    return ok


def test_relation_inequality_common_and_dwell():
    fl = [affine_flow(A, B, 0.5) for A in (A1, A2)]
    c = switched_certificate([A1, A2], P=M_BOOST)
    m = build_switched_model(fl, c, I_BOOST, eps=0.5, tau=0.5, flow_error_certified=True)
    m._flows = fl
    lev = np.full(2, c.alpha_lo * m.eps)
    assert _related_step_holds(m, lev)
    assert m.guarantee.status == "published" and m.relation().kind == "alternating_simulation"
    flE = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cE = switched_certificate(E_A, P=E_M)
    mE = build_switched_model(flE, cE, Box([-3, -3], [3, 3]), eta=0.05, tau=0.5, dwell=4)
    mE._flows = flE
    assert mE.records_mode and mE.n_states == mE.n_points * 8
    assert _related_step_holds(mE, mE.levels())
    assert mE.guarantee.status == "new_unproven"  # flow error not declared certified


def test_common_controller_closed_loop_is_safe():
    fl = [affine_flow(A, B, 0.5) for A in (A1, A2)]
    c = switched_certificate([A1, A2], P=M_BOOST)
    S = Box([1.0, 5.4], [2.0, 6.1])
    m = build_switched_model(fl, c, S, eps=0.05, tau=0.5)
    ctrl = switched_safety_controller(m, S)
    assert ctrl.n_winning > 0 and ctrl.guarantee.status == "new_unproven"
    rng = np.random.default_rng(1)
    X = rng.uniform(S.lo, S.hi, (3000, 2))
    inside = ctrl.contains(X)
    assert inside.any()
    X = X[inside][:200]
    for _ in range(30):
        u = ctrl.safe_input(X)[:, 0].astype(int)
        X = np.where((u == 2)[:, None], fl[1](X), fl[0](X))
        assert np.all(ctrl.contains(X))
        assert np.all((X >= S.lo) & (X <= S.hi))


def test_dwell_controller_closed_loop_respects_dwell_and_safety():
    flE = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cE = switched_certificate(E_A, P=E_M)
    S, U = Box([-6.0, -4.0], [6.0, 4.0]), Box([-1.0, -0.6], [1.0, 0.6])
    m = build_switched_model(flE, cE, S, eta=0.01, tau=0.5, dwell=4)
    ctrl = switched_safety_controller(m, S, [U])
    assert ctrl.n_winning > 0
    with pytest.raises(ValueError, match="counter"):
        ctrl.contains(np.zeros(2), 1, 4)
    with pytest.raises(ValueError, match="mode"):
        ctrl.next_mode(np.zeros(2), 0, 0)
    assert cE.max_eta(0.0, 0.5, 2) == -np.inf
    rng = np.random.default_rng(2)
    starts = np.flatnonzero(ctrl.winning[:, 0, 0])
    for q in rng.choice(starts, 5, replace=False):
        x, mode, i, run = m.points[q].copy(), 1, 0, 0
        for _ in range(60):
            nxt = ctrl.next_mode(x, mode, i)
            assert nxt in (1, 2)
            x = flE[mode - 1](x[None])[0]
            run += 1
            if nxt != mode:
                assert run >= 4
                run = 0
            i = 0 if nxt != mode else min(i + 1, 3)
            mode = nxt
            assert np.all((x >= S.lo) & (x <= S.hi))
            dist = np.linalg.norm(np.maximum(np.maximum(U.lo - x, x - U.hi), 0))
            assert dist > 0


def test_discrete_time_is_new_unproven():
    Phi = [np.array([[0.5, 0.2], [0.0, 0.6]]), np.array([[0.6, 0.0], [0.3, 0.5]])]
    c = switched_certificate(Phi, P=np.eye(2), time="discrete")
    assert c.time == "discrete" and np.all(c.rates < 1)
    fl = [lambda X, A=A: np.atleast_2d(X) @ A.T + 0.1 for A in Phi]
    m = build_switched_model(fl, c, Box([-1, -1], [1, 1]), eta=0.02)
    assert m.guarantee.status == "new_unproven"
    assert m.eps == pytest.approx(c.min_epsilon(0.02))


@needs_sdp
def test_sdp_common_and_multiple():
    c = switched_certificate([A1, A2], tau=0.5)
    assert c.common and c.rate > 0.014
    cm = switched_certificate(E_A, common=False, tau=0.5)
    assert not cm.common and np.all(cm.rates > 0)
    with pytest.raises(ValueError):
        switched_certificate(E_A, tau=0.5)  # no common function: unstable switching exists


def test_reproduction_numbers(repro):
    c = repro.item_1()
    assert c.rate == pytest.approx(0.0140013, abs=1e-6)
    m = build_switched_model(
        repro.FLOWS_BOOST, c, repro.I_BOOST, eps=0.026, eta=1 / (4000 * np.sqrt(2)), tau=0.5
    )
    assert m.n_states == 642001  # printed in Sec. 5.1
    mE = build_switched_model(
        repro.FLOWS_EX2, switched_certificate([repro.E_A1, repro.E_A2], P=repro.E_M),
        repro.I_EX2, eps=0.34, eta=1 / (100 * np.sqrt(2)), tau=0.5, dwell=4,
    )  # fmt: skip
    assert mE.n_states == 7696008  # printed in Sec. 5.2


def test_boost_knowledge_bounds_hold():
    from ddma import benchmarks
    from ddma.comparison._builtin import input_points
    from ddma.comparison._core import sampled_entry
    from ddma.comparison._knowledge import knowledge

    b = sampled_entry(benchmarks.get("dcdc_boost"))
    k = knowledge(b)
    s = b.system
    X = b.sets["X"]
    rng = np.random.default_rng(3)
    P = rng.uniform(X.lo, X.hi, (200, 2))
    F = {u: s.step(P, np.full((200, 1), u), np.zeros((200, 0))) for u in (1.0, 2.0)}
    sec = F[2.0] - F[1.0]
    assert np.all(sec >= k.J_lo[:, 2] - 1e-12) and np.all(sec <= k.J_hi[:, 2] + 1e-12)
    for u in (1.0, 2.0):  # finite differences of each affine mode lie in the state bounds
        h = 1e-3
        for j in range(2):
            d = (s.step(P + h * np.eye(2)[j], np.full((200, 1), u), np.zeros((200, 0))) - F[u]) / h
            assert np.all(d >= k.J_lo[:, j] - 1e-8) and np.all(d <= k.J_hi[:, j] + 1e-8)
    assert np.array_equal(input_points(b.sets["U"], 5), [[1.0], [2.0]])
    assert input_points(X, 3).shape == (9, 2)


def _reference_dwell_safety(model, ok):
    """The fixed point of the Thm. 4.2 setting written out on (q, p, i)."""
    S = model.successor
    valid, Sc = S >= 0, np.maximum(S, 0)
    m, N = model.n_modes, model.dwell
    W = np.repeat(np.repeat(ok[:, None, None], m, 1), N, 2)
    it = 0
    while True:
        it += 1
        Wn = np.zeros_like(W)
        for p in range(m):
            nxt, base = Sc[:, p], ok & valid[:, p]
            if N > 1:
                Wn[:, p, : N - 1] = base[:, None] & W[nxt, p, 1:]
            switch = np.zeros(len(ok), bool)
            for r in range(m):
                if r != p:
                    switch |= W[nxt, r, 0]
            Wn[:, p, N - 1] = base & (W[nxt, p, N - 1] | switch)
        Wn &= W
        if np.array_equal(Wn, W):
            return W, it
        W = Wn


def test_model_is_a_finite_contract_and_supports_reach():
    from ddma import reach_avoid
    from ddma.core import as_finite
    from ddma.methods.switched_symbolic import _safe_points

    flE = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cE = switched_certificate(E_A, P=E_M)
    S, U = Box([-6.0, -4.0], [6.0, 4.0]), Box([-1.0, -0.6], [1.0, 0.6])
    m = build_switched_model(flE, cE, S, eta=0.05, tau=0.5, dwell=3)
    ctrl = switched_safety_controller(m, S, [U])
    W, it = _reference_dwell_safety(m, _safe_points(m, S, [U]))
    assert np.array_equal(ctrl.winning, W) and ctrl.iterations == it
    T = as_finite(m)
    assert T.n_states == m.n_states and T.n_inputs == m.n_modes
    near = np.linalg.norm(m.points, axis=1) < 1.5
    target = np.repeat(near, m.n_modes * m.dwell)
    r = reach_avoid(m, target)
    assert r.domain[target].all() and r.domain.sum() > target.sum()


def _in(X, B):
    return np.all((X >= B.lo) & (X <= B.hi), axis=-1)


def test_safety_controllers_carry_the_model_status_girard2012():
    fl = [affine_flow(A, B, 0.5) for A in (A1, A2)]
    c = switched_certificate([A1, A2], P=M_BOOST)
    S = Box([1.0, 5.4], [2.0, 6.1])
    for certified, status in ((True, "published"), (False, "new_unproven")):
        m = build_switched_model(fl, c, S, eps=0.05, tau=0.5, flow_error_certified=certified)
        g = switched_safety_controller(m, S).guarantee
        assert g.status == status
        assert "girard2012controller" in {s.key for s in g.sources}
    flE = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cE = switched_certificate(E_A, P=E_M)
    SE = Box([-6.0, -4.0], [6.0, 4.0])
    mE = build_switched_model(flE, cE, SE, eps=1.0, tau=0.5, dwell=4, flow_error_certified=True)
    gE = switched_safety_controller(mE, SE).guarantee
    assert gE.status == "new_unproven" and "NEXT mode" in gE.note


def test_reach_controller_common_closed_loop_girard2012():
    from ddma.methods.switched_symbolic import switched_reach_controller

    fl = [affine_flow(A, B, 0.5) for A in (A1, A2)]
    c = switched_certificate([A1, A2], P=M_BOOST)
    S, T = Box([0.65, 4.95], [1.65, 5.95]), Box([1.1, 5.4], [1.6, 5.9])
    m = build_switched_model(fl, c, S, eps=0.1, tau=0.5, flow_error_certified=True)
    ctrl = switched_reach_controller(m, S, T)
    g = ctrl.guarantee
    assert g.status == "published" and g.claim.specification == "reach_avoid"
    assert "girard2012controller" in {s.key for s in g.sources}
    assert ctrl.n_winning > 0 and np.all(np.isfinite(ctrl.value[ctrl.winning]))
    # the contracted target: every lattice point of value 0 has its eps-ball in T
    tgt = ctrl.winning & (ctrl.value == 0)
    assert np.all(_in(m.points[tgt] - m.eps, T) & _in(m.points[tgt] + m.eps, T))
    rng = np.random.default_rng(3)
    X = rng.uniform(S.lo, S.hi, (2000, 2))
    bound = ctrl.entry_bound(X)
    assert np.array_equal(np.isfinite(bound), ctrl.contains(X))
    X, bound = X[np.isfinite(bound)][:150], bound[np.isfinite(bound)][:150]
    assert len(X) > 50
    steps = np.full(len(X), -1)
    steps[_in(X, T)] = 0
    for k in range(1, int(bound.max()) + 1):
        act = steps < 0
        u = ctrl.reach_input(X[act])[:, 0]
        assert np.all(np.isfinite(u))
        X[act] = np.where((u == 2)[:, None], fl[1](X[act]), fl[0](X[act]))
        assert np.all(_in(X, S))  # never leaves the safe set (Thm. 4.4)
        steps[act & _in(X, T)] = k
    assert np.all(steps >= 0) and np.all(steps <= bound)  # (4.3)
    far = np.array([[3.0, 3.0]])
    assert not ctrl.contains(far)[0] and np.isnan(ctrl.reach_input(far)[0, 0])


def test_reach_controller_dwell_closed_loop_girard2012():
    from ddma.methods.switched_symbolic import switched_reach_controller

    flE = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cE = switched_certificate(E_A, P=E_M)
    S, T = Box([-6.0, -4.0], [6.0, 4.0]), Box([-2.0, -2.0], [2.0, 2.0])
    m = build_switched_model(flE, cE, S, eps=1.0, tau=0.5, dwell=4, flow_error_certified=True)
    ctrl = switched_reach_controller(m, S, T)
    # ddma labels the (x, p, i) transitions by the next mode (GPT10: the current one)
    assert ctrl.n_winning > 0 and ctrl.guarantee.status == "new_unproven"
    rng = np.random.default_rng(4)
    starts = np.flatnonzero(ctrl.winning[:, 0, 0] & (ctrl.value[:, 0, 0] > 3))
    for q in rng.choice(starts, 5, replace=False):
        x = m.points[q] + rng.uniform(-0.1, 0.1, 2)
        mode, i, run = 1, 0, 0
        b = ctrl.entry_bound(x[None], mode, i)[0]
        assert np.isfinite(b)
        n_steps = 0
        while not _in(x, T) and n_steps <= b:
            n_steps += 1
            nxt = ctrl.next_mode(x, mode, i)
            assert nxt in (1, 2)
            if nxt != mode:
                assert i == m.dwell - 1 and run >= m.dwell
                run = 0
            x = flE[nxt - 1](x[None])[0]
            run += 1
            i = 0 if nxt != mode else min(i + 1, m.dwell - 1)
            mode = nxt
            assert _in(x, S)
        assert _in(x, T) and n_steps <= b


def test_switched_reach_in_the_harness():
    from ddma import comparison as cmp
    from ddma.benchmarks import Benchmark, Source, Specification
    from ddma.core import DiscreteTimeSystem, FiniteSet

    Phi = [np.array([[0.7, 0.2], [-0.2, 0.7]]), np.array([[0.75, -0.1], [0.1, 0.75]])]
    off = [np.array([0.3, 0.1]), np.array([-0.2, 0.25])]

    def step(x, u, w):
        two = (u[:, 0] == 2)[:, None]
        return np.where(two, x @ Phi[1].T + off[1], x @ Phi[0].T + off[0])

    X, U = Box([-2.0, -2.0], [2.0, 2.0]), FiniteSet([[1.0], [2.0]])
    b = Benchmark(
        id="test_switched_reach", catalogue_id="T", title="test",
        system=DiscreteTimeSystem(step, X, U), sets={"X": X, "U": U},
        spec=Specification("reach_avoid", {"target": Box([0.4, 0.6], [1.4, 1.6])}),
        tags={"switched", "linear"},
        source=Source("girard2012controller", "test entry, not from the source"),
    )  # fmt: skip
    if not sdp_available():
        pytest.skip("needs CVXPY with an SDP solver")
    r = cmp.run_method("ddma.switched_symbolic.reach", b, cmp.Budget(n_test=500))
    assert r.status == "ok", r.message
    assert r.metrics["winning_fraction"] > 0.1
    assert r.metrics["reach_violation_rate"] == 0.0
    assert r.refuted is None
    # its record (checked here: no quick-comparison entry is a switched reach-avoid task)
    assert r.record is not None and (r.record.full or r.record.reason)
    if r.record.full:
        assert r.record.relations and r.record.methods


@pytest.fixture(scope="module")
def repro2012():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("automatica2012_girard")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_reproduction_girard2012_numbers(repro2012):
    s = repro2012.safety_part(steps=50)
    assert s["C"] == 169744  # printed 169744
    assert s["status"] == "published" and s["loop_related"] and s["loop_inside"]
    r = repro2012.reach_part(n_runs=20)
    assert r["C_rounds"] == 93 and r["E_rounds"] == 65  # printed 94 and 66 iterations
    assert r["reached"] == r["within_bound"] == r["runs"] == 20 and r["left_safe"] == 0
