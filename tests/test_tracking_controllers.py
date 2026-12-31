"""Tests of the tracking controllers of the lattice models (FP-7, F-61; theory register
R-0057, R-0058): reach-avoid, generalized Büchi and automaton goals refined to the concrete
system through the models' alternating simulations, checked by closed-loop simulation with
the disturbances the models allow."""

from __future__ import annotations

import numpy as np
import pytest

from ddma import generalized_buchi, reach_avoid, safety
from ddma.core import (
    BallWitness,
    Box,
    InputPoints,
    TrackingController,
    label_balls,
    tracking_controller,
)
from ddma.core.goal.automata import read_hoa
from ddma.core.relation.relations import RelationError
from ddma.methods.incremental_stability import build_symbolic_model, incremental_certificate
from ddma.methods.linear_symbolic import build_linear_symbolic_model
from ddma.methods.switched_symbolic import affine_flow, build_switched_model, switched_certificate
from ddma.synthesis.omega import synthesize_omega

# Pola-Girard-Tabuada 2008 model: a contracting linear step with an additive disturbance
AD = np.array([[0.5, 0.2], [-0.1, 0.4]])
BD = np.array([[0.3], [0.1]])
DOM = Box([-2.0, -2.0], [2.0, 2.0])
WBOX = Box([-0.02, -0.02], [0.02, 0.02])
TARGET = Box([0.3, -0.3], [1.0, 0.4])
AVOID = Box([-0.6, -0.1], [-0.1, 0.4])


def _step(X, u):
    return np.atleast_2d(X) @ AD.T + np.atleast_1d(u) @ BD.T


@pytest.fixture(scope="module")
def pgt08():
    c = incremental_certificate(AD, AD, BD, BD, time="discrete", P=np.eye(2))
    return build_symbolic_model(
        _step, c, np.linspace(-1, 1, 9)[:, None], DOM, eps=0.12, disturbance=WBOX
    )


def _sets(model, **sets):
    return label_balls(model.relation().witness, sets)


def _run(ctrl, x0, step, rng, n=200):
    """Closed loop until the controller stops; the states visited."""
    xs, _, _ = ctrl.closed_loop(x0, lambda x, u, r: step(x, u, r), n, rng=rng)
    return xs


def test_ball_witness_quadratic_and_inf():
    w = BallWitness(np.array([[0.0, 0.0], [1.0, 0.0]]), 0.5, P=np.diag([4.0, 1.0]))
    assert w.contains([0.24, 0.0], 0) and not w.contains([0.26, 0.0], 0)
    assert list(w.related([0.5, 0.0])) == [] and list(w.related([0.8, 0.1])) == [1]
    assert np.allclose(w.halfwidths([0]), [[0.25, 0.5]])
    v = BallWitness(np.array([[0.0, 0.0]]), 0.1, norm="inf", scale=[2.0, 1.0])
    assert v.contains([0.19, 0.09], 0) and not v.contains([0.21, 0.0], 0)
    assert np.allclose(v.halfwidths(), [[0.2, 0.1]])
    # states that carry more than the point: per_point sub-indices with their own radius
    d = BallWitness(np.zeros((1, 1)), [0.1, 0.3], P=np.eye(1), per_point=2)
    assert list(d.related([0.2])) == [1]
    with pytest.raises(ValueError):
        BallWitness(np.zeros((1, 2)), 0.1, P=-np.eye(2))


def test_label_balls_is_conservative(pgt08):
    lab = _sets(pgt08, t=TARGET)
    h = pgt08.relation().witness.halfwidths()
    inside = lab.mask("t")
    assert inside.any()
    pts = pgt08.points[inside]
    assert np.all(TARGET.contains(pts + h[inside]) & TARGET.contains(pts - h[inside]))
    out = lab.mask("!t")
    lo, hi = pgt08.points[out] - h[out], pgt08.points[out] + h[out]
    assert not np.any(np.all((hi >= TARGET.lo) & (lo <= TARGET.hi), axis=1))


def test_relations_carry_witness_and_interface(pgt08):
    r = pgt08.relation()
    assert isinstance(r.witness, BallWitness) and isinstance(r.interface, InputPoints)
    q = 17
    assert r.witness.contains(pgt08.points[q], q)
    assert np.array_equal(r.interface.concrete_inputs(None, q, 3).points, pgt08.inputs[3:4])


def test_pgt08_reach_avoid_tracking(pgt08):
    lab = _sets(pgt08, t=TARGET, a=AVOID)
    ctrl = reach_avoid(pgt08, lab.mask("t"), ~lab.mask("!a"))
    tr = tracking_controller(pgt08, ctrl)
    g = tr.guarantee
    assert g.claim.specification == "reach_avoid" and g.status == "new_unproven"
    assert {"R-0057", "R-0058"} <= set(g.results)
    rng = np.random.default_rng(0)
    X = rng.uniform(DOM.lo, DOM.hi, (400, 2))
    inside = tr.contains(X)
    assert inside.mean() > 0.3
    for x0 in X[inside][:60]:
        m0 = tr.start(x0)
        bound = ctrl.value[m0[0]]
        xs = _run(tr, x0, lambda x, u, r: _step(x, u)[0] + r.uniform(WBOX.lo, WBOX.hi), rng)
        assert len(xs) - 1 <= bound
        assert np.all(TARGET.contains(xs[-1]))
        assert not np.any(AVOID.contains(xs)) and np.all(DOM.contains(xs))


def test_tracking_reports_a_broken_relation(pgt08):
    lab = _sets(pgt08, t=TARGET)
    tr = tracking_controller(pgt08, reach_avoid(pgt08, lab.mask("t")))
    x0 = np.array([-1.5, 1.5])
    mem = tr.start(x0)
    u, p = tr.choose(x0, mem)
    with pytest.raises(RelationError):
        tr.update(mem, p, x0, _step(x0, u)[0] + 0.5)  # a disturbance far outside the model's


def test_pgt08_generalized_buchi_tracking(pgt08):
    A1, A2 = Box([0.3, -0.3], [1.0, 0.4]), Box([-1.0, -0.4], [-0.3, 0.3])
    lab = _sets(pgt08, g1=A1, g2=A2)
    gb = generalized_buchi(pgt08, np.stack([lab.mask("g1"), lab.mask("g2")]))
    tr = tracking_controller(pgt08, gb)
    assert tr.guarantee.claim.specification == "generalized_buchi"
    rng = np.random.default_rng(1)
    X = rng.uniform(DOM.lo, DOM.hi, (200, 2))
    for x0 in X[tr.contains(X)][:15]:
        xs = _run(tr, x0, lambda x, u, r: _step(x, u)[0] + r.uniform(WBOX.lo, WBOX.hi), rng, 120)
        assert len(xs) == 121  # never stops
        hits1, hits2 = A1.contains(xs), A2.contains(xs)
        assert hits1[60:].any() and hits2[60:].any()  # both visited again late in the run


def test_pgt08_automaton_tracking(pgt08):
    """G !a & GF t1 & GF t2 as a deterministic Büchi automaton, with the automaton updated
    by the letter of the concrete state (R-0058, Theorem 1)."""
    hoa = (
        'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 3 "a" "t1" "t2"\n--BODY--\n'
        "State: 0\n[!0&1] 1\n[!0&!1] 0\n"
        "State: 1\n[!0&2] 0 {0}\n[!0&!2] 1\n--END--\n"
    )
    aut = read_hoa(hoa)
    T1, T2 = Box([0.3, -0.3], [1.0, 0.4]), Box([-1.0, -0.4], [-0.3, 0.3])
    avoid = Box([-1.6, 1.0], [-1.0, 1.6])
    sets = {"a": avoid, "t1": T1, "t2": T2}
    oc = synthesize_omega(pgt08, aut, sets, labels=_sets(pgt08, **sets))
    tr = tracking_controller(pgt08, oc)
    assert tr.guarantee.claim.specification == "automaton"
    rng = np.random.default_rng(2)
    X = rng.uniform(DOM.lo, DOM.hi, (300, 2))
    starts = X[tr.contains(X)]
    assert len(starts) > 0
    for x0 in starts[:10]:
        xs, us, mems = tr.closed_loop(
            x0, lambda x, u, r: _step(x, u)[0] + r.uniform(WBOX.lo, WBOX.hi), 150, rng=rng
        )
        assert len(xs) == 151 and not np.any(avoid.contains(xs))
        acc = [s for (_, s) in mems]
        assert acc[60:].count(0) and acc[60:].count(1)  # the automaton keeps cycling
        assert all(oc.winning[q, s] for q, s in mems)


def test_pt09_reach_tracking_with_disturbance_labels():
    A = np.array([[0.85, -0.25], [0.05, 0.60]])
    B, E = np.diag([0.15, 0.10]), 0.1 * np.eye(2)
    box, W = Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.1, -0.1], [0.1, 0.1])
    m = build_linear_symbolic_model(A, B, E, box, W, box, eta_x=0.05, eta_u=0.025, scale="perron")
    T = Box([-0.5, -0.4], [0.5, 0.4])
    lab = label_balls(m.relation().witness, {"t": T})
    ctrl = reach_avoid(m, lab.mask("t"), ~label_balls(m.relation().witness, {"x": box}).mask("x"))
    tr = tracking_controller(m, ctrl)
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (300, 2))
    inside = tr.contains(X)
    assert inside.mean() > 0.1

    def step(x, u, r):
        return A @ x + B @ u + E @ r.choice([-0.1, 0.1], 2)

    for x0 in X[inside][:40]:
        bound = ctrl.value[tr.start(x0)[0]]
        xs = _run(tr, x0, step, rng)
        assert len(xs) - 1 <= bound and np.all(T.contains(xs[-1]))
        assert np.all(np.abs(xs) <= 1 + 1e-12)


def _gpt10_cases():
    from ddma.benchmarks.dcdc_boost import A1, A2, B

    boost = [affine_flow(A, B, 0.5) for A in (A1, A2)]
    M = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])
    yield (boost, switched_certificate([A1, A2], P=M), 1, 0.1,
           Box([0.65, 4.95], [1.65, 5.95]), Box([1.1, 5.4], [1.6, 5.9]))  # fmt: skip
    E_A = [np.array([[-0.25, 1.0], [-2.0, -0.25]]), np.array([[-0.25, 2.0], [-1.0, -0.25]])]
    E_B = [np.array([-0.25, -2.0]), np.array([0.25, 1.0])]
    flows = [affine_flow(A, b, 0.5) for A, b in zip(E_A, E_B)]
    cert = switched_certificate(E_A, P=[np.diag([2.0, 1.0]), np.diag([1.0, 2.0])])
    yield flows, cert, 4, 1.0, Box([-6.0, -4.0], [6.0, 4.0]), Box([-2.0, -2.0], [2.0, 2.0])


@pytest.mark.parametrize("case", [0, 1], ids=["common", "dwell"])
def test_gpt10_reach_tracking(case):
    flows, c, dwell, eps, S, T = list(_gpt10_cases())[case]
    m = build_switched_model(flows, c, S, eps=eps, tau=0.5, dwell=dwell)
    lab = label_balls(m.relation().witness, {"t": T, "s": S})
    ctrl = reach_avoid(m, lab.mask("t"), ~lab.mask("s"))
    tr = tracking_controller(m, ctrl)
    rng = np.random.default_rng(6)
    X = rng.uniform(S.lo, S.hi, (200, 2))
    starts = X[tr.contains(X)]
    assert len(starts) > 0
    for x0 in starts[:15]:
        bound = ctrl.value[tr.start(x0)[0]]
        xs = _run(tr, x0, lambda x, u, r: flows[int(u[0]) - 1](x[None])[0], rng)
        assert len(xs) - 1 <= bound and np.all(T.contains(xs[-1]))
        assert np.all(S.contains(xs))


def test_safety_tracking_matches_static_set(pgt08):
    lab = _sets(pgt08, s=Box([-1.5, -1.5], [1.5, 1.5]))
    sc = safety(pgt08, lab.mask("s"))
    tr = tracking_controller(pgt08, sc)
    assert tr.guarantee.claim.specification == "safety"
    rng = np.random.default_rng(7)
    X = rng.uniform(-1.5, 1.5, (100, 2))
    for x0 in X[tr.contains(X)][:10]:
        xs = _run(tr, x0, lambda x, u, r: _step(x, u)[0] + r.uniform(WBOX.lo, WBOX.hi), rng, 50)
        assert len(xs) == 51 and np.all(np.abs(xs) <= 1.5)


def test_tracking_needs_a_witness():
    class M:
        def relation(self):
            from ddma.core.relation.relations import Distance, Precision, Relation

            return Relation("alternating_simulation", left="abstract",
                            output_match=Distance(norm="2"), precision=Precision(0.1))  # fmt: skip

    with pytest.raises(ValueError, match="witness"):
        tracking_controller(M(), None)


@pytest.mark.parametrize(
    "method", ["ddma.incremental_stability.reach", "ddma.linear_symbolic.reach"]
)
def test_lattice_reach_in_the_harness(method):
    """The tracking controllers in the comparison's reach-avoid task (a controller with
    memory, one per closed-loop run), on the thermal entry with a reach-avoid goal."""
    import dataclasses

    from ddma import comparison as cmp
    from ddma.benchmarks import Specification, get
    from ddma.numerics.certificates import sdp_available

    if "incremental" in method and not sdp_available():
        pytest.skip("needs CVXPY with an SDP solver")
    b = get("thermal_two_zone")
    X = b.sets["X"]
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    mid, w = (lo + hi) / 2, hi - lo
    spec = Specification(
        "reach_avoid",
        {"target": Box(mid - 0.4 * w, mid + 0.4 * w), "avoid": Box([0.6, -1.0], [1.0, -0.6])},
    )
    rb = dataclasses.replace(b, id="thermal_reach_test", spec=spec)
    r = cmp.run_method(method, rb, cmp.Budget(n_test=500))
    assert r.status == "ok", r.message
    assert r.metrics["winning_fraction"] > 0.5
    assert r.metrics["reach_violation_rate"] == 0.0 and r.refuted is None
    assert r.record is not None and r.record.full


def test_input_propositions_refused_where_the_state_fixes_the_input():
    """GPT10 dwell states apply the mode of the state, not the abstract input, so input
    propositions have no exact labels (R-0058 review, finding 1)."""
    from types import SimpleNamespace

    from ddma.core import StateInputPoints
    from ddma.synthesis.omega import OmegaController

    oc = object.__new__(OmegaController)
    oc.input_labels = {"go": np.array([True, False])}
    oc.automaton = SimpleNamespace(aps=("go", "t"))
    iface = StateInputPoints([[1.0], [2.0]], which=[0, 1], per_point=2)
    with pytest.raises(ValueError, match="input propositions"):
        TrackingController(None, None, iface, oc)
    oc.automaton = SimpleNamespace(aps=("t",))  # no input proposition used: fine
    TrackingController(None, None, iface, oc)
    oc.automaton = SimpleNamespace(aps=("go", "t"))
    TrackingController(None, None, InputPoints([[1.0], [2.0]]), oc)  # input named by p


def test_memory_controller_capability_is_marked():
    from ddma.catalogue import MemoryController
    from ddma.core.controller.refinement import RefinedController

    assert isinstance(object.__new__(TrackingController), MemoryController)
    assert not isinstance(object.__new__(RefinedController), MemoryController)


def test_dwell_record_keeps_the_state_fixed_interface():
    from ddma.core import StateInputPoints

    flows, c, dwell, eps, S, _ = list(_gpt10_cases())[1]
    m = build_switched_model(flows, c, S, eps=eps, tau=0.5, dwell=dwell)
    assert isinstance(m.relation().interface, StateInputPoints)
