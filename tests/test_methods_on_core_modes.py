"""Switched, piecewise-affine and network methods on the core records (final pass FP-6):
:meth:`ddma.core.SwitchedSystem.from_inputs`, :class:`ddma.core.PiecewiseSystem`, the
benchmark builders, and the two-step records checked against the chain rules (R-0054)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    ChainError,
    HeldInput,
    LinearSystem,
    PiecewiseSystem,
    SwitchedSystem,
    compose,
)
from ddma.core.system.statespace import DiscreteTimeSystem
from ddma.core.system.timedomain import DiscreteTime


def _dt(a, b=0.0):
    return LinearSystem(
        A=[[a]], B=[[1.0]], c=[b], state_space=Box([-10.0], [10.0]),
        input_space=Box([-1.0], [1.0]), time=DiscreteTime(),
    )  # fmt: skip


# ----------------------------------------------------------------------- switched systems


def test_from_inputs_holds_each_input_value():
    base = DiscreteTimeSystem(
        lambda x, u, w: x * u[:, :1] + u[:, 1:], Box([-1.0], [1.0]), Box([0, 0], [2, 2])
    )
    S = SwitchedSystem.from_inputs(base, [[0.5, 0.1], [2.0, -1.0]], names=["slow", "fast"])
    assert S.n_u == 0 and S.modes.names == ("slow", "fast") and S.chosen_by == "control"
    np.testing.assert_array_equal(S.mode_values, [[0.5, 0.1], [2.0, -1.0]])
    x = np.array([[0.2], [-0.4], [1.0]])
    np.testing.assert_array_equal(S.step(x, "fast"), x * 2.0 - 1.0)
    np.testing.assert_array_equal(S.step(x, 0), x * 0.5 + 0.1)
    # one mode per row, also as a column of floats (how an input-point interface passes it)
    np.testing.assert_array_equal(
        S.step(x, np.array([[0.0], [1.0], [0.0]])), [[0.2], [-1.8], [0.6]]
    )
    with pytest.raises(ValueError):
        S.step(x, 0.5)
    assert isinstance(S.mode_system(1).dynamics, HeldInput)
    with pytest.raises(ValueError):
        SwitchedSystem.from_inputs(base, [[1.0]])  # needs n_u = 2 values per mode


def test_dcdc_boost_switched_system_is_the_entry():
    from ddma.benchmarks import dcdc_boost as d

    S = d.switched_system()
    entry = d.benchmark().system
    R = SwitchedSystem.from_inputs(entry, entry.input_space)
    x = np.random.default_rng(1).uniform([1.3, 5.7], [1.7, 5.8], (20, 2))
    for m in (0, 1):
        ref = d.dynamics(x, np.full((20, 1), m + 1.0), None)
        np.testing.assert_allclose(S.rhs(x, m), ref, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(R.rhs(x, m), entry.rhs(x, np.full((20, 1), m + 1.0)))
    assert S.modes.names == ("1", "2") and S.modes.index("2") == 1


@pytest.mark.skipif(
    not __import__("ddma.numerics.certificates", fromlist=["x"]).sdp_available(),
    reason="needs an SDP solver",
)
def test_switched_lattice_model_from_a_core_switched_system():
    """The lattice model built from the core switched system (continuous time, exact affine
    flows) equals the one built from the entry's sampled step maps, and its record takes the
    discretised switched system as the concrete side (modes 0 and 1 as inputs)."""
    from ddma.benchmarks import dcdc_boost as d
    from ddma.methods.switched_symbolic import (
        affine_modes,
        build_switched_model,
        mode_flows,
        switched_certificate,
    )

    S = d.switched_system()
    X = Box([1.3, 5.7], [1.7, 5.8])
    Sd = S.discretize(d.TAU)
    modes = affine_modes(Sd, X)
    from scipy.linalg import expm

    for (Phi, _off), A in zip(modes, (d.A1, d.A2)):
        np.testing.assert_allclose(Phi, expm(A * d.TAU), rtol=1e-6, atol=1e-9)
    c = switched_certificate([Phi for Phi, _ in modes], time="discrete")
    ct = build_switched_model(mode_flows(S, d.TAU), c, X, eps=0.06, max_points=200_000)
    dt = build_switched_model(mode_flows(Sd), c, X, eps=0.06, max_points=200_000)
    assert ct.n_points == dt.n_points
    assert np.mean(ct.successor == dt.successor) > 0.999  # integrator vs exact flow
    rec = dt.as_abstraction(Sd)
    assert rec.concrete is Sd
    np.testing.assert_array_equal(rec.relation.interface.points, [[0.0], [1.0]])
    with pytest.raises(ValueError):
        dt.as_abstraction(S)  # continuous time: pass the sampled record
    with pytest.raises(TypeError):
        mode_flows(d.benchmark().system)


# ----------------------------------------------------------------- piecewise (state-fixed)


def test_piecewise_system_takes_the_mode_of_the_region():
    P = PiecewiseSystem(
        ["left", "right"], (Box([-10.0], [0.0]), Box([0.0], [10.0])), (_dt(0.5), _dt(2.0, 1.0))
    )
    x = np.array([[-2.0], [0.0], [3.0], [20.0]])
    u = np.zeros((4, 1))
    np.testing.assert_array_equal(P.region_of(x), [0, 0, 1, -1])
    # boundary: lowest mode; outside the domain: the state stays (mode Out)
    np.testing.assert_array_equal(P.step(x, u), [[-1.0], [0.0], [7.0], [20.0]])
    assert P.step(np.array([3.0]), np.array([0.5])).shape == (1,)
    assert P.to_dict()["type"] == "piecewise_system"
    with pytest.raises(ValueError):
        PiecewiseSystem(2, (Box([0.0], [1.0]),), (_dt(0.5), _dt(0.5)))


def test_pwa_system_record_in_the_core():
    from ddma.core import summarize_record
    from ddma.methods.pwa_control import PWASystem, control_abstraction

    S = PWASystem.from_grid(
        [np.linspace(0, 2, 3), np.linspace(0, 2, 3)], np.eye(2) * 0.9, np.eye(2), None,
        Box([-0.5, -0.5], [0.5, 0.5]), W=Box([-0.01, -0.01], [0.01, 0.01]),
    )  # fmt: skip
    P = S.to_system()
    assert isinstance(P, PiecewiseSystem) and P.modes == S.modes and P.modes.n == 4
    rng = np.random.default_rng(0)
    X = np.vstack([rng.uniform(-0.5, 2.5, (300, 2)), [[1.0, 1.0], [0.0, 1.0], [2.0, 0.5]]])
    U = rng.uniform(-0.5, 0.5, (len(X), 2))
    W = rng.uniform(-0.01, 0.01, (len(X), 2))
    np.testing.assert_array_equal(P.step(X, U, W), S.step(X, U, W))
    np.testing.assert_array_equal(P.step(X, U), S.step(X, U))
    S1 = PWASystem.from_grid([np.arange(5.0)], np.eye(1), np.eye(1), None, Box([-0.6], [0.6]))
    rec = control_abstraction(S1, 0.01, stuttering=False).as_abstraction()
    assert summarize_record(rec).describe() == "abstraction record (alternating_simulation)"
    assert isinstance(rec.concrete, PiecewiseSystem)
    assert rec.concrete.initial is rec.concrete.state_space


# ------------------------------------------------------------------------------- networks


def test_consensus_network_is_a_core_network_of_the_entry():
    from ddma.benchmarks import consensus_network as c
    from ddma.methods.compositional import LinearSubsystem, interconnect, network

    N = c.network()
    rng = np.random.default_rng(0)
    X, U = rng.normal(size=(30, 9)), rng.normal(size=(30, 9))
    np.testing.assert_array_equal(N.system.rhs(X, U), c.system().rhs(X, U))
    subs = [LinearSubsystem(d["A"], d["B"], d["C1"], d["C2"], d["D"]) for d in c.subsystems()]
    M = -c.laplacian()
    np.testing.assert_allclose(network(subs, M).system.rhs(X, U), interconnect(subs, M).rhs(X, U))
    assert len(network(subs, M).components) == 3


def test_aggregation_refuses_a_declared_network_that_is_not_the_entry():
    import ddma.comparison as cmp
    from ddma import benchmarks
    from ddma.catalogue._knowledge import knowledge
    from ddma.comparison._core import MethodView
    from ddma.methods.compositional_recipe import _declared_network_matches

    b = cmp.sampled_entry(benchmarks.get("consensus_network_zamani"))
    v = MethodView(b, "model", np.random.default_rng(0))
    net = knowledge(v).network
    assert _declared_network_matches(v, net) is None
    wrong = dict(net, coupling=1.01 * np.asarray(net["coupling"]))
    assert "not the entry" in _declared_network_matches(v, wrong)


# ------------------------------------------------------------------ two-step records (R-0054)


def _record(method, entry):
    import ddma.comparison as cmp
    from ddma import benchmarks
    from ddma.comparison._core import Context, _run_method, default_budget

    b = cmp.sampled_entry(benchmarks.get(entry))
    run, out = _run_method(cmp.get_method(method), Context(b, default_budget(b.id)), True)
    assert run.status == "ok", run.message
    return out.record() if callable(out.record) else out.record


def test_aggregation_record_chains_by_rule_b():
    """Projection step (alternating simulation, abstraction on the left) then grid (feedback
    refinement) share one middle record, so compose gives the R-0054 Theorem B transfer."""
    from ddma.core import ChainTransfer

    step1, step2 = _record("ddma.compositional.aggregation.reach", "consensus_network_zamani")
    assert step1.abstract is step2.concrete
    chain = compose(step1, step2)
    assert chain.relation is None and chain.steps == (step1, step2)
    (g,) = chain.guarantees
    assert isinstance(g.claim, ChainTransfer) and "R-0054" in g.results
    # the run's reach-avoid controller stops at the target: covered since R-0057
    assert "R-0057" in g.results and "may stop" in g.claim.conditions
    assert g.status == "new_unproven"
    assert step1.guarantees[0] in g.depends_on and step2.guarantees[0] in g.depends_on


def test_reduced_model_records_do_not_chain():
    """The reduction step is finite-horizon with per-step one-sided ranges and its middle
    record differs from the grid's (step counter, start set, box): the records stay a family
    and compose refuses them (R-0057 covers the chain mathematically; records unchanged)."""
    step1, step2 = _record("ddma.reduced_control.bt.k2", "bas7_control")
    assert (step1.relation.kind, step2.relation.kind) == (
        "alternating_simulation",
        "feedback_refinement",
    )
    with pytest.raises((ChainError, ValueError)):
        compose(step1, step2)


def test_review_fixes_inputs_per_row_mode_values_and_degenerate_domains():
    P = PiecewiseSystem(2, (Box([-10.0], [0.0]), Box([0.0], [10.0])), (_dt(0.5), _dt(2.0)))
    x = np.array([[-2.0], [1.0], [3.0]])
    np.testing.assert_array_equal(P.step(x, np.array([0.1, 0.2, 0.3])), [[-0.9], [2.2], [6.3]])
    d = P.to_dict()
    assert d["mode_rule"] == "first region" and d["domain"] is not None

    from ddma.benchmarks import dcdc_boost as dc
    from ddma.methods.switched_symbolic import affine_modes

    entry = dc.benchmark().system
    S = SwitchedSystem.from_inputs(entry, entry.input_space)
    Sd = S.discretize(dc.TAU)
    np.testing.assert_array_equal(Sd.mode_values, [[1.0], [2.0]])
    assert S.to_dict()["mode_values"] == [[1.0], [2.0]]
    with pytest.raises(ValueError, match="positive widths"):
        affine_modes(Sd, Box([1.3, 5.7], [1.3, 5.8]))
    base = DiscreteTimeSystem(lambda x, u, w: x**2 * u, Box([-1.0], [1.0]), Box([0.0], [2.0]))
    with pytest.raises(ValueError, match="not affine"):
        affine_modes(SwitchedSystem.from_inputs(base, [[1.0]]), Box([0.0], [1.0]))
