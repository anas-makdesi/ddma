"""Comparison harness on continuous-time entries: sampling, the simulator track, and the
data-driven growth-bound method (Ajeleye et al. 2023) registered in the harness."""

from dataclasses import replace

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.benchmarks import Benchmark, Box, Source, Specification
from ddma.benchmarks.vehicle_saoud import discretize_2d
from ddma.comparison._core import MethodView, sampled_entry
from ddma.comparison._knowledge import FlowBounds, Knowledge
from ddma.core import ContinuousTimeSystem, is_discrete_time

TAU = 0.5


def _decay(x, u, w):
    return -x + u + w


def _toy() -> Benchmark:
    """dx/dt = -x + u + w on [-10, 10], u in [-5, 5], w in [-0.5, 0.5] (a test entry, not
    from a source; one dimension keeps the growth-bound linear programs few)."""
    X = Box([-10.0], [10.0])
    U = Box([-5.0], [5.0])
    system = ContinuousTimeSystem(_decay, X, U, disturbance=Box([-0.5], [0.5]))
    return Benchmark(
        id="test_ct_decay",
        catalogue_id="T",
        title="test entry",
        system=system,
        sets={"X": X, "U": U},
        spec=Specification("safety", {"safe": X}),
        tags={"continuous_time"},
        source=Source("ajeleye2023datadriven", "test entry, not from the source"),
        setup={"tau": TAU},
    )


def _toy_knowledge(b):
    # the RK4 step of dx/dt = -x + u + w with u, w constant is x+ = r x + (1 - r)(u + w),
    # r = R(-h)^N with R the RK4 stability polynomial (h = tau / 10, N = 10)
    if "sampled" not in b.tags:
        return Knowledge()
    h = TAU / 10
    r = (1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24) ** 10
    J = np.array([[r, 1 - r]])
    return Knowledge(
        signs=np.sign(J).astype(int),
        J_lo=J,
        J_hi=J,
        w_lo=np.array([-0.5 * (1 - r)]),
        w_hi=np.array([0.5 * (1 - r)]),
        flow=FlowBounds(L_x=1.0, L_w=TAU, w_bar=np.array([0.5]), tau=TAU),
        origin="test entry: exact RK4 step",
    )


@pytest.fixture
def toy():
    cmp.register_knowledge("test_ct_decay", _toy_knowledge)
    yield _toy()
    cmp.unregister_knowledge("test_ct_decay")


def test_sampled_entry_replaces_a_continuous_time_system(toy):
    s = sampled_entry(toy)
    assert is_discrete_time(s.system) and s.system.time.period == TAU
    assert "sampled" in s.tags and s.setup["sampled"]["tau"] == TAU
    assert s.id == toy.id and s.spec is toy.spec
    # the budget's period wins over the entry's
    assert sampled_entry(toy, cmp.Budget(options={"tau": 0.25})).system.time.period == 0.25
    # discrete-time entries and entries without a period are unchanged
    lv = benchmarks.get("lotka_volterra_2d")
    assert sampled_entry(lv) is lv
    no_tau = replace(toy, setup={})
    assert sampled_entry(no_tau) is no_tau
    # the context holds the sampled entry, and its data come from the sampled system
    ctx = cmp.Context(toy, cmp.Budget(n_data=20, seed=1))
    X, U, Xn = ctx.data()
    np.testing.assert_allclose(np.abs(Xn - ctx.benchmark.system.step(X, U, 0 * X)), 0, atol=0.3)


def test_vehicle_sampler_is_monotone_lipschitz_and_stays_at_nonnegative_speed():
    b = benchmarks.get("vehicle_ct_saoud")
    s = sampled_entry(b)
    assert "Euler" in s.setup["sampled"]["sampler"]
    sys_ = s.system
    rng = np.random.default_rng(0)
    n = 20_000
    G = b.sets["X_data"]  # the bounded grid domain [0, 70] x [0, 15]
    X = G.sample(rng, n)
    X[: n // 4, 1] = rng.uniform(0, 0.5, n // 4)  # near the jump of the vector field at v = 0
    U = b.sets["U"].sample(rng, n)
    D = rng.uniform(0, 15, (n, 1))
    A = sys_.step(X, U, D)
    assert A[:, 1].min() >= 0
    X2 = np.clip(X + rng.normal(size=X.shape) * 0.05, G.lo, G.hi)
    D2 = np.clip(D + rng.normal(size=D.shape) * 0.5, 0, 15)
    B = sys_.step(X2, U, D2)
    k = cmp.knowledge(s)
    lhs = np.max(np.abs(A - B), axis=1)
    rhs = k.flow.L_x * np.max(np.abs(X - X2), axis=1) + k.flow.L_w * np.abs(D - D2)[:, 0]
    assert np.all(lhs <= rhs + 1e-9)
    # the leader velocity adds tau d to h
    np.testing.assert_allclose(sys_.step(X, U, D + 1)[:, 0] - A[:, 0], TAU, atol=1e-9)
    # signs: h+ down in v and u, v+ up in v and u
    Xp = X.copy()
    Xp[:, 1] += 0.1
    E = sys_.step(Xp, U, D)
    assert np.all(E[:, 0] <= A[:, 0] + 1e-12) and np.all(E[:, 1] >= A[:, 1] - 1e-12)
    # Jacobian bounds hold on random differences (mean-value form)
    Z, Z2 = np.hstack([X, U]), np.hstack([X2, U + rng.normal(size=U.shape) * 30])
    Z2[:, 2] = np.clip(Z2[:, 2], b.sets["U"].lo[0], b.sets["U"].hi[0])
    F, F2 = sys_.step(X, U, D), sys_.step(Z2[:, :2], Z2[:, 2:], D)
    dz = Z2 - Z
    lo = np.minimum(k.J_lo * dz[:, None, :], k.J_hi * dz[:, None, :]).sum(-1)
    hi = np.maximum(k.J_lo * dz[:, None, :], k.J_hi * dz[:, None, :]).sum(-1)
    assert np.all(F2 - F >= lo - 1e-9) and np.all(F2 - F <= hi + 1e-9)
    # the raw continuous-time entry has no knowledge (it is for the sampled model)
    assert cmp.knowledge(b).flow is None
    assert discretize_2d(b.system).time.period == TAU


def test_simulator_track_view():
    s = sampled_entry(benchmarks.get("vehicle_ct_saoud"))
    data = MethodView(s, "data")
    with pytest.raises(AttributeError, match="simulator"):
        _ = data.simulate
    with pytest.raises(AttributeError, match="true system"):
        _ = MethodView(s, "simulator").system
    v = MethodView(s, "simulator", np.random.default_rng(0))
    x = np.array([[10.0, 5.0], [20.0, 0.0]])
    y = v.simulate(x, np.array([0.0]))
    assert y.shape == (2, 2)
    # the disturbance is drawn by the harness: h+ lies in the range of d in [0, 15]
    lo = s.system.step(x, np.zeros((2, 1)), np.zeros((2, 1)))
    hi = s.system.step(x, np.zeros((2, 1)), np.full((2, 1), 15.0))
    assert np.all(y >= lo - 1e-9) and np.all(y <= hi + 1e-9)
    ctx = cmp.MethodContext(cmp.Context(s, cmp.Budget()))
    with pytest.raises(ValueError):
        ctx.rng("simulator-disturbance")
    assert "simulator" in cmp.ACCESS


@pytest.mark.parametrize(
    "name", ["ddma.symbolic.growth_bound", "ddma.symbolic.growth_bound.paper_bias"]
)
def test_growth_bound_method_on_a_sampled_entry(toy, name):
    budget = cmp.Budget(n_data=2_000, cells=40, n_test=5_000, options={"input_cells": 5})
    r = cmp.run_method(name, toy, budget, raise_errors=True)
    assert r.status == "ok" and r.access == "simulator"
    m = r.metrics
    assert m["safe_set_fraction"] > 0.2, m
    assert m["invariance_violation_rate"] == 0 and m["invariance_violation_rate_vertices"] == 0
    assert m.get("invariance_violation_rate_boundary_vertices", 0) == 0
    assert m["disturbance_margin"] > 1
    assert r.refuted is None and r.vacuous is None
    assert m["n_samples"] == 40 * 5 * (3 + 1)
    g = r.guarantee
    assert g.claim == "specification_satisfied" and g.relation == "feedback_refinement"
    assert g.kind == "deterministic"
    # corrected bias: new result R-0027; paper bias: the harness samples random points of the
    # sub-cells, which the source does not cover (its inequality (3) can fail there)
    assert g.unproven
    keys = {c.key for c in g.sources}
    assert {"ajeleye2023datadriven", "reissig2017feedback", "tabuada2009verification"} <= keys
    assert "continuous-time entry sampled with period 0.5" in r.message
    assert r.complexity is not None and r.complexity.unproven


def test_growth_bound_compared_with_data_methods_on_the_same_entry(toy):
    budget = cmp.Budget(n_data=4_000, cells=40, n_test=5_000, options={"input_cells": 5})
    res = cmp.compare(
        [toy], ["ddma.symbolic.growth_bound", "ddma.symbolic.monotone"], budgets=budget
    )
    assert [r.status for r in res.runs] == ["ok", "ok"]
    md = res.to_markdown()
    assert "ddma.symbolic.growth_bound (simulator)" in md
    # the methods are on different information tracks, so they are ranked apart
    groups = {d.group for d in res.dominances()}
    assert any("simulator track" in gr for gr in groups)


def test_growth_bound_not_applicable_without_flow_bounds():
    r = cmp.run_method("ddma.symbolic.growth_bound", "dcdc_boost")
    assert r.status == "not_applicable" and "Lipschitz" in r.message
    r = cmp.run_method("ddma.symbolic.growth_bound", "unicycle_mpc_safe")
    assert r.status == "not_applicable" and "sampling period" in r.message


def test_review_fixes(toy):
    # the feedback refinement relation has no output condition (registry rule)
    from ddma import RectangularPartition
    from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction

    X = RectangularPartition.uniform([0.0], [1.0], np.array([2]))
    a = build_growth_bound_abstraction(
        lambda x, u: 0.5 * x, X, np.array([[0.0]]), [0.1], 0.5, LipschitzBounds(0.5, 0.5), 2
    )
    assert a.relation.output_match is None
    assert a.guarantee.to_dict()["claim"]["relation"] == "feedback_refinement"
    # a context built for another entry is refused
    ctx = cmp.Context(toy, cmp.Budget(n_data=10))
    with pytest.raises(ValueError, match="context"):
        cmp.run_method("ddma.symbolic.monotone", "lotka_volterra_2d", context=ctx)
    # the vehicle knowledge holds for ddma's Euler sampler only
    b = benchmarks.get("vehicle_ct_saoud")
    try:
        cmp.register_sampler("vehicle_ct_saoud", lambda s, tau: s.discretize(tau))
        assert cmp.knowledge(sampled_entry(b)).flow is None
    finally:
        from ddma.comparison import _knowledge

        _knowledge._register_samplers()
    assert cmp.knowledge(sampled_entry(b)).flow is not None
