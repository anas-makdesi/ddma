"""Sampling link and time scope of guarantees (core change 5)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from ddma import benchmarks
from ddma.catalogue import GuaranteeSummary
from ddma.comparison import _core as harness
from ddma.comparison._store import _state_from_json
from ddma.core import (
    Abstraction,
    Box,
    Citation,
    ContinuousTime,
    ContinuousTimeSystem,
    DiscreteTime,
    Guarantee,
    JumpDiffusionSystem,
    Method,
    ReachSetInclusion,
    SampledFrom,
    StaticMap,
    TimeScope,
    link_schemes,
    register_link_scheme,
    register_time_scope,
    time_scope,
    time_scopes,
)
from ddma.core.system import timedomain as td

#: qualifiers printed by TimeScope.describe
CONST = "disturbance held constant over each period"
NUM = "of the numerically integrated model, error not bounded"


def _ct_system():
    return ContinuousTimeSystem(
        lambda x, u, w: -x + u,
        Box([-1.0], [1.0]),
        Box([-0.5], [0.5]),
        name="decay",
    )


def test_sampled_from_checks_its_fields():
    assert set(link_schemes()) >= {"exact", "numerical", "approximation"}
    assert SampledFrom("exact").at_instants
    assert SampledFrom("numerical").at_instants
    assert not SampledFrom("approximation").at_instants
    with pytest.raises(ValueError):
        SampledFrom("rounded")
    with pytest.raises(ValueError):
        SampledFrom("exact", disturbance="sometimes")
    assert SampledFrom("exact", "zoh").to_dict() == {
        "type": "sampled_from",
        "scheme": "exact",
        "method": "zoh",
        "input_hold": "zero_order",
        "disturbance": "constant",
    }


def test_registries_are_open():
    name = register_link_scheme("test_scheme", True, "for this test")
    try:
        assert SampledFrom(name).at_instants
        with pytest.raises(ValueError):
            register_link_scheme(name, False, "again")
    finally:
        td._SCHEMES.pop(name)
    name = register_time_scope("test_scope", "for this test")
    try:
        assert TimeScope(name).describe() == name
        with pytest.raises(ValueError):
            register_time_scope(name, "again")
    finally:
        td._SCOPES.pop(name)
    assert "sampling_instants" in time_scopes()
    with pytest.raises(ValueError):
        TimeScope("sometimes")


def test_link_does_not_change_time_domain_identity():
    """Equality, hash, repr and plain data ignore the link (chaining, run keys, MATLAB)."""
    a = DiscreteTime(0.3, SampledFrom("exact"))
    b = DiscreteTime(0.3)
    assert a == b and hash(a) == hash(b)
    assert repr(a) == repr(b) == "DiscreteTime(period=0.3)"
    assert a.to_dict() == b.to_dict() == {"type": "discrete_time", "period": 0.3}
    assert pickle.loads(pickle.dumps(a)).sampled_from == SampledFrom("exact")


def test_time_scope_of_each_kind_of_time():
    assert time_scope(ContinuousTime()).kind == "all_times"
    assert time_scope("map").kind == "none"
    assert time_scope(StaticMap()).describe() == "no time (static map)"
    s = time_scope(DiscreteTime(0.3, SampledFrom("exact")))
    assert (s.kind, s.period) == ("sampling_instants", 0.3)
    assert (
        s.describe()
        == "at sampling instants (tau = 0.3; disturbance held constant over each period)"
    )
    v = time_scope(DiscreteTime(0.3, SampledFrom("exact", disturbance="varying")))
    assert v.describe() == "at sampling instants (tau = 0.3)"
    assert TimeScope("sampling_instants").describe() == "at sampling instants"
    assert not s.all_times
    n = time_scope(DiscreteTime(0.3, SampledFrom("numerical")))
    assert n.kind == "sampling_instants"
    assert n.describe() == f"at sampling instants (tau = 0.3; {NUM}; {CONST})"
    e = time_scope(DiscreteTime(0.01, SampledFrom("approximation")))
    assert e.kind == "steps"
    assert "not of the continuous-time system" in e.describe()
    plain = time_scope(DiscreteTime(900.0))
    assert plain.kind == "steps" and plain.describe() == "at every step"
    assert time_scope(object()) is None


def test_between_samples_slot():
    g = Guarantee(ReachSetInclusion(), sources=(Citation("liu2021closing", "Prop. 3"),))
    s = TimeScope("sampling_instants", 0.3, SampledFrom("exact"), between_samples=g)
    assert s.all_times
    assert s.describe() == f"at sampling instants (tau = 0.3; {CONST}) and between them"
    assert s.to_dict()["between_samples"]["type"] == "guarantee"


def test_discretize_records_the_link():
    d = _ct_system().discretize(0.25, substeps=4)
    link = d.time.sampled_from
    assert link.scheme == "numerical" and "4 steps" in link.method
    assert link.disturbance == "none"  # the system has no disturbance: no qualifier
    assert time_scope(d).describe() == f"at sampling instants (tau = 0.25; {NUM})"
    assert time_scope(_ct_system()).kind == "all_times"


def test_guarantee_states_its_scope_only_when_set():
    g = Guarantee(ReachSetInclusion(horizon=3), sources=(Citation("x"),))
    assert "time_scope" not in g.to_dict()
    assert not g.describe().endswith("instants (tau = 0.5)")
    s = time_scope(DiscreteTime(0.5, SampledFrom("exact")))
    gs = Guarantee(ReachSetInclusion(horizon=3), sources=(Citation("x"),), time_scope=s)
    assert gs.describe().endswith(
        "at sampling instants (tau = 0.5; disturbance held constant over each period)"
    )
    assert gs.to_dict()["time_scope"]["kind"] == "sampling_instants"
    assert (
        GuaranteeSummary.from_guarantee(gs).time_scope
        == "at sampling instants (tau = 0.5; disturbance held constant over each period)"
    )
    assert GuaranteeSummary.from_guarantee(g).time_scope is None


def test_grid_controllers_take_the_scope_from_the_link():
    """The reach-avoid controllers of grid abstractions state "at sampling instants" through
    the time scope (not a note) when the abstraction's time is linked, and nothing when it
    is discrete time by nature (final pass FP-1)."""
    from types import SimpleNamespace

    from ddma.methods.grid_reach import sampled_scope

    linked = DiscreteTime(0.5, SampledFrom("exact"))
    s = sampled_scope(SimpleNamespace(time=linked))
    assert s.kind == "sampling_instants" and s.period == 0.5
    assert sampled_scope(SimpleNamespace(time=None, concrete=SimpleNamespace(time=linked)))
    assert sampled_scope(SimpleNamespace(time=DiscreteTime(0.5))) is None
    assert sampled_scope(None) is None
    # an unlinked own time does not hide a link on the concrete system or a given time
    unlinked = SimpleNamespace(time=DiscreteTime(0.5), concrete=SimpleNamespace(time=linked))
    assert sampled_scope(unlinked).kind == "sampling_instants"
    assert sampled_scope(linked, None).period == 0.5


def test_sampled_runs_state_the_scope_on_the_controller_guarantee():
    """Grid, flow-bound, multi-layer and aggregation controllers built by the recipes on a
    sampled entry carry the scope in their own guarantee (not only in the harness)."""
    import ddma.comparison as cmp
    from ddma.comparison._core import Context, _run_method, default_budget

    for method, entry in [
        ("ddma.symbolic.bounded_derivatives.reach", "vehicle_reach_course"),
        ("ddma.symbolic.flow_bound", "vehicle_reach_course"),
        ("ddma.multilayer.lazy_reach", "vehicle_reach_course"),
        ("ddma.compositional.aggregation.reach", "consensus_network_zamani"),
    ]:
        b = cmp.sampled_entry(benchmarks.get(entry))
        _, out = _run_method(cmp.get_method(method), Context(b, default_budget(b.id)), True)
        assert out is not None, method
        g = out.result.guarantee
        assert g.time_scope is not None and g.time_scope.kind == "sampling_instants", method


def test_abstraction_reports_the_scope_of_its_concrete_system():
    sampled = _ct_system().discretize(0.5)
    g = Guarantee(ReachSetInclusion(horizon=2), sources=(Citation("x"),))
    a = Abstraction(sampled, sampled, None, (g,), Method("test"))
    assert a.time_scope.kind == "sampling_instants"
    assert f"holds: at sampling instants (tau = 0.5; {NUM})" in a.describe()
    assert a.to_dict()["time_scope"]["period"] == 0.5
    # a discrete-time system by nature: reported, but the plain data stay as before
    plain = DiscreteTime(1.0)
    dt = ContinuousTimeSystem(lambda x, u, w: x, Box([0.0], [1.0]), Box([0.0], [1.0])).discretize(
        1.0
    )
    from dataclasses import replace

    dt = replace(dt, time=plain)
    b = Abstraction(dt, dt, None, (g,), Method("test"))
    assert b.time_scope.kind == "steps"
    assert "time_scope" not in b.to_dict()
    # a scope set on the guarantee wins
    s = TimeScope("all_times", note="from the source")
    c = Abstraction(dt, dt, None, (Guarantee(ReachSetInclusion(), time_scope=s),), Method("t"))
    assert c.time_scope is s and c.to_dict()["time_scope"]["note"] == "from the source"


@pytest.mark.parametrize(
    "entry, scheme",
    [
        ("vehicle_reach_course", "exact"),
        ("vehicle_ct_saoud", "numerical"),
        ("building_bds01", "exact"),
        ("consensus_network_zamani", "exact"),
        ("dcdc_boost", "numerical"),
    ],
)
def test_harness_links_every_sampled_entry(entry, scheme):
    b = harness.sampled_entry(benchmarks.get(entry))
    assert "sampled" in b.tags
    assert b.system.time.sampled_from.scheme == scheme
    assert time_scope(b.system).kind == "sampling_instants"


def test_euler_entries_are_marked_as_approximations():
    for entry in ("lorenz_tac", "lotka_volterra_2d_euler", "acc_force_ifac", "unicycle_mpc_online"):
        t = benchmarks.get(entry).system.time
        assert t.sampled_from.scheme == "approximation", entry
        assert time_scope(t).kind == "steps"


def test_every_continuous_entry_is_sampled_with_a_link():
    for bid in benchmarks.ids():
        b0 = benchmarks.get(bid)
        if not isinstance(getattr(b0.system, "time", None), ContinuousTime):
            continue
        b = harness.sampled_entry(b0)
        if b is b0:  # no period: not run by the harness
            continue
        if isinstance(b0.system, JumpDiffusionSystem) and np.any(getattr(b0.system, "F", 1)):
            # Euler-Maruyama steps (exact sampling needs a linear drift and noise that does not
            # depend on the state), so a guarantee is one about the discrete-time model only
            assert b.system.time.sampled_from.scheme == "approximation", bid
            assert time_scope(b.system).kind == "steps", bid
            continue
        assert time_scope(b.system).kind == "sampling_instants", bid


def test_run_summary_states_the_scope_and_survives_the_store():
    b = harness.sampled_entry(benchmarks.get("vehicle_reach_course"))
    g = GuaranteeSummary("specification_satisfied", sources=(Citation("reissig2017feedback"),))
    scoped = harness._scoped(g, b)
    assert (
        scoped.time_scope
        == "at sampling instants (tau = 0.3; disturbance held constant over each period)"
    )
    assert scoped.describe().endswith(scoped.time_scope)
    # a discrete-time entry by nature: unchanged
    assert harness._scoped(g, benchmarks.get("acc2d_l4dc")) is g
    # no guarantee: unchanged
    none = GuaranteeSummary("none")
    assert harness._scoped(none, b) is none
    run = harness.Run(method="m", benchmark=b.id, task="reach_avoid", status="ok", guarantee=scoped)
    d = run.as_dict()
    assert d["guarantee"]["time_scope"] == scoped.time_scope
    assert _state_from_json(d)["guarantee"].time_scope == scoped.time_scope
    plain = harness.Run(method="m", benchmark="x", task="reach_avoid", status="ok", guarantee=g)
    assert "time_scope" not in plain.as_dict()["guarantee"]


def test_old_pickled_summaries_load_without_a_scope():
    g = GuaranteeSummary("model_containment")
    state = dict(g.__dict__)
    state.pop("time_scope")
    old = object.__new__(GuaranteeSummary)
    old.__dict__.update(state)
    assert pickle.loads(pickle.dumps(old)).time_scope is None
    assert np.isclose(old.confidence, 1.0)


def test_disturbance_qualifier_follows_the_entry():
    with_w = harness.sampled_entry(benchmarks.get("vehicle_reach_course"))
    assert with_w.system.time.sampled_from.disturbance == "constant"
    assert CONST in time_scope(with_w.system).describe()
    no_w = harness.sampled_entry(benchmarks.get("building_bds01"))
    assert no_w.system.time.sampled_from.disturbance == "none"
    assert time_scope(no_w.system).describe() == "at sampling instants (tau = 0.01)"


def test_held_input_system_keeps_the_link():
    from ddma.methods.multilayer import held_input_system

    base = harness.sampled_entry(benchmarks.get("vehicle_reach_course")).system
    held = held_input_system(base, 2)
    assert held.time.period == pytest.approx(0.6)
    assert held.time.sampled_from is base.time.sampled_from
    assert time_scope(held).kind == "sampling_instants"


def test_unlinkable_sampled_system_warns():
    class Plain:
        time = DiscreteTime(0.1)

    with pytest.warns(UserWarning, match="no sampling link"):
        out = harness._with_link(Plain(), 0.1, "exact", "test")
    assert out.time.sampled_from is None
    linked = DiscreteTime(0.1, SampledFrom("exact"))

    class Own:
        time = linked

    assert harness._with_link(Own(), 0.1, "numerical", "test").time is linked
