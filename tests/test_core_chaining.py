"""Chaining two abstraction steps (core change 6; docs/getting-started/chaining.md).

``ddma.core.compose`` gives one relation when a same-kind rule applies (R-0003, R-0055), a
chained guarantee when a chain rule for two different kinds applies (R-0054), and refuses
everything else with the reason.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ddma import core

ROOT = Path(__file__).resolve().parents[1]
X = core.Box([0.0], [1.0])
U = core.Box([0.0], [1.0])


def _sys(name, inputs=U, output_space=None, time=None):
    kw = {} if time is None else {"time": time}
    return core.UnknownSystem(X, inputs, output_space=output_space, name=name, **kw)


def _step(concrete, abstract, relation, name):
    g = core.Guarantee(core.RelationHolds(relation), sources=(core.Citation("makdesi2023thesis"),))
    return core.Abstraction(concrete, abstract, relation, (g,), core.Method(name))


def _sim(eps=0.0, two_sided=False):
    match = core.Equal() if eps == 0.0 else core.Distance()
    return core.Relation("simulation", "concrete", match, core.Precision(eps),
                         witness=core.Identity(), two_sided=two_sided)  # fmt: skip


def _alt(eps=0.0):
    match = core.Equal() if eps == 0.0 else core.Distance()
    return core.Relation("alternating_simulation", "abstract", match, core.Precision(eps),
                         witness=core.Identity(), interface=core.SameInput())  # fmt: skip


def _frr(interface=None):
    return core.Relation("feedback_refinement", "concrete", witness=core.Identity(),
                         interface=interface)  # fmt: skip


def _sf(eps=0.5):
    return core.Relation("simulation_function", "abstract", core.Distance(), core.Precision(eps),
                         interface=core.SameInput())  # fmt: skip


def _points():
    return core.InputPoints([[0.0], [1.0]])


# ------------------------------------------------------------------ one relation (same kind)


def test_two_simulations_compose_and_precisions_add():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    ch = core.compose(_step(a, b, _sim(0.1, True), "one"), _step(b, c, _sim(0.25, True), "two"))
    r = ch.relation
    assert (r.kind, r.left, r.two_sided) == ("simulation", "concrete", True)
    assert r.precision.epsilon == pytest.approx(0.35)
    g = ch.guarantee
    assert g.sources[0].key == "tabuada2009verification" and "9.1" in g.sources[0].location
    assert g.results == ("R-0055",) and g.status == "published"
    exact = core.compose(_step(a, b, _sim(), "one"), _step(b, c, _sim(two_sided=True), "two"))
    assert exact.relation.precision.exact and not exact.relation.two_sided


def test_two_feedback_refinements_compose():
    c = _sys("c")
    m = _sys("m", inputs=core.IndexSet(2))
    a = _sys("a", inputs=core.IndexSet(2))
    st1 = _step(c, m, _frr(_points()), "grid")
    st2 = _step(m, a, _frr(core.SameInput()), "coarser grid")
    ch = core.compose(st1, st2)
    r = ch.relation
    assert (r.kind, r.left) == ("feedback_refinement", "concrete")
    assert isinstance(r.interface, core.InputPoints)  # SameInput is a unit
    assert ch.guarantee.sources[0].location == "Prop. V.3(b)"
    assert ch.guarantee.results == ("R-0055",)
    assert r.transfers == {"control"}


def test_same_kind_with_failing_side_condition_is_refused():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    other = replace(_sim(0.25), output_match=core.Distance(norm=1))
    with pytest.raises(core.ChainError, match="composition rule of 'simulation' does not apply"):
        core.compose(_step(a, b, _sim(0.1), "one"), _step(b, c, other, "two"))
    kept = core.compose(_step(a, b, _sim(0.1), "one"), _step(b, c, other, "two"), strict=False)
    assert kept.relation is None and len(kept.guarantees) == 2


# ------------------------------------------------------------------ chained guarantees (R-0054)


@pytest.mark.parametrize(
    "inner, outer, rule",
    [
        ("frr", "alt", "feedback_refinement_then_alternating_simulation"),
        ("alt", "frr", "alternating_simulation_then_feedback_refinement"),
        ("sf", "frr", "simulation_function_then_feedback_refinement"),
        ("sf", "alt", "simulation_function_then_alternating_simulation"),
    ],
)
def test_mixed_chains_with_a_rule_record_a_chained_guarantee(inner, outer, rule):
    c = _sys("c")
    m = _sys("m", inputs=core.IndexSet(2)) if inner == "frr" else _sys("m")
    if inner == "sf":  # the simulation function's abstract system is continuous-time
        m = _sys("m", time=core.ContinuousTime())
    a = _sys("a", inputs=core.IndexSet(2))
    rel1 = {"frr": _frr(_points()), "alt": _alt(), "sf": _sf()}[inner]
    if inner == "frr":  # the middle inputs are indices already
        rel2 = {"alt": _alt(), "frr": _frr(core.SameInput())}[outer]
    else:
        rel2 = {"frr": _frr(_points()), "alt": replace(_alt(), interface=_points())}[outer]
    ch = core.compose(_step(c, m, rel1, "inner"), _step(m, a, rel2, "outer"))
    assert ch.relation is None and ch.steps[0].relation is rel1
    (g,) = ch.guarantees
    assert isinstance(g.claim, core.ChainTransfer)
    assert g.claim.rule == rule and g.claim.transfers == ("control",)
    assert "R-0054" in g.claim.conditions and g.results == ("R-0054", "R-0057")
    # controllers that stop (R-0057), with the limit on what holds after the stop
    assert "R-0057" in g.claim.conditions and "after the stop" in g.claim.conditions
    assert g.status == "new_unproven"  # rests on a new result
    assert set(g.depends_on) == set(ch.steps[0].guarantees + ch.steps[1].guarantees)
    if inner == "sf":
        assert "sampling instants" in g.claim.conditions
        assert g.claim.tightening == pytest.approx(0.5)  # the simulation function's precision
    else:
        assert g.claim.tightening == 0.0
    assert g.to_dict()["claim"]["kind"] == "chain_transfer"


# ------------------------------------------------------------------ refused chains


def test_simulation_then_control_needs_a_bisimulation_and_a_deterministic_plant():
    plant = core.DiscreteTimeSystem(lambda x, u: 0.5 * x + 0.5 * u, X, U, name="plant")
    b = _sys("b")
    grid = _step(b, _sys("c", inputs=core.IndexSet(2)), _frr(_points()), "grid")
    alt = _step(b, _sys("c"), _alt(), "alt")
    for outer, rule in ((grid, "simulation_then_feedback_refinement"),
                        (alt, "simulation_then_alternating_simulation")):  # fmt: skip
        ch = core.compose(_step(plant, b, _sim(0.1, True), "reduction"), outer)
        assert ch.relation is None and ch.guarantee.claim.rule == rule
        assert ch.guarantee.status == "new_unproven" and "R-0054" in ch.guarantee.results
        with pytest.raises(core.ChainError, match="must be two-sided"):
            core.compose(_step(plant, b, _sim(0.1), "reduction"), outer)
        with pytest.raises(core.ChainError, match="must be deterministic"):
            core.compose(_step(_sys("a"), b, _sim(0.1, True), "reduction"), outer)
    W = core.Uncertainty(core.Box([0.0], [0.1]))
    noisy = core.DiscreteTimeSystem(lambda x, u: x, X, U, name="plant", disturbance=W)
    with pytest.raises(core.ChainError, match="must be deterministic"):
        core.compose(_step(noisy, b, _sim(0.1, True), "reduction"), alt)


def test_two_simulation_functions_are_refused():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    with pytest.raises(core.ChainError, match="middle input is the outer interface"):
        core.compose(_step(a, b, _sf(), "one"), _step(b, c, _sf(), "two"))


def test_finite_step_then_simulation_function_is_refused():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    with pytest.raises(core.ChainError, match="inputs held over a period"):
        core.compose(_step(a, b, _alt(), "grid"), _step(b, c, _sf(), "reduction"))


def test_control_then_negative_is_refused_by_the_generic_reason():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    lower = replace(_alt(), left="concrete")
    with pytest.raises(core.ChainError, match="no known rule carries"):
        core.compose(_step(a, b, _alt(), "one"), _step(b, c, lower, "two"))


def test_a_step_without_relation_is_refused_unless_not_strict():
    a, b, c = _sys("a"), _sys("b"), _sys("c")
    gs = (core.Guarantee(core.ControlledInvariance()),)
    st1 = core.Abstraction(a, b, None, gs, core.Method("one"))
    st2 = _step(b, c, _alt(), "two")
    with pytest.raises(core.ChainError, match="states no relation"):
        core.compose(st1, st2)
    kept = core.compose(st1, st2, strict=False)
    assert kept.relation is None and kept.guarantees == gs + st2.guarantees
    assert isinstance(core.ChainError("x"), core.RelationError)


# ------------------------------------------------------------------ registry


def test_chain_rules_are_cited_and_shared_with_matlab():
    table = json.loads((ROOT / "src" / "ddma" / "core" / "relation_kinds.json").read_text())
    rules = core.chain_rules()
    assert {r["key"] for r in table["chains"]} == {r.key for r in rules.values()}
    bib = (ROOT / "docs" / "references.bib").read_text()
    page = (ROOT / "docs" / "getting-started" / "chaining.md").read_text()
    for (inner, outer), r in rules.items():
        assert r.sources and r.results and r.conditions
        for s in r.sources:
            assert "{" + s.key + "," in bib, s.key
        assert inner != outer
        assert r.to_dict()["inner"]["kind"] == inner[0]
    assert "R-0054" in page and "R-0055" in page
    for e in table["refused"]:
        assert e["reason"]
        core.relation_kind(e["inner"]["kind"]), core.relation_kind(e["outer"]["kind"])


def test_chain_registry_is_open_but_needs_citations():
    r = next(iter(core.chain_rules().values()))
    with pytest.raises(ValueError, match="already registered"):
        core.register_chain_rule(r)
    tmp = replace(r, key="tmp", inner=("simulation", "concrete"), outer=("simulation", "concrete"))
    with pytest.raises(ValueError, match="citation"):
        core.register_chain_rule(replace(tmp, sources=()))
    with pytest.raises(ValueError, match="transfers"):
        core.register_chain_rule(replace(tmp, transfers=frozenset({"teleport"})))
    with pytest.raises(KeyError):
        core.register_chain_rule(replace(tmp, inner=("no_such_kind", "concrete")))
    from ddma.core import relations

    core.register_chain_rule(tmp)
    try:
        assert core.chain_rule(_sim(), _sim()) is tmp
    finally:
        relations._CHAINS.pop((("simulation", "concrete"), ("simulation", "concrete")))


def test_review_fixes_frr_interfaces_metrics_time_and_messages():
    c = _sys("c")
    m = _sys("m", inputs=core.IndexSet(2))
    a = _sys("a", inputs=core.IndexSet(2))
    st1 = _step(c, m, _frr(_points()), "grid")
    st2 = _step(m, a, _frr(core.InputPoints([[1.0], [0.0]])), "relabel")
    with pytest.raises(core.ChainError, match="feedback_refinement"):
        core.compose(st1, st2)  # two set-valued interfaces: no composition offered
    assert core.compose(st1, st2, strict=False).relation is None
    # a simulation function then an alternating simulation in another norm: refused
    mc = _sys("m", time=core.ContinuousTime())
    other = replace(_alt(0.3), output_match=core.Distance(norm=1))
    with pytest.raises(core.ChainError, match="one output distance"):
        core.compose(_step(_sys("c"), mc, _sf(), "reduction"), _step(mc, _sys("a"), other, "g"))
    ch = core.compose(
        _step(_sys("c"), mc, _sf(), "reduction"), _step(mc, _sys("a"), _alt(0.3), "g")
    )
    assert ch.guarantee.claim.tightening == pytest.approx(0.8)
    # the middle of a simulation-function chain must be continuous-time
    with pytest.raises(core.ChainError, match="continuous-time"):
        core.compose(_step(_sys("c"), _sys("m"), _sf(), "reduction"),
                     _step(_sys("m"), _sys("a"), _alt(), "g"))  # fmt: skip
    # lower abstractions: the message names the real reason
    lower = replace(_alt(), left="concrete")
    with pytest.raises(core.ChainError, match="abstraction on the left only"):
        core.compose(_step(_sys("a"), _sys("b"), lower, "one"),
                     _step(_sys("b"), _sys("c"), lower, "two"))  # fmt: skip
