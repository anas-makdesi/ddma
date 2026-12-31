"""Chaining two abstraction steps (core change 6; docs/getting-started/chaining.md).

``ddma.core.compose`` gives one relation when a same-kind rule applies (R-0003, R-0055), a
chained guarantee when a chain rule for two different kinds applies (R-0054), and refuses
everything else with the reason.
"""

import json
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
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
    table = json.loads(
        (ROOT / "src" / "ddma" / "core" / "relation" / "relation_kinds.json").read_text()
    )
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
    from ddma.core.relation import relations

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


# ------------------------------------------------- the middle system is one system (F-613)
XL, UL = core.Box([-9.0], [9.0]), core.Box([-1.0], [1.0])


def _linear(**kw):
    args = dict(A=[[0.5]], B=[[1.0]], E=[[1.0]], state_space=XL, input_space=UL)
    return core.LinearSystem(**{**args, **kw})


def _self_step(system, kind="simulation"):
    """``system`` related to itself, which is true for every system."""
    left = "abstract" if kind == "alternating_simulation" else "concrete"
    kw = {} if kind == "behaviour_inclusion" else {"witness": core.Identity()}
    if kind == "alternating_simulation":
        kw["interface"] = core.SameInput()
    return _step(system, system, core.Relation(kind, left, core.Equal(), **kw), "itself")


@pytest.mark.parametrize("time", [core.DiscreteTime(), core.ContinuousTime()])
@pytest.mark.parametrize("kind", ["simulation", "alternating_simulation", "behaviour_inclusion"])
def test_two_different_linear_middle_systems_are_refused(kind, time):
    """x+ = 0.5 x + u by itself, then x+ = 2 x + u by itself: a chain would state that the first
    is simulated by the second, but from x = 1 with u = 0 the outputs are 0.5 and 2."""
    slow, fast = _linear(time=time), _linear(A=[[2.0]], time=time)
    move = "step" if isinstance(time, core.DiscreteTime) else "rhs"
    assert getattr(slow, move)([1.0], [0.0]) == 0.5 and getattr(fast, move)([1.0], [0.0]) == 2.0
    for strict in (True, False):
        with pytest.raises(core.ChainError, match=r"differ in: A\b"):
            core.compose(_self_step(slow, kind), _self_step(fast, kind), strict=strict)
    # the same system written down twice is one system
    ch = core.compose(_self_step(slow, kind), _self_step(_linear(time=time), kind))
    assert ch.relation.kind == kind


@pytest.mark.parametrize("name", ["B", "E", "c", "C", "D"])
def test_every_matrix_of_a_linear_system_counts(name):
    """``C`` and ``D`` also under an output map of the user's own, which hides them."""
    own = {"output_map": abs, "output_space": XL} if name in "CD" else {}
    a = _linear(**own)
    b = _linear(**own, **{name: [3.0] if name == "c" else [[3.0]]})
    with pytest.raises(core.ChainError, match=rf"differ in: {name}\b"):
        core.compose(_step(a, a, _sim(), "one"), _step(b, b, _sim(), "two"))
    assert core.compose(_step(a, a, _sim(), "one"), _step(replace(a), a, _sim(), "two")).relation


def test_a_matrix_of_another_shape_counts():
    a, b = _linear(E=None), _linear()
    with pytest.raises(core.ChainError, match=r"differ in: E\b"):
        core.compose(_self_step(a), _self_step(b))


@pytest.mark.parametrize("name", ["M", "A", "B", "E"])
def test_implicit_linear_middle_systems(name):
    def system(**kw):
        args = dict(M=[[1.0]], A=[[0.5]], B=[[1.0]], E=[[1.0]], state_space=XL, input_space=UL)
        return core.LinearDescriptorSystem(**{**args, **kw})

    with pytest.raises(core.ChainError, match=rf"differ in: {name}\b"):
        core.compose(_self_step(system()), _self_step(system(**{name: [[3.0]]})), strict=False)
    core.compose(_self_step(system()), _self_step(system()), strict=False)


@pytest.mark.parametrize("name", ["A", "B", "E", "c", "F", "G", "jumps", "more jumps"])
def test_random_linear_middle_systems(name):
    """Continuous time with Brownian noise and jumps; compared by the signature itself, as no
    rule chains these systems with an exact simulation."""
    from ddma.core.guarantee.abstractions import _differences

    def system(**kw):
        args = dict(A=[[0.5]], B=[[1.0]], E=[[1.0]], F=[[[0.1]]], G=[[0.1]], state_space=XL,
                    input_space=UL, jumps=(core.LinearJump(1.0, [[0.1]]),))  # fmt: skip
        return core.LinearJumpDiffusion(**{**args, **kw})

    jump = core.LinearJump(1.0, [[0.1]], [0.2])
    other = {"c": [3.0], "F": [[[3.0]]], "jumps": (jump,)}.get(name, [[3.0]])
    if name == "more jumps":
        name, other = "jumps", system().jumps * 2
    a, b = system(), system(**{name: other})
    assert _differences(a, b) == (name,) and _differences(a, system()) == ()


def _map(a):
    """x+ = a sin(x) + u, a new function on every call."""
    return lambda x, u, w=None: a * np.sin(x) + u


def _nonlinear(f, **kw):
    return core.DiscreteTimeSystem(f, XL, UL, **kw)


NOISE = core.StochasticSystem(lambda x, u, w, s: x + s, XL, UL, noise=core.GaussianNoise(0, std=1))
NO_INPUT = core.Box(np.zeros(0), np.zeros(0))
MODEL = object()


def _mode(a):
    return core.LinearSystem([[a]], None, XL, NO_INPUT)


#: per kind of system: a builder of the system with the number a in its dynamics, and whether two
#: calls with the same a are recognised as one system (only without functions)
KINDS = {
    "nonlinear": (lambda a: _nonlinear(_map(a)), False),
    "known part": (lambda a: _nonlinear(np.sin, known_part=_map(a)), False),
    "nonlinear, continuous time": (lambda a: core.ContinuousTimeSystem(_map(a), XL, UL), False),
    "random": (
        lambda a: core.StochasticSystem.from_nominal(_nonlinear(_map(a)), NOISE.noise), False),
    "random, continuous time": (
        lambda a: core.JumpDiffusionSystem(_map(a), XL, UL, jumps=(core.LinearJump(1, [[1]]),)),
        False),
    "implicit": (
        lambda a: core.SemiExplicitSystem(_map(a), lambda x, z, u, w: z - u, XL, UL, XL), False),
    "step counter": (lambda a: core.with_step_counter(_linear(A=[[a]]), 3), True),
    "step counter, nonlinear": (
        lambda a: core.with_step_counter(_nonlinear(_map(a)), 3), False),
    "switched": (
        lambda a: core.SwitchedSystem(2, (_mode(a), _mode(1.0)), state_space=XL), True),
    "piecewise": (
        lambda a: core.PiecewiseSystem(1, (XL,), (_linear(A=[[a]]),), state_space=XL), True),
    "data, known part": (
        lambda a: core.DataDrivenSystem(XL, UL, model=MODEL, g_bounds=_map(a)), False),
    "data, features": (
        lambda a: core.DataDrivenSystem(XL, UL, model=MODEL, features=[int(2 * a)]), True),
}  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
def test_two_different_middle_systems_of_every_kind_are_refused(kind):
    from ddma.core.guarantee.abstractions import _differences

    build, recognised = KINDS[kind]
    a, b = build(0.5), build(2.0)
    assert _differences(a, a) == () and _differences(a, b)
    assert (_differences(a, build(0.5)) == ()) is recognised


def test_a_nonlinear_middle_system_is_one_record():
    """The false chain "x+ = sin(x) + u is simulated by x+ = 2 sin(x) + u" is refused; two records
    with one function are one system."""
    f = _map(1.0)
    slow, fast = _nonlinear(f), _nonlinear(_map(2.0))
    for strict in (True, False):
        with pytest.raises(core.ChainError, match="differ in: dynamics"):
            core.compose(_self_step(slow), _self_step(fast), strict=strict)
    assert core.compose(_self_step(slow), _self_step(slow)).relation is not None
    assert core.compose(_self_step(slow), _self_step(_nonlinear(f))).relation is not None
    labelled = _nonlinear(f, state_names=("speed",))
    assert core.compose(_self_step(slow), _self_step(labelled)).relation is not None


def test_a_new_class_of_systems_is_compared_without_declaring_anything():
    @dataclass(frozen=True, eq=False)
    class Delayed(core.DiscreteTimeSystem):
        delay: int = 0

    f = _map(1.0)
    one, two = (Delayed(f, XL, UL, delay=d) for d in (1, 2))
    with pytest.raises(core.ChainError, match="differ in: delay"):
        core.compose(_self_step(one), _self_step(two))
    core.compose(_self_step(one), _self_step(Delayed(f, XL, UL, delay=1)))
    # an attribute set outside the fields counts too
    other = Delayed(f, XL, UL, delay=1)
    object.__setattr__(other, "gain", 3.0)
    with pytest.raises(core.ChainError, match="differ in: gain"):
        core.compose(_self_step(one), _self_step(other))
    with pytest.raises(core.ChainError, match="differ in: class"):
        core.compose(_self_step(one), _self_step(_nonlinear(f)))


def test_unknown_systems_are_known_by_their_name():
    nameless = _sys("")
    core.compose(_self_step(nameless), _self_step(nameless))
    core.compose(_self_step(_sys("plant")), _self_step(_sys("plant")))
    for a, b in ((nameless, _sys("")), (_sys("plant"), _sys("model"))):
        with pytest.raises(core.ChainError, match="differ in: name"):
            core.compose(_self_step(a), _self_step(b))


def test_noise_laws_given_without_an_uncertainty_record_are_told_apart():
    from ddma.core.guarantee.abstractions import _differences

    laws = [core.GaussianNoise(0, std=s) for s in (1.0, 5.0)]
    for part in ("disturbance", "measurement_noise"):
        a, b = (core.UnknownSystem(XL, UL, name="plant", **{part: w}) for w in laws)
        with pytest.raises(core.ChainError, match=f"differ in: {part}"):
            core.compose(_self_step(a), _self_step(b))
    # a bare set is its own support, as before
    a, b = (core.UnknownSystem(XL, UL, name="plant", disturbance=w)
            for w in (UL, core.Uncertainty(core.Box([-1.0], [1.0]))))  # fmt: skip
    assert _differences(a, b) == ()


def test_parts_that_equality_leaves_out_and_values_on_demand():
    from ddma.core.guarantee.abstractions import _differences

    @dataclass(frozen=True)
    class Gain:
        a: float
        b: float = field(default=1.0, compare=False)

        def __call__(self, x, u, w=None):
            return self.a * self.b * x + u

    assert _differences(_nonlinear(Gain(1.0)), _nonlinear(Gain(1.0))) == ()
    assert _differences(_nonlinear(Gain(1.0)), _nonlinear(Gain(1.0, 4.0))) == ("dynamics",)

    @dataclass(frozen=True)
    class Outer:
        inner: Gain

        def __call__(self, x, u, w=None):
            return self.inner(x, u)

    a, b = Outer(Gain(1.0)), Outer(Gain(1.0, 4.0))
    assert _differences(_nonlinear(a), _nonlinear(Outer(Gain(1.0)))) == ()
    assert _differences(_nonlinear(a), _nonlinear(b)) == ("dynamics",)

    class Scaled(Gain):  # no dataclass of its own: == does not see its attribute
        def __init__(self, a, scale):
            super().__init__(a)
            object.__setattr__(self, "scale", scale)

    a, b = _nonlinear(Scaled(1.0, 1.0)), _nonlinear(Scaled(1.0, 2.0))
    assert _differences(a, b) == ("dynamics",)

    class Loop(Gain):  # contains itself: a refusal, not a crash
        def __init__(self):
            super().__init__(1.0)
            object.__setattr__(self, "me", self)

    assert _differences(_nonlinear(Loop()), _nonlinear(Loop())) == ("dynamics",)

    class Cached(core.DiscreteTimeSystem):
        @cached_property
        def table(self):
            return object()

    a, b = Cached(np.sin, XL, UL), Cached(np.sin, XL, UL)
    assert a.table is not None and _differences(a, b) == ()


def test_arrays_of_arrays_give_a_refusal_not_a_crash():
    def system():
        parts = np.empty(2, dtype=object)
        parts[:] = [np.zeros(2), np.ones(3)]
        return core.DataDrivenSystem(XL, UL, model=MODEL, features=parts)

    with pytest.raises(core.ChainError, match="differ in: features"):
        core.compose(_self_step(system()), _self_step(system()))


def test_a_system_class_that_is_no_dataclass():
    from ddma.core.guarantee.abstractions import _differences

    class Plain:
        def __init__(self, gain, hidden=0):
            self.gain, self._hidden, self.state_space = gain, hidden, XL

    assert _differences(Plain(1.0), Plain(1.0)) == ()
    assert _differences(Plain(1.0), Plain(2.0)) == ("gain",)
    assert _differences(Plain(1.0), Plain(1.0, 3)) == ("_hidden",)


def test_finite_systems_without_a_model_are_known_by_their_own_name_only():
    from ddma.core.guarantee.abstractions import _differences

    def system(**kw):
        return core.FiniteTransitionSystem(None, core.IndexSet(2), core.IndexSet(1), **kw)

    assert _differences(system(), system()) == ("name",)  # the default name says nothing
    assert _differences(system(name="mine"), system(name="mine")) == ()
