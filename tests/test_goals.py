"""Which goals carry over from an abstraction to the real system (roadmap MS.3)."""

import sys
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core import Box, Goal, GoalRefused, carry_over, read_hoa
from ddma.core.relation import goals
from ddma.methods.pac_abstraction import build_pac_abstraction
from ddma.methods.symbolic import build_abstraction
from ddma.methods.timed_automata import check
from ddma.synthesis.controllers import generalized_buchi
from ddma.synthesis.ctl import parse_ctl
from ddma.synthesis.ctl_star import parse_ctl_star
from ddma.synthesis.omega import synthesize_omega
from ddma.synthesis.optimal import optimal_control
from ddma.synthesis.pctl import parse_pctl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

X = Box([0.0], [1.0])


def _record(relation, time=None, abstract_time=None):
    """A record with ``relation`` between two systems nothing else is known about."""
    kw = [{} if t is None else {"time": t} for t in (time, abstract_time or time)]
    a, b = (core.UnknownSystem(X, X, name=n, **k) for n, k in zip(("real", "model"), kw))
    g = core.Guarantee(core.RelationHolds(relation), sources=(core.Citation("makdesi2023thesis"),))
    return core.Abstraction(a, b, relation, (g,), core.Method("test"))


def _relation(kind, left=None, **kw):
    k = core.relation_kind(kind)
    kw.setdefault("output_match", core.Equal() if k.output_condition else None)
    return core.Relation(
        kind, left or k.usual_left, witness=core.Identity(), interface=core.SameInput(), **kw
    )


# --------------------------------------------------------------------------------- the table


def test_every_built_in_kind_says_which_goals_it_keeps():
    features = set(core.goal_features())
    for k in core.relation_kinds().values():
        for side in ("concrete", "abstract"):
            kept = k.goals.get(side, {})
            assert set(kept) == set(k.transfers.get(side, ())), k.key
            for transfer, v in kept.items():
                assert v <= features, k.key
                # nothing certain is claimed from a transfer that has a probability in its name
                assert ("every_run" in v) == (
                    transfer in ("control", "verification", "negative")
                ), k.key
    bib = (ROOT / "docs" / "references.bib").read_text()
    for k in core.relation_kinds().values():
        assert all("{" + s.key + "," in bib for s in k.goal_sources)


SAFE = "G !b"
PER_STEP = {"precision": core.Precision(0.0, 0.01)}
#: (relation, goal, transfer, word of the refusal or None when the goal carries over)
CASES = [
    (("simulation",), SAFE, None, None),
    (("simulation",), "G F a", None, None),
    (("simulation",), parse_ctl("AG (AF a)"), None, None),
    (("simulation",), parse_ctl("AG (EF a)"), None, "existence|each run"),
    (("simulation", None, {"two_sided": True}), parse_ctl("AG (EF a)"), None, None),
    (("simulation",), SAFE, "control", "does not transfer 'control'"),
    (("simulation", "abstract"), SAFE, None, "transfers nothing"),
    (("behaviour_inclusion",), "G F a", None, None),
    (("behaviour_inclusion",), parse_ctl("AG a"), None, None),
    (("behaviour_inclusion",), parse_ctl("AG (AF a)"), None, "tree of runs"),
    (("alternating_simulation",), "G F a", None, None),
    (("alternating_simulation", "concrete"), "G F a", "negative", None),
    (("alternating_simulation", "concrete"), "G F a", None, "does not transfer 'control'"),
    (("feedback_refinement",), "G F a", None, None),
    (("upper_alternating_simulation",), SAFE, None, "lower-closed"),
    (("upper_alternating_simulation",), Goal(SAFE, lower_closed=True), None, None),
    (("upper_simulation",), SAFE, None, "lower-closed"),
    (("upper_simulation",), Goal(SAFE, lower_closed=True), None, None),
    (("time_abstract_simulation",), "!t U c", None, None),
    (("time_abstract_simulation",), Goal("F c", within=5), None, "how long the moves take"),
    (("time_abstract_simulation", None, {"two_sided": True}), parse_ctl("EF a"), None, "each run"),
    # random systems: a bound on the probability carries over, the goal itself does not
    (("probabilistic_alternating_simulation",), SAFE, None, None),
    (("probabilistic_alternating_simulation",), "G F a", None, None),
    (("probabilistic_alternating_simulation",), SAFE, "control", "does not transfer 'control'"),
    (("probabilistic_alternating_simulation",), Goal("F c", within=5), None, "how long the moves"),
    (("probabilistic_alternating_simulation",), parse_pctl("P>=0.9 [ F c ]"), None, None),
    (("stochastic_simulation",), SAFE, None, None),
    (("stochastic_simulation",), SAFE, "control", "does not transfer 'control'"),
    (("stochastic_simulation", None, PER_STEP), SAFE, None, "error per step"),
    (("stochastic_simulation", None, PER_STEP), Goal(SAFE, horizon=10), None, None),
    (("stochastic_simulation", None, PER_STEP), parse_pctl("P>=0.9 [ F<=3 c ]"), None, "error"),
    (("moment_simulation",), SAFE, None, "number of moves"),
    (("moment_simulation",), Goal(SAFE, horizon=10), None, None),
    (("pac_alternating_simulation",), SAFE, None, "most states"),
    (("sampled_run_alternating_simulation",), SAFE, None, "most states"),
    (("energy_similarity",), SAFE, None, "single instants"),
    (("energy_abstraction",), SAFE, None, "single instants"),
    (("stochastic_simulation_function",), SAFE, None, None),
    (("stochastic_simulation_function",), SAFE, "verification", "does not transfer"),
    (("simulation_function",), "F c", None, None),
    (("simulation_function",), Goal("F c", within=5), None, "how long the moves take"),
    (
        ("alternating_simulation", None, {"output_match": core.OrderedOutputs([1.0])}),
        SAFE,
        None,
        "lower-closed",
    ),
]


@pytest.mark.parametrize("which, goal, transfer, refusal", CASES)
def test_what_each_kind_carries_and_refuses(which, goal, transfer, refusal):
    kind, left, kw = (*which, None, None)[:3]
    r = _relation(kind, left, **(kw or {}))
    out = carry_over(goal, r, transfer)
    assert bool(out) == (refusal is None), out.describe()
    if refusal is None:
        assert out.sources and not out.reasons
    else:
        assert pytest.raises(GoalRefused, core.require_carry_over, goal, r, transfer).match(refusal)
    assert out.to_dict()["holds"] is out.holds


def test_a_kind_that_says_nothing_about_goals_carries_none():
    base = core.relation_kind("simulation")
    from dataclasses import replace

    from ddma.core.relation import relations

    core.register_relation_kind(replace(base, key="silent_kind", goals={}))
    try:
        out = carry_over(SAFE, _relation("silent_kind"))
        assert not out and "does not state which goals" in out.reasons[0]
        with pytest.raises(ValueError, match="does not transfer"):
            core.register_relation_kind(
                replace(base, key="wrong_kind", goals={"abstract": {"control": {"order"}}})
            )
    finally:
        relations._REGISTRY.pop("silent_kind")


def test_a_new_feature_is_refused_until_a_kind_keeps_it():
    from ddma.core.relation import goals

    core.register_goal_feature(core.GoalFeature("colour", "the colour", "has no colours"))

    class Painted:
        name = "painted"

        def goal_needs(self):
            return {"colour"}

    try:
        assert "has no colours" in carry_over(Painted(), _relation("simulation")).reasons[0]
        with pytest.raises(ValueError, match="already"):
            core.register_goal_feature(core.GoalFeature("colour", "", ""))
    finally:
        goals._FEATURES.pop("colour")
    with pytest.raises(ValueError, match="unknown goal features"):
        Goal(Painted())
    with pytest.raises(TypeError, match="is no goal"):
        Goal(3)
    with pytest.raises(ValueError, match="within"):
        Goal(SAFE, within=0)


# ----------------------------------------------------------------------------- what goals need


def test_what_a_goal_needs():
    def needs(g, **kw):
        return core.goal_needs(g, **kw) - {"order", "any_direction", "every_run"}

    assert needs("safety") == needs("a U b") == set()
    assert needs("G (a -> X b)") == {"steps"}
    assert needs(Goal("F b", within=3, at_all_times=True)) == {"time", "between"}
    assert (
        needs("G !brake", inputs=("brake",))
        == {"inputs"}
        == needs(parse_ctl("AG !brake"), inputs=("brake",))
    )
    with pytest.raises(ValueError, match="does not use the inputs"):
        core.goal_needs("G !a", inputs=("brake",))
    with pytest.raises(TypeError, match="collection"):
        core.goal_needs("G !brake", inputs="brake")
    assert needs(read_hoa(COSAFE)) == {"steps"}
    # a negation swaps "for all runs" and "for some run"
    assert needs(parse_ctl("!(EF b)")) == needs(parse_ctl("AG !b")) == set()
    assert needs(parse_ctl("EF b")) == {"some_run"}
    assert needs(parse_ctl_star("A (G F b)")) == set()
    assert needs(parse_ctl_star("(E F a) -> (A G b)")) == {"all_branches"}
    assert needs(parse_ctl_star("(A F a) <-> (E X b)")) == {"all_branches", "some_run", "steps"}


# ------------------------------------------------------------------------- time, margin, chains


def test_a_time_bound_is_a_number_of_moves_when_both_systems_have_one_period():
    r = _relation("simulation")
    sampled = core.DiscreteTime(0.1)
    out = carry_over(Goal("F a", within=0.3), _record(r, sampled))
    assert out and out.steps == 3  # 0.3 / 0.1 is 2.999... in floating point
    assert carry_over(Goal("F a", within=0.35), _record(r, sampled)).steps == 3
    for rec in (
        r,
        _record(r),
        _record(r, core.DiscreteTime(durations=(0.1, 0.2))),
        _record(r, core.ContinuousTime()),
    ):
        assert "how long the moves take" in carry_over(Goal("F a", within=0.3), rec).describe()


def test_goals_at_all_times():
    goal = Goal("G a", at_all_times=True)
    f = _relation("simulation_function", output_match=core.Distance(),
                  precision=core.Precision(0.5))  # fmt: skip
    assert carry_over(goal, _record(f, core.ContinuousTime()))
    assert "at every step" in carry_over(goal, _record(f, core.DiscreteTime())).describe()
    assert "give the abstraction" in carry_over(goal, f).describe()
    assert "between two moves" in carry_over(goal, _relation("feedback_refinement")).describe()


def test_a_precision_becomes_a_margin():
    eps = dict(output_match=core.Distance(), precision=core.Precision(0.2))
    out = carry_over(SAFE, _relation("simulation", **eps))
    assert out and out.margin.epsilon == 0.2 and "margin" in out.conditions[0]
    # an approximate relation gives no negative answer and no run of the abstraction exactly
    negative = _relation("alternating_simulation", "concrete", **eps)
    assert "equal" in carry_over(SAFE, negative, "negative").reasons[0]
    assert not carry_over(parse_ctl("EF a"), _relation("simulation", two_sided=True, **eps))


def test_a_precision_for_some_steps_carries_only_goals_decided_by_then():
    r = _relation("alternating_simulation", output_match=core.AtStep(core.Distance()),
                  precision=core.Precision(core.PerStep((0.0, 0.1, 0.2))))  # fmt: skip
    assert "for 2 moves only" in carry_over(SAFE, r).describe()
    assert not carry_over(Goal(SAFE, horizon=3), r)
    assert carry_over(Goal(SAFE, horizon=2), r)


def test_equal_outputs_are_read_off_the_output_match():
    # distance 0 in a direction that ignores the second output does not mean equal outputs
    blind = core.Distance(metric=core.QuadraticNorm(np.diag([1.0, 0.0])))
    out = carry_over(SAFE, _relation("simulation", output_match=blind, two_sided=True))
    assert out.margin is not None and "margin" in out.conditions[0]
    assert not carry_over(
        parse_ctl("EF a"), _relation("simulation", output_match=blind, two_sided=True)
    )
    assert carry_over(SAFE, _relation("simulation", output_match=core.Distance())).margin is None
    sets = carry_over(SAFE, _relation("simulation", output_match=core.OutputInclusion()))
    assert sets and "set of real outputs" in sets.conditions[0]


def test_the_negative_answer_relaxes_the_goal():
    goal = Goal("G !b", lower_closed=True)
    r = _relation("upper_alternating_simulation", "concrete", precision=core.Precision(0.5),
                  output_match=core.OrderedOutputs([1.0]))  # fmt: skip
    assert not carry_over(goal, r)  # never answered unless it is asked for
    out = carry_over(goal, r, "negative")
    assert out and "relaxed" in out.conditions[0]
    assert out.describe().startswith("if no controller of the abstraction meets the goal")


def test_what_is_only_declared_is_a_condition():
    out = carry_over(Goal("F a", horizon=3), _relation("feedback_refinement"))
    text = out.describe()
    assert "as declared" in text and "no name in the goal stands for an input" in text
    assert (
        "stands for an input"
        not in carry_over("F a", _relation("feedback_refinement"), inputs=()).describe()
    )
    assert (
        "related to a first state"
        in carry_over("F a", _relation("alternating_simulation")).describe()
    )

    class Loose:  # forgets to say that it is about every run
        def goal_needs(self):
            return {"order"}

    assert not carry_over(Loose(), _relation("moment_simulation"), "control")


def test_no_next_step_in_continuous_time():
    f = _relation("simulation_function", output_match=core.Distance(),
                  precision=core.Precision(0.5))  # fmt: skip
    rec = _record(f, core.ContinuousTime())
    assert carry_over(Goal("F a", within=5), rec).steps is None
    assert "no move is the next one" in carry_over("X a", rec).describe()


def test_an_interface_that_ignores_the_abstract_input_loses_goals_on_inputs():
    r = core.Relation(
        "alternating_simulation", "abstract", core.Equal(), witness=core.Identity(),
        interface=core.StateInputPoints([[0.0]], [0]),
    )  # fmt: skip
    assert carry_over("G !brake", r)
    assert "about inputs" in carry_over("G !brake", r, inputs=("brake",)).describe()


def test_chains_need_every_step_to_keep_the_goal():
    a, b, c = (
        core.UnknownSystem(X, u, name=n)
        for n, u in (("a", X), ("b", core.IndexSet(2)), ("c", core.IndexSet(2)))
    )

    def step(s, t, r):
        g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("makdesi2023thesis"),))
        return core.Abstraction(s, t, r, (g,), core.Method("test"))

    grid = core.Relation(
        "feedback_refinement", "concrete", witness=core.Identity(),
        interface=core.InputPoints([[0.0], [1.0]]),
    )  # fmt: skip
    first = step(a, b, grid)
    second = step(b, c, _relation("alternating_simulation"))
    chain = core.compose(first, second)
    assert chain.relation is None
    out = carry_over("G F a", chain)
    assert out and out.transfer == "control" and "R-0054" in out.results
    assert "how long" in carry_over(Goal("F a", within=1), chain).describe()
    assert "not on inputs" in carry_over("G !brake", chain, inputs=("brake",)).describe()
    assert not carry_over("G F a", chain, "negative")
    kept_apart = core.compose(first, step(b, c, _relation("simulation")), strict=False)
    assert "states no relation" in carry_over(SAFE, kept_apart).describe()


def test_chains_report_the_whole_margin_and_the_sampling_instants():
    near = dict(output_match=core.Distance())
    a, b = (core.UnknownSystem(X, X, name=n, time=core.ContinuousTime()) for n in "ab")
    c = core.UnknownSystem(X, X, name="c", time=core.DiscreteTime(0.5))

    def step(s, t, r):
        g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("makdesi2023thesis"),))
        return core.Abstraction(s, t, r, (g,), core.Method("test"))

    first = step(a, b, _relation("simulation_function", precision=core.Precision(0.1), **near))
    second = step(b, c, _relation("alternating_simulation", precision=core.Precision(0.2), **near))
    out = carry_over(SAFE, core.compose(first, second))
    assert out and out.margin.epsilon == pytest.approx(0.3)
    assert out.time_scope.kind == "sampling_instants" and out.time_scope.period == 0.5


def test_a_chain_that_starts_with_a_bisimulation_carries_goals_of_controllers():
    A = [[0.5]]
    lin = [core.LinearSystem(A, [[1.0]], X, X, name=n) for n in ("a", "b")]
    c = core.UnknownSystem(X, X, name="c")

    def step(s, t, r):
        g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("makdesi2023thesis"),))
        return core.Abstraction(s, t, r, (g,), core.Method("test"))

    chain = core.compose(
        step(lin[0], lin[1], _relation("simulation", two_sided=True)),
        step(lin[1], c, _relation("alternating_simulation")),
    )
    out = carry_over(SAFE, chain)
    assert out and out.transfer == "control"


# --------------------------------------------------------------------------------- train gate


def test_train_gate_order_carries_over_and_minutes_do_not():
    import tcs1994_alur as rail

    crossing = rail.crossing()
    model = crossing.region_automaton().as_abstraction()
    order, minutes = rail.safety(), rail.closing_time()
    assert carry_over(order, model) and check(crossing, order)
    out = carry_over(minutes, model)
    assert not out and "how long the moves take" in out.reasons[0]
    # the same goals as formulas
    assert carry_over("G (approach -> (!in U down))", model, inputs=("approach", "in", "down"))
    assert not carry_over(Goal("G (approach -> F down)", within=5), model)


# ------------------------------------------------------------------- controllers on real systems

#: reach b, after having been in a
COSAFE = (
    'HOA: v1\nStates: 3\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 2 "a" "b"\n--BODY--\n'
    "State: 0\n[!0] 0\n[0] 1\nState: 1\n[!1] 1\n[1] 2\nState: 2\n[t] 2 {0}\n--END--\n"
)
#: infinitely often b; an input proposition is never true twice in a row
RESTING = (
    'HOA: v1\nStates: 2\nStart: 0\nAcceptance: 1 Inf(0)\nAP: 2 "b" "push"\n--BODY--\n'
    "State: 0\n[!0&!1] 0\n[0&!1] 0 {0}\n[!0&1] 1\n[0&1] 1 {0}\n"
    "State: 1\n[!0&!1] 0\n[0&!1] 0 {0}\n--END--\n"
)
INPUTS = np.array([[-1.0], [0.0], [1.0]])
SETS = {"a": Box([0.0], [2.0]), "b": Box([8.0], [10.0])}
W = 0.2


def _real(x, u, rng):
    return 0.95 * x + 0.25 + u + rng.choice([-W, W, rng.uniform(-W, W)])


@pytest.fixture(scope="module")
def growth_bound_model():
    return build_abstraction(
        lambda x, u, w=None: 0.95 * x + 0.25 + u, Box([0.0], [10.0]), INPUTS, [40],
        lambda r, u: 0.95 * r + W,
    )  # fmt: skip


def _accepted_prefix(ctrl, xs, ps):
    s, seen = ctrl.initial_state, [ctrl.initial_state]
    for x, p in zip(xs, ps):
        s = ctrl.next_memory(s, x, p)
        seen.append(s)
    return seen


def test_cosafe_controller_on_a_growth_bound_abstraction(growth_bound_model):
    a = growth_bound_model
    c = synthesize_omega(a, read_hoa(COSAFE), SETS)
    assert c.carries and c.guarantee.claim.specification == "automaton"
    assert {"R-0007"} <= set(c.guarantee.results) and c.no_guarantee == ""
    won = c.winning_cells()
    assert won.sum() > 30
    rc = core.refine(c, a.as_abstraction())
    rng = np.random.default_rng(0)
    for q in np.flatnonzero(won)[::4]:
        lo, hi = a.X.cell_boxes(np.array([q]))
        x0 = rng.uniform(lo[0], hi[0])
        xs, us, mem = rc.closed_loop(x0, _real, 60, rng=rng)
        assert len(us) == 60 and np.all((xs >= 0) & (xs <= 10))
        in_a = np.flatnonzero(xs[:, 0] <= 2.0)
        assert in_a.size and np.any(xs[in_a[0] :, 0] >= 8.0)
        assert mem[-1][1] == 2  # the memory says that the goal is reached
    lost = np.flatnonzero(~won)
    if lost.size:
        assert rc.start(a.X.cell_boxes(lost[:1])[0][0]) is None


def test_goals_on_inputs_through_the_refined_controller(growth_bound_model):
    push = {"push": np.array([True, False, True])}
    c = synthesize_omega(growth_bound_model, read_hoa(RESTING), SETS, push)
    assert c.guarantee is not None and "inputs" in c.carries.needs
    rc = core.refine(c, growth_bound_model.as_abstraction())
    q = int(np.flatnonzero(c.winning_cells())[0])
    x0 = growth_bound_model.X.cell_boxes(np.array([q]))[0][0]
    xs, us, _ = rc.closed_loop(x0, _real, 200, rng=np.random.default_rng(1))
    pushed = np.abs(us[:, 0]) > 0
    assert not np.any(pushed[1:] & pushed[:-1])
    assert np.sum(xs[:, 0] >= 8.0) > 10


def test_patrol_controller_refines_through_cells(growth_bound_model):
    a = growth_bound_model
    c = generalized_buchi(a, [a.cells_inside(S.lo, S.hi) for S in SETS.values()])
    assert c.domain.any() and "R-0007" in c.guarantee.results
    rc = core.refine(c, a.as_abstraction())
    xs, _, _ = rc.closed_loop([5.0], _real, 200, rng=np.random.default_rng(2))
    side = np.where(xs[:, 0] <= 2, -1, np.where(xs[:, 0] >= 8, 1, 0))
    visits = side[side != 0]
    assert np.sum(np.diff(visits) != 0) >= 6  # from one end to the other, again and again


def test_memoryless_controller_refines_through_a_feedback_refinement(growth_bound_model):
    a = growth_bound_model
    c = ddma.safety(a, a.cells_inside([2.0], [8.0]))
    rc = core.refine(c, a.as_abstraction())
    assert rc.static and rc.guarantee.status == a.guarantee.status
    xs, us = rc.closed_loop([5.0], _real, 100, rng=np.random.default_rng(3))
    assert len(us) == 100 and np.all((xs >= 2) & (xs <= 8))
    other = build_abstraction(lambda x, u, w=None: x, X, INPUTS, [2], lambda r, u: r)
    with pytest.raises(ValueError, match="another abstraction"):
        core.refine(c, other.as_abstraction())
    with pytest.raises(ValueError, match="another abstraction"):
        core.refine(synthesize_omega(a, read_hoa(COSAFE), SETS), other.as_abstraction())


def test_ddma_cells_carry_every_goal_as_a_new_result():
    rng = np.random.default_rng(0)
    Px = ddma.RectangularPartition.uniform([0.0], [10.0], [40])
    Pu = ddma.RectangularPartition.uniform([-1.5], [1.5], [12])
    x, u = rng.uniform(0, 10, (20000, 1)), rng.uniform(-1.5, 1.5, (20000, 1))
    noise = rng.uniform(-0.1, 0.1, (20000, 1))
    f = lambda x, u: 0.95 * x + 0.25 + u  # noqa: E731
    m = ddma.PartitionedSimulatingMap.from_data(
        np.hstack([x, u]), f(x, u) + noise, ddma.RectangularPartition.product(Px, Pu), -0.1, 0.1
    )
    a = ddma.SymbolicAbstraction(Px, Pu, m)
    c = synthesize_omega(a, read_hoa(COSAFE), SETS)
    assert c.winning_cells().any()
    assert {"R-0002", "R-0029"} <= set(c.guarantee.results)
    assert c.guarantee.status == "new_unproven"
    rc = core.refine(c, a.as_abstraction())
    q = int(np.flatnonzero(c.winning_cells())[-1])
    x0 = Px.cell_boxes(np.array([q]))[0][0]
    xs, us, mem = rc.closed_loop(
        x0, lambda x, u, r: f(x, u) + r.choice([-0.1, 0.1]), 80, pick="random", rng=rng
    )
    assert len(us) == 80 and mem[-1][1] == 2
    # successors clipped to a box: the real state can leave the cells, so nothing is claimed
    for box in ("assumption", "projection"):
        clipped = ddma.SymbolicAbstraction(Px, Pu, m, **{box: ([0.0], [9.0])})
        d = synthesize_omega(clipped, read_hoa(COSAFE), SETS)
        assert d.guarantee is None and "box" in d.no_guarantee
        with pytest.raises(NotImplementedError):
            core.refine(d, clipped.as_abstraction())
    # a record of another model with the same cells
    twin = ddma.SymbolicAbstraction(Px, Pu, m)
    with pytest.raises(ValueError, match="another abstraction"):
        c.transfer(twin.as_abstraction())
    # labels of the caller are not known to be right for the cells
    names = ("a", "b")
    every = np.ones((Px.n_cells, 2), bool)
    given = synthesize_omega(
        a, read_hoa(COSAFE), SETS, labels=core.CellLabels(names, every, ~every)
    )
    assert given.guarantee is None and given.transfer(a.as_abstraction())[1] is None


# ------------------------------------------------------------------------- refusals of synthesis


def test_synthesis_refuses_a_goal_the_relation_does_not_carry():
    Xp = ddma.RectangularPartition.uniform([0.0], [10.0], [40])
    a = build_pac_abstraction(
        lambda x, u: 0.95 * x + 0.25 + u, Xp, INPUTS, 0.1, 0.01, rng=np.random.default_rng(0)
    )
    with pytest.raises(GoalRefused, match="most states") as e:
        synthesize_omega(a, read_hoa(COSAFE), SETS)
    assert not e.value.answer
    c = synthesize_omega(a, read_hoa(COSAFE), SETS, model_only=True)
    assert c.winning_cells().any() and c.guarantee is None and "model only" in c.no_guarantee


def test_a_model_without_a_relation_gets_no_guarantee():
    X5 = ddma.RectangularPartition.uniform([0.0], [5.0], [5])

    class Line:
        X = X5
        enabled = np.ones((5, 2), bool)

        def successor_cells(self, q, p):
            return np.array([max(q - 1, 0) if p == 0 else min(q + 1, 4)])

    c = synthesize_omega(Line(), read_hoa(COSAFE), {"a": Box([0.0], [1.0]), "b": Box([4.0], [5.0])})
    assert c.winning_cells().all() and c.carries is None and c.guarantee is None
    assert "no relation" in c.no_guarantee


def test_periodic_grid_reads_the_letters_as_it_reads_the_cells():
    turn = build_abstraction(
        lambda x, u, w=None: x + u, Box([0.0], [8.0]), [[1.0]], [16], lambda r, u: r,
        periodic=[0],
    )  # fmt: skip
    c = synthesize_omega(turn, read_hoa(COSAFE), {"a": Box([0.0], [2.0]), "b": Box([4.0], [7.0])})
    assert c.winning_cells().all() and "modulo" in c.guarantee.note
    assert c.valuation([9.0], 0) == {"a"} == c.valuation([1.0], 0)
    rc = core.refine(c, turn.as_abstraction())
    _, _, mem = rc.closed_loop([16.3], lambda x, u, r: x + u, 12)
    assert mem[-1][1] == 2


# ----------------------------------------------------------------------- every solver asks


def test_how_far_a_probability_moves():
    """Error per step: 1 - (1 - delta)^N for N moves (R-0096); for the whole run: delta once."""
    out = carry_over(Goal(SAFE, horizon=10), _relation("stochastic_simulation", **PER_STEP))
    assert out.error == pytest.approx(1 - 0.99**10) and out.to_dict()["error"] == out.error
    assert "with probability at least p, the real system does with at least p - 0.0956" in (
        out.describe()
    )
    whole = _relation(
        "stochastic_simulation_function",
        output_match=core.Distance(),
        precision=core.Precision(0.1, 0.05),
    )
    out = carry_over(SAFE, whole)
    assert out.error == 0.05 and out.margin is whole.precision
    out = carry_over(SAFE, _relation("probabilistic_alternating_simulation"))
    assert out.error == 0.0 and out.margin is None and "R-0096" in out.results
    out = carry_over(Goal(SAFE, horizon=10), _relation("moment_simulation"))
    assert out.error is None and any("11 (epsilon / l)^q" in c for c in out.conditions)


def test_a_goal_with_a_horizon_says_so():
    """Staying safe for ever does not carry over with an error per step, for 10 moves it does."""
    out = carry_over(Goal(SAFE, horizon=10), _relation("stochastic_simulation", **PER_STEP))
    assert "(G !b, on the first 10 moves only)" in out.describe()
    with pytest.raises(ValueError, match="looks further ahead"):
        Goal("X X c", horizon=1)
    assert Goal("X X c", horizon=2)


def test_the_time_limit_counts_when_the_horizon_is_shorter():
    r = _relation("stochastic_simulation", **PER_STEP)
    goal = Goal("F c", within=5, horizon=2)
    assert goals._probability_error(goal, r, None, 5)[0] == pytest.approx(1 - 0.99**5)


def test_a_probability_formula_has_to_hold_surely():
    r = _relation("probabilistic_alternating_simulation")
    out = carry_over(parse_pctl("!P>=0.5 [ X a ]"), r)
    assert any("satisfies the formula surely" in c for c in out.conditions)
    assert not any("surely" in c for c in carry_over(SAFE, r).conditions)


def test_a_model_whose_record_cannot_be_built_is_solved():
    class Broken:
        """States a relation, but building it fails."""

        def __init__(self, a):
            self.a = a

        @property
        def relation(self):
            raise ValueError("no record")

        def as_abstraction(self):
            raise ValueError("no record")

    assert core.ask_carry_over("safety", Broken(None)) is None


def test_a_model_without_a_choice_needs_verification_only():
    """With one input there is nothing to choose, so a plain simulation is enough."""

    class Model:
        relation = _relation("simulation")
        n_inputs = 1

    out = core.ask_carry_over("safety", Model())
    assert out and out.transfer == "verification"
    Model.n_inputs = 2
    with pytest.raises(GoalRefused, match="control"):
        core.ask_carry_over("safety", Model())


def test_a_no_says_that_no_result_is_known():
    with pytest.raises(GoalRefused, match="no result for it, not that the real system misses"):
        core.require_carry_over(SAFE, _relation("pac_alternating_simulation"))


def _solvers(n):
    """The five solvers that work on a grid model with n cells."""
    some = np.arange(n) >= n // 2
    costs = core.FiniteCosts(np.where(some, 0.0, np.inf), np.ones((n, len(INPUTS))))
    return {
        "safety": lambda a, **k: ddma.safety(a, some, **k),
        "reach_avoid": lambda a, **k: ddma.reach_avoid(a, some, **k),
        "safety_horizon": lambda a, **k: ddma.safety_horizon(a, np.tile(some, (4, 1)), **k),
        "generalized_buchi": lambda a, **k: generalized_buchi(a, np.array([some]), **k),
        "optimal_control": lambda a, **k: optimal_control(a, costs, **k),
    }


@pytest.mark.parametrize("name", _solvers(4))
def test_the_usual_solvers_ask(name, growth_bound_model):
    """A model that is right for most states only is refused, and solved on request."""
    solve = _solvers(growth_bound_model.n_states)[name]
    yes = solve(growth_bound_model)
    assert yes.carries and yes.carries.transfer == "control"
    Xp = growth_bound_model.X
    pac = build_pac_abstraction(
        lambda x, u: 0.95 * x + 0.25 + u, Xp, INPUTS, 0.1, 0.01, rng=np.random.default_rng(0)
    )
    with pytest.raises(GoalRefused, match="most states.*model_only=True"):
        solve(pac)
    assert not solve(pac, model_only=True).carries
    assert solve(growth_bound_model, model_only=True).carries
    # a bare table states no relation, so nothing is claimed
    assert solve(core.as_finite(growth_bound_model)).carries is None


def test_the_solvers_of_the_methods_ask():
    """The methods that solve their own table put the same question first."""
    from ddma.core.certificate import invariant_sets
    from ddma.core.finite_model import random_abstraction
    from ddma.core.goal import answers, input_costs
    from ddma.methods import (
        coupling_compensator,
        data_interface,
        guided_abstraction,
        incremental_stability,
        input_sequences,
        late_readings,
        latent_abstraction,
        linear_symbolic,
        memoryless_concretization,
        modular_abstraction,
        networked_control,
        sampled_bisimulation,
        sparse_monotone,
        switched_symbolic,
    )
    from ddma.synthesis import pctl, random_goals

    solvers = [
        answers.answer_finite, random_abstraction._ask_probability, invariant_sets._of_abstraction,
        data_interface.interface_safety_controller,
        incremental_stability.safety_controller, input_sequences.sequence_safety_controller,
        input_sequences.sequence_reach_controller, late_readings._setup,
        latent_abstraction.LatentAbstraction.safety,
        latent_abstraction.LatentAbstraction.reach_avoid,
        linear_symbolic.linear_safety_controller, linear_symbolic.one_step_controller,
        memoryless_concretization.FeedbackAbstraction.safety,
        memoryless_concretization.FeedbackAbstraction.reach_avoid,
        modular_abstraction.ModularAbstraction.safety,
        modular_abstraction.ModularAbstraction.reach_avoid, networked_control._setup,
        sampled_bisimulation.safety_controller, sparse_monotone.SparseAbstraction.safety,
        switched_symbolic.switched_safety_controller, switched_symbolic.switched_reach_controller,
    ]  # fmt: skip
    assert all("ask_carry_over" in f.__code__.co_names for f in solvers)
    random = [
        random_abstraction.probability_bounds, random_goals.automaton_bounds, pctl._model_of,
        coupling_compensator.robust_bounds, guided_abstraction.guided_reach_avoid,
        input_costs.expected_cost_bounds,
    ]  # fmt: skip
    assert all("_ask_probability" in f.__code__.co_names for f in random)


def test_what_a_probability_formula_needs():
    assert parse_pctl("P>=0.9 [ F c ]").goal_needs() == {"order", "any_direction", "probability"}
    assert "steps" in parse_pctl("P>=0.9 [ X c ]").goal_needs()
    assert "steps" in parse_pctl("P>=0.5 [ F P>=0.9 [ F<=3 c ] ]").goal_needs()
