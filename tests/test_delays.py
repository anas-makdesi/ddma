"""Distances that forgive small delays: clocks in the output and goals with deadlines."""

import math
import random
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from ddma import core
from ddma.core import (
    Box,
    Goal,
    TimedError,
    TimedFormula,
    TimedOutputs,
    TimeTolerance,
    always,
    carry_over,
    eventually,
    release,
    until,
    with_clock,
)

LATE = TimeTolerance(late=0.3)


# ------------------------------------------------------------------- tolerance and clock


def test_tolerance_compares_decimal_numbers_with_separate_limits():
    assert LATE.allows(5.3, 5.0) and LATE.allows(5.0, 5.0)
    assert not LATE.allows(5.31, 5.0) and not LATE.allows(4.99, 5.0)
    assert TimeTolerance(early=0.1).allows(0.2, 0.3)  # 0.3 - 0.2 > 0.1 in binary numbers
    both = LATE.then(TimeTolerance(0.1, 0.2))
    assert (both.early, both.late, both.width) == (0.1, 0.5, 0.6)
    for bad in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            TimeTolerance(late=bad)


def test_sums_without_a_short_form_are_rounded_to_the_safe_side():
    rng = random.Random(3)
    for _ in range(2000):
        tol = TimeTolerance(rng.random(), rng.random() * 1e-3)
        exact = [Fraction(repr(v)) for v in (tol.early, tol.late)]
        T = rng.uniform(5, 50)
        f, g = always(eventually("a", 1, T)).harder(tol), always("a", 3, T).harder(tol)
        assert Fraction(repr(f.args[1].hi)) <= Fraction(repr(T)) - sum(exact)
        assert Fraction(repr(f.args[1].lo)) >= 1 + sum(exact)
        assert Fraction(repr(g.hi)) >= Fraction(repr(T)) + exact[0]
        assert Fraction(repr(g.lo)) <= 3 - exact[1]


def test_gap_between_parts_with_their_own_clocks():
    """Car 1 leaves a crossing at 10.0 s, car 2 enters at 10.1 s; only car 1 can be late."""
    car1, car2 = TimeTolerance(late=0.2), TimeTolerance()
    need = car1.gap_before(car2)
    assert need == 0.2 and car2.gap_before(car1) == 0
    shifts = [(a, b) for a in np.linspace(0, 0.2, 5) for b in (0.0,)]
    assert any(10.0 + a > 10.1 + b for a, b in shifts)  # without the gap both are inside
    assert all(10.0 + a <= 10.0 + need + b for a, b in shifts)


def _gate(delay=False):
    """A gate that closes in two moves of 2 s (position 0 open, 1 moving, 2 closed). The real one
    ends move k at 2k + s, where s in [0, 0.3] is drawn anew: the state holds the last s."""
    X = Box([0.0, 0.0], [2.0, 0.3]) if delay else Box([0.0], [2.0])
    W = Box([0.0], [0.3]) if delay else None

    def f(x, u, w):
        q = np.clip(x[:, :1] + u, 0, 2)
        return np.hstack([q, w]) if delay else q

    return core.DiscreteTimeSystem(
        f, X, Box([0.0], [1.0]), disturbance=W, n_w=int(delay),
        output_space=Box([0.0], [2.0]), output_map=lambda x: np.asarray(x)[..., :1],
        time=core.DiscreteTime(None if delay else 2.0),
    )  # fmt: skip


class _SamePosition:
    def __init__(self, tolerance=LATE):
        self.tolerance = tolerance

    def contains(self, z, a):  # the real clock is late by exactly the part of its state
        (t, x), (s, q) = z, a
        return bool(x[0] == q[0]) and self.tolerance.allows(t, s) and abs(t - s - x[1]) < 1e-9

    def to_dict(self):
        return {"type": "witness", "name": "same position"}


def _crossing(tolerance=LATE, **kw):
    real = with_clock(_gate(True), lambda x, u, w: round(2.0 + w[0] - x[1], 6))
    model = with_clock(_gate())
    r = core.Relation(
        "alternating_simulation", "abstract", TimedOutputs(core.Equal()),
        core.Precision(TimedError(0.0, tolerance)), _SamePosition(tolerance), core.SameInput(),
    )  # fmt: skip
    r = replace(r, **kw)
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("tabuada2009verification"),))
    return core.Abstraction(real, model, r, (g,), core.Method("test"))


def test_clock_adds_decimal_durations_and_starts_at_zero():
    c = with_clock(_gate(), 2.0)
    z = (0.0, np.array([0.0]))
    assert c.initial.contains(z) and not c.initial.contains((1.0, z[1]))
    late, w = _crossing().concrete, np.array([0.2])
    z1 = late.step((0.0, np.zeros(2)), np.ones(1), w)
    assert late.state_space.contains(z1) and late.output_space.contains(late.output(z1))
    assert not late.state_space.contains((-1.0, z1[1]))
    for _ in range(3):
        z = c.step(z, np.array([1.0]))
    assert z[0] == 6.0 and c.output(z)[1] == 2.0 and c.period == 2.0
    d = core.DiscreteTimeSystem(lambda x, u, w: x, Box([0.0], [1.0]), Box([0.0], [1.0]))
    c, z = with_clock(d, 0.1), (0.0, np.array([0.0]))
    for _ in range(10):
        z = c.step(z, np.array([0.0]))
    assert z[0] == 1.0
    with pytest.raises(ValueError, match="no known period"):
        with_clock(d)
    with pytest.raises(ValueError, match="one move per period"):
        with_clock(_gate(), 3.0)


def test_moves_of_the_late_gate_are_matched_and_the_deadline_holds():
    """The relation is played move by move; the model closes within 4.7 s, the gate within 5."""
    a = _crossing()
    r, rng = a.relation, np.random.default_rng(0)
    answer = carry_over(eventually("closed", 0, 5), a, inputs=())
    assert answer and answer.on_model.specification == eventually("closed", 0, 4.7)
    worst = 0.0
    for _ in range(200):
        z, m, times, labels, model = (0.0, np.zeros(2)), (0.0, np.zeros(1)), [], [], []
        for _ in range(4):
            assert r.witness.contains(z, m)
            assert r.output_match.matches(a.concrete.output(z), a.abstract.output(m), r.precision)
            times.append(z[0])
            model.append(m[0])
            labels.append({"closed"} if z[1][0] == 2 else set())
            w = np.round(rng.choice([0.0, 0.3, rng.uniform(0, 0.3)], size=1), 3)
            z, m = a.concrete.step(z, np.ones(1), w), a.abstract.step(m, np.ones(1))
        assert answer.on_model.specification.holds(model, labels)
        assert eventually("closed", 0, 5).holds(times, labels)
        worst = max(worst, times[2])
    assert worst == 4.3


def test_close_single_moves_do_not_give_close_runs():
    tol, t = TimeTolerance(late=0.1), [core.relation.delays._sum(*[d] * 10) for d in (1.1, 1.0)]
    assert tol.allows(1.1, 1.0) and not tol.allows(*t)


def test_relation_checks():
    _crossing()
    with pytest.raises(core.RelationError, match="go together"):
        _crossing(output_match=core.Distance())
    with pytest.raises(core.RelationError, match="output error of 0"):
        _crossing(precision=core.Precision(TimedError(0.1, LATE)))
    with pytest.raises(core.RelationError, match="error range"):
        _crossing(output_match=TimedOutputs(core.Deviation()))
    with pytest.raises(core.RelationError, match="not known to carry"):
        _crossing(kind="upper_alternating_simulation")
    a = _crossing()
    with pytest.raises(core.RelationError, match="need a clock"):
        core.Abstraction(a.concrete.base, a.abstract.base, a.relation, a.guarantees, a.method)
    with pytest.raises(ValueError, match="one clock"):
        TimedOutputs(TimedOutputs(core.Equal()))
    d = a.to_dict()["relation"]["precision"]["epsilon"]
    assert core.relation.metrics.value_from_dict(d) == a.relation.precision.epsilon
    assert d["time"] == {"type": "time_tolerance", "early": 0.0, "late": 0.3}


def test_chain_adds_limits_and_errors():
    def rel(eps, tol):
        return core.Relation(
            "simulation", "concrete", TimedOutputs(core.Distance()),
            core.Precision(TimedError(eps, tol)), core.Identity(),
        )  # fmt: skip

    match, p = core.relation.relations._composed_precision(
        rel(0.1, LATE), rel(0.2, TimeTolerance(0.1, 0.1))
    )
    assert match == TimedOutputs(core.Distance())
    assert p.epsilon.value == pytest.approx(0.3)
    assert p.epsilon.time == TimeTolerance(0.1, 0.4)
    mixed = replace(rel(0.1, LATE), output_match=core.Distance(), precision=core.Precision(0.1))
    assert core.relation.relations._composed_precision(rel(0.1, LATE), mixed) is None


# ------------------------------------------------------------------------ harder goals


def test_table_of_the_design():
    """At most 0.3 s late, never early: the examples Anas approved."""
    h = LATE
    assert eventually("a", 0, 5).harder(h) == eventually("a", 0, 4.7)
    assert eventually("a", 5).harder(h) == eventually("a", 5)
    asked = always(TimedFormula.of("alarm").implies(eventually("closed", 0, 5)))
    assert asked.harder(h) == always(TimedFormula.of("alarm").implies(eventually("closed", 0, 4.7)))
    assert always("closed", 10, 12).harder(h) == always("closed", 9.7, 12)
    both = TimeTolerance(0.3, 0.3)
    assert "[0,4.4]" in str(asked.harder(both))
    assert eventually("a", 5).harder(both) == eventually("a", 5.3)
    assert always(eventually("a", 2, 9)).harder(both) == always(eventually("a", 2.6, 8.4))
    nested = always(eventually("a", 2, 9, since="start"))
    assert nested.harder(both) == always(eventually("a", 2.3, 8.7, since="start"))
    with pytest.raises(core.DeadlineTooShort):
        eventually("a", 0, 0.2).harder(h)


def _random_goal(rng, depth, timed=True):
    if depth == 0:
        return TimedFormula(rng.choice(("ap", "not")), name=rng.choice("ab"))
    op = rng.choice(("and", "or", "X", "until", "until", "release", "release"))
    args = [_random_goal(rng, depth - 1, timed) for _ in range(1 if op == "X" else 2)]
    if op in ("and", "or", "X"):
        return TimedFormula(op, tuple(args))
    lo = rng.choice((0, 0, rng.randint(1, 30) / 10))
    hi = rng.choice((float("inf"), lo + rng.randint(5, 60) / 10))
    make = until if op == "until" else release
    return make(*args, lo, hi, since=rng.choice(("now", "now", "start")) if timed else "now")


def _shifted(rng, model, tol):
    """Real times within ``tol`` of the model's, not decreasing, equal at the start."""
    out = [0.0]
    for t in model[1:]:
        low, high = max(out[-1], round(t - tol.early, 1)), round(t + tol.late, 1)
        out.append(rng.choice((low, high, round(rng.uniform(low, high), 1))))
    return out


@pytest.mark.parametrize("share, sound", [(1.0, True), (0.5, False)])
def test_harder_goal_on_random_runs(share, sound):
    """R-0237 on random goals and runs; taking off half of the tolerance is not enough."""
    rng, applied, failed = random.Random(1), 0, 0
    for _ in range(12000):
        tol = TimeTolerance(rng.randint(0, 6) / 10, rng.randint(0, 6) / 10)
        goal = _random_goal(rng, rng.randint(1, 3))
        model = [0.0]
        for _ in range(rng.randint(2, 9)):
            model.append(round(model[-1] + rng.randint(1, 20) / 10, 1))
        labels = [{p for p in "ab" if rng.random() < 0.5} for _ in model]
        try:
            harder = goal.harder(TimeTolerance(tol.early * share, tol.late * share))
        except core.DeadlineTooShort:
            continue
        if harder.holds(model, labels):
            applied += 1
            failed += not goal.holds(_shifted(rng, model, tol), labels)
    assert applied > 3000
    assert (failed == 0) == sound


def _endless(f, labels, P, i):
    """Value at move ``i`` of a timed goal on the run that repeats its last label for ever,
    straight from the definition (the times are ``i * P``, given as a fraction)."""
    last = len(labels) - 1
    i = min(i, last)  # from the last label on, every move looks the same
    if f.op in ("true", "false"):
        return f.op == "true"
    if f.name:
        return (f.name in labels[i]) == (f.op == "ap")
    v = [lambda k, a=a: _endless(a, labels, P, k) for a in f.args]
    if f.op == "X":
        return v[0](i + 1)
    if f.op in ("and", "or"):
        return (all if f.op == "and" else any)(g(i) for g in v)
    lo, hi = Fraction(str(f.lo)), f.hi if f.hi == float("inf") else Fraction(str(f.hi))
    end = last + 1 + math.ceil((lo if f.hi == float("inf") else hi) / P)
    inside = [j for j in range(i, i + end + 1) if lo <= (j - i) * P <= hi]
    if f.op == "U":
        return any(v[1](j) and all(v[0](k) for k in range(i, j)) for j in inside)
    return all(v[1](j) or any(v[0](k) for k in range(i, j)) for j in inside)


def test_goal_as_moves_agrees_with_the_times():
    rng = random.Random(2)
    for _ in range(1500):
        goal, P = _random_goal(rng, rng.randint(1, 2), timed=False), rng.choice((0.7, 1.1, 2.0))
        labels = [{p for p in "ab" if rng.random() < 0.5} for _ in range(5)]
        moves = TimedFormula.of(goal.in_moves(P))
        P = Fraction(str(P))
        assert _endless(moves, labels, P, 0) == _endless(goal, labels, P, 0), (str(goal), P)


def test_number_of_moves_is_rounded_the_safe_way():
    """Moves of 2 s, at most 0.3 s late: within 5 s leaves 2 moves, within 4 s only 1."""
    for T, k in ((5, 2), (4, 1)):
        f = eventually("a", 0, T).harder(LATE).in_moves(2.0)
        assert str(f) == "a | X (a | X a)" if k == 2 else str(f) == "a | X a"
        answer = carry_over(Goal("F a", within=T), _crossing(), inputs=())
        assert answer.steps == k and answer.on_model.within == T - 0.3
    assert eventually("a", 0.5, 1.5).in_moves(2.0).op == "false"
    assert always("a", 0.5, 1.5).in_moves(2.0).op == "true"
    with pytest.raises(ValueError, match="needs the clock"):
        always(eventually("a", 0, 5, since="start")).in_moves(2.0)
    with pytest.raises(ValueError, match="max_moves"):
        eventually("a", 0, 5).in_moves(0.01)


def test_negation_and_ltl_operators():
    f = until("a", "b", 1, 2)
    assert ~~f == f and (~f).op == "R" and f.atoms() == {"a", "b"}
    run = ([0, 1, 2, 3], [{"a"}, {"a"}, {"b"}, set()])
    assert f.holds(*run) and not (~f).holds(*run)
    assert TimedFormula.of("a W b").holds(*run) and not TimedFormula.of("a M b").holds(*run)
    assert not f.goal_needs() & {"steps"} and "time" in f.goal_needs()
    assert "time" not in TimedFormula.of("G (a -> F b)").goal_needs()
    with pytest.raises(ValueError):
        f.holds([0, 2, 1, 3], run[1])


# ------------------------------------------------------------------------- carrying over


def test_what_carries_over_with_a_delay():
    a = _crossing()
    order = carry_over("!train U closed", a, inputs=())
    assert order and order.on_model is None and "R-0236" in order.results
    assert "R-0237" not in order.results and any("one clock" in c for c in order.conditions)
    assert order.margin.epsilon.time == LATE
    timed = carry_over(
        always(TimedFormula.of("alarm").implies(eventually("c", 0, 5))), a, inputs=()
    )
    assert timed and {"R-0236", "R-0237"} <= set(timed.results)
    assert "[0,4.7]" in timed.describe() and "[0,4.7]" in timed.to_dict()["on_model"]
    assert "harder goal" in timed.guarantee(a, "closed in time").note
    north, south = (
        TimedFormula.of(f"alarm_{s}").implies(eventually(f"gate_closed_{s}", 0, 1234567.8))
        for s in ("north", "south")
    )
    long = carry_over(always(north & south), a, inputs=())
    note = long.guarantee(a, "both gates").note
    assert note.count("1234567.5") == long.to_dict()["on_model"].count("1234567.5") == 2
    same = carry_over(eventually("c", 0, 5), _crossing(TimeTolerance()), inputs=())
    assert same and same.on_model is None and same.margin is None


@pytest.mark.parametrize("goal, transfer, reason", [
    (Goal("G (alarm -> F closed)", within=5), None, "from which event"),
    (Goal("F closed", within=0.3), None, "no time"),
    (eventually("closed", 0, 0.2), None, "too short"),
    (Goal("F closed", at_all_times=True), None, "nothing about the times between"),
    ("F closed", "negative", "does not transfer 'negative'"),
])  # fmt: skip
def test_refusals(goal, transfer, reason):
    answer = carry_over(goal, _crossing(), transfer, inputs=())
    assert not answer and any(reason in r for r in answer.reasons), answer.reasons


def test_a_bare_relation_is_held_to_the_same_rules_as_an_abstraction():
    timed, goal = core.Precision(TimedError(0.0, LATE)), eventually("c", 0, 5)
    for kind in ("behaviour_inclusion", "simulation_function", "upper_alternating_simulation"):
        r = core.Relation(kind, core.relation_kind(kind).usual_left,
                          TimedOutputs(core.Distance()), timed)  # fmt: skip
        assert "not known to carry" in carry_over(goal, r, inputs=()).reasons[0]
    r = core.Relation("simulation", "concrete", core.Distance(), timed)
    assert "compares no clocks" in carry_over(goal, r, inputs=()).reasons[0]
    good = carry_over(goal, replace(r, output_match=TimedOutputs(core.Distance())), inputs=())
    assert good.transfer == "verification" and "R-0236" not in good.results


def test_sets_that_read_the_clock_are_excluded_in_the_conditions():
    """The model is at 4.0 s after two moves, the late gate at 4.3 s."""
    four = core.TemporalSpecification({"four": Box([3.9, 0.0], [4.1, 2.0])}, "F four")
    answer = carry_over(four, _crossing(), inputs=())
    assert any("not of the clock" in c for c in answer.conditions)
    assert "not of the clock" in answer.guarantee(_crossing(), "at four").note


def test_no_controller_is_never_answered_with_a_delay():
    r = replace(_crossing().relation, left="concrete")
    answer = carry_over("F closed", r, "negative", inputs=())
    assert not answer and any("no controller" in x for x in answer.reasons)
