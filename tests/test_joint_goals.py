"""One goal about several parts, proven from their promises (ddma.synthesis.joint_goals, R-0379)."""

import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    Contract,
    GaussianNoise,
    LinearSystem,
    Polytope,
    Promise,
    StochasticSystem,
    interconnect,
    read_hoa,
)
from ddma.methods.promise_control import control_part
from ddma.methods.random_promise_control import control_random_part
from ddma.synthesis import joint_goals
from ddma.synthesis.joint_goals import check_joint_goal, prove_joint_goal

ROAD, CROSSING = Box([-1.0], [40.0]), Box([10.0], [14.0])
PAST, BEFORE = Box([14.01], [40.0]), Box([-1.0], [9.99])
SETS = {"a": {"A": CROSSING}, "b": {"B": CROSSING}}
NEVER_BOTH = "!(a & b)"


def crossing(a_from=6, b_until=5):
    """A is past the crossing from step ``a_from`` on, B in front of it until step ``b_until``."""
    return {
        "A": Promise.timetable([ROAD] * a_from, then=PAST),
        "B": Promise.timetable([BEFORE] * (b_until + 1), then=ROAD),
    }


def hoa(aps, states, acc, body):
    names = " ".join(f'"{a}"' for a in aps)
    return read_hoa(
        f"HOA: v1\nStates: {states}\nStart: 0\nAcceptance: {acc}\nAP: {len(aps)} {names}\n"
        f"properties: trans-labels explicit-labels trans-acc deterministic\n"
        f"--BODY--\n{body}--END--\n"
    )


def some_day(a):
    return hoa([a], 2, "1 Inf(0)", "State: 0\n[0] 1 {0}\n[!0] 0\nState: 1\n[t] 1 {0}\n")


def again(a):
    return hoa([a], 1, "1 Inf(0)", "State: 0\n[0] 0 {0}\n[!0] 0\n")


def keeps_all(promises, history):
    assert all(promises[n].keeps(H) for n, H in history.items())


# ------------------------------------------------------------------------- promises alone


def test_the_crossing():
    answer = check_joint_goal(crossing(), NEVER_BOTH, SETS)
    assert answer.implied and answer.history is None and not answer.proven
    assert "imply the goal" in answer.in_words()


@pytest.mark.parametrize("a_from, b_until, lost", [(7, 5, 6), (6, 4, 5), (9, 2, 3)])
def test_weak_promises_come_with_a_history(a_from, b_until, lost):
    P = crossing(a_from, b_until)
    answer = check_joint_goal(P, NEVER_BOTH, SETS)
    assert not answer.implied and answer.broken_at == lost
    keeps_all(P, answer.history)
    both = np.hstack([answer.history["A"], answer.history["B"]])
    inside = np.all((both >= 10) & (both <= 14), axis=1)
    assert inside.tolist() == [False] * lost + [True]
    assert f"lost at step {lost}" in answer.in_words()


def test_borders_count():
    """B may stand at 10 exactly, and 10 belongs to the crossing."""
    P = crossing()
    P["B"] = Promise.timetable([Box([0], [10])] * 6, then=ROAD)
    answer = check_joint_goal(P, NEVER_BOTH, SETS)
    assert not answer.implied and answer.history["B"][answer.broken_at, 0] == 10


def test_a_goal_with_memory():
    """In every step B is in front at both ends or A is past at both ends."""
    A = hoa(
        ["past", "front"],
        3,
        "0 t",
        "State: 0\n[0 & 1] 0\n[0 & !1] 1\n[!0 & 1] 2\nState: 1\n[0 & 1] 0\n[0 & !1] 1\n"
        "State: 2\n[0 & 1] 0\n[!0 & 1] 2\n",
    )
    sets = {"past": {"A": PAST}, "front": {"B": BEFORE}}
    late = check_joint_goal(crossing(6, 5), A, sets)
    assert not late.implied and late.broken_at == 6
    assert check_joint_goal(crossing(5, 5), A, sets).implied


def test_histories_that_cannot_go_on_do_not_count():
    """In front at step 0 or 1 follows, because past it from step 2 on there is no way back."""
    P = Promise.timetable([ROAD] * 2, then=PAST).both(Promise.deadline(BEFORE, 5))
    A = hoa(["f"], 3, "0 t", "State: 0\n[0] 2\n[!0] 1\nState: 1\n[0] 2\nState: 2\n[t] 2\n")
    assert P.longest() == np.inf
    assert check_joint_goal({"B": P}, A, {"f": {"B": BEFORE}}).implied
    every = joint_goals._check({"B": P}, A, {"f": {"B": BEFORE}}, endless=False)
    assert not every.implied and every.broken_at == 1


def test_the_size_of_the_numbers_plays_no_role():
    """Two cars at 0 are not 2 m apart, in whatever unit the inequality is written."""
    P = {"A": Box([0], [0]), "B": Box([0], [0])}
    for s in (1.0, 1e-14, 1e14):
        answer = check_joint_goal(P, "far", {"far": Polytope([[s, -s]], [-2 * s])})
        assert not answer.implied and answer.broken_at == 0
    far = check_joint_goal({"A": Box([0], [np.inf])}, "a", {"a": {"A": Box([0], [1e17])}})
    assert far.history["A"][far.broken_at, 0] > 1e17


def test_goals_for_ever():
    """A deadline gives "some day"; "back within" gives "again and again"; a box gives neither."""
    sets = {"through": {"B": PAST}}
    soon = {"A": ROAD, "B": Promise.deadline(PAST, 8)}
    assert check_joint_goal(soon, some_day("through"), sets).implied
    often = {"A": ROAD, "B": Promise.back_within(PAST, 3)}
    assert check_joint_goal(often, again("through"), sets).implied
    answer = check_joint_goal(soon, again("through"), sets)
    assert not answer.implied and answer.broken_at is None
    H, back = answer.history["B"], answer.repeats_from
    assert list(answer.history) == ["B"]  # the goal says nothing about A
    keeps_all(soon, {"B": np.vstack([H, H[back:], H[back:]])})
    assert np.all(H[back:] < 14.01)
    assert "repeated for ever" in answer.in_words()


def test_the_distance_between_two_cars():
    """A leads: tubes of half width 1 around 2 k + 5 and 2 k, so the distance is at least 3."""
    steps = range(8)
    P = {
        "A": Promise.timetable([Box([2 * k + 4], [2 * k + 6]) for k in steps]),
        "B": Promise.timetable([Box([2 * k - 1], [2 * k + 1]) for k in steps]),
    }

    def apart(d):  # x_A - x_B >= d
        return {"apart": Polytope([[-1.0, 1.0]], [-d])}

    assert check_joint_goal(P, "apart", apart(3.0)).implied
    answer = check_joint_goal(P, "apart", apart(3.01))
    assert not answer.implied and answer.broken_at == 0
    keeps_all(P, answer.history)
    assert answer.history["A"][0, 0] - answer.history["B"][0, 0] < 3.01


def test_two_directions_and_boxes_side_by_side():
    P = {"A": Box([0], [1]), "B": Box([5], [6])}
    sets = {
        "ahead": Polytope([[-1.0, 1.0]], [-2.0]),
        "behind": Polytope([[1.0, -1.0]], [-2.0]),
        "home": Box([0, 5], [1, 6]),
        "any": Box([-np.inf, -np.inf], [np.inf, np.inf]),
    }
    assert check_joint_goal(P, "(ahead | behind) & home & any", sets).implied
    P["B"] = Box([0], [6])
    answer = check_joint_goal(P, "ahead | behind", sets)
    v = np.concatenate([answer.history["A"][0], answer.history["B"][0]])
    assert not answer.implied and abs(v[0] - v[1]) < 2


def test_contradicting_sets_are_not_a_counterexample():
    """No value lies in both sets, but interval arithmetic can't see it: not decided."""
    P = {"A": Box([0], [1]), "B": Box([0], [1])}
    sets = {"p": Polytope([[1.0, 1.0]], [0.4]), "q": Polytope([[-1.0, -1.0]], [-0.6])}
    answer = check_joint_goal(P, "!(p & q)", sets)
    assert not answer.implied and answer.history is None
    assert answer.in_words().startswith("Not decided")


def test_against_every_history_of_a_small_world():
    """Random promises and goals on a few values: the same answer as listing all histories."""
    rng = np.random.default_rng(3)
    points = [0.0, 1.0, 2.0]
    answers = set()
    for _ in range(60):

        def table():
            return Promise.timetable(
                [Box([a], [a + rng.integers(0, 2)]) for a in rng.integers(0, 2, 3).astype(float)]
            )

        P = {"A": table(), "B": table()}
        sets = {
            "p": {"A": Box([0], [0])} if rng.random() < 0.5 else {"B": Box([1], [2])},
            "q": {"A": Box([1], [2]), "B": Box([0], [1])},
        }
        goal = ["!(p & q)", "p | q", "p -> q", "q"][rng.integers(4)]
        rule = {
            "!(p & q)": lambda p, q: not (p and q),
            "p | q": lambda p, q: p or q,
            "p -> q": lambda p, q: q or not p,
            "q": lambda p, q: q,
        }[goal]

        def holds(name, v, sets=sets):
            return all(B.lo[0] <= v[n] <= B.hi[0] for n, B in sets[name].items())

        # halves too: the boxes have whole ends, so these values show every case
        fine = points + [0.5, 1.5]
        want = True
        for k in range(4):
            for a, b in itertools.product(fine, repeat=2):
                now = {"A": a, "B": b}
                allowed = all(
                    P[n].guards_at(min(k, 2))[0][0].contains(np.array([[now[n]]]))[0] for n in P
                )
                want &= not allowed or rule(holds("p", now), holds("q", now))
        got = check_joint_goal(P, goal, sets)
        assert got.implied == want
        if not want:
            keeps_all(P, got.history)
        answers.add(want)
    assert answers == {True, False}


def test_many_cars():
    """At most one of eight cars inside, each with a time slot of its own."""
    P, sets = {}, {}
    for i in range(8):
        before, past = [BEFORE] * (2 * i + 1), PAST
        P[f"c{i}"] = Promise.timetable([*before, ROAD], then=past)
        sets[f"in{i}"] = {f"c{i}": CROSSING}
    pairs = " & ".join(f"!(in{i} & in{j})" for i, j in itertools.combinations(range(8), 2))
    assert check_joint_goal(P, pairs, sets).implied
    P["c3"] = Promise.timetable([BEFORE] * 5, then=ROAD)
    assert not check_joint_goal(P, pairs, sets).implied


def test_seventeen_cars():
    P = {f"c{i}": Promise.timetable([BEFORE] * i + [ROAD], then=PAST) for i in range(17)}
    sets = {f"in{i}": {f"c{i}": CROSSING} for i in range(17)}
    goal = " & ".join(f"!(in{i} & in{i + 1})" for i in range(16))
    assert check_joint_goal(P, goal, sets).implied


def test_too_many_cases(monkeypatch):
    monkeypatch.setattr(joint_goals, "MAX_CASES", 3)
    answer = check_joint_goal(crossing(), NEVER_BOTH, SETS)
    assert not answer.implied and "cases" in answer.reason


def test_refusals():
    P = crossing()
    with pytest.raises(ValueError, match="without a set"):
        check_joint_goal(P, NEVER_BOTH, {"a": {"A": CROSSING}})
    with pytest.raises(ValueError, match="unknown part"):
        check_joint_goal(P, "a", {"a": {"C": CROSSING}})
    with pytest.raises(ValueError, match="dimension 1"):
        check_joint_goal(P, "a", {"a": {"A": Box([0, 0], [1, 1])}})
    with pytest.raises(ValueError, match="no temporal operators"):
        check_joint_goal(P, "G !a", SETS)
    with pytest.raises(ValueError, match="everything would follow"):
        short = Promise((((ROAD, 1),), ()))
        check_joint_goal({"A": short, "B": ROAD}, NEVER_BOTH, SETS)
    with pytest.raises(ValueError, match="nothing about any part"):
        check_joint_goal(P, "far", {"far": Polytope([[0.0, 0.0]], [1.0])})
    with pytest.raises(ValueError, match="no history meets"):
        check_joint_goal(P, "a & !a", SETS)
    with pytest.raises(TypeError, match="implied"):
        bool(check_joint_goal(P, NEVER_BOTH, SETS))


# ------------------------------------------------------------------------- the network


def car(start):
    return LinearSystem(
        np.eye(1),
        np.eye(1),
        E=np.eye(1),
        state_space=ROAD,
        input_space=Box([-0.1], [3.0]),
        disturbance=Box([-0.05], [0.05]),
        initial=Box([start], [start + 0.05]),
    )


def two_cars(P):
    inputs = [[-0.1], [0.0], [1.0], [1.8], [2.0], [3.0]]
    contracts = [Contract(P[n], disturbances=Box([-0.05], [0.05])) for n in "AB"]
    loops = [
        control_part(car(s), c, 410, inputs).closed_loop() for s, c in zip((4.0, 0.0), contracts)
    ]
    return interconnect(loops, names="AB", contracts=contracts)


def test_the_crossing_is_proven_for_the_real_cars():
    P = crossing()
    net = two_cars(P)
    answer = prove_joint_goal(net, NEVER_BOTH, SETS)
    assert answer.proven and answer.report.proven
    g = answer.guarantee
    assert g.status == "published" and g.claim.parts == ("A", "B")
    assert g.depends_on == (answer.report.guarantee,)
    assert g.to_dict()["claim"]["kind"] == "joint_goal_kept"
    assert "goal holds in the network" in answer.in_words()
    # simulated: never both inside
    rng = np.random.default_rng(0)
    x = np.array([[4.0, *net.components[0].controller.initial, 0.0]
                  + list(net.components[1].controller.initial)])  # fmt: skip
    for _ in range(12):
        assert not (10 <= x[0, 0] <= 14 and 10 <= x[0, 3] <= 14)
        x = net.system.step(x, np.zeros((1, 0)), rng.uniform(-0.05, 0.05, (1, 2)))
    assert x[0, 0] > 14


def test_no_guarantee_without_kept_promises():
    P = crossing(2, 5)  # A can't be past 14 m at step 2: 4 + 2 * 3.05 = 10.1
    inputs = [[3.0]]
    contracts = [Contract(P[n], disturbances=Box([-0.05], [0.05])) for n in "AB"]
    loops = [
        control_part(car(s), c, 40, inputs).closed_loop() for s, c in zip((4.0, 0.0), contracts)
    ]
    net = interconnect(loops, names="AB", contracts=contracts)
    answer = prove_joint_goal(net, NEVER_BOTH, SETS)
    assert answer.implied and not answer.proven
    assert "not proven that every part keeps its promise" in answer.in_words()


def test_an_outside_promise_that_ends_gives_nothing():
    """Nobody owes anything after the outside has ended, so "some day" is not proven."""
    calm = Box([-0.1], [0.1])
    ends = Promise((((calm, 1),), ((calm, 2),), ((calm, 3),), ()))
    still = LinearSystem(
        [[1.0]], E=[[0.0]], state_space=ROAD, input_space=Box([], []), disturbance=calm,
        initial=Box([0.0], [0.0]),
    )  # fmt: skip
    c = Contract(Promise.deadline(PAST, 8), disturbances=ends)
    net = interconnect([still], names="A", reads="state", contracts=[c])
    answer = prove_joint_goal(net, some_day("p"), {"p": {"A": PAST}}, disturbances=ends)
    assert answer.report.proven and answer.implied and not answer.proven
    assert "outside" in answer.reason


def test_random_parts():
    """Two rooms, never both warm, with a probability up to step 5."""
    quiet = LinearSystem(
        [[0.5]], [[1.0]], state_space=Box([-2], [2]), input_space=Box([-1], [1]),
        initial=Box([-0.1], [0.1]),
    )  # fmt: skip
    room = StochasticSystem.from_nominal(quiet, GaussianNoise(std=[0.2]))
    c = Contract(Box([-1.0], [1.0]), horizon=5, probability=0.5)
    loop = control_random_part(room, c, [[-0.5], [0.0], [0.5]], cells=40).closed_loop()
    net = interconnect([loop] * 2, names="AB", contracts=[loop.contract] * 2)
    sets = {"warm": Box([1.5, 1.5], [2, 2]), "mild": {"A": Box([-1], [1])}}
    answer = prove_joint_goal(net, "!warm", sets)
    assert answer.proven
    claim = answer.guarantee.claim
    assert claim.horizon == 5 and claim.probability == answer.report.probability < 1
    assert "up to step 5" in answer.in_words()
    endless = prove_joint_goal(net, again("mild"), sets)
    assert endless.implied and not endless.proven and "up to step 5 only" in endless.reason


def test_the_guide_runs():
    page = Path(__file__).parents[1] / "docs" / "guides" / "joint-goals.md"
    code = "\n".join(re.findall(r"```python\n(.*?)```", page.read_text(), re.S))
    ns = {}
    exec(code, ns)
    assert ns["answer"].proven and ns["between"].proven
    assert not ns["weak"].implied and ns["weak"].broken_at == 6


# faults that the second independent check found (2026-12-31)


def test_sums_that_touch_the_border():
    """A at 1 and B at 9 keep their promises, and 1 + 9 <= 10: rounding must not hide it."""
    for a, b in itertools.product(range(1, 12), repeat=2):
        promises = {"A": Box([a], [40]), "B": Box([b], [40])}
        low = Polytope([[1, 1]], [a + b])
        weak = check_joint_goal(promises, "!low", {"low": low})
        assert not weak.implied and weak.broken_at == 0
        assert weak.history["A"][0] == a and weak.history["B"][0] == b
        below = Polytope([[1, 1]], [np.nextafter(a + b, 0)])
        assert check_joint_goal(promises, "!low", {"low": below}).implied


@pytest.mark.parametrize("size", [1e-170, 1e-14, 1.0, 1e160])
def test_the_size_of_a_row_does_not_matter(size):
    """x_A - x_B <= -5 never holds for values in [0, 1]; the second row changes nothing."""
    unit = {"A": Box([0], [1]), "B": Box([0], [1])}
    far = Polytope(np.array([[1, -1], [1, -1]]) * size, np.array([-5, 100]) * size)
    answer = check_joint_goal(unit, "far", {"far": far})
    assert not answer.implied and answer.broken_at == 0
    assert check_joint_goal(unit, "!far", {"far": far}).implied


def test_a_run_that_stops_can_lose_the_goal():
    """The outside may be high once and then can't go on. The part copies it, so it is high at step
    1. No endless run does this, but the run up to step 1 does."""
    low, high = Box([0], [1]), Box([2], [3])
    outside = Promise((((low, 1), (high, 2)), ((low, 1),), ()))
    promise = Promise((((low, 1),), ((low, 3), (high, 2)), (), ((low, 3),)))
    copy = LinearSystem(
        [[0.0]], E=[[1.0]], state_space=Box([0], [3]), input_space=Box([], []),
        disturbance=Box([0], [3]), initial=low,
    )  # fmt: skip
    net = interconnect(
        [copy], names="A", reads="state", contracts=[Contract(promise, disturbances=outside)]
    )
    answer = prove_joint_goal(net, "!high", {"high": {"A": high}}, disturbances=outside)
    assert answer.report.proven and not answer.proven
    assert answer.broken_at == 1
    assert check_joint_goal({"A": promise}, "!high", {"high": {"A": high}}).implied
    # the answer about the promises does not depend on whether the contracts are proven
    other = Contract(promise, disturbances=Box([0], [1]))
    loose = prove_joint_goal(net, "!high", {"high": {"A": high}}, [other], disturbances=outside)
    assert not loose.report.proven and not loose.implied


def test_two_parts_with_the_same_name():
    with pytest.raises(ValueError, match="same name"):
        check_joint_goal({1: Box([0], [1]), "1": Box([5], [6])}, "a", {"a": {"1": Box([0], [1])}})
