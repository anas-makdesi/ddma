"""Another system at each step: plans, the safe end and planning again (R-0382)."""

import copy
import math
import pickle
import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_core_plans import HAND, SAFE, Sometimes, cheapest, crash, kept, room

import ddma
from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    ChangeLimit,
    DataDrivenSystem,
    LinearSystem,
    MaxAffine,
    NoSafePlan,
    PieceInputs,
    PlanningController,
    PlanNotProven,
    Players,
    SafeEnd,
    SetPlan,
    SystemSchedule,
    UnionSet,
    barrier_decrease,
    check_certificate,
    check_plan,
)

INF = np.inf

# --------------------------------------------------------------------- nothing changes, no number

ROOMY = SetPlan([Box([12], [12]), Box([10], [11.1]), Box([10], [11.95])], [[0.95], [2.55]])


@pytest.mark.parametrize("plan", [HAND, ROOMY])
@pytest.mark.parametrize("rule", ["linear", "boxes"])
@pytest.mark.parametrize("with_end", [True, False])
def test_the_same_system_at_every_step_changes_no_number(plan, rule, with_end):
    s = room()
    end = kept(s) if with_end else None
    one = check_plan(s, plan, SAFE, end, rule=rule)
    for many in (SystemSchedule(after=s), SystemSchedule([s, s, s], after=s)):
        got = check_plan(many, plan, SAFE, end, rule=rule, first_step=1)
        assert got.slacks == one.slacks and got.used == one.used
        assert got.guarantee.claim.to_dict() == one.guarantee.claim.to_dict()
        assert got.guarantee.conditional() == one.guarantee.conditional()
        x = plan.sets[1].lo
        assert all(np.array_equal(got.answer(x, k), one.answer(x, k)) for k in range(4 * with_end))


class Timed(Sometimes):
    def __call__(self, x, t=None):
        assert t in (None, self.t + 1)
        return super().__call__(x)


def test_the_same_system_gives_the_same_run():
    s = room()
    W = np.random.default_rng(1).uniform(-0.5, 0.5, 12)
    runs = []
    for system in (s, SystemSchedule([s] * 5, after=s)):
        # a fixed system calls planner(x), a schedule planner(x, t)
        c = PlanningController(system, Timed({0, 1, 5}, crash), kept(s), SAFE)
        x, out = 14.0, []
        for w in W:
            step = c.step([x])
            out.append((x, float(step.input[0]), step.source, step.k))
            x = 0.8 * x + float(step.input[0]) + w
        runs.append(out)
    assert runs[0] == runs[1]


# ------------------------------------------------------------------------------- the heater

NONE = Box(np.zeros(0), np.zeros(0))
WARM = Box([19.0], [INF])


def heater(gain, door=0.7):
    """x+ = x + g - d: the heater adds at least ``gain``, the door takes 0 to ``door``."""
    return LinearSystem([[1.0]], None, Box([-INF], [INF]), NONE, c=[gain], E=[[1.0]],
                        disturbance=Box([-door], [2.0 - gain]))  # fmt: skip


def gain(t):
    """10:20 is step 0: 0.9 measured, at most 0.01 less per minute, never less than 0.5."""
    return max(0.9 - 0.01 * t, 0.5)


def warm_end(system):
    """x >= 19 is never left while the heater adds something and the door is closed."""
    return check_certificate(system, MaxAffine([[-1.0]], [19.0]), barrier_decrease(0.0))


def cooling(x, gains, spare=1e-9):
    """The chain "at least so warm" for the given least gains with the door open."""
    low = x + np.r_[0.0, np.cumsum(np.array(gains) - 0.7 - spare)]
    return SetPlan([Box([a], [INF]) for a in low], [[]] * len(gains))


CLOSED = heater(0.5, door=0.0)
MINUTES = SystemSchedule([heater(gain(t)) for t in range(40)], after=CLOSED)


def test_the_heater_over_40_minutes():
    end = warm_end(CLOSED)
    plan = cooling(19.0, [gain(t) for t in range(40)])
    proven = check_plan(MINUTES, plan, WARM, end)
    assert proven.guarantee.claim.specification == "safety"  # for ever
    low = [S.lo[0] for S in plan.sets]
    assert low[-1] == pytest.approx(19.2, abs=1e-6) and max(low) == pytest.approx(21.1, abs=1e-6)
    # one model for the whole time: the heater never gives less than 0.5, so 8 degrees are lost
    always = SystemSchedule([heater(0.5)] * 40, after=CLOSED)
    with pytest.raises(PlanNotProven):
        check_plan(always, plan, WARM, end)
    worst = cooling(19.0, [0.5] * 40)
    assert worst.sets[-1].lo[0] == pytest.approx(11.0, abs=1e-6)
    with pytest.raises(PlanNotProven, match="set 1 .* safe set"):
        check_plan(always, worst, WARM, end)
    assert check_plan(always, cooling(27.001, [0.5] * 40), WARM, end)


def test_a_plan_is_about_its_own_start():
    """The same 40 sets, one minute later: the heater is weaker, so the proof is gone."""
    plan = cooling(19.0, [gain(t) for t in range(39)])
    check_plan(MINUTES, plan, WARM)
    with pytest.raises(PlanNotProven):
        check_plan(MINUTES, plan, WARM, first_step=1)


def test_the_end_must_hold_for_every_later_step():
    """19 degrees can be kept only once the door is closed, or while the heater gives 0.7."""
    end = warm_end(CLOSED)
    for n, good in ((40, True), (39, False), (10, False)):
        plan = cooling(22.0, [gain(t) for t in range(n)])
        if good:
            check_plan(MINUTES, plan, WARM, end)
        else:
            with pytest.raises(PlanNotProven, match="another step"):
                check_plan(MINUTES, plan, WARM, end)
    # from minute 39 on, the open door takes 0.7 and the heater gives 0.51
    strong = SystemSchedule([heater(0.9), heater(0.8)], after=CLOSED)
    proven = check_plan(strong, cooling(19.0, []), WARM, end)
    assert len(proven.guarantee.depends_on) == 3  # the end, for each of the three systems


def test_what_is_not_known_is_not_claimed():
    known = SystemSchedule([heater(gain(t)) for t in range(40)])
    plan = cooling(19.0, [gain(t) for t in range(40)])
    g = check_plan(known, plan, WARM).guarantee
    assert (g.claim.kind, g.claim.steps) == ("satisfied_for_steps", 40)
    assert g.valid_dates().to_dict() == {"first": 0.0, "last": 39.0}
    with pytest.raises(ValueError, match="nothing is known"):
        check_plan(known, plan, WARM, warm_end(CLOSED))
    with pytest.raises(ValueError, match="nothing is known"):
        check_plan(known, plan, WARM, first_step=1)
    with pytest.raises(ValueError, match="nothing is known"):
        PlanningController(known, crash, warm_end(CLOSED), WARM)


def test_the_guarantee_says_what_it_rests_on():
    g = check_plan(MINUTES, cooling(20.0, [gain(3)]), WARM, first_step=3).guarantee
    assert [a.name for a in g.assumptions] == ["schedule"]
    assert "R-0382" in g.results and g.status == "published"
    assert not check_plan(room(), ROOMY, SAFE).guarantee.assumptions


# ------------------------------------------------------------------------------- planning again


def heater_planner(schedule):
    """The chain until the door closes; nothing to choose, so the plan exists or not."""

    def plan(x, t):
        return cooling(x[0], [schedule.at(k).c[0] for k in range(t, max(t, 40))], 1e-12)

    return plan


@pytest.mark.parametrize("good", [{0}, {0, 7, 30}, set(range(60))])
def test_the_heater_planned_again_every_minute(good):
    end, real = warm_end(CLOSED), heater_planner(MINUTES)
    c = PlanningController(
        MINUTES, lambda x, t: real(x, t) if t in good else None, end, WARM, first_step=0
    )
    x = 19.0
    for t in range(60):
        assert c.step_number == t
        step = c.step([x])
        assert not step.unexpected and x >= 19 - 1e-9
        assert step.source == ("new" if t in good else "old" if t < 40 else "end")
        x += gain(t) - (0.7 if t < 40 else 0.0)
    assert c.starts.step == 60


def test_the_safe_starts_shrink_and_grow_with_time():
    c = PlanningController(MINUTES, heater_planner(MINUTES), warm_end(CLOSED), WARM)
    # at minute 20 the sum of what is lost until 40 is 0.01 * (0 + ... + 19) = 1.9
    assert c.starts.contains([19.0]) and not c.propose([20.85], 20)[0] and c.propose([20.95], 20)[0]
    assert c.propose([19.0], 40)[0]


def test_a_new_measurement_in_the_middle_of_a_run():
    """At 10:30 the heater still gives 0.88 instead of the feared 0.8."""
    better = SystemSchedule(
        [heater(max(0.88 - 0.01 * k, 0.5)) for k in range(30)], after=CLOSED, first=10
    )
    end = warm_end(CLOSED)
    now = {"schedule": MINUTES}
    c = PlanningController(MINUTES, lambda x, t: heater_planner(now["schedule"])(x, t), end, WARM)
    c.act([19.0])
    with pytest.raises(ValueError, match="starts at step 10"):
        c.update(better)
    for _ in range(9):
        c.act([22.0])
    assert not c.starts.contains([19.7])
    c.update(better)
    now["schedule"] = better
    assert c.starts.contains([19.7]) and c.step([22.0]).source == "new"
    # nothing new is found: the old plan is still proven
    c.planner = lambda x, t: None
    c.update(MINUTES)
    assert c.step([22.5]).source == "old"
    # the old description was wrong: its plan has no proof any more
    c.update(better, keep_plan=False)
    with pytest.raises(NoSafePlan, match="no old plan"):
        c.act([22.5])
    # an end that does not hold is refused, and nothing changes
    with pytest.raises(CertificateNotProven):
        c.update(SystemSchedule(after=heater(0.5)))
    assert c.system is better


def test_update_of_a_fixed_system():
    s, calm = room(), room(disturbance=Box([-0.25], [0.25]))
    c = PlanningController(s, cheapest, kept(s), SAFE)
    c.act([14.0])
    c.update(calm)
    assert c.step([11.0]).source == "new" and c.end.certificate.problem.system is calm


# ------------------------------------------------------------------------------- dated models


@pytest.mark.parametrize("method", ["two_matrix", "growth"])
def test_a_learned_model_answers_for_any_box(method):

    def f(X, U):
        return np.stack([X[:, 0] + 0.3 * np.sin(X[:, 1]), 0.5 * X[:, 1] + U[:, 0]], 1)

    rng = np.random.default_rng(0)
    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 3)).reshape(3, -1).T
    data = np.vstack([rng.uniform(-1, 1, (4000, 3)), corners])
    X, U = data[:, :2], data[:, 2:]
    grid = ddma.RectangularPartition.uniform([-1] * 3, [1] * 3, [5, 5, 4])
    m = ddma.BoundedDerivativeModel.from_data(
        X, U, f(X, U), grid, [[1, -0.3], [0, 0.5]], [[1, 0.3], [0, 0.5]], [[0], [1]], [[0], [1]],
        method=method,
    ).on_boxes()  # fmt: skip
    a = rng.uniform(-0.8, 0.8, (30, 3))
    b = np.minimum(a + rng.uniform(0, 0.7, (30, 3)), 0.8)
    lo, hi = m.successor_box(a[:, :2], b[:, :2], a[:, 2:], b[:, 2:])
    for i in range(30):
        Z = rng.uniform(a[i], b[i], (200, 3))
        Y = f(Z[:, :2], Z[:, 2:])
        assert np.all(lo[i] <= Y.min(0)) and np.all(Y.max(0) <= hi[i])
    assert np.isfinite(lo).all() and np.max(hi - lo) < 3
    out = m.successor_box([0, 0], [1.1, 0], [0], [0])
    assert np.all(np.isinf(out))
    with pytest.raises(ValueError, match="more than 1 cells"):
        ddma.methods.bounded_derivatives.DerivativeBoxes(m.model, 1).successor_box(
            [-1, 0], [1, 0], [0], [0]
        )


def test_a_learned_model_per_minute():
    """The heater measured at two dates; one model per minute, each valid only in its minute."""
    grid = ddma.RectangularPartition([np.linspace(15, 25, 3), np.linspace(0, 0.7, 2)])
    door = dict(g=lambda X, U: -U, g_bounds=lambda a, b, c, d: (-d, -c))  # what it takes is known

    def model(t):
        X, U = np.array([[15.0], [25.0]]), np.array([[0.0], [0.7]])
        return ddma.BoundedDerivativeModel.from_data(
            X, U, X + 0.9 - U, grid, [[1.0]], [[1.0]], [[0.0]], [[0.0]], 0.0, 0.0,
            times=[0.0, 0.0], change=ChangeLimit(0.01), valid_dates=(t, t), **door,
        )  # fmt: skip

    def learned(t):
        return DataDrivenSystem(Box([15], [25]), Box([0], [0.7]), model=model(t).on_boxes())

    any_door = PieceInputs([[15.0]], [[25.0]], [[0.0]], [[0.7]])
    s = SystemSchedule([learned(t) for t in range(5)])
    low = 19 + np.r_[0, np.cumsum([gain(t) - 0.7 - 1e-9 for t in range(5)])]
    top = 19 + np.r_[0, np.cumsum([0.9 + 0.01 * t + 1e-9 for t in range(5)])]
    plan = SetPlan([Box([a], [b]) for a, b in zip(low, top)], [any_door] * 5)
    g = check_plan(s, plan, WARM).guarantee
    assert g.valid_dates().to_dict() == {"first": 0.0, "last": 4.0}  # not the empty overlap
    assert g.status == "new_unproven" and len(g.depends_on) == 5
    with pytest.raises(ValueError, match="holds for steps"):
        SystemSchedule([learned(0), learned(0)])
    with pytest.raises(ValueError, match="holds for steps"):
        SystemSchedule(after=learned(0), first=1)
    SystemSchedule([learned(20), learned(30)], dates=(20.0, 10.0))


def test_an_end_with_a_period_ends_the_claim():
    """The guarantee of the end names a period: the plan is not safe for longer."""

    class Until(SafeEnd):
        last = 50.0

        def enter(self, S, system, safe=None):
            g = super().enter(S, system, safe)
            return replace(g, dates=ddma.core.ValidDates(0, self.last))

    end = Until(warm_end(CLOSED))
    plan = cooling(19.0, [gain(t) for t in range(40)])
    assert check_plan(MINUTES, plan, WARM, end).guarantee.valid_dates().last == 50
    c = PlanningController(MINUTES, heater_planner(MINUTES), end, WARM)
    assert c.guarantee.valid_dates().last == 50
    end = type("Short", (Until,), {"last": 39.0})(end.certificate)
    with pytest.raises(PlanNotProven, match="step 40 starts at 40"):
        check_plan(MINUTES, plan, WARM, end)


# --------------------------------------------------------------------------------- two cars


def cars(least, most=1.4):
    """Gap and my sideways position; the other car changes the gap by ``least`` to ``most``."""
    road = LinearSystem(np.eye(2), np.eye(2)[::-1], Box([-INF, 0], [INF, 4]),
                        Box([-0.7, -1.4], [0.7, 1.4]))  # fmt: skip
    return Players(road, {"me": [0], "other": [1]}, {"other": Box([least], [most])}).view("me")


NO_CRASH = UnionSet([Box([-INF, 0], [INF, 1.5]), Box([4, 0], [INF, 4]), Box([-INF, 3], [INF, 4])])


def test_merging_with_an_announced_gap():
    """The gap is 5.1 m; the other car announces to open it by 1 to 1.4 m in the next 3 steps."""
    anything = cars(-1.4)
    announced = SystemSchedule([cars(1.0)] * 3, after=anything)
    in_lane = check_certificate(  # my lane starts at 3: there the gap does not matter
        anything, MaxAffine([[0.0, -1.0]], [3.0]), barrier_decrease(0.0), AffineFeedback([[0, 0]])
    )
    start = Box([5.1, 1.0], [5.1, 1.0])
    steer = [[0.7]] * 3
    room_left = 1e-9

    def tube(system):
        sets = SetPlan.forward(system, start, steer).sets
        return SetPlan(
            [sets[0], *(Box(S.lo - room_left, S.hi + room_left) for S in sets[1:])], steer
        )

    plan = tube(announced)
    assert [round(float(S.lo[0]), 6) for S in plan.sets] == [5.1, 6.1, 7.1, 8.1]
    assert check_plan(announced, plan, NO_CRASH, in_lane).guarantee.claim.specification == "safety"
    worst = tube(anything)  # today's worst case in every step
    assert [round(float(S.lo[0]), 6) for S in worst.sets] == [5.1, 3.7, 2.3, 0.9]
    with pytest.raises(PlanNotProven, match="set 1 .* safe set"):
        check_plan(anything, worst, NO_CRASH, in_lane)


def test_crossing_after_the_other_car():
    """Crossing from 10 to 14 m. A starts at 4 and announces 2 to 3 m per step for 6 steps; B
    starts at 0 and drives 1.8 m per step: 9 m after step 5, 10.8 m when A is past 16 m."""

    def b_sees(least):
        road = LinearSystem(np.eye(2), np.eye(2)[::-1], Box([0, 0], [INF, INF]),
                            Box([0, 0], [3, 3]))  # fmt: skip
        return Players(road, {"B": [0], "A": [1]}, {"A": Box([least], [3.0])}).view("B")

    never_both = UnionSet([Box([0, 0], [INF, 10]), Box([14, 0], [INF, INF])])
    after = b_sees(0.0)
    past = check_certificate(  # A never drives back
        after, MaxAffine([[-1.0, 0.0]], [14.0]), barrier_decrease(0.0), AffineFeedback([[0, 0]])
    )
    low, high = [4, 6, 8, 10, 12, 14, 16], [4, 7, 10, 13, 16, 19, 22]
    sets = [Box([a, 0], [b, 1.8 * k + 1e-9]) for k, (a, b) in enumerate(zip(low, high))]
    plan = SetPlan([Box([4, 0], [4, 0]), *sets[1:]], [[1.8]] * 6)
    announced = SystemSchedule([b_sees(2.0)] * 6, after=after)
    assert check_plan(announced, plan, never_both, past)
    with pytest.raises(PlanNotProven):  # without the promise A may stop at 12 m
        check_plan(after, plan, never_both, past)


# --------------------------------------------------------------------------------- refusals


def test_the_end_needs_one_state_set():
    """|x| <= 1 is kept on [-9, 9]; on the states [0, 9] of a later step it is another set."""
    s = LinearSystem([[1.0]], [[1.0]], Box([-9], [9]), Box([-4], [4]))
    V = MaxAffine.distance([0.0])
    end = check_certificate(s, V, barrier_decrease(1.0), AffineFeedback([[-1.0]], [0.0]))
    part = replace(s, state_space=Box([0], [9]))
    with pytest.raises(PlanNotProven, match="different states"):
        check_plan(SystemSchedule([s, part], after=s), SetPlan([Box([0], [1])], []), None, end)
    # only the steps before the end differ: nothing to object
    plan = SetPlan([Box([0], [1]), Box([0], [1]), Box([0], [1])], [[0.0], [0.0]])
    assert check_plan(SystemSchedule([s, part], after=s), plan, None, end)
    low = SetPlan([Box([-1], [1]), Box([-1], [1]), Box([-1], [1])], [[0.0], [0.0]])
    with pytest.raises(PlanNotProven, match="state set") as e:
        check_plan(SystemSchedule([s, part], after=s), low, None, end)
    assert e.value.step == 1


def test_the_inputs_of_the_end_fit_each_step():
    """Without a controller every input keeps the set; the middle one belongs to its own step."""
    a, b = (LinearSystem([[0.5]], [[1.0]], Box([-9], [9]), Box([u], [u + 1])) for u in (0.0, -1.0))
    end = check_certificate(b, MaxAffine.distance([0.0]), barrier_decrease(2.0))
    proven = check_plan(SystemSchedule([a, a], after=b), SetPlan([Box([0], [1])], []), None, end)
    assert [proven.answer([0.0], k)[0] for k in range(4)] == [0.5, 0.5, -0.5, -0.5]


def test_refusals():
    s = room()
    with pytest.raises(ValueError, match="at least one"):
        SystemSchedule()
    with pytest.raises(TypeError, match="discrete time"):
        SystemSchedule([SystemSchedule(after=s)])
    with pytest.raises(ValueError, match="same numbers"):
        SystemSchedule([s, heater(0.5)])
    with pytest.raises(ValueError, match="time per step"):
        SystemSchedule(after=s, dates=(0, 0))
    with pytest.raises(ValueError, match="starts at step 2"):
        check_plan(SystemSchedule(after=s, first=2), HAND)
    noisy = room(measurement_noise=Box([-0.1], [0.1]))
    with pytest.raises(ValueError, match="measurement_noise"):
        check_plan(SystemSchedule([s], after=noisy), HAND)
    with pytest.raises(ValueError, match="inputs"):
        check_plan(SystemSchedule(after=s), SetPlan(HAND.sets, [[1.0, 2.0]] * 2))
    t = SystemSchedule([s, s], after=noisy, first=3, dates=(10.0, 0.5))
    assert (t.end, t.date(4), t.last_date, len(t.systems)) == (5, 12.0, math.inf, 2)
    assert t.to_dict()["first"] == 3


def test_the_code_of_the_guide_runs():
    page = Path(__file__).parents[1] / "docs" / "guides" / "planning.md"
    names = {}
    for code in re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S):
        exec(code, names)  # noqa: S102
    assert names["low"][-1] == pytest.approx(19.2, abs=1e-6)
    assert names["low"].max() == pytest.approx(21.1, abs=1e-6)


# ------------------------------------------------------ faults found by the independent reviews


def dated_heater(first, last):
    """The heater measured with 0.9 at date 0, as a model for a period."""
    X, U = np.array([[15.0], [25.0]]), np.array([[0.0], [0.7]])
    grid = ddma.RectangularPartition([np.linspace(15, 25, 3), np.linspace(0, 0.7, 2)])
    model = ddma.BoundedDerivativeModel.from_data(
        X, U, X + 0.9 - U, grid, [[1.0]], [[1.0]], [[0.0]], [[0.0]], 0.0, 0.0,
        times=[0.0, 0.0], change=ChangeLimit(0.01), valid_dates=(first, last),
        g=lambda X, U: -U, g_bounds=lambda a, b, c, d: (-d, -c),
    )  # fmt: skip
    return DataDrivenSystem(Box([15], [25]), Box([0], [0.7]), model=model.on_boxes())


def test_a_model_for_later_steps_ends_with_its_period():
    s = SystemSchedule(after=dated_heater(0, 2))
    door = PieceInputs([[15.0]], [[25.0]], [[0.0]], [[0.7]])
    wide = [Box([19], [19]), *(Box([19], [19 + 1.1 * k]) for k in range(1, 6))]
    assert check_plan(s, SetPlan(wide[:4], [door] * 3), WARM).guarantee.valid_dates().last == 2
    with pytest.raises(ValueError, match="model of step 3 holds"):
        check_plan(s, SetPlan(wide[:5], [door] * 4), WARM)
    with pytest.raises(ValueError, match="model of step 100 holds"):
        check_plan(s, SetPlan(wide[:2], [door]), WARM, first_step=100)


def test_a_view_of_a_learned_model_keeps_its_period():
    X, U = np.array([[15.0], [25.0]]), np.array([[0.0, 0.0], [0.4, 0.3]])  # a door for each
    lines = [np.linspace(15, 25, 3), np.linspace(0, 0.4, 2), np.linspace(0, 0.3, 2)]
    one, none = [[1.0]], [[0.0, 0.0]]
    both = ddma.BoundedDerivativeModel.from_data(
        X, U, X + 0.9 - U.sum(axis=1, keepdims=True), ddma.RectangularPartition(lines),
        one, one, none, none, 0.0, 0.0,
        times=[0.0, 0.0], change=ChangeLimit(0.01), valid_dates=(0, 2),
        g=lambda X, U: -U.sum(axis=1, keepdims=True),
        g_bounds=lambda a, b, c, d: (
            -d.sum(axis=1, keepdims=True), -c.sum(axis=1, keepdims=True)
        ),
    )  # fmt: skip
    house = DataDrivenSystem(Box([15], [25]), Box([0, 0], [0.4, 0.3]), model=both.on_boxes())
    late = Players(house, {"me": [0], "you": [1]}).view("me")
    with pytest.raises(ValueError, match="holds"):
        SystemSchedule([late], first=100).at(0)
    door = PieceInputs([[15.0]], [[25.0]], [[0.0]], [[0.4]])
    plan = SetPlan([Box([19], [19]), Box([19], [20.1])], [door])
    g = check_plan(SystemSchedule([late]), plan, WARM).guarantee
    model = [d for d in g.depends_on if d.claim.kind == "model_containment"]
    assert [m.valid_dates().last for m in model] == [2] and g.status == "new_unproven"


def lazy(w=0.5, X=(-9.0, 9.0)):
    """x+ = x + u + w; |x| <= 2 is kept with u = -0.5 x."""
    return LinearSystem([[1.0]], [[1.0]], Box([X[0]], [X[1]]), Box([-4], [4]), E=[[1.0]],
                        disturbance=Box([-w], [w]))  # fmt: skip


def lazy_end(system, **more):
    V, half = MaxAffine.distance([0.0]), AffineFeedback([[-0.5]], [0.0])
    return check_certificate(system, V, barrier_decrease(2.0), half, **more)


def test_the_run_is_compared_with_the_end_of_its_own_step():
    narrow = lazy(X=(-1.0, 9.0))  # its certificate knows only the states from -1 on
    end = lazy_end(narrow)
    c = PlanningController(SystemSchedule(after=lazy()), lambda x, t: None, end)
    c.planner = lambda x, t: SetPlan([Box([-2], [2])], []) if t == 0 else None
    c.act([-1.8])
    assert c.step([-1.4]).source == "end"


def test_steps_without_a_plan_count_too():
    broken = PlanningController(MINUTES, lambda x, t: None, warm_end(CLOSED), WARM)
    for t in range(20):
        assert broken.step_number == t
        with pytest.raises(NoSafePlan):
            broken.act([22.0])
    broken.planner = heater_planner(MINUTES)
    with pytest.raises(NoSafePlan):  # safe from 19 at minute 0, from 20.9 at minute 20
        broken.act([19.0])


def test_the_controller_stops_with_its_proof():
    class Until(SafeEnd):
        def enter(self, S, system, safe=None):
            return replace(super().enter(S, system, safe), dates=ddma.core.ValidDates(0, 50))

    real = heater_planner(MINUTES)
    c = PlanningController(
        MINUTES, lambda x, t: real(x, t) if t == 0 else None, Until(warm_end(CLOSED)), WARM
    )
    for _ in range(51):
        c.act([23.0]) if c.step_number else c.act([19.0])
    with pytest.raises(NoSafePlan, match="until 50 only"):
        c.act([23.0])


def test_the_end_keeps_its_assumptions_and_options():
    calm, s = lazy(0.25), lazy()
    guess = ddma.core.Assumption("guess", "not certain", certified=False)
    end = lazy_end(s, evidence=ddma.core.Evidence(assumptions=(guess,)))
    plan = SetPlan([Box([-1], [1])], [])
    assert check_plan(SystemSchedule(after=calm), plan, None, end).guarantee.conditional()
    few = SafeEnd(lazy_end(s), options={"rule": "boxes", "max_boxes": 1})
    with pytest.raises(PlanNotProven, match="another step"):
        check_plan(SystemSchedule(after=calm), plan, None, few)


def test_contradicting_data_are_not_hidden_by_other_cells():
    grid = ddma.RectangularPartition([np.linspace(0, 2, 3), np.array([0.0, 1.0])])
    X, U = np.array([[0.0], [0.0], [2.0], [0.2], [0.8]]), np.zeros((5, 1))
    Y = np.array([[0.0], [0.0], [0.0], [3.0], [-3.0]])  # the slope is not 0
    m = ddma.BoundedDerivativeModel.from_data(
        X, U, Y, grid, [[0.0]], [[0.0]], [[0.0]], [[0.0]], 0.0, 0.0
    ).on_boxes()
    lo, hi = m.successor_box([0.1], [1.9], [0.0], [0.0])
    assert lo[0, 0] > hi[0, 0]


def test_a_new_run_starts_at_a_known_step():
    end = warm_end(CLOSED)
    with pytest.raises(ValueError, match="starts at step 10"):
        PlanningController(SystemSchedule(after=CLOSED, first=10), crash, end, WARM)
    with pytest.raises(ValueError, match="whole number"):
        PlanningController(MINUTES, crash, end, WARM, first_step=2.7)
    c = PlanningController(MINUTES, heater_planner(MINUTES), end, WARM)
    for _ in range(10):
        c.act([23.0])
    c.update(SystemSchedule(after=CLOSED, first=10))
    with pytest.raises(ValueError, match="starts at step 10"):
        c.reset()
    c.reset(12)
    assert c.step_number == 12


# ---------- faults found by the check of the repairs, and rounding at the border ----------


def drifting(drifts, X=3.0, push=0.0):
    """x+ = x + u + c_t, |x| <= X, |u| <= 9; without a drift from the end of the list on."""

    def one(c, w):
        return LinearSystem([[1.0]], [[1.0]], Box([-X], [X]), Box([-9], [9]), c=[c],
                            E=[[1.0]], disturbance=Box([-w], [w]))  # fmt: skip

    return SystemSchedule([one(c, 0.0) for c in drifts], after=one(0.0, push))


def drift_run():
    s = drifting([3.0, 0.0, -3.0])
    inside = Box([-0.5], [0.5])
    rules = [PieceInputs([[-0.5]], [[0.5]], [[u]], [[u]]) for u in (-3.0, 0.0, 3.0)]
    c = PlanningController(
        s, lambda x, t: SetPlan([inside] * 4, rules) if t == 0 else None, lazy_end(s.after)
    )
    assert c.act([0.2]) == [-3.0]
    return c


def test_the_old_plan_follows_the_number_of_the_step():
    c = drift_run()
    c.step_number = 2  # step 1 was left out
    r = c.step([0.2])
    assert (r.k, r.input) == (2, [3.0])
    c.step_number = -1
    assert c.step_number == -1
    with pytest.raises((NoSafePlan, ValueError)):
        c.step([0.2])


def test_a_bad_measurement_does_not_shift_the_old_plan():
    for later in ("schedule", "fixed"):
        c = drift_run()
        if later == "fixed":
            wide = drifting([], push=3.0).after
            half = check_certificate(
                wide,
                MaxAffine.distance([0.0]),
                barrier_decrease(3.0),
                AffineFeedback([[-1.0]], [0.0]),
            )
            c.update(wide, half)
        with pytest.raises(NoSafePlan):
            c.act([np.nan])
        r = c.step([-0.2])
        assert (r.source, r.k, r.input) == ("old", 2, [3.0])


def test_a_plan_for_a_fixed_system_stops_at_its_dates_too():
    class Until(SafeEnd):
        def enter(self, S, system, safe=None):
            return replace(super().enter(S, system, safe), dates=ddma.core.ValidDates(0, 5))

    s = lazy()
    end = Until(lazy_end(s))
    c = PlanningController(s, lambda x: SetPlan([Box([-1], [1])], []), end)
    c.act([0.5])
    c.planner = lambda x, t: None
    c.update(SystemSchedule(after=s), end)
    for _ in range(5):
        c.act([0.5])
    with pytest.raises(NoSafePlan, match="until 5 only"):
        c.act([0.5])
    c.planner = lambda x: None
    c.update(s, end)  # no clock any more, but the end of the proof is not forgotten
    with pytest.raises(NoSafePlan, match="no old plan"):
        c.act([0.5])


def test_a_plan_without_dates_goes_on_when_a_schedule_comes():
    s = lazy()
    c = PlanningController(s, lambda x: SetPlan([Box([-1], [1])], []), lazy_end(s))
    c.act([0.5])
    c.update(SystemSchedule(after=s))
    c.planner = lambda x, t: None
    assert c.step([0.5]).source == "end"
    c.planner = lambda x, t: SetPlan([Box([-1], [1])], [])
    assert c.step([0.5]).source == "new"
    c.update(s)
    c.planner = lambda x: None
    assert c.step([0.5]).source == "end"


def test_a_copy_of_a_schedule_works():
    s = SystemSchedule([dated_heater(0, 2)], after=lazy(X=(15, 25)))
    for twin in (copy.deepcopy(MINUTES), pickle.loads(pickle.dumps(MINUTES))):
        assert twin.at(3).c == MINUTES.at(3).c and twin.last_date == np.inf
    twin = copy.deepcopy(s)
    assert twin.at(0) is twin.steps[0] and twin.last_date == np.inf


def test_the_end_keeps_what_was_given_about_the_model():
    known = ddma.core.Guarantee(
        ddma.core.ModelContainment(), confidence=0.9, dates=ddma.core.ValidDates(0, 3)
    )
    end = lazy_end(lazy(), evidence=ddma.core.Evidence(depends_on=(known,)))
    g = check_plan(SystemSchedule(after=lazy(0.25)), SetPlan([Box([-1], [1])], []), None, end)
    assert g.guarantee.overall_confidence() == 0.9 and g.guarantee.valid_dates().last == 3


def test_a_limit_touched_exactly_at_each_step():
    """Decimal numbers whose sums are not exact in the computer: a limit that is only touched is
    proven, and with ``tol=0`` nothing is proven that is false in exact arithmetic."""
    rng, F = np.random.default_rng(1), Fraction
    proven = false = 0
    for _ in range(150):
        lo, hi = sorted(F(int(i), 10) for i in rng.integers(-30, 31, 2))
        steps, sets = [], [(float(lo), float(hi))]
        for _ in range(3):
            a, w, u = (F(int(i), 10) for i in rng.integers([1, 0, -20], [12, 9, 21]))
            lo, hi = a * lo + u - w, a * hi + u + w
            steps.append((float(a), float(w), float(u)))
            sets.append((float(lo), float(hi)))
        every = [
            LinearSystem([[a]], [[1.0]], Box([-1e3], [1e3]), Box([u], [u]), E=[[1.0]],
                         disturbance=Box([-w], [w]))
            for a, w, u in steps
        ]  # fmt: skip
        plan = SetPlan(
            [Box([p], [q]) for p, q in sets],
            [PieceInputs([[p]], [[q]], [[u]], [[u]])
             for (p, q), (_, _, u) in zip(sets, steps, strict=False)],
        )  # fmt: skip
        s, last = SystemSchedule(every), Box([sets[-1][0]], [sets[-1][1]])
        if not all(p and q for p, q in sets):
            continue  # a limit at 0 has no allowance: it is refused or proven exactly
        assert check_plan(s, plan)  # touched
        true = all(
            F(a) * F(p) + F(u) - F(w) >= F(p2) and F(a) * F(q) + F(u) + F(w) <= F(q2)
            for (a, w, u), (p, q), (p2, q2) in zip(steps, sets, sets[1:], strict=False)
        )
        fixed = SetPlan(plan.sets, [AffineFeedback([[0.0]], [u]) for _, _, u in steps])
        for rule, same in (("linear", fixed), ("boxes", plan)):
            try:
                check_plan(s, same, tol=0, rule=rule)
            except PlanNotProven:
                continue
            proven += 1
            false += not true
        less = SetPlan([*plan.sets[:-1], Box(last.lo, last.hi - 1e-6)], plan.rules)
        if last.hi[0] - last.lo[0] > 1e-5:
            with pytest.raises(PlanNotProven):
                check_plan(s, less)
    assert false == 0 and proven
