"""Plans with a proof and planning again (ddma.core.controller.plans, R-0346)."""

import warnings
from fractions import Fraction as Fr
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from ddma.core import (
    AffineFeedback,
    Box,
    BoxUnion,
    CertificateNotProven,
    Citation,
    DataDrivenSystem,
    DiscreteTimeSystem,
    Evidence,
    Guarantee,
    LinearSystem,
    MaxAffine,
    ModelContainment,
    NoSafePlan,
    PieceInputs,
    PlanningController,
    PlanNotProven,
    Polytope,
    SafeEnd,
    SetPlan,
    SystemSchedule,
    UnionSet,
    Zonotope,
    barrier_decrease,
    check_certificate,
    check_plan,
    plan_rules,
    register_plan_rule,
)
from ddma.core.certificate.box_union import _covered
from ddma.core.controller import plans as plans_module

SAFE = Box([10.0], [np.inf])


def room(a=0.8, **more):
    """x+ = 0.8 x + u + w, |w| <= 0.5, 0 <= u <= 4."""
    given = dict(E=[[1.0]], disturbance=Box([-0.5], [0.5])) | more
    return LinearSystem([[a]], [[1.0]], Box([-100], [100]), Box([0], [4]), **given)


def kept(system, a=0.8):
    """[10, 12] is never left with u = 11 - a x."""
    V = MaxAffine.distance([11.0])
    return check_certificate(system, V, barrier_decrease(1.0), AffineFeedback([[-a]], [11.0]))


HAND = SetPlan([Box([12], [12]), Box([10], [11]), Box([10], [11.8])], [[0.9], [2.5]])


# ---------------------------------------------------------------------------- a chain of sets


def test_the_example_by_hand():
    s = room()
    proven = check_plan(s, HAND, SAFE, kept(s))
    assert proven.guarantee.claim.specification == "safety"
    assert proven.guarantee.status == "published"
    assert proven.used == ("linear", "linear")
    # 0.8 and 0.9 are not exact in binary, so the tight sides miss by a rounding error
    assert proven.guarantee.conditional()
    roomy = SetPlan([Box([12], [12]), Box([10], [11.1]), Box([10], [11.95])], [[0.95], [2.55]])
    assert not check_plan(s, roomy, SAFE, kept(s)).guarantee.conditional()


def test_numbers_that_are_exact_need_no_allowance():
    # x = 12: 6 + 5 = 11 +- 0.5 -> [10.5, 11.5] -> [5.25, 5.75] + 5.5 +- 0.5 = [10.25, 11.75]
    s = LinearSystem([[0.5]], [[1.0]], Box([-100], [100]), Box([0], [9]), E=[[1.0]],
                     disturbance=Box([-0.5], [0.5]))  # fmt: skip
    plan = SetPlan([Box([12], [12]), Box([10.5], [11.5]), Box([10.25], [11.75])], [[5.0], [5.5]])
    proven = check_plan(s, plan, SAFE, kept(s, 0.5), tol=0)
    assert not proven.guarantee.conditional() and proven.guarantee.overall_confidence() == 1
    assert proven.slacks[0]["next"] == 0 and proven.slacks[1]["next"] == 0
    assert proven.slacks[1]["safe"] == 0.5
    # the boxes add a bound of their own rounding, so a tight side misses by a hair
    by_boxes = check_plan(s, plan, SAFE, kept(s, 0.5), rule="boxes")
    assert -1e-12 < by_boxes.slacks[0]["next"] < 0 and by_boxes.guarantee.conditional()


def test_without_an_end_only_the_steps_of_the_plan_are_claimed():
    claim = check_plan(room(), HAND, SAFE).guarantee.claim
    assert (claim.kind, claim.specification, claim.steps) == ("satisfied_for_steps", "safety", 2)


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_what_is_wrong_is_found(rule):
    s = room()
    a, b, c = HAND.sets
    end = kept(s)

    def fails(sets, rules, step, safe=SAFE):
        with pytest.raises(PlanNotProven) as e:
            check_plan(s, SetPlan(sets, rules), safe, end, rule=rule)
        assert e.value.step == step
        return e.value

    assert fails([a, Box([10], [10.9]), c], [0.9, 2.5], 0).slacks["next"] == pytest.approx(-0.1)
    fails([a, b, Box([10], [11.7])], [0.9, 2.5], 1)
    assert fails([a, b, c], [0.8, 2.5], 0).slacks["next"] == pytest.approx(-0.1)
    assert fails([Box([13], [13]), Box([9.9], [15]), c], [4.1, 2.5], 1).slacks["safe"] < 0
    low = fails([Box([1], [1]), Box([0], [20]), c], [-0.5, 2.5], 0, None)
    assert low.slacks["input"] == pytest.approx(-0.5)
    fails([a, b, Box([10], [12.5])], [0.9, 2.5], None)  # the end keeps only [10, 12]


def test_the_state_set_is_asked_too():
    s = LinearSystem([[0.8]], [[1.0]], Box([0], [11.5]), Box([0], [4]), E=[[1.0]],
                     disturbance=Box([-0.5], [0.5]))  # fmt: skip
    with pytest.raises(PlanNotProven, match="state set") as e:
        check_plan(s, HAND, SAFE)
    assert e.value.step == 0


def test_a_plan_is_right_for_random_linear_systems():
    """Every proven plan holds along simulated runs, and moving any side in breaks it."""
    rng = np.random.default_rng(3)
    for _ in range(8):
        n, m = 3, 2
        s = LinearSystem(rng.normal(size=(n, n)) * 0.5, rng.normal(size=(n, m)),
                         Box([-50] * n, [50] * n), Box([-20] * m, [20] * m), c=rng.normal(size=n),
                         E=np.eye(n), disturbance=Box([-0.1] * n, [0.1] * n))  # fmt: skip
        rules = [AffineFeedback(rng.normal(size=(m, n)) * 0.3, rng.normal(size=m))
                 for _ in range(3)]  # fmt: skip
        plan = SetPlan.forward(s, Box([-1] * n, [1] * n), rules)
        proven = check_plan(s, plan, tol=0)  # the computed boxes are rounded outwards
        assert proven.used == ("linear",) * 3
        X = rng.choice([-1.0, 1.0], size=(400, n))
        for k in range(3):
            W = rng.choice([-0.1, 0.1], size=X.shape)
            X = np.array([s.step(x, proven.answer(x, k), w) for x, w in zip(X, W)])
            assert all(proven.contains(x, k + 1) for x in X)
        S = plan.sets[1]  # the first box is tight: every side is reached
        side = S.hi.copy()
        side[1] -= 1e-3
        with pytest.raises(PlanNotProven):
            check_plan(s, SetPlan([plan.sets[0], Box(S.lo, side), *plan.sets[2:]], rules))


def test_feedback_makes_the_sets_smaller():
    """x+ = x + u + w on [-1, 1]: a fixed input keeps the width, u = -x removes it."""
    s = LinearSystem([[1.0]], [[1.0]], Box([-9], [9]), Box([-2], [2]), E=[[1.0]],
                     disturbance=Box([-0.25], [0.25]))  # fmt: skip
    start = Box([-1], [1])
    assert SetPlan.forward(s, start, [[0.0]]).sets[1] == Box([-1.25], [1.25])
    back = AffineFeedback([[-1.0]])
    assert SetPlan.forward(s, start, [back]).sets[1] == Box([-0.25], [0.25])
    plan = SetPlan([start, Box([-0.26], [0.26])], [back])
    assert check_plan(s, plan).slacks[0]["next"] == pytest.approx(0.01)
    # boxes see x and u apart, so they must be cut: 128 pieces and more
    assert check_plan(s, plan, rule="boxes").used == ("boxes",)
    with pytest.raises(PlanNotProven):
        check_plan(s, plan, rule="boxes", max_boxes=8)


def test_polytopes_and_zonotopes():
    turn = LinearSystem([[0.0, -1.0], [1.0, 0.0]], None, Box([-9] * 2, [9] * 2),
                        Box(np.zeros(0), np.zeros(0)))  # fmt: skip
    diamond = Polytope([[1, 1], [1, -1], [-1, 1], [-1, -1]], [1, 1, 1, 1])
    proven = check_plan(turn, SetPlan([diamond, diamond], [[]]), tol=0)
    assert proven.slacks[0]["next"] == 0 and proven.answer([0.5, 0]).shape == (0,)
    zono = Zonotope([0, 0], [[0.5, 0.5], [0.5, -0.5]])  # the same diamond
    g = check_plan(turn, SetPlan([zono, zono], [[]])).guarantee
    assert any(a.name == "rounded_set" for a in g.assumptions)
    thin = Polytope([[1, 1], [1, -1], [-1, 1], [-1, -1]], [1, 0.9, 1, 1])
    with pytest.raises(PlanNotProven):
        check_plan(turn, SetPlan([diamond, thin], [[]]))
    # the box rule skips the corners of the box that the diamond does not have
    big = Polytope(diamond.H, [1.1] * 4)
    assert check_plan(turn, SetPlan([diamond, big], [[]]), rule="boxes").used == ("boxes",)


def test_unions_go_part_by_part():
    """Left goes left, right goes right, around the obstacle (-1, 1)."""
    s = LinearSystem([[1.0]], [[1.0]], Box([-9], [9]), Box([-1], [1]))
    start, safe = Box([-1.5], [2.0]), UnionSet([Box([-9], [-1]), Box([1], [9])])
    parts = UnionSet([Box([-1.5], [-1]), Box([1], [2])])
    away = UnionSet([Box([-2.51], [-1.9]), Box([1.9], [3.1])])
    split = PieceInputs([[-9], [0]], [[0], [9]], [[-1], [1]], [[-1], [1]])
    proven = check_plan(s, SetPlan([parts, away], [split]), safe, tol=0)
    assert proven.used == ("boxes",)
    assert proven.answer([-1.2])[0] == -1 and proven.answer([1.2])[0] == 1
    with pytest.raises(PlanNotProven, match="safe set"):
        check_plan(s, SetPlan([start, start], [[0.0]]), safe)
    with pytest.raises(PlanNotProven):  # 0.5 to the right leads the left part to the obstacle
        check_plan(s, SetPlan([parts, away], [[0.5]]), safe)
    middle = SetPlan([Box([-1], [1]), Box([-3], [3])], [split])  # both halves are needed
    assert check_plan(s, middle).used == ("boxes",)
    hole = PieceInputs([[-9], [0.5]], [[0], [9]], [[-1], [1]], [[-1], [1]])
    with pytest.raises(PlanNotProven, match="do not cover"):
        check_plan(s, SetPlan(middle.sets, [hole]))


class Doubling:
    """A nonlinear system with successor boxes: x+ = x^2 / 10 + u on x >= 0."""

    def __init__(self, guarantee=None):
        base = DiscreteTimeSystem(lambda x, u, w: x**2 / 10 + u, Box([0], [10]), Box([-5], [5]))
        self.__dict__.update(state_space=base.state_space, input_space=base.input_space,
                             time=base.time, disturbance=None, guarantee=guarantee)  # fmt: skip

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        return x_lo**2 / 10 + u_lo, x_hi**2 / 10 + u_hi


def test_a_model_with_successor_boxes_brings_its_guarantee():
    learned = Guarantee(ModelContainment(), confidence=0.9, sources=(Citation("a", "b"),))
    s = Doubling(learned)
    plan = SetPlan.forward(s, Box([2], [3]), [[1.0], [1.0]])
    np.testing.assert_allclose([plan.sets[1].lo[0], plan.sets[1].hi[0]], [1.4, 1.9])
    g = check_plan(s, plan).guarantee
    assert g.overall_confidence() == pytest.approx(0.9)


def test_the_rounding_of_the_proof_is_exact():
    """A side one float too small is not proven with tol = 0."""
    s = room()
    top = Fr(0.8) * 12 + Fr(0.9) + Fr(0.5)
    hi = float(top)
    hi = hi if Fr(hi) >= top else np.nextafter(hi, np.inf)
    for side, good in ((hi, True), (np.nextafter(hi, 0), False)):
        plan = SetPlan([Box([12], [12]), Box([9], [side])], [[0.9]])
        if good:
            check_plan(s, plan, tol=0)
        else:
            with pytest.raises(PlanNotProven):
                check_plan(s, plan, tol=0)


def test_refusals():
    s = room()
    with pytest.raises(ValueError, match="one set more"):
        SetPlan([Box([0], [1])], [[0.0]])
    with pytest.raises(KeyError, match="unknown rule"):
        check_plan(s, HAND, rule="magic")
    with pytest.raises(PlanNotProven, match="empty"):
        check_plan(s, SetPlan([Polytope([[1.0], [-1.0]], [0, -1])], []))
    with pytest.raises(ValueError, match="another system"):
        check_plan(s, HAND, SAFE, kept(room()))
    with pytest.raises(TypeError, match="end must be"):
        check_plan(s, HAND, SAFE, Box([10], [12]))
    noisy = room(measurement_noise=Box([-0.1], [0.1]))
    with pytest.raises(ValueError, match="measurement_noise"):
        check_plan(noisy, HAND)


def test_a_certificate_for_most_states_is_no_safe_end():
    c = kept(s := room())
    weak = type(c)(c.problem, Evidence("most_states", 0.01, "uniform"), c.slacks, c.rule)
    with pytest.raises(ValueError, match="every state"):
        check_plan(s, HAND, SAFE, weak)


def test_an_end_made_of_boxes():
    """x+ = 0.5 x + u + w, |w| <= 0.125: from [10, 11] and [11, 12] into [10, 11]."""
    s = room(0.5, disturbance=Box([-0.125], [0.125]))
    s = LinearSystem(s.A, s.B, s.state_space, Box([0], [9]), E=s.E, disturbance=s.disturbance)
    lo, hi, u = [[10.0], [11.0]], [[11.0], [12.0]], [[5.25], [4.75]]
    pieces = check_certificate(
        s, BoxUnion(lo, hi), barrier_decrease(0.0), PieceInputs(lo, hi, u, u)
    )
    # one part of the last set per box of the end
    plan = SetPlan([UnionSet([Box([10], [11]), Box([11.5], [12])])], [])
    proven = check_plan(s, plan, SAFE, pieces)
    assert proven.guarantee.claim.specification == "safety"
    assert proven.answer([11.75])[0] == 4.75 and proven.contains([10.5], 3)
    with pytest.raises(PlanNotProven, match="safe end"):
        check_plan(s, SetPlan([Box([10], [12.5])], []), SAFE, pieces)


def test_a_new_rule_can_be_added(monkeypatch):
    monkeypatch.setattr(plans_module, "_RULES", dict(plans_module._RULES))
    register_plan_rule("trust", lambda step: True, lambda step: ({"next": 0.0}, True, "said so"))
    assert plan_rules() == ("linear", "boxes", "trust")
    assert check_plan(room(), HAND, rule="trust").used == ("trust", "trust")
    with pytest.raises(ValueError):
        register_plan_rule("trust", None, None)


# ------------------------------------------------------------------------------ planning again

N = 4


def cheapest(x, spare=1e-6):
    """The least total input over N steps, from a linear program over (v_k, lo_k, hi_k), with the
    rule u = v_k - 0.4 x: without feedback the sets would get wider than the end [10, 12]. The next
    state is 0.4 x + v_k + w. ``spare``: the room left for rounding."""

    def row(k=None, v=0.0, lo=0.0, hi=0.0):
        r = np.zeros((3, N + 1))
        r[:, k] = v, lo, hi
        return r

    A, b, A_eq, b_eq = [], [], [], []
    A_eq += [row(0, lo=1), row(0, hi=1)]
    b_eq += [x[0], x[0]]
    for k in range(N):
        A_eq += [row(k, 1, lo=0.4) - row(k + 1, lo=1), row(k, 1, hi=0.4) - row(k + 1, hi=1)]
        b_eq += [0.5 + spare, -0.5 - spare]
        A += [row(k, -1, hi=0.4), row(k, 1, lo=-0.4), row(k + 1, lo=-1)]
        b += [-spare, 4 - spare, -10 - spare]
    A.append(row(N, hi=1))
    b.append(12 - spare)
    cost = sum(row(k, 1, -0.2, -0.2) for k in range(N))
    flat = [np.array([r.ravel() for r in M]) for M in (A, A_eq)]
    r = linprog(cost.ravel(), flat[0], b, flat[1], b_eq, (None, None))
    if r.status != 0:
        return None
    v, lo, hi = r.x.reshape(3, N + 1)
    sets = [Box(x, x)] + [Box([a], [c]) for a, c in zip(lo[1:], hi[1:])]
    return SetPlan(sets, [AffineFeedback([[-0.4]], [a]) for a in v[:N]])


class Sometimes:
    """A planner that works only in the steps of ``good``."""

    def __init__(self, good, bad):
        self.good, self.bad, self.t = good, bad, -1

    def __call__(self, x):
        self.t += 1
        return cheapest(x) if self.t in self.good else self.bad(x)


def crash(x):
    raise RuntimeError("no licence")


def wrong(x):
    plan = cheapest(x)
    return SetPlan(plan.sets, [[0.0]] * N)


def nan(x):
    return SetPlan([Box(x, x), Box([10], [12])], [[np.nan]])


def run(controller, x, W):
    out = []
    for w in W:
        step = controller.step([x])
        out.append((x, step))
        x = 0.8 * x + float(step.input[0]) + w
    return out, x


@pytest.mark.parametrize("bad", [crash, wrong, nan, lambda x: None, lambda x: 7])
def test_the_old_plan_carries_on_when_planning_fails(bad):
    s = room()
    rng = np.random.default_rng(0)
    controller = PlanningController(s, Sometimes({0, 1, 9}, bad), kept(s), SAFE)
    for W in ([-0.5] * 14, [0.5] * 14, rng.uniform(-0.5, 0.5, 14)):
        controller.reset()
        controller.planner.t = -1
        out, last = run(controller, 14.0, W)
        assert min([x for x, _ in out] + [last]) >= 10 - 1e-9
        assert [p.source for _, p in out] == (
            ["new"] * 2 + ["old"] * 3 + ["end"] * 4 + ["new"] + ["old"] * 3 + ["end"]
        )
        assert not any(p.unexpected for _, p in out)
        assert out[2][1].why and not out[0][1].why


def test_planning_again_saves_input():
    """Against the worst noise nothing is saved; with less noise, planning again is cheaper."""
    s = room()
    always = PlanningController(s, cheapest, kept(s), SAFE)
    once = PlanningController(s, Sometimes({0}, crash), kept(s), SAFE)
    W = [0.5, 0.25] * 5
    used = [sum(float(p.input[0]) for _, p in run(c, 14.0, W)[0]) for c in (always, once)]
    assert used[0] < used[1] - 0.5


def test_no_plan_at_the_start_and_a_wrong_model():
    s = room()
    with pytest.raises(NoSafePlan, match="no old plan"):
        PlanningController(s, crash, kept(s), SAFE).act([14.0])
    c = PlanningController(s, Sometimes({0}, crash), kept(s), SAFE)
    c.act([14.0])
    with pytest.raises(NoSafePlan, match="wrong"):  # expected 10 to 11, a window was opened
        c.act([9.0])
    c = PlanningController(s, cheapest, kept(s), SAFE)
    c.act([14.0])
    step = c.step([20.0])  # a new plan exists, but the jump is reported
    assert step.source == "new" and step.unexpected


def test_the_state_must_be_a_number():
    c = PlanningController(s := room(), cheapest, kept(s), SAFE)
    c.act([14.0])
    with pytest.raises(NoSafePlan):
        c.act([np.nan])


def test_safe_starts_are_where_a_plan_exists():
    s = room()
    starts = PlanningController(s, cheapest, kept(s), SAFE).starts
    # below 10 the state itself is not safe; with u = 0 four steps bring 60 only to 24.6
    assert list(starts.contains([9.9, 10.1, 14.0, 20.0, 60.0])) == [False, True, True, True, False]
    assert starts.contains([14.0]) is True
    assert starts.plan_from([14.0]).contains([14.0]) and starts.plan_from([9.0]) is None
    assert starts.guarantee.claim.specification == "safety"
    assert starts.dim == 1 and starts.to_dict()["type"] == "plan_exists"


def test_the_controller_needs_an_end_that_is_safe():
    s = room()
    with pytest.raises(NoSafePlan, match="no safe end"):
        PlanningController(s, cheapest, None, SAFE).step([12.0])
    with pytest.raises(CertificateNotProven):  # [10, 12] is not above 10.5
        PlanningController(s, cheapest, kept(s), Box([10.5], [np.inf]))


def test_the_confidence_of_the_end_is_kept():
    c = kept(s := room())
    unsure = type(c)(c.problem, Evidence(confidence=0.95), c.slacks, c.rule)
    controller = PlanningController(s, cheapest, SafeEnd(unsure), SAFE, tol=0)
    assert controller.guarantee.overall_confidence() == pytest.approx(0.95)
    plan = controller.step([14.0]).plan
    assert plan.guarantee.overall_confidence() == pytest.approx(0.95)
    assert plan.to_dict()["used"] == ["linear"] * N


# ------------------------------------------------------ faults found by the independent review


def plain(w=0.1, X=100.0, U=4.0):
    """x+ = x + u + w, and the end |x| <= 1 with u = -x."""
    s = LinearSystem([[1.0]], [[1.0]], Box([-X], [X]), Box([-U], [U]), E=[[1.0]],
                     disturbance=Box([-w], [w]))  # fmt: skip
    V = MaxAffine.distance([0.0])
    return s, check_certificate(s, V, barrier_decrease(1.0), AffineFeedback([[-1.0]], [0.0]))


def test_the_first_set_must_really_contain_the_state():
    """|x| <= 0.5 with tiny rows: Polytope.contains says yes to 9.95 by its fixed tolerance."""
    s, end = plain()
    tiny = Polytope([[1e-10], [-1e-10]], [0.5e-10, 0.5e-10])
    assert tiny.contains([9.95])
    c = PlanningController(
        s, lambda x: SetPlan([tiny, Box([-0.7], [0.7])], [[0.0]]), end, Box([-10], [10])
    )
    assert not c.starts.contains([9.95]) and c.starts.contains([0.4])


@pytest.mark.parametrize(
    "rule",
    [
        AffineFeedback([[1.0], [0.0]], [0.0, 0.0]),
        [1.0, 1.0],
        AffineFeedback([[0.1, 0.0]]),
        AffineFeedback([[0.1]], [1.0], [[7.0]]),
        PieceInputs([[-4.0]], [[4.0]], [[0.0, 0.0]], [[0.0, 0.0]]),
        [np.nan, 0.0],
    ],
)
def test_an_input_rule_of_the_wrong_size_is_refused(rule):
    s, _ = plain()
    with pytest.raises(ValueError):
        check_plan(s, SetPlan([Box([-4], [4]), Box([-9], [9])], [rule]))


def test_boxes_do_not_overrule_an_exact_no():
    M = 1e16  # x+ = x - M + u from M with u = 1 is 1, but M + 1 is M in floats
    s = LinearSystem([[1.0]], [[1.0]], Box([-np.inf], [np.inf]), Box([-4], [4]), c=[-M])
    plan = SetPlan([Box([M], [M]), Box([-0.5], [0.5])], [[1.0]])
    for rule in (None, "linear", "boxes"):
        with pytest.raises(PlanNotProven):
            check_plan(s, plan, rule=rule)


def test_a_far_limit_does_not_widen_the_near_one():
    s, end = plain(X=1e9, U=1e9)
    wide = Box([-1e9], [1.0])
    with pytest.raises(PlanNotProven):  # 0 + 1.8 + 0.1 = 1.9 > 1
        check_plan(s, SetPlan([Box([0], [0]), wide], [[1.8]]), wide, None)


def test_an_end_without_an_input_is_refused_at_once():
    s = LinearSystem([[0.5]], [[1.0]], Box([-np.inf], [np.inf]), Box([0.0], [np.inf]))
    end = check_certificate(s, MaxAffine([[-1.0]], [0.0]), barrier_decrease(0.0))
    with pytest.raises(TypeError, match="no controller"):
        PlanningController(s, crash, end, Box([0.0], [np.inf]))


class Fixed:
    """An input rule of the user, which can be changed."""

    def __init__(self, u):
        self.u = u

    def answer(self, x, v=None):
        return np.array([self.u])

    def bounds(self, x_lo, x_hi, v_lo, v_hi):
        u = np.full((len(x_lo), 1), self.u)
        return u, u


def test_a_rule_changed_later_does_not_reach_the_proven_plan():
    s, _ = plain()
    rule = Fixed(0.5)
    proven = check_plan(s, SetPlan([Box([0], [0]), Box([0], [1])], [rule]))
    rule.u = 4.0
    assert proven.used == ("boxes",) and proven.answer([0.0])[0] == 0.5


def test_the_allowance_of_the_check_is_also_that_of_the_run():
    s = LinearSystem([[0.5]], [[1.0]], Box([-100], [100]), Box([0], [9]), E=[[1.0]],
                     disturbance=Box([-0.5], [0.5]))  # fmt: skip
    sets = [Box([12], [12]), Box([10.5], [11.49]), Box([10], [12])]
    plans = iter([SetPlan(sets, [[5.0], [5.5]])])
    c = PlanningController(s, lambda x: next(plans, None), kept(s, 0.5), SAFE, tol=1e-3)
    c.act([12.0])
    assert c.step([11.5]).source == "old"


def test_rounded_sets_are_named_for_inputs_and_controllers():
    s = LinearSystem([[1.0]], [[1.0]], Box([-9], [9]), Zonotope([0.0], [[1.0, 0.5]]))
    g = check_plan(s, SetPlan([Box([0], [0]), Box([0], [2])], [[1.0]])).guarantee
    assert [a.name for a in g.assumptions] == ["rounded_set"]
    s, end = plain()

    def planner(x):
        return SetPlan([Box(x, x), Zonotope([0.0], [[0.9]])], [-x])

    assert PlanningController(s, planner, end).starts.contains([0.5])
    assert not PlanningController(s, planner, end, tol=0).starts.contains([0.5])


def test_a_rule_that_stops_is_no_crash():
    s = Doubling()
    s.state_space = Box([0], [np.inf])
    with pytest.raises(PlanNotProven, match="bounded sets") as e:
        check_plan(s, SetPlan([Box([0], [np.inf]), Box([0], [np.inf])], [[0.0]]))
    assert e.value.step == 0


def only_here(x):
    return SetPlan([Box(x, x)], [])


def test_a_far_limit_does_not_widen_the_end():
    s, _ = plain(X=1e9)
    V = MaxAffine.distance([0.0])
    end = check_certificate(s, V, barrier_decrease(1.8), AffineFeedback([[-1.0]], [1.6]))
    with pytest.raises(CertificateNotProven, match="not proven to be safe"):
        PlanningController(s, only_here, end, Box([-1e9], [1.0]))  # 1.8 is not below 1
    s = LinearSystem(s.A, s.B, s.state_space, Box([-1e9], [1.0]), E=s.E, disturbance=s.disturbance)
    with pytest.raises(CertificateNotProven, match="input"):  # the input 1.8 is not below 1
        check_certificate(s, V, barrier_decrease(1.8), AffineFeedback([[-1.0]], [0.0]))


def test_with_tol_0_a_start_just_outside_the_end_is_refused():
    s, end = plain()
    near = [[1.0], [1.0 + 5e-10]]
    assert list(PlanningController(s, only_here, end).starts.contains(near)) == [True, True]
    strict = PlanningController(s, only_here, end, tol=0)
    assert not strict.guarantee.conditional()
    assert list(strict.starts.contains(near)) == [True, False]
    V = MaxAffine([[1.0], [-1.0]], [1e9, 1e9])  # at most 1e9 + 1 for |x| <= 1
    s, _ = plain(w=0.0)
    end = check_certificate(s, V, barrier_decrease(1e9 + 1), AffineFeedback([[-1.9]], [0.0]))
    for tol in (0, 1e-9):
        assert not PlanningController(s, only_here, end, tol=tol).starts.contains([1.9])


def test_a_union_can_be_reached_after_cutting():
    s = LinearSystem([[1.0]], [[1.0]], Box([-9], [9]), Box([-1], [1]))
    after = UnionSet([Box([-0.5], [1.0]), Box([0.9], [2.5])])
    assert check_plan(s, SetPlan([Box([0], [2]), after], [[0.0]])).used == ("boxes",)


def test_an_empty_first_set_with_a_rule():
    nothing = Polytope([[1.0], [-1.0]], [0, -1])
    with pytest.raises(PlanNotProven, match="empty"):
        check_plan(room(), SetPlan([nothing, Box([0], [1])], [[0.0]]))


# ------------------------------------------------------------------ plans that return (R-0394)

DOUBLE = LinearSystem(  # x+ = 2x + u + w
    [[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]), E=[[1.0]], disturbance=Box([-0.4], [0.4])
)
EDGES = np.linspace(-1, 1, 5)  # four pieces of width 0.5: 2 * 0.5 + 0.8 = 1.8 < 2
FOUR = PieceInputs(EDGES[:-1, None], EDGES[1:, None], *[-(EDGES[:-1] + EDGES[1:])[:, None]] * 2)
KEPT = Box([-1], [1])


def returning():
    """From 1.5 into [-1, 1], which is kept."""
    return SetPlan([Box([1.5], [1.5]), KEPT, KEPT], [[-3.0], FOUR], loop=1)


def test_a_plan_that_returns_is_safe_for_ever():
    plan = returning()
    proven = check_plan(DOUBLE, plan, Box([-1], [2]))
    g = proven.guarantee
    assert g.claim.specification == "safety" and "R-0394" in g.results
    assert proven.slacks[-1]["loop"] == 0 and plan.to_dict()["loop"] == 1
    assert [plan.place(k) for k in range(5)] == [0, 1, 1, 1, 1]
    for wrong in (proven.answer, proven.contains):
        with pytest.raises(ValueError, match=">= 0"):
            wrong([0.0], -1)
    x = np.array([1.5])
    for k in range(30):  # the worst disturbance each time
        assert proven.contains(x, k)
        u = proven.answer(x, k)
        x = 2 * x + u + (0.4 if x[0] >= 0 else -0.4)
    # without the loop only two steps are claimed
    short = check_plan(DOUBLE, SetPlan(plan.sets, plan.rules), Box([-1], [2]))
    assert short.guarantee.claim.steps == 2


def test_the_last_set_must_lie_in_the_one_to_which_the_plan_returns():
    # 0.5 -> [0, 1] -> [-0.9, 0.9], in [-1, 1]: the last set is larger than the one before
    three = PieceInputs(EDGES[2:4, None], EDGES[3:, None], [[-0.5], [-1.5]], [[-0.5], [-1.5]])
    sets = [Box([0.5], [0.5]), Box([0], [1]), KEPT]
    good = SetPlan(sets, [[-0.5], three])
    check_plan(DOUBLE, good)
    with pytest.raises(PlanNotProven, match="returns") as e:
        check_plan(DOUBLE, SetPlan(sets, [[-0.5], three], loop=1))
    assert e.value.slacks["loop"] == -1
    grown = Box([-1 - 1e-12], [1 + 1e-12])
    late = SetPlan([KEPT, grown], [FOUR], loop=0)
    with pytest.raises(PlanNotProven, match="returns"):
        check_plan(DOUBLE, late)
    for loop in (-1, 1, 0.5):
        with pytest.raises(ValueError, match="number of a step"):
            SetPlan([KEPT, KEPT], [FOUR], loop=loop)


def test_every_rest_of_a_returning_plan_is_proven():
    turn = LinearSystem([[-1.0]], [[1.0]], Box([-9], [9]), Box([-1], [1]))
    B, C = Box([1], [2]), Box([-2], [-1])
    plan = SetPlan([Box([2], [2]), C, B, C, B], [[0.0]] * 4, loop=2)
    assert check_plan(turn, plan, UnionSet([B, C])).guarantee.claim.specification == "safety"
    for k in range(plan.steps + 1):
        rest = plan.rest(k)
        assert rest.sets[0] == plan.sets[plan.place(k)]
        check_plan(turn, rest, UnionSet([B, C]))
        for j in range(6):
            assert rest.sets[rest.place(j)] == plan.sets[plan.place(k + j)]
    with pytest.raises(PlanNotProven):  # returns to the wrong half
        check_plan(turn, SetPlan(plan.sets, plan.rules, loop=1), UnionSet([B, C]))


def test_what_is_repeated_gets_no_allowance_for_rounding():
    """x+ = 2x - 1 near 1: a miss that is allowed once doubles in every round."""
    double = LinearSystem([[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]))
    tiny = Box([1 - 1e-13], [1 + 1e-13])
    once = check_plan(double, SetPlan([tiny, tiny], [[-1.0]]), tol=1e-9)
    assert once.guarantee.conditional()  # one step: allowed, and named
    for sets, loop in [([tiny, tiny], 0), ([tiny, tiny, tiny], 1), ([tiny, tiny, tiny], 0)]:
        with pytest.raises(PlanNotProven):
            check_plan(double, SetPlan(sets, [[-1.0]] * (len(sets) - 1), loop=loop), tol=1e-9)
    assert not check_plan(DOUBLE, returning(), tol=1e-9).guarantee.conditional()


def test_a_model_with_boxes_of_its_own_needs_room_when_the_plan_returns():
    """x+ = 3x + u + w with plain floats: a box that is kept but for 1e-16 is left at last."""

    class Plain:
        def successor_box(self, lo, hi, u_lo, u_hi):
            return 3 * np.asarray(lo) + u_lo - 0.1, 3 * np.asarray(hi) + u_hi + 0.1

    system = DataDrivenSystem(Box([-9], [9]), Box([-9], [9]), model=Plain())
    e = np.linspace(-1, 1, 7)[:, None]  # six pieces of width 1/3: 3 * 1/3 + 0.2 = 1.2
    u = -1.5 * (e[:-1] + e[1:])
    u[-1] = 1 - 3.1  # the upper end of the last piece goes to 1, up to rounding
    pieces = PieceInputs(e[:-1], e[1:] + 1e-15, u, u)
    kept = Box([-1], [1 + 1e-15])
    check_plan(system, SetPlan([kept, kept], [pieces]))  # one step
    with pytest.raises(PlanNotProven, match="next"):
        check_plan(system, SetPlan([kept, kept], [pieces], loop=0))
    u = -1.5 * (e[:-1] + e[1:])
    g = check_plan(
        system, SetPlan([kept, kept], [PieceInputs(e[:-1], e[1:] + 1e-15, u, u)], loop=0)
    ).guarantee
    assert "made larger by 1e-09" in g.note
    assert g.conditional() and "model_rounding" in [a.name for a in g.assumptions]
    loop = SetPlan([kept, kept], [PieceInputs(e[:-1], e[1:] + 1e-15, u, u)], loop=0)
    controller = PlanningController(system, lambda x: loop, tol=0)
    assert controller.step([0.5]).source == "new" and controller.guarantee.conditional()


def test_a_set_lies_in_itself():
    """Rows that are rounded outwards and inwards must not hide this."""
    rng = np.random.default_rng(0)
    follow = LinearSystem(
        np.zeros((2, 2)), np.eye(2), Box([-9] * 2, [9] * 2), Box([-4] * 2, [4] * 2)
    )
    for _ in range(10):
        c = rng.uniform(-1, 1, 2)
        for S in (Zonotope(c, rng.uniform(-1, 1, (2, 4))),
                  Polytope.from_vertices(c + rng.uniform(-1, 1, (6, 2)))):  # fmt: skip
            middle = np.mean(S.vertices(), axis=0) if isinstance(S, Polytope) else c
            plan = SetPlan([S, S, S], [middle] * 2, loop=1)
            assert check_plan(follow, plan).slacks[-1]["loop"] == 0
            check_plan(follow, plan.rest(1))


def test_the_first_set_is_named_when_the_plan_returns_to_it():
    """Turning a zonotope into rows rounds. This also counts for the set to which a plan returns."""
    shrink = LinearSystem(
        0.25 * np.eye(2), np.eye(2), Box([-8] * 2, [8] * 2), Box([-4] * 2, [4] * 2)
    )
    Z = Zonotope([0, 0], [[1.0, 0.3], [0.1, 0.7]])
    small = Box([-0.4] * 2, [0.4] * 2)
    plan = SetPlan([Z, small], [[0.0, 0.0]], loop=0)
    assert "rounded_set" in [a.name for a in check_plan(shrink, plan).guarantee.assumptions]


def test_a_plan_that_returns_needs_a_system_that_stays_the_same():
    """The second system pushes twice as hard: the first one keeps [-1, 1], the second does not."""
    harder = LinearSystem(
        [[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]), E=[[1.0]], disturbance=Box([-0.8], [0.8])
    )
    for schedule in (SystemSchedule([DOUBLE] * 3, after=harder), SystemSchedule([], after=DOUBLE),
                     SystemSchedule([DOUBLE] * 9)):  # fmt: skip
        with pytest.raises(ValueError, match="stays the same"):
            check_plan(schedule, returning())
        with pytest.raises(ValueError, match="safe end"):
            PlanningController(schedule, lambda x, t: returning())
    controller = PlanningController(DOUBLE, lambda x: returning() if x[0] == 1.5 else None)
    controller.act([1.5])
    with pytest.raises(ValueError, match="safe end"):
        controller.update(SystemSchedule([], after=harder))
    assert controller.system is DOUBLE and controller.step([0.3]).source == "old"
    # a better description that stays the same: the old plan is still proven
    calm = LinearSystem(
        [[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]), E=[[1.0]], disturbance=Box([-0.1], [0.1])
    )
    controller.update(calm)
    assert controller.system is calm and controller.step([0.3]).source == "old"
    controller.update(harder, keep_plan=False)  # the old description was wrong
    with pytest.raises(NoSafePlan):
        controller.step([0.3])


def test_a_schedule_refuses_a_returning_plan_and_keeps_the_end():
    system = room()
    set_ = Box([11.0], [11.5])  # 0.8 x + 2.3 +- 0.5 gives [10.6, 12]: only the kind of plan counts
    plan = SetPlan([set_, set_], [[2.3]], loop=0)
    controller = PlanningController(
        SystemSchedule(after=system), lambda x, t: plan, kept(system), SAFE
    )
    new, why = controller.propose([11.2])
    assert new is None and "stays the same" in why


def test_a_planner_is_told_the_inputs_and_the_new_run():
    class Planner:
        told = ()

        def __call__(self, x):
            return returning() if x[0] == 1.5 else None

        def applied(self, u):
            self.told = (*self.told, float(u[0]))

        def reset(self):
            self.told = ()

    planner = Planner()
    controller = PlanningController(DOUBLE, planner)
    controller.propose([1.5])  # only a question
    assert planner.told == ()
    controller.act([1.5]), controller.act([0.3])
    assert planner.told == (-3.0, -0.5)
    controller.reset()
    assert planner.told == ()
    planner.applied = lambda: None  # an error there does no harm
    with pytest.warns(UserWarning, match="applied"):
        assert controller.act([1.5]) == -3
    controller.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert controller.act([1.5]) == -3


def test_many_pieces_that_miss_a_little_are_refused_quickly():
    grid = np.array(list(product(*[np.linspace(-1, 1, 5)[:-1]] * 4)))
    lo, hi = grid, grid + 0.5
    assert _covered([-1] * 4, [1] * 4, lo, hi)
    assert not _covered([-1] * 4, [1] * 4, lo, hi - 1e-9)
    assert not _covered([-1] * 4, [1] * 4, lo, hi, most=10)  # gave up: not shown


def test_a_controller_whose_plans_bring_their_own_end():
    calls = []

    def once(x):
        calls.append(x)
        return returning() if len(calls) == 1 else None

    controller = PlanningController(DOUBLE, once, safe=Box([-1], [2]))
    x, rng = np.array([1.5]), np.random.default_rng(0)
    for k in range(40):
        step = controller.step(x)
        assert step.source == ("new" if k == 0 else "old") and not step.unexpected
        x = 2 * x + step.input + rng.choice([-0.4, 0.4])
        assert np.all(KEPT.contains(x))
    g = controller.guarantee
    assert "R-0394" in g.results and g.claim.specification == "safety"


def test_pieces_cover_a_set_together():
    """The sides are whole numbers, so the points at multiples of 1/2 decide."""
    rng, yes = np.random.default_rng(0), 0
    for _ in range(400):
        n, k = rng.integers(1, 4), rng.integers(1, 7)
        lo, a = rng.integers(0, 3, n), rng.integers(0, 4, (k, n)).astype(float)
        hi, b = lo + rng.integers(0, 3, n), a + rng.integers(0, 4, (k, n))
        axes = [np.arange(2 * p, 2 * q + 1) / 2 for p, q in zip(lo, hi)]
        points = np.array(list(product(*axes)))[:, None, :]
        true = np.all(np.any(np.all((a <= points) & (points <= b), axis=2), axis=1))
        assert _covered(lo, hi, a, b) == true
        yes += true
    assert 50 < yes < 350
    gap = [[0.0], [np.nextafter(0.5, 1)]], [[0.5], [1.0]]  # nothing holds the numbers between
    assert not _covered([0], [1], *map(np.array, gap))
