"""What the controller sees: one class for bounded errors, random errors, late and lost readings."""

import numpy as np
import pytest

import ddma
from ddma.core import (
    REACHED_AND_KNOWN,
    Box,
    BoxMeasurement,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    KnowledgeController,
    MeasuredController,
    Measurement,
    NoisySensor,
    Observation,
    ReadingLosses,
    SpecificationSatisfied,
    StochasticSystem,
    UniformNoise,
    build_knowledge_abstraction,
    build_measured_abstraction,
    carry_over,
    cells_inside,
    interval_abstraction,
    seen_by,
    sensed_abstraction,
)
from ddma.methods.interval_reachability import MonotoneReachability
from ddma.methods.late_readings import LostReadings, late_reach_avoid_known, late_safety
from ddma.methods.networked_control import NetworkDelays
from ddma.synthesis.noisy_systems import plan_bounds

X = Box([0.0], [12.0])
SAFE, TARGET = Box([1.0], [11.0]), Box([7.0], [12.0])
INPUTS = np.array([[-1.5], [0.0], [1.5]])


def oracle(w):
    """x+ = x + u + w with |w| at most ``w``."""
    return MonotoneReachability(
        lambda x, u, w: x + u + w, eps=[0], delta=[0], W=Box([-w], [w]), origin="increasing"
    )


ORACLE = oracle(0.4)
BOUNDED = BoxMeasurement(1, 0.3)
UNIFORM = NoisySensor(UniformNoise(Box([-0.3], [0.3])))
NORMAL = NoisySensor(GaussianNoise(0.0, std=[0.3]))
ONE_LOST = ReadingLosses.in_a_row(1)


# ----------------------------------------------------------- the same questions for each sensor
def test_the_room_thermometer():
    """It shows 19.9 and is wrong by at most 0.3: the room has between 19.6 and 20.2 degrees."""
    room = Box([0.0], [40.0])
    for sensor in (BOUNDED, UNIFORM):
        lo, hi, ok = Observation(sensor).possible_states([[19.9]], [[19.9]], room)
        assert ok[0] and lo[0, 0] == pytest.approx(19.6) and hi[0, 0] == pytest.approx(20.2)
    lo, hi, ok = Observation(NORMAL).possible_states([[19.9]], [[19.9]], room)
    assert ok[0] and lo[0, 0] == 0.0 and hi[0, 0] == 40.0  # every state stays possible
    lo, hi, ok = Observation().possible_states([[19.9]], [[19.9]], room)
    assert ok[0] and lo[0, 0] == hi[0, 0] == 19.9


def random_sensors():
    E = Box([-0.1], [0.2])
    V = UniformNoise(Box([-0.5], [0.3]))
    return {
        "box": BoxMeasurement(2, Box([-0.2, 0.0], [0.1, 0.3])),
        "second only": BoxMeasurement(2, 0.2, measured=(1,)),
        "whole state": NoisySensor(UniformNoise(Box([-0.1, 0.0], [0.2, 0.4])), offset=None),
        "first only": NoisySensor.linear([[1.0, 0.0]], V, offset=E),
        "mixture": NoisySensor.linear([[2.0, -1.5]], V, offset=E, scale=0.5),
        "cut off": NoisySensor.linear(
            [[-1.0, 0.5]], GaussianNoise(0.0, std=[1.0], support=Box([-0.4], [0.6]))
        ),
        "noise grows": NoisySensor(
            V,
            lambda x, u: x[:, :1] * x[:, 1:],
            lambda a, b, c, d: (a[:, :1] * a[:, 1:], b[:, :1] * b[:, 1:]),
            scale=lambda x, u: x[:, 1:],
            scale_box=lambda a, b, c, d: (a[:, 1:], b[:, 1:]),
            n_x=2,
        ),
    }


@pytest.mark.parametrize("name", random_sensors())
def test_answers_hold_for_drawn_readings(name):
    sensor, rng = random_sensors()[name], np.random.default_rng(3)
    assert isinstance(sensor, Measurement)
    seen, space = Observation(sensor), Box([0.0, 0.0], [2.0, 3.0])
    x = rng.uniform(space.lo, space.hi, (3000, 2))
    y = seen.read(x, rng)
    assert y.shape == (3000, sensor.n_y)
    lo, hi, ok = seen.possible_states(y - 0.01, y + 0.01, space)
    assert ok.all() and np.all((lo <= x) & (x <= hi))
    lo, hi = seen.possible_readings(x, x)
    assert np.all((lo <= y + 1e-12) & (y <= hi + 1e-12))
    # chances over one cell: the share of any one state lies between them
    cell = np.array([[0.5, 1.0]]), np.array([[1.0, 1.5]])
    a = rng.uniform(-3, 3, (40, sensor.n_y))
    b = a + rng.uniform(0.2, 6, a.shape)
    least, most = (p[0] for p in seen.chances(*cell, a, b))
    assert np.all((0 <= least) & (least <= most) & (most <= 1))
    for point in rng.uniform(cell[0][0], cell[1][0], (5, 2)):
        r = seen.read(np.tile(point, (4000, 1)), rng)
        share = np.mean(np.all((r[:, None] >= a) & (r[:, None] <= b), axis=2), axis=0)
        assert np.all(share >= least - 0.04) and np.all(share <= most + 0.04)
        if isinstance(sensor, BoxMeasurement):  # certain, not only likely
            assert np.all(share[least == 1] == 1) and np.all(share[most == 0] == 0)


def test_unmeasured_coordinate_and_impossible_reading():
    space = Box([0.0, 0.0], [2.0, 3.0])
    only = Observation(NoisySensor.linear([[1.0, 0.0]], UniformNoise(Box([-0.3], [0.3]))))
    same = Observation(BoxMeasurement(2, 0.3, measured=(0,)))
    y = np.array([[-0.2], [1.0], [2.25], [2.5]])
    for a, b in zip(only.possible_states(y, y, space), same.possible_states(y, y, space)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert only.possible_states(y, y, space)[2].tolist() == [True, True, True, False]


def test_chances_of_an_error_with_a_hard_limit():
    least, most = BOUNDED.box_range([[2.0]], [[3.0]], [[1.0], [2.0], [3.2], [3.4]], [[4.0]] * 4)
    assert least.tolist() == [[1.0, 0.0, 0.0, 0.0]] and most.tolist() == [[1.0, 1.0, 1.0, 0.0]]


# ------------------------------------------------------- methods take either kind of sensor
def test_bounded_noise_in_the_worst_case_methods():
    a, b = (build_measured_abstraction(ORACLE, s, X, INPUTS, [40]) for s in (BOUNDED, UNIFORM))
    won = [ddma.safety(m, cells_inside(m, SAFE)) for m in (a, b)]
    assert won[0].domain.any() and np.array_equal(won[0].domain, won[1].domain)
    rng = np.random.default_rng(0)
    c = MeasuredController(won[1])
    xs, _, _ = c.closed_loop([5.0], lambda x, u: x + u + rng.uniform(-0.4, 0.4), 200, rng)
    assert np.all((xs >= 1) & (xs <= 11))
    a, b = (
        build_knowledge_abstraction(ORACLE, Observation(s, ONE_LOST), X, INPUTS, [20], [40])
        for s in (BOUNDED, UNIFORM)
    )
    won = [ddma.safety(m, m.inside(SAFE)).domain for m in (a, b)]
    assert won[0].any() and np.array_equal(*won)


def test_memory_with_a_sensor_that_mixes_two_coordinates():
    """Only the difference of a place and a slowly pushed second place is read, with bounded
    noise. The true state never leaves the box that the controller keeps."""
    o = MonotoneReachability(
        lambda x, u, w: np.stack([x[..., 0] + u[..., 0] + w[..., 0], x[..., 1]], -1),
        eps=[0, 0], delta=[0], W=Box([-0.1], [0.1]), origin="increasing",
    )  # fmt: skip
    space, rng = Box([0.0, 0.0], [6.0, 2.0]), np.random.default_rng(2)
    sensor = NoisySensor.linear([[1.0, -1.0]], UniformNoise(Box([-0.1], [0.1])))
    assert sensor.unmeasured == (0, 1) and UNIFORM.unmeasured == ()
    a = build_knowledge_abstraction(o, sensor, space, INPUTS / 3, [16], [24, 8])
    q = np.array([a.start[a.reading_cell(sensor.read(x, rng)[0])] for x in np.ones((50, 2))])
    x = np.ones((50, 2))
    for _ in range(12):
        for i in range(50):
            p = rng.choice(np.flatnonzero(a.enabled[q[i]])) if a.enabled[q[i]].any() else None
            if p is None:
                continue
            x[i, 0] += a.inputs[p, 0] + rng.uniform(-0.1, 0.1)
            q[i] = a.update(int(q[i]), int(p), a.reading_cell(sensor.read(x[i], rng)[0]))
        lo, hi = a.boxes(q)
        assert np.all((lo <= x) & (x <= hi))
    # the first place is known up to the second one (2.0), the error (0.2), the reading cell (0.51)
    # and rounding to the grid (0.5)
    assert np.all(hi[:, 0] - lo[:, 0] <= 3.25) and np.all(hi[:, 1] - lo[:, 1] == 2.0)


def test_noise_without_a_limit_is_refused_there():
    with pytest.raises(ValueError, match="hard limit.*sensed_abstraction"):
        build_measured_abstraction(ORACLE, NORMAL, X, INPUTS, [40])
    with pytest.raises(ValueError, match="hard limit"):
        build_knowledge_abstraction(ORACLE, NORMAL, X, INPUTS, [20], [40])


PUSH = FinitePointPartition([[-0.5], [0.0], [0.5]])
GRID = ddma.RectangularPartition.uniform


def cart():
    """x+ = x + u + noise on [0, 4], the noise uniform on [-0.5, 0.5]."""

    def step(x, u, w=None):
        return x + u

    system = StochasticSystem.from_nominal(
        DiscreteTimeSystem(
            step, state_space=Box([-np.inf], [np.inf]), input_space=FiniteSet(PUSH.points)
        ),
        UniformNoise(Box([-0.5], [0.5])),
        nominal_box=lambda lo, hi, u_lo, u_hi: (lo + u_lo, hi + u_hi),
    )
    return interval_abstraction(system, GRID([0.0], [4.0], [32]), PUSH)


def test_hard_limit_in_the_method_with_probabilities():
    """R-0303, item 1: a random system whose sensor has an error that an adversary picks."""
    safe = Box([0.0], [4.0])
    readings = GRID([-0.5], [4.5], [5])
    s = sensed_abstraction(cart(), BoxMeasurement(1, 0.2), readings, first_reading=True)
    r = plan_bounds(s, 4, safe=safe, start=GaussianNoise(2.0, std=[0.3]), search="beliefs")
    rng = np.random.default_rng(1)
    assert r.at([2.0])[0] > 0.8
    for x0 in (1.0, 2.0, 2.9):
        for error in (-0.2, 0.0, 0.2, None):  # None: drawn
            offset = None if error is None else lambda t, X, e=error: np.full_like(X, e)
            x, _ = r.controller.simulate(np.full((20_000, 1), x0), rng, offset=offset)
            share = np.mean(np.all((x >= 0) & (x <= 4), axis=(1, 2)))
            assert r.at([x0])[0] - 0.01 <= share <= r.at([x0])[1] + 0.01
    assert s.seen.sensor is s.sensor
    # reading the state itself is an error of 0
    exact = sensed_abstraction(cart(), None, readings, first_reading=True)
    q = plan_bounds(exact, 4, safe=safe, plan=r.controller.plan)
    assert np.all(q.lower >= r.lower - 1e-12)
    with pytest.raises(ValueError, match="coordinates"):
        sensed_abstraction(cart(), BoxMeasurement(2, 0.1), readings)


# ------------------------------------------------------------------------- losses and delays
def test_every_model_says_what_is_seen():
    grid = build_measured_abstraction(ORACLE, BOUNDED, X, INPUTS, [40])
    assert grid.seen.sensor is BOUNDED and not grid.seen.lossy
    lost = LostReadings(grid, ONE_LOST)
    assert lost.seen.sensor is BOUNDED and lost.seen.losses is ONE_LOST
    box = build_knowledge_abstraction(ORACLE, Observation(BOUNDED, ONE_LOST), X, INPUTS, [20], [40])
    assert box.seen.sensor is BOUNDED and box.losses is ONE_LOST
    c = late_safety(lost, NetworkDelays((0, 2), (0, 0)), cells_inside(grid, SAFE))
    assert c.seen.delay == 2 and c.seen.sensor is BOUNDED and c.seen.lossy
    assert c.seen.describe() == (
        "reads x1 within [-0.3, 0.3]; readings: at most 1 lost in a row; used 2 periods later"
    )
    assert seen_by(object()).exact and seen_by(object()).describe() == "reads the state"
    d = c.seen.to_dict()
    assert d["sensor"]["error_hi"] == [0.3] and d["delay"] == 2 and d["losses"]["lost"] == [1, -1]
    assert NORMAL.to_dict()["n_x"] == 1 and "random noise" in NORMAL.describe()


def test_nothing_is_dropped_silently():
    lossy, late = Observation(BOUNDED, ONE_LOST), Observation(BOUNDED, delay=1)
    for seen in (lossy, late):
        with pytest.raises(ValueError, match="late_readings"):
            build_measured_abstraction(ORACLE, seen, X, INPUTS, [40])
        with pytest.raises(ValueError, match="cannot handle"):
            sensed_abstraction(cart(), seen, GRID([-0.5], [4.5], [5]))
    with pytest.raises(ValueError, match="delay"):
        build_knowledge_abstraction(ORACLE, late, X, INPUTS, [20], [40])
    grid = build_measured_abstraction(ORACLE, BOUNDED, X, INPUTS, [40])
    with pytest.raises(ValueError, match="second loss pattern"):
        LostReadings(LostReadings(grid, ONE_LOST), ONE_LOST)
    with pytest.raises(TypeError, match="no sensor"):
        Observation(0.3)
    with pytest.raises(TypeError, match="ReadingLosses"):
        Observation(BOUNDED, 1)
    for delay in (-1, 0.5):
        with pytest.raises(ValueError, match="delay"):
            Observation(BOUNDED, delay=delay)
    look = NoisySensor(
        GaussianNoise(0.0, std=[1.0]), scale=lambda x, u: u, scale_box=lambda a, b, c, d: (c, d),
        uses_input=True,
    )  # fmt: skip
    with pytest.raises(ValueError, match="depend on the input"):
        build_measured_abstraction(ORACLE, look, X, INPUTS, [40])
    with pytest.raises(ValueError, match="depends on the input"):
        look.reading_box([[0.0]], [[1.0]])


# ------------------------------------------------------------------ reached, reached and known
def test_reached_and_known_has_its_own_name():
    known, reached = (
        SpecificationSatisfied(REACHED_AND_KNOWN),
        SpecificationSatisfied("reach_avoid"),
    )
    assert known.proves("reach_avoid") and known.proves(REACHED_AND_KNOWN)
    assert reached.proves("reach_avoid") and not reached.proves(REACHED_AND_KNOWN)
    assert not known.proves("safety")
    grid = build_measured_abstraction(ORACLE, BOUNDED, X, INPUTS, [40])
    box = build_knowledge_abstraction(ORACLE, BOUNDED, X, INPUTS, [20], [40])
    a = MeasuredController(ddma.reach_avoid(grid, cells_inside(grid, TARGET)))
    b = KnowledgeController(ddma.reach_avoid(box, box.inside(TARGET)))
    c = late_reach_avoid_known(grid, NetworkDelays(1, 0), cells_inside(grid, TARGET))
    for controller in (a, b, c):
        assert controller.guarantee.claim.specification == REACHED_AND_KNOWN
    assert "1 periods after" in c.guarantee.note
    s = late_safety(grid, NetworkDelays(1, 0), cells_inside(grid, SAFE))
    assert s.guarantee.claim.specification == "safety"
    # through a feedback refinement the controller sees the abstract state
    assert carry_over(REACHED_AND_KNOWN, grid.relation)


def test_random_readings_name_the_goal():
    s = sensed_abstraction(cart(), NORMAL, GRID([-0.5], [4.5], [5]))
    start, target = GaussianNoise(2.0, std=[0.1]), Box([3.0], [4.0])
    kw = dict(target=target, start=start, search="beliefs", limit=50)
    was_there = plan_bounds(s, 3, **kw)
    known = plan_bounds(s, 3, must_know=True, **kw)
    assert was_there.guarantee.claim.specification == "reach-avoid"
    assert known.guarantee.claim.specification == "reach-avoid-known"
    assert known.average <= was_there.average_ceiling


def test_reached_but_not_known():
    """R-0303, item 3: the room has 20.1 degrees, the target is 20 or more, the sensor shows
    19.9 and may be wrong by 0.3."""
    room = Box([10.0], [30.0])
    m = build_measured_abstraction(
        oracle(0.0), BOUNDED, room, INPUTS, [206]
    )  # fmt: skip
    warm = Box([20.0], [30.0])
    c = MeasuredController(ddma.reach_avoid(m, cells_inside(m, warm)))
    x, y = np.array([[20.1]]), np.array([19.9])
    assert BOUNDED.read(x, error=[[-0.2]])[0] == pytest.approx(y)
    assert 20.1 >= warm.lo[0] and not c.knows_reached(y)
    assert c.knows_reached([20.5]) and not c.knows_reached([20.2])


# ------------------------------------------------------------- repairs after the first review
def test_a_random_sensor_says_with_probability_one():
    for sensor, random in ((BOUNDED, False), (UNIFORM, True)):
        m = build_measured_abstraction(ORACLE, sensor, X, INPUTS, [40])
        c = MeasuredController(ddma.safety(m, cells_inside(m, SAFE)))
        assert ("probability 1" in c.guarantee.note) == random
        assert c.seen.sensor is sensor and seen_by(c) is c.seen


def test_reached_and_known_answers_reached():
    from ddma.core import Guarantee, SpecificationSatisfied
    from ddma.core.goal.answers import NO, YES, AnswerPiece, Answers
    from ddma.core.guarantee.guarantees import NoController

    grid, cells = GRID([0.0], [1.0], [2]), np.array([True, False])
    known = AnswerPiece(grid, cells, YES, Guarantee(SpecificationSatisfied(REACHED_AND_KNOWN)))
    assert len(Answers("reach_avoid", [known]).pieces) == 1
    reached = AnswerPiece(grid, cells, YES, Guarantee(SpecificationSatisfied("reach_avoid")))
    never = AnswerPiece(grid, cells, NO, Guarantee(NoController(REACHED_AND_KNOWN)))
    for goal, piece in ((REACHED_AND_KNOWN, reached), ("reach_avoid", never)):
        with pytest.raises(ValueError, match="cannot answer"):
            Answers(goal, [piece])


@pytest.mark.parametrize("gain, shift", [(1e-6, 1.0), (1e-3, 1.0), (1.0, 1e6), (None, 1e9)])
def test_no_state_is_lost_to_rounding(gain, shift):
    """States at which the extreme reading was taken stay in the box, also when a large offset
    cancels almost everything."""
    rng = np.random.default_rng(4)
    noise, E = UniformNoise(Box([-0.1], [0.1])), Box([shift], [shift + 0.1])
    s = (
        NoisySensor(noise, offset=E)
        if gain is None
        else NoisySensor.linear([[gain]], noise, offset=E)
    )
    space, x = Box([0.0], [10.0]), rng.uniform(0, 10, (500, 1))
    for e, v in ((E.lo, -0.1), (E.hi, 0.1)):
        y = (1.0 if gain is None else gain) * x + e + v
        lo, hi, ok = s.consistent_box(y, y, space)
        assert ok.all() and np.all((lo <= x) & (x <= hi))


def test_the_verdict_does_not_look_back():
    """0 -> 1 or 2, 1 -> 3, 2 -> 4, target {1, 4}. When the reading of instant 1 is lost, only
    the next one tells whether the target was reached then: not reached and known (R-0303)."""
    from ddma.core.finite_model.finite import ExplicitTransitions

    succ = [1, 2, 3, 4, 3, 4]  # of 0 (two), 1, 2, 3, 4
    plant = ExplicitTransitions(np.ones((5, 1), bool), [0, 2, 3, 4, 5, 6], succ)
    target = np.array([False, True, False, False, True])
    assert ddma.reach_avoid(plant, target).domain[0]
    lost = LostReadings(plant, ONE_LOST)
    inside = np.array([target[list(q)].all() for q in lost.sets])
    assert ddma.reach_avoid(lost, inside).domain[lost.single].tolist() == [
        False,
        True,
        True,
        False,
        True,
    ]
