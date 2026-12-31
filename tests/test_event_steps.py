"""Steps whose length the system decides (core part 11a, R-0275): conditions, the system with
events, intervals of durations and successors per cell, grid abstractions, time to target."""

import dataclasses
import pickle

import numpy as np
import pytest

import ddma
from ddma.core import (
    AnyMoment,
    Box,
    ChangeTrigger,
    ContinuousTime,
    ContinuousTimeSystem,
    DiscreteTime,
    Durations,
    EmptySet,
    EventRule,
    EventTime,
    Goal,
    LinearSystem,
    OracleTubes,
    Polytope,
    RateFlow,
    RelativeErrorTrigger,
    SetTrigger,
    StepView,
    TimeScope,
    UnionSet,
    carry_over,
    event_steps,
    event_system,
    interconnect,
    step_durations,
    time_scope,
    with_clock,
)
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.core.guarantee.intersample import register_speed_bound
from ddma.methods.durations import stack_durations
from ddma.methods.event_steps import EventGridAbstraction, build_event_abstraction
from ddma.methods.interval_reachability import MonotoneReachability

INF = np.inf
TANK = RateFlow(lambda u: [float(u[0])])
FULL = SetTrigger(Box([6.0], [INF]))  # the level has reached 6

# ------------------------------------------------------------------ a room with a heater
A_, B_, OUT = 0.05, 1.0, 10.0


def _room_rhs(x, u, w):
    return -A_ * (x - OUT) + B_ * u


register_speed_bound(
    _room_rhs,
    lambda s, Y: np.maximum(np.abs(-A_ * (Y.hi - OUT)), np.abs(-A_ * (Y.lo - OUT) + B_)),
)


def _room_flow(x, u, t, w=None):
    rest = OUT + B_ * np.asarray(u) / A_
    return rest + (np.asarray(x) - rest) * np.exp(-A_ * t)


class _RoomAt:
    exact = True

    def __init__(self, t):
        self.t = t

    def __call__(self, x, u=None, w=None):
        return _room_flow(x, u, self.t)


def _room_oracle(t):
    return MonotoneReachability(_RoomAt(t), [0], continuous=True, tau=t)


ROOM_X = Box([14.0], [24.0])
ROOM = ContinuousTimeSystem(_room_rhs, ROOM_X, Box([0.0], [1.0]), name="room")


# ------------------------------------------------------------------------------- records
def test_event_time_is_counted_but_has_no_clock():
    t = EventTime(shortest=0.1, longest=2, condition="c")
    assert isinstance(t, DiscreteTime) and t.period is None and t.durations is None
    assert t.to_dict() == {
        "type": "event_time", "shortest": 0.1, "longest": 2.0, "every": None, "condition": "c",
    }  # fmt: skip
    assert t != DiscreteTime() and DiscreteTime() != t
    assert t != EventTime(shortest=0.1, longest=2, condition="other")
    assert t == EventTime(shortest=0.1, longest=2.0, condition="c")
    for bad in ({}, {"shortest": 0.0, "longest": 1.0}, {"shortest": 2.0, "longest": 1.0},
                {"shortest": 1.0, "longest": INF}, {"shortest": 1.0, "longest": 2.0, "every": 0.0},
                {"shortest": 1.0, "longest": 2.0, "period": 1.0}):  # fmt: skip
        with pytest.raises(ValueError):
            EventTime(**bad)


def test_time_scope_of_events():
    rule = EventRule(FULL, 0.1, 5.0)
    S = event_system(TANK_SYSTEM, rule, flow=TANK.flow)
    s = time_scope(S)
    assert s.kind == "event_instants" and s.duration_range == (0.1, 5.0) and not s.all_times
    assert s.describe() == "at event instants (tau_k in [0.1, 5])"
    assert s.to_dict()["duration_range"] == [0.1, 5.0]
    assert time_scope(rule.time()).kind == "steps"
    assert "duration_range" not in TimeScope("steps").to_dict()


def test_rule_is_checked():
    with pytest.raises(TypeError):
        EventRule("full", 0.1, 1.0)
    with pytest.raises(ValueError):
        EventRule(FULL, 0.0, 1.0)
    with pytest.raises(ValueError, match="multiple"):
        EventRule(FULL, 0.1, 1.0, every=0.4)
    np.testing.assert_allclose(EventRule(FULL, 0.1, 0.5, every=0.2).checks(), [0.1, 0.3, 0.5])
    with pytest.raises(ValueError):
        EventRule(FULL, 0.1, 1.0).checks()
    for bad in ([0.0], [-1.0], [np.nan]):
        with pytest.raises(ValueError):
            ChangeTrigger(bad)
    with pytest.raises(ValueError):
        RelativeErrorTrigger(0.0)
    with pytest.raises(TypeError):
        SetTrigger(3.0)


def test_controller_durations_refuse_the_system_as_chooser():
    with pytest.raises(NotImplementedError, match="build_event_abstraction"):
        stack_durations([None], Durations((1.0,), chooser="system"))


# ------------------------------------------------------------------ one cell, by hand
TANK_SYSTEM = TANK.system(Box([0.0], [10.0]), Box([-3.0], [3.0]))


def test_tank_by_hand():
    # level between 3 and 4, inflow 2 per minute, a bell at 6: after (6-4)/2 = 1 to
    # (6-3)/2 = 1.5 minutes the bell rings, and the level is then exactly 6
    s = event_steps(TANK, EventRule(FULL, 0.5, 5.5), [[3.0]], [[4.0]], [2.0], pieces=1000)
    assert 1.0 - 0.0051 <= s.shortest[0] <= 1.0 and 1.5 <= s.longest[0] <= 1.5 + 0.0051
    assert np.all(s.lo == 6.0) and np.all(s.hi == 6.0)
    # one piece only: true, and rough
    s = event_steps(TANK, EventRule(FULL, 0.5, 5.5), [[3.0]], [[4.0]], [2.0], pieces=1)
    assert s.shortest[0] == 0.5 and s.longest[0] == 5.5


def test_event_before_the_shortest_wait():
    # the bell would ring after 1 to 1.5 minutes, but nobody listens before 2
    s = event_steps(TANK, EventRule(FULL, 2.0, 5.0), [[3.0]], [[4.0]], [2.0])
    assert s.shortest[0] == s.longest[0] == 2.0
    assert s.lo.min() == 7.0 and s.hi.max() == 8.0


def test_longest_wait_ends_the_step():
    s = event_steps(TANK, EventRule(FULL, 0.5, 1.25), [[3.0]], [[4.0]], [2.0], pieces=300)
    assert s.longest[0] == 1.25 and 0.99 <= s.shortest[0] <= 1.0
    ends = {(a, b) for a, b in zip(s.lo[:, 0, 0], s.hi[:, 0, 0])}
    assert ends == {(6.0, 6.0), (5.5, 6.0)}  # the bell, or time is up (not above 6 then)
    # no inflow: only time ends the step
    s = event_steps(TANK, EventRule(FULL, 0.5, 1.25), [[3.0]], [[4.0]], [0.0])
    assert s.shortest[0] == s.longest[0] == 1.25
    assert (s.lo.min(), s.hi.max()) == (3.0, 4.0)


def test_periodic_checks():
    # checks at 0.5, 1, 1.5, ...: levels at 1 are 5 to 6, at 1.5 they are 6 to 7
    rule = EventRule(FULL, 0.5, 5.5, every=0.5)
    s = event_steps(TANK, rule, [[3.0]], [[4.0]], [2.0])
    assert (s.shortest[0], s.longest[0]) == (1.0, 1.5)
    assert {(a, b) for a, b in zip(s.lo[:, 0, 0], s.hi[:, 0, 0])} == {(6.0, 6.0), (6.0, 7.0)}


def test_change_trigger_by_hand():
    s = event_steps(TANK, EventRule(ChangeTrigger([1.0]), 0.1, 2.0), [[3.0]], [[4.0]], [2.0],
                    pieces=190)  # fmt: skip
    # the change does not depend on where in the cell the run started: always half a minute
    assert 0.489 <= s.shortest[0] <= 0.5 <= s.longest[0] <= 0.511
    np.testing.assert_allclose([s.lo.min(), s.hi.max()], [4.0, 5.0], atol=0.03)
    # the threshold as part of the input (Ding et al. 2023)
    flow = RateFlow(lambda u: [float(u[0])])
    rule = EventRule(ChangeTrigger(lambda u: [u[1]]), 0.1, 2.0)
    a = event_steps(flow, rule, [[3.0]], [[4.0]], [2.0, 0.5], pieces=190)
    b = event_steps(flow, rule, [[3.0]], [[4.0]], [2.0, 3.0], pieces=190)
    assert a.longest[0] < 0.27 and 1.48 < b.shortest[0] <= 1.5


def test_between_and_within():
    lo, hi, rule = [[3.0]], [[4.0]], EventRule(FULL, 0.5, 5.5)
    kw = {"pieces": 200}
    assert event_steps(TANK, rule, lo, hi, [2.0], stay_in=Box([0.0], [6.1]), **kw).clear[0]
    assert not event_steps(TANK, rule, lo, hi, [2.0], stay_in=Box([0.0], [5.9]), **kw).clear[0]
    # passed on the way, also before the shortest wait
    for a, b in ((5.0, 5.1), (4.2, 4.3), (3.5, 3.6)):
        assert not event_steps(TANK, rule, lo, hi, [2.0], avoid=Box([a], [b]), **kw).clear[0]
    assert event_steps(TANK, rule, lo, hi, [2.0], avoid=Box([6.2], [7.0]), **kw).clear[0]
    every = EventRule(FULL, 0.5, 5.5, every=1.0)  # checks at 0.5, 1.5: levels 4-5, 6-7
    assert not event_steps(TANK, every, lo, hi, [2.0], avoid=Box([5.4], [5.5])).clear[0]
    assert event_steps(TANK, every, lo, hi, [2.0], avoid=Box([7.1], [7.2])).clear[0]
    assert event_steps(TANK, rule, lo, hi, [2.0], within=Box([0.0], [6.0]), **kw).inside[0]
    assert not event_steps(TANK, rule, lo, hi, [2.0], within=Box([0.0], [5.9]), **kw).inside[0]


def test_any_moment_and_bad_arguments():
    rule = EventRule(AnyMoment(), 0.5, 1.0)
    s = event_steps(TANK, rule, [[3.0]], [[4.0]], [2.0])
    assert (s.shortest[0], s.longest[0]) == (0.5, 1.0)
    assert (s.lo.min(), s.hi.max()) == (4.0, 6.0)
    with pytest.raises(TypeError, match="simulated"):
        event_system(TANK_SYSTEM, rule).step([3.0], [2.0])
    with pytest.raises(ValueError, match="pieces"):
        event_steps(TANK, rule, [[3.0]], [[4.0]], [2.0], pieces=0)
    with pytest.raises(TypeError, match="tube_between"):
        event_steps(object(), rule, [[3.0]], [[4.0]], [2.0])
    with pytest.raises(ValueError, match="continuous-time"):
        event_system(ROOM.discretize(1.0), rule)


def test_trigger_that_contradicts_itself_is_found():
    class Odd(AnyMoment):
        def where(self, view: StepView):
            return view.lo[None], view.hi[None], np.zeros((1, len(view.lo)), bool)

        def always(self, view):
            return np.ones(len(view.lo), bool)

    with pytest.raises(ValueError, match="contradicts"):
        event_steps(TANK, EventRule(Odd(), 0.5, 1.0), [[3.0]], [[4.0]], [2.0])


# ------------------------------------------------------------------ the concrete system
def test_event_system_finds_the_event():
    S = event_system(TANK_SYSTEM, EventRule(FULL, 0.5, 5.0), flow=TANK.flow)
    x, t = S.dynamics.run([[3.0], [4.0], [5.9]], [[2.0], [0.25], [2.0]])
    np.testing.assert_allclose(t, [1.5, 5.0, 0.5], atol=1e-9)  # bell; time is up; bell missed
    np.testing.assert_allclose(x[:, 0], [6.0, 5.25, 6.9], atol=1e-9)
    assert np.all(x[0] >= 6.0)
    # numerically, for a system with a disturbance, held constant
    W = ContinuousTimeSystem(lambda x, u, w: u + w, Box([0.0], [10.0]), Box([0.0], [3.0]),
                             disturbance=Box([-1.0], [1.0]))  # fmt: skip
    S = event_system(W, EventRule(FULL, 0.5, 5.0))
    x, t = S.dynamics.run([[3.0], [3.0]], [[2.0], [2.0]], [[1.0], [-1.0]])
    np.testing.assert_allclose(t, [1.0, 3.0], atol=1e-9)
    assert S.time.sampled_from.disturbance == "constant"
    # periodic checks see the bell late
    S = event_system(TANK_SYSTEM, EventRule(FULL, 0.5, 5.5, every=1.0), flow=TANK.flow)
    x, t = S.dynamics.run([[3.4]], [[2.0]])
    np.testing.assert_allclose([x[0, 0], t[0]], [6.4, 1.5])
    # shortest = longest is a fixed step
    S = event_system(TANK_SYSTEM, EventRule(FULL, 0.5, 0.5))
    np.testing.assert_allclose(S.dynamics.run([[3.4]], [[2.0]])[1], [0.5])


# -------------------------------------------------------- against many simulated runs
def _triggers(rng, n):
    c = rng.uniform(-1, 1, n)
    half = UnionSet([Box(c, np.full(n, INF)), Box(np.full(n, -INF), c - 1.0)])
    small = Box(c - 0.3, c + 0.4)
    H = rng.normal(size=(1, n))
    yield SetTrigger(half)
    yield SetTrigger(small)
    yield SetTrigger(Polytope(H, [-0.4]))
    d = rng.uniform(0.1, 0.8, n)
    d[0] = INF if n > 1 and rng.random() < 0.5 else d[0]
    yield ChangeTrigger(d)
    yield RelativeErrorTrigger(rng.uniform(0.05, 0.5))


def _holds_runs(flow, system, rule, rng, n, *, exact, pieces):
    lo = rng.uniform(-1, 0.8, (6, n))
    hi = lo + rng.uniform(0.02, 0.4, (6, n))
    u = rng.uniform(-1, 1, 1)
    s = event_steps(flow, rule, lo, hi, u, pieces=pieces)
    S = event_system(system, rule, flow=exact, resolution=400)
    r = np.repeat(np.arange(6), 25)
    x = lo[r] + rng.random((len(r), n)) * (hi - lo)[r]
    end, t = S.dynamics.run(x, np.tile(u, (len(r), 1)))
    tol = 1e-7
    assert np.all(s.shortest[r] <= t + tol) and np.all(t <= s.longest[r] + tol)
    inside = np.all((s.lo[:, r] <= end + tol) & (end <= s.hi[:, r] + tol), axis=2)
    assert np.all(inside.any(axis=0))
    return s


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("every", [None, 0.25])
def test_simulated_runs_lie_in_the_bounds_constant_rates(seed, every):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 3
    rates, gain = rng.uniform(-1.5, 1.5, n), rng.uniform(-1, 1, n)
    flow = RateFlow(lambda u: rates + gain * u[0])
    space = Box(np.full(n, -50.0), np.full(n, 50.0))
    system = flow.system(space, Box([-1.0], [1.0]))
    for trig in _triggers(rng, n):
        rule = EventRule(trig, 0.25, 1.75, every)
        _holds_runs(flow, system, rule, rng, n, exact=flow.flow, pieces=int(rng.integers(1, 30)))


@pytest.mark.parametrize("seed", range(4))
def test_simulated_runs_lie_in_the_bounds_from_oracles(seed):
    # a stable, cooperative linear system: exact flow from its eigenvectors
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.1, 0.8)
    M, b = np.array([[-1.0, c], [c, -1.0]]), rng.uniform(-1, 1, 2)
    val, V = np.linalg.eigh(M)

    def flow(x, u, t, w=None):
        rest = -(np.asarray(u) * b) @ np.linalg.inv(M).T
        return rest + (np.asarray(x) - rest) @ (V @ np.diag(np.exp(val * t)) @ V.T).T

    class At:
        exact = True

        def __init__(self, t):
            self.t = t

        def __call__(self, x, u=None, w=None):
            return flow(x, u, self.t)

    system = LinearSystem(
        M, b[:, None], state_space=Box([-3.0] * 2, [3.0] * 2), input_space=Box([-1.0], [1.0]),
        time=ContinuousTime(),
    )  # fmt: skip
    tubes = OracleTubes(
        lambda t: MonotoneReachability(At(t), [0, 0], continuous=True, tau=t),
        system, 1.75,
    )  # fmt: skip
    for trig in _triggers(rng, 2):
        rule = EventRule(trig, 0.25, 1.75)
        _holds_runs(tubes, system, rule, rng, 2, exact=flow, pieces=int(rng.integers(2, 30)))
    far = LinearSystem([[3.0]], [[1.0]], state_space=Box([0.0], [1.0]),
                       input_space=Box([0.0], [1.0]), time=ContinuousTime())  # fmt: skip
    with pytest.raises(ValueError, match="more pieces"):
        OracleTubes(_room_oracle, far, 2.0).tube_between([[0.0]], [[1.0]], [0.0], 0.0, 2.0)
    with pytest.raises(ValueError, match="up to time"):
        tubes.tube_between([[0.0, 0.0]], [[0.1, 0.1]], [0.0], 0.0, 2.0)


def test_more_pieces_are_never_looser_when_doubled():
    rule = EventRule(ChangeTrigger([0.5, INF]), 0.1, 2.0)
    flow = RateFlow(([0.4, -1.0], [0.7, 1.0]))
    lo, hi = np.array([[0.0, 0.0]]), np.array([[0.2, 0.3]])
    old = None
    for k in (4, 8, 16, 32, 64):
        s = event_steps(flow, rule, lo, hi, [0.0], pieces=k)
        if old is not None:
            assert old.shortest[0] <= s.shortest[0] and s.longest[0] <= old.longest[0]
        old = s
    # 0.5 at 0.7 per minute, 0.5 at 0.4 per minute
    assert old.shortest[0] <= 0.5 / 0.7 <= old.shortest[0] + 0.03
    assert old.longest[0] - 0.03 <= 0.5 / 0.4 <= old.longest[0]


# ------------------------------------------------------------------------------- the grid
def _room(delta=1.0, pieces=64, **kw):
    rule = EventRule(ChangeTrigger([delta]), 0.1, 10.0)
    tubes = OracleTubes(_room_oracle, ROOM, 10.0)
    S = event_system(ROOM, rule, flow=_room_flow)
    A = build_event_abstraction(
        tubes, ROOM_X, [[0.0], [0.5], [1.0]], [100], rule, system=S, pieces=pieces, **kw
    )
    return A, S


def test_room_time_to_target_without_a_clock():
    A, S = _room(stay_in=ROOM_X)
    assert isinstance(A, EventGridAbstraction)
    target = A.cells_inside([19.5], [21.0])
    short, long = step_durations(A)
    costs = ddma.cell_costs(A, target, step=long)
    assert costs.checked and "longest duration" in costs.origin
    C = ddma.optimal_control(A, costs)
    rng = np.random.default_rng(0)
    for x0 in rng.uniform(14.2, 19.0, 12):
        x, t, low, n = np.array([[x0]]), 0.0, 0.0, 0
        bound = C.cost_bound(x)[0]
        assert np.isfinite(bound)
        while not C.stops_at(x[0]):
            q = int(A.cell_of(x)[0])
            p = C.policy[q]
            x, dt = S.dynamics.run(x, A.U.points[[p]])
            assert short[q, p] - 1e-9 <= dt[0] <= long[q, p] + 1e-9
            t, low, n = t + dt[0], low + short[q, p], n + 1
            assert n < 50
        assert low - 1e-9 <= t <= bound + 1e-9
        assert 19.5 <= x[0, 0] <= 21.0
    # from 16 degrees: at most 4 readings; with a reading every minute it takes 7
    q = int(A.cell_of([[16.03]])[0])
    assert ddma.reach_avoid(A, target).value[q] == 4
    F = build_oracle_abstraction(_room_oracle(1.0), ROOM_X, [[0.0], [0.5], [1.0]], [100])
    assert ddma.reach_avoid(F, F.cells_inside([19.5], [21.0])).value[q] == 7
    # an array of the user's own is not certified
    assert not ddma.cell_costs(A, target, step=long + 1.0).checked
    with pytest.raises(ValueError, match="two-dimensional"):
        ddma.cell_costs(A, target, step=long[:-1])


def test_room_guarantee_and_record():
    A, S = _room(stay_in=ROOM_X, pieces=8)
    g = A.guarantee
    assert g.results == ("R-0275",)
    assert g.status == "new_unproven"
    rates = build_event_abstraction(TANK, Box([0.0], [10.0]), [[1.0]], [10], EventRule(FULL, 1, 2))
    assert rates.guarantee.status == "new_unproven"  # R-0275
    assert g.time_scope.kind == "event_instants" and g.time_scope.all_times
    names = {a.name for a in g.assumptions}
    assert {"event_rule", "speed_bound"} <= names
    rec = A.as_abstraction()
    assert rec.concrete is S and "at event instants" in rec.describe()
    assert rec.to_dict()["time_scope"]["duration_range"] == [0.1, 10.0]
    # nothing in the record knows how long a step takes, so goals with minutes do not carry over
    assert not _room(pieces=8)[0].guarantee.time_scope.all_times
    B = build_event_abstraction(OracleTubes(_room_oracle, ROOM, 10.0), ROOM_X, [[0.5]],
                                [20], A.rule, pieces=4)  # fmt: skip
    assert B.guarantee.time_scope.kind == "steps"
    with pytest.raises(ValueError, match="this rule"):
        build_event_abstraction(TANK, ROOM_X, [[0.5]], [20], A.rule, system=ROOM.discretize(1.0))
    other = dataclasses.replace(A.rule, longest=9.0)
    with pytest.raises(ValueError, match="this rule"):
        build_event_abstraction(TANK, ROOM_X, [[0.5]], [20], other, system=S)


def test_goals_in_minutes_do_not_carry_over():
    # no step has a known length: "within 5 minutes" is refused, "at some time" is not
    rec = _room(pieces=8)[0].as_abstraction()
    assert carry_over(Goal("F b"), rec, inputs=())
    assert not carry_over(Goal("F b", within=5.0), rec, inputs=())


@pytest.mark.parametrize("cells", ["grid", "free"])
def test_disabled_steps_on_every_kind_of_cells(cells):
    X = Box([0.0, 0.0], [4.0, 4.0])
    flow = RateFlow(lambda u: [float(u[0]), 0.25])
    rule = EventRule(ChangeTrigger([1.0, INF]), 0.1, 3.0)
    system = event_system(flow.system(X, Box([-1.0], [1.0])), rule, flow=flow.flow)
    grid = [8, 8]
    if cells == "free":
        lo, hi = ddma.RectangularPartition.uniform(X.lo, X.hi, [8, 8]).cell_boxes(np.arange(64))
        grid = ddma.core.BoxPartition(lo, hi)
    wall = Box([1.75, 0.0], [2.25, 1.0])
    A = build_event_abstraction(flow, X, [[-1.0], [1.0]], grid, rule, system=system, avoid=wall)
    assert 0 < A.enabled.sum() < A.enabled.size
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 4, (400, 2))
    for p, u in enumerate(A.U.points):
        q = np.asarray(A.cell_of(x))
        on = A.enabled[q, p]
        y, t = system.dynamics.run(x[on], np.tile(u, (on.sum(), 1)))
        to = np.asarray(A.cell_of(y))
        for a, b, start, dt in zip(q[on], to, x[on], t):
            assert b in A.successor_cells(a, p)
            path = start + np.linspace(0, dt, 50)[:, None] * [u[0], 0.25]
            assert not wall.contains(path).any()
    T = A.cells_inside([2.5, 0.0], [4.0, 4.0])
    ptr, idx = ddma.core.as_finite(A).rows()
    assert np.all(np.diff(ptr)[~A.enabled.ravel()] == 0)
    assert ddma.reach_avoid(A, T).domain.sum() > T.sum()


def test_free_and_grid_cells_agree():
    X = Box([0.0], [10.0])
    rule = EventRule(FULL, 0.25, 2.0)
    lo = np.arange(0.0, 10.0, 0.5)[:, None]
    A = build_event_abstraction(TANK, X, [[-1.0], [1.0]], [20], rule, stay_in=X)
    B = build_event_abstraction(TANK, X, [[-1.0], [1.0]], ddma.core.BoxPartition(lo, lo + 0.5),
                                rule, stay_in=X)  # fmt: skip
    np.testing.assert_array_equal(A.enabled, B.enabled)
    np.testing.assert_array_equal(A.longest_steps, B.longest_steps)
    for q, p in zip(*np.nonzero(A.enabled)):
        np.testing.assert_array_equal(np.sort(A.successor_cells(q, p)),
                                      np.sort(B.successor_cells(q, p)))  # fmt: skip


def test_records_can_be_stored():
    A, _ = _room(pieces=4)
    B = pickle.loads(pickle.dumps(A))
    np.testing.assert_array_equal(A.longest_steps, B.longest_steps)
    assert B.rule.describe() == A.rule.describe()


# ------------------------------------------------------------- what is refused, repaired cases
def test_the_rule_of_the_system_is_compared_not_its_words():
    X, U = Box([0.0], [10.0]), Box([0.0], [2.0])
    tank = ContinuousTimeSystem(lambda x, u, w: u, X, U)
    one, three = (lambda u: [1.0]), (lambda u: [3.0])
    rules = [EventRule(ChangeTrigger(f), 0.1, 2.0) for f in (one, one, three)]
    system = event_system(tank, rules[0])
    build_event_abstraction(TANK, X, [[2.0]], [10], rules[1], system=system)
    with pytest.raises(ValueError, match="this rule"):
        build_event_abstraction(TANK, X, [[2.0]], [10], rules[2], system=system)
    with pytest.raises(ValueError, match="not in the input set"):
        build_event_abstraction(TANK, X, [[3.0]], [10], rules[0], system=system)
    # close numbers are told apart, equal sets are equal
    assert EventRule(ChangeTrigger([0.5]), 1, 2).time() != EventRule(
        ChangeTrigger([0.5000001]), 1, 2
    ).time()  # fmt: skip
    assert RelativeErrorTrigger(0.5) != RelativeErrorTrigger(0.50000001)
    two = UnionSet([Box([-INF], [1.0]), Box([6.0], [INF])])
    same = UnionSet([Box([-INF], [1.0]), Box([6.0], [INF])])
    assert SetTrigger(two) == SetTrigger(same) != FULL
    assert AnyMoment() == AnyMoment()


def test_inputs_outside_the_speed_bound_are_refused():
    tubes = OracleTubes(_room_oracle, ROOM, 10.0)
    for f in (tubes.tube_between, tubes.moved_between):
        with pytest.raises(ValueError, match="input set"):
            f([[15.0]], [[16.0]], [5.0], 0.0, 0.1)


def test_bounds_about_a_shorter_time_are_refused():
    class Short:
        period = 1.0
        tube_between = staticmethod(TANK.tube_between)

    with pytest.raises(ValueError, match="can last"):
        event_steps(Short(), EventRule(FULL, 0.1, 10.0), [[3.0]], [[4.0]], [2.0])
    event_steps(Short(), EventRule(FULL, 0.1, 1.0), [[3.0]], [[4.0]], [2.0])


def test_between_checks_and_empty_sets():
    # at the checks 1 and 2 the level is 1 and 2, in between it passes 1.5
    rule = EventRule(SetTrigger(Box([10.0], [INF])), 1.0, 2.0, every=1.0)
    at = ([[0.0]], [[0.0]], [1.0])
    assert not event_steps(TANK, rule, *at, avoid=Box([1.4], [1.6])).clear[0]
    assert event_steps(TANK, rule, *at, avoid=Box([2.1], [2.6])).clear[0]
    assert event_steps(TANK, rule, *at, avoid=EmptySet(1)).clear[0]
    assert event_steps(TANK, rule, *at, avoid=UnionSet([EmptySet(1), Box([3.0], [4.0])])).clear[0]
    with pytest.raises(TypeError, match="boxes meet"):
        event_steps(TANK, rule, *at, avoid=object())
    # more pieces help for the times between the checks and before the shortest wait
    fast = LinearSystem([[-3.0]], [[1.0]], state_space=Box([-1.0], [2.0]),
                        input_space=Box([0.0], [1.0]), time=ContinuousTime())  # fmt: skip

    class At:
        exact = True

        def __init__(self, t):
            self.t = t

        def __call__(self, x, u=None, w=None):
            e = np.exp(-3 * self.t)
            return e * np.asarray(x) + (1 - e) * np.asarray(u) / 3

    flow = OracleTubes(
        lambda t: MonotoneReachability(At(t), [0], continuous=True, tau=t), fast, 5.0
    )
    slow = EventRule(ChangeTrigger([0.1]), 1.0, 5.0, every=1.0)
    s = event_steps(flow, slow, [[0.5]], [[0.6]], [1.0], pieces=400, stay_in=Box([-1.0], [2.0]))
    assert s.clear[0]


def test_events_of_their_own_cannot_be_wired():
    tank = ContinuousTimeSystem(lambda x, u, w: u, Box([0.0], [9.0]), Box([0.0], [2.0]))
    a, b = (event_system(tank, EventRule(ChangeTrigger([d]), 0.1, 9.0)) for d in (1.0, 3.0))
    with pytest.raises(ValueError, match="different times"):
        interconnect([a, b])


def test_a_clock_with_moves_of_one_length_is_refused():
    S = event_system(TANK_SYSTEM, EventRule(FULL, 0.5, 5.0), flow=TANK.flow)
    with pytest.raises(ValueError, match="different length"):
        with_clock(S, 1.0)
    with pytest.raises(ValueError, match="no known period"):
        with_clock(S)
    assert with_clock(S, lambda x, u, w: 1.0).period is None


def test_costs_per_input_as_a_row_or_column():
    A = _room(pieces=8)[0]
    target = A.cells_inside([19.5], [21.0])
    flat = ddma.cell_costs(A, target, step=[0.1, 0.2, 0.3])
    for shape in ((1, 3), (3, 1)):
        c = ddma.cell_costs(A, target, step=np.reshape([0.1, 0.2, 0.3], shape))
        assert np.array_equal(c.running, flat.running)
