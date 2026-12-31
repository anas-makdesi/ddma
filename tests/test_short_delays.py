"""Delays shorter than a sampling period (ddma.methods.short_delays; R-0267)."""

import functools
import importlib
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxMeasurement,
    Observation,
    ReadingLosses,
    build_knowledge_abstraction,
    build_measured_abstraction,
    cells_inside,
    cells_meeting,
)
from ddma.core.bound.oracles import SuccessorOracle, build_oracle_abstraction
from ddma.core.finite_model.finite import ExplicitTransitions, as_finite
from ddma.methods.interval_reachability import JacobianBounds, MonotoneReachability, ode_flow
from ddma.methods.late_readings import (
    LostReadings,
    late_reach_avoid_known,
    late_safety,
    simulate_late,
)
from ddma.methods.networked_control import DelayedInputTransitions, NetworkDelays
from ddma.methods.short_delays import (
    InputRangeFlow,
    MixedMonotoneFlow,
    MonotoneFlow,
    ShortDelay,
    SwitchedInputOracle,
    WidenedStartOracle,
    input_pairs,
)

INPUTS = np.array([[-1.0], [0.0], [1.0]])
NOW = NetworkDelays(0, 0)


def gap_flow(w=0.2):
    """dg/dt = u + w, |w| <= w: exact solutions."""

    def over(t):
        def flow(x, u, d):
            return x + t * (u + d)

        flow.exact = True
        return flow

    return MonotoneFlow(over, [0], [0], [0], Box([-w], [w]), origin="signs")


# a car: position p, speed v; dp/dt = v, dv/dt = -0.3 v + u + d
def car(x, u, d):
    return np.stack([x[:, 1], -0.3 * x[:, 1] + u[:, 0] + d[:, 0]], axis=1)


CAR = MonotoneFlow(lambda t: ode_flow(car, t), [0, 0], [0], [0], Box([-0.1], [0.1]))
CAR_MIXED = MixedMonotoneFlow(
    car,
    JacobianBounds([[0, 1], [0, -0.3]], [[0, 1], [0, -0.3]], [[0, 0], [1, 1]], [[0, 0], [1, 1]]),
    1,
    Box([-0.1], [0.1]),
)


# a pendulum-like system without a monotone order: x1' = x2, x2' = -sin(x1) + u
def swing(x, u, d):
    return np.stack([x[:, 1], -np.sin(x[:, 0]) + u[:, 0]], axis=1)


SWING = MixedMonotoneFlow(swing, JacobianBounds([[0, 1], [-1, 0]], [[0, 1], [1, 0]],
                                                [[0], [1]], [[0], [1]]), 1)  # fmt: skip

# ------------------------------------------------------------------------- the oracle


def test_pairs():
    P = input_pairs(INPUTS)
    assert P.shape == (9, 2)
    assert P[2 * 3 + 1].tolist() == [1.0, 0.0]


def end_states(f, x, old, new, theta, tau, clock, d):
    """Next readings' states with constant disturbances d1 before and d2 after the switch."""
    y = x if theta == 0 else ode_flow(f, theta)(x, old, d[0])
    rest = tau if clock == "restart" else tau - theta
    return y if rest <= 0 else ode_flow(f, rest)(y, new, d[1])


@pytest.mark.parametrize("clock", ["fixed", "restart"])
@pytest.mark.parametrize("pieces", [1, 3])
@pytest.mark.parametrize("flow, f", [(CAR, car), (CAR_MIXED, car), (SWING, swing)])
def test_box_holds_every_switching_time(flow, f, clock, pieces):
    rng = np.random.default_rng(0)
    tau, delay = 0.8, (0.1, 0.5)
    o = SwitchedInputOracle(flow, tau, delay, clock=clock, pieces=pieces, speed=[1.6, 2.3])
    assert isinstance(flow, InputRangeFlow) and isinstance(o, SuccessorOracle)
    lo, hi = np.array([[0.0, -0.2]]), np.array([[0.3, 0.1]])
    for u in ([-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]):
        ylo, yhi = o.box_image(lo, hi, np.array([u]))
        ylo, yhi = ylo.reshape(-1, 2), yhi.reshape(-1, 2)
        assert len(ylo) == pieces
        k = 60
        x = np.where(rng.random((k, 2)) < 0.5, lo, hi)
        old, new = np.full((k, 1), u[0]), np.full((k, 1), u[1])
        for theta in (0.1, 0.2, 0.3, 0.37, 0.5):
            d = rng.choice([-0.1, 0.1], (2, k, 1))
            y = end_states(f, x, old, new, theta, tau, clock, d)
            inside = (y[:, None] >= ylo - 1e-9) & (y[:, None] <= yhi + 1e-9)
            assert inside.all(axis=2).any(axis=1).all()


def test_box_is_tight_for_a_monotone_system_with_one_input():
    o = SwitchedInputOracle(CAR, 0.8, (0.1, 0.5))
    lo, hi = np.array([[0.0, -0.2]]), np.array([[0.3, 0.1]])
    ylo, yhi = o.box_image(lo, hi, np.array([[-1.0, 1.0]]))
    w = np.full((1, 1), 0.1)
    early = end_states(car, hi, -np.ones((1, 1)), np.ones((1, 1)), 0.1, 0.8, "fixed", [w, w])
    late = end_states(car, lo, -np.ones((1, 1)), np.ones((1, 1)), 0.5, 0.8, "fixed", [-w, -w])
    np.testing.assert_allclose(yhi, early, atol=1e-7)
    np.testing.assert_allclose(ylo, late, atol=1e-7)


def test_known_numbers_by_hand():
    # start 5 to 6, old input 1, new input -1, one time unit, switch after 0.25 to 0.5, |w| <= 0.2:
    # least end 5 + 0.25 - 0.75 - 0.2 = 4.3, largest 6 + 0.5 - 0.5 + 0.2 = 6.2
    flow = gap_flow()
    a, b = [[5.0]], [[6.0]]
    lo, hi = SwitchedInputOracle(flow, 1.0, (0.25, 0.5)).box_image(a, b, [[1.0, -1.0]])
    np.testing.assert_allclose([lo[0, 0], hi[0, 0]], [4.3, 6.2], atol=1e-10)
    # the next reading one time unit after the switch: the wait adds up to 0.5 (1 + 0.2)
    o = SwitchedInputOracle(flow, 1.0, (0.0, 0.5), clock="restart", speed=[1.2])
    lo, hi = o.box_image(a, b, [[1.0, -1.0]])
    # tube of the wait: hull of [5, 6] and [5.4, 6.6], and 1.2 * 0.5 / 2 on both sides
    np.testing.assert_allclose([lo[0, 0], hi[0, 0]], [4.7 - 1.2, 6.9 - 0.8], atol=1e-10)
    # Liu and Ozay's form: the start widened by r M = 0.6
    one = MonotoneReachability(lambda x, u, w: x + u + w, [0], [0], Box([-0.2], [0.2]))
    lo, hi = WidenedStartOracle(one, 0.5, [1.2]).box_image(a, b, [[-1.0]])
    np.testing.assert_allclose([lo[0, 0], hi[0, 0]], [4.4 - 1.2, 6.6 - 0.8], atol=1e-10)


def test_no_delay_is_the_plain_oracle_and_a_full_period_a_whole_delay():
    plain = MonotoneReachability(
        ode_flow(car, 0.8), [0, 0], [0], Box([-0.1], [0.1]), continuous=True
    )
    X, cells = Box([-2.0, -2.0], [2.0, 2.0]), [16, 16]
    ref = build_oracle_abstraction(plain, X, INPUTS, cells)
    T = as_finite(ref)

    def pairs(delay):
        o = SwitchedInputOracle(CAR, 0.8, delay)
        return ShortDelay(build_oracle_abstraction(o, X, input_pairs(INPUTS), cells), INPUTS)

    now, late = pairs(0.0), pairs(0.8)
    whole = DelayedInputTransitions(T, 1)
    en = np.asarray(ref.enabled, bool)
    for q in range(0, T.n_states, 7):
        for old in range(3):
            for new in range(3):
                s = now.number(q, old)
                assert now.enabled_mask[s, new] == en[q, new]
                np.testing.assert_array_equal(now.successors(s, new) // 3, T.successors(q, new))
                np.testing.assert_array_equal(
                    np.sort(late.successors(s, new)), np.sort(whole.successors(s, new))
                )


# --------------------------------------------------------------------------- the game


@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("whole", [0, 1])
def test_fast_operator_agrees_with_the_listed_transitions(pieces, whole):
    X = Box([0.0], [12.0])
    o = SwitchedInputOracle(gap_flow(), 1.0, (0.0, 0.5), pieces=pieces)
    g = build_oracle_abstraction(o, X, input_pairs(INPUTS), [24])
    rng = np.random.default_rng(3)
    ptr, idx = as_finite(g).rows()
    for model in (g, ExplicitTransitions(g.enabled, ptr, idx)):
        G = ShortDelay(model, INPUTS)
        G = DelayedInputTransitions(G, whole) if whole else G
        W = rng.random(G.n_states) < 0.9
        good = G.all_in(W)
        for q in range(G.n_states):
            for p in range(3):
                s = G.successors(q, p)
                assert good[q, p] == (G.enabled_mask[q, p] and W[s].all())
                assert G.enabled_mask[q, p] == (len(s) > 0)


def model(kind, losses, delay, cells=24):
    X = Box([0.0], [12.0])
    o = SwitchedInputOracle(gap_flow(), 1.0, delay)
    P = input_pairs(INPUTS)
    if kind == "exact":
        m = build_oracle_abstraction(o, X, P, [cells])
        safe = m.cells_inside([1.0], [11.0])
    elif kind == "read":
        m = build_measured_abstraction(o, BoxMeasurement(1, 0.2), X, P, [cells])
        safe = cells_inside(m, Box([1.0], [11.0]))
    else:
        m = build_knowledge_abstraction(
            o, Observation(BoxMeasurement(1, 0.2), losses), X, P, [cells], [2 * cells], split=(0,)
        )
        safe = m.inside(Box([1.0], [11.0]))
    if losses is not None and kind != "knowledge":
        m = LostReadings(m, losses)
    return ShortDelay(m, INPUTS), safe


def explore(c, x0s, thetas, v, w=0.2):
    """Every run from ``x0s`` with extreme errors, disturbances and switching times, all losses
    and all allowed inputs, computed from the solution of dg/dt = u + w and not from the game.
    A node: readings on their way, state, loss state, last inputs (newest first), abstract
    state."""
    s, a, d = c.delays.sensor_steps, c.delays.actuator_steps, c.game.delay
    r, L, u0 = c.reader, c.losses, c.initial_input
    errors = (-v, v) if v else (0.0,)
    n = d + 2
    seen = {((round(x + e, 9),), x, L.start, (u0,) * n, None) for x in x0s for e in errors}
    todo = list(seen)

    @functools.lru_cache(None)
    def after(q, p, y):
        y = None if y is None else np.array([y])
        return r.first(y) if q is None else r.next(q, p, y)

    @functools.lru_cache(None)
    def allowed(q, on_way):
        g = int(c.game.number(q, on_way))
        assert c.controller.domain[g], "the controller has no input"
        return [int(p) for p in c.controller.allowed_inputs(g)]

    while todo:
        ys, x, j, sent, q = todo.pop()
        ps = [u0]
        if len(ys) == s + 1:
            q, ys = after(q, sent[d], ys[0]), ys[1:]
            ps = allowed(q, sent[:d])
        for p in ps:
            now = (p,) + sent[: n - 1]
            old, new = float(r.inputs[now[a + 1]][0]), float(r.inputs[now[a]][0])
            for th in thetas:
                for push in (-w, w):
                    z = round(x + th * old + (1 - th) * new + push, 9)
                    assert 1.0 <= z <= 11.0, "left the safe set"
                    nodes = [(ys + (round(z + e, 9),), z, L.arrived[j], now, q) for e in errors]
                    if L.lost[j] >= 0:
                        nodes.append((ys + (None,), z, L.lost[j], now, q))
                    for m in nodes:
                        if m not in seen:
                            seen.add(m)
                            todo.append(m)
    return len(seen)


STARTS = np.arange(1.0, 11.01, 0.5)
CASES = [
    ("exact", None, NOW),
    ("read", None, NOW),
    ("read", None, NetworkDelays((0, 1), 0)),
    ("read", None, NetworkDelays(0, (0, 1))),
    ("read", ReadingLosses.in_a_row(1), NOW),
    ("knowledge", None, NOW),
    ("knowledge", ReadingLosses.in_a_row(1), NOW),
]


@pytest.mark.parametrize("kind, losses, whole", CASES)
def test_every_run_from_a_guaranteed_start_is_safe(kind, losses, whole):
    m, safe = model(kind, losses, (0.0, 0.5))
    c = late_safety(m, whole, safe, initial_input=1)
    good = STARTS[c.guaranteed(STARTS[:, None])]
    assert len(good) > 5
    v = 0.0 if kind == "exact" else 0.2
    moments = (0.0, 0.25, 0.5)
    if kind == "knowledge":  # its runs branch most: the outermost starts and moments
        good, moments = good[[0, -1]], (0.0, 0.5)
    assert explore(c, [float(x) for x in good], moments, v) > 100


def test_the_check_catches_a_controller_built_for_a_shorter_delay():
    m, safe = model("exact", None, 0.0)
    c = late_safety(m, NOW, safe, initial_input=1)
    good = STARTS[c.guaranteed(STARTS[:, None])]
    with pytest.raises((AssertionError, ValueError)):
        explore(c, [float(x) for x in good], (0.0, 1.0), 0.0)


def test_longer_delays_never_help():
    won = []
    for r in (0.0, 0.25, 0.5, 1.0):
        m, safe = model("read", None, (0.0, r), cells=60)
        c = late_safety(m, NOW, safe, initial_input=1)
        won.append(c.guaranteed(np.linspace(1, 11, 201)[:, None]))
    for a, b in zip(won[:-1], won[1:]):
        assert not np.any(b & ~a)
    assert won[0].sum() > won[-1].sum()


def test_reach_with_packets_and_losses():
    m, _ = model("read", ReadingLosses.in_a_row(1), (0.1, 0.4), cells=60)
    base = m.model.abstraction
    goal, bad = Box([7.0], [11.5]), Box([0.0], [1.0])
    c = late_reach_avoid_known(
        m, NetworkDelays((0, 1), 0), cells_inside(base, goal), cells_meeting(base, bad),
        initial_input=1,
    )  # fmt: skip
    rng = np.random.default_rng(5)

    def plant(x, old, u):
        th = rng.uniform(0.1, 0.4)
        return x + th * old + (1 - th) * u + rng.uniform(-0.2, 0.2)

    x0 = [4.0]
    assert c.guaranteed([x0])[0]
    for _ in range(20):
        run = simulate_late(c, plant, x0, 60, rng=rng)
        assert run["known_reached"] is not None and run["known_reached"] <= c.steps_bound([x0])[0]
        assert 7.0 <= run["x"][run["known_reached"], 0] <= 11.5
        assert run["x"].min() > 1.0


# -------------------------------------------------------------------------- the records


def test_guarantee_says_what_it_rests_on():
    m, safe = model("read", None, (0.0, 0.5))
    g = late_safety(m, NOW, safe, initial_input=1).guarantee
    assert "R-0267" in g.results and any(c.key == "liu2016finite" for c in g.sources)
    text = str(g.depends_on[0].assumptions[0].statement)
    assert "switches between 0 and 0.5" in text
    # a numerical flow is an assumption that is not certified, before the first image too
    a = SwitchedInputOracle(CAR, 0.8, 0.1).assumption()
    assert not a.certified and "integration" not in a.name and "numerical solution" in a.statement
    assert gap_flow().assumption().certified
    assert "speed" not in a.statement
    w = WidenedStartOracle(MonotoneReachability(lambda x, u, w: x + u, [0]), 0.5, [1.2])
    assert "at most 0.5" in w.assumption().statement


def test_refusals():
    flow = gap_flow()
    for bad in [(0.2, 0.1), (-0.1, 0.1), (0.0, 1.1), 1.5]:
        with pytest.raises(ValueError, match="delay"):
            SwitchedInputOracle(flow, 1.0, bad)
    with pytest.raises(ValueError, match="speed"):
        SwitchedInputOracle(flow, 1.0, (0.0, 0.5), clock="restart")
    with pytest.raises(ValueError, match="clock"):
        SwitchedInputOracle(flow, 1.0, 0.5, clock="none")
    with pytest.raises(ValueError, match="pieces"):
        SwitchedInputOracle(flow, 1.0, 0.5, pieces=0)
    with pytest.raises(ValueError, match="tau"):
        SwitchedInputOracle(flow, 0.0, 0.0)
    with pytest.raises(ValueError, match="old input, new input"):
        SwitchedInputOracle(flow, 1.0, 0.5).box_image([[0.0]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="0/1"):
        MonotoneFlow(lambda t: None, [2], [0])
    with pytest.raises(ValueError):
        WidenedStartOracle(flow, -1.0, [1.0])
    with pytest.raises(TypeError):
        MixedMonotoneFlow(car, None, 1)
    X = Box([0.0], [12.0])
    one = MonotoneReachability(lambda x, u, w: x + u[:, :1], [0])
    with pytest.raises(ValueError, match="pairs"):
        ShortDelay(build_oracle_abstraction(one, X, INPUTS, [6]), INPUTS)
    nine = build_oracle_abstraction(one, X, np.linspace(-1, 1, 9)[:, None], [6])
    with pytest.raises(ValueError, match="input_pairs"):
        ShortDelay(nine, INPUTS)


def _script(folder, name, monkeypatch):
    path = Path(__file__).resolve().parent.parent / folder
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module(name)


def test_reproduction_of_liu_ozay_delays(monkeypatch):
    m = _script("reproductions", "nahs2016_liu_delay", monkeypatch)
    # Fig. 4, left: fewer start states for longer delays; the last delay with a controller
    won = [m.winning(m.source_form(r)) for r in (0.0, 0.03, 0.12, 0.125, 0.13)]
    assert won[0] == 3226 and all(a > b for a, b in zip(won[:-1], won[1:])) and won[-1] == 0
    # remembering the old input
    assert m.winning(m.remembering(0.2, "restart"), True) > 0
    # Fig. 5, a shorter run, checked between the readings too
    t, x, starts = m.run_fig5(cycles=40)
    assert np.all(x[:, 1] >= 1.2 * x[:, 0]) and np.ptp(np.diff(starts)) > 0.05


def test_short_delay_example(monkeypatch):
    m = _script("examples", "short_delay_car", monkeypatch)
    pts = m.start_states()
    share = [round(100 * m.solve(r).guaranteed(pts).mean(), 1) for r in (0.0, 0.1, 1.0)]
    assert share == [85.3, 83.5, 59.5]  # the first and last as in late_readings_car.py


def test_pieces_work_with_knowledge_boxes():
    U = np.array([[-1.0], [0.0], [1.0]])
    flow = MonotoneFlow(
        lambda t: ode_flow(lambda x, u, w: u + w, t), [0], [0], [0], Box([-0.2], [0.2])
    )
    X = Box([0.0], [12.0])

    def won(pieces):
        o = SwitchedInputOracle(flow, 1.0, (0.0, 0.5), pieces=pieces)
        k = build_knowledge_abstraction(
            o, BoxMeasurement(1, 0.2), X, input_pairs(U), [24], [48], split=(0,)
        )
        c = late_safety(ShortDelay(k, U), NetworkDelays(0, 0), k.inside(X), initial_input=1)
        return c.guaranteed(np.linspace(0, 12, 49)[:, None])

    assert won(1).any() and np.array_equal(won(1), won(2))  # one piece is tight already


@pytest.mark.parametrize("speed", [[-1.2], [np.nan]])
def test_speed_is_checked(speed):
    flow = MonotoneFlow(lambda t: ode_flow(lambda x, u: u, t), [0], [0])
    with pytest.raises(ValueError, match="speed"):
        SwitchedInputOracle(flow, 1.0, (0.0, 0.5), clock="restart", speed=speed)
