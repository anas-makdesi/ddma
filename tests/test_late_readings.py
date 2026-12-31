"""Inexact, late and lost readings (ddma.methods.late_readings, ddma.core.controller.losses;
R-0266)."""

import functools
import itertools
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ddma
from ddma.core import (
    Box,
    BoxMeasurement,
    ExplicitTransitions,
    FinitePointPartition,
    KnowledgeController,
    Observation,
    ReadingLosses,
    build_knowledge_abstraction,
    build_measured_abstraction,
    cells_inside,
    cells_meeting,
)
from ddma.methods.interval_reachability import MonotoneReachability
from ddma.methods.late_readings import (
    LostReadings,
    late_reach_avoid_known,
    late_safety,
    simulate_late,
)
from ddma.methods.networked_control import (
    DelayedInputTransitions,
    NetworkDelays,
    network_reach_avoid,
    network_safety,
)
from ddma.methods.symbolic import GridAbstraction, grid_partition

# a gap g (read with an error of at most 0.2) and a push w: g+ = g + u + w, |w| <= 0.4
W = Box([-0.4], [0.4])
X = Box([0.0], [12.0])
INPUTS = np.array([[-1.0], [0.0], [1.0]])
ORACLE = MonotoneReachability(
    lambda x, u, w: x + u + w, eps=[0], delta=[0], W=W, origin="g+ increases with g, u and w"
)
MEAS = BoxMeasurement(1, 0.2)
SAFE = Box([1.0], [11.0])


def reading_cells(n=25, inputs=INPUTS):
    return build_measured_abstraction(ORACLE, MEAS, X, inputs, [n])


def knowledge(losses=None):
    return build_knowledge_abstraction(
        ORACLE, Observation(MEAS, losses), X, INPUTS, [25], [48], split=(0,)
    )


# ------------------------------------------------------------------ loss patterns


def test_patterns_allow_what_they_say():
    for flags in itertools.product([0, 1], repeat=7):
        runs = "".join(map(str, flags)).split("0")
        assert ReadingLosses.in_a_row(2).allows(flags) == (max(map(len, runs)) <= 2)
        full = (0, 0, 0) + flags
        windows = [sum(full[i : i + 4]) for i in range(7)]
        assert ReadingLosses.in_window(2, 4).allows(flags) == (max(windows) <= 2)
        assert ReadingLosses.none().allows(flags) == (sum(flags) == 0)


def test_pattern_properties():
    assert ReadingLosses.in_a_row(3).most_in_a_row == 3
    assert ReadingLosses.in_window(2, 4).most_in_a_row == 2
    assert ReadingLosses.none().most_in_a_row == 0
    assert ReadingLosses((0,), (0,)).most_in_a_row is None
    d = ReadingLosses.in_a_row(1).to_dict()
    assert (d["arrived"], d["lost"]) == ([0, 0], [1, -1])
    for bad in [((), ()), ((0,), (1,)), ((-1,), (0,)), ((0, 0), (1,))]:
        with pytest.raises(ValueError):
            ReadingLosses(*bad)
    for args in [(4, 4), (-1, 3), (1.5, 3)]:
        with pytest.raises(ValueError):
            ReadingLosses.in_window(*args)
    with pytest.raises(ValueError):
        ReadingLosses.in_a_row(-1)


# ------------------------------------------------------------------ every run, by enumeration


def explore(c, safe, x0s, vs=(-0.2, 0.2), ws=(-0.4, 0.4)):
    """Every run of the loop from ``x0s`` with the given errors and disturbances, all losses, all
    allowed inputs and every packet at its largest delay, without using the game's
    transitions. A node holds the readings on their way (oldest first), the present state, the
    pattern's state, the last d + 1 inputs (newest first) and the controller's abstract state.
    Returns the number of nodes; fails on a run that leaves ``safe`` or has no input."""
    s, a, d = c.delays.sensor_steps, c.delays.actuator_steps, c.game.delay
    r, L, u0 = c.reader, c.losses, c.initial_input
    start = [((round(x + v, 9),), x, L.start, (u0,) * (d + 1), None) for x in x0s for v in vs]
    seen, todo = set(start), list(start)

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
        ys, x, j, sent, q = todo.pop()  # sent: the last d + 1 inputs, newest first
        if len(ys) == s + 1:
            q = after(q, sent[d], ys[0])
            ys = ys[1:]
            ps = allowed(q, sent[:d])
        else:
            ps = [u0]
        for p in ps:
            new = (p,) + sent[:d]
            u = float(r.inputs[new[a]][0])
            for w in ws:
                z = round(x + u + w, 9)
                assert safe.lo[0] <= z <= safe.hi[0], "left the safe set"
                nodes = [(ys + (round(z + v, 9),), z, L.arrived[j], new, q) for v in vs]
                if L.lost[j] >= 0:
                    nodes.append((ys + (None,), z, L.lost[j], new, q))
                for n in nodes:
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
    return len(seen)


GRID = np.arange(0, 12.01, 0.5)
CASES = [
    ("cells", None, NetworkDelays(1, 0)),
    ("cells", None, NetworkDelays(1, 1)),
    ("cells", None, NetworkDelays(0, 2)),
    ("lost cells", ReadingLosses.in_a_row(1), NetworkDelays(0, 0)),
    ("lost cells", ReadingLosses.in_a_row(1), NetworkDelays(1, 0)),
    ("lost cells", ReadingLosses.in_window(1, 3), NetworkDelays(1, 1)),
    ("boxes", None, NetworkDelays(1, 1)),
    ("boxes", ReadingLosses.in_a_row(2), NetworkDelays(0, 0)),
    ("boxes", ReadingLosses.in_a_row(1), NetworkDelays(1, 0)),
    ("boxes", ReadingLosses.in_window(2, 4), NetworkDelays(0, 1)),
]


def solve(kind, losses, delays, safe=SAFE):
    if kind == "boxes":
        m = knowledge(losses)
        return late_safety(m, delays, m.inside(safe), initial_input=1)
    a = reading_cells()
    m = a if losses is None else LostReadings(a, losses)
    return late_safety(m, delays, cells_inside(a, safe), initial_input=1)


@pytest.mark.parametrize("kind,losses,delays", CASES)
def test_every_run_from_a_guaranteed_start_is_safe(kind, losses, delays):
    c = solve(kind, losses, delays)
    ok = c.guaranteed(GRID[:, None])
    assert ok.any() and not ok.all()
    assert explore(c, SAFE, GRID[ok][::2].tolist()) > 100


def test_enumeration_catches_a_controller_built_for_less_delay():
    """The check above is able to fail: act on a reading that is one period old as if it were
    the present one."""
    now = solve("cells", None, NetworkDelays(0, 0))
    c = solve("cells", None, NetworkDelays(1, 0))
    m, dom = c.game.n_inputs, now.controller.domain
    c.controller = SimpleNamespace(
        domain=np.repeat(dom, m), allowed_inputs=lambda g: now.controller.allowed_inputs(g // m)
    )
    with pytest.raises(AssertionError):
        explore(c, SAFE, [6.0])


def test_packets_with_random_delays_and_losses():
    """Explicit packets: delays below the largest one, packets out of order, repeated contents."""
    rng = np.random.default_rng(0)
    for kind, losses, delays in [
        ("cells", None, NetworkDelays((0, 1), (0, 1), sensor_losses=1)),
        ("boxes", ReadingLosses.in_a_row(1), NetworkDelays((0, 1), (0, 0), actuator_losses=1)),
        ("lost cells", ReadingLosses.in_a_row(1), NetworkDelays((0, 1), 0)),
    ]:
        c = solve(kind, losses, delays, safe=X)
        x0s = GRID[c.guaranteed(GRID[:, None])]
        assert x0s.size
        lost = 0
        for _ in range(30):
            run = simulate_late(
                c, lambda x, u: x + u + rng.choice([-0.4, 0.4]), [rng.choice(x0s)], 40, rng=rng
            )
            assert run["x"].min() >= 0 and run["x"].max() <= 12 and len(run["u"]) == 40
            lost += np.isnan(run["readings"]).sum()
        assert (lost > 0) == (losses is not None)


# ------------------------------------------------------------------ against what ddma had


def test_no_delay_and_no_loss_is_the_known_controller():
    a = reading_cells()
    safe = cells_inside(a, SAFE)
    c = late_safety(a, NetworkDelays(0, 0), safe)
    assert np.array_equal(c.controller.domain, ddma.safety(a, safe).domain)
    k = knowledge()
    kc = KnowledgeController(ddma.safety(k, k.inside(SAFE)))
    c = late_safety(k, NetworkDelays(0, 0), k.inside(SAFE))
    assert np.array_equal(c.guaranteed(GRID[:, None]), kc.guaranteed(GRID[:, None]))
    # a pattern that never loses anything adds nothing
    assert LostReadings(a, ReadingLosses.none()).n_states == a.n_states


def line(n=12):
    """x+ = x + u on the cells [i - 1/2, i + 1/2]: deterministic, exact."""
    u = np.array([-1, 0, 2])
    nxt = np.arange(n)[:, None] + u
    ok = (nxt >= 0) & (nxt < n)
    f = np.where(ok, nxt, 0)[..., None]
    X = grid_partition(Box([-0.5], [n - 0.5]), [n])
    U = FinitePointPartition(u[:, None].astype(float))
    return GridAbstraction(X, U, ok, f, f, None, None, None, None, "integer steps")


@pytest.mark.parametrize("s,a", [(1, 0), (1, 1), (2, 1)])
def test_same_starts_as_the_network_controller_without_disturbance(s, a):
    """Without a disturbance the present state can be computed (R-0149, item 4); shifting both
    delays to the inputs must then win the same starts, with the same number of steps."""
    g, d = line(), NetworkDelays(s, a)
    x = np.arange(12)[:, None]
    safe = (np.arange(12) >= 2) & (np.arange(12) <= 9)
    old = network_safety(g, d, safe, initial_input=0)
    new = late_safety(g, d, safe, initial_input=0)
    assert np.array_equal(new.guaranteed(x), old.start_cells)
    target, avoid = np.arange(12) == 7, np.arange(12) == 3
    old = network_reach_avoid(g, d, target, avoid, initial_input=0)
    new = late_reach_avoid_known(g, d, target, avoid, initial_input=0)
    assert np.array_equal(new.steps_bound(x), old.start_value)
    assert old.start_cells.any()


def words_game(succ, enabled, safe, most):
    """Yang and Ozay 2021, Sec. 4.3, by brute force for "at most ``most`` lost in a row": at a
    reading, choose a word of ``most + 1`` inputs; the next reading comes after 1, ...,
    ``most + 1`` steps. Largest set of states from which the state stays safe for ever."""
    n, m = len(succ), len(succ[0])
    win = {q for q in range(n) if safe[q]}
    while True:
        keep = set()
        for q in win:
            for word in itertools.product(range(m), repeat=most + 1):
                S, ok = {q}, True
                for p in word:
                    if not all(enabled[z][p] for z in S):
                        ok = False
                        break
                    S = {t for z in S for t in succ[z][p]}
                    if not S <= win:
                        ok = False
                        break
                if ok:
                    keep.add(q)
                    break
        if keep == win:
            return win
        win = keep


def test_lost_readings_of_an_exact_state_are_yang_ozay():
    rng = np.random.default_rng(4)
    some = 0
    for _ in range(40):
        n, m = 7, 3
        succ = [[sorted(set(rng.integers(0, n, rng.integers(1, 3)).tolist())) for _ in range(m)]
                for _ in range(n)]  # fmt: skip
        safe = rng.random(n) < 0.8
        rows = [np.array(s, np.int64) for r in succ for s in r]
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
        T = ExplicitTransitions(np.ones((n, m), bool), ptr, np.concatenate(rows))
        for most in (1, 2):
            L = LostReadings(T, ReadingLosses.in_a_row(most))
            got = set(np.flatnonzero(ddma.safety(L, L.lift(safe)).domain[L.single]).tolist())
            assert got == words_game(succ, np.ones((n, m), bool), safe, most)
            some += 0 < len(got) < safe.sum()
    assert some > 5


# ------------------------------------------------------------------ what it costs


def test_more_delay_or_loss_never_helps_and_repeating_readings_differs():
    n = {}
    for d in range(3):
        n[d] = solve("cells", None, NetworkDelays(d, 0)).guaranteed(GRID[:, None])
    assert n[0].sum() > n[1].sum() >= n[2].sum()
    lost = solve("lost cells", ReadingLosses.in_a_row(1), NetworkDelays(0, 0))
    lost = lost.guaranteed(GRID[:, None])
    assert np.all(n[0] | ~lost)
    # a reading that is lost at times is better than one that is always a period late
    assert np.all(lost | ~n[1])


# ------------------------------------------------------------------ knowledge boxes


def test_knowledge_box_holds_the_state_after_losses():
    ab = knowledge(ReadingLosses.in_a_row(2))
    assert set(ab.loss_state.tolist()) == {0, 1, 2}
    T, rng = ab.finite_transitions(), np.random.default_rng(1)
    seen = 0
    for _ in range(200):
        x = rng.uniform(3, 9, 1)
        q, j = int(ab.start[ab.reading_cell(MEAS.read(x[None], rng)[0])]), 0
        for _ in range(8):
            ps = np.flatnonzero(ab.enabled[q])
            if ps.size == 0:
                break
            p = int(rng.choice(ps))
            x = x + INPUTS[p] + rng.uniform(-0.4, 0.4, 1)
            gone, j = ab.losses.draw(j, rng)
            if gone:
                t = ab.update_lost(q, p)
            else:
                t = ab.update(q, p, ab.reading_cell(MEAS.read(x[None], rng)[0]))
            assert t in T.successors(q, p) and ab.loss_state[t] == j
            lo, hi = ab.boxes([t])
            assert np.all(lo[0] - 1e-9 <= x) and np.all(x <= hi[0] + 1e-9)
            q, seen = t, seen + gone
        if ab.losses.lost[ab.loss_state[q]] < 0 and ab.enabled[q].any():
            with pytest.raises(ValueError, match="allows no loss"):
                ab.update_lost(q, int(np.flatnonzero(ab.enabled[q])[0]))
    assert seen > 50


def test_knowledge_controller_takes_lost_readings():
    ab = knowledge(ReadingLosses.in_a_row(1))
    kc = KnowledgeController(ddma.safety(ab, ab.inside(SAFE)))
    assert set(kc.guarantee.results) == {"R-0076", "R-0266"}
    assert ab.method_parameters()["losses"]["lost"] == [1, -1]
    rng = np.random.default_rng(2)
    run = kc.closed_loop([6.0], lambda x, u: x + u + rng.choice([-0.4, 0.4]), 200, rng, "random")
    assert np.isnan(run.ys).sum() > 20
    assert run.xs.min() >= 1 and run.xs.max() <= 11


def test_blind_first_input_counts_a_lost_second_reading():
    """p+ = p + v + u with a speed v that is not read (tests/test_core_knowledge.py)."""
    box = Box([0.0, -6.0], [10.0, 6.0])
    orc = MonotoneReachability(
        lambda x, u, w=None: np.stack([x[:, 0] + x[:, 1] + u[:, 0], x[:, 1]], axis=1),
        eps=[0, 0], origin="signs",
    )  # fmt: skip
    m = BoxMeasurement(2, 0.05, measured=(0,))
    U = np.arange(-6.0, 7.0, 2.0)[:, None]
    guaranteed = []
    x = np.array([[5.0, 1.0], [5.0, 0.2], [5.0, -2.5]])
    for losses in (None, ReadingLosses((0, 1), (1, -1)), ReadingLosses.in_a_row(1)):
        ab = build_knowledge_abstraction(
            orc, Observation(m, losses), box, U, [40], [40, 12], first_inputs=(3,)
        )
        kc = KnowledgeController(ddma.safety(ab, ab.inside(box)))
        guaranteed.append(kc.guaranteed(x, first_input=3))
    assert guaranteed[0].all()
    # when the second reading is lost the speed is still unknown, so nothing is guaranteed
    assert not guaranteed[1].any() and not guaranteed[2].any()
    # the box after the blind input was not built: not guaranteed, no error
    ab = build_knowledge_abstraction(
        orc, Observation(m, ReadingLosses.in_a_row(1)), box, U, [40], [40, 12]
    )
    kc = KnowledgeController(ddma.safety(ab, ab.inside(box)))
    assert not kc.guaranteed(x, first_input=3).any()


# ------------------------------------------------------------------ reach, errors, records


def test_reach_with_late_and_lost_readings():
    a = reading_cells(25, 1.5 * INPUTS)
    model = LostReadings(a, ReadingLosses.in_a_row(1))
    goal, wall = Box([7.0], [12.0]), Box([0.0], [1.0])
    c = late_reach_avoid_known(
        model, NetworkDelays(1, 0), cells_inside(a, goal), cells_meeting(a, wall), initial_input=1
    )
    x = GRID[:, None]
    ok = c.guaranteed(x)
    assert ok[GRID == 4.0].all() and not ok[GRID <= 1.0].any()
    rng = np.random.default_rng(5)
    for x0 in GRID[ok]:
        bound = c.steps_bound([[x0]])[0]
        run = simulate_late(c, lambda x, u: x + u + rng.uniform(-0.4, 0.4), [x0], 60, rng=rng)
        k = run["known_reached"]
        assert k is not None and k <= bound
        assert run["x"][k, 0] >= 7 and np.all(run["x"][: k + 1, 0] > 1)


def test_reach_run_that_starts_in_the_target_and_calls_after_the_end():
    a = reading_cells(25, 1.5 * INPUTS)
    c = late_reach_avoid_known(a, NetworkDelays(0, 0), cells_inside(a, Box([7.0], [12.0])))
    assert c.guaranteed([[9.0]])[0] and c.steps_bound([[9.0]])[0] == 0
    run = simulate_late(c, lambda x, u: x + u, [9.0], 5)
    assert run["known_reached"] == 0 and run["u"].shape == (0, 1)
    c.reset()
    assert [c.step(np.array([y])) for y in (9.0, 3.0, 9.0)] == [None] * 3
    c.reset()
    assert c.step(np.array([4.0])) is not None


def test_a_lost_reading_can_hide_that_the_target_was_reached():
    """R-0266, item 6: from 2, input 0 leads to 3 or 4 and input 1 swaps them, so 3 is visited
    in every run, but with lost readings the controller never knows when."""
    succ = [[[2], [2]], [[2], [2]], [[3, 4], [2]], [[3], [4]], [[4], [3]]]
    rows = [r for s in succ for r in s]
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    T = ExplicitTransitions(np.ones((5, 2), bool), ptr, np.concatenate(rows))
    goal, never = np.arange(5) == 3, np.zeros(5, bool)
    assert ddma.reach_avoid(T, goal, never).domain[2]
    L = LostReadings(T, ReadingLosses((0,), (0,)))
    assert not ddma.reach_avoid(L, L.lift(goal), L.lift(never)).domain[2]


def test_refusals():
    a = reading_cells()
    safe = cells_inside(a, SAFE)
    with pytest.raises(TypeError, match="Observation"):
        LostReadings(knowledge(), ReadingLosses.none())
    with pytest.raises(ValueError, match="max_states"):
        LostReadings(a, ReadingLosses.in_a_row(1), max_states=30)
    with pytest.raises(ValueError, match="initial_input"):
        late_safety(a, NetworkDelays(1, 0), safe, initial_input=7)
    c = late_safety(a, NetworkDelays(1, 0), safe, initial_input=1)
    with pytest.raises(ValueError, match="bound on the steps"):
        c.steps_bound([[5.0]])
    with pytest.raises(ValueError, match="guaranteed"):
        simulate_late(c, lambda x, u: x, [0.0], 3)
    assert c.step() == 1
    with pytest.raises(ValueError, match="instant 0"):
        c.step(None)
    c.reset()
    c.step()
    c.step([6.0])
    with pytest.raises(ValueError, match="no loss pattern"):
        c.step(None)


def test_guarantee_names_the_network_and_the_sources():
    c = solve("lost cells", ReadingLosses.in_a_row(1), NetworkDelays(1, 1))
    g = c.guarantee
    assert g.results == ("R-0266",)
    assert {"chen2018unsure", "yang2021missing"} <= {s.key for s in g.sources}
    assert "at most 1 lost in a row" in g.assumptions[0].statement


# --------------------------------------------- small calculation, comparison and reproduction


def corridor(n):
    """Tiles 0..n-1, x+ = x + u + w with u, w in {-1, 0, 1}; a step that may leave is refused."""
    enabled, rows = np.zeros((n, 3), bool), []
    for x, i in itertools.product(range(n), range(3)):
        nxt = [x + i - 1 + w for w in (-1, 0, 1)]
        enabled[x, i] = min(nxt) >= 0 and max(nxt) < n
        rows.append(nxt if enabled[x, i] else [])
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    return ExplicitTransitions(enabled, ptr, np.concatenate([np.array(r, int) for r in rows]))


@pytest.mark.parametrize(
    "n, at_once, late, lost",
    [(4, [1] * 4, [0] * 4, [0] * 4), (5, [1] * 5, [0, 1, 1, 1, 0], [1] * 5)],
)
def test_corridor_example_of_the_theory_page(n, at_once, late, lost):
    T, safe = corridor(n), np.ones(n, bool)
    assert ddma.safety(T, safe).domain.tolist() == [bool(v) for v in at_once]
    G = DelayedInputTransitions(T, 1)
    W = ddma.safety(G, G.lift(safe)).domain
    assert [bool(W[G.number(q, [1])]) for q in range(n)] == [bool(v) for v in late]
    L = LostReadings(T, ReadingLosses.in_a_row(1))
    W = ddma.safety(L, L.lift(safe)).domain
    assert W[L.single].tolist() == [bool(v) for v in lost]


def test_comparison_entry_is_safe_and_late_readings_cost_starts():
    import ddma.comparison as cmp

    b = ddma.benchmarks.get("thermal_two_zone_read")
    budget = cmp.default_budget("thermal_two_zone_read")
    shares = []
    for delay, most in (((0, 0), 0), ((1, 0), 1)):
        run = cmp.compare(
            [b],
            ["ddma.late_readings.knowledge.horizon"],
            replace(budget, options={**budget.options, "late_delays": delay, "late_losses": most}),
        ).runs[0]
        assert run.status == "ok", run.message
        assert run.metrics["violation_rate"] == 0 and run.metrics["undefined_rate"] == 0
        shares.append(run.metrics["certified_fraction"])
    assert shares[0] > shares[1] > 0.5


def test_reproduction_of_yang_ozay_example_3(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parent.parent / "reproductions")
    import adhs2021_yang as rep

    T, safe = rep.model()
    _, full, win = rep.solve(T, safe, None)
    L, ctrl, win_lost = rep.solve(T, safe, ReadingLosses.in_window(2, 4))
    np.testing.assert_array_equal(win, win_lost)
    with_all = rep.crossing_time(T, None, full, (0,))
    assert with_all < rep.crossing_time(T, L, ctrl, (1, 1, 0, 0))
    L0, blind, _ = rep.solve(T, safe, ReadingLosses((0,), (0,)))
    assert rep.crossing_time(T, L0, blind, (1,)) is None
