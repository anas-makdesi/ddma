"""Controllers of single parts that keep promises (R-0239, items 4 and 5) and the four rooms of
Apaza-Perez and Girard 2021."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    Contract,
    LinearCoupling,
    LinearSystem,
    Promise,
    check_contracts,
    falsify_contracts,
    interconnect,
)
from ddma.core.finite_model.finite import IndexBoxTransitions, as_finite
from ddma.core.network.promises import Region, _from_regions
from ddma.methods.attractivity_contracts import _Round, _successors, attractivity_contracts
from ddma.methods.promise_control import PartAbstractions, cell_moves, control_part

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))

SWAP = LinearCoupling(F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]])
HEAT = np.linspace(-0.5, 0.5, 21)[:, None]


def I(a, b=None):  # noqa: E743 - an interval
    return Box([-a], [a]) if b is None else Box([a], [b])


def room(limit=5.0, weather=0.1, start=5.0):  # x+ = 0.9 x + u + 0.1 (other room) + weather
    return LinearSystem(
        [[0.9]],
        [[1.0]],
        input_space=I(0.5),
        state_space=I(limit),
        E=[[0.1, 1.0]],
        disturbance=Box([-limit, -weather], [limit, weather]),
        initial=I(start),
    )


def pair(controller, contract, start, weather=0.1):
    loop = controller.closed_loop(I(start))
    return interconnect(
        [loop, loop],
        disturbance_coupling=SWAP,
        disturbance=Box([-weather] * 2, [weather] * 2),
        contracts=[contract, contract],
    )


# ----------------------------------------------------------------------- one part at a time


def test_cells_and_monitor_moves():
    P = Promise.deadline(I(1), 2, before=I(3))
    edges = np.linspace(-4, 4, 17)
    lo, hi = edges[:-1, None], edges[1:, None]
    for s in range(P.n_states):
        moves, bad = cell_moves(P, s, lo, hi)
        for q in range(len(lo)):
            values = np.linspace(lo[q, 0], hi[q, 0], 41)
            steps = {P.step(s, [v]) for v in values}
            assert (None in steps) <= bad[q]
            assert steps - {None} <= {t for m, t in moves if m[q]}


def test_cells_that_hold_a_forbidden_value_are_bad():
    gap = [(R, 0) for R in Region.of(I(3)).minus(Region.of(I(1, 1)))]
    never = _from_regions([gap], "monitor", "never exactly 1", 1)
    lo, hi = np.array([[0.0], [1.0], [0.5], [1.5]]), np.array([[0.5], [1.5], [1.5], [2.0]])
    assert cell_moves(never, 0, lo, hi)[1].tolist() == [False, True, True, False]


@pytest.mark.parametrize("knows", ["time", "received"])
def test_two_rooms_with_a_timetable(knows):
    s = [5 - 0.35 * k for k in range(11)]
    G = Promise.timetable([I(v) for v in s])
    c = Contract(G, disturbances=Promise.stack([G, I(0.1)]))
    p = control_part(room(), c, 400, HEAT, knows=knows)
    assert p.found and p.covers(I(5))
    net = pair(p, c, 5.0)
    r = check_contracts(net)
    assert r.proven and r.guarantee.results == ("R-0239",)
    assert falsify_contracts(net, steps=20, runs=40) is None
    # the proof belongs to this contract and this start set only
    loop = net.components[0]
    assert loop.certify_contract(Contract(G), reads="output") is None
    assert loop.certify_contract(c, reads="state") is None


def test_too_fast_or_wide_is_not_proven():
    G = Promise.timetable([I(5 - 0.45 * k) for k in range(9)])  # faster than the heater allows
    c = Contract(G, disturbances=Promise.stack([G, I(0.1)]))
    p = control_part(room(), c, 200, HEAT)
    assert not p.covers(I(5))
    assert not check_contracts(pair(p, c, 5.0)).proven
    slow = Promise.timetable([I(5 - 0.35 * k) for k in range(11)])
    c = Contract(slow, disturbances=Promise.stack([slow, I(0.1)]))
    assert not control_part(room(), c, 200, HEAT).covers(I(5.5))  # outside the grid


def test_door_that_opens_sometimes():
    """Back within 6 steps after the door was open, if it opens at most once in 20 steps. The
    controller must notice the door: with the time alone it does not work."""
    door = Promise.at_most_once(I(0.05), I(2.0), 20)
    G = Promise.back_within(I(2.0), 6, limits=I(4))
    c = Contract(G, disturbances=Promise.stack([G, door]))
    part = room(4.0, 2.0, 1.0)
    p = control_part(part, c, 80, HEAT, knows="received")
    assert p.covers(I(1))
    net = pair(p, c, 1.0, weather=2.0)
    both = Promise.stack([door, door])
    assert check_contracts(net, disturbances=both).proven
    assert falsify_contracts(net, disturbances=both, steps=40, runs=30) is None
    assert falsify_contracts(net, steps=40, runs=30) is not None  # a door that is always open
    assert not control_part(part, c, 80, HEAT, knows="time").found


def test_wrong_input_is_refused():
    c = Contract(I(5), disturbances=Box([-5, -0.1], [5, 0.1]))
    with pytest.raises(ValueError, match="knows"):
        control_part(room(), c, 10, HEAT, knows="everything")
    with pytest.raises(ValueError, match="chooses the input"):
        control_part(room(), Contract(I(5), inputs=I(1)), 10, HEAT)
    with pytest.raises(ValueError, match="whole state"):
        control_part(room(), Contract(Box([0, 0], [1, 1])), 10, HEAT)


# ------------------------------------------------------------------------- the four rooms


@pytest.fixture(scope="module")
def four_rooms():
    import cdc2021_apazaperez as m

    return m


def test_figure_1_every_room_a_part(four_rooms):
    m = four_rooms
    r = m.solve(m.ONE_ROOM_EACH, 100, middle=True)
    assert r.found and r.rounds == 6
    for k, (lo, hi) in enumerate(m.FIG1):  # read from the figure, one cell is 0.08
        for i in range(4):
            b = r.attractor_box(i, k)
            assert abs(b.lo[0] - lo) < 0.09 and abs(b.hi[0] - hi) < 0.09
    assert np.allclose([b.mean() for b in r.basins], 0.92)


@pytest.fixture(scope="module")
def two_parts(four_rooms):
    return four_rooms.solve(four_rooms.TWO_PARTS, 50)


def test_levels_agree_with_the_fixed_points_of_the_source(four_rooms):
    """The sets of ddma against the value iterations (1) to (4) of the paper, computed directly."""
    m, rng = four_rooms, np.random.default_rng(0)
    part = m.part([0])
    p = PartAbstractions(part, part.state_space, [24], m.heater_inputs(1))
    T = as_finite(p.at(Box([34.0], [46.0])))
    for _ in range(5):
        enabled = T.enabled_mask & (rng.random(T.enabled_mask.shape) < 0.8)
        h = rng.integers(0, 6, 24) / 2.0

        def worst(
            W, enabled=enabled
        ):  # min over enabled inputs of the largest value of W over the successors
            out = np.full(24, np.inf)
            for q, u in zip(*np.nonzero(enabled)):
                a, b = int(T.first[q, u][0]), int(T.last[q, u][0])
                out[q] = min(out[q], W[a : b + 1].max())
            return out

        stay = h.copy()
        for _ in range(200):
            stay = np.maximum(h, worst(stay))
        reach = stay.copy()
        for _ in range(200):
            reach = np.minimum(stay, worst(reach))
        R = _Round(T, enabled, h)
        for j, level in enumerate(R.levels):
            assert np.array_equal(R.stay(j).winning, stay <= level)
            assert np.array_equal(R.reach(j).winning, reach <= level)
            if R.stay(j).winning.any():
                C, steps = R.controller(j, R.reach(j).winning)
                now = R.reach(j).winning.copy()  # follow C from the whole basin
                for _ in range(steps):
                    new = np.zeros(24, bool)
                    for q in np.flatnonzero(now):
                        assert C[q].any() and np.all(enabled[q] | ~C[q])
                        for u in np.flatnonzero(C[q]):
                            new[int(T.first[q, u][0]) : int(T.last[q, u][0]) + 1] = True
                    now = new
                assert np.all(R.stay(j).winning[now])


def test_steps_count_changes_of_the_aim_on_the_way():
    """Cell 7 leads to 4 or 5. Both could go to the near goal 9 next, but 4 aims at the better
    goal 0, four steps away: five steps in all."""
    first = np.repeat(np.array([0, 0, 1, 2, 3, 9, 9, 4, 9, 9])[:, None], 2, axis=1)
    last = first.copy()
    last[7] = 5
    first[4, 1] = last[4, 1] = 9
    h = np.array([0.0, 2, 2, 2, 2, 2, 2, 2, 2, 1])
    T = IndexBoxTransitions((10,), np.ones((10, 2), bool), first[..., None], last[..., None])
    R = _Round(T, T.enabled_mask, h)
    C, steps = R.controller(1, np.ones(10, bool))
    assert steps == 5
    now = np.ones(10, bool)
    for _ in range(steps):
        now = _successors(T, C & now[:, None])
    assert np.all(R.stay(1).winning[now])


def test_two_parts_nested_and_proven(four_rooms, two_parts):
    m, r = four_rooms, two_parts
    assert r.found and all(c.proven for c in r.checks)
    for before, after in zip(r.attractors, r.attractors[1:]):
        assert all(np.all(a <= b) for a, b in zip(after, before))
    assert r.steps == sorted(r.steps)
    x0 = np.array([16.0, 23.0, 16.5, 22.5])
    net = interconnect(
        r.closed_loops([Box(x0[g], x0[g]) for g in m.TWO_PARTS]),
        disturbance_coupling=m.coupling(m.TWO_PARTS),
        reads="output",
        contracts=r.contracts,
    )
    assert check_contracts(net).proven
    assert falsify_contracts(net, runs=1, steps=40) is None


def test_two_parts_keep_the_timetable_from_every_corner_of_the_basin(four_rooms, two_parts):
    """Simulated with random allowed inputs in place of the smallest one."""
    m, r = four_rooms, two_parts
    net, rng = m.building(m.TWO_PARTS), np.random.default_rng(0)
    for _ in range(30):
        x = []
        for c, b in zip(r.controllers, r.basins):
            lo, hi = c.grid.cell_boxes(rng.choice(np.flatnonzero(b), 1))
            x.append(np.where(rng.random(2) < 0.5, lo[0], hi[0]))
        x, states = np.concatenate(x), [0, 0]
        for _ in range(r.steps[-1] + 5):
            u = []
            for i, g in enumerate(m.TWO_PARTS):
                states[i] = r.contracts[i].guarantee.step(states[i], x[g])
                assert states[i] is not None
                c = r.controllers[i]
                row = c.allowed[int(c.grid.index_of(x[None, g])[0])]
                u.append(c.abstractions.inputs[rng.choice(np.flatnonzero(row))])
            w = net.disturbance_coupling.F_y @ x
            x = np.concatenate(
                [p.dynamics(x[g], v, w[g])[0] for p, g, v in zip(net.components, m.TWO_PARTS, u)]
            )


def test_tampered_controller_loses_its_proof(two_parts):
    """The final check does not trust the iteration."""
    c, basin = two_parts.controllers[0], two_parts.basins[0]
    kept = c.allowed.copy()
    first = c.contract.disturbances.guards_at(0)[0][0]
    c.allowed[:] = as_finite(c.abstractions.at(first)).enabled_mask
    try:
        assert not c.follow(basin).proven
    finally:
        c.allowed[:] = kept
    assert c.follow(basin).proven


def test_goals_out_of_reach_and_wrong_input(four_rooms):
    m = four_rooms
    net = m.building(m.ONE_ROOM_EACH)
    small = [Box([19.99], [20.01])] * 4
    inputs = [m.heater_inputs(1)] * 4
    r = attractivity_contracts(net, small, [100] * 4, inputs)
    assert not r.found and "stopped shrinking" in r.reason
    assert all(c.proven for c in r.checks)  # the timetable that was found still holds
    with pytest.raises(ValueError, match="one target"):
        attractivity_contracts(net, small[:2], [100] * 4, inputs)
    with pytest.raises(ValueError, match="inside its target"):
        attractivity_contracts(net, small, [100] * 4, inputs, aims=[Box([18], [19])] * 4)


# ------------------------------------------------------------------- Monir et al. 2025


def test_monir_examples():
    import cdc2025_monir as m

    for promise, s in ((m.exact_time, 11.5), (m.deadline, 12.5)):
        assert check_contracts(m.network(s, promise(s))).proven
        assert falsify_contracts(m.network(40.0, promise(40.0))) is not None
