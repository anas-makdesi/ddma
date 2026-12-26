"""Control over a network (Zamani, Mazo, Khaled and Abate 2018; ddma.methods.networked_control)."""

import itertools

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma import reach_avoid
from ddma.core import Box, DeterministicTransitions, ExplicitTransitions, FinitePointPartition
from ddma.methods.networked_control import (
    NOTHING,
    DelayedInputTransitions,
    NetworkDelays,
    network_model,
    network_reach_avoid,
    network_recurrence,
    network_safety,
    network_transition_count,
    newest_arrived,
    simulate_network,
)
from ddma.methods.symbolic import GridAbstraction, grid_partition


def table(succ):
    """ExplicitTransitions from ``succ[q][p]`` (lists of states)."""
    en = np.array([[len(s) > 0 for s in row] for row in succ])
    rows = [np.array(sorted(s), np.int64) for row in succ for s in row]
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    return ExplicitTransitions(en, ptr, np.concatenate(rows))


def random_system(rng, n_q, n_p, most=2, empty=0.0):
    return [
        [
            []
            if rng.random() < empty
            else sorted(set(rng.integers(0, n_q, rng.integers(1, most + 1)).tolist()))
            for _ in range(n_p)
        ]
        for _ in range(n_q)
    ]


def line(n=12, inputs=(-1, 0, 1)):
    """x+ = x + u on the cells [i - 1/2, i + 1/2]: deterministic, exact."""
    u = np.array(inputs)
    nxt = np.arange(n)[:, None] + u
    ok = (nxt >= 0) & (nxt < n)
    X = grid_partition(Box([-0.5], [n - 0.5]), [n])
    U = FinitePointPartition(u[:, None].astype(float))
    f = np.where(ok, nxt, 0)[..., None]
    return GridAbstraction(X, U, ok, f, f, None, None, None, None, "integer steps")


def step(x, u):
    return np.asarray(x, float) + np.asarray(u, float)


# ------------------------------------------------------------------ delays and packets


def test_newest_arrived_is_the_source_formula():
    """lambda and kappa of (4.2) as printed, for every combination of delays."""
    for lo, hi in [(1, 1), (1, 3), (2, 4), (0, 2)]:
        n = hi - lo

        def kappa(j, d, lo=lo, hi=hi):  # d[l]: delay of the packet sent l periods ago, l = lo..hi
            return min([max(0, d[m] - m) for m in range(lo, hi - j + 1)] + [1])

        for combo in itertools.product(range(lo, hi + 1), repeat=n + 1):
            d = dict(zip(range(lo, hi + 1), combo))
            values = [kappa(j, d) for j in range(n + 1)]
            lam = max(j for j in range(n + 1) if values[j] == min(values))
            assert newest_arrived(combo, first=lo) == hi - lam


def test_newest_arrived_needs_an_arrived_packet():
    with pytest.raises(ValueError, match="no packet"):
        newest_arrived((3, 3))


def test_delays_are_checked():
    assert NetworkDelays(2, (0, 1)).sensor == (2, 2)
    d = NetworkDelays((1, 2), (1, 3), sensor_losses=1, actuator_losses=2)
    assert (d.sensor_steps, d.actuator_steps) == (3, 5)
    for bad in [(2, 1), (-1, 1), (0.5, 1)]:
        with pytest.raises(ValueError):
            NetworkDelays(bad)


# ------------------------------------------------------------------ the map L


def packet_runs(succ, sensor, actuator, x0, u0, inputs, n):
    """Every run of n periods of the loop with real packets: states the plant can be in and
    whether the controller has a state, by enumerating the delays (no use of ddma's code)."""
    out = set()
    s_all = list(itertools.product(range(sensor[0], sensor[1] + 1), repeat=n))
    a_all = list(itertools.product(range(actuator[0], actuator[1] + 1), repeat=n))
    for ds in s_all:
        for da in a_all:
            frontier = [((x0,), ())]
            for k in range(n):
                has = any(i + ds[i] <= k for i in range(k + 1))
                arrived = [i for i in range(k + 1) if i + da[i] <= k]
                p = inputs[max(arrived)] if arrived else u0
                frontier = [
                    (xs + (z,), seen + (has,)) for xs, seen in frontier for z in succ[xs[-1]][p]
                ]
            out |= set(frontier)
    return out


@pytest.mark.parametrize("sensor,actuator", [((1, 1), (1, 1)), ((0, 1), (1, 2)), ((1, 2), (0, 1))])
def test_model_has_the_runs_of_the_packets(sensor, actuator):
    """The plant states of the model's runs under a fixed input sequence are those of the
    loop with explicit packets (open loop: the input sequence does not wait for packets).
    The first packets of the source's tuple have the largest delay, so runs of the model are
    runs of the packets; the converse holds for the input channel, whose first packet is sent
    after the start."""
    rng = np.random.default_rng(1)
    succ = random_system(rng, 4, 2)
    M = network_model(table(succ), NetworkDelays(sensor, actuator), initial=[0], initial_inputs=[0])
    n = 4
    N = sensor[1]
    for tail in itertools.product(range(2), repeat=n - N):
        seq = (0,) * N + tail  # the held input is sent while nothing has arrived
        runs = {(int(M.initial[0]),)}
        for p in seq:
            runs = {r + (int(s),) for r in runs for s in M.successors(r[-1], p)}
        got = {tuple(int(M.plant_state[s]) for s in r) for r in runs}
        want = {xs for xs, _ in packet_runs(succ, sensor, actuator, 0, 0, seq, n)}
        assert got == want


def test_source_tuple_reads_each_state_one_period_early():
    """R-0149, item 3: with a constant sensor delay N the packet of x_0 arrives at instant N;
    the source's tuple lets the controller act at N - 1, the corrected one at N."""
    P = table([[[0], [1]], [[1], [0]]])
    for N in (1, 2, 3):
        for timing, first in (("source", N - 1), ("received", N)):
            M = network_model(P, NetworkDelays(N, 1), initial=[0], timing=timing)
            k, layer = 0, {int(M.initial[0])}
            while M.waiting[list(layer)].all():
                layer = {int(s) for q in layer for p in M.enabled(q) for s in M.successors(q, p)}
                k += 1
            assert k == first
            assert not M.waiting[list(layer)].any()


def test_received_is_source_with_one_period_more():
    rng = np.random.default_rng(3)
    P = table(random_system(rng, 3, 2))
    a = network_model(P, NetworkDelays((1, 2), 1))
    b = network_model(P, NetworkDelays((2, 3), 1), timing="source")
    assert a.states == b.states
    np.testing.assert_array_equal(a.rows()[1], b.rows()[1])
    with pytest.raises(ValueError, match="delay of 0"):
        network_model(P, NetworkDelays(0, 1), timing="source")
    with pytest.raises(ValueError, match="max_states"):
        network_model(P, NetworkDelays((1, 2), 1), max_states=5)


def test_waiting_repeats_the_last_input():
    P = table([[[0], [1]], [[1], [0]]])
    M = network_model(P, NetworkDelays(1, 1), initial=[0])
    for s in np.flatnonzero(M.waiting):
        assert M.states[s][0][-1] == NOTHING
        assert M.enabled(s).tolist() == [M.states[s][1][0]]
    M.validate()


@pytest.mark.parametrize("seed", range(4))
def test_feedback_refinement_is_kept(seed):
    """R-0149, item 1: if Q is a feedback refinement relation from the plant to its finite
    model that relates each state to one cell, the lifted relation is one between the network
    models (brute force)."""
    rng = np.random.default_rng(seed)
    nc, nq, m = 5, 3, 2
    cell = np.concatenate([np.arange(nq), rng.integers(0, nq, nc - nq)])
    fine = random_system(rng, nc, m, 1)
    coarse = [
        [
            sorted({int(cell[z]) for x in range(nc) if cell[x] == q for z in fine[x][p]})
            for p in range(m)
        ]
        for q in range(nq)
    ]
    delays = NetworkDelays((1, 2), (1, 2))
    C, A = network_model(table(fine), delays), network_model(table(coarse), delays)
    index = {s: i for i, s in enumerate(A.states)}

    def image(i):
        xs, us, ds, da = C.states[i]
        return index[tuple(NOTHING if x == NOTHING else int(cell[x]) for x in xs), us, ds, da]

    img = np.array([image(i) for i in range(C.n_states)])
    assert set(img[C.initial]) == set(A.initial.tolist())
    for i in range(C.n_states):
        for p in A.enabled(img[i]):
            z = C.successors(i, p)
            assert z.size and set(img[z]) <= set(A.successors(img[i], p).tolist())


def test_feedback_refinement_needs_one_cell_per_state():
    """R-0149, item 1, first example: with two related cells the stored past states break it."""
    d = NetworkDelays(1, 1)
    M = network_model(table([[[0, 1]], [[0, 1]]]), d, initial_inputs=[0])
    both = [i for i, s in enumerate(M.states) if s[0] == (1, 1)]
    reached = {M.states[z][0] for i in both for z in M.successors(i, 0)}
    assert reached == {(0, 1), (1, 1)}  # the plant's next tuple (x, x) is related to (0, 0) too


def largest_alternating(A, B, out_a, out_b):
    """The largest relation in which every input of A has an answer in B (Def. 3.3 (ii)-(iii)
    of the source with precision 0), by removing pairs."""
    R = out_a[:, None] == out_b[None, :]
    while True:
        # hit[a, u, b']: some u-successor of a is related to b'
        new = R.copy()
        for a, b in zip(*np.nonzero(R)):
            for u in A.enabled(a):
                near = R[A.successors(a, u)].any(axis=0)
                if not any(near[B.successors(b, v)].all() for v in B.enabled(b)):
                    new[a, b] = False
                    break
        if np.array_equal(new, R):
            return R
        R = new


def counterexample():
    """The plant xi' = v, v in {-1, 0, 1}, sampled with period 1 and read as floor(xi) mod 3
    (its exact finite quotient), and the model with the inputs "go to class r"."""
    plant = table([[[(r + v) % 3] for v in (-1, 0, 1)] for r in range(3)])
    model = table([[[0], [1], [2]]] * 3)
    return plant, model


def test_theorem_5_1_fails_when_the_input_may_depend_on_the_state():
    """R-0149, item 2: plant and model are related both ways (precision 0, so also bisimilar),
    but no longer once an input can be applied for more than one period."""
    plant, model = counterexample()
    out = np.arange(3)
    np.testing.assert_array_equal(largest_alternating(model, plant, out, out), np.eye(3))
    np.testing.assert_array_equal(largest_alternating(plant, model, out, out), np.eye(3))

    def related(sensor, actuator, timing):
        d = NetworkDelays(sensor, actuator)
        A, B = network_model(model, d, timing=timing), network_model(plant, d, timing=timing)
        ab = largest_alternating(A, B, A.plant_state, B.plant_state)
        ba = largest_alternating(B, A, B.plant_state, A.plant_state)
        return (
            sum(ab[a, B.initial].any() for a in A.initial),
            sum(ba[b, A.initial].any() for b in B.initial),
        )

    assert related(1, 1, "source") == (9, 9)  # every input is applied for one period
    assert related(1, (1, 2), "source") == (0, 0)
    assert related(1, (1, 2), "received") == (0, 0)
    # constant delays, but the first input is held for two periods
    for case in [(1, 2, "source"), (2, 1, "source"), (1, 1, "received")]:
        assert related(*case)[0] == 3


def test_a_state_packet_can_not_be_used_before_it_arrives():
    """R-0149, item 3: x+ = 2x + u in [-1, 1] over delays of one period. The first input that
    the controller chooses must be -1 from 1/2 and 1 from -1/2, before anything arrived."""
    val = [-1, -0.5, 0, 0.5, 1]
    P = table(
        [[[val.index(2 * x + u)] if abs(2 * x + u) <= 1 else [5] for u in (-1, 0, 1)] for x in val]
        + [[[5]] * 3]
    )
    for timing, won in (("source", [-0.5, 0, 0.5]), ("received", [0])):
        M = network_model(P, NetworkDelays(1, 1), initial=range(5), initial_inputs=[1],
                          timing=timing)  # fmt: skip
        c = M.safety(M.plant_state < 5)
        assert [val[M.plant_state[s]] for s in M.initial if c.winning[s]] == won


# ------------------------------------------------------------------ counting


def brute_count(succ, sensor, actuator):
    """Transitions of the source's tuples without the dummy symbol, by enumeration."""
    n_q, m = len(succ), len(succ[0])
    follows = [set().union(*map(set, succ[q])) for q in range(n_q)]
    total = 0
    for xs in itertools.product(range(n_q), repeat=sensor):
        if all(xs[i] in follows[xs[i + 1]] for i in range(sensor - 1)):
            for us in itertools.product(range(m), repeat=actuator):
                total += len(succ[xs[0]][us[-1]]) * m
    return total


@pytest.mark.parametrize("sensor,actuator", [(1, 1), (2, 1), (2, 2), (3, 2)])
def test_transition_count(sensor, actuator):
    succ = random_system(np.random.default_rng(5), 4, 2, 3, empty=0.2)
    P = table(succ)
    assert network_transition_count(P, sensor, actuator) == brute_count(succ, sensor, actuator)
    assert network_transition_count(P, sensor, actuator, input_codes=4) == (
        brute_count(succ, sensor, actuator) * 2**actuator
    )


def test_transition_count_is_exact_beyond_64_bits():
    n = 50
    P = DeterministicTransitions(np.tile(np.arange(n), (n, 1)))  # input p leads to state p
    assert network_transition_count(P, 12, 3) == n**12 * n * n**3
    with pytest.raises(ValueError):
        network_transition_count(P, 0, 1)


# ------------------------------------------------------------------ the game


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_delayed_transitions_agree_with_their_table(delay):
    rng = np.random.default_rng(delay)
    P = table(random_system(rng, 5, 3, 2, empty=0.2))
    G = DelayedInputTransitions(P, delay)
    ptr, idx = G.rows()
    E = ExplicitTransitions(G.enabled_mask, ptr, idx)
    G.validate()
    assert G.n_transitions() == E.n_transitions() == P.n_transitions() * 3**delay
    for _ in range(5):
        W = rng.random(G.n_states) < 0.8
        np.testing.assert_array_equal(G.all_in(W), E.all_in(W))
        a, b = G.safety(W), E.safety(W)
        np.testing.assert_array_equal(a.winning, b.winning)
        T = rng.random(G.n_states) < 0.2
        a, b = G.reach_avoid(T, ~W), E.reach_avoid(T, ~W)
        np.testing.assert_array_equal(a.value, b.value)
        np.testing.assert_array_equal(a.allowed, b.allowed)


@pytest.mark.parametrize("seed", range(3))
def test_past_states_do_not_matter(seed):
    """R-0149, item 4: the game on (q, u_1..u_d) wins the same states as the full model L,
    and the first instants give the same start states."""
    rng = np.random.default_rng(seed)
    succ = random_system(rng, 6, 2, 2)
    P, d = table(succ), NetworkDelays(2, 2)
    target, avoid = rng.random(6) < 0.3, rng.random(6) < 0.2
    avoid &= ~target
    M = network_model(P, d, initial_inputs=[0])
    full = M.reach_avoid(target[M.plant_state], avoid[M.plant_state])
    G = DelayedInputTransitions(P, 2)
    small = G.reach_avoid(G.lift(target), G.lift(avoid))
    for s in np.flatnonzero(~M.waiting):
        xs, us, _, _ = M.states[s]
        assert full.value[s] == small.value[int(G.number(xs[0], us))]
    from ddma.methods.networked_control import _first_instants, _held

    v = _first_instants(P, 0, small.value[_held(G, 0)], d.sensor_steps, avoid, target)
    np.testing.assert_array_equal(v, full.value[M.initial])


def test_no_delay_is_the_plain_game():
    A = line()
    target = np.zeros(12, bool)
    target[9:] = True
    c = network_reach_avoid(A, NetworkDelays(0, 0), target, step=step)
    np.testing.assert_array_equal(c.start_value, reach_avoid(A, target).value)


def test_each_delay_costs_one_period():
    """On a line the held input 0 is lost time: N^sc + N^ca periods more."""
    A = line()
    target = np.zeros(12, bool)
    target[9:] = True
    free = reach_avoid(A, target).value
    for s, a in [(1, 0), (0, 1), (2, 1), (1, 3)]:
        c = network_reach_avoid(A, NetworkDelays(s, a), target, step=step, initial_input=1)
        np.testing.assert_array_equal(c.start_value, np.where(target, 0, free + s + a))


# ------------------------------------------------------------------ closed loops


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    "delays",
    [
        NetworkDelays((0, 2), (1, 2)),
        NetworkDelays((1, 2), (0, 1), sensor_losses=1, actuator_losses=2),
        NetworkDelays(0, 0),
    ],
)
def test_closed_loops_over_the_network(delays, quantized):
    A = line(16)
    cells = np.arange(16)
    f = None if quantized else step
    hole = cells == 0
    target = cells >= 13
    c = network_reach_avoid(A, delays, target, hole, step=f, initial_input=1)
    assert c.start_cells.any()
    rng = np.random.default_rng(0)
    for x0 in rng.uniform(-0.5, 15.5, 40)[:, None]:
        if not c.contains(x0)[0]:
            continue
        run = simulate_network(c, step, x0, 100, rng=rng, pick="random")
        assert run["reached"] is not None and run["reached"] <= c.steps_bound(x0)[0]
        assert not hole[c.cell_of(run["x"])].any()
        assert run["ages"].max(initial=0) <= delays.sensor_steps
    c = network_safety(A, delays, (cells > 3) & (cells < 9), step=f, initial_input=1)
    run = simulate_network(c, step, [6.2], 200, rng=rng, pick="random")
    q = c.cell_of(run["x"])
    assert ((q > 3) & (q < 9)).all() and len(q) == 201
    goals = [cells == 2, cells == 12]
    c = network_recurrence(A, delays, goals, hole, step=f, initial_input=1)
    run = simulate_network(c, step, [6.0], 200, rng=rng, pick="random")
    q = c.cell_of(run["x"])
    assert not hole[q].any()
    for g in (2, 12):
        assert (q[-60:] == g).any() and (q[:60] == g).any()


def test_a_broken_bound_is_seen():
    """A controller made for losses that the network exceeds: the actuator misses an input."""
    A = line(16)
    c = network_safety(A, NetworkDelays(1, 1), np.ones(16, bool), step=step, initial_input=1)

    class Loses(NetworkDelays):
        """Bounds that let the simulation lose packets the controller does not expect."""

    d = Loses(1, 1, actuator_losses=1)
    object.__setattr__(d, "actuator_losses", 1)
    c.delays = NetworkDelays(1, 1)
    with pytest.raises(ValueError, match="no state packet"):
        c.decide(3, -1, None, [1, 1, 1])


def test_run_that_ends_in_the_target_counts():
    A = line(16)
    c = network_reach_avoid(A, NetworkDelays(1, 1), np.arange(16) >= 13, step=step, initial_input=1)
    n = int(c.steps_bound([8.0])[0])
    run = simulate_network(c, step, [8.0], n)
    assert run["reached"] == n == 7 and len(run["x"]) == 8
    assert simulate_network(c, step, [14.0], 5)["reached"] == 0
    with pytest.raises(ValueError, match="guaranteed"):
        simulate_network(network_safety(A, NetworkDelays(1, 1), np.arange(16) < 0), step, [8.0], 1)


def test_what_the_controllers_refuse():
    with pytest.raises(ValueError, match="one number"):
        NetworkDelays(1, 1, sensor_losses=(0, 2))
    A = line()
    A.coverage = "most states"
    with pytest.raises(ValueError, match="coverage"):
        network_safety(A, NetworkDelays(1, 1), np.ones(12, bool), step=step)
    A = line()
    A.U = grid_partition(Box([-1.5], [1.5]), [3])
    with pytest.raises(ValueError, match="points"):
        network_safety(A, NetworkDelays(1, 1), np.ones(12, bool), step=step)


def test_quantized_needs_a_deterministic_model():
    A = line()
    last = A.last.copy()
    last[3, 2] += 1
    B = GridAbstraction(A.X, A.U, A.enabled, A.first, last, None, None, None, None, "x")
    with pytest.raises(ValueError, match="deterministic"):
        network_safety(B, NetworkDelays(1, 1), np.ones(12, bool))
    network_safety(B, NetworkDelays(1, 1), np.ones(12, bool), step=step)
    with pytest.raises(ValueError, match="initial_input"):
        network_safety(A, NetworkDelays(1, 1), np.ones(12, bool), initial_input=7)


def test_guarantee_is_conditional():
    c = network_safety(line(), NetworkDelays(1, 1), np.ones(12, bool), step=step)
    g = c.guarantee
    assert g.results == ("R-0149",)
    assert {a.name for a in g.assumptions} >= {"exact_plant_step", "network_bounds"}


# ------------------------------------------------------------------ comparison


def test_harness_pendulum():
    b = cmp.Budget(n_test=60, options={"cells_per_axis": [201, 201], "input_cells": 3})
    free = cmp.run_method("ddma.symbolic.flow_bound", "pendulum_janssens", b)
    run = cmp.run_method("ddma.networked.reach", "pendulum_janssens", b)
    assert run.status == "ok", run.message
    assert run.metrics["reach_violation_rate"] == 0
    assert 0 < run.metrics["winning_fraction"] < free.metrics["winning_fraction"]


def test_harness_refuses_a_disturbance():
    run = cmp.run_method("ddma.networked.reach", "vehicle_reach_course")
    assert run.status == "not_applicable" and "disturbance" in run.message


def test_one_row_of_the_delayed_game_is_the_row_of_the_table():
    rng = np.random.default_rng(3)
    T = table(random_system(rng, 6, 3, empty=0.2))
    for d in (0, 1, 2):
        G = DelayedInputTransitions(T, d)
        W = rng.random(G.n_states) < 0.7
        full = G.all_in(W)
        assert full.any()
        for q in range(G.n_states):
            assert np.array_equal(G.all_in_row(q, W), full[q])
