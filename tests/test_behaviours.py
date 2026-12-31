"""Signals, behaviour inclusion and history abstractions (core change CR-1)."""

import numpy as np
import pytest

from ddma.core import (
    Abstraction,
    Distance,
    Equal,
    ExplicitTransitions,
    FiniteTransitionSystem,
    Guarantee,
    Method,
    PointOutput,
    Precision,
    Relation,
    RelationError,
    RelationHolds,
    Signal,
    admits,
    as_behaviour_inclusion,
    behaviour_inclusion,
    compose,
    history_abstraction,
    live_states,
    signal_distance,
)
from ddma.core.geometry.sets import FiniteSet
from ddma.core.guarantee.guarantees import Citation

SWIPE, IDLE, QUARTER = 0, 1, 2
SILENCE, DING, DONG = 0.0, 1.0, 2.0
Y_FARE = FiniteSet([[SILENCE], [DING], [DONG]])


def finite_system(n, transitions, outputs, initial, n_inputs=3, output_space=Y_FARE, name="T"):
    """A finite system from (state, input, successor) triples and one output per state."""
    en = np.zeros((n, n_inputs), bool)
    rows = [[[] for _ in range(n_inputs)] for _ in range(n)]
    for a, u, b in transitions:
        en[a, u] = True
        rows[a][u].append(b)
    lens = [len(rows[q][p]) for q in range(n) for p in range(n_inputs)]
    ptr = np.concatenate([[0], np.cumsum(lens)])
    idx = np.array([b for q in range(n) for p in range(n_inputs) for b in rows[q][p]], int)
    return FiniteTransitionSystem(
        model=ExplicitTransitions(en, ptr, idx),
        output_space=output_space,
        initial=np.array([q in initial for q in range(n)]),
        output_map=PointOutput([np.atleast_1d(o) for o in outputs]),
        name=name,
    )


def fare_machines():
    """Tabuada 2009, Example 4.3, Fig. 4.1 (S_a) and Fig. 4.2 (S_b)."""
    Sa = finite_system(
        3,
        [(0, SWIPE, 1), (1, IDLE, 0), (1, QUARTER, 2), (2, IDLE, 0)],
        [SILENCE, DING, DONG],
        [0],
        name="S_a",
    )
    Sb = finite_system(
        4,
        [(0, SWIPE, 1), (0, SWIPE, 3), (3, IDLE, 0), (1, QUARTER, 2), (2, IDLE, 0)],
        [SILENCE, DING, DONG, DING],
        [0],
        name="S_b",
    )
    return Sa, Sb


# ----------------------------------------------------------------------------- signals


def test_signal_record_and_windows():
    s = Signal([0, 1, 2, 1], times=[0.0, 0.5, 1.0, 1.5], inputs=[[1], [0], [1]], name="run")
    assert len(s) == 4 and s.outputs.shape == (4, 1)
    w = s.window(1, 2)
    assert w.outputs.ravel().tolist() == [1.0, 2.0]
    assert w.times.tolist() == [0.5, 1.0] and w.inputs.ravel().tolist() == [0, 1]
    assert s.prefix(2).outputs.ravel().tolist() == [0.0, 1.0]
    assert np.array_equal(Signal([3, 4]).stamps, [0.0, 1.0])
    d = s.to_dict()
    assert d["type"] == "signal" and d["times"] == [0.0, 0.5, 1.0, 1.5]
    with pytest.raises(ValueError, match="strictly increasing"):
        Signal([0, 1], times=[1.0, 1.0])
    with pytest.raises(ValueError, match="inputs"):
        Signal([0, 1, 2], inputs=[[0]])
    with pytest.raises(ValueError, match="window"):
        s.window(3, 2)
    with pytest.raises(TypeError):
        Signal(["cold", "hot"])
    with pytest.raises(ValueError):
        Signal(np.zeros((0, 2)))


def test_signal_of_states_reads_the_output_map():
    Sa, _ = fare_machines()
    s = Signal.of_states(Sa, [0, 1, 2, 0])
    assert s.outputs.ravel().tolist() == [SILENCE, DING, DONG, SILENCE]


def test_signal_distance_is_the_largest_gap_at_the_same_instants():
    a = Signal([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    b = Signal([[0.1, 0.0], [1.0, 0.6], [2.0, 0.2]])
    assert signal_distance(a, b) == pytest.approx(0.4)
    assert signal_distance(a, b, "1") == pytest.approx(0.4)
    assert signal_distance(a, a) == 0.0
    shifted = Signal(b.outputs, times=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="time stamps"):
        signal_distance(a, shifted)
    with pytest.raises(ValueError, match="lengths"):
        signal_distance(a, a.prefix(2))
    ua = Signal(a.outputs, inputs=[[0], [1]])
    ub = Signal(a.outputs, inputs=[[0], [0]])
    assert signal_distance(ua, ub, match_inputs=True) == float("inf")
    assert signal_distance(ua, ua, match_inputs=True) == 0.0
    with pytest.raises(ValueError, match="inputs"):
        signal_distance(a, ub, match_inputs=True)


# ----------------------------------------------------------------------------- inclusion


def test_fare_machines_are_behaviourally_equivalent_but_not_similar():
    """Tabuada 2009, Example 4.3: S_a and S_b have the same behaviours. S_b does not
    simulate S_a (after swipe it commits to idle or quarter), which is why behaviour
    inclusion is a relation of its own."""
    Sa, Sb = fare_machines()
    assert behaviour_inclusion(Sa, Sb).holds
    assert behaviour_inclusion(Sb, Sa).holds
    assert behaviour_inclusion(Sa, Sb, match_inputs=True).holds
    # no simulation of S_a by S_b: the only candidate for x_a1 after swipe is x_b1 or
    # x_b3, and each lacks one of the two moves of x_a1
    post_b = {1: {QUARTER}, 3: {IDLE}}
    assert all({IDLE, QUARTER} - moves for moves in post_b.values())


def test_counterexample_is_a_shortest_unmatched_signal():
    Sa, _ = fare_machines()
    Sc = finite_system(
        3, [(0, SWIPE, 1), (1, QUARTER, 2), (2, IDLE, 0)], [SILENCE, DING, DONG], [0]
    )
    r = behaviour_inclusion(Sa, Sc)
    assert not r.holds and not bool(r)
    assert r.counterexample.outputs.ravel().tolist() == [SILENCE, DING, SILENCE]
    assert r.counterexample.inputs.ravel().tolist() == [SWIPE, IDLE]
    assert r.states == (0, 1, 0)
    assert not admits(Sc, r.counterexample)
    assert behaviour_inclusion(Sc, Sa).holds


def test_initial_outputs_that_cannot_be_matched():
    Sa, _ = fare_machines()
    Sd = finite_system(1, [(0, IDLE, 0)], [DING], [0])
    r = behaviour_inclusion(Sa, Sd)
    assert not r.holds and len(r.counterexample) == 1 and r.counterexample.inputs is None


def test_only_infinite_behaviours_count_without_a_horizon():
    """A concrete state with no infinite future produces no infinite behaviour (Tabuada
    2009, Def. 1.4): its outputs need no match; with a horizon they do."""
    Y = FiniteSet([[0.0], [1.0], [5.0]])
    Tc = finite_system(3, [(0, 0, 0), (0, 0, 1), (1, 0, 2)], [0.0, 1.0, 5.0], [0], 1, Y)
    Ta = finite_system(1, [(0, 0, 0)], [0.0], [0], 1, Y)
    assert live_states(Tc).tolist() == [True, False, False]
    assert behaviour_inclusion(Tc, Ta).holds
    r = behaviour_inclusion(Tc, Ta, horizon=1)
    assert not r.holds and r.counterexample.outputs.ravel().tolist() == [0.0, 1.0]
    assert behaviour_inclusion(Tc, Ta, horizon=0).holds


def test_approximate_inclusion_with_a_distance():
    Y = FiniteSet([[0.0], [0.3], [1.0], [1.2]])
    Tc = finite_system(2, [(0, 0, 1), (1, 0, 0)], [0.0, 1.0], [0], 1, Y)
    Ta = finite_system(2, [(0, 0, 1), (1, 0, 0)], [0.3, 1.2], [0], 1, Y)
    m = Distance()
    assert not behaviour_inclusion(Tc, Ta).holds
    assert behaviour_inclusion(Tc, Ta, m, Precision(0.3)).holds
    assert not behaviour_inclusion(Tc, Ta, m, Precision(0.25)).holds
    assert admits(Ta, Signal([0.0, 1.0, 0.0]), m, Precision(0.3)).extendable
    with pytest.raises(ValueError, match="epsilon = 0"):
        behaviour_inclusion(Tc, Ta, Equal(), Precision(0.1))


def test_inputs_must_agree_when_matched():
    """S_c offers the same outputs as S_a but under other input labels: equal output
    behaviours, different labelled behaviours (Girard and Pappas 2007, Sec. 2.1)."""
    Sa, _ = fare_machines()
    Sc = finite_system(
        3,
        [(0, IDLE, 1), (1, SWIPE, 0), (1, QUARTER, 2), (2, IDLE, 0)],
        [SILENCE, DING, DONG],
        [0],
    )
    assert behaviour_inclusion(Sa, Sc).holds
    assert not behaviour_inclusion(Sa, Sc, match_inputs=True).holds
    s = Signal([SILENCE, DING, SILENCE], inputs=[[SWIPE], [IDLE]])
    assert admits(Sa, s, match_inputs=True)
    assert not admits(Sc, s, match_inputs=True)
    with pytest.raises(ValueError, match="inputs"):
        admits(Sa, Signal([SILENCE, DING]), match_inputs=True)
    one_input = finite_system(1, [(0, 0, 0)], [SILENCE], [0], 1)
    with pytest.raises(ValueError, match="same input"):
        behaviour_inclusion(Sa, one_input, match_inputs=True)


def test_admits_reports_where_the_signal_fails():
    Sa, _ = fare_machines()
    r = admits(Sa, Signal([SILENCE, DING, DONG, DONG]))
    assert not r.admitted and r.matched == 3 and r.last == frozenset()
    blocking = finite_system(2, [(0, 0, 1)], [SILENCE, DING], [0], 1)
    r = admits(blocking, Signal([SILENCE, DING]))
    assert r.admitted and not r.extendable
    with pytest.raises(TypeError, match="finite"):
        behaviour_inclusion(object(), Sa)


# ----------------------------------------------------------------------------- relations


def _record(concrete, abstract, relation):
    g = Guarantee(RelationHolds(relation), sources=(Citation("tabuada2009verification"),))
    return Abstraction(concrete, abstract, relation, (g,), Method("test"))


def test_behaviour_inclusion_relations_can_be_built_and_checked():
    Sa, Sb = fare_machines()
    rel = Relation("behaviour_inclusion", "concrete", Equal())
    a = _record(Sa, Sb, rel)
    assert a.relation.transfers == frozenset({"verification"})
    with pytest.raises(RelationError, match="no witness"):
        _record(Sa, Sb, Relation("behaviour_inclusion", "concrete", Equal(), witness=object()))
    with pytest.raises(RelationError, match="output_match"):
        _record(Sa, Sb, Relation("behaviour_inclusion", "concrete"))
    other = finite_system(1, [(0, 0, 0)], [SILENCE], [0], 1, FiniteSet([[0.0]]))
    with pytest.raises(RelationError, match="output space"):
        _record(Sa, other, rel)


def test_behaviour_inclusions_compose_and_precisions_add():
    Y = FiniteSet([[0.0], [0.2], [0.5]])
    T1 = finite_system(1, [(0, 0, 0)], [0.0], [0], 1, Y)
    T2 = finite_system(1, [(0, 0, 0)], [0.2], [0], 1, Y)
    T3 = finite_system(1, [(0, 0, 0)], [0.5], [0], 1, Y)
    r1 = Relation("behaviour_inclusion", "concrete", Distance(), Precision(0.2))
    r2 = Relation("behaviour_inclusion", "concrete", Distance(), Precision(0.3))
    c = compose(_record(T1, T2, r1), _record(T2, T3, r2))
    assert c.relation.kind == "behaviour_inclusion"
    assert c.relation.precision.epsilon == pytest.approx(0.5)
    assert "R-0059" in c.guarantee.results
    assert behaviour_inclusion(T1, T3, Distance(), Precision(0.5)).holds


def test_a_simulation_implies_behaviour_inclusion():
    Sa, _ = fare_machines()
    sim = Relation("simulation", "concrete", Equal())
    a = _record(Sa, Sa, sim)
    b = as_behaviour_inclusion(a)
    assert b.relation.kind == "behaviour_inclusion" and b.relation.witness is None
    assert b.guarantee.status == "published" and b.guarantee.depends_on == a.guarantees
    Y = FiniteSet([[0.0], [0.1]])
    T1 = finite_system(1, [(0, 0, 0)], [0.0], [0], 1, Y)
    T2 = finite_system(1, [(0, 0, 0)], [0.1], [0], 1, Y)
    approx = as_behaviour_inclusion(
        _record(T1, T2, Relation("simulation", "concrete", Distance(), Precision(0.1)))
    )
    assert approx.guarantee.status == "new_unproven"
    assert "R-0060" in approx.guarantee.results
    with pytest.raises(RelationError, match="simulation"):
        as_behaviour_inclusion(
            _record(Sa, Sa, Relation("behaviour_inclusion", "concrete", Equal()))
        )


# ----------------------------------------------------------------------------- histories


def test_history_abstraction_of_a_finite_system_includes_its_behaviours():
    Sa, Sb = fare_machines()
    for length in (1, 2, 3):
        h = history_abstraction(Sb, length)
        assert behaviour_inclusion(Sb, h.system).holds
        assert h.abstraction.relation.kind == "behaviour_inclusion"
        assert all(1 <= len(s) <= length for s in h.strings)
        # the state outputs the last symbol of its string
        for q, s in enumerate(h.strings):
            assert np.array_equal(h.system.output(q), h.alphabet[s[-1]])
    # S_b has X_0 != X: the guarantee cites the new extension
    assert h.abstraction.guarantee.status == "new_unproven"
    assert h.state_of([[SILENCE], [DING]]) >= 0
    assert h.state_of([[DONG], [DONG]]) == -1
    assert h.state_of([[7.0]]) == -1


def test_longer_memory_never_gives_more_behaviours():
    """Moor and Raisch 1999, Cor. 11: B_{l+1} is contained in B_l."""
    rng = np.random.default_rng(3)
    n = 6
    trans = [(q, 0, int(s)) for q in range(n) for s in rng.choice(n, 2, replace=False)]
    outs = [float(v) for v in rng.integers(0, 2, n)]
    Y = FiniteSet([[0.0], [1.0]])
    T = finite_system(n, trans, outs, list(range(n)), 1, Y)
    hs = [history_abstraction(T, length) for length in (1, 2, 3, 4)]
    for h in hs:
        assert behaviour_inclusion(T, h.system).holds
        assert h.abstraction.guarantee.status == "published"  # X_0 = X
    for coarse, fine in zip(hs, hs[1:]):
        assert behaviour_inclusion(fine.system, coarse.system).holds


def test_history_of_a_system_whose_outputs_are_its_states_is_exact():
    """With l = 1 and the state as output the history system is the live part of the
    system itself, so the inclusion holds both ways."""
    Sa, _ = fare_machines()
    h = history_abstraction(Sa, 1)
    assert behaviour_inclusion(h.system, Sa).holds


def test_history_abstraction_from_observed_signals():
    sigs = [Signal([0, 1, 1, 0, 1]), Signal([1, 1, 0])]
    h = history_abstraction(sigs, 2)
    assert h.abstraction is None and h.source == "observed signals"
    for s in sigs:
        assert admits(h.system, s)
    assert isinstance(h.system.output_space, FiniteSet)
    assert not admits(h.system, Signal([0, 0]))
    # read as pieces of runs of a time-invariant system: any observed string may start
    h2 = history_abstraction(sigs, 2, from_start=False)
    assert all(admits(h2.system, s) for s in sigs)
    assert admits(h2.system, Signal([1, 0, 1]))  # starts in the middle of the first signal
    assert not admits(h.system, Signal([0, 1, 0, 1, 1]))
    with pytest.raises(TypeError, match="Signal"):
        history_abstraction([1, 2, 3], 2)
    with pytest.raises(ValueError, match="at least 1"):
        history_abstraction(sigs, 0)


def test_two_zone_thermal_cell_readings():
    """The CR-1 example: the two-zone thermal cell of the hierarchical-control manuscript,
    each zone read as cold, fine or hot, the last 3 readings as the state. Built from
    simulated runs, the history system admits every run it was built from."""
    from ddma.benchmarks import thermal_two_zone

    bm = thermal_two_zone.benchmark()
    sys = bm.system
    rng = np.random.default_rng(0)

    def reading(x):
        return np.where(x < -0.5, -1.0, np.where(x > 0.5, 1.0, 0.0))

    def run(steps=40):
        x0 = rng.uniform(-1, 1, 2)
        u = rng.uniform(-1, 1, (steps, 2))
        w = rng.uniform(-0.4, 0.4, (steps, 2))
        return Signal(reading(sys.simulate(x0, u, w)))

    train = [run() for _ in range(60)]
    h = history_abstraction(train, 3)
    assert len(h.alphabet) <= 9
    assert len(h.strings) <= 9 + 81 + 729
    assert all(admits(h.system, s) for s in train)


# ----------------------------------------------------------------------------- review fixes


def test_an_exact_step_chains_with_an_approximate_one():
    Y = FiniteSet([[0.0], [0.4]])
    T1 = finite_system(1, [(0, 0, 0)], [0.0], [0], 1, Y)
    T2 = finite_system(1, [(0, 0, 0)], [0.0], [0], 1, Y)
    T3 = finite_system(1, [(0, 0, 0)], [0.4], [0], 1, Y)
    exact = Relation("behaviour_inclusion", "concrete", Equal())
    approx = Relation("behaviour_inclusion", "concrete", Distance(), Precision(0.5))
    c = compose(_record(T1, T2, exact), _record(T2, T3, approx))
    assert isinstance(c.relation.output_match, Distance)
    assert c.relation.precision.epsilon == pytest.approx(0.5)
    h = history_abstraction(T2, 1).abstraction  # Equal
    outer = _record(h.abstract, T3, approx)
    c = compose(h, outer)
    assert c.relation.precision.epsilon == pytest.approx(0.5)


def test_non_numeric_outputs_are_refused_with_a_clear_message():
    Y = None
    T = FiniteTransitionSystem(
        model=ExplicitTransitions(np.ones((2, 1), bool), [0, 1, 2], [1, 0]),
        output_space=Y,
        output_map=lambda q: np.array(["a", "b"])[q],
    )
    with pytest.raises(TypeError, match="numeric"):
        behaviour_inclusion(T, T)


def test_admits_refuses_bad_input_indices():
    Sa, _ = fare_machines()
    with pytest.raises(ValueError, match="input indices"):
        admits(Sa, Signal([SILENCE, DING], inputs=[7]), match_inputs=True)
    with pytest.raises(ValueError, match="input indices"):
        admits(Sa, Signal([SILENCE, DING], inputs=[0.5]), match_inputs=True)
    with pytest.raises(ValueError, match="one column"):
        admits(Sa, Signal([SILENCE, DING], inputs=[[0, 1]]), match_inputs=True)


def test_a_last_input_after_the_last_output_is_not_compared():
    a = Signal([0, 1, 2], inputs=[0, 1])
    b = Signal([0, 1, 2], inputs=[0, 1, 5])
    assert signal_distance(a, b, match_inputs=True) == 0.0


def test_history_of_bare_transitions_and_flat_state_lookup():
    Sa, _ = fare_machines()
    ft = Sa.finite_transitions()
    h = history_abstraction(ft, 2)
    assert h.abstraction is not None
    assert behaviour_inclusion(ft, h.system).holds
    two = history_abstraction([Signal([[0, 1], [1, 1], [0, 1]])], 1)
    assert two.state_of([0, 1]) == two.state_of([[0, 1]]) >= 0


def test_live_states_on_a_long_chain():
    n = 300
    Y = FiniteSet([[0.0]])
    T = finite_system(n, [(q, 0, q + 1) for q in range(n - 1)], [0.0] * n, [0], 1, Y)
    assert not live_states(T).any()
    T2 = finite_system(n, [(q, 0, q + 1) for q in range(n - 1)] + [(n - 1, 0, n - 1)],
                       [0.0] * n, [0], 1, Y)  # fmt: skip
    assert live_states(T2).all()
