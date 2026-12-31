"""Sampling times of periodic event-triggered control (Gleizer and Mazo 2021)."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from ddma.core.system.exponential import linear_flow
from ddma.methods.event_triggered_traffic import (
    NonzeroStates,
    PeriodicEventTriggering,
    contraction_factor,
    decay_model,
    decrease_rate_trigger,
    mixed_traffic_model,
    periodic_pattern,
    relative_error_trigger,
    sampling_performance,
    traffic_model,
)

A = np.array([[0, 1], [-2, 3.0]])
B = np.array([[0], [1.0]])
P = np.array([[1, 0.25], [0.25, 1]])
A3 = np.array([[0, 1, 0], [0, 0, 1], [1, -1, -1.0]])
B3, K3 = np.array([[0], [0], [1.0]]), np.array([[-2, -1, -1.0]])


def error_loop(sigma):
    Q = relative_error_trigger(sigma, 2)
    return PeriodicEventTriggering.from_plant(A, B, [[0, -5.0]], Q, 0.05, 20)


def three_states(sigma, max_checks=20):
    Q = relative_error_trigger(sigma, 3)
    return PeriodicEventTriggering.from_plant(A3, B3, K3, Q, 0.1, max_checks)


@pytest.fixture(scope="module")
def letter():
    K = np.array([[1, -4.0]])
    R = np.array([[0.5, 0.25], [0.25, 1.5]])
    Q = decrease_rate_trigger(A, B, K, P, R, 0.8, 0.1)
    loop = PeriodicEventTriggering.from_plant(A, B, K, Q, 0.1, 6)
    E, _, D = linear_flow(A, 0.4, c=np.eye(2))
    return loop, E + D @ B @ K


def directions(count, n=2, seed=0):
    x = np.random.default_rng(seed).standard_normal((count, n))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ------------------------------------------------------------------ the system


def test_checks_follow_the_continuous_loop():
    """kappa and M against a fine simulation of the plant with the held input."""
    loop, K = error_loop(0.4), np.array([[0, -5.0]])
    for x in directions(20):
        xi, held, steps = x.copy(), x.copy(), 200
        E, _, D = linear_flow(A, 0.05 / steps, c=np.eye(2))
        for check in range(1, 21):  # noqa: B007
            for _ in range(steps):
                xi = E @ xi + D @ B @ K @ held
            if np.linalg.norm(xi - held) > 0.4 * np.linalg.norm(xi):
                break
        assert loop.checks(x) == check
        np.testing.assert_allclose(loop.step(x), xi, rtol=1e-9)
        assert loop.checks(-3e-200 * x) == check  # only the direction counts


def test_refused_input():
    loop = error_loop(0.4)
    with pytest.raises(ValueError, match="N must hold"):
        PeriodicEventTriggering(loop.M, loop.N[:-1])
    with pytest.raises(ValueError, match="symmetric"):
        PeriodicEventTriggering(np.ones((2, 2, 2)), [[[0, 1], [0, 0]]])
    with pytest.raises(ValueError, match="h must"):
        PeriodicEventTriggering(loop.M, loop.N, 0)
    with pytest.raises(ValueError, match="sigma"):
        relative_error_trigger(1.2, 2)
    with pytest.raises(ValueError, match="length"):
        traffic_model(loop, 0)
    with pytest.raises(ValueError, match="solver"):
        traffic_model(loop, 1, solver="none")
    with pytest.raises(ValueError, match="two state variables"):
        traffic_model(three_states(0.5), 1, solver="planar")
    with pytest.raises(ValueError, match="singular"):
        traffic_model(PeriodicEventTriggering([np.diag([1.0, 0])], []), 1)
    three = PeriodicEventTriggering([np.diag([0.0, 1, 1]), np.eye(3)], [np.diag([1.0, -1, -1])])
    with pytest.raises(ValueError, match="singular"):
        sampling_performance(three, 2, solver="z3")
    with pytest.raises(ValueError, match="ratio"):
        decay_model(loop, P, 1.0)
    with pytest.raises(ValueError, match="positive definite"):
        decay_model(loop, -P, 0.5)
    with pytest.raises(ValueError, match="entries 1 to 20"):
        periodic_pattern(loop, (0, 1))
    assert not NonzeroStates(2).contains([0.0, 0.0]) and NonzeroStates(2).contains([0.0, 1.0])


# ------------------------------------------------------------------ strings


@pytest.mark.parametrize("sigma, length", [(0.2, 3), (0.5, 2)])
def test_planar_strings_are_those_of_z3(sigma, length):
    pytest.importorskip("z3")
    loop = error_loop(sigma)
    ours, theirs = traffic_model(loop, length), traffic_model(loop, length, solver="z3", samples=0)
    assert ours.exact and theirs.exact and ours.strings == theirs.strings


@pytest.mark.parametrize("sigma, length", [(0.1, 50), (0.3, 26), (0.5, 10)])
def test_every_simulated_string_is_a_state(sigma, length):
    loop = error_loop(sigma)
    model = traffic_model(loop, length)
    assert model.exact
    for x in directions(300):
        q = model.state_of(x)
        assert q >= 0
        assert model.state_of(loop.step(x)) in model.successors(q)


def test_strings_that_occur_on_one_line_only_are_kept():
    """x1^2 > 0 fails only on the line x1 = 0, where the state waits for the second check."""
    loop = PeriodicEventTriggering(np.array([np.eye(2)] * 2), [np.diag([1.0, 0.0])])
    model = traffic_model(loop, 2)
    assert {(1, 1), (2, 2)} <= set(model.strings)
    assert (1, 1) not in model.undecided and (2, 2) in model.undecided and not model.exact
    assert model.state_of([0.0, 1.0]) >= 0
    pytest.importorskip("z3")
    exact = traffic_model(loop, 2, solver="z3", samples=0)
    assert exact.strings == ((1, 1), (2, 2)) and exact.exact
    assert set(exact.strings) <= set(model.strings)


def test_two_cuts_that_nearly_agree():
    """Two conditions whose zeros differ by 1e-13 leave a cell too thin to see: it is kept."""
    t = 0.7 + 1e-13
    first = np.outer([np.sin(0.7), -np.cos(0.7)], [1.0, 0.0])
    second = np.outer([np.sin(t), -np.cos(t)], [1.0, 0.0])
    N = [first + first.T, -(second + second.T)]
    loop = PeriodicEventTriggering(np.array([np.eye(2)] * 3), N)
    exact = traffic_model(loop, 1, solver="z3", samples=0)
    model = traffic_model(loop, 1)
    assert set(exact.strings) <= set(model.strings)
    assert model.undecided == ((3,),)


def test_one_check_only():
    loop = PeriodicEventTriggering([[[0.5, 0], [0, 0.4]]], [], h=2.0)
    model = traffic_model(loop, 3)
    assert model.strings == ((1, 1, 1),)
    perf = sampling_performance(loop)
    assert perf.exact and perf.lower == perf.upper == 2.0


def test_relaxation_keeps_every_string_of_z3():
    pytest.importorskip("z3")
    pytest.importorskip("cvxpy")
    loop = three_states(0.5, 6)
    exact = traffic_model(loop, 2, solver="z3")
    loose = traffic_model(loop, 2)
    assert loose.solver == "relaxation" and exact.exact
    assert set(exact.strings) <= set(loose.strings)
    assert set(loose.strings) - set(loose.undecided) <= set(exact.strings)
    assert len(loose.strings) < loop.max_checks**2


# ------------------------------------------------------------------ the smallest average


@pytest.mark.parametrize(
    "sigma, length, checks, cycle",
    [(0.2, 15, Fraction(74, 27), 27), (0.3, 26, Fraction(24, 7), 28), (0.4, 12, 5, 1),
     (0.5, 10, 6, 1)],
)  # fmt: skip
def test_table_of_the_source(sigma, length, checks, cycle):
    perf = sampling_performance(error_loop(sigma))
    assert perf.exact and perf.model.length == length
    assert perf.cycle.average == checks and len(perf.cycle.string) == cycle
    assert perf.lower == perf.upper == pytest.approx(0.05 * float(checks))
    # the pattern repeats in the real system
    x = perf.pattern.basis @ np.ones(perf.pattern.basis.shape[1])
    assert perf.model.loop.trace(x, 2 * cycle) == perf.pattern.string * 2


def test_bounds_when_no_cycle_is_verified():
    perf = sampling_performance(error_loop(0.1))
    assert not perf.exact and perf.model.length == 50
    assert (round(perf.lower, 4), round(perf.upper, 4)) == (0.0786, 0.0798)
    values = [v for _, _, v in perf.history]
    assert values == sorted(values)
    assert "no cycle verified" in perf.describe()
    x = directions(1)[0]
    mean = 0.05 * np.mean(perf.model.loop.trace(x, 3000))
    assert perf.lower - 1e-4 <= mean <= perf.upper + 1e-4


def test_irrational_rotation_has_no_periodic_pattern():
    """Remark 4 of the source: every average is 3/2, no string repeats."""
    M = 0.3 * np.array([[1, 2], [-2, 1.0]])
    loop = PeriodicEventTriggering([M, M], [[[0, 1.0], [1, 0]]])
    perf = sampling_performance(loop, 40)
    assert not perf.exact and perf.lower <= 1.5 <= perf.upper and perf.upper - perf.lower < 0.1


def test_pattern_on_the_edge_of_a_condition_is_not_claimed():
    """From (1, 1) the string 1, 1, ... occurs, but its limit line has x'Nx = 0."""
    loop = PeriodicEventTriggering([np.diag([2.0, 1]), np.diag([2.0, 1])], [[[0, 1.0], [1, 0]]])
    assert set(loop.trace([1.0, 1.0], 30)) == {1}
    assert periodic_pattern(loop, (1,)) is None
    perf = sampling_performance(loop, 5)
    assert not perf.exact and perf.lower == 1.0


def test_three_state_variables():
    """Column 0.1 of Table 2 of the journal version (gleizer2023computing): 1, at length 1."""
    pytest.importorskip("cvxpy")
    perf = sampling_performance(three_states(0.1), 3)
    assert perf.exact and perf.cycle.average == 1 and perf.model.length == 1


def test_bounds_survive_an_unstable_edge():
    """The same system with the default length: too many strings stay undecided at some length."""
    loop = PeriodicEventTriggering([np.diag([2.0, 1]), np.diag([2.0, 1])], [[[0, 1.0], [1, 0]]])
    perf = sampling_performance(loop, max_states=300)
    assert not perf.exact and (perf.lower, perf.upper) == (1.0, 2.0) and perf.model.length < 50


def test_check_that_never_fires():
    M = [np.diag([0.5, 0.4]), np.diag([0.4, 0.3])]
    for N, solver in ((np.zeros((2, 2)), "auto"), (-np.eye(2), "auto"), (np.zeros((2, 2)), "z3")):
        if solver == "z3":
            pytest.importorskip("z3")
        perf = sampling_performance(PeriodicEventTriggering(M, [N]), solver=solver)
        assert perf.exact and perf.cycle.average == 2


def test_nearly_double_eigenvalue_is_no_proof():
    """The product has a complex pair, but only by 2e-15 (exact arithmetic): no invariant line."""
    M = [
        [[0.3012921765535601, -1.2609602800655342], [0.8328944493608352, 1.203258954116498]],
        [[-1.3306447830665553, 0.08671404661592404], [-2.2165237951936443, -0.38749701314286966]],
    ]
    N = [[[-1.1459391337372122, 0.9385793903396006], [0.9385793903396006, -0.45581239746410207]]]
    assert periodic_pattern(PeriodicEventTriggering(M, N), (1, 2)) is None


# ------------------------------------------------------------------ Lyapunov function


def test_numbers_of_the_letter(letter):
    loop, slow = letter
    assert contraction_factor(loop, P) == pytest.approx(0.952, abs=5e-4)
    mixed = mixed_traffic_model(loop, P, 0.1, 0.4, slow)
    assert mixed.exact and mixed.n_states == 219 + 1  # the source does not count the empty string
    assert mixed.longest_time == pytest.approx(2.3)
    decay = decay_model(loop, P, 0.1)
    assert decay.exact and decay.decay_rate == pytest.approx(0.5, abs=1e-3)
    assert decay.frequency_bound == pytest.approx(20 / 3)
    assert (4, 1, 1, 1, 1, 1) in decay.strings
    assert 1 / (0.1 * decay.smallest_average_cycle().average) <= decay.frequency_bound


def test_decay_with_slow_directions():
    """One direction falls at once, the other needs 11 samples."""
    loop = PeriodicEventTriggering([np.diag([0.3, 0.9])], [])
    for solver in ("planar", "z3"):
        if solver == "z3":
            pytest.importorskip("z3")
        model = decay_model(loop, np.eye(2), 0.1, solver=solver, samples=0)
        assert model.exact and model.n_states == 11 and model.longest_time == 11
        with pytest.raises(RuntimeError):
            decay_model(loop, np.eye(2), 0.1, solver=solver, samples=0, max_steps=3)
    assert mixed_traffic_model(loop, np.eye(2), 0.1, 1.0, 0.5 * np.eye(2)).n_states == 12


def test_random_contracting_loops():
    """Decay and mixed models of random loops hold every string seen from random states."""
    rng, built = np.random.default_rng(3), 0
    for _ in range(60):
        k = int(rng.integers(1, 4))
        M = rng.integers(-3, 4, (k, 2, 2)) / 4
        N = rng.integers(-2, 3, (k - 1, 2, 2)).astype(float)
        try:
            loop = PeriodicEventTriggering(M, N + N.transpose(0, 2, 1))
            model = decay_model(loop, np.eye(2), 0.2)
        except ValueError:
            continue  # singular, or V can grow
        built += 1
        mixed = mixed_traffic_model(loop, np.eye(2), 0.2, 1.0, np.zeros((2, 2)))
        mixed.as_abstraction()
        for x in directions(50):
            assert model.state_of(x * 1e-170) >= 0
            q = mixed.state_of(x * 0.999)
            nxt = mixed.state_of(mixed.as_system().step(x * 0.999, [0.0]))
            assert mixed.successors(q) == [nxt]
    assert built >= 8


def test_first_passages_are_those_of_z3(letter):
    pytest.importorskip("z3")
    loop, _ = letter
    ours = decay_model(loop, P, 0.5)
    theirs = decay_model(loop, P, 0.5, solver="z3")
    assert ours.exact and theirs.exact and ours.strings == theirs.strings


def test_mixed_model_is_a_bisimulation(letter):
    loop, slow = letter
    model = mixed_traffic_model(loop, P, 0.1, 0.4, slow, level=4.0)
    system = model.as_system()
    rng, seen = np.random.default_rng(1), set()
    for _ in range(4000):
        x = rng.uniform(-2.2, 2.2, 2)
        if not system.state_space.contains(x):
            assert model.state_of(x) == -1
            continue
        q = model.state_of(x)
        seen.add(q)
        nxt = system.step(x, [0.0])
        assert model.successors(q) == [model.state_of(nxt)]
        wait = 0.1 * model.strings[q][0] if model.strings[q] else 0.4
        assert system.output(x) == pytest.approx(wait)
    assert len(seen) > 150
    rel = model.as_abstraction().relation
    assert rel.two_sided and rel.witness.contains([0.0, 0.0], 0)
    assert not rel.witness.contains([9.0, 9.0], 0)


def test_assumptions_of_the_letter_are_checked(letter):
    loop, slow = letter
    with pytest.raises(ValueError, match="assumption 2"):
        mixed_traffic_model(loop, P, 0.1, 0.4, 1.01 * slow)
    with pytest.raises(ValueError, match="assumption 1"):
        decay_model(PeriodicEventTriggering(1.2 * loop.M, loop.N), P, 0.1)
    # the largest period with a resolution of 0.01 is 0.4
    E, _, D = linear_flow(A, 0.41, c=np.eye(2))
    with pytest.raises(ValueError, match="assumption 2"):
        mixed_traffic_model(loop, P, 0.1, 0.41, E + D @ B @ np.array([[1, -4.0]]))


def test_contraction_factor_against_sampling(letter):
    pytest.importorskip("cvxpy")
    P3 = np.eye(3)
    three = PeriodicEventTriggering(0.6 * three_states(0.5, 6).M, three_states(0.5, 6).N)
    for loop, S in ((letter[0], P), (three, P3)):
        x = directions(100_000, loop.n)
        y = loop.step(x)
        top = (np.einsum("pi,ij,pj->p", y, S, y) / np.einsum("pi,ij,pj->p", x, S, x)).max()
        a = contraction_factor(loop, S)
        assert top - 1e-9 <= a <= 1.1 * top


def test_decay_model_beyond_the_plane():
    pytest.importorskip("cvxpy")
    loop = PeriodicEventTriggering(0.4 * three_states(0.5, 4).M, three_states(0.5, 4).N)
    model = decay_model(loop, np.eye(3), 0.1)
    for x in directions(300, 3):
        q = model.state_of(x)
        assert q >= 0 and model.state_of(loop.step(x)) in model.successors(q)


# ------------------------------------------------------------------ records


def test_records(letter):
    loop, slow = letter
    models = (traffic_model(loop, 3), decay_model(loop, P, 0.2),
              mixed_traffic_model(loop, P, 0.2, 0.4, slow))  # fmt: skip
    for model, two_sided in zip(models, (False, False, True)):
        record = model.as_abstraction()
        assert record.relation.kind == "simulation" and record.relation.left == "concrete"
        assert record.relation.two_sided is two_sided
        assert record.guarantee.results == ("R-0182",)
        assert record.to_dict()["type"] == "abstraction"
        x = np.array([0.3, -0.4])
        q = record.relation.witness.abstract_state(x)
        np.testing.assert_array_equal(record.concrete.output(x), record.abstract.output(q))
        assert set(record.abstract.successors(q, 0)) == set(model.successors(q))
    with pytest.raises(ValueError, match="outside"):
        models[0].as_abstraction().relation.witness.abstract_state([0.0, 0.0])
    with pytest.raises(ValueError, match="periodic sampling"):
        models[2].smallest_average_cycle()


def test_strings_of_all_lengths_agree(letter):
    """Dropping the last symbol of the longer strings gives the shorter ones."""
    loop, _ = letter
    models = [set(traffic_model(loop, n).strings) for n in (1, 2, 3, 4)]
    for short, long in itertools.pairwise(models):
        assert {s[:-1] for s in long} == short and {s[1:] for s in long} <= short
