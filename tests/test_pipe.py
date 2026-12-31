"""Flow through a pipe: the last inputs are the whole state that matters, error 0 (R-0391)."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    LastInputs,
    LinearSystem,
    PipeFlow,
    PipeProfiles,
    RodState,
    carry_over,
    compose,
    see_small_system,
    small_system,
    small_system_rules,
)
from ddma.core.finite_model.finite import DeterministicTransitions
from ddma.methods.networked_control import DelayedInputTransitions
from ddma.methods.product_grid import product_grid

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pipe.py"


def _pipe(length=100, **k):
    return PipeFlow(**{"length": length, "speed": 1, "period": 25, "inputs": [15, 60], **k})


def _moved(start, inputs, seconds):
    """A pipe of 1 m pieces, moved by 1 m per second: its content ``seconds`` after the start."""
    pieces = np.array(start, float)
    for t in range(seconds):
        pieces = np.concatenate([[inputs[t // 25]], pieces[:-1]])
    return pieces


def test_water_through_100_m_has_16_states_and_error_0():
    s = small_system(_pipe())
    assert (s.system.n_x, s.memory, s.patterns, s.error) == (4, 4, 0, 0.0)
    np.testing.assert_array_equal(s.system.A, np.eye(4, k=-1))
    np.testing.assert_array_equal(s.system.B, [[1], [0], [0], [0]])
    np.testing.assert_array_equal(s.system.C, [[0, 0, 0, 1]])
    g = product_grid(s.system, ())
    assert g.n_states == 16 and g.enabled.all()
    assert all(len(g.successor_cells(q, p)) == 1 for q in range(16) for p in range(2))
    assert isinstance(s.system, LinearSystem) and s.rule == LastInputs()
    assert small_system_rules()[PipeFlow] is LastInputs


def test_it_is_the_model_that_ddma_has_for_delayed_inputs():
    """The outlet takes the value of an input that was chosen three periods before."""
    g = product_grid(small_system(_pipe()).system, ())
    known = DelayedInputTransitions(DeterministicTransitions(np.array([[0, 1], [0, 1]])), 3)
    v = (g.X.cell_boxes(np.arange(16))[0] == 60).astype(int)  # newest first, the outlet last
    number = known.number(v[:, 3], v[:, :3].T)
    assert sorted(number) == list(range(16)) and known.n_states == 16
    for q in range(16):
        for p in range(2):
            assert known.successors(number[q], p) == number[g.successor_cells(q, p)]


@pytest.mark.parametrize("length", [10, 25, 60, 100, 110, 124, 125])
def test_against_pieces_that_move_every_second(length):
    """At the instants the outputs agree exactly, and within a period every point shows the older
    choice for the stated share of it and then the next one."""
    points = sorted({1, length // 2, length})
    pipe, rng = _pipe(length, points=points), np.random.default_rng(length)
    s, start = small_system(pipe), rng.uniform(10, 70, length)
    x, inputs = pipe.profile(start), rng.choice([15.0, 60.0], 9)
    for k in range(9):
        now = _moved(start, inputs, 25 * k)
        np.testing.assert_array_equal(pipe.profile_at(x, range(1, length + 1)), now)
        if k >= s.memory:
            z = s.state(x)
            np.testing.assert_array_equal(s.system.output_map(z), now[np.array(points) - 1])
            np.testing.assert_array_equal(s.system.step(z, [inputs[k]]),
                                          s.state(pipe.step(x, inputs[k])))  # fmt: skip
            after = pipe.step(x, inputs[k])
            for p in points:
                n, share = divmod(pipe.travel_periods(p), 1)
                for t in range(25):
                    shown = _moved(start, inputs, 25 * k + t)[p - 1]
                    assert shown == (inputs[k - n - 1] if t < share * 25 else inputs[k - n])
                    state = x if share == 0 or t < share * 25 else after
                    assert shown == pipe.profile_at(state, [p])[0]
        x = pipe.step(x, inputs[k])


def test_a_later_moment_is_an_earlier_point():
    pipe = _pipe(110)
    start, inputs = np.arange(110.0), [15, 60, 60, 15, 60, 15, 60]
    x = RodState(start, inputs[:6])
    for t in range(25):
        later = _moved(start, inputs, 150 + t)
        np.testing.assert_array_equal(pipe.profile_at(x, [50 - t, 110 - t]), later[[49, 109]])


def test_a_point_nearer_than_the_moment_is_seen_from_the_next_instant():
    """Taps at 10 and 50 m, choices that alternate: one tap is hot at every instant, but from 10 s
    on both show the same. The points 25 and 65 at the next instant tell."""
    inputs = [15, 60] * 4
    now = _pipe(65, points=[10, 50, 25, 65])
    x = RodState([15.0], inputs[:4])
    assert now.output_map(x).tolist()[:2] == [60, 60 - 45]
    later = now.output_map(now.step(x, inputs[4]))[2:]
    np.testing.assert_array_equal(later, _moved(np.zeros(65), inputs, 110)[[9, 49]])
    assert later[0] == later[1]
    with pytest.raises(ValueError, match="points must lie"):
        now.seen_at([10 - 10, 50 - 10])


def test_a_limit_at_the_instants_needs_a_pipe_that_has_run():
    """9 degrees between 90 and 100 m of a pipe of 110 m: never at the outlet at an instant."""
    pipe, start = _pipe(110), np.zeros(110)
    start[90:100] = 9
    inputs = [15] * 6
    x = pipe.profile(start)
    for _ in range(5):
        assert pipe.output_map(x)[0] in (0, 15)
        x = pipe.step(x, 15)
    assert _moved(start, inputs, 15)[109] == 9


def test_travel_times_are_exact():
    def way(length, speed, period=1):
        p = PipeFlow(length, speed, period, [0, 1])
        return p.travel_periods(), p.delays[0]

    assert way(100, 1, 25) == (4, 4) and way(110, 1, 25) == (Fraction(22, 5), 5)
    assert way(0.3, 0.1) == (3, 3) and way(0.7, 0.1) == (7, 7) and way(2.1, 0.3) == (7, 7)
    assert way(1, Fraction(1, 3)) == (3, 3)
    assert way(1, 1 / 3) == (3, 3) and way(3 * 0.1, 0.1) == (3, 3)  # rounding errors only
    tiny = Fraction(1, 10**15)
    assert way(3 + tiny, 1.0) == (3, 3)  # a float among them
    assert way(3 + tiny, Fraction(1), Fraction(1)) == (3 + tiny, 4)  # all exact: taken as given
    ten = PipeFlow(1, 0.1, 1, [0, 1], points=np.linspace(0.1, 1, 10))
    assert ten.delays == tuple(range(1, 11))
    assert PipeFlow(0.8, 1, 0.7, [0, 1], points=[0.8 - 0.1]).delays == (1,)
    assert way(3 + tiny, 1, 1) == (3 + tiny, 4)  # whole numbers are exact too
    assert PipeFlow(0.3, 0.1, 1, [0, 1], points=[3 * 0.1]).delays == (3,)  # not outside
    with pytest.raises(ValueError, match="the input itself"):  # 1e-16 is the inlet
        PipeFlow(10, 0.3, 25, [0, 1], points=[0.9, 0.9 - 0.3 * 3.0])
    assert PipeFlow(10, 1, 1, [0, 1], points=[Fraction(1, 10**15)]).delays == (1,)
    many = PipeFlow(1, Fraction(1, 12000), 1, [0, 1])
    old = RodState(np.arange(12000.0), (0,) * 6081)
    assert many.profile_at(old, [np.linspace(0, 1, 12001)[6083]])[0] == 1
    x = RodState(np.arange(10.0))
    np.testing.assert_array_equal(ten.output_map(x), x.start)
    np.testing.assert_array_equal(ten.output_map(ten.step(x, 1)), [1, *range(9)])
    assert way(100.0001, 1, 25)[1] == 5 and way(1, 1, 25)[1] == 1
    assert _pipe(110, points=[25, 26, 110]).delays == (1, 2, 5)


def test_other_points_and_more_memory():
    s = small_system(_pipe(100, points=50))
    assert s.memory == 2
    C, errors = s.outputs_at([10, 50])
    np.testing.assert_array_equal(C, [[1, 0], [0, 1]])
    assert not errors.any()
    with pytest.raises(ValueError, match="memory=4"):
        s.outputs_at([100])
    more = small_system(_pipe(100, points=50), memory=4)
    np.testing.assert_array_equal(more.outputs_at([100])[0], [[0, 0, 0, 1]])
    np.testing.assert_array_equal(more.system.C, [[0, 1, 0, 0]])


def test_a_whole_interval_of_temperatures():
    s = small_system(_pipe(50, inputs=Box([15], [60])))
    x = s.equation.step(s.equation.step(s.equation.profile(20), 33.3), 41.7)
    assert s.system.output_map(s.state(x)) == [33.3]
    assert s.system.state_space.contains([41.7, 33.3])
    assert product_grid(s.system, [9, 9], [[15.0], [60.0]]).enabled.all()


def test_relation_guarantee_and_states():
    s = small_system(_pipe())
    A = s.as_abstraction()
    assert A.relation.two_sided and A.relation.precision.epsilon == 0
    assert all(g.results == ("R-0391",) and g.status == "published" for g in A.guarantees)
    grid = product_grid(s.system, ())
    answer = carry_over("safety", compose(A, grid.as_abstraction()), "control", inputs=())
    assert answer and answer.margin is None  # error 0: the goal carries over as it is
    pipe, x = s.equation, RodState([20.0, 30.0], (15.0,) * 4)
    assert pipe.warm_up == 4 and pipe.initial.contains(x)
    X = pipe.state_space
    assert X.contains(RodState([1e6])) and not pipe.initial.contains(RodState([20.0], (15.0,) * 3))
    assert not X.contains(RodState([20.0], (21.0,))) and not X.contains([20.0])
    assert not X.contains(RodState([20.0], (15.0,), (0.5,)))  # a push, as a rod can have
    assert X == PipeProfiles(pipe.inputs) and X != pipe.initial and hash(X) != hash(pipe.initial)
    d = pipe.to_dict()
    assert d["class"] == "PipeFlow" and d["points"] == [100.0]
    assert d["initial"] == {**X.to_dict(), "steps": 4}


@pytest.mark.parametrize(
    "call, words",
    [
        (lambda: _pipe(0), "length must be positive"),
        (lambda: _pipe(speed=np.inf), "speed must be positive"),
        (lambda: _pipe(points=[0]), "the input itself"),
        (lambda: _pipe(points=[101]), "points must lie"),
        (lambda: _pipe(points=[]), "points must lie"),
        (lambda: _pipe(inputs=Box([0, 0], [1, 1])), "one input"),
        (lambda: _pipe(inputs=Box([0], [np.inf])), "finite"),
        (lambda: _pipe(warm_up=0.5), "warm_up"),
        (lambda: _pipe().step(RodState([20]), 21), "not an input"),
        (lambda: _pipe().step(RodState([20]), 15, [1.0]), "no disturbance"),
        (lambda: _pipe().travel_periods(101), "points must lie"),
        (lambda: small_system(_pipe()).state(RodState([20], (15,))), "needs 4"),
        (lambda: _pipe().pattern_state(RodState([20]), 1, 0), "no patterns"),
        (lambda: small_system(_pipe(), memory=3), "memory=4"),
        (lambda: small_system(_pipe(), memory=0), "at least 1"),
        (lambda: see_small_system(small_system(_pipe())), "nothing to estimate"),
    ],
)
def test_wrong_calls(call, words):
    with pytest.raises(ValueError, match=words):
        call()


def test_example():
    out = _example_main()
    # exactly one tap hot, by hand: the choices 2 and 4 periods ago differ, and so do 1 and 3
    assert out[100] == (16, 4, 1.0, 1.0)
    states, wins, instants, always = out[110]
    assert (states, wins, instants) == (32, 8, 1.0) and always < 1
    assert out["always"] == 0


def _example_main():
    spec = importlib.util.spec_from_file_location("pipe_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()
