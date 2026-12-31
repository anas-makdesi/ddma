"""Random modes with input vectors: one search for all chances, resets, switching actions that some
modes lack, and goals without a time limit (R-0343)."""

from __future__ import annotations

import numpy as np
import pytest
from test_random_modes import GRID, HOT, KNOWN, POINTS, SOME, U, _mode, _model

from ddma import RectangularPartition, core
from ddma.core import (
    FinitePointPartition,
    GaussianNoise,
    IntervalTransitions,
    JumpSystem,
    MarkovTransitions,
    ModeChances,
    ModeVectorTransitions,
    UniformNoise,
    interval_abstraction,
    random_mode_abstraction,
    vector_input_abstraction,
)

pytest.importorskip("scipy")
GOAL = core.Box([-0.6, -0.5], [0.6, 0.5])
RESET = {(0, 1): _mode(0, GaussianNoise(std=[0.1, 0.1]), a=0.1 * np.eye(2))}
#: "repair" (action 1) exists in the second mode only
P = np.zeros((2, 2, 2))
P[0, 0], P[1, 0], P[1, 1] = [0.8, 0.2], [0.1, 0.9], [0.7, 0.3]
REPAIR = MarkovTransitions.from_dense(P)
WIDE = IntervalTransitions.from_dense(
    np.maximum(P - 0.15, 0), np.where(P > 0, P + 0.15, 0).clip(0, 1)
)


def _hot_repair(z, b, x, u):
    p = 0.2 + 0.15 * x[:, 0] if z == 0 else (0.9 if b == 0 else 0.4) + 0.05 * x[:, 1]
    return np.column_stack([1 - p, p])


HOT_REPAIR = ModeChances(
    2, _hot_repair, monotone=True, n_inputs=2, enabled=np.array([[True, False], [True, True]])
)
CASES = {
    "reset": (HOT, RESET, None),
    "reset, some": (SOME, RESET, None),
    "repair": (REPAIR, {}, None),
    "repair, some": (WIDE, {}, None),
    "repair, hot, reset": (HOT_REPAIR, RESET, None),
    "repair, hot, factored": (HOT_REPAIR, {}, "factored"),
}


def _pair(case):
    """The model with input vectors and the one with nine listed inputs."""
    switching, resets, product = CASES[case]
    law = {id(SOME): KNOWN, id(WIDE): REPAIR}.get(id(switching))
    system = JumpSystem([_mode(0), _mode(1)], switching, resets=resets, law=law)
    free = random_mode_abstraction(
        system, lambda s: vector_input_abstraction(s, GRID), product=product
    )
    kind = _model(free).product
    listed = random_mode_abstraction(
        system, lambda s: interval_abstraction(s, GRID, FinitePointPartition(POINTS)), product=kind
    )
    assert kind == ("factored" if resets or product else "shared")
    return system, free, listed


@pytest.mark.parametrize("case", CASES)
def test_one_step_against_listed_inputs(case):
    """A given input has the same means as when it is listed, also in the model with the given
    inputs only, and the bounds of the search cover every listed input."""
    system, free, listed = _pair(case)
    model, other, rng = _model(free), _model(listed), np.random.default_rng(3)
    pairs = np.flatnonzero(other.enabled_mask)
    states, a = np.divmod(pairs, other.n_inputs)
    inputs = np.column_stack([a // other.P, POINTS[a % other.P]])
    # the outside state of the listed model has one input at most; its means are the same
    small = model.numbered(states, inputs)
    slots = np.flatnonzero(small.enabled_mask)
    assert slots.size == pairs.size and small.product == model.product
    for _ in range(3):
        V = rng.random(model.n_states)
        for high in (False, True):
            mean = other.mean(V, high, pairs)
            np.testing.assert_allclose(model.input_mean(V, states, inputs, high), mean, atol=1e-9)
            np.testing.assert_allclose(small.mean(V, high, slots), mean, atol=1e-9)
            most = np.full(model.n_states, -np.inf)
            np.maximum.at(most, states, mean)
            every = np.arange(model.n_states)
            if high:
                assert np.all(model.highest_mean(V, every) >= most - 1e-12)
                continue
            b = model.best_input(V, every)
            assert np.all(b.limit >= most - 1e-12) and np.all(b.mean >= most - 2e-3)
            np.testing.assert_allclose(model.input_mean(V, every, b.inputs), b.mean, atol=1e-12)
    assert not core.check_relation(free, rng=rng).refuted


ROOM = RectangularPartition.uniform([15], [35], [16])


def _room(cooling, extra=0.0):
    f = core.LinearSystem(
        [[0.8]], [[-cooling]], core.Box([15], [35]), core.Box([0], [1]), c=[7.5 + extra]
    )
    return core.StochasticSystem.from_nominal(f, GaussianNoise(std=[0.6]))


def _fan(z, b, x, u):
    """A hot fan fails more often; a broken one seldom repairs itself, and action 1 is a repair."""
    broken = 0.02 + 0.01 * (x[:, 0] - 15) if z == 0 else np.full(len(x), (0.95, 0.4)[b])
    return np.column_stack([1 - broken, broken])


@pytest.mark.parametrize("product", ["shared", "factored", "reset"])
def test_no_time_limit(product):
    """A room with a fan. Free inputs do at least as well as listed ones, the bounds cover those,
    and simulated runs of the controller stay between them. With the reset a fan that breaks
    warms the room."""
    law = ModeChances(2, _fan, monotone=True, n_inputs=2, enabled=[[True, False], [True, True]])
    resets = {(0, 1): _room(5.0, 1.5)} if product == "reset" else {}
    system = JumpSystem([_room(5.0), _room(0.0)], law, resets=resets)
    product = "factored" if resets else product
    points = FinitePointPartition(np.linspace(0, 1, 4)[:, None])
    free = random_mode_abstraction(
        system, lambda s: vector_input_abstraction(s, ROOM), product=product
    )
    listed = random_mode_abstraction(
        system, lambda s: interval_abstraction(s, ROOM, points), product=product
    )
    good, rng = core.Box([19.9], [22.6]), np.random.default_rng(5)
    for goal in ({"target": good, "safe": core.Box([15], [32.5])}, {"safe": core.Box([15], [35])}):
        b, c = (core.probability_bounds(m, None, **goal) for m in (free, listed))
        assert np.all(b.lower >= c.lower - 1e-6) and np.all(b.limit >= c.lower - 1e-9)
        assert np.all(b.lower <= b.limit + 1e-12) and np.all(b.limit <= b.upper + 1e-12)
        assert np.all(b.upper >= c.upper - 1e-9)
        if "target" not in goal:  # the noise is not bounded
            assert np.max(b.limit) < 1e-6
            continue
        few = core.probability_bounds(free, 3, **goal)
        assert np.all(b.limit >= few.lower - 1e-9) and np.any(b.lower > few.lower + 0.01)
        assert np.max(b.limit - b.lower) < 0.01
        assert np.any(b.lower > c.lower + 1e-4)
        start, hits, runs = system.state(1, [30.2]), 0, 500
        for _ in range(runs):
            xs, _ = b.controller.closed_loop(start, rng, steps=100)
            hits += bool(good.contains(xs[-1][1:]))
        low, high = b.at(start)
        slack = 3 * np.sqrt(0.25 / runs)
        assert low > 0.2 and low - slack < hits / runs < high + slack
        assert "R-0343" in free.guarantees[0].results


def _line(shift=0.0, lo=0.0, hi=1.0):
    """x+ = u + shift + noise, with noise uniform between 0 and 1."""
    f = core.LinearSystem([[0.0]], [[1.0]], core.Box([0], [3]), core.Box([lo], [hi]), c=[shift])
    return core.StochasticSystem.from_nominal(f, UniformNoise([0.0], [1.0]))


CELLS = RectangularPartition.uniform([0], [3], [3])


def test_a_lamp_whose_colour_is_not_known_exactly():
    """The first example of R-0343. The ball lands left (below 1) with probability 1 - u. It should
    go left when the lamp shows green and right when red, and green has a chance between 1/4 and
    3/4. The input 1/2 wins with 1/2, the best inputs for the two extreme chances only with 1/4."""
    lamp = IntervalTransitions.from_dense(np.full((2, 1, 2), 0.25), np.full((2, 1, 2), 0.75))
    system = JumpSystem([_line(), _line()], lamp)
    model = _model(random_mode_abstraction(system, lambda s: vector_input_abstraction(s, CELLS)))
    V = np.zeros(8)
    V[[0, 5]] = 1.0  # (green, left) and (red, middle)
    b = model.best_input(V, np.array([0]))
    np.testing.assert_allclose([b.inputs[0, 1], b.mean[0]], 0.5, atol=1e-9)
    assert 0.5 <= b.limit[0] <= 0.501
    ends = model.input_mean(V, np.zeros(2, int), np.array([[0.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(ends, 0.25, atol=1e-12)


def test_a_push_when_the_mode_changes():
    """The second example of R-0343: with chance 1/4 the mode changes and the state lands one
    further. In [1, 2] with probability u, or 1 - u after a change, so 3/4 u + 1/4 (1 - u)."""
    switching = MarkovTransitions.from_dense(np.array([[[0.75, 0.25]], [[0.0, 1.0]]]))
    system = JumpSystem([_line(), _line()], switching, resets={(0, 1): _line(1.0)})
    a = random_mode_abstraction(system, lambda s: vector_input_abstraction(s, CELLS))
    middle = a.relation.witness.lift(np.array([False, True, False]))
    low, high = core.probability_bounds(a, 1, target=middle).at(system.state(0, [0.5]))
    np.testing.assert_allclose([low, high], 0.75, atol=1e-3)
    at = np.linspace(0, 1, 5)
    V = np.tile([0.0, 1.0, 0.0, 0.0], 2)
    mean = _model(a).input_mean(V, np.zeros(5, int), np.column_stack([0 * at, at]))
    np.testing.assert_allclose(mean, 0.75 * at + 0.25 * (1 - at), atol=1e-12)


def test_actions_that_a_mode_lacks():
    system, free, _ = _pair("repair")
    model = _model(free)
    first, second = model.inputs_at(0), model.inputs_at(model.S)
    assert first.contains([0.0, 0.1, 0.1]) and not first.contains([1.0, 0.1, 0.1])
    assert second.contains([1.0, 0.1, 0.1]) and second.contains([0.0, 0.1, 0.1])
    V = np.r_[np.ones(model.S), np.zeros(model.S)]  # to be in the first mode
    b = model.best_input(V, np.array([0, model.S]))
    np.testing.assert_allclose(b.mean, [0.8, 0.7], atol=1e-12)
    assert b.inputs[:, 0].tolist() == [0.0, 1.0]
    for ask in (lambda a: model.input_mean(V, [0], a), lambda a: model.numbered([0], a)):
        with pytest.raises(ValueError, match="not enabled in the mode"):
            ask(np.array([[1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="not in the input set"):
        model.numbered([0], np.array([[0.0, 2.0, 0.0]]))
    with pytest.raises(ValueError, match="number of a switching action"):
        model.input_mean(V, [0], np.array([[0.5, 0.0, 0.0]]))


def test_many_modes_with_uncertain_chances():
    """More than six modes: the corners are not listed, every next mode gets its own landing."""
    n = 7
    switching = IntervalTransitions.from_dense(np.full((n, 1, n), 0.1), np.full((n, 1, n), 0.4))
    system = JumpSystem([_line()] * n, switching)
    a = random_mode_abstraction(system, lambda s: vector_input_abstraction(s, CELLS))
    assert _model(a).product == "factored"
    low, high = core.probability_bounds(a, 1, target=core.Box([1], [2])).at(system.state(3, [0.5]))
    np.testing.assert_allclose([low, high], 1.0, atol=1e-3)


def test_a_chance_that_is_almost_known():
    """In the first mode action 0 stays for certain and action 1 leaves with a chance between 0 and
    5e-13. A helpful adversary leaves in the end, so the upper number is 1, not 0."""
    lo, hi = np.zeros((2, 2, 2)), np.zeros((2, 2, 2))
    lo[0, 0, 0] = hi[0, 0, 0] = hi[0, 1, 0] = 1.0
    lo[0, 1, 0], hi[0, 1, 1] = 1 - 5e-13, 5e-13
    lo[1, :, 1] = hi[1, :, 1] = 1.0
    system = JumpSystem([_line(), _line()], IntervalTransitions.from_dense(lo, hi))
    a = random_mode_abstraction(system, lambda s: vector_input_abstraction(s, CELLS))
    second = a.relation.witness.lift(np.ones(4, bool), [1])
    b = core.probability_bounds(a, None, target=second)
    np.testing.assert_allclose(b.at(system.state(0, [0.5])), [0.0, 1.0], atol=1e-9)


def test_seven_modes_known_up_to_rounding():
    n = 7
    p = np.full((n, 1, n), 1 / n)
    system = JumpSystem([_line()] * n, IntervalTransitions.from_dense(p, p + 1e-15))
    a = random_mode_abstraction(system, lambda s: vector_input_abstraction(s, CELLS))
    assert _model(a).product == "factored"
    core.probability_bounds(a, None, target=core.Box([1.1], [1.9]))


def test_large_questions_are_asked_in_blocks(monkeypatch):
    """The means do not depend on how many rows are asked at once."""
    _, free, _ = _pair("repair, hot, reset")
    model, rng = _model(free), np.random.default_rng(2)
    V, every = rng.random(model.n_states), np.arange(model.n_states)
    inputs = np.column_stack([np.zeros(every.size), U.sample(rng, every.size)])
    whole = model.input_mean(V, every, inputs)
    sizes, bounds = [], type(model.parts[0]).bounds
    monkeypatch.setattr("ddma.core.finite_model.random_modes._CHUNK", 4 * model.S)
    monkeypatch.setattr(
        type(model.parts[0]), "bounds", lambda s, q, u: (sizes.append(len(q)), bounds(s, q, u))[1]
    )
    np.testing.assert_array_equal(model.input_mean(V, every, inputs), whole)
    assert max(sizes) <= 4


def test_refusals():
    parts = [vector_input_abstraction(_mode(z), GRID).abstract.stochastic_model() for z in range(2)]
    ones = np.full((2, 1, 1, 1, 2), 0.5)
    with pytest.raises(ValueError, match="use 'factored'"):
        ModeVectorTransitions(parts, (ones, ones), resets={(0, 1): parts[0]})
    with pytest.raises(ValueError, match="product must be"):
        ModeVectorTransitions(parts, (ones, ones), "intervals")
    with pytest.raises(ValueError, match="for every input vector"):
        ModeVectorTransitions(parts, (np.tile(ones, (1, 1, 1, 2, 1)),) * 2)
    with pytest.raises(ValueError, match="enabled switching action"):
        ModeVectorTransitions(parts, (ones, ones), actions=[[True], [False]])
    with pytest.raises(TypeError, match="pieces of the box"):
        ModeVectorTransitions([SOME, SOME], (ones, ones))
    system = JumpSystem([_mode(0), _mode(1)], HOT, resets=RESET)
    narrow = core.Box(0.5 * U.lo, 0.5 * U.hi)
    resets = {(0, 1): vector_input_abstraction(RESET[0, 1], GRID, narrow)}
    whole = [vector_input_abstraction(s, GRID) for s in system.systems]
    with pytest.raises(ValueError, match="same box of inputs"):
        random_mode_abstraction(system, whole, resets=resets)
    listed = {(0, 1): interval_abstraction(RESET[0, 1], GRID, FinitePointPartition(POINTS))}
    with pytest.raises(ValueError, match="same cells of inputs"):
        random_mode_abstraction(system, whole, resets=listed)
