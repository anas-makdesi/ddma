"""The core's finite stochastic models as exchange tables, and the same values from the
outside solver IntervalMDP.jl (tests marked ``tools``, workflow
``outside-tools-intervalmdp.yml``)."""

import os

import numpy as np
import pytest
from test_finite_stochastic import KINDS, random_clusters, random_interval, random_model
from test_intervalmdp import example, reference

from ddma.core import MarkovTransitions
from ddma.tools.probabilistic import (
    IntervalMDPModel,
    from_interval_model,
    intervalmdp_available,
    solve_with_intervalmdp,
    to_interval_model,
)


def assert_same_table(a, b):
    for name in ("pair_ptr", "pair_action", "succ_ptr", "succ", "lower", "upper"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(10):
        core = random_interval(rng, blocked=0)
        out = to_interval_model(core)
        assert not out.looser and out.sink is None
        back = from_interval_model(out.model, core.n_inputs)
        for a, b in zip(core.table(), back.table()):
            assert np.array_equal(a, b)
    assert_same_table(to_interval_model(from_interval_model(example())).model, example())


def test_actions_become_inputs():
    # state 0 has the labels 2 and 0, in this order; state 1 only 1
    table = IntervalMDPModel(
        [0, 2, 3], [2, 0, 1], [0, 1, 3, 4], [1, 0, 1, 1], [1, 0.2, 0.3, 1], [1, 0.7, 0.8, 1]
    )
    core = from_interval_model(table)
    assert core.enabled_mask.tolist() == [[True, False, True], [False, True, False]]
    np.testing.assert_allclose(core.mean([0.0, 1.0]), [0.3, 1, 1])  # pairs 0, 2, 4
    with pytest.raises(ValueError, match="labels"):
        from_interval_model(table, 2)


def values(model, solve):
    """(core result, table's lowest and highest value) for a safety and a reach-avoid
    problem. ``solve(table, reach, avoid, horizon, pessimistic)`` returns values per state."""
    n, N = model.n_states, 6
    out = to_interval_model(model)
    target, avoid = np.arange(n) == 0, np.arange(n) == 1
    problems = (
        (model.safety_probability(~avoid, N), None, out.mask(avoid, True)),
        (model.reach_avoid_probability(target, avoid, N), out.mask(target), out.mask(avoid)),
    )
    for r, reach, bad in problems:
        yield out, r, *(solve(out.model, reach, bad, N, low)[:n] for low in (True, False))


def by_reference(table, reach, avoid, N, pessimistic):
    reach = None if reach is None else np.flatnonzero(reach)
    return reference(table, reach, np.flatnonzero(avoid), horizon=N, pessimistic=pessimistic)


def by_tool(table, reach, avoid, N, pessimistic):
    side = "pessimistic" if pessimistic else "optimistic"
    return solve_with_intervalmdp(
        table, reach=reach, avoid=avoid, horizon=N, satisfaction=side
    ).value


def check(kind, solve):
    rng = np.random.default_rng(1)
    sinks = looser = 0
    for _ in range(6):
        model = random_model(kind, rng, blocked=0.4)
        for out, r, low, high in values(model, solve):
            sinks += out.sink is not None
            looser += np.any(low < r.lower - 1e-6)
            if out.looser:  # wider sets: valid bounds, not the same values
                assert np.all(low <= r.lower + 1e-9) and np.all(high >= r.upper - 1e-9)
            else:
                np.testing.assert_allclose(low, r.lower, atol=1e-9)
                np.testing.assert_allclose(high, r.upper, atol=1e-9)
    assert sinks and (looser > 0) == (kind == "clusters")


@pytest.mark.parametrize("kind", KINDS)
def test_same_values_from_the_table(kind):
    """With plain value iteration on the table, written for the tool's tests."""
    check(kind, by_reference)


def test_the_widened_cluster_model_is_solved_exactly():
    model = random_clusters(np.random.default_rng(2), blocked=0)
    wide = model.to_intervals()[0]
    for _, r, low, high in values(wide, by_reference):
        np.testing.assert_allclose(low, r.lower, atol=1e-12)
        np.testing.assert_allclose(high, r.upper, atol=1e-12)


def test_a_state_without_inputs_goes_to_the_sink():
    model = MarkovTransitions.from_dense([[[0, 1, 0]], [[0, 0, 0]], [[0, 0, 1]]])
    out = to_interval_model(model)
    assert out.sink == 3 and out.model.n_states == 4
    assert out.model.succ.tolist() == [1, 3, 2, 3]
    assert out.mask([1, 0, 0], True).tolist() == [True, False, False, True]
    with pytest.raises(ValueError, match="one entry per state"):
        out.mask([1, 0])


@pytest.mark.tools
@pytest.mark.parametrize("kind", KINDS)
def test_same_values_from_intervalmdp_jl(kind):
    if not intervalmdp_available():
        if os.environ.get("DDMA_REQUIRE_TOOLS"):
            pytest.fail("IntervalMDP.jl is required but not available")
        pytest.skip("IntervalMDP.jl is not installed")
    check(kind, by_tool)


@pytest.mark.tools
@pytest.mark.parametrize("kind", ["markov", "interval"])
def test_same_values_from_intervalmdp_jl_without_a_time_limit(kind):
    """The tool stops when an iteration changes little: its reach value is below, its safety
    value above the true one, and close to it on models that mix fast."""
    if not intervalmdp_available():
        if os.environ.get("DDMA_REQUIRE_TOOLS"):
            pytest.fail("IntervalMDP.jl is required but not available")
        pytest.skip("IntervalMDP.jl is not installed")
    rng = np.random.default_rng(3)
    close = 0
    for _ in range(8):
        model = random_model(kind, rng, blocked=0.0)
        n = model.n_states
        target = (rng.random(n) < 0.2) | (np.arange(n) == 0)
        avoid = ((rng.random(n) < 0.2) | (np.arange(n) == 1)) & ~target
        out = to_interval_model(model)
        reach = model.reach_avoid_probability(target, avoid, None)
        safe = model.safety_probability(~avoid, None)
        tool = by_tool(out.model, out.mask(target), out.mask(avoid, True), None, True)[:n]
        assert np.all(tool <= reach.limit + 1e-9)
        close += np.allclose(tool, reach.lower, atol=1e-4)
        tool = by_tool(out.model, None, out.mask(avoid, True), None, True)[:n]
        assert np.all(tool >= safe.lower - 1e-9)
        close += np.allclose(tool, safe.lower, atol=1e-4)
    assert close >= 8
