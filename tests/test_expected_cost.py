"""Expected total cost on finite stochastic models (ddma.core.expected_cost, R-0094): the textbook
example, all controllers by enumeration, all vertices of the interval sets, and the links to
the worst-case costs and to the probabilities of success."""

import importlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from test_costs import _random_costs, _random_system
from test_finite_stochastic import BACKENDS, KINDS, random_markov, random_model

from ddma.core import (
    ExplicitTransitions,
    FiniteCosts,
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
    expected_cost,
    value_iteration,
)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)  # equal infinities pass


def by_successor(rng, n, m):
    """Running costs per transition, some of them infinite."""
    g = rng.integers(0, 4, (n, m, n)).astype(float)
    g[rng.random((n, m, n)) < 0.05] = np.inf
    return g


# ------------------------------------------------------------------ the textbook example
def test_bertsekas_inventory(capsys):
    """Bertsekas 2017, Example 1.3.2: all nine printed costs and orders, two models."""
    folder = str(Path(__file__).resolve().parents[1] / "reproductions")
    sys.path.insert(0, folder)
    try:
        book = importlib.import_module("book2017_bertsekas_inventory")
    finally:
        sys.path.remove(folder)
    book.main()  # asserts every printed number
    assert "equal the printed ones" in capsys.readouterr().out


def test_inventory_with_uncertain_demand_brackets_every_demand_law():
    folder = str(Path(__file__).resolve().parents[1] / "reproductions")
    sys.path.insert(0, folder)
    try:
        book = importlib.import_module("book2017_bertsekas_inventory")
    finally:
        sys.path.remove(folder)
    lo, hi = book.DEMAND - 0.05, book.DEMAND + 0.05
    r = expected_cost(*book.demand_model(lo, hi), 3, may_stop=False)
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = book.DEMAND + rng.uniform(-0.025, 0.025, 3) * [1, 1, 0]
        d[2] = 1 - d[0] - d[1]
        model, costs = book.demand_model(d, d)
        best = expected_cost(model, costs, 3, may_stop=False)
        assert np.all(r.lower <= best.lower + 1e-12)
        kept = expected_cost(model, costs, 3, policy=r.policy, may_stop=False)
        assert np.all(kept.upper <= r.upper + 1e-12)


# ------------------------------------------------------------------ independent references
def run_costs(P, terminal, g, policy, q, t=0):
    """Expected cost from state ``q`` at step ``t`` as a sum over all runs."""
    if t == len(policy) or policy[t][q] < 0:
        return terminal[q]
    p = policy[t][q]
    total = 0.0
    for y in np.flatnonzero(P[q, p]):
        total += P[q, p, y] * (g[q, p, y] + run_costs(P, terminal, g, policy, y, t + 1))
    return total


@pytest.mark.parametrize("may_stop", [True, False])
def test_best_over_all_controllers(may_stop):
    """One distribution per pair: the value is the best over all step-dependent controllers,
    each evaluated run by run."""
    rng = np.random.default_rng(3)
    n, m, N = 3, 2, 2
    for _ in range(12):
        P = random_markov(rng, n=n, m=m, blocked=0.0)
        g = by_successor(rng, n, m)
        terminal = np.where(rng.random(n) < 0.3, np.inf, rng.integers(0, 6, n).astype(float))
        costs = FiniteCosts(terminal, lambda q, p, ys, g=g: g[q, p, ys])
        r = expected_cost(MarkovTransitions.from_dense(P), costs, N, may_stop=may_stop)
        acts = range(-1 if may_stop else 0, m)
        best = np.full(n, np.inf)
        for flat in itertools.product(acts, repeat=n * N):
            policy = np.reshape(flat, (N, n))
            best = np.minimum(best, [run_costs(P, terminal, g, policy, q) for q in range(n)])
        close(r.upper, best)
        close(r.lower, best)
        close([run_costs(P, terminal, g, r.policy, q) for q in range(n)], best)


def vertices(lo, hi):
    """The vertices of {lo <= x <= hi, sum x = 1}: all coordinates but one at a bound."""
    out = []
    for i in range(lo.size):
        others = [j for j in range(lo.size) if j != i]
        for pick in itertools.product((0, 1), repeat=len(others)):
            x = np.empty(lo.size)
            x[others] = np.where(pick, hi[others], lo[others])
            x[i] = 1 - x[others].sum()
            if lo[i] - 1e-12 <= x[i] <= hi[i] + 1e-12:
                out.append(np.maximum(x, 0))
    return np.array(out)


@pytest.mark.parametrize("may_stop", [True, False])
def test_interval_model_against_all_vertices(may_stop):
    """The recursion with the extreme mean found by listing the vertices of every set, with
    infinite terminal, pair and transition costs."""
    rng = np.random.default_rng(4)
    n, m, N = 4, 2, 3
    for case in range(30):
        # some upper bounds stay above 0 with lower bound 0, so a cost of inf can be avoided
        P = random_markov(rng, n=n, m=m, density=0.7, blocked=0.15)
        r = rng.random(P.shape) * (P > 0) * 0.5
        lo, hi = np.maximum(P - r, 0), np.minimum(P + r, 1)
        terminal = np.where(rng.random(n) < 0.4, np.inf, rng.integers(0, 6, n).astype(float))
        g = by_successor(rng, n, m)
        if case % 2:  # costs per pair
            g = np.broadcast_to(g[:, :, :1], g.shape)
            costs = FiniteCosts(terminal, g[:, :, 0])
        else:
            costs = FiniteCosts(terminal, lambda q, p, ys, g=g: g[q, p, ys])
        got = expected_cost(IntervalTransitions.from_dense(lo, hi), costs, N, may_stop=may_stop)
        for side, extreme in ((got.upper, max), (got.lower, min)):
            J = terminal
            for _ in range(N):
                new = terminal.copy() if may_stop else np.full(n, np.inf)
                for q, p in itertools.product(range(n), range(m)):
                    if P[q, p].any():
                        total = g[q, p] + J
                        means = [total[v > 0] @ v[v > 0] for v in vertices(lo[q, p], hi[q, p])]
                        new[q] = min(new[q], extreme(means))
                J = new
            close(side, J)


# ------------------------------------------------------------------ links to the other solvers
def test_without_probabilities_it_is_the_worst_case_cost():
    """All distributions on the successors: ``upper`` is the worst-case value of CR-5 for every
    horizon, and any model on these successors has at most this expected cost."""
    rng = np.random.default_rng(5)
    for _ in range(60):
        n, m = int(rng.integers(2, 9)), int(rng.integers(1, 4))
        T = _random_system(rng, n, m)
        costs = _random_costs(rng, n, m)
        if rng.random() < 0.5:
            g = by_successor(rng, n, m)
            costs = FiniteCosts(costs.terminal, lambda q, p, ys, g=g: g[q, p, ys])
        P = np.zeros((n, m, n))
        for q, p in zip(*np.nonzero(T.enabled_mask)):
            ys = T.successors(q, p)
            P[q, p, ys] = rng.dirichlet(np.ones(ys.size))
        for N in (0, 1, 3, n):
            worst = value_iteration(T, costs, horizon=N)
            r = expected_cost(SetValuedTransitions.from_transitions(T), costs, N)
            np.testing.assert_array_equal(r.upper, worst)
            mean = expected_cost(MarkovTransitions.from_dense(P), costs, N)
            assert np.all(mean.upper <= worst + 1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_a_price_of_one_for_failing_gives_the_probability(kind):
    """Terminal cost 1 off the target, 1 per step inside the avoid set: 1 minus the cost is the
    probability of reaching the target while avoiding the set, on both sides."""
    rng = np.random.default_rng(6)
    for _ in range(20):
        model = random_model(kind, rng)
        n = model.n_states
        target, avoid = rng.random(n) < 0.3, rng.random(n) < 0.2
        running = np.repeat(avoid.astype(float)[:, None], model.n_inputs, axis=1)
        costs = FiniteCosts(1.0 - (target & ~avoid), running)
        r = expected_cost(model, costs, 5)
        ref = model.reach_avoid_probability(target, avoid, horizon=5)
        close(1 - r.upper, ref.lower)
        close(1 - r.lower, ref.upper)


# ------------------------------------------------------------------ behaviour
@pytest.mark.parametrize("may_stop", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_policy_attains_upper_and_backends_agree(kind, may_stop):
    rng = np.random.default_rng(7)
    for _ in range(10):
        model = random_model(kind, rng)
        costs = _random_costs(rng, model.n_states, model.n_inputs)
        if not may_stop:
            costs = FiniteCosts(np.nan_to_num(costs.terminal, posinf=9.0), costs.running)
        runs = [expected_cost(model, costs, 4, may_stop=may_stop, backend=b) for b in BACKENDS]
        r = runs[0]
        for other in runs[1:]:
            np.testing.assert_array_equal(r.upper, other.upper)
            np.testing.assert_array_equal(r.lower, other.lower)
            np.testing.assert_array_equal(r.policy, other.policy)
        again = expected_cost(model, costs, 4, policy=r.policy, may_stop=may_stop)
        np.testing.assert_array_equal(again.upper, r.upper)
        assert np.all(r.lower <= r.upper + 1e-12)
        assert np.all(r.lower <= again.lower + 1e-12)


def test_missing_the_target_with_positive_probability():
    """A coin per step: the target may be missed for ever, so an infinite price for missing it
    gives inf; a finite price M gives 1 + 1/2 + 1/4 steps plus M/8 for N = 3."""
    coin = MarkovTransitions.from_dense([[[0.5, 0.5]], [[0.0, 1.0]]])
    step = np.array([[1.0], [1.0]])
    r = expected_cost(coin, FiniteCosts([np.inf, 0.0], step), 3)
    np.testing.assert_array_equal(r.upper, [np.inf, 0.0])
    np.testing.assert_array_equal(r.lower, [np.inf, 0.0])
    r = expected_cost(coin, FiniteCosts([100.0, 0.0], step), 3)
    close(r.upper, [1.75 + 12.5, 0.0])
    assert r.policy.tolist() == [[0, -1]] * 3
    # an adversary who may keep the coin away from the target, or a helper who need not
    loose = IntervalTransitions.from_dense([[[0.0, 0.0]], [[0.0, 1.0]]], [[[1.0, 1.0]], [[0, 1]]])
    r = expected_cost(loose, FiniteCosts([np.inf, 0.0], step), 3)
    np.testing.assert_array_equal(r.upper, [np.inf, 0.0])
    np.testing.assert_array_equal(r.lower, [1.0, 0.0])


def test_rounding_does_not_make_the_lower_bound_infinite():
    """Upper bounds 0.1 + 0.2 + 0.7 sum to 1 only up to rounding: the infinite state can be
    avoided, so ``lower`` stays finite."""
    hi = np.array([0.1, 0.2, 0.7, 0.5])
    model = IntervalTransitions.from_dense(np.zeros((4, 1, 4)), np.tile(hi, (4, 1, 1)))
    costs = FiniteCosts([0.0, 0.0, 0.0, np.inf], np.ones((4, 1)))
    r = expected_cost(model, costs, 1, may_stop=False)
    close(r.lower, np.ones(4))
    assert np.all(np.isinf(r.upper))


def test_an_unrelated_huge_price_does_not_leak_into_lower():
    """0.7 + 0.2 + 0.1 is just below 1 in double precision; that rounding error must not bring
    the price of a state that cannot be reached into ``lower``."""
    lo, hi = np.zeros((5, 1, 5)), np.zeros((5, 1, 5))
    lo[:, 0, :3] = hi[:, 0, :3] = [0.7, 0.2, 0.1]
    hi[:, 0, 3] = 1.0
    model = IntervalTransitions.from_dense(lo, hi)
    for price in (0.0, 1e12, 1e18, 1e308):
        costs = FiniteCosts([0.0, 0.0, 0.0, np.inf, price], np.ones((5, 1)))
        for backend in BACKENDS:
            r = expected_cost(model, costs, 1, may_stop=False, backend=backend)
            close(r.lower, np.ones(5))


def test_a_state_with_probability_zero_does_not_count():
    """A stored probability 0 on an infinite cost, also as an interval model, and the same for
    costs per pair and per transition."""
    ptr, idx = np.arange(5) * 4, np.tile(np.arange(4), 4)
    p = np.tile([0.7, 0.2, 0.1, 0.0], 4)
    markov = MarkovTransitions(1, ptr, idx, p)
    terminal = [0.0, 0.0, 0.0, np.inf]
    for model in (markov, markov.to_intervals()[0], IntervalTransitions(1, ptr, idx, p, p)):
        for running in (np.ones((4, 1)), lambda q, p, ys: np.ones(len(ys))):
            r = expected_cost(model, FiniteCosts(terminal, running), 1, may_stop=False)
            close(r.upper, np.ones(4))
            close(r.lower, np.ones(4))


def test_largest_finite_price_next_to_an_infinite_one():
    coin = MarkovTransitions.from_dense([[[0.5, 0.5]], [[0.0, 1.0]]])
    big = np.finfo(float).max
    r = expected_cost(coin, FiniteCosts([np.inf, big], np.zeros((2, 1))), 1)
    np.testing.assert_array_equal(r.upper, [np.inf, big])
    np.testing.assert_array_equal(r.lower, [np.inf, big])


def test_callable_may_reuse_its_array():
    swap = MarkovTransitions.from_dense([[[0.0, 1.0]], [[1.0, 0.0]]])
    buffer = np.zeros(1)

    def running(q, p, successors):
        buffer[:] = 5.0 if q == 0 else 1.0
        return buffer

    costs = FiniteCosts([0.0, 0.0], running)
    np.testing.assert_array_equal(expected_cost(swap, costs, 1, may_stop=False).upper, [5, 1])
    T = swap.support()
    np.testing.assert_array_equal(
        value_iteration(T, FiniteCosts([np.inf, 0.0], running), 1), [5.0, 0.0]
    )


def test_no_enabled_input():
    P = np.zeros((2, 1, 2))
    P[0, 0] = [0.5, 0.5]
    model, costs = MarkovTransitions.from_dense(P), FiniteCosts([3.0, 1.0], np.zeros((2, 1)))
    r = expected_cost(model, costs, 1)
    np.testing.assert_array_equal(r.upper, [2.0, 1.0])
    r = expected_cost(model, costs, 1, may_stop=False)
    np.testing.assert_array_equal(r.upper, [2.0, np.inf])
    assert r.policy.tolist() == [[0, -1]]
    r = expected_cost(model, costs, 0)
    np.testing.assert_array_equal(r.upper, [3.0, 1.0])
    assert r.policy.shape == (0, 2)


def test_given_policy():
    P = np.zeros((2, 2, 2))
    P[0] = [[1, 0], [0, 1]]
    P[1, 1] = [0, 1]
    model = MarkovTransitions.from_dense(P)
    costs = FiniteCosts([5.0, 0.0], np.array([[1.0, 2.0], [0.0, 0.5]]))
    r = expected_cost(model, costs, 2, policy=[0, -1])
    np.testing.assert_array_equal(r.upper, [7.0, 0.0])
    np.testing.assert_array_equal(r.lower, r.upper)
    r = expected_cost(model, costs, 2, policy=[1, 1], may_stop=False)
    np.testing.assert_array_equal(r.upper, [2.5, 1.0])


def test_rejected():
    model = MarkovTransitions.from_dense([[[0.5, 0.5], [0, 0]], [[0, 1.0], [0, 0]]])
    costs = FiniteCosts([0.0, 0.0], np.zeros((2, 2)))
    for bad in (-1, 1.5):
        with pytest.raises(ValueError, match="horizon"):
            expected_cost(model, costs, bad)
    for policy, text in (
        ([0.0, 0.0], "integers"),
        ([[0, 0]], "shape"),
        ([0, 2], "input numbers"),
        ([0, 1], "not enabled"),
    ):
        with pytest.raises(ValueError, match=text):
            expected_cost(model, costs, 2, policy=policy)
    with pytest.raises(ValueError, match="stops in a state"):
        expected_cost(model, costs, 2, policy=[-1, 0], may_stop=False)
    with pytest.raises(ValueError, match="terminal"):
        expected_cost(model, FiniteCosts([0.0], np.zeros((1, 2))), 2)
    with pytest.raises(TypeError, match="from_transitions"):
        T = ExplicitTransitions(np.ones((1, 1), bool), np.array([0, 1]), np.array([0]))
        expected_cost(T, FiniteCosts([0.0], np.zeros((1, 1))), 1)
