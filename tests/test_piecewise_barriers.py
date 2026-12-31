"""Barrier functions with one value per cell (R-0334, ddma.methods.piecewise_barriers)."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog

import ddma
from ddma import core
from ddma.methods.piecewise_barriers import check_barrier, find_barrier

ONE = core.FinitePointPartition([[0.0]])


def walk(n=20, slope=1.0, std=0.1, inputs=ONE, gain=0.0):
    """x+ = slope x + gain u + noise on [-1, 1] with n cells."""
    f = core.LinearSystem([[slope]], [[gain]], core.Box([-1], [1]), inputs.set)
    system = core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[std]))
    grid = ddma.RectangularPartition.uniform([-1], [1], [n])
    return core.interval_abstraction(system, grid, inputs)


SAFE, START = core.Box([-1], [1]), core.Box([-0.25], [0.25])


def two_cells():
    """The example of the theory page: middle, edge, outside, with exact probabilities. The model is
    put in the place of the one of a system with two cells."""
    a = walk(2)
    P = np.array([[[0.9, 0.1, 0.0]], [[0.5, 0.3, 0.2]], [[0.0, 0.0, 1.0]]])
    model = core.IntervalTransitions.from_dense(P, P)
    return replace(a, abstract=core.FiniteStochasticSystem(model))


MIDDLE = np.array([True, False, False])
BOTH = np.array([True, True, False])


def dual_program(model, safe, start, steps):
    """The source's Thm. 3 for one input, written with the multiplier t_i of sum p = 1 and s_ij of
    the upper bounds: max p.b = min_t t + sum_j L_j (b_j - t) + (U_j - L_j) max(b_j - t, 0)."""
    ptr, idx, L, U = model.table()
    n = model.n_states
    q = np.flatnonzero(safe)
    k, m = q.size, sum(ptr[i + 1] - ptr[i] for i in q)
    A, r = np.zeros((k + m, n + 2 + k + m)), np.zeros(k + m)
    at = 0
    for i, s in enumerate(q):
        A[i, [s, n + 1, n + 2 + i]] += -1.0, -1.0, 1.0
        for e in range(ptr[s], ptr[s + 1]):
            A[i, idx[e]] += L[e]
            A[i, n + 2 + i] -= L[e]
            A[i, n + 2 + k + at] = U[e] - L[e]
            A[k + at, [idx[e], n + 2 + i, n + 2 + k + at]] = 1.0, -1.0, -1.0
            at += 1
    first = np.flatnonzero(start)
    more = np.zeros((first.size, A.shape[1]))
    more[np.arange(first.size), first], more[:, n] = 1.0, -1.0
    limits = [(0, 1) if s else (1, 1) for s in safe]
    limits += [(0, None)] * 2 + [(None, None)] * k + [(0, None)] * m
    cost = np.r_[np.zeros(n), 1.0, steps, np.zeros(k + m)]
    b_ub = np.r_[r, np.zeros(first.size)]
    return linprog(cost, A_ub=np.vstack([A, more]), b_ub=b_ub, bounds=limits).fun


def test_example_by_hand():
    # edge value 1/4, growth 1/40 per step: 10 steps from the middle are safe with at least 3/4
    a = two_cells()
    v = check_barrier(a, [0.0, 0.25, 1.0], BOTH)
    assert v.drift == pytest.approx(0.025, abs=1e-12)
    assert v.probability(10, MIDDLE) == pytest.approx(0.75, abs=1e-12)
    found = find_barrier(a, BOTH, MIDDLE, 10)
    assert found.values == pytest.approx([0.0, 0.25, 1.0], abs=1e-6)
    assert found.limit == pytest.approx(0.25, abs=1e-6)
    # the grid method on the same numbers: 0.796, also from the powers of the matrix
    grid = a.abstract.stochastic_transitions().safety_probability(BOTH, 10).lower
    M = np.array([[0.9, 0.1], [0.5, 0.3]])
    assert grid[0] == pytest.approx(np.linalg.matrix_power(M, 10).sum(axis=1)[0])
    assert grid[0] == pytest.approx(0.7963, abs=1e-4)


@pytest.mark.parametrize("n, slope, steps", [(8, 1.0, 10), (12, 0.6, 5), (9, 0.9, 40)])
def test_search_equals_dual_program(n, slope, steps):
    a = walk(n, slope)
    v = find_barrier(a, SAFE, START, steps)
    start = core.finite_model.random_abstraction._masks(a, START)[1]
    want = dual_program(a.abstract.stochastic_transitions(), v.safe, start, steps)
    assert v.limit == pytest.approx(min(want, 1.0), abs=1e-6)
    assert 1 - v.probability(steps, START) == pytest.approx(min(want, 1.0), abs=3e-6)


def test_never_better_than_the_grid():
    rng = np.random.default_rng(1)
    for n, slope in ((10, 0.8), (16, 1.0)):
        a = walk(n, slope)
        S = np.append(np.ones(n, bool), False)
        for steps in (1, 3, 25):
            grid = a.abstract.stochastic_transitions().safety_probability(S, steps).lower
            tried = [find_barrier(a, SAFE, START, steps).values]
            tried += [np.append(rng.uniform(0, 1.2, n), 1.0) for _ in range(5)]
            for b in tried:
                v = check_barrier(a, b, SAFE)
                assert np.all(1 - b[:n] - steps * v.drift <= grid[:n] + 1e-9)


def test_printed_random_walk():
    # Laurenti and Lahijanian 2026, Table I: 0.751 with cells of 0.1 for the grid method
    a = walk(20)
    v = find_barrier(a, SAFE, START, 10)
    assert v.probability(10, START) == pytest.approx(0.3550, abs=1e-4)
    grid = core.probability_bounds(a, 10, safe=SAFE)
    assert grid.at([0.2499])[0] == pytest.approx(0.756, abs=1e-3)


def test_a_true_chance_is_not_exceeded():
    a = walk(40, 0.7, 0.2)
    v = find_barrier(a, SAFE, START, 10)
    x = np.full(40000, 0.25)
    ok, rng = np.ones(x.size, bool), np.random.default_rng(0)
    for _ in range(10):
        x = 0.7 * x + 0.2 * rng.standard_normal(x.size)
        ok &= np.abs(x) <= 1
    p = v.probability(10, START)
    assert 0.5 < p < ok.mean() + 0.01


def test_every_input_or_one_per_cell():
    U = core.FinitePointPartition([[-0.4], [0.0], [0.4]])
    a = walk(20, 1.0, 0.1, U, 1.0)
    towards = np.append(np.where(np.arange(20) < 7, 2, np.where(np.arange(20) > 12, 0, 1)), 0)
    good = find_barrier(a, SAFE, START, 10, inputs=towards)
    free = find_barrier(a, SAFE, START, 10)
    assert good.probability(10, START) > 0.95 > 0.05 >= free.probability(10, START)
    # a free choice covers the chosen one
    assert check_barrier(a, good.values, SAFE).drift >= good.drift
    assert "chosen" in good.safety(10, START).note
    assert "every controller" in free.safety(10, START).note


def test_one_table_for_every_number_of_steps():
    v = find_barrier(walk(30, 0.5), SAFE, START, 10)
    p = [v.probability(k, START) for k in (1, 10, 100)]
    assert p[0] > p[1] > p[2] > 0.99
    assert v.probability(None, START) == 0.0  # c > 0 says nothing about for ever


def test_for_ever_when_nothing_leaks():
    f = core.LinearSystem([[0.5]], [[0.0]], core.Box([-1], [1]), ONE.set)
    noise = core.GaussianNoise(std=[0.1], support=core.Box([-0.3], [0.3]))
    grid = ddma.RectangularPartition.uniform([-1], [1], [20])
    a = core.interval_abstraction(core.StochasticSystem.from_nominal(f, noise), grid, ONE)
    v = check_barrier(a, np.append(np.zeros(20), 1.0), SAFE)
    assert v.drift <= 1e-12


def test_guarantee_names_what_it_rests_on():
    a = walk(20)
    g = find_barrier(a, SAFE, START, 10).safety(10, START)
    assert g.claim.kind == "satisfied_with_probability" and g.claim.horizon == 10
    assert g.depends_on == a.guarantees and "R-0334" in g.results


def test_refusals():
    a = walk(10)
    low = np.append(np.zeros(10), 0.5)
    with pytest.raises(core.CertificateNotProven, match="unsafe"):
        check_barrier(a, low, SAFE)
    with pytest.raises(core.CertificateNotProven, match=">= 0"):
        check_barrier(a, np.append(np.full(10, -0.1), 1.0), SAFE)
    with pytest.raises(core.CertificateNotProven, match="finite"):
        check_barrier(a, np.append(np.full(10, np.nan), 1.0), SAFE)
    with pytest.raises(ValueError, match="numbers"):
        check_barrier(a, np.ones(10), SAFE)
    with pytest.raises(ValueError, match="input numbers"):
        check_barrier(a, np.ones(11), SAFE, inputs=np.zeros(10, int))
    with pytest.raises(ValueError, match="not enabled"):
        check_barrier(a, np.zeros(11) + 1, SAFE, inputs=np.full(11, 3))
    with pytest.raises(ValueError, match="steps"):
        find_barrier(a, SAFE, START, 0)
    with pytest.raises(ValueError, match="first states"):
        find_barrier(a, SAFE, np.zeros(11, bool), 5)
    assert find_barrier(a, SAFE, core.Box([3], [4]), 5).probability(5, core.Box([3], [4])) == 0
    with pytest.raises(ValueError, match="grid"):
        check_barrier(object(), np.ones(3), SAFE)


def test_cells_that_are_partly_unsafe():
    a = walk(20)
    safe = core.Box([-0.95], [1])  # cuts the first cell
    v = find_barrier(a, safe, START, 10)
    assert not v.safe[0] and v.values[0] == 1
    # first states in an unsafe cell: nothing can be shown
    assert find_barrier(a, safe, core.Box([-1], [0]), 10).probability(10, core.Box([-1], [0])) == 0


def test_value_at_a_state_and_plain_form():
    v = check_barrier(two_cells(), [0.0, 0.25, 1.0], BOTH)
    assert v([-0.5]) == 0 and v([0.5]) == 0.25 and v([7.0]) == 1
    assert v.to_dict()["values"] == [0.0, 0.25, 1.0]


def test_search_reaches_its_tolerance_for_many_steps():
    model = walk(60, slope=0.9)
    first = core.Box([-0.25], [0.25])
    for steps in (40, 1000, 10000):
        V = find_barrier(model, core.Box([-1], [1]), first, steps)
        assert V._largest(first) + steps * V.drift - V.limit <= 1e-6
