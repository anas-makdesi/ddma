"""Interval models of random systems on boxes of different sizes (R-0096, item 4)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import ddma
from ddma import core

INPUTS = core.FinitePointPartition([[-0.3], [0.2]])
X = core.Box([-2.0, -2.0], [2.0, 2.0])
SAFE = core.Box([-1.0, -1.0], [1.0, 1.0])


def _system(law=None, clip_to=None, disturbed=True):
    extra = {"E": [[1.0], [0.5]], "disturbance": core.Box([-0.05], [0.05])} if disturbed else {}
    nominal = core.LinearSystem(
        [[0.8, 0.2], [-0.1, 0.7]], [[1.0], [0.0]], X, core.FiniteSet(INPUTS.points), **extra
    )
    law = core.GaussianNoise(std=[0.3, 0.2]) if law is None else law
    return core.StochasticSystem.from_nominal(nominal, law, clip_to=clip_to)


def _root(n):
    return ddma.RectangularPartition.uniform(X.lo, X.hi, [n, n])


def _random_split(P, seed, rounds):
    """``P`` after some rounds of cutting a few random cells along random axes."""
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        cells = rng.choice(P.n_cells, 3, replace=False)
        P = P.split(cells, axes=[[0], [1], [0, 1]][rng.integers(3)])
    return P


def _dense(A):
    """Lower and upper bounds as arrays (pairs, states)."""
    m = A.abstract.model
    ptr, idx, lower, upper = m.table()
    row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    out = np.zeros((2, ptr.size - 1, m.n_states))
    out[0][row, idx], out[1][row, idx] = lower, upper
    return out


def _same_model(A, B):
    """Equal up to rounding: a matrix product can differ in the last digit with the number of
    rows computed at once."""
    a, b = _dense(A), _dense(B)
    return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=2e-15)


@pytest.fixture(scope="module")
def split():
    P = _random_split(core.AdaptiveBoxPartition(_root(4)), 0, 6)
    return P, core.interval_abstraction(_system(), P, INPUTS)


def test_without_a_split_it_is_the_grid_model():
    grid = core.interval_abstraction(_system(), _root(5), INPUTS)
    same = core.interval_abstraction(_system(), core.AdaptiveBoxPartition(_root(5)), INPUTS)
    assert _same_model(grid, same)


def test_every_cell_split_is_the_finer_grid():
    # the same cells in another order: all entries and all results agree
    P = core.AdaptiveBoxPartition(_root(4))
    P = P.split(np.arange(P.n_cells))
    fine = _root(8)
    A = core.interval_abstraction(_system(), P, INPUTS)
    B = core.interval_abstraction(_system(), fine, INPUTS)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    to = np.append(fine.index_of(0.5 * (lo + hi)), fine.n_cells)
    pairs = (to[:, None] * 2 + np.arange(2)).ravel()
    for a, b in zip(_dense(A), _dense(B)):
        np.testing.assert_allclose(a, b[pairs][:, to], atol=1e-15)
    a, b = (core.probability_bounds(M, 6, safe=SAFE) for M in (A, B))
    np.testing.assert_allclose(a.lower, b.lower[to], atol=1e-13)
    np.testing.assert_allclose(a.upper, b.upper[to], atol=1e-13)


def test_bounds_of_unequal_cells_hold_at_points(split):
    # landing probabilities at random points of every cell, computed one box at a time
    P, A = split
    system, rng = A.concrete, np.random.default_rng(1)
    lower, upper = _dense(A)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    boxes = [core.Box(a, b) for a, b in zip(lo, hi)]
    for q in range(P.n_cells):
        x = lo[q] + (hi[q] - lo[q]) * rng.random(2)
        for p, u in enumerate(INPUTS.points):
            w = rng.uniform(-0.05, 0.05, 1)
            law = system.landing_probability(x, u, boxes, w)
            law = np.append(law, 1 - system.landing_probability(x, u, X, w))
            assert law.sum() == pytest.approx(1)
            assert np.all(lower[2 * q + p] <= law + 1e-12)
            assert np.all(law <= upper[2 * q + p] + 1e-12)
    assert not core.check_relation(A, rng=rng).refuted


def test_a_wrong_split_model_is_refuted(split):
    P, A = split
    quiet = core.interval_abstraction(_system(disturbed=False), P, INPUTS)
    system = core.FiniteStochasticSystem(quiet.abstract.model, output_space=core.IndexSet(
        P.n_cells + 1))  # fmt: skip
    g = core.Guarantee(core.RelationHolds(A.relation), sources=(core.Citation("x"),))
    wrong = core.Abstraction(A.concrete, system, A.relation, (g,), core.Method("test"))
    assert core.check_relation(wrong, rng=np.random.default_rng(0)).refuted


def test_the_bounds_and_the_controller_hold_in_simulation(split):
    P, A = split
    b = core.probability_bounds(A, 4, safe=SAFE)
    rng, x0, n = np.random.default_rng(2), np.array([0.1, -0.1]), 1500
    low, high = b.at(x0)
    good = 0
    for _ in range(n):
        xs, _ = b.controller.closed_loop(x0, rng, lambda t, x, u: [0.05])
        good += len(xs) == 5 and bool(np.all(SAFE.contains(xs)))
    k_lo, k_hi = core.system.noise.clopper_pearson(good, n, 1e-6)
    assert 0 < low <= k_hi and k_lo <= high < 1


@pytest.mark.parametrize("chunk", [2_000_000, 97])
@pytest.mark.parametrize("clipped", [False, True])
def test_copied_rows_give_the_same_model(chunk, clipped):
    system = _system(clip_to=X if clipped else None)  # clipping puts atoms on the boundary
    P = core.AdaptiveBoxPartition(_root(4))
    A = core.interval_abstraction(system, P, INPUTS)
    for seed in range(4):
        P = _random_split(P, seed, 1)
        A = core.interval_abstraction(system, P, INPUTS, previous=A, chunk=chunk)
    assert _same_model(A, core.interval_abstraction(system, P, INPUTS))
    # back to fewer cells, and from a grid
    coarse = core.AdaptiveBoxPartition(_root(4))
    C = core.interval_abstraction(system, coarse, INPUTS, previous=A)
    G = core.interval_abstraction(system, _root(4), INPUTS, previous=A)
    fresh = core.interval_abstraction(system, _root(4), INPUTS)
    assert _same_model(C, fresh) and _same_model(G, fresh)
    # nothing to compute at all
    assert _same_model(core.interval_abstraction(system, P, INPUTS, previous=A), A)


def test_copied_rows_only_compute_what_changed(monkeypatch):
    system = _system()
    P = core.AdaptiveBoxPartition(_root(6))
    A = core.interval_abstraction(system, P, INPUTS)
    asked, real = [], core.StochasticSystem.landing_range

    def count(self, x_lo, x_hi, u_lo, u_hi, targets, beta=None):
        asked.append(len(x_lo) * len(targets[0]))
        return real(self, x_lo, x_hi, u_lo, u_hi, targets, beta)

    monkeypatch.setattr(core.StochasticSystem, "landing_range", count)
    Q = P.split(7)  # one cell becomes four
    core.interval_abstraction(system, Q, INPUTS, previous=A)
    K, new = Q.n_cells, 4
    # lower and upper, two inputs: new rows in full, new columns of the 35 old rows
    assert sum(asked) == 2 * 2 * (new * (K + 1) + (K - new) * new)


def test_copied_rows_with_disabled_inputs():
    system, P = _system(), core.AdaptiveBoxPartition(_root(4))
    rng = np.random.default_rng(3)
    A = core.interval_abstraction(system, P, INPUTS, enabled=rng.random((16, 2)) < 0.6)
    Q = P.split([2, 9])
    enabled = rng.random((Q.n_cells, 2)) < 0.6
    enabled[0] = False  # a cell without any input
    B = core.interval_abstraction(system, Q, INPUTS, enabled=enabled, previous=A)
    assert _same_model(B, core.interval_abstraction(system, Q, INPUTS, enabled=enabled))
    assert np.array_equal(B.abstract.model.enabled_mask[:-1], enabled)


def test_what_previous_refuses(split):
    P, A = split
    system = A.concrete
    with pytest.raises(TypeError, match="interval_abstraction"):
        core.interval_abstraction(system, P, INPUTS, previous="model")
    chain = core.markov_abstraction(_system(disturbed=False), P, INPUTS)
    with pytest.raises(TypeError, match="interval_abstraction"):
        core.interval_abstraction(system, P, INPUTS, previous=chain)
    with pytest.raises(ValueError, match="another system"):
        core.interval_abstraction(_system(disturbed=False), P, INPUTS, previous=A)
    wider = dataclasses.replace(system, disturbance=core.Box([-0.5], [0.5]))
    with pytest.raises(ValueError, match="another system"):
        core.interval_abstraction(wider, P, INPUTS, previous=A)
    noisy = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.5]], [[1.0]], core.Box([-1.0], [1.0]), core.FiniteSet([[0.0]])),
        core.GaussianNoise(std=[1.0]),
        scale=[0.1],
    )
    with pytest.raises(ValueError, match="read-only"):  # a copied model cannot become stale
        noisy.dynamics.scale[0] = 3.0
    with pytest.raises(ValueError, match="other inputs"):
        core.interval_abstraction(system, P, core.FinitePointPartition([[0.2]]), previous=A)
    other = ddma.RectangularPartition.uniform([-1, -2], [2, 2], [3, 4])
    with pytest.raises(ValueError, match="another box"):
        core.interval_abstraction(system, other, INPUTS, previous=A)


def test_noise_from_samples():
    # cells chosen without the samples are fine; copying from an earlier result is refused
    law = core.SampledNoise(np.random.default_rng(4).normal(0, [0.3, 0.2], (4000, 2)))
    system, P = _system(law), core.AdaptiveBoxPartition(_root(2)).split(1)
    A = core.interval_abstraction(system, P, INPUTS, alpha=0.01)
    assert A.guarantees[0].confidence == pytest.approx(0.99)
    with pytest.raises(ValueError, match="depend on the samples"):
        core.interval_abstraction(system, P, INPUTS, alpha=0.01, previous=A)


def test_a_split_can_lower_the_bound_of_another_cell():
    # x+ = x / 2 + 1.5 + noise. From [-2, 0) the mean lies in [0.5, 1.5], and the bad cell is
    # [0, 2). Whole: at most P(|Z| <= 1). Halves: at most P(|Z| <= 1/2) each, not at the same state
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.5]], [[1.0]], core.Box([-8.0], [8.0]), core.FiniteSet([[1.5]])),
        core.GaussianNoise(std=[1.0]),
    )
    U = core.FinitePointPartition([[1.5]])
    P = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-8.0], [8.0], 8))
    bad = P.index_of([[1.0]])
    Q = P.split(bad)
    A = core.interval_abstraction(system, P, U)
    B = core.interval_abstraction(system, Q, U, previous=A)

    def bound(M, partition):
        lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
        safe = np.append((hi <= 0) | (lo >= 2), False)
        return core.probability_bounds(M, 1, safe=safe).at([-1.0])

    one, half = (np.diff(core.system.noise.Normal1D().mass(-np.inf, np.array([-r, r])))[0]
                 for r in (1.0, 0.5))  # fmt: skip
    assert bound(A, P)[0] == pytest.approx(1 - one, abs=1e-6)
    assert bound(B, Q)[0] == pytest.approx(1 - 2 * half, abs=1e-6)
    assert bound(B, Q)[0] < bound(A, P)[0] - 0.08
    assert bound(A, P)[0] <= 1 - one + 1e-9 <= bound(A, P)[1]  # the true value at x = -1


def test_upper_numbers_combine_only_for_the_same_inputs():
    # with one input enabled the upper number is about that input; the other one does better
    U = core.FinitePointPartition([[-0.6], [0.6]])
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[1.0]], [[1.0]], core.Box([-2.0], [2.0]), core.FiniteSet(U.points)),
        core.GaussianNoise(std=[0.1]),
    )
    P = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-2.0], [2.0], 16))
    one = np.tile([True, False], (P.n_cells, 1))
    A = core.interval_abstraction(system, P, U, enabled=one)
    B = core.interval_abstraction(system, P.split(5), U, previous=A)
    a, b = (core.probability_bounds(M, 1, safe=core.Box([-1.0], [1.0])) for M in (A, B))
    assert a.at([-0.5])[1] < b.at([-0.5])[0]
    assert "every controller" not in a.guarantee.claim.conditions
    assert "every controller" in b.guarantee.claim.conditions


def test_other_functions_accept_split_cells(split):
    P, _ = split
    system = _system(disturbed=False)
    chain = core.markov_abstraction(system, P, INPUTS)
    sets = core.interval_abstraction(system, P, INPUTS)
    assert not core.check_relation(chain, rng=np.random.default_rng(5)).refuted
    a, b = (core.probability_bounds(M, 3, safe=SAFE) for M in (chain, sets))
    assert np.all(a.lower <= b.upper + 1e-12) and np.all(b.lower <= a.upper + 1e-12)
    assert core.density_slope(system, P, np.random.default_rng(6), 50, u=[0.2]) > 0
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    error, _ = core.lipschitz_error(P, 2, np.ones(P.n_cells))
    assert error == pytest.approx(2 * np.linalg.norm(hi - lo, axis=1).max() * 16)


def test_partitions_that_are_refused():
    with pytest.raises(TypeError, match="exactly boxes"):
        core.interval_abstraction(_system(), INPUTS, INPUTS)

    class Hole(core.AdaptiveBoxPartition):
        """Says it has one cell less than it needs to fill its box."""

        @property
        def n_cells(self):
            return super().n_cells - 1

    with pytest.raises(ValueError, match="do not fill"):
        core.interval_abstraction(_system(), Hole(_root(3)), INPUTS)


def test_goals_without_a_time_limit_on_split_cells(split):
    # the same cells in another order as a full grid: the same numbers, and more time helps
    P = core.AdaptiveBoxPartition(_root(4))
    P, fine = P.split(np.arange(P.n_cells)), _root(8)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    to = fine.index_of(0.5 * (lo + hi))
    target, avoid = core.Box([-0.5, -0.5], [0.5, 0.5]), core.Box([-2.0, 1.0], [2.0, 2.0])
    a, b = (
        core.probability_bounds(
            core.interval_abstraction(_system(), X_q, INPUTS), None, target=target, avoid=avoid
        )
        for X_q in (P, fine)
    )
    np.testing.assert_allclose(a.lower[:-1], b.lower[to], atol=1e-6)
    np.testing.assert_allclose(a.upper[:-1], b.upper[to], atol=1e-6)
    short = core.probability_bounds(split[1], 3, target=target, avoid=avoid)
    ever = core.probability_bounds(split[1], None, target=target, avoid=avoid)
    assert np.all(ever.lower >= short.lower - 1e-6) and ever.lower.max() > 0.3
