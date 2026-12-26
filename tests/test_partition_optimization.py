"""Optimised rectangular partitions (Makdesi and Zamani, CCTA 2026)."""

import itertools

import numpy as np
import pytest

from ddma import PartitionedSimulatingMap, RectangularPartition
from ddma import comparison as cmp
from ddma.methods.partition_optimization import (
    _coordinate_problem,
    optimal_cuts,
    optimize_partition,
    partition_volume,
)

SIGNS = np.array([[1, 1, 1], [1, -1, 0]])


def _data(seed=0, K=60):
    """Two outputs in three coordinates, one decreasing in the second and free of the third."""
    rng = np.random.default_rng(seed)
    Z = rng.random((K, 3))
    f = np.stack([Z @ [1.0, 2.0, 0.5], Z[:, 0] ** 2 - Z[:, 1]], axis=1)
    return Z, f + rng.uniform(-0.05, 0.05, f.shape)


def _volume_by_definition(Z, R, edges, w, signs, cap, weights):
    """Eq. (8) cell by cell from the definition of the map's bounds (eqs. (3), (4), (7))."""
    total = 0.0
    for q in itertools.product(*[range(len(e) - 1) for e in edges]):
        lo = np.array([e[i] for e, i in zip(edges, q)])
        hi = np.array([e[i + 1] for e, i in zip(edges, q)])
        for i, s in enumerate(signs):
            top = np.where(s > 0, hi, lo)  # the corner where output i is largest
            low = np.where(s > 0, lo, hi)
            above = np.all((s * (Z - top) >= 0) | (s == 0), axis=1)
            below = np.all((s * (Z - low) <= 0) | (s == 0), axis=1)
            u = min([cap[1][i], *(R[above, i] + 2 * w)])
            v = max([cap[0][i], *(R[below, i] - 2 * w)])
            u, v = max(u, cap[0][i]), min(v, cap[1][i])
            total += weights[i] * np.prod(hi - lo) * (u - v)
    return total


def _random_problem(rng, K):
    x = np.sort(rng.random(K))
    return x, np.sort(rng.random(K)) + 0.1, np.sort(rng.random(K)) - 1.0


@pytest.mark.parametrize("seed", range(4))
def test_optimal_cuts_against_all_partitions(seed):
    x, right, left = _random_problem(np.random.default_rng(seed), 10)
    for cells in (1, 2, 4, 9):
        best = min(
            sum((x[b] - x[a]) * (right[b] - left[a]) for a, b in itertools.pairwise((0, *c, 9)))
            for c in itertools.combinations(range(1, 9), cells - 1)
        )
        for method in ("divide", "full"):
            cost, index, _ = optimal_cuts(x, right, left, cells, method)
            assert cost == pytest.approx(best, rel=1e-12)
            assert index[0] == 0 and index[-1] == 9 and np.all(np.diff(index) > 0)
            assert len(index) == cells + 1
            parts = (x[index[1:]] - x[index[:-1]]) * (right[index[1:]] - left[index[:-1]])
            assert parts.sum() == pytest.approx(cost, rel=1e-12)


def test_divide_and_conquer_is_exact_and_cheaper():
    # Lemma 1; also with ties: steps in the bounds, as real data give
    rng = np.random.default_rng(3)
    x, right, left = _random_problem(rng, 400)
    for r, v in ((right, left), (np.round(right, 1), np.round(left, 1))):
        full, _, n_full = optimal_cuts(x, r, v, 12, "full")
        fast, _, n_fast = optimal_cuts(x, r, v, 12, "divide")
        assert fast == pytest.approx(full, rel=1e-12)
        assert n_fast < n_full / 10


def test_optimal_cuts_refuses_what_lemma_1_does_not_cover():
    x = np.arange(4.0)
    up, down = np.arange(4.0) + 5, np.arange(4.0)[::-1]
    with pytest.raises(ValueError, match="non-decreasing"):
        optimal_cuts(x, down, x, 2)
    with pytest.raises(ValueError, match="non-decreasing"):
        optimal_cuts(x, up, down, 2)
    with pytest.raises(ValueError, match="finite"):
        optimal_cuts(x, np.array([1, 2, 3, np.inf]), x, 2)
    with pytest.raises(ValueError, match="strictly increasing"):
        optimal_cuts(np.zeros(4), up, x, 2)
    for cells in (0, 4):
        with pytest.raises(ValueError, match="cells"):
            optimal_cuts(x, up, x, cells)
    with pytest.raises(ValueError, match="method"):
        optimal_cuts(x, up, x, 2, "other")


@pytest.mark.parametrize(
    "cap",
    [
        None,
        (np.array([0.5, -0.8]), np.array([2.5, 0.6])),
        (np.array([1.4, -0.2]), np.array([1.6, -0.1])),  # narrower than the data
    ],
)
def test_volume_and_tube_sums_equal_the_definition(cap):
    Z, R = _data()
    w, weights = 0.05, np.array([1.0, 3.0])
    edges = [np.array([0, 0.4, 1.0]), np.array([0, 0.2, 0.5, 1.0]), np.array([0, 0.7, 1.0])]
    # cuts on data coordinates: closed or open sides matter there
    edges[0][1], edges[1] = Z[3, 0], np.sort([0, Z[5, 1], 0.5, 1.0])
    used = cap or ((R - 2 * w).min(axis=0), (R + 2 * w).max(axis=0))
    expected = _volume_by_definition(Z, R, edges, w, SIGNS, used, weights)
    P = RectangularPartition(edges)
    assert partition_volume(Z, R, P, -w, w, SIGNS, cap, weights) == pytest.approx(expected)
    upper, lower = np.clip(R + 2 * w, *used), np.clip(R - 2 * w, *used)
    for d in range(3):
        right, left = _coordinate_problem(
            Z, np.argsort(Z[:, d]), upper, lower, SIGNS, d, edges, edges[d], used, weights
        )
        assert np.diff(edges[d]) @ (right[1:] - left[:-1]) == pytest.approx(expected)


@pytest.mark.parametrize("start", ["uniform", "quantile"])
def test_alternating_minimisation(start):
    Z, R = _data(K=200)
    best = optimize_partition(Z, R, [3, 4, 2], 0, 1, -0.05, 0.05, SIGNS, start=start)
    assert best.partition.shape == (3, 4, 2)
    assert best.converged
    assert np.all(np.diff(best.history) <= 0) and best.volume == best.history[-1]
    assert best.volume < best.history[0]
    assert partition_volume(Z, R, best.partition, -0.05, 0.05, SIGNS) == pytest.approx(best.volume)
    # Prop. 2: the cuts are data coordinates
    for j, e in enumerate(best.partition.edges):
        assert np.all(np.isin(e[1:-1], Z[:, j])) and e[0] == 0 and e[-1] == 1


def test_each_coordinate_is_optimal_at_the_end():
    Z, R = _data(K=25)
    best = optimize_partition(Z, R, 2, 0, 1, -0.05, 0.05, SIGNS, tol=0.0, max_rounds=50)
    assert best.converged
    for j in range(3):
        for z in Z[:, j]:
            edges = [e.copy() for e in best.partition.edges]
            edges[j][1] = z
            other = partition_volume(Z, R, RectangularPartition(edges), -0.05, 0.05, SIGNS)
            assert best.volume <= other + 1e-12


def test_decreasing_map_is_the_mirror_image():
    Z, R = _data(K=150)
    up = optimize_partition(Z, R[:, 0], [3, 4, 2], 0, 1, -0.05, 0.05)
    mirrored = Z.copy()
    mirrored[:, 1] = 1 - Z[:, 1]
    down = optimize_partition(mirrored, R[:, 0], [3, 4, 2], 0, 1, -0.05, 0.05, [[1, -1, 1]])
    assert down.volume == pytest.approx(up.volume)
    assert np.allclose(1 - down.partition.edges[1][::-1], up.partition.edges[1])


def test_restarts_and_max_points():
    Z, R = _data(K=300)
    args = (Z, R, 4, 0, 1, -0.05, 0.05, SIGNS)
    one = optimize_partition(*args)
    many = optimize_partition(*args, restarts=4, seed=1)
    assert many.volume <= one.volume
    again = optimize_partition(*args, restarts=4, seed=1)
    assert many.partition.same_as(again.partition)
    few = optimize_partition(*args, max_points=30)
    assert np.all(np.diff(few.history) <= 0) and few.volume < few.history[0]
    assert partition_volume(Z, R, few.partition, -0.05, 0.05, SIGNS) == pytest.approx(few.volume)


def test_value_range_narrower_than_the_data():
    # bounds are cut from both sides: no negative side lengths, and the best cuts are found
    z = np.linspace(0, 1, 21)[:, None]
    cap = (0.45, 0.55)
    best = optimize_partition(z, z**3, 3, value_range=cap)
    volumes = [
        partition_volume(z, z**3, RectangularPartition([z[[0, a, b, 20], 0]]), value_range=cap)
        for a, b in itertools.combinations(range(1, 20), 2)
    ]
    assert min(volumes) > 0 and best.volume == pytest.approx(min(volumes))


def test_constant_output_without_noise():
    Z = np.random.default_rng(0).random((50, 2))
    R = np.stack([Z.sum(axis=1), np.zeros(50)], axis=1)
    best = optimize_partition(Z, R, 3, 0, 1)
    assert best.volume == pytest.approx(optimize_partition(Z, R[:, 0], 3, 0, 1).volume)


@pytest.mark.parametrize("seed", range(10))
def test_cuts_that_make_no_difference_stay(seed):
    Z = np.random.default_rng(seed).random((300, 2))
    best = optimize_partition(Z, Z[:, 0] ** 2, 5, 0, 1, -0.03, 0.03, [[1, 0]])
    assert np.array_equal(best.partition.edges[1], np.linspace(0, 1, 6))


def test_fewer_data_coordinates_than_cuts():
    Z = np.array([[0.25], [0.65], [0.65]])
    best = optimize_partition(Z, Z, 10, 0, 1)
    assert np.array_equal(best.partition.edges[0], [0, 0.25, 0.65, 1])
    assert optimize_partition(Z, Z, 1, 0, 1).partition.shape == (1,)


def test_model_on_the_optimised_partition_is_sound():
    Z, R = _data(K=500)
    best = optimize_partition(Z, R, 5, 0, 1, -0.05, 0.05, SIGNS)
    sigma = PartitionedSimulatingMap.from_data(Z, R, best.partition, -0.05, 0.05, SIGNS)
    z = np.random.default_rng(5).random((5000, 3))
    f = np.stack([z @ [1.0, 2.0, 0.5], z[:, 0] ** 2 - z[:, 1]], axis=1)
    assert np.all(sigma.contains(z, f - 0.05)) and np.all(sigma.contains(z, f + 0.05))


def test_bad_arguments():
    Z, R = _data()
    wrong_box = RectangularPartition.uniform([0] * 3, [2] * 3, 2)
    for kwargs, match in (
        ({"cells": 0}, "cells"),
        ({"cells": 2.5}, "cells"),
        ({"lo": 1, "hi": 0}, "box"),
        ({"start": "other"}, "start"),
        ({"start": wrong_box}, "start partition"),
        ({"max_rounds": 0}, "max_rounds"),
        ({"max_points": 0}, "max_points"),
        ({"value_range": (1, 0)}, "value_range"),
        ({"output_weights": [1, 0]}, "output_weights"),
    ):
        with pytest.raises(ValueError, match=match):
            optimize_partition(Z, R, **{"cells": 2, "lo": 0, "hi": 1, "signs": SIGNS, **kwargs})
    with pytest.raises(ValueError, match="data point"):
        optimize_partition(np.empty((0, 2)), np.empty((0, 1)), 2, 0, 1)


def test_comparison_entries():
    res = cmp.compare(
        ["scalar_map_tac", "thermal_two_zone"],
        [
            "ddma.partitioned_simulating_map",
            "ddma.optimized_partition.map",
            "ddma.symbolic.monotone",
            "ddma.optimized_partition.symbolic",
        ],
    )
    runs = {r.method: r for r in res.ok()}
    uniform, best = (
        runs["ddma.partitioned_simulating_map"],
        runs["ddma.optimized_partition.map"],
    )
    assert best.metrics["representation_size"] == uniform.metrics["representation_size"]
    assert best.metrics["mu"] < uniform.metrics["mu"] and best.metrics["soundness_rate"] == 1.0
    uniform, best = (
        runs["ddma.symbolic.monotone"],
        runs["ddma.optimized_partition.symbolic"],
    )
    assert best.metrics["n_abstract_states"] == uniform.metrics["n_abstract_states"]
    assert best.metrics["safe_set_fraction"] > uniform.metrics["safe_set_fraction"] + 0.1
    assert best.metrics["invariance_violation_rate_vertices"] == 0.0
    assert best.guarantee.claim == "specification_satisfied"
