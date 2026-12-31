"""Interval models per coordinate from transitions (ddma.methods.sampled_product, R-0144)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    IndependentNoise,
    StochasticSystem,
    Uniform1D,
    check_relation,
    probability_bounds,
)
from ddma.core.finite_model.partitions import FinitePointPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.sampled_product import TransitionCounts

pytest.importorskip("scipy")
A = np.array([[0.5, 0.2], [0.0, 0.5]])
X = RectangularPartition.uniform([-2, -2], [2, 2], [5, 4])
U = FinitePointPartition([[-0.5], [0.5]])
NOISE = 0.3


def system():
    plane = Box([-np.inf] * 2, [np.inf] * 2)
    f = DiscreteTimeSystem(lambda x, u, w=None: x @ A.T + 0.3 * u, plane, Box([-1], [1]))
    return StochasticSystem.from_nominal(f, IndependentNoise([Uniform1D(-NOISE, NOISE)] * 2))


def transitions(n, seed=0, spread=0.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.2, 2.2, (n, 2))
    u = U.points[rng.integers(0, 2, n)] + spread * rng.uniform(-1, 1, (n, 1))
    return x, u, x @ A.T + 0.3 * u + rng.uniform(-NOISE, NOISE, (n, 2))


def by_hand(x, u, y, product, slope, spread):
    """The counts of Alg. 2 of the source, one transition at a time."""
    K, shape = X.n_cells, X.shape
    ends = [np.append(e, np.nan) for e in X.edges]
    inside, meets = {}, {}
    for x_j, u_j, y_j in zip(x, u, y):
        if np.any(np.abs(x_j) > 2):
            continue
        q, a = int(X.index_of(x_j[None])[0]), int(np.argmin(np.abs(U.points[:, 0] - u_j)))
        lo, hi = (v[0] for v in X.cell_boxes([q]))
        d = np.maximum(x_j - lo, hi - x_j)
        r = slope * np.linalg.norm(d) if np.ndim(slope) == 1 else slope @ d
        r = r + spread * abs(u_j[0] - U.points[a, 0])
        slices = []
        for i in range(2):
            low, high = y_j[i] - r[i], y_j[i] + r[i]
            hit = [k for k in range(shape[i]) if low < ends[i][k + 1] and high >= ends[i][k]]
            out = low < -2 or high > 2
            slices.append((hit, out))
        if product == "factored":
            for i, (hit, out) in enumerate(slices):
                every = hit + [shape[i]] * bool(out)
                for k in every:
                    meets[i, q * 2 + a, k] = meets.get((i, q * 2 + a, k), 0) + 1
                if len(every) == 1:
                    inside[i, q * 2 + a, every[0]] = inside.get((i, q * 2 + a, every[0]), 0) + 1
        else:
            cells = [k * shape[1] + m for k in slices[0][0] for m in slices[1][0]]
            every = cells + [K] * bool(slices[0][1] or slices[1][1])
            for c in every:
                meets[q * 2 + a, c] = meets.get((q * 2 + a, c), 0) + 1
            if len(every) == 1:
                inside[q * 2 + a, every[0]] = inside.get((q * 2 + a, every[0]), 0) + 1
    return inside, meets


@pytest.mark.parametrize("product", ["factored", "intervals"])
@pytest.mark.parametrize("slope", [np.array([0.55, 0.5]), A])
def test_counts_and_bounds(product, slope):
    from scipy.stats import beta as law

    x, u, y = transitions(1500, spread=0.05)
    counts = TransitionCounts(X, U, slope, [0.3, 0.3], product=product)
    for part in np.array_split(np.arange(1500), 4):
        counts.add(x[part], u[part], y[part])
    inside, meets = by_hand(x, u, y, product, slope, 0.3)
    model, b = counts.model(0.05, unseen="each"), 0.05 / counts.n_bounds("each")
    n_slices = 21 if product == "intervals" else 6 + 5
    assert counts.n_bounds("each") == 2 * 40 * n_slices
    assert counts.total.sum() == np.all(np.abs(x) <= 2, axis=1).sum()
    for key, m in meets.items():
        n, k = counts.total[key[-2]], inside.get(key, 0)
        low = law.ppf(b, k, n - k + 1) if k else 0.0
        high = law.ppf(1 - b, m + 1, n - m) if m < n else 1.0
        if product == "factored":
            lower, upper = model.marginals[key[0]].dense([key[1]])[:2]
            lower, upper = lower[0, key[2]], upper[0, key[2]]
        else:
            V = np.eye(21)[key[1]]
            lower, upper = model.mean(V, False, [key[0]])[0], model.mean(V, True, [key[0]])[0]
            assert lower >= low - 1e-9 and upper <= high + 1e-9
            continue
        assert (lower, upper) == pytest.approx((low, high), abs=1e-9)


def test_compared_with_the_model_per_cell():
    """Much better to reach a set, up to twice the risk to leave the grid (two coordinates)."""
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [10, 10])
    safe, target = Box([-2, -2], [2, 2]), Box([-0.8, -0.8], [0.8, 0.8])
    data, reach, leave = transitions(300_000), {}, {}
    for product, unseen in (("factored", None), ("factored", "each"), ("intervals", None)):
        counts = TransitionCounts(grid, U, A, product=product)
        counts.add(*data)
        a = counts.abstraction(system(), 0.05, unseen=unseen)
        reach[product, unseen] = probability_bounds(a, 5, target=target, safe=safe).lower[:-1]
        leave[product, unseen] = 1 - probability_bounds(a, 5, safe=safe).lower[:-1].min()
    mine, each, cells = (r.min() for r in reach.values())
    assert mine > each + 0.05 > 0.3 and cells < 0.01
    mine, _, cells = leave.values()
    assert cells < mine < 2 * cells


def test_guarantee_holds():
    counts = TransitionCounts(X, U, A)
    for seed in range(10):
        counts.add(*transitions(100_000, seed))
    a = counts.abstraction(system(), 0.05)
    assert a.guarantees[0].confidence == 0.95
    points = np.random.default_rng(1).uniform(-2, 2, (12, 2))
    assert not check_relation(a, states=points).refuted
    safe = Box([-2, -2], [2, 2])
    mine = probability_bounds(a, 5, safe=safe)
    each = probability_bounds(counts.abstraction(system(), 0.05, unseen="each"), 5, safe=safe)
    # the extra bound costs a little of the confidence of the others
    assert mine.lower.max() > 0.9 and np.all(each.lower <= mine.lower + 1e-3)
    # simulated runs from the worst corner of a cell
    rng, x0 = np.random.default_rng(3), np.array([-1.9, 1.9])
    runs = [mine.controller.closed_loop(x0, rng)[0] for _ in range(400)]
    stay = np.mean([len(xs) == 6 and np.all(np.abs(xs) <= 2) for xs in runs])
    assert stay >= mine.at(x0)[0] - 0.05


def test_mass_outside_the_range_of_the_data():
    """The joint bound: over many data sets the next interval leaves the range with a probability
    above the bound no more often than promised."""
    rng, n, alpha = np.random.default_rng(0), 40, 0.2
    one = RectangularPartition.uniform([0.0], [1.0], [200])
    single = FinitePointPartition([[0.0]])
    wrong = 0
    for _ in range(150):
        counts = TransitionCounts(one, single, [0.0])
        y = rng.random((n, 1))
        counts.add(np.full((n, 1), 0.0), np.zeros((n, 1)), y)
        rows = counts.model(alpha).marginals[0]
        others = rows.dense([0])[2][0]
        wrong += others[:-1].sum() / 200 > rows.total[0]
    assert wrong / 150 <= alpha
    assert rows.total[0] == pytest.approx(2 * (1 - (alpha / counts.n_bounds() / 2) ** (1 / n)))


def test_unseen_and_wrong_arguments():
    counts = TransitionCounts(X, U, A).add(*transitions(50))
    empty = np.flatnonzero(counts.total == 0)
    model = counts.model(0.05)  # pairs without transitions: everything is possible
    V = np.random.default_rng(0).random(X.n_cells + 1)
    if empty.size:
        assert model.mean(V, False, empty[:1])[0] == V.min()
    with pytest.raises(ValueError, match="no confidence"):
        counts.abstraction(system(), 0.05, unseen="zero")
    with pytest.raises(ValueError, match="input_slope"):
        TransitionCounts(X, U, A).add([[0, 0]], [[0.1]], [[0, 0]])
    with pytest.raises(ValueError, match="alpha"):
        counts.model(0.0)
    with pytest.raises(ValueError, match="'joint' needs"):
        TransitionCounts(X, U, A, product="intervals").model(0.05, unseen="joint")
    with pytest.raises(ValueError, match="finite"):
        TransitionCounts(X, U, A).add([[0, 0]], [[0.5]], [[0, np.nan]])
