"""Chains of distances through a grid model: real system, grid model, smaller finite model
(core part 15; ``R-0340``)."""

import numpy as np
import pytest

from ddma import core
from ddma.core.finite_model.rectangular import RectangularPartition

ENDS = "the abstraction reaches a state without an enabled input or without an output"


def shown(P, points, upper=None, name="M"):
    """A finite model that shows ``points`` (NaN: nothing); ``upper``: ranges of probabilities."""
    if upper is None:
        model = core.MarkovTransitions.from_dense(P)
    else:
        model = core.IntervalTransitions.from_dense(P, upper)
    Y = np.asarray(points, float).reshape(len(P), -1)
    line = core.Box([-np.inf] * Y.shape[1], [np.inf] * Y.shape[1])
    return core.FiniteStochasticSystem(
        model, output_space=line, output_map=core.PointOutput(Y), name=name
    )


def room(slope=0.5, std=1.0, n=1):
    line, one = core.Box([-np.inf] * n, [np.inf] * n), core.Box([0.0], [0.0])
    quiet = core.LinearSystem(slope * np.eye(n), np.zeros((n, 1)), line, one)
    return core.StochasticSystem.from_nominal(quiet, core.GaussianNoise(std=[std] * n))


def grid_model(system, cells, half=6.0, build=core.markov_abstraction):
    n = system.n_x
    X = RectangularPartition.uniform([-half] * n, [half] * n, [cells] * n)
    return build(system, X, core.FinitePointPartition([[0.0]]))


def merged(model, size):
    """The grid model with ``size`` neighbouring cells made one, and the outside."""
    y = model.output_map.points[:-1, 0]
    group = np.append(np.arange(y.size) // size, y.size // size)
    n = group[-1] + 1
    rows = np.array([np.bincount(group, model.model.row(q), n) for q in range(y.size)])
    P = np.zeros((n, 1, n))
    for g in range(n - 1):
        P[g, 0] = rows[group[:-1] == g].mean(axis=0)
    return shown(P, [*y.reshape(-1, size).mean(axis=1), np.nan], name="small")


def test_by_hand():
    """Cells [18, 20) and [20, 22) with centres 19 and 21; each step the grid is left with 1 %.
    The small model always shows 20."""
    grid = shown([[[0.5, 0.49, 0.01]], [[0.49, 0.5, 0.01]], [[1 / 3] * 3]], [19, 21, np.nan])
    small = shown([[[1.0]]], [20])
    d = core.random_distance(grid, small, "inf", 2, core.GapAbove(1.0), start=(0, 0))
    assert d.values[0, 0] == pytest.approx(1 - 0.99**2)
    assert d.until == "" and d.between.counts_ends
    stop = core.random_distance(
        grid, small, "inf", 2, core.GapAbove(1.0), start=(0, 0), ends="stop"
    )
    assert stop.values[0, 0] == pytest.approx(0.0) and "one of the two" in stop.until
    # the average gap has no value for a run that left the grid
    with pytest.raises(ValueError, match="ends='stop'"):
        core.random_distance(grid, small, "inf", 2, core.LargestGap(), start=(0, 0))
    average = core.random_distance(grid, small, "inf", 2, start=(0, 0), ends="stop")
    assert average.values[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ends='stop'"):
        core.gap_chances(grid, small, "inf", 2, (0, 0), shared=True)
    assert average.guarantee(0, 0).results == ("R-0242", "R-0340")


def test_an_end_of_the_model_stops_the_count():
    """Both models leave with 1 %: drawn together they leave at once. A real end alone counts."""
    leave = [[[0.99, 0.01]], [[0.0, 1.0]]]
    grid, small, stays = (shown(P, y) for P, y in (
        (leave, [0, np.nan]), (leave, [0, np.nan]), ([[[1.0]]], [0])))  # fmt: skip
    d = core.random_distance(grid, small, "inf", 5, core.GapAbove(0.0), start=(0, 0))
    assert d.values[0, 0] == pytest.approx(0.0, abs=1e-12) and d.until == ENDS
    d = core.random_distance(grid, stays, "inf", 5, core.GapAbove(0.0), start=(0, 0))
    assert d.values[0, 0] == pytest.approx(1 - 0.99**5)
    d = core.random_distance(stays, small, "inf", 5, core.GapAbove(0.0), start=(0, 0))
    assert d.values[0, 0] == pytest.approx(0.0, abs=1e-12) and d.until == ENDS
    # a state without an enabled input ends the run too, one step later: its output still counts
    stuck = shown([[[0.99, 0.01]], [[0.0, 0.0]]], [0, 0])
    d = core.random_distance(stuck, stays, "inf", 5, core.GapAbove(0.0), start=(0, 0))
    assert d.values[0, 0] == pytest.approx(1 - 0.99**4) and d.values.shape == (2, 1)
    # a model is at distance 0 from itself, also when its runs end
    for steps in (1, 3):
        d = core.random_distance(stuck, stuck, "inf", steps, core.GapAbove(0.0))
        assert np.diag(d.values) == pytest.approx([0.0, 0.0], abs=1e-12)


def test_room_grid_model_small_model():
    real = room()
    d1 = core.relation_distance(grid_model(real, 24), 4, points="inf")
    middle, delta = d1.claim.between.abstract, d1.depends_on[0].claim.relation.precision.delta
    assert d1.claim.cost.epsilon == pytest.approx(0.25)
    assert d1.claim.value == pytest.approx(1 - (1 - delta) ** 4) and d1.claim.until == ENDS
    assert "R-0340" in d1.results and d1.status == "new_unproven"
    small = merged(middle, 4)
    d2 = core.random_distance(middle, small, "inf", 4, core.GapAbove(1.0), start=(12, 3))
    g = core.chain_distances(d1, d2.guarantee(12, 3))
    assert g.claim.value == pytest.approx(d1.claim.value + d2.values[12, 3])
    assert g.claim.cost.epsilon == pytest.approx(1.25)
    assert g.claim.until == ENDS  # of the small model only: leaving the grid is in the number
    assert g.claim.between.abstract is small and not g.claim.between.counts_ends
    c = core.carry_probability(
        g, core.Goal("safety", horizon=4), 0.95, harder_by=1.3, model_end_fails=True, real_end=0
    )
    assert c.claim.probability == pytest.approx(max(0.0, 0.95 - g.claim.value))
    # tables of chances: the cell size is added to every size
    table = core.gap_chances(middle, small, "inf", 4, (12, 3), [0.4, 1.0])
    t = core.chain_distances(d1, table).claim
    assert t.epsilons == pytest.approx((0.65, 1.25)) and t.at(1.25) == pytest.approx(g.claim.value)
    # with ends="stop" the chain says where each step ends
    stop = core.random_distance(
        middle, small, "inf", 4, core.GapAbove(1.0), start=(12, 3), ends="stop"
    )
    until = core.chain_distances(d1, stop.guarantee(12, 3)).claim.until
    assert ENDS in until and "one of the two" in until
    # one more step on the left: a pair of rooms, and the same result for either order
    pair = core.GaussianPair(room(std=1.05), real, 4).distance(core.GapAbove(0.5))
    whole = core.chain_distances(pair, d1, d2.guarantee(12, 3))
    other = core.chain_distances(pair, g)
    assert whole.claim.value == pytest.approx(pair.claim.value + g.claim.value)
    assert (whole.claim.until, whole.claim.value) == (other.claim.until, other.claim.value)


def test_grid_model_with_ranges():
    """The middle model allows many laws; the second step holds for all of them."""
    a = grid_model(room(0.1, 0.05), 5, 2.5, core.interval_abstraction)
    d1 = core.relation_distance(a, 2, points="inf")
    assert d1.claim.value == 0.0 and d1.claim.cost.epsilon == pytest.approx(0.5)
    middle, still = d1.claim.between.abstract, shown([[[1.0]]], [0])
    d2 = core.random_distance(middle, still, "inf", 2, core.GapAbove(0.0), start=(2, 0))
    g = core.chain_distances(d1, d2.guarantee(2, 0))
    # from |x| <= 0.5 the next state is above 0.5 in absolute value with at most P(z > 9)
    assert g.claim.value <= 1e-12 and g.claim.until == ""
    assert d2.guarantee(2, 0).results == ("R-0242", "R-0244", "R-0340")
    from_far = core.random_distance(middle, still, "inf", 2, core.GapAbove(1.0), start=(0, 0))
    assert from_far.values[0, 0] == 1.0  # the start is 2 away


@pytest.mark.parametrize("seed", range(12))
def test_chain_against_the_exact_distance(seed):
    """A real chain on 8 points in 3 cells and outside; its interval model on the cells; a random
    small model. The chance that the real one is ever too far away or outside, computed directly,
    is never above the chain."""
    rng = np.random.default_rng(seed)
    x = np.array([0.1, 0.5, 0.9, 1.2, 1.9, 2.0, 2.7, 5.0])
    cell = np.array([0, 0, 0, 1, 1, 2, 2, 3])
    P = rng.dirichlet(np.full(8, 0.4), 8) * [*[1.0] * 7, 0.2]
    P /= P.sum(axis=1, keepdims=True)
    to = np.stack([P[:, cell == q].sum(axis=1) for q in range(4)], axis=1)
    lo = np.array([to[cell == q].min(axis=0) for q in range(3)] + [np.zeros(4)])
    hi = np.array([to[cell == q].max(axis=0) for q in range(3)] + [np.ones(4)])
    grid = shown(lo[:, None], [0.5, 1.5, 2.5, np.nan], hi[:, None])
    S = rng.dirichlet(np.ones(3), 3)[:, None]
    S[2, 0] = [0, 0, 1]
    ya = [0.6, 2.1, np.nan]
    small = shown(S, ya)
    for eps in (0.0, 0.5, 1.0):
        second = core.random_distance(grid, small, "inf", 2, core.GapAbove(eps))
        gap = np.abs(x[:, None] - np.array(ya))
        gap[cell == 3], gap[:, 2] = np.inf, 0.0
        real = core.MarkovTransitions.from_dense(P[:, None])
        exact = core.random_distance(
            real, small.model, gap, 2, core.GapAbove(eps + 0.5 + 1e-9)
        ).values
        assert np.all(exact[:, :2] <= second.values[cell][:, :2] + 1e-7)


def test_size_of_a_cell():
    quad = core.QuadraticNorm([[1.0, 0.9], [0.9, 1.0]])
    a = grid_model(room(n=2), 4, 2.0)
    for metric, r in (("inf", 0.5), (2, 0.5 * np.sqrt(2)), (1, 1.0), (quad, 0.5 * np.sqrt(3.8))):
        d = core.relation_distance(a, 1, points=metric)
        assert d.claim.cost.epsilon == pytest.approx(r)
        middle = d.claim.between.abstract
        x = np.random.default_rng(0).uniform(-2, 2, (200, 2))
        y = middle.output(a.relation.witness.abstract_state(x))
        assert np.all(core.metric(metric).distance(x, y) <= r + 1e-12)
    # cells of different sizes: the largest one counts
    X = RectangularPartition.uniform([-2], [2], [4])
    b = core.markov_abstraction(
        room(), core.AdaptiveBoxPartition(X).split([0]), core.FinitePointPartition([[0.0]])
    )
    assert core.relation_distance(b, 1, points="inf").claim.cost.epsilon == pytest.approx(0.5)


def test_refusals():
    a = grid_model(room(), 6)
    d1 = core.relation_distance(a, 2, points="inf")
    middle = d1.claim.between.abstract
    still = shown([[[1.0]]], [0])
    with pytest.raises(ValueError, match="numbers of its states"):
        core.random_distance(a.abstract, still, "inf", 2)
    with pytest.raises(TypeError, match="not a table"):
        core.random_distance(middle, still, np.zeros((7, 1)), 2)
    with pytest.raises(TypeError, match="two bare models"):
        core.random_distance(middle, still.model, "inf", 2)
    with pytest.raises(ValueError, match="'count' or 'stop'"):
        core.random_distance(middle, still, "inf", 2, ends="no")
    with pytest.raises(ValueError, match="do not end early"):
        core.random_distance(middle, still, "inf", 2, core.GapAbove(1), both_ways=True)
    with pytest.raises(ValueError, match="comes from a norm"):
        core.relation_distance(a, 2, points="discrete")
    # the numbers of the cells and their centres are different outputs
    d2 = core.random_distance(middle, still, "inf", 2, core.GapAbove(1), start=(3, 0))
    with pytest.raises(core.ChainError):
        core.chain_distances(core.relation_distance(a, 2), d2.guarantee(3, 0))
    # another norm in the second step
    other = core.random_distance(middle, still, 2, 2, core.GapAbove(1), start=(3, 0))
    with pytest.raises(core.ChainError, match="different ways"):
        core.chain_distances(d1, other.guarantee(3, 0))
    # two models that never end can change places
    both = core.random_distance(still, still, "inf", 2, core.GapAbove(0), both_ways=True)
    assert both.values[0, 0] == 0.0


def _split_runs():
    """The real system goes to 0 or 1000, the middle one to 0 or outside, the model shows 0."""
    P = [[[0.0, 0.5, 0.5]], [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]]]
    return shown(P, [0, 0, 1000]), shown(P, [0, 0, np.nan]), shown([[[1.0]]], [0])


def test_counted_ends_give_no_average():
    """The middle run ends with 50 %; the real gap is then 1000, which no average may hide."""
    real, middle, still = _split_runs()
    d2 = core.random_distance(middle, still, "inf", 1, core.GapAbove(0), start=(0, 0))
    d2 = d2.guarantee(0, 0)
    assert d2.claim.value == pytest.approx(0.5)
    for cost in (core.LargestGap(), core.SumOfGaps()):
        with pytest.raises(ValueError, match="no gap for it"):
            core.convert_distance(d2, cost, largest=1.0)
    # ends counted in the first step stay in the number, whatever the second step does
    stop = core.random_distance(still, still, "inf", 1, core.GapAbove(0), start=(0, 0), ends="stop")
    g = core.chain_distances(d2, stop.guarantee(0, 0))
    assert g.claim.value == pytest.approx(0.5)
    with pytest.raises(ValueError, match="no gap for it"):
        core.convert_distance(g, core.LargestGap(), largest=1.0)
    shared = core.GapChances((0.0,), (0.5,), 1, True, between=d2.claim.between)
    with pytest.raises(ValueError, match="no gap for it"):
        shared.average_bound(1.0)

    class Above(core.LargestGap):
        """An average that knows how to go on with a chance."""

        def then(self, other):
            return self

    d1 = core.random_distance(real, middle, "inf", 1, Above(), start=(0, 0)).guarantee(0, 0)
    assert d1.claim.value == pytest.approx(0.0) and d1.claim.until == ENDS
    with pytest.raises(core.ChainError, match="no early end"):
        core.chain_distances(d1, d2)


def test_the_last_output_of_the_model_counts():
    """The model goes to a state with the output 0 and no input: at step 1 its goal may be met,
    so the real system, which is at 100, must count. Later steps do not count."""
    real = shown([[[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]], [0, 100, 200])
    model = shown([[[0.0, 1.0]], [[0.0, 0.0]]], [0, 0])
    for steps, eps, value in ((1, 50, 1.0), (1, 150, 0.0), (3, 150, 0.0)):
        d = core.random_distance(real, model, "inf", steps, core.GapAbove(eps), start=(0, 0))
        assert d.values.shape == (3, 2) and d.until == ENDS
        assert d.values[0, 0] == pytest.approx(value)
    with pytest.raises(ValueError, match="start"):
        core.random_distance(real, model, "inf", 1, core.GapAbove(1), start=(0, 2))
    nothing = core.FunctionMetric(lambda a, b: np.full(len(np.atleast_2d(a)), np.nan))
    with pytest.raises(ValueError, match="table of numbers"):
        core.random_distance(real, real, nothing, 1, core.GapAbove(0))
    with pytest.raises(ValueError, match="infinite"):
        core.random_distance(real, shown([[[1.0]]], [np.inf]), "inf", 1)
