"""Distances along a chain of random systems (R-0244): examples by hand, the exact distance between
the ends on random models, simulation of the controller, and what is refused."""

import itertools

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.core import IntervalTransitions, MarkovTransitions, SetValuedTransitions
from ddma.methods.approximate_bisimulation import LevelSetWitness
from ddma.methods.hierarchical_control import LinearInterface

ON_OFF = core.output_gaps([0.0, 1.0], [0.0, 1.0])


def fan(p):  # 0 runs, 1 broken
    return MarkovTransitions.from_dense([[[1 - p, p]], [[0.5, 0.5]]])


def fan_between(lo, hi):
    return IntervalTransitions.from_dense(
        [[[1 - hi, lo]], [[0.5, 0.5]]], [[[1 - lo, hi]], [[0.5, 0.5]]]
    )


def step(real, model, N=1, cost=None, gap=ON_OFF, start=(0, 0)):
    cost = core.Mismatch() if cost is None else cost
    return core.random_distance(real, model, gap, N, cost, start=start).guarantee(*start)


# ------------------------------------------------------------------ by hand


def test_three_fans():
    """1.2 %, 1.0 % and 0 %: after one step 0.2 % + 1.0 % = 1.2 %, which is exact."""
    real, middle, never = fan(0.012), fan(0.010), fan(0.0)
    d1, d2 = step(real, middle), step(middle, never)
    g = core.chain_distances(d1, d2)
    assert (d1.claim.value, d2.claim.value) == pytest.approx((0.002, 0.010))
    assert g.claim.value == pytest.approx(0.012)
    assert g.claim.value == pytest.approx(step(real, never).claim.value)
    assert g.claim.cost == core.Mismatch() and g.claim.lower == 0.0
    assert np.array_equal(g.claim.between.gap, [[0, 1], [1, 0]])
    assert g.claim.between.concrete == (real,) and g.claim.between.abstract is never
    assert g.status == "new_unproven" and g.depends_on == (d1, d2)
    # 60 steps: 11.1 % + 45.3 %, against 51.5 % directly
    long = core.chain_distances(step(real, middle, 60), step(middle, never, 60))
    assert long.claim.value == pytest.approx(0.564, abs=1e-3)
    assert step(real, never, 60).claim.value == pytest.approx(1 - 0.988**60)


def test_middle_model_with_a_range_of_probabilities():
    """The middle model allows 0 to 5 %. Both steps look perfect if the second one takes a fan with
    0 % for it, but the real fan breaks with 3 %."""
    real, ranges, never = fan(0.03), fan_between(0.0, 0.05), fan(0.0)
    d1 = step(real, ranges)
    assert d1.claim.value == pytest.approx(0.0)
    assert step(fan(0.0), never).claim.value == pytest.approx(0.0)
    with pytest.raises(core.ChainError, match="class"):
        core.chain_distances(d1, step(fan(0.0), never))
    d2 = step(ranges, never)  # the worst law of the range
    assert d2.claim.value == pytest.approx(0.05) and "R-0244" in d2.results
    g = core.chain_distances(d1, d2)
    assert g.claim.value == pytest.approx(0.05) and step(real, never).claim.value <= 0.05


def test_rooms_with_gaussian_noise():
    line, no_input = core.Box([-np.inf], [np.inf]), core.Box([], [])
    quiet = core.LinearSystem(A=[[0.9]], state_space=line, input_space=no_input)
    room, model, small = (
        core.StochasticSystem.from_nominal(quiet, core.GaussianNoise(std=s))
        for s in (0.25, 0.20, 0.15)
    )
    p1, p2 = core.GaussianPair(room, model, 60), core.GaussianPair(model, small, 50)
    d = [p.distance(core.GapAbove(0.4)) for p in (p1, p2)]
    g = core.chain_distances(*d)
    assert g.claim.cost == core.GapAbove(0.8, core.Distance("inf")) and g.claim.horizon == 50
    assert g.claim.value == d[0].claim.value + d[1].claim.value
    assert core.GaussianPair(room, small, 50).chance(0.8) < g.claim.value < 0.0263
    for cost in (core.LargestGap(), core.SumOfGaps()):
        a, b = p1.distance(cost), p2.distance(cost)
        c = core.chain_distances(a, b).claim
        assert c.value == a.claim.value + b.claim.value and c.cost == cost
    # a table finds the best split; both tables hold for one way, so the chain's does
    sizes = np.linspace(0, 1, 21)
    table = core.chain_distances(p1.chances(sizes), p2.chances(sizes)).claim
    assert table.shared and table.at(0.8 + 1e-9) <= g.claim.value
    assert table.average_bound(10.0) >= p1.average_largest()
    goal = core.Goal("safety", horizon=50)
    h = core.carry_probability(g, goal, 0.999, harder_by=0.8)
    assert h.claim.probability == pytest.approx(0.999 - g.claim.value)
    # the same system written down with another noise law is another record
    twin = core.StochasticSystem.from_nominal(quiet, core.GaussianNoise(std=0.2))
    with pytest.raises(core.ChainError, match="noise"):
        core.chain_distances(d[0], core.GaussianPair(twin, small, 60).distance())
    with pytest.raises(core.ChainError, match="starts"):
        other = core.GaussianPair(model, small, 60, start=([1.0], [1.0]))
        core.chain_distances(d[0], other.distance(core.GapAbove(0.4)))
    with pytest.raises(core.ChainError, match="differ"):  # wrong order
        core.chain_distances(d[1], d[0])
    euclid = core.GaussianPair(model, small, 60, norm="2").distance(core.GapAbove(0.4))
    with pytest.raises(core.ChainError, match="different ways"):
        core.chain_distances(d[0], euclid)


# ------------------------------------------------------------------ against the exact number


def models(rng, kind, n, m):
    P = rng.dirichlet(np.ones(n) * 0.7, (n, m))
    if kind == "exact":
        return MarkovTransitions.from_dense(P)
    if kind == "intervals":
        return IntervalTransitions.from_dense(np.maximum(P - 0.15, 0), np.minimum(P + 0.15, 1))
    return SetValuedTransitions.from_clusters(
        [[[(0.6, [rng.integers(n)]), (0.4, rng.choice(n, 2, replace=False))] for _ in range(m)]
         for _ in range(n)]
    )  # fmt: skip


@pytest.mark.parametrize("kind", ["exact", "list", "intervals", "clusters"])
def test_the_sum_bounds_the_distance_between_the_ends(kind):
    rng = np.random.default_rng(3)
    slack = []
    for _ in range(8):
        real = [models(rng, "exact", 3, 2) for _ in range(2)]
        if kind == "list":  # one law of the middle system as the model, all as the real system
            middle = [models(rng, "exact", 3, 2) for _ in range(2)]
            as_model = middle[1]
        else:
            middle = as_model = models(rng, kind, 3, 2)
        last = models(rng, rng.choice(["exact", "intervals"]), 2, 2)
        y = [rng.integers(0, 4, n).astype(float) for n in (3, 3, 2)]
        g1, g2, g = (core.output_gaps(y[i], y[j]) for i, j in ((0, 1), (1, 2), (0, 2)))
        costs = [(core.GapAbove(1.0), core.GapAbove(1.0), core.GapAbove(2.0))]
        costs += [(c, c, c) for c in (core.LargestGap(), core.SumOfGaps())]
        for c1, c2, c in costs:
            a = core.random_distance(real, as_model, g1, 2, c1)
            b = core.random_distance(middle, last, g2, 2, c2)
            direct = core.random_distance(real, last, g, 2, c).values
            for s in itertools.product(range(3), range(3), range(2)):
                chained = core.chain_distances(a.guarantee(s[0], s[1]), b.guarantee(s[1], s[2]))
                assert np.all(chained.claim.between.gap >= g)
                slack.append(chained.claim.value - direct[s[0], s[2]])
    assert min(slack) > -1e-9


@pytest.mark.parametrize("kind", ["intervals", "clusters"])
def test_the_worst_law_is_a_vertex(kind):
    """Random laws from the set never give more than the set as a whole."""
    rng = np.random.default_rng(5)
    n, gap = 4, np.abs(np.subtract.outer(np.arange(4.0), np.arange(4.0)))
    for _ in range(5):
        real, model = models(rng, kind, n, 1), models(rng, "exact", n, 1)
        worst = core.random_distance(real, model, gap, 1).values
        seen = np.zeros_like(worst)
        for _ in range(60):
            P = np.zeros((n, n))
            for x in range(n):
                if kind == "intervals":
                    P[x] = _inside(rng, real, x)
                else:
                    ptr, mass, mptr, states = real.table()
                    for c in range(ptr[x], ptr[x + 1]):
                        q = states[mptr[c] : mptr[c + 1]]
                        P[x, q] += mass[c] * rng.dirichlet(np.ones(q.size) * 0.3)
            picked = MarkovTransitions.from_dense(P[:, None])
            seen = np.maximum(seen, core.random_distance(picked, model, gap, 1).values)
        assert np.all(seen <= worst + 1e-6) and np.max(seen - worst) > -0.05


def _inside(rng, real, x):
    ptr, idx, lo, hi = real.table()
    at = slice(ptr[x], ptr[x + 1])
    p, room = lo[at].copy(), 1 - lo[at].sum()
    for j in rng.permutation(p.size):  # fill in a random order
        add = min(room, hi[at][j] - lo[at][j])
        p[j], room = p[j] + add, room - add
    return np.bincount(idx[at], p, real.n_states)


def test_bounds_that_miss_the_sum_1_by_rounding():
    """Such rows are accepted by the model; their laws must not get lost (distance 0 for 0.5)."""
    never = fan(0.0)
    for lo, hi in (([0.3, 0.3], [0.5, 0.5 - 5e-10]), ([0.5, 0.5 + 5e-10], [0.6, 0.6])):
        real = IntervalTransitions.from_dense([[lo], [[0.5, 0.5]]], [[hi], [[0.5, 0.5]]])
        assert step(real, never).claim.value == pytest.approx(0.5, abs=1e-8)


def test_sums_of_limits_are_rounded_up():
    """0.2 + 0.7 is 0.8999... in floating point, below the true gap 0.9."""
    stay = MarkovTransitions.from_dense([[[1.0]]])
    d1 = step(stay, stay, cost=core.GapAbove(0.2), gap=core.output_gaps([0.0], [0.2]))
    d2 = step(stay, stay, cost=core.GapAbove(0.7), gap=core.output_gaps([0.2], [0.9]))
    c = core.chain_distances(d1, d2).claim
    assert c.value == 0.0 and c.cost.epsilon >= 0.9 and c.between.gap[0, 0] >= 0.9


def test_certificate_must_be_about_the_sets_of_the_pair():
    line = core.Box([-np.inf], [np.inf])

    def pair_of(limit):
        inputs = core.Box([-limit], [limit])
        real = core.LinearSystem([[0.5]], [[1.0]], line, inputs)
        return real, core.LinearSystem([[0.5]], [[0.0]], line, inputs)

    V = core.Quadratic([[1.0, -1.0], [-1.0, 1.0]])
    cert = core.check_certificate(core.SystemPair(*pair_of(0.01)), V, core.Decrease(0.5, 0.001))
    small, large = (
        core.GaussianPair(
            *(core.StochasticSystem.from_nominal(s, core.GaussianNoise(std=0.1)) for s in p), 5
        )
        for p in (pair_of(0.01), pair_of(100.0))
    )
    d = core.certificate_chance(cert, small, 0.5, 5)
    assert d.claim.between.concrete is small.concrete
    with pytest.raises(ValueError, match="input set"):
        core.certificate_chance(cert, large, 0.5, 5)


def test_too_many_vertices_are_refused():
    n = 14
    wide = IntervalTransitions.from_dense(np.zeros((n, 1, n)), np.ones((n, 1, n)) * 0.2)
    with pytest.raises(ValueError, match="too many"):
        core.random_distance(wide, wide, np.zeros((n, n)), 1)
    big = SetValuedTransitions.from_clusters([[[(0.1, range(n))] * 10]] * n)
    with pytest.raises(ValueError, match="too many"):
        core.random_distance(big, wide, np.zeros((n, n)), 1)


# ------------------------------------------------------------------ rules


def test_tables_of_chances():
    real, middle, last = fan(0.3), fan(0.2), fan(0.0)
    y = np.array([0.0, 1.0])
    g1, g2 = core.output_gaps(y, y), core.output_gaps(y, 2 * y)
    t1 = core.gap_chances(real, middle, g1, 1, (0, 0))
    t2 = core.gap_chances(middle, last, g2, 1, (0, 0))
    assert t1.claim.chances == pytest.approx((0.1, 0.0))
    assert t2.claim.epsilons == (0.0, 1.0, 2.0) and t2.claim.chances == pytest.approx((0.2, 0, 0))
    c = core.chain_distances(t1, t2).claim
    assert c.epsilons == (0.0, 1.0, 2.0) and c.chances == pytest.approx((0.3, 0.1, 0.0))
    assert not c.shared
    # one number and a table
    one = step(middle, last, gap=g2, cost=core.GapAbove(1.0))
    c = core.chain_distances(t1, one).claim
    assert c.epsilons == (1.0, 2.0) and c.chances == pytest.approx((0.1, 0.0))
    with pytest.raises(core.ChainError, match="average"):
        core.chain_distances(t1, step(middle, last, gap=g2, cost=core.LargestGap()))


def test_directions_and_longer_chains():
    fans = [fan(p) for p in (0.04, 0.03, 0.02, 0.0)]
    both = [
        core.random_distance(a, b, ON_OFF, 3, core.Mismatch(), both_ways=True).guarantee(0, 0)
        for a, b in itertools.pairwise(fans)
    ]
    g = core.chain_distances(*both)
    assert g.claim.direction == "both_ways" and g.claim.cost == core.Mismatch()
    assert g.claim.value == pytest.approx(sum(d.claim.value for d in both))
    direct = core.random_distance(fans[0], fans[-1], ON_OFF, 3, core.Mismatch(), both_ways=True)
    assert direct.values[0, 0] <= g.claim.value + 1e-9
    one = step(fans[2], fans[3], 3, core.Mismatch())
    assert core.chain_distances(both[0], both[1], one).claim.direction == "one_way"
    assert g.claim.value <= 1 and core.chain_distances(*[step(fan(1.0), fan(1.0))] * 2)


def test_relations_in_a_chain():
    """A relation read as a distance is one step of a chain, with its end and its starts."""
    line = core.LinearSystem([[0.9]], [[1.0]], core.Box([-10], [10]), core.Box([-1], [1]))
    room, model = (
        core.StochasticSystem.from_nominal(line, core.GaussianNoise(std=[s])) for s in (0.5, 0.4)
    )
    relation = core.Relation(
        "stochastic_simulation_function",
        left="abstract",
        output_match=core.Distance(norm="inf"),
        precision=core.Precision(0.3, 0.1),
        witness=LevelSetWitness(lambda x, z: 0.0, 1.0),
        interface=core.SameInput(),
    )
    leaves = core.Assumption("inside_the_sets", "counted until X is left", certified=False)
    source = core.Citation("lavaei2019compositional", "Thm. 3.6")
    holds = core.Guarantee(core.RelationHolds(relation), assumptions=(leaves,), sources=(source,))
    a = core.Abstraction(model, model, relation, (holds,), core.Method("test"))
    d = core.relation_distance(a, 5)
    assert d.claim.between.concrete is model and d.claim.between.start == (None, None)
    pair = core.GaussianPair(room, model, 5).distance(core.GapAbove(0.4))
    g = core.chain_distances(pair, d)
    assert g.claim.value == pytest.approx(min(1.0, pair.claim.value + 0.1))
    assert g.claim.cost.epsilon == pytest.approx(0.7)
    assert g.claim.until == "between the middle system and the model: X is left"
    assert "link through one state" in g.note
    with pytest.raises(ValueError, match="in a chain"):
        core.carry_probability(g, core.Goal("safety", horizon=5), 0.9, harder_by=1.0)
    # the grid methods compare the numbers of the cells: another output, another record
    cells = core.markov_abstraction(room, _grid(), core.FinitePointPartition([[0.0]]))
    with pytest.raises(core.ChainError, match="output_map"):
        core.chain_distances(
            core.GaussianPair(room, room, 5).distance(core.GapAbove(0.1)),
            core.relation_distance(cells, 5),
        )
    ranges = core.interval_abstraction(room, _grid(), core.FinitePointPartition([[0.0]]))
    fake = core.Guarantee(
        core.RandomDistance(
            core.Mismatch(), 5, 0.0, between=core.ComparedSystems(ranges.abstract, room)
        )
    )
    with pytest.raises(core.ChainError, match="several laws"):
        core.chain_distances(core.relation_distance(ranges, 5), fake)


def _grid():
    return RectangularPartition.uniform([-3], [3], [40])


def test_own_costs():
    class Last:
        """The gap at the last step."""

        def tracker(self, gap):
            levels, at = np.unique(gap, return_inverse=True)
            at = at.reshape(gap.shape)
            return core.CostTracker(at, np.stack([at] * levels.size), levels)

        def to_dict(self):
            return {"type": "last"}

    class Adds(Last):
        def then(self, other):
            assert isinstance(other, Adds)
            return self

    fans = fan(0.3), fan(0.2), fan(0.0)
    with pytest.raises(core.ChainError, match="then"):
        core.chain_distances(step(*fans[:2], 2, Last()), step(*fans[1:], 2, Last()))
    d1, d2 = step(*fans[:2], 2, Adds()), step(*fans[1:], 2, Adds())
    g = core.chain_distances(d1, d2)
    assert g.claim.value >= step(fans[0], fans[2], 2, Adds()).claim.value - 1e-9
    with pytest.raises(core.ChainError, match="same number of steps"):
        core.chain_distances(d1, step(*fans[1:], 3, Adds()))


def test_refusals():
    d = step(fan(0.1), fan(0.1))
    with pytest.raises(TypeError, match="two"):
        core.chain_distances(d)
    with pytest.raises(TypeError, match="claim"):
        core.chain_distances(d, 0.1)
    unknown = core.Guarantee(core.RandomDistance(core.LargestGap(), 1, 0.1))
    with pytest.raises(core.ChainError, match="which two systems"):
        core.chain_distances(d, unknown)
    with pytest.raises(core.ChainError, match="convert_distance"):
        core.chain_distances(d, step(fan(0.1), fan(0.1), cost=core.LargestGap()))
    outputs = core.ComparedSystems(d.claim.between.abstract, None, gap=core.Distance().metric)
    mixed = core.Guarantee(core.RandomDistance(core.Mismatch(), 1, 0.1, between=outputs))
    with pytest.raises(core.ChainError, match="table"):
        core.chain_distances(d, mixed)


# ------------------------------------------------------------------ conversions


def test_conversions_on_random_models():
    rng = np.random.default_rng(11)
    for _ in range(10):
        a, b = (models(rng, "exact", 3, 1) for _ in range(2))
        gap = core.output_gaps(rng.uniform(0, 2, 3), rng.uniform(0, 2, 3))
        N, eps, big = 3, 0.7, float(gap.max())
        exact = {
            c: step(a, b, N, c, gap)
            for c in (core.GapAbove(eps), core.LargestGap(), core.SumOfGaps(), core.GapAbove(1.5))
        }
        for old, new in itertools.permutations(exact, 2):
            if old == core.GapAbove(1.5) and new == core.GapAbove(eps):
                continue
            g = core.convert_distance(exact[old], new, largest=big)
            assert g.claim.value >= exact[new].claim.value - 1e-9
            assert g.claim.lower == 0.0 and g.claim.horizon == N


def test_conversions_by_hand():
    d = step(fan(0.3), fan(0.2), 1, core.LargestGap())
    assert d.claim.value == pytest.approx(0.1)
    c = core.convert_distance(d, core.GapAbove(0.5)).claim
    assert c.value == pytest.approx(0.2)  # true 0.1
    chance = step(fan(0.3), fan(0.2), 1, core.GapAbove(0.5))
    c = core.convert_distance(chance, core.LargestGap(), largest=1.0).claim
    assert c.value == pytest.approx(0.5 + 0.5 * 0.1)
    c = core.convert_distance(d, core.SumOfGaps()).claim
    assert c.value == pytest.approx(0.2)
    with pytest.raises(ValueError, match="largest"):
        core.convert_distance(chance, core.LargestGap())
    with pytest.raises(ValueError, match="says nothing"):
        core.convert_distance(chance, core.GapAbove(0.1))
    with pytest.raises(ValueError, match="> 0"):
        core.convert_distance(d, core.GapAbove(0.0))
    with pytest.raises(TypeError, match="differ"):
        core.convert_distance(d, core.Mismatch())
    with pytest.raises(ValueError, match="too small"):
        core.convert_distance(chance, core.LargestGap(), largest=0.5)
    bare = core.Guarantee(core.RandomDistance(core.GapAbove(0.5), 1, 0.1))
    assert core.convert_distance(bare, core.LargestGap(), largest=1.0).conditional()

    class Squares(core.SumOfGaps):
        """Counts something else."""

    with pytest.raises(core.ChainError, match="then"):
        core.chain_distances(*[step(fan(0.1), fan(0.1), cost=Squares())] * 2)
    with pytest.raises(ValueError, match="finite"):
        core.convert_distance(chance, core.LargestGap(), largest=np.inf)


# ------------------------------------------------------------------ the controller


def _controlled(limit=np.inf):
    """A plant with two states and a disturbance, a model with two states, one with one state."""
    plane, line = core.Box([-np.inf] * 2, [np.inf] * 2), core.Box([-np.inf], [np.inf])
    A, B = np.array([[0.8, 0.1], [0.0, 0.5]]), np.array([[1.0], [0.2]])
    free, small = core.Box([-limit], [limit]), core.Box([-0.3], [0.3])
    plant = core.LinearSystem(
        A, B, plane, free, E=[[0.02], [0.0]], disturbance=core.Box([-1], [1]), C=[[1.0, 0.0]]
    )
    middle = core.LinearSystem(A, B, plane, core.Box([-0.6], [0.6]), C=[[1.0, 0.0]])
    last = core.LinearSystem([[0.8]], [[1.0]], line, small)
    noisy = [
        core.StochasticSystem.from_nominal(s, core.GaussianNoise(std=std))
        for s, std in ((plant, [0.10, 0.05]), (middle, [0.08, 0.05]), (last, [0.07]))
    ]
    K = np.array([[-0.3, 0.0]])
    P = np.array([[1.0], [0.4]])
    first = LinearInterface(R=np.eye(1), Q=np.zeros((1, 2)), K=K, P=np.eye(2))
    second = LinearInterface(R=np.eye(1), Q=np.array([[-0.04]]), K=K, P=P)
    N = 12
    return (
        core.GaussianPair(noisy[0], noisy[1], N, interface=first),
        core.GaussianPair(noisy[1], noisy[2], N, interface=second),
    ), noisy


def _simulate(pairs, plant, rng, policy, w):
    run = core.ChainedRun(pairs, policy, rng)
    s = plant.dynamics.nominal.__self__
    x, gaps = np.zeros(2), [0.0]
    std = np.array([0.10, 0.05])
    for _ in range(run.horizon):
        u = run.input(x)
        x = s.step(x, u, np.array([w])) + std * rng.standard_normal(2)
        model = run.observe(x, [w])
        gaps.append(abs(x[0] - model[0]))
    return run, np.array(gaps)


def test_chained_controller_against_simulation():
    pairs, noisy = _controlled()
    rng = np.random.default_rng(2)
    eps = (0.35, 0.35)
    g = core.chain_distances(*(p.distance(core.GapAbove(e)) for p, e in zip(pairs, eps)))
    average = core.chain_distances(*(p.distance() for p in pairs)).claim.value
    out, last = [], []
    for k in range(1500):
        run, gaps = _simulate(
            pairs, noisy[0], rng, lambda t, x: [0.3 * np.sign(np.sin(t))], 1.0 if k % 2 else -1.0
        )
        if not run.left_inputs:
            out.append(gaps.max())
        last.append(run.model_state[0])
    out = np.array(out)
    assert len(out) > 1000 and 0.0 < g.claim.value < 0.9
    assert np.mean(out > sum(eps)) <= g.claim.value + 0.02
    assert np.mean(out) <= average + 0.02
    # the last model really moves by its own law under its own controller
    m, v = 0.0, 0.0
    for t in range(12):
        m, v = 0.8 * m + 0.3 * np.sign(np.sin(t)), 0.64 * v + 0.07**2
    assert np.mean(last) == pytest.approx(m, abs=0.015)
    assert np.std(last) == pytest.approx(np.sqrt(v), rel=0.08)


def test_chained_controller_rules():
    pairs, noisy = _controlled()
    rng = np.random.default_rng(0)
    with pytest.raises(core.ChainError):
        core.ChainedRun(pairs[::-1], lambda t, x: [0.0], rng)
    with pytest.raises(TypeError):
        core.ChainedRun((), lambda t, x: [0.0], rng)
    run, _ = _simulate(pairs, noisy[0], rng, lambda t, x: [0.0], 0.0)
    with pytest.raises(RuntimeError, match="12 steps"):
        run.input(np.zeros(2))
    # an answer of the middle system outside its input set: the run goes on, the claim is void
    run = core.ChainedRun(pairs, lambda t, x: [0.3], rng)
    run._runs[1].model_state = np.array([-9.0])  # far from its partner
    u = run.input(np.zeros(2))
    assert run.left_inputs and abs(u) == pytest.approx([0.6])
    run.observe(np.zeros(2), [0.0])
    tight, _ = _controlled(limit=0.5)
    ends = core.chain_distances(*(p.distance() for p in tight)).claim.until
    assert ends.startswith("between the real and the middle system: the answer leaves")
