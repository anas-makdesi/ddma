"""Distance between random systems (core part 15; R-0242, R-0243): hand-calculated examples,
published examples, and an independent solver that knows nothing of notes and keeps whole runs."""

import numpy as np
import pytest
from scipy.optimize import linprog

from ddma import core
from ddma.core.finite_model.finite_stochastic import (
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
)

COSTS = {
    "above": lambda gaps: float(max(gaps) > 1.0),
    "largest": max,
    "sum": sum,
}
OURS = {"above": core.GapAbove(1.0), "largest": core.LargestGap(), "sum": core.SumOfGaps()}


def chain(rows, n=None):
    """A model without inputs from ``{state: {next: probability}}``; other states stay."""
    n = n or 1 + max(max(r, *t) for r, t in rows.items())
    P = np.eye(n)[:, None, :]
    for q, to in rows.items():
        P[q] = 0
        for r, p in to.items():
            P[q, 0, r] = p
    return MarkovTransitions.from_dense(P)


def value(concrete, abstract, gap, N, cost, c=0, a=0, **kw):
    r = core.random_distance(concrete, abstract, gap, N, cost, start=(c, a), **kw)
    assert r.error < 1e-9
    return r.values[c, a]


# ------------------------------------------------------------------ examples by hand

#: outputs 1 or 2 against 0 or 1, each with 50 %, starting from equal outputs
SPLIT = chain({0: {1: 0.5, 2: 0.5}})
ROOM, MODEL = [1.0, 1.0, 2.0], [1.0, 0.0, 1.0]


def test_average_is_not_the_sum_of_the_best_chances():
    gap = core.output_gaps(ROOM, MODEL)
    assert value(SPLIT, SPLIT, gap, 1, core.LargestGap()) == pytest.approx(1.0)
    assert value(SPLIT, SPLIT, gap, 1, core.GapAbove(0.5)) == pytest.approx(0.5)
    assert value(SPLIT, SPLIT, gap, 1, core.GapAbove(1.0)) == pytest.approx(0.0)
    best = core.gap_chances(SPLIT, SPLIT, gap, 1, (0, 0)).claim
    assert best.epsilons == (0.0, 1.0, 2.0)
    assert best.chances == pytest.approx((0.5, 0.0, 0.0))  # adds up to 0.5, half of the truth
    with pytest.raises(ValueError, match="too little"):
        best.average_bound(2.0)
    one = core.gap_chances(SPLIT, SPLIT, gap, 1, (0, 0), shared=True).claim
    assert one.average_bound(2.0) == pytest.approx(1.0)


def test_coin_shown_a_step_earlier():
    """Equal output probabilities, but A knows the coin after step 1: the distance is 1/2."""
    early = chain({0: {1: 0.5, 2: 0.5}, 1: {3: 1.0}, 2: {4: 1.0}})
    late = chain({0: {1: 1.0}, 1: {3: 0.5, 4: 0.5}, 2: {2: 1.0}})
    y = [0.0, 0.0, 0.0, 1.0, 2.0]
    gap = core.output_gaps(y, y)
    for cost in (core.Mismatch(), core.GapAbove(0.5), core.LargestGap()):
        assert value(early, late, gap, 2, cost) == pytest.approx(0.5)
        assert value(late, early, gap, 2, cost) == pytest.approx(0.5)


def test_one_way_and_both_ways():
    """The real heater can run at half power, the model's cannot."""

    def heater(*powers):
        n = 1 + len(powers)
        P = np.zeros((n, len(powers), n))
        for u in range(len(powers)):
            P[0, u, 1 + u] = 1.0
        P[np.arange(1, n), :, np.arange(1, n)] = 1.0
        return MarkovTransitions.from_dense(P), [0.0, *powers]

    real, y_c = heater(0.0, 0.5, 1.0)
    model, y_a = heater(0.0, 1.0)
    gap = core.output_gaps(y_c, y_a)
    assert value(real, model, gap, 1, core.LargestGap()) == 0.0
    r = core.random_distance(real, model, gap, 1, start=(0, 0), both_ways=True)
    assert r.values[0, 0] == pytest.approx(0.5)
    assert r.guarantee(0, 0).claim.direction == "both_ways"
    with pytest.raises(TypeError, match="both ways"):
        core.random_distance([real, real], model, gap, 1, both_ways=True)


def test_disturbance_is_the_worst_one_and_sets_of_laws_the_best_one():
    kind = chain({0: {1: 0.9, 2: 0.1}})
    rough = chain({0: {1: 0.6, 2: 0.4}})
    gap = core.output_gaps([0.0, 0, 1], [0.0, 0, 1])
    cost = core.Mismatch()
    assert value(kind, kind, gap, 1, cost) == pytest.approx(0.0)
    assert value([kind, rough], kind, gap, 1, cost) == pytest.approx(0.3)
    lo, hi = np.eye(3)[:, None, :].copy(), np.eye(3)[:, None, :].copy()
    lo[0, 0], hi[0, 0] = [0, 0.5, 0.0], [0, 1.0, 0.2]
    ranges = IntervalTransitions.from_dense(lo, hi)
    assert value(rough, ranges, gap, 1, cost) == pytest.approx(0.2)  # 0.4 against at most 0.2
    clusters = SetValuedTransitions.from_clusters(
        [[[(0.7, [1]), (0.3, [1, 2])]], [[(1.0, [1])]], [[(1.0, [2])]]]
    )
    assert value(rough, clusters, gap, 1, cost) == pytest.approx(0.1)
    assert value(kind, clusters, gap, 1, cost) == pytest.approx(0.0)


# ------------------------------------------------------------------ published examples


@pytest.mark.parametrize("eps, n", [(0.1, 3), (0.02, 8)])
def test_spork_2024_example_3_9(eps, n):
    """The per-step bound 1 - (1 - eps)^(n + 1) is met exactly (Spork et al. 2024, Fig. 4)."""
    G, F = n + 1, n + 2
    s = chain({i: {i + 1: 1.0} for i in range(n + 1)}, n + 3)
    t = chain({i: {i + 1: 1 - eps, F: eps} for i in range(n + 1)}, n + 3)
    gap = core.output_gaps(np.arange(n + 3.0), np.arange(n + 3.0))
    d = value(s, t, gap, n + 1, core.Mismatch())
    assert d == pytest.approx(1 - (1 - eps) ** (n + 1), abs=1e-12)
    # every way of running these two together is forced: the target G is missed with chance d
    assert t.reach_avoid_probability(np.arange(n + 3) == G, np.zeros(n + 3, bool), n + 1).lower[
        0
    ] == pytest.approx(1 - d)


@pytest.mark.parametrize("eps, N", [(0.1, 5), (0.01, 40)])
def test_spork_2024_example_3_10(eps, N):
    """States with an error eps per step whose long-run chances are 0, 1/2 and 1 (Fig. 5): over N
    steps the distance grows as 1 - (1 - eps)^N, or half of it when only one half drifts."""
    m = chain({0: {1: 0.5, 2: 0.5}, 2: {2: 1 - eps, 3: eps}}, 4)
    gap = core.output_gaps([0.0, 0, 0, 1], [0.0, 0, 0, 1])
    d = core.random_distance(m, m, gap, N, core.Mismatch()).values
    assert d[1, 2] == pytest.approx(1 - (1 - eps) ** N)
    assert d[1, 0] == pytest.approx(0.5 * (1 - (1 - eps) ** (N - 1)))
    related = gap == 0
    delta, _ = core.smallest_delta(m, m, related)
    assert delta == pytest.approx(eps)
    assert d[related].max() <= 1 - (1 - delta) ** N + 1e-12


def test_spork_2024_example_3_13():
    """The gap of the chances to reach g is eps / p = eps times the average number of steps."""
    p, eps = 0.4, 0.05
    s = chain({0: {0: 1 - p, 1: p / 2, 2: p / 2}})
    t = chain({0: {0: 1 - p, 1: p / 2 - eps, 2: p / 2 + eps}})
    gap = core.output_gaps([0.0, 1, 2], [0.0, 1, 2])
    d = value(s, t, gap, 80, core.Mismatch())
    assert d == pytest.approx(eps / p, abs=1e-9)


def test_zurek_2026_three_states_in_a_ring():
    """Zurek et al. 2026, Fig. 2: every action either stays or moves one state on with 50 %. If the
    worst player may change sides in each step the number of steps apart is infinite (Thm. 3.9);
    one way (their Sec. 4) it is finite. By hand: 4 when the answering system is one state behind,
    6 when it is two states behind."""
    P = np.zeros((3, 2, 3))
    for q in range(3):
        P[q, 0, q] = 1.0
        P[q, 1, [q, (q + 1) % 3]] = 0.5
    m = MarkovTransitions.from_dense(P)
    r = core.random_distance(m, m, 1.0 - np.eye(3), 60, core.SumOfGaps())
    behind = (np.arange(3)[None, :] - np.arange(3)[:, None]) % 3
    np.testing.assert_allclose(r.values, np.array([0.0, 4.0, 6.0])[behind], atol=1e-3)


# ------------------------------------------------------------------ an independent solver


def _laws_of(model, a, u):
    """Rows (A_eq, b_eq, A_ub, b_ub) on (gamma, extra) and the number of extra variables."""
    n, k = model.n_states, a * model.n_inputs + u
    if isinstance(model, MarkovTransitions):
        return np.eye(n), model.row(k), np.zeros((0, n)), np.zeros(0), 0
    if isinstance(model, IntervalTransitions):
        ptr, idx, lo, hi = model.table()
        low, high = np.zeros(n), np.zeros(n)
        low[idx[ptr[k] : ptr[k + 1]]] = lo[ptr[k] : ptr[k + 1]]
        high[idx[ptr[k] : ptr[k + 1]]] = hi[ptr[k] : ptr[k + 1]]
        return (
            np.zeros((0, n)),
            np.zeros(0),
            np.vstack([np.eye(n), -np.eye(n)]),
            np.r_[high, -low],
            0,
        )
    ptr, prob, mptr, members = model.table()
    cs = range(ptr[k], ptr[k + 1])
    size = sum(mptr[c + 1] - mptr[c] for c in cs)
    A, b, at = [np.hstack([np.eye(n), np.zeros((n, size))])], [np.zeros(n)], n
    for c in cs:
        row = np.zeros(n + size)
        for q in members[mptr[c] : mptr[c + 1]]:
            A[0][q, at] = -1.0
            row[at] = 1.0
            at += 1
        A.append(row[None])
        b.append([prob[c]])
    return np.vstack(A), np.concatenate(b), np.zeros((0, n + size)), np.zeros(0), size


def whole_runs(concretes, abstract, gap, N, cost, c, a, seen=()):
    """The definition of the distance, on whole runs, with the law of the abstraction as its own
    variable."""
    seen = (*seen, gap[c, a])
    if len(seen) == N + 1:
        return cost(seen)
    nc, na = gap.shape
    V = np.array([[whole_runs(concretes, abstract, gap, N, cost, i, j, seen) for j in range(na)]
                  for i in range(nc)])  # fmt: skip
    worst = -np.inf
    for u_a in np.flatnonzero(abstract.enabled_mask[a]):
        Eq, eq, Ub, ub, extra = _laws_of(abstract, a, u_a)
        best = np.inf
        for u in np.flatnonzero(concretes[0].enabled_mask[c]):
            value = -np.inf
            for model in concretes:
                rows = np.kron(np.eye(nc), np.ones(na))
                cols = np.kron(np.ones(nc), np.eye(na))
                A = np.block(
                    [
                        [rows, np.zeros((nc, na + extra))],
                        [cols, -np.eye(na), np.zeros((na, extra))],
                        [np.zeros((len(Eq), nc * na)), Eq],
                    ]
                )
                b = np.r_[model.row(c * model.n_inputs + u), np.zeros(na), eq]
                G = np.hstack([np.zeros((len(Ub), nc * na)), Ub])
                res = linprog(np.r_[V.ravel(), np.zeros(na + extra)], G, ub, A, b, method="highs")
                assert res.status == 0
                value = max(value, res.fun)
            best = min(best, value)
        worst = max(worst, best)
    return worst


def _random_abstraction(rng, kind, n, m):
    P = rng.dirichlet(np.ones(n) * 0.7, (n, m))
    if kind == "exact":
        return MarkovTransitions.from_dense(P)
    if kind == "intervals":
        return IntervalTransitions.from_dense(np.maximum(P - 0.1, 0), np.minimum(P + 0.1, 1))
    clusters = [
        [[(0.6, [rng.integers(n)]), (0.4, rng.choice(n, 2, replace=False))] for _ in range(m)]
        for _ in range(n)
    ]
    return SetValuedTransitions.from_clusters(clusters)


@pytest.mark.parametrize("kind", ["exact", "intervals", "clusters"])
@pytest.mark.parametrize("cost", list(COSTS))
def test_against_the_definition_on_whole_runs(kind, cost):
    rng = np.random.default_rng([ord(kind[0]), ord(cost[0])])
    for _ in range(3):
        concretes = [MarkovTransitions.from_dense(rng.dirichlet(np.ones(3), (3, 2))) for _ in "ab"]
        abstract = _random_abstraction(rng, kind, 2, 2)
        gap = rng.choice([0.0, 0.5, 1.0, 1.5, 3.0], (3, 2))
        want = whole_runs(concretes, abstract, gap, 2, COSTS[cost], 0, 1)
        assert value(concretes, abstract, gap, 2, OURS[cost], 0, 1) == pytest.approx(want, abs=1e-7)


def test_one_step_is_total_variation():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(5), 2)
    P, Q = np.eye(6)[:, None, :].copy(), np.eye(6)[:, None, :].copy()
    P[0, 0], Q[0, 0] = np.r_[0, p], np.r_[0, q]
    d = value(*map(MarkovTransitions.from_dense, (P, Q)), 1.0 - np.eye(6), 1, core.Mismatch())
    assert d == pytest.approx(0.5 * np.abs(p - q).sum())


# ------------------------------------------------------------------ relations between the numbers


def test_shared_chances_and_conversions():
    """R-0243 on random models: chance <= average / epsilon, and the chances of one way of running
    the systems together add up to at least the average, the best ones to at most it here."""
    rng = np.random.default_rng(4)
    y = np.array([0.0, 1.0, 2.5, 3.0])
    gap = core.output_gaps(y, y)
    for _ in range(6):
        A, B = (MarkovTransitions.from_dense(rng.dirichlet(np.ones(4), (4, 1))) for _ in "ab")
        mean = value(A, B, gap, 3, core.LargestGap())
        best = core.gap_chances(A, B, gap, 3, (0, 0)).claim
        one = core.gap_chances(A, B, gap, 3, (0, 0), shared=True).claim
        assert np.all(np.array(one.chances) >= np.array(best.chances) - 1e-9)
        for e, p in zip(best.epsilons, best.chances):
            assert e * p <= mean + 1e-9
        assert one.average_bound(3.0) == pytest.approx(mean)  # no inputs: exactly the average
        added = np.diff(best.epsilons) @ np.array(best.chances[:-1])
        assert added <= mean + 1e-9


def test_shared_chances_with_inputs_bound_the_average():
    rng = np.random.default_rng(5)
    y = np.array([0.0, 1.0, 2.5])
    gap = core.output_gaps(y, y)
    for _ in range(4):
        A, A2, B = (MarkovTransitions.from_dense(rng.dirichlet(np.ones(3), (3, 2))) for _ in "abc")
        mean = value([A, A2], B, gap, 2, core.LargestGap())
        one = core.gap_chances([A, A2], B, gap, 2, (0, 0), shared=True).claim
        assert one.average_bound(2.5) >= mean - 1e-9


def test_gap_chances_record():
    t = core.GapChances((0.2, 0.3, 0.5), (0.5, 0.6, 0.1), 60, shared=True)
    assert t.chances == (0.5, 0.5, 0.1)  # a chance never grows with the limit
    assert [t.at(e) for e in (0.1, 0.2, 0.45, 9.0)] == [1.0, 0.5, 0.5, 0.1]
    assert t.average_bound(1.0) == pytest.approx(0.2 + 0.1 * 0.5 + 0.2 * 0.5 + 0.5 * 0.1)
    assert t.average_bound(0.25) == pytest.approx(0.2 + 0.05 * 0.5)
    assert t.average_bound(0.1) == pytest.approx(0.1)
    for bad in (((0.2, 0.1), (0, 0)), ((0.1,), (2.0,)), ((), ())):
        with pytest.raises(ValueError):
            core.GapChances(*bad, 3)


# ------------------------------------------------------------------ the relations of ddma


def _room():
    f = core.LinearSystem([[0.9]], [[0.0]], core.Box([-3], [3]), core.Box([0], [1]))
    return core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[0.25]))


def test_error_per_step_becomes_one_for_the_whole_run():
    import ddma

    grid = ddma.RectangularPartition.uniform([-3], [3], [40])
    inputs = core.FinitePointPartition([[0.0]])
    a = core.markov_abstraction(_room(), grid, inputs)
    before = a.relation.to_dict()
    delta = a.relation.precision.delta
    assert 0 < delta < 1
    g = core.relation_distance(a, 5)
    assert g.claim.value == pytest.approx(1 - (1 - delta) ** 5)
    assert g.claim.cost == core.GapAbove(0.0, a.relation.output_match)
    assert "without an enabled input" in g.claim.until  # nothing is claimed outside the grid
    assert core.relation_distance(a, 0).claim.value == 0.0
    assert core.relation_distance(a, None).claim.value == 1.0
    assert a.relation.to_dict() == before  # nothing stored changes
    assert set(a.guarantees) <= set(g.chain())
    assert g.status == "new_unproven"

    exact = core.interval_abstraction(_room(), grid, inputs)
    g = core.relation_distance(exact, None)
    assert g.claim.value == 0.0 and isinstance(g.claim.cost, core.Mismatch)


def test_error_of_the_whole_run_stays_as_it_is():
    """Julius and Pappas 2009: delta is for the whole run already, in continuous time."""
    from ddma.methods.stochastic_bisimulation import stochastic_bisimulation

    pytest.importorskip("cvxpy")
    line, no_input = core.Box([-np.inf], [np.inf]), core.Box([], [])
    noisy, quiet = (
        core.LinearJumpDiffusion(A=[[-1.0]], F=[[[f]]], state_space=line, input_space=no_input)
        for f in (0.5, 0.4)
    )
    a = stochastic_bisimulation(noisy, quiet, ([1.0], [1.0])).as_abstraction(probability=0.25)
    g = core.relation_distance(a, None)
    assert g.claim.value == 0.25 and g.claim.horizon is None
    with pytest.raises(ValueError, match="continuous time"):
        core.relation_distance(a, 10)


def test_the_claim_says_when_a_run_ends_early_and_how_the_gap_is_measured():
    """A function that is known inside the state sets only says nothing once a system left them."""
    from ddma.core import (
        Abstraction,
        Assumption,
        Guarantee,
        LargestOutput,
        Precision,
        Relation,
        RelationHolds,
    )
    from ddma.methods.approximate_bisimulation import LevelSetWitness

    line = core.LinearSystem([[0.9]], [[1.0]], core.Box([-10], [10]), core.Box([-1], [1]))
    s = core.StochasticSystem.from_nominal(line, core.GaussianNoise(std=[0.5]))
    relation = Relation(
        "stochastic_simulation_function",
        left="abstract",
        output_match=core.Distance(norm="2"),
        precision=Precision(0.3, 0.1),
        witness=LevelSetWitness(lambda x, z: 0.0, 1.0),
        interface=core.SameInput(),
    )
    source = core.Citation("lavaei2019compositional", "Thm. 3.6")
    leaves = Assumption("inside_the_sets", "counted until X is left", certified=False)
    for assumptions, until in (((leaves,), "X is left"), ((), "")):
        gap = Guarantee(
            LargestOutput(0.3, 0.1, 5.0, "2-norm"), assumptions=assumptions, sources=(source,)
        )
        holds = Guarantee(
            RelationHolds(relation), depends_on=(gap,), sources=(source,), results=("R-0129",)
        )
        g = core.relation_distance(
            Abstraction(s, s, relation, (holds, gap), core.Method("test")), 5
        )
        assert g.claim.until == until == g.to_dict()["claim"]["until"]
        assert g.claim.cost.to_dict()["match"] == core.Distance(norm="2").to_dict()
        assert g.sources == (source,) and g.results == ("R-0129", "R-0243")
        with pytest.raises(ValueError, match="5 steps only"):
            core.relation_distance(
                Abstraction(s, s, relation, (holds, gap), core.Method("test")), 6
            )


def test_other_relations_are_refused():
    class Other:
        relation = core.Relation("simulation", "abstract", core.Equal())

    with pytest.raises(core.RelationError, match="no rule"):
        core.relation_distance(Other(), 3)


# ------------------------------------------------------------------ what is refused


def test_refusals():
    m = SPLIT
    gap = np.zeros((3, 3))
    with pytest.raises(ValueError, match="max_programs"):
        core.random_distance(m, m, gap, 5, max_programs=3)
    with pytest.raises(ValueError, match="shape"):
        core.random_distance(m, m, np.zeros((2, 3)), 1)
    with pytest.raises(ValueError, match="gap"):
        core.random_distance(m, m, gap - 1, 1)
    with pytest.raises(ValueError, match="finite"):
        core.random_distance(m, m, gap + np.inf, 1)
    with pytest.raises(ValueError, match="horizon"):
        core.random_distance(m, m, gap, 1.5)
    with pytest.raises(TypeError, match="exact probabilities"):
        core.random_distance(m.to_intervals()[0], m, gap, 1, both_ways=True)
    with pytest.raises(TypeError, match="a finite model"):
        core.random_distance([_room()], m, gap, 1)
    with pytest.raises(TypeError, match="missing"):
        core.random_distance([], m, gap, 1)
    with pytest.raises(ValueError, match="not asked for"):
        core.random_distance(m, m, gap, 1, start=(0, 0)).guarantee(1, 0)
    P = np.zeros((2, 1, 2))
    P[0, 0, 1] = 1.0
    dead = MarkovTransitions.from_dense(P)
    core.random_distance(dead, dead, np.zeros((2, 2)), 1, start=(0, 0))  # ends in the dead state
    with pytest.raises(ValueError, match="no enabled input"):
        core.random_distance(dead, dead, np.zeros((2, 2)), 2, start=(0, 0))
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            core.GapAbove(bad)


def test_an_infinite_gap_is_a_mismatch():
    """States that cannot be compared, such as different modes, may have the gap inf."""
    gap = np.where(np.eye(3, dtype=bool), 0.0, np.inf)
    assert value(SPLIT, SPLIT, gap, 1, core.GapAbove(5.0)) == pytest.approx(0.0)


def test_own_cost():
    """Any cost with finitely many notes: the number of steps with a gap, counted up to two."""

    class UpToTwo:
        def tracker(self, gap):
            hit = (np.asarray(gap) > 0).astype(int)
            move = np.stack([np.minimum(m + hit, 2) for m in range(3)])
            return core.CostTracker(hit, move, [0.0, 1.0, 2.0])

        def to_dict(self):
            return {"type": "up_to_two"}

    assert isinstance(UpToTwo(), core.RunCost)
    m = chain({0: {0: 0.5, 1: 0.5}})
    stay = MarkovTransitions.from_dense(np.eye(2)[:, None, :])
    gap = core.output_gaps([0.0, 1.0], [0.0, 1.0])
    # m leaves at step k with 2^-k; stays away. N = 3: two hits if it left at step 1 or 2
    want = 2 * 0.75 + 1 * 0.125
    assert value(m, stay, gap, 3, UpToTwo()) == pytest.approx(want)
    record = core.random_distance(m, stay, gap, 3, UpToTwo(), start=(0, 0)).guarantee(0, 0)
    assert record.to_dict()["claim"]["cost"] == {"type": "up_to_two"}
    assert record.claim.lower <= want <= record.claim.value + 1e-12


def test_solver_in_blocks(monkeypatch):
    from ddma.core.relation import run_distance as module

    rng = np.random.default_rng(1)
    A, B = (MarkovTransitions.from_dense(rng.dirichlet(np.ones(4), (4, 2))) for _ in "ab")
    y = np.arange(4.0)
    gap = core.output_gaps(y, y)
    whole = core.random_distance(A, B, gap, 2).values
    monkeypatch.setattr(module, "_CHUNK", 30)
    np.testing.assert_allclose(core.random_distance(A, B, gap, 2).values, whole, atol=1e-9)


# ------------------------------------------------------------------ size, scale, ties


def _pair(rng, n=4, m=1):
    return [MarkovTransitions.from_dense(rng.dirichlet(np.ones(n), (n, m))) for _ in "ab"]


@pytest.mark.parametrize("unit", [1e-9, 1e6])
def test_the_unit_of_the_gap_does_not_matter(unit):
    """The solver's tolerance is absolute: gaps in micrometres must not look equal to it."""
    rng = np.random.default_rng(11)
    A, B = _pair(rng)
    gap = rng.random((4, 4))
    one = core.random_distance(A, B, gap, 3, start=(0, 0))
    other = core.random_distance(A, B, gap * unit, 3, start=(0, 0))
    assert other.values[0, 0] / unit == pytest.approx(one.values[0, 0], rel=1e-9)
    assert other.error < 1e-9 * unit
    t = [core.gap_chances(A, B, g, 3, (0, 0), shared=True).claim for g in (gap, gap * unit)]
    for g, claim in zip((gap, gap * unit), t):
        assert claim.average_bound(g.max()) == pytest.approx(
            one.values[0, 0] * g.max() / gap.max(), rel=1e-9
        )


def test_too_large_problems_are_refused_at_once(monkeypatch):
    from ddma.core.relation import run_distance as module

    monkeypatch.setattr(module, "_solve_block", None)  # nothing may be solved
    A, B = _pair(np.random.default_rng(2), 100)
    gap = np.random.default_rng(3).random((100, 100))
    with pytest.raises(ValueError, match="sizes of the gap"):
        core.random_distance(A, B, gap, 60, start=(0, 0))
    with pytest.raises(ValueError, match="max_programs"):
        core.random_distance(A, B, gap, 60, core.SumOfGaps(), start=(0, 0))
    # all sizes of the gap together count
    A, B = _pair(np.random.default_rng(2))
    gap = np.abs(np.subtract.outer(np.arange(4.0), np.arange(4.0)))
    with pytest.raises(ValueError, match="max_programs"):
        core.gap_chances(A, B, gap, 3, (0, 0), max_programs=60)
    core.random_distance(A, B, gap, 0, core.GapAbove(1.0), max_programs=0)


def test_default_sizes_of_the_gap_leave_out_infinity():
    gap = np.where(np.eye(3, dtype=bool), 0.0, np.inf)
    assert core.gap_chances(SPLIT, SPLIT, gap, 1, (0, 0)).claim.epsilons == (0.0,)


def test_outputs_of_different_dimension():
    with pytest.raises(ValueError, match="dimension"):
        core.output_gaps([[1.0, 2.0]], [[1.0], [5.0]])


def test_shared_way_keeps_the_best_average_inside_a_cluster():
    """The abstraction goes to state 1 (gap 1.2) or 2 (then gap 10 with 30 %, average 3). The other
    sizes 1 and 1.1 make state 2 look better if the chances are added without their widths."""
    real = chain({0: {0: 1.0}}, 1)
    clusters = SetValuedTransitions.from_clusters(
        [[[(1.0, [1, 2])]], [[(1.0, [3])]], [[(0.3, [4]), (0.7, [0])]], [[(1.0, [3])]]]
        + [[[(1.0, [q])]] for q in (4, 5, 6)]
    )
    gap = np.array([[0.0, 0.0, 0.0, 1.2, 10.0, 1.0, 1.1]])
    assert value(real, clusters, gap, 2, core.LargestGap()) == pytest.approx(1.2)
    one = core.gap_chances(real, clusters, gap, 2, (0, 0), shared=True).claim
    assert one.average_bound(10.0) == pytest.approx(1.2)


def test_both_ways_shares_the_limit():
    A, B = _pair(np.random.default_rng(7))
    gap = np.abs(np.subtract.outer(np.arange(4.0), np.arange(4.0)))
    n = 1 + 16  # start, then every pair; one input each
    core.random_distance(A, B, gap, 2, core.SumOfGaps(), start=(0, 0), max_programs=n)
    with pytest.raises(ValueError, match="max_programs"):
        core.random_distance(
            A, B, gap, 2, core.SumOfGaps(), start=(0, 0), both_ways=True, max_programs=n
        )
