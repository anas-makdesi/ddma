"""Many identical systems under counting constraints (Nilsson and Ozay 2020, R-0163)."""

import itertools
import math

import numpy as np
import pytest

from ddma.core import Box
from ddma.core.finite_model.finite import DeterministicTransitions
from ddma.methods.counting_control import (
    CountingConstraint,
    CountingPlan,
    CountingProblem,
    Cycle,
    NoPlanProof,
    build_population_model,
    count_on_cycle,
    deviation_bound,
    least_bound,
    prove_no_plan,
    round_assignment,
    round_totals,
    rounding_excess,
    sample_cycles,
    simple_cycles,
    solve_counting,
)

#: two states; input 0 stays, input 1 changes the state
SWAP = np.array([[0, 1], [1, 0]])


def on_states(S, *states):
    M = np.zeros(np.shape(S), bool)
    M[list(states)] = True
    return M


# ------------------------------------------------------------------ exhaustive answer
def exhaustive(problem):
    """Whether the constraints of a small one-class problem can be respected for ever: the
    largest invariant set of the count vectors, by going through all of them."""
    S, N = problem.successor[0], problem.total
    nq, m = S.shape
    vectors = [v for v in itertools.product(range(N + 1), repeat=nq) if sum(v) == N]

    def moves(v):
        per_state = [
            [c for c in itertools.product(range(k + 1), repeat=m) if sum(c) == k] for k in v
        ]
        for r in itertools.product(*per_state):
            r = np.array(r)
            if np.any(r[S < 0] > 0):
                continue
            if any(r[c.pairs[0]].sum() > c.bound for c in problem.constraints):
                continue
            w = np.zeros(nq, int)
            np.add.at(w, S[S >= 0], r[S >= 0])
            yield tuple(int(x) for x in w)

    nxt = {v: set(moves(v)) for v in vectors}
    alive = set(vectors)
    while True:
        new = {v for v in alive if nxt[v] & alive}
        if new == alive:
            return tuple(problem.initial[0]) in alive
        alive = new


def random_problem(rng):
    nq, m, N = rng.integers(2, 4), 2, rng.integers(1, 5)
    S = rng.integers(0, nq, (nq, m))
    if rng.random() < 0.3:
        S[rng.integers(nq), rng.integers(m)] = -1
    n = np.bincount(rng.integers(nq, size=N), minlength=nq)
    cons = [
        CountingConstraint(rng.random((nq, m)) < 0.5, int(rng.integers(0, N + 1)))
        for _ in range(rng.integers(1, 3))
    ]
    return CountingProblem(S, n, cons)


@pytest.mark.parametrize("method", ["integer", "select", "round"])
def test_answers_agree_with_an_exhaustive_search(method):
    pytest.importorskip("scipy")
    rng, seen = np.random.default_rng(1), {"yes": 0, "no": 0, "undecided": 0, "missed": 0}
    for _ in range(60):
        problem = random_problem(rng)
        cycles = simple_cycles(problem)
        got = solve_counting(problem, 6, cycles, method=method)
        truth = exhaustive(problem)
        seen[got.answer] += 1
        if got.answer == "yes":
            assert truth and got.plan.violations() == []
            assert np.all(got.plan.counts(40) <= [c.bound for c in problem.constraints])
        elif got.answer == "no":
            assert not truth and got.proof.check() and got.reason
        elif truth:
            seen["missed"] += 1
    assert seen["yes"] >= 15 and seen["no"] >= 15
    if method == "integer":
        assert seen["missed"] == 0


# ------------------------------------------------------------------ cycles and counts
def test_counts_on_a_cycle_of_the_source():
    """Example 4 (Fig. 2): counts 12, 15, 13, 11, 9 for the five circulations."""
    on = np.array([False, True, True, True, False])
    counts = count_on_cycle(on, [6, 5, 4, 3, 2])
    assert counts[0] == 12 and counts[1] == 15 and counts.max() == 15
    assert sorted(counts) == [9, 11, 12, 13, 15]


def test_plan_counts_match_the_pair_counts():
    rng = np.random.default_rng(2)
    S = np.array([[1, 2], [2, 0], [0, 1]])
    c1, c2 = Cycle((0, 1, 2), (0, 0, 0)), Cycle((0, 1), (0, 1))
    a = [np.array([3, 0, 1]), np.array([2, 5])]
    n = np.zeros(3, int)
    for c, v in zip((c1, c2), a):
        np.add.at(n, list(c.states), v)
    M = rng.random((3, 2)) < 0.5
    problem = CountingProblem(S, n, [CountingConstraint(M, 11)])
    plan = CountingPlan(problem, (np.zeros((0, 3, 2), int),), (c1, c2), a)
    direct = [plan.pair_counts(k)[M].sum() for k in range(12)]
    assert plan.counts(12)[:, 0].tolist() == direct
    # lengths 2 and 3 meet in every combination of positions
    assert plan.largest_suffix_counts() == [(max(direct), True)]
    assert plan.violations() == []


def test_cycles_are_cycles():
    rng = np.random.default_rng(3)
    S = rng.integers(0, 6, (6, 2))
    problem = CountingProblem(S, np.ones(6, int), [])
    every = {c.canonical() for c in simple_cycles(problem)}
    assert len(every) == len(simple_cycles(problem))
    found = sample_cycles(problem, 50, rng, max_tries=3000)
    assert found and {c.canonical() for c in found} <= every
    for c in found:
        for i, (q, p) in enumerate(zip(c.states, c.inputs)):
            assert S[q, p] == c.states[(i + 1) % len(c)]
    assert Cycle((2, 0, 1), (1, 0, 1)).canonical() == Cycle((0, 1, 2), (0, 1, 1)).canonical()
    assert all(len(c) <= 2 for c in sample_cycles(problem, 50, rng, max_length=2, max_tries=500))
    with pytest.raises(ValueError, match="more than"):
        simple_cycles(problem, limit=0)


def test_plan_checks_find_every_kind_of_mistake():
    problem = CountingProblem(SWAP, [2, 0], [CountingConstraint(on_states(SWAP, 0), 2)])
    go = np.zeros((1, 2, 2), int)
    go[0, 0, 1] = 2
    stay = Cycle((1,), (0,))
    assert CountingPlan(problem, (go,), (stay,), ([2],)).violations() == []
    assert "every subsystem" in CountingPlan(problem, (go // 2,), (stay,), ([2],)).violations()[0]
    assert "every subsystem" in CountingPlan(problem, (go,), (stay,), ([1],)).violations()[0]
    moved = go[:, ::-1]  # the right number of subsystems in the wrong state
    assert "inputs" in CountingPlan(problem, (moved,), (stay,), ([2],)).violations()[0]
    elsewhere = Cycle((0,), (0,))
    assert "end on" in CountingPlan(problem, (go,), (elsewhere,), ([2],)).violations()[0]
    wrong = Cycle((1,), (1,))
    assert "not a cycle" in CountingPlan(problem, (go,), (wrong,), ([2],)).violations()[0]
    tight = CountingProblem(SWAP, [2, 0], [CountingConstraint(on_states(SWAP, 0), 1, "a")])
    bad = CountingPlan(tight, (go,), (stay,), ([2],))
    assert "first steps" in bad.violations()[0]
    with pytest.raises(ValueError, match="not a solution"):
        _ = bad.guarantee
    late = CountingProblem(SWAP, [2, 0], [CountingConstraint(on_states(SWAP, 1), 1, "b")])
    assert "on the cycles" in CountingPlan(late, (go,), (stay,), ([2],)).violations()[0]


# ------------------------------------------------------------------ rounding
def test_even_spread_and_its_bounds():
    """Prop. 4 (one block: at most 1 above the average, rounded up) and Thm. 8 (|C|/4)."""
    for size in range(1, 10):
        for number in range(0, 2 * size + 1):
            a = round_assignment(number, size)
            assert a.sum() == number and a.max() - a.min() <= 1
            for block in range(1, size + 1):
                on = np.arange(size) < block
                top = count_on_cycle(on, a).max()
                assert top <= block * number / size + 1 + 1e-9
            for bits in itertools.product([False, True], repeat=min(size, 7)):
                on = np.resize(bits, size)
                excess = count_on_cycle(on, a).max() - on.sum() * number / size
                assert excess <= size / 4 + 1e-9


def test_totals_keep_their_sum():
    rng = np.random.default_rng(4)
    for _ in range(50):
        t = rng.random(6) * 20
        t *= 57 / t.sum()
        n = round_totals(t, 57)
        assert n.sum() == 57 and np.all(np.abs(n - t) < 1)


def test_rounding_excess_bounds_the_rounded_counts():
    """Thm. 7: the rounded counts stay within J plus the number of pieces of the average."""
    rng = np.random.default_rng(5)
    for _ in range(40):
        lengths = rng.integers(1, 9, 3)
        S = np.full((lengths.sum(), 1), -1)
        cycles, start = [], 0
        for n in lengths:
            q = np.arange(start, start + n)
            S[q, 0] = np.roll(q, -1)
            cycles.append(Cycle(tuple(q), (0,) * n))
            start += n
        con = CountingConstraint(rng.random(S.shape) < 0.5, 0)
        a = [rng.random(n) * 5 for n in lengths]
        size = round(sum(v.sum() for v in a))
        a = [v * size / sum(w.sum() for w in a) for v in a]
        average = sum(v.mean() * c.on(con.pairs[0]).sum() for c, v in zip(cycles, a))
        whole = round_totals([v.sum() for v in a], size)
        top = sum(
            count_on_cycle(c.on(con.pairs[0]), round_assignment(n, len(c))).max()
            for c, n in zip(cycles, whole)
        )
        assert top <= average + rounding_excess(cycles, con) + 1e-9


# ------------------------------------------------------------------ errata (R-0163)
def test_scaled_problem_can_be_infeasible_when_the_original_is_not():
    """End of Sec. V-D claims a one-to-one correspondence; only one direction holds."""
    pytest.importorskip("scipy")
    S = np.zeros((1, 4), int)
    pairs = [np.isin(np.arange(4), c)[None, :] for c in itertools.combinations(range(4), 2)]
    full = CountingProblem(S, [4], [CountingConstraint(M, 2) for M in pairs])
    half = CountingProblem(S, [2], [CountingConstraint(M, 1) for M in pairs])
    assert solve_counting(full, 0, simple_cycles(full)).answer == "yes"
    assert not exhaustive(half)
    assert solve_counting(half, 0, simple_cycles(half)).answer == "undecided"


def test_step_in_the_proof_of_lemma_1():
    """The counts over one period can exceed the largest count (8 > 4), their average cannot."""
    count = count_on_cycle([True, True, False, False], [4, 0, 0, 0])
    assert count.sum() == 8 and count.max() == 4 and count.mean() == 2


# ------------------------------------------------------------------ proofs of "no"
def test_proofs_of_no():
    pytest.importorskip("scipy")
    # half of the time in state 1 is forced: 0 -> 1 -> 0
    S = np.array([[1], [0]])
    con = CountingConstraint(on_states(S, 1), 4)
    problem = CountingProblem(S, [5, 5], [con])
    first = prove_no_plan(problem)
    assert first.crowded == 0 and first.check() and "step 0" in first.reason
    later = prove_no_plan(CountingProblem(S, [10, 0], [con]))
    assert later.crowded is None and later.check() and "average" in later.reason
    assert later.average > sum(y * 4 for y in later.weights)
    b, proof = least_bound(CountingProblem(S, [10, 0], [con]), 0)
    assert b == 5 and proof.bound_for(0) == 5
    # enough on average, although (10, 0) breaks it: no proof, and no wrong claim
    assert prove_no_plan(CountingProblem(S, [10, 0], [CountingConstraint(con.pairs, 5)])) is None
    # numbers that prove nothing are refused
    good = CountingProblem(S, [10, 0], [CountingConstraint(con.pairs, 10)])
    assert not NoPlanProof(good, later.weights, later.potentials).check()
    assert not NoPlanProof(good, crowded=0).check()
    assert not NoPlanProof(good, lost=(0, 0)).check()
    assert not NoPlanProof(problem, (-1,), later.potentials).check()
    with pytest.raises(ValueError, match="no weight"):
        NoPlanProof(good, (0,), later.potentials).bound_for(0)


def test_bound_zero_removes_pairs_and_shows_lost_states():
    S = np.array([[1, 0], [2, 2], [2, 2]])
    con = CountingConstraint(on_states(S, 2), 0)
    problem = CountingProblem(S, [1, 0, 0], [con])
    assert problem.usable[0].tolist() == [[False, True], [False, False], [False, False]]
    lost = CountingProblem(S, [1, 1, 0], [con])
    assert [q.tolist() for q in lost.lost()] == [[1]]
    proof = prove_no_plan(lost)
    assert proof.lost == (0, 1) and proof.check() and "state 1" in proof.reason
    pytest.importorskip("scipy")
    assert solve_counting(lost, 2, []).answer == "no"
    with pytest.raises(ValueError, match="first state"):
        least_bound(lost, 0)
    with pytest.raises(ValueError, match="forbids"):
        solve_counting(problem, 1, [Cycle((2,), (0,))])


def test_least_bound_is_safe_on_random_graphs():
    """No plan can go below it: compare with the exhaustive search."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(6)
    for _ in range(25):
        nq, N = 3, int(rng.integers(1, 5))
        S = rng.integers(0, nq, (nq, 2))
        M = rng.random((nq, 2)) < 0.6
        n = np.bincount(rng.integers(nq, size=N), minlength=nq)
        b, _ = least_bound(CountingProblem(S, n, [CountingConstraint(M, N)]), 0)
        assert b <= N
        if b >= 2:
            assert not exhaustive(CountingProblem(S, n, [CountingConstraint(M, b - 1)]))


# ------------------------------------------------------------------ several classes
def test_two_classes_share_a_constraint():
    pytest.importorskip("scipy")
    ring = np.array([[1], [2], [0]])
    models = (SWAP, DeterministicTransitions(ring))
    pairs = (on_states(SWAP, 1), on_states(ring, 2))
    con = CountingConstraint(pairs, 3, "shared")
    problem = CountingProblem(models, ([4, 0], [2, 2, 2]), [con])
    cycles = [c for h in (0, 1) for c in simple_cycles(problem, cls=h)]
    got = solve_counting(problem, 3, cycles)
    assert got.answer == "yes"
    q = [np.array([s[0] for s in got.plan.schedules(h)]) for h in (0, 1)]
    for k in range(20):
        assert np.sum(q[0] == 1) + np.sum(q[1] == 2) <= 3
        for h, S in enumerate(problem.successor):
            p = [got.plan.input_at(s, k) for s in got.plan.schedules(h)]
            assert np.array_equal(np.bincount(q[h], minlength=len(S)),
                                  got.plan.pair_counts(k, h).sum(axis=1))  # fmt: skip
            assert sorted(p) == sorted(got.plan.inputs_at(k, q[h], h))
            q[h] = S[q[h], p]
    low = CountingConstraint.at_least(pairs, 3, 10)
    more = CountingProblem(models, ([4, 0], [2, 2, 2]), [low])
    assert solve_counting(more, 3, cycles).answer in ("no", "undecided")
    ready = CountingProblem(models, ([2, 2], [2, 2, 2]), [low])
    got = solve_counting(ready, 3, cycles)
    assert got.answer == "yes" and got.plan.counts(20).max() <= 7


# ------------------------------------------------------------------ the finite model
def room(eta=0.002):
    """An air conditioner of the source (class 1): a = 0.25, cooling 7 degrees per hour."""
    a, tau = 0.25, 0.05

    def flow(cooling, d=0.0):
        rest = 32 + (d - cooling) / a
        return lambda x: rest + (x - rest) * math.exp(-a * tau)

    model = build_population_model(
        [flow(0.0), flow(7.0)], Box([21.3], [23.7]), eta, 0.2,
        lambda r: r * math.exp(-a * tau), deviation=deviation_bound(0.025, a, tau), tau=tau,
    )  # fmt: skip
    return model, flow


def test_model_condition_and_relation():
    model, flow = room()
    assert 0.2 - model.slack == pytest.approx(0.19977, abs=1e-5)
    with pytest.raises(ValueError, match="Prop. 1"):
        room(eta=0.004)
    rng = np.random.default_rng(7)
    q = rng.integers(model.n_states, size=2000)
    x = model.points[q] + rng.uniform(-0.2, 0.2, (2000, 1))
    for p, cooling in enumerate((0.0, 7.0)):
        s = model.successor[q, p]
        for d in (-0.025, 0.025):
            y = flow(cooling, d)(x)
            assert np.all(np.abs(y - model.points[s])[s >= 0] <= 0.2)
    assert model.relation().precision.epsilon == 0.2
    assert model.guarantee.claim is not None
    assert not model.relation().two_sided
    assert np.array_equal(model.index_of(model.points), np.arange(model.n_states))
    assert model.index_of([[0.0]])[0] == -1
    with pytest.raises(ValueError, match="outside"):
        model.counts([[0.0]])
    assert deviation_bound(0.1, 0.0, 0.5) == pytest.approx(0.05)


def test_counting_sets_are_on_the_safe_side():
    model, _ = room()
    q, band = model.points[:, 0], Box([21.9], [23.1])
    rng = np.random.default_rng(8)
    x = q + rng.uniform(-0.2, 0.2, (40, model.n_states))
    inside = (x >= 21.9) & (x <= 23.1)
    for outside in (False, True):
        real = ~inside if outside else inside
        large = model.counting_set(band, outside=outside)[:, 0]
        small = model.counting_set(band, outside=outside, inner=True)[:, 0]
        assert np.all(large[None, :] | ~real) and np.all(real | ~small[None, :])
        assert small.sum() < large.sum()
    only = model.counting_set(inputs=[1])
    assert only[:, 1].all() and not only[:, 0].any()


def test_rooms_keep_their_range_and_the_bound():
    """100 rooms, at most 40 compressors at the same time."""
    pytest.importorskip("scipy")
    model, flow = room()
    rng = np.random.default_rng(9)
    x = rng.uniform(21.6, 23.4, (100, 1))
    out = model.counting_set(Box([21.3], [23.7]), outside=True)
    running = model.counting_set(inputs=[1])
    cons = [CountingConstraint(out, 0, "range"), CountingConstraint(running, 40)]
    problem = CountingProblem(model, model.counts(x), cons)
    cycles = sample_cycles(problem, 30, rng, accept=lambda c: 60 % len(c) == 0)
    got = solve_counting(problem, 20, cycles, method="select", time_limit=30)
    assert got.answer == "yes"
    assert "R-0163" in got.plan.guarantee.results
    order = np.argsort(model.index_of(x), kind="stable")
    x, d = x[order, 0], rng.uniform(-0.025, 0.025, 100)
    schedules = got.plan.schedules()
    for k in range(100):
        p = np.array([got.plan.input_at(s, k) for s in schedules])
        assert p.sum() <= 40 and np.all((x >= 21.3) & (x <= 23.7))
        x = flow(7.0 * p, d)(x)


def test_wrong_inputs():
    with pytest.raises(ValueError, match="whole number"):
        CountingConstraint(on_states(SWAP, 0), 1.5)
    with pytest.raises(ValueError, match="does not match"):
        CountingProblem(SWAP, [1, 0], [CountingConstraint(np.ones((3, 2)), 1)])
    with pytest.raises(ValueError, match="whole numbers"):
        CountingProblem(SWAP, [0.5, 0.5], [])
    with pytest.raises(ValueError, match="one number per state"):
        CountingProblem(SWAP, [1], [])
    with pytest.raises(ValueError, match="successor"):
        CountingProblem(np.array([[5]]), [1], [])
    with pytest.raises(ValueError, match="as many inputs"):
        Cycle((0, 1), (0,))
    problem = CountingProblem(SWAP, [1, 0], [])
    with pytest.raises(ValueError, match="method"):
        solve_counting(problem, 1, [], method="other")
    with pytest.raises(ValueError, match="horizon"):
        solve_counting(problem, -1, [])
    with pytest.raises(ValueError, match="not a cycle"):
        solve_counting(problem, 1, [Cycle((0,), (1,))])


# ------------------------------------------------------------------ cases found in review
def test_round_without_first_steps():
    pytest.importorskip("scipy")
    problem = CountingProblem(SWAP, [2, 2], [CountingConstraint(on_states(SWAP, 0), 3)])
    got = solve_counting(problem, 0, simple_cycles(problem), method="round")
    assert got.answer == "undecided" or got.plan.violations() == []
    one = CountingProblem(np.array([[0]]), [1], [])
    assert solve_counting(one, 0, simple_cycles(one), method="round").answer == "yes"


def test_malformed_plans_are_refused():
    S = np.array([[-1], [0]])
    with pytest.raises(ValueError, match=">= 0"):
        Cycle((0, -1), (0, 0))
    problem = CountingProblem((S, SWAP), ([0, 0], [1, 0]), [])
    stay = Cycle((0,), (0,), 1)
    empty = (np.zeros((0, 2, 1)), np.zeros((0, 2, 2)))
    assert CountingPlan(problem, empty, (stay,), ([1],)).violations() == []
    assert "per class" in CountingPlan(problem, empty[1:], (stay,), ([1],)).violations()[0]
    for c in (Cycle((5,), (0,), 1), Cycle((0,), (7,), 1), Cycle((0,), (0,), 2)):
        assert "not a cycle" in CountingPlan(problem, empty, (c,), ([1],)).violations()[0]
    with pytest.raises(ValueError, match="one assignment"):
        CountingPlan(problem, empty, (stay,), ())
    assert "per class" in CountingPlan(problem, (), (stay,), ([1],)).violations()[0]
    none = CountingProblem(SWAP, [0, 0], [CountingConstraint(on_states(SWAP, 0, 1), 3)])
    four = tuple(Cycle((0,), (0,)) for _ in range(4))  # 4 * 2^62 is 0 in 64 bits
    huge = CountingPlan(none, empty[1:], four, ([2**62],) * 4)
    assert "every subsystem" in huge.violations()[0]
    for method in ("integer", "select", "round"):
        pytest.importorskip("scipy")
        got = solve_counting(none, 2, [], method=method)
        assert got.answer == "yes" and got.plan.violations() == []
    for c in (Cycle((9,), (0,)), Cycle((0,), (9,)), Cycle((0,), (0,), 3)):
        with pytest.raises(ValueError, match="given cycle"):
            solve_counting(none, 2, [c])


def test_model_inputs_are_checked():
    def halve(x):
        x *= 0.5  # changes its argument
        return x

    build = lambda beta, flows=(halve, halve): build_population_model(  # noqa: E731
        list(flows), Box([-1.0, -1.0], [1.0, 1.0]), 0.1, 0.2, beta
    )
    half = lambda r: 0.5 * r  # noqa: E731
    model, clean = build(half), build(half, (lambda x: 0.5 * x, lambda x: 0.5 * x))
    assert np.array_equal(model.points, clean.points)
    assert np.array_equal(model.successor, clean.successor)
    with pytest.raises(ValueError, match="finite"):
        build([half, lambda r: float("nan")])
    with pytest.raises(ValueError, match=">= 0"):
        build(lambda r: -1.0)
    with pytest.raises(ValueError, match="per state coordinate"):
        model.counting_set(Box([0.0], [np.inf]))


def test_first_states_on_a_face_of_the_domain():
    model = build_population_model(
        [lambda x: 0.5 * x + 0.3], Box([0.3], [0.9]), 0.1, 0.2, lambda r: 0.5 * r
    )
    assert model.index_of([[0.3]])[0] == 0
    assert model.counts([[0.3], [0.9]]).sum() == 2


def test_lower_bounds_on_real_states_need_the_inner_set():
    model = build_population_model([lambda x: 0 * x], Box([-1.0], [1.0]), 0.1, 0.2, lambda r: 0.0)
    box = Box([0.05], [1.0])
    q = model.index_of([[0.0]])[0]
    assert model.counting_set(box)[q, 0] and not model.counting_set(box, inner=True)[q, 0]


def test_record_of_the_abstraction():
    from ddma.core import DiscreteTimeSystem

    model, flow = room()
    f = lambda x, u, w=None: flow(np.asarray(u)[..., :1])(np.asarray(x))  # noqa: E731
    system = DiscreteTimeSystem(f, Box([21.0], [24.0]), Box([0.0], [7.0]))
    record = model.as_abstraction(system, [[0.0], [7.0]])
    assert "R-0163" in record.guarantees[0].results
    assert record.relation.precision.epsilon == 0.2


def test_huge_and_infinite_numbers_are_refused():
    stay = np.arange(4)[:, None]
    for n in ([2**62] * 4, [np.inf, np.inf, 0, 0], [1e19, 1e19, 0, 0], [2**70, 0, 0, 0],
              [10**12, 1, 0, 0], [np.nan, 0, 0, 0], [0.5, 0, 0, 0]):  # fmt: skip
        with pytest.raises(ValueError):
            CountingProblem(stay, n, [])
    assert CountingProblem(stay, [10**12, 0, 0, 0], []).total == 10**12
    # numbers whose 64-bit sum wraps around to the right total
    A = np.zeros((2, 5), int)
    A[1] = 1
    N = 10**12
    on = np.zeros((2, 5), bool)
    on[0] = True
    P = CountingProblem(A, [0, N], [CountingConstraint(on, 3)])
    r = np.zeros((1, 2, 5), np.int64)
    r[0, 1, 0], r[0, 0, :4] = N, 2**62
    assert CountingPlan(P, (r,), (Cycle((1,), (0,)),), ([N],)).violations()
    one = CountingProblem(np.array([[0]]), [N], [])
    loop = Cycle((0,), (0,))
    many = CountingPlan(one, (np.zeros((0, 1, 1)),), (loop,) * 5, ([N],) + ([2**62],) * 4)
    assert many.violations()


def test_fractions_and_bad_numbers_are_refused():
    S = np.array([[0, 1], [1, 0]])
    P = CountingProblem(S, [1, 0], [CountingConstraint(np.array([[1, 1], [0, 0]]), 1)])
    model, _ = room()
    empty = (np.zeros((0, 2, 2)),)
    for bad in (
        lambda: CountingPlan(P, empty, (Cycle((0,), (0,)),), ([1.7],)),
        lambda: Cycle((0.9,), (0,)),
        lambda: Cycle((0,), (0,), 0.5),
        lambda: CountingProblem(S + 0.7, [1, 0], []),
        lambda: CountingProblem((), (), []),
        lambda: CountingConstraint(np.array([[np.nan]]), 1),
        lambda: CountingConstraint(np.array([[True]]), np.inf),
        lambda: model.counting_set(inputs=[-1]),
        lambda: least_bound(P, -1),
        lambda: least_bound(P, 1),
        lambda: solve_counting(P, 1, [], method="select", tries=0),
    ):
        with pytest.raises(ValueError):
            bad()


def test_given_cycles_of_an_empty_class():
    S = np.array([[0, 1], [1, 0]])
    on = np.array([[1, 1], [0, 0]], bool)
    stay = [Cycle((0,), (0,), h) for h in (0, 1)]
    none = CountingProblem(S, [0, 0], [CountingConstraint(on, 1)])
    assert solve_counting(none, 1, stay[:1]).answer == "yes"
    assert least_bound(none, 0) == (0, None)
    P = CountingProblem([S, S], [[1, 0], [0, 0]], [CountingConstraint([on, on], 1)])
    for method in ("integer", "select", "round"):
        assert solve_counting(P, 1, stay, method=method).answer == "yes"


def test_number_types_do_not_wrap():
    model, _ = room()
    with pytest.raises(ValueError, match="mask"):
        model.counting_set(inputs=[False, True])
    assert model.counting_set(inputs=[]).sum() == 0
    none = np.array([[False]])
    with pytest.raises(ValueError):
        CountingConstraint.at_least(none, np.uint64(5), np.uint64(3))
    assert CountingConstraint.at_least(none, np.uint8(5), 300).bound == 295
    assert count_on_cycle([1, 1], np.array([200, 100], np.uint8)).tolist() == [300, 300]
    assert round_assignment(np.uint8(199), np.uint8(200)).sum() == 199
    with pytest.raises(TypeError):
        round_assignment(1.7, 2)
    from fractions import Fraction

    for bad in ([Fraction(10**20 + 1, 10**20)], [10**400], [2**53 + 1.5]):
        with pytest.raises(ValueError):
            CountingProblem(np.array([[0]]), bad, [])
    # weights whose sum is negative in 64 bits
    D = 2**64 // 3
    P = CountingProblem(
        np.array([[1], [2], [0]]), [1, 0, 0], [CountingConstraint(np.zeros((3, 1), bool), 0)] * 2
    )
    with pytest.raises(ValueError, match="too large"):
        NoPlanProof(P, (np.int64(2**62),) * 2, (np.array([0, -D, D]),)).check()
    assert not NoPlanProof(P, (np.inf, 0), (np.zeros(3, int),)).check()
    loop = Cycle((0,), (0,))
    plan = CountingPlan(CountingProblem(np.array([[0]]), [2], []), (np.zeros((0, 1, 1)),),
                        (loop,), ([2],))  # fmt: skip
    assert plan.pair_counts(np.uint64(5)).tolist() == [[2]]
    for bad in (lambda: plan.pair_counts(-1), lambda: plan.pair_counts(0, -1)):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("K", [1, 10**9, 25 * 10**10])
def test_rounding_ends_for_large_numbers(K):
    """The interior-point method did not end on this problem with numbers near 10^9."""
    S = [np.array([[0]]), np.array([[0, 0]]), np.array([[1, 0], [0, 0]])]
    a = [np.zeros(s.shape, bool) for s in S]
    b = [x.copy() for x in a]
    a[0][0, 0] = a[1][0, 1] = a[2][0, 0] = b[1][0, 0] = True
    b[2][[0, 0, 1], [0, 1, 1]] = True
    P = CountingProblem(
        S, [[0], [3 * K], [K, 0]], [CountingConstraint(a, K), CountingConstraint(b, 3 * K)]
    )
    cycles = [c for h in range(3) for c in simple_cycles(P, cls=h)]
    assert solve_counting(P, 2, cycles, method="round", time_limit=20).answer == "yes"


@pytest.mark.parametrize("method", ["integer", "select", "round"])
def test_one_subsystem_beside_very_many(method):
    S = np.array([[0]])
    P = CountingProblem([S, S], [[10**12 - 1], [1]], [])
    cycles = [Cycle((0,), (0,), 0), Cycle((0,), (0,), 1)]
    assert solve_counting(P, 0, cycles, method=method).answer == "yes"


def test_least_bound_does_not_depend_on_bounds_that_never_matter():
    S = np.array([[1, 0], [1, 0]])
    A, B = np.array([[0, 1], [1, 1]]), np.array([[1, 0], [1, 1]])
    for b in (10, 11, 20, 10**6):
        P = CountingProblem(S, [10, 0], [CountingConstraint(A, 3), CountingConstraint(B, b)])
        assert least_bound(P, 0)[0] == 5
