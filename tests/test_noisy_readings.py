"""Finite random models seen through noisy readings, and plans for them (R-0234).

The two-room numbers are calculated by hand; the searches are compared with a brute-force list of
all plans written here, and the guarantees with simulated runs and with adversaries drawn at
random."""

from __future__ import annotations

import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    IntervalReadings,
    IntervalTransitions,
    MarkovTransitions,
    Plan,
    PlanTransitions,
    ReadingModel,
    SetValuedTransitions,
)
from ddma.core.finite_model.finite_stochastic import ShiftedTransitions
from ddma.synthesis.noisy_readings import _undominated, reach_avoid_plan, safety_plan

A, B, OUT, LOST = range(4)
LOOK, EXIT_A, EXIT_B = range(3)
TARGET = [False, False, True, False]


def two_rooms(right=0.85, upper=None):
    """A robot is in room A or B. A look names the room correctly with probability ``right`` (up
    to ``upper``); each room has its own exit and the wrong one is lost."""
    move = np.zeros((4, 3, 4))
    move[[A, B], LOOK, [A, B]] = 1
    move[A, EXIT_A, OUT] = move[B, EXIT_B, OUT] = 1
    move[A, EXIT_B, LOST] = move[B, EXIT_A, LOST] = 1
    move[[OUT, LOST], :, [OUT, LOST]] = 1
    upper = right if upper is None else upper
    lo, hi = np.full((2, 4, 2), 0.5)
    lo[:2] = [[right, 1 - upper], [1 - upper, right]]
    hi[:2] = [[upper, 1 - right], [1 - right, upper]]
    return ReadingModel(MarkovTransitions.from_dense(move), IntervalReadings(lo, hi))


def law(a):
    return [a, 1 - a, 0, 0]


# --------------------------------------------------------------------------- two rooms
@pytest.mark.parametrize("search", ["auto", "all", "beliefs"])
def test_two_rooms_average(search):
    r = reach_avoid_plan(two_rooms(), TARGET, None, 3, law(0.7), search=search)
    # out through B only after two looks that say B
    np.testing.assert_allclose(r.lower[:2], [1 - 0.15**2, 0.85**2], atol=1e-14)
    assert r.average == pytest.approx(0.7 * 0.9775 + 0.3 * 0.7225)  # 0.901
    assert r.worst == pytest.approx(0.7225) and r.best
    np.testing.assert_allclose(r.upper, r.lower, atol=1e-14)
    np.testing.assert_allclose(r.ceiling, [1, 1, 1, 0])
    assert r.average_between([0.6, 0.2, 0, 0], [0.8, 0.4, 0, 0]) == pytest.approx(
        0.6 * 0.9775 + 0.4 * 0.7225
    )


@pytest.mark.parametrize("a, steps, value", [(0.7, 1, 0.7), (0.7, 2, 0.85), (0.3, 3, 0.901)])
def test_two_rooms_fewer_looks_and_other_starts(a, steps, value):
    r = reach_avoid_plan(two_rooms(), TARGET, None, steps, law(a))
    assert r.average == pytest.approx(value)


def test_two_rooms_worst_place_does_not_use_the_start():
    for a in (0.7, 0.3, 0.5):
        r = reach_avoid_plan(two_rooms(), TARGET, None, 3, law(a), choose="worst")
        np.testing.assert_allclose(r.lower[:2], [0.85, 0.85], atol=1e-14)
        assert r.best
    r = reach_avoid_plan(
        two_rooms(), TARGET, None, 3, places=[True, True, False, False], choose="worst"
    )
    assert r.worst == pytest.approx(0.85) and r.average is None
    rough = reach_avoid_plan(
        two_rooms(), TARGET, None, 3, law(0.7), choose="worst", search="beliefs"
    )
    assert rough.worst == pytest.approx(0.85) and not rough.best


def test_two_rooms_sensor_known_roughly():
    r = reach_avoid_plan(two_rooms(0.8, 0.9), TARGET, None, 3, law(0.7))
    np.testing.assert_allclose(r.lower[:2], [0.96, 0.64], atol=1e-14)
    assert r.average == pytest.approx(0.864) and r.best
    np.testing.assert_allclose(r.upper[:2], [0.99, 0.81], atol=1e-14)


def test_the_plan_is_a_table_that_uses_no_probability():
    r = reach_avoid_plan(two_rooms(), TARGET, None, 3, law(0.7))
    plan = r.plan
    for said, out in (((0, 0), EXIT_A), ((0, 1), EXIT_A), ((1, 0), EXIT_A), ((1, 1), EXIT_B)):
        s = plan.first_line()
        used = []
        for y in said:
            used.append(plan.inputs[s])
            s = plan.next_line(s, y)
        # after a first look that says A the plan may leave at once or look again
        assert used[0] == LOOK and (used[1] == LOOK or said[0] == 0)
        assert plan.inputs[s] == out or used[1] == out
    assert plan.n_lines <= 6


def test_a_reading_before_the_first_input():
    m = two_rooms()
    m = ReadingModel(m.transitions, m.readings, first=m.readings)
    r = reach_avoid_plan(m, TARGET, None, 1, law(0.5))
    np.testing.assert_allclose(r.lower[:2], [0.85, 0.85])
    r = reach_avoid_plan(m, TARGET, None, 2, law(0.7), search="all")
    assert r.average == pytest.approx(0.901) and r.plan.start.shape == (2,)
    assert reach_avoid_plan(m, TARGET, None, 2, law(0.7), choose="worst").worst == pytest.approx(
        0.85
    )


# ---------------------------------------------------------------------- being there or knowing it
def test_must_know():
    """The charger is in room A (0.7) or B; the robot visits both and senses nothing."""
    move = np.zeros((4, 1, 4))  # (robot in A or B) x (charger in A or B); the robot changes rooms
    for robot, charger in np.ndindex(2, 2):
        move[2 * robot + charger, 0, 2 * (1 - robot) + charger] = 1
    m = ReadingModel(MarkovTransitions.from_dense(move), IntervalReadings(np.ones((4, 1))))
    charging, start = [True, False, False, True], [0.7, 0.3, 0, 0]
    assert reach_avoid_plan(m, charging, None, 1, start).average == pytest.approx(1)
    for search in ("all", "beliefs"):
        r = reach_avoid_plan(m, charging, None, 1, start, must_know=True, search=search)
        assert r.average == pytest.approx(0.7) and r.best and r.plan.inputs[0] == -1
        r = reach_avoid_plan(m, charging, None, 0, start, must_know=True, search=search)
        assert r.average == pytest.approx(0.7)
    both = reach_avoid_plan(m, charging, None, 1, start, must_know=True, choose="worst")
    assert both.worst == 0 and both.best
    # with avoid: a claim inside the set to avoid does not count
    r = reach_avoid_plan(m, charging, [True, False, False, False], 1, start, must_know=True)
    np.testing.assert_allclose(r.lower[:2], [0, 1])


# ------------------------------------------------------------------- pruning, with sets
def test_a_plan_between_two_others_can_be_the_best_when_landings_are_open():
    """From state 0 the adversary picks state 1 or 2. There, input 0 wins in 1 only, input 1 in 2
    only, input 2 with 0.45 in both. For every probability of 1 against 2, input 0 or 1 is at
    least as good as input 2 (0.5), but the plan with input 2 is the only one with a guarantee."""
    win, lose = (1.0, [3]), (1.0, [4])
    half = [(0.45, [3]), (0.55, [4])]
    stay = [[(1.0, [3])]] * 3, [[(1.0, [4])]] * 3
    T = SetValuedTransitions.from_clusters(
        [[[(1.0, [1, 2])]] * 3, [[win], [lose], half], [[lose], [win], half], *stay]
    )
    m = ReadingModel(T, IntervalReadings(np.ones((5, 1))))
    target = [False, False, False, True, False]
    r = reach_avoid_plan(m, target, None, 2, [1, 0, 0, 0, 0])
    assert r.average == pytest.approx(0.45) and r.best


def test_undominated():
    rows = np.array([[1, 0], [0, 1], [0.4, 0.4], [0.4, 0.3], [1, 0]])
    kept = rows[_undominated(rows)].tolist()
    assert sorted(kept) == [[0, 1], [0.4, 0.4], [1, 0]]


# ------------------------------------------------------------------ against all plans, written out
def random_model(rng, n=3, P=2, R=2, wide=False, by_input=False, first=False, holes=False):
    T = rng.dirichlet(np.ones(n) * 0.7, (n, P))
    S = rng.dirichlet(np.ones(R), (P, n) if by_input else (n,))
    F = rng.dirichlet(np.ones(R), n)

    def widened(a):
        return np.maximum(a - 0.15, 0), np.minimum(a + 0.1, 1)

    on = np.ones((n, P), bool)
    if holes:
        on = rng.random((n, P)) < 0.7
    T = T * on[..., None]
    if wide:
        lo, hi = widened(T)
        trans = IntervalTransitions.from_dense(lo * on[..., None], hi * on[..., None])
        return ReadingModel(
            trans, IntervalReadings(*widened(S)), IntervalReadings(*widened(F)) if first else None
        )
    return ReadingModel(
        MarkovTransitions.from_dense(T), IntervalReadings(S), IntervalReadings(F) if first else None
    )


def every_plan(P, R, steps, ends):
    """All plans for ``steps`` steps as nested tuples ``(input, plans per reading)``."""
    if steps == 0:
        return [None]
    sub = every_plan(P, R, steps - 1, ends)
    plans = [(p, c) for p in range(P) for c in product(sub, repeat=R)]
    return plans + [None] if ends else plans


def as_plan(trees, R, first):
    inputs, following = [], []

    def add(tree):
        i = len(inputs)
        inputs.append(-1 if tree is None else tree[0])
        following.append([0] * R)
        if tree is not None:
            following[i] = [add(t) for t in tree[1]]
        return i

    start = np.array([add(t) for t in trees]) if first else add(trees)
    return Plan(np.array(inputs), np.array(following), start)


KINDS = [
    dict(),
    dict(wide=True),
    dict(by_input=True, holes=True),
    dict(first=True),
    dict(wide=True, first=True, holes=True),
]


@pytest.mark.parametrize("kind", range(len(KINDS)))
@pytest.mark.parametrize("goal", ["safe", "reach", "know"])
def test_search_against_every_plan(kind, goal):
    rng = np.random.default_rng([kind, len(goal)])
    options = KINDS[kind]
    m = random_model(rng, **options)
    first, start = options.get("first", False), rng.dirichlet(np.ones(3))
    steps = 1 if first or goal == "know" else 2

    def solve(**kw):
        if goal == "safe":
            return safety_plan(m, [True, True, False], steps, start, **kw)
        know = goal == "know"
        return reach_avoid_plan(
            m, [False, False, True], [False, True, False], steps, start, must_know=know, **kw
        )

    trees = every_plan(2, 2, steps, goal == "know")
    if first:
        trees = list(product(trees, repeat=2))
    results = [solve(plan=as_plan(t, 2, first)) for t in trees]
    top = max(r.average for r in results)
    for search in ("all", "auto"):
        r = solve(search=search)
        assert r.best and r.average == pytest.approx(top, abs=1e-12)
    r = solve(search="beliefs")
    assert r.average <= top + 1e-12
    assert r.best == (not options.get("wide", False))
    if r.best:
        assert r.average == pytest.approx(top, abs=1e-12)
    r = solve(choose="worst")
    assert r.best and r.worst == pytest.approx(max(r.worst for r in results), abs=1e-12)


# --------------------------------------------------------------------- what the check claims
def test_mean_and_row_of_the_product():
    rng = np.random.default_rng(3)
    m = random_model(rng, by_input=True, holes=True)
    plan = Plan(np.array([0, 1, -1, 1]), rng.integers(0, 4, (4, 2)))
    under = PlanTransitions(m, plan)
    V = rng.random(under.n_states)
    pairs = np.flatnonzero(under.enabled_mask[:, 0])[::-1]
    rows = np.array([under.row(k) for k in pairs])
    np.testing.assert_allclose(rows.sum(axis=1), 1)
    np.testing.assert_allclose(under.mean(V, pairs=pairs), rows @ V)
    ptr, idx = under.support()._cached_rows()
    for k, row in zip(pairs, rows):
        np.testing.assert_array_equal(idx[ptr[k] : ptr[k + 1]], np.flatnonzero(row))
    assert under.contains(pairs[0], rows[0])


def draw(rng, lower, upper):
    """A distribution between the bounds, by filling the gaps in a random order."""
    p, left = lower.copy(), 1 - lower.sum()
    for j in rng.permutation(p.size):
        step = min(upper[j] - lower[j], left)
        p[j] += step
        left -= step
    return p / p.sum()


def test_random_adversaries_stay_inside_the_numbers():
    """An adversary that picks new distributions at every step for every state and line: its
    exact probability of success, computed forwards, lies between ``lower`` and ``upper``."""
    rng = np.random.default_rng(4)
    m = random_model(rng, wide=True)
    r = safety_plan(m, [True, True, False], 3, rng.dirichlet(np.ones(3)))
    ptr, idx, lo, hi = m.transitions.table()
    Tlo, Thi = np.zeros((2, 3, 2, 3))
    for q, p in np.ndindex(3, 2):
        at = slice(ptr[2 * q + p], ptr[2 * q + p + 1])
        Tlo[q, p, idx[at]], Thi[q, p, idx[at]] = lo[at], hi[at]
    Olo, Ohi = m.readings.bounds(0)
    seen = []
    for _ in range(300):
        for q0 in range(2):
            now = {(q0, r.plan.first_line()): 1.0}
            for _ in range(3):
                then = {}
                for (q, s), w in now.items():
                    p = r.plan.inputs[s]
                    t = draw(rng, Tlo[q, p], Thi[q, p])
                    for q1 in range(2):  # state 2 is not safe
                        o = draw(rng, Olo[q1], Ohi[q1])
                        for y in range(2):
                            key = (q1, r.plan.next_line(s, y))
                            then[key] = then.get(key, 0) + w * t[q1] * o[y]
                now = then
            value = sum(now.values())
            assert r.lower[q0] - 1e-12 <= value <= r.upper[q0] + 1e-12
            seen.append(value - r.lower[q0])
    assert min(seen) < 0.1  # the numbers are not far from what an adversary can do


def test_simulated_runs():
    rng = np.random.default_rng(5)
    m, runs = two_rooms(), 40_000
    r = reach_avoid_plan(m, TARGET, None, 3, law(0.7))
    S = m.readings.bounds(0)[0]
    won = 0
    for q in (rng.random(runs) < 0.3).astype(int):
        s = r.plan.first_line()
        for _ in range(3):
            p = r.plan.inputs[s]
            q = q if p == LOOK or q > B else (OUT if p - 1 == q else LOST)
            if q > B:
                break
            s = r.plan.next_line(s, int(rng.random() < S[q, 1]))
        won += q == OUT
    assert abs(won / runs - 0.901) < 0.008  # five standard errors


def test_perfect_and_blind_sensors():
    """A sensor that shows the state gives the numbers of the solver without readings; one that
    shows nothing gives the best fixed sequence of inputs."""
    rng = np.random.default_rng(6)
    T = MarkovTransitions.from_dense(rng.dirichlet(np.ones(3) * 0.5, (3, 2)))
    safe = [True, True, False]
    sees = IntervalReadings(np.eye(3))
    r = safety_plan(ReadingModel(T, sees, sees), safe, 3, [0.5, 0.3, 0.2])
    np.testing.assert_allclose(r.lower, T.safety_probability(safe, 3).lower, atol=1e-14)
    np.testing.assert_allclose(r.ceiling, r.lower, atol=1e-14)
    blind = ReadingModel(T, IntervalReadings(np.ones((3, 1))))
    r = safety_plan(blind, safe, 3, [0.5, 0.5, 0])
    fixed = [
        T.safety_probability(safe, 3, np.repeat(np.array(u)[:, None], 3, 1)).lower
        for u in product(range(2), repeat=3)
    ]
    assert r.average == pytest.approx(max(np.mean(v[:2]) for v in fixed))


# ----------------------------------------------------------------------- limits and wrong use
def test_limit():
    rng = np.random.default_rng(7)
    m = random_model(rng, n=4, P=3, R=3, wide=True)
    safe, start = [True, True, True, False], np.ones(4) / 4
    with pytest.raises(ValueError, match="limit"):
        safety_plan(m, safe, 3, start, search="all", limit=20)
    r = safety_plan(m, safe, 3, start, limit=20)
    assert not r.best and 0 < r.average <= start @ r.ceiling
    # an exactly known model with too many possible probabilities
    m = random_model(rng, n=4, P=3, R=3)
    r = safety_plan(m, safe, 4, start, search="beliefs", limit=5)
    full = safety_plan(m, safe, 4, start, search="beliefs", limit=5000)
    assert not r.best and full.best and r.average <= full.average + 1e-12


def test_dropped_probabilities_after_the_first_reading_are_reported():
    m = two_rooms()
    m = ReadingModel(m.transitions, m.readings, first=m.readings)
    r = reach_avoid_plan(m, TARGET, None, 1, law(0.5), limit=1, search="beliefs")
    assert not r.best
    r = reach_avoid_plan(m, TARGET, None, 1, law(0.5), limit=2)
    assert r.best and r.average == pytest.approx(0.85)


def test_places_where_nobody_can_succeed_do_not_hide_the_worst_place():
    r = reach_avoid_plan(two_rooms(), TARGET, None, 3, choose="worst")
    assert r.places.tolist() == [True, True, True, False]
    assert r.worst == pytest.approx(0.85)
    r = reach_avoid_plan(two_rooms(), TARGET, None, 3, places=[True] * 4, choose="worst")
    np.testing.assert_allclose(r.lower[:2], [0.85, 0.85])
    assert r.worst == 0


def test_beliefs_when_the_start_is_already_lost():
    """The start has all its probability on an unsafe state, the possible place is another one."""
    rng = np.random.default_rng(9)
    for _ in range(10):
        m = random_model(rng)
        r, full = (
            safety_plan(
                m, [True, True, False], 4, [0, 0, 1], places=[False, True, False],
                choose="worst", search=search,
            )
            for search in ("beliefs", "all")
        )  # fmt: skip
        assert 0.5 * full.worst < r.worst <= full.worst + 1e-12
        lost = safety_plan(m, [True, True, False], 4, [0, 0, 1], search="beliefs")
        assert lost.average == 0


def test_no_input_can_be_applied():
    T = MarkovTransitions.from_dense([[[0, 0]], [[0, 1]]])
    m = ReadingModel(T, IntervalReadings(np.ones((2, 1))))
    for search in ("all", "beliefs"):
        r = reach_avoid_plan(m, [False, True], None, 2, [0.5, 0.5], search=search)
        np.testing.assert_allclose(r.lower, [0, 1])
        r = safety_plan(m, [True, False], 1, [1, 0], search=search)
        assert r.average == 0
        assert safety_plan(m, [True, False], 0, [1, 0], search=search).average == 1


def test_wrong_use():
    m = two_rooms()
    with pytest.raises(ValueError, match="needs start"):
        reach_avoid_plan(m, TARGET, None, 2)
    with pytest.raises(ValueError, match="sum to 1"):
        reach_avoid_plan(m, TARGET, None, 2, [0.5, 0, 0, 0])
    with pytest.raises(ValueError, match="horizon"):
        reach_avoid_plan(m, TARGET, None, 1.5, law(0.5))
    with pytest.raises(ValueError, match="infinitely many"):
        reach_avoid_plan(m, TARGET, None, None, law(0.5), search="all")
    with pytest.raises(ValueError, match="choose"):
        reach_avoid_plan(m, TARGET, None, 2, law(0.5), choose="best")
    with pytest.raises(ValueError, match="search"):
        reach_avoid_plan(m, TARGET, None, 2, law(0.5), search="deep")
    with pytest.raises(ValueError, match="starting place"):
        reach_avoid_plan(m, TARGET, None, 2, places=[False] * 4, choose="worst")
    with pytest.raises(ValueError, match="no distribution"):
        IntervalReadings([[0.2, 0.2]])
    with pytest.raises(ValueError, match="0 <= lower"):
        IntervalReadings([[0.9, 0.1]], [[0.8, 0.2]])
    with pytest.raises(ValueError, match="same shape"):
        IntervalReadings([0.5, 0.5])
    with pytest.raises(ValueError, match="states"):
        ReadingModel(m.transitions, IntervalReadings(np.ones((3, 1))))
    with pytest.raises(ValueError, match="inputs"):
        ReadingModel(m.transitions, IntervalReadings(np.ones((2, 4, 1))))
    with pytest.raises(ValueError, match="first reading"):
        ReadingModel(m.transitions, m.readings, IntervalReadings(np.ones((4, 1))))
    with pytest.raises(ValueError, match="only name the lines"):
        Plan(np.array([0]), np.array([[1, 0]]))
    end = Plan(np.array([-1]), np.array([[0, 0]]))
    with pytest.raises(ValueError, match="has ended"):
        end.next_line(0, 0)
    with pytest.raises(ValueError, match="starts with"):
        PlanTransitions(m, Plan(np.array([-1]), np.array([[0, 0]]), np.array([0, 0])))
    with pytest.raises(ValueError, match="does not have"):
        PlanTransitions(m, Plan(np.array([5]), np.array([[0, 0]])))


def test_tidied_plan_does_the_same():
    rng = np.random.default_rng(8)
    m = random_model(rng)
    for _ in range(20):
        n = 9
        plan = Plan(rng.integers(-1, 2, n), rng.integers(0, n, (n, 2)), int(rng.integers(n)))
        tidy = plan.tidied()
        assert tidy.n_lines <= plan.n_lines and tidy.tidied().n_lines == tidy.n_lines
        a, b = (safety_plan(m, [True, True, False], 5, plan=x).lower for x in (plan, tidy))
        np.testing.assert_allclose(a, b, atol=1e-14)


# --------------------------------------------------------------------------- no time limit
def random_plan_model(rng, width):
    """Four states, two inputs, two readings, a table with three lines; ``width`` 0: exact."""

    def draw(shape):
        c = rng.dirichlet(np.ones(shape[-1]), shape[:-1])
        drop = rng.random(shape) < 0.4
        drop[..., 0] = False
        c = np.where(drop, 0.0, c)
        c /= c.sum(axis=-1, keepdims=True)
        low, high = (width * rng.random(shape) * (c > 0) for _ in range(2))
        return np.clip(c - low, 0, 1), np.clip(c + high, 0, 1)

    lo, hi = draw((4, 2, 4))
    moves = IntervalTransitions.from_dense(lo, hi) if width else MarkovTransitions.from_dense(lo)
    model = ReadingModel(moves, IntervalReadings(*draw((2, 4, 2))))
    plan = Plan(rng.integers(0, 2, 3), rng.integers(0, 3, (3, 2)), 0)
    return model, plan, (lo, model.readings)


def test_plan_transitions_answer_the_questions_without_a_limit():
    rng = np.random.default_rng(0)
    for _ in range(15):
        model, plan, _ = random_plan_model(rng, 0.2)
        both = PlanTransitions(model, plan)
        V, all_pairs = rng.random(both.n_states), np.arange(both.n_states)
        for highest in (False, True):
            ptr, idx, prob = both.extreme(V, highest)
            np.testing.assert_allclose(np.add.reduceat(prob, ptr[:-1]), 1, atol=1e-12)
            got = np.add.reduceat(prob * V[idx], ptr[:-1])
            np.testing.assert_allclose(got, both.mean(V, highest), atol=1e-12)
        above = both.excess(V, V, all_pairs) - (both.mean(V, True) - V)
        assert np.all(above >= -1e-15) and np.all(above < 1e-6)
        # confined: possible exactly when the highest probability of the class is 1
        label = rng.integers(0, 2, both.n_states)
        can, ptr, idx = both.confined(label)
        for c in (0, 1):
            most = both.mean((label == c).astype(float), True)
            np.testing.assert_array_equal(can[label == c], most[label == c] >= 1 - 1e-12)
        np.testing.assert_array_equal(label[idx], np.repeat(label[can], np.diff(ptr)))
        # as part of a larger model
        ask = 1, all_pairs, all_pairs, 2, np.zeros(both.n_states, np.int64)
        wide = rng.random(2 * both.n_states)
        np.testing.assert_allclose(
            both.embedded(*ask).mean(wide), ShiftedTransitions(both, *ask).mean(wide), atol=1e-13
        )


def test_check_without_a_limit_against_linear_equations():
    """Exact probabilities: the pairs (state, line) written out here and solved as equations."""
    rng = np.random.default_rng(1)
    for _ in range(25):
        model, plan, (T, readings) = random_plan_model(rng, 0.0)
        P = np.zeros((12, 12))
        for q, s, q2, y in product(range(4), range(3), range(4), range(2)):
            p = plan.inputs[s]
            P[3 * q + s, 3 * q2 + plan.following[s, y]] += (
                T[q, p, q2] * readings.bounds(p)[0][q2, y]
            )
        goal = np.arange(12) < 3
        P[goal] = np.eye(12)[goal]
        # states that cannot get to the goal have the value 0, the others solve the equations
        can = np.linalg.matrix_power((P + np.eye(12)) > 0, 12)[:, goal].any(axis=1)
        inner = can & ~goal
        value = goal.astype(float)
        value[inner] = np.linalg.solve(
            np.eye(inner.sum()) - P[np.ix_(inner, inner)], P[np.ix_(inner, goal)].sum(axis=1)
        )
        both = PlanTransitions(model, plan)
        r = both.reach_avoid_probability(goal, None, None)
        np.testing.assert_allclose(r.lower, value, atol=1e-7)
        np.testing.assert_allclose(r.upper, value, atol=1e-7)
        assert np.all(r.lower <= value + 1e-12) and np.all(r.upper >= value - 1e-12)


def test_check_without_a_limit_against_many_steps():
    rng = np.random.default_rng(2)
    for _ in range(12):
        model, plan, _ = random_plan_model(rng, 0.2)
        both = PlanTransitions(model, plan)
        goal, avoid = np.arange(12) < 3, (np.arange(12) >= 3) & (np.arange(12) < 6)
        r, some = (both.reach_avoid_probability(goal, avoid, n) for n in (None, 1000))
        assert np.all(r.upper >= some.upper - 1e-10)
        assert np.all(r.lower >= some.lower - 1e-7)
        np.testing.assert_allclose(r.lower, some.lower, atol=1e-3)
        np.testing.assert_allclose(r.upper, some.upper, atol=1e-3)


@pytest.mark.parametrize("tiny", [1e-9, 1e-18, 1e-300])
def test_a_rare_reading_decides_for_ever(tiny):
    """The plan waits; the one reading in a very long time makes it leave the safe place."""
    move = np.zeros((2, 2, 2))
    move[0, 0, 0] = move[0, 1, 1] = move[1, :, 1] = 1
    model = ReadingModel(
        MarkovTransitions.from_dense(move), IntervalReadings([[1 - tiny, tiny], [1, 0]])
    )
    plan = Plan(np.array([0, 1]), np.array([[0, 1], [1, 1]]))
    r = safety_plan(model, [True, False], None, [1, 0], plan=plan)
    assert r.upper[0] <= 1e-6 and r.lower[0] == 0
    r = reach_avoid_plan(model, [False, True], None, None, [1, 0], plan=plan)
    assert r.upper[0] == 1  # it leaves some day


def test_two_rooms_without_a_limit():
    """Look until one room has a lead of enough looks: any chance below 1 can be reached."""
    r = reach_avoid_plan(two_rooms(), TARGET, None, None, law(0.7))
    assert r.horizon is None
    assert 0.9999 < r.average <= 1 and r.plan.n_lines < 60
    r = reach_avoid_plan(two_rooms(0.8, 0.9), TARGET, None, None, law(0.7))
    assert 0.999 < r.average and r.worst > 0.99
    r = reach_avoid_plan(two_rooms(), TARGET, None, None, law(0.7), choose="worst")
    assert r.worst > 0.999


def test_a_lead_of_two_looks_by_hand():
    """Leave when one room leads by two looks: right with 0.85^2 / (0.85^2 + 0.15^2)."""
    plan = Plan(
        np.array([LOOK, LOOK, LOOK, EXIT_A, EXIT_B]),
        np.array([[1, 2], [3, 0], [0, 4], [3, 3], [4, 4]]),
    )
    r = reach_avoid_plan(two_rooms(), TARGET, None, None, law(0.7), plan=plan)
    np.testing.assert_allclose(r.lower[:2], 0.7225 / 0.745, atol=1e-9)  # 0.9698
    np.testing.assert_allclose(r.upper[:2], 0.7225 / 0.745, atol=1e-9)
    r = reach_avoid_plan(two_rooms(0.8, 0.9), TARGET, None, None, law(0.7), plan=plan)
    np.testing.assert_allclose(r.lower[:2], 0.64 / 0.68, atol=1e-9)
    np.testing.assert_allclose(r.upper[:2], 0.81 / 0.82, atol=1e-9)


def test_reached_and_known_without_a_limit():
    """A corridor of four cells with a bump sensor at the end; the parcel belongs to cell 2."""
    move = np.zeros((4, 2, 4))
    for i in range(4):
        move[i, 0, min(i + 1, 3)] += 0.9
        move[i, 1, max(i - 1, 0)] += 0.9
        move[i, :, i] += 0.1
    see = IntervalReadings([[0.9, 0.1]] * 3 + [[0.2, 0.8]])
    m, start = ReadingModel(MarkovTransitions.from_dense(move), see), [0.25] * 4
    goal = [False, False, True, False]
    ten = reach_avoid_plan(m, goal, None, 10, start, must_know=True, search="beliefs")
    r = reach_avoid_plan(m, goal, None, None, start, must_know=True)
    assert ten.average < r.average < 1 and r.average > 0.97
    # being there at some moment is easier: walk to and fro
    assert reach_avoid_plan(m, goal, None, None, start).average == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize(
    "right, start, value", [(1.0, 0.5, 0.75), (1.0, 1.0, 1.0), (0.9, 0.5, 0.75)]
)
def test_safe_for_ever(right, start, value):
    """Two rooms to swap between; the wrong input is fatal half the time. A run that
    survives the first guess knows where it is, so the quality of the sensor does not matter."""
    move = np.zeros((3, 2, 3))
    move[0, 0, 1] = move[1, 1, 0] = move[2, :, 2] = 1
    move[1, 0, [1, 2]] = move[0, 1, [0, 2]] = 0.5
    see = IntervalReadings([[right, 1 - right], [1 - right, right], [0.5, 0.5]])
    m = ReadingModel(MarkovTransitions.from_dense(move), see)
    r = safety_plan(m, [True, True, False], None, [start, 1 - start, 0])
    assert r.average == pytest.approx(value, abs=1e-6)


def test_first_reading_without_a_limit():
    m = two_rooms()
    m = ReadingModel(m.transitions, m.readings, first=m.readings)
    r = reach_avoid_plan(m, TARGET, None, None, law(0.7))
    assert r.average > 0.9999 and np.size(r.plan.start) == 2


def test_robot_that_cannot_see_where_it_is():
    """Andriushchenko et al. 2022, Table 2: 0.21, 0.93, and 0.928 with failing moves."""
    path = Path(__file__).parent.parent / "reproductions" / "uai2022_andriushchenko.py"
    paper = runpy.run_path(str(path))
    assert paper["always_right"]((1, 1), 0.0) == pytest.approx(3 / 14)
    for bad in paper["INNER"]:
        assert paper["best"](bad, 0.0).average == pytest.approx(13 / 14, abs=1e-6)
        assert 0.928 < paper["best"](bad, 0.1).average <= 13 / 14 + 1e-9
    assert paper["best"]((2, 0), 0.0).average == pytest.approx(1, abs=1e-6)


def test_two_rare_chances_in_one_step():
    """A move and a reading of 1e-170 each lead out of the safe set: some day it happens."""
    rare = 1e-170
    move = np.zeros((3, 2, 3))
    move[0, 0] = [1, rare, 0]
    move[1, 0, 0] = move[0, 1, 2] = move[1, 1, 2] = move[2, :, 2] = 1
    model = ReadingModel(
        MarkovTransitions.from_dense(move), IntervalReadings([[1, 0], [1, rare], [1, 0]])
    )
    plan = Plan(np.array([0, 1]), np.array([[0, 1], [1, 1]]))
    r = safety_plan(model, [True, True, False], None, [1, 0, 0], plan=plan)
    assert r.lower[0] == 0 and r.upper[0] < 1e-6
    r = reach_avoid_plan(model, [False, False, True], None, None, [1, 0, 0], plan=plan)
    assert r.upper[0] == 1


@pytest.mark.parametrize("choose", ["average", "worst"])
def test_wide_ranges_do_not_mislead_the_search(choose):
    """Input 0 may never leave, input 1 succeeds with 0.45: the ranges decide."""
    lo, hi = np.zeros((2, 3, 2, 3))
    hi[0, 0, :2] = 1
    lo[0, 1, 1:] = hi[0, 1, 1:] = [0.45, 0.55]
    lo[[1, 2], :, [1, 2]] = hi[[1, 2], :, [1, 2]] = 1
    model = ReadingModel(IntervalTransitions.from_dense(lo, hi), IntervalReadings(np.ones((3, 1))))
    r = reach_avoid_plan(model, [False, True, False], None, None, [1, 0, 0], choose=choose)
    assert r.average == pytest.approx(0.45) and not r.best


def test_no_limit_is_not_worse_than_one_step():
    """Looks that are right with 0.4 to 1 prove nothing; leaving at once succeeds with 0.5."""
    r = reach_avoid_plan(two_rooms(0.4, 1.0), TARGET, None, None, law(0.5))
    assert r.average >= 0.5 - 1e-12


def test_no_limit_when_the_start_is_decided():
    m = two_rooms()
    assert reach_avoid_plan(m, TARGET, None, None, [0, 0, 1, 0]).average == 1
    r = reach_avoid_plan(m, TARGET, [True, False, False, False], None, [1, 0, 0, 0])
    assert r.average == 0
    assert safety_plan(m, [False, True, True, True], None, [1, 0, 0, 0]).average == 0
