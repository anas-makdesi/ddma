"""Finite stochastic models without a time limit (ddma.core.goal.unlimited, R-0095)."""

import itertools
from fractions import Fraction

import numpy as np
import pytest
from test_finite_stochastic import KINDS, random_model
from test_synthesis import build

from ddma.core import (
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
    StochasticTransitions,
    as_finite,
)
from ddma.core.goal import unlimited as module


def intervals(moves, n, m=1):
    """An interval model from ``{(q, p, target): (lower, upper)}``."""
    lower, upper = np.zeros((2, n, m, n))
    for key, (a, b) in moves.items():
        lower[key], upper[key] = a, b
    return IntervalTransitions.from_dense(lower, upper)


# ------------------------------------------------------------------ examples with known values
def test_safe_for_ever_is_not_safe_for_long():
    """Safe with probability 0.999 per step: 0.905 for 100 steps, 0 for ever."""
    model = MarkovTransitions.from_dense([[[0.999, 0.001]], [[0, 1]]])
    assert model.safety_probability([1, 0], 100).lower[0] == pytest.approx(0.999**100)
    r = model.safety_probability([1, 0], None)
    assert r.lower[0] == r.limit[0] == r.upper[0] == 0
    assert r.horizon is None and r.policy.tolist() == [0, -1]


def test_a_leak_far_below_any_stopping_tolerance():
    """One step changes the value by 1e-13, yet the run fails for certain."""
    model = MarkovTransitions.from_dense([[[1 - 1e-13, 1e-13]], [[0, 1]]])
    assert model.safety_probability([1, 0], None).upper[0] == 0


@pytest.mark.parametrize("wait", [(1, 1), (0, 1)])
def test_reachability_example_of_bahmani_et_al(wait):
    """bahmani2026automata, Fig. 1 (right): waiting (input 0) keeps the upper value of plain
    value iteration at 1; the value is 0.1."""
    moves = {(0, 0, 0): wait, (0, 1, 1): (0.1, 0.1), (0, 1, 2): (0.9, 0.9)}
    moves |= {(1, 0, 1): (1, 1), (2, 0, 2): (1, 1)}
    if wait == (0, 1):  # the adversary may also give the target away while waiting
        moves[0, 0, 1] = (0, 1)
    r = intervals(moves, 3, 2).reach_avoid_probability([0, 1, 0], horizon=None)
    assert r.policy[0] == 1
    np.testing.assert_allclose([r.lower[0], r.limit[0]], 0.1, atol=1e-11)
    assert r.upper[0] == pytest.approx(0.1 if wait == (1, 1) else 1.0)


def test_the_good_set_recipe_loses_probability():
    """The Büchi example of bahmani2026automata, Fig. 1 (left), read as a safety problem: input
    0 at state 1 lets the adversary stay (safe) or move to state 0, which is lost with
    probability 1/3; input 1 is lost with probability 2/3. Input 0 guarantees 2/3, although
    the adversary can keep the run away from the surely safe set {3} for ever; the largest
    guaranteed probability of *reaching* that set is only 1/3."""
    third = 1 / 3
    model = intervals(
        {
            (0, 0, 3): (2 * third, 2 * third),
            (0, 0, 2): (third, third),
            (1, 0, 0): (0, 1),
            (1, 0, 1): (0, 1),
            (1, 1, 3): (third, third),
            (1, 1, 2): (2 * third, 2 * third),
            (2, 0, 2): (1, 1),
            (3, 0, 3): (1, 1),
        },
        4,
        2,
    )
    safe = np.array([1, 1, 0, 1], bool)
    r = model.safety_probability(safe, None)
    np.testing.assert_allclose(r.lower, [2 * third, 2 * third, 0, 1], atol=1e-11)
    assert r.policy[1] == 0
    np.testing.assert_allclose(r.limit, r.lower, atol=1e-11)
    good = r.lower == 1
    assert good.tolist() == [False, False, False, True]
    recipe = model.reach_avoid_probability(good, ~safe, horizon=None)
    np.testing.assert_allclose(recipe.lower[1], third, atol=1e-11)


def test_gambler():
    """Fair and biased random walks between 0 and n: the classical ruin probabilities."""
    n = 40
    for up in (0.5, 0.45):
        P = np.zeros((n + 1, 1, n + 1))
        P[0, 0, 0] = P[n, 0, n] = 1
        q = np.arange(1, n)
        P[q, 0, q + 1], P[q, 0, q - 1] = up, 1 - up
        r = MarkovTransitions.from_dense(P).reach_avoid_probability(
            np.arange(n + 1) == n, horizon=None
        )
        s = (1 - up) / up
        k = np.arange(n + 1)
        want = k / n if up == 0.5 else (1 - s**k) / (1 - s**n)
        assert np.all(r.lower <= want + 1e-15) and np.all(r.upper >= want - 1e-15)
        np.testing.assert_allclose(r.lower, want, atol=1e-8)
        np.testing.assert_allclose(r.upper, want, atol=1e-8)


# ------------------------------------------------------------------ random models
def problems(kind, seed, runs):
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        n = int(rng.integers(5, 11))
        model = random_model(kind, rng, n=n, m=int(rng.integers(1, 4)))
        target = rng.random(n) < 0.2
        avoid = (rng.random(n) < 0.2) & ~target
        yield model, target, avoid


@pytest.mark.parametrize("kind", KINDS)
def test_bounds_meet_and_agree_with_long_horizons(kind):
    """``lower`` (one controller) and ``limit`` (one adversary) enclose the value and meet. The
    N-step values approach it from below for reaching and from above for safety."""
    close = 0
    for model, target, avoid in problems(kind, 5, 25):
        reach = model.reach_avoid_probability(target, avoid, None)
        safe = model.safety_probability(~avoid, None)
        for r, f, args, sign in (
            (reach, model.reach_avoid_probability, (target, avoid), 1),
            (safe, model.safety_probability, (~avoid,), -1),
        ):
            assert np.all(r.lower <= r.limit + 1e-12) and np.all(r.limit <= r.upper)
            assert np.max(r.limit - r.lower) < 1e-8
            steps = f(*args, 300)
            assert np.all(sign * (steps.lower - r.limit) <= 1e-9)
            assert np.all(sign * (steps.upper - r.upper) <= 1e-9)
            if np.max(np.abs(f(*args, 250).lower - steps.lower)) < 1e-12:
                np.testing.assert_allclose(steps.lower, r.lower, atol=1e-7)
                close += 1
            # the controller keeps its promise when it is evaluated alone
            free = r.policy >= 0
            policy = np.where(free, r.policy, 0)
            again = f(*args, None, policy)
            np.testing.assert_allclose(again.lower, r.lower, atol=1e-8)
            assert np.array_equal(again.policy, r.policy)
            assert np.all(sign * (f(*args, 300, policy).lower - again.limit) <= 1e-9)
    assert close > 10


def markov_chain_value(P, goal):
    """Reach probability of a Markov chain by its definition: the smallest solution, after
    setting states that cannot reach the goal to 0."""
    n = len(P)
    can = goal.copy()
    for _ in range(n):
        can |= (P > 0) @ can > 0
    x = goal.astype(float)
    k = np.flatnonzero(can & ~goal)
    x[k] = np.linalg.solve(np.eye(k.size) - P[np.ix_(k, k)], P[np.ix_(k, goal)].sum(axis=1))
    return x


def corners(model, k):
    """All extreme distributions of a cluster pair."""
    ptr, prob, mptr, members = model.table()
    cs = range(ptr[k], ptr[k + 1])
    for land in itertools.product(*(members[mptr[c] : mptr[c + 1]] for c in cs)):
        yield np.bincount(land, weights=prob[list(cs)], minlength=model.n_states)


def test_values_equal_enumeration():
    """All stationary controllers against all stationary adversaries on small models."""
    rng = np.random.default_rng(8)
    n, m = 4, 2
    for _ in range(12):

        def pair():
            w = rng.dirichlet(np.ones(2))
            return [(x, rng.choice(n, rng.integers(1, 3), replace=False).tolist()) for x in w]

        model = SetValuedTransitions.from_clusters([[pair() for _ in range(m)] for _ in range(n)])
        goal = np.arange(n) == 0
        answers = [list(corners(model, k)) for k in range(n * m)]
        low, high = np.zeros(n), np.zeros(n)
        safe_low = np.zeros(n)
        for inputs in itertools.product(range(m), repeat=n - 1):
            rows = [answers[(q + 1) * m + p] for q, p in enumerate(inputs)]
            values = np.array(
                [
                    markov_chain_value(np.array([np.eye(n)[0], *c]), goal)
                    for c in itertools.product(*rows)
                ]
            )
            low = np.maximum(low, values.min(axis=0))
            high = np.maximum(high, values.max(axis=0))
            safe_low = np.maximum(safe_low, 1 - values.max(axis=0))
        r = model.reach_avoid_probability(goal, horizon=None)
        np.testing.assert_allclose(r.lower, low, atol=1e-9)
        np.testing.assert_allclose(r.upper, high, atol=1e-9)
        s = model.safety_probability(~goal, None)
        np.testing.assert_allclose(s.lower, safe_low, atol=1e-9)


def test_without_probabilities_these_are_the_winning_sets():
    """On a learned abstraction ``lower`` is 1 exactly on today's winning sets, 0 elsewhere."""
    finite = as_finite(build(np.random.default_rng(0), nx=(32, 32), nu=9, K=40_000))
    x = (np.stack(np.unravel_index(np.arange(1024), (32, 32)), 1) + 0.5) / 16 - 1
    model = SetValuedTransitions.from_transitions(finite)
    safe = np.abs(x[:, 1]) < 0.8
    target = np.all(np.abs(x) < 0.3, axis=1)
    avoid = np.hypot(x[:, 0] - 0.6, x[:, 1]) < 0.2
    for r, won in (
        (model.safety_probability(safe, None), finite.safety(safe).winning),
        (
            model.reach_avoid_probability(target, avoid, None),
            finite.reach_avoid(target, avoid).winning,
        ),
    ):
        assert 0 < np.mean(won) < 1
        assert np.array_equal(r.lower, np.asarray(won, float))
        assert np.array_equal(r.limit, r.lower)


# ------------------------------------------------------------------ the parts
@pytest.mark.parametrize("kind", KINDS)
def test_extreme_distributions_attain_the_means(kind):
    rng = np.random.default_rng(4)
    for _ in range(5):
        model = random_model(kind, rng)
        pairs = rng.permutation(np.flatnonzero(model.enabled_mask))
        V = np.round(rng.random(model.n_states), 1)
        lower, upper = (
            model.to_intervals()[0].mean(np.eye(model.n_states)[q], high, pairs)
            for q in [0]
            for high in (False, True)
        )
        for highest in (False, True):
            ptr, idx, prob = model.extreme(V, highest, pairs)
            row = np.repeat(np.arange(pairs.size), np.diff(ptr))
            assert np.all(prob >= 0)
            np.testing.assert_allclose(np.bincount(row, prob), 1, atol=1e-14)
            np.testing.assert_allclose(
                np.bincount(row, prob * V[idx]), model.mean(V, highest, pairs), atol=1e-14
            )
            at0 = np.bincount(row, prob * (idx == 0))
            assert np.all(at0 >= lower - 1e-12) and np.all(at0 <= upper + 1e-12)
        assert model.extreme(V, pairs=pairs[:0])[0].tolist() == [0]


@pytest.mark.parametrize("kind", KINDS)
def test_confined_agrees_with_the_means(kind):
    """A pair can keep the label exactly when the highest probability of the label is 1."""
    rng = np.random.default_rng(6)
    seen = 0
    for _ in range(20):
        model = random_model(kind, rng, **({} if kind == "clusters" else {"density": 0.15}))
        label = rng.integers(0, 2, model.n_states)
        pairs = np.flatnonzero(model.enabled_mask)
        can, ptr, idx = model.confined(label)
        own = label[pairs // model.n_inputs]
        for c in (0, 1):
            most = model.mean((label == c).astype(float), True, pairs[own == c])
            assert np.array_equal(can[own == c], most > 1 - 1e-12)
        start = np.repeat(pairs[can] // model.n_inputs, np.diff(ptr))
        assert np.all(label[start] == label[idx])
        some = rng.permutation(pairs.size)[:7]
        assert np.array_equal(model.confined(label, pairs[some])[0], can[some])
        seen += can.sum()
    assert seen
    with pytest.raises(ValueError, match="entries"):
        model.confined([0])


def test_a_failed_check_gives_the_trivial_bound(monkeypatch):
    """The claims rest on the check alone: with wrong candidates only 0 and 1 are left."""
    model = MarkovTransitions.from_dense([[[0.5, 0.2, 0.3]], [[0, 1, 0]], [[0, 0, 1]]])
    target = [0, 1, 0]
    r = model.reach_avoid_probability(target, horizon=None)
    assert r.lower[0] == pytest.approx(0.4) and r.upper[0] == pytest.approx(0.4)
    solve = module._solve
    for wrong, bounds in ((0.1, (0, None)), (-0.1, (None, 1)), (np.nan, (0, 1))):
        monkeypatch.setattr(module, "_solve", lambda *a, w=wrong: solve(*a) + w)
        r = model.reach_avoid_probability(target, horizon=None)
        assert r.lower[0] <= 0.4 + 1e-9 and r.upper[0] >= 0.4 - 1e-9
        for got, want in zip((r.lower[0], r.upper[0]), bounds, strict=True):
            assert want is None or got == want


# ------------------------------------------------------------------ rounding and slow states
def test_a_goal_many_steps_away():
    """Input 0 waits, input 1 moves one state on: the goal is reached for certain."""
    n, q = 1500, np.arange(1500)
    ptr = np.arange(2 * n + 1)
    idx = np.column_stack([q, np.minimum(q + 1, n - 1)]).ravel()
    model = MarkovTransitions(2, ptr, idx, np.ones(2 * n))
    r = model.reach_avoid_probability(q == n - 1, horizon=None)
    assert np.all(r.lower == 1) and np.all(r.policy[:-1] == 1)


def test_a_slow_state_does_not_spoil_the_others():
    """State 3 takes 5e12 steps on average, so its own bounds are lost; state 0, which gets to
    it with probability 0.5, keeps the half that does not depend on it."""
    P = np.zeros((4, 1, 4))
    P[0, 0, [1, 3]] = 0.5
    P[1, 0, 1] = P[2, 0, 2] = 1
    P[3, 0] = [0, 1e-13, 1e-13, 1 - 2e-13]
    model = MarkovTransitions.from_dense(P)
    r = model.reach_avoid_probability([0, 1, 0, 0], horizon=None)
    assert r.lower[0] == pytest.approx(0.5)
    r = model.safety_probability([1, 1, 0, 1], None)
    assert r.lower[0] == pytest.approx(0.5)


def test_safety_does_not_pick_a_small_leak():
    """Input 0 leaks 1e-12 per step for ever (safe with probability 0), input 1 gives 0.5."""
    P = np.zeros((3, 2, 3))
    P[0, 0], P[0, 1] = [1 - 1e-12, 0, 1e-12], [0, 0.5, 0.5]
    P[1, :, 1] = P[2, :, 2] = 1
    r = MarkovTransitions.from_dense(P).safety_probability([1, 1, 0], None)
    assert r.policy[0] == 1 and r.lower[0] == pytest.approx(0.5)


@pytest.mark.parametrize("parts", [[0.1] * 10, [0.7, 0.2, 0.1], [1 / 3] * 3])
def test_lower_bounds_that_sum_to_one_leave_nothing(parts):
    """Ten times 0.1 is 1 - 1.1e-16 when added up in order. The rest is rounding, not a chance
    to reach the unsafe state, whose upper bound is 1."""
    n = len(parts)
    moves = {(q, 0, t): (p, p) for q in range(n) for t, p in enumerate(parts)}
    moves |= {(q, 0, n): (0, 1) for q in range(n)} | {(n, 0, n): (1, 1)}
    model = intervals(moves, n + 1)
    r = model.safety_probability(np.arange(n + 1) < n, None)
    assert np.all(r.lower[:n] == 1)
    assert not model.reach_avoid_probability(np.arange(n + 1) == n, horizon=None).upper[:n].any()


def test_rare_moves_keep_the_upper_bound_above_the_exact_value():
    """State 0 waits, or moves with a probability between 1e-15 and 1e-6 and then prefers the
    goal. The best value is the ratio of two tiny numbers, p / (1 - upper bound of staying),
    computed here in fractions. The probability of moving on lost its digits next to 1."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        p = 10.0 ** rng.uniform(-15, -6)
        q = p * rng.uniform(0.3, 3)
        stay = 1 - (p + q)
        model = intervals(
            {(0, 0, 0): (1, 1), (0, 1, 0): (0, stay), (0, 1, 1): (0, p), (0, 1, 2): (0, 1),
             (1, 0, 1): (1, 1), (2, 0, 2): (1, 1)}, 3, 2,
        )  # fmt: skip
        exact = Fraction(p) / (1 - Fraction(stay))
        U = module.highest_reach(model, np.array([0, 1]), np.array([False, True, False]))[0]
        assert Fraction(float(U)) >= exact
        assert U < 1 or p < 1e-13
        assert U <= float(exact) + 1e-2 or U == 1


def test_extreme_keeps_tiny_probabilities_to_full_accuracy():
    """Mass is given out from the best successor on; what the last one gets is compared with
    fractions."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        tiny = 10.0 ** rng.uniform(-14, -6, 2)
        stay = 1 - tiny.sum()
        model = intervals({(0, 0, 0): (0, stay), (0, 0, 1): (0, tiny[0]), (0, 0, 2): (0, 1),
                           (1, 0, 1): (1, 1), (2, 0, 2): (1, 1)}, 3)  # fmt: skip
        ptr, idx, prob = model.extreme(np.array([0.5, 1.0, 0.0]), True, np.array([0]))
        got = dict(zip(idx.tolist(), prob.tolist()))
        rest = 1 - Fraction(stay) - Fraction(tiny[0])
        assert got[1] == tiny[0] and got[0] == stay
        assert got.get(2, 0.0) == pytest.approx(max(float(rest), 0.0), rel=1e-12, abs=1e-30)


def test_the_goal_may_be_given_as_numbers():
    model = MarkovTransitions.from_dense([[[0.5, 0.2, 0.3]], [[0, 1, 0]], [[0, 0, 1]]])
    for goal in ([0, 1, 0], np.array([0, 1, 0]), np.array([False, True, False])):
        for bound in (module.lowest_reach, module.highest_reach):
            assert bound(model, np.arange(3), goal)[0] == pytest.approx(0.4)


def test_edge_cases():
    model = MarkovTransitions.from_dense([[[0, 1, 0]], [[0, 0, 0]], [[0, 0, 1]]])
    # state 1 has no input: the run fails there unless the target is reached
    assert model.safety_probability([1, 1, 1], None).lower.tolist() == [0, 0, 1]
    assert model.reach_avoid_probability([0, 1, 0], horizon=None).lower.tolist() == [1, 1, 0]
    assert model.reach_avoid_probability([0, 0, 1], horizon=None).upper.tolist() == [0, 0, 1]
    for empty in ([0, 0, 0],):
        assert not model.reach_avoid_probability(empty, horizon=None).upper.any()
        assert not model.safety_probability(empty, None).upper.any()
    # a state in both sets counts as avoid
    assert not model.reach_avoid_probability([0, 1, 0], [0, 1, 0], None).upper.any()
    with pytest.raises(ValueError, match="shape"):
        model.safety_probability([1, 1, 1], None, [[0, 0, 0]])

    class OnlyMean(StochasticTransitions):
        n_states, n_inputs, enabled_mask = 1, 1, np.ones((1, 1), bool)

    with pytest.raises(NotImplementedError, match="extreme"):
        OnlyMean().extreme([0])
    with pytest.raises(NotImplementedError, match="confined"):
        OnlyMean().confined([0])
