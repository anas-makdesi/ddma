"""Finite stochastic models (ddma.core.finite_model.finite_stochastic): the lowest and highest
means, the finite-horizon solvers, published examples, and agreement with the solvers without
probabilities."""

import itertools
from functools import partial

import numpy as np
import pytest
from scipy.optimize import linprog
from test_synthesis import build

from ddma import safety_horizon
from ddma.core import (
    ExplicitTransitions,
    FiniteTransitions,
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
    StochasticTransitions,
    as_finite,
)
from ddma.core.finite_model.finite import _core

BACKENDS = ["numpy", *(["cpp"] if _core is not None else [])]


# ------------------------------------------------------------------ random models
def random_markov(rng, n=9, m=3, density=0.4, blocked=0.2):
    p = rng.random((n, m, n)) * (rng.random((n, m, n)) < density)
    p[np.arange(n)[:, None], np.arange(m), rng.integers(0, n, (n, m))] += 0.1
    p /= p.sum(axis=2, keepdims=True)
    p[rng.random((n, m)) < blocked] = 0
    return p


def random_interval(rng, **kw):
    p = random_markov(rng, **kw)
    r = 0.3 * rng.random(p.shape) * (p > 0)
    return IntervalTransitions.from_dense(np.maximum(p - r, 0), np.minimum(p + r, 1))


def random_clusters(rng, n=9, m=3, blocked=0.2):
    def pair():
        if rng.random() < blocked:
            return []
        w = rng.random(rng.integers(1, 5))
        return [(x, rng.choice(n, rng.integers(1, 5), replace=False).tolist()) for x in w / w.sum()]

    return SetValuedTransitions.from_clusters([[pair() for _ in range(m)] for _ in range(n)])


def random_model(kind, rng, **kw):
    if kind == "markov":
        return MarkovTransitions.from_dense(random_markov(rng, **kw))
    return random_interval(rng, **kw) if kind == "interval" else random_clusters(rng, **kw)


KINDS = ["markov", "interval", "clusters"]


def linear_program(model, k, V, highest):
    """The extreme mean of V over the set of pair k, from the definition of the set."""
    sign = -1 if highest else 1
    if isinstance(model, SetValuedTransitions):
        # one variable per (cluster, member): the part of the cluster's mass that lands there
        ptr, prob, mptr, members = model.table()
        cs = range(ptr[k], ptr[k + 1])
        c = np.concatenate([V[members[mptr[i] : mptr[i + 1]]] for i in cs])
        owner = np.concatenate([np.full(mptr[i + 1] - mptr[i], i) for i in cs])
        A = np.array([owner == i for i in cs], float)
        r = linprog(sign * c, A_eq=A, b_eq=[prob[i] for i in cs], bounds=(0, None))
    else:
        ptr, idx, *b = model.table()
        s = slice(ptr[k], ptr[k + 1])
        lo, hi = b[0][s], b[-1][s]
        bounds = np.column_stack([np.maximum(lo - 1e-12, 0), hi + 1e-12])
        c = V[idx[s]]
        r = linprog(sign * c, A_eq=np.ones((1, c.size)), b_eq=[1], bounds=bounds)
    assert r.status == 0
    return sign * r.fun


@pytest.mark.parametrize("kind", KINDS)
def test_means_match_linear_programs(kind):
    rng = np.random.default_rng(1)
    for _ in range(4):
        model = random_model(kind, rng)
        V = rng.normal(size=model.n_states)
        V[:3] = V[0]  # ties
        pairs = np.flatnonzero(model.enabled_mask)
        for highest in (False, True):
            want = [linear_program(model, k, V, highest) for k in pairs]
            for backend in BACKENDS:
                got = model.mean(V, highest, backend=backend)
                np.testing.assert_allclose(got, want, atol=1e-9)


@pytest.mark.skipif(_core is None, reason="needs the compiled kernel")
@pytest.mark.parametrize("kind", KINDS)
def test_backends_give_the_same_bits(kind):
    rng = np.random.default_rng(2)
    for n in (9, 60):
        model = random_model(kind, rng, n=n)
        V = np.round(rng.random(n), 1)  # many ties
        some = rng.permutation(np.flatnonzero(model.enabled_mask))[:11]
        for pairs, highest in itertools.product((None, some, some[:0]), (False, True)):
            a, b = (model.mean(V, highest, pairs, backend) for backend in ("numpy", "cpp"))
            assert np.array_equal(a, b)
        x, y = (model.safety_probability(V > 0.1, 7, backend=b) for b in ("numpy", "cpp"))
        for name in ("lower", "upper", "policy"):
            assert np.array_equal(getattr(x, name), getattr(y, name))


@pytest.mark.skipif(_core is None, reason="needs the compiled kernel")
@pytest.mark.parametrize("share", [0.05, 0.12, 0.13, 0.6, 1.0])
def test_full_and_sparse_rows_give_the_same_bits(share):
    """The kernel reads a row that holds more than 1/8 of the states in another way than a short
    one; row sums miss 1 by rounding in both directions."""
    rng = np.random.default_rng(int(100 * share))
    for n in (40, 200):
        p = np.where(rng.random((n, 2, n)) < share, rng.random((n, 2, n)), 0.0)
        p[..., 0] += 1e-3
        p /= p.sum(axis=2, keepdims=True)
        w = rng.choice([0.0, 0.5], (n, 2, 1))  # some rows without any freedom
        model = IntervalTransitions.from_dense(p * (1 - w), np.minimum(p * (1 + w), 1.0))
        V = np.round(rng.random(n), 2)
        for highest in (False, True):
            a, b = (model.mean(V, highest, backend=k) for k in ("numpy", "cpp"))
            assert np.array_equal(a, b)


@pytest.mark.skipif(_core is None, reason="needs the compiled kernel")
def test_threads_do_not_change_the_result():
    from ddma.threads import get_num_threads, set_num_threads

    rng = np.random.default_rng(3)
    before = get_num_threads()
    try:
        for kind in KINDS:
            model = random_model(kind, rng, n=300, m=4)
            V = rng.random(300)
            out = []
            for threads in (1, 4):
                set_num_threads(threads)
                out.append(model.mean(V, backend="cpp"))
            assert np.array_equal(*out)
    finally:
        set_num_threads(before)


# ------------------------------------------------------------------ published examples
@pytest.mark.parametrize("backend", BACKENDS)
def test_example_of_the_intervalmdp_paper(backend):
    """The three-state model of mathiesen2024intervalmdp, Sec. 3.1 and Fig. 1; the values for
    10 steps are printed in the documentation of IntervalMDP.jl (function ``solve``)."""
    lower = [[[0, 0.1, 0.2], [0.5, 0.3, 0.1]], [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]]
    upper = [[[0.5, 0.6, 0.7], [0.7, 0.5, 0.3]], [[0.6, 0.5, 0.4], [0.6, 0.5, 0.4]]]
    sink = [[0, 0, 1], [0, 0, 1]]
    model = IntervalTransitions.from_dense([*lower, sink], [*upper, sink])
    r = model.reach_avoid_probability([0, 0, 1], horizon=10, backend=backend)
    np.testing.assert_allclose(r.lower, [0.9597716063999999, 0.9710050144, 1.0], atol=1e-14)


def test_examples_1_and_2_of_gracia_lahijanian():
    """gracia2025beyond, Examples 1 and 2 (Fig. 1): from s1 the five equally likely pieces of
    the noise land in {s1, s2}, ..., {s5, s6}."""
    n = 6
    stay = [[[(1.0, [q])]] for q in range(1, n)]
    model = SetValuedTransitions.from_clusters([[[(0.2, [i, i + 1]) for i in range(5)]], *stay])
    intervals, looser = model.to_intervals()
    ptr, idx, lower, upper = intervals.table()
    # Fig. 1b: every lower bound is 0; the upper bounds are 1/5 (s1, s6) and 2/5 (the others)
    assert looser and idx[:n].tolist() == list(range(n))
    np.testing.assert_allclose(lower[:n], 0)
    np.testing.assert_allclose(upper[:n], [0.2, 0.4, 0.4, 0.4, 0.4, 0.2])

    def lowest(m, states):
        V = np.isin(np.arange(n), np.array(states) - 1).astype(float)
        return m.mean(V, pairs=[0])[0]

    # Example 1: the system enters s5 or s6 with probability at least 1/5, and s4 or s5
    # too, but the interval model allows (1/5, 2/5, 2/5, 0, 0, 0)
    assert lowest(model, [5, 6]) == pytest.approx(0.2)
    assert lowest(model, [4, 5]) == pytest.approx(0.2)
    assert lowest(intervals, [5, 6]) == lowest(intervals, [4, 5]) == 0


# ------------------------------------------------------------------ solvers
@pytest.mark.parametrize("problem", ["safety", "reach_avoid"])
def test_markov_value_is_the_best_over_all_policies(problem):
    """One distribution per pair, brute force: every step-dependent policy, evaluated forward
    with the state distribution."""
    rng = np.random.default_rng(4)
    n, m, N = 3, 2, 3
    for _ in range(3):
        P = random_markov(rng, n=n + 1, m=m, blocked=0)
        model = MarkovTransitions.from_dense(P)
        special = np.arange(n + 1) == n  # the unsafe state, or the target
        avoid = np.arange(n + 1) == n - 1
        if problem == "safety":
            r = model.safety_probability(~special, N)
        else:
            r = model.reach_avoid_probability(special, avoid, N)
        best = np.zeros(n + 1)
        for choice in itertools.product(range(m), repeat=(n + 1) * N):
            policy = np.reshape(choice, (N, n + 1))
            if (
                problem == "safety"
                and policy[:, n].any()
                or problem != "safety"
                and (policy[:, n - 1 :].any())
            ):
                continue  # inputs at decided states do not matter
            D = np.eye(n + 1)  # row q0: distribution of the state, stopped mass kept apart
            hit = np.zeros(n + 1)
            for t in range(N + 1):
                hit += D[:, special].sum(axis=1)
                D[:, special] = 0
                if problem != "safety":
                    D[:, avoid] = 0
                if t < N:
                    D = D @ P[np.arange(n + 1), policy[t]]
            best = np.maximum(best, 1 - hit if problem == "safety" else hit)
        np.testing.assert_allclose(r.lower, best, atol=1e-12)
        np.testing.assert_allclose(r.upper, best, atol=1e-12)


def by_hand(model, safe, N, highest):
    """The safety recursion written with one linear program per pair."""
    V = safe.astype(float)
    for _ in range(N):
        new = np.zeros_like(V)
        for q in np.flatnonzero(safe):
            on = np.flatnonzero(model.enabled_mask[q])
            if on.size:
                k = q * model.n_inputs + on
                new[q] = max(linear_program(model, i, V, highest) for i in k)
        V = new
    return V


@pytest.mark.parametrize("kind", ["interval", "clusters"])
def test_safety_against_a_recursion_with_linear_programs(kind):
    model = random_model(kind, np.random.default_rng(5))
    safe = np.arange(model.n_states) > 5
    r = model.safety_probability(safe, 4)
    np.testing.assert_allclose(r.lower, by_hand(model, safe, 4, False), atol=1e-8)
    np.testing.assert_allclose(r.upper, by_hand(model, safe, 4, True), atol=1e-8)
    assert np.any((r.lower > 0) & (r.lower < r.upper) & (r.upper < 1))


@pytest.mark.parametrize("kind", KINDS)
def test_policy_achieves_lower_and_no_policy_beats_the_bounds(kind):
    rng = np.random.default_rng(6)
    for _ in range(5):
        model = random_model(kind, rng)
        n, N = model.n_states, 5
        target, avoid = np.arange(n) == 0, np.arange(n) == 1
        for solve in (
            partial(model.reach_avoid_probability, target, avoid, N),
            partial(model.safety_probability, ~avoid, N),
        ):
            r = solve()
            again = solve(r.policy)
            np.testing.assert_allclose(again.lower, r.lower, atol=1e-12)
            assert np.all(again.upper <= r.upper + 1e-12) and np.all(again.lower <= again.upper)
            for _ in range(5):
                other = np.argmax(
                    rng.random((N, *model.enabled_mask.shape)) * model.enabled_mask, 2
                )
                s = solve(other)
                assert np.all(s.lower <= r.lower + 1e-12) and np.all(s.upper <= r.upper + 1e-12)
            fixed = np.argmax(model.enabled_mask, 1)
            assert np.array_equal(solve(fixed).lower, solve(np.tile(fixed, (N, 1))).lower)


def test_intervals_contain_the_cluster_model():
    rng = np.random.default_rng(7)
    strict = 0
    for _ in range(10):
        model = random_clusters(rng)
        wide, looser = model.to_intervals()
        # the default (means of indicator functions) finds the same bounds
        generic, _ = StochasticTransitions.to_intervals(model)
        for a, b in zip(wide.table(), generic.table()):
            np.testing.assert_allclose(a, b, atol=1e-12)
        safe = np.arange(model.n_states) > 1
        a, b = (m.safety_probability(safe, 3) for m in (model, wide))
        assert np.all(b.lower <= a.lower + 1e-12) and np.all(a.upper <= b.upper + 1e-12)
        strict += np.any(b.lower < a.lower - 1e-6)
        assert looser
    assert strict > 0


def test_intervals_lose_nothing_with_one_wide_cluster():
    rng = np.random.default_rng(8)
    n = 7
    rows = []
    for _ in range(n):
        a = rng.random(3)
        a /= a.sum()
        rows.append([[(a[0], [2]), (a[1], [2, 4, 5]), (a[2], [5])]])
    model = SetValuedTransitions.from_clusters(rows)
    wide, looser = model.to_intervals()
    assert not looser
    for _ in range(20):
        V = rng.normal(size=n)
        for highest in (False, True):
            np.testing.assert_allclose(model.mean(V, highest), wide.mean(V, highest), atol=1e-12)


def test_safe_for_100_steps_is_not_safe_for_ever():
    model = MarkovTransitions.from_dense([[[0.999, 0.001]], [[0, 1]]])
    r = model.safety_probability([True, False], 100)
    assert r.lower[0] == pytest.approx(0.999**100) and r.lower[0] == pytest.approx(0.905, abs=1e-3)
    assert model.safety_probability([True, False], 20_000).upper[0] < 1e-8


def test_states_without_an_input_and_horizon_zero():
    # state 1 has no input; state 0 moves to 1; state 2 is the target
    model = MarkovTransitions.from_dense([[[0, 1, 0]], [[0, 0, 0]], [[0, 0, 0]]])
    everything = np.ones(3, bool)
    assert model.safety_probability(everything, 0).lower.tolist() == [1, 1, 1]
    assert model.safety_probability(everything, 1).lower.tolist() == [1, 0, 0]
    assert model.safety_probability(everything, 2).upper.tolist() == [0, 0, 0]
    r = model.reach_avoid_probability([False, False, True], horizon=3)
    assert r.lower.tolist() == r.upper.tolist() == [0, 0, 1]
    assert r.policy.shape == (3, 3) and r.policy.tolist() == [[0, -1, -1]] * 3
    both = model.reach_avoid_probability([False, True, False], [False, True, False], 2)
    assert not both.upper.any()  # a state in target and avoid counts as avoid


# ------------------------------------------------------------------ without probabilities
def random_transitions(rng, n=40, m=3):
    rows = [
        np.flatnonzero(rng.random(n) < 0.04) if rng.random() > 0.2 else np.zeros(0, int)
        for _ in range(n * m)
    ]
    size = np.array([r.size for r in rows])
    return ExplicitTransitions(
        (size > 0).reshape(n, m), np.concatenate([[0], np.cumsum(size)]), np.concatenate(rows)
    )


def check_same_winning_sets(T, safe, target, avoid):
    """Lowest probability 1 = winning today, and 0 elsewhere, for every number of steps."""
    model = SetValuedTransitions.from_transitions(T)
    inv, reach = FiniteTransitions.safety(T, safe), T.reach_avoid(target, avoid)
    # after this many steps nothing changes
    N = max(inv.iterations, int(reach.value[reach.winning].max(initial=0)))
    s = model.safety_probability(safe, N)
    assert np.array_equal(s.lower, inv.winning.astype(float))
    r = model.reach_avoid_probability(target, avoid, N)
    assert np.array_equal(r.lower, reach.winning.astype(float))
    for k in (0, 1, 2, 5):
        r = model.reach_avoid_probability(target, avoid, k)
        assert np.array_equal(r.lower, (reach.value <= k).astype(float))
        steps = safety_horizon(T, np.tile(safe, (k + 1, 1)))
        assert np.array_equal(
            model.safety_probability(safe, k).lower, steps.domains[0].astype(float)
        )
    support = model.support()
    assert np.array_equal(support.enabled_mask, T.enabled_mask)
    assert all(
        np.array_equal(support.successors(q, p), np.sort(T.successors(q, p)))
        for q, p in np.argwhere(T.enabled_mask)
    )
    return s.lower, r.lower


def test_same_winning_sets_as_today_random():
    rng = np.random.default_rng(10)
    seen = np.zeros(2)
    for _ in range(20):
        T = random_transitions(rng)
        safe, target = rng.random(40) < 0.9, rng.random(40) < 0.15
        a, b = check_same_winning_sets(T, safe, target, rng.random(40) < 0.1)
        seen += [0 < a.mean() < 1, target.mean() < b.mean() < 1]
    assert np.all(seen > 0)


def test_same_winning_sets_as_today_on_an_abstraction():
    """A learned abstraction of a monotone system with a bounded disturbance."""
    T = as_finite(build(np.random.default_rng(0), nx=(32, 32), nu=9, K=40_000))
    x = (np.stack(np.unravel_index(np.arange(1024), (32, 32)), 1) + 0.5) / 16 - 1
    target = np.all(np.abs(x) < 0.3, axis=1)
    safe, reach = check_same_winning_sets(
        T, np.abs(x[:, 1]) < 0.8, target, np.hypot(x[:, 0] - 0.6, x[:, 1]) < 0.2
    )
    assert 0 < safe.mean() < 1 and target.mean() < reach.mean() < 1


def test_repeated_successors_and_rows_of_disabled_pairs():
    """The table without probabilities may list a successor twice, or rows it then ignores."""
    T = ExplicitTransitions([[True, False], [False, True]], [0, 3, 4, 5, 7], [1, 0, 1, 0, 0, 1, 1])
    model = SetValuedTransitions.from_transitions(T)
    assert np.array_equal(model.enabled_mask, T.enabled_mask)
    assert model.support().successors(0, 0).tolist() == [0, 1]
    assert model.support().successors(1, 1).tolist() == [1]
    assert model.safety_probability([True, True], 3).lower.tolist() == [1, 1]
    assert model.reach_avoid_probability([False, True], horizon=3).lower.tolist() == [0, 1]


# ------------------------------------------------------------------ support, own forms, checks
def test_support_leaves_out_impossible_successors():
    m = MarkovTransitions(1, [0, 2, 3], [0, 1, 1], [1.0, 0.0, 1.0])
    assert m.support().successors(0, 0).tolist() == [0]
    # the lower bound of state 0 leaves no mass for state 1
    i = IntervalTransitions(1, [0, 2, 3], [0, 1, 1], [1.0, 0.0, 1.0], [1.0, 0.5, 1.0])
    assert i.support().successors(0, 0).tolist() == [0]
    c = SetValuedTransitions.from_clusters([[[(1.0, [0]), (0.0, [1])]], [[(1.0, [1])]]])
    assert c.support().successors(0, 0).tolist() == [0]
    with pytest.raises(TypeError):
        as_finite(m)  # probabilities are never dropped silently


class NearNominal(StochasticTransitions):
    """All distributions within total variation r of a nominal one (a form ddma lacks)."""

    def __init__(self, nominal, r):
        self.nominal, self.r = nominal, r

    n_states = property(lambda self: self.nominal.shape[0])
    n_inputs = property(lambda self: self.nominal.shape[1])
    enabled_mask = property(lambda self: self.nominal.any(axis=2))

    def support(self):
        n, m = self.n_states, self.n_inputs
        rows = np.arange(n * m + 1) * n
        return ExplicitTransitions(self.enabled_mask, rows, np.tile(np.arange(n), n * m))

    def mean(self, V, highest=False, pairs=None, backend="auto"):
        V, pairs = self._values(V), self._pairs(pairs)
        sign = -1 if highest else 1
        order = np.argsort(-sign * V)  # mass is taken from the worst states first
        p = self.nominal.reshape(-1, self.n_states)[pairs][:, order]
        moved = np.clip(self.r - (np.cumsum(p, 1) - p), 0, p)
        return (p - moved) @ V[order] + moved.sum(1) * V[order[-1]]


def test_a_new_form_only_answers_the_mean():
    P = random_markov(np.random.default_rng(11), blocked=0)
    exact, near = MarkovTransitions.from_dense(P), NearNominal(P, 0.1)
    safe = np.arange(P.shape[0]) > 1
    a, b = exact.safety_probability(safe, 4), near.safety_probability(safe, 4)
    assert np.all(b.lower < a.lower + 1e-12) and np.all(a.upper < b.upper + 1e-12)
    assert np.any(b.lower < a.lower - 1e-3)
    zero = NearNominal(P, 0.0).safety_probability(safe, 4)
    np.testing.assert_allclose(zero.lower, a.lower, atol=1e-12)
    wide, looser = near.to_intervals()
    c = wide.safety_probability(safe, 4)
    assert looser and np.all(c.lower <= b.lower + 1e-12) and np.all(b.upper <= c.upper + 1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rounding_of_the_sums(backend):
    tenth = np.full(10, 0.1)  # adds up to 1 - 1e-16
    m = MarkovTransitions(1, np.arange(11) * 10, np.tile(np.arange(10), 10), np.tile(tenth, 10))
    r = m.safety_probability(np.ones(10, bool), 1000, backend=backend)
    np.testing.assert_allclose(r.lower, 1, atol=1e-12)
    assert r.upper.max() <= 1
    e = 5e-10  # bounds that miss a sum of 1: never in favour of the side asked for
    for s in (1 - e, 1 + e):
        i = IntervalTransitions(1, [0, 2, 3], [0, 1, 1], [0.5 * s, 0.5 * s, 1], [0.5 * s] * 2 + [1])
        V = np.array([0.25, 1.0])
        lo, hi = (i.mean(V, h, [0], backend)[0] for h in (False, True))
        assert lo <= 0.625 <= hi and hi - lo < 1e-9


GOOD = {"n_inputs": 1, "ptr": [0, 2, 3], "idx": [0, 1, 1]}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"n_inputs": 3}, "n_states \\* n_inputs"),
        ({"n_inputs": 0}, "n_states \\* n_inputs"),
        ({"ptr": [0, 3, 2]}, "not decrease"),
        ({"ptr": [0.0, 2.0, 3.0]}, "integer"),
        ({"idx": [0, 1]}, "3 entries"),
        ({"idx": [0, 2, 1]}, "state numbers"),
        ({"idx": [1, 0, 1]}, "increasing"),
        ({"idx": [1, 1, 1]}, "increasing"),
        ({"prob": [0.5, 0.4, 1]}, "sum to 0.9"),
        ({"prob": [1.5, -0.5, 1]}, "between 0 and 1"),
        ({"prob": [np.nan, 0.5, 1]}, "between 0 and 1"),
        ({"prob": [0.5, 0.5]}, "3 entries"),
    ],
)
def test_markov_refuses(change, message):
    good = {**GOOD, "prob": [0.5, 0.5, 1]}
    MarkovTransitions(**good)
    with pytest.raises(ValueError, match=message):
        MarkovTransitions(**{**good, **change})


@pytest.mark.parametrize(
    "lower, upper, message",
    [
        ([0.6, 0.0, 1], [0.5, 1.0, 1], "exceeds"),
        ([0.6, 0.6, 1], [1.0, 1.0, 1], "no distribution"),
        ([0.0, 0.0, 1], [0.4, 0.5, 1], "no distribution"),
        ([0.0, 0.0, 1], [0.4, 1.5, 1], "between 0 and 1"),
    ],
)
def test_intervals_refuse(lower, upper, message):
    with pytest.raises(ValueError, match=message):
        IntervalTransitions(**GOOD, lower=lower, upper=upper)


def test_other_refusals():
    with pytest.raises(ValueError, match="exceeds"):
        IntervalTransitions.from_dense([[[1.0, 0.2]], [[0, 1.0]]], [[[1.0, 0.0]], [[0, 1.0]]])
    with pytest.raises(ValueError, match="between 0 and 1"):
        IntervalTransitions.from_dense([[[1.0, -1.0]], [[0, 1.0]]], [[[1.0, 0.0]], [[0, 1.0]]])
    with pytest.raises(ValueError, match="shape"):
        MarkovTransitions.from_dense(np.eye(2))
    with pytest.raises(ValueError, match="at least one state"):
        SetValuedTransitions(1, [0, 1], [1.0], [0, 0], [])
    with pytest.raises(ValueError, match="same number of inputs"):
        SetValuedTransitions.from_clusters([[[(1, [0])]], []])
    model = MarkovTransitions.from_dense([[[0.5, 0.5], [0, 0]], [[0, 1], [0, 1]]])
    with pytest.raises(ValueError, match="not enabled"):
        model.mean([0, 1], pairs=[1])
    with pytest.raises(ValueError, match="finite"):
        model.mean([0, np.inf])
    safe = [True, True]
    for horizon in (-1, 1.5):
        with pytest.raises(ValueError, match="horizon"):
            model.safety_probability(safe, horizon)
    for policy, message in (
        ([1, 0], "not enabled"),
        ([-1, 0], "no input"),
        ([2, 0], "no input"),
        ([[0, 0]], "shape"),
        ([0.0, 0.0], "integers"),
    ):
        with pytest.raises(ValueError, match=message):
            model.safety_probability(safe, 2, policy)
