"""Goals without a time limit on systems with random modes (R-0300)."""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from test_random_modes import (
    GRID,
    HOT,
    KNOWN,
    KNOWN_LAW,
    LAWS,
    POINTS,
    SOME,
    _by_points,
    _convex,
    _mode,
    _model,
    _system,
)

from ddma import core
from ddma.core import (
    FinitePointPartition,
    JumpSystem,
    ModeTransitions,
    SampledNoise,
    interval_abstraction,
    random_mode_abstraction,
)
from ddma.core.finite_model.finite_stochastic import (
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
    StochasticTransitions,
)
from ddma.core.finite_model.random_modes import _corners, _exact_corners
from ddma.methods.credible_set_abstraction import OverlapTransitions
from ddma.methods.jump_abstraction import JumpTransitions
from ddma.methods.product_form import MarginalRows, MixtureTransitions, ProductTransitions
from ddma.methods.target_point_abstraction import target_point_abstraction
from ddma.methods.target_set_abstraction import target_set_abstraction
from ddma.methods.wasserstein_abstraction import WassersteinBall, wasserstein_abstraction
from ddma.synthesis.finite_traces import prefix_automaton
from ddma.synthesis.random_goals import automaton_bounds

pytest.importorskip("scipy")
GOAL = core.Box([-0.6, -0.5], [0.6, 0.5])


# ------------------------------------------------------------------ against every adversary
def _reach(P, goal):
    """The exact probability to reach ``goal`` in each Markov chain of ``P`` (chains, n, n)."""
    n = goal.size
    can = np.broadcast_to(goal, (len(P), n)).copy()
    for _ in range(n):
        can |= (P[:, :, :] * can[:, None, :]).sum(axis=2) > 0
    move = P * (can & ~goal)[:, :, None]
    rest = np.eye(n) - move * (can & ~goal)[:, None, :]
    b = (move * goal).sum(axis=2) + goal
    return np.linalg.solve(rest, b[:, :, None])[:, :, 0]


def _laws(lo, hi, parts, z, s, product):
    """All corner distributions of the state ``(z, s)`` of a model with one input."""
    ends = [_corners(*(v[z, s] for v in part)) for part in parts]
    if product == "shared":
        ends = [[g] * len(lo) for g in ends[z]]
    else:
        ends = itertools.product(*[ends[z]] * len(lo))
    return [
        np.concatenate([p * g for p, g in zip(t, land)])
        for land in ends for t in _corners(lo[z], hi[z])
    ]  # fmt: skip


def _some_zero(rng, shape):
    """Random intervals of distributions with many lower bounds 0 and some upper bounds 0."""
    p = rng.dirichlet(np.ones(shape[-1]), shape[:-1]) * (rng.random(shape) < 0.6)
    p[..., 0] += p.sum(axis=-1) == 0
    p /= p.sum(axis=-1, keepdims=True)
    wide = rng.choice([0.0, 0.3, 1.0], shape[:-1] + (1,))
    return np.maximum(p - wide, 0), np.where(p > 0, np.minimum(p + wide, 1), 0)


@pytest.mark.parametrize("product", ModeTransitions.PRODUCTS)
@pytest.mark.parametrize("seed", range(12))
def test_against_every_adversary(seed, product):
    """Two modes and two cells, one input: the lowest and the highest probability over all
    adversaries that pick one corner distribution per state."""
    rng = np.random.default_rng(seed)
    M = S = 2
    lo, hi = _some_zero(rng, (M, M))
    # the landing tables, (M, S, S); each mode has its own
    g_lo, g_hi = _some_zero(rng, (M, S, S))
    parts = [IntervalTransitions.from_dense(g_lo[z][:, None], g_hi[z][:, None]) for z in range(M)]
    chances = tuple(v[:, None, None, None, :] for v in (lo, hi))
    model = ModeTransitions(None, parts, product, chances=chances, actions=np.ones((M, 1), bool))
    tables = [(np.stack([g_lo[z]] * M), np.stack([g_hi[z]] * M)) for z in range(M)]
    laws = [_laws(lo, hi, tables, z, s, product) for z in range(M) for s in range(S)]
    goal = np.zeros(M * S, bool)
    goal[rng.integers(M * S)] = True
    q = [laws[i] if not goal[i] else laws[i][:1] for i in range(M * S)]
    chains = np.array(list(itertools.islice(itertools.product(*q), 300_000)))
    assert len(chains) == np.prod([len(v) for v in q])
    value = _reach(chains, goal)
    b = model.reach_avoid_probability(goal, horizon=None)
    np.testing.assert_allclose(b.lower, value.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(b.upper, value.max(axis=0), atol=1e-6)
    safe = model.safety_probability(~goal, horizon=None)
    np.testing.assert_allclose(safe.lower, 1 - value.max(axis=0), atol=1e-6)
    np.testing.assert_allclose(safe.upper, 1 - value.min(axis=0), atol=1e-6)


def test_the_coin_without_a_time_limit():
    """The example of R-0284 and R-0300: a fair coin picks the mode, the adversary the side. The
    run ends when it is at (0, left) or (1, right). With one landing for both modes this happens
    in the end with probability 1; with one landing per mode the adversary prevents it for ever."""
    free = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.ones((2, 1, 2)))
    coin = MarkovTransitions.from_dense(np.full((2, 1, 2), 0.5))
    goal = np.array([True, False, False, True])
    shared, factored = (ModeTransitions(coin, [free, free], p) for p in ("shared", "factored"))
    np.testing.assert_allclose(shared.reach_avoid_probability(goal, horizon=None).lower, 1.0)
    lowest = factored.reach_avoid_probability(goal, horizon=None).lower
    np.testing.assert_allclose(lowest, goal.astype(float))
    stay = np.array([True, True, False, True])  # (1, left) is unsafe
    np.testing.assert_allclose(
        shared.safety_probability(stay, horizon=None).upper[[0, 1, 3]], 1.0
    )  # the side "right" is safe for ever, whatever the coin says


# ------------------------------------------------------------------ rounding
@pytest.mark.parametrize("n", [2, 3, 4])
def test_exact_corners(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        p = rng.dirichlet(np.ones(n))
        lo, hi = np.maximum(p - 0.2, 0), np.minimum(p + rng.choice([0, 0.2]), 1)
        got, want = _exact_corners(lo, hi), np.array(_corners(lo, hi))
        near = np.abs(got[:, None] - want[None]).max(axis=2)
        assert near.min(axis=0).max() < 1e-12 and near.min(axis=1).max() < 1e-12
    tiny = _exact_corners(np.array([0.0, 0.0]), np.array([1.0, 1e-17]))
    assert sorted(tiny[:, 1]) == [0.0, 1e-17]


def _leak(p, to):
    """Cell 0 stays, or leaves to the cells ``to`` with probability ``p`` each; cells 1 and 2 are
    ends; cell 3 leads to 1 or 2 with probability 1/2."""
    P = np.zeros((4, 1, 4))
    P[0, 0, 0], P[0, 0, to] = 1.0, p
    P[1, 0, 1] = P[2, 0, 2] = 1.0
    P[3, 0, [1, 2]] = 0.5
    return P


def _with_exit(P):
    """A second input in cell 0 that leads to the ends with probability 1/2 each."""
    out = np.concatenate([P, P], axis=1)
    out[0, 1] = P[3, 0]
    return MarkovTransitions.from_dense(out)


@pytest.mark.parametrize("p", [1e-17, 1e-30, 1e-300])
def test_a_tiny_leak_decides(p):
    """Leaving with probability 1e-17 per step means leaving in the end. The input that leads to
    the ends has the value 1/2, and near 1/2 a sum cannot show the leak (F-1080)."""
    goal = np.array([False, True, False, False])
    keeps, leaks = _with_exit(_leak(0, [1])), _with_exit(_leak(p, [1]))
    models = []
    for parts in ([keeps, leaks], [leaks, keeps]):
        m = MixtureTransitions(parts, [0, 0], [1, 1])
        models.append((m, goal, 0))
    # in the modes: a reset leaks, or a chance of the next mode does
    coin = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.ones((2, 1, 2)))
    for to in (0, 1):
        resets = {(z, 1 - z): leaks for z in range(2)} if to else {}
        m = ModeTransitions(coin, [keeps if to else leaks] * 2, "factored", resets=resets)
        models.append((m, np.tile(goal, 2), 0))
    models.append((ModeTransitions(coin, [leaks, leaks], "shared"), np.tile(goal, 2), 0))
    rare = IntervalTransitions.from_dense(
        np.array([[[0.0, 0.0]], [[0.0, 1.0]]]), np.array([[[1.0, p]], [[0.0, 1.0]]])
    )
    for product in ModeTransitions.PRODUCTS:
        m = ModeTransitions(rare, [keeps, keeps], product)
        only = np.zeros(8, bool)
        only[4:] = True  # the second mode
        models.append((m, only, 0))
    for model, target, start in models:
        upper = model.reach_avoid_probability(target, horizon=None).upper
        assert upper[start] == pytest.approx(1.0), model
        pairs = np.flatnonzero(model.enabled_mask)
        V = np.where(target, 1.0, np.where(np.arange(target.size) % 4 == 0, 0.5, 0.0))
        assert model.excess(V, V[pairs // model.n_inputs], pairs)[0] > 0


@pytest.mark.parametrize("p", [1e-150, 1e-170, 1e-300])
def test_products_too_small_for_a_double(p):
    """A leak with probability p in a part that has the weight p."""
    goal = np.array([False, True, False, False])
    keeps, leaks = _with_exit(_leak(0, [1])), _with_exit(_leak(p, [1]))
    m = MixtureTransitions([keeps, leaks], [0, 0], [1, p])
    assert m.reach_avoid_probability(goal, horizon=None).upper[0] == pytest.approx(1.0)
    rare = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.array([[[1, p]], [[p, 1]]]))
    models = [ModeTransitions(rare, [keeps] * 2, resets={(0, 1): leaks, (1, 0): leaks})]
    models += [ModeTransitions(rare, [leaks] * 2, product) for product in ModeTransitions.PRODUCTS]
    for model in models:  # the goal counts in the other mode only
        V = np.array([0.5, 0.5, 0.0, 0.5, 0.5, 1.0, 0.0, 0.5])
        assert model.excess(V, np.array([0.5]), np.array([0]))[0] > 0


def _exact_highest(value, lower, upper, others, total):
    """The highest mean over a row in rational arithmetic."""
    value, lower, upper = ([Fraction(float(x)) for x in v] for v in (value, lower, upper))
    left = 1 - sum(lower)
    cap = None if np.isinf(total) else Fraction(float(total))
    out = sum(a * b for a, b in zip(value, lower))
    for j in sorted(range(len(value)), key=lambda j: -value[j]):
        gap = upper[j] - lower[j]
        if others[j] and cap is not None:
            gap = min(gap, cap)
        take = min(gap, left)
        if others[j] and cap is not None:
            cap -= take
        out, left = out + take * value[j], left - take
    return out if left == 0 else None


@pytest.mark.parametrize("seed", range(3))
def test_rows_against_exact_arithmetic(seed):
    """Mass that only rounding creates must not hide a leak: slices "goal" (at most 1e-17), "stay"
    (at most 1) and "dead" (at most 0.13), and random rows of this kind."""
    rng, checked = np.random.default_rng(seed), 0
    for trial in range(300):
        n = 3 if not trial else int(rng.integers(2, 6))
        upper = rng.choice([1e-20, 1e-17, 1e-9, 0.1, 0.13, 0.4, 0.9, 1.0], n)
        lower = np.where(rng.random(n) < 0.3, upper * rng.choice([0.1, 0.5]), 0.0)
        value = rng.choice([0.0, 0.0, 0.5, -0.5, 0.3], n)
        rest = total = None
        if not trial:
            upper, lower, value = np.array([1e-17, 1, 0.13]), np.zeros(3), np.array([0.5, 0, -0.5])
        elif rng.random() < 0.4:  # the last slices are not listed and share a bound
            rest, total = [rng.choice([1e-17, 0.13, 0.5])], [rng.choice([1e-17, 0.13, 0.7])]
        k = n if rest is None else max(1, n - 2)
        try:
            row = MarginalRows(n, [0, k], np.arange(k), lower[:k], upper[:k], rest, total)
        except ValueError:  # no distribution
            continue
        want = _exact_highest(value, *(v[0] for v in row.dense([0])))
        if want is None or 0 < 1 - sum(map(Fraction, row.lower.tolist())) < Fraction(1, 10**14):
            continue  # sums that miss 1 by rounding are read as 1
        m = ProductTransitions(n, 1, [row], [0], [[0]])
        got = Fraction(float(m.excess(value, np.zeros(1), np.array([0]))[0]))
        assert want <= got <= want + Fraction(1, 10**6), (value, lower, upper, rest, total)
        checked += 1
    assert checked > 100


def test_a_leak_beside_an_optional_worse_slice():
    row = MarginalRows.from_dense([[0, 0, 0]], [[1e-17, 1, 0.13]])
    m = ProductTransitions(3, 1, [row], [0], [[0]], state_of=[1, 0, 2])
    b = m.reach_avoid_probability(np.array([False, True, False]), horizon=None)
    assert b.upper[0] == pytest.approx(1.0)


def test_a_tiny_leak_in_one_coordinate():
    """The same in the product form: the first coordinate is free, and only one of its slices leads
    to a move that leaves with probability 1e-17 (F-1080)."""
    free = MarginalRows.from_dense(np.zeros((1, 2)), np.ones((1, 2)))
    rare = np.array([[1.0, 1e-17]])
    for leaving in (0, 1):
        cells = np.zeros((2, 2), np.int64)
        cells[leaving, 1] = 1
        m = ProductTransitions(
            2, 1, [free, MarginalRows.from_dense(rare, rare)], [0, 1], np.zeros((2, 2), int), cells
        )
        V = np.array([0.5, 1.0])
        assert m.excess(V, V, np.array([0, 1]))[0] > 0
        b = m.reach_avoid_probability(np.array([False, True]), horizon=None)
        assert b.upper[0] == pytest.approx(1.0)


@pytest.mark.parametrize("product", ModeTransitions.PRODUCTS)
def test_where_a_rare_move_leads_counts(product):
    """The bound is not only safe but right: a leak of at most 1e-17 to a cell from which the goal
    has the chance 1/2 gives 1/2."""
    upper = _leak(1e-17, [3])
    lower = np.where(upper < 1e-9, 0.0, upper)
    lower[0] = 0.0
    part = IntervalTransitions.from_dense(lower, upper)
    coin = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.ones((2, 1, 2)))
    model = ModeTransitions(coin, [part, part], product)
    goal = np.tile([False, True, False, False], 2)
    b = model.reach_avoid_probability(goal, horizon=None)
    np.testing.assert_allclose(b.upper[[0, 4]], 0.5, atol=1e-9)
    np.testing.assert_allclose(b.lower[[0, 4]], 0.0)


# ------------------------------------------------------------------ the parts of the question
def _listed_by_hand(model, label, want, pairs):
    """``_confined_to`` one pair at a time, with the wanted label given to the pair's own state."""
    out = []
    for w, pair in zip(want, pairs):
        # the state itself keeps its label as a next state: a copy of the model with one state more
        copy = model.embedded(1, [1], [pair], 2, [0])
        big = np.full(copy.n_states, -1)
        big[::2], big[1] = label, w
        can, _, idx = copy.confined(big, np.array([1]))
        out.append(np.unique(idx // 2) if can[0] else None)
    return out


def test_a_wanted_label_for_every_form():
    """The next state must have a label that is not that of the own state."""
    rng = np.random.default_rng(3)
    lower, upper = _some_zero(rng, (5, 2, 5))
    table = IntervalTransitions.from_dense(lower, upper)
    p = rng.dirichlet(np.ones(5), (5, 2)) * (np.arange(5) == rng.integers(5, size=(5, 2, 1)))
    exact = MarkovTransitions.from_dense(p / p.sum(axis=-1, keepdims=True))
    clusters = [[[(0.4, [0, 1]), (0.6, [i, 4])], [(1.0, [1, 2, 3])]] for i in range(5)]
    models = [
        table, exact, SetValuedTransitions.from_clusters(clusters),
        OverlapTransitions(table, np.tile([0.0, 0.1], (5, 1))),
        MixtureTransitions([table, IntervalTransitions.from_dense(lower, upper)], [0, 0], [1, 1]),
    ]  # fmt: skip
    label = np.array([0, 1, 1, 0, 2])
    for model in models:
        pairs = np.tile(np.flatnonzero(model.enabled_mask), 4)
        want = np.repeat(np.arange(4), pairs.size // 4)  # nobody has the label 3
        can, ptr, idx = model._confined_to(label, want, pairs)
        got = iter(np.split(idx, ptr[1:-1]))
        hand = _listed_by_hand(model, label, want, pairs)
        assert can.any() and not can[want == 3].any()
        for ok, expected in zip(can, hand):
            assert ok == (expected is not None)
            if ok:
                np.testing.assert_array_equal(np.unique(next(got)), expected)
        # the default through new states gives the same
        again = StochasticTransitions._confined_to(model, label, want, pairs)
        np.testing.assert_array_equal(again[0], can)
        np.testing.assert_array_equal(np.diff(again[1]), np.diff(ptr))


# ------------------------------------------------------------------ every method
#: the methods whose finite model answers these goals; the target methods do so with noise from
#: samples and a pilot, below
ENDLESS = [m for m in KNOWN_LAW if not m.startswith("target")]


@pytest.mark.parametrize("switching", [KNOWN, SOME, HOT], ids=["known", "some", "hot"])
@pytest.mark.parametrize("method", ENDLESS)
def test_every_method_without_a_time_limit(method, switching):
    """Never worse than with multiplied intervals, and as good as many steps."""
    system = _system(switching)
    how = KNOWN_LAW[method]
    parts = [how(s) for s in system.systems]
    a, wide = (random_mode_abstraction(system, parts, product=p) for p in (None, "intervals"))
    b, c = (core.probability_bounds(m, None, target=GOAL) for m in (a, wide))
    assert np.all(c.lower <= b.lower + 1e-6) and np.all(b.upper <= c.upper + 1e-6)
    assert np.all(b.lower <= b.upper + 1e-9) and b.lower.max() > 0.2
    steps = core.probability_bounds(a, 30, target=GOAL)
    assert np.all(steps.lower <= b.lower + 1e-6)
    if switching is HOT:
        return
    # the shared landing is never worse than one landing per next mode
    d = core.probability_bounds(
        random_mode_abstraction(system, parts, product="factored"), None, target=GOAL
    )
    assert np.all(d.lower <= b.lower + 1e-6) and np.all(b.upper <= d.upper + 1e-6)


def test_noise_near_a_nominal_law_without_a_time_limit():
    rng = np.random.default_rng(5)
    noises = [WassersteinBall(LAWS[z].sample(rng, 6), 0.05) for z in range(2)]
    a = random_mode_abstraction(
        _system(HOT, noises=noises),
        lambda s: wasserstein_abstraction(s, GRID, FinitePointPartition(POINTS)),
    )
    b = core.probability_bounds(a, None, target=GOAL)
    c = core.probability_bounds(a, 10, target=GOAL)
    assert np.all(c.lower <= b.lower + 1e-6) and np.all(b.lower <= b.upper + 1e-9)


@pytest.mark.parametrize("switching", [SOME, HOT], ids=["some", "hot"])
@pytest.mark.parametrize("method", [target_point_abstraction, target_set_abstraction])
def test_target_methods_without_a_time_limit(method, switching):
    """With noise from samples and a pilot, one bound holds for all cells that no sample reached."""
    rng = np.random.default_rng(4)
    make = _convex if method is target_set_abstraction else _mode
    modes = [make(z, SampledNoise(LAWS[z].sample(rng, 800))) for z in range(2)]
    system = JumpSystem(modes, switching, KNOWN if switching is SOME else None)
    parts = [method(s, GRID, alpha=0.05, pilot=200) for s in modes]
    a, wide = (random_mode_abstraction(system, parts, product=p) for p in (None, "intervals"))
    b, c = (core.probability_bounds(m, None, target=GOAL) for m in (a, wide))
    assert np.all(c.lower <= b.lower + 1e-6) and np.all(b.upper <= c.upper + 1e-6)
    assert np.all(b.lower <= b.upper + 1e-9) and b.lower.max() > 0.1


@pytest.mark.parametrize("method", ["target points", "target bundles"])
def test_a_method_without_these_goals_says_so(method):
    a = random_mode_abstraction(_system(HOT), KNOWN_LAW[method])
    with pytest.raises(NotImplementedError):
        core.probability_bounds(a, None, target=GOAL)
    assert _model(a).support().n_states == _model(a).n_states


@pytest.mark.parametrize("product", ["factored", "shared"])
def test_temporal_goal_without_a_time_limit(product):
    """ "First warm, then the goal" through the product with an automaton: at least as good as with
    multiplied intervals, and equal to it with one law per pair."""
    sets = {"goal": GOAL, "warm": core.Box([0.2, -1], [1, 1])}
    goal = prefix_automaton("F (warm & F goal)")
    kept, wide = (
        automaton_bounds(random_mode_abstraction(_system(SOME), _by_points, product=p), goal, sets)
        for p in (product, "intervals")
    )
    assert np.all(wide.lower <= kept.lower + 1e-6) and np.all(kept.upper <= wide.upper + 1e-6)
    assert kept.lower.max() > 0.2


def test_many_known_modes():
    """Eight modes: too many to list the corners, but known chances have one."""
    rng = np.random.default_rng(8)
    M, S = 8, 3
    coin = MarkovTransitions.from_dense(rng.dirichlet(np.ones(M), (M, 1)))
    lower, upper = _some_zero(rng, (M, S, 1, S))
    parts = [IntervalTransitions.from_dense(lower[z], upper[z]) for z in range(M)]
    goal = np.zeros(M * S, bool)
    goal[:2] = True
    shared, factored = (ModeTransitions(coin, parts, p) for p in ("shared", "factored"))
    b, c = (m.reach_avoid_probability(goal, horizon=None) for m in (shared, factored))
    assert np.all(c.lower <= b.lower + 1e-6) and np.all(b.upper <= c.upper + 1e-6)


def test_many_modes_known_up_to_rounding_are_refused():
    """With more than six modes "shared" lists no corners: a difference of 1e-12 in the chances is
    refused, because without a time limit it can matter. "factored" takes it."""
    p = np.full((7, 1, 7), 1 / 7)
    near = IntervalTransitions.from_dense(p - 4e-13, p + 4e-13)
    part = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.ones((2, 1, 2)))
    goal = np.arange(14) == 0
    with pytest.raises(NotImplementedError, match="use 'factored'"):
        ModeTransitions(near, [part] * 7, "shared").reach_avoid_probability(goal, horizon=None)
    b = ModeTransitions(near, [part] * 7).reach_avoid_probability(goal, horizon=None)
    assert np.all(b.lower <= b.upper)


@pytest.mark.parametrize("product", ["factored", "shared", "intervals"])
def test_the_model_of_rickard_2023(product):
    """The older class with the source's product: a wrong rule for "intervals" is not used."""
    rng = np.random.default_rng(2)
    lower, upper = _some_zero(rng, (2, 3, 1, 3))
    parts = [IntervalTransitions.from_dense(lower[z], upper[z]) for z in range(2)]
    model = JumpTransitions(SOME, parts, product)
    goal = np.arange(6) == 4
    if product == "intervals":
        with pytest.raises(NotImplementedError, match="to_intervals"):
            model.reach_avoid_probability(goal, horizon=None)
        model = model.to_intervals()[0]
    b, c = (model.reach_avoid_probability(goal, horizon=n) for n in (None, 2000))
    np.testing.assert_allclose(b.lower, c.lower, atol=1e-5)
    np.testing.assert_allclose(b.upper, c.upper, atol=1e-5)


def test_closed_loop_without_a_time_limit():
    """Simulated runs of the controller reach the goal at least as often as promised."""
    system = _system(HOT, resets=True)
    a = random_mode_abstraction(
        system, lambda s: interval_abstraction(s, GRID, FinitePointPartition(POINTS))
    )
    b = core.probability_bounds(a, None, target=GOAL)
    start, rng, runs, hits = system.state(0, [-0.9, 0.8]), np.random.default_rng(9), 400, 0
    for _ in range(runs):
        xs, _ = b.controller.closed_loop(start, rng, steps=40)
        hits += any(bool(GOAL.contains(x[1:])) for x in xs)
    low, high = b.at(start)
    assert low - 0.075 < hits / runs < high + 0.075
