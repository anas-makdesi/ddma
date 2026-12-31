"""Goals without a time limit on finite random models whose inputs are not numbered
(ddma.core.goal.unlimited_inputs, R-0142)."""

import copy

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from test_stochastic_model import N_INPUTS, N_STATES, Sloppy, bounds, random_model

from ddma.core import (
    BestInput,
    Box,
    IntervalTransitions,
    MarkovTransitions,
    Polytope,
    StochasticModel,
)
from ddma.core.goal import unlimited_inputs as module
from ddma.core.goal.unlimited import lowest_reach
from ddma.methods import continuous_inputs as ci


def quadratic(n, lower, upper, m=1):
    """Bounds from ``{(q, q'): (c0, c1, c2)}``, inputs in the unit box."""
    parts = []
    for entries in (lower, upper):
        c = np.zeros((n, n)), np.zeros((n, n, m)), np.zeros((n, n, m))
        for key, values in entries.items():
            for table, value in zip(c, values, strict=False):
                table[key] = value
        parts.append(c)
    return ci.QuadraticBounds(Box([0] * m, [1] * m), *parts)


ENDS = {(1, 1): (1,), (2, 2): (1,)}  # state 1 is the goal, state 2 is lost
GOAL, SAFE = np.array([False, True, False]), np.array([True, True, False])


def curved(rng, n, m, loose):
    """Random bounds of shape concave_convex; the last two states are ends."""
    c, width = rng.dirichlet(np.full(n, 0.6), n), rng.random((n, n)) * loose
    best, k = rng.random((n, n, m)), rng.random((n, n, m)) * c[..., None] * 0.6 / m
    low = np.maximum(c - width, k.sum(-1) / 2)
    parts = []
    for level, sign in ((low, -1), (np.maximum(c + width, low), 1)):
        parts.append(
            (level + sign * (k * best**2).sum(-1) / 2, -sign * k * best, sign * k)
        )  # sign * k / 2 * (a - best)^2 around the level
    for q in (n - 2, n - 1):
        for part in parts:
            for table in part:
                table[q] = 0
            part[0][q, q] = 1
    return ci.QuadraticBounds(Box([0] * m, [1] * m), *parts)


def affine(rng, n, m):
    """Random mixtures of the bounds of m + 1 numbered inputs, as affine functions of a."""
    p = rng.dirichlet(np.full(n, 0.5), (m + 1, n))
    p[:, n - 2 :] = np.eye(n)[n - 2 :]
    lower, upper = p * rng.uniform(0.6, 1, p.shape), np.minimum(p * rng.uniform(1, 1.5, p.shape), 1)
    upper[:, n - 2 :] = lower[:, n - 2 :] = np.eye(n)[n - 2 :]
    # input i has weight a_i / m, the last one the rest
    return ci.QuadraticBounds(
        Box([0] * m, [1] * m),
        *((b[m], np.moveaxis(b[:m] - b[m], 0, -1) / m) for b in (lower, upper)),
    )


def on_a_grid(model, k):
    """The same model with only the inputs of a grid."""
    m, n = model.input_set.dim, model.n_states
    grid = np.array(np.meshgrid(*[np.linspace(0, 1, k)] * m)).reshape(m, -1).T
    return model.numbered(np.repeat(np.arange(n), len(grid)), np.tile(grid, (n, 1)))


def sparse(rng, n, m):
    """Many probabilities that vanish at a corner, so waiting is often an input, and circles."""
    base = rng.dirichlet(np.full(n, 0.4), n) * (rng.random((n, n)) < 0.6)
    base /= np.maximum(base.sum(1, keepdims=True), 1e-9)
    empty = base.sum(1) < 0.5
    base[empty] = np.eye(n)[empty]
    best = rng.integers(0, 2, (n, n, m)).astype(float)
    k = rng.random((n, n, m)) * 0.5 / m * (rng.random((n, n)) < 0.45)[..., None]
    low = base * rng.uniform(0.8, 1, (n, n))
    k_low = np.minimum(k, low[..., None] / m)
    parts = (
        (low - (k_low * best**2).sum(-1) / 2, k_low * best, -k_low),
        (np.maximum(base, low) + (k * best**2).sum(-1) / 2, -k * best, k),
    )
    for part in parts:
        for table in part:
            table[n - 2 :] = 0
        part[0][n - 2 :] = np.eye(n)[n - 2 :]
    return ci.QuadraticBounds(Box([0] * m, [1] * m), *parts)


def goals(n):
    end = np.arange(n) == n - 1
    return (
        lambda model, N=None, **k: model.reach_avoid_probability(end, None, N, **k),
        lambda model, N=None, **k: model.safety_probability(~end, N, **k),
    )


# ------------------------------------------------------------------ known values
@pytest.mark.parametrize("speed", [1.0, 1e-3])
def test_against_a_formula(speed):
    """Goal with probability g(a) and failure with f(a) per step: g / (g + f) at the best a."""

    def odds(a):
        g, f = 0.3 - 0.5 * (a - 0.3) ** 2, 0.1 + 0.5 * (a - 0.7) ** 2
        return g / (g + f)

    best = minimize_scalar(lambda a: -odds(a), bounds=(0, 1), options={"xatol": 1e-12})
    b = quadratic(
        3,
        {(0, 1): np.array([0.255, 0.3, -1.0]) * speed} | ENDS,
        {(0, 0): (1,), (0, 1): (1,), (0, 2): np.array([0.345, -0.7, 1.0]) * speed} | ENDS,
    )
    model = ci.ContinuousInputTransitions(b)
    for r, decided in (
        (model.reach_avoid_probability(GOAL, None, None), 1),
        (model.safety_probability(SAFE, None), 2),
    ):
        assert r.horizon is None and r.policy.shape == (3, 1)
        assert r.lower[0] == pytest.approx(-best.fun, abs=1e-7)
        assert r.limit[0] == pytest.approx(-best.fun, abs=1e-5)
        assert r.lower[0] <= -best.fun + 1e-9 and r.limit[0] >= -best.fun - 1e-12
        assert r.policy[0, 0] == pytest.approx(best.x, abs=1e-3)
        assert np.isnan(r.policy[decided, 0]) and r.upper[0] == pytest.approx(1)


def test_waiting_is_an_input():
    """The run leaves with probability a, half of it to the goal: 1/2 for every a > 0. A bound
    that adds something per step would be spoiled by a = 0."""
    row = {(0, 0): (1, -1), (0, 1): (0, 0.5), (0, 2): (0, 0.5)} | ENDS
    model = ci.ContinuousInputTransitions(quadratic(3, row, row))
    r = model.reach_avoid_probability(GOAL, None, None)
    assert r.policy[0, 0] > 0
    for value in (r.lower, r.limit, r.upper):
        assert value[0] == pytest.approx(0.5, abs=1e-8)
    r = model.safety_probability(SAFE, None)  # waiting for ever is safe
    assert (r.lower[0], r.limit[0], r.upper[0]) == (1, 1, 1) and r.policy[0, 0] == 0


@pytest.mark.parametrize("a", [5e-10, 1 - 5e-10])
def test_a_given_controller_is_not_changed(a):
    """Not even when it is so close to an edge that a search would be moved onto it."""
    row = {(0, 0): (1, -1), (0, 1): (0, 0.5), (0, 2): (0, 0.5)} | ENDS
    model = ci.ContinuousInputTransitions(quadratic(3, row, row))
    policy = np.full((3, 1), a)
    finite, choice = ci.frozen_model(model.model, policy)
    for goal in (
        lambda m, p: m.reach_avoid_probability(GOAL, None, None, p),
        lambda m, p: m.safety_probability(SAFE, None, p),
    ):
        r, f = goal(model, policy), goal(finite, choice)
        for name in ("lower", "limit", "upper"):
            assert np.array_equal(getattr(r, name), getattr(f, name))
        assert r.lower[0] == pytest.approx(0.5, abs=0.01)


class Rare(StochasticModel):
    """In state 0: wait, leave at once for even odds, or leave with probability ``p`` for better
    odds, by ``gain`` per step. The answers are exact."""

    n_states, input_set = 3, Box([0], [2])

    def __init__(self, p, gain):
        self.p = np.zeros((3, 3, 3))
        self.p[0] = [[1, 0, 0], [0, 0.5, 0.5], [1 - p, p / 2 + gain, p / 2 - gain]]
        self.p[1, :, 1] = self.p[2, :, 2] = 1

    def best_input(self, V, states, near=None, backend="auto"):
        own = np.asarray(V)[states][:, None]
        table = own + np.array([self.p[q] @ (V - V[q]) for q in states])
        best = table.max(axis=1)
        return BestInput(table.argmax(axis=1).astype(float)[:, None], best, best)

    def highest_mean(self, V, states, near=None, backend="auto"):
        return self.best_input(V, states).limit

    def input_mean(self, V, states, inputs, highest=False, backend="auto"):
        rows = self.p[states, inputs[:, 0].astype(int)]
        return V[states] + np.array([p @ (V - V[q]) for p, q in zip(rows, states, strict=True)])

    def numbered(self, states, inputs):
        full, count = np.zeros((3, max(np.bincount(states).max(), 1), 3)), np.zeros(3, int)
        for q, a in zip(states, inputs[:, 0].astype(int), strict=True):
            full[q, count[q]], count[q] = self.p[q, a], count[q] + 1
        return MarkovTransitions.from_dense(full)


class Hidden(Rare):
    """A search that misses gains below 1e-13, unless the state's own value is 0."""

    def _poor(self, V, states):
        b = super().best_input(V, states)
        own = np.asarray(V)[states]
        miss = (own != 0) & (b.mean - own < 1e-13) & (b.inputs[:, 0] == 2)
        return BestInput(np.where(miss, 0.0, b.inputs[:, 0])[:, None],
                         np.where(miss, own, b.mean), b.limit)  # fmt: skip

    def best_input(self, V, states, near=None, backend="auto"):
        return self._poor(V, states)

    def highest_mean(self, V, states, near=None, backend="auto"):
        return super().best_input(V, states).limit

    def high_input(self, V, states):
        return self._poor(V, states).inputs


@pytest.mark.parametrize("p", [1e-14, 1e-13])
def test_a_gain_as_small_as_rounding_is_not_ignored(p):
    best = 0.5 + 1.5e-15 / p
    r = Hidden(p, 1.5e-15).reach_avoid_probability(GOAL, None, None)
    assert r.limit[0] >= best - 1e-3 * (best - 0.5)
    assert r.upper[0] >= best - 1e-3 * (best - 0.5)


class Favourable(Hidden):
    """Only favourable distributions have the gain, so the search for ``lower`` cannot find it."""

    def __init__(self, p, gain):
        super().__init__(p, gain)
        self.high, self.p = self.p, self.p.copy()
        self.p[0, 2] = [1 - p, p / 2, p / 2]

    def _on_high(self, method, *args, **kwargs):
        other = copy.copy(self)
        other.p = self.high
        return getattr(Hidden, method)(other, *args, **kwargs)

    def highest_mean(self, V, states, near=None, backend="auto"):
        return self._on_high("highest_mean", V, states)

    def high_input(self, V, states):
        return self._on_high("high_input", V, states)

    def input_mean(self, V, states, inputs, highest=False, backend="auto"):
        if highest:
            return self._on_high("input_mean", V, states, inputs)
        return super().input_mean(V, states, inputs)

    def numbered(self, states, inputs):
        lo = np.minimum(self.p, self.high)[states, inputs[:, 0].astype(int)]
        hi = np.maximum(self.p, self.high)[states, inputs[:, 0].astype(int)]
        full, count = np.zeros((2, 3, max(np.bincount(states).max(), 1), 3)), np.zeros(3, int)
        for i, q in enumerate(states):
            full[:, q, count[q]], count[q] = (lo[i], hi[i]), count[q] + 1
        return IntervalTransitions.from_dense(*full)


@pytest.mark.parametrize("p", [1e-14, 1e-13])
def test_a_small_gain_of_favourable_distributions_only_is_not_ignored(p):
    r = Favourable(p, 1.5e-15).reach_avoid_probability(GOAL, None, None)
    best = 0.5 + 1.5e-15 / p
    # interval rows leave out the last 2e-15 of probability (R-0095), here a part of the gain
    assert r.lower[0] <= 0.5 + 1e-9 and r.upper[0] >= (best + 0.5) / 2


def test_tidying_keeps_an_input_in_its_set():
    n = np.zeros((2, 2))
    n[[0, 1], [0, 1]] = 1

    def model(A):
        k = A.dim
        return ci.ContinuousInputTransitions(
            ci.QuadraticBounds(A, (n, np.zeros((2, 2, k))), (n, np.zeros((2, 2, k))))
        )

    simplex = Polytope(-np.eye(3), np.zeros(3), H_eq=np.ones((1, 3)), k_eq=np.ones(1))
    a = np.array([[0.1, 0.8999999995, 5e-10]])
    assert np.array_equal(model(simplex).tidy_inputs(a), a)  # 0 would leave the plane
    triangle = Polytope([[-1.0, 0], [0, -1], [1, 1]], [0.0, 0, 1])
    moved = model(triangle).tidy_inputs(np.array([[0.0, 0], [3e-10, 0.5], [1e-12, 2e-11]]))
    assert np.array_equal(moved[0], [0, 0]) and np.all(moved >= -1e-16)
    slanted = Polytope([[0.01, 1.0], [-0.01, 1], [0, -1], [1, 0], [-1, 0]], [1.0, 1, 0, 1, 1])
    a = np.array([[1e-8, 1 - 5e-10]])
    assert np.array_equal(model(slanted).tidy_inputs(a), a)
    box = model(Box([0, 0], [1, 2])).tidy_inputs(np.array([[1e-17, 2 - 1e-12], [0.5, 1]]))
    assert np.array_equal(box, [[0, 2], [0.5, 1]])


def test_answers_that_are_no_numbers_prove_nothing():
    class Broken(Rare):
        def best_input(self, V, states, near=None, backend="auto"):
            b = super().best_input(V, states)
            return BestInput(b.inputs, b.mean, np.full(len(states), np.nan))

        def highest_mean(self, V, states, near=None, backend="auto"):
            return np.full(len(states), np.nan)

    r = Broken(0.1, 0.01).reach_avoid_probability(GOAL, None, None)
    assert r.limit[0] == r.upper[0] == 1


def test_safe_for_ever_at_a_single_input():
    """The leak (a - 0.3)^2 vanishes at one point of a continuous set."""
    b = quadratic(2, {(0, 0): (0.91, 0.6, -2), (1, 1): (1,)},
                  {(0, 0): (1,), (0, 1): (0.09, -0.6, 2), (1, 1): (1,)})  # fmt: skip
    r = ci.safety_probability(b, np.array([True, False]), None)
    assert r.limit[0] == r.upper[0] == 1 and r.policy[0, 0] == pytest.approx(0.3, abs=1e-6)
    assert r.lower[0] in (0, 1)  # not continuous: a rounding error in the input decides


@pytest.mark.parametrize("best", [0.0, 1.0])
def test_safe_for_ever_on_the_edge_of_the_input_set(best):
    """The leak 0.4 (a - best)^2 vanishes at a corner, which an optimiser misses by 1e-16."""
    leak = np.array([0.4 * best**2, -0.8 * best, 0.8])
    b = quadratic(
        3,
        {(0, 0): (0.5 - leak[0], -leak[1], -leak[2]), (0, 1): (0.5,), (1, 0): (0.7,), (2, 2): (1,)},
        {(0, 0): (1,), (0, 1): (0.6,), (0, 2): leak}
        | {(1, 0): (1,), (1, 1): (0.3,), (2, 2): (1,)},
    )  # fmt: skip
    r = ci.safety_probability(b, SAFE, None)
    assert r.policy[0, 0] == best and np.array_equal(r.lower, [1, 1, 0])


def test_a_leak_that_no_input_closes():
    model = ci.ContinuousInputTransitions(bounds())  # stays with at least 0.9
    r = model.safety_probability([True, False], None)
    assert r.lower[0] == 0 <= r.limit[0] < 1e-9 and r.upper[0] == 1
    r = model.reach_avoid_probability([False, True], None, None)
    assert r.lower[0] == r.limit[0] == 0 and r.upper[0] == 1


class Slower(StochasticModel):
    """State 0 is left with probability a, for any 0 < a <= 1 (R-0142, example)."""

    n_states, input_set = 2, Box([0], [1])

    def best_input(self, V, states, near=None, backend="auto"):
        V, states = np.asarray(V), np.asarray(states)
        a = np.where(V[1] > V[0], 1.0, 1e-6)[None].repeat(states.size)
        mean = np.where(states == 0, V[0] + a * (V[1] - V[0]), V[1])
        return BestInput(a[:, None], mean, np.where(states == 0, V.max(), V[1]))

    def highest_mean(self, V, states, near=None, backend="auto"):
        return self.best_input(V, states).limit

    def input_mean(self, V, states, inputs, highest=False, backend="auto"):
        return np.where(np.asarray(states) == 0, V[0] + inputs[:, 0] * (V[1] - V[0]), V[1])

    def numbered(self, states, inputs):
        k = max(np.bincount(states).max(), 1)
        p, count = np.zeros((2, k, 2)), [0, 0]
        for q, a in zip(states, inputs[:, 0], strict=True):
            p[q, count[q]] = [1 - a, a] if q == 0 else [0, 1]
            count[q] += 1
        return MarkovTransitions.from_dense(p)


def test_every_step_moves_on_but_the_goal_can_be_missed():
    """The inputs 2^-(t+1) stay in state 0 for ever with probability 0.289. The rule for finitely
    many inputs ("no way to stay, so the goal is certain") would claim 0."""
    r = Slower().safety_probability([True, False], None)
    assert r.lower[0] == 0  # one input for all steps leaves for certain
    assert r.limit[0] > 0.289 and r.upper[0] > 0.289
    few = Slower().numbered(np.zeros(2, int), np.array([[1e-6], [1.0]]))
    goal, pairs = np.array([False, True]), np.arange(2)
    assert lowest_reach(few, pairs, goal)[0] == 1
    # without the rule the bound pays for every step
    assert lowest_reach(few, pairs, goal, (1e-9,), certain=False)[0] == pytest.approx(
        0.998, abs=1e-5
    )


# ------------------------------------------------------------------ random models
@pytest.mark.parametrize("seed", range(8))
def test_curved_bounds_against_many_inputs(seed):
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(4, 7)), 1 + seed % 2
    model = ci.ContinuousInputTransitions(curved(rng, n, m, rng.choice([0.02, 0.15])))
    grid = on_a_grid(model, 41 if m == 1 else 9)
    for goal in goals(n):
        r, g, late = goal(model), goal(grid), goal(model, 200)
        assert np.all(r.lower >= g.lower - 1e-7) and np.all(r.limit >= g.lower - 1e-9)
        assert np.all(r.upper >= g.upper - 1e-9) and np.max(r.limit - r.lower) < 2e-5
        # these models are decided long before 200 steps
        np.testing.assert_allclose(r.lower, late.lower, atol=2e-5)
        np.testing.assert_allclose(r.upper, late.upper, atol=2e-5)
        # the controller, evaluated as one with numbered inputs
        finite, choice = ci.frozen_model(model.model, r.policy)
        np.testing.assert_allclose(goal(finite, policy=choice).lower, r.lower, atol=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_circles_and_waiting_against_many_inputs(seed):
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(4, 7)), 1 + seed % 2
    model = ci.ContinuousInputTransitions(sparse(rng, n, m))
    grid = on_a_grid(model, 21 if m == 1 else 6)
    for goal in goals(n):
        r, g = goal(model), goal(grid)
        assert np.all(r.lower >= g.lower - 1e-6) and np.max(r.limit - r.lower) < 1e-4
        assert np.all(r.limit >= g.lower - 1e-9) and np.all(r.upper >= g.upper - 1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_affine_bounds_against_many_inputs(seed):
    """Vertices for the guarantee, the whole set for the upper value."""
    rng = np.random.default_rng(seed)
    n, m = 5, 1 + seed % 2
    model = ci.ContinuousInputTransitions(affine(rng, n, m))
    corners, grid = on_a_grid(model, 2), on_a_grid(model, 21 if m == 1 else 8)
    for goal in goals(n):
        r, c, g = goal(model), goal(corners), goal(grid)
        np.testing.assert_allclose(r.lower, c.lower, atol=1e-10)
        np.testing.assert_allclose(r.lower, g.lower, atol=1e-8)
        assert np.max(r.limit - r.lower) < 1e-8 and np.all(r.upper >= g.upper - 1e-9)
        np.testing.assert_allclose(r.upper, goal(model, 200).upper, atol=1e-5)


# ------------------------------------------------------------------ inexact answers
class Listed(Sloppy):
    """:class:`Sloppy`, which also says what it is with a few numbered inputs."""

    def high_input(self, V, states):
        table = self.model._means(V, states, True, "auto")
        return np.c_[table.argmax(axis=1), np.zeros(len(states))]

    def numbered(self, states, inputs):
        states, ptr = np.asarray(states), self.model.table()[0]
        pair = states * N_INPUTS + np.asarray(inputs)[:, 0].astype(int)
        full = np.zeros((2, N_STATES, max(np.bincount(states).max(), 1), N_STATES))
        count = np.zeros(N_STATES, int)
        _, idx, lower, upper = self.model.table()
        for q, p in zip(states, pair, strict=True):
            at = slice(ptr[p], ptr[p + 1])
            full[0, q, count[q], idx[at]] = lower[at]
            full[1, q, count[q], idx[at]] = upper[at]
            count[q] += 1
        return type(self.model).from_dense(*full)


@pytest.mark.parametrize("eps", [0.0, 1e-7, 0.03])
@pytest.mark.parametrize("seed", range(6))
def test_inexact_answers_give_bounds_on_the_safe_side(seed, eps):
    rng = np.random.default_rng(seed)
    model = random_model(rng)
    sloppy = Listed(model, eps, rng)
    safe, target = rng.random((2, N_STATES)) < np.array([[0.8], [0.3]])
    for goal in (
        lambda m, **k: m.safety_probability(safe, None, **k),
        lambda m, **k: m.reach_avoid_probability(target, None, None, **k),
    ):
        best, r = goal(model), goal(sloppy)
        assert np.array_equal(np.isnan(r.policy[:, 0]), best.policy < 0)
        own = goal(sloppy, policy=r.policy)
        np.testing.assert_allclose(own.lower, r.lower, atol=1e-9)
        assert np.all(r.lower <= best.limit + 1e-9) and np.all(best.lower <= r.limit + 1e-9)
        assert np.all(best.upper <= r.upper + 1e-9)
        assert np.all(own.upper <= best.upper + 1e-9)
        if eps == 0:
            np.testing.assert_allclose(r.lower, best.lower, atol=1e-7)
            np.testing.assert_allclose(r.limit, best.limit, atol=1e-7)
            np.testing.assert_allclose(r.upper, best.upper, atol=1e-7)


class OneLooseState(StochasticModel):
    """State 0 moves on slowly, to the goal 1 with 0.6 and to the loss 2 with 0.4. State 3 can
    wait or move to the goal or the loss; there the answers are ``eps`` too large."""

    n_states, input_set = 4, Box([0], [1])

    def __init__(self, eps, speed=1e-3):
        p = np.zeros((4, 2, 4))
        p[0, :, :3] = [1 - speed, 0.6 * speed, 0.4 * speed]
        p[1, :, 1] = p[2, :, 2] = p[3, 0, 3] = 1
        p[3, 1, [1, 2]] = 0.5
        self.p, self.eps = p, eps

    def best_input(self, V, states, near=None, backend="auto"):
        table = self.p[states] @ V
        best = table.max(axis=1)
        inputs = table.argmax(axis=1).astype(float)[:, None]
        return BestInput(inputs, best, best + self.eps * (np.asarray(states) == 3))

    def highest_mean(self, V, states, near=None, backend="auto"):
        return self.best_input(V, states).limit

    def input_mean(self, V, states, inputs, highest=False, backend="auto"):
        return self.p[states, inputs[:, 0].astype(int)] @ V

    def numbered(self, states, inputs):
        full, count = np.zeros((4, max(np.bincount(states).max(), 1), 4)), np.zeros(4, int)
        for q, a in zip(states, inputs[:, 0].astype(int), strict=True):
            full[q, count[q]], count[q] = self.p[q, a], count[q] + 1
        return MarkovTransitions.from_dense(full)


@pytest.mark.parametrize("eps", [1e-7, 1e-6, 0.03])
def test_a_state_without_a_proof_costs_the_others_nothing(eps):
    r = OneLooseState(eps).reach_avoid_probability(np.arange(4) == 1, None, None)
    for value in (r.lower, r.limit, r.upper):
        assert value[0] == pytest.approx(0.6, abs=1e-4)
    assert r.lower[3] == pytest.approx(0.5) and r.limit[3] == r.upper[3] == 1


def test_a_bad_optimiser_cannot_make_a_wrong_claim(monkeypatch):
    b = curved(np.random.default_rng(1), 5, 2, 0.15)
    good = [goal(ci.ContinuousInputTransitions(b)) for goal in goals(5)]
    monkeypatch.setattr(ci, "_maximise", lambda f, A, start, sharp=False: start)
    for goal, g in zip(goals(5), good, strict=True):
        r = goal(ci.ContinuousInputTransitions(b))
        assert np.all(r.lower <= g.limit + 1e-12) and np.all(r.limit >= g.lower - 1e-12)
        assert np.all(r.lower <= r.limit) and np.all(r.limit <= r.upper)


def test_a_check_that_never_passes_gives_the_trivial_bound(monkeypatch):
    model = ci.ContinuousInputTransitions(curved(np.random.default_rng(1), 5, 1, 0.15))
    true = module._broken

    def broken(ask, model, x, states, room):
        out = true(ask, model, x, states, room)
        return (states, model.best_input(x, states).inputs, np.full(states.size, -1.0),
                np.ones(states.size)) if states.size else out  # fmt: skip

    monkeypatch.setattr(module, "_broken", broken)
    for goal in goals(5):
        r = goal(model)
        assert np.all(r.limit[:3] == 1) and np.all(r.upper[:3] == 1) and np.all(r.lower[:3] < 1)


# ------------------------------------------------------------------ the interface
def test_controllers_and_shapes():
    model, safe = ci.ContinuousInputTransitions(bounds()), np.array([True, False])
    with pytest.raises(ValueError, match="shape"):
        model.safety_probability(safe, None, policy=np.zeros((5, 2, 1)))
    with pytest.raises(ValueError, match="outside"):
        model.safety_probability(safe, None, policy=np.full((2, 1), 1.5))
    r = model.safety_probability(safe, None, policy=np.full((2, 1), 0.5), upper=False)
    assert r.lower[0] == 0 and r.upper is None and np.isnan(r.policy[1, 0])
    r = model.safety_probability(safe, None, upper=False)
    assert r.upper is None and r.limit[0] < 1e-9
    for r in (
        model.safety_probability([False, False], None),
        model.reach_avoid_probability([True, True], None, None),
    ):  # nothing to choose
        assert np.array_equal(r.lower, r.upper) and np.array_equal(r.lower, r.limit)
        assert np.all(np.isnan(r.policy)) and r.lower[0] == r.lower[1]


def test_a_model_that_cannot_number_its_inputs_is_refused():
    model = Sloppy(random_model(np.random.default_rng(0)), 0.0, np.random.default_rng(0))
    with pytest.raises(NotImplementedError, match="horizon"):
        model.safety_probability(np.arange(N_STATES) > 1, None)


def test_a_fixed_coordinate_does_not_leave_its_box_by_rounding():
    A = Box([0, 0, 0, 0.1], [1, 1, 1, 0.1])  # the mean of its corners has 0.09999999999999999
    p, z = np.array([[0.5, 0.5], [0, 1.0]]), np.zeros((2, 2, 4))
    r = ci.reach_avoid_probability(
        ci.QuadraticBounds(A, (p, z), (p, z)), np.zeros(2, bool), None, None
    )
    assert np.all(r.upper == 0)


def test_the_better_of_two_inputs_is_used_for_favourable_distributions():
    model = Rare(0.1, 0.01)
    model.high_input = lambda V, states: np.array([[1.0]])
    for own, near, best in ((0.5, 2.0, 2.0), (0.4, 0.0, 1.0)):
        x = np.array([own, 1.0, 0.0])
        inputs, mean, bound = module._high(model, x, np.array([0]), np.array([[near]]))
        assert inputs[0, 0] == best and mean[0] <= bound[0]
