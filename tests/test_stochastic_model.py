"""The contract of finite random models with any kind of inputs (ddma.core.StochasticModel,
R-0137): numbered inputs keep their results, inexact answers give bounds on the safe side."""

import numpy as np
import pytest

from ddma.core import (
    BestInput,
    Box,
    IndexSet,
    IntervalTransitions,
    MarkovTransitions,
    ProductSet,
    StochasticModel,
)
from ddma.methods import continuous_inputs as ci
from ddma.methods.pwa_control import EuclideanBall

N_STATES, N_INPUTS = 8, 4


def random_model(rng, blocked=0.25):
    p = rng.dirichlet(np.full(N_STATES, 0.4), (N_STATES, N_INPUTS))
    lower, upper = p * rng.random(p.shape), np.minimum(p * (1 + rng.random(p.shape)), 1)
    dead = rng.random((N_STATES, N_INPUTS)) < blocked
    lower[dead] = upper[dead] = 0
    return IntervalTransitions.from_dense(lower, upper)


def by_hand(model, last, settled, free, N, highest):
    """The recursion of R-0089 over the table of all pairs, and the first best input."""
    enabled = model.enabled_mask
    V, policy = last, np.full((N, N_STATES), -1)
    for t in range(N - 1, -1, -1):
        table = np.full(enabled.shape, -np.inf)
        table[enabled] = model.mean(V, highest)
        new = settled.copy()
        for q in np.flatnonzero(free & enabled.any(axis=1)):
            policy[t, q] = table[q].argmax()
            new[q] = min(max(table[q].max(), 0.0), 1.0)
        V = new
    return V, policy


@pytest.mark.parametrize("seed", range(10))
def test_numbered_inputs_keep_their_results_to_the_last_bit(seed):
    rng = np.random.default_rng(seed)
    model, zero = random_model(rng), np.zeros(N_STATES)
    safe, target, avoid = rng.random((3, N_STATES)) < np.array([[0.7], [0.3], [0.2]])
    goal = (target & ~avoid).astype(float)
    for r, (last, settled, free) in (
        (model.safety_probability(safe, 6), (safe.astype(float), zero, safe)),
        (model.reach_avoid_probability(target, avoid, 6), (goal, goal, ~target & ~avoid)),
    ):
        lower, policy = by_hand(model, last, settled, free, 6, False)
        assert np.array_equal(r.lower, lower) and np.array_equal(r.policy, policy)
        assert np.array_equal(r.upper, by_hand(model, last, settled, free, 6, True)[0])
        assert r.limit is None and r.policy.dtype == np.int32


class Sloppy(StochasticModel):
    """The numbered ``model`` with its inputs as points of the plane, asked through a search that
    misses the best input by up to ``eps`` and says so."""

    def __init__(self, model, eps, rng):
        self.model, self.eps, self.rng = model, eps, rng

    n_states = N_STATES
    input_set = Box([0, 0], [N_INPUTS, 1])

    @property
    def can_act(self):
        return self.model.can_act

    def best_input(self, V, states, near=None, backend="auto"):
        table = self.model._means(V, states, False, backend)
        good = table >= table.max(axis=1, keepdims=True) - self.eps
        p = np.array([self.rng.choice(np.flatnonzero(g)) for g in good])
        mean = table[np.arange(p.size), p]
        return BestInput(np.c_[p, 0 * p], mean - self.eps / 4, table.max(axis=1) + self.eps / 4)

    def highest_mean(self, V, states, near=None, backend="auto"):
        return self.model.highest_mean(V, states) + self.eps / 4

    def input_mean(self, V, states, inputs, highest=False, backend="auto"):
        return self.model.input_mean(V, states, inputs[:, 0].astype(int), highest)


@pytest.mark.parametrize("eps", [0.0, 0.03])
@pytest.mark.parametrize("seed", range(6))
def test_inexact_answers_give_bounds_on_the_safe_side(seed, eps):
    """R-0137, items 1 to 4."""
    rng, N = np.random.default_rng(seed), 5
    model = random_model(rng)
    sloppy = Sloppy(model, eps, rng)
    safe, target = rng.random((2, N_STATES)) < np.array([[0.8], [0.3]])
    for goal in (
        lambda m, **k: m.safety_probability(safe, N, **k),
        lambda m, **k: m.reach_avoid_probability(target, None, N, **k),
    ):
        best, r = goal(model), goal(sloppy)
        assert r.policy.shape == (N, N_STATES, 2)
        assert np.array_equal(np.isnan(r.policy[..., 0]), best.policy < 0)
        own = goal(sloppy, policy=r.policy)  # what the controller found really guarantees
        assert np.all(r.lower <= own.lower + 1e-12) and np.all(own.lower <= best.lower + 1e-12)
        assert np.all(best.lower <= r.limit + 1e-12) and np.all(best.upper <= r.upper + 1e-12)
        assert np.all(r.limit - r.lower <= N * 1.5 * eps + 1e-12)
        assert own.limit is None and np.all(own.upper <= best.upper + 1e-12)
        if eps:
            assert np.any(r.lower < best.lower) and np.any(r.limit > r.lower)
        else:
            assert np.allclose(r.lower, best.lower, atol=1e-15)


def test_the_slack_of_later_steps_is_carried_along():
    """Item 2 needs it: a chain in which one missed input at the last step costs 0.5."""
    # 0 -> 1 for certain; from 1 input 0 reaches the target 2 with probability 0.5, input 1 with 1
    p = np.zeros((4, 2, 4))
    p[0, :, 1] = p[2, :, 2] = p[3, :, 3] = 1
    p[1, 0, [2, 3]], p[1, 1, 2] = 0.5, 1

    class Worst(StochasticModel):
        n_states, input_set, model = 4, Box([0], [1]), MarkovTransitions.from_dense(p)

        def best_input(self, V, states, near=None, backend="auto"):
            table = self.model._means(V, states, False, backend)
            return BestInput(np.zeros((len(states), 1)), table[:, 0], table.max(axis=1))

    r = Worst().reach_avoid_probability(np.arange(4) == 2, None, 2, upper=False)
    assert (r.lower[0], r.limit[0], r.upper) == (0.5, 1.0, None)


def bounds():
    """Staying in state 0 has probability at least 0.9 - (a - 0.3)^2."""
    c0 = np.array([[0.81, 0.0], [0.0, 1.0]])
    c1, c2 = np.zeros((2, 2, 1)), np.zeros((2, 2, 1))
    c1[0, 0], c2[0, 0] = 0.6, -2.0
    return ci.QuadraticBounds(Box([0], [1]), (c0, c1, c2), (np.ones((2, 2)), np.zeros((2, 2, 1))))


def test_input_vectors_in_the_core_solvers():
    model, safe = ci.ContinuousInputTransitions(bounds()), np.array([True, False])
    assert isinstance(model, StochasticModel)
    r = model.safety_probability(safe, 5)
    assert r.lower == pytest.approx([0.9**5, 0]) and r.limit == pytest.approx([0.9**5, 0])
    assert r.policy[:, 0] == pytest.approx(0.3, abs=1e-4) and np.all(np.isnan(r.policy[:, 1]))
    same = ci.safety_probability(bounds(), safe, 5)
    for name in ("lower", "limit", "upper", "policy"):
        assert np.array_equal(getattr(r, name), getattr(same, name), equal_nan=True)
    own = model.safety_probability(safe, 5, policy=np.full((2, 1), 0.5))
    assert own.lower[0] == pytest.approx(0.86**5) and own.upper[0] == 1 and own.limit is None
    finite, choice = ci.frozen_model(bounds(), own.policy)  # the same controller with numbers
    assert finite.safety_probability(safe, 5, choice).lower == pytest.approx(own.lower, abs=1e-15)


def test_wrong_controllers_and_goals_are_refused():
    model, safe = ci.ContinuousInputTransitions(bounds()), np.array([True, False])
    for policy, text in (
        (np.zeros((3, 2, 1)), "shape"),
        (np.full((2, 1), np.nan), "no input"),
        (np.full((2, 1), 1.5), "outside"),
    ):
        with pytest.raises(ValueError, match=text):
            model.safety_probability(safe, 5, policy=policy)
    with pytest.raises(NotImplementedError, match="horizon"):
        model.safety_probability(safe, None)
    with pytest.raises(ValueError, match="horizon"):
        ci.safety_probability(bounds(), safe, None)
    r = model.safety_probability(safe, 0)
    assert np.array_equal(r.lower, [1, 0]) and r.policy.shape == (0, 2, 1)


def test_vertices_are_looked_at_once_per_state(monkeypatch):
    """Asking about new states later gives the same answers as asking about all at once."""
    zero = np.zeros((3, 3))
    slope = np.zeros((3, 3, 1))
    slope[:, 0, 0] = [0.5, 0.2, 0.1]
    linear = ci.QuadraticBounds(
        Box([0], [1]), (zero, slope), (np.ones((3, 3)), np.zeros((3, 3, 1)))
    )
    V, model = np.array([1.0, 0.2, 0.0]), ci.ContinuousInputTransitions(linear)
    parts = [model.best_input(V, [q]).mean[0] for q in (2, 0, 1)]
    whole = ci.ContinuousInputTransitions(linear).best_input(V, [0, 1, 2])
    assert np.array_equal(np.array(parts)[[1, 2, 0]], whole.mean)
    assert whole.mean == pytest.approx([0.5, 0.2, 0.1])
    monkeypatch.setattr(ci, "_vertex_model", None)  # not built again
    assert np.array_equal(model.best_input(V, [0, 1, 2]).mean, whole.mean)


def test_refused_bounds_stay_refused():
    """A failed look at the vertices must not count as a look."""

    class Wrong:
        inputs, n_states = Box([0], [1]), 2

        def __init__(self, shape):
            self.shape = shape

        def bounds(self, q, a):
            lower = np.where(np.asarray(q)[:, None] == 0, 0.8 * np.ones((len(a), 2)), 0.0)
            return lower, np.ones((len(a), 2))

    for shape in ("linear", "concave_convex"):
        model = ci.ContinuousInputTransitions(Wrong(shape))
        for _ in range(2):
            with pytest.raises(ValueError, match="no distribution"):
                model.highest_mean([1.0, 0.0], [0, 1])


def test_several_inputs_for_one_state():
    model, V = ci.ContinuousInputTransitions(bounds()), [1.0, 0.0]
    states, inputs = [0, 1, 0, 0], np.array([[0.3], [0.1], [0.8], [0.0]])
    assert model.input_mean(V, states, inputs) == pytest.approx([0.9, 0, 0.65, 0.81])
    assert model.input_mean(V, states, inputs, highest=True) == pytest.approx([1, 0, 1, 1])


def test_many_inputs_for_one_state_in_several_models(monkeypatch):
    rng = np.random.default_rng(3)
    model, V = ci.ContinuousInputTransitions(bounds()), rng.random(bounds().n_states)
    states = rng.integers(0, model.n_states, 60)
    inputs = rng.random((60, model.input_set.dim))
    for highest in (False, True):
        one = [
            model.input_mean(V, states[i : i + 1], inputs[i : i + 1], highest)[0] for i in range(60)
        ]
        for entries in (1, 3 * model.n_states**2, 10**6):  # few or all in one model
            monkeypatch.setattr(ci, "_MODEL_ENTRIES", entries)
            assert np.array_equal(model.input_mean(V, states, inputs, highest), one)


def test_wrong_questions_are_refused():
    model = ci.ContinuousInputTransitions(bounds())
    V, a = np.ones(model.n_states), np.zeros((1, model.input_set.dim))
    for inputs in (np.repeat(a, 2, axis=0), a[0], np.hstack([a, a]), 0.0):
        with pytest.raises(ValueError, match="shape"):
            model.input_mean(V, [0], inputs)
    for bad in (50.0, np.nan):
        with pytest.raises(ValueError, match="input set"):
            model.input_mean(V, [0, 0], np.vstack([a, a + bad]))
    for states in ([-1], [model.n_states], [0.5], [[0]]):
        for ask in (model.best_input, model.highest_mean):
            with pytest.raises(ValueError, match="state"):
                ask(V, states)
        with pytest.raises(ValueError, match="state"):
            model.input_mean(V, states, a)
    assert model.input_mean(V, [], []).shape == (0,)


def test_a_start_point_outside_the_input_set_is_not_used():
    """The bounds go on outside the ball, so a search that starts there could stop there."""
    c1, p = np.zeros((3, 3, 2)), np.full((3, 3), 1 / 3)
    c1[:, 0, 0], c1[:, 1, 0] = 0.15, -0.15
    c2 = np.zeros((3, 3, 2))
    c2[:, 0] = -0.01
    ball = EuclideanBall([0, 0], 1)
    model = ci.ContinuousInputTransitions(ci.QuadraticBounds(ball, (p / 2, c1, c2), (p * 1.5, c1)))
    V, want = np.array([1, 0.4, 0]), None
    for near in (None, [[5, 0]], [[np.nan, 0]]):
        best, high = model.best_input(V, [0], near), model.highest_mean(V, [0], near)
        assert ball.contains(best.inputs[0])
        want = want or (best.mean[0], best.limit[0], high[0])
        assert (best.mean[0], best.limit[0], high[0]) == want
    for near in ([0, 0], [[0, 0], [1, 1]]):
        for ask in (model.best_input, model.highest_mean):
            with pytest.raises(ValueError, match="near"):
                ask(V, [0], near)


def test_a_start_point_that_is_not_finite_in_a_product_of_sets():
    p, c = np.full((3, 3), 1 / 3), np.zeros((3, 3, 2))
    c[:, 0, 0], c[:, 1, 0] = 0.05, -0.05
    A = ProductSet([Box([-1], [1]), EuclideanBall([0], 1)])
    model = ci.ContinuousInputTransitions(ci.QuadraticBounds(A, (p / 2, c), (p * 1.5, c)))
    V, plain = np.array([1, 0.4, 0]), None
    for near in (None, [[np.nan, 0]], [[0, np.inf]]):
        mean = model.best_input(V, [0], near).mean
        plain = mean if plain is None else plain
        assert np.array_equal(mean, plain)


@pytest.mark.parametrize("wrong", ["both", "lower", "upper"])
def test_bounds_with_one_row_for_many_questions_are_refused(wrong):
    low = np.array([[0.5, 0.2, 0.1], [0.1, 0.5, 0.2], [0.1, 0.1, 0.6]])

    class OneRow:
        n_states, inputs, shape = 3, Box([0], [1]), "linear"

        def bounds(self, q, a):
            one = np.asarray(q)[:1]
            lower = low[q if wrong == "upper" else one]
            return lower, low[q if wrong == "lower" else one] + 0.3

    model = ci.ContinuousInputTransitions(OneRow())
    with pytest.raises(ValueError, match="one row per state"):
        model.input_mean([0, 0.5, 1], [0, 1, 2], [[0.5]] * 3)
    with pytest.raises(ValueError, match="one row per state"):
        model.safety_probability(np.array([True, True, False]), 3, np.full((3, 1), 0.5))


def test_an_inexact_search_over_numbered_inputs():
    """Numbered inputs do not need the table of StochasticTransitions."""
    full = random_model(np.random.default_rng(3), blocked=0)

    class First(Sloppy):
        input_set = IndexSet(N_INPUTS)

        def best_input(self, V, states, near=None, backend="auto"):
            table = self.model._means(V, states, False, backend)
            return BestInput(np.zeros(len(states), int), table[:, 0], table.max(axis=1))

        def input_mean(self, V, states, inputs, highest=False, backend="auto"):
            return self.model.input_mean(V, states, inputs, highest)

    model, safe = First(full, 0.0, None), np.arange(N_STATES) > 1
    r, best = model.safety_probability(safe, 3), full.safety_probability(safe, 3)
    assert r.policy.dtype == np.int32 and np.all(r.policy == np.where(safe, 0, -1))
    assert np.all(r.lower <= best.lower) and np.all(best.lower <= r.limit + 1e-15)
    assert np.array_equal(model.safety_probability(safe, 3, r.policy).lower, r.lower)
    with pytest.raises(ValueError, match="no input"):
        model.safety_probability(safe, 3, np.full(N_STATES, N_INPUTS))


def test_probabilities_are_cut_off_only_for_probabilities():
    """R-0137: with a negative last value, raising a lower bound to 0 would claim too much."""
    model = ci.ContinuousInputTransitions(bounds())
    last, free, half = np.full(2, -1.0), np.ones(2, bool), np.full(2, 0.5)
    lower = model._recursion(last, last, free, 1, gain=0.5, reward=half, probability=False)[0]
    assert lower == pytest.approx([0, 0])
