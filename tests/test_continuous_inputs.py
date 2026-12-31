"""Random models with inputs from a continuous set (Delimpaltadakis et al. 2023, R-0136)."""

import itertools

import numpy as np
import pytest

from ddma import core
from ddma.core import Box, IntervalTransitions, Polytope, ProductSet
from ddma.methods import continuous_inputs as ci
from ddma.methods.pwa_control import EuclideanBall

CYLINDER = ProductSet([EuclideanBall(np.array([0.5, 0.5]), np.sqrt(0.2)), Box([0], [1])])


def around(c0, amplitude, centre):
    """Coefficients of ``c0 + amplitude * |a - centre|^2``."""
    c1 = -2 * amplitude[..., None] * centre
    c2 = np.repeat(2 * amplitude[..., None], centre.shape[-1], axis=-1)
    return c0 + amplitude * np.sum(centre**2, axis=-1), c1, c2


def curved(rng, inputs=CYLINDER, n=6, strength=1.0):
    """Random concave lower and convex upper bounds that always leave room for a distribution."""
    m = inputs.dim
    p = rng.dirichlet(np.ones(n), n)
    c = rng.uniform(-0.5, 1.5, (n, 1, m)) + rng.uniform(-0.1, 0.1, (2, n, n, m))
    far = np.maximum(c**2, (1 - c) ** 2).sum(-1).max()
    return ci.QuadraticBounds(
        inputs, around(p, -p / far, c[0]), around(p, strength * p, c[1])
    )  # fmt: skip


def affine(rng, inputs, n=5):
    """Random affine bounds on a polytope in the unit box, by mixing bounds at the box corners."""
    m = inputs.dim
    p = rng.dirichlet(np.ones(n), n)
    s = rng.random((2, n, n, m)) / m
    return ci.QuadraticBounds(
        inputs, (p, -p[..., None] * s[0]), (p, p[..., None] * s[1])
    )  # fmt: skip


def means(model, V, q, points, highest=False):
    """The lowest (highest) mean of ``V`` at every input of ``points``, by the core model."""
    lo, hi = model.bounds(np.full(len(points), q), points)
    n = model.n_states
    lower, upper = np.zeros((2, n, len(points), n))
    lower[q], upper[q] = np.maximum(lo, 0), np.minimum(hi, 1)
    T = IntervalTransitions.from_dense(lower, upper)
    return T.mean(V, highest, q * len(points) + np.arange(len(points)))


@pytest.mark.parametrize("seed", range(4))
def test_lowest_mean_is_the_largest_of_the_pieces(seed):
    """Thm. 3.2, for a fixed input."""
    rng = np.random.default_rng(seed)
    model, V = curved(rng), rng.random(6)
    V[2] = V[4]  # a tie
    order = np.argsort(-V, kind="stable")
    for a in CYLINDER.sample(rng, 20):
        g, _ = ci._pieces(model, 1, a, V, order)
        assert g.max() == pytest.approx(means(model, V, 1, a[None])[0], abs=1e-12)


def test_gradients_of_the_pieces():
    rng = np.random.default_rng(1)
    model, V, a, h = curved(rng), rng.random(6), np.array([0.4, 0.5, 0.3]), 1e-6
    order = np.argsort(-V, kind="stable")
    slope = ci._pieces(model, 0, a, V, order)[1]
    for i, e in enumerate(np.eye(3)):
        up, down = (ci._pieces(model, 0, a + s * h * e, V, order)[0] for s in (1, -1))
        assert slope[:, i] == pytest.approx((up - down) / (2 * h), abs=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_curved_bounds_against_many_inputs(seed):
    rng = np.random.default_rng(seed)
    model, V = curved(rng), rng.random(6)
    r = ci.expected_reward(model, V, 1)
    points = CYLINDER.sample(rng, 20000)
    for q in range(6):
        best = V[q] + means(model, V, q, points).max()
        assert best <= r.limit[q] + 1e-12
        assert r.lower[q] >= best - 1e-7  # the optimiser is at least as good as sampling
        assert V[q] + means(model, V, q, points, True).max() <= r.upper[q] + 1e-12
    assert np.all(r.lower <= r.limit) and np.all(r.limit - r.lower < 1e-5)
    assert np.all(model.inputs.contains(r.policy.reshape(-1, 3)))


def test_a_bad_optimiser_cannot_make_a_wrong_claim(monkeypatch):
    rng = np.random.default_rng(3)
    model, R = curved(rng), rng.random(6)
    good = ci.expected_reward(model, R, 4, upper=False)
    monkeypatch.setattr(ci, "_maximise", lambda f, A, start, sharp: A.center)
    bad = ci.expected_reward(model, R, 4, upper=False)
    assert np.all(bad.lower <= good.lower + 1e-9)
    assert np.all(bad.limit >= good.lower - 1e-12)
    assert (bad.limit - bad.lower).max() > 1e-3


def test_curved_mean_is_not_concave_in_the_input():
    """R-0136, item 3: Thm. 4.2 (ii) of Jafarpour and Coogan 2023 is false."""
    zero = np.zeros((2, 2))
    lower, upper = (zero, np.zeros((2, 2, 1))), (np.ones((2, 2)), np.zeros((2, 2, 1)))
    lower[1][:, 0] = 1.0  # the good state 0 has the lower bound a
    upper[0][:, 1], upper[1][:, 1] = 0.0, 1.0  # the bad state 1 has the upper bound a
    model = ci.QuadraticBounds(Box([0], [1]), lower, upper)
    V = np.array([1.0, 0.0])
    at = means(model, V, 0, np.array([[0.0], [0.5], [1.0]]))
    assert at == pytest.approx([1.0, 0.5, 1.0])


def test_projected_gradient_steps_can_miss_the_best_input():
    """R-0136, item 3: Thm. 4.5 (ii) of the same paper. With c = L the printed error is 0, but the
    iteration ends at 9.9 instead of 10."""
    c = 1 / 50
    v, a = np.zeros(2), np.array([0.6, 0.6])
    for _ in range(300):
        stay = max(a[0], 1 - a[0])
        v = np.array([1 - c / 2 * a[0] ** 2, c / 2 * (1 - a[1] ** 2)]) + 0.9 * np.array(
            [stay * v[0] + (1 - stay) * v[1], v[1]]
        )
        slope = np.array([0.9 * (v[0] - v[1]) * np.sign(a[0] - 0.5), 0]) - c * a
        a = np.clip(a + slope / c, 0, 1)
    assert v[0] == pytest.approx(9.9) and a[0] == 1


def test_the_vertices_are_not_enough_for_the_upper_value():
    """R-0136, item 4: affine bounds, the largest favourable probability is at a = 1/2."""
    lower, upper = [(np.zeros((2, 2)), np.zeros((2, 2, 1))) for _ in range(2)]
    upper[1][:, 0], lower[1][:, 1], upper[0][:, 1] = 1.0, 1.0, 1.0
    model = ci.QuadraticBounds(Box([0], [1]), lower, upper)
    goal = np.array([True, False])
    r = ci.reach_avoid_probability(model, goal, horizon=1)
    assert r.upper[1] == pytest.approx(0.5)
    assert r.lower[1] == r.limit[1] == 0.0
    finite, points = ci.vertex_model(model)
    assert points.ravel().tolist() == [0.0, 1.0]
    assert finite.reach_avoid_probability(goal, horizon=1).upper[1] == 0.0


POLYTOPES = [
    Box([0, 0], [1, 1]),
    Polytope.from_vertices([[0.1, 0.1], [0.9, 0.2], [0.4, 0.8]]),
    ProductSet([Box([0], [0.5]), Box([0.25], [1])]),
]


@pytest.mark.parametrize("inputs", POLYTOPES)
def test_affine_bounds(inputs):
    rng = np.random.default_rng(5)
    model, V = affine(rng, inputs), rng.random(5)
    assert model.shape == "linear"
    r = ci.expected_reward(model, V, 1)
    corners = ci._vertices(inputs)
    points = rng.dirichlet(np.ones(len(corners)), 5000) @ corners
    A = ci._Inputs(inputs)
    for q in range(5):
        assert V[q] + means(model, V, q, points).max() <= r.lower[q] + 1e-12
        high = V[q] + means(model, V, q, points, True).max()
        assert high <= r.upper[q] + 1e-12 and r.upper[q] <= high + 5e-3
        # the general algorithm finds the same value as the vertices
        _, value, limit, _ = ci._best_concave(model, A, q, V, A.center, 1e-9)
        assert value + V[q] <= r.lower[q] + 1e-12 <= limit + V[q] + 2e-12
        assert value + V[q] == pytest.approx(r.lower[q], abs=1e-7)
    assert np.array_equal(r.lower, r.limit) and r.solved == 0


def test_affine_bounds_on_a_ball():
    rng = np.random.default_rng(2)
    ball = EuclideanBall(np.array([0.5, 0.5]), 0.4)
    model, V = affine(rng, ball), rng.random(5)
    r = ci.expected_reward(model, V, 1)
    points = ball.sample(rng, 20000)
    for q in range(5):
        assert V[q] + means(model, V, q, points).max() <= r.limit[q] + 1e-12
        assert V[q] + means(model, V, q, points, True).max() <= r.upper[q] + 1e-12
    assert np.all(r.limit - r.lower < 1e-5)


def test_convex_lower_and_concave_upper_bounds():
    rng = np.random.default_rng(4)
    n, box = 5, Box([0, 0], [1, 1])
    p, c = rng.dirichlet(np.ones(n), n), rng.random((2, n, n, 2))
    # below p (above p) by at most the share 0.9, with the curvature of this shape
    model = ci.QuadraticBounds(
        box, around(0.1 * p, 0.45 * p, c[0]), around(1.9 * p, -0.45 * p, c[1])
    )  # fmt: skip
    assert model.shape == "convex_concave"
    V = rng.random(n)
    r = ci.expected_reward(model, V, 1)
    points = rng.random((20000, 2))
    for q in range(n):
        assert V[q] + means(model, V, q, points).max() <= r.lower[q] + 1e-12
        high = V[q] + means(model, V, q, points, True).max()
        assert high <= r.upper[q] + 1e-12 and r.upper[q] <= high + 1e-3
    with pytest.raises(ValueError, match="polytope"):
        ball = EuclideanBall(np.array([0.5, 0.5]), 0.5)
        ci.expected_reward(
            ci.QuadraticBounds(ball, model._lower, model._upper), V, 1
        )  # fmt: skip


def test_policy_checked_by_the_core_solvers():
    rng = np.random.default_rng(7)
    model, N = curved(rng), 4
    safe = np.array([True, True, True, False, True, True])
    r = ci.safety_probability(model, safe, N)
    finite, choice = ci.frozen_model(model, r.policy)
    check = finite.safety_probability(safe, N, policy=choice)
    assert check.lower == pytest.approx(r.lower, abs=1e-14)
    assert np.all(check.upper <= r.upper + 1e-12)
    assert np.all(r.lower <= r.limit) and np.all(r.limit <= r.upper + 1e-12)
    assert np.isnan(r.policy[:, 3]).all() and r.lower[3] == 0

    target, avoid = np.eye(6, dtype=bool)[:2]
    r = ci.reach_avoid_probability(model, target, avoid, N)
    finite, choice = ci.frozen_model(model, r.policy)
    check = finite.reach_avoid_probability(target, avoid, N, policy=choice)
    assert check.lower == pytest.approx(r.lower, abs=1e-14)
    assert r.lower[0] == 1 and r.lower[1] == 0


def test_expected_reward_by_enumeration():
    """Two steps with a discount, every policy on a grid of inputs."""
    rng = np.random.default_rng(8)
    box = Box([0], [1])
    model, R = curved(rng, box, n=2), np.array([1.0, 3.0])
    r = ci.expected_reward(model, R, 2, 0.5, upper=False)
    grid = np.linspace(0, 1, 401)[:, None]
    first = [R[q] + 0.5 * means(model, R, q, grid) for q in range(2)]
    V1 = np.array([f.max() for f in first])
    V0 = [R[q] + 0.5 * means(model, V1, q, grid).max() for q in range(2)]
    assert r.lower == pytest.approx(V0, abs=1e-5) and np.all(r.limit >= V0)
    zero = ci.expected_reward(model, R, 0)
    assert zero.lower.tolist() == zero.limit.tolist() == R.tolist() and zero.policy.shape[0] == 0


def test_wrong_input_is_refused():
    rng = np.random.default_rng(0)
    model = curved(rng)
    with pytest.raises(ValueError, match="reward"):
        ci.expected_reward(model, -np.ones(6), 2)
    with pytest.raises(ValueError, match="horizon"):
        ci.expected_reward(model, np.ones(6), -1)
    with pytest.raises(ValueError, match="booleans"):
        ci.safety_probability(model, [0, 1], 2)
    with pytest.raises(ValueError, match="vertex"):
        ci.vertex_model(curved(rng, Box([0, 0], [1, 1])))
    with pytest.raises(ValueError, match="outside"):
        ci.frozen_model(model, np.full((1, 6, 3), 2.0))
    box, z, one = Box([0], [1]), np.zeros((2, 2)), np.ones((2, 2))
    flat = np.zeros((2, 2, 1))
    for lower, upper, text in (
        ((z - 0.1, flat), (one, flat), "negative"),
        ((one, flat), (z, flat), "exceeds"),
        ((one, flat), (one, flat), "more than 1"),
        ((z, flat), (0.4 * one, flat), "less than 1"),
        ((z, flat, flat + 1), (one, flat, flat + 1), "shapes"),
    ):
        with pytest.raises(ValueError, match=text):
            ci.QuadraticBounds(box, lower, upper)
    with pytest.raises(TypeError, match="input set"):
        ci.QuadraticBounds(core.FiniteSet([[0.0]]), (z, flat), (one, flat))
    with pytest.raises(ValueError, match="bounded"):
        ci.QuadraticBounds(Box([0], [np.inf]), (z, flat), (one, flat))


# ------------------------------------------------------------------ inputs drawn at random
def modes(rng, n=5, k=3):
    p, s = rng.dirichlet(np.ones(n), (n, k)), rng.random((2, n, k, n))
    lower, upper = p * s[0], p + (1 - p) * s[1] * 0.3
    return IntervalTransitions.from_dense(lower, upper)


AT_LEAST = Polytope.from_vertices(0.1 + 0.7 * np.eye(3))  # every mode keeps probability 0.1


def test_mixed_inputs_without_a_restriction_are_the_model_itself():
    rng = np.random.default_rng(0)
    model, target = modes(rng), np.eye(5, dtype=bool)[0]
    mixed = ci.MixedInputs(model, np.eye(3))
    for N in (3, None):
        a, b = (T.reach_avoid_probability(target, horizon=N) for T in (model, mixed))
        assert b.lower == pytest.approx(a.lower, abs=1e-9)
        assert b.upper == pytest.approx(a.upper, abs=1e-9)


def test_vertices_of_the_weights_give_both_values():
    rng = np.random.default_rng(1)
    model, V = modes(rng), rng.random(5)
    mixed = ci.MixedInputs.from_polytope(model, AT_LEAST)
    inner = ci.MixedInputs(model, 0.1 + 0.7 * rng.dirichlet(np.ones(3), 500))
    for highest in (False, True):
        few = mixed.mean(V, highest).reshape(5, -1).max(axis=1)
        many = inner.mean(V, highest).reshape(5, -1).max(axis=1)
        assert np.all(many <= few + 1e-12)


def test_mixed_extreme_support_and_confined():
    rng = np.random.default_rng(2)
    lower, upper = np.zeros((2, 4, 2, 4))
    upper[:, 0, :2], upper[:, 1, 1:] = 0.8, 0.7
    upper[3, 1] = 0  # not enabled
    model = IntervalTransitions.from_dense(lower, upper)
    mixed, V = ci.MixedInputs(model, [[1, 0], [0.5, 0.5]]), rng.random(4)
    for highest in (False, True):
        ptr, idx, prob = mixed.extreme(V, highest)
        assert np.add.reduceat(prob, ptr[:-1]) == pytest.approx(np.ones(7))
        assert np.add.reduceat(prob * V[idx], ptr[:-1]) == pytest.approx(mixed.mean(V, highest))
    ptr, idx = mixed.support().rows()
    rows = [idx[a:b].tolist() for a, b in itertools.pairwise(ptr)]
    assert rows[0] == [0, 1] and rows[1] == [0, 1, 2, 3] and rows[7] == []
    assert mixed.enabled_mask.tolist() == [[True, True]] * 3 + [[True, False]]
    can, ptr, idx = mixed.confined(np.array([0, 0, 1, 1]))
    # from 0: input 0 can stay in {0, 1}; input 1 has at most 0.7 there
    assert can.tolist() == [True, False, True, False, False, False, False]
    assert idx.tolist() == [0, 1, 0, 1]


def test_mixed_inputs_without_a_time_limit_by_long_iteration():
    rng = np.random.default_rng(3)
    model = modes(rng)
    mixed, target = ci.MixedInputs.from_polytope(model, AT_LEAST), np.eye(5, dtype=bool)[0]
    avoid = np.eye(5, dtype=bool)[1]
    limit = mixed.reach_avoid_probability(target, avoid, None)
    long = mixed.reach_avoid_probability(target, avoid, 400)
    assert limit.lower == pytest.approx(long.lower, abs=1e-6)
    assert limit.upper == pytest.approx(long.upper, abs=1e-6)


def test_linear_bounds_of_a_mixture_lose_something():
    """R-0136, item 5: 0.9 is guaranteed, the linear bounds give 0.875."""
    lower, upper = np.zeros((2, 3, 2, 3))
    lower[:, 0, 0], lower[:, 1, 0] = 0.7, 0.9
    upper[:, 0], upper[:, 1] = [1, 0, 0.1], [1, 0.1, 0.1]
    model, V = IntervalTransitions.from_dense(lower, upper), np.array([1, 0.5, 0])
    half = Polytope.from_vertices([[0.5, 0.5]])
    assert ci.MixedInputs.from_polytope(model, half).mean(V) == pytest.approx([0.9] * 3)
    linear = ci.mixture_bounds(model, half)
    r = ci.expected_reward(linear, V, 1)
    assert r.lower - V == pytest.approx([0.875] * 3)

    rng = np.random.default_rng(5)
    model, target = modes(rng), np.eye(5, dtype=bool)[0]
    a = ci.MixedInputs.from_polytope(model, AT_LEAST).reach_avoid_probability(target, horizon=3)
    b = ci.reach_avoid_probability(ci.mixture_bounds(model, AT_LEAST), target, horizon=3)
    assert np.all(b.lower <= a.lower + 1e-12) and np.all(a.upper <= b.upper + 1e-9)


def test_mixed_inputs_on_a_real_system():
    """R-0136, item 6: a system with two inputs, each drawn with probability at least 0.2."""
    nominal = core.LinearSystem([[0.9]], [[1.0]], Box([-1], [1]), Box([-0.3], [0.3]))
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(0.0, [[0.04]]))
    X = core.finite_model.rectangular.RectangularPartition.uniform([-1], [1], [20])
    U = core.FinitePointPartition([[-0.3], [0.3]])
    model = core.interval_abstraction(system, X, U).abstract.stochastic_transitions()
    weights = Polytope.from_vertices([[0.2, 0.8], [0.8, 0.2]])
    mixed = ci.MixedInputs.from_polytope(model, weights)
    safe, N = np.append(np.ones(20, bool), False), 5
    r = mixed.safety_probability(safe, N)
    rng, runs = np.random.default_rng(0), 20000
    x, alive = np.full(runs, 0.63), np.ones(runs, bool)
    start = int(X.index_of(np.array([[0.63]]))[0])
    for t in range(N):
        q = X.index_of(np.clip(x, -1, 1 - 1e-12)[:, None])
        first = rng.random(runs) < mixed.weights[r.policy[t, q], 0]
        x = 0.9 * x + np.where(first, -0.3, 0.3) + 0.2 * rng.standard_normal(runs)
        alive &= np.abs(x) <= 1
    assert r.lower[start] - 0.01 <= alive.mean() <= r.upper[start] + 0.01
    assert r.lower[start] > 0.3


def test_mixed_inputs_refuse_wrong_weights():
    model = modes(np.random.default_rng(0))
    for w in ([[0.5, 0.4, 0.0]], [[1.2, -0.2, 0.0]], [[1.0, 0.0]]):
        with pytest.raises(ValueError, match="weights"):
            ci.MixedInputs(model, w)


def test_a_blocked_input_is_never_a_guarantee():
    """State 0 has no input at all, state 1 lacks input 1; the core counts blocked as failed."""
    lower, upper = np.zeros((2, 3, 2, 3))
    lower[1, 0, 1] = upper[1, 0, 1] = 1.0
    lower[2, :, 2] = upper[2, :, 2] = 1.0
    model, safe = IntervalTransitions.from_dense(lower, upper), np.ones(3, bool)
    both = Polytope.from_vertices([[0.5, 0.5]])
    for N in (3, None):
        r = ci.MixedInputs(model, np.eye(2)).safety_probability(safe, N)
        assert r.lower.tolist() == r.upper.tolist() == [0.0, 1.0, 1.0]
        r = ci.MixedInputs.from_polytope(model, both).safety_probability(safe, N)
        assert r.lower.tolist() == r.upper.tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="not enabled"):
        ci.mixture_bounds(model, both)
    with pytest.raises(ValueError, match="not enabled"):
        ci.mixture_bounds(model, both, np.array([True, False, False]))
    linear = ci.mixture_bounds(model, both, np.array([True, True, False]))
    safe = np.array([False, False, True])
    assert ci.safety_probability(linear, safe, 3).lower.tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="weights"):
        ci.mixture_bounds(model, Box([0.5, 0.4], [0.9, 0.5]))


def test_mixed_inputs_when_every_state_is_decided():
    model = modes(np.random.default_rng(0))
    mixed, target = ci.MixedInputs(model, np.eye(3)), np.arange(5) < 2
    for T, avoid in ((np.ones(5, bool), None), (target, ~target)):
        for N in (0, 3, None):
            a, b = (m.reach_avoid_probability(T, avoid, N) for m in (model, mixed))
            assert np.array_equal(a.lower, b.lower) and np.array_equal(a.upper, b.upper)
    assert not mixed.safety_probability(np.zeros(5, bool), None).upper.any()


class Own:
    """Bounds of a user, the same for every state."""

    def __init__(self, inputs, lower, upper, d_lower, d_upper, shape="concave_convex"):
        self.inputs, self.shape, self.n_states = inputs, shape, len(lower(np.zeros(inputs.dim)))
        self.f, self.d = (lower, upper), (d_lower, d_upper)

    def bounds(self, q, a):
        return tuple(np.array([f(x) for x in np.atleast_2d(a)], float) for f in self.f)

    def slopes(self, q, a):
        return tuple(np.array(d(a), float) for d in self.d)


def test_own_bounds_that_are_none_are_refused():
    flat = np.zeros((3, 1))
    negative = Own(
        Box([0], [1]), lambda a: [0.3 * a[0], 0.4 - 2 * a[0], 0], lambda a: np.ones(3),
        lambda a: [[0.3], [-2], [0]], lambda a: flat,
    )  # fmt: skip
    crossed = Own(
        Box([0], [1]), lambda a: [0.8, 0], lambda a: [0.2, 1], lambda a: flat[:2],
        lambda a: flat[:2],
    )  # fmt: skip
    empty = Own(
        Box([0], [1]), lambda a: [0, 0], lambda a: [0.2, 0.3], lambda a: flat[:2],
        lambda a: flat[:2],
    )  # fmt: skip
    for model, text in ((negative, "negative"), (crossed, "exceeds"), (empty, "no distribution")):
        for shape in ("concave_convex", "linear"):
            model.shape = shape
            with pytest.raises(ValueError, match=text):
                ci.expected_reward(model, np.arange(model.n_states), 1)


def test_own_bounds_that_are_not_defined_around_the_ball():
    """The lower bound 0.5 sqrt(1.2 - |a|^2) is concave on the disc, undefined at (1, 1)."""

    def root(a):
        with np.errstate(invalid="ignore"):
            return np.sqrt(1.2 - a @ a)

    model = Own(
        EuclideanBall(np.zeros(2), 1.0), lambda a: [0, 0.5 * root(a)], lambda a: [1, 1],
        lambda a: [[0, 0], -0.5 * a / root(a)], lambda a: np.zeros((2, 2)),
    )  # fmt: skip
    r = ci.expected_reward(model, [0, 1], 1, upper=False)
    assert r.lower - [0, 1] == pytest.approx([0.5 * np.sqrt(1.2)] * 2)
    with pytest.raises(ValueError, match="upper=False"):
        ci.expected_reward(model, [0, 1], 1)


def test_upper_value_of_affine_bounds_on_a_ball():
    """The good state has probability at most (a_1 + a_2) / 2, largest at 45 degrees."""
    ball = EuclideanBall(np.array([0.5, 0.5]), 0.5)
    c0, slope, one = np.zeros((2, 2)), np.zeros((2, 2, 2)), np.ones((2, 2))
    slope[:, 0], one[:, 0] = 0.5, 0.0
    model = ci.QuadraticBounds(ball, (c0, 0 * slope), (one, slope))
    r = ci.expected_reward(model, [1, 0], 1)
    assert r.upper - [1, 0] == pytest.approx([0.5 + 0.5 / np.sqrt(2)] * 2)


def test_steep_bounds_that_are_tight_on_the_edge():
    """Lower bounds that vanish on the edges of a tiny triangle: a point 1e-9 outside the set
    would break them, so the inputs found must lie inside."""
    corners = 1e-5 * np.array([[0, 0], [1, 0.2], [0.3, 1]])
    B = np.linalg.inv(np.c_[corners, np.ones(3)])  # barycentric coordinates
    n, tri = 4, Polytope.from_vertices(corners)
    c0, c1, u2 = np.zeros((n, n)), np.zeros((n, n, 2)), np.zeros((n, n, 2))
    c0[:, :3], c1[:, :3], u2[:, 3] = 0.5 * B[2], 0.5 * B[:2].T, 0.1 / 1e-5**2
    model = ci.QuadraticBounds(tri, (c0, c1, 0 * u2), (np.ones((n, n)), 0 * c1, u2))
    for seed in range(5):
        V = np.random.default_rng(seed).random(4) * [1, 1, 1, 0]
        r = ci.expected_reward(model, V, 2)
        lo, _ = model.bounds(np.arange(n), r.policy[0])
        assert (
            lo.min() > -1e-12 and np.all(r.lower <= r.limit) and np.all(r.limit <= r.upper + 1e-9)
        )
        assert np.all(r.limit - r.lower < 1e-5)


@pytest.mark.parametrize("best", [0.0, 1.0])
def test_a_gradient_may_be_infinite_at_a_vertex(best):
    """Lower bound 0.5 sqrt(a) or 0.5 sqrt(1 - a) of the good state."""

    def x(a):
        return a[0] if best else 1 - a[0]

    def slope(a):
        with np.errstate(divide="ignore"):
            return (1 if best else -1) * 0.25 / np.sqrt(x(a))

    model = Own(
        Box([0], [1]), lambda a: [0, 0.5 * np.sqrt(x(a))], lambda a: [1, 1],
        lambda a: [[0], [slope(a)]], lambda a: np.zeros((2, 1)),
    )  # fmt: skip
    r = ci.expected_reward(model, [0, 1], 2)
    assert r.lower == pytest.approx([1, 2], abs=1e-6)
    assert np.all(r.limit - r.lower < 1e-5) and r.upper == pytest.approx([2, 3])


def test_states_without_bounds():
    """A decided state needs no bounds; a state that is ignored must be decided."""
    lower = np.zeros((2, 1, 2))
    lower[1, 0, 1] = 1.0
    model, one = IntervalTransitions.from_dense(lower, lower), Box([1], [1])
    linear, safe = ci.mixture_bounds(model, one, np.array([True, False])), np.array([False, True])
    assert ci.safety_probability(linear, safe, 3).lower.tolist() == [0.0, 1.0]
    assert ci.vertex_model(linear)[0].safety_probability(np.ones(2, bool), 3).lower.tolist() == [
        0,
        1,
    ]
    for call in (
        lambda: ci.safety_probability(linear, np.ones(2, bool), 3),
        lambda: ci.expected_reward(linear, [1, 1], 3),
        lambda: ci.frozen_model(linear, np.ones((1, 2, 1))),
    ):
        with pytest.raises(ValueError, match="without bounds"):
            call()

    class Partly(Own):
        def bounds(self, q, a):
            return tuple(b * (np.asarray(q) == 1)[:, None] for b in super().bounds(q, a))

    for shape in ("linear", "concave_convex"):
        part = Partly(
            Box([0], [1]), lambda a: [0, 0.9 * a[0]], lambda a: [1, 1], lambda a: [[0], [0.9]],
            lambda a: np.zeros((2, 1)), shape,
        )  # fmt: skip
        assert ci.safety_probability(part, safe, 2).lower == pytest.approx([0, 0.81])


@pytest.mark.parametrize("scale", [1e-9, 1e-3, 1e6])
def test_the_units_of_the_reward_do_not_matter(scale):
    rng = np.random.default_rng(6)
    for inputs in (CYLINDER, Box([0, 0], [1, 1])):
        model, R = curved(rng, inputs), rng.random(6)
        a, b = (ci.expected_reward(model, k * R, 3) for k in (1.0, scale))
        for name in ("lower", "limit", "upper"):
            assert getattr(b, name) / scale == pytest.approx(getattr(a, name), abs=1e-5)
        assert np.all(b.limit - b.lower < 1e-5 * scale)


def test_a_polytope_too_small_for_its_coordinates_is_refused():
    """A side below the rounding of the largest coordinate is lost, and inputs with it."""
    size = 1e-10
    tiny = Polytope([[-1, 0], [0, -1], [1, 1]], [0, 0, size])  # small, but all of one size
    assert len(ci._Inputs(tiny).vertices) == 3
    small = Polytope([[-1, 0], [0, -1], [1, 1e-15], [0, 1]], [0, 0, size, 1e6])
    c1 = np.zeros((2, 2, 2))
    c1[:, 1, 0] = 0.9 / size
    with pytest.raises(ValueError, match="too thin"):
        ci.QuadraticBounds(small, (np.zeros((2, 2)), c1), (np.ones((2, 2)), 0 * c1))
    flat = Polytope.from_vertices([[0, 0, 1], [1, 1, 1]])  # flat on purpose
    assert len(ci._Inputs(flat).vertices) == 2
    long = Polytope.from_vertices([[0, 0], [1e6, 0], [1e6, 5e-4], [0, 5e-4]])
    assert len(ci._Inputs(long).vertices) == 4


def test_infinite_gradients_do_not_spoil_the_bounds():
    zero, inf = np.zeros((2, 1)), np.inf
    up = Own(
        Box([0], [1]), lambda a: [0, 0], lambda a: [1, 0.5 * np.sqrt(a[0])], lambda a: zero,
        lambda a: [[0], [0.25 / np.sqrt(a[0]) if a[0] else inf]], "convex_concave",
    )  # fmt: skip
    assert ci.expected_reward(up, [0, 1], 1).upper == pytest.approx([0.5, 1.5], abs=1e-6)

    def model(box):
        return Own(
            box, lambda a: [0, 0.4 * np.sqrt(a[0]) + 0.5 * a[1]], lambda a: [1, 1],
            lambda a: [[0, 0], [0.2 / np.sqrt(a[0]) if a[0] else inf, 0.5]],
            lambda a: np.zeros((2, 2)),
        )  # fmt: skip

    r = ci.expected_reward(model(Box([0, 0], [0, 1])), [0, 1], 1)  # the first input is fixed
    assert r.lower == pytest.approx([0.5, 1.5]) and r.limit == pytest.approx([0.5, 1.5], abs=1e-6)
    r = ci.expected_reward(model(Box([0, 0], [0, 0])), [0, 1], 1, discount=0)
    assert r.limit.tolist() == [0, 1]


@pytest.mark.parametrize(
    "error", [None, 0, 1e-300, 1e-30, 1e-22, 1e-19, 1e-17, 6e-17, 2e-16, 1e-12]
)
def test_the_upper_value_does_not_depend_on_how_the_vertices_are_rounded(error, monkeypatch):
    """The slopes at the vertices (1, 0) and (0, 1) are infinite, or huge if 0 is rounded to a tiny
    number, as some machines do (``None``: this one). With exact vertices the search stayed at one
    of them, and the bound was 0.836 instead of 0.783."""
    inf, simplex = np.inf, Polytope(-np.eye(2), [0, 0], [[1, 1]], [1])
    if error is not None:
        corners = np.array([[1.0, error], [error, 1.0]])
        monkeypatch.setattr(ci, "_vertices", lambda A: corners)
    up = Own(
        simplex, lambda a: [0, 0, 0],
        lambda a: [0.5 * np.sqrt(abs(a[0])) + 0.1, 0.3 * np.sqrt(abs(a[1])) + 0.1, 1],
        lambda a: np.zeros((3, 2)),
        lambda a: [
            [0.25 / np.sqrt(a[0]) if a[0] > 0 else inf, 0],
            [0, 0.15 / np.sqrt(a[1]) if a[1] > 0 else inf], [0, 0],
        ],
        "convex_concave",
    )  # fmt: skip
    r = ci.expected_reward(up, [1, 1, 0], 1)
    best = 0.2 + np.sqrt(0.34)
    assert best - 1e-12 <= r.upper[2] <= best + 1e-5


@pytest.mark.parametrize("steep", [1e8, 1e15, 1e16, 1e20, 1e149, np.inf])
def test_a_nearly_infinite_slope_does_not_change_the_other_planes(steep):
    """The slope 0.5 of one bound was lost against 1e16 of another in a difference of sums, and
    the upper value was 0.55, below the 0.8 that the input 1 reaches."""
    up = Own(
        Box([0], [1]), lambda a: [0, 0, 0], lambda a: [1, np.sqrt(a[0]), 0.1 + 0.5 * a[0]],
        lambda a: np.zeros((3, 1)),
        lambda a: [[0], [min(steep, 0.5 / np.sqrt(a[0])) if a[0] else steep], [0.5]],
        "convex_concave",
    )  # fmt: skip
    system = ci.ContinuousInputTransitions(up)
    for start in (0.0, 0.5, 1.0):
        top = system.highest_mean(np.array([0, 0.5, 1]), [0], near=np.array([[start]]))
        assert top == pytest.approx([0.8], abs=1e-6)


@pytest.mark.parametrize("ties", [False, True])
def test_the_planes_match_the_formula_of_the_source(ties):
    """Values and gradients of g_j against the sums of Thm. 3.2 written out term by term."""
    rng = np.random.default_rng(3)
    model = affine(rng, Box([0, 0], [1, 1]), n=6)
    V = np.array([3, 1, 1, 0, 3, 2.0]) if ties else rng.uniform(size=6)
    order, a = np.argsort(-V, kind="stable"), rng.uniform(size=2)
    (lo,), (hi,) = model.bounds([2], a[None])
    d_lo, d_hi = model.slopes(2, a)
    g, d = ci._pieces(model, 2, a, V, order)
    for j, q in enumerate(order):
        w = V[order] - V[q]
        before, after = order[:j], order[j + 1 :]
        assert g[j] == pytest.approx(V[q] + w[:j] @ lo[before] + w[j + 1 :] @ hi[after])
        assert d[j] == pytest.approx(w[:j] @ d_lo[before] + w[j + 1 :] @ d_hi[after])


def test_own_bounds_may_be_whole_numbers():
    up = Own(
        Box([0], [1]), lambda a: [0, 0], lambda a: [1, 0.5 * a[0]], lambda a: zeros,
        lambda a: [[0], [0.5]], "linear",
    )  # fmt: skip
    zeros = np.zeros((2, 1), int)
    up.bounds = lambda q, a: (
        np.zeros((len(a), 2), int),
        np.column_stack([np.ones(len(a)), 0.5 * np.asarray(a)[:, 0]]),
    )
    up.slopes = lambda q, a: (zeros, np.array([[0], [0.5]]))
    assert ci.expected_reward(up, [0, 1], 1).upper == pytest.approx([0.5, 1.5])


def test_an_infinite_slope_of_one_bound_does_not_hide_the_others():
    """The best input 0 is where the first upper bound has an infinite slope; the second decides."""
    up = Own(
        Box([0], [1]), lambda a: [0, 0, 0],
        lambda a: [0.6 + 0.3 * np.sqrt(a[0]), 0.5 - 0.3 * a[0], 1], lambda a: np.zeros((3, 1)),
        lambda a: [[0.15 / np.sqrt(a[0]) if a[0] else np.inf], [-0.3], [0]], "convex_concave",
    )  # fmt: skip
    # the lowest value of the next states: 0 with the rest of the probability of the first two
    grid = np.linspace(0, 1, 100_001)
    first, second = 0.6 + 0.3 * np.sqrt(grid), 0.5 - 0.3 * grid
    for reward in ([0, 1, 0], [1, 1, 0], [1, 2, 0]):
        order = [(second, reward[1]), (first, reward[0])]
        left, mean = np.ones_like(grid), np.zeros_like(grid)
        for p, value in sorted(order, key=lambda o: -o[1]):
            take = np.minimum(p, left)
            left, mean = left - take, mean + take * value
        r = ci.expected_reward(up, reward, 1)
        assert mean.max() - 1e-9 <= r.upper[2] - reward[2] <= mean.max() + 1e-5


def test_a_tiny_leak_of_a_mixture_decides():
    """The bound of the model behind the drawn inputs counts (F-1080, F-1186): in one of its parts
    a run leaves to the goal with probability 1e-17 per step, so in the end it does."""
    from ddma.methods.product_form import MixtureTransitions

    def part(p):
        lower, upper = np.zeros((2, 3, 1, 3))
        lower[[1, 2], 0, [1, 2]] = upper[[1, 2], 0, [1, 2]] = 1
        lower[0, 0, 0], upper[0, 0, 0], upper[0, 0, 1] = 1 - p, 1, p
        return IntervalTransitions.from_dense(lower, upper)

    model = MixtureTransitions([part(0.0), part(1e-14)], [0, 0], [1, 1])
    mixed = ci.MixedInputs(model, [[1.0]])
    V = np.array([0.5, 1, 0])
    pairs = np.arange(3)
    assert mixed.excess(V, V, pairs)[0] > 0 and mixed.excess(V, V, pairs)[1] == 0
    np.testing.assert_allclose(mixed.excess(V, V, pairs), model.excess(V, V, pairs), rtol=1e-12)
    goal = np.array([False, True, False])
    assert mixed.reach_avoid_probability(goal, horizon=None).upper[0] == pytest.approx(1)
