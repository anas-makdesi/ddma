"""Expected total cost with input vectors (R-0289): a room with a formula for the best input, fine
lists of numbered inputs, simulated runs of the real system, and searches that miss the best
input."""

from __future__ import annotations

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core import FiniteCosts, InputCosts, expected_cost
from ddma.methods.pwa_control import EuclideanBall

pytest.importorskip("scipy")
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.stats import norm  # noqa: E402

HEAT = core.Box([0.0], [1.0])


def room(keeps, shift, lo, hi, n, inputs=HEAT, disturbed=False, law=None, **options):
    """x+ = keeps * x + shift + u (+ w) + noise, its grid and the model."""
    extra = {"E": [[1.0]], "disturbance": core.Box([-0.05], [0.05])} if disturbed else {}
    nominal = core.LinearSystem(
        [[keeps]], [[1.0]], core.Box([lo], [hi]), inputs, c=[shift], **extra
    )
    system = core.StochasticSystem.from_nominal(nominal, law or core.GaussianNoise(std=[0.3]))
    X = ddma.RectangularPartition.uniform([lo], [hi], [n])
    return core.vector_input_abstraction(system, X, **options)


def one_law():
    """The next temperature is 19.4 + u + noise from everywhere, so one number decides; cells of
    one degree, the target is [19.5, 20.5]."""
    return room(0.0, 19.4, 17.5, 22.5, 5), np.array([0, 0, 1, 0, 0, 0], bool)


def hit(u):
    return norm.cdf((1.1 - u) / 0.3) - norm.cdf((0.1 - u) / 0.3)


def leave(u):
    return 1 - norm.cdf((3.1 - u) / 0.3) + norm.cdf((-1.9 - u) / 0.3)


def smallest(f):
    return minimize_scalar(f, bounds=(0, 1), method="bounded", options={"xatol": 1e-10})


# ------------------------------------------------------------------ formulas
def test_one_step_of_the_room():
    ab, target = one_law()
    heat = core.QuadraticCost(input_linear=1.0)
    r = core.expected_cost_bounds(ab, 1, heat, outside=10.0, target=target, final=10.0)
    best = smallest(lambda u: u + 10 * (1 - hit(u)))
    assert best.fun == pytest.approx(1.5422, abs=1e-4)  # the example of R-0289
    assert r.lower[0] <= r.limit[0] <= best.fun <= r.upper[0] + 1e-12
    assert r.upper[0] == pytest.approx(best.fun, abs=1e-5)
    assert r.lower[0] == pytest.approx(best.fun, rel=2e-3)
    assert r.controller.policy[0, 0, 0] == pytest.approx(best.x, abs=1e-3)
    assert r.upper[2] == r.lower[2] == 0 and r.upper[5] == r.lower[5] == 10
    assert r.controller.choose([20.0], 0) is None  # the run has ended
    assert r.at([18.0]) == (r.lower[0], r.upper[0])


def test_the_room_until_it_is_warm():
    ab, target = one_law()
    cost = core.QuadraticCost(constant=1.0, input_linear=1.0)
    r = core.expected_cost_bounds(ab, None, cost, outside=10.0, target=target)
    best = smallest(lambda u: (1 + u + 10 * leave(u)) / (hit(u) + leave(u)))
    assert best.fun == pytest.approx(1.6791, abs=1e-4)  # the example of R-0289
    assert r.lower[0] <= r.limit[0] <= best.fun <= r.upper[0] + 1e-12
    assert r.upper[0] == pytest.approx(best.fun, abs=1e-5)
    assert r.lower[0] == pytest.approx(best.fun, rel=3e-3)
    assert r.controller.policy.shape == (6, 1) and r.horizon is None
    claim = r.guarantee.claim
    assert claim.kind == "expected_cost" and "every controller" in claim.conditions
    assert claim.to_dict()["horizon"] is None


def test_linear_quadratic_control_lies_between_the_numbers():
    # Bertsekas 2017, Vol. I, Sec. 3.1: x+ = a x + u + noise, cost x^2 + r u^2, final cost x^2; the
    # sides of the grid and of the input box are far away
    a, r, steps, std = 0.9, 0.5, 3, 0.2
    ab = room(a, 0.0, -2.0, 2.0, 80, core.Box([-2.0], [2.0]), law=core.GaussianNoise(std=[std]))
    cost = core.QuadraticCost(state_weight=1.0, input_weight=r)
    final = core.QuadraticCost(state_weight=1.0)
    b = core.expected_cost_bounds(ab, steps, cost, outside=9.0, final=final)
    x = np.linspace(-1, 1, 21)
    k, rest = 1.0, 0.0
    for _ in range(steps):
        rest += std**2 * k
        gain = -a * k / (r + k)
        k = 1.0 + a**2 * k * r / (r + k)
    lower, upper = b.at(x[:, None])
    assert np.all(lower <= k * x**2 + rest) and np.all(k * x**2 + rest <= upper)
    assert np.all(upper - lower <= 0.12 + 0.15 * np.abs(x))
    u = b.controller.policy[0, b.controller.model_state(x[:, None]), 0]
    assert u == pytest.approx(gain * x, abs=0.08)


# ------------------------------------------------------------------ against numbered inputs
def by_hand(model, costs, inputs, steps, may_stop, highest):
    """The recursion for a list of inputs, without a table of costs; the best value per state."""
    n = model.n_states
    act = np.flatnonzero(~costs.ends)
    q, a = np.repeat(act, len(inputs)), np.tile(inputs, (act.size, 1))
    finite = model.numbered(q, a)
    pairs = (q[:, None] * finite.n_inputs + 0).ravel() + np.tile(np.arange(len(inputs)), act.size)
    J = costs.terminal.copy()
    if steps is None:
        J[act], steps = 0.0, 400
    for _ in range(steps):
        total = costs.value(q, a) + finite.mean(J, highest, pairs)
        new = costs.terminal.copy()
        best = total.reshape(act.size, -1).min(axis=1)
        new[act] = np.minimum(best, costs.terminal[act]) if may_stop else best
        J = new
    assert n == J.size
    return J


@pytest.mark.parametrize("horizon", [3, None])
@pytest.mark.parametrize("may_stop", [False, True])
@pytest.mark.parametrize("disturbed", [False, True])
def test_no_list_of_inputs_beats_the_bounds(horizon, may_stop, disturbed):
    model = room(0.9, 1.8, 17.0, 23.0, 12, disturbed=disturbed).abstract.model
    ends = np.zeros(13, bool)
    ends[[5, 6, 12]] = True
    terminal = np.where(ends, 0.0, 6.0)
    terminal[12] = 30.0
    costs = InputCosts.quadratic(terminal, np.linspace(0.5, 1, 13), 1.0, 0.2, 0.3, ends)
    r = expected_cost(model, costs, horizon, may_stop=may_stop)
    fine = np.linspace(0, 1, 201)[:, None]
    best = by_hand(model, costs, fine, horizon, may_stop, True)
    helped = by_hand(model, costs, fine, horizon, may_stop, False)
    assert np.all(r.limit <= best + 1e-9) and np.all(r.lower <= helped + 1e-9)
    assert np.all(r.lower <= r.limit) and np.all(r.limit <= r.upper)
    # the controller is as good as the list, up to the distance of its points
    assert np.all(r.upper <= best * (1.01 if disturbed else 1.001) + 1e-9)
    if not disturbed:
        assert np.all(r.upper - r.limit <= 0.03 * r.upper + 1e-9)
    assert np.all(helped - r.lower <= 0.03 * helped + 1e-9)
    # the policy says where to stop, and has the value that is claimed
    again = expected_cost(model, costs, horizon, r.policy, may_stop=may_stop)
    assert again.limit is None
    assert again.upper == pytest.approx(r.upper, abs=1e-6)
    assert np.all(again.lower >= r.lower - 1e-9) and np.all(again.lower <= again.upper)


@pytest.mark.parametrize("horizon", [2, None])
def test_two_inputs(horizon):
    box = core.Box([-0.5, -0.5], [0.5, 0.5])
    nominal = core.LinearSystem(0.5 * np.eye(2), np.eye(2), core.Box([-1, -1], [1, 1]), box)
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.2, 0.2]))
    X = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [5, 5])
    model = core.vector_input_abstraction(system, X, tol=0.02).abstract.model
    ends = np.zeros(26, bool)
    ends[[12, 25]] = True
    terminal = np.where(ends, 0.0, 5.0)
    terminal[25] = 20.0
    costs = InputCosts.quadratic(terminal, 1.0, [1.0, 2.0], 0.0, [0.0, 0.1], ends)
    r = expected_cost(model, costs, horizon, may_stop=False)
    side = np.linspace(-0.5, 0.5, 21)
    fine = np.array([(a, b) for a in side for b in side])
    best = by_hand(model, costs, fine, 40 if horizon is None else horizon, False, True)
    if horizon is not None:
        assert np.all(r.limit <= best + 1e-9)
    assert np.all(r.upper <= best * 1.03 + 1e-9)
    assert np.all(r.upper - r.limit <= 0.2 * r.upper + 1e-9)


# ------------------------------------------------------------------ the answers stay valid
@pytest.mark.parametrize("budget", [1, 20])
@pytest.mark.parametrize("horizon", [4, None])
def test_a_poor_search_gives_loose_numbers_not_wrong_ones(budget, horizon):
    good = room(0.9, 1.8, 17.0, 23.0, 12).abstract.model
    poor = room(0.9, 1.8, 17.0, 23.0, 12, budget=budget, pieces=1, tol=0.2).abstract.model
    ends = np.zeros(13, bool)
    ends[[5, 6, 12]] = True
    costs = InputCosts.quadratic(np.append(np.zeros(12), 30.0), 1.0, 1.0, ends=ends)
    a, b = (expected_cost(m, costs, horizon, may_stop=False) for m in (good, poor))
    assert np.all(b.lower <= a.upper) and np.all(b.limit <= a.upper + 1e-9)
    assert np.all(b.upper >= a.limit - 1e-9)


def test_a_controller_that_changes_over_time_pays_at_least_lower():
    model = room(0.9, 1.8, 17.0, 23.0, 12).abstract.model
    ends = np.zeros(13, bool)
    ends[[5, 6, 12]] = True
    costs = InputCosts.quadratic(np.append(np.zeros(12), 30.0), 1.0, 1.0, ends=ends)
    r = expected_cost(model, costs, 5, may_stop=False)
    rng = np.random.default_rng(4)
    for _ in range(20):
        mine = expected_cost(model, costs, 5, rng.uniform(0, 1, (5, 13, 1)), may_stop=False)
        assert np.all(mine.lower >= r.lower - 1e-9) and np.all(mine.upper >= r.limit - 1e-9)


def test_simulated_runs_of_the_system_lie_between_the_numbers():
    ab = room(0.9, 1.8, 17.0, 23.0, 60)
    cost = core.QuadraticCost(1.0, 0.1, 20.0, 1.0, 0.0, 0.5)
    target = np.append((np.arange(60) >= 25) & (np.arange(60) < 35), False)
    r = core.expected_cost_bounds(ab, None, cost, outside=50.0, target=target)
    rng, k = np.random.default_rng(0), 10_000
    x, paid, on = np.full(k, 18.1), np.zeros(k), np.ones(k, bool)
    for _ in range(500):
        q = r.controller.model_state(x[:, None])
        paid[on & (q == 60)] += 50.0
        on &= (q < 60) & ~target[q]
        if not on.any():
            break
        u = r.controller.policy[q[on], 0]
        paid[on] += cost(x[on, None], u[:, None])
        x[on] = 0.9 * x[on] + 1.8 + u + 0.3 * rng.normal(size=on.sum())
    assert not on.any()
    lower, upper = r.at([18.1])
    error = 4 * paid.std() / np.sqrt(k)
    assert lower - error <= paid.mean() <= upper + error
    assert upper < 1.4 * lower


# ------------------------------------------------------------------ special cases
def test_a_run_that_may_never_end():
    # cut-off noise: from the cold side the target is out of reach, and the grid is never left
    law = core.GaussianNoise(std=[0.05], support=core.Box([-0.1], [0.1]))
    ab = room(0.5, 0.0, -2.0, 2.0, 8, core.Box([-0.1], [0.1]), law=law)
    target = np.zeros(9, bool)
    target[7] = True
    r = core.expected_cost_bounds(ab, None, core.QuadraticCost(1.0), outside=9.0, target=target)
    assert np.all(np.isinf(r.upper[:7])) and r.upper[7] == 0
    assert np.all(r.lower[:7] >= 40)  # grows without end; it stops after a number of steps
    # with a price for stopping every number is finite
    ends = np.zeros(9, bool)
    ends[8] = True
    r = expected_cost(
        ab.abstract.model, InputCosts.quadratic(np.full(9, 7.0), 1.0, ends=ends), None
    )
    assert np.all(r.upper == 7) and r.lower == pytest.approx(np.full(9, 7.0), abs=1e-6)
    assert np.all(np.isnan(r.policy))


def test_free_steps_cost_nothing():
    ab = room(0.9, 1.8, 17.0, 23.0, 12)
    target = np.zeros(13, bool)
    target[[5, 6]] = True
    r = core.expected_cost_bounds(ab, None, core.QuadraticCost(), outside=0.0, target=target)
    assert np.all(r.lower == 0) and np.all(r.upper <= 1e-4)


def test_equal_values_leave_only_the_price():
    model = room(0.9, 1.8, 17.0, 23.0, 12).abstract.model
    r = expected_cost(
        model, InputCosts.quadratic(np.full(13, 2.0), 0.0, 3.0, 0.4), 1, may_stop=False
    )
    assert r.upper == pytest.approx(np.full(13, 2.0)) and r.lower == pytest.approx(r.upper)
    assert np.all(r.policy[0] == 0.4)


def test_costs_of_your_own():
    # fuel |u|, without saying where it is smallest
    def fuel(states, inputs):
        return np.abs(inputs).sum(axis=1)

    def least(states, lo, hi):
        return np.maximum(np.maximum(lo, -hi), 0).sum(axis=1)

    model = room(0.9, 2.0, 17.0, 23.0, 12, core.Box([-1.0], [1.0])).abstract.model
    terminal = np.abs(np.append(np.linspace(-5, 5, 12), 9.0))
    costs = InputCosts(terminal, fuel, least)
    r = expected_cost(model, costs, 3, may_stop=False)
    best = by_hand(model, costs, np.linspace(-1, 1, 401)[:, None], 3, False, True)
    assert np.all(r.limit <= best + 1e-9) and np.all(r.upper <= best * 1.001)
    assert np.all(r.upper - r.limit <= 0.02 * r.upper)


@pytest.mark.parametrize("horizon", [1, 3])
def test_outside_the_grid_the_price_still_counts(horizon):
    # nothing is known there about the next state, but the cheapest input is not the first one tried
    model = room(0.9, 2.0, 17.0, 23.0, 6).abstract.model
    costs = InputCosts(np.ones(7), lambda q, a: a[:, 0], lambda q, lo, hi: lo[:, 0])
    r = expected_cost(model, costs, horizon, may_stop=False)
    free = expected_cost(model, costs, horizon, np.zeros((7, 1)), may_stop=False)
    assert np.all(free.upper == 1.0)
    assert np.all(r.lower <= 1.0) and np.all(r.limit <= 1.0)
    assert r.upper == pytest.approx(np.ones(7), abs=2e-2)


def test_a_target_beyond_the_grid():
    ab = room(0.0, 19.4, 17.0, 20.0, 3, core.Box([0.0], [3.0]))
    r = core.expected_cost_bounds(
        ab, 1, core.QuadraticCost(), outside=10.0, target=core.Box([21.0], [25.0]), final=5.0
    )
    assert r.at([22.0]) == (0.0, 10.0)
    assert np.all(r.lower[:3] <= 1e-3)  # u = 3 lands at 22.4, in the target
    everywhere = np.array([False, False, False, True])
    r = core.expected_cost_bounds(ab, 1, core.QuadraticCost(), outside=10.0, target=everywhere)
    assert r.at([22.0]) == (0.0, 0.0)


def test_costs_that_touch_zero_are_accepted():
    model, rng = room(0.9, 1.8, 17.0, 23.0, 3).abstract.model, np.random.default_rng(0)
    for w, line in zip(rng.uniform(0.1, 1, 60), rng.uniform(-1, 0, 60)):
        square = InputCosts.quadratic(np.ones(4), line**2 / (4 * w), w, 0.0, line)
        assert np.all(expected_cost(model, square, 1).lower >= 0)


def test_a_given_controller_on_a_ball_of_inputs():
    from ddma.methods.continuous_inputs import ContinuousInputTransitions, QuadraticBounds

    ball = EuclideanBall([0.5, 0.5], 0.3)
    half = (np.full((2, 2), 0.5), np.zeros((2, 2, 2)))
    model = ContinuousInputTransitions(QuadraticBounds(ball, half, half))
    costs = InputCosts.quadratic([5.0, 0.0], linear=1.0, ends=np.array([False, True]))
    r = expected_cost(model, costs, None, np.full((2, 2), 0.5), may_stop=False)
    assert r.upper[0] == pytest.approx(2.0, abs=1e-6)  # 1 per step, two steps on average
    assert 0.99 * 2 <= r.lower[0] <= 2.0
    with pytest.raises(NotImplementedError, match="price"):
        expected_cost(model, costs, None, may_stop=False)


def test_a_smaller_price_over_a_box_is_exact():
    rng = np.random.default_rng(2)
    costs = InputCosts.quadratic([0.0, 1.0], [1.0, 2.0], [0.0, 2.0, 0.0], 0.3, [1.0, -0.7, -1.0])
    lo = rng.uniform(-1, 1, (50, 3))
    hi = lo + rng.uniform(0, 1, (50, 3))
    states = rng.integers(0, 2, 50)
    least, at = costs.lowest(states, lo, hi), costs.cheapest(states, lo, hi)
    assert np.all((at >= lo) & (at <= hi)) and costs.value(states, at) == pytest.approx(least)
    for _ in range(100):
        assert np.all(costs.value(states, rng.uniform(lo, hi)) >= least - 1e-12)


def test_quadratic_cost_over_cells():
    c = core.QuadraticCost(1.0, [1.0, 2.0], [0.0, 0.5], [3.0], 0.1, [0.2])
    lo, hi = np.array([[-1.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [2.0, 2.0]])
    a, b = c.state_range(lo, hi)
    assert a == pytest.approx([1.0, 1 + 1 + 0.5]) and b == pytest.approx([2.5, 1 + 4 + 4.5])
    assert c([[1.0, 1.0]], [[1.1]]) == pytest.approx([1 + 1 + 0.5 + 3 + 0.22])


# ------------------------------------------------------------------ refusals
def test_refusals():
    ab, target = one_law()
    model = ab.abstract.model
    fine = InputCosts.quadratic(np.zeros(6), 1.0)
    with pytest.raises(ValueError, match="finite price"):
        InputCosts.quadratic([np.inf, 0.0])
    with pytest.raises(ValueError, match="weights"):
        InputCosts.quadratic([0.0], weight=-1.0)
    with pytest.raises(ValueError, match="one boolean"):
        InputCosts.quadratic([0.0], ends=[1])
    with pytest.raises(ValueError, match="running costs"):
        expected_cost(model, InputCosts.quadratic(np.zeros(6), linear=-1.0), 2)
    with pytest.raises(ValueError, match="one terminal cost"):
        expected_cost(model, InputCosts.quadratic(np.zeros(5)), 2)
    with pytest.raises(TypeError, match="InputCosts"):
        expected_cost(model, FiniteCosts(np.zeros(6), np.zeros((6, 1))), 2)
    with pytest.raises(ValueError, match="horizon"):
        expected_cost(model, fine, 1.5)
    with pytest.raises(ValueError, match="shape"):
        expected_cost(model, fine, 2, np.zeros((3, 6, 1)))
    with pytest.raises(ValueError, match="outside the input set"):
        expected_cost(model, fine, 2, np.full((6, 1), 2.0))
    with pytest.raises(ValueError, match="has to be taken"):
        expected_cost(model, fine, 2, np.full((6, 1), np.nan), may_stop=False)
    chain = core.MarkovTransitions.from_dense([[[1.0]]])
    with pytest.raises(ValueError, match="without a time limit"):
        expected_cost(chain, FiniteCosts([0.0], [[1.0]]), None)
    with pytest.raises(TypeError, match="numbered inputs"):
        expected_cost(chain, InputCosts.quadratic([0.0]), 1)
    with pytest.raises(ValueError, match="outside"):
        core.expected_cost_bounds(ab, 1, core.QuadraticCost(), outside=np.inf, target=target)
    with pytest.raises(ValueError, match="without an input"):
        core.expected_cost_bounds(ab, 1, core.QuadraticCost(), outside=1.0,
                                  final=core.QuadraticCost(input_weight=1.0))  # fmt: skip
    with pytest.raises(TypeError, match="QuadraticCost"):
        core.expected_cost_bounds(ab, 1, 3.0, outside=1.0)
    listed = core.interval_abstraction(
        ab.concrete, ab.relation.witness.partition, ddma.FinitePointPartition([[0.0], [1.0]])
    )
    with pytest.raises(TypeError, match="vector_input_abstraction"):
        core.expected_cost_bounds(listed, 1, core.QuadraticCost(), outside=1.0)
