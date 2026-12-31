"""Training a controller with PPO: it learns easy tasks, respects boxes, wrapping and seeds."""

import numpy as np
import pytest

from ddma import core
from ddma.core.system.noise import GaussianNoise
from ddma.methods.policy_training import PolicyOptions, train_policy

ONE = core.Box([-1], [1])


def shift(step=0.3, std=0.02):
    nominal = core.DiscreteTimeSystem(lambda x, u, w: x + step * u, ONE, ONE)
    return core.StochasticSystem.from_nominal(nominal, GaussianNoise(std=[std]))


def nowhere(x):
    return np.zeros(len(x), bool)


def test_learns_to_reach_the_target():
    options = PolicyOptions(steps=80_000, horizon=30, hidden=(16, 16), rate=1e-3)
    p = train_policy(
        shift(), ONE, ONE, lambda x: x[:, 0] > 0.6, nowhere, np.random.default_rng(0), options
    )
    assert p.record.shape == (20, 3) and p.record[-1, 0] == 20 * 32 * 128
    assert p.record[-3:, 1].min() > 0.9 and p.record[0, 1] < 0.8
    # it goes right from the left end, and stays in the input box
    u = p(np.linspace(-1, 1, 50)[:, None])
    assert u.shape == (50, 1) and np.all(np.abs(u) <= 1) and np.all(u[:35] > 0.2)


def test_periodic_axis_goes_the_short_way():
    """From 0.8 to a target around -0.8 the short way leads over the end of the circle."""
    options = PolicyOptions(steps=80_000, horizon=30, hidden=(16, 16), rate=1e-3, step=-0.3)
    args = (lambda x: np.abs(x[:, 0] + 0.8) < 0.1, nowhere)
    starts = lambda rng, k: rng.uniform(0.6, 0.9, (k, 1))  # noqa: E731
    p = train_policy(shift(0.2), ONE, ONE, *args, np.random.default_rng(1), options,
                     starts=starts, periodic=(0,))  # fmt: skip
    assert p.record[-1, 1] > 0.9
    assert p([[0.75]])[0, 0] > 0.3


def test_same_seed_same_controller_and_extra_reward_is_used():
    options = PolicyOptions(steps=8_000, hidden=(8,))
    args = (shift(), ONE, ONE, lambda x: x[:, 0] > 0.6, lambda x: x[:, 0] < -0.6)
    x = np.linspace(-1, 1, 9)[:, None]
    a, b = (train_policy(*args, np.random.default_rng(3), options)(x) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    c = train_policy(*args, np.random.default_rng(3), options, extra=lambda x: -x[:, 0])(x)
    assert not np.array_equal(a, c)


def test_shares_are_not_a_number_when_no_run_ends():
    options = PolicyOptions(steps=1, runs=2, length=4, horizon=100, hidden=(4,), batch=8)
    p = train_policy(shift(0.0, 1e-6), ONE, ONE, nowhere, nowhere, np.random.default_rng(0),
                     options, starts=lambda rng, k: np.zeros((k, 1)))  # fmt: skip
    assert p.record.shape == (1, 3) and np.isnan(p.record[0, 1:]).all()


def test_bad_options():
    with pytest.raises(ValueError, match="runs must be positive"):
        PolicyOptions(runs=0)


def test_trained_controller_wraps_periodic_axes():
    options = PolicyOptions(steps=4_000, hidden=(8,))
    p = train_policy(shift(), ONE, ONE, lambda x: x[:, 0] > 0.6, nowhere,
                     np.random.default_rng(0), options, periodic=(0,))  # fmt: skip
    np.testing.assert_allclose(p([[0.3], [-0.9]]), p([[2.3], [1.1]]), atol=1e-12)
