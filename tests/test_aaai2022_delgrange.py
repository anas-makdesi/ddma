"""The reproduction script of Delgrange, Nowé and Pérez 2022: its systems are those of Gymnasium,
and the stored controllers give the reported picture (small runs; the full numbers are in
``reproductions/expected/aaai2022_delgrange.txt``)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.methods import latent_model as lm
from ddma.methods import latent_training as lt

ROOT = Path(__file__).resolve().parents[1] / "reproductions"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("aaai2022", ROOT / "aaai2022_delgrange.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["aaai2022"] = m
    spec.loader.exec_module(m)
    return m


STATES = {
    "cartpole": ("CartPole-v1", [2.4, 2, 0.2, 2]),
    "mountaincar": ("MountainCar-v0", None),
    "acrobot": ("Acrobot-v1", [3, 3, 6, 6]),
    "pendulum": ("Pendulum-v1", [3, 8]),
}


@pytest.mark.parametrize("key", STATES)
def test_systems_are_those_of_gymnasium(script, key):
    gym = pytest.importorskip("gymnasium")
    name, half = STATES[key]
    env, rng = script.SYSTEMS[key], np.random.default_rng(0)
    ref = gym.make(name).unwrapped
    ref.reset(seed=0)
    lo, hi = ([-1.2, -0.07], [0.6, 0.07]) if half is None else (-np.array(half), half)
    s = rng.uniform(lo, hi, (100, len(hi)))
    u = rng.uniform(-3, 3, (100, 1)) if key == "pendulum" else rng.integers(0, env.n_actions, 100)
    after, r, over = env.step(s, u)
    for k in range(100):
        ref.state = s[k].copy()
        if key == "cartpole":
            ref.steps_beyond_terminated = None
        y, reward, done, _, _ = ref.step(u[k])
        assert np.allclose(env.observe(after[k : k + 1])[0], y, atol=1e-6)
        assert env.gym_return(r[k], 1) == pytest.approx(reward, abs=1e-6)
        assert over[k] == done
    assert np.all(np.abs(r) <= 0.5 + 1e-12)


@pytest.mark.parametrize("key", STATES)
def test_stored_controllers(script, key):
    _, learned, history = script.load(key)
    assert history[-1]["steps"] == 1_000_000
    rng, env = np.random.default_rng(4), script.SYSTEMS[key]
    build = lt.run_cycles(env, learned, 60, rng)
    model = script.finite_model(learned, build)
    runs = lt.run_cycles(env, learned, 60, rng)
    match = model.probability(runs.z, runs.a, runs.z_next)
    loss = lm.loss_from_cycles(1 - match, runs.cycle, env.time_limit + 2, 0.95)
    assert 0.1 < loss.mean < 0.8  # the source: 1/5 to 3/5 for most systems
    assert lm.reach_gap(loss, script.GAMMA).trivial
    # labels are kept: they are the first bits of the latent state
    x = env.reset(50, rng)
    z = learned.encode(env, x)
    assert np.array_equal((z[:, None] >> np.arange(env.n_labels)) & 1, env.labels(x))
