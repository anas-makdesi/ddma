"""The reproduction script of Delgrange, Nowé and Pérez 2023: the stored models give the reported
picture on small runs (full numbers: ``reproductions/expected/iclr2023_delgrange.txt``), and its
evaluation of one run on a model is right."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import MarkovTransitions
from ddma.methods import latent_model as lm
from ddma.methods import latent_training as lt

ROOT = Path(__file__).resolve().parents[1] / "reproductions"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("iclr2023", ROOT / "iclr2023_delgrange.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["iclr2023"] = m
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("key", ["cartpole", "mountaincar", "acrobot", "pendulum"])
def test_stored_models(script, key):
    c, T, history = script.load(key)
    env, rng = script.SYSTEMS[key], np.random.default_rng(4)
    assert history[-1]["steps"] == 400_000
    assert 2 * c.n_codes == 2 ** script.OPTIONS[key]["bits"] and T.restart == c.n_codes
    runs = lt.run_cycles(env, c, 60, rng)
    p = T.probability(runs.z, runs.a, runs.z_next)
    assert np.all((p >= 0) & (p <= 1 + 1e-6))
    loss = lm.loss_from_cycles(1 - np.clip(p, 0, 1), runs.cycle, env.time_limit + 2, 0.95)
    assert loss.mean < 0.85
    assert lm.reach_gap(loss, script.GAMMA).trivial
    # a row of the table is a distribution, equal to the probabilities it is made of
    z = int(runs.z[runs.inner][0])
    model = lm.LatentModel(
        T.table([z], prune=1e-7), np.vstack([c.policy, np.eye(c.policy.shape[1])[0]])
    )
    to = np.arange(c.n_codes + 1)
    row = model.probability(np.full(to.size, z), np.zeros(to.size, int), to)
    assert row.sum() == pytest.approx(1)
    assert np.allclose(row, T.probability(np.full(to.size, z), 0 * to, to), atol=1e-3)


def test_one_run_on_a_model(script):
    """States 0 (goal bit off), 1 (goal), 2 = restart; from 0: goal 0.3, stays 0.5, ends 0.2."""
    g = script.GAMMA
    P = MarkovTransitions(1, [0, 3, 4, 5], [0, 1, 2, 2, 0], [0.5, 0.3, 0.2, 1.0, 1.0])
    model = lm.LatentModel(P, np.ones((3, 1)), [[-0.5], [0.0], [0.0]])
    V, F = script.values_on_model("mountaincar", model)
    assert V == pytest.approx(-0.5 / (1 - 0.5 * g))
    assert F == pytest.approx(0.2 * g / (1 - 0.5 * g))
    # the same by runs of the model
    rng, n = np.random.default_rng(0), 20_000
    chain = np.array([[0.5, 0.3, 0.2], [0, 0, 1.0], [1.0, 0, 0]])
    cols = []
    for k in range(n):
        z = 2
        while True:
            to = rng.choice(3, p=chain[z]) if z == 0 else (2 if z == 1 else 0)
            cols.append((z, 0, to, -0.5 if z == 0 else 0.0, k))
            z = to
            if z == 2:
                break
    z, a, z_next, r, cycle = map(np.array, zip(*cols))
    runs = lt.Cycles(z, a, z_next, r, cycle, 2, np.zeros(n), np.zeros(n), np.ones(n, bool))
    Vr, Fr = script.values_in_runs("mountaincar", runs)
    assert Vr == pytest.approx(V, abs=0.02) and Fr == pytest.approx(F, abs=0.015)
