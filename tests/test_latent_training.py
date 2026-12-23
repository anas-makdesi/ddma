"""The learning part of Delgrange, Nowé and Pérez 2022 (ddma.methods.latent_training)."""

import numpy as np
import pytest

from ddma.methods import _autodiff as ad
from ddma.methods import latent_model as lm
from ddma.methods import latent_training as lt


class Line:
    """A point on [-1, 1] pushed left or right; the run is over outside."""

    n_labels, time_limit = 1, 30

    def __init__(self, continuous=False):
        self.n_actions, self.n_u = (0, 1) if continuous else (2, 0)

    def reset(self, k, rng):
        return rng.uniform(-0.5, 0.5, (k, 1))

    def step(self, x, u, rng):
        push = u if self.n_u else np.where(np.asarray(u)[:, None] == 1, 1.0, -1.0)
        x = x + 0.2 * push + rng.normal(0, 0.02, x.shape)
        return x, -0.5 * np.minimum(np.abs(x[:, 0]), 1.0), np.abs(x[:, 0]) > 1

    def observe(self, x):
        return x

    def labels(self, x):
        return np.abs(x) > 1


def small(**kw):
    return lt.TrainingOptions(
        **{"bits": 4, "steps": 6000, "start": 800, "hidden": (24, 24), "rate": 3e-3, **kw}
    )


def test_gradients_of_the_operations():
    rng = np.random.default_rng(0)
    x0, W0, b0 = rng.normal(size=(5, 3)), rng.normal(size=(4, 3)), rng.normal(size=4)

    def f(x, W, b):
        h = ad.leaky_relu(ad.affine(x, W, b), 0.2)
        a = ad.logsumexp(h, 1).reshape(-1, 1) * ad.sigmoid(h) - ad.softplus(2.0 * h)
        c = ad.concat([a[:, 1:], ad.exp(0.1 * h), np.ones((5, 1))])
        return ((3.0 - c) * c.sum(axis=0)).sum()

    v = [ad.Var(p) for p in (x0, W0, b0)]
    ad.backward(f(*v))
    for i, p in enumerate((x0, W0, b0)):
        for at in np.ndindex(p.shape):
            e = np.zeros(p.shape)
            e[at] = 1e-6
            hi, lo = (
                [q + s * e if j == i else q for j, q in enumerate((x0, W0, b0))] for s in (1, -1)
            )
            d = (f(*map(ad.Var, hi)).value - f(*map(ad.Var, lo)).value) / 2e-6
            assert v[i].grad[at] == pytest.approx(d, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("entropy_of", ["marginal", "states"])
@pytest.mark.parametrize("continuous", [False, True])
def test_gradient_of_the_loss(continuous, entropy_of):
    """The gradient of the whole training loss in some weights of every network."""
    env, opt = Line(continuous), small(latent_actions=3, hidden=(6, 5), entropy_of=entropy_of)
    rng = np.random.default_rng(1)
    M = lt._Model(env, 1, opt, rng)
    for p in M.params:
        p.value = p.value.astype(float) + rng.normal(0, 0.1, p.value.shape)
    k = 7
    u = rng.normal(size=(k, 1)) if continuous else rng.integers(0, 2, k)
    B = lt._Batch(
        rng.normal(size=(k, 1)), u, rng.uniform(-0.5, 0.5, k), rng.normal(size=(k, 1)),
        rng.integers(0, 2, (k, 1)) * 1.0, rng.integers(0, 2, (k, 1)) * 1.0,
    )  # fmt: skip
    noise = [v.astype(float) for v in M.noise(k, rng)]

    def loss():
        D, R, H, Ha = M.terms(B, noise, 0.6, 0.5, 0.5, 0.3)
        out = (D + 0.7 * R).sum() - 2.0 * H
        return out if Ha is None else out - 3.0 * Ha

    ad.backward(loss())
    grads = [p.grad.copy() for p in M.params]
    assert all(np.any(g != 0) for g in grads)
    for p, g in zip(M.params, grads):
        at = tuple(rng.integers(0, n) for n in p.value.shape)
        keep = p.value[at]
        vals = []
        for s in (1, -1):
            p.value[at] = keep + s * 1e-6
            vals.append(float(loss().value))
        p.value[at] = keep
        assert g[at] == pytest.approx((vals[0] - vals[1]) / 2e-6, rel=1e-4, abs=1e-5)


def test_densities_of_the_relaxations():
    """The relaxed bit and the relaxed action are densities: they integrate to 1."""
    at = np.linspace(-80, 80, 400_001)
    d = np.exp(lt._logistic_density(ad.Var(0.4 * at - 0.7), 0.4).value)
    assert float(d.sum() * (at[1] - at[0])) == pytest.approx(1.0, abs=1e-6)
    x = np.linspace(-9, 9, 100_001)[:, None]
    g = np.exp(lt._gauss(x, np.zeros((1, 1)), ad.Var(np.zeros((1, 1))), 0.3).value)
    assert float(g.sum() * (x[1, 0] - x[0, 0])) == pytest.approx(1.0, abs=1e-6)


def controller(env, bits=3):
    """Word: label, sign of x, |x| > 0.25; pushes towards 0."""
    from ddma.methods.neural_network import NeuralNetwork

    enc = NeuralNetwork([[[1.0], [-1.0]], [[1.0, -1.0], [1.0, 1.0]]], [[0, 0], [0, -0.25]])
    right = (np.arange(8) >> 1) & 1
    pi = np.stack([right, 1 - right], axis=1).astype(float)
    return lt.LatentController(enc, pi, np.full((8, 2), -0.1))


def test_cycles_and_checks():
    env, rng = Line(), np.random.default_rng(2)
    c = controller(env)
    x = np.array([[0.1], [0.3], [-0.3], [-1.2]])
    assert list(c.encode(env, x)) == [2, 6, 4, 5]
    C = lt.run_cycles(env, c, 500, rng)
    assert C.restart == 8 and np.all(np.diff(C.cycle) >= 0)
    first = np.r_[True, np.diff(C.cycle) > 0]
    last = np.r_[first[1:], True]
    assert np.all(C.z[first] == 8) and np.all(C.z_next[last] == 8)
    assert np.array_equal(C.z[1:][~first[1:]], C.z_next[:-1][~first[1:]])  # paths are joined
    assert np.array_equal(np.bincount(C.cycle), C.lengths + 2)
    assert C.inner.sum() == C.lengths.sum()
    assert np.allclose(np.bincount(C.cycle, C.reward), C.returns)
    # the model from these runs, checked on fresh ones
    policy = np.vstack([c.policy, [1.0, 0.0]])
    P = lm.estimate_transitions(C.z, C.a, C.z_next, 9, 2)
    M = lm.LatentModel(P, policy)
    D = lt.run_cycles(env, c, 2000, rng)
    m = M.probability(D.z, D.a, D.z_next)
    L = lm.loss_from_cycles(1 - m, D.cycle, env.time_limit + 2, 0.95)
    assert L.mean < L.upper < 1
    inner = D.inner
    b = lm.path_gap(m[inner], D.cycle[inner], 0.95, horizon=2, finished=np.flatnonzero(D.over))
    # frequencies of "|x| > 0.25 and right after two steps" against the model
    start = np.bincount(D.z_next[D.z == 8], minlength=9) / 2000
    chain = np.stack([M.chain().row(k) for k in range(9)])
    second = D.z_next[inner][np.flatnonzero(np.r_[True, np.diff(D.cycle[inner]) > 0]) + 1]
    gap = np.abs(np.bincount(second, minlength=9) / 2000 - start @ chain @ chain)
    assert np.all(gap <= b.value) and not b.trivial


@pytest.mark.parametrize("continuous, replay", [(False, "bucket"), (True, "loss")])
def test_training_imitates_a_controller(continuous, replay):
    env = Line(continuous)

    def policy(y, rng):
        return np.clip(-2 * y, -1, 1) if continuous else (y[:, 0] < 0).astype(int)

    opt = small(
        latent_actions=3, replay=replay, mix=0.3, entropy=2.0, tau_entropy=1e-3, tau_rate=1e-3
    )
    calls = []
    rec = lt.train_latent_model(
        env, policy, opt, report=lambda c, t: calls.append(t) or t, report_every=3000
    )
    assert [h["steps"] for h in rec.history] == calls and calls[-1] == 6000
    assert rec.history[-1]["latent_states"] >= 3
    C = lt.run_cycles(env, rec.controller, 300, np.random.default_rng(0))
    assert C.over.mean() < 0.2  # doing nothing useful leaves [-1, 1] almost always
    assert np.allclose(rec.controller.policy.sum(axis=1), 1)


def test_same_seed_same_result():
    env = Line()

    def policy(y, rng):
        return rng.integers(0, 2, len(y))

    a, b = (lt.train_latent_model(env, policy, small(steps=1600)).controller for _ in range(2))
    assert np.array_equal(a.policy, b.policy)


def test_refusals():
    with pytest.raises(ValueError, match="bits"):
        lt.train_latent_model(Line(), lambda y, r: np.zeros(len(y), int), small(bits=1))
    with pytest.raises(ValueError, match="latent_actions"):
        lt.train_latent_model(Line(True), lambda y, r: 0 * y, small())
    with pytest.raises(ValueError, match="replay"):
        lt.train_latent_model(Line(), lambda y, r: y, small(replay="x"))
    with pytest.raises(ValueError, match="entropy_of"):
        lt.train_latent_model(Line(), lambda y, r: y, small(entropy_of="x"))
    with pytest.raises(ValueError, match="exceed"):
        lt.train_latent_model(Line(), lambda y, r: np.zeros(len(y), int), small(steps=100))
