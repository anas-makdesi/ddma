"""The learning part of Delgrange, Nowé and Pérez 2023 (ddma.methods.latent_transport)."""

import itertools

import numpy as np
import pytest

from ddma.methods import _autodiff as ad
from ddma.methods import latent_model as lm
from ddma.methods import latent_training as lt
from ddma.methods import latent_transport as tr


class Line:
    """A point pushed left or right, or by an amount in [-1, 1]; over outside [-1, 1]."""

    n_labels, time_limit = 1, 12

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
    base = dict(
        bits=4, steps=16_000, start=1000, hidden=(32, 32), activation="relu", slope=0.2,
        rate=3e-3, critic_rate=3e-3, weight_transition=20.0, weight_stationary=20.0,
        critic_updates=2, scale=True,
    )  # fmt: skip
    return tr.TransportOptions(**{**base, **kw})


def batch(M, k, rng):
    m = M.n_labels
    u = np.eye(M.A)[rng.integers(0, M.A, k)] if M.discrete else rng.normal(size=(k, M.n_u))
    return tr._Batch(
        rng.normal(size=(k, 1)), u, rng.uniform(-0.5, 0.5, k), rng.normal(size=(k, 1)),
        rng.integers(0, 2, (k, m)) * 1.0, rng.integers(0, 2, (k, m)) * 1.0,
    )  # fmt: skip


def as_double(params, rng):
    for p in params:
        p.value = p.value.astype(float) + rng.normal(0, 0.1, p.value.shape)


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("continuous", [False, True])
def test_gradients(continuous, activation):
    """Both losses, with the second derivatives in the penalty, in one weight of every array."""
    rng = np.random.default_rng(1)
    opt = small(hidden=(7, 6), latent_actions=3, activation=activation)
    M = tr._Model(Line(continuous), 1, opt, rng)
    as_double(M.params + M.critic_params, rng)
    B, noise = batch(M, 5, rng), [v.astype(float) for v in M.noise(5, rng)]
    for f, params in (
        (lambda: M.loss(B, noise)[0], M.params),
        (lambda: M.critic_loss(B, noise), M.critic_params),
    ):
        for p in params:
            p.grad = None
        ad.backward(f())
        grads = [np.zeros_like(p.value) if p.grad is None else p.grad.copy() for p in params]
        assert sum(np.abs(g).max(initial=0) > 1e-9 for g in grads) > len(grads) / 2
        for p, g in zip(params, grads):
            if not p.value.size:
                continue
            at, v = np.unravel_index(np.argmax(np.abs(g)), g.shape), p.value
            v0, vals = v[at], []
            for h in (1e-6, -1e-6):
                v[at] = v0 + h
                vals.append(float(f().value))
            v[at] = v0
            assert g[at] == pytest.approx((vals[0] - vals[1]) / 2e-6, rel=1e-4, abs=1e-5)


def test_slope_is_the_gradient_of_the_network():
    rng = np.random.default_rng(2)
    for activation in ("tanh", "relu"):
        net = lt._Net.draw((4, 9, 8, 1), 0.2, rng, activation)
        as_double([*net.W, *net.b], rng)
        x = rng.normal(size=(6, 4))
        g = tr._slope(net, x).value
        for j in range(4):
            e = 1e-6 * np.eye(4)[j]
            d = (net(x + e).value - net(x - e).value)[:, 0] / 2e-6
            assert np.allclose(g[:, j], d, atol=1e-6)
        assert np.array_equal(tr._slope(net, x, 2).value, g[:, 2:])


def words(n):
    return np.array(list(itertools.product((0, 1), repeat=n)), float)


def bit_model(n=3, c=2, seed=0, size=1.5):
    rng = np.random.default_rng(seed)
    M = tr.BitModel(n, c, (9, 8), "tanh", 0.0, rng)
    for p in M.params:
        p.value = p.value + rng.normal(0, size, p.value.shape).astype(np.float32)
    return M


def test_bits_are_a_distribution_and_depend_on_earlier_bits_only():
    M, w, rng = bit_model(), words(3), np.random.default_rng(1)
    for c in rng.normal(size=(4, 2)):
        cond = np.tile(c, (8, 1))
        p = M.probability(cond, w)
        assert p.sum() == pytest.approx(1, abs=1e-6)
        first = M.probability(cond, w, 1)
        for b in (0, 1):
            assert first[w[:, 0] == b] == pytest.approx(p[w[:, 0] == b].sum(), abs=1e-6)
        odds = M.log_odds(cond.astype(np.float32), w.astype(np.float32)).value
        for i in range(3):  # equal earlier bits, equal log-odds
            _, k = np.unique(w[:, :i], axis=0, return_inverse=True)
            for j in range(k.max() + 1):
                assert np.ptp(odds[np.ravel(k) == j, i]) < 1e-5
        assert np.ptp(odds[:, 2]) > 0.1


def test_bits_learn_what_independent_bits_cannot():
    """Example 1 of the source: from s0 to 100 with probability 1/2, to 010 and 011 with 1/4.
    Independent bits give the last two states 3/16 and 1/16 and lose a quarter to wrong words."""
    rng = np.random.default_rng(0)
    M = tr.BitModel(3, 0, (16, 16), "tanh", 0.0, rng)
    adam = lt._Adam(M.params, 0.01)
    true = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 1]], np.float32)
    none = np.zeros((4, 0), np.float32)
    for _ in range(400):
        odds = M.log_odds(none, true)
        ad.backward(ad.softplus(odds * (1.0 - 2.0 * true)).sum() * 0.25)
        for p in M.params:
            p.grad = np.zeros_like(p.value) if p.grad is None else p.grad
        adam.step()
    p = M.probability(none, true)
    assert np.allclose(p, [0.5, 0.5, 0.25, 0.25], atol=0.02)
    b = true.mean(axis=0)
    independent = np.prod(np.where(true > 0, b, 1 - b), axis=1)
    assert np.allclose(independent, [3 / 16, 3 / 16, 3 / 16, 1 / 16])


def test_relaxed_draws_become_words_with_the_right_probabilities():
    M, w, rng = bit_model(), words(3), np.random.default_rng(3)
    c = rng.normal(size=2)
    n = 40_000
    u = rng.uniform(1e-9, 1 - 1e-9, (n, 3))
    cond = np.tile(c, (n, 1)).astype(np.float32)
    x = M.draw(cond, (np.log(u) - np.log1p(-u)).astype(np.float32), 1e-3).value
    codes = (x > 0.5) @ [4, 2, 1]
    p = M.probability(np.tile(c, (8, 1)), w)
    assert np.allclose(np.bincount(codes, minlength=8) / n, p, atol=0.012)


def learned(seed=0, A=2):
    rng = np.random.default_rng(seed)
    M = bit_model(4, 4 + A, seed, 0.7)
    return tr.LearnedTransitions(M, np.array([1.0, 0, 1, 0]), rng.dirichlet(np.ones(A)))


def test_learned_transitions():
    T = learned()
    R, every = 8, np.arange(9)
    assert (T.restart, T.n_actions) == (8, 2)
    for z in range(R + 1):
        for a in range(2):
            p = T.probability(np.full(9, z), np.full(9, a), every)
            assert p.sum() == pytest.approx(1, abs=1e-6)
    # to the restart: all words whose first bit is 1
    w = words(4)
    cond = np.tile(np.r_[0, 1, 0, 1, 0, 1], (16, 1))  # state 5 = 1 + 4, action 1
    p = T.model.probability(cond, w)
    assert T.probability([5], [1], [R])[0] == pytest.approx(p[w[:, 0] == 1].sum(), abs=1e-6)
    # word (0, 0, 1, 1) is code 2 + 4 = 6
    assert T.probability([5], [1], [6])[0] == pytest.approx(p[0b0011], abs=1e-7)
    # from the restart: given that it is left, whatever the action
    q = 0
    for a in range(2):
        c = np.tile(np.r_[T.restart_bits, np.eye(2)[a]], (16, 1))
        q = q + T.restart_policy[a] * T.model.probability(c, w)
    for a in range(2):
        got = T.probability([R], [a], [6])[0]
        assert got == pytest.approx(q[0b0011] / q[w[:, 0] == 0].sum(), abs=1e-6)
    assert T.probability([R], [0], [R])[0] == 0


def test_table_of_learned_transitions():
    T = learned(1)
    P = T.table()
    z, a, to = (v.ravel() for v in np.meshgrid(np.arange(9), np.arange(2), np.arange(9)))
    model = lm.LatentModel(P, np.full((9, 2), 0.5))
    assert np.allclose(model.probability(z, a, to), T.probability(z, a, to), atol=1e-6)
    some = lm.LatentModel(T.table([1, 3, 8]), np.full((9, 2), 0.5))
    assert np.allclose(some.probability([3], [0], [2]), T.probability([3], [0], [2]), atol=1e-6)
    assert some.probability([4], [1], [4])[0] == 1
    # the words found bit by bit have the probabilities of the network, the others too little
    full, cut = (T.table(prune=v).table() for v in (0.0, 0.05))
    with pytest.raises(ValueError, match="empty"):
        T.table(prune=0.2)
    ptr, to, p = full
    a, b = cut[0], ptr
    for k in range(len(ptr) - 1):
        keep = p[b[k] : b[k + 1]] >= 0.05
        assert np.array_equal(to[b[k] : b[k + 1]][keep], cut[1][a[k] : a[k + 1]])
    ptr, _, prob = T.table(prune=0.05).table()
    assert np.allclose(np.add.reduceat(prob, ptr[:-1]), 1)
    assert prob.min() >= 0.05


def test_words_found_bit_by_bit():
    """All words with their probabilities; with ``first`` given that bit."""
    M = learned(2).model
    c = np.random.default_rng(3).normal(size=(3, 6)).astype(np.float32)
    row, words, p = M.words(c, chunk=2)
    assert row.size == 3 * 16 and np.allclose(np.bincount(row, p), 1)
    assert np.allclose(p, M.probability(c[row], words), atol=1e-6)
    row1, words1, p1 = M.words(c, first=1)
    whole = M.probability(c[row1], words1) / M.probability(c[row1], words1, 1)
    assert np.all(words1[:, 0] == 1) and np.allclose(p1, whole, atol=1e-6)


def test_runs_with_restarts():
    """The restart follows every run, lasts 1 / (1 - stay) steps on average, has reward 0, and
    its label is the first."""
    env, rng = Line(), np.random.default_rng(0)
    runs = tr._Runs(env, 50, 0.75, rng)
    rest, reward, last, over = [], [], [], []
    for _ in range(4000):
        y, lab = runs.see()
        assert np.all(y[lab[:, 0]] == 0) and not lab[lab[:, 0], 1].any()
        rest.append(lab[:, 0].copy())
        last.append(runs.ended.copy())
        over.append(lab[:, 1].copy())
        reward.append(runs.step(rng.integers(0, 2, 50)))
    rest, reward, last, over = map(np.array, (rest, reward, last, over))
    begin = rest[1:] & ~rest[:-1]
    assert np.array_equal(begin, last[:-1])  # exactly after the last states
    assert rest.sum() / begin.sum() == pytest.approx(4, rel=0.05)
    assert np.all(reward[rest | last] == 0) and np.all(reward[~(rest | last)] <= 0)
    assert np.all(last[over])
    length = np.diff(np.flatnonzero(np.r_[True, rest[:, 0]]))
    assert length.max() <= env.time_limit + 2


@pytest.mark.parametrize("continuous", [False, True])
def test_training_on_a_line(continuous):
    env = Line(continuous)

    def policy(y, rng):
        return np.clip(-3 * y, -1, 1) if continuous else (y[:, 0] < 0).astype(int)

    seen = []
    rec = tr.train_latent_transport(
        env, policy, small(latent_actions=3 if continuous else 0, seed=1),
        report=lambda c, T, t: seen.append((c.n_codes, T.restart, t)), report_every=8000,
    )  # fmt: skip
    assert seen == [(8, 8, 8000), (8, 8, 16_000)]
    assert set(rec.history[0]) == {
        "steps", "reconstruction", "stationary_cost", "transition_cost", "report",
    }  # fmt: skip
    rng = np.random.default_rng(5)
    c, T = rec.controller, rec.transitions
    assert c.policy.shape == (8, 3 if continuous else 2)
    assert np.allclose(c.policy.sum(axis=1), 1)
    runs = lt.run_cycles(env, c, 500, rng)
    assert runs.over.mean() < 0.1  # stays inside, as the given controller does
    # the learned transitions are better than an even guess over the 9 states
    p = T.probability(runs.z, runs.a, runs.z_next)
    loss = lm.loss_from_cycles(1 - np.clip(p, 0, 1), runs.cycle, env.time_limit + 2, 0.95)
    assert p.mean() > 0.3
    policy_9 = np.vstack([c.policy, np.eye(c.policy.shape[1])[0]])
    model = lm.LatentModel(T.table(), policy_9)
    assert model.probability(runs.z, runs.a, runs.z_next) == pytest.approx(p, abs=1e-6)
    assert lm.reach_gap(loss, 0.3).value < 1


def test_training_is_repeatable_and_checks_its_settings():
    env = Line()
    given = lambda y, rng: (y[:, 0] < 0).astype(int)  # noqa: E731
    a, b = (tr.train_latent_transport(env, given, small(steps=2000)) for _ in range(2))
    assert np.array_equal(a.controller.policy, b.controller.policy)
    for bad in (dict(bits=2), dict(stay=1.0), dict(activation="step"), dict(steps=1000)):
        with pytest.raises(ValueError):
            tr.train_latent_transport(env, given, small(**{"steps": 2000, **bad}))
    with pytest.raises(ValueError, match="latent_actions"):
        tr.train_latent_transport(Line(True), lambda y, rng: -y, small(steps=2000))


def test_falling_step_size():
    env = Line()
    given = lambda y, rng: (y[:, 0] < 0).astype(int)  # noqa: E731
    rates = []
    step = lt._Adam.step

    def spy(self):
        rates.append(self.rate)
        step(self)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(lt._Adam, "step", spy)
        opt = small(steps=3000, rate_end=1e-4, decay_steps=1000, critic_rate=2e-3)
        tr.train_latent_transport(env, given, opt)
    assert max(rates) == pytest.approx(3e-3, rel=0.03)
    assert min(rates) == rates[-1] == pytest.approx(1e-4)


def test_penalised_critic_overestimates_the_distance():
    """R-0131, item 4: best slope between two points at distance D, by search."""
    s = np.linspace(-20, 20, 400_001)
    for beta, delta, D in ((75, 20, 1), (100, 10, 1), (10, 20, 2.0)):
        best = s[np.argmax(beta * D * s - delta * (np.abs(s) - 1) ** 2)]
        assert best == pytest.approx(1 + beta * D / (2 * delta), abs=1e-3)


def test_zero_costs_do_not_bound_the_loss_of_the_learned_controller():
    """R-0131, item 5: the system of the proof; both costs are 0, the transition loss is 0.98."""
    # states x1, x2 (word 0) and c (word 1); actions a, b; the given controller: a in x1, b in x2
    p = np.zeros((3, 2, 3))
    p[0, 0, 1] = p[1, 1, 0] = 1
    p[0, 1, 2] = p[1, 0, 2] = 1
    p[2, :, 2], p[2, :, 0] = 0.99, 0.01
    word = np.array([0, 0, 1])
    model = np.array([1.0, 0.0])  # every step leads to word 0
    q = np.stack([p[:, :, word == w].sum(axis=2) for w in (0, 1)], axis=2)
    error = 0.5 * np.abs(q - model).sum(axis=2)
    assert error[0, 0] == error[1, 1] == 0
    chain = p.mean(axis=1)
    x = np.full(3, 1 / 3)
    for _ in range(5000):
        x = x @ chain
    assert x @ error.mean(axis=1) == pytest.approx(50 / 51)


def test_table_without_ordinary_states():
    T = learned(3)
    P = lm.LatentModel(T.table([T.restart]), np.full((9, 2), 0.5))
    assert P.probability([4], [0], [4])[0] == 1
    assert P.probability([8], [0], [6])[0] == pytest.approx(T.probability([8], [0], [6])[0])


def test_probability_from_the_restart_is_at_most_one(monkeypatch):
    """The two network evaluations it divides can round differently."""
    T = learned(0)
    monkeypatch.setattr(
        T.model, "probability", lambda c, w, last=None: np.full(len(w), 0.3 + 1e-7 * (last is None))
    )
    assert T.probability([8], [0], [0])[0] == 1


class Whole(Line):
    """Starts given as whole numbers."""

    def reset(self, k, rng):
        return np.zeros((k, 1), int)


def test_starts_given_as_whole_numbers():
    runs = tr._Runs(Whole(), 5, 0.75, np.random.default_rng(0))
    runs.step(np.ones(5, int))
    assert np.all(np.abs(runs.x) > 0.05)


def test_tanh_ignores_the_slope():
    opt = small(activation="tanh", slope=0.2, steps=2000)
    rec = tr.train_latent_transport(Line(), lambda y, rng: (y[:, 0] < 0).astype(int), opt)
    assert rec.controller.encoder.activation == "tanh"
