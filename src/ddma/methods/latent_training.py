"""Learning a small random model from a given controller (Delgrange, Nowé and Pérez 2022, #240).

Given a system that can be run and a controller :math:`\\pi` for it (for example one from
reinforcement learning), :func:`train_latent_model` learns together

- a map :math:`\\phi` from states to words of a few bits, the **latent states**. The first bits
  are the labels of the state, so sets given by labels are kept exactly;
- a controller :math:`\\bar\\pi(a \\mid z)` that sees only the latent state and imitates
  :math:`\\pi`; for continuous inputs also a few latent actions and the input each stands for;
- latent transition probabilities, rewards, and a decoder that guesses the state back, which are
  used for training only.

The loss is the evidence lower bound of a variational autoencoder whose prior is the latent
model: distortion (how well next state, input and reward are recovered) plus rate (how badly the
latent model predicts the next latent state), `delgrange2022distillation`, Sec. 4. Bits are
relaxed to numbers in (0, 1) during training. Two devices of the source keep the map from sending
every state to the same word: weights that change during training, and a memory from which rare
latent states are drawn more often (``replay="bucket"``) or badly predicted steps
(``replay="loss"``).

Training proves nothing. :func:`run_cycles` runs the learned controller on the system; from its
runs :func:`~ddma.methods.latent_model.estimate_transitions` builds the model and
:mod:`ddma.methods.latent_model` checks it on **fresh** runs.

Differences from the source, whose text leaves these open: states and inputs are scaled to
spread 1; the standard deviations of the Gaussian decoders are at least ``min_std``; the entropy
of the latent states over all states is replaced by the sum of the entropies of the single learned
bits over a batch (at least the entropy of these bits together); the draws from the memory use
priorities that are up to 50 updates old.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..threads import blas_threads
from . import _autodiff as ad
from .neural_network import NeuralNetwork

__all__ = [
    "Cycles",
    "Environment",
    "LatentController",
    "TrainingOptions",
    "run_cycles",
    "train_latent_model",
]


class Environment(Protocol):
    """A system that can be restarted and stepped, many copies at once (one per row).

    - ``n_actions``: number of inputs, which are then the numbers 0, 1, ...; or 0 for inputs that
      are vectors with ``n_u`` entries;
    - ``n_labels``: number of labels; ``time_limit``: steps after which a run is stopped.
    """

    n_actions: int
    n_u: int
    n_labels: int
    time_limit: int

    def reset(self, k: int, rng) -> np.ndarray:
        """``k`` initial states, one per row."""

    def step(self, x, u, rng) -> tuple:
        """``(next states, rewards, over)``; rewards lie in [-1/2, 1/2], and ``over`` marks the
        runs that end in the next state."""

    def observe(self, x) -> np.ndarray:
        """What the controllers see."""

    def labels(self, x) -> np.ndarray:
        """Boolean array (k, n_labels)."""


# ------------------------------------------------------------------ the learned controller


@dataclass
class LatentController:
    """The map to latent states and the controller on them.

    - ``encoder``: network whose outputs, by their sign, are the bits after the labels;
    - ``policy``: :math:`\\bar\\pi(a \\mid z)`, array (:math:`2^{bits}`, latent actions);
    - ``rewards``: :math:`\\bar R(z, a)`, same shape;
    - ``inputs``: for continuous inputs the input that latent action :math:`a` stands for in
      :math:`z`, array (:math:`2^{bits}`, latent actions, n_u); None when the latent actions are
      the inputs.
    """

    encoder: NeuralNetwork
    policy: np.ndarray
    rewards: np.ndarray
    inputs: np.ndarray | None = None

    @property
    def n_codes(self) -> int:
        """Number of words, :math:`2^{bits}`."""
        return self.policy.shape[0]

    def encode(self, env, x) -> np.ndarray:
        """:math:`\\phi(x)` as a number: label :math:`i` is bit :math:`i`, then the learned bits."""
        bits = np.hstack([np.asarray(env.labels(x), bool), self.encoder(env.observe(x)) > 0])
        return bits @ (1 << np.arange(bits.shape[1]))

    def draw(self, z, rng) -> np.ndarray:
        """Latent actions drawn from :math:`\\bar\\pi(\\cdot \\mid z)`."""
        c = np.cumsum(self.policy[z], axis=1)
        return np.minimum((rng.random((len(z), 1)) * c[:, -1:] >= c).sum(axis=1), c.shape[1] - 1)

    def input(self, z, a) -> np.ndarray:
        """The inputs of the system for latent actions ``a``."""
        return a if self.inputs is None else self.inputs[z, a]


@dataclass
class Cycles:
    """Complete runs with the restart as an extra latent state, number ``restart``.

    One entry per step: the restart draws an initial state, the steps of the run follow, and from
    its last state the system goes to the restart. So the entries with the same ``cycle`` are one
    independent cycle of a system that runs for ever. ``reward`` is 0 in the two steps at the
    restart. ``returns`` and ``lengths`` hold the sum of the rewards and the number of
    steps of each run, without the restart; ``over`` tells which runs ended by themselves and not
    by the time limit."""

    z: np.ndarray
    a: np.ndarray
    z_next: np.ndarray
    reward: np.ndarray
    cycle: np.ndarray
    restart: int
    returns: np.ndarray
    lengths: np.ndarray
    over: np.ndarray

    @property
    def inner(self) -> np.ndarray:
        """Mask of the steps that are not at the restart."""
        return (self.z != self.restart) & (self.z_next != self.restart)


def run_cycles(env: Environment, controller: LatentController, n: int, rng) -> Cycles:
    """``n`` independent runs of the system with the latent controller, each to its end or to the
    time limit. ``cycle`` numbers the runs, and the entries of a run are in the order of time."""
    x = env.reset(n, rng)
    ids, z = np.arange(n), controller.encode(env, x)
    R = controller.n_codes
    out = [(np.full(n, R), np.zeros(n, int), z, np.zeros(n), ids)]
    returns, lengths, ended = np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
    for t in range(1, env.time_limit + 1):
        a = controller.draw(z, rng)
        x, r, over = env.step(x, controller.input(z, a), rng)
        z_next = controller.encode(env, x)
        out.append((z, a, z_next, r, ids))
        returns[ids] += r
        lengths[ids], ended[ids] = t, over
        last = over | (t == env.time_limit)
        k = int(last.sum())
        if k:
            z_last = z_next[last]
            out.append(
                (z_last, controller.draw(z_last, rng), np.full(k, R), np.zeros(k), ids[last])
            )
        x, z, ids = x[~last], z_next[~last], ids[~last]
        if not ids.size:
            break
    cols = [np.concatenate(c) for c in zip(*out)]
    order = np.argsort(cols[4], kind="stable")
    return Cycles(*(c[order] for c in cols), R, returns, lengths, ended)


# ------------------------------------------------------------------ training


@dataclass
class TrainingOptions:
    """Settings of :func:`train_latent_model`, named as in the source where it has a name; the
    defaults are its CartPole column (`delgrange2022distillation`, Table 1 of the appendix).

    An annealed weight moves as :math:`(1 - \\tau)^{t - t_0}` after the first
    :math:`t_0` = ``start`` steps. ``entropy_of``: ``"marginal"`` rewards that the latent states
    differ between states, as the text of the source says; ``"states"`` rewards that the latent
    state of a single state is random, which fits an unused figure in its arXiv files and the
    returns it reports (see the method page)."""

    bits: int = 9
    latent_actions: int = 0
    steps: int = 1_000_000
    hidden: tuple = (256, 256)
    slope: float = 0.2
    rate: float = 1e-3
    batch: int = 128
    steps_per_update: int = 16
    start: int = 10_000
    memory: int = 1_000_000
    temperatures: tuple = (2 / 3, 1 / 2)
    action_temperatures: tuple = (1 / 2, 1 / 3)
    entropy: float = 10.0
    entropy_of: str = "marginal"
    action_entropy: float = 1.0
    tau_entropy: float = 1e-5
    tau_rate: float = 5e-5
    replay: str = "bucket"
    priority: float = 1 / 3
    correction: float = 0.4
    tau_correction: float = 7e-5
    mix: float = 0.0
    tau_mix: float = 1e-5
    min_std: float = 0.05
    seed: int = 0


@dataclass
class _Net:
    """Weights of one network as variables."""

    W: list
    b: list
    slope: float
    activation: str = "relu"  # with ``slope``, or "tanh"

    @classmethod
    def draw(cls, sizes, slope, rng, activation="relu"):
        W, b = [], []
        for m, k in zip(sizes[:-1], sizes[1:]):
            r = np.sqrt(6.0 / (m + k))  # Glorot, the usual default for dense layers
            W.append(ad.Var(rng.uniform(-r, r, (k, m)).astype(np.float32)))
            b.append(ad.Var(np.zeros(k, np.float32)))
        return cls(W, b, slope, activation)

    def act(self, x):
        """The activation of the hidden layers."""
        return ad.tanh(x) if self.activation == "tanh" else ad.leaky_relu(x, self.slope)

    def __call__(self, x):
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = ad.affine(x, W, b)
            if k < len(self.W) - 1:
                x = self.act(x)
        return x

    def network(self, shift=0.0, scale=1.0) -> NeuralNetwork:
        """As a :class:`NeuralNetwork` of ``y`` with inputs ``(y - shift) / scale``."""
        W = [w.value.astype(float) for w in self.W]
        b = [v.value.astype(float) for v in self.b]
        W[0] = W[0] / scale
        b[0] = b[0] - W[0] @ np.broadcast_to(shift, W[0].shape[1])
        slope = self.slope if self.activation == "relu" else 0.0
        return NeuralNetwork(W, b, slope=slope, activation=self.activation)


class _Adam:
    """Adam (`kingma2015adam`, Alg. 1), in place."""

    def __init__(self, params, rate, beta1=0.9, beta2=0.999):
        self.params, self.rate, self.t = params, rate, 0
        self.beta1, self.beta2 = beta1, beta2
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]

    def step(self):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        rate = self.rate * np.sqrt(1 - b2**self.t) / (1 - b1**self.t)
        for p, m, v in zip(self.params, self.m, self.v):
            g = np.asarray(p.grad, m.dtype)
            m *= b1
            v *= b2
            m += (1 - b1) * g
            v += (1 - b2) * (g * g)
            p.value -= float(rate) * m / (np.sqrt(v) + 1e-8)


def _logistic_density(score, temperature):
    """Log density of a relaxed bit in its unbounded coordinate ``l``, from
    ``score = temperature * l - logit`` (the logistic law with mean ``logit / temperature``)."""
    return np.log(temperature) - score - 2.0 * ad.softplus(-score)


def _gauss(x, mean, raw, floor):
    """Sum over the last axis of the log density of a normal law with standard deviation
    ``floor * exp(softplus(raw))``."""
    log_std = np.log(floor) + ad.softplus(raw)
    d = (x - mean) * ad.exp(-log_std)
    return (-0.5 * (d * d) - log_std - 0.5 * np.log(2 * np.pi)).sum(axis=-1)


@dataclass
class _Batch:
    y: np.ndarray  # scaled observations
    u: np.ndarray  # number of the input, or scaled inputs
    r: np.ndarray
    y_next: np.ndarray
    lab: np.ndarray
    lab_next: np.ndarray


class _Model:
    """The networks and the loss of one batch."""

    def __init__(self, env, n_y, opt: TrainingOptions, rng):
        self.opt, self.free = opt, opt.bits - env.n_labels
        if self.free < 1:
            raise ValueError("bits must exceed the number of labels")
        self.discrete = env.n_actions > 0
        self.A = A = env.n_actions if self.discrete else opt.latent_actions
        if A < 1:
            raise ValueError("continuous inputs need latent_actions")
        self.n_y, self.n_u = n_y, 0 if self.discrete else env.n_u

        def net(n, m):
            return _Net.draw((n, *opt.hidden, m), opt.slope, rng)

        self.encoder = net(n_y, self.free)
        self.transition = net(opt.bits, A * opt.bits)
        self.decoder = net(opt.bits, 2 * n_y)
        self.reward = net(opt.bits, 2 * A)
        self.policy = net(opt.bits, A)
        nets = [self.encoder, self.transition, self.decoder, self.reward, self.policy]
        if not self.discrete:
            self.action_encoder = net(opt.bits + self.n_u, A)
            self.action_decoder = net(opt.bits, 2 * A * self.n_u)
            nets += [self.action_encoder, self.action_decoder]
        self.params = [p for n in nets for p in (*n.W, *n.b)]

    def noise(self, k, rng):
        """The random numbers of one evaluation of :meth:`terms`."""
        out = []
        for _ in range(2):
            v = rng.uniform(1e-6, 1 - 1e-6, (k, self.free))
            out.append(np.log(v) - np.log1p(-v))
        out.append(-np.log(-np.log(rng.uniform(1e-6, 1 - 1e-6, (k, self.A)))))
        return [v.astype(np.float32) for v in out]

    def _heads(self, out, weights, size):
        """``out`` holds one block of ``size`` numbers per latent action: their mean with the
        (relaxed) action ``weights``."""
        return (out.reshape(-1, self.A, size) * weights.reshape(-1, self.A, 1)).sum(axis=1)

    def terms(self, B: _Batch, noise, t1, t2, s1, s2):
        """``(distortion, rate)`` of every step, and the two entropies
        (states, latent actions).
        Temperatures: ``t1, t2`` of the bits, ``s1, s2`` of the latent actions."""
        n, A, floor = self.opt.bits, self.A, self.opt.min_std
        logit = self.encoder(B.y)
        logit_next = self.encoder(B.y_next)
        l_next = (logit_next + noise[1]) * (1 / t1)
        z = ad.concat([B.lab, ad.sigmoid((logit + noise[0]) * (1 / t1))])
        z_next = ad.concat([B.lab_next, ad.sigmoid(l_next)])

        dec = self.decoder(z_next)
        distortion = -_gauss(B.y_next, dec[:, : self.n_y], dec[:, self.n_y :], floor)
        score = self.policy(z)
        log_pi = score - ad.logsumexp(score, 1).reshape(-1, 1)
        log_q = _logistic_density(noise[1], t1).sum(axis=1)  # t1 l' - logit' is the noise
        heads = self.transition(z).reshape(-1, A, n)
        lab, soft = B.lab_next[:, None, :], l_next.reshape(-1, 1, self.free)
        k = B.lab.shape[1]

        def log_p(h):  # h: (steps, actions or 1, bits)
            known = -ad.softplus(h[:, :, :k] * (1.0 - 2.0 * lab)).sum(axis=2)
            return known + _logistic_density(t2 * soft - h[:, :, k:], t2).sum(axis=2)

        if self.discrete:
            w = np.eye(A, dtype=np.float32)[B.u]
            distortion = distortion - (log_pi * w).sum(axis=1)
            rate = log_q - ad.logsumexp(log_pi + log_p(heads), 1)
            w, H_action = ad.Var(w), None
        else:
            code = self.action_encoder(ad.concat([z, B.u]))
            v = (code + noise[2]) * (1 / s1)
            log_w = v - ad.logsumexp(v, 1).reshape(-1, 1)
            w = ad.exp(log_w)
            out = self.action_decoder(z)
            m = self.n_u
            distortion = distortion - _gauss(
                B.u,
                self._heads(out[:, : A * m], w, m),
                self._heads(out[:, A * m :], w, m),
                floor,
            )

            def concrete(c, temp):  # log density of log_w, up to a term both sides share
                e = c - temp * log_w
                return (A - 1) * np.log(temp) + e.sum(axis=1) - A * ad.logsumexp(e, 1)

            rate = (
                log_q - log_p(self._heads(heads.reshape(-1, A * n), w, n).reshape(-1, 1, n))[:, 0]
            )
            rate = rate + concrete(code, s1) - concrete(log_pi, s2)
            log_code = code - ad.logsumexp(code, 1).reshape(-1, 1)
            if self.opt.entropy_of == "states":
                H_action = -(ad.exp(log_code) * log_code).sum() * (1 / len(B.r))
            else:
                mean = ad.exp(log_code).sum(axis=0) * (1 / len(B.r))
                H_action = -(mean * _log(mean)).sum()
        out = self.reward(z)
        distortion = distortion - _gauss(
            B.r[:, None], self._heads(out[:, :A], w, 1), self._heads(out[:, A:], w, 1), floor
        )
        if self.opt.entropy_of == "states":  # of one bit: softplus(l) - l sigmoid(l)
            H = (ad.softplus(logit) - logit * ad.sigmoid(logit)).sum() * (1 / len(B.r))
        else:
            p = ad.sigmoid(logit).sum(axis=0) * (1 / len(B.r))
            H = -(p * _log(p) + (1.0 - p) * _log(1.0 - p)).sum()
        return distortion, rate, H, H_action

    def controller(self, shift, scale, u_shift, u_scale, chunk=4096) -> LatentController:
        """The tables over all words."""
        codes = np.arange(1 << self.opt.bits)
        policy, rewards, inputs = [], [], []
        for at in range(0, codes.size, chunk):
            bits = (codes[at : at + chunk, None] >> np.arange(self.opt.bits)) & 1
            bits = bits.astype(np.float32)
            s = self.policy(bits).value.astype(float)
            e = np.exp(s - s.max(axis=1, keepdims=True))
            policy.append(e / e.sum(axis=1, keepdims=True))
            rewards.append(np.clip(self.reward(bits).value[:, : self.A], -0.5, 0.5))
            if not self.discrete:
                m = self.action_decoder(bits).value[:, : self.A * self.n_u]
                inputs.append(m.reshape(-1, self.A, self.n_u) * u_scale + u_shift)
        return LatentController(
            self.encoder.network(shift, scale),
            np.concatenate(policy),
            np.concatenate(rewards).astype(float),
            None if self.discrete else np.concatenate(inputs).astype(float),
        )


def _log(x):
    v = np.maximum(x.value, 1e-12)
    return ad.Var(np.log(v), ((x, lambda g: g / v),))


class _Memory:
    """The last ``size`` steps with their priorities."""

    def __init__(self, opt, rng):
        self.opt, self.rng, self.data, self.n, self.at = opt, rng, None, 0, 0
        self.p = np.zeros(opt.memory)
        self.count, self.total = np.zeros(1 << opt.bits), 0
        self.lo, self.hi = np.inf, -np.inf
        self.stale, self.cum = 0, None

    def add(self, *cols):
        k, size = len(cols[0]), self.opt.memory
        if self.data is None:
            self.data = [np.empty((size, *c.shape[1:]), c.dtype) for c in cols]
        to = (self.at + np.arange(k)) % size
        for d, c in zip(self.data, cols):
            d[to] = c
        self.p[to] = self.p[: self.n].max(initial=0.0) if self.n < 20_000 else self.top
        if not self.p[to[0]] > 0:
            self.p[to] = 1.0
        self.top = float(self.p[to[0]])
        self.at, self.n = (self.at + k) % size, min(self.n + k, size)

    def draw(self, k, omega):
        """Row numbers and weights of a batch."""
        if self.opt.replay == "uniform":
            return self.rng.integers(0, self.n, k), np.ones(k, np.float32)
        if self.cum is None or self.stale >= 50:
            self.q = self.p[: self.n] ** self.opt.priority
            self.cum, self.stale = np.cumsum(self.q), 0
        self.stale += 1
        i = np.searchsorted(self.cum, self.rng.random(k) * self.cum[-1], side="right")
        i = np.minimum(i, self.cum.size - 1)
        w = (self.cum.size * self.q[i] / self.cum[-1]) ** -omega
        return i, w.astype(np.float32)

    def update(self, i, z, loss):
        if self.opt.replay == "bucket":
            np.add.at(self.count, z, 1)
            self.total += len(z)
            self.p[i] = self.total / self.count[z]
        elif self.opt.replay == "loss":
            # logistic function between the smallest and largest loss, which follow the losses
            lo, hi = float(loss.min()), float(loss.max())
            self.lo = lo if not np.isfinite(self.lo) else 0.99 * self.lo + 0.01 * lo
            self.hi = hi if not np.isfinite(self.hi) else 0.99 * self.hi + 0.01 * hi
            k, top = 10.0 / max(self.hi - self.lo, 1e-6), 10.0
            mid = 0.5 * (self.hi + self.lo)
            self.p[i] = top / (1.0 + np.exp(-np.clip(k * (loss - mid), -30, 30))) + 1e-6
        self.top = max(self.top, float(self.p[i].max()))


@dataclass
class TrainingRecord:
    """What :func:`train_latent_model` returns: the learned ``controller`` and, per report, the
    entries of ``history`` (steps, distortion, rate, latent states used by the last batches,
    and what ``report`` returned)."""

    controller: LatentController
    history: list = field(default_factory=list)


def train_latent_model(
    env: Environment, policy: Callable, options: TrainingOptions | None = None, *,
    report: Callable | None = None, report_every: int = 100_000,
) -> TrainingRecord:  # fmt: skip
    """Learn a :class:`LatentController` from runs of ``policy`` on ``env``.

    ``policy(y, rng)`` maps observations (rows) to inputs. ``report(controller, steps)`` is called
    every ``report_every`` steps; its result is kept in the history. With ``mix``
    :math:`= \\epsilon > 0` each step uses the latent controller with probability
    :math:`\\epsilon` (falling), so that states it leads to are seen as well. As in the source, the
    input that was used is also the one to imitate, so a large ``mix`` that does not fall makes
    the controller imitate itself."""
    # the matrices are small: several threads per product only wait for each other
    with blas_threads(1):
        return _train(env, policy, options or TrainingOptions(), report, report_every)


def _train(env, policy, opt, report, report_every) -> TrainingRecord:
    if opt.replay not in ("bucket", "loss", "uniform"):
        raise ValueError("replay must be 'bucket', 'loss' or 'uniform'")
    if opt.entropy_of not in ("marginal", "states"):
        raise ValueError("entropy_of must be 'marginal' or 'states'")
    rng = np.random.default_rng(opt.seed)
    k, f32 = opt.steps_per_update, np.float32
    x, age = env.reset(k, rng), np.zeros(k, int)
    memory = _Memory(opt, rng)
    model = adam = current = None
    shift = scale = None
    u_shift, u_scale = 0.0, 1.0
    history, used, seen = [], [], []
    for t in range(k, opt.steps + 1, k):
        y = env.observe(x)
        u = np.asarray(policy(y, rng))
        late = max(t - opt.start, 0)
        eps = opt.mix * (1 - opt.tau_mix) ** late
        if eps > 0 and model is not None:
            if current is None or t % (100 * k) == 0:
                current = model.controller(shift, scale, u_shift, u_scale)
            z = current.encode(env, x)
            own = current.input(z, current.draw(z, rng))
            swap = rng.random(k) < eps
            u = np.where(swap.reshape(-1, *([1] * (u.ndim - 1))), own, u)
        x_next, r, over = env.step(x, u, rng)
        memory.add(
            y.astype(f32), u if env.n_actions else u.astype(f32), r.astype(f32),
            env.observe(x_next).astype(f32),
            env.labels(x).astype(f32), env.labels(x_next).astype(f32),
        )  # fmt: skip
        age += 1
        again = over | (age >= env.time_limit)
        x = x_next
        if again.any():
            x[again], age[again] = env.reset(int(again.sum()), rng), 0
        if t < opt.start:
            continue
        if model is None:
            first = memory.data[0][: memory.n]
            shift, scale = first.mean(axis=0), np.maximum(first.std(axis=0), 1e-3)
            if not env.n_actions:
                us = memory.data[1][: memory.n]
                u_shift, u_scale = us.mean(axis=0), np.maximum(us.std(axis=0), 1e-3)
            model = _Model(env, shift.size, opt, rng)
            adam = _Adam(model.params, opt.rate)
        omega = 1 - (1 - opt.correction) * (1 - opt.tau_correction) ** late
        i, w = memory.draw(opt.batch, omega)
        y, u, r, y_next, lab, lab_next = (d[i] for d in memory.data)
        batch = _Batch(
            _single((y - shift) / scale), u if env.n_actions else _single((u - u_shift) / u_scale),
            r, _single((y_next - shift) / scale), lab, lab_next,
        )  # fmt: skip
        temps = [
            v * (1 - tau) ** late
            for pair in (opt.temperatures, opt.action_temperatures)
            for v, tau in zip(pair, (1e-6, 2e-6))
        ]
        D, R, H, H_a = model.terms(batch, model.noise(opt.batch, rng), *temps)
        beta = 1 - (1 - opt.tau_rate) ** late
        weight = (1 - opt.tau_entropy) ** late
        loss = ((D + beta * R) * w).sum() * (1 / opt.batch) - opt.entropy * weight * H
        if H_a is not None:
            loss = loss - opt.action_entropy * weight * H_a
        ad.backward(loss)
        adam.step()
        bits = np.hstack([lab > 0, _logits(model, batch.y) > 0])
        z = bits @ (1 << np.arange(opt.bits))
        memory.update(i, z, D.value + R.value)
        seen.append((float(D.value.mean()), float(R.value.mean())))
        used.append(z)
        if t % report_every < k or t + k > opt.steps:
            entry = {
                "steps": t,
                "distortion": float(np.mean([s[0] for s in seen])),
                "rate": float(np.mean([s[1] for s in seen])),
                "latent_states": int(np.unique(np.concatenate(used)).size),
            }
            if report is not None:
                now = model.controller(shift, scale, u_shift, u_scale)
                entry["report"] = report(now, t)
            history.append(entry)
            seen, used = [], []
    if model is None:
        raise ValueError("steps must exceed start")
    return TrainingRecord(model.controller(shift, scale, u_shift, u_scale), history)


def _single(x):
    return np.asarray(x, np.float32)


def _logits(model, y):
    """The encoder's outputs (one more pass; cheap beside the update)."""
    return model.encoder(y).value
