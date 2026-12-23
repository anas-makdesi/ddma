"""Learning a small random model from a given controller with transport costs (Delgrange, Nowé and
Pérez 2023, the Wasserstein auto-encoded decision process, #240).

The successor of the method in :mod:`ddma.methods.latent_training`: the same setting, the same
result (a :class:`~ddma.methods.latent_training.LatentController`) and the same checks
(:mod:`ddma.methods.latent_model`, theory page ``R-0121``), but another loss. It is the sum of

- the average distance between a step (state, input, reward, next state) and what a decoder makes
  of its latent version;
- ``weight_transition`` times the transport cost between the next latent state of the system and
  the one that the latent model draws, on average over the steps (the **transition
  regulariser**);
- ``weight_stationary`` times the transport cost between the latent steps (latent state, action,
  next latent state drawn by the model) of the given controller and those of the latent
  model with its own controller :math:`\\bar\\pi` (the **steady-state regulariser**). Only this
  term teaches :math:`\\bar\\pi`.

Each transport cost is the largest difference of averages of a function that changes by at most
1 per unit of distance (Kantorovich duality); that function is a network, the *critic*, pushed
towards the condition by a penalty on its gradient (`gulrajani2017improved`). The critics take
``critic_updates`` steps for each step of the model (`delgrange2023wasserstein`, Alg. 1). Their
values are estimates of the costs, neither upper nor lower bounds; theory page ``R-0131`` says
what the costs themselves would secure.

Against the method of 2022: the map to latent states is a function during training too, no
weights of the loss change over time, steps are drawn evenly from the memory, and the bits of the
next latent state depend on each other (:class:`BitModel`), so the learned transition
probabilities can serve as the model (:class:`LearnedTransitions`) instead of frequencies.

Training proves nothing: check the result on fresh runs, as for the method of 2022.

What the text of the source leaves open, and what ddma does: the restart after each run is seen as
an observation of zeros; the random bits of the steady state have the temperature of the
transitions; its bits that are not labels are fair and independent draws, as printed, so it is
**not** computed from the transitions and :math:`\\bar\\pi`, although the source calls it the
stationary distribution of the latent model. Further differences: the critics measure the
Euclidean distance of whole latent steps, as Alg. 1 and appendix A.6 of the source do (its Sec. 3.1
adds up the distances of the parts); the model's step uses the critics after their step; the
restart is the first bit of a word, not the last; learned rewards are cut to [-1/2, 1/2] in the
result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core import MarkovTransitions
from ..threads import blas_threads
from . import _autodiff as ad
from .latent_training import Environment, LatentController, _Adam, _Net, _single

__all__ = [
    "BitModel",
    "LearnedTransitions",
    "TransportOptions",
    "TransportRecord",
    "train_latent_transport",
]


@dataclass
class TransportOptions:
    """Settings of :func:`train_latent_transport`; the defaults are the CartPole column of
    `delgrange2023wasserstein`, Table 3 of the appendix.

    - ``bits``: length of a latent word **with** the label of the restart, as the source counts;
      the learned controller has words of ``bits - 1``;
    - ``rate``, ``critic_rate``, ``beta1``, ``beta2``: Adam, for the model and for the critics;
    - ``rate_end``: both step sizes fall linearly to it within ``decay_steps`` steps after
      ``start`` (recommended in the source's appendix B.8; None: constant);
    - ``weight_transition``, ``weight_stationary``, ``penalty``: weights of the two transport
      costs and of the gradient penalty; ``critic_updates``: steps of the critics per step of the
      model;
    - ``temperatures`` of the relaxed random draws: next latent state, map to latent states,
      :math:`\\bar\\pi`, latent action of an input (the last for continuous inputs only);
    - ``stay``: probability that a restart lasts one more step, so it lasts 4 steps on average
      (the 3 of the source's appendix B.8 are read as the steps after the first);
    - ``mix``, ``tau_mix``: as in :class:`~ddma.methods.latent_training.TrainingOptions`;
    - ``scale``: measure states and inputs in units of their spread (the source does not).
    """

    bits: int = 9
    latent_actions: int = 0
    steps: int = 1_000_000
    hidden: tuple = (64, 64, 64)
    activation: str = "tanh"
    slope: float = 0.0
    rate: float = 2e-4
    critic_rate: float = 2e-4
    rate_end: float | None = None
    decay_steps: int = 400_000
    beta1: float = 0.5
    beta2: float = 0.999
    weight_transition: float = 10.0
    weight_stationary: float = 75.0
    critic_updates: int = 5
    penalty: float = 20.0
    temperatures: tuple = (1 / 3, 1 / 3, 2 / 3, 1 / 3)
    batch: int = 128
    steps_per_update: int = 16
    start: int = 10_000
    memory: int = 1_000_000
    stay: float = 3 / 4
    mix: float = 0.0
    tau_mix: float = 1e-5
    scale: bool = False
    seed: int = 0


# ------------------------------------------------------------------ dependent bits


class BitModel:
    """Random words of ``n`` bits given a condition, one bit after the other:
    :math:`\\Pr(b \\mid c) = \\prod_i \\Pr(b_i \\mid c, b_1, \\ldots, b_{i-1})`, each factor with
    the log-odds of a network (a masked network, `germain2015made`; relaxed bits as in
    `delgrange2023wasserstein`, Sec. 3.2).

    The units of every hidden layer form ``n`` groups; group :math:`i` sees the condition and the
    bits before bit :math:`i` only. The masked weights are not stored, and drawing a word costs
    about as much as one evaluation of the network."""

    def __init__(self, n: int, n_condition: int, hidden, activation, slope, rng):
        self.n, self.shape = n, _Net([], [], slope, activation)
        self.W, self.b = [], []  # per layer, per group
        before = None
        for m in (*hidden, n):
            size = [len(g) for g in np.array_split(np.arange(m), n)]
            into = [n_condition + i if before is None else sum(before[: i + 1]) for i in range(n)]
            r = np.sqrt(6.0 / ((n_condition + n if before is None else sum(before)) + m))
            self.W.append(
                [ad.Var(rng.uniform(-r, r, (k, j)).astype(np.float32)) for k, j in zip(size, into)]
            )
            self.b.append([ad.Var(np.zeros(k, np.float32)) for k in size])
            before = size
        if min(hidden) < n:
            raise ValueError("every hidden layer needs at least one unit per bit")

    @property
    def params(self) -> list:
        """All weights."""
        return [p for layer in (*self.W, *self.b) for p in layer]

    def _run(self, condition, next_bit):
        """Log-odds of the bits, a list of (k, 1); ``next_bit(i, odds)`` returns bit ``i``."""
        seen, layers, out = [condition], [[] for _ in self.W[:-1]], []
        for i in range(self.n):
            x = ad.concat(seen) if i else ad._var(condition)
            for k, group in enumerate(layers):
                group.append(self.shape.act(ad.affine(x, self.W[k][i], self.b[k][i])))
                x = ad.concat(group) if i else group[0]
            out.append(ad.affine(x, self.W[-1][i], self.b[-1][i]))
            seen.append(next_bit(i, out[-1]))
        return seen[1:], out

    def log_odds(self, condition, bits):
        """Log-odds of every bit given the condition and the bits before it, (k, n)."""
        return ad.concat(self._run(condition, lambda i, _: bits[:, i : i + 1])[1])

    def draw(self, condition, noise, temperature):
        """Relaxed words, numbers in (0, 1); ``noise`` (k, n) holds logistic draws. For
        ``temperature`` to 0 they are words with the probabilities of the model."""
        bits, _ = self._run(
            condition,
            lambda i, odds: ad.sigmoid((odds + noise[:, i : i + 1]) * (1 / temperature)),
        )
        return ad.concat(bits)

    def probability(self, condition, bits, last: int | None = None, chunk=8192) -> np.ndarray:
        """:math:`\\Pr(b_1, \\ldots, b_{last} \\mid c)` for rows of 0/1 words."""
        out = []
        for at in range(0, len(bits), chunk):
            c, b = _single(condition[at : at + chunk]), _single(bits[at : at + chunk])
            v = self.log_odds(c, b).value[:, :last].astype(float)
            out.append(np.exp(-np.logaddexp(0.0, np.where(b[:, :last] > 0, -v, v)).sum(axis=1)))
        return np.concatenate(out) if out else np.zeros(0)

    def words(self, condition, prune: float = 0.0, first: int | None = None, chunk: int = 32):
        """``(row, words, probability)``: all words whose probability given a row of
        ``condition`` is positive and at least ``prune``, found bit by bit (a word is at most as
        probable as its beginning). ``first``: only words that begin with this bit, with their
        probability given it."""
        rows, words, probs = [], [], []
        for at in range(0, len(condition), chunk):
            seen = _single(condition[at : at + chunk])
            row, p = np.arange(at, at + len(seen)), np.ones(len(seen))
            layers = [np.zeros((len(seen), 0), np.float32) for _ in self.W[:-1]]
            for i in range(self.n):
                x = seen
                for k in range(len(layers)):
                    unit = self.shape.act(ad.affine(ad._var(x), self.W[k][i], self.b[k][i]))
                    layers[k] = x = np.hstack([layers[k], unit.value])
                v = ad.affine(ad._var(x), self.W[-1][i], self.b[-1][i]).value[:, 0].astype(float)
                if i == 0 and first is not None:
                    keep, bit = np.arange(len(p)), np.full(len(p), first)
                else:
                    q = np.r_[p * np.exp(-np.logaddexp(0, v)), p * np.exp(-np.logaddexp(0, -v))]
                    keep = np.flatnonzero((q >= prune) & (q > 0))
                    p, (bit, keep) = q[keep], np.divmod(keep, len(p))
                row, layers = row[keep], [h[keep] for h in layers]
                seen = np.hstack([seen[keep], bit[:, None].astype(np.float32)])
            rows.append(row)
            words.append(seen[:, -self.n :])
            probs.append(p)
        if not rows:
            return np.zeros(0, int), np.zeros((0, self.n), np.float32), np.zeros(0)
        return np.concatenate(rows), np.concatenate(words), np.concatenate(probs)


@dataclass(eq=False)
class LearnedTransitions:
    """The transition probabilities learned by :func:`train_latent_transport`, for the codes of
    the learned controller and with the restart as the last latent state, number ``restart``, as in
    :class:`~ddma.methods.latent_training.Cycles`.

    In training the restart lasts a random number of steps and is one more label, the first bit
    of a word. Here it is left at once: :math:`\\bar P(z' \\mid \\text{restart})` is the learned
    probability given that the restart ends, averaged over the latent actions there. All words with
    the first bit set count as the restart, and it is left from the word that an observation of
    zeros has."""

    model: BitModel
    restart_bits: np.ndarray
    restart_policy: np.ndarray

    @property
    def restart(self) -> int:
        """Number of the restart, :math:`2^{bits - 1}`."""
        return 1 << (self.model.n - 1)

    @property
    def n_actions(self) -> int:
        """Number of latent actions."""
        return self.restart_policy.size

    def _words(self, z):
        """Words of 0/1 with the restart bit first; the restart itself as in training."""
        w = np.empty((len(z), self.model.n))
        w[:, 0], w[:, 1:] = 0, (z[:, None] >> np.arange(self.model.n - 1)) & 1
        w[z == self.restart] = self.restart_bits
        return w

    def _condition(self, z, a):
        return np.hstack([self._words(z), np.eye(self.n_actions)[a]])

    def probability(self, z, a, z_next) -> np.ndarray:
        """:math:`\\bar P(z' \\mid z, a)` for arrays of codes."""
        z, a, z_next = (np.asarray(v, np.int64) for v in (z, a, z_next))
        R = self.restart
        out, words = np.zeros(z.size), self._words(z_next)
        words[z_next == R] = np.eye(self.model.n)[0]
        with blas_threads(1):
            for at, last in ((z_next == R, 1), (z_next != R, None)):
                i = np.flatnonzero(at & (z != R))
                out[i] = self.model.probability(self._condition(z[i], a[i]), words[i], last)
            i = np.flatnonzero((z == R) & (z_next != R))
            if i.size:
                to, back = np.unique(z_next[i], return_inverse=True)
                out[i] = self._from_restart(self._words(to))[np.ravel(back)]
        return out

    def _from_restart(self, words):
        total, leave = 0.0, 0.0
        for a, w in enumerate(self.restart_policy):
            c = np.tile(np.r_[self.restart_bits, np.eye(self.n_actions)[a]], (len(words), 1))
            total = total + w * self.model.probability(c, words)
            leave += w * self.model.probability(c[:1], np.zeros((1, self.model.n)), 1)[0]
        return np.minimum(total / leave, 1.0)  # rounding can bring it above 1

    def table(self, states=None, prune: float = 0.0) -> MarkovTransitions:
        """All probabilities as a finite model, for
        :class:`~ddma.methods.latent_model.LatentModel`.

        ``states``: compute the rows of these states only; the others stay where they are with
        probability 1 (an arbitrary choice, as in
        :func:`~ddma.methods.latent_model.estimate_transitions`). ``prune``: probabilities below
        it are set to 0 and the row is scaled to sum 1. The table is then another model than
        :meth:`probability`: check the table if it is the one that is used."""
        R, A = self.restart, self.n_actions
        if prune > 1 / (R + 1):
            raise ValueError("prune must be at most 1 / (number of states): a row could be empty")
        rows = np.arange(R) if states is None else np.unique(np.asarray(states, np.int64))
        rows = rows[rows < R]
        given = self._condition(np.repeat(rows, A), np.tile(np.arange(A), rows.size))
        with blas_threads(1):
            end = self.model.probability(given, np.eye(self.model.n)[[0] * len(given)], 1)
            row, words, p = self.model.words(given, prune, first=0)
            begin = self._from_restart(self._words(np.arange(R)))
        p = p * (1 - end[row])
        to = (words[:, 1:] @ (1 << np.arange(self.model.n - 1))).astype(np.int64)
        order = np.lexsort((to, row))
        to, p = to[order], p[order]
        cut = np.searchsorted(row[order], np.arange(len(given) + 1))
        first = np.full(R + 1, -1)
        first[rows] = np.arange(rows.size) * A
        ptr, idx, prob = [0], [], []
        for z in range(R + 1):
            for a in range(A):
                if z == R:
                    j, q = np.arange(R), begin
                elif first[z] >= 0:
                    k = first[z] + a
                    j = np.r_[to[cut[k] : cut[k + 1]], R]
                    q = np.r_[p[cut[k] : cut[k + 1]], end[k]]
                else:
                    j, q = np.array([z]), np.ones(1)
                at = (q >= prune) & (q > 0)
                idx.append(j[at])
                prob.append(q[at] / q[at].sum())
                ptr.append(ptr[-1] + idx[-1].size)
        return MarkovTransitions(A, np.array(ptr), np.concatenate(idx), np.concatenate(prob))


# ------------------------------------------------------------------ the loss


@dataclass
class _Batch:
    y: np.ndarray
    u: np.ndarray
    r: np.ndarray
    y_next: np.ndarray
    lab: np.ndarray  # the restart first
    lab_next: np.ndarray


def _slope(net: _Net, x, last: int | None = None):
    """The gradient of a network with one output in its input (its ``last`` entries), as part of
    the computation: products of weights and activation rates, so that one backward pass through
    it gives the second derivatives of the gradient penalty."""
    rates = []
    for W, b in zip(net.W[:-1], net.b[:-1]):
        x = ad.affine(x, W, b)
        if net.activation == "tanh":
            x = ad.tanh(x)
            rates.append(1.0 - x * x)
        else:
            rate = np.where(x.value > 0, 1.0, net.slope).astype(x.value.dtype)
            x = ad.leaky_relu(x, net.slope)
            rates.append(ad._var(rate))
    g = rates[-1] * net.W[-1]
    for k in range(len(rates) - 1, -1, -1):
        g = ad.matmul(g, net.W[k])
        if k:
            g = g * rates[k - 1]
    return g if last is None else g[:, -last:]


def _penalty(net, x, last=None):
    e = ad.norm(_slope(net, x, last)) - 1.0
    return (e * e).sum() * (1 / len(x))


class _Model:
    """The networks, the loss of the model and the loss of the critics."""

    def __init__(self, env, n_y, opt: TransportOptions, rng):
        self.opt = opt
        self.n_labels = env.n_labels + 1
        self.free = opt.bits - self.n_labels
        if self.free < 1:
            raise ValueError("bits must exceed the number of labels plus one (the restart)")
        self.discrete = env.n_actions > 0
        self.A = A = env.n_actions if self.discrete else opt.latent_actions
        if A < 1:
            raise ValueError("continuous inputs need latent_actions")
        self.n_u = A if self.discrete else env.n_u

        def net(n, m):
            return _Net.draw((n, *opt.hidden, m), opt.slope, rng, opt.activation)

        def bits(n, c):
            return BitModel(n, c, opt.hidden, opt.activation, opt.slope, rng)

        n = opt.bits
        self.encoder = net(n_y, self.free)
        self.decoder, self.reward, self.policy = net(n, n_y), net(n + A, 1), net(n, A)
        self.transition, self.stationary = bits(n, n + A), bits(self.n_labels, 0)
        nets = [self.encoder, self.decoder, self.reward, self.policy]
        if not self.discrete:
            self.action_encoder, self.action_decoder = net(n + self.n_u, A), net(n + A, self.n_u)
            nets += [self.action_encoder, self.action_decoder]
        self.params = [p for v in nets for p in (*v.W, *v.b)]
        self.params += self.transition.params + self.stationary.params
        self.critic_steady = net(2 * n + A, 1)
        self.critic_next = net(n_y + self.n_u + 2 * n + A, 1)
        self.critic_params = [
            p for v in (self.critic_steady, self.critic_next) for p in (*v.W, *v.b)
        ]

    def noise(self, k, rng):
        """Random numbers of one evaluation: logistic for the bits of two next states and of the
        steady state, Gumbel for two latent actions, and two places for the penalties."""
        u = rng.uniform(1e-6, 1 - 1e-6, (3, k, self.opt.bits))
        g = -np.log(-np.log(rng.uniform(1e-6, 1 - 1e-6, (2, k, self.A))))
        return _single(np.log(u) - np.log1p(-u)), _single(g), _single(rng.random((2, k, 1)))

    @staticmethod
    def _choose(score, gumbel, temperature):
        v = (score + gumbel) * (1 / temperature)
        return ad.exp(v - ad.logsumexp(v, 1).reshape(-1, 1))

    def draw(self, B: _Batch, noise) -> dict:
        """The latent steps: ``z, a, z_next`` of the data, ``z_star`` drawn by the model after
        ``z, a``, and ``w, b, w_next`` of the model's own steady state."""
        t_next, t_state, t_policy, t_action = self.opt.temperatures
        L, G, _ = noise
        z = ad.concat([B.lab, ad.sigmoid(self.encoder(B.y) * (2 / t_state))])
        z_next = ad.concat([B.lab_next, ad.sigmoid(self.encoder(B.y_next) * (2 / t_state))])
        if self.discrete:
            a = ad._var(B.u)
        else:
            a = self._choose(self.action_encoder(ad.concat([z, B.u])), G[0], t_action)
        z_star = self.transition.draw(ad.concat([z, a]), L[0], t_next)
        k = self.n_labels
        nothing = np.zeros((len(B.r), 0), np.float32)
        labels = self.stationary.draw(nothing, L[1][:, :k], t_next)
        w = ad.concat([labels, ad.sigmoid(ad._var(L[1][:, k:] * _single(1 / t_next)))])
        b = self._choose(self.policy(w), G[1], t_policy)
        w_next = self.transition.draw(ad.concat([w, b]), L[2], t_next)
        return dict(z=z, a=a, z_next=z_next, z_star=z_star, w=w, b=b, w_next=w_next)

    def _costs(self, B, d):
        """The two transport costs as the critics see them, and what the critics saw."""
        steady = (
            ad.concat([d["z"], d["a"], d["z_star"]]),
            ad.concat([d["w"], d["b"], d["w_next"]]),
        )
        given = (B.y, B.u, d["z"], d["a"])
        after = (ad.concat([*given, d["z_next"]]), ad.concat([*given, d["z_star"]]))
        k = 1 / len(B.r)
        f, g = self.critic_steady, self.critic_next
        return (
            (f(steady[0]) - f(steady[1])).sum() * k,
            (g(after[0]) - g(after[1])).sum() * k,
            steady,
            after,
        )

    def loss(self, B, noise):
        """``(loss of the model, reconstruction, steady-state cost, transition cost)``."""
        d = self.draw(B, noise)
        za = ad.concat([d["z"], d["a"]])
        r = self.reward(za)
        e = ad.norm(B.y - self.decoder(d["z"])) + ad.norm(B.y_next - self.decoder(d["z_next"]))
        e = e + ad.norm(B.r[:, None] - r)
        if not self.discrete:
            e = e + ad.norm(B.u - self.action_decoder(za))
        e = e.sum() * (1 / len(B.r))
        steady, after, _, _ = self._costs(B, d)
        o = self.opt
        return e + o.weight_stationary * steady + o.weight_transition * after, e, steady, after

    def critic_loss(self, B, noise):
        """What the critics minimise: minus the weighted costs plus the penalties."""
        d = {k: ad._var(v.value) for k, v in self.draw(B, noise).items()}
        steady, after, x, y = self._costs(B, d)
        e, o = noise[2], self.opt
        mid = e[0] * x[0].value + (1 - e[0]) * x[1].value
        # only the last entries, the next latent state, differ between the two
        end = e[1] * y[0].value + (1 - e[1]) * y[1].value
        P = _penalty(self.critic_steady, mid) + _penalty(self.critic_next, end, self.opt.bits)
        return o.penalty * P - o.weight_stationary * steady - o.weight_transition * after

    # -------------------------------------------------------------- results

    def controller(self, shift, scale, u_shift, u_scale, chunk=4096) -> LatentController:
        """The tables over all words without the restart."""
        A, codes = self.A, np.arange(1 << (self.opt.bits - 1))
        policy, rewards, inputs = [], [], []
        for at in range(0, codes.size, chunk):
            c = codes[at : at + chunk, None]
            w = _single(np.hstack([0 * c, (c >> np.arange(self.opt.bits - 1)) & 1]))
            policy.append(self._policy(w))
            pairs = _single(np.hstack([np.repeat(w, A, axis=0), np.tile(np.eye(A), (len(w), 1))]))
            rewards.append(np.clip(self.reward(pairs).value.reshape(-1, A), -0.5, 0.5))
            if not self.discrete:
                m = self.action_decoder(pairs).value.reshape(-1, A, self.n_u)
                inputs.append(m * u_scale + u_shift)
        return LatentController(
            self.encoder.network(shift, scale),
            np.concatenate(policy),
            np.concatenate(rewards).astype(float),
            None if self.discrete else np.concatenate(inputs).astype(float),
        )

    def _policy(self, words):
        s = self.policy(_single(words)).value.astype(float)
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def transitions(self, n_y) -> LearnedTransitions:
        """A copy of the learned transition probabilities."""
        T = self.transition
        copy = BitModel.__new__(BitModel)
        copy.n, copy.shape = T.n, T.shape
        copy.W = [[ad.Var(v.value.copy()) for v in layer] for layer in T.W]
        copy.b = [[ad.Var(v.value.copy()) for v in layer] for layer in T.b]
        free = self.encoder(np.zeros((1, n_y), np.float32)).value[0] > 0
        w = np.r_[np.eye(self.n_labels)[0], free]
        return LearnedTransitions(copy, w, self._policy(w[None])[0])


# ------------------------------------------------------------------ training


@dataclass
class TransportRecord:
    """What :func:`train_latent_transport` returns: the learned ``controller``, the learned
    ``transitions`` of the latent model and, per report, the entries of ``history`` (steps,
    reconstruction, the critics' estimates of the two transport costs, and what ``report``
    returned)."""

    controller: LatentController
    transitions: LearnedTransitions
    history: list = field(default_factory=list)


def train_latent_transport(
    env: Environment, policy: Callable, options: TransportOptions | None = None, *,
    report: Callable | None = None, report_every: int = 100_000,
) -> TransportRecord:  # fmt: skip
    """Learn a :class:`~ddma.methods.latent_training.LatentController` and the transition
    probabilities of its model from runs of ``policy`` on ``env``
    (`delgrange2023wasserstein`, Alg. 1).

    ``policy(y, rng)`` maps observations (rows) to inputs; the restart shows it a row of zeros.
    ``report(controller, transitions, steps)`` is called every ``report_every`` steps; its result
    is kept in the history."""
    with blas_threads(1):
        return _train(env, policy, options or TransportOptions(), report, report_every)


class _Runs:
    """Endless runs with restarts: after its last state a run is at the restart, an observation
    of zeros with its own label, and leaves it with probability ``1 - stay`` per step."""

    def __init__(self, env, k, stay, rng):
        self.env, self.k, self.stay, self.rng = env, k, stay, rng
        self.x, self.age = np.array(env.reset(k, rng), float), np.zeros(k, int)
        self.rest, self.ended = np.zeros(k, bool), np.zeros(k, bool)

    def see(self):
        """``(observations, labels)`` with the label of the restart first."""
        y = np.where(self.rest[:, None], 0.0, self.env.observe(self.x))
        lab = self.env.labels(self.x) & ~self.rest[:, None]
        return y, np.hstack([self.rest[:, None], lab])

    def step(self, u):
        """One step of all runs; the rewards. A step at or into the restart has reward 0."""
        r, move = np.zeros(self.k), ~(self.rest | self.ended)
        if move.any():
            i = np.flatnonzero(move)
            self.x[i], r[i], over = self.env.step(self.x[i], u[i], self.rng)
            self.age[i] += 1
            self.ended[i] = over | (self.age[i] >= self.env.time_limit)
        go = ~move & ~self.rest  # its last state was seen: to the restart
        leave = self.rest & (self.rng.random(self.k) >= self.stay)
        if leave.any():
            self.x[leave] = self.env.reset(int(leave.sum()), self.rng)
            self.age[leave] = 0
        self.rest = (self.rest & ~leave) | go
        self.ended &= ~go
        return r


def _train(env, policy, opt, report, report_every) -> TransportRecord:
    if not 0 <= opt.stay < 1:
        raise ValueError("stay must lie in [0, 1)")
    if opt.activation not in ("relu", "tanh"):
        raise ValueError("activation must be 'relu' or 'tanh'")
    if opt.steps <= opt.start:
        raise ValueError("steps must exceed start")
    rng = np.random.default_rng(opt.seed)
    k, f32 = opt.steps_per_update, np.float32
    runs = _Runs(env, k, opt.stay, rng)
    memory, stored, at = None, 0, 0
    model = adam = critic_adam = current = None
    shift, scale, u_shift, u_scale = 0.0, 1.0, 0.0, 1.0
    history, seen, updates = [], [], 0
    y, lab = runs.see()
    for t in range(k, opt.steps + 1, k):
        u = np.asarray(policy(y, rng))
        eps = opt.mix * (1 - opt.tau_mix) ** max(t - opt.start, 0)
        if eps > 0 and model is not None:
            if current is None or t % (100 * k) == 0:
                current = model.controller(shift, scale, u_shift, u_scale)
            z = current.encode(env, runs.x)
            own = current.input(z, current.draw(z, rng))
            swap = (rng.random(k) < eps) & ~runs.rest
            u = np.where(swap.reshape(-1, *([1] * (u.ndim - 1))), own, u)
        r = runs.step(u)
        y_next, lab_next = runs.see()
        if env.n_actions:
            kept = np.eye(env.n_actions, dtype=f32)[u]
        else:
            kept = u.astype(f32)
        cols = [v.astype(f32) for v in (y, kept, r, y_next, lab, lab_next)]
        if memory is None:
            memory = [np.empty((opt.memory, *c.shape[1:]), f32) for c in cols]
        to = (at + np.arange(k)) % opt.memory
        for d, c in zip(memory, cols):
            d[to] = c
        at, stored = (at + k) % opt.memory, min(stored + k, opt.memory)
        y, lab = y_next, lab_next
        if t < opt.start:
            continue
        if model is None:
            if opt.scale:
                own = memory[4][:stored, 0] == 0
                first = memory[0][:stored][own]
                shift, scale = first.mean(axis=0), np.maximum(first.std(axis=0), 1e-3)
                if not env.n_actions:
                    us = memory[1][:stored][own]
                    u_shift, u_scale = us.mean(axis=0), np.maximum(us.std(axis=0), 1e-3)
            model = _Model(env, y.shape[1], opt, rng)
            adam = _Adam(model.params, opt.rate, opt.beta1, opt.beta2)
            critic_adam = _Adam(model.critic_params, opt.critic_rate, opt.beta1, opt.beta2)
        i = rng.integers(0, stored, opt.batch)
        B = _Batch(*(d[i] for d in memory))
        if opt.scale:  # the restart stays a row of zeros
            B.y = _single((B.y - shift) / scale * (1 - B.lab[:, :1]))
            B.y_next = _single((B.y_next - shift) / scale * (1 - B.lab_next[:, :1]))
            if not env.n_actions:
                B.u = _single((B.u - u_shift) / u_scale)
        if opt.rate_end is not None:
            left = max(0.0, 1 - (t - opt.start) / opt.decay_steps)
            adam.rate = opt.rate_end + (opt.rate - opt.rate_end) * left
            critic_adam.rate = opt.rate_end + (opt.critic_rate - opt.rate_end) * left
        ad.backward(model.critic_loss(B, model.noise(opt.batch, rng)))
        critic_adam.step()
        updates += 1
        if updates % opt.critic_updates == 0:
            loss, *parts = model.loss(B, model.noise(opt.batch, rng))
            ad.backward(loss)
            adam.step()
            seen.append([float(p.value) for p in parts])
        if t % report_every < k or t + k > opt.steps:
            means = np.mean(seen, axis=0) if seen else np.full(3, np.nan)
            names = ("reconstruction", "stationary_cost", "transition_cost")
            entry = {"steps": t, **dict(zip(names, map(float, means)))}
            if report is not None:
                now = model.controller(shift, scale, u_shift, u_scale)
                entry["report"] = report(now, model.transitions(y.shape[1]), t)
            history.append(entry)
            seen = []
    now = model.controller(shift, scale, u_shift, u_scale)
    return TransportRecord(now, model.transitions(y.shape[1]), history)
