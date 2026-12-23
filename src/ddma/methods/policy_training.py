"""Training a controller by trial and error with proximal policy optimisation (PPO, Schulman et al.
2017, [schulman2017proximal]), to reach a target while avoiding a set.

The result is a function from states to inputs *without any guarantee*. Its use in ddma is to
guide something that has one: :mod:`ddma.methods.guided_abstraction` builds a finite model around
the states that the trained controller visits ([nazeri2026learning]).

A run earns a prize when it reaches the target, a penalty when it meets the unsafe set or leaves the
state set, and a small penalty per step (App. G.1 of [nazeri2026learning]; the default numbers
are from its Table 3). The controller is a Gaussian around the output of a network, with a spread
that does not depend on the state; a second network estimates the value. In each round the
current controller is run for a while, and both networks are then improved on these runs, with the
change of the controller limited by the clipped objective, eq. (7) of [schulman2017proximal].
The advantages are the exponentially weighted ones, eqs. (11), (12) there.

NumPy only: one million steps take about a minute. For a serious learning problem use a
learning library and pass the result on as a function."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .network_training import Adam, backward, forward
from .neural_network import NeuralNetwork

__all__ = ["PolicyOptions", "TrainedPolicy", "train_policy"]


@dataclass(frozen=True)
class PolicyOptions:
    """Settings of :func:`train_policy`; the defaults are the PPO column of Table 3 of
    [nazeri2026learning] (the penalty per step also counts in the last step of a run).

    - ``steps``: simulated steps in total; ``runs``: runs at the same time; ``length``: steps of
      each run per round; ``horizon``: steps after which a run is stopped and a new one started;
    - ``epochs``, ``batch``: passes over the data of a round, and rows per update;
    - ``discount``, ``trace``: :math:`\\gamma` and :math:`\\lambda` of the advantages;
    - ``clip``: beyond which change of the probability of an input a round gains nothing more;
      ``entropy``: the weight that keeps the controller random; ``value_weight``: the weight of
      the value error;
    - ``rate``, ``gradient_norm``: step size, and largest norm of a gradient (here per network);
    - ``hidden``: widths of the hidden layers of both networks;
    - ``goal``, ``fail``, ``step``: the rewards."""

    steps: int = 1_000_000
    runs: int = 32
    length: int = 128
    horizon: int = 128
    epochs: int = 10
    batch: int = 128
    discount: float = 0.99
    trace: float = 0.95
    clip: float = 0.2
    entropy: float = 0.02
    value_weight: float = 0.5
    rate: float = 3e-4
    gradient_norm: float = 0.5
    hidden: tuple = (64, 64)
    goal: float = 10.0
    fail: float = -1.0
    step: float = -0.05

    def __post_init__(self):
        for name in ("steps", "runs", "length", "horizon", "epochs", "batch"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, eq=False)
class TrainedPolicy:
    """The most likely input of the trained controller, as a function of the state (rows).

    ``network`` works on states and inputs scaled to :math:`[-1, 1]`; ``record`` holds, per
    round, the simulated steps so far and the shares of the finished runs that reached the target
    and that failed (NaN when no run finished)."""

    network: NeuralNetwork
    x_lo: np.ndarray
    x_hi: np.ndarray
    u_lo: np.ndarray
    u_hi: np.ndarray
    record: np.ndarray
    periodic: tuple = ()

    def __call__(self, x) -> np.ndarray:
        """The input per row of ``x``; coordinates on ``periodic`` axes are wrapped first."""
        x = _wrap(np.atleast_2d(np.asarray(x, float)), self.x_lo, self.x_hi, self.periodic)
        z = _scaled(x, self.x_lo, self.x_hi)
        y = np.clip(forward(self.network, z)[0], -1.0, 1.0)
        return self.u_lo + 0.5 * (y + 1.0) * (self.u_hi - self.u_lo)


def _wrap(x, lo, hi, axes):
    if not len(axes):
        return x
    x = np.array(x)
    for i in axes:
        x[:, i] = lo[i] + np.mod(x[:, i] - lo[i], hi[i] - lo[i])
    return x


def _scaled(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def _network(sizes, last: float, rng) -> NeuralNetwork:
    """Orthogonal weights times sqrt(2), times ``last`` in the last layer; zero biases."""
    W = []
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        q, r = np.linalg.qr(rng.standard_normal((max(a, b), min(a, b))))
        q = q * np.sign(np.diag(r))
        W.append((q if b >= a else q.T) * (last if k == len(sizes) - 2 else np.sqrt(2.0)))
    return NeuralNetwork(W, [np.zeros(b) for b in sizes[1:]])


def _log_density(a, mean, log_std):
    return -(0.5 * ((a - mean) / np.exp(log_std)) ** 2 + log_std + 0.5 * np.log(2 * np.pi)).sum(1)


def train_policy(
    system, X, U, target: Callable, avoid: Callable, rng, options: PolicyOptions | None = None,
    *, extra: Callable | None = None, starts: Callable | None = None, periodic=(),
) -> TrainedPolicy:  # fmt: skip
    """Train a controller for ``system`` to reach ``target`` without meeting ``avoid``.

    - ``system``: anything with ``sample_step(rng, x, u)`` on rows, such as a
      :class:`~ddma.core.StochasticSystem`;
    - ``X``, ``U``: boxes of the states (leaving it counts as failure) and the inputs;
    - ``target``, ``avoid``: functions that tell per row of states whether it lies in the set;
    - ``extra``: a further reward per row of states, for example a penalty near obstacles;
    - ``starts(rng, k)``: ``k`` first states; default: uniform in ``X``;
    - ``periodic``: axes on which ``X`` wraps (an angle)."""
    o = PolicyOptions() if options is None else options
    x_lo, x_hi, u_lo, u_hi = (np.asarray(v, float) for v in (X.lo, X.hi, U.lo, U.hi))
    periodic = tuple(int(i) for i in periodic)

    def fresh(k):
        x = rng.uniform(x_lo, x_hi, (k, x_lo.size)) if starts is None else starts(rng, k)
        return np.asarray(x, float)

    n, m = x_lo.size, u_lo.size
    actor = _network((n, *o.hidden, m), 0.01, rng)
    critic = _network((n, *o.hidden, 1), 1.0, rng)
    log_std = np.zeros(m)
    optimisers = [Adam(net, rate=o.rate, clip=o.gradient_norm) for net in (actor, critic)]
    spread = [np.zeros(m), np.zeros(m)]  # moments of the update of log_std
    x, age = fresh(o.runs), np.zeros(o.runs, int)
    record, updates = [], 0
    rounds = int(np.ceil(o.steps / (o.runs * o.length)))

    def value(z):
        return forward(critic, z)[0][:, 0]

    for r in range(rounds):
        Z = np.empty((o.length, o.runs, n))
        act = np.empty((o.length, o.runs, m))
        logp, reward, val, last = np.empty((4, o.length, o.runs))
        won = lost = 0
        for t in range(o.length):
            z = _scaled(x, x_lo, x_hi)
            mean = forward(actor, z)[0]
            a = mean + np.exp(log_std) * rng.standard_normal(mean.shape)
            Z[t], act[t], logp[t], val[t] = z, a, _log_density(a, mean, log_std), value(z)
            u = u_lo + 0.5 * (np.clip(a, -1, 1) + 1) * (u_hi - u_lo)
            x = _wrap(np.asarray(system.sample_step(rng, x, u), float), x_lo, x_hi, periodic)
            age += 1
            bad = np.any((x < x_lo) | (x > x_hi), axis=1) | np.asarray(avoid(x), bool)
            good = np.asarray(target(x), bool) & ~bad
            reward[t] = o.step + o.goal * good + o.fail * bad
            if extra is not None:
                reward[t] += extra(x)
            late = (age >= o.horizon) & ~good & ~bad
            if late.any():  # a stopped run is not a finished one: add the estimated rest
                reward[t, late] += o.discount * value(_scaled(x[late], x_lo, x_hi))
            over = good | bad | late
            last[t] = over
            won, lost = won + int(good.sum()), lost + int(bad.sum())
            if over.any():
                x[over], age[over] = fresh(int(over.sum())), 0
        ends = int(last.sum())
        record.append(((r + 1) * o.runs * o.length, *(np.array([won, lost]) / (ends or np.nan))))
        adv = np.empty((o.length, o.runs))
        ahead, run = value(_scaled(x, x_lo, x_hi)), np.zeros(o.runs)
        for t in range(o.length - 1, -1, -1):
            go = 1.0 - last[t]
            run = reward[t] + o.discount * ahead * go - val[t] + o.discount * o.trace * go * run
            adv[t], ahead = run, val[t]
        returns = (adv + val).ravel()
        adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).ravel()
        Z, act, logp = Z.reshape(-1, n), act.reshape(-1, m), logp.ravel()
        for _ in range(o.epochs):
            order = rng.permutation(len(Z))
            for start in range(0, len(Z), o.batch):
                at = order[start : start + o.batch]
                mean, tape = forward(actor, Z[at])
                std = np.exp(log_std)
                e = (act[at] - mean) / std
                ratio = np.exp(_log_density(act[at], mean, log_std) - logp[at])
                free = np.where(adv[at] > 0, ratio < 1 + o.clip, ratio > 1 - o.clip)
                g = -(adv[at] * ratio * free)[:, None] / at.size  # d loss / d log density
                grad = [backward(actor, tape, g * e / std)[0]]
                g_std = (g * (e**2 - 1)).sum(axis=0) - o.entropy
                v, tape = forward(critic, Z[at])
                error = o.value_weight * 2.0 * (v - returns[at, None]) / at.size
                grad.append(backward(critic, tape, error)[0])
                for opt, d in zip(optimisers, grad):
                    opt.step(d)
                updates += 1
                spread[0] += 0.1 * (g_std - spread[0])
                spread[1] += 0.001 * (g_std**2 - spread[1])
                size = np.sqrt(spread[1] / (1 - 0.999**updates)) + 1e-8
                log_std = log_std - o.rate * (spread[0] / (1 - 0.9**updates)) / size
    return TrainedPolicy(actor, x_lo, x_hi, u_lo, u_hi, np.array(record), periodic)
