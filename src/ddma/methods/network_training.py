"""Training networks inside a loss of one's own: gradients, the Adam step, a training loop.

:func:`ddma.methods.neural_network.fit_network` fits one network to given values. Methods that
learn a *relation* between systems train several networks at once, through the dynamics and
through each other, for example a function of pairs of states and the interface that picks the
input ([nadali2024transfer], Alg. 1). For these, the module offers

- :func:`forward` and :func:`backward`: values of a ReLU network and the gradients of a loss in
  its weights and in its input, from the gradient of the loss in its output (backpropagation);
- :class:`Adam`: the update of [kingma2015adam], Alg. 1, for one network, in place;
- :func:`train_networks`: a loop that asks for gradients and for a stopping check, both given by
  the caller. It knows nothing about what the networks mean.

NumPy only. No guarantee is attached to a trained network: whoever uses it has to prove what is
needed afterwards.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .neural_network import NeuralNetwork

__all__ = ["Adam", "backward", "difference_gradient", "forward", "random_network", "train_networks"]


def _relu_only(network):
    if network.activation != "relu":
        raise ValueError("gradients are implemented for ReLU and leaky ReLU networks")


def random_network(sizes, rng, *, slope: float = 0.0) -> NeuralNetwork:
    """A network with ``sizes = (inputs, hidden..., outputs)`` and weights drawn uniformly with
    bound 1 / sqrt(inputs of the layer), as :func:`~ddma.methods.neural_network.fit_network`."""
    sizes = [int(s) for s in sizes]
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("sizes must be (inputs, hidden..., outputs), all positive")
    W = [rng.uniform(-1, 1, (b, a)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
    B = [rng.uniform(-1, 1, b) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
    return NeuralNetwork(W, B, slope=slope)


def forward(network: NeuralNetwork, z) -> tuple:
    """``(values, tape)`` at the rows ``z``; the tape is what :func:`backward` needs."""
    _relu_only(network)
    y = np.asarray(z, float)
    inputs, factors = [], []
    last = len(network.weights) - 1
    for k, (W, b) in enumerate(zip(network.weights, network.biases)):
        inputs.append(y)
        y = y @ W.T + b
        if k < last:
            g = np.where(y > 0, 1.0, network.slope)
            factors.append(g)
            y = y * g
    return y, (inputs, factors)


def backward(network: NeuralNetwork, tape, G) -> tuple:
    """Gradients from ``G = d loss / d output`` (one row per point): ``(gradients, d loss / d z)``
    with ``gradients`` the list ``[dW_1, db_1, dW_2, db_2, ...]`` summed over the rows. At a kink
    of the activation the slope for negative inputs is used."""
    inputs, factors = tape
    G = np.asarray(G, float)
    out = [None] * (2 * len(network.weights))
    for k in range(len(network.weights) - 1, -1, -1):
        if k < len(factors):
            G = G * factors[k]
        out[2 * k] = G.T @ inputs[k]
        out[2 * k + 1] = G.sum(axis=0)
        G = G @ network.weights[k]
    return out, G


def difference_gradient(f: Callable, u, G, *, step: float = 1e-4) -> np.ndarray:
    """``d loss / d u`` from ``G = d loss / d f(u)`` for a map ``f`` that can only be evaluated
    (rows to rows): central differences, one coordinate of ``u`` at a time."""
    u, G = np.asarray(u, float), np.asarray(G, float)
    out = np.empty_like(u)
    for i in range(u.shape[1]):
        h = np.zeros(u.shape[1])
        h[i] = step
        out[:, i] = np.sum(G * (np.asarray(f(u + h)) - np.asarray(f(u - h))), axis=1) / (2 * step)
    return out


class Adam:
    """Adam ([kingma2015adam], Alg. 1) on the weights of one network, changed in place.

    ``mask``: optional list of arrays (or None), one per weight and bias in the order of
    :func:`backward`; entries where it is 0 are never changed (for weights fixed at zero).
    ``clip`` bounds the Euclidean norm of the gradient before the step."""

    def __init__(self, network: NeuralNetwork, *, rate: float = 1e-3, clip=None, mask=None):
        self.network, self.rate, self.clip = network, float(rate), clip
        self.parameters = [p for pair in zip(network.weights, network.biases) for p in pair]
        self.mask = mask if mask is not None else [None] * len(self.parameters)
        if len(self.mask) != len(self.parameters):
            raise ValueError("the mask needs one entry per weight matrix and bias vector")
        self.m = [np.zeros_like(p) for p in self.parameters]
        self.v = [np.zeros_like(p) for p in self.parameters]
        self.t = 0

    def step(self, gradients, rate=None) -> None:
        """One update; ``rate`` replaces the step size for this update."""
        g = [d if m is None else d * m for d, m in zip(gradients, self.mask)]
        if self.clip is not None:
            norm = float(np.sqrt(sum(float((d * d).sum()) for d in g)))
            g = [d * min(1.0, self.clip / (norm + 1e-12)) for d in g]
        self.t += 1
        eta = self.rate if rate is None else float(rate)
        a, b = 1 - 0.9**self.t, 1 - 0.999**self.t
        for p, m, v, d in zip(self.parameters, self.m, self.v, g):
            m += 0.1 * (d - m)
            v += 0.001 * (d * d - v)
            p -= eta * (m / a) / (np.sqrt(v / b) + 1e-8)


def train_networks(
    optimisers: Mapping[str, Adam],
    gradients: Callable,
    *,
    rounds: int,
    stop: Callable | None = None,
    check_every: int = 500,
    final_rate: float = 0.01,
) -> tuple:
    """Train networks together.

    ``gradients(i)`` returns, for round ``i``, ``{name: gradients as from backward}`` for the
    networks to be changed in that round; leaving a name out keeps that network, so alternating
    schemes ([nadali2024transfer], Alg. 1) are written in ``gradients``. The step size of each
    :class:`Adam` falls along a cosine to ``final_rate`` times its start. ``stop(i)`` is asked
    every ``check_every`` rounds and after the last one; True ends the training.

    Returns ``(stopped, rounds used)``; ``stopped`` is False when the rounds ran out.
    """
    if rounds < 1 or check_every < 1:
        raise ValueError("rounds and check_every must be positive")
    for i in range(int(rounds)):
        fall = final_rate + (1 - final_rate) * 0.5 * (1 + np.cos(np.pi * i / rounds))
        for name, g in gradients(i).items():
            opt = optimisers[name]
            opt.step(g, opt.rate * fall)
        if stop is not None and ((i + 1) % check_every == 0 or i + 1 == rounds) and stop(i):
            return True, i + 1
    return False, int(rounds)
