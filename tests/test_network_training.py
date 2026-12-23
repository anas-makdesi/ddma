"""Gradients, the Adam step and the training loop shared by methods that learn relations."""

import numpy as np
import pytest

from ddma.methods.network_training import (
    Adam,
    backward,
    difference_gradient,
    forward,
    random_network,
    train_networks,
)
from ddma.methods.neural_network import NeuralNetwork


@pytest.mark.parametrize("slope", [0.0, 0.1])
def test_backward_matches_differences(slope):
    rng = np.random.default_rng(0)
    net = random_network((3, 7, 5, 2), rng, slope=slope)
    z, C = rng.normal(size=(20, 3)), rng.normal(size=(20, 2))

    def loss(n, x):
        return float(np.sum(C * n(x)))

    y, tape = forward(net, z)
    np.testing.assert_allclose(y, net(z))
    g, gz = backward(net, tape, C)
    h = 1e-6
    for k, p in enumerate(p for pair in zip(net.weights, net.biases) for p in pair):
        i = np.unravel_index(rng.integers(p.size), p.shape)
        old = p[i]
        p[i] = old + h
        up = loss(net, z)
        p[i] = old - h
        down = loss(net, z)
        p[i] = old
        assert g[k][i] == pytest.approx((up - down) / (2 * h), rel=1e-5, abs=1e-7)
    np.testing.assert_allclose(gz, difference_gradient(net, z, C, step=h), atol=1e-6)


def test_gradients_need_relu():
    net = NeuralNetwork([np.eye(2), np.eye(2)], [np.zeros(2)] * 2, activation="tanh")
    with pytest.raises(ValueError, match="ReLU"):
        forward(net, np.zeros((1, 2)))


def test_training_two_networks_with_a_mask_and_a_stop():
    """v(z) follows |z_0| + 1, k follows 2 z_1; the weights of v on z_1 are masked."""
    rng = np.random.default_rng(1)
    v, k = random_network((2, 16, 1), rng), random_network((2, 16, 1), rng)
    v.weights[0][:, 1] = 0.0
    mask = [np.array([[1.0, 0.0]]), None, None, None]
    opt = {"v": Adam(v, rate=1e-2, mask=mask, clip=1.0), "k": Adam(k, rate=1e-2)}
    test = rng.uniform(-1, 1, (500, 2))

    def errors():
        return (
            np.abs(v(test)[:, 0] - np.abs(test[:, 0]) - 1).max(),
            np.abs(k(test)[:, 0] - 2 * test[:, 1]).max(),
        )

    def gradients(i):
        z = rng.uniform(-1, 1, (128, 2))
        out = {}
        for name, net, want in (("v", v, np.abs(z[:, :1]) + 1), ("k", k, 2 * z[:, 1:])):
            y, tape = forward(net, z)
            out[name] = backward(net, tape, 2 * (y - want) / len(z))[0]
        return {("v", "k")[i % 2]: out[("v", "k")[i % 2]]}  # alternating

    stopped, used = train_networks(
        opt, gradients, rounds=8000, stop=lambda i: max(errors()) < 0.1, check_every=200
    )
    assert stopped and used < 8000 and max(errors()) < 0.1
    assert np.all(v.weights[0][:, 1] == 0)
    stopped, used = train_networks(opt, gradients, rounds=3, stop=lambda i: False)
    assert not stopped and used == 3


def test_lipschitz_bound():
    rng = np.random.default_rng(2)
    for activation in ("relu", "tanh", "sigmoid"):
        net = random_network((3, 20, 20, 2), rng)
        net = NeuralNetwork(net.weights, net.biases, activation=activation)
        a, b = rng.normal(size=(2, 4000, 3))
        b = a + 0.1 * b
        rate = np.abs(net(a) - net(b)).max(axis=1) / np.abs(a - b).max(axis=1)
        product = np.prod([np.abs(W).sum(axis=1).max() for W in net.weights])
        assert rate.max() <= net.lipschitz_bound() <= product
    # attained: a network that is linear on the positive orthant
    net = NeuralNetwork([[[1.0, 2.0]], [[3.0]]], [[0.0], [0.0]])
    assert net.lipschitz_bound() == 9.0
