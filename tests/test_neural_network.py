"""Networks: evaluation, certified bounds on boxes, training."""

import numpy as np
import pytest

from ddma.core import IntervalMap, has
from ddma.methods.neural_network import NeuralNetwork, fit_network
from ddma.numerics.interval import Interval


def _random(rng, sizes, slope=0.0):
    W = [rng.normal(size=(b, a)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
    return NeuralNetwork(W, [rng.normal(size=b) * 0.3 for b in sizes[1:]], slope=slope)


def test_evaluation_by_hand():
    # |x| = relu(x) + relu(-x), minus 1
    net = NeuralNetwork([[[1.0], [-1.0]], [[1.0, 1.0]]], [[0.0, 0.0], [-1.0]])
    assert np.allclose(net(np.array([[2.0], [-3.0], [0.0]]))[:, 0], [1, 2, -1])
    leaky = NeuralNetwork([[[1.0]], [[1.0]]], [[0.0], [0.0]], slope=0.5)
    assert np.allclose(leaky(np.array([[2.0], [-2.0]]))[:, 0], [2, -1])
    assert (net.n_in, net.n_out, net.hidden, net.n_parameters) == (1, 1, (2,), 7)


@pytest.mark.parametrize("slope", [0.0, 0.01, 0.3])
@pytest.mark.parametrize("width", [2.0, 0.3, 0.0])
def test_bounds_contain_the_network(slope, width):
    rng = np.random.default_rng(1)
    for sizes in ([3, 4, 2], [2, 16, 16, 16, 3], [1, 2]):
        net = _random(rng, sizes, slope)
        lo = rng.uniform(-1, 1, (30, sizes[0]))
        hi = lo + width * rng.uniform(0, 1, lo.shape)
        B = net.linear_bounds(lo, hi)
        a, b = net.box_bounds(lo, hi)
        for _ in range(60):
            t = rng.uniform(-1, 1, lo.shape)
            y = net(0.5 * (lo + hi) + 0.5 * (hi - lo) * t)
            assert np.all(y >= B.b_lo + np.einsum("kmd,kd->km", B.A_lo, t) - 1e-12)
            assert np.all(y <= B.b_hi + np.einsum("kmd,kd->km", B.A_hi, t) + 1e-12)
            assert np.all((y >= a - 1e-12) & (y <= b + 1e-12))


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
@pytest.mark.parametrize("width", [4.0, 0.3, 1e-8, 0.0])
def test_bounds_contain_smooth_networks(activation, width):
    rng = np.random.default_rng(11)
    f = {"tanh": np.tanh, "sigmoid": lambda y: 1 / (1 + np.exp(-y))}[activation]
    for sizes in ([1, 5, 1], [2, 16, 16, 3], [3, 8, 8, 8, 2]):
        W = [3 * rng.normal(size=(b, a)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        net = NeuralNetwork(W, [rng.normal(size=b) for b in sizes[1:]], activation=activation)
        lo = rng.uniform(-1, 1, (40, sizes[0]))
        hi = lo + width * rng.uniform(0, 1, lo.shape)
        z = lo + 0.5 * (hi - lo)
        y = z
        for W_k, b_k in zip(net.weights[:-1], net.biases[:-1]):
            y = f(y @ W_k.T + b_k)
        assert np.allclose(net(z), y @ net.weights[-1].T + net.biases[-1], atol=1e-13)
        B = net.linear_bounds(lo, hi)
        a, b = net.box_bounds(lo, hi)
        if width == 0.3:
            ia = net(Interval(lo, hi))
            assert (b - a).mean() < (ia.hi - ia.lo).mean()
        for _ in range(200):
            t = rng.uniform(-1, 1, lo.shape)
            y = net(0.5 * (lo + hi) + 0.5 * (hi - lo) * t)
            assert np.all(y >= B.b_lo + np.einsum("kmd,kd->km", B.A_lo, t) - 1e-12)
            assert np.all(y <= B.b_hi + np.einsum("kmd,kd->km", B.A_hi, t) + 1e-12)
    again = NeuralNetwork.from_dict(net.to_dict())
    assert np.array_equal(net(z), again(z)) and activation in repr(net)


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
def test_lines_of_one_neuron_touch_or_join_the_curve(activation):
    """Every line bounds the curve and meets it somewhere, so none can be moved closer."""
    net = NeuralNetwork([[[1.0]], [[1.0]]], [[0.0], [0.0]], activation=activation)
    rng = np.random.default_rng(12)
    lo = rng.uniform(-6, 6, 400)
    up = lo + rng.exponential(2.0, 400)
    s, t, low, below = net._lines(lo, up)
    y = lo + (up - lo) * np.linspace(0, 1, 4001)[:, None]
    f = net._activate(y)
    above, under = s * y + t - f, f - (low * y + below)
    assert above.min() > -1e-14 and under.min() > -1e-14
    assert above.min(axis=0).max() < 1e-5 and under.min(axis=0).max() < 1e-5


def test_activation_is_checked():
    with pytest.raises(ValueError, match="activation"):
        NeuralNetwork([[[1.0]]], [[0.0]], activation="gelu")
    with pytest.raises(ValueError, match="slope"):
        NeuralNetwork([[[1.0]]], [[0.0]], activation="tanh", slope=0.1)


def test_bounds_are_exact_where_no_neuron_changes_sign():
    """One affine piece: both bounds are the network itself."""
    net = _random(np.random.default_rng(2), [2, 8, 8, 1])
    c = np.array([[0.4, -0.2]])
    B = net.linear_bounds(c - 1e-7, c + 1e-7)
    assert np.allclose(B.A_lo, B.A_hi, atol=1e-16) and np.allclose(B.b_lo, B.b_hi, atol=1e-15)


def test_bounds_never_wider_than_interval_arithmetic():
    rng = np.random.default_rng(3)
    net = _random(rng, [2, 16, 16, 2])
    lo = rng.uniform(-1, 1, (50, 2))
    hi = lo + 0.5
    a, b = net.box_bounds(lo, hi)
    ia = net(Interval(lo, hi))
    assert (b - a).mean() < 0.6 * (ia.hi - ia.lo).mean()


def test_one_output_alone_has_the_same_bounds():
    rng = np.random.default_rng(4)
    net = _random(rng, [2, 12, 12, 3])
    lo = rng.uniform(-1, 1, (6, 2))
    B = net.linear_bounds(lo, lo + 0.4)
    j = np.array([0, 1, 2, 2, 1, 0])
    c, r = lo + 0.2, np.full_like(lo, 0.2)
    one = net._output_bounds(j, c, r)
    q = np.arange(6)
    assert np.allclose(one.A_hi[:, 0], B.A_hi[q, j]) and np.allclose(one.b_lo[:, 0], B.b_lo[q, j])


def test_contract_and_plain_data():
    net = _random(np.random.default_rng(5), [2, 3, 1], 0.01)
    assert has(net, IntervalMap)
    again = NeuralNetwork.from_dict(net.to_dict())
    z = np.random.default_rng(6).uniform(-1, 1, (10, 2))
    assert np.array_equal(net(z), again(z)) and "2 x 3 x 1" in repr(net)


def test_wrong_input_is_refused():
    with pytest.raises(ValueError, match="do not fit"):
        NeuralNetwork([np.eye(2), np.eye(3)], [np.zeros(2), np.zeros(3)])
    with pytest.raises(ValueError, match="slope"):
        NeuralNetwork([np.eye(2)], [np.zeros(2)], slope=1.0)
    with pytest.raises(ValueError, match="finite"):
        NeuralNetwork([np.eye(2) * np.nan], [np.zeros(2)])
    net = NeuralNetwork([np.eye(2)], [np.zeros(2)])
    with pytest.raises(ValueError):
        net.box_bounds([[0.0, 0.0]], [[-1.0, 1.0]])
    with pytest.raises(ValueError):
        net.box_bounds([[0.0]], [[1.0]])


@pytest.mark.parametrize("scale", [True, "common", False])
def test_training_approximates_the_function(scale):
    def f(z):
        return np.stack([np.sin(2 * z[:, 0]), 5 + z[:, 0] * z[:, 1]], axis=1)

    kw = dict(hidden=(24, 24), iterations=3000, batch=256, scale=scale)
    net = fit_network(f, [-1, -1], [1, 1], rng=np.random.default_rng(0), **kw)
    z = np.random.default_rng(1).uniform(-1, 1, (2000, 2))
    rms = np.sqrt(np.mean((net(z) - f(z)) ** 2, axis=0))  # the spreads of f are 0.7 and 0.33
    assert np.all(rms < 0.05), rms
    same = fit_network(f, [-1, -1], [1, 1], rng=np.random.default_rng(0), **kw)
    assert np.array_equal(net(z), same(z))
    with pytest.raises(ValueError, match="scale"):
        fit_network(f, [-1, -1], [1, 1], rng=np.random.default_rng(0), scale="other")
