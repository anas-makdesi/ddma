"""Networks with a step or a sigmoid layer as abstractions (Edwards et al. 2023; R-0112)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box  # noqa: E402
from ddma.core.geometry.polytope import Polytope  # noqa: E402
from ddma.methods.inclusion_tube import inclusion_tube  # noqa: E402
from ddma.methods.neural_abstraction import (  # noqa: E402
    NeuralAbstraction,
    TaylorBounds,
    certify_error,
)
from ddma.methods.neural_network import (  # noqa: E402
    NeuralNetwork,
    fit_network,
    fit_step_network,
)
from ddma.methods.neural_regions import (  # noqa: E402
    PiecewiseAffineAbstraction,
    certify_region_errors,
    grid_regions,
    linear_regions,
    read_spaceex,
    write_spaceex,
)

X2 = ([-1, -1], [1, 1])
REPRO = Path(__file__).resolve().parent.parent / "reproductions"


def jet(x):
    a, b = x[:, 0], x[:, 1]
    return np.stack([-b - 1.5 * a**2 - 0.5 * a**3 - 0.1, 3 * a - b], axis=1)


def _random_step_net(seed, hidden=(4, 5)):
    rng = np.random.default_rng(seed)
    sizes = [2, *hidden, 2]
    return NeuralNetwork(
        [rng.normal(size=(b, a)) for a, b in zip(sizes[:-1], sizes[1:])],
        [0.4 * rng.normal(size=b) for b in sizes[1:]],
        activation="step",
    )


@pytest.fixture(scope="module")
def step_net():
    return fit_step_network(jet, *X2, (12,), rng=np.random.default_rng(0), iterations=200)


# ------------------------------------------------------------------------------ the network


def test_step_network_by_hand():
    # N(x) = 1 + 2 H(x) - 3 H(x - 1)
    net = NeuralNetwork([[[1.0], [1.0]], [[2.0, -3.0]]], [[0.0, -1.0], [1.0]], activation="step")
    np.testing.assert_array_equal(net([[-1.0], [0.0], [0.5], [1.0], [2.0]])[:, 0], [1, 1, 3, 3, 0])
    # a ReLU layer before the step: H(max(x, 0) - 1)
    deep = NeuralNetwork([[[1.0]], [[1.0]], [[1.0]]], [[0.0], [-1.0], [0.0]], activation="step")
    np.testing.assert_array_equal(deep([[-5.0], [0.5], [1.5]])[:, 0], [0, 0, 1])


@pytest.mark.parametrize("hidden", [(6,), (4, 5)])
@pytest.mark.parametrize("width", [0.0, 0.05, 0.8])
def test_bounds_contain_step_networks(hidden, width):
    net = _random_step_net(1, hidden)
    rng = np.random.default_rng(2)
    c = rng.uniform(-1, 1, (200, 2))
    r = width * rng.random((200, 2))
    y_lo, y_hi = net.box_bounds(c - r, c + r)
    B = net.linear_bounds(c - r, c + r)
    for t in [*rng.uniform(-1, 1, (40, 200, 2)), np.ones((200, 2)), -np.ones((200, 2))]:
        y = net(c + r * t)
        assert np.all(y_lo <= y + 1e-9) and np.all(y <= y_hi + 1e-9)
        assert np.all(np.einsum("kij,kj->ki", B.A_lo, t) + B.b_lo <= y + 1e-9)
        assert np.all(np.einsum("kij,kj->ki", B.A_hi, t) + B.b_hi >= y - 1e-9)


def test_bounds_on_a_jump():
    """Points on a jump: a rounding error of 1e-17 must not cost the whole jump."""
    net = NeuralNetwork([[[0.1]], [[1.0]]], [[-0.05], [0.0]], activation="step")
    assert net.box_bounds([[0.5]], [[0.6]])[0][0, 0] <= net([[0.5]])[0, 0]
    rng = np.random.default_rng(0)
    for seed in range(20):
        net = _random_step_net(seed, (6,))
        W, b = net.weights[0], net.biases[0]
        x = rng.uniform(-1, 1, (300, 2))
        i = rng.integers(6, size=300)
        x -= ((np.sum(x * W[i], axis=1) + b[i]) / np.sum(W[i] ** 2, axis=1))[:, None] * W[i]
        y = net(x)
        for side in (0.0, 1e-3):
            lo, hi = net.box_bounds(x, x + side)
            assert np.all(lo <= y + 1e-9) and np.all(y <= hi + 1e-9)


# --------------------------------------------------------------------------------- pieces


def test_constant_pieces_by_hand():
    net = NeuralNetwork([[[1.0], [1.0]], [[2.0, -3.0]]], [[0.0, -1.0], [1.0]], activation="step")
    regions = sorted(linear_regions(net, [-1], [2]), key=lambda r: r.polytope.box_hull().lo[0])
    assert [(r.A[0, 0], r.b[0]) for r in regions] == [(0, 1), (0, 3), (0, 0)]
    # f(x) = x: largest distances on [-1, 0], [0, 1], [1, 2]
    E = certify_region_errors(lambda x: x, regions, slack=0.01)
    assert E.holds and np.all(E.epsilon[:, 0] >= [2, 3, 2])
    assert np.all(E.epsilon[:, 0] <= 1.01 * np.array([2, 3, 2]))


@pytest.mark.parametrize("seed", range(4))
def test_constant_pieces_cover_and_carry_the_network(seed):
    net = _random_step_net(seed)
    regions = linear_regions(net, *X2)
    x = np.random.default_rng(seed).uniform(-1, 1, (3000, 2))
    inside = np.array([r.polytope.contains(x) for r in regions])
    assert np.all(inside.any(axis=0))
    y = net(x)
    for r, on in zip(regions, inside):
        assert not r.A.any()
        np.testing.assert_allclose(y[on], np.broadcast_to(r.b, y[on].shape), atol=1e-9)
    assert sum(r.polytope.volume() for r in regions) == pytest.approx(4)


def test_grid_pieces():
    regions = grid_regions(lambda x: x[:, :1], [0, 0], [4, 1], (4, 1))
    assert [r.b[0] for r in regions] == [0.5, 1.5, 2.5, 3.5]
    E = certify_region_errors(lambda x: x[:, :1], regions, slack=0.01)
    np.testing.assert_allclose(E.epsilon, 0.5, rtol=1.1e-2)
    assert PiecewiseAffineAbstraction(regions, E, [0, 0], [4, 1]).volume_gap() == pytest.approx(0)
    with pytest.raises(ValueError, match="at least one cell"):
        grid_regions(jet, *X2, 0)


def test_tube_and_files_with_constant_pieces(step_net, tmp_path):
    """Runs of the true system stay in the sets; the constant pieces survive a SpaceEx file."""
    A = PiecewiseAffineAbstraction.from_network(jet, step_net, *X2)
    X0 = Box([0.45, -0.6], [0.5, -0.55])
    tube = inclusion_tube(A.linear_bounds, X0, Box(*X2), 0.1, step=0.01)
    lo, hi = tube.hull()
    x = np.random.default_rng(0).uniform(X0.lo, X0.hi, (200, 2))
    for k in range(100):
        i = min(int(np.searchsorted(tube.t1, k * 1e-3)), len(tube.t0) - 1)
        assert np.all(x >= lo[i]) and np.all(x <= hi[i])
        x = x + 1e-3 * jet(x)
    write_spaceex(A, tmp_path / "a.xml")
    regions, eps, _ = read_spaceex(tmp_path / "a.xml", *X2)
    np.testing.assert_array_equal(eps, A.epsilon)
    for r, q in zip(A.regions, regions):
        assert isinstance(q.polytope, Polytope) and not q.A.any()
        np.testing.assert_array_equal(r.b, q.b)


# ------------------------------------------------------------------------------- training


def _largest(net, seed=0):
    x = np.random.default_rng(seed).uniform(-1, 1, (20_000, 2))
    return np.abs(net(x) - jet(x)).max(axis=0)


def test_swarm_training(step_net):
    again = fit_step_network(jet, *X2, (12,), rng=np.random.default_rng(0), iterations=200)
    for a, b in zip(step_net.weights + step_net.biases, again.weights + again.biases):
        np.testing.assert_array_equal(a, b)
    start = fit_step_network(
        jet, *X2, (12,), rng=np.random.default_rng(0), iterations=0, refit=False
    )
    raw = fit_step_network(
        jet, *X2, (12,), rng=np.random.default_rng(0), iterations=200, refit=False
    )
    # on the training points the search improves, and the best output layer is not worse
    x = np.random.default_rng(0)
    data = -1 + 2 * x.random((1000, 2))
    worst = [np.abs(n(data) - jet(data)).max() for n in (start, raw, step_net)]
    assert worst[0] > worst[1] >= worst[2] - 1e-9
    np.testing.assert_array_equal(raw.weights[0], step_net.weights[0])


def test_best_output_layer_by_hand():
    """One step at a free place on f(x) = x over [0, 1]: two values, each the middle of its part."""
    net = fit_step_network(
        lambda x: x, [0], [1], (1,), rng=np.random.default_rng(0), samples=4000, iterations=100
    )
    x = np.linspace(0, 1, 2001)[:, None]
    y = net(x)
    values = np.unique(y)
    assert len(values) == 2
    err = np.abs(y - x).max()
    # the best output layer cannot repair the place of the step: half the longer part
    cut = x[np.argmax(y != y[0])][0]
    assert err == pytest.approx(0.5 * max(cut, 1 - cut), abs=2e-3)
    assert 0.25 <= err < 0.27


@pytest.mark.parametrize("scale", [1e-9, 1e-7, 1e6])
def test_best_output_layer_at_any_scale(scale):
    raw, best = (
        fit_step_network(
            lambda x: scale * x, [0], [1], (5,), rng=np.random.default_rng(0), iterations=200,
            refit=refit,
        )
        for refit in (False, True)
    )  # fmt: skip
    x = np.linspace(0, 1, 1001)[:, None]
    e_raw, e_best = (np.abs(n(x) / scale - x).max() for n in (raw, best))
    assert e_best <= e_raw + 0.01 and e_best < 0.3


def test_step_training_refuses_bad_arguments():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="lo < hi"):
        fit_step_network(jet, [1, 1], [1, 2], rng=rng)
    with pytest.raises(ValueError, match="hidden layer"):
        fit_step_network(jet, *X2, (), rng=rng)
    with pytest.raises(ValueError, match="no gradient training"):
        fit_network(jet, *X2, (4,), rng=rng, activation="step")
    with pytest.raises(ValueError, match="slope"):
        fit_network(jet, *X2, (4,), rng=rng, activation="tanh", slope=0.1)


@pytest.mark.parametrize("activation", ["sigmoid", "tanh"])
def test_smooth_training_and_proof(activation):
    net = fit_network(
        jet, *X2, (6,), rng=np.random.default_rng(0), iterations=2500, rate=1e-2,
        activation=activation,
    )  # fmt: skip
    assert net.activation == activation
    sampled = _largest(net)
    assert sampled[0] < 0.5  # the best affine function has 0.77 on the first output
    cert = certify_error(jet, net, *X2, bounds=TaylorBounds(jet))
    assert cert.holds and np.all(cert.epsilon >= sampled)
    A = NeuralAbstraction(net, cert, continuous=True)
    tube = inclusion_tube(
        A.linear_bounds, Box([0.45, -0.6], [0.5, -0.55]), Box(*X2), 0.2, step=0.02
    )
    assert tube.inside
    with pytest.raises(ValueError, match="no linear pieces"):
        linear_regions(net, *X2)


# --------------------------------------------------------------------------- reproduction


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(REPRO))
    try:
        import qest2023_edwards as module

        yield module
    finally:
        sys.path.remove(str(REPRO))


def test_reproduction_table_1(paper):
    """One stored network per shape: size and error near the printed range."""
    nets = paper.load_networks()
    assert len(nets) == len(list(paper.jobs()))
    for job in (
        ("Water Tank", "PWA", (12,), 0),
        ("Water Tank", "Sig", (4,), 0),
        ("Non-Lipschitz1", "Sig", (4,), 0),
        ("Non-Lipschitz1", "PWC*", (20,), 0),
    ):
        M, e, _ = paper.size_and_errors(paper.prove(job[0], nets[job]))
        _, err, _ = paper.TABLE_1[job[0], job[1].rstrip("*")]
        assert e <= 1.5 * err[2]
        assert (M == 1) == (job[1] == "Sig")


def test_reproduction_node1_is_nearly_linear(paper):
    """The "complex" neural ODE is within 0.03 (1-norm) of (-x + y, -y)."""
    f = paper.node1()
    x = np.random.default_rng(0).uniform(-1, 1, (20_000, 2))
    gap = np.abs(f(x) - x @ np.array([[-1.0, 1.0], [0.0, -1.0]]).T).max(axis=0)
    assert gap.sum() < 0.03


def test_reproduction_single_constant_for_the_4d_tank(paper):
    """A single constant has error 2 on the 4-D tank, below the printed 2.47 to 2.69."""
    assert paper.best_constant("Water Tank 4D") == pytest.approx(2.0, abs=1e-6)
    assert paper.TABLE_1["Water Tank 4D", "PWC"][1][0] > 2.4
