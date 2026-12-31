"""Certified neural approximations as abstractions (Mathiesen et al. 2025)."""

import numpy as np
import pytest

from ddma.benchmarks import get
from ddma.catalogue._helpers import CellSet
from ddma.core import (
    Box,
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    IntervalMap,
    has,
)
from ddma.core.bound.oracles import SuccessorOracle, build_oracle_abstraction
from ddma.methods.mixed_monotone import safety_controller
from ddma.methods.neural_abstraction import (
    JacobianMeanValueBounds,
    NeuralAbstraction,
    TaylorBounds,
    certify_error,
)
from ddma.methods.neural_network import NeuralNetwork, fit_network

LO, HI = np.array([-1.0, -1.0]), np.array([1.0, 1.0])


def _abs_net():
    """N(x) = |x| on [-1, 1]."""
    return NeuralNetwork([[[1.0], [-1.0]], [[1.0, 1.0]]], [[0.0, 0.0], [0.0]])


def square(z):
    return z**2


def pendulum(z):
    """One explicit Euler step (0.1) of a damped pendulum with torque u."""
    x1, x2, u = z[:, 0], z[:, 1], z[:, 2]
    return np.stack([x1 + 0.1 * x2, x2 + 0.1 * (-np.sin(x1) - x2 + u)], axis=1)


@pytest.fixture(scope="module")
def pend():
    lo, hi = np.array([-1.0, -1, -1]), np.array([1.0, 1, 1])
    net = fit_network(
        pendulum, lo, hi, (24, 24), rng=np.random.default_rng(0), iterations=4000, batch=512
    )
    return net, certify_error(pendulum, net, lo, hi)


def test_known_error():
    """max of ||x| - x^2| on [-1, 1] is 1/4, at |x| = 1/2."""
    net = _abs_net()
    good = certify_error(square, net, [-1], [1], 0.2501)
    assert good.holds and good.fraction == pytest.approx(1.0) and good.certified.shape == (1,)
    # a box with a counterexample is not split further, so start from a grid
    bad = certify_error(square, net, [-1], [1], 0.24, cells=20)
    assert not bad.holds and bad.outputs.size >= 2
    assert np.allclose(np.abs(bad.counterexamples), 0.5, atol=0.1)
    assert np.all(bad.errors > 0.24)
    # certified volume: at most where the error is within the bound
    r = np.sqrt(0.25 - 0.24)
    assert 0.5 < bad.fraction <= 1 - 2 * r + 1e-12
    with pytest.raises(ValueError, match="not proven"):
        bad.guarantee()


def test_found_error_is_proven_and_close_to_the_largest():
    c = certify_error(square, _abs_net(), [-1], [1], slack=0.05)
    assert c.holds and 0.25 <= c.epsilon[0] <= 0.25 * 1.05 + 1e-9
    assert c.guarantee().status == "published" and "R-0098" in c.guarantee().results


def test_a_network_that_equals_the_function():
    net = NeuralNetwork([[[2.0, -1.0]]], [[3.0]])
    c = certify_error(lambda z: z @ np.array([[2.0], [-1.0]]) + 3, net, LO, HI)
    assert c.holds and c.epsilon[0] < 1e-10


def test_budget_and_open_boxes():
    c = certify_error(square, _abs_net(), [-1], [1], 0.2501, cells=3, max_boxes=4, batch=1)
    assert not c.holds and c.open_outputs.size and c.n_boxes == 4
    vol = np.prod(c.open_hi - c.open_lo, axis=1).sum() / 2
    assert vol + c.fraction == pytest.approx(1.0)
    assert "undecided" in repr(c)


@pytest.mark.parametrize("cells", [1, 3])
def test_certificate_holds_on_samples(cells):
    """Several outputs with their own bounds, against dense samples."""

    def f(z):
        return np.stack([np.sin(2 * z[:, 0]) * z[:, 1], np.exp(z[:, 0]), np.cbrt(z[:, 1])], 1)

    net = fit_network(f, LO, HI, (16, 16), rng=np.random.default_rng(1), iterations=1500)
    c = certify_error(f, net, LO, HI, cells=cells)
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 401)] * 2), -1).reshape(-1, 2)
    err = np.abs(f(g) - net(g)).max(axis=0)
    assert c.holds and np.all(err <= c.epsilon)
    assert np.all(c.epsilon <= 1.2 * err)  # the proof is not loose
    # with bounds below the true errors every output is refuted, and says where
    d = certify_error(f, net, LO, HI, 0.8 * err, cells=cells)
    assert set(d.outputs) == {0, 1, 2}
    e = np.abs(f(d.counterexamples) - net(d.counterexamples))
    q = np.arange(len(e))
    assert np.allclose(e[q, d.outputs], d.errors) and np.all(d.errors > d.epsilon[d.outputs])


def test_an_output_that_ignores_an_input_does_not_stall():
    """Regression: the search could halve a box for ever along an axis that no longer
    matters while the network's bounds are loose because of another axis."""

    b = get("lotka_volterra_2d_euler")
    X, U, n_w = b.sets["X"], b.sets["U"], b.system.n_w

    def f(z):
        return b.system.dynamics(z[:, :2], z[:, 2:], np.zeros((len(z), n_w)))

    lo, hi = np.r_[X.lo, U.lo], np.r_[X.hi, U.hi]
    net = fit_network(f, lo, hi, (32, 32), rng=np.random.default_rng(0), iterations=3000)
    c = certify_error(f, net, lo, hi, max_boxes=60_000)
    assert c.holds


def test_function_bounds():
    rng = np.random.default_rng(0)
    J = np.array([[1.0, 0.1, 0.0], [-0.1, 0.9, 0.1]])
    J_lo = J.copy()
    J_hi = J.copy()
    J_hi[1, 0] = -0.1 * np.cos(1.0)  # -0.1 cos(x1) on [-1, 1]
    lo = rng.uniform(-1, 0.5, (20, 3))
    hi = lo + rng.uniform(0, 0.5, (20, 3))
    for B in (TaylorBounds(pendulum), JacobianMeanValueBounds(pendulum, J_lo, J_hi)):
        F = B(lo, hi)
        for _ in range(50):
            t = rng.uniform(-1, 1, (20, 3))
            y = pendulum(0.5 * (lo + hi) + 0.5 * (hi - lo) * t)
            assert np.all(y >= F.b_lo + np.einsum("kmd,kd->km", F.A_lo, t) - 1e-13)
            assert np.all(y <= F.b_hi + np.einsum("kmd,kd->km", F.A_hi, t) + 1e-13)
    with pytest.raises(ValueError):
        JacobianMeanValueBounds(pendulum, J_hi, J_lo)


def test_the_two_bounds_give_the_same_verdict(pend):
    net, c = pend
    J_lo = np.array([[1.0, 0.1, 0.0], [-0.1, 0.9, 0.1]])
    J_hi = J_lo + np.array([[0, 0, 0], [0.1 * (1 - np.cos(1.0)), 0, 0]])
    B = JacobianMeanValueBounds(pendulum, J_lo, J_hi)
    d = certify_error(pendulum, net, c.lo, c.hi, 1.05 * c.epsilon, bounds=B)
    assert d.holds and d.guarantee().assumptions[0].source.key == "makdesi2023thesis"


def test_abstraction_of_a_discrete_time_system(pend):
    net, cert = pend
    A = NeuralAbstraction(net, cert, w_lo=[0, -0.01], w_hi=[0, 0.02])
    assert (A.n_x, A.n_u) == (2, 1) and has(A, IntervalMap) and isinstance(A, SuccessorOracle)
    D = A.disturbance
    assert np.allclose(D.lo, [-cert.epsilon[0], -0.01 - cert.epsilon[1]])
    X, U = Box([-1, -1], [1, 1]), Box([-1], [1])
    concrete = DiscreteTimeSystem(
        lambda x, u, w: pendulum(np.hstack([x, u])) + np.hstack([0 * w, w]), X, U,
        disturbance=Box([-0.01], [0.02]),
    )  # fmt: skip
    ab = A.as_abstraction(concrete)
    assert ab.relation.kind == "alternating_simulation" and ab.relation.left == "abstract"
    assert "control" in ab.relation.transfers
    assert ab.guarantees[0].results == ("R-0098",) and ab.guarantees[0].status == "published"
    # every step of the concrete system is a step of the network system
    rng = np.random.default_rng(2)
    x, u, w = X.sample(rng, 5000), U.sample(rng, 5000), rng.uniform(-0.01, 0.02, (5000, 1))
    d = concrete.step(x, u, w) - ab.abstract.step(x, u, np.zeros((5000, 2)))
    assert np.all((d >= D.lo) & (d <= D.hi))
    # box images contain the successors of the cells
    c = x[:200]
    lo, hi = np.maximum(c - 0.1, -1), np.minimum(c + 0.1, 1)
    ylo, yhi = A.box_image(lo, hi, [0.3])
    for _ in range(30):
        y = concrete.step(
            rng.uniform(lo, hi), np.full((200, 1), 0.3), rng.uniform(-0.01, 0.02, (200, 1))
        )
        assert np.all((y >= ylo) & (y <= yhi))
    with pytest.raises(ValueError, match="leaves the region"):
        A.box_image([[0.9, 0.0]], [[1.1, 0.1]], [0.0])


def test_grid_synthesis_through_the_network(pend):
    """A safety controller computed on the network keeps the original system safe."""
    net, cert = pend
    A = NeuralAbstraction(net, cert)
    X = Box([-1, -1], [1, 1])
    abst = build_oracle_abstraction(A, X, np.linspace(-1, 1, 5)[:, None], [40, 40])
    ctrl = safety_controller(abst, X.lo, X.hi)
    win = CellSet(ctrl)
    assert ctrl.domain.mean() > 0.5
    rng = np.random.default_rng(3)
    x = X.sample(rng, 400)
    x = x[win.contains(x)]
    assert len(x) > 200
    for _ in range(20):
        u = np.stack([np.ravel(win.safe_input(p)) for p in x])
        x = pendulum(np.hstack([x, u]))
        assert np.all(np.abs(x) <= 1)


def test_continuous_time_and_refusals():
    def f(z):
        return -z + 0.2 * np.sin(z)

    net = fit_network(f, [-1], [1], (8,), rng=np.random.default_rng(0), iterations=1500)
    cert = certify_error(f, net, [-1], [1])
    A = NeuralAbstraction(net, cert, continuous=True)
    X, U0 = Box([-1], [1]), Box(np.zeros(0), np.zeros(0))
    concrete = ContinuousTimeSystem(lambda x, u, w: f(x), X, U0)
    ab = A.as_abstraction(concrete)
    assert isinstance(ab.abstract, ContinuousTimeSystem)
    x = np.linspace(-1, 1, 50)[:, None]
    e = concrete.rhs(x, np.zeros((50, 0))) - ab.abstract.rhs(
        x, np.zeros((50, 0)), np.zeros((50, 1))
    )
    assert np.abs(e).max() <= cert.epsilon[0]
    with pytest.raises(ValueError, match="vector field"):
        A.box_image([[0.0]], [[0.1]], np.zeros((1, 0)))
    with pytest.raises(TypeError, match="ContinuousTimeSystem"):
        A.as_abstraction(DiscreteTimeSystem(lambda x, u, w: f(x), X, U0))
    with pytest.raises(ValueError, match="state box"):
        A.as_abstraction(ContinuousTimeSystem(lambda x, u, w: f(x), Box([-2], [2]), U0))
    with pytest.raises(ValueError, match="not proven"):
        NeuralAbstraction(net, certify_error(f, net, [-1], [1], 1e-6))
    for bad in (dict(epsilon=0.0), dict(epsilon=-1.0), dict(slack=0.0), dict(cells=0)):
        with pytest.raises(ValueError):
            certify_error(f, net, [-1], [1], **bad)
    with pytest.raises(ValueError, match="shape"):
        certify_error(lambda z: z[:, 0], net, [-1], [1])
    with pytest.raises(ValueError):
        certify_error(f, net, [1], [-1])


def test_a_certificate_is_not_used_for_something_else():
    X, U = Box([-1], [1]), Box([-1], [1])
    net = NeuralNetwork([[[0.5, 1.0]]], [[0.0]])

    def f(z):
        return 0.5 * z[:, :1] + z[:, 1:]

    cert = certify_error(f, net, [-1, -1], [1, 1], 0.01)
    with pytest.raises(ValueError, match="another network"):
        NeuralAbstraction(NeuralNetwork([[[50.0, 1.0]]], [[0.0]]), cert)
    A = NeuralAbstraction(NeuralNetwork.from_dict(net.to_dict()), cert)

    def step(x, u, w):
        return 0.5 * x + u

    assert A.as_abstraction(DiscreteTimeSystem(step, X, U)).relation.left == "abstract"
    with pytest.raises(ValueError, match="output map"):
        A.as_abstraction(DiscreteTimeSystem(step, X, U, output_map=lambda x: 2 * x))
    with pytest.raises(ValueError, match="input set"):  # u = 0.5 is no input of the plant
        A.as_abstraction(DiscreteTimeSystem(step, X, Box([-0.1], [0.1])))


def test_a_function_that_is_not_defined_everywhere_is_refused():
    net = NeuralNetwork([[[0.0]]], [[0.5]])
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="not finite"):
        certify_error(lambda z: np.sqrt(z - 0.1), net, [0], [1], 0.6)


def test_boxes_on_which_an_enclosure_fails_are_split():
    """1 / (1 + z^2)^2 is smooth, but the enclosure of its denominator on a large box
    contains 0."""

    def f(z):
        return 1 / (1 + z**2) ** 2

    net = fit_network(f, [-3], [3], (16,), rng=np.random.default_rng(0), iterations=1500)
    c = certify_error(f, net, [-3], [3])
    z = np.linspace(-3, 3, 20_001)[:, None]
    assert c.holds and np.abs(f(z) - net(z)).max() <= c.epsilon[0]
