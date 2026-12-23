"""Neural simulation relations: grids, relation, the two proofs, training, transfer (R-0114)."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, DiscreteTimeSystem  # noqa: E402
from ddma.methods.network_training import random_network  # noqa: E402
from ddma.methods.neural_network import NeuralNetwork  # noqa: E402
from ddma.methods.neural_simulation import (  # noqa: E402
    InterfaceNetwork,
    NeuralRelation,
    SystemPair,
    TransferLipschitz,
    _Program,
    as_abstraction,
    box_cover,
    certify_relation,
    certify_starts,
    check_on_samples,
    cover_size,
    fit_relation,
    learn_relation,
    transfer,
    validity_conditions,
)


def scalar_pair():
    """Target x+ = x + u, source x_hat+ = 0.9 x_hat + 0.2 u_hat."""
    out = Box([-9], [9])
    return SystemPair(
        DiscreteTimeSystem(lambda x, u, w: x + u, Box([-1], [1]), Box([-1], [1]), output_space=out),
        DiscreteTimeSystem(
            lambda x, u, w: 0.9 * x + 0.2 * u, Box([-0.7], [0.7]), Box([-0.5], [0.5]),
            output_space=out,
        ),
    )  # fmt: skip


def scalar_relation(rate=0.5, epsilon=0.2):
    """V = 1/2 + 2 (0.2 - |e|) and K with e+ = rate * e."""
    p = scalar_pair()
    V = NeuralNetwork([[[1.0, -1.0], [-1.0, 1.0]], [[-2.0, -2.0]]], [[0.0, 0.0], [0.9]])
    # u = x_hat+ - x + rate e = (rate - 1) x + (0.9 - rate) x_hat + 0.2 u_hat, as a sum of
    # two neurons
    k = np.array([rate - 1, 0.9 - rate, 0.2])
    K = NeuralNetwork([np.vstack([k, -k]), [[1.0, -1.0]]], [np.zeros(2), [0.0]])
    return NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), epsilon)


def flat_pair():
    """The scalar pair with one number per state in place of a row."""
    out = Box([-9], [9])
    return SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x[:, 0] + u[:, 0], Box([-1], [1]), Box([-1], [1]),
            output_space=out, output_map=lambda x: x[:, 0],
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.9 * x[:, 0] + 0.2 * u[:, 0], Box([-0.7], [0.7]), Box([-0.5], [0.5]),
            output_space=out,
        ),
    )  # fmt: skip


def pendulum_pair(epsilon=0.05, tau=0.01, g=9.8):
    """Sec. 5.2 of the source."""

    def target(x, u, w):
        a, b, c, d = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        return np.stack(
            [
                a + tau * b,
                b + tau * (g * np.sin(a) - np.sin(a - c) * b**2) + tau * 30 * u[:, 0],
                c + tau * d,
                d + tau * (g * np.sin(c) + np.sin(a - c) * d**2) + tau * 39 * u[:, 1],
            ],
            axis=1,
        )

    def source(x, u, w):
        a, b = x[:, 0], x[:, 1]
        return np.stack([a + tau * b, b + tau * g * np.sin(a) + tau * 9.1 * u[:, 0]], axis=1)

    r, out = 0.5 - epsilon, Box([-1, -1], [1, 1])
    return SystemPair(
        DiscreteTimeSystem(
            target, Box([-0.5] * 4, [0.5] * 4), Box([-1, -1], [1, 1]),
            output_space=out, output_map=lambda x: x[:, :2],
        ),
        DiscreteTimeSystem(source, Box([-r, -r], [r, r]), Box([-1], [1]), output_space=out),
    )  # fmt: skip


def failures(relation, count, seed=0):
    """Sampled steps from related pairs with the source staying inside: (steps, failures)."""
    p, rng = relation.pair, np.random.default_rng(seed)
    lo, hi = p.region(relation.epsilon)
    s = rng.uniform(lo, hi, (count, len(lo)))
    uh = rng.uniform(p.Uh.lo, p.Uh.hi, (count, p.mh))
    ends = rng.random(s.shape) < 0.2
    s = np.where(ends, np.where(rng.random(s.shape) < 0.5, lo, hi), s)
    z = s @ p.P.T
    y = relation.step(z, uh)
    ok = relation.related(z) & np.all((y[:, p.n :] >= p.Xh.lo) & (y[:, p.n :] <= p.Xh.hi), axis=1)
    return int(ok.sum()), int((~relation.related(y[ok])).sum())


# ------------------------------------------------------------------------------------- grids


def test_the_cover_reaches_every_point():
    lo, hi, e = [-1, 0], [1, 0.35], 0.1
    grid = np.vstack(list(box_cover(lo, hi, e, batch=7)))
    assert len(grid) == cover_size(lo, hi, e) == 20 * 4
    x = np.random.default_rng(0).uniform(lo, hi, (500, 2))
    distance = np.abs(x[:, None] - grid[None]).max(axis=2).min(axis=1)
    assert distance.max() <= e / 2 + 1e-12


def test_cover_sizes_beyond_64_bits_and_bad_boxes():
    assert cover_size([0] * 8, [1] * 8, 0.001) == 10**24
    assert cover_size([0, 0], [1, 0], 0.1) == 10
    with pytest.raises(ValueError, match="positive"):
        cover_size([0], [1], 0.0)
    with pytest.raises(ValueError, match="finite"):
        cover_size([1], [0], 0.1)


def test_printed_validity_values():
    """Secs. 5.1 and 5.2: (14) and (16) hold as printed, and L_V e / 2 < eta, so that (13) cannot
    hold at the pair where V is largest; the corrected (15) fails for the pendulum."""
    car = validity_conditions(TransferLipschitz(1.1, 0.1, 1, 1.1, 0.1, 1, 23, 8.32e-5), 2e-3, 5e-4)
    assert car["output"] == pytest.approx(0.0022, abs=5e-5) and car["output"] <= 0.016
    assert car["level"] == pytest.approx(0.023) and car["level"] < 0.3
    assert car["step"] <= 0.3
    pen = validity_conditions(
        TransferLipschitz(1.098, 0.39, 1, 1.098, 0.091, 1, 13.3, 5.17e-2), 0.015, 5e-4
    )
    assert pen["output"] <= 0.02 and pen["level"] < 0.1
    assert 0.1 < pen["step"] <= 0.2


# --------------------------------------------------------------------------- pair and relation


def test_coordinates_of_a_pair():
    p = pendulum_pair()
    z = np.random.default_rng(0).uniform(-0.4, 0.4, (50, 6))
    s = z @ p.Q.T
    np.testing.assert_allclose(s[:, :2], z[:, :2] - z[:, 4:])
    np.testing.assert_allclose(s @ p.P.T, z, atol=1e-14)
    np.testing.assert_allclose(p.error(z), np.abs(s[:, :2]).max(axis=1))
    lo, hi = p.region(0.05)
    np.testing.assert_allclose(hi, [0.05, 0.05, 0.5, 0.5, 0.45, 0.45])


def test_pairs_outside_the_scope_are_refused():
    good = scalar_pair()
    noisy = DiscreteTimeSystem(
        lambda x, u, w: x + u + w, Box([-1], [1]), Box([-1], [1]), Box([-0.1], [0.1])
    )
    with pytest.raises(ValueError, match="disturbance"):
        SystemPair(noisy, good.source)
    bent = DiscreteTimeSystem(
        lambda x, u, w: x + u, Box([-1], [1]), Box([-1], [1]),
        output_space=Box([-1], [1]), output_map=lambda x: x**2,
    )  # fmt: skip
    with pytest.raises(ValueError, match="linear"):
        SystemPair(bent, good.source)
    with pytest.raises(TypeError):
        SystemPair(good.target, "source")
    # nonlinear outputs that look linear on the diagonal of X
    for h in (
        lambda x: np.sin(x[:, :1] - x[:, 1:]),
        lambda x: x[:, :1] + (x[:, :1] - x[:, 1:]) ** 2,
    ):
        hidden = DiscreteTimeSystem(
            lambda x, u, w: 0.5 * x, Box([-1, -1], [1, 1]), Box([-1], [1]),
            output_space=Box([-9], [9]), output_map=h,
        )  # fmt: skip
        with pytest.raises(ValueError, match="linear"):
            SystemPair(hidden, good.source)
    measured = DiscreteTimeSystem(
        lambda x, u, w: x + u, Box([-1], [1]), Box([-1], [1]), measurement_noise=Box([-0.5], [0.5])
    )
    with pytest.raises(ValueError, match="measurement noise"):
        SystemPair(measured, good.source)


def test_dynamics_may_stack_their_arguments_or_return_a_flat_result():
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: np.hstack([x, u, w]).sum(axis=1), Box([-1], [1]), Box([-1], [1]),
            output_space=out,
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.9 * x[:, 0] + 0.2 * u[:, 0], Box([-0.7], [0.7]), Box([-0.5], [0.5]),
            output_space=out,
        ),
    )  # fmt: skip
    good = scalar_relation()
    r = NeuralRelation(p, good.V, good.K, 0.2)
    z, uh = np.array([[0.1, 0.0], [0.3, 0.2]]), np.array([[0.5], [-0.5]])
    np.testing.assert_allclose(r.step(z, uh), good.step(z, uh))
    assert certify_relation(NeuralRelation(flat_pair(), good.V, good.K, 0.2)).holds
    q = pendulum_pair()
    turned = DiscreteTimeSystem(
        lambda x, u, w: np.array([x[:, 0], x[:, 1]]), q.Xh, q.Uh, output_space=Box([-1, -1], [1, 1])
    )
    with pytest.raises(ValueError, match="one row per state"):
        SystemPair(q.target, turned).step(np.zeros((3, 6)), np.zeros((3, 2)), np.zeros((3, 1)))


def test_the_printed_theorem_is_false():
    """R-0114, item 2 (a): conditions (10) to (16) hold on the grid and R is empty."""
    eps, gamma, eta, e = 0.02, 0.01, 0.3, 0.05

    def V(x, xh):
        return np.minimum(1.0, 0.1 + np.abs(x - xh))

    g = np.vstack(list(box_cover([-1], [1], e)))[:, 0]
    x, xh = (a.ravel() for a in np.meshgrid(g, g))
    assert all(V(g, b).max() >= 0.5 + eta for b in g)  # (10)
    # T_d: centres of all cells with a pair within eps; the next outputs 1 and -1 are 2 apart
    near = np.abs(x - xh) <= eps + e + 1e-9
    assert np.all(V(x, xh)[near] < 0.5 - eta) and 2 >= eps - gamma  # (12); (11), (13) empty
    c = validity_conditions(TransferLipschitz(0, 0, 1, 0, 0, 1, 2, 0), e, e)
    assert c["output"] <= gamma and c["step"] <= 2 * eta and c["level"] <= eta  # (14) to (16)
    fine = np.linspace(-1, 1, 401)
    x, xh = (a.ravel() for a in np.meshgrid(fine, fine))
    assert not np.any((V(x, xh) >= 0.5) & (np.abs(x - xh) <= eps))


def test_the_interface_is_clipped_and_the_relation_needs_all_three_conditions():
    r = scalar_relation()
    assert np.abs(r.K(np.array([[9.0, -9.0, 0.5]]))).max() == 1.0
    assert r.K.concrete_inputs([0.1], [0.1], [0.5]) == pytest.approx([0.09])
    assert r.contains([0.19], [0.0]) and not r.contains([0.21], [0.0])
    assert not r.contains([0.8], [0.75])  # the source state is outside
    assert not scalar_relation(epsilon=0.1).contains([0.15], [0.0])  # outputs too far apart
    json.dumps([r.to_dict(), r.K.to_dict()])


# --------------------------------------------------------------------------------- the proofs


def test_both_proofs_accept_a_good_relation_and_agree_with_samples():
    r = scalar_relation()
    by_grid = check_on_samples(r, (1, 1, 1, 0.9, 0.2, 1), 0.01, 0.01)
    assert by_grid.holds and min(by_grid.worst) >= 0 and by_grid.example is None
    text = as_abstraction(r, by_grid, starts=([[1.0]], [0.1])).describe()
    assert "integer_programs" in text and "lipschitz_constants" in text
    by_program = certify_relation(r)
    assert by_program.holds and by_program.n_programs
    steps, bad = failures(r, 20000)
    assert steps > 1000 and bad == 0


def test_both_proofs_reject_a_relation_that_is_left():
    r = scalar_relation(rate=1.3)
    c = certify_relation(r, max_counterexamples=3)
    assert not c.holds and len(c.counterexamples) + len(c.near_misses)
    z, uh = c.counterexamples[:, :2], c.counterexamples[:, 2:]
    assert r.related(z).all() and not r.related(r.step(z, uh)).any()
    s = check_on_samples(r, (1, 1, 1, 0.9, 0.2, 1), 0.02, 0.1)
    assert not s.holds and s.n_failed and s.example is not None
    with pytest.raises(ValueError, match="not proven"):
        as_abstraction(r, c)
    with pytest.raises(ValueError, match="another relation"):
        as_abstraction(scalar_relation(), c)


def test_a_grid_too_coarse_or_too_large():
    r, L = scalar_relation(), (1, 1, 1, 0.9, 0.2, 1)
    assert not check_on_samples(r, L, 0.2, 0.05).holds  # true, but not shown on this grid
    with pytest.raises(ValueError, match="evaluations"):
        check_on_samples(r, L, 1e-6, 1e-3)
    with pytest.raises(ValueError, match="evaluations"):
        check_on_samples(r, L, 0.2, 1e-12)  # refused before the grid of inputs is built


def test_values_that_are_not_numbers_are_no_proof():
    r = scalar_relation()
    with pytest.raises(ValueError, match="finite"):
        check_on_samples(r, (1, np.nan, 1, 0.9, 0.2, 1), 0.05, 0.1)
    good = r.pair.target
    broken = DiscreteTimeSystem(
        lambda x, u, w: np.where(x > 0.3, np.nan, x + u), good.state_space, good.input_space,
        output_space=good.output_space,
    )  # fmt: skip
    r = NeuralRelation(SystemPair(broken, r.pair.source), r.V, r.K, r.epsilon)
    with pytest.raises(ValueError, match="finite"):
        check_on_samples(r, (1, 1, 1, 0.9, 0.2, 1), 0.05, 0.1)


def test_only_relu_networks_are_written_as_programs():
    r = scalar_relation()
    K = NeuralNetwork(r.K.network.weights, r.K.network.biases, activation="tanh")
    r = NeuralRelation(r.pair, r.V, InterfaceNetwork(K, r.K.lo, r.K.hi), r.epsilon)
    with pytest.raises(ValueError, match="ReLU"):
        certify_relation(r)


@pytest.mark.parametrize("size", [1.0, 5e8, 2e9, 1e12])
def test_units_of_any_size_do_not_hide_a_counterexample(size):
    """The solver drops coefficients of about 1e-9: x2 runs over [0, size] and leaves R."""
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x * np.array([[0.5, -0.5]]) + np.array([[0.0, 0.9 * size]]),
            Box([-1, 0], [1, size]), Box([-1], [1]), output_space=out,
            output_map=lambda x: x[:, :1],
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.5 * x, Box([-1], [1]), Box([-1], [1]), output_space=out
        ),
    )  # fmt: skip
    V = NeuralNetwork([[[0, 1 / size, 0]], [[-1.0]]], [[0.0], [1.2]])
    K = NeuralNetwork([np.zeros((1, 4)), [[0.0]]], [[0.0], [0.0]])
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.2)
    c = certify_relation(r, max_boxes=100)
    assert not c.holds


@pytest.mark.parametrize("unit", [1e-9, 1.0, 6016679920.8, 3e10])
def test_a_saturated_interface_in_any_unit(unit):
    """x+ = 1.5 x + 0.1 (u / B - 1) with u at its limit B: the pair (0.18, 0) leaves R. Rounding
    of the rows once made the programs infeasible for B near 1e10."""
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: 1.5 * x + 0.1 * (u * (1 / unit) - 1.0), Box([-1], [1]),
            Box([-unit], [unit]), output_space=out,
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 1.5 * x, Box([-0.5], [0.5]), Box([-1], [1]), output_space=out
        ),
    )  # fmt: skip
    k = 2.048 * unit
    K = NeuralNetwork([[[0.1 * unit, 0, 0]], [[1.0]]], [[k], [0.0]])
    r = NeuralRelation(p, scalar_relation().V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.2)
    c = certify_relation(r, max_boxes=100)
    assert not c.holds and len(c.counterexamples) + len(c.near_misses)


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1e4])
def test_a_good_relation_is_proven_in_any_unit_of_the_input(unit):
    good, out = scalar_relation(), Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x + u * (1 / unit), Box([-1], [1]), Box([-unit], [unit]),
            output_space=out,
        ),
        good.pair.source,
    )  # fmt: skip
    N = good.K.network
    K = NeuralNetwork([N.weights[0], unit * N.weights[1]], N.biases)
    assert certify_relation(
        NeuralRelation(p, good.V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.2)
    ).holds


@pytest.mark.parametrize("h", [1e-12, 1e10, 2e14, 1e15])
def test_outputs_in_any_unit(h):
    """The pair (0.18 / h, 0) leaves R; a cut-off in absolute numbers once hid the target state."""
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: 1.5 * x, Box([-1 / h], [1 / h]), Box([-1], [1]),
            output_space=out, output_map=lambda x: h * x,
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.5 * x, Box([-0.5], [0.5]), Box([-1], [1]), output_space=out
        ),
    )  # fmt: skip
    V = NeuralNetwork([[[h, -1.0], [-h, 1.0]], [[-2.0, -2.0]]], [[0.0, 0.0], [0.9]])
    K = NeuralNetwork([np.zeros((1, 3)), [[0.0]]], [[0.0], [0.0]])
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.2)
    assert not certify_relation(r, max_boxes=100).holds


def test_numbers_too_large_for_floating_point_are_no_proof():
    out = Box([-1e16], [1e16])
    a = 1e14
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x + u, Box([a - 1], [a + 1]), Box([-1], [1]), output_space=out,
            output_map=lambda x: x,
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.9 * x + 0.2 * u, Box([-0.7], [0.7]), Box([-0.5], [0.5]),
            output_space=out,
        ),
    )  # fmt: skip
    r = NeuralRelation(p, scalar_relation().V, scalar_relation().K, 2 * a)
    with pytest.raises(ValueError, match="too far from 0"):
        certify_relation(r)
    assert not certify_starts(r, [[1.0]], [a], p.Xh, p.X)


def test_dynamics_undefined_outside_the_state_set():
    """x - 0.01 / x + u on [0.1, 1]: the first box reaches x = 0, which is no state."""
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x - 0.01 / x + u, Box([0.1], [1]), Box([-1], [1]), output_space=out
        ),
        DiscreteTimeSystem(lambda x, u, w: x + 0.0 * u, Box([0.4], [0.8]), Box([-1], [1]),
                           output_space=out),
    )  # fmt: skip
    V = scalar_relation().V
    k = np.array([-0.5, 0.5, 0.0])  # e+ = e / 2 - 0.01 / x
    K = NeuralNetwork([np.vstack([k, -k]), [[1.0, -1.0]]], [np.zeros(2), [0.0]])
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.4)
    assert failures(r, 20000)[1] == 0
    assert certify_relation(r).holds


def test_an_empty_relation_is_not_proven():
    r = scalar_relation()
    V = NeuralNetwork(r.V.weights, [r.V.biases[0], np.array([-9.0])])
    empty = NeuralRelation(r.pair, V, r.K, r.epsilon)
    assert not certify_relation(empty).holds
    assert not check_on_samples(empty, (1, 1, 1, 0.9, 0.2, 1), 0.05, 0.1).holds


@pytest.mark.parametrize("slope", [0.0, 0.2])
def test_programs_carry_the_network_exactly(slope):
    rng = np.random.default_rng(1)
    net = random_network((2, 6, 5, 1), rng, slope=slope)
    lo, hi = -np.ones(2), np.ones(2)
    m = _Program()
    x = [m.var(a, b) for a, b in zip(lo, hi)]
    ((terms, const),) = m.network(net, x, lo, hi)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 401)] * 2), -1).reshape(-1, 2)
    best = net(grid).min()
    m.row(terms, -np.inf, best + 1e-6 - const)
    proven, point = m.solve(30.0)
    assert not proven and net(point[None, :2])[0, 0] <= best + 1e-5
    m.U[-1] = best - 0.02 - const
    assert m.solve(30.0) == (True, None)


def test_no_solution_is_never_claimed_of_a_program_with_one():
    # against all values of the binaries; HiGHS alone errs on about one such program in a thousand
    rng = np.random.default_rng(0)
    answers = []
    for _ in range(150):
        net = random_network((2, 4, 1), rng, slope=float(rng.choice([0.0, 0.1])))
        net.weights[-1][:] *= 10.0 ** rng.uniform(-3, 3)
        z = rng.uniform(-1, 1, (4000, 2))
        z[:9] = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), -1).reshape(-1, 2)
        low = net(z).min()
        size = np.abs(net(z)).max()
        for gap in (0.0, 1e-7, 0.5):  # the program asks for values up to low - gap
            m = _Program()
            x = [m.var(-1, 1), m.var(-1, 1)]
            ((terms, const),) = m.network(net, x, -np.ones(2), np.ones(2))
            m.row(terms, -np.inf, low - gap * size - const)
            proven, _ = m.solve(30.0)
            answers.append((gap, proven))
            assert gap or not proven
    assert any(proven for gap, proven in answers)


def test_a_relation_that_the_integer_solver_certified_wrongly():
    out = Box([-9], [9])
    p = SystemPair(
        DiscreteTimeSystem(
            lambda x, u, w: x + u + 0.062, Box([-1], [1]), Box([-1], [1]), output_space=out
        ),
        DiscreteTimeSystem(
            lambda x, u, w: 0.85 * x + 0.18 * u,
            Box([-0.5], [0.5]),
            Box([-1], [1]),
            output_space=out,
        ),
    )
    k = np.array([0.44 - 1, 0.85 - 0.44, 0.18])
    K = NeuralNetwork(
        [[k, -k, [-0.16, 0.81, 0.25]], [[1 / 1.1, -1 / 1.1, -0.032]]],
        [[0, 0, 0.74], [0.0]],
        slope=0.1,
    )
    V = NeuralNetwork(
        [[[1.0, -1.0], [-1.0, 1.0], [1.67, -1.29]], [[-3000.0, -3000.0, -15.0]]],
        [[0, 0, -0.83], [0.5 + 3000 * 0.079]],
        slope=0.1,
    )
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.1)
    z = np.array([[-0.27006089, -0.35801394]])
    y = r.step(z, np.array([[-0.96258523]]))
    assert r.related(z)[0] and abs(y[0, 1]) <= 0.5 and not r.related(y)[0]
    assert not certify_relation(r, max_boxes=100).holds


def _line(h=1.0, size=1.0, output=None, n=1):
    box = Box(-size * np.ones(n), size * np.ones(n))
    return DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x,
        box,
        Box([-1], [1]),
        output_map=output or (lambda x: h * x[:, :1]),
        output_space=Box([-1e30], [1e30]),
    )


def _all_related(p, epsilon):
    n = p.n + p.nh
    V = NeuralNetwork([np.zeros((1, n)), [[0.0]]], [[0.0], [1.0]])
    K = NeuralNetwork([np.zeros((1, n + p.mh)), [[0.0]]], [[0.0], [0.0]])
    return NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), epsilon)


def test_tolerances_do_not_depend_on_the_units():
    # starts beyond epsilon by a small part of it, in small units
    for size in (1.0, 1e-8, 1e-12):
        r = _all_related(SystemPair(_line(size=size), _line(size=size / 2)), 0.2 * size)
        assert certify_starts(r, [[1.0]], [0.2 * size], r.pair.Xh, r.pair.X)
        assert not certify_starts(r, [[1.0]], [0.2 * size * (1 + 5e-5)], r.pair.Xh, r.pair.X)
    with pytest.raises(ValueError, match="linear"):
        SystemPair(_line(output=lambda x: 1e-13 * (x + x * x)), _line(1e-13))
    for h in (1e-17, 1e16):  # the rank of H in any units
        p = SystemPair(_line(h, n=2), _line(h))
        assert certify_relation(_all_related(p, 0.2 * h)).holds


def test_outputs_far_from_zero_beside_epsilon_are_refused():
    def far(width):
        return DiscreteTimeSystem(
            lambda x, u, w: 4e8 + 0.99 * (x - 4e8),
            Box([4e8 - width], [4e8 + width]),
            Box([-1], [1]),
            output_space=Box([-1e30], [1e30]),
        )

    with pytest.raises(ValueError, match="too large for floating point beside epsilon"):
        certify_relation(_all_related(SystemPair(far(1), far(0.5)), 1e-6))


def test_related_starts():
    r = scalar_relation()
    assert certify_starts(r, [[1.0]], [0.1], r.pair.Xh, r.pair.X)
    assert not certify_starts(r, [[1.0]], [0.25], r.pair.Xh, r.pair.X)  # too far apart
    assert not certify_starts(r, [[0.5]], [0.0], r.pair.Xh, r.pair.X)
    assert not certify_starts(r, [[1.0]], [0.1], r.pair.Xh, Box([-0.1], [0.1]))
    with pytest.raises(ValueError, match="source starts"):
        certify_starts(r, [[1.0]], [0.0], Box([-2], [2]), r.pair.X)


# ------------------------------------------------------------------------- training and transfer


def test_the_pendulum_of_the_source_is_proven_at_the_start_of_training():
    r = fit_relation(pendulum_pair(), 0.05, rng=np.random.default_rng(0), rounds=0)
    c = certify_relation(r, max_boxes=60)
    assert c.holds and c.n_binary > 0
    steps, bad = failures(r, 100000)
    assert steps > 1000 and bad == 0
    p = r.pair
    assert certify_starts(r, np.vstack([np.eye(2), np.zeros((2, 2))]), np.zeros(4), p.Xh, p.X)
    text = as_abstraction(r, c).describe()
    assert "alternating_simulation" in text and "R-0114" in text and "related_starts" in text
    starts = np.vstack([np.eye(2), np.zeros((2, 2))]), np.zeros(4)
    assert "related_starts" not in as_abstraction(r, c, starts=starts).describe()
    with pytest.raises(ValueError, match="starts"):
        as_abstraction(r, c, starts=(starts[0], np.full(4, 0.4)))


def test_training_enlarges_the_relation_and_only_proofs_are_returned():
    p = scalar_pair()
    options = {"hidden_V": (4,), "hidden_K": (4,), "slow": 0.6, "fast": 0.5, "decrease": 0.2}
    start = fit_relation(p, 0.2, rng=np.random.default_rng(0), rounds=0, inner=0.5, **options)
    r, c = learn_relation(
        p, 0.2, rng=np.random.default_rng(0), attempts=2, rounds=200, inner=0.5, rate=3e-3,
        **options,
    )  # fmt: skip
    assert c.holds and c.relation is r
    assert r.share(np.random.default_rng(1)) >= start.share(np.random.default_rng(1))
    assert failures(r, 20000)[1] == 0


def test_training_continues_from_a_relation_without_changing_it():
    p = pendulum_pair()
    start = fit_relation(p, 0.05, rng=np.random.default_rng(0), rounds=0)
    before = [w.copy() for w in start.V.weights]
    again = fit_relation(p, 0.05, rng=np.random.default_rng(1), rounds=0, start=start)
    z = np.random.default_rng(2).uniform(-0.4, 0.4, (200, 6))
    np.testing.assert_allclose(again.V(z), start.V(z), atol=1e-9)
    zu = np.hstack([z, z[:, :1]])
    np.testing.assert_allclose(again.K(zu), start.K(zu), atol=1e-9)
    more = fit_relation(
        p, 0.05, rng=np.random.default_rng(1), rounds=100, start=start, examples=zu[:3]
    )
    assert not np.allclose(more.V(z), start.V(z))
    assert all(np.array_equal(a, b) for a, b in zip(before, start.V.weights))


def test_a_start_keeps_its_slope_and_its_use_of_the_source_state():
    r, rng = scalar_relation(), np.random.default_rng(0)
    W, b = r.V.weights, r.V.biases
    z = rng.uniform(-0.7, 0.7, (100, 2))
    leaky = NeuralRelation(r.pair, NeuralNetwork(W, b, slope=0.1), r.K, r.epsilon)
    again = fit_relation(r.pair, 0.2, rng=rng, rounds=0, start=leaky)
    np.testing.assert_allclose(again.V(z), leaky.V(z), atol=1e-12)
    tilted = NeuralNetwork([[[1.0, -1.0], [-1.0, 0.5]], W[1]], b)
    tilted = NeuralRelation(r.pair, tilted, r.K, r.epsilon)
    again = fit_relation(r.pair, 0.2, rng=rng, rounds=0, start=tilted)
    np.testing.assert_allclose(again.V(z), tilted.V(z), atol=1e-12)


def test_training_from_a_relation_without_pairs():
    r = scalar_relation()
    V = NeuralNetwork(r.V.weights, [r.V.biases[0], np.array([0.3])])
    empty = NeuralRelation(r.pair, V, r.K, r.epsilon)
    fitted, c = learn_relation(
        r.pair, 0.2, rng=np.random.default_rng(0), attempts=1, rounds=50, start=empty
    )
    assert isinstance(fitted, NeuralRelation) and not (c.holds and c.example is None)


def test_no_start_without_a_stabilising_input_or_enough_neurons():
    out = Box([-9], [9])
    stuck = DiscreteTimeSystem(
        lambda x, u, w: 1.0 * x + 0.0 * u, Box([-1], [1]), Box([-1], [1]), output_space=out
    )
    p = SystemPair(stuck, scalar_pair().source)
    with pytest.raises(ValueError, match="feedback"):
        fit_relation(p, 0.2, rng=np.random.default_rng(0), rounds=0)
    with pytest.raises(ValueError, match="neurons"):
        fit_relation(scalar_pair(), 0.2, rng=np.random.default_rng(0), rounds=0, hidden_V=(1,))


def test_transfer_keeps_the_error_and_reports_when_the_source_leaves():
    r = scalar_relation()
    run = transfer(r, [0.15], [0.0], lambda k, x: [0.3 * np.sin(k)], 40)
    assert run["x"].shape == (41, 1) and run["source_inside"].all()
    np.testing.assert_allclose(run["error"], 0.15 * 0.5 ** np.arange(41), atol=1e-12)
    with pytest.raises(ValueError, match="not related"):
        transfer(r, [0.5], [0.0], lambda k, x: [0.0], 5)
    with pytest.raises(ValueError, match="outside its box"):
        transfer(r, [0.1], [0.0], lambda k, x: [6.6], 5)
    away = transfer(r, [0.6], [0.6], lambda k, x: [0.5], 40)
    assert not away["source_inside"][-1] and away["source_inside"][0]


def test_dynamics_without_a_value_in_the_state_set_are_refused():
    def root(lo):
        return DiscreteTimeSystem(
            lambda x, u, w: 0.5 * x + 0.01 * np.sqrt(x),
            Box([lo], [1]),
            Box([-1], [1]),
            output_space=Box([-9], [9]),
        )

    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="no finite value"):
        certify_relation(_all_related(SystemPair(root(-0.1), _line(size=0.5)), 0.2))


def test_large_states_that_a_steep_network_cancels_are_refused():
    target = DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x, Box([-1, -1e9], [1, 1e9]), Box([-1], [1]),
        output_map=lambda x: x[:, :1], output_space=Box([-9], [9]),
    )  # fmt: skip
    p = SystemPair(target, _line())
    V = NeuralNetwork(
        [[[0, 1.0, -1e9], [0, -1.0, 1e9]], [[-3000.0, -3000.0]]], [[0, 0], [0.5 + 2e-5]]
    )
    K = NeuralNetwork([np.zeros((1, 4)), [[0.0]]], [[0.0], [0.0]])
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), 0.5)
    with pytest.raises(ValueError, match="too steep"):
        certify_relation(r)
    assert not certify_starts(r, [[1.0], [1e9]], [0.0, 0.0], p.Xh, p.X)


def test_an_interface_with_huge_weights_that_cancel_is_not_certified():
    # K is 0 up to rounding, which with weights of 1e8 is not small beside epsilon: the exact
    # next pair of some related pair is not related
    h, hh, g, eps = 0.7580342927739394, 0.5579328062353852, 1e8, 6e-9
    q = 0.6740938533225003
    kw = {"output_space": Box([-9], [9])}
    target = DiscreteTimeSystem(
        lambda x, u, w: 0.999 * x + u, Box([-3], [3]), Box([-1], [1]),
        output_map=lambda x: h * x, **kw,
    )  # fmt: skip
    source = DiscreteTimeSystem(
        lambda x, u, w: 0.999 * x, Box([-1], [1]), Box([-1], [1]), output_map=lambda x: hh * x, **kw
    )
    p = SystemPair(target, source)
    slope = 0.2 / eps
    V = NeuralNetwork([[[h, -hh], [-h, hh]], [[-slope, -slope]]], [[0, 0], [0.7]])
    first = np.array([g * h, -g * hh, 0])
    K = NeuralNetwork(
        [[first, -first, q * first, -q * first], [[1, -1, -1 / q, 1 / q]]], [[0] * 4, [0]]
    )
    r = NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), eps)
    try:
        c = certify_relation(r, max_boxes=60)
    except ValueError:  # refused for its size
        return
    assert not c.holds
