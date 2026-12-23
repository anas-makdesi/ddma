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
    by_program = certify_relation(r)
    assert by_program.holds and by_program.n_programs
    steps, bad = failures(r, 20000)
    assert steps > 1000 and bad == 0


def test_both_proofs_reject_a_relation_that_is_left():
    r = scalar_relation(rate=1.3)
    c = certify_relation(r, max_counterexamples=3)
    assert not c.holds and len(c.counterexamples)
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
    status, point, value = m.solve(terms, 30.0)
    assert status == "optimal"
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 401)] * 2), -1).reshape(-1, 2)
    best = net(grid).min()
    assert value + const <= best + 1e-6
    assert value + const == pytest.approx(net(point[None, :2])[0, 0], abs=1e-5)
    assert value + const == pytest.approx(best, abs=0.02)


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
    assert "alternating_simulation" in text and "R-0114" in text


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
    away = transfer(r, [0.6], [0.6], lambda k, x: [0.5], 40)
    assert not away["source_inside"][-1] and away["source_inside"][0]
