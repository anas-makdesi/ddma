"""Networks compared part by part (Lavaei, Soudjani, Zamani 2021; R-0162)."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest
from scipy.stats import chi2, kstest

import ddma
from ddma import benchmarks, core
from ddma.methods.coupling_compensator import compensated_relation, robust_bounds
from ddma.methods.lifted_network import (
    PartReduction,
    SlopeSystem,
    _norm_bound,
    failure_probability,
    network_system,
    reduce_part,
    relate_network,
)
from ddma.methods.linear_gaussian_reduction import LinearGaussianSystem

NET = benchmarks.get("gmdp_network_lavaei")


def _grid(n=60, h=0.1, r=1):
    return ddma.RectangularPartition.uniform([-n * h / 2] * r, [n * h / 2] * r, [n] * r)


def _part(cells=None, **given):
    s = NET.setup
    part = SlopeSystem(**s["part"], phi=np.sin, slope=(-1, 1))
    return reduce_part(part, s["P"], cells=cells, **{**s["small"], "K": s["K"], "L1": s["L1"],
                                                     **given})  # fmt: skip


def _random_part(rng, n=3, r=1, m=2, q=1, k=1, size=0.5):
    """A part with a smaller model that solves the matching equations by construction."""
    P, B = rng.standard_normal((n, r)), rng.standard_normal((n, m))
    A = rng.standard_normal((n, n))
    A = size * A / np.linalg.norm(A, 2)
    # A P = P A_a holds exactly after this change
    A = A - (A @ P - P @ (0.4 * np.eye(r))) @ np.linalg.pinv(P)
    F = rng.standard_normal((k, n))
    part = SlopeSystem(A, B, P @ np.eye(r) + 0.02 * rng.standard_normal((n, r)),
                       C=rng.standard_normal((1, n)), D=0.1 * P @ rng.standard_normal((r, q)),
                       E=0.1 * P @ rng.standard_normal((r, k)), F=F, phi=np.sin,
                       slope=(-1, 1))  # fmt: skip
    return part, P


# ------------------------------------------------------------------ the pieces


def test_norm_bound_is_a_bound_and_not_worse_than_the_sum():
    rng = np.random.default_rng(1)
    for shapes in ([(3, 3), (3, 1), (3, 2)], [(4, 2)], [(1, 3), (1, 1)]):
        terms = [rng.standard_normal(s) for s in shapes]
        value, weights = _norm_bound(terms)
        assert weights.sum() == pytest.approx(1)
        assert value <= sum(np.linalg.norm(T, 2) for T in terms) * (1 + 1e-12)
        z = [rng.standard_normal((20000, T.shape[1])) for T in terms]
        out = sum(v / np.linalg.norm(v, axis=1)[:, None] @ T.T for v, T in zip(z, terms))
        assert np.linalg.norm(out, axis=1).max() <= value
    # orthogonal images: the root of the sum of squares, not the sum
    value, _ = _norm_bound([np.array([[3.0], [0.0]]), np.array([[0.0], [4.0]])])
    assert value == pytest.approx(5.0, rel=1e-6)
    assert _norm_bound([np.zeros((2, 2))])[0] == 0.0


def test_failure_probability():
    assert failure_probability(0.1, 2) == pytest.approx(1 - 0.9**2)
    assert failure_probability(0.1, 2, first_pair_random=True) == pytest.approx(1 - 0.9**3)
    assert failure_probability(1.0, 0) == 0.0 and failure_probability(1.0, 1) == 1.0
    with pytest.raises(ValueError):
        failure_probability(0.1, -1)


def test_slopes():
    part = NET.setup["part"]
    with pytest.raises(ValueError, match="slope"):
        # the source gives the slopes of the sine as [0, 1]
        SlopeSystem(**part, phi=np.sin, slope=(0, 1))
    with pytest.raises(ValueError, match="phi and slope"):
        SlopeSystem(**part)
    with pytest.raises(ValueError, match="go with"):
        SlopeSystem(np.eye(2), np.eye(2), np.eye(2), phi=np.sin)


def test_matching_equations():
    p = _part()
    s, a = p.concrete, p.abstract
    assert np.allclose(s.A @ p.P, p.P @ a.A - s.B @ p.Q, atol=1e-12)
    assert np.allclose(s.D @ p.P_w, p.P @ a.D - s.B @ p.S, atol=1e-12)
    assert np.allclose(s.E, p.P @ a.E - s.B @ (p.L1 - p.L2), atol=1e-12)
    assert np.allclose(a.C, s.C @ p.P) and np.allclose(a.F, s.F @ p.P)
    # one input cannot repair three states
    one = SlopeSystem(s.A, s.B[:, :1], s.G)
    with pytest.raises(ValueError, match="A P = P A_a - B Q"):
        reduce_part(one, p.P)
    with pytest.raises(ValueError, match="independent"):
        reduce_part(s, np.ones((3, 2)))


def test_a_hidden_mismatch_is_refused():
    """A large entry does not hide a wrong small one in another row."""
    A = np.array([[0.4, 1e5], [0.0, 0.4]])
    part = SlopeSystem(A, None, np.eye(2))
    assert reduce_part(part, np.eye(2), A=A).Q.shape == (0, 2)
    with pytest.raises(ValueError, match="A P"):
        reduce_part(part, np.eye(2), A=A + [[0, 0], [0, 5e-5]])
    with pytest.raises(ValueError, match="A P"):
        reduce_part(part, np.eye(2), A=A * (1 + 5e-10))
    with pytest.raises(ValueError, match="A P"):  # in the row of the large entry
        reduce_part(part, np.eye(2), A=A + [[1e-9, 0], [0, 0]])
    # and a feedback that cancels a large entry does not hide a small one beside it
    part = SlopeSystem([[1e-4, 1e10], [0, 0]], [[1.0], [0.0]], np.eye(2))
    p = reduce_part(part, np.eye(2), A=np.zeros((2, 2)), B=np.zeros((2, 1)), K=[[0, -1e10]])
    assert p._contractions()[0][0, 0] == pytest.approx(1e-4)


def test_exact_cancellation_is_seen():
    """Zeros that come out as rounding of larger numbers count as zeros."""
    rng = np.random.default_rng(0)
    band = np.array([[1, 0.1, 0], [0, 1, 0.1], [0, 0, 1]])
    for B in (band, np.eye(3), rng.standard_normal((3, 3))):
        for _ in range(20):
            X = rng.standard_normal((3, 3))
            part = SlopeSystem(0.5 * np.eye(3), B, np.eye(3))
            p = reduce_part(part, np.eye(3), M=X @ X.T + 0.1 * np.eye(3))
            assert relate_network([p], {}, delta=0.0).delta == 0.0


def test_part_without_inputs():
    part = SlopeSystem(0.5 * np.eye(1), None, np.eye(1), D=[[0.1]])
    p = reduce_part(part, np.eye(1), cells=_grid())
    net = relate_network([p] * 2, {(0, 1): [[1.0]], (1, 0): [[1.0]]}, delta=0.0)
    assert np.allclose(net.radii, 0.05 / 0.4)
    a = net.as_abstraction([[[]], [[]]])
    report = core.check_relation(
        a, rng=np.random.default_rng(0), states=[[0.3, -0.2]], successors=200
    )
    assert report.n_moves > 0 and not report.refuted
    bent = SlopeSystem([[0.5]], None, [[1.0]], E=[[0.1]], F=[[1.0]], phi=np.sin, slope=(-1, 1))
    assert reduce_part(bent, [[1.0]]).L1.shape == (0, 1)


def test_radii_beyond_the_spectral_radius():
    """The search uses the sum of the norms; given radii are checked with the sharper bound."""
    part = SlopeSystem(np.diag([0.6, 0.0]), np.eye(2), np.eye(2), D=[[0.0], [1.0]])
    p = reduce_part(part, np.eye(2), A=np.diag([0.6, 0.0]), K=np.zeros((2, 2)),
                    cells=_grid(50, 0.2, r=2))  # fmt: skip
    wiring = {(0, 1): [[0.6, 0.0]], (1, 0): [[0.6, 0.0]]}
    with pytest.raises(ValueError, match="spectral radius"):
        relate_network([p] * 2, wiring, delta=0.0)
    assert np.all(relate_network([p] * 2, wiring, delta=0.0, radii=2.0).after <= 2.0)


@pytest.mark.parametrize("seed", range(3))
def test_chosen_smaller_model(seed):
    """Without given matrices ddma finds a smaller model that solves the equations."""
    part, P = _random_part(np.random.default_rng(seed), r=1 + seed % 2)
    p = reduce_part(part, P)
    a = p.abstract
    assert np.allclose(part.A @ P, P @ a.A - part.B @ p.Q)
    assert np.allclose(part.E, P @ a.E - part.B @ (p.L1 - p.L2))
    assert np.allclose(part.D, P @ a.D - part.B @ p.S)


def test_error_after_a_step_is_the_formula():
    """x+ - P x_a+ of the two systems, term by term."""
    rng = np.random.default_rng(3)
    p = _part()
    x, x_a, w, w_a, u_a, noise = (rng.standard_normal(n) for n in (3, 1, 1, 1, 1, 1))
    u = p.answer(x, x_a, w_a, u_a)
    s, a = p.concrete, p.abstract
    e = s.mean(x, w, u) + s.G @ noise - p.P @ (a.mean(x_a, w_a, u_a) + a.G @ noise)
    bend = s.bend(x) - s.bend(p.P @ x_a)
    want = (
        (s.A + s.B @ p.K) @ (x - p.P @ x_a)
        + (s.B @ p.L1 + s.E) @ bend
        + s.D @ (w - w_a)
        + (s.B @ p.R - p.P @ a.B) @ u_a
        + (s.G - p.P @ a.G) @ noise
    )
    assert np.allclose(e, want, atol=1e-12)


# ------------------------------------------------------------------ radii


def test_single_part_agrees_with_the_method_for_one_system():
    """One linear part on a grid with M = 1: the error of a contraction by 0.9 on cells of width
    0.1 is 0.05 / (1 - 0.9), as in `compensated_relation` without a compensator."""
    part = SlopeSystem([[0.9]], [[0.5]], [[1.0]])
    grid = _grid(200)
    p = reduce_part(part, [[1.0]], A=0.9, B=0.5, G=1.0, K=[[0.0]], cells=grid)
    net = relate_network([p], {}, delta=0.0)
    assert net.epsilon == pytest.approx(0.5, rel=1e-6) and net.delta == 0.0
    whole = core.Box([-np.inf], [np.inf])
    car = core.LinearSystem([[0.9]], [[0.5]], whole, whole, C=[[1.0]])
    other = compensated_relation(LinearGaussianSystem(car, np.eye(1)), cells=grid, M=np.eye(1),
                                 F=np.zeros((1, 1)), K=np.zeros((1, 1)), R=np.eye(1))  # fmt: skip
    assert net.epsilon == pytest.approx(other.epsilon, rel=1e-5)
    # the same finite model
    points = [-1.0, 0.0, 1.0]
    mine = net.as_abstraction([points]).abstract.stochastic_transitions()
    theirs = other.as_abstraction(np.array(points)[:, None]).abstract.stochastic_transitions()
    for pair in (0, 301, 599):
        assert np.allclose(mine.row(pair), theirs.row(pair), atol=1e-12)


def test_radii_solve_the_coupled_equations():
    """Two scalar parts: r1 = 0.5 r1 + 0.2 r2 + h/2 and r2 = 0.5 r2 + 0.4 r1 + h/2."""
    grid = _grid()
    part = SlopeSystem([[0.5]], [[1.0]], [[1.0]], D=[[1.0]])
    p = reduce_part(part, [[1.0]], K=[[0.0]], A=0.5, cells=grid)
    net = relate_network([p, p], {(0, 1): [[0.2]], (1, 0): [[0.4]]}, delta=0.0)
    want = np.linalg.solve([[0.5, -0.2], [-0.4, 0.5]], [0.05, 0.05])
    assert np.allclose(net.radii, want, rtol=1e-6)
    # a loop with gain above 1 has no radii; without the loop there are some
    with pytest.raises(ValueError, match="spectral radius"):
        relate_network([p, p], {(0, 1): [[0.7]], (1, 0): [[0.7]]}, delta=0.0)
    assert relate_network([p, p], {(0, 1): [[7.0]]}, delta=0.0).radii[0] > 1


def test_given_radii():
    p = _part(cells=_grid())
    found = relate_network([p] * 4, NET.setup["wiring"], delta=1e-3)
    given = relate_network([p] * 4, NET.setup["wiring"], delta=1e-3, radii=1.25)
    assert np.all(given.after <= 1.25) and np.all(found.after <= found.radii * (1 + 1e-8))
    with pytest.raises(ValueError, match="can grow"):
        relate_network([p] * 4, NET.setup["wiring"], delta=1e-3, radii=0.9 * found.radii)


def test_scale_of_M_does_not_matter():
    out = [
        relate_network([_part(cells=_grid(), M=c * np.eye(3))] * 4, NET.setup["wiring"]).errors
        for c in (1.0, 3e-4)
    ]
    assert np.allclose(*out, rtol=1e-5)


def test_composition():
    net = relate_network([_part()] * 4, NET.setup["wiring"], delta=[0.001, 0.002, 0.003, 0.004])
    assert net.delta == pytest.approx(1 - 0.999 * 0.998 * 0.997 * 0.996)
    assert net.epsilon == pytest.approx(np.sqrt(np.sum(net.errors**2)))


def test_refusals():
    p, g = _part(), _part(cells=_grid())
    wiring = NET.setup["wiring"]
    with pytest.raises(ValueError, match="every part or for none"):
        relate_network([p, p, g, g], wiring)
    with pytest.raises(ValueError, match="delta must be > 0"):
        relate_network([p] * 4, wiring, delta=0.0)
    with pytest.raises(ValueError, match="other part"):
        relate_network([p] * 4, {(0, 0): p.concrete.C})
    with pytest.raises(ValueError, match="max_entries"):
        relate_network([g] * 4, wiring).as_abstraction([[0.0]] * 4, form="full")
    s = p.concrete
    few = SlopeSystem(0.1 * np.eye(3), np.eye(3)[:, :1], s.G)
    q = reduce_part(few, [[1.0], [1.0], [1.0]], A=0.1, K=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="input_bound"):
        relate_network([q], {})
    q = reduce_part(few, [[1.0], [1.0], [1.0]], A=0.1, K=np.zeros((1, 3)), input_bound=0.5)
    net = relate_network([q], {})
    with pytest.raises(ValueError, match="larger than input_bound"):
        net.as_abstraction([core.Box([-1.0], [1.0])])
    net.as_abstraction([core.Box([-0.5], [0.5])])


# ------------------------------------------------------------------ the relation, by simulation


@pytest.mark.parametrize("seed", range(4))
def test_worst_steps_stay_in_the_relation(seed):
    """Pairs on the edge of the relation, noise on the edge of its ball, for a random ring."""
    rng = np.random.default_rng(seed)
    parts, pairs, delta = [], [], 0.01
    for _ in range(3):
        part, P = _random_part(rng)
        parts.append(part)
        pairs.append(reduce_part(part, P, cells=_grid(400), K=np.zeros((2, 3)), L1=np.zeros((2, 1)),
                                 A=0.4, D=np.linalg.pinv(P) @ part.D, E=np.linalg.pinv(P) @ part.E,
                                 G=1.0, input_bound=1.0))  # fmt: skip
    wiring = {(i, (i + 1) % 3): 0.3 * rng.standard_normal((1, 3)) for i in range(3)}
    net = relate_network(pairs, wiring, delta=delta)
    c = np.sqrt(chi2.isf(delta, 1))
    worst = 0.0
    for _ in range(3000):
        z = [rng.uniform(-3, 3, 1) for _ in range(3)]
        x = []
        for p, r, z_i in zip(pairs, net.radii, z):
            v = rng.standard_normal(3)
            x.append(p.P @ z_i + p._Li @ v * (r / np.linalg.norm(v)))
        w, w_a = net._signals(net.wiring, x), net._signals(net.abstract_wiring, z)
        for i, p in enumerate(pairs):
            u_a = rng.uniform(-1, 1, 1)
            noise = c * rng.choice([-1.0, 1.0], 1)
            new = p.concrete.mean(x[i], w[i], p.answer(x[i], z[i], w_a[i], u_a))
            new = new + p.concrete.G @ noise
            z_new = p.abstract.mean(z[i], w_a[i], u_a) + p.abstract.G @ noise
            z_new = z_new + rng.choice([-0.05, 0.05])
            worst = max(worst, float(p.distance(new, z_new)) / net.radii[i])
    assert 0.3 < worst <= 1.0 + 1e-9


def test_check_relation_of_the_continuous_network():
    a = relate_network([_part(K=None)] * 4, NET.setup["wiring"], delta=0.05).as_abstraction(
        [core.Box([-0.5], [0.5])] * 4
    )
    assert a.relation.precision.delta == pytest.approx(1 - 0.95**4)
    # states far from the range of P are related to nothing: start on it
    x = np.kron(np.array([0.3, -1.0, 0.5, 2.0]), np.ravel(NET.setup["P"]))
    report = core.check_relation(a, rng=np.random.default_rng(0), n=1, successors=2000,
                                 states=[x], abstract_inputs=3)  # fmt: skip
    assert report.n_moves > 0 and not report.refuted


def _small_network(cells=30, delta=1e-3):
    C = NET.setup["part"]["C"]
    pair = _part(cells=_grid(cells, 6.0 / cells))
    return relate_network([pair] * 2, {(0, 1): C, (1, 0): C}, delta=delta)


def test_finite_network():
    net = _small_network(12)
    a = net.as_abstraction([[-0.5, 0.5], [0.0]])
    model, w = a.abstract.stochastic_transitions(), a.relation.witness
    assert (model.n_states, model.n_inputs) == (145, 2)
    assert not model.enabled_mask[144].any() and w.outside == 144
    # the row is the law of the joint next cell
    rng = np.random.default_rng(0)
    q, u_a = 5 * 12 + 7, 1
    P = np.ravel(NET.setup["P"])
    x = np.concatenate([P * z for z in w.points(q)]) + 0.01
    assert w.contains(x, q)
    u = a.relation.interface.concrete_inputs(x, q, u_a)
    n, count = 4000, np.zeros(145)
    left = 0
    for _ in range(n):
        x_next = a.concrete.sample_step(rng, x, u)
        new = w.next_abstract_state(rng, x_next, x, q, u_a, u)
        count[new] += 1
        left += not w.contains(x_next, new)
    row = model.row(q * 2 + u_a)
    big = row > 0.01
    assert np.all(np.abs(count[big] / n - row[big]) < 5 * np.sqrt(row[big] / n))
    assert left / n <= net.delta + 4 * np.sqrt(net.delta / n)
    # what the mean uses is the signal of the other part's cell
    assert a.abstract.output(q).shape == (2,)
    with pytest.raises(ValueError, match="no output"):
        a.abstract.output(144)


def test_dropped_entries_go_to_the_outside():
    net = _small_network(12)
    full, cut = (net.as_abstraction([[0.0]] * 2, drop=d).abstract.model for d in (0.0, 1e-3))
    a, b = full.row(60), cut.row(60)
    assert np.all(b[:-1] <= a[:-1]) and b[-1] >= a[-1] and b.sum() == pytest.approx(1)


def test_finite_network_check_relation_and_wrong_delta():
    net = _small_network(20)
    a = net.as_abstraction([[-0.5, 0.5]] * 2)
    P = np.ravel(NET.setup["P"])
    states = [np.concatenate([P * 0.15, -P * 1.05]), np.concatenate([P * 0.5, P * 0.4])]
    ask = dict(states=states, successors=400, abstract_inputs=2)
    report = core.check_relation(a, rng=np.random.default_rng(0), **ask)
    assert report.n_moves == 1600 and not report.refuted
    # radii that are too small are refuted
    wrong = dataclasses.replace(net, radii=0.6 * net.radii)
    wrong = wrong.as_abstraction([[-0.5, 0.5]] * 2)
    assert core.check_relation(wrong, rng=np.random.default_rng(0), **ask).refuted


def test_probability_bounds_of_a_network():
    """The controller found on the finite network keeps the 6-state network safe."""
    net = _small_network(30)
    a = net.as_abstraction([[-0.5, 0.0, 0.5]] * 2)
    safe = core.Box([-0.04] * 2, [0.04] * 2)
    bounds = robust_bounds(a, 10, safe=safe, recovery=lambda x, t: np.zeros(6))
    low, high = bounds.at(np.zeros(6))
    rng = np.random.default_rng(0)
    runs = [bounds.controller.closed_loop(np.zeros(6), rng)[0] for _ in range(150)]
    share = np.mean([np.all(np.abs(a.concrete.output(x)) <= 0.04) for x in runs])
    assert 0.4 < low < share + 0.1 and share <= high + 0.1


def test_two_dimensional_smaller_model():
    """A grid in the plane for each part, with correlated concrete noise."""
    rng = np.random.default_rng(5)
    part, P = _random_part(rng, n=3, r=2, q=1)
    p = reduce_part(part, P, G=np.eye(2), cells=_grid(8, 0.8, r=2), K=np.zeros((2, 3)),
                    A=0.4 * np.eye(2), input_bound=1.0)  # fmt: skip
    net = relate_network([p], {}, delta=0.01)
    a = net.as_abstraction([[[0.0, 0.0], [0.5, 0.5]]])
    x = P @ np.array([0.5, -0.9])
    report = core.check_relation(a, rng=rng, states=[x], successors=1000)
    assert report.n_moves > 0 and not report.refuted
    with pytest.raises(ValueError, match="independent between"):
        reduce_part(part, P, G=[[1.0, 0.0], [0.5, 1.0]], cells=_grid(8, 0.8, r=2))


def test_recovered_noise_has_the_law_of_the_noise():
    """The abstract step drawn from the concrete one follows the smaller model."""
    p = _part(K=None)
    net = relate_network([p] * 2, {(0, 1): p.concrete.C, (1, 0): p.concrete.C}, delta=0.01)
    a = net.as_abstraction([core.Box([-1.0], [1.0])] * 2)
    w, rng = a.relation.witness, np.random.default_rng(2)
    x_a, u_a = np.array([0.4, -0.7]), np.array([0.1, 0.2])
    x = np.concatenate([p.P @ x_a[:1], p.P @ x_a[1:]])
    u = a.relation.interface.concrete_inputs(x, x_a, u_a)
    draws = np.array([
        w.next_abstract_state(rng, a.concrete.sample_step(rng, x, u), x, x_a, u_a, u)
        for _ in range(2000)
    ])  # fmt: skip
    signals = net._signals(net.abstract_wiring, [x_a[:1], x_a[1:]])
    for i in range(2):
        mean = p.abstract.mean(x_a[i : i + 1], signals[i], u_a[i : i + 1])
        assert kstest((draws[:, i] - mean) / p.abstract.G[0, 0], "norm").pvalue > 1e-3
    assert abs(np.corrcoef(draws.T)[0, 1]) < 0.1


def test_network_system_is_the_wired_parts():
    part = _part().concrete
    system, net = network_system([part] * 4, NET.setup["wiring"])
    rng = np.random.default_rng(0)
    x, u, noise = rng.standard_normal(12), rng.standard_normal(12), rng.standard_normal(4)
    C = part.C
    source = {i: j for i, j in NET.setup["wiring"]}
    parts = x.reshape(4, 3)
    want = np.concatenate([
        part.mean(parts[i], C @ parts[source[i]], u[3 * i : 3 * i + 3]) + part.G @ noise[i : i + 1]
        for i in range(4)
    ])  # fmt: skip
    assert np.allclose(net.system.step(x, u) + np.kron(np.eye(4), part.G) @ noise, want)
    assert np.allclose(NET.system.output(x), np.ravel(parts @ C.T))
    # the benchmark is the same system
    assert np.allclose(NET.system.noise_form.nominal(x[None], u[None], np.zeros((1, 0))),
                       net.system.step(x, u))  # fmt: skip
    assert system.n_x == 12


def test_records():
    net = _small_network(6)
    a = net.as_abstraction([[0.0]] * 2)
    assert isinstance(net.pairs[0], PartReduction)
    assert a.relation.witness.to_dict()["shape"] == [6, 6]
    assert set(a.relation.interface.to_dict()["parts"][0]) == {"K", "Q", "R", "S", "L1", "L2"}
    assert list(itertools.chain(*a.guarantees[0].results)) and "R-0162" in a.guarantees[0].results
