"""Hierarchical control through a monotone embedding (Makdesi, Zamani, Jafarpour, CDC 2026)."""

import importlib.util
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import ddma.comparison as comparison
from ddma import benchmarks
from ddma.core import Box, LinearSystem
from ddma.methods import monotone_barrier as mb
from ddma.methods import monotone_hierarchy as mh
from ddma.methods import monotone_hierarchy_recipe as recipe

pytest.importorskip("scipy")
FOLDER = Path(__file__).parents[1] / "reproductions"
ENTRY = benchmarks.get("thermal_two_zone")
CORNERS = np.array(list(product([-1.0, 1.0], repeat=2)))


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(FOLDER))
    try:
        spec = importlib.util.spec_from_file_location("cdc2026", FOLDER / "cdc2026_makdesi.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(FOLDER))
    return module


@pytest.fixture(scope="module")
def certified(script):
    """The stored network of the two rooms, checked again (the finite check of the paper)."""
    return script.stored(script.two_rooms())


def one_state(offset=0.0, a=0.8):
    """x+ = a x + 0.5 u + w + offset, |w| <= 0.05."""
    unit = Box([-1.0], [1.0])
    W = Box([-0.05], [0.05])
    return LinearSystem([[a]], [[0.5]], unit, unit, E=[[1.0]], disturbance=W, c=[offset])


def one_state_model(offset=0.0, a=0.8):
    s = one_state(offset, a)
    return mh.HierarchicalModel(s, Box([-1.0], [1.0]), mh.track(s, [[-1.5]], [[10.0]]))


# ------------------------------------------------------------------------ embedding, tracking


def test_embedding_is_monotone_and_contains_the_concrete_step():
    rng = np.random.default_rng(0)
    A, B, E = rng.normal(size=(3, 3)), rng.normal(size=(3, 2)), rng.normal(size=(3, 1))
    lo, hi, c = np.array([-0.3]), np.array([0.7]), np.array([0.1, -0.2, 0.3])
    X, U = Box([-9.0] * 3, [9.0] * 3), Box([-1.0, -1.0], [1.0, 1.0])
    e = mh.embed(LinearSystem(A, B, X, U, E=E, disturbance=Box(lo, hi), c=c))
    assert min(e.A.min(), e.B.min(), e.E.min()) >= 0
    for _ in range(50):
        a, r = rng.normal(size=3), rng.uniform(0, 1, 3)
        v, q = rng.normal(size=2), rng.uniform(0, 1, 2)
        up = e.A @ np.r_[a + r, r - a] + e.B @ np.r_[v + q, q - v] + e.E @ np.r_[hi, -lo] + e.c
        x = a + r * rng.choice([-1, 1], 3)
        u = v + q * rng.choice([-1, 1], 2)
        after = A @ x + B @ u + E @ rng.uniform(lo, hi) + c
        assert np.all(after <= up[:3] + 1e-12) and np.all(-after <= up[3:] + 1e-12)
    # the output of the abstract system is the midpoint of the interval
    np.testing.assert_allclose(e.C @ np.r_[a + r, r - a], a)


def test_embedding_by_hand():
    """x+ = -0.5 x + u + w, |w| <= 0.1, from [0, 1] with u in [0.2, 0.3]: [-0.4, 0.4]."""
    unit = Box([-1.0], [1.0])
    s = LinearSystem([[-0.5]], [[1.0]], unit, unit, E=[[1.0]], disturbance=Box([-0.1], [0.1]))
    e = mh.embed(s)
    up = e.A @ [1.0, 0.0] + e.B @ [0.3, -0.2] + e.E @ e.disturbance.support.hi
    np.testing.assert_allclose(up, [0.4, 0.4])


def test_printed_margins(script):
    m, printed = script.two_rooms(), ENTRY.reported
    t, C, U = m.tracking, m.tight_safe, m.tight_inputs
    for value, key in (
        (t.rate, "alpha"),
        (t.radius, "gamma_bar_w"),
        (t.state_margin, "delta"),
        (t.input_margin, "eta"),
        (np.stack([C.lo, C.hi], axis=1), "C_gamma"),
        (np.stack([U.lo, U.hi], axis=1), "U_eta"),
        (np.prod(C.hi - C.lo), "area_C_gamma"),
    ):
        np.testing.assert_allclose(value, printed[key], atol=6e-4, err_msg=key)


def test_tracking_distance_stays_below_the_radius(script):
    m = script.two_rooms()
    s, t, rng = m.concrete, m.tracking, np.random.default_rng(1)
    z, e = rng.normal(size=(2, 500, 2))
    e *= t.radius / t.distance(e, 0 * e)[:, None]
    v = rng.uniform(-1, 1, (500, 2))
    after = m.step(np.hstack([z + 0.3, 0.3 - z]), mh.lift(v))
    centre = 0.5 * (after[:, :2] - after[:, 2:])
    u = v + e @ t.K.T
    ends = ((z + e) @ s.A.T + u @ s.B.T + w @ s.E.T for w in 0.4 * CORNERS)
    assert max(t.distance(x, centre).max() for x in ends) <= t.radius * (1 + 1e-12)
    # the margins (18) and (20) are the half-widths of the ellipsoid
    assert np.all(np.abs(e) <= t.state_margin + 1e-12)
    assert np.all(np.abs(e @ t.K.T) <= t.input_margin + 1e-12)
    d = t.decrease()
    assert d.kappa == 1 - t.rate and d.c == t.disturbance_gain


def test_track_refuses_wrong_input():
    s, K = ENTRY.system, np.diag([-3.0, -2.0])
    with pytest.raises(ValueError, match="Schur"):
        mh.track(s, 20 * np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="misses"):
        mh.track(s, K, 10 * np.eye(2), M=np.eye(2))
    with pytest.raises(ValueError, match="nothing is left"):
        mh.HierarchicalModel(s, Box([-0.1] * 2, [0.1] * 2), mh.track(s, K, 10 * np.eye(2)))
    noisy = replace(one_state(), measurement_noise=Box([-0.3], [0.3]))
    with pytest.raises(ValueError, match="exact state"):
        mh.track(noisy, [[-1.5]], [[10.0]])


def test_parts_that_do_not_belong_together_are_refused(certified):
    s, other = one_state(), one_state()
    t = mh.track(s, [[-1.5]], [[10.0]])
    with pytest.raises(ValueError, match="another system"):
        mh.HierarchicalModel(other, s.input_space, t)
    c = certified
    with pytest.raises(ValueError, match="another barrier"):
        mb.CertifiedBarrier(replace(c.barrier), c.model, c.inputs, c.check)


def test_a_certificate_cannot_be_changed_afterwards(certified):
    c = certified
    with pytest.raises(ValueError, match="other inputs"):
        mb.CertifiedBarrier(c.barrier, c.model, 5 * c.inputs, c.check)
    for part in (c.inputs, c.barrier.network.biases[0], c.model.tracking.K):
        with pytest.raises(ValueError, match="read-only"):
            part += 1.0
    K = np.diag([-3.0, -2.0])
    t = mh.track(ENTRY.system, K, 10 * np.eye(2))
    K *= 5
    np.testing.assert_array_equal(t.K, np.diag([-3.0, -2.0]))


def test_values_that_are_not_numbers_are_refused(certified):
    c = certified
    with pytest.raises(ValueError, match="tightened input"):
        mb.certify(c.barrier, c.model, np.vstack([c.inputs, np.full((1, 4), np.nan)]))
    with pytest.raises(ValueError, match="finite"):
        mb.certify(replace(c.barrier, shift=np.nan), c.model, c.inputs)


def test_an_output_map_is_refused():
    s = replace(one_state(), output_map=lambda x: 100 * x)
    with pytest.raises(ValueError, match="map of its own"):
        mh.track(s, [[-1.5]], [[10.0]])


def test_start_without_a_disturbance():
    """The radius is 0, so the midpoint has to be the state, up to rounding."""
    unit = Box([-1.0], [1.0])
    s = LinearSystem([[0.8]], [[0.5]], unit, unit)
    m = mh.HierarchicalModel(s, unit, mh.track(s, [[-1.5]], [[10.0]]))
    assert m.tracking.radius == 0
    barrier = hand_barrier(0.8, 0.4)
    inputs = mb.input_cells(m)
    controller = mb.HierarchicalController(
        mb.CertifiedBarrier(barrier, m, inputs, mb.certify(barrier, m, inputs, smallest=1e-3))
    )
    assert 0.5 * (0.3 - 0.1) != 0.1
    controller.start([0.1], [0.3, 0.1])
    with pytest.raises(ValueError, match="too far"):
        controller.start([0.1 + 1e-9], [0.3, 0.1])


def test_record_of_the_relation(certified):
    record = certified.model.as_abstraction()
    assert record.relation.kind == "simulation_function" and record.relation.left == "abstract"
    assert record.relation.precision.epsilon == certified.model.tracking.radius
    assert certified.guarantee.status == "published"
    x = np.array([0.3, -0.2])
    assert record.relation.witness.contains(x, mh.lift(x))
    assert not record.relation.witness.contains(x + 0.5, mh.lift(x))


# ------------------------------------------------------------------------ network and barrier


def test_network_is_monotone_and_its_gradients_are_right():
    rng, sizes = np.random.default_rng(0), (4, 9, 9, 1)
    net = mb.MonotoneNetwork(
        [rng.uniform(0, 1, (b, a)) for a, b in zip(sizes[:-1], sizes[1:])],
        [rng.normal(size=b) for b in sizes[1:]],
    )
    z = rng.normal(size=(200, 4))
    assert np.all(net(z + rng.uniform(0, 1, z.shape)) >= net(z))
    g = rng.normal(size=200)
    grads = net._gradients(net._forward(z)[1], g)
    params = [p for pair in zip(net.weights, net.biases) for p in pair]
    for p, d in zip(params, grads):
        k = np.unravel_index(rng.integers(p.size), p.shape)
        old, ends = p[k], []
        for h in (1e-6, -1e-6):
            p[k] = old + h
            ends.append(g @ net(z))
        p[k] = old
        slope = (ends[0] - ends[1]) / 2e-6
        assert abs(slope - d.reshape(p.shape)[k]) < 1e-4 * (1 + abs(d).max())
    with pytest.raises(ValueError, match="negative"):
        mb.MonotoneNetwork([-np.eye(2), np.ones((1, 2))], [np.zeros(2), np.zeros(1)])


def test_labels_against_the_exact_value_for_one_state():
    # every |x| up to the corner can be kept: the next upper end is 0.8 x + 0.5 u + 0.05
    m = one_state_model()
    c = m.corner[0]
    v = mb.safety_values(mh.lift(np.array([[0.0], [c], [c + 0.1]])), m, steps=12)
    assert v[0] < 0 and abs(v[1]) < 1e-7 and v[2] > 0.09


def hand_barrier(r, s):
    """x_1 + x_2 + 4 max(x_1 - s, 0) + 4 max(x_2 - s, 0) - r, for x_1 and x_2 below 2."""
    first = np.vstack([np.eye(2), [[0, 0]] * 4])
    # convex units are max(y, 0): x_1 - s and x_2 - s; two concave ones carry x_1, x_2 below 2
    W = np.zeros((6, 2))
    W[0], W[1], W[2], W[3] = first[0], first[1], first[0], first[1]
    b = np.array([-s, -s, -2.0, -2.0, 0, 0])
    return mb.MonotoneBarrier(mb.MonotoneNetwork([W, [[4, 4, 1, 1, 0, 0]]], [b, [4.0 - r]]))


def test_check_with_a_barrier_known_by_hand():
    """B(x) = x_1 + x_2 + 4 max(x_1 - s, 0) + 4 max(x_2 - s, 0) - r for one state.

    For x+ = 0.8 x + 0.5 u + w, |w| <= 0.05 the width x_1 + x_2 goes to 0.8 times itself plus 0.1
    (0.5 is where it stays), so r = 0.8 can be kept and r = 0.4 cannot."""
    m = one_state_model()
    c = float(m.corner[0])

    x = np.array([[0.3, 0.1], [c, -0.2]])
    by_hand = x.sum(axis=1) + 4 * np.maximum(x - 0.4, 0).sum(axis=1) - 0.8
    np.testing.assert_allclose(hand_barrier(0.8, 0.4)(x), by_hand)
    inputs = mb.input_cells(m, 5)
    good = mb.certify(hand_barrier(0.8, 0.4), m, inputs, smallest=1e-3)
    assert good.holds and good.boxes > 0
    # widths up to 0.4 grow: 0.8 * 0.4 + 0.1 = 0.42
    assert not mb.certify(hand_barrier(0.4, 0.4), m, inputs, smallest=1e-3).holds
    # a set that reaches past the tightened box is refused although it could be kept
    past = mb.certify(hand_barrier(1.6, 0.9), m, inputs, smallest=1e-3)
    assert not past.holds and np.any(past.failed > m.corner)


def test_learn_and_control_one_state():
    m = one_state_model(offset=0.02)
    c = mb.learn_barrier(m, hidden=(12, 12), samples=500, rounds=1200, refine_rounds=600)
    x = np.linspace(-1, 1, 2001)[:, None]
    ends = x[c.contains(x)][[0, -1], 0]
    assert ends[1] - ends[0] > 0.7 * float(m.tight_safe.hi[0] - m.tight_safe.lo[0])
    x, rng = np.array([ends[1]]), np.random.default_rng(0)
    controller = mb.HierarchicalController(c)
    with pytest.raises(RuntimeError, match="start first"):
        controller.act(x)
    controller.start(x)
    for _ in range(100):
        u = controller.act(x)
        assert abs(u[0]) <= 1
        x = 0.8 * x + 0.5 * u + rng.choice([-0.05, 0.05]) + 0.02
        assert abs(x[0]) <= 1
    with pytest.raises(ValueError, match="not in the certified set"):
        controller.start([1.2])
    with pytest.raises(ValueError, match="too far"):
        controller.start([1.0], mh.lift([-0.5]))


def test_no_barrier_is_claimed_when_none_is_found():
    """With K = 0 the margins of the two rooms are so large that no state can be kept."""
    s = ENTRY.system
    m = mh.HierarchicalModel(
        s, Box([-1, -1], [1, 1]), mh.track(s, np.zeros((2, 2)), 10 * np.eye(2))
    )
    with pytest.raises(RuntimeError, match="no training state"):
        mb.learn_barrier(m, samples=200)


# ------------------------------------------------------------------------ the two rooms


def test_stored_certificate(certified):
    assert certified.check.holds
    area = certified.area(1000)
    assert 2.5 < area < ENTRY.reported["area_C_gamma"]


def test_conditions_at_random_states(certified):
    """(21) and (23) at random abstract states of S, without the boxes of the check."""
    c = certified
    z = mb._training_states(c.model, 40_000, np.random.default_rng(5))
    z = z[c.barrier(z) <= 0]
    assert len(z) > 5000
    assert np.all(z <= c.model.corner)
    assert mb._best(c.barrier, c.model, z, c.inputs)[0].max() <= 0


def test_check_fails_for_a_set_that_cannot_be_kept(certified):
    c = certified
    larger = replace(c.barrier, shift=c.barrier.shift - 0.1)
    check = mb.certify(larger, c.model, c.inputs, smallest=0.05, max_boxes=50_000)
    assert not check.holds and len(check.failed)
    with pytest.raises(ValueError, match="did not succeed"):
        mb.CertifiedBarrier(check.barrier, c.model, c.inputs, check)
    with pytest.raises(ValueError, match="tightened input"):
        mb.certify(c.barrier, c.model, 3 * c.inputs)


def test_input_cells(certified):
    """Every input interval of a certified cell keeps the abstract state in S (24)."""
    c, rng = certified, np.random.default_rng(6)
    cells = mb.input_cells(c.model, 6, size=0.1)
    lo, hi = -cells[:, 2:], cells[:, :2]
    U = c.model.tight_inputs
    np.testing.assert_allclose(lo.min(axis=0), U.lo)
    np.testing.assert_allclose(hi.max(axis=0), U.hi)
    x_hat = mh.lift(np.array([0.3, -0.2]))
    good = cells[c.safe_cells(x_hat, cells)]
    assert len(good)
    for b in good[:10]:
        u = np.sort(rng.uniform(-b[2:], b[:2], (2, 2)), axis=0)
        assert c.barrier(c.model.step(x_hat[None], np.r_[u[1], -u[0]][None]))[0] <= 0


def test_closed_loop_from_the_edge(certified, script):
    c = certified
    z = c.model.tight_safe.sample(np.random.default_rng(7), 4000)
    inside = z[c.contains(z)]
    edge = inside[np.argsort(-c.barrier(mh.lift(inside)))[:20]]
    x, u = script.runs(c, edge, 60)
    assert np.abs(x).max() <= 1 and np.abs(u).max() <= 1
    assert c.safe_input([0.9, 0.0]) is None


def test_recipe(certified, monkeypatch):
    """The harness runs the method; the training is replaced by the stored network."""
    seen = {}

    def ready(model, **options):
        seen.update(options)
        return certified

    monkeypatch.setattr(recipe, "learn_barrier", ready)
    options = {"gain": ENTRY.setup["interface_gain_K"], "barrier": {"samples": 10}}
    budget = comparison.Budget(n_data=100, cells=10, n_test=5000, seed=0, options=options)
    name = "ddma.monotone_hierarchy.barrier"
    (out,) = comparison.compare(["thermal_two_zone"], methods=[name], budgets=budget).runs
    assert out.status == "ok", out.message
    assert out.record.full and out.record.relations and out.record.methods
    assert 0.6 < out.metrics["safe_set_fraction"] < 0.68 and seen["samples"] == 10
    for key in (
        "invariance_violation_rate_vertices",
        "invariance_violation_rate_boundary_vertices",
    ):
        assert out.metrics[key] == 0


def test_recipe_refuses_other_entries():
    assert recipe._applies(ENTRY) is None
    assert "linear" in recipe._applies(benchmarks.get("acc3d_tac"))
    assert "at most 3" in recipe._applies(benchmarks.get("double_integrators_ghasemi"))
    name = "ddma.monotone_hierarchy.barrier"
    quick = comparison.Budget(n_data=10, cells=5, n_test=10, seed=0)
    (out,) = comparison.compare(["thermal_two_zone"], methods=[name], budgets=quick).runs
    assert out.status == "not_applicable" and "minutes" in out.message
    # no model with this gain: reported by the run itself, since the gain is an option
    budget = comparison.Budget(
        n_data=10, cells=5, n_test=10, seed=0, options={"gain": 20 * np.eye(2), "barrier": {}}
    )
    (out,) = comparison.compare(["thermal_two_zone"], methods=[name], budgets=budget).runs
    assert out.status == "not_applicable" and "no hierarchical model" in out.message
    K = recipe.feedback_gain(ENTRY.system.A, ENTRY.system.B)
    assert np.abs(np.linalg.eigvals(ENTRY.system.A + ENTRY.system.B @ K)).max() < 1
