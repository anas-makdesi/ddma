"""The search for quadratic certificates and linear feedbacks (R-0308)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.benchmarks import get
from ddma.core import Box, CertificateNotProven, Ellipsoid, LinearSystem
from ddma.methods.invariant_ellipsoids import (
    largest_ellipsoid,
    output_feedback,
    settling_certificate,
    smallest_ellipsoid,
    tracking_certificate,
)

pytest.importorskip("scipy")
NONE = Box(np.zeros(0), np.zeros(0))
ONE = Box([-1.0], [1.0])


def reproduction(name):
    """A script of reproductions/ as a module."""
    folder = Path(__file__).resolve().parents[1] / "reproductions"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    return module


def whole(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def push(a=2.0, u=5.0, X=100.0, w=1.0):
    """x+ = a x + u + w."""
    return LinearSystem([[a]], [[1.0]], Box([-X], [X]), Box([-u], [u]), E=[[1.0]],
                        disturbance=Box([-w], [w]))  # fmt: skip


def runs_stay(system, found, steps=200, runs=200, seed=0):
    """Runs from the border of the set, with random and with extreme disturbances."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(runs, system.n_x))
    x *= (1 - 1e-9) / np.sqrt(np.einsum("ij,jk,ik->i", x, found.P, x))[:, None]
    W = system.disturbance.support if system.n_w else None
    for _ in range(steps):
        assert found.contains(x).all()
        u = x @ found.K.T if found.K is not None else np.zeros((runs, 0))
        assert system.n_u == 0 or (np.abs(u) <= system.input_space.hi + 1e-9).all()
        w = np.zeros((runs, 0)) if W is None else W.sample(rng, runs)
        if isinstance(W, Box):
            w[::2] = np.where(w[::2] > 0, W.hi, W.lo)
        x = system.step(x, u, w)


# ---------------------------------------------------------------------- without a disturbance


def test_settling_by_hand():
    """x+ = 0.5 x: every factor above 0.25 works, none below."""
    s = LinearSystem([[0.5]], None, whole(1), NONE)
    found = settling_certificate(s, 0.25 + 1e-6)
    assert found.certificate.decrease.kappa == pytest.approx(0.25, abs=1e-5)
    assert found.K is None and found.safe_input([0.1]).size == 0
    with pytest.raises(CertificateNotProven, match="0.25"):
        settling_certificate(s, 0.2)
    with pytest.raises(ValueError, match="disturbance"):
        settling_certificate(push())


def test_settling_with_a_gain_and_limits():
    s = LinearSystem([[1.2, 0.3], [0.0, 1.1]], [[0.0], [1.0]], Box([-5, -5], [5, 5]),
                     Box([-1], [1]))  # fmt: skip
    with pytest.raises(ValueError, match="design=True"):
        settling_certificate(s)
    found = settling_certificate(s, design=True)
    assert found.certificate.decrease.level == 1.0
    runs_stay(s, found)
    # a limit that is never reached: u = 0
    free = settling_certificate(LinearSystem([[0.5]], [[1.0]], whole(1), ONE), controller=[[0.0]])
    assert free.certificate.decrease.level == math.inf
    # the same gain given instead of searched
    again = settling_certificate(s, 0.9, found.K)
    assert np.allclose(again.P, found.P)


# -------------------------------------------------------------------------- with a disturbance


def test_smallest_interval_by_hand():
    """x+ = 0.5 x + w, |w| <= 1: [-2, 2]; X = 0.25 X / a + 1 / (1 - a) is 4 at a = 0.5."""
    s = LinearSystem([[0.5]], None, whole(1), NONE, E=[[1.0]], disturbance=ONE)
    found = smallest_ellipsoid(s)
    assert found.size == pytest.approx(4, rel=1e-5) and found.size >= 4
    assert found.alpha == pytest.approx(0.5, abs=1e-3)
    assert found.contains([1.999]) and not found.contains([2.001])
    assert found.safe_input([3.0]) is None
    assert found.to_dict()["alpha"] == found.alpha
    with pytest.raises(CertificateNotProven, match="not stable"):
        smallest_ellipsoid(LinearSystem([[1.0]], None, whole(1), NONE, E=[[1.0]], disturbance=ONE))
    with pytest.raises(ValueError, match="no disturbance"):
        smallest_ellipsoid(LinearSystem([[0.5]], None, whole(1), NONE))


def test_best_gain_by_hand():
    """x+ = 2 x + u + w: with u = -2 x the next state is w, so [-1, 1]; without a price on u."""
    s = push(u=1e6)
    found = smallest_ellipsoid(s, design=True, output=([[1.0], [0.0]], [[0.0], [1e-4]]))
    # alpha near 0 gives the set {w}: the search stops at a small positive alpha
    assert found.K[0, 0] == pytest.approx(-2, abs=1e-3)
    assert 1 < found.size < 1.2
    runs_stay(s, found, steps=30)


@pytest.mark.parametrize("ball", [True, False])
def test_random_systems_stay(ball):
    rng = np.random.default_rng(5)
    for n in (2, 4):
        A, B = rng.normal(size=(n, n)), rng.normal(size=(n, 2))
        W = Ellipsoid.ball(np.zeros(3), 0.5) if ball else Box(-np.ones(3), [1.0, 0.5, 0.2])
        s = LinearSystem(A, B, whole(n), whole(2), E=0.1 * rng.normal(size=(n, 3)), disturbance=W)
        found = smallest_ellipsoid(s, design=True)
        runs_stay(s, found, steps=60)
        assert found.certificate.slacks["decrease"] >= 0
        # no other gain near it is better for this alpha
        for _ in range(3):
            K = found.K + 0.05 * rng.normal(size=found.K.shape)
            try:
                other = smallest_ellipsoid(s, K, alpha=found.alpha)
            except CertificateNotProven:
                continue
            assert other.size >= found.size * (1 - 1e-5)


def test_units_do_not_matter():
    """The second state in other units: the same system, and it counts less in the size."""
    M = np.array([[0.9, 0.3], [-0.2, 0.8]])
    sizes = []
    for unit in (1.0, 1e-3, 1e-6):
        T = np.diag([1.0, unit])
        A = T @ M @ np.linalg.inv(T)
        out = ([[1.0, 0.0]], None)
        s = LinearSystem(A, None, whole(2), NONE, E=T, disturbance=Box([-1, -1], [1, 1]))
        sizes.append(smallest_ellipsoid(s, output=out).size)
        assert settling_certificate(LinearSystem(A, None, whole(2), NONE)).alpha < 1
    assert np.allclose(sizes, sizes[0], rtol=1e-4)


def test_a_disturbance_with_one_value_in_a_coordinate():
    s = LinearSystem([[0.5, 0.1], [0.0, 0.5]], None, Box([-5, -5], [5, 5]), NONE, E=np.eye(2),
                     disturbance=Box([-1, 0], [1, 0]))  # fmt: skip
    runs_stay(s, smallest_ellipsoid(s))
    pytest.importorskip("cvxpy")
    runs_stay(s, largest_ellipsoid(s))


def test_random_plants_and_a_model_with_one_state():
    rng, done = np.random.default_rng(4), 0
    for _ in range(15):
        A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 2))
        A *= 0.95 / np.max(np.abs(np.linalg.eigvals(A)))
        A[:, 0] = [0.875, 0, 0, 0]  # the first coordinate alone is a model
        plant = LinearSystem(A, B, whole(4), whole(2), E=0.1 * np.eye(4),
                             disturbance=Box(-np.ones(4), np.ones(4)))  # fmt: skip
        model = LinearSystem([[0.875]], [[1.0]], whole(1), ONE)
        found = tracking_certificate(plant, model, np.eye(4)[:, :1], design=True)
        done += found.certificate.rule == "matrix"
    assert done == 15


def test_fifty_states_with_five_inputs():
    n, rng = 50, np.random.default_rng(1)
    A = rng.normal(size=(n, n))
    A *= 1.05 / np.max(np.abs(np.linalg.eigvals(A)))  # unstable
    s = LinearSystem(A, rng.normal(size=(n, 5)), whole(n), whole(5), E=0.1 * np.eye(n),
                     disturbance=Ellipsoid.ball(np.zeros(n)))  # fmt: skip
    found = smallest_ellipsoid(s, design=True, alpha=0.78)
    assert found.certificate.rule == "matrix"
    runs_stay(s, found, steps=30, runs=50)


# ----------------------------------------------------------------------------- largest ellipsoid


def test_largest_interval_by_hand():
    """x+ = 2 x + u + w, |u| <= 5, |w| <= 1: no controller keeps more than [-4, 4], and u = -5/4 x
    does it."""
    pytest.importorskip("cvxpy")
    found = largest_ellipsoid(push(), design=True)
    half = 1 / math.sqrt(found.P[0, 0])
    assert half == pytest.approx(4, abs=2e-3) and half <= 4
    assert found.K[0, 0] == pytest.approx(-1.25, abs=1e-3)
    runs_stay(push(), found, steps=60)


def test_largest_ellipsoid_with_a_start_set():
    pytest.importorskip("cvxpy")
    s = LinearSystem([[1.0, 0.2], [0.0, 1.0]], [[0.02], [0.2]], Box([-1, -1], [1, 1]),
                     Box([-2], [2]), E=[[0.0], [0.02]], disturbance=ONE)  # fmt: skip
    start = Box([-0.4, -0.4], [0.4, 0.4])
    found = largest_ellipsoid(s, design=True, start=start, alpha=0.95)
    assert found.contains([[0.4, 0.4], [0.4, -0.4]]).all()
    g = found.certificate.safety(Box([-1, -1], [1, 1]), start=start)
    assert not g.assumptions
    runs_stay(s, found)
    ball = largest_ellipsoid(s, design=True, start=Ellipsoid.ball([0, 0], 0.4), alpha=0.95)
    assert ball.contains([0.0, 0.399])
    with pytest.raises(CertificateNotProven):
        largest_ellipsoid(s, design=True, start=Box([-0.99, -0.99], [0.99, 0.99]), alpha=0.95)
    with pytest.raises(ValueError, match="start"):
        largest_ellipsoid(s, design=True, start=Box([0, 0], [0.1, 0.1]), alpha=0.95)


def test_what_the_searches_refuse():
    pytest.importorskip("cvxpy")
    with pytest.raises(ValueError, match="0 must lie inside"):
        largest_ellipsoid(LinearSystem([[0.5]], None, Box([1], [2]), NONE))
    with pytest.raises(ValueError, match="bounded"):
        largest_ellipsoid(LinearSystem([[0.5]], None, whole(1), NONE))
    with pytest.raises(ValueError, match="constant"):
        largest_ellipsoid(LinearSystem([[0.5]], None, ONE, NONE, c=[1.0]))
    with pytest.raises(ValueError, match="no input"):
        largest_ellipsoid(LinearSystem([[0.5]], None, ONE, NONE), design=True)
    with pytest.raises(TypeError):
        smallest_ellipsoid("a system")


# ----------------------------------------------------------------------------------- two systems


def test_plant_and_its_copy_by_hand():
    """Plant x+ = 0.5 x + u + w, the model without w: with u = -0.5 (x - y) + v the gap is w."""
    plant, model = (
        push(0.5, np.inf, np.inf),
        LinearSystem([[0.5]], [[1.0]], whole(1), Box([-1], [1])),
    )
    kept = tracking_certificate(plant, model, [[1.0]], [[0.0]])
    assert kept.certificate.precision() == pytest.approx(2, rel=1e-5)  # e+ = 0.5 e + w
    found = tracking_certificate(plant, model, [[1.0]], design=True)
    assert 1 <= found.certificate.precision() < 1.1
    assert found.certificate.as_abstraction().relation.kind == "alternating_simulation"


def test_a_smaller_model():
    """Position and speed against the position alone: the runs of both stay close."""
    dt = 0.125
    plant = LinearSystem([[1.0, dt], [0.0, 1.0]], [[0.0], [dt]], whole(2), whole(1),
                         E=[[0.0], [0.01]], disturbance=ONE, C=[[1.0, 0.0]])  # fmt: skip
    model = LinearSystem([[1.0]], [[dt]], whole(1), Box([-0.5], [0.5]), C=[[1.0]])
    T = np.array([[1.0], [0.0]])
    found = tracking_certificate(plant, model, T, design=True)
    eps = found.certificate.precision()
    rng = np.random.default_rng(0)
    x, y, gaps = np.zeros((100, 2)), np.zeros((100, 1)), []
    F = found.certificate.problem.controller
    for _ in range(300):
        v = rng.choice([-0.5, 0.5], size=(100, 1))
        u = F.answer(np.hstack([x, y]), v)
        x = plant.step(x, u, rng.choice([-1.0, 1.0], size=(100, 1)))
        y = model.step(y, v, np.zeros((100, 0)))
        gaps.append(np.abs(x[:, :1] - y).max())
    assert 0 < max(gaps) <= eps < 1
    with pytest.raises(ValueError, match="must hold exactly"):
        tracking_certificate(plant, model, [[1.0], [1.0]], design=True)


# ------------------------------------------------------------------------------ published numbers


def test_output_feedback_against_dogadin():
    """Dogadin and Peregudin 2024, Table I: 241.2 with the printed gains."""
    script = reproduction("acc2024_dogadin")
    PRINTED = script.PRINTED
    system, C_y, D_y, output = script.plant()
    found = output_feedback(system, C_y, D_y, output)
    assert math.sqrt(found.found.size) == pytest.approx(PRINTED["optimal"], abs=0.05)
    assert script.half_widths(found) == pytest.approx(PRINTED["Fig. 2"], abs=3)
    assert found.K == pytest.approx(np.array([PRINTED["K"]]), abs=6e-4)
    assert found.L == pytest.approx(np.array(PRINTED["L"]), abs=2e-3)
    # a gain that is a little off is not better
    worse = output_feedback(system, C_y, D_y, output, K=found.K * 1.05, L=found.L)
    assert worse.found.size > found.found.size


def test_observer_refuses_limits():
    s, C_y, D_y, output = reproduction("acc2024_dogadin").plant()
    limited = LinearSystem(s.A, s.B, s.state_space, Box([-1], [1]), E=s.E,
                           disturbance=s.disturbance)  # fmt: skip
    with pytest.raises(ValueError, match="limits"):
        output_feedback(limited, C_y, D_y, output)


def test_state_feedback_against_dinh():
    """Dinh et al. 2026, (26) to (28): the size 0.30564354 with the printed gain."""
    p = reproduction("arxiv2026_dinh").PRINTED
    B = [[0.02], [0.2]]
    s = LinearSystem([[1, 0.2], [0, 1]], B, whole(2), whole(1), E=B, disturbance=ONE)
    out = ([[1, 0], [0, 0]], [[0], [0.3]])
    best = smallest_ellipsoid(s, design=True, output=out)
    assert best.size == pytest.approx(p["reference"], rel=2e-6)
    assert best.alpha == pytest.approx(p["alpha"], abs=1e-4)
    given = smallest_ellipsoid(s, [p["K"]], output=out, alpha=p["alpha hat"])
    assert given.size == pytest.approx(p["J"], rel=2e-6)
    assert np.linalg.inv(given.P) == pytest.approx(np.array(p["P"]), abs=6e-5)


def test_size_does_not_depend_on_the_last_digits(monkeypatch):
    """The matrices of Dogadin et al. 2024, disturbed as another processor would do it: the first
    ellipsoid is proven every time, and its size stays the same."""
    from ddma.methods import invariant_ellipsoids as module

    problem = reproduction("acc2024_dogadin").plant()
    exact, prove = module._lyapunov, module._prove
    tries, rng = [], np.random.default_rng(3)

    def noisy(F, Q):
        X = exact(F, Q)
        N = rng.uniform(-1e-13, 1e-13, X.shape)
        return X * (1 + 0.5 * (N + N.T))

    monkeypatch.setattr(module, "_lyapunov", noisy)
    monkeypatch.setattr(module, "_prove", lambda *a: tries.append(1) or prove(*a))
    for alpha in (0.2, 0.4, 0.4336661100387573, 0.6, 0.8):
        sizes = [output_feedback(*problem, alpha=alpha).found.size for _ in range(6)]
        assert np.ptp(sizes) < 1e-8 * sizes[0]
    assert len(tries) == 30


def test_comparison_entry():
    pytest.importorskip("cvxpy")
    run = cmp.run_method("ddma.invariant_ellipsoids.safety", get("double_integrators_ghasemi"))
    assert run.status == "ok"
    assert run.metrics["invariance_violation_rate_boundary_vertices"] == 0
    # an ellipsoid in a box of dimension 4 fills at most pi^2 / 32 = 0.308 of it
    assert 0.25 < run.metrics["safe_set_fraction"] < 0.31
