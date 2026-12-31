"""Reissig and Rungger 2019, Secs. VIII-B and VIII-C (reproductions/tac2019_reissig_examples.py)
on coarse grids: the exact chauffeur step, Algorithm 1 against reach_avoid, and the proven
bounds against closed loops."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core.system.statespace import rk4_step


@pytest.fixture(scope="module")
def rr():
    root = Path(__file__).resolve().parents[1] / "reproductions"
    sys.path.insert(0, str(root))
    try:
        yield importlib.import_module("tac2019_reissig_examples")
    finally:
        sys.path.remove(str(root))


def test_chauffeur_step_is_the_exact_solution(rr):
    def rhs(x, u, w):
        return np.stack([-x[:, 1] * u[:, 0] + w[:, 0], x[:, 0] * u[:, 0] - 1 + w[:, 1]], 1)

    rng = np.random.default_rng(1)
    x = rng.uniform(-5, 5, (40, 2))
    u = rng.uniform(-1, 1, (40, 1))
    u[:5] = 0.0
    w = rng.uniform(-0.3, 0.3, (40, 2))
    ref = rk4_step(rhs, x, u, w, rr.C_TAU, 200)
    np.testing.assert_allclose(rr.chauffeur_step(x, u, w), ref, atol=1e-10)
    np.testing.assert_allclose(rr.chauffeur_step(x, u), rk4_step(rhs, x, u, 0 * w, rr.C_TAU, 200),
                               atol=1e-10)  # fmt: skip


def test_chauffeur_algorithm_1_equals_reach_avoid_and_bounds_hold(rr):
    A, v_opt, _, _ = rr.chauffeur((0.1, 0.1), 0.5, 0.9, "optimal")
    _, v_reach, C, _ = rr.chauffeur((0.1, 0.1), 0.5, 0.9, "reach")
    fin = np.isfinite(v_opt)
    assert fin.any() and np.array_equal(fin, np.isfinite(v_reach))
    np.testing.assert_allclose(v_opt[fin], v_reach[fin])
    # target cells lie inside the disc
    lo, hi = A.X.cell_boxes(np.flatnonzero(v_reach == 0))
    assert np.all(np.maximum(lo**2, hi**2).sum(1) < 0.9)
    assert rr.simulate_chauffeur(A, v_reach, C, 0.9, np.random.default_rng(0), n=30) == 0


def test_pendulum_bound_holds_in_closed_loop(rr):
    A, C, _ = rr.pendulum((0.12, 0.12), 0.4)
    x0 = np.array([np.pi, 0.0])
    bound = float(C.cost_bound(x0[None])[0])
    assert np.isfinite(bound)
    assert rr.simulate_pendulum(A, C, x0, np.random.default_rng(0), runs=6) <= bound
    # stopping cells lie in the target ellipse
    corners = rr._corners(A)
    stop = np.flatnonzero(C.stop)
    assert all(rr.in_ellipse(c[stop]).all() for c in corners)
    assert C.guarantee is not None
