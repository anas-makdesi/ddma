"""ddma.symbolic: growth bound of Reissig, Weber, Rungger 2017 (Thm. VIII.5) and the grid
abstraction of Def. VIII.3 / Thm. VIII.4."""

import numpy as np
import pytest

from ddma import reach_avoid
from ddma.benchmarks import vehicle_maze as vm
from ddma.core import Box, Relation
from ddma.methods.symbolic import (
    GridAbstraction,
    LipschitzGrowthBound,
    build_abstraction,
    flow_bound_growth,
    grid_partition,
    lipschitz_matrix,
)


def _rk4_radius(L, w, r0, tau, steps=2000):
    """rho' = L rho + w integrated by RK4 (how SCOTS v0.2 evaluates this growth bound)."""
    h = tau / steps
    r = np.array(r0, float)
    for _ in range(steps):
        k1 = L @ r + w
        k2 = L @ (r + h / 2 * k1) + w
        k3 = L @ (r + h / 2 * k2) + w
        k4 = L @ (r + h * k3) + w
        r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return r


def _aircraft_L(u):
    # L(u) of the SCOTS v0.2 aircraft example (reproductions/tac2017_reissig_aircraft.py)
    c = 1.25 + 4.2 * u[1]
    return np.array(
        [
            [-0.00191867 * (2.7 + 3.08 * c * c), 9.81, 0.0],
            [0.002933 + 0.004802 * u[1], 0.003623, 0.0],
            [0.07483, 83.22, 0.0],
        ]
    )


def test_lipschitz_matrix_from_jacobian_bounds():
    A_lo = np.array([[-2.0, -3.0], [0.5, -1.0]])
    A_hi = np.array([[-1.0, 1.0], [2.0, 4.0]])
    L = lipschitz_matrix(A_lo, A_hi)
    # diagonal: the upper bound (may be negative); off-diagonal: the largest modulus
    np.testing.assert_array_equal(L, [[-1.0, 3.0], [2.0, 4.0]])
    with pytest.raises(ValueError):
        lipschitz_matrix(A_hi, A_lo)
    with pytest.raises(ValueError):
        lipschitz_matrix(np.zeros((2, 3)), np.zeros((2, 3)))


def test_growth_bound_closed_form_vehicle():
    """Nilpotent L of Sec. IX-A: beta = (I + L tau) r + (tau I + tau^2/2 L) w, the formula
    the comparison's vehicle knowledge used before (and the reproduction's r + r3 L13 tau)."""
    tau, w = 0.3, np.array([0.01, 0.02, 0.005])
    u = np.array([0.7, -0.4])
    lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
    L = np.array([[0, 0, lu], [0, 0, lu], [0, 0, 0.0]])
    beta = LipschitzGrowthBound(lambda v: L, tau, w)
    r = np.array([0.1, 0.1, np.pi / 35])
    expected = (np.eye(3) + L * tau) @ r + (tau * np.eye(3) + tau**2 / 2 * L) @ w
    np.testing.assert_allclose(beta(r, u), expected, rtol=2e-9)
    assert np.all(beta(r, u) >= expected)  # rounded outward


def test_growth_bound_matches_scots_integration_and_scipy():
    """The matrix exponential equals SCOTS's way (RK4 of rho' = L rho + w) on the aircraft
    L(u) of Sec. IX-B, and scipy's expm."""
    expm = pytest.importorskip("scipy.linalg").expm
    w = np.array([0.108, 0.002, 0.0])
    beta = LipschitzGrowthBound(_aircraft_L, 0.25, w)
    r0 = np.array([25 / 420 + 0.0125, 1.5 / 210 * np.pi / 180 + 0.0025 * np.pi / 180, 56 / 420])
    for u2 in np.linspace(0, 8 * np.pi / 180, 4):
        u = np.array([32000.0, u2])
        ref = _rk4_radius(_aircraft_L(u), w, r0, 0.25)
        np.testing.assert_allclose(beta(r0, u), ref, rtol=1e-8)
        Phi, psi = beta.matrices(u)
        np.testing.assert_allclose(Phi, expm(_aircraft_L(u) * 0.25), rtol=1e-12, atol=1e-14)


def test_growth_bound_checks_and_monotonicity():
    with pytest.raises(ValueError, match="off-diagonal"):
        LipschitzGrowthBound([[0.0, -1.0], [0.0, 0.0]], 0.1)
    with pytest.raises(ValueError):
        LipschitzGrowthBound(np.eye(2), 0.0)
    with pytest.raises(ValueError):
        LipschitzGrowthBound(np.eye(2), 0.1, [0.1, -0.1])
    with pytest.raises(ValueError):
        LipschitzGrowthBound(np.eye(2), 0.1, [0.1])
    beta = LipschitzGrowthBound(lambda u: np.array([[-1.0, 2.0], [0.5, 0.3]]), 0.4, [0.1, 0.0])
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = rng.uniform(0, 1, 2)
        assert np.all(beta(r + rng.uniform(0, 1, 2), [0.0]) >= beta(r, [0.0]))  # Def. VIII.2 (i)
    with pytest.raises(ValueError):
        beta([-1.0, 0.0], [0.0])
    bad = LipschitzGrowthBound(lambda u: np.array([[0.0, -1.0], [0.0, 0.0]]), 0.1)
    with pytest.raises(ValueError, match="off-diagonal"):
        bad([0.1, 0.1], [0.0])
    a = beta.assumption()
    assert a.name == "lipschitz_matrix" and a.certified and a.source.key == "reissig2017feedback"
    assert not LipschitzGrowthBound(np.eye(1), 1.0, certified=False).assumption().certified


def _linear_flow(A, tau, x, w):
    """Exact solution of dx/dt = A x + w (w constant) at time tau."""
    expm = pytest.importorskip("scipy.linalg").expm
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n], M[:n, n:] = A, np.eye(n)
    E = expm(M * tau)
    return x @ E[:n, :n].T + w @ E[:n, n:].T


def test_growth_bound_is_sound_linear():
    """Def. VIII.2 (ii) on dx/dt = A x + w with L from the exact Jacobian A: random states
    in a box around p and random constant disturbances in W."""
    A = np.array([[-0.8, 0.6, 0.0], [-0.3, 0.2, 0.4], [0.1, 0.0, -1.5]])
    w_bar = np.array([0.05, 0.0, 0.02])
    tau = 0.5
    beta = LipschitzGrowthBound(lipschitz_matrix(A, A), tau, w_bar)
    rng = np.random.default_rng(2)
    p = np.array([0.3, -0.2, 1.0])
    r = np.array([0.1, 0.05, 0.2])
    x = p + rng.uniform(-1, 1, (4000, 3)) * r
    w = rng.uniform(-1, 1, (4000, 3)) * w_bar
    gap = np.abs(_linear_flow(A, tau, x, w) - _linear_flow(A, tau, p[None], np.zeros((1, 3))))
    assert np.all(gap <= beta(r))
    # and it is not vacuous: the extreme corner comes within 25 % of it in every coordinate
    assert np.all(gap.max(axis=0) >= 0.25 * beta(r))


def test_growth_bound_is_sound_vehicle():
    """The vehicle of Sec. IX-A with its L(u): exact flow from random states of a cell."""
    tau = 0.3
    rng = np.random.default_rng(3)

    def L(u):
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0, 0, lu], [0, 0, lu], [0, 0, 0.0]])

    beta = LipschitzGrowthBound(L, tau)
    r = np.array([0.1, 0.1, np.pi / 35])
    for u in rng.uniform(-1, 1, (20, 2)):
        c = rng.uniform([1, 1, -3], [9, 9, 3])
        x = c + rng.uniform(-1, 1, (2000, 3)) * r
        gap = np.abs(vm.flow(x, u, tau) - vm.flow(c[None], u, tau))
        assert np.all(gap <= beta(r, u))


def _linear_step(A, tau):
    def step(x, u, w):
        return _linear_flow(A, tau, x, np.asarray(w, float)) + u

    return step


def test_build_abstraction_contains_true_successors():
    """Thm. VIII.4 checked on samples: every successor of a state of an enabled pair lies in
    a successor cell; pairs whose box leaves X are disabled; the relation guarantee cites
    Thm. VIII.4 and Thm. VIII.5."""
    A = np.array([[-0.5, 0.4], [-0.4, -0.5]])
    tau = 0.4
    w_bar = np.array([0.02, 0.02])
    X = Box([-2.0, -2.0], [2.0, 2.0])
    inputs = np.array([[0.0, 0.0], [0.3, 0.0], [0.0, -0.3]])
    beta = LipschitzGrowthBound(A_ := lipschitz_matrix(A, A), tau, w_bar)
    assert A_.shape == (2, 2)
    abst = build_abstraction(_linear_step(A, tau), X, inputs, [16, 16], beta)
    assert isinstance(abst, GridAbstraction)
    assert abst.n_states == 256 and abst.n_inputs == 3 and abst.n_transitions() > 0
    assert abst.enabled.any() and not abst.enabled.all()
    rng = np.random.default_rng(4)
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    width = hi[0] - lo[0]
    for q, p in zip(*np.nonzero(abst.enabled)):
        x = rng.uniform(lo[q], hi[q], (20, 2))
        w = rng.uniform(-1, 1, (20, 2)) * w_bar
        y = _linear_flow(A, tau, x, w) + inputs[p]
        k = np.floor((y - X.lo) / width).astype(int)
        assert np.all(k >= abst.first[q, p]) and np.all(k <= abst.last[q, p])
    g = abst.guarantee
    assert isinstance(g.claim.relation, Relation) and g.claim.relation.kind == "feedback_refinement"
    keys = {(s.key, s.location) for s in g.sources}
    assert ("reissig2017feedback", "Defs. VIII.2, VIII.3, Thm. VIII.4") in keys
    assert any("VIII.5" in loc for _, loc in keys)
    # the abstraction is usable by the synthesis routines
    centres = (lo + hi) / 2
    target = np.all(np.abs(centres) < 0.75, axis=1)
    ctrl = reach_avoid(abst, target, np.zeros(abst.n_states, bool))
    assert ctrl.domain.sum() > target.sum()


def test_build_abstraction_checks_and_scalar_bound():
    X = Box([0.0], [1.0])
    with pytest.raises(ValueError):
        build_abstraction(lambda x, u, w: x, X, [[0.0]], [1], lambda r, u: -r)
    with pytest.raises(ValueError):
        grid_partition(X, [1], centred=True)
    beta = flow_bound_growth(1.5, 0.2, [0.1])
    np.testing.assert_allclose(beta(np.array([0.1]), None), [0.17], rtol=1e-8)
    a = build_abstraction(lambda x, u, w: x + u, X, [[0.0], [0.5]], [10], beta)
    assert not a.assumption.certified  # a plain callable: uncertified by default
    assert a.enabled[:, 0].sum() == 8 and a.enabled[:, 1].sum() == 4
    c = grid_partition(X, [5], centred=True)
    np.testing.assert_allclose(c.edges[0][[0, -1]], [-0.125, 1.125])


@pytest.fixture
def aircraft():
    """reproductions/tac2017_reissig_aircraft.py as a module."""
    import importlib
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "reproductions"
    sys.path.insert(0, str(root))
    try:
        yield importlib.import_module("tac2017_reissig_aircraft")
    finally:
        sys.path.remove(str(root))


# transitions on the 30^3 grid (regression values of the script, 2026-12-07)
N_AIRCRAFT_30 = {"source": 6_198_276, "scots": 5_870_508}


def test_aircraft_reproduction_small_grid(aircraft):
    """Reissig et al. 2017, Sec. IX-B on a 30^3 grid (the full 210^3 count is the slow test
    below): pinned counts, the SCOTS convention never counts more, and the growth bound
    uses L(u) of the SCOTS example."""
    n_src, cells = aircraft.count(30, "source")
    n_scots, cells2 = aircraft.count(30, "scots")
    assert cells == cells2 == 28**3  # the boundary cells, inflated by z, meet A_a
    assert (n_src, n_scots) == (N_AIRCRAFT_30["source"], N_AIRCRAFT_30["scots"])
    assert n_scots <= n_src
    # SCOTS's own matrix gives fewer transitions (its L21 is too small, see below)
    assert aircraft.count(30, "scots", "scots")[0] == 5_568_276
    # a successor box wholly outside the grid meets no compact cell
    f, last = aircraft._met(np.array([-3.0]), np.array([-1.0]), 0.0, 1.0, 5, "source")
    assert max(last[0], -1) - max(f[0], 0) + 1 <= 0


def test_aircraft_lipschitz_matrix_bounds_the_jacobian(aircraft):
    """The default L(u) satisfies the hypothesis of Thm. VIII.5 on x1 in [57.56, 83.22]
    (central differences at random states with the flight path angle in [-4, 1.2] deg, the
    range the other SCOTS entries fit); SCOTS's L21 does not."""
    rng = np.random.default_rng(5)
    x = np.column_stack(
        [
            rng.uniform(57.56, 83.22, 3000),
            rng.uniform(-4 * np.pi / 180, 1.2 * np.pi / 180, 3000),
            rng.uniform(0, 60, 3000),
        ]
    )
    h = 1e-6
    worst_scots = 0.0
    for u in aircraft.INPUTS:
        J = np.stack(
            [(aircraft.f(x + h * e, u) - aircraft.f(x - h * e, u)) / (2 * h) for e in np.eye(3)],
            axis=2,
        )  # J[k, i, j] = D_j f_i
        for variant in ("valid", "scots"):
            L = aircraft.lipschitz_matrix(u, variant)
            off = ~np.eye(3, dtype=bool)
            need = np.where(off, np.abs(J), J).max(axis=0)
            if variant == "valid":
                assert np.all(need <= L + 1e-7), (u, need - L)
            else:
                worst_scots = max(worst_scots, float((need - L)[1, 0]))
    assert worst_scots > 1e-3  # SCOTS's L21 misses 68.6 * 1.25 / m = 0.00143


@pytest.mark.slow
def test_aircraft_reproduction_full(aircraft):
    """The source's grid (210^3 cells, 20 inputs): about 9.38e9 transitions reported; the
    source's convention with the valid L(u) gives 9,553,204,133 (+1.85 %)."""
    n, cells = aircraft.count(210, "source")
    assert cells == 208**3
    assert n == 9_553_204_133
    assert abs(n / aircraft.REPORTED - 1) < 0.02
