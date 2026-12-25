"""Asarin, Dang and Girard 2007: hybridization on a mesh (ddma.methods.hybridization, R-0218)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, HybridSystem, Zonotope
from ddma.methods.hybridization import (
    MeshHybridization,
    affine_pieces,
    attractor_precision,
    curvature_error,
    lipschitz_error,
    multiaffine_error,
    reachable_cells,
    trace_distance,
)
from ddma.methods.inclusion_tube import inclusion_tube

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import acta2007_asarin as paper  # noqa: E402

SHAPES = ("simplices", "boxes")


def quadratic(rng, n):
    """A random field with constant second derivatives, and their absolute values."""
    Q = rng.normal(size=(n, n, n))
    Q = Q + np.swapaxes(Q, 1, 2)
    A, b = rng.normal(size=(n, n)), rng.normal(size=n)

    def f(x):
        return 0.5 * np.einsum("ipq,kp,kq->ki", Q, x, x) + x @ A.T + b

    return f, np.abs(Q)


def oscillator(shape="simplices", cells=20):
    return MeshHybridization(
        paper.van_der_pol, [-3.5, -3.5], [3.5, 3.5], cells, paper.van_der_pol_hessian, shape=shape
    )


# ------------------------------------------------------------------------------ error bounds


def test_error_formulas_as_printed():
    # Prop. 1: 2 n lambda h / (n + 1); Prop. 2 with K = 7 in two dimensions: 7 * 4 / 18 h^2
    assert lipschitz_error(2, 0.1, 3.0) == pytest.approx(0.4)
    H = np.zeros((2, 2, 2))
    H[1] = [[1, 2], [2, 2]]
    assert curvature_error(H, [0.1, 0.1]) == pytest.approx([0, 7 * 4 / 18 * 0.01])
    assert multiaffine_error(H, [0.1, 0.2]) == pytest.approx([0, (0.01 + 2 * 0.04) / 8])


def test_prop_3_as_printed_fails():
    """f = x^2 / 20 has |f''| = 1/10: the error at the middle of a cell is h^2 / 80, the printed
    bound with the square of the norm is h^2 / 800 (R-0218, item 3)."""
    h = 0.5
    M = MeshHybridization(lambda x: x**2 / 20, [0], [h], 1, [[[0.1]]], shape="boxes")
    error = abs(M([[h / 2]])[0, 0] - (h / 2) ** 2 / 20)
    assert error == pytest.approx(h**2 / 80)
    assert error > 0.1**2 * h**2 / 8
    assert error <= multiaffine_error([[[0.1]]], [h])[0] * (1 + 1e-12)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_interpolation_error_stays_within_the_bound(n, shape):
    rng = np.random.default_rng(n)
    for _ in range(5):
        f, H = quadratic(rng, n)
        lo = rng.normal(size=n)
        M = MeshHybridization(f, lo, lo + rng.uniform(0.5, 2, n), [2, 3, 4][:n], H, shape=shape)
        assert M.violation(rng, 2000) <= 1e-12
        wrong = MeshHybridization(f, M.domain.lo, M.domain.hi, M.cells, H / 20, shape=shape)
        assert wrong.violation(rng, 2000) > 0  # the test can fail


@pytest.mark.parametrize("shape", SHAPES)
def test_interpolation_is_exact_at_the_corners_and_continuous(shape):
    rng = np.random.default_rng(3)
    f, H = quadratic(rng, 3)
    M = MeshHybridization(f, [0, 0, 0], [1, 2, 3], 3, H, shape=shape)
    corners = np.array(list(itertools.product(range(4), repeat=3))) * M.widths
    assert np.allclose(M(corners), f(corners))
    x = rng.uniform([0, 0, 0], [1, 2, 3], (200, 3))
    x[:, 0] = M.widths[0]  # on a border
    d = np.array([1e-9, 0, 0])
    assert np.allclose(M(x - d), M(x + d), atol=1e-6)


# ------------------------------------------------------------------------------ the model


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_linear_bounds_hold_every_speed(n, shape):
    """f(x) + v and every speed f_l(x) + u, u in U_l, lie between the affine bounds."""
    rng = np.random.default_rng(10 + n)
    f, H = quadratic(rng, n)
    M = MeshHybridization(f, -np.ones(n), np.ones(n), 4, H, shape=shape, v_lo=-0.1, v_hi=0.3)
    lo = rng.uniform(-1, 0.9, (40, n))
    hi = np.minimum(lo + rng.uniform(0, 0.8, (40, n)), 1)
    B = M.linear_bounds(lo, hi)
    for i in range(40):
        t = rng.uniform(-1, 1, (300, n))
        x = 0.5 * (lo[i] + hi[i]) + 0.5 * (hi[i] - lo[i]) * t
        box = np.clip(np.floor((x + 1) / M.widths), 0, 3).astype(int)
        e = M.error(box)
        below, above = t @ B.A_lo[i].T + B.b_lo[i], t @ B.A_hi[i].T + B.b_hi[i]
        assert np.all(M(x) - e - 0.1 >= below - 1e-12)
        assert np.all(M(x) + e + 0.3 <= above + 1e-12)
        assert np.all((f(x) - 0.1 >= below) & (f(x) + 0.3 <= above))


def test_bounds_shrink_with_the_square_of_the_mesh():
    gaps = []
    for q in (10, 20, 40):
        M = oscillator(cells=q)
        w = M.widths[0]
        B = M.linear_bounds([[w, 2 * w]], [[1.5 * w, 2.4 * w]])
        gaps.append((B.b_hi - B.b_lo).max())
        assert M.precision() == pytest.approx(2 * 21 * 4 / 18 * w**2)  # K = 2 |y| + 4 |x|
    assert gaps[0] / gaps[1] > 3.5 and gaps[1] / gaps[2] > 3.5


@pytest.mark.parametrize("shape", SHAPES)
def test_hybrid_system_of_the_core(shape):
    M = oscillator(shape, cells=2)
    S = M.hybrid_system()
    assert isinstance(S, HybridSystem)
    assert S.modes.n == M.n_pieces == (8 if shape == "simplices" else 4)
    rng = np.random.default_rng(0)
    x = rng.uniform(-3.5, 3.5, (200, 2))
    held = np.zeros(200, int)
    for R, D in zip(S.regions, S.systems):
        on = np.asarray(R.contains(x), bool)
        held += on
        y = x[on]
        zero = np.zeros((len(y), 2))
        assert np.allclose(D.rhs(y, np.zeros((len(y), 0)), zero), M(y))
        gap, box = paper.van_der_pol(y) - M(y), D.disturbance.support
        assert np.all((gap >= box.lo - 1e-12) & (gap <= box.hi + 1e-12))
    assert np.all(held == 1)
    # all cells meet at the origin: a jump between any two, keeping the state
    assert len(S.jumps) == S.modes.n * (S.modes.n - 1) or shape == "simplices"
    for e, j in enumerate(S.jumps):
        assert j.chosen_by == "environment"
        if S.can_jump((j.source, np.zeros(2)), e):
            assert np.array_equal(S.jump((j.source, np.zeros(2)), e)[1], np.zeros(2))
    with pytest.raises(ValueError, match="max_pieces"):
        oscillator().hybrid_system(max_pieces=10)


def test_affine_pieces_agree_with_the_mesh():
    M = oscillator(cells=8)
    A = affine_pieces(paper.van_der_pol, M.domain.lo, M.domain.hi, 8)
    x = np.random.default_rng(0).uniform(-3.5, 3.5, (300, 2))
    for r, e in zip(A.regions, A.epsilon):
        on = np.asarray(r.polytope.contains(x), bool)
        assert np.allclose(r(x[on]), M(x[on]))
        assert np.all(np.abs(r(x[on]) - paper.van_der_pol(x[on])) <= e)
    assert A.epsilon[:, 0].max() < 1e-9  # the first component is linear
    assert A.volume_gap() == pytest.approx(0, abs=1e-9)


def test_refusals():
    H = np.zeros((2, 2, 2))
    f = paper.van_der_pol
    for bad in (
        {"cells": 0},
        {"cells": 1.5},
        {"shape": "balls"},
        {"hessian": np.zeros((2, 2))},
        {"hessian": H - 1},
        {"v_lo": 1.0},
        {"hi": [0, 1]},
    ):
        kw = {"lo": [0, 0], "hi": [1, 1], "cells": 2, "hessian": H, **bad}
        with pytest.raises(ValueError):
            MeshHybridization(f, **kw)
    M = oscillator()
    with pytest.raises(ValueError, match="leaves the domain"):
        M.linear_bounds([[0, 0]], [[4, 1]])
    with pytest.raises(ValueError, match="outside"):
        M([[4.0, 0.0]])
    with pytest.raises(ValueError, match="initial set leaves"):
        reachable_cells(M, Box([0, 0], [4, 1]), 10, period=0.1, step=0.1)
    with pytest.raises(ValueError, match="cell numbers"):
        reachable_cells(M, np.array([100]), 10, period=0.1, step=0.1)
    assert not M.guarantee.assumptions[0].certified


# -------------------------------------------------------------- distance over time, attractors


def test_trace_distance_bounds_runs_of_the_hybridization():
    """Thm. 2 on xdot = x with the error always pushing up: equality in the limit."""
    pi, t = 0.02, np.linspace(0, 1, 5)
    assert np.allclose(trace_distance(pi, 1.0, t), pi * (np.exp(t) - 1))
    # and for the oscillator: a run pushed by the whole precision
    M = oscillator(cells=70)
    pi, lam = M.precision(), 1 + 2 * 3.5 * 3.5 + 3.5**2  # row sum of |Df|, infinity norm
    x = z = np.array([[0.5, 0.5]])
    dt = 1e-3
    for k in range(200):
        x = x + dt * paper.van_der_pol(x)
        z = z + dt * (paper.van_der_pol(z) + pi)
        assert np.abs(x - z).max() <= trace_distance(pi, lam, (k + 1) * dt)
    with pytest.raises(ValueError):
        trace_distance(1.0, 0.0, 1.0)


def test_attractor_precision_makes_the_distance_half_epsilon():
    eps, lam, T = 0.3, 1.2, 2.0
    nu = attractor_precision(eps, lam, T)
    assert nu == pytest.approx(eps * lam / (2 * (np.exp(2 * lam * T) - 1)))
    assert trace_distance(nu, lam, 2 * T) == pytest.approx(eps / 2)
    with pytest.raises(ValueError):
        attractor_precision(0.0, lam, T)


def test_theorem_4_needs_uniform_attraction():
    """R-0218, item 8: r' = r (1 - r^2), angle' = r^4 (1 - cos angle). Every run from the ring
    1/2 <= r <= 2 tends to (1, 0), but any small push at (1, 0) leads round the circle."""

    def f(x):
        r = np.hypot(x[:, 0], x[:, 1])
        turn = r**4 - r**3 * x[:, 0]
        return (1 - r**2)[:, None] * x + turn[:, None] * np.stack([-x[:, 1], x[:, 0]], axis=1)

    # without a push: runs from the ring come close to (1, 0)
    angle = np.linspace(0.3, 6.0, 7)
    x = np.concatenate([
        r * np.stack([np.cos(angle), np.sin(angle)], axis=1) for r in (0.5, 1, 2)
    ])  # fmt: skip
    for _ in range(40_000):
        x = x + 5e-3 * f(x)
    assert np.abs(x - [1, 0]).max() < 0.03
    # with a push of size nu along the circle, from the attractor itself
    nu, z, left = 1e-2, np.array([[1.0, 0.0]]), np.inf
    for _ in range(20_000):
        z = z + 5e-3 * (f(z) + nu * np.stack([-z[:, 1], z[:, 0]], axis=1))
        left = min(left, z[0, 0])
    assert left < -0.95


def test_corollary_1_fails_when_the_start_misses_part_of_the_attractor():
    """R-0218, item 9: f = 0 on [-1, 1] and pulls back outside. From 0 the system stays at 0; the
    hybridization with one error bound for all cells reaches [-1, 1] for every mesh size."""

    def f(x):
        return -np.sign(x) * np.maximum(np.abs(x) - 1, 0) ** 3

    for cells in (8, 16):
        M = MeshHybridization(f, [-2], [2], cells, [[[6.0]]])
        assert M.violation(np.random.default_rng(0)) <= 0
        # the push that U allows everywhere on [-1, 1], where f and f_l are 0
        push = float(M.error([[cells // 2]])[0, 0])
        assert push == pytest.approx(6 * (4 / cells) ** 2 / 8)
        R = reachable_cells(M, np.array([20]), 41, period=0.5 / push, step=0.1 / push)
        assert R.closed and R.contains([[-1.0], [1.0]]).all()


# ------------------------------------------------------------------------------ reachable set


@pytest.mark.parametrize("shape", SHAPES)
def test_tube_holds_simulated_runs(shape):
    M = oscillator(shape, cells=70)
    T = inclusion_tube(M.linear_bounds, Box([1, 1], [1.1, 1.1]), M.domain, 1.0, step=0.05)
    assert T.inside
    x = np.random.default_rng(0).uniform(1, 1.1, (50, 2))
    for k in range(1000):
        i = k // 50
        assert np.all((x >= T.lo[i, 0]) & (x <= T.hi[i, 0]))
        x = x + 1e-3 * paper.van_der_pol(x + 5e-4 * paper.van_der_pol(x))


def test_finite_horizon_and_leaving_the_domain():
    M = oscillator(cells=70)
    start = Box([1, 1], [1.05, 1.05])
    R = reachable_cells(M, start, 70, period=0.2, step=0.1, max_steps=2)
    assert not R.closed and R.steps == 2 and "up to 0.4" in repr(R)
    assert "[0, 0.4]" in R.guarantee.time_scope.note and R.guarantee.claim.horizon == 2
    x = np.random.default_rng(0).uniform(1, 1.05, (50, 2))
    for _ in range(400):
        assert R.contains(x).all()
        x = x + 1e-3 * paper.van_der_pol(x + 5e-4 * paper.van_der_pol(x))
    assert not R.contains([[9.0, 9.0]])[0]
    out = MeshHybridization(lambda x: np.ones_like(x), [0], [1], 4, [[[0.0]]])
    R = reachable_cells(out, Box([0.4], [0.5]), 10, period=0.2, step=0.1)
    assert R.closed and not R.inside and "stay in the domain" in R.guarantee.note


@pytest.fixture(scope="module")
def coarse():
    return paper.main([])


def test_figure_1(coarse):
    """The reachable set closes, contains the limit cycle and not the origin; the hull is that of
    the figure up to the grid of start cells (0.1) times three; simulated runs stay in it."""
    R = coarse[0]["simplices"]
    assert R.closed and R.inside
    assert R.contains(paper.limit_cycle(7000)).all()
    assert not R.contains([[0.0, 0.0]])[0]
    h = R.hull()
    assert np.abs(h.lo - paper.FIG_1.lo).max() < 0.5 and np.abs(h.hi - paper.FIG_1.hi).max() < 0.5
    rng = np.random.default_rng(0)
    a, r = rng.uniform(0, 2 * np.pi, 100), 0.5 * np.sqrt(rng.uniform(0, 1, 100))
    x = 2 + np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    for _ in range(5000):
        assert R.contains(x).all()
        x = x + 2e-3 * paper.van_der_pol(x + 1e-3 * paper.van_der_pol(x))


def test_figure_3(coarse):
    """uC1 stays in [-2, 2]; runs of the circuit equations stay in the set. The output u_o is
    found here from the equations (13) to (16) themselves, by bisection."""
    R = coarse[1]
    assert R.closed and R.inside and R.hull().hi[0] < 2 and R.hull().lo[0] > -2

    def voltage(i):
        root = [
            np.sqrt(paper.K1 * i**2 + s * 2 * paper.K1 * i * paper.IS
                    + paper.K1 * paper.IS**2 + paper.K2) for s in (-1, 1)
        ]  # fmt: skip
        return paper.K * i + 0.5 * root[0] - 0.5 * root[1]

    def speeds(x):
        u1, u2 = x.T
        lo, hi = -np.full(len(x), 1.4), np.full(len(x), 1.4)
        for _ in range(60):
            uo = 0.5 * (lo + hi)
            through = (u2 + uo - u1) / paper.R2
            d2 = ((0 - u2 - uo) / paper.R1 - through) / paper.C2
            arg = np.clip((u2 - uo) * paper.VE / paper.VMAX, -50, 50)
            left = uo - paper.VMAX * np.tanh(arg) + voltage(-paper.C2 * d2)
            lo, hi = np.where(left < 0, uo, lo), np.where(left < 0, hi, uo)
        assert np.abs(uo - paper.theta(u2)).max() <= paper.D_MAX
        return np.stack([through / paper.C1, d2], axis=1)

    x = np.array(list(itertools.product((-0.3, 0.0, 0.3), repeat=2)))
    for _ in range(300):
        assert R.contains(x).all()
        x = x + 1e-4 * speeds(x + 5e-5 * speeds(x))


def test_start_cells_as_numbers_or_mask():
    """A mask names the same cells as their numbers; other arrays are refused (code review)."""
    M = MeshHybridization(lambda x: -x, [-1.0], [1.0], 4, np.zeros((1, 1, 1)))
    how = dict(period=1.0, step=0.25)
    by_box = reachable_cells(M, Box([0.31], [0.39]), 20, **how)
    mask = np.zeros(20, bool)
    mask[13] = True
    for start in (mask, np.array([13])):
        assert np.array_equal(reachable_cells(M, start, 20, **how).visited, by_box.visited)
    for bad in (mask[:-1], np.array([13.0]), np.array([[13]])):
        with pytest.raises(ValueError):
            reachable_cells(M, bad, 20, **how)
    with pytest.raises(ValueError, match="leaves the domain"):
        reachable_cells(M, Zonotope([1.0], [[0.5]]), 20, **how)


def test_neighbouring_boxes_share_their_border():
    """No rounding gap between the regions of the hybrid system (code review)."""
    M = MeshHybridization(lambda x: 0 * x + 1, [0.0], [1.0], 10, np.zeros((1, 1, 1)), shape="boxes")
    regions = M.hybrid_system().regions
    for a, b in zip(regions, regions[1:]):
        assert a.hi[0] == b.lo[0]


def test_pieces_where_the_enclosure_fails():
    def f(x):
        return x / (x * x - 2 * x + 1.1)

    with pytest.raises(ValueError, match="take more cells"):
        affine_pieces(f, [-1.0], [3.0], 4)
    assert len(affine_pieces(f, [-1.0], [3.0], 60).regions) == 60


def test_attractor_precision_for_long_times():
    assert attractor_precision(0.1, 37.75, 10.0) == 0.0
    assert attractor_precision(0.1, 1.0, 1.0) == pytest.approx(0.05 / np.expm1(2.0))
