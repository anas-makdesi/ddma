"""Switched diffusions and exits between the sampling instants (Laurenti et al. 2021, R-0143)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.noise import _upper_tail
from ddma.methods.switched_diffusion import (
    DiffusionCells,
    SampledSwitchedDiffusion,
    _flow,
    _Period,
    _sides,
    all_time_safety,
    diffusion_abstraction,
    whitened_grids,
)

pytest.importorskip("scipy")
from scipy.linalg import expm, solve_banded  # noqa: E402

NO_U = core.Box(np.zeros(0), np.zeros(0))
F2 = [[-0.5, 0.8], [-0.3, -1.0]]


def mode(F, G=None, c=None):
    F = np.atleast_2d(np.asarray(F, float))
    n = len(F)
    space = core.Box([-np.inf] * n, [np.inf] * n)
    G = np.eye(n) if G is None else np.atleast_2d(G)
    return core.LinearJumpDiffusion(A=F, G=G, c=c, state_space=space, input_space=NO_U)


def box(b, n=1):
    return core.Box([-b] * n, [b] * n)


def survival(f, c, lo, hi, T, n=4000, steps=2000):
    """P(x(t) stays in [lo, hi] on [0, T]) for dx = (f x + c) dt + dw at grid points: the backward
    equation, by finite differences."""
    x = np.linspace(lo, hi, n + 1)
    h, dt = x[1] - x[0], T / steps
    drift = (f * x + c) / (2 * h)
    dn, up, di = 0.5 / h**2 - drift, 0.5 / h**2 + drift, -np.ones(n + 1) / h**2
    u = np.ones(n + 1)
    u[[0, -1]] = 0
    for k in range(steps):
        th = 1.0 if k < 10 else 0.5
        r = u.copy()
        r[1:-1] += (1 - th) * dt * (dn[1:-1] * u[:-2] + di[1:-1] * u[1:-1] + up[1:-1] * u[2:])
        r[[0, -1]] = 0
        band = np.zeros((3, n + 1))
        band[1] = 1
        band[1, 1:-1] -= th * dt * di[1:-1]
        band[0, 2:], band[2, :-2] = -th * dt * up[1:-1], -th * dt * dn[1:-1]
        u = solve_banded((1, 1), band, r)
    return x, u


# ------------------------------------------------------------------ one period
@pytest.mark.parametrize("K", [1, 2, 3, 8, 16])
def test_bridge_against_the_reflection_principle(K):
    """dx = dw with both ends given: P(exit over b) = exp(-2 (b - x1)(b - x2) / T) exactly."""
    T, b = 0.1, 1.0
    p = _Period(mode([[0.0]]), core.Box([-50.0], [b]), T, K)
    s = p.T[0, 0]
    ends = np.linspace(-0.5, 0.999, 25)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(25), np.arange(25)))
    z = (ends * s)[:, None]
    least, most = p.stay_between(z, z, z, z, i, j)
    stay = 1 - np.exp(-2 * (b - ends[i]) * (b - ends[j]) / T)
    assert np.all(least <= stay + 1e-12) and np.all(stay <= most + 1e-12)
    if K >= 8:
        far = np.minimum(b - ends[i], b - ends[j]) > 1.0
        assert np.all(least[far] > 0.99)
    # and for the start only: P(exit) = 2 P(w(T) > b - x1)
    least, most = p.stay_whole(z, z)
    stay = 1 - 2 * _upper_tail((b - ends) / np.sqrt(T))
    assert np.all(least <= stay + 1e-12) and np.all(stay <= most + 1e-12)


def test_the_constant_zero_of_the_source_is_not_a_bound():
    """R-0143, item 4a: the remark after Thm. 3 of the source allows L = 0 for a diagonal stable F
    and a centred set. The bound 1 - 2 exp(-eta^2 / (2 xi)) is then above the true value."""
    from scipy.integrate import quad

    T, b, x1, x2 = 0.02, 8.0, 7.0, 7.99
    p = _Period(mode([[-0.01]]), box(b), T, 256)
    xi = p.var.max() / 1.0  # the variance is the same in x: |h_x| = 1
    K_dt = np.sqrt(xi)  # the largest root mean square increment of a bridge, attained
    dudley = 12 * quad(lambda z: np.sqrt(np.log(2 * K_dt / z + 1)), 0, K_dt / 2)[0]
    eta = max(b - x1, b - x2) - dudley
    assert eta > 0
    claimed = 1 - 2 * np.exp(-(eta**2) / (2 * xi))
    z1, z2 = np.array([[x1]]) @ p.T.T, np.array([[x2]]) @ p.T.T
    zero = np.zeros(1, int)
    least, most = p.stay_between(z1, z1, z2, z2, zero, zero)
    true = 1 - np.exp(-2 * (b - x1) * (b - x2) / T)  # up to the tiny drift
    assert claimed > 0.9999 and most[0] < 0.95 and least[0] <= true < 0.64


def _paths(p, m, z1, z2, rng, N=4000, K=400):
    """Paths of z over one period, with the end moved to z2 (None: free)."""
    back = np.linalg.inv(p.T)
    free = mode(p.T @ m.A @ back, p.T @ m.G, p.T @ m.c)
    t = np.linspace(0, p.tau, K + 1)
    d, C1 = free.moments(np.zeros(p.n), t[1])
    _, C = free.moments(np.zeros(p.n), t)
    E, L = expm(free.A * t[1]), np.linalg.cholesky(C1)
    Z = np.empty((K + 1, N, p.n))
    Z[0] = z1
    for k in range(K):
        Z[k + 1] = Z[k] @ E.T + d + rng.standard_normal((N, p.n)) @ L.T
    if z2 is not None:
        off = z2 - Z[-1]
        for k in range(K + 1):
            Z[k] += off @ (C[k] @ expm(free.A * (p.tau - t[k])).T).T
    return Z


@pytest.mark.parametrize("seed", range(6))
def test_one_period_against_simulated_paths(seed):
    rng = np.random.default_rng(seed)
    F, G = (
        rng.normal(size=(2, 2)) * [0.3, 2.0, 6.0][seed % 3],
        np.eye(2) + 0.5 * rng.normal(size=(2, 2)),
    )
    m = mode(F, G, rng.normal(size=2))
    p = _Period(m, box(1.0, 2), [0.03, 0.2][seed % 2], 16)
    x1 = rng.uniform(-0.7, 0.7, 2)
    x2 = np.clip(x1 + 0.1 * rng.normal(size=2), -0.9, 0.9)
    z1, z2 = p.T @ x1, p.T @ x2
    zero = np.zeros(1, int)
    for end in (z2, None):
        Z = _paths(p, m, z1, end, rng)
        g = Z @ p.h.T
        stay = np.mean(np.all(g <= p.l, axis=(0, 2)))
        if end is None:
            least, most = p.stay_whole(z1[None], z1[None])
        else:
            least, most = p.stay_between(z1[None], z1[None], z2[None], z2[None], zero, zero)
        # simulated paths miss some exits: only the first test is two-sided up to sampling
        assert least[0] <= stay + 0.03
        assert stay <= most[0] + 0.03 + 0.1 * (stay > 0.05)
        # the pieces of the bound: increments and variances
        centred = g - g.mean(axis=1, keepdims=True)
        dt = np.linspace(0, p.tau, len(Z))
        for a, b in [(0, 40), (100, 300), (0, 400), (350, 400)]:
            var = np.mean((centred[a] - centred[b]) ** 2, axis=0)
            assert np.all(var <= p.rate * (dt[b] - dt[a]) * 1.12)
        top = (p.tops if end is not None else p.tops_free)[-1].max(axis=0)
        assert np.all(np.mean(centred**2, axis=1).max(axis=0) <= top * 1.12)


def test_curvature_between_the_nodes():
    """Three nodes with the bounds on the curvature stay above a fine mean and variance."""
    m = mode([[-3.0, 4.0], [-1.0, -2.0]], [[1.0, 0.0], [0.4, 0.7]], [2.0, -1.0])
    coarse, fine = (_Period(m, box(1.0, 2), 0.3, K) for K in (2, 400))
    z1, z2 = coarse.T @ [0.5, -0.6], coarse.T @ [-0.2, 0.3]
    gap = np.linalg.norm(z2 - coarse.E[-1] @ z1 - coarse.d[-1])
    more = coarse.bend_start * np.linalg.norm(z1) + coarse.bend_drift + coarse.bend_end * gap
    for part, piece in enumerate((slice(0, 201), slice(200, 401))):
        top = (fine.a[:, piece] @ z1 + fine.r[:, piece] @ z2 + fine.b[:, piece]).max(axis=1)
        ends = coarse.a @ z1 + coarse.r @ z2 + coarse.b
        assert np.all(top <= np.maximum(ends[:, part], ends[:, part + 1]) + more + 1e-9)
        assert np.all(fine.var[:, piece].max(axis=1) <= coarse.tops[0][part] + 1e-9)
        assert np.all(fine.var_free[:, piece].max(axis=1) <= coarse.tops_free[0][part] + 1e-9)


@pytest.mark.parametrize("gap", [0.0, 4.440892098500626e-16, 1e-9, 0.1])
@pytest.mark.parametrize("f", [3.0, -3.0])
def test_the_matrix_exponential(f, gap):
    """Triangular matrices with nearly equal diagonal entries: SciPy 1.18.1 returns 128.0 in place
    of 8 e^3 = 160.7 for [[3, 8], [0, 3 + 4.4e-16]]."""
    a, b = f, f + gap
    E, C, d = _flow(np.array([[a, 8.0], [0.0, b]]), np.diag([1.0, 1e-4]), np.array([1.0, 0.0]), 1.0)
    off = 8 * np.exp(a) * (np.expm1(b - a) / (b - a) if b > a else 1.0)
    np.testing.assert_allclose(E, [[np.exp(a), off], [0.0, np.exp(b)]], rtol=1e-12)
    np.testing.assert_allclose(d, [np.expm1(a) / a, 0.0], rtol=1e-12)
    np.testing.assert_allclose(C[1, 1], 1e-4 * np.expm1(2 * b) / (2 * b), rtol=1e-12)
    # C[0, 0] = int e^{2as} + 1e-4 (8 s)^2 e^{2as} ds for equal entries
    if b - a < 1e-8:
        s, w = np.polynomial.legendre.leggauss(60)
        s, w = (s + 1) / 2, w / 2
        exact = np.sum(w * np.exp(2 * a * s) * (1 + 1e-4 * (8 * s) ** 2))
        np.testing.assert_allclose(C[0, 0], exact, rtol=1e-7)


def test_a_mode_with_nearly_equal_rates():
    """The case in which the wrong exponential gave an upper bound of 5e-5 for a probability of
    0.99995."""
    F = [[2.928166391649788, 12.590337982046538], [0.0, 2.9281663916497886]]
    safe = core.Box([-268.76, -2 * np.exp(2.928)], [268.76, 2 * np.exp(2.928)])
    p = _Period(mode(F, np.diag([1.0, 0.01])), safe, 1.0, 16)
    z = p.T @ [[0.0], [1.0]]
    least, most = p.stay_whole(z.T, z.T)
    assert least[0] <= 0.99995 <= most[0]


@pytest.mark.parametrize(
    "f, nodes, b, true",
    [
        (32.197407222647975, 1000, 1428364.13, 9.5071e-8),
        (32.30016037814718, 200, 1765752.87, 1.06220e-7),
    ],
)
def test_the_margin_covers_the_doublings(f, nodes, b, true):
    """The variance given both ends is lost to rounding here."""
    system = SampledSwitchedDiffusion([mode([[f]])], box(b), 1.0)
    A = diffusion_abstraction(system, whitened_grids(system, 2 * b / 9), nodes=nodes)
    low, high = all_time_safety(A, 1.0).at([0.0])
    assert low <= true * (1 - 1e-4) and high >= true * (1 - 1e-4)


def test_weak_noise_in_a_stretched_direction_is_refused():
    """Rounding of G G^T alone, carried along by the flow, would spoil the covariance here (the
    upper bound was 0.54, the truth is above 0.99)."""
    f, s = 22.0, 0.6
    R = np.array([[np.cos(s), -np.sin(s)], [np.sin(s), np.cos(s)]])
    F = R @ np.diag([-1.0, f]) @ R.T
    G = R @ np.diag([1.0, np.exp(-f) * np.sqrt(2 * f)])
    X = core.Polytope(np.vstack([R.T, -R.T]), [8.0, 3.0, 8.0, 3.0])
    system = SampledSwitchedDiffusion([mode(F, G)], X, 1.0)
    with pytest.raises(ValueError, match="shorter period|does not reach"):
        whitened_grids(system, 0.5)


def test_a_drift_that_cancels_over_the_period():
    """A full turn: the drift moves the state by about C / 6 and back, and the error of the sum is
    of the size of the way, not of its end, 0."""
    w, C = 2 * np.pi, 1e14
    F, c = np.array([[0.0, -w], [w, 0.0]]), C * np.array([1.0, 0.3])
    p = _Period(mode(F, np.eye(2), c), box(C, 2), 1.0, 16)
    # the float w is not exactly 2 pi: the end is (e^F - I) F^-1 c with e^F - I about 2.4e-16
    lo, hi = p.landing_shift(np.zeros((1, 2)), np.zeros((1, 2)))
    assert np.all(lo <= -0.05) and np.all(hi >= 0.05)


# ------------------------------------------------------------------ the whole horizon
@pytest.mark.parametrize(
    "f, c, lo, hi, dt, T, cells",
    [
        (-0.5, 0.0, -2.0, 2.0, 0.1, 1.0, 80),
        (0.7, 0.0, -1.5, 1.5, 0.05, 0.3, 60),  # unstable
        (-1.0, 9.0, 7.0, 11.0, 0.1, 0.5, 80),  # not centred, with a constant drift
        (-20.0, 0.0, -1.0, 1.0, 0.1, 1.0, 40),  # fast dynamics
        (0.0, 0.0, -2.0, 2.0, 0.2, 0.2, 200),
        (-0.5, 0.0, -2.0, 2.0, 0.1, 1.0, 1),  # one cell
    ],
)
def test_the_true_probability_lies_between_the_bounds(f, c, lo, hi, dt, T, cells):
    system = SampledSwitchedDiffusion([mode([[f]], c=[c])], core.Box([lo], [hi]), dt)
    X = whitened_grids(system, (hi - lo) / cells)
    assert X[0].n_cells == cells
    bounds = all_time_safety(diffusion_abstraction(system, X), T)
    x, u = survival(f, c, lo, hi, T)
    x, u = x[1:-1:7], u[1:-1:7]
    low, high = bounds.at(x[:, None])
    assert np.all(low <= u + 1e-4) and np.all(u <= high + 1e-4)
    if cells >= 80 and f != -20.0:
        assert low.max() > 0.5 * u.max() and np.all(high[[0, -1]] < 0.9)


def test_the_number_of_steps_for_the_upper_bound_is_rounded_down():
    """R-0143, item 5: with tau = 1.01 dt the source's upper bound uses two steps."""
    system = SampledSwitchedDiffusion([mode([[0.0]])], box(0.5), 0.2)
    A = diffusion_abstraction(system, whitened_grids(system, 0.01))
    just, two = all_time_safety(A, 0.202), all_time_safety(A, 0.4)
    assert just.steps == (2, 1) and two.steps == (2, 2)
    assert all_time_safety(A, 3 * 0.2).steps == (3, 3)
    x, u = survival(0.0, 0.0, -0.5, 0.5, 0.202)
    true = np.interp(0.0, x, u)
    assert just.at([0.0])[0] <= true <= just.at([0.0])[1]
    assert just.at([0.0])[0] == two.at([0.0])[0]
    assert all_time_safety(A, 0.0).at([0.2]) == (1.0, 1.0)
    assert all_time_safety(A, 0.1).steps == (1, 0)


def test_a_very_short_time_is_not_no_time():
    system = SampledSwitchedDiffusion([mode([[0.0]])], box(1.0), 1.0)
    bounds = all_time_safety(diffusion_abstraction(system, whitened_grids(system, 0.1)), 1e-10)
    assert bounds.steps == (1, 0)
    assert bounds.at([1.0])[0] == 0.0


@pytest.mark.parametrize("f", [5.0, 20.0, 25.0, 40.0, 100.0])
def test_strongly_unstable_modes(f):
    """The variance given both ends is a difference that cancels: the upper bound must not trust it.
    The truth at 0 is at least that of staying in a smaller set with the same drift."""
    b = 8 / np.sqrt(2 * f)
    system = SampledSwitchedDiffusion([mode([[f]])], box(b), 1.0)
    X = whitened_grids(system, 2 * b / 41)
    bounds = all_time_safety(diffusion_abstraction(system, X), 1.0)
    assert np.all((0 <= bounds.lower) & (bounds.lower <= bounds.upper))
    if f <= 25:
        x, u = survival(f, 0.0, -b, b, 1.0, n=2000, steps=20000)
        low, high = bounds.at(x[1:-1:50, None])
        true = u[1:-1:50]
        assert np.all(low <= true * 1.001 + 1e-12) and np.all(true <= high * 1.001 + 1e-12)


def test_cells_that_hold_no_state():
    """In three coordinates a cell can miss a simplex although no face and no axis shows it. Its
    image in the grid of the other mode can be empty."""
    simplex = core.Polytope.from_vertices([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    for seed in range(6):
        rng = np.random.default_rng(seed)
        modes = [mode(-np.eye(3), np.eye(3) + 0.5 * rng.normal(size=(3, 3))) for _ in range(2)]
        system = SampledSwitchedDiffusion(modes, simplex, 0.02)
        bounds = all_time_safety(diffusion_abstraction(system, whitened_grids(system, 0.25)), 0.02)
        low, high = bounds.at([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5]])
        assert 0 <= low[0] <= high[0] <= 1 and high[1] == 0


@pytest.fixture(scope="module")
def switched():
    modes = [mode([[-1.0, 0.0], [0.0, 0.6]]), mode([[0.6, 0.3], [0.0, -1.0]], c=[0.1, 0.0])]
    system = SampledSwitchedDiffusion(modes, box(2.0, 2), 0.05, substeps=20)
    return system, diffusion_abstraction(system, whitened_grids(system, 0.15, min_width=0.07))


def test_every_transition_lies_in_the_intervals(switched):
    system, A = switched
    model, W = A.abstract.stochastic_transitions(), A.relation.witness
    rng = np.random.default_rng(3)
    N = 4000
    for x in ([0.3, -0.2], [1.3, 1.2], [-1.45, 0.4]):
        for z in (0, 1):
            for a in (0, 1):
                start = system.state(x, z)
                q = W.abstract_state(start)
                y = np.array([system.sample_step(rng, start, [a]) for _ in range(N // 8)])
                freq = np.bincount(W.abstract_state(y), minlength=W.n_states) / len(y)
                row = int(model.rows_of(np.array([q * model.n_inputs + a]))[0])
                low, high = model.row_bounds(row)
                assert np.all(freq >= low - 5 * np.sqrt(np.maximum(low, 1e-3) / len(y)))
                assert np.all(freq <= high + 5 * np.sqrt(np.maximum(high, 1e-3) / len(y)))


def test_the_controller_reaches_the_lower_bound(switched):
    system, A = switched
    bounds = all_time_safety(A, 0.4)
    assert bounds.steps == (8, 8)
    rng = np.random.default_rng(1)
    x = [0.3, -0.3]
    low, high = bounds.at(x)
    start = bounds.start(x)
    assert low == bounds.lower[A.relation.witness.abstract_state(start)]
    runs = [bounds.controller.closed_loop(start, rng)[0][-1] for _ in range(300)]
    stayed = np.mean(np.array(runs)[:, -1] == 0)
    assert 0.3 < low <= stayed + 0.1 and stayed <= high + 0.1
    # switching helps: neither mode alone does as well from everywhere
    alone = []
    for a in (0, 1):
        one = SampledSwitchedDiffusion(system.modes[a], system.safe_set, system.period)
        alone.append(all_time_safety(diffusion_abstraction(one, whitened_grids(one, 0.15)), 0.4))
    points = np.random.default_rng(0).uniform(-1.9, 1.9, (200, 2))
    both = bounds.at(points)[0]
    assert np.all([both.mean() > b.at(points)[0].mean() + 0.02 for b in alone])


# ------------------------------------------------------------------ sets, grids, scales
def test_bounds_at_extreme_scales():
    """A safe set of 2e6 standard deviations, a tiny one, and a coarse grid."""
    for b, cells in ((1e6, 50), (1e-3, 5), (30.0, 3000)):
        system = SampledSwitchedDiffusion([mode([[-0.5]])], box(b), 0.1)
        X = whitened_grids(system, 2 * b / cells, max_cells=10**4)
        bounds = all_time_safety(diffusion_abstraction(system, X, chunk=64), 0.5)
        assert np.all((0 <= bounds.lower) & (bounds.lower <= bounds.upper + 1e-12))
        x, u = survival(-0.5, 0.0, -b, b, 0.5) if b == 30.0 else (None, None)
        if b == 1e6:  # from inside a middle cell nothing leaves
            assert bounds.at([b / 2 + 1.0])[0] > 1 - 1e-6
        elif b < 1:
            assert bounds.at([0.0])[1] < 1e-6
        else:
            low, high = bounds.at(x[1:-1, None])
            assert np.all(low <= u[1:-1] + 1e-3) and np.all(u[1:-1] <= high + 1e-3)


def test_two_coordinates_are_the_product_of_one():
    """A diagonal system in a box: the true probability is a product."""
    system = SampledSwitchedDiffusion([mode(np.diag([-1.0, 0.5]))], box(1.5, 2), 0.1)
    bounds = all_time_safety(diffusion_abstraction(system, whitened_grids(system, 0.1)), 0.3)
    s = [survival(f, 0.0, -1.5, 1.5, 0.3) for f in (-1.0, 0.5)]
    P = np.random.default_rng(0).uniform(-1.5, 1.5, (500, 2))
    true = np.interp(P[:, 0], *s[0]) * np.interp(P[:, 1], *s[1])
    low, high = bounds.at(P)
    assert np.all(low <= true + 1e-4) and np.all(true <= high + 1e-4)
    assert low.max() > 0.7


def test_polytope_and_rotated_grid():
    """A box given as a polytope gives the same bounds; every state of a triangle has a cell."""
    systems = [
        SampledSwitchedDiffusion([mode(F2)], S, 0.1)
        for S in (box(1.0, 2), core.Polytope.from_box(box(1.0, 2)))
    ]
    X = whitened_grids(systems[0], 0.2)
    a, b = (all_time_safety(diffusion_abstraction(s, X), 0.2) for s in systems)
    np.testing.assert_allclose(a.lower, b.lower, atol=1e-10)
    np.testing.assert_allclose(a.upper, b.upper, atol=1e-10)
    tri = core.Polytope.from_vertices([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    system = SampledSwitchedDiffusion([mode(F2)], tri, 0.02)
    grid = whitened_grids(system, 0.2, min_width=0.05)
    A = diffusion_abstraction(system, grid)
    W = A.relation.witness
    rng = np.random.default_rng(0)
    pts = np.vstack([tri.vertices(), tri.sample(rng, 300)])
    q = W.abstract_state(np.array([system.state(x) for x in pts]))
    lo, hi = grid[0].cell_boxes(q)
    z = pts @ W.maps[0].T
    assert np.all(q < W.unsafe) and np.all((lo - 1e-9 <= z) & (z <= hi + 1e-9))
    period = _Period(system.modes[0], tri, 0.02, 4)
    _, meets = _sides(period, *grid[0].cell_boxes(np.arange(grid[0].n_cells)))
    assert meets[q].all() and not meets.all()
    low, high = all_time_safety(A, 0.04).at([[0.5, 0.7], [3.0, 3.0]])
    assert 0.1 < low[0] <= high[0] and (low[1], high[1]) == (0.0, 0.0)


def test_three_states_and_nodes():
    F = [[-1.0, 0.2, 0.0], [0.0, -1.0, 0.5], [0.3, 0.0, -0.5]]
    system = SampledSwitchedDiffusion([mode(F)], box(1.2, 3), 0.05)
    X = whitened_grids(system, 0.4)
    gaps = []
    for K in (1, 4, 16):
        b = all_time_safety(diffusion_abstraction(system, X, nodes=K), 0.1)
        gaps.append((b.upper - b.lower).mean())
        assert np.all(b.lower <= b.upper + 1e-12)
    assert gaps[0] >= gaps[1] >= gaps[2] and gaps[2] < 0.75


def test_adaptive_grid_cuts_only_across_the_border():
    system = SampledSwitchedDiffusion(
        [mode(np.diag([-1.0, -0.5])), mode([[-0.5, 0.1], [0.0, -1.0]])], box(8.0, 2), 0.1
    )
    X = whitened_grids(system, 0.5, min_width=0.1)
    assert X[0].n_cells == 1024  # the noise axes of the first mode are those of the box
    lo, hi = X[1].cell_boxes(np.arange(X[1].n_cells))
    width = (hi - lo) * np.sqrt(np.linalg.eigvalsh(system.modes[1].moments(np.zeros(2), 0.1)[1]))
    assert width.max() <= 0.5 + 1e-9 and width.min() >= 0.1
    inside, meets = _sides(_Period(system.modes[1], box(8.0, 2), 0.1, 1), lo, hi)
    assert np.all(width[meets & ~inside].min(axis=1) < 0.2)


def test_records(switched):
    system, A = switched
    bounds = all_time_safety(A, 0.17)
    for thing in (system, A, bounds.guarantee, A.relation.witness):
        json.dumps(thing.to_dict())
    assert bounds.steps == (4, 3)
    assert bounds.guarantee.claim.horizon == 4
    names = {s.key if hasattr(s, "key") else s.bibkey for g in A.guarantees for s in g.sources}
    assert "laurenti2021formal" in names
    W = A.relation.witness
    assert isinstance(W, DiffusionCells) and W.contains(system.state([9.0, 0.0]), W.unsafe)
    left = system.state([0.0, 0.0])
    left[-1] = 1.0
    assert W.abstract_state(left) == W.unsafe
    row = A.abstract.stochastic_transitions().row_bounds(0)
    assert row[0][W.unsafe] == 1.0
    with pytest.raises(ValueError, match="mode number"):
        W.abstract_state([5.0, 0.0, 0.0, 0.0])


def test_what_is_refused():
    X = box(1.0, 2)
    good = mode(F2)
    space = {"state_space": core.Box([-np.inf] * 2, [np.inf] * 2), "input_space": NO_U}
    state_noise = core.LinearJumpDiffusion(A=F2, F=[np.eye(2)], **space)
    jumps = core.LinearJumpDiffusion(
        A=F2, G=np.eye(2), jumps=(core.LinearJump(1.0, np.zeros((2, 2)), [1.0, 0.0]),), **space
    )
    for bad in (state_noise, jumps):
        with pytest.raises(TypeError, match="Brownian noise"):
            SampledSwitchedDiffusion([bad], X, 0.1)
    with pytest.raises(TypeError, match="LinearJumpDiffusion"):
        SampledSwitchedDiffusion([F2], X, 0.1)
    with pytest.raises(ValueError, match="at least one mode"):
        SampledSwitchedDiffusion([], X, 0.1)
    with pytest.raises(ValueError, match="same number"):
        SampledSwitchedDiffusion([good, mode([[1.0]])], X, 0.1)
    with pytest.raises(ValueError, match="period"):
        SampledSwitchedDiffusion([good], X, 0.0)
    with pytest.raises(ValueError, match="bounded"):
        SampledSwitchedDiffusion([good], core.Box([0.0, 0.0], [np.inf, 1.0]), 0.1)
    with pytest.raises(ValueError, match="interior"):
        SampledSwitchedDiffusion([good], core.Box([0.0, 0.0], [0.0, 1.0]), 0.1)
    system = SampledSwitchedDiffusion([good], X, 0.1)
    grid = whitened_grids(system, 0.5)
    with pytest.raises(ValueError, match="one per mode"):
        diffusion_abstraction(system, grid * 2)
    small = ddma.RectangularPartition.uniform([-1, -1], [1, 1], 4)
    with pytest.raises(ValueError, match="does not contain"):
        diffusion_abstraction(system, small)
    with pytest.raises(ValueError, match="nodes"):
        diffusion_abstraction(system, grid, nodes=0)
    with pytest.raises(ValueError, match="max_cells"):
        whitened_grids(system, 1e-4)
    with pytest.raises(ValueError, match="width"):
        whitened_grids(system, 0.0)
    with pytest.raises(ValueError, match="grows too fast"):
        whitened_grids(SampledSwitchedDiffusion([mode([[300.0]])], box(1.0), 1.0), 0.5)
    with pytest.raises(ValueError, match="every direction"):
        degenerate = SampledSwitchedDiffusion([mode(np.zeros((2, 2)), [[1.0], [0.0]])], X, 0.1)
        whitened_grids(degenerate, 0.5)
    A = diffusion_abstraction(system, grid)
    with pytest.raises(ValueError, match="duration"):
        all_time_safety(A, -1.0)
    with pytest.raises(ValueError, match="at most"):
        all_time_safety(A, 1e300)
    with pytest.raises(ValueError, match="mode number"):
        system.sample_step(np.random.default_rng(0), system.state([0, 0]), [3])
