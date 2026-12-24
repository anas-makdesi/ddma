"""Tests of ddma.methods.lure_reduction (reduction of Lur'e-type and convergent systems,
Besselink, van de Wouw and Nijmeijer; R-0171)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la

from ddma.benchmarks.flexible_beam import beam_modes, damped_beam, supported_beam
from ddma.core import DiscreteTime
from ddma.methods.lure_reduction import (
    LocalNonlinearity,
    SmallGainError,
    dynamic_block,
    energy_error_from_gains,
    energy_gain,
    lure_system,
    peak_error_from_gains,
    peak_gains,
    reduce_lure,
    slope_restricted,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("tac2012_besselink")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def _sin_block(m=1, size=1.0):
    return slope_restricted(lambda w: size * np.sin(w), [-size] * m, [size] * m)


def _random_system(seed, *, dt=False, m=1, scale=0.3, n=8, block=None):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    if dt:
        A = 0.8 * A / np.max(np.abs(la.eigvals(A)))
    else:
        A = A - (np.max(la.eigvals(A).real) + 0.5) * np.eye(n)
    Bu, Bv, Cy, Cw = (rng.normal(size=s) for s in ((n, 2), (n, m), (2, n), (m, n)))
    time = DiscreteTime() if dt else None
    g = peak_gains(A, Bv, Cw, continuous=not dt).upper
    Bv = Bv * scale / np.max(np.abs(la.eigvals(g)))
    return lure_system(A, Bu, Bv, Cy, Cw, block or _sin_block(m), time=time)


# ----------------------------------------------------------------------------- gains


def test_peak_gain_known_values():
    # 1 / (s + a): 1 / a; two real poles without sign change: the value at s = 0
    A = np.diag([-2.0, -5.0])
    p = peak_gains(A, np.eye(2), np.array([[1.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(p.upper, [[0.5, 0.0], [0.5, 0.2]], rtol=2e-3, atol=1e-9)
    assert np.all(p.lower <= np.array([[0.5, 0], [0.5, 0.2]]) * (1 + 1e-12))
    assert np.all(p.upper >= np.array([[0.5, 0], [0.5, 0.2]]) * (1 - 1e-12))


def test_peak_gain_oscillator():
    # g = e^{-a t} sin(b t): integral of |g| = b / (a^2 + b^2) coth(a pi / (2 b))
    a, b = 0.05, 1.0
    A, B, C = np.array([[-a, b], [-b, -a]]), np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]])
    exact = b / (a * a + b * b) / np.tanh(a * np.pi / (2 * b))
    p = peak_gains(A, B, C)
    assert p.lower[0, 0] <= exact <= p.upper[0, 0]
    assert p.upper[0, 0] - p.lower[0, 0] <= 1.01e-3 * exact


def _rod(n=20):
    A = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    loss = slope_restricted(lambda w: -0.3 * np.tanh(w), [-0.3], [0.0])
    return lure_system(A, np.eye(n)[0], np.eye(n)[-1], np.eye(n)[-1], np.eye(n)[-1], loss)


@pytest.mark.parametrize("order", [10, 12])
def test_peak_gain_of_a_tiny_error(order):
    # the errors are 1e-6 to 1e-9 of the gains: squaring them would lose all digits
    A, B, C = reduce_lure(_rod(), order)._error_matrices()
    p = peak_gains(A, B, C)
    h, x, total = 0.01, B.copy(), 0.0
    E = la.expm(A * h)
    values = [C @ x]
    for _ in range(60_000):
        x = E @ x
        values.append(C @ x)
    total = np.trapezoid(np.abs(values), dx=h, axis=0) if hasattr(np, "trapezoid") else (
        h * (np.abs(values).sum(axis=0) - np.abs(values[0]) / 2))  # fmt: skip
    assert np.all(p.lower <= total * (1 + 1e-3)) and np.all(total * (1 - 1e-3) <= p.upper)
    assert np.all(p.upper <= total * 1.01 + 1e-11)


def test_peak_gain_of_a_tiny_error_with_light_damping():
    # c (s - A)^{-1} b, scaled by 1 + 1e-10, minus itself in other coordinates
    z = 1e-3
    A, T = np.array([[0, 1], [-1, -2 * z]]), np.array([[1, 0.3], [0.2, 1]])
    b, c = np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]])
    p = peak_gains(la.block_diag(A, la.solve(T, A @ T)), np.vstack([b, la.solve(T, b)]),
                   np.hstack([(1 + 1e-10) * c, -c @ T]))  # fmt: skip
    w = np.sqrt(1 - z * z)
    exact = 1e-10 / np.tanh(z * np.pi / (2 * w))
    assert p.lower[0, 0] <= exact * (1 + 1e-6) and exact * (1 - 1e-6) <= p.upper[0, 0] < 1e-6


def test_peak_gain_with_nearly_equal_poles():
    n = 5
    A = np.diag(-1 - 1e-16 * np.arange(n) * 3) + 1e3 * np.eye(n, k=1)
    p = peak_gains(A, np.eye(n)[:, -1:], np.eye(n)[:1])
    assert p.lower[0, 0] <= 1e12 * (1 + 1e-9) and 1e12 * (1 - 1e-9) <= p.upper[0, 0] < 1.002e12


def test_peak_gain_discrete_slow_and_decoupled():
    p = peak_gains(np.diag([0.999, 0.5]), np.eye(2), np.eye(2), continuous=False)
    np.testing.assert_allclose(np.diag(p.upper), [1000, 2], rtol=2e-3)
    assert p.upper[0, 1] < 1e-6 and p.lower[0, 1] == 0


def test_energy_gain_of_a_very_stiff_chain():
    # a pole at -1e9 in front of a mode at 0.01 with damping 0.6
    A = [[0, 1, 0], [-1e-4, -0.012, 1], [0, 0, -1e9]]
    exact = 1e4 / (1.2 * 0.8)
    assert exact * (1 - 1e-6) <= energy_gain(A, [[0], [0], [1e9]], [[1, 0, 0]]) <= exact * 1.001


def test_energy_gain_of_a_stiff_system():
    for fast in (1e6, 1e8, 1e9):
        A = la.block_diag([[0, 1], [-1, -0.6]], [[-fast]])
        B, C = np.array([[0.0], [1], [1]]), np.array([[1.0, 0, 1]])
        exact = 1 / (0.6 * np.sqrt(1 - 0.09))
        assert exact * (1 - 1e-6) <= energy_gain(A, B, C) <= exact * (1 + 1e-4)


def test_peak_gain_discrete():
    p = peak_gains([[-0.5]], [[2.0]], [[3.0]], continuous=False)
    assert p.lower[0, 0] <= 12.0 * (1 + 1e-12) and 12.0 * (1 - 1e-12) <= p.upper[0, 0] < 12.001


def test_energy_gain():
    # 1 / (s^2 + 2 z s + 1): peak 1 / (2 z sqrt(1 - z^2))
    z = 0.01
    A, B, C = [[0, 1], [-1, -2 * z]], [[0], [1]], [[1, 0]]
    exact = 1 / (2 * z * np.sqrt(1 - z * z))
    assert exact <= energy_gain(A, B, C) * (1 + 1e-9) <= exact * (1 + 1e-4)
    assert energy_gain([[0.5]], [[1.0]], [[1.0]], continuous=False) == pytest.approx(2, rel=1e-4)
    assert energy_gain([[-0.5]], [[1.0]], [[1.0]], continuous=False) == pytest.approx(2, rel=1e-4)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6)) - 4 * np.eye(6)
    B, C = rng.normal(size=(6, 2)), rng.normal(size=(3, 6))
    w = np.linspace(0, 20, 4001)
    grid = max(np.linalg.norm(C @ la.solve(1j * x * np.eye(6) - A, B), 2) for x in w)
    assert grid <= energy_gain(A, B, C) * (1 + 1e-9) <= grid * (1 + 1e-3)


# ----------------------------------------------------------------------------- bounds


def test_scalar_case_is_the_thesis_formula():
    # Cor. 3.8, eqs. (3.79) and (3.81), with one bound for all errors
    G, e, mu, u = np.array([[1.0, 2.0], [3.0, 0.4]]), 0.05, 1.5, 7.0
    ((_, yv), (wu, wv)) = G
    expected = e * (1 + mu * wu / (1 - wv * mu)) * (1 + mu * (yv + e) / (1 - (wv + e) * mu))
    b = peak_error_from_gains(G, np.full((2, 2), e), _sin_block(size=mu), u)
    assert b.epsilon[0] == pytest.approx(expected * u, rel=1e-12)
    assert energy_error_from_gains(G, np.full((2, 2), e), mu).epsilon == pytest.approx(expected)


def test_nonlinear_gain_beats_its_slope():
    beam = supported_beam()
    line = dynamic_block(beam.block.flow, beam.block.output, 1, beam.block.slope)
    G = np.array([[3.741e-4, 1.623e-3], [4.096e-2, 1.454e-1]])
    curved = peak_error_from_gains(G, 0.01 * G, beam.block, 1e4)
    straight = peak_error_from_gains(G, 0.01 * G, line, 1e4)
    assert curved.epsilon[0] < straight.epsilon[0]
    # the bound on w solves the loop equation
    r = G[1, 0] * 1e4 + G[1, 1] * beam.block.gain(curved.w)[0]
    assert curved.w[0] == pytest.approx(r, rel=1e-10)


def test_the_reduced_route_never_hurts():
    red = reduce_lure(_random_system(3), 4)
    g = red._gains("peak")
    b1 = peak_error_from_gains(g["full"], g["error"], red.full.block, [1.0, 1.0])
    b2 = red.peak_error_bound([1.0, 1.0])
    assert np.all(b2.epsilon <= b1.epsilon)


def test_small_gain_is_required():
    with pytest.raises(SmallGainError, match="loop gain"):
        reduce_lure(_random_system(0, scale=1.2), 4).peak_error_bound([1.0, 1.0])
    with pytest.raises(SmallGainError):
        energy_error_from_gains(np.ones((2, 2)), np.zeros((2, 2)), 1.0)


def test_domain_of_the_slopes():
    # w^3 has slopes in [0, 3 r^2] for |w| <= r only
    r = 0.5
    block = slope_restricted(lambda w: w**3, 0.0, 3 * r * r, domain=r)
    red = reduce_lure(_random_system(5, block=block), 4)
    b = red.peak_error_bound([0.05, 0.05])
    assert np.all(b.w <= r) and np.all(b.w_reduced <= r)
    assert "while |w|" in red.guarantee(b).assumptions[0].statement
    with pytest.raises(SmallGainError, match="domain"):
        red.peak_error_bound([100.0, 100.0])
    with pytest.raises(ValueError, match="domain"):
        red.energy_error_bound()


# ----------------------------------------------------------------------------- simulated errors


def _worst_input(red, T, h, i, dt):
    """The input that maximizes the error of output i of the linear parts at time T."""
    A, B, C = red._error_matrices()
    nu = red.full.n_u
    E = A if dt else la.expm(A * h)
    row, U = C[i], []
    for _ in range(T):
        U.append(np.sign(row @ B[:, :nu]))
        row = row @ E
    return np.array(U[::-1])


@pytest.mark.parametrize("dt", [False, True])
@pytest.mark.parametrize("m", [1, 2])
def test_simulated_error_below_the_bound(dt, m):
    s = _random_system(10 + m, dt=dt, m=m, scale=0.6)
    red = reduce_lure(s, 4)
    b = red.peak_error_bound([1.0, 1.0])
    h, T = (1.0, 200) if dt else (0.01, 2000)
    full, small = s.system(), red.reduced.system()
    ratio = 0.0
    for i in range(2):
        U = _worst_input(red, T, h, i, dt)
        x, z = np.zeros((1, 8)), np.zeros((1, 4))
        gap = np.zeros(2)
        for u in U:
            u = u[None]
            if dt:
                x, z = full.step(x, u), small.step(z, u)
            else:
                x, z = _rk4(full.vector_field, x, u, h), _rk4(small.vector_field, z, u, h)
            gap = np.maximum(gap, np.abs(full.output_map(x) - small.output_map(z))[0])
        assert np.all(gap <= b.epsilon)
        ratio = max(ratio, gap[i] / b.epsilon[i])
    assert ratio > 0.05  # the bound is not empty talk


def _rk4(f, x, u, h):
    k1 = f(x, u)
    k2 = f(x + h / 2 * k1, u)
    k3 = f(x + h / 2 * k2, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(x + h * k3, u))


def test_a_priori_bounds_are_larger():
    red = reduce_lure(_random_system(2, scale=0.05, n=5), 4)
    assert np.all(
        red.peak_error_bound([1, 1], errors="a_priori").epsilon
        >= red.peak_error_bound([1, 1]).epsilon
    )
    assert red.energy_error_bound(errors="a_priori").epsilon >= red.energy_error_bound().epsilon
    dt = reduce_lure(_random_system(2, dt=True, scale=0.05), 4)
    for call in (lambda: dt.peak_error_bound([1, 1], errors="a_priori"),
                 lambda: dt.energy_error_bound(errors="a_priori"),
                 lambda: dt.energy_error_bound(errors="other")):  # fmt: skip
        with pytest.raises(ValueError):
            call()
    assert dt.energy_error_bound().epsilon > 0


# ----------------------------------------------------------------------------- systems


def test_shift_keeps_the_closed_loop():
    s = _random_system(1, m=2, block=slope_restricted(lambda w: 0.5 * (w + np.tanh(w)), [0.5, 0.5],
                                                      [1.0, 1.0]))  # fmt: skip
    c = s.centred()
    np.testing.assert_allclose(c.block.slope, 0.25 * np.eye(2))
    rng = np.random.default_rng(0)
    x, u = rng.normal(size=(20, 8)), rng.normal(size=(20, 2))
    np.testing.assert_allclose(
        s.system().vector_field(x, u), c.system().vector_field(x, u), atol=1e-12
    )
    np.testing.assert_allclose(
        s.shifted(np.diag([0.1, 0.2])).linear.A, s.shifted([0.1, 0.2]).linear.A
    )
    with pytest.raises(ValueError, match="diagonal"):
        s.shifted(np.ones((2, 2)))
    with pytest.raises(ValueError, match="slope_restricted"):
        supported_beam().centred()


def test_wrong_inputs():
    with pytest.raises(ValueError, match="stable"):
        lure_system([[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], _sin_block())
    with pytest.raises(ValueError, match="match"):
        lure_system(-np.eye(2), np.ones((2, 1)), np.ones((2, 1)), np.ones((1, 2)), np.ones((1, 2)),
                    _sin_block(2))  # fmt: skip
    with pytest.raises(ValueError, match="phi"):
        slope_restricted(np.cos, -1.0, 1.0)
    with pytest.raises(ValueError, match="lo <= hi"):
        slope_restricted(np.sin, 1.0, -1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        LocalNonlinearity(1, 1, lambda z, w: w, [[-1.0]])
    with pytest.raises(ValueError, match="flow and n_z"):
        LocalNonlinearity(1, 1, lambda z, w: w, [[1.0]], n_z=1)
    s = _random_system(0)
    with pytest.raises(ValueError, match="weights"):
        reduce_lure(s, 3, v_weight=0.0)
    with pytest.raises(ValueError, match="u_max"):
        reduce_lure(s, 3).peak_error_bound([-1.0, 1.0])
    with pytest.raises(ValueError, match="stable"):
        s.shifted(1e3 * np.sign(np.trace(s.linear.B[:, 2:] @ s.linear.C[2:])))


def test_weights_scale_back():
    s = _random_system(4)
    a, b = reduce_lure(s, 7), reduce_lure(s, 7, v_weight=10.0, w_weight=10.0)
    ga, gb = a._gains("peak")["error"], b._gains("peak")["error"]
    assert gb[2, 2] < 2 * ga[2, 2]  # same units; the loop channel is not the one given up
    E = b._a_priori(lambda i: 4 * i - 3)
    assert np.all(E >= gb * (1 - 1e-9))


def test_guarantee_and_relation():
    red = reduce_lure(_random_system(0), 4)
    b = red.peak_error_bound([1.0, 1.0])
    g = red.guarantee(b)
    assert g.results == ("R-0171",) and g.status == "new_unproven"
    assert not g.assumptions[0].certified
    ab = red.as_abstraction(b)
    assert ab.relation.two_sided
    np.testing.assert_allclose(ab.relation.precision.epsilon, b.epsilon)
    e = red.energy_error_bound()
    assert red.guarantee(e).claim.value == e.epsilon
    with pytest.raises(ValueError, match="peak"):
        red.as_abstraction(e)
    with pytest.raises(ValueError, match="another"):
        reduce_lure(_random_system(0), 4).guarantee(b)


# ----------------------------------------------------------------------------- the thesis' examples


def test_beam_frequencies():
    # (beta L)^2 of a clamped-free and a clamped-clamped beam
    np.testing.assert_allclose(beam_modes(30, 1)[0][:2], [3.51602, 22.0345], rtol=1e-4)
    np.testing.assert_allclose(beam_modes(30, 2)[0][:2], [22.3733, 61.6728], rtol=1e-4)
    with pytest.raises(ValueError):
        beam_modes(30, 2)[1](30)


def test_printed_gains_give_figure_36(repro):
    block = supported_beam().block
    for u, value in ((1e3, 0.0324), (1e6, 4.602)):
        b = peak_error_from_gains(repro.GAINS_3, repro.ERRORS_3, block, u)
        assert b.epsilon[0] == pytest.approx(value, rel=2e-3)


def test_recovered_beams_have_the_printed_gains(repro):
    g = reduce_lure(supported_beam(), 4)._gains("peak")
    np.testing.assert_allclose(g["full"], repro.GAINS_3, rtol=0.01)
    np.testing.assert_allclose(g["error"], repro.ERRORS_3, rtol=0.07)
    red = reduce_lure(damped_beam(), 4)
    g = red._gains("energy")
    np.testing.assert_allclose(g["full"], repro.GAINS_4, rtol=0.015)
    bound = red.energy_error_bound(errors="a_priori")
    assert bound.a_priori_error == pytest.approx(repro.A_PRIORI_4, rel=0.04)


def test_table_41_lacks_a_factor(repro):
    for mu, (prior, posterior) in repro.TABLE_41.items():
        for errors, value in ((np.full((2, 2), repro.A_PRIORI_4), prior),
                              (repro.ERRORS_4, posterior)):  # fmt: skip
            if value is None:
                continue
            assert repro.without_mu(repro.GAINS_4, errors, mu) == pytest.approx(value, rel=1e-3)
            right = energy_error_from_gains(repro.GAINS_4, errors, mu).epsilon
            assert right > 1.15 * value


def test_eq_334_lacks_a_factor_2():
    # 1 / (s + 1) + 1 / (s + 10) cut to order 1
    A, one = -np.diag([1.0, 10.0]), np.ones(2)
    red = reduce_lure(lure_system(A, one, 0 * one, one, 0 * one, _sin_block()), 1)
    error = peak_gains(*red._error_matrices()).lower[0, 0]
    printed = 5 * red.truncation.hsv[1]
    assert printed * 1.1 < error <= 2 * printed


def test_figure_37(repro):
    red = reduce_lure(supported_beam(), 4)
    u = lambda t: 1e3 * np.sin(20 * np.pi * t)  # noqa: E731
    a, b = (repro.simulate(s, u, 2e-4, 4.0)[0] for s in (red.full, red.reduced))
    assert np.abs(a - b)[-2500:].max() == pytest.approx(2.7e-4, rel=0.03)
    assert np.abs(a - b).max() <= red.peak_error_bound(1e3).epsilon[0]
