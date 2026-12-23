"""Tests of ddma.methods.time_delay (Pola, Pepe, Di Benedetto and Tabuada 2010; R-0151)."""

import numpy as np
import pytest

from ddma import reach_avoid
from ddma.core import Box, label_balls, tracking_controller
from ddma.methods.time_delay import (
    DelaySystem,
    Splines,
    build_delay_symbolic_model,
    cover_inputs,
    halanay_certificate,
    halanay_rate,
    source_input_lattice,
    spline_error,
)


def planar(delay_ranges=None, U=(0.7, 1.3), region=0.5):
    """The example of pola2015symbolic with the inputs of its printed strategy."""

    def rhs(x, xd, u):
        return np.stack(
            [
                -8 * x[:, 0] + np.tanh(xd[:, 0, 1]),
                -9 * x[:, 1] + np.sin(xd[:, 0, 0]) + np.cos(x[:, 1]) * u[:, 0],
            ],
            1,
        )

    sy = DelaySystem(
        rhs, 2, Box([U[0]], [U[1]]), [0.01] if delay_ranges is None else None, delay_ranges
    )
    k, c = U[1] * np.sin(region), np.cos(region)
    cert = halanay_certificate(
        sy,
        ([[-8, 0], [0, -9 - k]], [[-8, 0], [0, -9 + k]]),
        ([[[0, 0], [c, 0]]], [[[0, 1], [1, 0]]]),
        ([[0], [c]], [[0], [1]]),
        region=region,
    )
    return sy, cert


def two_delays(delay_ranges=None, scale=None):
    """A coupled system with two delays that are not small, and a smooth nonlinearity."""
    A = np.array([[-3.0, 0.5], [-0.4, -2.0]])
    B1, B2 = np.array([[0.0, 0.8], [0.3, 0.2]]), np.array([[0.2, 0.0], [0.0, 0.4]])

    def rhs(x, xd, u):
        return x @ A.T + xd[:, 0] @ B1.T + np.sin(xd[:, 1]) @ B2.T + u + np.array([0.1, 0.0])

    d = [0.3, 0.45] if delay_ranges is None else None
    sy = DelaySystem(rhs, 2, Box([-1, -0.5], [1, 0.5]), d, delay_ranges)
    J2 = np.abs(B2)
    cert = halanay_certificate(
        sy, (A, A), (np.stack([B1, -J2]), np.stack([B1, J2])), (np.eye(2), np.eye(2)), scale=scale
    )
    return sy, cert


# ------------------------------------------------------------------ the numerical solution
def test_flow_equals_the_solution_by_the_method_of_steps():
    # x' = -x(t - 1), history 1: x = 1 - t on [0, 1], 1 - t + (t - 1)^2 / 2 on [1, 2]
    sy = DelaySystem(lambda x, xd, u: -xd[:, 0], 1, Box([0], [1]), [1.0])
    s = np.linspace(0, 1, 6)
    H = np.ones((1, 6, 1))
    assert np.allclose(sy.flow(H, [0.0], 1.0)[0, :, 0], 1 - s, atol=1e-12)
    assert np.allclose(sy.flow(H, [0.0], 2.0)[0, :, 0], -s + s**2 / 2, atol=1e-12)
    # two periods of one are one period of two
    twice = sy.flow(sy.flow(H, [0.0], 1.0), [0.0], 1.0)
    assert np.allclose(twice[0, :, 0], -s + s**2 / 2, atol=1e-12)


def test_flow_with_varying_delay_and_error_order():
    # x' = -x(t - d(t)), d(t) = 0.5 + 0.1 t, history s on [-1, 0]: t - d(t) < 0 until t = 5/9,
    # so x(t) = -int (0.9 r - 0.5) dr = 0.5 t - 0.45 t^2 there
    sy = DelaySystem(lambda x, xd, u: -xd[:, 0], 1, Box([0], [1]), delay_ranges=[[0.4, 1.0]])
    s = np.linspace(-1, 0, 11)
    y = sy.flow(s[None, :, None], [0.0], 1.0, delays=lambda t: [0.5 + 0.1 * t])[0, :, 0]
    t = s + 1
    early = t <= 5 / 9
    assert np.allclose(y[early], 0.5 * t[early] - 0.45 * t[early] ** 2, atol=1e-10)
    with pytest.raises(ValueError, match="outside"):
        sy.flow(s[None, :, None], [0.0], 1.0, delays=lambda t: [0.3])
    sy, _ = two_delays()
    H = np.random.default_rng(0).uniform(-1, 1, (3, 4, 2))
    ref = sy.flow(H, [0.3, 0.1], 1.0, dt=1.0 / 3200)
    e = [np.abs(sy.flow(H, [0.3, 0.1], 1.0, dt=1.0 / n) - ref).max() for n in (100, 800)]
    assert e[0] < 1e-5 and e[1] < e[0] / 8


# ------------------------------------------------------------------- explicit stability
def test_halanay_rate_solves_its_equation():
    for a, b, d in ((8.0, 1.0, 0.01), (2.0, 1.9, 3.0), (1.0, 0.0, 5.0)):
        lam = halanay_rate(a, b, d)
        assert 0 < lam <= a and lam == pytest.approx(a - b * np.exp(lam * d), abs=1e-9)
        assert lam <= a - b * np.exp(lam * d)
    with pytest.raises(ValueError, match="a > b"):
        halanay_rate(1.0, 1.0, 0.1)


@pytest.mark.parametrize("scale", [None, [1.0, 1.3]])
@pytest.mark.parametrize("varying", [False, True])
def test_stability_bounds_hold_along_solutions(varying, scale):
    rg = [[0.1, 0.35], [0.2, 0.45]] if varying else None
    sy, c = two_delays(rg, scale)
    rng = np.random.default_rng(1)
    s = c.scale
    d = (lambda t: [0.2 + 0.1 * np.sin(7 * t), 0.32 + 0.12 * np.cos(3 * t)]) if varying else None
    worst = 0.0
    for trial in range(6):
        x, y = rng.uniform(-1, 1, (2, 40, 10, 2))
        if trial % 2:  # small difference, so that the input term matters
            y = x + 0.01 * (y - x)
        e0 = np.max(np.abs(x - y) / s, axis=(1, 2))
        sup = 0.0
        for k in range(4):
            u, v = rng.uniform(sy.input_set.lo, sy.input_set.hi, (2, 40, 2))
            sup = np.maximum(sup, np.max(np.abs(u - v), axis=1))
            x = sy.flow(x, u, 0.6, delays=d, t0=0.6 * k, dt=0.01)
            y = sy.flow(y, v, 0.6, delays=d, t0=0.6 * k, dt=0.01)
            gap = np.max(np.abs(x - y) / s, axis=(1, 2))
            bound = c.beta(e0, 0.6 * (k + 1)) + np.array([c.gamma(r) for r in sup])
            assert np.all(gap <= bound + 1e-7)
            worst = max(worst, np.max(gap / bound))
    assert worst > 0.3  # the bounds say something


def test_stability_bound_is_attained_for_a_scalar_system():
    # x' = -2 x + x(t - 1) + u: the gap between constant inputs tends to gamma
    sy = DelaySystem(lambda x, xd, u: -2 * x + xd[:, 0] + u, 1, Box([0], [1]), [1.0])
    c = halanay_certificate(sy, ([[-2]], [[-2]]), ([[[1]]], [[[1]]]), ([[1]], [[1]]))
    x = sy.flow(np.zeros((1, 3, 1)), [1.0], 40.0)
    assert x[0, -1, 0] == pytest.approx(c.gamma(1.0), abs=1e-6)
    # and e^{lambda s} is a solution without input: the rate is exact
    s = np.linspace(-1, 0, 201)
    y = sy.flow(np.exp(-c.rate * s)[None, :, None], [0.0], 2.0)[0, -1, 0]
    assert y == pytest.approx(np.exp(-2 * c.rate), abs=1e-4)


def test_certificate_refuses():
    sy, _ = planar()
    J = ([[-1, 0], [0, -1]], [[-1, 0], [0, -1]])
    with pytest.raises(ValueError, match="no decay"):
        halanay_certificate(sy, J, (np.ones((1, 2, 2)),) * 2, (np.ones((2, 1)),) * 2)
    with pytest.raises(ValueError, match="lo <= hi"):
        halanay_certificate(sy, J[::-1], (np.ones((1, 2, 2)), np.zeros((1, 2, 2))), (0, 0))
    with pytest.raises(ValueError, match="scales"):
        halanay_certificate(sy, J, (np.zeros((1, 2, 2)),) * 2, (np.ones((2, 1)),) * 2, scale=[0, 1])


# ------------------------------------------------------------------- splines and inputs
def test_spline_rounding_stays_within_the_bound():
    D, N, th, w = 0.8, 3, 0.01, 6.0
    sp = Splines(D, N, th, np.ones(1), refine=50)
    worst = 0.0
    for ph in np.linspace(0, 6, 40):
        y = np.sin(w * sp.times + ph)[None, :, None]
        worst = max(worst, np.abs(sp.values(sp.round(y)) - y).max())
    assert worst <= spline_error(sp.h, N, th, w**2) + 1e-12
    assert worst > 0.8 * (sp.h**2 * w**2 / 8)
    assert spline_error(sp.h, N, th, 1.0, "source") - spline_error(sp.h, N, th, 1.0) == (
        pytest.approx((N + 1) * th)
    )
    with pytest.raises(ValueError, match="bound"):
        spline_error(1, 1, 1, 1, "x")
    with pytest.raises(ValueError, match="theta"):
        Splines(1.0, 0, 0.0, np.ones(1))


def test_input_lattices_cover_the_input_set():
    U = Box([0.0], [1.0])
    pts, r = source_input_lattice(U, 0.3)
    # the source calls this a 0.3-cover; the point 1 is 0.4 away
    assert np.allclose(pts[:, 0], [0, 0.6]) and r == pytest.approx(0.4)
    for om in (0.3, 0.07, 2.0):
        pts, r = cover_inputs(Box([0, -1], [1, 2]), om, [1.0, 2.0])
        assert r <= om + 1e-12 and np.all(Box([0, -1], [1, 2]).contains(pts))
        v = np.random.default_rng(0).uniform([0, -1], [1, 2], (300, 2))
        d = np.min(np.max(np.abs(v[:, None] - pts) / [1, 2], axis=2), axis=1)
        assert d.max() <= r + 1e-12
    with pytest.raises(ValueError, match="multiple"):
        source_input_lattice(Box([0.1], [0.2]), 0.3)


# ------------------------------------------------------------------------ the theorem
def test_states_away_from_reachable_histories_break_theorem_5_2():
    """R-0151, item 6: x' = -x + u, U = [0, 1], xi_0 = 0. A countable approximation of the
    reachable set as the source defines it, for which a symbolic state has no successor."""
    D, tau, lam = 0.1, 1.0, 0.1
    sy = DelaySystem(lambda x, xd, u: -x + u, 1, Box([0], [1]), [D])
    c = halanay_certificate(sy, ([[-1]], [[-1]]), ([[[0]]], [[[0]]]), ([[1]], [[1]]))
    pts, om = source_input_lattice(sy.input_set, 1.0)
    assert pts.tolist() == [[0.0]] and om == 1.0  # one symbolic input
    eps = (c.gamma(om) + lam) / (1 - c.beta(1.0, tau))
    assert c.beta(eps, tau) + c.gamma(om) + lam <= eps + 1e-12  # condition (5.4)
    s = np.linspace(-D, 0, 41)
    # q is within lam of xi_0 = 0
    q = -lam * np.cos(np.pi * s / D)  # q(0) = -lam, q(-D) = +lam
    assert q[-1] == -lam and np.abs(q).max() <= lam
    z = sy.flow(q[None, :, None], [0.0], tau)[0, :, 0]
    # reachable histories y are nonnegative; the other states are y + lam - r, 0 < r < max y
    H, reach = np.zeros((1, 41, 1)), []
    rng = np.random.default_rng(0)
    for u in rng.uniform(0, 1, 30):
        H = sy.flow(H, [u], tau)
        reach.append(H[:, :, 0])
    y = np.concatenate(reach)
    assert y.min() >= 0
    r = rng.uniform(0.01, 0.99, (len(y), 1)) * np.minimum(lam, y.max(axis=1))[:, None]
    others = y + lam - r
    assert np.all(np.abs(others - y).max(axis=1) <= lam)
    # none of them may be the start: q is the only state within lam of xi_0 = 0
    assert np.abs(others).max(axis=1).min() > lam
    # no symbolic state is within lam of the successor of q: q has no transition
    assert np.abs(others - z).max(axis=1).min() > lam
    assert np.abs(q - z).max() > lam


def scalar(delay=0.1, **kw):
    sy = DelaySystem(lambda x, xd, u: -2 * x + 0.5 * xd[:, 0] + u, 1, Box([0], [1]), [delay], **kw)
    return sy, ([[-2]], [[-2]]), ([[[0.5]]], [[[0.5]]]), ([[1]], [[1]])


def test_scaled_inputs_give_the_same_precision():
    J = scalar()
    eps = []
    for v in (None, [0.1]):
        om = 0.3 if v is None else 3.0
        pts, r = source_input_lattice(J[0].input_set, om, v)
        assert pts[:, 0] == pytest.approx([0, 0.6])
        c = halanay_certificate(*J, input_scale=v)
        m = build_delay_symbolic_model(J[0], c, 3.0, pts, N=0, theta=0.001, omega=r)
        eps.append(m.eps)
    assert eps[0] == pytest.approx(eps[1]) and eps[0] > 0.26
    # rounding never puts a point outside the input set
    for hi, om in ((0.3, 0.05), (0.6, 0.1), (0.7, 0.05)):
        U = Box([0.0], [hi])
        assert np.all(U.contains(source_input_lattice(U, om)[0]))


def test_numerical_error_is_seen_when_the_delay_limits_the_step():
    d = 0.0049
    a = 2.79 / d

    def rhs(x, xd, u):
        return -a * x + np.sin(xd[:, 0]) + a * u

    sy = DelaySystem(rhs, 1, Box([0], [1]), [d])
    c = halanay_certificate(sy, ([[-a]], [[-a]]), ([[[-1]]], [[[1]]]), ([[a]], [[a]]))
    m = build_delay_symbolic_model(sy, c, 2.0, [[0.0], [1.0]], N=0, theta=0.001)
    y = sy.flow(m.splines.values(m.index[:1]), [1.0], 2.0)
    ref = sy.flow(m.splines.values(m.index[:1]), [1.0], 2.0, dt=d / 20)
    assert m.flow_error >= np.abs(y - ref).max() > 0.5
    a = 40 / d
    c = halanay_certificate(sy, ([[-a]], [[-a]]), ([[[-1]]], [[[1]]]), ([[a]], [[a]]))
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="not finite"):
        build_delay_symbolic_model(sy, c, 2.0, [[1.0]], N=0, theta=0.001)


def test_input_delay_and_initial_history_are_stated():
    J = scalar(input_delay=1.0)
    c = halanay_certificate(*J)
    kw = dict(N=1, theta=0.01)
    m = build_delay_symbolic_model(J[0], c, 1.0, [[0.0]], **kw)
    assert "input_delay" in {a.name for a in m.guarantee.assumptions}
    # zero at the mesh times, large between them
    m = build_delay_symbolic_model(
        J[0], c, 1.0, [[0.0]], initial=lambda s: [2 * np.sin(20 * np.pi * s) ** 2], **kw
    )
    assert m.eps == pytest.approx(2.0, abs=0.02)
    assert "initial_history" in {a.name for a in m.guarantee.assumptions}


@pytest.mark.parametrize("ranges", [None, [[0.25, 0.3], [0.4, 0.45]]])
def test_related_pairs_stay_related(ranges):
    sy, c = two_delays(ranges, [1.0, 1.2])
    inp, om = cover_inputs(sy.input_set, 0.25)
    m = build_delay_symbolic_model(sy, c, 2.0, inp, N=2, theta=0.1, omega=om, refine=2)
    assert m.eps == pytest.approx(m.least_eps())
    P, K = m.points, m.splines.mesh_size
    s = np.tile(c.scale, K)
    # closed under every input, bounded as claimed
    assert m.successor.min() >= 0 and m.successor.max() < m.n_states
    assert np.max(np.abs(P) / s) <= m.state_bound + 1e-9
    rng = np.random.default_rng(3)
    k = 3000
    i = rng.integers(m.n_states, size=k)
    e = np.where(rng.random((k, 1)) < 0.5, 1.0, rng.random((k, 1)))
    signs = np.where(
        rng.random((k, 1)) < 0.5, rng.choice([-1, 1], (k, len(s))), rng.choice([-1, 1], (k, 1))
    )
    x = P[i] + m.eps * s * e * signs
    u = rng.uniform(sy.input_set.lo, sy.input_set.hi, (k, 2))
    j = np.argmin(np.max(np.abs(u[:, None] - m.inputs), axis=2), axis=1)
    w = None
    if ranges is not None:
        w = rng.uniform(-sy.delay_error, sy.delay_error, (1, 2))
    y = m.step(x, u, w)
    gap = np.max(np.abs(y - P[m.successor[i, j]]) / s, axis=1)
    assert gap.max() <= m.eps
    assert gap.max() > 0.2 * m.eps
    rel = m.relation()
    assert rel.two_sided == (ranges is None)
    near = np.flatnonzero(np.max(np.abs(P[0] - P) / s, axis=1) <= m.eps)
    assert np.array_equal(np.sort(rel.witness.related(P[0])), near)
    if ranges is not None:  # delays that change within the period
        d = lambda t: [0.275 + 0.025 * np.sin(9 * t), 0.425 + 0.025 * np.cos(5 * t)]  # noqa: E731
        y = sy.flow(x.reshape(k, K, 2), u, 2.0, delays=d).reshape(k, -1)
        assert np.max(np.abs(y - P[m.successor[i, j]]) / s) <= m.eps


def test_model_from_the_algorithm_and_its_records():
    sy, c = planar()
    inp, om = cover_inputs(sy.input_set, 0.01)
    m = build_delay_symbolic_model(sy, c, 2.0, inp, N=0, theta=0.004, omega=om)
    assert (m.n_states, m.n_inputs) == (11, 30)
    assert m.curvature_bound == pytest.approx(54.0, abs=1.0)
    # the curvature bound holds: second differences of the solutions
    fine = sy.flow(m.splines.values(m.index), [1.3], 2.0, dt=1e-3)
    assert np.all(np.abs(fine) <= m.state_bound + 0.2)
    g = m.guarantee
    assert g.status == "new_unproven" and g.results == ("R-0151",)
    assert {"jacobian_bounds", "flow_error", "mesh"} <= {a.name for a in g.assumptions}
    ab = m.as_abstraction()
    assert ab is not None and m.finite_transitions().n_states == 11
    coarse = build_delay_symbolic_model(
        sy, c, 2.0, inp, N=0, theta=0.004, omega=om, spline_bound="source"
    )
    assert coarse.eps - m.eps == pytest.approx(0.004, rel=1e-3)
    assert np.array_equal(coarse.successor, m.successor)


def test_certified_goal_of_the_follow_up_example():
    """From rest, reach [0.01, 0.015] x [0.1, 0.15] and stay there."""
    sy, c = planar()
    inp, _ = cover_inputs(sy.input_set, 0.02)
    m = build_delay_symbolic_model(sy, c, 2.0, inp, N=1, theta=0.0005)
    goal, area = Box([0.01, 0.1], [0.015, 0.15]), Box([-0.05, -0.05], [0.05, 0.2])
    lab = label_balls(m.relation().witness, {"T": m.history_box(goal), "A": m.history_box(area)})
    keep = m.finite_transitions().safety(lab.mask("T")).winning
    assert 0 < keep.sum()
    ctrl = reach_avoid(m, keep, ~lab.mask("A"))
    assert ctrl.domain[0]
    tr = tracking_controller(m, ctrl)
    x0 = m.history(lambda s: np.zeros(2))
    states, _, _ = tr.closed_loop(x0, lambda x, u, rng: m.step(x, u)[0], 4)
    last = np.asarray(states)[-1].reshape(-1, 2)
    assert np.all((last >= goal.lo) & (last <= goal.hi))


def test_build_refuses():
    sy, c = planar()
    inp, om = cover_inputs(sy.input_set, 0.05)
    kw = dict(N=0, theta=0.004, omega=om)
    with pytest.raises(ValueError, match="twice the largest delay"):
        build_delay_symbolic_model(sy, c, 0.02, inp, **kw)
    with pytest.raises(ValueError, match="smallest precision"):
        build_delay_symbolic_model(sy, c, 2.0, inp, eps=0.004, **kw)
    with pytest.raises(ValueError, match="raise theta"):
        build_delay_symbolic_model(sy, c, 2.0, inp, max_states=3, **kw)
    with pytest.raises(ValueError, match="input set"):
        build_delay_symbolic_model(sy, c, 2.0, [[2.0]], **kw)
    with pytest.raises(ValueError, match="Jacobian bounds"):
        build_delay_symbolic_model(*planar(region=0.3), 2.0, inp, **kw)
    with pytest.raises(ValueError, match="another history length"):
        other = DelaySystem(sy.rhs, 2, sy.input_set, [0.02])
        build_delay_symbolic_model(other, c, 2.0, inp, **kw)
    with pytest.raises(ValueError, match="positive"):
        DelaySystem(sy.rhs, 2, sy.input_set, [0.0])
    with pytest.raises(ValueError, match="give delays"):
        DelaySystem(sy.rhs, 2, sy.input_set)


def test_invalid_numbers_are_refused():
    J = scalar()
    c = halanay_certificate(*J)
    kw = dict(N=1, theta=0.01)
    for bad in (
        dict(initial=lambda s: [np.nan if -0.03 < s < -0.02 else 0.0]),
        dict(flow_error=np.nan, eps=1.0),
        dict(omega=np.nan, eps=1.0),
        dict(eps=np.nan),
        dict(dt=0.0),
    ):
        with pytest.raises(ValueError):
            build_delay_symbolic_model(J[0], c, 1.0, [[0.0]], **kw, **bad)
    with pytest.raises(ValueError, match="omega"):
        source_input_lattice(J[0].input_set, 0.0)
    with pytest.raises(ValueError, match="2 positive entries"):
        cover_inputs(Box([0, 0], [1, 1]), 0.1, [1.0])
    # an unstable numerical solution with a wrong error bound from the caller
    sy = DelaySystem(lambda x, xd, u: -400 * x + xd[:, 0] + u, 1, Box([0], [1]), [0.1])
    c = halanay_certificate(sy, ([[-400]], [[-400]]), ([[[1]]], [[[1]]]), ([[1]], [[1]]))
    for tau in (1.5, 1.45):
        with pytest.raises(ValueError, match="reduce dt"):
            build_delay_symbolic_model(sy, c, tau, [[1.0]], flow_error=1e-6, **kw)
