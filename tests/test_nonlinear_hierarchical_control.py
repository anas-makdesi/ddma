"""Hierarchical control of nonlinear systems (Niu, Girard, Scarciotti 2026; R-0172)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, ContinuousTime, ContinuousTimeSystem, LinearSystem
from ddma.methods import hierarchical_control as gp09
from ddma.methods.nonlinear_hierarchical_control import (
    BilinearSystem,
    NonlinearInterface,
    SmoothAbstraction,
    design_interface,
    equilibrium_abstraction,
    jacobian_vertices,
    linear_abstraction,
    moment,
    vertex_certificate,
)
from ddma.numerics.certificates import CertificateError, sdp_available

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reproductions"))
import arxiv2026_niu as niu  # noqa: E402

needs_sdp = pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")


def two_inputs():
    """A stable system with three states and two inputs that change its state matrix."""
    A = np.array([[-2.0, 0.5, 0], [-0.5, -1.5, 0.3], [0, -0.4, -1.8]])
    N = np.array(
        [[[0.2, 0.4, 0], [-0.4, 0, 0], [0, 0, 0.1]], [[0, 0, 0.3], [0, -0.3, 0], [0.2, 0, 0]]]
    )
    B = np.array([[1.0, 0], [0.2, 1.0], [0, 0.5]])
    return BilinearSystem(A, N, B, [0.5, 0, 1], [[1, 0, 0], [0, 0, 1]], Box([-1, -1], [1, 1]))


def two_input_design(**kw):
    s = two_inputs()
    return s, design_interface(s, equilibrium_abstraction(s), rate=1.0, M=3 * np.eye(3), **kw)


# ----------------------------------------------------------------------------- steady states


def test_steady_states_and_slope():
    s = two_inputs()
    rng = np.random.default_rng(1)
    for u in rng.uniform(-1, 1, (5, 2)):
        assert np.allclose(s.rhs(s.steady_state(u), u), 0, atol=1e-12)
        h = 1e-6
        fd = [(s.steady_state(u + h * e) - s.steady_state(u - h * e)) / (2 * h) for e in np.eye(2)]
        assert np.allclose(np.array(fd).T, s.steady_state_slope(u), atol=1e-7)
        x = rng.normal(size=3)
        assert np.allclose(s.as_system().rhs(x, u), s.rhs(x, u))
        # affine in the input
        assert np.allclose(s.rhs(x, u) - s.rhs(x, 0 * u), s.input_matrix(x) @ u)


def test_gain_between_points_is_bounded():
    """R-0172, item 3: G(z') <= G(z) exp(a |z' - z|)."""
    _, D = two_input_design()
    a = D._growth()
    rng = np.random.default_rng(2)
    P, Q = rng.uniform(-1, 1, (2, 300, 2))
    for p, q in zip(P, Q):
        assert D.gain(q) <= D.gain(p) * np.exp(a * np.linalg.norm(p - q)) * (1 + 1e-12)
    D = niu.paper_design()
    a = D._growth()
    for z in np.linspace(0.90, 0.949, 60):
        assert D.gain([z + 1e-3]) <= D.gain([z]) * np.exp(a * 1e-3)
        assert D.gain([z]) <= D.gain([z + 1e-3]) * np.exp(a * 1e-3)


def test_proven_supremum_covers_a_finer_grid():
    _, D = two_input_design(delta=None)
    sup, proven = D._largest_gain(400)
    assert proven
    rng = np.random.default_rng(3)
    assert sup >= max(D.gain(z) for z in rng.uniform(-1, 1, (2000, 2)))
    _, E = two_input_design(delta=lambda z: 1 + z[0] ** 2)
    assert not E._largest_gain(400)[1]
    names = {a.name: a.certified for a in E.as_abstraction(0.1).guarantees[0].assumptions}
    assert names["gain"] is False


# ----------------------------------------------------------------------------- certificates


def test_certificate_checks_every_vertex():
    s = two_inputs()
    with pytest.raises(CertificateError):
        vertex_certificate(s.vertices(), s.C, 5.0, M=3 * np.eye(3))
    with pytest.raises(CertificateError):  # M >= C^T C fails
        vertex_certificate(s.vertices(), s.C, 0.1, M=0.5 * np.eye(3))
    with pytest.raises(CertificateError):  # singular M
        vertex_certificate([-np.eye(2)], [[1.0, 0]], 0.5, M=np.diag([1.0, 0]))
    with pytest.raises(ValueError):
        vertex_certificate(s.vertices(), s.C, -1.0, M=np.eye(3))
    assert len(s.vertices()) == 4


@needs_sdp
def test_sdp_certificate_is_at_least_as_good_as_a_given_one():
    s, given = two_input_design(delta=None)
    found = design_interface(s, equilibrium_abstraction(s), rate=1.0, delta=None)
    assert found.output_bound(1.0) < given.output_bound(1.0)
    with pytest.raises(CertificateError):
        vertex_certificate(s.vertices(), s.C, 10.0)


def test_jacobian_vertices():
    V = jacobian_vertices([[-1, 0], [0, -2]], [[-1, 1], [0, -1]])
    assert len(V) == 4 and all(v[0, 0] == -1 for v in V)
    with pytest.raises(ValueError):
        jacobian_vertices(np.zeros((4, 4)), np.ones((4, 4)))
    with pytest.raises(ValueError):
        jacobian_vertices([[1.0]], [[0.0]])


# ----------------------------------------------------------------------------- error bounds


@pytest.mark.parametrize("correction", [False, True])
def test_runs_stay_within_the_bounds(correction):
    s, D = two_input_design(correction=correction)
    knots = np.array([[0, 0], [0.8, -0.5], [0.8, 0.9], [-0.9, 0.2], [-0.9, 0.2]])
    times = np.array([0, 0.7, 1.5, 3.0, 5.0])
    x0 = s.steady_state([0, 0]) + [0.1, -0.05, 0.1]
    w0 = D.function.value(x0, [0, 0])
    plan = D.plan_error(times, knots, w0=w0)
    assert plan.certified

    def u_hat(t, z):
        k = min(np.searchsorted(times, t, side="right") - 1, 3)
        speed = (knots[k + 1] - knots[k]) / (times[k + 1] - times[k])
        return speed / D.delta(np.clip(z, -1, 1))

    r = D.simulate(x0, [0, 0], u_hat, 5.0, breaks=times[1:-1], n_eval=501)
    assert np.allclose(r["x_hat"][-1], knots[-1], atol=1e-6)
    k = np.clip(np.searchsorted(plan.times, r["t"]), 1, len(plan.times) - 1)
    bound = np.maximum(plan.bounds[k - 1], plan.bounds[k])
    assert np.all(r["W"] <= bound * (1 + 1e-6) + 1e-9)
    assert np.all(np.linalg.norm(r["y"] - r["y_hat"], axis=1) <= r["W"] + 1e-9)
    assert np.max(r["W"]) > 0.3 * plan.largest  # not vacuous
    # the bound for all inputs of that size
    nu = max(np.linalg.norm(u_hat(t, z)) for t, z in zip(r["t"], r["x_hat"]))
    assert np.max(r["W"]) <= D.output_bound(nu, w0) * (1 + 1e-6)
    assert np.all(np.abs(r["u"]) <= 1 + 1e-9)


def test_linear_case_is_girard_pappas():
    """With linear maps the gain is the one of Girard and Pappas 2009 Thm. 2 (R = 0)."""
    A = np.array([[0.0, 1], [-1, -1]])
    B, C = np.array([[0.0], [1]]), np.array([[1.0, 0]])
    P, Q, F = np.array([[1.0], [-0.5]]), np.array([[0.75]]), np.array([[-0.5]])
    free = Box([-np.inf], [np.inf])
    time = ContinuousTime()
    plane = Box([-np.inf] * 2, [np.inf] * 2)
    plant = LinearSystem(A=A, B=B, C=C, state_space=plane, input_space=free, time=time)
    small = LinearSystem(A=F, B=[[1.0]], C=C @ P, state_space=free, input_space=free, time=time)
    K = np.array([[-3.0, -2.0]])
    old = gp09.simulation_function(plant, small, P, Q, K=K, R=[[0.0]])
    s = BilinearSystem(A, np.zeros((1, 2, 2)), B, [0, 0], C, Box([-50], [50]))
    new = design_interface(
        s, linear_abstraction(P, Q, F, Box([-2], [2])), rate=old.function.rate,
        M=old.function.M, K=K, delta=None,
    )  # fmt: skip
    assert new.output_bound(1.0) == pytest.approx(old.function.gain, rel=1e-9)
    assert new.input_bound(1.0) == pytest.approx(old.function.input_factor, rel=1e-9)
    names = {a.name for a in new.as_abstraction(0.1).guarantees[0].assumptions}
    assert "concrete_inputs" in names
    with pytest.raises(ValueError, match="drift"):
        new.plan_error([0, 1], [[0], [1]])


def test_unit_gain_moves_fastest():
    """R-0172, item 5."""
    s = niu.converter()
    a = equilibrium_abstraction(s, Box([0], [0.95]))
    D = design_interface(s, a, rate=1.0, M=niu.M_PAPER / 0.5298)
    for z in (0.1, 0.5, 0.94):
        assert D.gain([z]) * D.delta(np.array([z])) == pytest.approx(1)
    assert D.output_bound(3.0) == pytest.approx(3.0)
    # at the speed that travel_time assumes, the plan stays within the error and nearly uses it
    z = np.linspace(0.6, 0.88, 200)
    G = np.array([D.gain([t]) for t in z])
    t = np.r_[0, np.cumsum(0.5 * (G[1:] + G[:-1]) * np.diff(z))] / 5.0
    plan = D.plan_error(t, z[:, None], refine=10)
    assert 4.9 < plan.largest < 5.1
    assert t[-1] == pytest.approx(D.travel_time(0.6, 0.88, 5.0), rel=1e-3)
    with pytest.raises(ValueError, match="leaves"):
        D.travel_time(0.5, 1.0, 5.0)
    with pytest.raises(ValueError, match="positive"):
        D.travel_time(0.5, 0.6, -5.0)


# ----------------------------------------------------------------------------- interface


def test_correction_never_makes_it_worse_and_clipping_can():
    """R-0172, item 6: with two inputs, cutting each input separately can increase the error."""
    g = np.array([[1.0, 1.0], [0, 0.1]])
    a = SmoothAbstraction(
        p=lambda z: np.zeros(2),
        slope=lambda z: np.array([[0.0], [1.0]]),
        feed=lambda z: np.zeros(2),
        drift=lambda z: np.zeros(1),
        states=Box([0], [1]),
    )
    itf = NonlinearInterface(
        a, np.zeros((2, 2)), np.eye(2), lambda z: 1.0, lambda x: g, Box([0, 0], [1, 1])
    )
    target = np.array([0.0, 1.0])
    s = itf.concrete_inputs(np.zeros(2), [0.5], [1.0])
    assert np.linalg.norm(g @ s - target) <= 1 + 1e-12
    clipped = np.clip(np.linalg.solve(g, target), 0, 1)
    assert np.linalg.norm(g @ clipped - target) > 1.3
    sysm, D = two_input_design(correction=True)
    rng = np.random.default_rng(5)
    L = D.certificate.factor()
    for _ in range(200):
        x, z, v = rng.normal(size=3), rng.uniform(-1, 1, 2), 5 * rng.normal(size=2)
        u = D.interface.concrete_inputs(x, z, v)
        want = D.abstraction.slope(z) @ v * D.delta(z)
        assert np.all(np.abs(u) <= 1)
        assert np.linalg.norm(L @ (sysm.input_matrix(x) @ (u - z) - want)) <= np.linalg.norm(
            L @ want
        ) * (1 + 1e-9)


def test_follow_output_keeps_the_outputs_equal():
    D = niu.paper_design()
    x, u = np.array([1.3, 30.0, -1.0, -19.0]), 0.4
    z, v = D.follow_output(x, u)
    assert D.C @ D.abstraction.p(z) == pytest.approx(x[3])
    dy_hat = D.C @ D.abstraction.slope(z) @ (D.delta(z) * v)
    assert dy_hat[0] == pytest.approx(D.concrete.rhs(x, [u])[3])
    with pytest.raises(ValueError, match="no abstract state"):
        D.follow_output([0, 0, 0, -500.0], u)
    with pytest.raises(ValueError, match="one output"):
        two_input_design()[1].follow_output(np.zeros(3), [0, 0])


# ----------------------------------------------------------------------------- general systems


def square_system():
    """x1' = -x1 + u, x2' = -2 x2 + x1^2, followed by z' = a z (moment matching with a drift)."""
    a = 0.1
    f = ContinuousTimeSystem(
        lambda x, u, w: np.stack([-x[:, 0] + u[:, 0], -2 * x[:, 1] + x[:, 0] ** 2], axis=1),
        Box([-np.inf] * 2, [np.inf] * 2),
        Box([-3], [3]),
        output_space=Box([-np.inf], [np.inf]),
        output_map=lambda x: x[..., 1:],
    )
    c = 1 / (2 * a + 2)
    smooth = SmoothAbstraction(
        p=lambda z: np.array([z[0], c * z[0] ** 2]),
        slope=lambda z: np.array([[1.0], [2 * c * z[0]]]),
        feed=lambda z: np.array([(1 + a) * z[0]]),
        drift=lambda z: a * np.atleast_1d(z),
        states=Box([-0.5], [0.5]),
    )
    return f, smooth


@needs_sdp
def test_general_system_with_drift():
    f, smooth = square_system()
    R = Box([-1, -1], [1, 1])
    V = jacobian_vertices([[-1, 0], [-2, -2]], [[-1, 0], [2, -2]])
    D = design_interface(f, smooth, rate=0.6, C=[[0, 1]], vertices=V, region=R, delta=None)
    assert D.residual < 1e-12
    sup, proven = D._largest_gain(501)
    assert not proven
    record = D.as_abstraction(0.05)
    facts = {a.name: a.certified for a in record.guarantees[0].assumptions}
    assert facts["invariance_equation"] is False and facts["region"] is False
    assert record.relation.kind == "simulation_function"
    with pytest.raises(CertificateError, match="region"):
        D.as_abstraction(50.0)
    r = D.simulate([0, 0], [0.0], lambda t, z: np.array([0.05 * np.cos(t)]), 6.0, n_eval=301)
    assert np.max(r["W"]) <= D.output_bound(0.05) * (1 + 1e-9)
    assert np.max(np.abs(r["y"] - r["y_hat"])) > 0
    bad = replace(smooth, feed=lambda z: np.array([z[0]]))
    with pytest.raises(ValueError, match="invariance equation"):
        design_interface(f, bad, rate=0.6, C=[[0, 1]], vertices=V, region=R)


# a scalar system x' = a x + u with the abstract state as its output


def scalar(a=-1.0, U=5.0, state=np.inf, **kw):
    return ContinuousTimeSystem(
        lambda x, u, w: a * x + u, Box([-state], [state]), Box([-U], [U]), **kw
    )


def scalar_map(p=1.0, slope=1.0, feed=1.0, size=1.0):
    return SmoothAbstraction(
        p=lambda z: p * z,
        slope=lambda z: np.array([[slope]]),
        feed=lambda z: feed * z,
        drift=lambda z: 0 * z,
        states=Box([-size], [size]),
    )


GIVEN = dict(rate=1.0, M=[[1.0]], C=[[1.0]], vertices=[[[-1.0]]])


def test_mistakes_of_the_user_are_refused():
    """Each of these once gave a bound that the simulated error breaks."""
    assert design_interface(scalar(), scalar_map(), **GIVEN).output_bound(0.1) == 0.1
    with pytest.raises(ValueError, match="outside the input set"):
        design_interface(scalar(U=0.5), scalar_map(), **GIVEN)
    with pytest.raises(ValueError, match="disturbances"):
        design_interface(scalar(n_w=1), scalar_map(), **GIVEN)
    with pytest.raises(ValueError, match="output map"):
        design_interface(scalar(output_map=lambda x: 5 * x), scalar_map(), **GIVEN)
    with pytest.raises(ValueError, match="slope"):
        design_interface(scalar(), scalar_map(p=3, slope=1, feed=3), **GIVEN)
    with pytest.raises(ValueError, match="slope"):
        design_interface(scalar(), scalar_map(p=3, slope=0, feed=3), delta=None, **GIVEN)
    with pytest.raises(CertificateError, match="do not describe"):
        design_interface(scalar(a=1.0), scalar_map(feed=-1), **GIVEN)
    with pytest.raises(CertificateError, match="do not describe"):  # open-loop vertices with a gain
        design_interface(scalar(), scalar_map(), K=[[0.5]], **GIVEN)
    with pytest.raises(ValueError, match="Dp is zero"):
        square = replace(
            scalar_map(), p=lambda z: z**2, slope=lambda z: np.array([[2 * z[0]]]),
            feed=lambda z: z**2,
        )  # fmt: skip
        design_interface(scalar(), square, **GIVEN)


def test_guarantee_lists_what_is_not_proven():
    D = design_interface(scalar(), scalar_map(), **GIVEN)
    facts = {a.name: a.certified for a in D.as_abstraction(0.1).guarantees[0].assumptions}
    for name in ("vertices", "output", "concrete_inputs", "invariance_equation"):
        assert facts[name] is False
    facts = {a.name for a in two_input_design()[1].as_abstraction(0.1).guarantees[0].assumptions}
    assert not facts & {"vertices", "output", "concrete_inputs", "region"}


def test_error_must_stay_in_the_region():
    """A bounded state set counts as a region; every bound checks it."""
    D = design_interface(scalar(state=1.2), scalar_map(), **GIVEN)
    assert not D.plan_error([0, 100], [[0], [1]]).certified
    for bound in (
        lambda: D.output_bound(0.5),
        lambda: D.as_abstraction(0.5),
        lambda: D.plan_error([0, 1], [[1], [1]], w0=0.5),
    ):
        with pytest.raises(CertificateError, match="leave the region"):
            bound()
    assert D.plan_error([0, 1], [[0], [0]], w0=0.5).largest == 0.5
    with pytest.raises(CertificateError, match="leave the region"):
        design_interface(scalar(state=1), scalar_map(size=5), **GIVEN).output_bound(0.0)


def test_growth_uses_the_open_loop_rate():
    s = BilinearSystem([[-1.05]], [[[1.0]]], [[1.0]], [1.0], [[1.0]], Box([0], [1]))
    a = equilibrium_abstraction(s)
    assert a.growth(np.eye(1), 1.5) == pytest.approx(2 / 0.05)  # not 2 / 1.5
    assert a.growth(np.eye(1), 0.01) == pytest.approx(2 / 0.05)
    s = two_inputs()
    assert equilibrium_abstraction(s).growth(np.diag([1.0, 1e4, 1e8]), 1.0) is None


def test_unstable_linear_system_with_a_gain():
    s = BilinearSystem([[1.0]], [[[0.0]]], [[1.0]], [0.0], [[1.0]], Box([-1], [1]))
    D = design_interface(
        s, equilibrium_abstraction(s), rate=1.0, M=[[1.0]], K=[[-3.0]], delta=None
    )  # fmt: skip
    assert D.output_bound(0.1) == pytest.approx(0.1)
    plan = D.plan_error([0, 1], [[0], [0.1]])
    assert plan.certified and plan.largest == pytest.approx(0.1 * (1 - np.exp(-1)))


def test_maps_without_a_finite_slope_are_refused():
    root = replace(
        scalar_map(), p=np.sqrt, feed=np.sqrt, states=Box([0], [1]),
        slope=lambda z: np.array([[0.5 / np.sqrt(z[0])]]),
    )  # fmt: skip
    with np.errstate(divide="ignore"), pytest.raises(ValueError, match="finite"):
        design_interface(scalar(), root, **GIVEN)


@pytest.mark.parametrize(
    "p, slope, lo, hi",
    [
        (np.tanh, lambda z: 1 / np.cosh(np.clip(z, -300, 300)) ** 2, -1e4, 1e4),  # wide box
        (lambda z: z - 1e6, lambda z: 1 + 0 * z, 1e6, 1e6 + 1e-4),  # narrow box far from zero
        (lambda z: 1e6 + 10 * z, lambda z: 10 + 0 * z, -1, 1),  # large offset
        (np.tanh, lambda z: 1 / np.cosh(np.clip(z, -300, 300)) ** 2, -1e6, 1e6),
    ],
)
def test_correct_slopes_pass_in_any_units(p, slope, lo, hi):
    a = SmoothAbstraction(
        p, lambda z: slope(z).reshape(1, 1), p, lambda z: 0 * z, Box([lo], [hi])
    )  # fmt: skip
    kw = dict(GIVEN, delta=None)
    design_interface(scalar(U=1e9), a, **kw)
    with pytest.raises(ValueError, match="slope"):
        design_interface(scalar(U=1e9), replace(a, slope=lambda z: 0.9 * a.slope(z)), **kw)


def test_decay_check_accepts_mixed_units_and_kinks():
    # x1 around 1e7, x2 an angle: x2' = -2 x2 - 3 sin x2 + u
    f = ContinuousTimeSystem(
        lambda x, u, w: np.stack(
            [-2 * x[:, 0] + 2e7, -2 * x[:, 1] - 3 * np.sin(x[:, 1]) + u[:, 0]], axis=1
        ),
        Box([-np.inf] * 2, [np.inf] * 2), Box([-5], [5]), output_map=lambda x: x[..., 1:],
    )  # fmt: skip
    a = SmoothAbstraction(
        p=lambda z: np.array([1e7, z[0]]),
        slope=lambda z: np.array([[0.0], [1.0]]),
        feed=lambda z: 2 * z + 3 * np.sin(z),
        drift=lambda z: 0 * z,
        states=Box([-0.3], [0.3]),
    )
    R = Box([-np.inf, -0.5], [np.inf, 0.5])
    V = jacobian_vertices([[-2, 0], [0, -5]], [[-2, 0], [0, -4.6]])
    D = design_interface(f, a, rate=2.0, M=np.eye(2), C=[[0, 1]], vertices=V, region=R)
    assert D.output_bound(0.1) == pytest.approx(0.05)

    # not differentiable at p, but item 2 holds with w = -3 and w = 3
    def swirl(x, u, w):
        q = x[:, :2]
        r2 = np.maximum(np.sum(q**2, axis=1), 1e-300)
        k = 3 * (q[:, 0] ** 2 - q[:, 1] ** 2) / r2
        return np.stack([-q[:, 0] - k * q[:, 1], -q[:, 1] + k * q[:, 0], u[:, 0] - x[:, 2]], axis=1)

    f = ContinuousTimeSystem(
        swirl, Box([-np.inf] * 3, [np.inf] * 3), Box([-1], [1]), output_map=lambda x: x[..., 2:]
    )
    a = SmoothAbstraction(
        p=lambda z: np.array([0, 0, z[0]]),
        slope=lambda z: np.array([[0.0], [0], [1]]),
        feed=lambda z: z,
        drift=lambda z: 0 * z,
        states=Box([-1], [1]),
    )
    V = [np.array([[-1.0, -k, 0], [k, -1, 0], [0, 0, -1]]) for k in (-3, 3)]
    design_interface(f, a, rate=1.0, M=np.eye(3), C=[[0, 0, 1]], vertices=V)


@pytest.mark.parametrize("fast", [3, 30, 1e2, 1e4])
def test_narrow_unstable_direction_is_found(fast):
    R = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    A = R @ np.diag([1.0, -fast]) @ R.T
    f = ContinuousTimeSystem(
        lambda x, u, w: x @ A.T + u, Box([-np.inf] * 2, [np.inf] * 2), Box([-1e6] * 2, [1e6] * 2)
    )
    a = linear_abstraction(np.eye(2), -A, np.zeros((2, 2)), Box([-1, -1], [1, 1]))
    with pytest.raises(CertificateError, match="do not describe"):
        design_interface(f, a, rate=1.0, M=np.eye(2), C=np.eye(2), vertices=[-np.eye(2)])


def test_decay_check_respects_the_input_set():
    f = ContinuousTimeSystem(
        lambda x, u, w: x + np.clip(u, -2, 2), Box([-np.inf], [np.inf]), Box([-2], [2])
    )
    kw = dict(rate=2.0, M=[[1.0]], C=[[1.0]], vertices=[[[-2.0]]], K=[[-3.0]])
    D = design_interface(f, scalar_map(feed=-1), **kw)
    assert D.output_bound(0.1) == pytest.approx(0.05)


def test_wrong_slopes_are_found_in_any_units():
    a = SmoothAbstraction(
        p=lambda z: np.array([1e3 * z[0], z[0]]),
        slope=lambda z: np.array([[1e3], [0.0]]),
        feed=lambda z: z,
        drift=lambda z: 0 * z,
        states=Box([-1], [1]),
    )
    f = ContinuousTimeSystem(
        lambda x, u, w: np.stack([1e3 * u[:, 0] - x[:, 0], u[:, 0] - x[:, 1]], axis=1),
        Box([-np.inf] * 2, [np.inf] * 2), Box([-1], [1]), output_map=lambda x: x[..., 1:],
    )  # fmt: skip
    kw = dict(rate=1.0, M=np.diag([1e-8, 1]), C=[[0, 1]], vertices=[-np.eye(2)], delta=None)
    with pytest.raises(ValueError, match="slope"):
        design_interface(f, a, **kw)
    right = replace(a, slope=lambda z: np.array([[1e3], [1.0]]))
    D = design_interface(f, right, **kw)
    assert "slope" not in {x.name for x in D.as_abstraction(0.1).guarantees[0].assumptions}
    with pytest.raises(ValueError, match="growth"):
        design_interface(f, replace(right, growth=lambda M, rate: np.nan), **kw).output_bound(1.0)
    # rounding hides the slope: this is said, not passed over
    far = replace(
        scalar_map(slope=0.1), p=lambda z: z - 1e6, feed=lambda z: z - 1e6,
        states=Box([1e6], [1e6 + 1e-6]),
    )  # fmt: skip
    D = design_interface(scalar(), far, **GIVEN)
    assert "slope" in {x.name for x in D.as_abstraction(0.1).guarantees[0].assumptions}


def test_sets_other_than_boxes():
    from ddma.core import FiniteSet

    line = Box([-np.inf], [np.inf])
    f = ContinuousTimeSystem(lambda x, u, w: u - x, line, FiniteSet([[-1.0], [0.0], [1.0]]))
    a = replace(scalar_map(), feed=lambda z: np.zeros(1), p=lambda z: 0 * z)
    a = replace(a, slope=lambda z: np.zeros((1, 1)))
    design_interface(f, a, delta=None, **GIVEN)
    with pytest.raises(ValueError, match="outside the input set"):
        design_interface(f, scalar_map(), **GIVEN)
    with pytest.raises(TypeError, match="Box"):
        design_interface(
            f, a, correction=True, input_matrix=lambda x: np.eye(1), delta=None, **GIVEN
        )  # fmt: skip


def test_badly_scaled_certificates_are_refused():
    with pytest.raises(CertificateError):
        vertex_certificate([np.diag([-1e10, 0.5])], [[0.0, 1.0]], 1.0, M=np.eye(2))
    with pytest.raises(CertificateError):
        vertex_certificate([[[-1e10]]], [[1.0]], 1.0, M=[[0.1]])


def test_simulation_sees_short_pulses_and_repeated_breaks():
    s = two_inputs()
    D = design_interface(
        s, equilibrium_abstraction(s), rate=1.0, M=3 * np.eye(3), delta=None
    )  # fmt: skip

    def bump(t, z):
        return np.array([0.4 * np.exp(-((t - 50) ** 2)), 0])

    r = D.simulate(s.steady_state([0, 0]), [0, 0], bump, 100.0, n_eval=11, rtol=1e-7)
    assert r["x_hat"][-1, 0] == pytest.approx(0.4 * np.sqrt(np.pi), rel=1e-5)
    r = D.simulate(s.steady_state([0, 0]), [0, 0], bump, 2.0, breaks=[1.0, 1.0], n_eval=5)
    assert len(r["t"]) == 5


def test_record():
    s, D = two_input_design()
    A = D.as_abstraction(0.2, w0=0.05)
    assert A.relation.witness.delta == pytest.approx(0.2)
    assert A.guarantees[1].claim.value == pytest.approx(0.2)
    assert A.relation.left == "abstract"
    x = s.steady_state([0.1, 0.1])
    assert A.relation.witness.contains(x, [0.1, 0.1])
    assert not A.relation.witness.contains(x + 1, [0.1, 0.1])
    assert np.allclose(A.relation.interface.concrete_inputs(x, [0.1, 0.1], [0, 0]), [0.1, 0.1])
    small = D.abstract_system()
    v = np.array([0.3, -0.2])
    assert np.allclose(small.rhs([0.1, 0.1], v), v / D.gain([0.1, 0.1]))
    assert isinstance(A.to_dict(), dict)


def test_wrong_use_is_refused():
    s = two_inputs()
    a = equilibrium_abstraction(s)
    M = 3 * np.eye(3)
    with pytest.raises(ValueError, match="gain K"):
        design_interface(s, a, rate=1.0, M=M, K=np.ones((2, 3)))
    with pytest.raises(ValueError, match="inside the input set"):
        equilibrium_abstraction(s, Box([-2, -1], [1, 1]))
    with pytest.raises(ValueError, match="positive"):
        design_interface(s, a, rate=1.0, M=M, delta=lambda z: z[0])
    with pytest.raises(ValueError, match="unit_gain"):
        design_interface(s, a, rate=1.0, M=M, delta="other")
    with pytest.raises(TypeError):
        design_interface(object(), a, rate=1.0)
    with pytest.raises(ValueError, match="shapes"):
        replace(s, N=np.zeros((2, 2, 2)))
    D = two_input_design()[1]
    with pytest.raises(ValueError, match="leaves"):
        D.plan_error([0, 1], [[0, 0], [2, 0]])
    with pytest.raises(ValueError, match="increase"):
        D.plan_error([0, 0], [[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="nonnegative"):
        D.output_bound(-1.0)


# ----------------------------------------------------------------------------- the papers


def test_moment():
    A, B, C = np.diag([-1.0, -2]), np.ones((2, 1)), np.ones((1, 2))
    S, L = np.array([[0.0, 1], [-1, 0]]), np.array([[1.0, 0]])
    CPi, Pi = moment(A, B, C, S, L)
    assert np.allclose(Pi @ S, A @ Pi + B @ L)
    # the transfer function 1/(s+1) + 1/(s+2) at s = i, on the eigenvector (1, i) of S
    g = 1 / (1j + 1) + 1 / (1j + 2)
    assert np.allclose(CPi @ [1, 1j], g)
    with pytest.raises(ValueError, match="common eigenvalue"):
        moment(A, B, C, [[-1.0]], [[1.0]])


def test_converter_numbers():
    D = niu.paper_design()
    z = np.linspace(0, 0.95, 191)
    one = max(niu.theta(D, t, lambda _: 1.0) for t in z)
    two = [niu.theta(D, t, niu.delta_paper) for t in z]
    assert one == pytest.approx(1753.2, abs=0.1)
    assert max(two) == pytest.approx(12.35, abs=0.01) and np.argmax(two) == 0
    assert np.sqrt(1 / 0.26) * max(two) * 60 == pytest.approx(1453.22, rel=1e-3)
    levels = [niu.converter().steady_state(t)[3] for t in niu.travel(niu.XI0)]
    assert np.allclose(np.delete(levels, 2), niu.LEVELS, atol=0.02)
