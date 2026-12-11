"""Symbolic models of incrementally forward complete systems (Zamani et al. 2012)."""

import numpy as np
import pytest

from ddma import benchmarks, reach_avoid, safety
from ddma import comparison as cmp
from ddma.benchmarks import vehicle_maze as vm
from ddma.comparison import Budget, run_method
from ddma.comparison._core import sampled_entry
from ddma.core import Box
from ddma.methods.forward_complete import (
    build_symbolic_model,
    linear_beta,
    linear_gamma,
    lipschitz_beta,
)

pytest.importorskip("scipy")

TAU = 0.3
INPUTS = np.array([[0.6, 0.6], [0.6, -0.6], [0.6, 0.0], [-0.6, 0.0], [0.0, 0.0]])


def vehicle_step(X, u):
    return vm.flow(X, np.broadcast_to(u, (len(X), 2)), TAU)


def vehicle_beta(r, t, u=None):
    # Sec. 5 of the source with c = max |v0| / cos(alpha) over |v0| <= 1, |delta| <= 1
    return (1 + np.sqrt(1 + (0.5 * np.tan(1.0)) ** 2) * t) * float(np.max(r))


def small_model(eta=0.2, eps=None, theta=None, **kw):
    D = Box([0.0, 0.0, -1.0], [2.0, 2.0, 1.0])
    return build_symbolic_model(
        vehicle_step, D, INPUTS, vehicle_beta, eta=eta, tau=TAU, eps=eps, theta=theta, **kw
    )


def _succ_range_has(m, q, j, idx):
    return np.all((m.first[q, j] <= idx) & (idx <= m.last[q, j]))


@pytest.mark.parametrize("eta, eps, theta", [(0.2, 0.2, 0.2), (0.2, 0.25, 0.3)])
def test_theorem_4_1_matching_successor(eta, eps, theta):
    # for x within eps of an enabled lattice point q, the successor of x has a successor q'
    # of q within eps (both halves of Thm. 4.1 use this step)
    m = small_model(eta, eps, theta)
    rng = np.random.default_rng(0)
    shape = np.array(m.X.shape)
    origin = m.points[0]
    checked = 0
    for _ in range(8000):
        q = rng.integers(m.n_states)
        j = rng.integers(m.n_inputs)
        if not m.enabled[q, j]:
            continue
        x = m.points[q] + rng.uniform(-eps, eps, 3)
        x1 = vehicle_step(x[None], m.inputs[j])[0]
        k = np.rint((x1 - origin) / m.spacing).astype(int)  # nearest lattice point
        assert np.max(np.abs(origin + k * m.spacing - x1)) <= eps + 1e-12
        assert np.all((k >= 0) & (k < shape)) and _succ_range_has(m, q, j, k)
        checked += 1
    assert checked > 500


def test_cell_relation_is_feedback_refinement():
    m = small_model()
    rng = np.random.default_rng(1)
    shape = np.array(m.X.shape)
    for _ in range(2000):
        q = rng.integers(m.n_states)
        j = rng.integers(m.n_inputs)
        if not m.enabled[q, j]:
            continue
        x = m.points[q] + rng.uniform(-0.1, 0.1, 3)  # in the closed cell
        x1 = vehicle_step(x[None], m.inputs[j])[0]
        k = np.array(np.unravel_index(m.index_of(x1)[0], tuple(shape)))
        assert m.index_of(x1)[0] >= 0 and _succ_range_has(m, q, j, k)
    assert m.cell_guarantee().status == "new_unproven"
    assert m.as_abstraction().relation.kind == "feedback_refinement"


def test_parameters_are_checked():
    with pytest.raises(ValueError, match="eta <= eps <= theta"):
        small_model(0.2, 0.1)
    with pytest.raises(ValueError, match="eta <= eps <= theta"):
        small_model(0.2, 0.3, 0.25)
    D = Box([0.0], [1.0])
    with pytest.raises(ValueError, match="needs mu"):
        build_symbolic_model(
            lambda X, u: X, D, [[0.0]], lipschitz_beta(0), eta=0.1, tau=1, gamma=lambda r, t: r
        )
    with pytest.raises(ValueError, match="cover"):
        build_symbolic_model(
            lambda X, u: X, D, [[0.0]], lipschitz_beta(0), eta=0.1, tau=1,
            gamma=lambda r, t: r, mu=0.1, input_set=Box([-1.0], [1.0]),
        )  # fmt: skip


def test_input_points_must_lie_in_the_input_set():
    D = Box([0.0], [1.0])
    with pytest.raises(ValueError, match="cover"):
        build_symbolic_model(
            lambda X, u: X, D, [[-0.1], [0.1], [0.3]], lipschitz_beta(0), eta=0.1, tau=1,
            gamma=lambda r, t: r, mu=0.2, input_set=Box([0.0], [0.4]),
        )  # fmt: skip
    m = build_symbolic_model(
        lambda X, u: X, D, [[0.1], [0.3]], lipschitz_beta(0), eta=0.1, tau=1,
        gamma=lambda r, t: r, mu=0.1, input_set=Box([0.0], [0.4]),
    )  # fmt: skip
    assert np.allclose(m.post_radius, 0.2)  # beta(theta) + gamma(mu)


def test_status_published_only_in_the_source_setting():
    m = small_model(flow_certified=True, beta_certified=True)
    assert m.is_published() and m.guarantee.status in (None, "published")
    assert m.relation.kind == "alternating_simulation" and m.relation.left == "abstract"
    m2 = small_model(eta=[0.2, 0.2, 0.25], flow_certified=True, beta_certified=True)
    assert not m2.is_published() and m2.guarantee.status == "new_unproven"
    m3 = small_model(flow_certified=True, beta_certified=True, disturbance_radius=0.01)
    assert m3.guarantee.status == "new_unproven"
    assert np.allclose(m3.post_radius - m.post_radius, 0.01, atol=1e-8)


def test_linear_beta_gamma_bound_simulations():
    from scipy.integrate import solve_ivp

    A = np.array([[0.0, 1.0], [-2.0, 0.5]])  # unstable: no incremental stability
    B = np.array([[0.0], [1.0]])
    beta, gamma = linear_beta(A), linear_gamma(A, B)
    rng = np.random.default_rng(2)
    for _ in range(30):
        x, y = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)

        def f(t, z, u=u, v=v):
            return np.concatenate([A @ z[:2] + B[:, 0] * u, A @ z[2:] + B[:, 0] * v])

        z = solve_ivp(f, (0, 1.0), np.concatenate([x, y]), rtol=1e-10, atol=1e-12).y[:, -1]
        lhs = np.max(np.abs(z[:2] - z[2:]))
        assert lhs <= beta(np.max(np.abs(x - y)), 1.0) + gamma(abs(u - v), 1.0) + 1e-8
    assert lipschitz_beta(2.0)(0.5, 0.1) == pytest.approx(np.exp(0.2) * 0.5)


def test_paper_example_target_unreachable():
    # the source's parameters: every transition fans out over at least 4 positions per axis,
    # W = [9, 9.5] x [0, 0.5] holds 3, so no state outside W is forced into it (errata)
    D = Box([0.0, 0.0, -np.pi], [10.0, 10.0, np.pi])
    ax = np.arange(-3, 4) * 0.3
    inputs = np.array(np.meshgrid(ax, ax, indexing="ij")).reshape(2, -1).T
    m = build_symbolic_model(
        vehicle_step, D, inputs, lambda r, t, u: (1 + 1.267 * t) * r, eta=0.2, tau=TAU
    )
    assert m.n_states == 51 * 51 * 31
    P = m.points
    W = np.all((P[:, :2] >= [9 - 1e-9, -1e-9]) & (P[:, :2] <= [9.5 + 1e-9, 0.5 + 1e-9]), axis=1)
    assert np.all((m.last - m.first)[m.enabled] >= 3)  # at least 4 lattice positions per axis
    assert reach_avoid(m, W).domain.sum() == W.sum()
    assert safety(m, W).domain.sum() == 0


def test_harness_inside_the_reference():
    # same grid, inputs, target and avoid cells; with the vehicle's growth bound (monotone in
    # the radius) the reference's successors are among this model's, so the winning sets nest
    PTS = list(vm.COURSE_INPUTS)
    B = Budget(
        n_data=1000, cells=5, n_test=1000,
        options={"cells_per_axis": [25, 25, 21], "grid": "centred", "input_axes": [PTS, PTS]},
    )  # fmt: skip
    b = sampled_entry(benchmarks.get("vehicle_reach_course"), B)
    run = run_method("ddma.forward_complete.reach", b, B)
    assert run.status == "ok" and run.guarantee.status == "new_unproven"
    ctx = cmp.Context(b, B)
    out = {}
    for name in ("ddma.symbolic.flow_bound", "ddma.forward_complete.reach"):
        m = cmp.get_method(name)
        out[name] = m.run(cmp.MethodView(b, m.access), cmp.MethodContext(ctx))
    a = out["ddma.forward_complete.reach"].result.controller.domain
    r = out["ddma.symbolic.flow_bound"].result.controller.domain
    assert 0 < a.sum() < r.sum() and not np.any(a & ~r)
