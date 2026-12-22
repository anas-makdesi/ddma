"""Grid abstraction of a random differential equation by its flow without noise (Zamani et al.
2014, R-0109), and the relation kind ``moment_simulation``."""

import dataclasses
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma.benchmarks.random_motion_zamani import pendulum_jacobian
from ddma.core import Box
from ddma.methods import moment_symbolic as ms

ROOT = Path(__file__).resolve().parents[1]
PLANE = Box([-np.inf] * 2, [np.inf] * 2)
A = np.array([[-1.0, 1.5], [-1.5, -1.2]])
B = np.array([[0.0], [1.0]])
F = np.array([[[0.3, 0.0], [0.1, 0.2]]])
G = np.array([[0.1], [0.2]])
M = np.array([[1.3, 0.2], [0.2, 1.0]])
U = np.array([[-1.0], [0.0], [1.0]])


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import tac2014_zamani as module
    finally:
        sys.path.pop(0)
    return module


def linear(**kw):
    args = {"A": A, "B": B, "F": F, "G": G, "state_space": PLANE, "input_space": Box([-1], [1])}
    return core.LinearJumpDiffusion(**{**args, **kw})


def as_functions(system):
    """The same linear system given by functions, without its matrices."""
    return core.JumpDiffusionSystem(
        lambda X, U, W: X @ A.T + U @ B.T,
        PLANE,
        system.input_space,
        lambda X, U, W: np.einsum("iab,kb->kai", F, X) + G,
        1,
    )


@pytest.fixture(scope="module")
def model():
    s = linear()
    c = ms.moment_certificate(s, M=M)
    return ms.build_moment_model(s, c, U, Box([-2, -2], [2, 2]), tau=1.5, spacing=0.1)


# ---------------------------------------------------------------- certificate
def test_certificate_is_the_generator_of_the_gap():
    """LV of V = |x - x'|^2 on the joint system with the same noise is at most -kappa V, with
    equality in the worst direction."""
    s = linear()
    c = ms.moment_certificate(s, M=M)
    joint = core.joint_system(s, s, inputs="same")
    E = np.block([[M, -M], [-M, M]])
    X = np.random.default_rng(0).normal(size=(4000, 4))
    V = core.Quadratic(E)
    ratio = joint.generator(V, X, np.zeros((4000, 1))) / V(X)
    assert ratio.max() <= -c.kappa + 1e-9
    assert ratio.max() == pytest.approx(-c.kappa, abs=1e-3)
    assert c.kappa_flow > c.kappa and c.noise_share > 0
    e = X[:, :2]
    noise = np.einsum("ab,kb->ka", F[0], e)
    assert np.all(c.norm(noise) ** 2 <= c.noise_share * c.norm(e) ** 2 + 1e-9)


def test_a_matrix_is_found_and_checked():
    pytest.importorskip("cvxpy")
    s = linear()
    c = ms.moment_certificate(s, share=0.9)
    assert c.kappa > 0.9 * ms.moment_certificate(s, M=c.M).kappa_flow * 0.5
    again = ms.moment_certificate(s, M=c.M)
    assert again.kappa == pytest.approx(c.kappa)
    with pytest.raises(ValueError, match="no M was found"):
        ms.moment_certificate(linear(A=np.array([[0.1, 0.0], [0.0, -1.0]])))


def test_functions_and_matrices_give_the_same_certificate():
    s = linear()
    c = ms.moment_certificate(s, M=M)
    d = ms.moment_certificate(as_functions(s), M=M, jacobian=(A, A), input_jacobian=(B, B))
    np.testing.assert_allclose(d.F, F, atol=1e-12)
    np.testing.assert_allclose(d.G, G, atol=1e-12)
    assert d.kappa == pytest.approx(c.kappa) and d.input_gain == pytest.approx(c.input_gain)
    x = np.array([[1.0, -2.0], [0.0, 0.0]])
    v = x @ F[0].T + G.T
    np.testing.assert_allclose(c.noise_power(x), np.sum((v @ M) * v, axis=1))


def test_refusals():
    s = linear()
    with pytest.raises(ValueError, match="does not decay"):
        ms.moment_certificate(linear(F=8 * F), M=M)
    with pytest.raises(ValueError, match="jumps"):
        ms.moment_certificate(linear(jumps=(core.LinearJump(1.0, np.eye(2)),)), M=M)
    with pytest.raises(ValueError, match="bounds on the Jacobian"):
        ms.moment_certificate(as_functions(s), M=M)
    with pytest.raises(ValueError, match="its own Jacobians"):
        ms.moment_certificate(s, M=M, jacobian=(A, A))
    with pytest.raises(ValueError, match="positive definite"):
        ms.moment_certificate(s, M=-M)
    with pytest.raises(ValueError):
        ms.moment_certificate(linear(E=np.eye(2), disturbance=Box([-1, -1], [1, 1])), M=M)
    odd = core.JumpDiffusionSystem(
        lambda X, U, W: X @ A.T + U @ B.T,
        PLANE,
        Box([-1], [1]),
        lambda X, U, W: np.sin(X)[:, :, None],
        1,
    )
    with pytest.raises(ValueError, match="affine in the state"):
        ms.moment_certificate(odd, M=M, jacobian=(A, A))
    by_input = core.JumpDiffusionSystem(
        lambda X, U, W: X @ A.T + U @ B.T,
        PLANE,
        Box([-1], [1]),
        lambda X, U, W: (X * (1 + U))[:, :, None],
        1,
    )
    with pytest.raises(ValueError, match="must not depend on the input"):
        ms.moment_certificate(by_input, M=M, jacobian=(A, A))
    c = ms.moment_certificate(s, M=M)
    D = Box([-1, -1], [1, 1])
    for bad in (
        {"tau": 0.0, "spacing": 0.1},
        {"tau": 1.0, "spacing": 0.0},
        {"tau": 1.0, "spacing": 1e-5},
    ):
        with pytest.raises(ValueError):
            ms.build_moment_model(s, c, U, D, **bad)
    d = ms.moment_certificate(as_functions(s), M=M, jacobian=(A, A), region=D)
    with pytest.raises(ValueError, match="region"):
        ms.build_moment_model(s, d, U, Box([-2, -2], [2, 2]), tau=1.0, spacing=0.1)


# ---------------------------------------------------------------- the noise of one period
def test_noise_gap_is_exact_for_a_linear_system(model):
    """Against the joint system of the run and the flow without noise, and by simulation."""
    s, c = model.system, model.certificate
    x, u = np.array([1.0, -0.5]), np.array([1.0])
    exact = ms._linear_gap(s, c, x, u, 1.5)[0]
    _, X = s.simulate(np.random.default_rng(1), x, 1.5, 300, inputs=u, runs=20000)
    mean, _ = s.moments(x, 1.5, u=u)
    assert np.mean(c.norm(X[-1] - mean) ** 2) == pytest.approx(exact, rel=0.05)
    # the largest value over the grid is at a corner
    q = model.points[::7]
    assert max(ms._linear_gap(s, c, q, u, 1.5).max() for u in U) <= model.noise_gap + 1e-12


def test_bound_for_functions_is_above_the_exact_value():
    s = linear()
    c = ms.moment_certificate(s, M=M)
    X = np.random.default_rng(2).uniform(-2, 2, (200, 2))
    for tau, u in itertools.product((0.2, 1.5, 6.0), U):
        end, h, top, inside = ms._along_flow(as_functions(s), c, X, u, tau, 200)
        exact = ms._linear_gap(s, c, X, u, tau)
        assert np.all(h >= exact * (1 - 1e-6)) and inside.all()
        assert np.median(h / exact) < 4
        np.testing.assert_allclose(end, [s.moments(x, tau, u=u)[0] for x in X], atol=1e-6)
        assert np.all(top >= c.noise_power(X) - 1e-12)


# ---------------------------------------------------------------- the relation
def test_related_random_states_stay_related(model):
    """One step from random starts at the edge of the relation: the average gap of the next
    states is at most the radius (the statement of the relation, by simulation)."""
    c, r = model.certificate, model.radius
    rng = np.random.default_rng(3)
    runs = 4000
    for q in rng.choice(np.flatnonzero(np.all(model.successor >= 0, 1)), 6):
        for p in range(3):
            d = rng.normal(size=2)
            sides = rng.choice([-1, 1], size=(runs, 1)) if p else np.ones((runs, 1))
            x = model.points[q] + r * d / c.norm(d) * sides
            assert model.relation().witness.contains(x, q)
            _, X = model.system.simulate(rng, x, model.tau, 60, inputs=U[p])
            gap = model.relation().witness.distance(X[-1], model.successor[q, p])
            assert gap <= r


def test_smallest_radius_closes_the_step(model):
    c = model.certificate
    rho = np.exp(-c.kappa * model.tau / 2)
    step = rho * model.radius + np.sqrt(model.noise_gap) + c.rounding(model.spacing)
    assert step == pytest.approx(model.radius, rel=1e-8) and step <= model.radius
    room = c.max_spacing(model.epsilon, model.tau, model.noise_gap)
    assert room == pytest.approx(0.1, rel=1e-6)
    # corners of a cell, the maximum norm, and the input term
    e = np.array(list(itertools.product((-0.05, 0.05), repeat=2)))
    assert c.rounding(0.1) == pytest.approx(c.norm(e).max())
    v = np.random.default_rng(0).normal(size=(5000, 2))
    assert np.all(c.alpha_lo * np.abs(v).max(1) <= c.norm(v) + 1e-12)
    more = c.radius(1.5, model.noise_gap, 0.0, 0.1) - c.radius(1.5, model.noise_gap, 0.0)
    assert more == pytest.approx(2 * c.input_gain * 0.1 / c.kappa)
    with pytest.raises(ValueError, match="input Jacobian"):
        dataclasses.replace(c, input_gain=None).radius(1.5, 0.1, 0.1, 0.1)


def test_grid_system_follows_the_flow(model):
    s = model.system
    rng = np.random.default_rng(4)
    for q, p in zip(rng.integers(0, model.n_states, 50), rng.integers(0, 3, 50)):
        end, _ = s.moments(model.points[q], model.tau, u=U[p])
        t = model.successor[q, p]
        if t < 0:
            assert np.any(np.abs(end) > 2.0)
        else:
            assert np.all(np.abs(end - model.points[t]) <= 0.05 + 1e-9)
    assert model.index_of([[0.0, 0.0], [9.0, 0.0]])[1] == -1


def test_record_and_guarantee(model):
    record = model.as_abstraction()
    r = record.relation
    assert r.kind == "moment_simulation" and r.left == "abstract" and not r.two_sided
    assert r.kind_record.transfers["abstract"] == {"control_with_probability"}
    assert record.time_scope.kind == "sampling_instants" and record.time_scope.period == 1.5
    assert record.guarantee.results == ("R-0109",)
    assert record.guarantee.status == "new_unproven"
    with pytest.raises(NotImplementedError, match="no refinement rule"):
        core.refine(lambda q: 0, record)  # the inputs must not react to the real state
    json.dumps(record.to_dict())
    json.dumps(model.certificate.to_dict())
    m = ms.build_moment_model(
        model.system,
        model.certificate,
        U,
        Box([-2, -2], [2, 2]),
        tau=6.0,
        spacing=0.1,
        input_error=0.5,
    )
    assert np.all(m.successor >= 0)
    assert not m.relation().two_sided  # starts far outside the grid have no partner
    assert m.as_abstraction().abstract.initial.n == m.n_states
    assert (
        m.epsilon
        > ms.build_moment_model(
            model.system, model.certificate, U, Box([-2, -2], [2, 2]), tau=6.0, spacing=0.1
        ).epsilon
    )


def test_starts_of_the_random_system(model):
    """The grid system starts only where a start of the random system is near, and the relation
    has two sides only when every start is near a grid point."""
    D = Box([-2, -2], [2, 2])

    def build(X0, **kw):
        args = {"tau": 6.0, "spacing": 0.1, "input_error": 0.5, **kw}
        return ms.build_moment_model(linear(initial=X0), model.certificate, U, D, **args)

    m = build(Box([-2.04, -1], [0, 1]))
    assert m.relation().two_sided
    starts = m.as_abstraction().abstract.initial.points[:, 0].astype(int)
    assert 0 < len(starts) < m.n_states
    inside = m.cells_in(Box([-2.04, -1], [0, 1]))
    assert set(np.flatnonzero(inside)) < set(starts)
    corner = m.points[starts].max(0)
    assert np.all(corner > [0, 1]) and np.all(corner < np.array([0, 1]) + m.epsilon * 1.5)
    assert not build(Box([-2.2, -1], [0, 1])).relation().two_sided
    one = build(core.FiniteSet([[0.51, 0.0]]), tau=1.5)
    near = one.as_abstraction().abstract.initial.points[:, 0].astype(int)
    assert one.index_of([[0.51, 0.0]])[0] in near
    far = one.certificate.norm(one.points[near] - [0.51, 0.0])
    assert far.max() <= one.radius
    with pytest.raises(ValueError, match="no grid point is related"):
        build(Box([50, 50], [51, 51])).as_abstraction()


def test_inputs_are_checked(model):
    D = Box([-2, -2], [2, 2])
    kw = {"tau": 6.0, "spacing": 0.1}
    with pytest.raises(ValueError, match="not in the input set"):
        ms.build_moment_model(model.system, model.certificate, 2 * U, D, **kw)
    with pytest.raises(ValueError, match="from the nearest one"):
        ms.build_moment_model(model.system, model.certificate, U, D, input_error=0.4, **kw)
    with pytest.raises(ValueError, match="substeps"):
        ms.build_moment_model(model.system, model.certificate, U, D, substeps=0, **kw)


def test_a_system_without_inputs():
    none = Box(np.zeros(0), np.zeros(0))
    line = Box([-np.inf], [np.inf])
    s = core.LinearJumpDiffusion(A=[[-1.0]], G=[[0.2]], state_space=line, input_space=none)
    c = ms.moment_certificate(s, M=[[1.0]])
    m = ms.build_moment_model(s, c, np.zeros((1, 0)), Box([-1], [1]), tau=1.0, spacing=0.1)
    assert m.as_abstraction().relation.kind == "moment_simulation"
    assert m.epsilon == pytest.approx(0.287, abs=1e-3)  # the example of R-0109
    assert m.plan([0.3], [0, 0]).average_gap.max() <= m.epsilon


def test_very_fast_systems():
    """Dynamics much faster than the period: exact flows for a linear system, a refusal (not a
    bound of 0) when the Runge-Kutta steps are too long."""

    def scalar(a, f, g):
        line = Box([-np.inf], [np.inf])
        return core.LinearJumpDiffusion(
            A=[[a]],
            B=[[1.0]],
            F=[[[f]]],
            G=[[g]],
            state_space=line,
            input_space=Box([-1], [1]),
        )

    two = linear(
        A=np.diag([-1.0, -1e5]), B=np.array([[0.0], [5e4]]), F=None, G=np.array([[1.0], [0.0]])
    )
    D = Box([-1, -1], [1, 1])
    m = ms.build_moment_model(
        two, ms.moment_certificate(two, M=np.eye(2)), U, D, tau=1.0, spacing=0.5
    )
    assert m.noise_gap == pytest.approx((1 - np.exp(-2)) / 2)
    p = m.plan([0, 0], [2, 2, 1])
    np.testing.assert_allclose(p.points[:, 1], [0, 0.5, 0.5, 0])
    assert np.isfinite(p.average_gap).all() and p.probability_all(1.0) < 0.5

    s = scalar(-1000.0, 0.1, 0.2)
    c = ms.moment_certificate(s, M=[[1.0]])
    m = ms.build_moment_model(s, c, [[0.0]], Box([-1], [1]), tau=1.0, spacing=0.5)
    # the variance in rest: 0.2^2 / (2 * 1000 - 0.1^2)
    assert m.noise_gap == pytest.approx(0.04 / (2000 - 0.01), rel=1e-6)
    assert 0 < 1 - m.plan([0.0], [0, 0]).probability_all(1.0) < 1e-3

    b = benchmarks.get("dc_motor_zamani")
    c = ms.moment_certificate(b.system, M=b.setup["M"])
    m = ms.build_moment_model(b.system, c, [[0.0]], b.setup["domain"], tau=5.0, spacing=0.5)
    p = m.plan([5, 1], [0, 0])
    assert np.isfinite(p.average_gap).all() and p._bounds[2] > 0

    cubic = core.JumpDiffusionSystem(
        lambda X, U, W: -X - X**3 + U,
        Box([-np.inf], [np.inf]),
        Box([-1], [1]),
        lambda X, U, W: np.full((len(X), 1, 1), 0.5),
        1,
    )
    c = ms.moment_certificate(cubic, M=[[1.0]], jacobian=([[-1201.0]], [[-1.0]]),
                              region=Box([-20], [20]))  # fmt: skip
    kw = {"tau": 2.0, "spacing": 0.1}
    with pytest.raises(ValueError, match="increase substeps"):
        ms.build_moment_model(cubic, c, [[0.0]], Box([-20], [20]), **kw)
    everywhere = dataclasses.replace(c, region=None)
    with pytest.raises(ValueError, match="increase substeps"):
        ms.build_moment_model(cubic, everywhere, [[0.0]], Box([-20], [20]), **kw)
    m = ms.build_moment_model(cubic, c, [[0.0]], Box([-20], [20]), substeps=4000, **kw)
    assert np.all(m.successor >= 0)
    assert m.noise_gap == pytest.approx(0.25 * (1 - np.exp(-4)) / 2, rel=1e-3)

    fast = core.JumpDiffusionSystem(
        lambda X, U, W: -1000 * X + U,
        Box([-np.inf], [np.inf]),
        Box([-1], [1]),
        lambda X, U, W: (0.1 * X + 0.2)[:, :, None],
        1,
    )
    c = ms.moment_certificate(fast, M=[[1.0]], jacobian=([[-1000.0]], [[-1000.0]]))
    with pytest.raises(ValueError, match="increase substeps"):
        ms.build_moment_model(fast, c, [[0.0]], Box([-1], [1]), tau=10.0, spacing=0.1)


def test_kind_refuses_what_it_does_not_cover(model):
    good = model.as_abstraction()
    check = good.relation.kind_record.check
    r = good.relation
    with pytest.raises(core.RelationError, match="left"):
        check(good.concrete, good.abstract, dataclasses.replace(r, left="concrete"))
    with pytest.raises(core.RelationError, match="MomentDistance"):
        check(good.concrete, good.abstract, dataclasses.replace(r, output_match=core.Distance()))
    still = core.ContinuousTimeSystem(lambda x, u, w: x @ A.T, PLANE, Box([-1], [1]))
    with pytest.raises(core.RelationError, match="random concrete"):
        check(still, good.abstract, r)
    with pytest.raises(core.RelationError, match="without disturbance"):
        check(linear(E=np.eye(2), disturbance=Box([-1, -1], [1, 1])), good.abstract, r)
    with pytest.raises(core.RelationError):
        check(linear(input_space=Box([-0.5], [0.5])), good.abstract, r)


def test_moment_distance_and_tail():
    d = core.MomentDistance("inf", 2)
    a = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert d.distance(a, [0.0, 0.0]) == pytest.approx(np.sqrt(8.0))
    assert core.MomentDistance("2", 1).distance(a, [0.0, 0.0]) == pytest.approx(2.5)
    assert d.matches(a, [0.0, 0.0], core.Precision(3.0)) and not d.matches(a, [0.0, 0.0])
    assert core.moment_tail(0.1, 0.5) == pytest.approx(0.04)
    assert core.moment_tail(0.1, 0.5, 1) == pytest.approx(0.2)
    assert core.moment_tail(0.1, 0.5, 2, 30) == 1.0
    for bad in ((-1, 1), (1, 0), (1, 1, 0.5), (1, 1, 2, 0)):
        with pytest.raises(ValueError):
            core.moment_tail(*bad)
    with pytest.raises(ValueError):
        core.MomentBall([[0.0]], 1.0, [[-1.0]])
    with pytest.raises(ValueError):
        core.MomentBall([[0.0]], -1.0, [[1.0]])


# ---------------------------------------------------------------- plans
def test_plan_visits_in_order(model):
    A1 = model.cells_in(Box([0.2, 0.0], [2.0, 2.0]))
    A2 = model.cells_in(Box([-2.0, -2.0], [-0.2, 0.0]))
    p = model.plan_visits([0.03, 0.0], [A1, A2], stay=A1, stay_steps=5)
    hit = A1[p.states]
    first = int(np.argmax(hit))
    second = first + int(np.argmax(A2[p.states[first:]]))
    assert hit.any() and A2[p.states[second]] and hit[-6:].all() and second > first
    np.testing.assert_array_equal(
        p.states[1:], [model.successor[q, u] for q, u in zip(p.states, p.choices)]
    )
    np.testing.assert_array_equal(p.signal(1.6), p.inputs[1])
    assert p.signal(0.0, np.zeros((4, 2))).shape == (4, 1)
    with pytest.raises(ValueError, match="no steps"):
        model.plan([0, 0], []).signal(0.0)
    assert model.plan([0, 0], []).probability_all(1.0) == 1.0
    with pytest.raises(ValueError, match="no such plan"):
        model.plan_visits([0, 0], [np.zeros(model.n_states, bool)])
    with pytest.raises(ValueError, match="outside the grid"):
        model.plan([5.0, 0.0], [0])
    with pytest.raises(ValueError, match="at least one set"):
        model.plan_visits([0, 0], [])


def test_plan_bounds_hold_in_simulation(model):
    p = model.plan([0.53, -0.21], [2, 2, 0, 1, 2, 0])
    runs = 4000
    _, X = model.system.simulate(
        np.random.default_rng(5), p.x0, p.times[-1], 6 * 100, inputs=p.signal, runs=runs
    )
    gap = np.abs(X[::100] - p.points[:, None]).max(2)
    assert np.all(np.sqrt(np.mean(gap**2, 1)) <= p.average_gap + 1e-9)
    assert np.all(p.average_gap[1:] <= model.epsilon)
    clean = [p.x0]
    for u in p.inputs:
        clean.append(model.system.moments(clean[-1], model.tau, u=u)[0])
    assert np.all(np.abs(np.array(clean) - p.points).max(1) <= p.flow_gap + 1e-9)
    for level in (1.0, 2.0, 4.0):
        assert np.all(np.mean(gap < level, 1) >= p.probability_at(level) - 0.01)
        assert np.mean(gap.max(0) < level) >= p.probability_all(level) - 0.01
    assert p.probability_all(1e-6) == 0.0 and p.probability_all(50.0) > 0.99
    kushner = 1 - p._kushner(4.0)
    assert np.mean(gap.max(0) < 4.0) >= kushner - 0.01 and kushner > 0
    g = p.run_guarantee(4.0)
    assert g.claim.probability == pytest.approx(1 - p.probability_all(4.0))
    assert p.average_guarantee().claim.value == pytest.approx(p.average_gap.max())
    assert g.time_scope.kind == "sampling_instants"


def test_kushner_bound_counts_the_noise_along_the_plan():
    """One state, noise that does not depend on the state: the exact constants."""
    s = core.LinearJumpDiffusion(
        A=[[-1.0]],
        B=[[1.0]],
        G=[[0.2]],
        state_space=Box([-np.inf], [np.inf]),
        input_space=Box([-1], [1]),
    )
    c = ms.moment_certificate(s, M=[[1.0]])
    assert (c.kappa, c.noise_share) == (pytest.approx(2.0), 0.0)
    m = ms.build_moment_model(s, c, [[0.0]], Box([-1], [1]), tau=1.0, spacing=0.5)
    assert m.noise_gap == pytest.approx(0.04 * (1 - np.exp(-2)) / 2)
    p = m.plan([0.0], [0] * 4)
    want = core.exceedance_bound(0.0, 1.0, 2.0, 0.04, 4.0)
    assert p._kushner(1.0) == pytest.approx(want, rel=1e-6)


# ---------------------------------------------------------------- the examples of the paper
def test_transitions_that_leave_the_region_are_left_out():
    b = benchmarks.get("pendulum_zamani")
    P = np.array([[16.0, 1.5], [1.5, 1.15]])
    kw = {"M": P, "jacobian": pendulum_jacobian(1.0)}
    c = ms.moment_certificate(b.system, region=Box([-1, -np.inf], [1, np.inf]), **kw)
    U7 = b.setup["inputs"][:, None]
    m = ms.build_moment_model(b.system, c, U7, b.setup["domain"], tau=3.0, spacing=0.1)
    q = m.index_of([1.0, 1.0])[0]  # moves up from the edge of the region
    assert np.all(m.successor[q] == -1) and np.mean(m.successor < 0) < 0.05


def test_pendulum_of_the_paper():
    pytest.importorskip("cvxpy")
    b = benchmarks.get("pendulum_zamani")
    for J in pendulum_jacobian(1.0):
        assert np.all(np.isfinite(J))
    with pytest.raises(ValueError, match="does not decay with this M .rate -15.2"):
        ms.moment_certificate(b.system, M=b.setup["M"], jacobian=pendulum_jacobian(1.0))
    c = ms.moment_certificate(
        b.system,
        jacobian=pendulum_jacobian(1.2),
        share=0.95,
        region=Box([-1.2, -np.inf], [1.2, np.inf]),
    )
    m = ms.build_moment_model(
        b.system, c, b.setup["inputs"][:, None], b.setup["domain"], tau=3.0, spacing=0.02
    )
    fine = c.radius(3.0, m.noise_gap, c.rounding(b.setup["spacing"])) / c.alpha_lo
    assert fine < b.reported["precision"]
    W1, W2 = m.cells_in(b.spec.sets["W1"]), m.cells_in(b.spec.sets["W2"])
    p = m.plan_visits([0, 0], [W1, W2], stay=W1, stay_steps=6)
    np.testing.assert_allclose(p.inputs[:3, 0], [1.5, -1.5, 1.5])
    assert not model_is_certified(m)


def model_is_certified(m):
    return all(a.certified is not False for a in m.guarantee.assumptions)


def test_motor_of_the_paper(paper):
    pytest.importorskip("cvxpy")
    b = benchmarks.get("dc_motor_zamani")
    s, P = b.system, b.setup["M"]
    c = ms.moment_certificate(s, M=P)
    assert c.kappa == pytest.approx(40.0, abs=0.01)
    assert paper.best_rate(s.A, s.F, P) == pytest.approx(c.kappa)
    m = ms.build_moment_model(
        s, c, b.setup["inputs"][:, None], b.setup["domain"], tau=0.01, spacing=0.1
    )
    # the paper: precision 1 at the spacing 0.01
    assert c.radius(0.01, m.noise_gap, c.rounding(0.01)) / c.alpha_lo == pytest.approx(
        0.497, abs=1e-3
    )
    assert m.epsilon < 1.0 and 0.12 < c.max_spacing(1.0, 0.01, m.noise_gap) < 0.13
    # Prop. 5.7: at least 79 % without input
    root = paper.bisimulation_function(s.A, s.F, [(5, 5), (5, -5)])
    assert 1 - root - 0.08 == pytest.approx(0.79, abs=0.005)
