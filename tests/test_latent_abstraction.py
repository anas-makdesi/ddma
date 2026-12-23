"""Latent-space abstractions (Reed et al. 2025, R-0120): encoders, bounds, relation, examples."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.benchmarks.latent_examples import (
    OBSTACLE,
    ROTATION_GOAL,
    LidarRoom,
    rotation_3d,
    rotation_6d_step,
    rotation_observation,
)
from ddma.core import Box, DiscreteTimeSystem
from ddma.methods.latent_abstraction import (
    cover_grid,
    encoder_image,
    inclusion_transitions,
    latent_abstraction,
)
from ddma.methods.latent_encoder import SkipNetwork, fit_encoder, random_skip_network
from ddma.numerics.gaussian_process import GaussianProcess
from ddma.numerics.taylor import taylor_variables

NO_INPUT = Box(np.zeros(0), np.zeros(0))


def linear_encoder(M):
    """The encoder h(x) = M x."""
    M = np.atleast_2d(np.asarray(M, float))
    p, n = M.shape
    return SkipNetwork([np.zeros((p, 1))], [np.zeros((1, n)), M], [np.zeros(1), np.zeros(p)])


# ------------------------------------------------------------------------------- encoder
@pytest.mark.parametrize("convex", [True, False])
def test_encoder_derivatives_and_bounds(convex):
    rng = np.random.default_rng(0)
    h = random_skip_network((3, 8, 6, 2), rng, convex=convex, skips=(1,))
    x = rng.uniform(-1, 1, (5, 3))
    G = rng.normal(size=(5, 2))
    _, tape = h.forward(x)
    grads, gx = h.backward(tape, G)

    def loss():
        return float((h(x) * G).sum())

    for P, g in zip(h.parameters(), grads):
        i = tuple(rng.integers(0, s) for s in P.shape)
        old = P[i]
        P[i] = old + 1e-6
        up = loss()
        P[i] = old - 1e-6
        down = loss()
        P[i] = old
        assert (up - down) / 2e-6 == pytest.approx(g[i], abs=1e-7)
    np.testing.assert_allclose(np.einsum("ki,kij->kj", G, h.jacobian(x)), gx, atol=1e-12)
    # values on boxes and on images of boxes under affine maps with an error
    A, r = rng.normal(size=(5, 3, 4)) * 0.2, rng.uniform(0, 0.1, (5, 3))
    lo, hi = h.affine_image(x, A, r)
    for _ in range(300):
        t, e = rng.choice([-1, 1, 0.3], (5, 4)), rng.choice([-1, 1], (5, 3)) * r
        y = h(x + np.einsum("kij,kj->ki", A, t) + e)
        assert np.all((y >= lo) & (y <= hi))
    assert SkipNetwork.from_dict(h.to_dict())(x) == pytest.approx(h(x))


def test_convex_encoder_refuses_negative_weights():
    with pytest.raises(ValueError, match="W >= 0"):
        SkipNetwork([[[-1.0]]], [[[1.0]], None], [[0.0], [0.0]])


def test_lemma_1_counterexample():
    """R-0120, item 10: a network that meets the conditions of Lemma 1 (positive full-rank W, first
    layer and skip injective) maps x1 = 1 and x1 = -1 to one point, and x1 = 0 below it."""
    A = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    out = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1]])
    h = SkipNetwork([np.eye(4), out], [A, A, None], [np.zeros(4), np.zeros(4), np.zeros(2)])
    assert np.linalg.matrix_rank(A) == 3 and np.linalg.matrix_rank(out) == 2
    p = h(np.array([[1.0, 0.2, 0.3], [-1.0, 0.2, 0.3]]))
    np.testing.assert_allclose(p[0], p[1], atol=1e-14)
    y = np.random.default_rng(0).uniform(-3, 3, (1000, 3))
    y[:, 0] = 0
    assert h(y)[:, 0].max() < p[0, 0] - 0.5


def test_training_separates_the_goal():
    S = rotation_3d()

    def goal(x):
        return np.abs(x).max(axis=1) <= 0.5

    def draw(rng, k):
        x = rng.uniform(-1, 1, (k, 3))
        x[: k // 2] *= 0.6
        return x

    fit = fit_encoder(
        lambda x: S.dynamics(x, None, None), draw, 2, (16, 16), rng=np.random.default_rng(0),
        goal=goal, iterations=1200, keep=(0,),
    )  # fmt: skip
    x = np.random.default_rng(1).uniform(-1, 1, (4000, 3))
    z = fit.encoder(x)
    np.testing.assert_allclose(z[:, 0], x[:, 0], atol=1e-14)  # the kept state
    g = goal(x)
    assert (z[g, 1] <= 0).mean() > 0.9 and (z[~g, 1] > 0).mean() > 0.9
    assert fit.encoder.convex and all((W >= 0).all() for W in fit.encoder.W)


# --------------------------------------------------------------------------- abstraction
def missing_transitions(A, step, x):
    """The condition of a feedback refinement relation on the states ``x``: how many cells of
    successors are missing, over all inputs."""
    ptr, succ = A.transitions.rows()
    q, n_p, bad = A.abstract_state(x), len(A.inputs), 0
    for p, u in enumerate(A.inputs):
        r = A.abstract_state(step(x, np.tile(u, (len(x), 1))))
        row = q * n_p + p
        bad += sum(r[i] not in succ[ptr[row[i]] : ptr[row[i] + 1]] for i in range(len(x)))
    return bad


def controlled_system():
    """Two states, one input, a disturbance; the latent coordinate is x1 + x2."""

    def f(x, u, w):
        return np.stack(
            [
                0.5 * x[:, 0] + 0.2 * np.sin(x[:, 1]) + u[:, 0] + w[:, 0],
                0.6 * x[:, 1] + 0 * w[:, 0],
            ],
            axis=1,
        )

    W = Box([-0.05], [0.05])
    return DiscreteTimeSystem(f, Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.5], [0.5]), disturbance=W)


def test_relation_with_inputs_and_disturbance():
    S = controlled_system()
    A = latent_abstraction(
        S, linear_encoder([[1.0, 1.0]]), (12,), 24, inputs=[[-0.5], [0.0], [0.5]],
        unsafe=Box([0.8, 0.8], [1.0, 1.0]),
    )  # fmt: skip
    record = A.as_abstraction(S)
    assert record.relation.kind == "feedback_refinement"
    rng = np.random.default_rng(0)

    def step(x, u):
        return S.dynamics(x, u, rng.choice([-0.05, 0.05, 0.0], (len(x), 1)))

    x = rng.uniform(-1, 1, (3000, 2))
    assert missing_transitions(A, step, x) == 0
    ctrl = A.controller("safety")
    x = np.random.default_rng(1).uniform(-1, 1, (3000, 2))
    x = x[ctrl.contains(x)]
    assert len(x) > 500
    rng = np.random.default_rng(2)
    for _ in range(30):
        u, has = ctrl.safe_inputs(x)
        assert has.all()
        x = S.dynamics(x, u, rng.choice([-0.05, 0.05], (len(x), 1)))
        assert np.all(np.abs(x) <= 1) and not np.any(np.all(x > 0.8, axis=1))
        assert ctrl.contains(x).all()
    assert ctrl.guarantee.claim.specification == "safety"


def test_wrong_transitions_are_found():
    """The check of the relation is not vacuous: it fails for another system's transitions."""
    S = controlled_system()
    A = latent_abstraction(S, linear_encoder([[1.0, 1.0]]), (12,), 24, inputs=[[0.0]])
    B = latent_abstraction(
        S, linear_encoder([[1.0, 1.0]]), (12,), 24, inputs=[[0.0]],
        step=lambda lo, hi, u: taylor_variables(lo, hi) * 0.5,
    )  # fmt: skip
    x = np.random.default_rng(0).uniform(-1, 1, (3000, 2))

    def step(x, u):
        return S.dynamics(x, u, np.zeros((len(x), 1)))

    assert missing_transitions(A, step, x) == 0 and missing_transitions(B, step, x) > 0


def test_labels_cover_all_states_of_a_cell():
    """Goal cells hold goal states only, whatever the hidden coordinate; the source's reading does
    not (R-0120, items 3 and 5)."""

    def f(x, u, w):
        return 0.5 * x

    S = DiscreteTimeSystem(f, Box([-1.0, -1.0], [1.0, 1.0]), NO_INPUT)
    h = linear_encoder([[1.0, 0.0]])
    small, slab = Box([-0.3, -0.3], [0.3, 0.3]), Box([-0.3, -1.0], [0.3, 1.0])
    x = np.random.default_rng(0).uniform(-1, 1, (4000, 2))

    def goal_states(goal, reading):
        A = latent_abstraction(S, h, (40,), 80, goal=goal, goal_reading=reading)
        q = A.abstract_state(x)
        inside = np.all((x >= goal.lo) & (x <= goal.hi), axis=1)
        assert not np.any(inside & ~A.maybe_goal[q])
        return A, A.goal[q], inside

    A, called, inside = goal_states(small, "all states")
    assert not called.any() and A.sound
    A, called, inside = goal_states(small, "image")
    assert (called & ~inside).sum() > 100 and not A.sound
    with pytest.raises(ValueError, match="no guarantee"):
        _ = A.controller("reach_avoid").guarantee
    A, called, inside = goal_states(slab, "all states")
    assert called.sum() > 500 and not np.any(called & ~inside)
    assert A.share(A.answers() == 1) == pytest.approx(1)


def test_thin_and_touching_sets():
    """Sets without width, or that meet X in a face only, are seen by the cells that hold their
    states."""
    X = Box([-1.0, -1.0], [1.0, 1.0])
    S = DiscreteTimeSystem(lambda x, u, w: 0.2 * x, X, NO_INPUT)
    h = linear_encoder([[1.0, 0.0]])
    slab = Box([-0.3, -1.0], [0.3, 1.0])
    for wall, x in ((Box([0.7, -1], [0.7, 1]), [0.7, 0.0]), (Box([1.0, -1], [1.5, 1]), [1.0, 0.0])):
        A = latent_abstraction(S, h, (40,), 40, goal=slab, unsafe=wall)
        assert A.answers()[A.abstract_state(x)][0] != 1
        assert not A.controller("safety").contains(np.array([x]))[0]
    zero = DiscreteTimeSystem(lambda x, u, w: 0 * x, X, NO_INPUT)
    A = latent_abstraction(zero, h, (40,), 40, goal=Box([0.0, 0.0], [0.0, 0.0]))
    assert not (A.answers() == -1).any()
    A = latent_abstraction(S, h, (40,), 40, goal=Box([1.0, -1.0], [1.5, 1.0]))
    assert A.answers()[A.abstract_state([1.0, 0.0])][0] == 0
    A = latent_abstraction(S, h, (9,), 9, goal=Box([0.0, 0.0], [0.0, 0.0]), goal_reading="image")
    assert not A.goal.any()
    outside = Box([0.9, -1.0], [1.5, 1.0]), Box([1.2, -1.0], [2.0, 1.0])
    latent_abstraction(S, h, (9,), 9, goal=outside[0], unsafe=outside[1])  # they overlap outside X
    # a goal state on the face of a wall is not lost
    A = latent_abstraction(S, h, (40,), 40, goal=slab, unsafe=Box([0.3, -1.0], [1.0, 1.0]))
    assert A.answers()[A.abstract_state([0.3, 0.0])][0] != -1


def test_answers_against_simulation():
    """Yes cells reach the goal and avoid the obstacle, no cells never reach it."""
    S = rotation_3d()
    h = linear_encoder(np.eye(3)[:2])  # x3 hidden: the goal set must not depend on it
    goal, wall = Box([-0.4, -0.4, -1.0], [0.4, 0.4, 1.0]), Box([0.5, -1.0, -1.0], [0.7, 0.2, 1.0])
    A = latent_abstraction(S, h, (40, 40), (60, 60, 10), goal=goal, unsafe=wall)
    a = A.answers()
    x = np.random.default_rng(0).uniform(-1, 1, (5000, 3))
    y = a[A.abstract_state(x)]
    done, lost = np.zeros(len(x), bool), np.zeros(len(x), bool)
    for _ in range(30):
        lost |= np.all((x >= wall.lo) & (x <= wall.hi), axis=1) & ~done
        done |= np.all((x >= goal.lo) & (x <= goal.hi), axis=1) & ~lost
        x = S.dynamics(x, None, None)
    assert (y == 1).mean() > 0.5 and (y == -1).mean() > 0.02
    assert done[y == 1].all() and not done[y == -1].any()


def test_arguments():
    S, h = rotation_3d(), linear_encoder(np.eye(3)[:2])
    with pytest.raises(ValueError, match="overlaps"):
        latent_abstraction(S, h, (4, 4), 4, goal=ROTATION_GOAL, unsafe=ROTATION_GOAL)
    with pytest.raises(ValueError, match="do not cover"):
        latent_abstraction(S, h, None, 4, latent_edges=[[-0.5, 0.5], [-1.1, 1.1]])
    with pytest.raises(ValueError, match="goal_reading"):
        latent_abstraction(S, h, (4, 4), 4, goal_reading="sampled")
    with pytest.raises(ValueError, match="input points"):
        latent_abstraction(controlled_system(), linear_encoder([[1.0, 0]]), (4,), 4)
    with pytest.raises(ValueError, match="outside the input set"):
        latent_abstraction(controlled_system(), linear_encoder([[1.0, 0]]), (4,), 4, inputs=[[2.0]])
    P = cover_grid(Box([0.0], [1.0]), 4, Box([0.3], [0.6]))
    assert {0.3, 0.6} <= set(P.edges[0])


# ------------------------------------------------------------------------------ examples
def test_six_states_from_three():
    s = np.random.default_rng(0).uniform(-1, 1, (500, 3))
    S = rotation_3d()
    np.testing.assert_allclose(
        rotation_6d_step(rotation_observation(s)),
        rotation_observation(S.dynamics(s, None, None)),
        atol=1e-7,
    )
    assert np.all(OBSTACLE.lo < OBSTACLE.hi)


def test_lidar_room_bounds():
    rng = np.random.default_rng(0)
    room = LidarRoom()
    from ddma.methods.neural_network import fit_network

    s = rng.uniform(0, 12, (300, 2))
    o = room.observe(s)
    assert o.shape == (300, 26)
    # a ray straight up from (3.5, 2) meets the first wall after 3 units
    assert room.ranges([3.5, 2.0], [3.5, 2.0])[0][0, 6] == pytest.approx(3.0)
    room.controller = fit_network(
        None, o.min(0), o.max(0), (16, 16), rng=rng, iterations=100, batch=64,
        draw=lambda r, k: (o[:64], 0.1 * o[:64, :2]),
    )  # fmt: skip
    h = random_skip_network((26, 8, 2), rng)
    lo = rng.uniform(0, 11.5, (200, 2))
    hi = lo + rng.uniform(0, 0.4, (200, 2))
    r_lo, r_hi = room.ranges(lo, hi)
    m = room.step_model(lo, hi)
    a, b = m.range()
    z_lo, z_hi = encoder_image(h, room.observe_model)(taylor_variables(lo, hi))
    for _ in range(40):
        p = lo + (hi - lo) * rng.choice([0.0, 1.0, rng.random()], lo.shape)
        r = room.ranges(p, p)[0]
        assert np.all((r >= r_lo - 1e-9) & (r <= r_hi + 1e-9))
        y, z = room.step(p), h(room.observe(p))
        assert np.all((y >= a - 1e-9) & (y <= b + 1e-9))
        assert np.all((z >= z_lo - 1e-9) & (z <= z_hi + 1e-9))


# ------------------------------------------------------------------------------- learned
def test_gp_bounds_hold_for_functions_of_known_norm():
    """R-0120, items 7 and 8: a sum of kernels has a known norm."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    C, a, ell = rng.uniform(-1, 1, (30, 3)), rng.normal(size=(30, 2)), [0.8, 1.0, 1.3]
    K = GaussianProcess(C, a, ell, signal=1.3, noise=1e-6).kernel

    def f(z):
        return K(z, C) @ a

    B = np.sqrt(np.einsum("ij,ik,kj->j", a, K(C, C), a))
    for N in (10, 80):
        Z = rng.uniform(-1, 1, (N, 3))
        gp = GaussianProcess(Z, f(Z), ell, signal=1.3)
        assert np.all(gp.norm() <= B)
        z = rng.uniform(-1, 1, (2000, 3))
        assert np.all(np.abs(gp.mean(z) - f(z)) <= gp.error_bound(z, B) + 1e-9)
        for w in (0.02, 0.3):
            lo, hi = gp.box_bounds(z, z + w, B)
            for _ in range(10):
                y = f(z + w * rng.choice([0.0, 1.0, rng.random()], z.shape))
                assert np.all((y >= lo - 1e-9) & (y <= hi + 1e-9))
        with pytest.raises(ValueError, match="at least"):
            gp.error_bound(z, 0.5 * gp.norm())
    assert np.mean(hi - lo) < 2.5  # informative with 80 points


def test_norm_is_not_bounded_by_the_largest_value():
    """R-0120, item 9: |f|_kappa <= sup |f| / inf kappa^(1/2) (`skovbekk2025formal`, Prop. 2) fails
    for f = kappa(0, .) - kappa(1, .) on [0, 1]."""
    pytest.importorskip("scipy")
    z = np.array([[0.0], [1.0]])
    gp = GaussianProcess(z, np.zeros(2), 1.0)
    f = gp.kernel(np.linspace(0, 1, 501)[:, None], z) @ [1.0, -1.0]
    norm = np.sqrt([1.0, -1.0] @ gp.kernel(z, z) @ [1.0, -1.0])
    printed = np.abs(f).max() / np.sqrt(gp.kernel(z, z).min())
    assert norm == pytest.approx(0.887, abs=1e-3) and printed == pytest.approx(0.505, abs=1e-3)
    # the norm on [0, 1] alone is no smaller: the values at 0 and 1 already need it
    assert GaussianProcess(z, f[[0, -1]], 1.0, noise=1e-7).norm()[0] == pytest.approx(norm)


def test_inclusion_transitions_contain_the_known_ones():
    """The transitions from data contain those of the true system on sampled states."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    C = rng.uniform(-1, 1, (12, 2))
    kernel = GaussianProcess(C, np.zeros((12, 1)), (1.0, 0.8)).kernel
    a = 0.25 * rng.normal(size=12)
    B = float(np.sqrt(a @ kernel(C, C) @ a))

    def f(x, u, w):
        return np.stack([kernel(x, C) @ a, 0.9 * x[:, 1]], axis=1)

    X = Box([-1.0, -1.0], [1.0, 1.0])
    S = DiscreteTimeSystem(f, X, NO_INPUT)
    goal, h = Box([-0.4, -1.0], [0.4, 1.0]), linear_encoder([[1.0, 0.0]])
    # the labels need the encoder and the sets, not the dynamics
    labels = latent_abstraction(
        S, h, (30,), (60, 10), goal=goal, step=lambda lo, hi, u: taylor_variables(lo, hi)
    )
    x = rng.uniform(-1, 1, (60, 2))
    gp = GaussianProcess(x, f(x, None, None)[:, :1], (1.0, 0.8))
    A = inclusion_transitions(labels, gp, Box([-1.0], [1.0]), 30, B)
    x = rng.uniform(-1, 1, (4000, 2))
    y = f(x, None, None)
    q, r = A.abstract_state(x), A.abstract_state(y)
    ptr, succ = A.transitions.rows()
    assert all(r[i] in succ[ptr[q[i]] : ptr[q[i] + 1]] for i in range(len(x)))
    assert [a.name for a in A.assumptions] == ["latent_lift", "rkhs_norm", "invariant_domain"]
    with pytest.raises(ValueError, match="unknown concrete"):
        A.as_abstraction(S)


# -------------------------------------------------------------------------- reproduction
@pytest.fixture(scope="module")
def script():
    folder = str(Path(__file__).resolve().parent.parent / "reproductions")
    sys.path.insert(0, folder)
    try:
        import arxiv2025_reed as module
    finally:
        sys.path.remove(folder)
    return module


def test_goal_region_of_the_source(script):
    """The source's reading gives its 100 %, the sound one 0 % (Table 1, first row)."""
    h, S = script.load()["3D"], rotation_3d()
    A = latent_abstraction(S, h, (60, 60), 30, goal=ROTATION_GOAL)
    assert not A.goal.any() and not (A.answers() == 1).any()
    A = latent_abstraction(S, h, (60, 60), 30, goal=ROTATION_GOAL, goal_reading="image")
    x = np.random.default_rng(0).uniform(-1, 1, (50000, 3))
    wrong = A.goal[A.abstract_state(x)] & (np.abs(x).max(axis=1) > 0.2)
    assert wrong.sum() > 100
    assert np.abs(x[wrong]).max() > 0.9  # far outside the goal set


def test_grid_of_the_states(script):
    """Without an encoder the first example is solved on a coarse grid (100 % of X)."""
    S = rotation_3d()
    e = 0.2 * np.exp(np.linspace(0, np.log(5), 11))
    e[-1] = 1.0
    E = [np.r_[-e[::-1], np.linspace(-0.2, 0.2, 5)[1:-1], e]] * 3

    def step(lo, hi):
        return S.dynamics(taylor_variables(lo, hi), None, None)

    assert script.direct(step, S.state_space, E, ROTATION_GOAL, ())[1] == pytest.approx(100)


def test_printed_sampling_radius(script):
    """Prop. 3 as printed (R-0120, item 6): 26 states, one latent coordinate."""
    assert script.printed_radius(1, 26, 1, 200_000, 1e-4) < 1e-6
    rng = np.random.default_rng(0)
    g = rng.standard_normal((200_000, 26))
    r = rng.random(200_000) ** (1 / 26)
    assert 1 - (g[:, 0] / np.linalg.norm(g, axis=1) * r).max() > 0.2
