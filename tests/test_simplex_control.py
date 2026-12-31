"""Control from simplex to simplex (Girard and Martin 2012, `girard2012synthesis`; R-0183)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

from ddma.core import Box, ContinuousTimeSystem, HybridTime, LinearSystem
from ddma.core.geometry.polytope import Polytope
from ddma.methods.simplex_control import (
    AffineCell,
    DerivativeBounds,
    Hybridization,
    Triangulation,
    grid_triangulation,
    invariance_feedback,
    simplex_feedback,
    synthesize,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import tac2012_girard as pend  # noqa: E402


@pytest.fixture(scope="module")
def swing_up():
    return pend.controller(10, 4)


# ------------------------------------------------------------------------ triangulations


@pytest.mark.parametrize("n", [1, 2, 3])
def test_grid_triangulation_fills_the_box(n):
    T = grid_triangulation([[0, 1, 3], [0, 2, 3], [-1, 0, 1]][:n])
    vol = np.abs(np.linalg.det(np.diff(T.points[T.simplices], axis=1)))
    assert np.isclose(vol.sum() / np.prod(np.arange(1, n + 1)), [3, 9, 18][n - 1])
    # a random point lies in the interior of exactly one simplex
    rng = np.random.default_rng(0)
    for x in rng.uniform([0, 0, -1][:n], [3, 3, 1][:n], (50, n)):
        lam = T.barycentric(x, np.arange(T.n_simplices)).min(axis=1)
        assert (lam > 0).sum() == 1
    # outward unit normals: the opposite vertex lies behind the facet
    for s in range(T.n_simplices):
        V = T.vertices(s)
        for j in range(n + 1):
            others = np.delete(V, j, axis=0)
            d = T.normals[s, j] @ (others - V[j]).T
            assert np.all(d > 0) and np.allclose(d, d[0])
            assert np.isclose(np.linalg.norm(T.normals[s, j]), 1)


def test_free_and_glued_grid():
    T = grid_triangulation([[0, 1, 2, 3], [0, 1]], periodic=(0,), free=True)
    assert T.n_simplices == 3 * 4
    # the left side of box 0 is the right side of box 2, moved by -3
    s = next(s for s in range(12) if T.block[s] == 0 and T.option[s] == 0
             and np.sum(T.vertices(s)[:, 0] == 0) == 2)  # fmt: skip
    j = int(np.flatnonzero(T.vertices(s)[:, 0] != 0)[0])
    nb = T.neighbours(s, j)
    assert {int(T.block[t]) for t, _ in nb} == {2} and {int(T.option[t]) for t, _ in nb} == {0, 1}
    for t, i in nb:
        assert np.allclose(T._shift((s, j), (t, i)), [3, 0])
    # two options of one block are never neighbours
    for s in range(12):
        for j in range(3):
            assert all(T.compatible(s, t) for t, _ in T.neighbours(s, j))


def test_triangulation_refuses_bad_input():
    sq = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 2.5]]
    with pytest.raises(ValueError, match="no volume"):
        Triangulation([[0, 0], [1, 1], [2, 2]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="more than two"):
        Triangulation(sq, [[0, 1, 2], [3, 1, 2], [4, 1, 2]])
    with pytest.raises(ValueError, match="shifted"):  # facets of different length
        Triangulation([[0, 0], [1, 0], [0, 1], [5, 0], [5, 2], [6, 0]], [[0, 1, 2], [3, 4, 5]],
                      glue=[0, 1, 2, 0, 2, 3])  # fmt: skip
    with pytest.raises(ValueError, match="3 vertices"):
        Triangulation(sq, [[0, 1]])
    with pytest.raises(ValueError, match="two dimensions"):
        grid_triangulation([[0, 1]] * 3, free=True)
    T = grid_triangulation([[0, 1, 2], [0, 1, 2]])
    with pytest.raises(ValueError, match="not a union"):
        T.inside(Polytope.from_box(Box([0, 0], [1.5, 1])))


# ------------------------------------------------------------------------- one simplex


def _exit_margin(Y):
    """max over |xi|_inf <= 1 of min_i xi . Y_i, by a linear program."""
    k, n = Y.shape
    r = linprog(np.append(np.zeros(n), -1), A_ub=np.hstack([-Y, np.ones((k, 1))]),
                b_ub=np.zeros(k), bounds=[(-1, 1)] * n + [(None, None)])  # fmt: skip
    return -r.fun


def _random_cell(rng, n, m):
    while True:
        V = rng.uniform(-1, 1, (n + 1, n))
        if abs(np.linalg.det(np.diff(V, axis=0))) > 0.2:
            break
    T = Triangulation(V, [np.arange(n + 1)])
    w = rng.uniform(0, 0.3, n)
    W = np.array(list(itertools.product(*zip(-w, w))))
    return T, AffineCell(rng.normal(size=(n, n)), rng.normal(size=(n, m)), rng.normal(size=n), W)


@pytest.mark.parametrize("n, m", [(2, 1), (2, 2), (3, 1)])
def test_simplex_feedback_agrees_with_an_independent_search(n, m):
    """Props. 4.6 and 4.7: the inputs returned satisfy both conditions, and None is returned only
    where a search over a grid of inputs finds nothing either."""
    rng = np.random.default_rng(10 * n + m)
    U = Polytope.from_box(Box([-2.0] * m, [2.0] * m))
    found = 0
    for _ in range(60):
        T, c = _random_cell(rng, n, m)
        V, nrm = T.vertices(0), T.normals[0]
        exits = sorted(rng.choice(n + 1, size=rng.integers(1, n + 1), replace=False).tolist())
        us = simplex_feedback(V, nrm, c, U, exits)

        def blocked(i, u, slack=0.0, c=c, V=V, nrm=nrm, exits=exits):
            v = c.A @ V[i] + c.B @ u + c.a
            return all(nrm[j] @ v + (c.W @ nrm[j]).max() <= slack
                       for j in range(n + 1) if j != i and j not in exits)  # fmt: skip

        def velocities(us, c=c, V=V):
            return np.array([c.A @ V[i] + c.B @ us[i] + c.a + w for i in range(n + 1) for w in c.W])

        if us is not None:
            found += 1
            assert np.all(np.abs(us) <= 2 + 1e-9)
            assert all(blocked(i, us[i], 1e-9) for i in range(n + 1))
            assert _exit_margin(velocities(us)) > 0
        else:
            axis = np.linspace(-2, 2, 9 if m == 2 else 21)
            grid = np.array(list(itertools.product(axis, repeat=m)))
            ok = [[u for u in grid if blocked(i, u)] for i in range(n + 1)]
            if all(ok):  # the exit condition is decided by extreme inputs; try 200 choices
                for _ in range(200):
                    pick = np.array([o[rng.integers(len(o))] for o in ok])
                    assert _exit_margin(velocities(pick)) <= 1e-7
    assert 10 <= found < 60


def test_constant_input_is_preferred():
    T = Triangulation([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    c = AffineCell(np.zeros((2, 2)), np.eye(2), np.zeros(2), np.zeros((1, 2)))
    us = simplex_feedback(
        T.vertices(0), T.normals[0], c, Polytope.from_box(Box([-1, -1], [1, 1])), [0]
    )
    assert us is not None and np.ptp(us, axis=0).max() < 1e-12


# ----------------------------------------------------------------------- hybridization


def test_error_box_of_the_pendulum_holds_and_a_wrong_one_is_seen():
    S, edges = pend.pendulum(4), [np.linspace(0, 2 * np.pi, 9), np.linspace(-1, 1, 3)]
    T = grid_triangulation(edges, periodic=(0,), free=True)
    rng = np.random.default_rng(1)
    for how in ("midrange", "mean"):
        H = Hybridization(S, T, pend.error_bounds, how)
        assert H.violation(rng, 2000) <= 1e-12
        # the box is tight: some error comes close to its edge
        c = H.cell(0)
        x = rng.dirichlet(np.ones(3), 4000) @ T.vertices(0)
        e = [S.rhs(x, np.full((4000, 1), u)) - x @ c.A.T - c.B @ [u] - c.a for u in (-4.0, 4.0)]
        e = np.concatenate(e)[:, 1]
        width = np.ptp(c.W[:, 1])
        assert e.max() > c.W[:, 1].max() - 0.05 * width and e.min() < c.W[:, 1].min() + 0.05 * width

    def half(*a):
        lo, hi = pend.error_bounds(*a)
        return lo / 2, hi / 2

    assert Hybridization(S, T, half).violation(rng) > 1e-3


def test_derivative_bounds_of_prop_3_3_contain_the_exact_box():
    S = pend.pendulum(2)
    T = grid_triangulation([np.linspace(0, 2 * np.pi, 13), np.linspace(-1, 1, 5)])
    one = DerivativeBounds(lambda V: [0, 1], lambda V: [0, 1])  # |sin|, |cos| and slopes <= 1
    H, E = Hybridization(S, T, one, "mean"), Hybridization(S, T, pend.error_bounds, "mean")
    assert H.violation(np.random.default_rng(0)) <= 1e-12
    for s in range(0, T.n_simplices, 7):
        assert H.cell(s).W[:, 1].max() >= E.cell(s).W[:, 1].max() - 1e-12
    with pytest.raises(ValueError, match="mean"):
        Hybridization(S, T, one)


def test_hybridization_refuses_other_systems():
    T = grid_triangulation([[0, 1], [0, 1]])
    X, U = Box([0, 0], [1, 1]), Box([-1], [1])
    square = ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: np.hstack([x[:, 1:], u**3]), state_space=X, input_space=U
    )
    with pytest.raises(ValueError, match="affine in the input"):
        Hybridization(square, T, pend.error_bounds)
    with pytest.raises(TypeError, match="continuous-time"):
        Hybridization(LinearSystem(A=np.eye(2), B=np.ones((2, 1)), state_space=X, input_space=U),
                      T, pend.error_bounds)  # fmt: skip


# ----------------------------------------------------------------------- the controller


def _exact(V, A, B, a, U_vertices):
    return np.zeros(len(a)), np.zeros(len(a))


def _integrator(n, umax=1.0, drift=None):
    d = np.zeros(n) if drift is None else np.asarray(drift, float)
    return ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: u + d,
        state_space=Box([0.0] * n, [3.0] * n),
        input_space=Box([-umax] * n, [umax] * n),
    )


def test_three_dimensions_and_three_inputs():
    T = grid_triangulation([[0, 1, 2, 3]] * 3)
    C = synthesize(_integrator(3), T, Box([1, 1, 1], [2, 2, 2]), _exact)
    assert np.all(C.level >= 0)  # the whole cube
    rng = np.random.default_rng(0)
    for x0 in rng.uniform(0, 3, (8, 3)):
        t, x, cells = C.simulate(x0, t_end=60)
        assert C.target.contains(x[-1], tol=1e-9)
        lev = C.level[cells]
        assert np.all(np.diff(lev) < 0) and lev[-1] == 0
        assert x.min() >= -1e-9 and x.max() <= 3 + 1e-9


def test_drift_stronger_than_the_input():
    T = grid_triangulation([[0, 1, 2, 3]] * 2)
    # pushed to the right faster than the input can hold: no invariant target
    with pytest.raises(ValueError, match="invariant"):
        synthesize(_integrator(2, drift=[1.5, 0]), T, Box([1, 1], [2, 2]), _exact)
    # against the right border the drift is no harm only if the target may be left there: no
    with pytest.raises(ValueError, match="invariant"):
        synthesize(_integrator(2, drift=[1.5, 0]), T, Box([2, 0], [3, 3]), _exact)


def _linear_inputs(b, d, umax, X=3.0):
    b, d, umax = (np.atleast_1d(np.asarray(a, float)) for a in (b, d, umax))
    return ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: u * b + d,
        state_space=Box(np.zeros(len(b)), np.full(len(b), X)),
        input_space=Box(-umax, umax),
    )


@pytest.mark.parametrize(
    "b, d, umax",
    [
        ([1, 1e-5], [0, 0], [1e8, 1e8]),
        ([1, 5e-13], [0, 0], [1, 1e4]),
        ([1e-9, 1e-9], [0, 0], [1, 1]),
        ([1e9, 1e3], [0, 0], [1, 1e-3]),
    ],
)
def test_badly_scaled_systems_get_valid_controllers(b, d, umax):
    """Rows of B that are tiny next to others still count (found by the maths review)."""
    S, T = _linear_inputs(b, d, umax), grid_triangulation([[0, 1, 2, 3]] * 2)
    C = synthesize(S, T, Box([1, 1], [2, 2]), _exact)
    speed = np.abs(np.array(b) * umax)
    for s in np.flatnonzero(C.level > 0):
        assert np.all(np.abs(C.inputs[s]) <= np.array(umax) * (1 + 1e-10))
        for j in set(range(3)) - set(C.exits[s]):
            v = np.delete(C.inputs[s], j, axis=0) * b @ T.normals[s, j]
            assert v.max() <= 1e-10 * speed.max()
    u = C.target_inputs[~np.isnan(C.target_inputs[:, 0])] * b
    p = T.points[~np.isnan(C.target_inputs[:, 0])]
    assert np.all(np.where(p == 1, u, -u) >= -1e-10 * speed.max())


@pytest.mark.parametrize(
    "b, d, umax",
    [
        ([1, 1e-5], [0, 5e-5], [1e8, 1]),  # a small drift, but five times what its input can do
        ([1.0], [1 + 5e-8], [1.0]),
        ([1e-9], [1.5e-9], [1.0]),
        ([1e6], [1e6 + 1], [1.0]),
    ],
)
def test_a_drift_slightly_too_strong_is_refused(b, d, umax):
    T = grid_triangulation([[0, 1, 2, 3]] * len(b))
    with pytest.raises(ValueError, match="invariant"):
        synthesize(_linear_inputs(b, d, umax), T, Box([1.0] * len(b), [2.0] * len(b)), _exact)


def test_one_simplex_with_a_drift_slightly_too_strong():
    T = Triangulation([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    for m, b, d in [(1, 1e6, 1 + 1e-6), (1, 1e10, 1.005), (2, 1e10, 1.005)]:
        B = np.array([[0.0], [b]]) if m == 1 else np.diag([1.0, b])
        c = AffineCell(np.zeros((2, 2)), B, np.array([1.0, -b * d]), np.zeros((1, 2)))
        U = Polytope.from_box(Box([-1.0] * m, [1.0] * m))
        assert simplex_feedback(T.vertices(0), T.normals[0], c, U, [0]) is None


def test_targets_and_domains_that_are_refused():
    S = _linear_inputs([0, 1], [1, 0], [1, 1], X=4.0)
    T = grid_triangulation([[0, 1, 2, 3, 4], [0, 1, 2, 3]], periodic=(0,))
    with pytest.raises(ValueError, match="glued to itself"):
        synthesize(S, T, Box([0, 1], [4, 2]), _exact)
    with pytest.raises(ValueError, match="state space"):
        synthesize(_integrator(1), grid_triangulation([[-1, 0, 1, 2]]), Box([0.0], [1.0]), _exact)
    small = grid_triangulation([np.arange(4) * 1e-5] * 2)
    for lo, hi in [(0.5, 2.5), (1.1, 1.9)]:
        with pytest.raises(ValueError, match="not a union"):
            small.inside(Polytope.from_box(Box([lo * 1e-5] * 2, [hi * 1e-5] * 2)))
    with pytest.raises(ValueError, match="same side"):
        Triangulation([[0.0], [1.0], [2.0]], [[0, 1], [0, 2]])


def _hexagon_example():
    """The example of the method page."""
    S = ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: np.hstack([x[:, 1:], u]),
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-2], [2]),
    )
    e = np.linspace(-1, 1, 9)
    P = Polytope([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]], [0.25] * 6)
    return synthesize(S, grid_triangulation([e, e], free=True), P, _exact)


def test_simulation_sees_short_visits_behind_an_exit():
    C, rng = _hexagon_example(), np.random.default_rng(0)
    starts = [x for x in rng.uniform(-1, 1, (25, 2)) if C.contains([x])[0]]
    for x0 in [[0.23742662, 0.25]] + starts:
        assert C.target.contains(C.simulate(x0, t_end=15)[1][-1], tol=1e-6)


def test_simulation_notices_a_broken_controller_with_small_cells():
    h = 1e-7
    S = ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: h * u,
        state_space=Box([0.0], [3 * h]),
        input_space=Box([-1.0], [1.0]),
    )
    C = synthesize(S, grid_triangulation([np.arange(4) * h]), Box([h], [2 * h]), _exact)
    assert C.target.contains(C.simulate([0.1 * h], t_end=9)[1][-1], tol=1e-12)
    C.target_inputs[:] = 1.0
    with pytest.raises(RuntimeError, match="target was left"):
        C.simulate([1.5 * h], t_end=9)


def test_input_units_do_not_matter():
    X, T = Box([0.0], [3.0]), grid_triangulation([[0, 1, 2, 3]])
    for c in (1e-9, 1.0, 1e9):

        def field(x, u, w=None, c=c):
            assert np.all(np.abs(u) <= c * (1 + 1e-12))  # only inputs in U are used
            return 0.7 - x / 2.1 + u / (1.1 * c)

        S = ContinuousTimeSystem(vector_field=field, state_space=X, input_space=Box([-c], [c]))
        assert np.all(synthesize(S, T, Box([1.0], [2.0]), _exact).level >= 0)
    for size in (1e-10, 1.0):  # never affine, however slow
        S = ContinuousTimeSystem(vector_field=lambda x, u, w=None, a=size: a * u**2, state_space=X,
                                 input_space=Box([-1.0], [1.0]))  # fmt: skip
        with pytest.raises(ValueError, match="affine in the input"):
            Hybridization(S, T, _exact)


def test_other_cuts_of_the_target_are_tried():
    """x2' = u2 - 6 (x1 - 1)(x2 - 1): only the falling diagonal of the target has a feedback."""
    S = ContinuousTimeSystem(
        vector_field=lambda x, u, w=None: np.stack(
            [u[:, 0], u[:, 1] - 6 * (x[:, 0] - 1) * (x[:, 1] - 1)], axis=1),
        state_space=Box([0, 0], [3, 3]), input_space=Box([-1, -1], [2.5, 2.5]))  # fmt: skip

    def bounds(V, A, B, a, U_vertices):  # the extremes over a triangle lie on its sides
        lam = np.linspace(0, 1, 201)[:, None]
        p = np.vstack([lam * V[i] + (1 - lam) * V[(i + 1) % 3] for i in range(3)])
        e = -6 * (p[:, 0] - 1) * (p[:, 1] - 1) - p @ A[1] - a[1]
        return [0, e.min()], [0, e.max()]

    T = grid_triangulation([[0, 1, 2, 3]] * 2, free=True)
    P = Polytope.from_box(Box([1, 1], [2, 2]))
    H = Hybridization(S, T, bounds)
    with pytest.raises(ValueError, match="invariant"):
        invariance_feedback(H, T.inside(P))
    C = synthesize(S, T, P, bounds)
    assert set(T.option[C.target_simplices]) == {1}


def test_table_1_of_the_source():
    """The four entries at N = 10 and 20 that tell the two choices of B_p apart."""
    origin = [[0.0, 0.0]]
    assert pend.controller(10, 4, "midrange").contains(origin)[0]
    assert not pend.controller(10, 3, "midrange").contains(origin)[0]
    assert pend.controller(20, 2, "midrange").contains(origin)[0]
    # with the B_p printed in the source two entries come out differently
    assert not pend.controller(10, 4, "mean").contains(origin)[0]
    assert not pend.controller(20, 2, "mean").contains(origin)[0]


def test_the_pendulum_swings_up(swing_up):
    C = swing_up
    T = C.triangulation
    assert (C.level >= 0).sum() == 768 and len(C.target_simplices) == 6
    # one cut per square
    for b in np.unique(T.block):
        assert len(set(T.option[(T.block == b) & (C.level >= 0)])) <= 1
    # every exit leads to a lower level, and every other facet does not
    for s in np.flatnonzero(C.level > 0):
        for j in range(3):
            low = [t for t, _ in T.neighbours(s, j) if 0 <= C.level[t] < C.level[s]]
            assert bool(low) == (j in C.exits[s])
    rng = np.random.default_rng(3)
    starts = [np.zeros(2)] + [x for x in rng.uniform([0, -np.pi], [2 * np.pi, np.pi], (15, 2))
                              if C.contains([x])[0]]  # fmt: skip
    assert len(starts) > 10
    for x0 in starts:
        t, x, cells = C.simulate(x0, t_end=40)
        assert C.level[cells[-1]] == 0 and np.all(np.diff(C.level[cells]) < 0)
        assert C.target.contains(x[-1], tol=1e-6)
        assert np.all(np.abs(x[:, 1]) <= np.pi + 1e-6)


def test_inputs_and_speeds_at_random_states(swing_up):
    """The true vector field (not its affine model) blocks every facet that is not an exit."""
    C, rng = swing_up, np.random.default_rng(5)
    T, f = C.triangulation, C.hybridization.system.rhs
    for s in rng.choice(np.flatnonzero(C.level > 0), 150, replace=False):
        for j in set(range(3)) - set(C.exits[s]):
            lam = np.insert(rng.dirichlet(np.ones(2)), j, 0.0)
            x = lam @ T.vertices(s)
            u = C.input(s, x)
            assert np.abs(u).max() <= 4 + 1e-9
            assert T.normals[s, j] @ f(x, u) <= 1e-9
    # the target: at its border the speed never points out of it
    V, H = C.target.vertices(), C.target
    for _ in range(300):
        k = rng.integers(H.n_rows)
        on = V[np.abs(V @ H.H[k] - H.k[k]) < 1e-9]
        x = rng.dirichlet(np.ones(len(on))) @ on
        assert H.H[k] @ f(x, C._target_input(x)) <= 1e-9


def test_invariance_feedback_is_nan_outside_the_target(swing_up):
    H, inner = swing_up.hybridization, swing_up.target_simplices
    u = invariance_feedback(H, inner)
    used = np.zeros(len(u), bool)
    used[H.triangulation.simplices[inner]] = True
    assert np.array_equal(~np.isnan(u[:, 0]), used)


def test_closed_loop_as_a_hybrid_system():
    """Border control as a record of the core: steps until an event, x kept at a jump."""
    x1, x2 = np.linspace(0, 2 * np.pi, 21), np.arange(-10, 11) * np.pi / 10
    T = grid_triangulation([x1, x2], periodic=(0,), free=True)
    C = synthesize(pend.pendulum(4), T, pend.target(10), pend.error_bounds)
    step = C.closed_loop()
    H = step.hybrid
    assert step.rule.order == "until_event" and isinstance(step.time, HybridTime)
    assert H.modes.n == 1 + (C.level > 0).sum()
    shifted = [e for e in H.jumps if e.reset is not None]
    assert shifted and all(np.allclose(np.abs(e.reset.b), [2 * np.pi, 0]) for e in shifted)
    rng = np.random.default_rng(0)
    for k in rng.choice(len(H.jumps), 40, replace=False):
        e = H.jumps[k]
        g = e.guard.vertices()
        x = rng.dirichlet(np.ones(len(g))) @ g
        m, y = H.jump((e.source, x), int(k))
        assert m == e.target and (e.reset is not None or np.array_equal(x, y))
    s = next(int(s) for s in np.flatnonzero(C.level == 1))
    x = T.vertices(s).mean(axis=0)
    m, y = H.flow((str(s), x), None, 1e-3)
    assert np.allclose((y - x) / 1e-3, pend.pendulum(4).rhs(x, C.input(s, x)), atol=1e-2)


def test_guarantee(swing_up):
    g = swing_up.guarantee
    assert g.status == "published" and g.results == ("R-0183",)
    assert g.time_scope.all_times and g.conditional()  # floating point
    assert {a.name for a in g.assumptions} == {
        "disturbance_bounds", "floating_point", "glued_facets"}  # fmt: skip
    plain = synthesize(_integrator(2), grid_triangulation([[0, 1, 2, 3]] * 2),
                       Box([1, 1], [2, 2]), _exact)  # fmt: skip
    assert "glued_facets" not in {a.name for a in plain.guarantee.assumptions}


def test_simulation_refuses_a_start_outside(swing_up):
    out = np.flatnonzero((swing_up.level < 0))
    T = swing_up.triangulation
    x = next(c for c in (T.vertices(s).mean(axis=0) for s in out) if not swing_up.contains([c])[0])
    with pytest.raises(ValueError, match="domain"):
        swing_up.simulate(x)
