"""Tests of ddma.methods.multiresolution_bisimulation (Coppola et al. 2025)."""

import dataclasses
from fractions import Fraction

import numpy as np
import pytest

import ddma
from ddma.core import Box
from ddma.core.system.statespace import DiscreteTimeSystem, LinearSystem
from ddma.methods.integer_program import SolverUndecided
from ddma.methods.multiresolution_bisimulation import (
    LocalDistance,
    Mesh,
    MeshTooCoarse,
    ScaledCells,
    cluster_points,
    least_scales,
    multiresolution_bisimulation,
    piecewise,
)

pytest.importorskip("z3")

NO_INPUT = Box(np.zeros(0), np.zeros(0))
SQUARE = Box([-1, -1], [1, 1])
SOURCE_BOX = Box([-0.5, -0.5], [3, 5])


def linear(A, X=SQUARE):
    A = np.asarray(A, float)
    return LinearSystem(A=A, B=np.zeros((len(A), 0)), state_space=X, input_space=NO_INPUT)


ROTATION = linear([[0.4, -0.4], [0.4, 0.4]])


def nonlinear(X=SOURCE_BOX):
    return DiscreteTimeSystem(
        lambda x, u, w: np.column_stack([0.5 * x[:, 0], 0.5 * x[:, 1] + 0.5 * x[:, 0] ** 2]),
        state_space=X,
        input_space=NO_INPUT,
    )


def step(system, x):
    return np.asarray(system.step(x, np.zeros((len(x), 0))), float)


def sample(X, n, seed=1):
    return X.lo + (X.hi - X.lo) * np.random.default_rng(seed).random((n, X.dim))


def grid(X, k):
    axes = [a + (np.arange(k) + 0.5) / k * (b - a) for a, b in zip(X.lo, X.hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, X.dim)


def spec(a, b):
    return lambda p: a * np.linalg.norm(p, axis=1) + b


@pytest.fixture(scope="module")
def rotation():
    return multiresolution_bisimulation(ROTATION, spec(0.3, 0.5), 30)


@pytest.fixture(scope="module")
def leaving():
    return multiresolution_bisimulation(
        nonlinear(), spec(0.3, 0.5), points=grid(SOURCE_BOX, 11), max_refinements=0
    )


def simulate(m, n=400, steps=25, seed=2):
    """Every run stays related to the run of the model until it leaves the box."""
    X = m.mesh.X
    x = sample(X, n, seed)
    q = m.mesh.index_of(x)
    H, s, at = m.mesh._stack
    alive = np.ones(n, bool)
    for _ in range(steps):
        assert np.all(np.linalg.norm(x - m.points[q], axis=1)[alive] <= m.bounds[q][alive] + 1e-9)
        for i in np.flatnonzero(alive):
            r = at == q[i]
            assert np.all(H[r] @ (x[i] - m.points[q[i]]) <= m.scale[r] * s[r] + 1e-9)
        x, q = step(m.system, x), m.successor[q]
        alive &= np.all((x >= X.lo) & (x <= X.hi), axis=1)
    return alive


# ------------------------------------------------------------------------------------- mesh


def exact_cover(mesh, x):
    """Every row of x lies in a cell, in exact arithmetic."""
    for v in x:
        v = [Fraction(float(a)) for a in v]
        assert any(
            all(
                sum(a * (b - Fraction(float(p))) for a, b, p in zip(h, v, point)) <= s
                for h, s in rows
            )
            for point, rows in zip(mesh.points, mesh.rows)
        )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_voronoi_cells_and_their_halves_cover_the_box(dim):
    X = Box([-1.0] * dim, [2.0] * dim)
    mesh = Mesh.voronoi(X, sample(X, 12))
    x = sample(X, 60, 5)
    exact_cover(mesh, x)
    nearest = np.argmin(np.linalg.norm(x[:, None] - mesh.points[None], axis=2), axis=1)
    assert np.array_equal(mesh.index_of(x), nearest)
    cut, old = mesh.split([0, 3, 3])
    assert cut.n_cells == 14 and list(old[-2:]) == [0, 3]
    exact_cover(cut, x)
    # a half lies in the cell it comes from
    for q in range(cut.n_cells):
        V, hs = cut.vertices(q), mesh.halfspaces(old[q])
        assert np.all(V @ hs[:, :-1].T + hs[:, -1] <= 1e-9)
    assert all(s > 0 for rows in cut.rows for _, s in rows)


def test_a_missing_neighbour_makes_cells_larger_never_smaller(monkeypatch):
    import ddma.methods.multiresolution_bisimulation as module

    near = module._neighbours
    monkeypatch.setattr(module, "_neighbours", lambda P: [v[1:] for v in near(P)])
    exact_cover(Mesh.voronoi(SQUARE, sample(SQUARE, 15)), sample(SQUARE, 100, 3))


def test_points_outside_the_box_are_refused():
    with pytest.raises(ValueError, match="interior"):
        Mesh.voronoi(SQUARE, [[0.0, 0.0], [1.0, 0.0]])


def test_scaled_cell_vertices():
    mesh = Mesh.voronoi(Box([0.0], [4.0]), [[1.0], [3.0]])
    assert np.allclose(np.sort(mesh.vertices(0).ravel()), [0, 2])
    assert np.allclose(np.sort(mesh.vertices(0, 1.5).ravel()), [0, 2.5])
    assert np.allclose(np.sort(mesh.vertices(0, 9.0).ravel()), [0, 4])  # cut off by the box


def test_clusters_are_dense_where_the_bound_is_small():
    p = cluster_points(ROTATION, SQUARE, 60, resolution=spec(1.0, 0.02), seed=3)
    even = cluster_points(ROTATION, SQUARE, 60, seed=3)
    near = lambda c: np.sum(np.linalg.norm(c, axis=1) < 0.4)  # noqa: E731
    assert p.shape == (60, 2) and near(p) > near(even)
    with pytest.raises(ValueError, match="n_points"):
        cluster_points(ROTATION, SQUARE, 11, samples=10)


# ---------------------------------------------------------------------------- least scales


def interval_least(mesh, a, successor, rounds=500):
    """Least scales of x+ = a x (a >= 0) on an interval by repeated maxima from 1."""
    n, first = mesh.n_cells, mesh.first
    H, s, _ = mesh._stack
    theta = np.ones(len(H))
    for _ in range(rounds):
        new = theta.copy()
        for q in range(n):
            x = a * mesh.vertices(q, theta[first[q] : first[q + 1]])
            r = slice(first[successor[q]], first[successor[q] + 1])
            need = ((x - mesh.points[successor[q]]) @ H[r].T / s[r]).max(axis=0)
            new[r] = np.maximum(new[r], need)
        if np.array_equal(new, theta):
            break
        theta = new
    return theta


@pytest.mark.parametrize("a", [0.3, 0.7, 0.9])
def test_least_scales_are_the_least_solution(a):
    X = Box([-1.0], [1.0])
    system = linear([[a]], X)
    mesh = Mesh.voronoi(X, sample(X, 9, 7))
    f = lambda x: step(system, x)  # noqa: E731
    successor = mesh.index_of(f(mesh.points))
    least = least_scales(mesh, f, successor, np.full(9, 5.0), straight=True, margin=1e-9)
    assert least.ok
    assert np.allclose(least.scale, interval_least(mesh, a, successor), rtol=1e-6)


def test_a_cycle_of_two_states():
    # x+ = -0.9 x: the cells of -1/2 and 1/2 are swapped; [-c, 1] and [-1, c] need c >= 0.9
    X = Box([-1.0], [1.0])
    system = linear([[-0.9]], X)
    mesh = Mesh.voronoi(X, [[-0.5], [0.5]])
    f = lambda x: step(system, x)  # noqa: E731
    successor = mesh.index_of(f(mesh.points))
    assert list(successor) == [1, 0]
    least = least_scales(mesh, f, successor, [2.0, 2.0], straight=True, margin=1e-9)
    assert least.ok
    assert np.allclose(least.scale, interval_least_negative(mesh, successor), rtol=1e-6)


def interval_least_negative(mesh, successor):
    system = linear([[-0.9]], mesh.X)
    H, s, _ = mesh._stack
    theta = np.ones(2)
    for _ in range(500):
        for q in (0, 1):
            y = step(system, mesh.vertices(q, theta[q : q + 1]))
            to = successor[q]
            theta[to] = max(theta[to], ((y - mesh.points[to]) @ H[to] / s[to]).max())
    return theta


def test_failure_is_reported_at_the_first_state(rotation):
    f = lambda x: step(ROTATION, x)  # noqa: E731
    mesh = rotation.mesh
    asked = np.full(mesh.n_cells, 10.0)
    ok = least_scales(mesh, f, rotation.successor, asked, straight=True)
    assert ok.ok
    q = int(np.argmax(np.bincount(rotation.successor, minlength=mesh.n_cells) == 0))
    asked[q] = 0.5 * ok.radius[q]
    bad = least_scales(mesh, f, rotation.successor, asked, straight=True)
    assert list(bad.failed) == [q]
    with pytest.raises(ValueError, match="template"):
        least_scales(mesh, f, rotation.successor, asked, template="ball")


# ---------------------------------------------------------------------- search and the proof


def test_first_example_of_the_source(rotation):
    m = rotation
    assert m.rounds == (30,) and m.n_states == 30 and m.two_sided
    assert np.all(m.bounds <= 0.3 * np.linalg.norm(m.points, axis=1) + 0.5)
    m.verify()
    assert simulate(m).all()


def test_refinement_and_both_ways_to_cut():
    for refine in ("voronoi", "cut"):
        m = multiresolution_bisimulation(ROTATION, 0.5, 16, refine=refine)
        assert len(m.rounds) > 1 and m.bounds.max() <= 0.5
        exact_cover(m.mesh, sample(SQUARE, 50))
        m.verify()
        assert simulate(m).all()


def test_system_that_leaves_the_box(leaving):
    m = leaving
    assert not m.two_sided
    after = step(m.system, m.leaves[None])[0]
    assert np.any(after > m.mesh.X.hi) or np.any(after < m.mesh.X.lo)
    m.verify()
    alive = simulate(m)
    assert alive.any() and not alive.all()
    r = m.relation()
    assert r.kind == "simulation" and not r.two_sided


def test_factor_per_cell():
    m = multiresolution_bisimulation(linear([[0.2, 0], [0, 0.2]]), 0.8, points=grid(SQUARE, 3),
                                     template="cell")  # fmt: skip
    m.verify()
    for q in range(m.n_states):  # one number for all rows of a cell
        assert np.ptp(m.scale[m.mesh.first[q] : m.mesh.first[q + 1]]) == 0


def test_step_map_in_pieces():
    def f(x, u, w):
        return np.column_stack([
            0.8 * x[:, 0],
            piecewise(x[:, 1] * x[:, 1] - 0.25, 3.2 * x[:, 1] ** 3, 0.8 * x[:, 1]),
        ])  # fmt: skip

    system = DiscreteTimeSystem(f, state_space=SQUARE, input_space=NO_INPUT)
    m = multiresolution_bisimulation(system, spec(0.3, 0.5), points=grid(SQUARE, 9))
    m.verify()
    assert m.two_sided and simulate(m).all()


def test_one_and_three_dimensions():
    m = multiresolution_bisimulation(linear([[0.5]], Box([-1.0], [1.0])), 0.2, 12)
    m.verify()
    assert simulate(m).all()
    X = Box([-1.0] * 3, [1.0] * 3)
    m = multiresolution_bisimulation(linear(0.3 * np.eye(3), X), 1.2, points=grid(X, 2))
    m.verify()
    assert simulate(m, n=100).all()


@pytest.mark.parametrize("which", ["scale", "bounds", "successor", "box", "rows", "asked"])
def test_verify_finds_false_claims(rotation, leaving, which):
    m = rotation
    q = int(np.argmax(m.scale > 1.05))
    if which == "scale":
        scale = m.scale.copy()
        scale[q] = 1.0
        m = dataclasses.replace(m, scale=scale)
    elif which == "bounds":
        m = dataclasses.replace(m, bounds=m.bounds * (1 - 1e-4))
    elif which == "successor":
        m = dataclasses.replace(m, successor=np.roll(m.successor, 1))
    elif which == "box":
        m = dataclasses.replace(leaving, leaves=None)
    elif which == "rows":
        m = dataclasses.replace(m, scale=np.where(np.arange(len(m.scale)) == q, 0.9, m.scale))
    else:
        m = dataclasses.replace(m, asked=np.full(m.n_states, 0.2))
    with pytest.raises(ValueError):
        m.verify()


def test_solver_finds_what_the_probed_points_miss():
    # a curved map and almost no margin: the probed points alone give scales that are too small
    m = multiresolution_bisimulation(nonlinear(), spec(0.3, 0.9), 60, margin=1e-6)
    assert m.counterexamples > 0
    m.verify()


def test_search_that_fails():
    with pytest.raises(MeshTooCoarse) as e:
        multiresolution_bisimulation(ROTATION, 0.3, 10, max_refinements=0)
    assert e.value.mesh.n_cells == 10 and len(e.value.failed)
    # x+ = x: a cell is mapped onto itself, hardly any scale is needed
    m = multiresolution_bisimulation(linear(np.eye(2)), 0.9, points=grid(SQUARE, 2))
    assert np.all(m.scale <= 1 + 1e-4)
    # a rotation by 45 degrees keeps no finite mesh related at a small bound
    c = np.sqrt(0.5)
    turn = linear([[c, -c], [c, c]], SQUARE)
    with pytest.raises(MeshTooCoarse):
        multiresolution_bisimulation(turn, 0.3, 40, max_refinements=1)


def test_time_limit_of_the_solver(monkeypatch):
    import ddma.methods.multiresolution_bisimulation as module

    z3 = module._z3()
    monkeypatch.setattr(z3.Solver, "check", lambda self, *a: z3.unknown)
    with pytest.raises(SolverUndecided):
        multiresolution_bisimulation(ROTATION, 0.5, 20)


# ---------------------------------------------------------------------------- what it gives


def test_runs_of_the_model(rotation):
    x = np.array([0.9, -0.7])
    q = rotation.run(x, 12)
    assert len(q) == 13
    for k in range(13):
        assert np.linalg.norm(x - rotation.points[q[k]]) <= rotation.bounds[q[k]] + 1e-12
        x = step(ROTATION, x[None])[0]


def test_avoids(rotation):
    corner = Box([0.7, 0.7], [1.0, 1.0])
    start = Box([-0.3, -0.3], [0.3, 0.3])
    assert rotation.avoids(corner, start=start)
    assert not rotation.avoids(corner)
    assert not rotation.avoids(Box([-0.1, -np.inf], [0.1, np.inf]), start=start)
    with pytest.raises(ValueError, match="dimension"):
        rotation.avoids(Box([0.5], [1]))
    with pytest.raises(ValueError, match="dimension"):
        rotation.avoids(corner, start=Box([0.5], [1]))


def test_record(rotation, leaving):
    a = rotation.as_abstraction()
    assert a.relation.two_sided and a.relation.precision.epsilon == rotation.bounds.max()
    assert a.abstract.model.n_states == 30
    g = rotation.guarantee
    assert "R-0152" in g.results and g.assumptions[0].certified is False
    assert g.assumptions[1].certified is True
    assert leaving.guarantee.assumptions[1].certified is False
    # the finite model does not show where runs leave the box
    for refused in (leaving.as_abstraction, leaving.finite_transitions):
        with pytest.raises(ValueError, match="leave the box"):
            refused()
    assert "30 states" in rotation.describe() and "left" in leaving.describe()


def test_witness_and_outputs(rotation):
    w = rotation.relation().witness
    assert isinstance(w, ScaledCells)
    x = sample(SQUARE, 200, 9)
    several = 0
    for v in x:
        q = w.related(v)
        assert len(q) and int(rotation.mesh.index_of(v)[0]) in q
        assert all(w.contains(v, k) for k in q)
        several += len(q) > 1
        for k in q:
            assert rotation.relation().output_match.matches(v, rotation.points[k])
    assert several  # the sets overlap
    assert len(w.related([1.1, 0.0])) == 0
    d = LocalDistance(points=[[0.0], [2.0]], bounds=[0.5, 1.0])
    assert d.matches([0.5], [0.0]) and not d.matches([0.6], [0.0]) and d.matches([1.0], [2.0])
    with pytest.raises(ValueError, match="output"):
        d.matches([0.0], [1.0])
    with pytest.raises(ValueError, match="one bound"):
        LocalDistance(points=[[0.0], [2.0]], bounds=[0.5])
    assert d.to_dict()["bounds"] == [0.5, 1.0] and w.to_dict()["n_states"] == 30


def test_piecewise_on_numbers_and_terms():
    assert np.array_equal(piecewise(np.array([-1.0, 0.0, 1.0]), 5.0, 7.0), [5, 7, 7])
    import z3

    x = z3.Real("x")
    e = piecewise(np.array([x], object), np.array([x * x], object), 0.0)[0]
    at = lambda v: z3.simplify(z3.substitute(e, (x, z3.RealVal(v))))  # noqa: E731
    assert at(-2).as_long() == 4 and at(2).as_long() == 0


# --------------------------------------------------------------------------------- refusals


def test_outputs_other_than_the_state_are_refused():
    s = nonlinear()
    s = dataclasses.replace(s, output_map=lambda x: -x, output_space=SOURCE_BOX)
    with pytest.raises(ValueError, match="output"):
        multiresolution_bisimulation(s, 0.5, 9)
    with pytest.raises(ValueError, match="output"):
        multiresolution_bisimulation(dataclasses.replace(ROTATION, C=5 * np.eye(2)), 0.5, 9)
    noisy = dataclasses.replace(ROTATION, measurement_noise=Box([-1, -1], [1, 1]))
    with pytest.raises(ValueError, match="noise"):
        multiresolution_bisimulation(noisy, 0.5, 9)


def test_starts_outside_the_box_are_refused(rotation):
    with pytest.raises(ValueError, match="start"):
        rotation.run([1.5, 0.0], 3)
    with pytest.raises(ValueError, match="start"):
        rotation.run([np.nan, 0.0], 3)
    with pytest.raises(ValueError, match="start"):
        rotation.run([0.0], 3)
    with pytest.raises(ValueError, match="start"):
        rotation.avoids(Box([0.5, -1], [1, 1]), start=Box([1.5, -0.1], [2, 0.1]))


def test_next_states_on_a_side_of_the_box_that_rounding_moves_out():
    # found by the review: Z3 sent back one state again and again
    X = Box([-0.6, -1.3], [2.1, 0.1])
    s = dataclasses.replace(linear([[-0.03, 0.62], [-0.61, -0.64]], X), c=np.array([-0.56, 0.25]))
    m = multiresolution_bisimulation(s, 3.0, points=grid(X, 4), max_refinements=0)
    m.verify()


@pytest.mark.parametrize("A, X, c, k", [
    ([[0.27, 0.55], [0.7, -0.76]], Box([99999, 99998], [100002, 100001.7]),
     [17999.76, 105999.08], 3),
    ([[0.59, 0.66], [0.21, 0.77]], Box([-1.7, -0.8], [1.2, 0.8]), [0.3, 0.37], 3),
])  # fmt: skip
def test_repairs_that_did_not_end(A, X, c, k):
    # found by the second review: a box far from 0, and states that creep along a side
    s = dataclasses.replace(linear(A, X), c=np.array(c))
    m = multiresolution_bisimulation(s, 50.0, points=grid(X, k), max_refinements=0)
    m.verify()


def test_small_units_and_cells_that_cannot_be_cut():
    X = Box([-1e-7], [1e-7])
    m = multiresolution_bisimulation(linear([[0.5]], X), 3e-8, 9)
    m.verify()
    with pytest.raises(MeshTooCoarse):
        multiresolution_bisimulation(linear([[1.3]], Box([-0.01], [0.01])), 0.005, 6)


def test_slow_cycles_need_more_passes():
    c, s = 0.995 * np.cos(0.02), 0.995 * np.sin(0.02)
    system = linear([[c, -s], [s, c]])
    mesh = Mesh.voronoi(SQUARE, grid(SQUARE, 4))
    f = lambda x: step(system, x)  # noqa: E731
    successor = mesh.index_of(f(mesh.points))
    few, many = (
        least_scales(mesh, f, successor, np.full(16, 50.0), straight=True, max_passes=n)
        for n in (20, 3000)
    )
    assert not few.ok and many.ok


def test_systems_that_are_refused():
    with pytest.raises(ValueError, match="without inputs"):
        s = LinearSystem(A=np.eye(1), B=np.eye(1), state_space=Box([0.0], [1.0]),
                         input_space=Box([0.0], [1.0]))  # fmt: skip
        multiresolution_bisimulation(s, 0.5, 3)
    s = DiscreteTimeSystem(lambda x, u, w: np.sin(x), state_space=SQUARE, input_space=NO_INPUT)
    with pytest.raises(ValueError, match="solver can read"):
        multiresolution_bisimulation(s, 0.5, 5)
    with pytest.raises(ValueError, match="solver can read"):
        floats = dataclasses.replace(s, dynamics=lambda x, u, w: x.astype(float))
        multiresolution_bisimulation(floats, 0.5, 5)


def test_arguments_that_are_refused():
    for bad, match in (
        ({"resolution": 0.0}, "positive"),
        ({"refine": "half"}, "refine"),
        ({"points": [[0.0, 0.0]]}, "either"),
        ({"n_states": None}, "either"),
        ({"X": Box([-np.inf, 0], [1, 1])}, "bounded"),
        ({"template": "ball"}, "template"),
    ):
        with pytest.raises(ValueError, match=match):
            multiresolution_bisimulation(ROTATION, **{"resolution": 0.5, "n_states": 9, **bad})


def test_the_solvers_take_the_model_of_a_system_without_inputs():
    """Nothing is chosen, so a relation that keeps goals of all runs is enough."""
    m = multiresolution_bisimulation(ROTATION, 0.5, 16)
    out = ddma.safety(m, np.ones(m.finite_transitions().n_states, bool))
    assert out.carries and out.carries.transfer in ("verification", "control")
