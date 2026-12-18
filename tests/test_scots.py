"""SCOTS v0.2 as an outside abstraction tool (ddma.tools.abstraction.scots).

Most tests check the file format, the index conversions and the import / export on ddma's
own abstractions; the tests marked ``tools`` run the compiled drivers and are skipped when
they are missing (the workflow ``outside-tools-scots.yml`` builds them against SCOTS).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import ddma
from ddma.benchmarks.vehicle_maze import OBSTACLES_2D, flow
from ddma.core import Box
from ddma.methods.symbolic import build_abstraction
from ddma.tools.abstraction import scots

TAU = 0.3


def l13(u):
    return abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)


def vehicle_growth(r, u):
    """Growth bound of [reissig2017feedback] Sec. IX-A: r + r3 L13(u) (tau, tau, 0)."""
    c = l13(u) * r[2] * TAU
    return np.array([r[0] + c, r[1] + c, r[2]])


def vehicle_abstraction(grid: scots.UniformGrid, inputs: scots.UniformGrid):
    """ddma's abstraction of the vehicle (exact flow, closed cells) on the cells of a SCOTS
    grid; a pair is enabled when its reach box lies in the grid box (SCOTS: strictly
    inside)."""
    Xp = grid.partition()
    X = Box(Xp.lo, Xp.hi)
    return build_abstraction(
        lambda x, u, w: flow(x, u, TAU),
        X,
        inputs.points(),
        np.array(grid.shape),
        vehicle_growth,
    ), Xp


def obstacle_mask(grid: scots.UniformGrid) -> np.ndarray:
    """The SCOTS example's obstacle cells (centre within eta/2 + 1e-10 of an obstacle)."""
    x = grid.points()
    c = grid.eta[:2] / 2 + 1e-10
    m = np.zeros(len(x), bool)
    for a, b, lo, hi in OBSTACLES_2D:
        m |= (
            (a - c[0] <= x[:, 0])
            & (x[:, 0] <= b + c[0])
            & (lo - c[1] <= x[:, 1])
            & (x[:, 1] <= hi + c[1])
        )
    return m


def target_mask(grid: scots.UniformGrid) -> np.ndarray:
    x, h = grid.points(), grid.eta / 2
    return (
        (9 <= x[:, 0] - h[0])
        & (x[:, 0] + h[0] <= 9.5)
        & (0 <= x[:, 1] - h[1])
        & (x[:, 1] + h[1] <= 0.5)
    )


# eta 0.25 in the plane: the target [9, 9.5] x [0, 0.5] holds whole cells (centres 9.25, 0.25)
COARSE_ETA = (0.25, 0.25, 0.5)
COARSE = scots.UniformGrid.scots((0, 0, -np.pi - 0.4), (10, 10, np.pi + 0.4), COARSE_ETA)
INPUTS = scots.UniformGrid.scots((-1, -1), (1, 1), (0.3, 0.3))
# the tool paper's grid (51 x 51 x 35); coarser grids close the corridors of the maze
SOURCE = scots.UniformGrid.scots((0, 0, -np.pi - 0.4), (10, 10, np.pi + 0.4), (0.2, 0.2, 0.2))


# ------------------------------------------------------------------- file format
CONTROLLER_TEXT = """#SCOTS:v0.2
#TYPE:STATICCONTROLLER
#SCOTS:STATE_SPACE
#TYPE:UNIFORMGRID
#MEMBER:DIM
2
#VECTOR:ETA
#BEGIN:2
0.5
0.20000000000000001
#END
#VECTOR:LOWER_LEFT
#BEGIN:2
0
-1
#END
#VECTOR:UPPER_RIGHT
#BEGIN:2
1
-0.59999999999999998
#END
#SCOTS:INPUT_SPACE
#TYPE:UNIFORMGRID
#MEMBER:DIM
1
#VECTOR:ETA
#BEGIN:1
1
#END
#VECTOR:LOWER_LEFT
#BEGIN:1
0
#END
#VECTOR:UPPER_RIGHT
#BEGIN:1
1
#END
#TYPE:WINNINGDOMAIN
#SCOTS:i (state) j_0 ... j_n (valid inputs)
#MATRIX:DATA
#BEGIN:9 2
0 0 1
4 1
8 0
#END
"""


def test_parse_controller_file(tmp_path):
    p = tmp_path / "controller.scs"
    p.write_text(CONTROLLER_TEXT)
    sg, ig, wd = scots.read_controller(tmp_path / "controller")
    assert sg.shape == (3, 3) and ig.shape == (2,)
    np.testing.assert_allclose(sg.eta, [0.5, 0.2])
    assert wd.n_states == 9 and wd.n_inputs == 2
    np.testing.assert_array_equal(wd.states, [0, 4, 8])
    A = wd.allowed()
    assert A[0].tolist() == [True, True] and A[4].tolist() == [False, True]
    # SCOTS id 1 is grid point (1, 0) (first coordinate fastest) = ddma (C order) index 3
    assert sg.to_ddma([1]).tolist() == [3]
    assert scots.read_winning_domain(p).n_inputs == 2


def test_coarse_grid_has_target_cells():
    assert target_mask(COARSE).sum() == 1 * 1 * COARSE.shape[2]


def test_grid_equality_and_text_labels(tmp_path):
    assert COARSE == scots.UniformGrid.scots(
        (0, 0, -np.pi - 0.4), (10, 10, np.pi + 0.4), COARSE_ETA
    )
    assert COARSE != INPUTS
    nudged = scots.UniformGrid(COARSE.eta, COARSE.lower_left + 1e-15, COARSE.upper_right)
    assert nudged == COARSE and hash(nudged) == hash(COARSE)
    blocks = scots.parse_scs(CONTROLLER_TEXT)
    assert [b.label for b in blocks] == ["", "STATE_SPACE", "INPUT_SPACE", ""]
    assert blocks[1].texts == []  # INPUT_SPACE labels the next block only
    scots.write_scs(tmp_path / "c", blocks)
    assert (tmp_path / "c.scs").read_text().count("#SCOTS:INPUT_SPACE") == 1
    sg, ig, wd = scots.read_controller(tmp_path / "c")
    assert sg.shape == (3, 3) and wd.states.tolist() == [0, 4, 8]


def test_scots_grid_rounding():
    g = scots.UniformGrid.scots((0, 0, -np.pi - 0.4), (10, 10, np.pi + 0.4), (0.2, 0.2, 0.2))
    assert g.shape == (51, 51, 35)
    np.testing.assert_allclose(g.lower_left, [0, 0, -3.4])
    np.testing.assert_allclose(g.upper_right, [10, 10, 3.4])
    # the bounds of the SCOTS v0.2 vehicle example give the same grid
    g2 = scots.UniformGrid.scots((0, 0, -3.5), (10, 10, 3.5), (0.2, 0.2, 0.2))
    assert g2.shape == g.shape
    # grid points are multiples of eta (not lb + k eta)
    g3 = scots.UniformGrid.scots((0.13,), (1.0,), (0.25,))
    np.testing.assert_allclose(g3.lower_left, [0.25])
    assert scots.UniformGrid.scots((-1, -1), (1, 1), (0.3, 0.3)).shape == (7, 7)


def test_index_conversions_are_inverse():
    g = scots.UniformGrid((1.0, 1.0, 1.0), (0, 0, 0), (2, 3, 4))
    idx = np.arange(g.size)
    s = g.to_scots(idx)
    assert sorted(s.tolist()) == idx.tolist()
    np.testing.assert_array_equal(g.to_ddma(s), idx)
    # SCOTS: id = i0 + 3 i1 + 12 i2; point (1, 2, 3) -> 1 + 6 + 36 = 43; ddma C order: 1*20+2*5+3
    assert g.to_scots([1 * 20 + 2 * 5 + 3]).tolist() == [43]
    pts = g.points()
    np.testing.assert_allclose(pts[1 * 20 + 2 * 5 + 3], [1, 2, 3])


def test_grid_round_trip_and_partition(tmp_path):
    g = scots.UniformGrid.scots((0, -1.0), (2, 1.0), (0.5, 0.25))
    p = scots.write_uniform_grid(g, tmp_path / "g")
    g2 = scots.read_uniform_grid(p)
    np.testing.assert_array_equal(g2.eta, g.eta)
    np.testing.assert_array_equal(g2.lower_left, g.lower_left)
    Xp = g.partition()
    assert tuple(Xp.shape) == g.shape
    np.testing.assert_allclose(Xp.lo, g.lower_left - g.eta / 2)
    back = scots.UniformGrid.from_partition(Xp)
    np.testing.assert_allclose(back.lower_left, g.lower_left)


def test_transition_function_triples_and_errors(tmp_path):
    i = np.array([0, 0, 1, 2, 2, 2])
    j = np.array([0, 1, 0, 1, 1, 0])
    q = np.array([1, 2, 2, 0, 1, 2])
    tf = scots.TransitionFunction.from_triples(i, j, q, 3, 2)
    tf.check()
    assert tf.n_transitions == 6
    got = sorted(zip(*(a.tolist() for a in tf.triples())))
    assert got == sorted(zip(i.tolist(), j.tolist(), q.tolist()))
    assert tf.no_post.tolist() == [1, 1, 1, 0, 1, 2]
    p = scots.write_transition_function(tf, tmp_path / "tf")
    text = p.read_text()
    assert "#TYPE:TRANSITIONFUNCTION" in text and "#ARRAY:PRE_PTR" in text
    tf2 = scots.read_transition_function(tmp_path / "tf")
    for k in ("no_pre", "no_post", "pre_ptr", "pre"):
        np.testing.assert_array_equal(getattr(tf2, k), getattr(tf, k))
    bad = scots.TransitionFunction(3, 2, tf.no_pre, tf.no_post[::-1].copy(), tf.pre_ptr, tf.pre)
    bad.no_post[0] += 1
    with pytest.raises(ValueError):
        bad.check()


def test_import_tiny_and_reach():
    # 1-D grid of 4 cells, 1 input: 0 -> 1 -> 2 (target), 3 -> {2, 3}; no transitions out of 2
    g = scots.UniformGrid((1.0,), (0.0,), (3.0,))
    tf = scots.TransitionFunction.from_triples([0, 1, 3, 3], [0, 0, 0, 0], [1, 2, 2, 3], 4, 1)
    abst = scots.import_abstraction(tf, g)
    assert abst.n_transitions() == 4 and abst.has_exact_successors
    assert abst.enabled[:, 0].tolist() == [True, True, False, True]
    assert abst.successor_cells(3, 0).tolist() == [2, 3]
    np.testing.assert_array_equal(abst.first[3, 0], [2])
    np.testing.assert_array_equal(abst.last[3, 0], [3])
    target = np.array([False, False, True, False])
    c = ddma.reach_avoid(abst, target)
    assert c.domain.tolist() == [True, True, True, False]
    g_ = abst.guarantee
    assert not g_.assumptions[0].certified
    assert g_.assumptions[0].name == "outside_tool_abstraction"


def _vehicle_small():
    g = scots.UniformGrid.scots((0, 0, -1.0), (3, 3, 1.0), (0.5, 0.5, 0.5))
    u = scots.UniformGrid.scots((-0.6, -0.6), (0.6, 0.6), (0.6, 0.6))
    abst, _ = vehicle_abstraction(g, u)
    return g, u, abst


def test_export_import_round_trip(tmp_path):
    g, u, abst = _vehicle_small()
    tf, sg, ig = scots.export_abstraction(abst)
    assert ig is not None and ig.shape == u.shape  # input grid inferred from the points
    np.testing.assert_allclose(sg.lower_left, g.lower_left)
    assert tf.n_transitions == abst.n_transitions()
    scots.write_transition_function(tf, tmp_path / "tf")
    back = scots.import_abstraction(scots.read_transition_function(tmp_path / "tf"), sg, ig)
    np.testing.assert_array_equal(back.enabled, abst.enabled)
    for q, p in zip(*np.nonzero(abst.enabled)):
        np.testing.assert_array_equal(back.successor_cells(q, p), abst.successor_cells(q, p))
    np.testing.assert_array_equal(back.first[abst.enabled], abst.first[abst.enabled])
    np.testing.assert_array_equal(back.last[abst.enabled], abst.last[abst.enabled])
    target = np.zeros(abst.n_states, bool)
    target[-5:] = True
    a1 = ddma.reach_avoid(abst, target).domain
    a2 = ddma.reach_avoid(back, target).domain
    np.testing.assert_array_equal(a1, a2)
    safe = np.ones(abst.n_states, bool)
    np.testing.assert_array_equal(ddma.safety(abst, safe).domain, ddma.safety(back, safe).domain)
    assert back.as_abstraction() is not None


def test_export_respects_disabled_pairs_and_tolerance():
    g, u, abst = _vehicle_small()
    tf0, _, _ = scots.export_abstraction(abst)
    back = scots.import_abstraction(tf0, *scots.export_abstraction(abst)[1:])
    q = int(np.flatnonzero(back.enabled.any(axis=1))[0])
    lost = sum(back.successor_cells(q, p).size for p in range(back.n_inputs))
    back.enabled[q, :] = False
    tf1, _, _ = scots.export_abstraction(back)
    assert tf1.no_post.reshape(abst.n_states, -1)[g.to_scots([q])[0]].sum() == 0
    assert lost > 0 and tf1.n_transitions == tf0.n_transitions - lost
    # input points a little off the exact grid are still exported with the inferred grid
    abst.U = type(abst.U)(abst.U.points + 1e-11)
    tf2, _, ig = scots.export_abstraction(abst)
    assert ig is not None and tf2.n_transitions == tf0.n_transitions


def test_drivers_missing_raise(monkeypatch, tmp_path):
    monkeypatch.setenv("DDMA_SCOTS_BIN", str(tmp_path))
    assert scots.driver_path("ddma_scots_solve") is None
    _, _, abst = _vehicle_small()
    with pytest.raises(RuntimeError, match="build_drivers"):
        scots.solve_with_scots(abst, safe=np.ones(abst.n_states, bool))
    with pytest.raises(ValueError):
        scots.driver_path("nope")
    with pytest.raises(ValueError, match="avoid"):
        scots.solve_with_scots(
            abst, safe=np.ones(abst.n_states, bool), avoid=np.ones(abst.n_states, bool)
        )
    with pytest.raises(FileNotFoundError):
        scots.build_drivers(tmp_path, tmp_path / "bin")


def test_driver_sources_shipped():
    for name in scots.DRIVERS:
        assert (scots._CPP_DIR / f"{name}.cc").is_file()


# ------------------------------------------------------------------ the real tool

tools = pytest.mark.tools
REQUIRE = os.environ.get("DDMA_REQUIRE_TOOLS") == "1"


def _need(name):
    if scots.driver_path(name) is None:
        if REQUIRE:
            pytest.fail(f"{name} required (DDMA_REQUIRE_TOOLS=1) but not found")
        pytest.skip(f"{name} missing (set DDMA_SCOTS_BIN)")


@tools
def test_scots_solvers_agree_with_ddma():
    """SCOTS's reachability and invariance solvers on ddma's vehicle abstraction give the
    same winning sets as ddma's solvers (both compute the same fixed points)."""
    _need("ddma_scots_solve")
    abst, _ = vehicle_abstraction(SOURCE, INPUTS)
    obst = obstacle_mask(SOURCE)
    target = target_mask(SOURCE)
    assert target.sum() > 0
    sol = scots.solve_with_scots(abst, target=target, avoid=obst)
    ref = ddma.reach_avoid(abst, target, obst)
    np.testing.assert_array_equal(sol.winning, ref.domain)
    assert ref.domain.sum() > target.sum()  # a nontrivial winning set
    # SCOTS's single input per state is one of ddma's allowed inputs
    rows = np.flatnonzero(sol.allowed.any(axis=1))
    assert rows.size and np.all(ref.allowed[rows][sol.allowed[rows]])
    safe = ~obst
    sol_s = scots.solve_with_scots(abst, safe=safe)
    ref_s = ddma.safety(abst, safe)
    np.testing.assert_array_equal(sol_s.winning, ref_s.domain)
    np.testing.assert_array_equal(sol_s.allowed, ref_s.allowed & ref_s.domain[:, None])


@tools
def test_scots_vehicle_imported(tmp_path):
    """SCOTS's own vehicle abstraction (the tool paper's grid) imported into ddma: ddma's solver
    reproduces SCOTS's winning domain, and the transition counts are those SCOTS printed."""
    _need("ddma_scots_vehicle")
    info = scots.run_vehicle(tmp_path, obstacles_as_overflow=True)
    assert info["winning"] > 0
    tf = scots.read_transition_function(tmp_path / "tf")
    assert tf.n_transitions == info["transitions"]
    sg, ig, wd = scots.read_controller(tmp_path / "controller")
    assert sg == SOURCE and ig.shape == INPUTS.shape
    assert scots.read_uniform_grid(tmp_path / "state_grid").shape == sg.shape
    abst = scots.import_abstraction(tf, sg, ig)
    obst = obstacle_mask(sg)
    target = target_mask(sg)
    obst_ids = scots.read_scs(tmp_path / "obstacles")[0].vectors["IDS"]
    np.testing.assert_array_equal(np.sort(sg.to_ddma(obst_ids)), np.flatnonzero(obst))
    c = ddma.reach_avoid(abst, target, obst)
    scots_win = wd.mask(sg) | (target & ~obst)
    assert info["winning"] == wd.states.size
    np.testing.assert_array_equal(c.domain, scots_win)
    # ddma's own abstraction (exact flow, closed cells) on the same grid, with no pairs out of
    # obstacle cells as in this SCOTS run: the same transitions up to the integrator
    own, _ = vehicle_abstraction(sg, ig)
    own.enabled[obst] = False
    n_own = own.n_transitions()
    print(f"SCOTS transitions {tf.n_transitions}, ddma (closed cells, exact flow) {n_own}")
    assert abs(n_own / tf.n_transitions - 1) < 1e-3
    np.testing.assert_array_equal(ddma.reach_avoid(own, target, obst).domain, c.domain)


# ----------------------------------------------- SCOTS's own abstraction in the comparison


def _view(entry_id):
    from ddma import benchmarks
    from ddma import comparison as cmp

    return cmp.sampled_entry(benchmarks.get(entry_id))


def test_axis_grid_and_rk4():
    g = scots.axis_grid([np.array([-0.9, -0.45, 0.0, 0.45, 0.9]), np.array([1.0])])
    assert g.shape == (5, 1) and np.allclose(g.points()[:, 0], [-0.9, -0.45, 0, 0.45, 0.9])
    with pytest.raises(ValueError, match="evenly"):
        scots.axis_grid([np.array([0.0, 1.0, 3.0])])
    # classical Runge-Kutta is exact for y' = t-polynomials of degree <= 4; here y' = A y
    # with A nilpotent (A^2 = 0): the solution y0 + t A y0 is reproduced exactly
    A = np.array([[0.0, 2.0], [0.0, 0.0]])
    y = scots.rk4_period(lambda y: y @ A.T, np.array([[1.0, 3.0]]), 0.7, 3)
    np.testing.assert_allclose(y, [[1.0 + 0.7 * 6.0, 3.0]], rtol=1e-14)


def test_scots_system_rejects_bad_shapes():
    A, b = np.zeros((1, 2, 2)), np.zeros((1, 2))
    with pytest.raises(ValueError, match="kind"):
        scots.ScotsSystem("lorenz", A, b, A, [0, 0])
    with pytest.raises(ValueError, match="shape"):
        scots.ScotsSystem("affine", A, np.zeros((2, 2)), A, [0, 0])
    with pytest.raises(ValueError, match="w >= 0"):
        scots.ScotsSystem("affine", A, b, A, [0, -1])


def test_scots_system_of_a_linear_entry():
    """The DC motor (linear, additive disturbance): A_p is the entry's A, b_p = B u_p + E wc,
    L_p is A with nonnegative off-diagonal entries, w = |E| wh."""
    from ddma.tools.abstraction.scots_recipe import scots_system

    view = _view("dc_motor_pola")
    sys_ = __import__("ddma").benchmarks.get("dc_motor_pola").system
    inputs = np.array([[0.3], [0.5], [0.7]])
    s = scots_system(view, inputs)
    assert s.kind == "affine" and s.A.shape == (3, 2, 2)
    A, B, E = (np.asarray(m, float) for m in (sys_.A, sys_.B, sys_.E))
    W = sys_.disturbance.support
    wc, wh = (np.asarray(W.lo) + np.asarray(W.hi)) / 2, (np.asarray(W.hi) - np.asarray(W.lo)) / 2
    for p, u in enumerate(inputs):
        np.testing.assert_allclose(s.A[p], A, atol=1e-9)
        np.testing.assert_allclose(s.b[p], B @ u + E @ wc, atol=1e-9)
        L = np.abs(A)
        L[np.diag_indices(2)] = np.diag(A)
        np.testing.assert_allclose(s.L[p], L, atol=1e-9)
    np.testing.assert_allclose(s.w, np.abs(E) @ wh, atol=1e-12)


def test_scots_system_of_the_vehicle():
    """The vehicle entries: the C++ vehicle with L(u) of Reissig et al. 2017, Sec. IX-A."""
    from ddma.tools.abstraction.scots_recipe import scots_system

    view = _view("vehicle_reach_kazemi")
    inputs = np.array([[0.9, -0.6], [-0.3, 0.3]])
    s = scots_system(view, inputs)
    assert s.kind == "vehicle"
    for p, u in enumerate(inputs):
        assert s.L[p, 0, 2] == pytest.approx(l13(u)) and s.L[p, 1, 2] == pytest.approx(l13(u))
        assert np.count_nonzero(s.L[p]) == 2
    np.testing.assert_allclose(s.w, [0.01, 0, 0])


def test_scots_methods_need_the_driver(monkeypatch, tmp_path):
    from ddma import comparison as cmp

    monkeypatch.setenv("DDMA_SCOTS_BIN", str(tmp_path))
    for name, entry in (
        ("ddma.abstraction_tools.scots.reach", "vehicle_reach_course"),
        ("ddma.abstraction_tools.scots.safety", "dc_motor_pola"),
    ):
        why = cmp.get_method(name).applies(_view(entry))
        assert why and "needs SCOTS" in why


def test_rk4_steps_rule():
    from ddma.tools.abstraction.scots_recipe import rk4_steps

    assert rk4_steps(0.3, {}) == 5 and rk4_steps(0.5, {}) == 5 and rk4_steps(5.0, {}) == 50
    assert rk4_steps(0.3, {"rk4_steps": 12}) == 12
    with pytest.raises(ValueError):
        rk4_steps(0.3, {"rk4_steps": 0})


def _run_scots(method, entry, **options):
    import dataclasses

    from ddma import comparison as cmp
    from ddma.comparison._core import Context, _run_method, default_budget

    view = _view(entry)
    budget = default_budget(view.id)
    if options:
        budget = dataclasses.replace(budget, options={**budget.options, **options})
    return _run_method(cmp.get_method(method), Context(view, budget), True)


@tools
def test_scots_post_matches_the_entry():
    """The driver's centre successors equal the entry's vector field under the same
    Runge-Kutta scheme, and its radii the growth-bound ODE (vehicle and DC motor)."""
    from ddma.tools.abstraction.scots_recipe import _field, _w_box, scots_system

    _need("ddma_scots_abstract")
    rng = np.random.default_rng(1)
    for entry, axes in (
        ("vehicle_reach_kazemi", [np.linspace(-0.9, 0.9, 7)] * 2),
        ("dc_motor_pola", [np.linspace(0.3, 0.7, 5)]),
    ):
        view = _view(entry)
        ig = scots.axis_grid(axes)
        inputs = ig.points()
        s = scots_system(view, inputs)
        X = view.sets["X"]
        x = rng.uniform(X.lo, X.hi, (10, len(X.lo)))
        p = rng.integers(len(inputs), size=10)
        r = rng.uniform(0, 0.1, x.shape)
        tau = float(view.system.time.period)
        xp, rp = scots.scots_post(s, ig, tau, 7, x, p, r)
        wc, _ = _w_box(__import__("ddma").benchmarks.get(entry).system)
        g = _field(__import__("ddma").benchmarks.get(entry).system, wc)
        u = inputs[p]
        want = scots.rk4_period(lambda y, g=g, u=u: g(y, u), x, tau, 7)
        np.testing.assert_allclose(xp, want, rtol=1e-12, atol=1e-12)
        for k in range(len(x)):
            Lk = s.L[p[k]]
            want = scots.rk4_period(lambda y, L=Lk, w=s.w: y @ L.T + w, r[k], tau, 7)[0]
            np.testing.assert_allclose(rp[k], want, rtol=1e-12, atol=1e-14)


@tools
def test_scots_reach_equals_ddma_on_the_same_cells():
    """On the same cells (aligned shared grid) SCOTS's abstraction gives exactly the winning
    set of ddma's own model-based abstraction (ddma.symbolic.flow_bound: exact flow, growth
    bound of Thm. VIII.5): the course, quick budget and the full one's grid."""
    _need("ddma_scots_abstract")
    for cells in ([9, 9, 7], [25, 25, 21]):
        opts = {"grid": "aligned", "cells_per_axis": cells}
        run, out = _run_scots("ddma.abstraction_tools.scots.reach", "vehicle_reach_course", **opts)
        ref_run, ref = _run_scots("ddma.symbolic.flow_bound", "vehicle_reach_course", **opts)
        assert run.status == ref_run.status == "ok", run.message
        np.testing.assert_array_equal(out.result.controller.domain, ref.result.controller.domain)
        assert run.record is not None and run.record.relations
        assert run.guarantee.kind == "conditional"


@tools
def test_scots_safety_dc_motor():
    _need("ddma_scots_abstract")
    run, out = _run_scots("ddma.abstraction_tools.scots.safety", "dc_motor_pola")
    assert run.status == "ok", run.message
    assert run.metrics["safe_set_fraction"] > 0.9
    assert run.metrics["invariance_violation_rate"] == 0
    assert run.record is not None and run.record.relations
