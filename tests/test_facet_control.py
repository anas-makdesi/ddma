"""Tests for ddma.methods.facet_control (Kloetzer and Belta 2008) and the polytope helpers it
added to the core (arrangement cells, triangulation on own vertices)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, ContinuousTime, read_hoa  # noqa: E402
from ddma.core.geometry.polytope import Polytope, arrangement_cells  # noqa: E402
from ddma.core.goal.automata import Acceptance, Automaton, Edge  # noqa: E402
from ddma.core.goal.ltl import parse_ltl  # noqa: E402
from ddma.core.system.statespace import LinearSystem  # noqa: E402
from ddma.methods.facet_control import (  # noqa: E402
    AffinePolytopeSystem,
    FacetController,
    control_strategy,
    find_runs,
    generator_transition_system,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reproductions" / "data" / "kloetzer2008"


def _repro():
    spec = importlib.util.spec_from_file_location(
        "tac2008_kloetzer", ROOT / "reproductions" / "tac2008_kloetzer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def example():
    mod = _repro()
    T = generator_transition_system(mod.system(), mod.C, mod.D)
    aut = read_hoa(DATA / "example1.hoa")
    return mod, T, aut


# ----------------------------------------------------------------------------- core helpers


def test_arrangement_cells_of_a_square():
    P = Polytope.from_box(Box([0, 0], [1, 1]))
    cells, signs = arrangement_cells(P, [[1, 0], [0, 1], [1, 1]], [-0.5, -0.5, -1])
    assert len(cells) == 6
    assert np.isclose(sum(c.volume() for c in cells), 1.0)
    for c, s in zip(cells, signs):
        x = c.chebyshev_ball()[0]
        assert np.array_equal(np.array([x[0] < 0.5, x[1] < 0.5, x[0] + x[1] < 1]), s)
    # a hyperplane that misses P only fixes the sign
    cells2, signs2 = arrangement_cells(P, [[1, 0]], [5.0])
    assert len(cells2) == 1 and not signs2[0, 0]
    with pytest.raises(ValueError):
        arrangement_cells(P, [[0, 0]], [1.0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_triangulation_covers_without_overlap(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 2
    P = Polytope.from_vertices(rng.normal(size=(12, n)))
    V = P.vertices()
    S = P.triangulation()
    assert S.shape[1] == n + 1
    vols = [abs(np.linalg.det(V[s[1:]] - V[s[0]])) / np.prod(np.arange(1, n + 1)) for s in S]
    assert np.isclose(sum(vols), P.volume())  # cover + no overlap
    assert min(vols) > 0


def test_triangulation_of_a_cube_and_square():
    V = Polytope.from_box(Box([0, 0, 0], [1, 1, 1]))
    assert len(V.triangulation()) == 6
    sq = Polytope.from_box(Box([0, 0], [2, 1]))
    assert len(sq.triangulation()) == 2
    seg = Polytope.from_box(Box([0], [1]))
    assert seg.triangulation().shape == (1, 2)


# ----------------------------------------------------------------------------- Example 1


def test_example_cells_and_regions(example):
    mod, T, _ = example
    assert T.n_cells == 33
    obstacle = parse_ltl(mod.OBSTACLE)
    for name, (formula, paper) in mod.REGIONS.items():
        cells = [
            g
            for g in T.cells_with(formula)
            if name.startswith("o") or not obstacle.evaluate(T.label(g))
        ]
        assert [c + 1 for c in cells] == paper, name
    assert T.cell_of(mod.X0) == 14  # q15
    # the printed c10 gives 35 cells (literature erratum)
    printed = np.vstack([mod.C[:9], mod.C_PRINTED_10])
    assert len(arrangement_cells(mod.system().P, printed, mod.D)[0]) == 35


def test_example_paper_run_and_initial_set(example):
    mod, T, aut = example
    paper = find_runs(T, aut, allow_reversals=True)
    r = paper[14]
    assert [c + 1 for c in r.prefix] == mod.PAPER_RUN[0]
    assert [c + 1 for c in r.suffix] == mod.PAPER_RUN[1]
    runs = find_runs(T, aut)
    assert [c + 1 for c in sorted(runs)] == mod.PAPER_INITIAL
    for run in runs.values():  # no reversal, no repeated cell
        seq = run.cells(len(run.prefix) + 2 * len(run.suffix) + 2)
        if not run.stay:
            assert all(a != c for a, c in zip(seq, seq[2:]))
            assert all(a != c for a, c in zip(seq, seq[1:]))


def test_example_closed_loop_follows_run(example):
    mod, T, aut = example
    K = control_strategy(T, aut, "phi")
    assert K.guarantee.status == "published" and not K.reversals
    # the strict inequalities are checked in floating point only: the guarantee is conditional
    assert K.guarantee.conditional()
    assert [a.name for a in K.guarantee.assumptions if not a.certified] == ["floating_point"]
    r = K.runs[14]
    n = len(r.prefix) + len(r.suffix) + 3
    t, x, visited = K.simulate(mod.X0, t_max=500.0, max_switches=n)
    assert visited == r.cells(len(visited)) and len(visited) == n + 1
    assert np.all(x @ T.system.P.H.T <= T.system.P.k + 1e-9)
    # the source's run reverses at q23 -> q20 -> q23: the closed loop cannot follow it
    Kp = FacetController(T, find_runs(T, aut, allow_reversals=True))
    assert Kp.reversals and Kp.guarantee.status == "new_unproven"
    with pytest.raises(RuntimeError, match="run says"):
        Kp.simulate(mod.X0, t_max=500.0, max_switches=20)


def test_vertex_inputs_satisfy_corollaries(example):
    _, T, _ = example
    S = T.system
    rng = np.random.default_rng(0)
    for (g, _h), fb in T.feedback.items():
        V = fb.vertices
        F = V @ S.A.T + S.b + fb.u_vertices @ S.B.T
        assert np.all(S.U.contains(fb.u_vertices, tol=1e-7))
        Q = T.cells[g].minimal()
        tol = 1e-6
        for hh, kk in zip(Q.H, Q.k):
            on = np.abs(V @ hh - kk) <= 1e-7 * 10
            if fb.exit_facet is not None and np.allclose(hh, fb.exit_facet[0]):
                continue
            assert np.all(F[on] @ hh <= -fb.margin + tol)
        if fb.exit_facet is not None:
            assert np.all(F @ fb.exit_facet[0] >= fb.margin - tol)
        # eq. (8): inputs inside U and equal to the vertex inputs at the vertices
        for j in range(V.shape[0]):
            assert np.allclose(fb(V[j]), fb.u_vertices[j], atol=1e-8)
        pts = T.cells[g].sample(rng, 5)
        assert np.all(S.U.contains(np.array([fb(p) for p in pts]), tol=1e-7))


# ----------------------------------------------------------------------------- small cases


def _two_cells(drift):
    """1-D: x' = drift + u on [-1, 1], |u| <= 1, proposition a: x < 0."""
    S = AffinePolytopeSystem([[0.0]], [[1.0]], [drift], Box([-1.0], [1.0]), Box([-1.0], [1.0]))
    return generator_transition_system(S, [[1.0]], [0.0], names=["a"])


def _aut(edges, n, acc=None):
    guards = {g: parse_ltl(g) for g in ("a", "!a", "true")}
    return Automaton(
        n_states=n, initial=((0,),), aps=("a",), n_sets=1,
        acceptance=acc or Acceptance("Inf", set=0),
        edges=tuple(Edge(s, guards[g], (d,), frozenset(m)) for s, g, d, m in edges),
    )  # fmt: skip


def test_reversal_runs_are_refused():
    T = _two_cells(0.0)
    assert T.n_cells == 2 and T.n_edges == 2 and T.self_loop.all()
    # G F a & G F !a: only a b a b ..., every step a reversal
    aut = _aut([(0, "a", 1, {0}), (0, "!a", 0, ()), (1, "!a", 0, ()), (1, "a", 1, ())], 2)
    assert find_runs(T, aut) == {}
    loose = find_runs(T, aut, allow_reversals=True)
    assert set(loose) == {0, 1} and len(loose[0].suffix) == 2


def test_stay_forever_and_reach():
    T = _two_cells(0.5)  # with |u| <= 1 both cells can be kept and left
    # F G a: reach a and stay
    aut = _aut([(0, "!a", 0, ()), (0, "a", 1, {0}), (1, "a", 1, {0})], 2)
    runs = find_runs(T, aut)
    a_cell = T.cell_of([-0.5])
    other = 1 - a_cell
    assert runs[a_cell].stay and runs[a_cell].suffix == (a_cell,) and runs[a_cell].prefix == ()
    assert runs[other].prefix == (other,) and runs[other].suffix == (a_cell,)
    K = FacetController(T, runs)
    t, x, visited = K.simulate([0.5], t_max=50.0, max_switches=5)
    assert visited == [other, a_cell] and np.all(x[-1] < 0) and t[-1] == pytest.approx(50.0)
    assert K.contains([[0.5], [-0.5], [0.0]]).tolist() == [True, True, False]


def test_errors_and_conversions():
    T = _two_cells(0.0)
    bad = _aut([(0, "true", 0, {0})], 1, acc=Acceptance("Fin", set=0))
    with pytest.raises(ValueError, match="Büchi"):
        find_runs(T, bad)
    sysm = LinearSystem(
        A=np.eye(2), B=np.eye(2), c=[1.0, 0.0], state_space=Box([0, 0], [1, 1]),
        input_space=Box([-1, -1], [1, 1]), time=ContinuousTime(),
    )  # fmt: skip
    S = AffinePolytopeSystem.from_system(sysm)
    assert np.allclose(S.rhs([0, 0], [0, 0]), [1, 0])
    back = S.to_system()
    assert isinstance(back.time, ContinuousTime) and np.allclose(back.c, [1, 0])
    with pytest.raises(TypeError):
        AffinePolytopeSystem.from_system(sysm.discretize(0.1))
    with pytest.raises(ValueError):
        AffinePolytopeSystem(np.eye(2), np.eye(2), None, Polytope.from_vertices([[0, 0], [1, 1]]),
                             Box([-1, -1], [1, 1]))  # fmt: skip


def test_suffix_cells_with_a_common_point_are_flagged():
    """Four quadrants around the origin, cycling through all of them: the suffix cells share
    the origin, so infinitely many switches in finite time are not excluded (R-0084 step 3,
    found by the math review: a Cor. 1 feedback that spirals into the origin)."""
    S = AffinePolytopeSystem(np.zeros((2, 2)), np.eye(2), None, Box([-1, -1], [1, 1]),
                             Box([-2, -2], [2, 2]))  # fmt: skip
    T = generator_transition_system(S, np.eye(2), [0.0, 0.0], names=["a", "b"])
    assert T.n_cells == 4
    g = {k: parse_ltl(k) for k in ("a & b", "!a & !b", "!(a & b)", "!(!a & !b)", "true")}
    aut = Automaton(
        n_states=2, initial=((0,),), aps=("a", "b"), n_sets=1,
        acceptance=Acceptance("Inf", set=0),
        edges=(
            Edge(0, g["a & b"], (1,), frozenset({0})), Edge(0, g["!(a & b)"], (0,)),
            Edge(1, g["!a & !b"], (0,)), Edge(1, g["!(!a & !b)"], (1,)),
        ),
    )  # fmt: skip
    K = control_strategy(T, aut)
    assert K.runs and K.zeno_unexcluded
    assert K.guarantee.status == "new_unproven" and "share a point" in K.guarantee.note


@pytest.mark.parametrize("unit", [1e-8, 1e-9])
def test_transitions_do_not_depend_on_the_unit_of_time(unit):
    """The solver may miss a row by 1e-7: with velocities of size 1e-9 it found moves that no
    input makes (F-1073, F-1187)."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        A, B, b = rng.normal(size=(2, 2)), rng.normal(size=(2, 2)), rng.normal(size=2)
        box, found = Box([-1, -1], [1, 1]), []
        for s in (1.0, unit):
            S = AffinePolytopeSystem(s * A, s * B, s * b, box, box)
            found.append(generator_transition_system(S, np.eye(2), [0.0, 0.0]))
        one, tiny = found
        assert tiny.edges == one.edges
        np.testing.assert_array_equal(tiny.self_loop, one.self_loop)
        for key, f in tiny.feedback.items():
            assert f.margin > 0 and one.feedback[key].margin > 0
