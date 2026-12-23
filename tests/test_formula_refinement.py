"""PCTL formulas on random models and splitting cells for them (Lahijanian et al. 2015, R-0108)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import benchmarks, core
from ddma.benchmarks import random_linear as rl
from ddma.methods.formula_refinement import aligned_masks, refine_for_formula
from ddma.synthesis.pctl import (
    PCTLFormula,
    check_formula,
    formula_bounds,
    parse_pctl,
    synthesize_formula,
)

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import tac2015_lahijanian as module
    finally:
        sys.path.pop(0)
    return module


def chain(rows, n):
    """An interval model with one input from ``{state: {next: (low, high)}}``."""
    lo, hi = np.zeros((2, n, 1, n))
    for q in range(n):
        for k, (a, b) in rows.get(q, {q: (1, 1)}).items():
            lo[q, 0, k], hi[q, 0, k] = a, b
    return core.IntervalTransitions.from_dense(lo, hi)


# ------------------------------------------------------------------ the formula
@pytest.mark.parametrize(
    "text",
    [
        "P<0.05 [X obs]",
        "P>=0.90 [!obs U des]",
        "P>=0.9 [(!obs & P<0.05 [X obs]) U<=7 des] | !(a & true)",
        'P > .5 [F<=3 "a b"] => P<=1e-3 [ F a ]',
        "a & b | c & !d",
    ],
)
def test_text_reads_back(text):
    f = parse_pctl(text)
    assert parse_pctl(str(f)) == f and parse_pctl(f) is f


def test_structure_of_a_formula():
    f = parse_pctl("P>=0.9 [!a & b U<=4 c]")
    until = f.args[0]
    assert (f.relation, f.bound, until.op, until.steps) == (">=", 0.9, "U", 4)
    assert until.args[0].op == "and" and f.propositions() == ("a", "b", "c")
    g = parse_pctl("a | b & c")
    assert g.op == "or" and g.args[1].op == "and"
    assert parse_pctl("a => b => c") == parse_pctl("!a | (!b | c)")
    assert parse_pctl("P>0 [F a]") == parse_pctl("P>0 [true U a]")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a &",
        "P>=1.2 [X a]",
        "P>=0.5 [a]",
        "X a",
        "a U b",
        "P>=0.5 [X a",
        "a $ b",
        "a b",
        "P>=0.5 [a F b]",
    ],
)
def test_bad_text_is_refused(text):
    with pytest.raises(ValueError):
        check_formula(chain({}, 1), text, {"a": np.ones(1, bool), "b": np.ones(1, bool)})


def test_bad_nodes_are_refused():
    a = PCTLFormula("ap", name="a")
    for args in [
        ("and", (a,)),
        ("X", (PCTLFormula("X", (a,)),)),
        ("not", (PCTLFormula("X", (a,)),)),
    ]:
        with pytest.raises(ValueError):
            PCTLFormula(*args)
    with pytest.raises(ValueError):
        PCTLFormula("U", (a, a), steps=-1)


# ------------------------------------------------------------------ on a finite model
def test_examples_of_the_paper(paper):
    """Examples 3, 4 and 6 of the source."""
    m = paper.example_model()
    sets = {"R2": np.arange(4) == 2, "R3": np.arange(4) == 3}
    c = check_formula(m, "P<=0.40 [X R2]", sets)
    np.testing.assert_allclose(c.lower, [0, 0.15, 0, 0], atol=1e-12)
    np.testing.assert_allclose(c.upper, [0, 0.56, 1, 0], atol=1e-12)
    assert list(c.yes) == [True, False, False, True] and not c.no.any()
    c = check_formula(m, "P>0.50 [!R3 U<=2 R2]", sets)
    np.testing.assert_allclose(c.lower, [0.1425, 0.1845, 1, 0], atol=1e-12)
    np.testing.assert_allclose(c.upper, [0.56, 0.56, 1, 0], atol=1e-12)
    assert list(c.yes) == [False, False, True, False] and list(c.no) == [False, False, False, True]


def corners(lo, hi):
    """The corner points of ``{p : lo <= p <= hi, sum p = 1}``."""
    n, out = len(lo), []
    for free in range(n):
        for ends in itertools.product([0, 1], repeat=n - 1):
            p = np.insert(np.where(ends, np.delete(hi, free), np.delete(lo, free)), free, 0.0)
            p[free] = 1 - p.sum()
            if lo[free] - 1e-12 <= p[free] <= hi[free] + 1e-12:
                out.append(p)
    return np.unique(np.round(out, 12), axis=0)


def test_until_and_next_against_all_fixed_choices():
    """Every way to fix an input and a corner per state, solved as a Markov chain."""
    rng = np.random.default_rng(4)
    for _ in range(12):
        mid = rng.dirichlet(np.ones(4), size=(4, 2))
        width = 0.15 * rng.random((4, 2, 4))
        lo, hi = np.maximum(mid - width, 0), np.minimum(mid + width, 1)
        m = core.IntervalTransitions.from_dense(lo, hi)
        goal, bad = np.arange(4) == 2, np.arange(4) == 3
        sets = {"goal": goal, "bad": bad}
        rows = [
            np.concatenate([corners(m_lo, m_hi) for m_lo, m_hi in zip(lo[q], hi[q])])
            for q in range(2)
        ]
        values = []
        for a, b in itertools.product(*rows):
            P = np.array([a, b])
            values.append(np.linalg.solve(np.eye(2) - P[:, :2], P[:, 2]))
        c = check_formula(m, "P>=0.5 [!bad U goal]", sets)
        np.testing.assert_allclose(c.lower, [*np.min(values, 0), 1, 0], atol=1e-8)
        np.testing.assert_allclose(c.upper, [*np.max(values, 0), 1, 0], atol=1e-8)
        c = check_formula(m, "P>=0.5 [X goal]", sets)
        for q in range(2):
            assert c.lower[q] == pytest.approx(rows[q][:, 2].min(), abs=1e-10)
            assert c.upper[q] == pytest.approx(rows[q][:, 2].max(), abs=1e-10)


def test_undecided_inner_answers_are_kept():
    """R-0108, item 1: state 0 moves to 1, and from 1 the next state is in ``a`` with
    probability 0.4 to 0.6. Reading the undecided state 1 as "no" would decide state 0, wrongly
    for the chain with 0.6."""
    m = chain({0: {1: (1, 1)}, 1: {2: (0.4, 0.6), 3: (0.4, 0.6)}}, 4)
    a = {"a": np.arange(4) == 2}
    inner = check_formula(m, "P>=0.5 [X a]", a)
    assert inner.undecided[1]
    for f in ("P>=0.9 [X P>=0.5 [X a]]", "P<=0.1 [X P>=0.5 [X a]]"):
        assert check_formula(m, f, a).undecided[0]
    as_no = {"inner": inner.yes}
    assert check_formula(m, "P>=0.9 [X inner]", as_no).no[0]
    assert check_formula(m, "P<=0.1 [X inner]", as_no).yes[0]
    better = chain({0: {1: (1, 1)}, 1: {2: (0.6, 0.6), 3: (0.4, 0.4)}}, 4)
    assert check_formula(better, "P>=0.9 [X P>=0.5 [X a]]", a).yes[0]


def test_answers_hold_for_every_chain_in_the_model():
    """Nested formulas and negations: a sure answer is right for every chain inside the bounds."""
    rng = np.random.default_rng(7)
    formulas = [
        "P>=0.6 [ (!a | P<0.3 [ X b ]) U b ]",
        "!P>0.4 [ F<=3 (b & P>=0.2 [ X a ]) ]",
        "P<0.5 [ X !P>=0.35 [ a U b ] ] & !a",
    ]
    decided = 0
    for _ in range(15):
        mid = rng.dirichlet(np.ones(5), size=5)
        width = 0.06 * rng.random((5, 5))
        lo, hi = np.maximum(mid - width, 0), np.minimum(mid + width, 1)
        m = core.IntervalTransitions.from_dense(lo[:, None], hi[:, None])
        sets = {"a": rng.random(5) < 0.4, "b": rng.random(5) < 0.4}
        found = [check_formula(m, f, sets) for f in formulas]
        decided += sum(int((c.yes | c.no).sum()) for c in found)
        for _ in range(10):
            P = np.empty((5, 5))
            for q in range(5):
                _, order, p = m.extreme(rng.random(5), True, np.array([q]))
                P[q, order] = p
            P = 0.5 * P + 0.5 * mid
            truth = core.MarkovTransitions.from_dense(P[:, None])
            for f, c in zip(formulas, found):
                t = check_formula(truth, f, sets)
                assert not np.any(t.yes & c.no) and not np.any(t.no & c.yes)
    assert decided > 100


def test_open_labels_and_states_without_an_input():
    m = chain({0: {1: (0.5, 0.5), 2: (0.5, 0.5)}}, 3)
    goal = np.array([False, True, False])
    c = check_formula(m, "P>=0.5 [X g]", {"g": (goal, goal | (np.arange(3) == 2))})
    assert (c.lower[0], c.upper[0]) == (0.5, 1.0)
    with pytest.raises(ValueError, match="surely"):
        check_formula(m, "g", {"g": (goal, ~goal)})
    with pytest.raises(ValueError, match="mask"):
        check_formula(m, "g", {"g": np.ones(2, bool)})
    with pytest.raises(KeyError):
        check_formula(m, "h", {"g": goal})
    stuck = core.IntervalTransitions(1, [0, 1, 1], [1], [1.0], [1.0])
    c = check_formula(stuck, "P>0 [X true]", {})
    assert list(c.yes) == [True, False] and list(c.no) == [False, True]


# ------------------------------------------------------------------ on the system
@pytest.fixture(scope="module")
def linear(paper):
    cells = paper.first_cells()
    return paper.linear_system(), cells, paper.regions(cells)


def test_first_pictures_of_the_paper(paper, linear):
    """Figs. 4(b), 4(c) and 6(a), all 16 cells."""
    system, cells, sets = linear
    for f, want in (
        (paper.SPEC1, ["n n ? ?", "n n ? ?", "? ? n n", "? ? n n"]),
        (paper.SPEC2, ["n ? ? n", "n n Y ?", "? Y n n", "n ? ? n"]),
    ):
        r = refine_for_formula(system, cells, paper.NONE, f, sets, max_splits=0)
        assert paper.picture(r.cells, r.result.yes, r.result.no) == want
        assert not r.finished
    s = benchmarks.get("random_switched_lahijanian").system
    f = paper.SPEC2_INSIDE
    r = refine_for_formula(s, cells, paper.MODES, f, sets, max_splits=0, controller=True)
    want = ["? ? ? n", "? n Y ?", "? Y n ?", "n ? ? ?"]
    assert paper.picture(r.cells, r.result.yes, r.result.own_no) == want


@pytest.mark.parametrize("rule", ["source", "influence"])
def test_one_step_formula_against_the_exact_probability(paper, linear, rule):
    system, cells, sets = linear
    r = refine_for_formula(
        system, cells, paper.NONE, paper.SPEC1, sets, rule=rule, per_round=10, gap=0.05
    )
    assert r.finished and r.history[-1][1] <= 0.05 and r.cells.n_cells < 320
    x = rl.X.sample(np.random.default_rng(0), 1500)
    lo = np.array([o.lo for o in rl.OBSTACLES.values()])
    p = np.array([system.landing_probability(v, [0.0], (lo, lo + 1)).sum() for v in x])
    q = r.cells.index_of(x)
    assert np.all(r.result.lower[q] <= p + 1e-9) and np.all(p <= r.result.upper[q] + 1e-9)
    assert np.all(p[r.result.yes[q]] < 0.05) and np.all(p[r.result.no[q]] >= 0.05)
    assert 14.5 < r.volume(r.result.yes | r.result.no) < 16


def test_until_agrees_with_the_printed_picture_and_keeps_the_best(paper, linear):
    system, cells, sets = linear
    r = refine_for_formula(system, cells, paper.NONE, paper.SPEC2, sets, per_round=10)
    assert r.finished
    f, q = np.load(paper.FIGURES)["fig5b"].ravel(), r.cells.index_of(paper.points())
    clash = ((f == 1) & r.result.no[q]) | ((f == -1) & r.result.yes[q])
    assert clash.mean() < 0.002
    volumes = [v for _, _, v in r.history]
    assert np.all(np.diff(volumes) <= 1e-12)  # an answer once found is not lost


def test_controller_of_the_switched_system(paper, linear):
    _, cells, sets = linear
    system = benchmarks.get("random_switched_lahijanian").system
    r = refine_for_formula(
        system, cells, paper.MODES, paper.SPEC2_INSIDE, sets, max_splits=300, per_round=30,
        controller=True,
    )  # fmt: skip
    s = r.result
    assert np.all(s.lower <= s.own_upper + 1e-9) and np.all(s.own_upper <= s.upper + 1e-9)
    assert np.all(s.own_no | ~s.no) and not np.any(s.yes & s.own_no)
    rng = np.random.default_rng(1)
    for x in ([0.5, 1.5], [-1.5, 0.1], [1.5, 0.5]):
        n = 1500
        hits = sum(paper.reaches(r, np.array(x), sets, cells, rng) for _ in range(n))
        q = r.cells.index_of(np.array(x))
        assert s.lower[q] > 0.5 and hits / n >= s.lower[q] - 4 * 0.5 / np.sqrt(n)
        assert hits / n <= s.own_upper[q] + 4 * 0.5 / np.sqrt(n)
    # with one fixed mode the guarantee is not better
    for k in range(3):
        one = core.interval_abstraction(system, r.cells, core.FinitePointPartition([[k + 1.0]]))
        at = cells.index_of(r.cells.cell_boxes(np.arange(r.cells.n_cells))[0])
        now = {a: np.append(v[at], False) for a, v in sets.items()}
        assert np.all(formula_bounds(one, paper.SPEC2_INSIDE, now).lower <= s.lower + 1e-8)


def small():
    """x+ = 0.5 x + u + noise on [-1, 1] with two inputs."""
    X = core.Box([-1.0], [1.0])
    f = core.LinearSystem([[0.5]], [[1.0]], X, core.FiniteSet([[-0.3], [0.3]]))
    s = core.StochasticSystem.from_nominal(f, core.UniformNoise([-0.2], [0.2]))
    grid = ddma.RectangularPartition.uniform([-1], [1], [20])
    return core.interval_abstraction(s, grid, core.FinitePointPartition([[-0.3], [0.3]]))


@pytest.mark.parametrize("path", ["X high", "!low U<=3 high", "!low U high"])
def test_synthesis_agrees_with_the_core_solver(path):
    a = small()
    high, low = np.arange(21) >= 15, np.arange(21) < 5
    high[20] = False
    sets = {"high": high, "low": low}
    r = synthesize_formula(a, f"P>=0.8 [{path}]", sets)
    check = formula_bounds(a, f"P>=0.8 [{path}]", sets)
    assert np.all(check.lower <= r.lower + 1e-9) and np.all(r.upper <= check.upper + 1e-9)
    if path != "X high":
        steps = 3 if "3" in path else None
        b = core.probability_bounds(a, steps, target=high, avoid=low)
        np.testing.assert_allclose(r.lower, b.lower, atol=1e-9)
        np.testing.assert_allclose(r.upper, b.upper, atol=1e-9)
        free = ~high & ~low
        own = a.abstract.stochastic_transitions().reach_avoid_probability(
            high, low, steps, np.where(free, r.controller.policy, 0)
        )
        np.testing.assert_allclose(r.own_upper[free], own.upper[free], atol=1e-9)
    # the refined controller picks the better input
    assert r.controller.choose([0.45], 0) == pytest.approx([0.3])
    assert r.guarantee.claim.horizon == {"X high": None}.get(path, 3 if "3" in path else None)
    assert "every controller" in r.guarantee.claim.conditions
    assert {"R-0096", "R-0108"} <= set(r.guarantee.results)


def test_synthesis_with_an_inner_formula_treats_open_states_as_lost():
    a = small()
    high = np.arange(21) >= 15
    high[20] = False
    f = "P>=0.8 [ P<0.9 [ X high ] U<=4 high ]"
    r = synthesize_formula(a, f, {"high": high})
    inner = check_formula(a.abstract.stochastic_transitions(), "P<0.9 [X high]", {"high": high})
    assert np.all(r.lower[~inner.yes & ~high] == 0) and np.all(r.own_upper <= r.upper)
    assert np.any(inner.undecided & ~high & (r.upper > 0))


# ------------------------------------------------------------------ the rules
def test_a_violating_cell_can_cause_the_gap():
    """R-0108, item 3: state 0 goes to the goal or to state 1, half each, exactly. State 1 surely
    violates, but its own interval is all of the gap at state 0."""
    m = chain({0: {1: (0.5, 0.5), 2: (0.5, 0.5)}, 1: {2: (0, 0.8), 3: (0.2, 1)}}, 4)
    c = check_formula(m, "P>=0.85 [F g]", {"g": np.arange(4) == 2})
    assert c.undecided[0] and c.no[1] and c.upper[0] - c.lower[0] == pytest.approx(0.4)
    ptr, _, lo, hi = m.table()
    assert np.array_equal(lo[ptr[0] : ptr[1]], hi[ptr[0] : ptr[1]])


def test_nested_refinement_splits_where_the_inner_answer_is_open(paper, linear):
    system, cells, sets = linear
    f = paper.SPEC3
    r0 = refine_for_formula(system, cells, paper.NONE, f, sets, max_splits=0)
    r = refine_for_formula(system, cells, paper.NONE, f, sets, max_splits=300, per_round=30)
    assert r.volume(r.result.undecided) < 0.4 * r0.volume(r0.result.undecided)
    printed = np.load(paper.FIGURES)["fig5c"].ravel()
    q = r.cells.index_of(paper.points())
    clash = ((printed == 1) & r.result.no[q]) | ((printed == -1) & r.result.yes[q])
    assert clash.mean() < 0.003


def test_sets_given_as_sets(paper, linear):
    system, cells, _ = linear
    sets = {"obs": core.UnionSet(list(rl.OBSTACLES.values()))}
    # closed boxes touch their neighbours, so no more is certain than with the exact masks
    exact = refine_for_formula(system, cells, paper.NONE, paper.SPEC1, linear[2], max_splits=0)
    c = refine_for_formula(system, cells, paper.NONE, paper.SPEC1, sets, max_splits=0)
    assert np.all(c.result.lower <= exact.result.lower + 1e-9)
    assert np.all(exact.result.upper <= c.result.upper + 1e-9)


def test_refusals(paper, linear):
    system, cells, sets = linear
    with pytest.raises(ValueError, match="rule"):
        refine_for_formula(system, cells, paper.NONE, paper.SPEC1, sets, rule="best")
    with pytest.raises(ValueError, match="P~p"):
        refine_for_formula(system, cells, paper.NONE, "obs", sets)
    with pytest.raises(ValueError, match="cuts through"):
        aligned_masks(cells, {"a": core.Box([0.5, 0], [1, 1])})
    model = core.interval_abstraction(system, cells, paper.NONE)
    now = {k: np.append(v, False) for k, v in sets.items()}
    with pytest.raises(ValueError, match="synthesis"):
        synthesize_formula(model, "P<0.05 [X obs]", now)
    with pytest.raises(KeyError):
        formula_bounds(model, "P<0.05 [X wall]", now)
    lossy = core.markov_abstraction(system, cells, paper.NONE)
    with pytest.raises(ValueError, match="error per step"):
        formula_bounds(lossy, paper.SPEC1, now)


def test_masks_and_sets_beyond_the_cells(paper, linear):
    """A run can leave the cells, so a set outside must not be forgotten."""
    system, cells, sets = linear
    wall = {"wall": core.Box([-2, 2], [2, 3])}
    with pytest.raises(ValueError, match="beyond"):
        aligned_masks(cells, wall)
    r = refine_for_formula(system, cells, paper.NONE, "P<0.4 [X wall]", wall, max_splits=0)
    assert r.result.upper[-1] == 1.0
    full = {k: np.append(v, True) for k, v in sets.items()}
    with pytest.raises(ValueError, match="none for the outside"):
        refine_for_formula(system, cells, paper.NONE, paper.SPEC1, full)
    tenths = ddma.RectangularPartition.uniform([0], [1], [10])
    for k in range(1, 11):  # the edges are rounded
        assert aligned_masks(tenths, {"a": core.Box([0.0], [k / 10])})["a"].sum() == k
    for a, b in ((0.5, 0.5), (0, 0), (-1e-12, 0), (1 - 1e-12, 1 + 1e-12)):
        with pytest.raises(ValueError, match="thinner than a cell"):
            aligned_masks(tenths, {"a": core.Box([a], [b])})


def test_masks_with_one_very_small_cell():
    """Small cells far from a set do not make its rounded faces wrong."""
    Q = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-1], [1], [10]))
    for _ in range(24):
        Q = Q.split([0])
    lo, _ = Q.cell_boxes(np.arange(Q.n_cells))
    for a in (-0.6, -0.2, 0.2, 0.4):
        mask = aligned_masks(Q, {"a": core.Box([a], [1])})["a"]
        assert np.array_equal(mask, lo[:, 0] > a - 0.1)
    for halvings in (16, 22):  # the small cell beside the face, for every face
        P = ddma.RectangularPartition.uniform([-10], [10], [200])
        for k in range(1, 200, 7):
            Q = core.AdaptiveBoxPartition(P)
            for _ in range(halvings):
                Q = Q.split([int(Q.index_of(np.array([[-10 + 0.1 * k + 1e-12]]))[0])])
            lo, _ = Q.cell_boxes(np.arange(Q.n_cells))
            mask = aligned_masks(Q, {"a": core.Box([round(-10 + 0.1 * k, 1)], [10])})["a"]
            assert np.array_equal(mask, lo[:, 0] > -10 + 0.1 * k - 1e-12)
    # cells of a few rounding units: only the faces themselves count
    P = ddma.RectangularPartition.uniform([2.0**52], [2.0**52 + 32], [4])
    with pytest.raises(ValueError, match="cuts through"):
        aligned_masks(P, {"a": core.Box([2.0**52 + 2], [2.0**52 + 6])})
    with pytest.raises(ValueError, match="coordinates"):
        aligned_masks(
            ddma.RectangularPartition.uniform([0, 0], [1, 1], [2, 2]), {"a": core.Box([0], [1])}
        )


@pytest.mark.parametrize("far", [1e9, 1e15])
def test_masks_next_to_huge_outer_cells(far):
    """A face is compared by the smallest cell, not by the huge cell beside it."""
    grid = ddma.RectangularPartition.with_margins([-far], [far], [-1], [1], 20)
    for P in (grid, core.AdaptiveBoxPartition(grid)):
        out = aligned_masks(P, {"a": core.Box([-far], [-1]), "b": core.Box([-1], [far])})
        lo, hi = P.cell_boxes(np.arange(22))
        assert np.array_equal(out["a"], hi[:, 0] <= -1) and np.array_equal(out["b"], ~out["a"])
        for b in ([-far, -1.4], [-1.4, -0.9]):
            with pytest.raises(ValueError, match="cuts through"):
                aligned_masks(P, {"a": core.Box(b[:1], b[1:])})
        with pytest.raises(ValueError, match="beyond"):
            aligned_masks(P, {"a": core.Box([-far], [far * (1 + 1e-8)])})
    P = core.AdaptiveBoxPartition(grid).split([0, 21])  # more than one huge cell per side
    lo, _ = P.cell_boxes(np.arange(P.n_cells))
    assert np.array_equal(
        aligned_masks(P, {"a": core.Box([0.5], [1])})["a"], (lo[:, 0] > 0.45) & (lo[:, 0] < 0.95)
    )
    for b in ([0.5 + 1e-6, 1], [0.5, 1 + 1e-6]):
        with pytest.raises(ValueError, match="cuts through"):
            aligned_masks(P, {"a": core.Box(b[:1], b[1:])})
    P = core.AdaptiveBoxPartition(ddma.RectangularPartition([[-far, 0, far]])).split([1], at=[[1]])
    with pytest.raises(ValueError, match="cuts through"):
        aligned_masks(P, {"a": core.Box([1e-5], [1])})


@pytest.mark.parametrize("rule", ["source", "influence"])
def test_sets_that_cut_through_cells(paper, rule):
    """Cells on the border of a set stay undecided; the others are still refined."""
    sets = {"obs": core.Box([-1.5, -1.5], [-0.6, -0.6]), "des": core.Box([0.3, 0.3], [1.2, 1.2])}
    f = "P>=0.9 [obs U des]"
    cells = paper.first_cells()
    r = refine_for_formula(
        paper.linear_system(), cells, paper.NONE, f, sets, max_splits=150, rule=rule
    )
    assert r.cells.n_cells == 166 and not r.finished
    assert r.volume(r.result.undecided) < r.history[0][2]
    switched = benchmarks.get("random_switched_lahijanian").system
    for f in ("P>=0.9 [!obs U<=0 des]", "P>=0.5 [F<=0 des]"):
        s = refine_for_formula(
            switched, cells, paper.MODES, f, sets, max_splits=20, rule=rule, controller=True
        )
        assert set(np.unique(s.result.lower)) <= {0.0, 1.0} and s.cells.n_cells == 36


def test_rounding_at_the_threshold_decides_nothing():
    """The true answers are: no, yes, yes; the sums of the rows are off by rounding."""
    n = np.arange(6)
    m = chain({0: {1: (0, 0.7), 2: (0, 0.2), 3: (0, 0.1), 4: (0, 0.1)}, 5: {0: (1, 1)}}, 6)
    b = {"b": n == 4}
    assert not check_formula(m, "P>0 [X b]", b).yes[0]
    assert not check_formula(m, "P>=0.9 [X P>0 [X b]]", b).yes[5]
    m = chain({0: {1: (0.1, 0.1), 2: (0.2, 0.2), 3: (0.7, 0.7)}}, 4)
    assert not check_formula(m, "P<=0.3 [X b]", {"b": np.isin(np.arange(4), [1, 2])}).no[0]
    P = np.random.default_rng(0).random((60, 1, 60))
    m = core.MarkovTransitions.from_dense(P / P.sum(axis=2, keepdims=True))
    assert not check_formula(m, "P>=1 [X true]", {}).no.any()
    exact = chain({0: {1: (1, 1)}}, 2)
    assert check_formula(exact, "P>=1 [X a]", {"a": np.arange(2) == 1}).yes[0]
    assert check_formula(exact, "P<=0 [X a]", {"a": np.zeros(2, bool)}).yes.all()


def test_with_two_inputs_no_means_no_controller():
    """R-0108, item 3: one input reaches ``a`` surely, the other never."""
    lo = np.zeros((3, 2, 3))
    lo[0, 0, 1] = lo[0, 1, 2] = lo[1, :, 1] = lo[2, :, 2] = 1
    c = check_formula(
        core.IntervalTransitions.from_dense(lo, lo), "P>=0.5 [X a]", {"a": np.arange(3) == 1}
    )
    assert list(c.undecided) == [True, False, False]


def test_reading_undecided_as_no_under_a_negation():
    """R-0108, item 1: then even the lower number is wrong (1, but 0 on the chain with 0.6)."""
    m = chain({0: {1: (1, 1)}, 1: {2: (0.4, 0.6), 3: (0.4, 0.6)}}, 4)
    a = {"a": np.arange(4) == 2}
    c = check_formula(m, "P>=0.9 [X !P>=0.5 [X a]]", a)
    assert (c.lower[0], c.upper[0]) == (0.0, 1.0)


def test_nested_formula_read_as_in_the_source(paper, linear):
    """The gap below 0.05 of Sec. VIII-A for specification 3, on boxes."""
    system, cells, sets = linear
    r = refine_for_formula(system, cells, paper.NONE, paper.SPEC2, sets, per_round=10)
    last, gap = paper.read_as_source(system, cells, sets, r.cells)
    assert gap <= 0.05 and last.cells.n_cells < 600
