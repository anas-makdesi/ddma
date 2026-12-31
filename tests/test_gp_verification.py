"""Verification of a learned system with finitely many actions (R-0124, items 4 to 6)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import RectangularPartition  # noqa: E402
from ddma.core import Assumption, Box  # noqa: E402
from ddma.core.bound.oracles import build_oracle_abstraction  # noqa: E402
from ddma.methods.gp_verification import (  # noqa: E402
    LearnedMap,
    confidence_levels,
    learned_transitions,
    printed_model,
)
from ddma.numerics.gp_confidence import (  # noqa: E402
    ConfidentGaussianProcess,
    rkhs_approximation,
)
from ddma.numerics.rkhs_regression import RadialKernel  # noqa: E402
from ddma.synthesis.pctl import check_formula  # noqa: E402

REPRO = Path(__file__).resolve().parents[1] / "reproductions"
KERNEL = RadialKernel()
MAPS = [np.array([[0.4, 0.1], [0.0, 0.5]]), np.array([[0.9, 0.3], [-0.3, 0.9]])]
X = RectangularPartition.uniform([-1, -1], [1, 1], [16, 16])
GOAL, AVOID = Box([-0.5, -0.5], [0.5, 0.5]), Box([0.5, 0.5], [1, 1])


def learned(delta=0.05, T=150, noise=0.005, actions=(0, 1), seed=0, parts=1):
    rng = np.random.default_rng(seed)
    out = []
    for a in actions:
        x = rng.uniform(-1, 1, (T, 2))
        y = x @ MAPS[a].T + noise * rng.normal(size=(T, 2))
        row = []
        for i in range(2):
            w = MAPS[a][i]
            B, z = rkhs_approximation(
                KERNEL, lambda x, w=w: x @ w, lambda x, w=w: np.tile(w, (len(x), 1)), 0.0,
                [-1, -1], [1, 1],
            )  # fmt: skip
            share = delta / (2 * len(actions))
            row.append(ConfidentGaussianProcess(KERNEL, x, y[:, i], B, noise, share, misfit=z))
        out.append(row)
    return LearnedMap(out, parts=parts)


@pytest.fixture(scope="module")
def model():
    return learned_transitions(learned(), X)


class Boxes:
    """An oracle with given images, for hand-made models."""

    def __init__(self, lo, hi):
        self.lo, self.hi, self.n_actions = lo, hi, lo.shape[1]

    def box_image(self, lo, hi, u):
        return self.lo[:, int(u[0])], self.hi[:, int(u[0])]

    def assumption(self):
        return Assumption("given", "the images are given")


def test_true_steps_are_transitions(model):
    ptr, idx = model.transitions.rows()
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, (2000, 2))
    q = X.index_of(x)
    for a, A in enumerate(MAPS):
        y = x @ A.T
        inside = np.all(np.abs(y) <= 1, axis=1)
        target = np.where(inside, X.index_of(np.clip(y, -1, 1)), model.outside)
        rows = q * 2 + a
        assert all(t in idx[ptr[r] : ptr[r + 1]] for r, t in zip(rows, target))
        assert np.all((model.image_lo[q, a] <= y) & (y <= model.image_hi[q, a]))


def test_transitions_against_brute_force():
    rng = np.random.default_rng(0)
    P = RectangularPartition([np.array([0, 1.0, 1.5, 3.0]), np.array([-1, 0.0, 2.0])])
    lo = rng.uniform(-3, 4, (6, 3, 2))
    hi = lo + rng.exponential(1.0, (6, 3, 2))
    M = learned_transitions(Boxes(lo, hi), P)
    clo, chi = P.cell_boxes(np.arange(6))
    ptr, idx = M.transitions.rows()
    sizes = set()
    for q in range(6):
        for a in range(3):
            meet = np.all((clo <= hi[q, a]) & (chi >= lo[q, a]), axis=1)
            out = np.any((lo[q, a] < P.lo) | (hi[q, a] > P.hi))
            want = np.append(np.flatnonzero(meet), [6] if out else []).astype(int)
            got = idx[ptr[3 * q + a] : ptr[3 * q + a + 1]]
            assert np.array_equal(np.sort(got), want)
            sizes.add(len(want))
    assert 1 in sizes and max(sizes) > 2  # images apart from the grid, and wide ones
    for a in range(3):  # from outside a run may go anywhere
        assert np.array_equal(np.sort(idx[ptr[18 + a] : ptr[19 + a]]), np.arange(7))


def test_answers_hold_for_true_runs(model):
    formula = "P>=0.9 [ (!O & inside) U<=6 G ]"
    found = model.check(formula, {"O": AVOID, "G": GOAL})
    assert found.yes[:-1].sum() > 20 and found.no[:-1].sum() > 10
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, (3000, 2))
    q = X.index_of(x)
    won, lost = np.zeros(3000, bool), np.zeros(3000, bool)
    for _ in range(7):
        won |= ~lost & np.all(np.abs(x) <= 0.5, axis=1)
        lost |= ~won & (np.all(x >= 0.5, axis=1) | np.any(np.abs(x) > 1, axis=1))
        a = rng.integers(0, 2, 3000)
        x = np.where((a == 0)[:, None], x @ MAPS[0].T, x @ MAPS[1].T)
    assert np.all(won[found.yes[q]])
    assert not np.any(won[found.no[q]])
    g = found.guarantee
    assert np.isclose(g.overall_confidence(), 0.95) and g.results == ("R-0124",)
    assert "skovbekk2025formal" in {c.key for c in g.sources}


def test_interval_form_and_leaving(model):
    M = model.model
    lower, upper = M._lower, M._upper
    assert np.all(upper == 1) and set(np.unique(lower)) <= {0.0, 1.0}
    # a run that has left is not inside, and may come back
    stay = model.check("P>=0.95 [ (!inside) U inside ]", {})
    assert stay.yes[:-1].all() and stay.undecided[-1]


def test_sets_made_of_cells(model):
    m = model.mask([GOAL, AVOID])
    centres = X.cell_centers(X.all_indices()) if X.all_indices().ndim > 1 else None
    lo, hi = X.cell_boxes(np.arange(256))
    c = (lo + hi) / 2
    want = np.all(np.abs(c) < 0.5, 1) | np.all(c > 0.5, 1)
    assert np.array_equal(m[:-1], want) and not m[-1]
    assert centres is None or np.allclose(centres, c)
    assert np.array_equal(model.mask(want)[:-1], want)
    with pytest.raises(ValueError, match="cuts through"):
        model.mask(Box([0, 0], [0.3, 0.5]))
    with pytest.raises(ValueError, match="one boolean per cell"):
        model.mask(np.ones(3, bool))


def test_sets_that_reach_out_of_the_grid():
    """x+ = 2x on [-1, 1]: a run can leave the grid into a set (found by the reviews)."""
    P = RectangularPartition.uniform([-1], [1], [8])
    lo, hi = P.cell_boxes(np.arange(8))
    M = learned_transitions(Boxes(2 * lo[:, None], 2 * hi[:, None]), P)
    for S in (Box([0.5], [3]), Box([1], [3])):
        near = M.check("P>=0.95 [ X !O ]", {"O": S})
        assert not near.yes[-2:].any() and near.yes[2:4].all()
        assert not M.check("P>=0.95 [ F<=1 O ]", {"O": S}).no[6:].any()
        assert not M.check("P<=0.05 [ F O ]", {"O": S}).yes[4:].any()
    inner = M.check("P>=0.95 [ X !O ]", {"O": Box([0.5], [1])})
    assert inner.yes[7]  # [0.75, 1] jumps over this O
    assert M.check("P>=0.95 [ X !O ]", {"O": np.arange(8) >= 6}).yes[7]


def test_sets_on_grids_with_very_wide_outer_cells():
    """Edges are compared by the width of the cells, not of the grid (found by a late review)."""
    P = RectangularPartition.with_margins([-1e9], [1e9], [-1], [1], 20)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    kernel = RadialKernel()
    z = np.linspace(-3, 3, 40)[:, None]
    f = lambda x: -0.52 * np.exp(-(x[:, 0] ** 2) / 2)  # noqa: E731, norm 0.52
    gp = ConfidentGaussianProcess(kernel, z, f(z), 0.52, 0.0, 0.05, regulariser=1e-3)
    M = learned_transitions(LearnedMap([[gp]]), P)
    D = Box([0.4], [0.5])
    want = np.isclose(lo[:, 0], 0.4) & np.isclose(hi[:, 0], 0.5)
    assert want.sum() == 1 and np.array_equal(M.mask(D)[:-1], want)
    i = P.index_of(np.array([[0.02]]))[0]
    assert not M.check("P>=1 [ X D ]", {"D": D}).yes[i]  # f(0.02) = -0.52
    assert M.check("P<=0 [ X D ]", {"D": D}).yes[i]
    wide = Box([-1e9], [-1])
    assert M.mask(wide).sum() == np.sum(hi[:, 0] <= -1 + 1e-9)
    for far in (1e9, 1e12, 1e15, 1e17):  # each face is compared by its own size
        P = RectangularPartition.with_margins([-far], [far], [-1], [1], 20)
        M = learned_transitions(Boxes(np.full((22, 1, 1), -1.2), np.full((22, 1, 1), -1.2)), P)
        assert M.mask(Box([-far], [-1])).sum() == 1
        for S in (Box([-far], [-1 - 1e-7]), Box([-1.4], [-0.9]), Box([-far], [-1.4])):
            with pytest.raises(ValueError, match="cuts through"):
                M.check("P>=1 [ X S ]", {"S": S})
    P = RectangularPartition.uniform([2.0**52], [2.0**52 + 8], [8])  # cells of one rounding unit
    M = learned_transitions(Boxes(P.lo + np.zeros((8, 1, 1)), P.lo + np.ones((8, 1, 1))), P)
    assert np.flatnonzero(M.mask(Box([2.0**52 + 3], [2.0**52 + 4]))).tolist() == [3]


def test_sets_thinner_than_a_cell_are_refused():
    P = RectangularPartition.uniform([0], [1], [10])
    M = learned_transitions(Boxes(np.full((10, 1, 1), 0.5), np.full((10, 1, 1), 0.5)), P)
    thin = [(0.5, 0.5), (0.5 - 4e-11, 0.5 + 4e-11), (0, 0), (1, 1), (0, 5e-11), (1 - 5e-11, 1)]
    for S in (Box([a], [b]) for a, b in thin):
        with pytest.raises(ValueError, match="thinner than a cell"):
            M.check("P>=0.9 [ X !O ]", {"O": S})
        with pytest.raises(ValueError, match="thinner than a cell"):
            M.mask([Box([0], [0.5]), S])
    for S in (Box([1], [2]), Box([1 - 1e-12], [1.01]), Box([-1], [0]), Box([5], [5])):  # beside
        assert not M.mask(S).any()


def test_thin_sets_in_the_plane():
    P = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    M = learned_transitions(Boxes(np.zeros((16, 1, 2)), np.zeros((16, 1, 2))), P)
    for S in (Box([0, 0], [1, 0]), Box([0.5, -1], [0.5, 2]), Box([1, 0.5], [1, 0.75])):
        with pytest.raises(ValueError, match="thinner than a cell"):
            M.mask(S)
    assert not M.mask(Box([0, -1], [1, 0])).any()


def test_answers_on_faces_follow_the_cells():
    """f = 0.5, a common face: the state belongs to the upper cell, and so does the answer."""
    P = RectangularPartition.uniform([0], [1], [4])
    M = learned_transitions(Boxes(np.full((4, 1, 1), 0.5), np.full((4, 1, 1), 0.5)), P)
    assert P.index_of(np.array([[0.5]]))[0] == 2
    assert M.check("P>=0.9 [ X G ]", {"G": Box([0], [0.5])}).no[:-1].all()
    assert M.check("P>=0.9 [ X G ]", {"G": Box([0.5], [1])}).yes[:-1].all()


def test_confidence_levels():
    P = RectangularPartition.uniform([-1, -1], [1, 1], [16, 16])
    formula, sets = "P>=0.9 [ F<=1 G ]", {"G": Box([-0.25, -0.25], [0.25, 0.25])}
    deltas = (1e-6, 0.05, 0.5)

    def make(d):
        return learned(d, T=60, noise=0.02, actions=(0,), parts=2)

    yes, no = confidence_levels(make, P, formula, sets, deltas)
    assert set(np.unique(yes)) <= {*deltas, 1.0}
    for d in deltas:
        found = learned_transitions(make(d), P).check(formula, sets)
        assert np.array_equal(yes <= d, found.yes) and np.array_equal(no <= d, found.no)
    assert (yes == 1e-6).any() and len(np.unique(np.append(yes, no))) > 2


def test_error_per_step_counterexample():
    """R-0124, item 5: exact law of the learning error, printed bound 0.96, true value 0 on the
    data sets of probability 0.2."""
    ridge = 0.6 / 6.9
    gains = (1.5 + 1.5 * ridge * np.array([1.0, -4.0])) / (1 + ridge)
    assert np.allclose(gains, [1.5, 0.9])
    P = RectangularPartition([np.array([-2, -1.2, 1.2, 2.0])])
    lo, hi = P.cell_boxes(np.arange(3))
    far = np.maximum(np.abs(lo), np.abs(hi))

    def failure(i, a, eps):
        return sum(p * (np.abs(1.5 - g) * far > eps) for p, g in zip((0.8, 0.2), gains))

    M = printed_model(0.9 * lo[:, None], 0.9 * hi[:, None], failure, P)
    found = check_formula(M, "P<=0.05 [ F<=2 out ]", {"out": np.arange(4) == 3})
    assert np.isclose(1 - found.upper[1], 0.96) and found.yes[1]
    x = 1.0
    assert 1.5 * 1.5 * x > 2  # the system leaves [-2, 2] in two steps


def test_learned_map_with_inputs():
    """(x, u) as one argument: the same boxes as a known shift, and the grid abstraction takes
    it."""
    rng = np.random.default_rng(0)
    z = rng.uniform(-1, 1, (120, 2))

    def f(z):
        return 0.5 * z[:, 0] + 0.4 * z[:, 1]

    w = np.array([0.5, 0.4])
    B, zeta = rkhs_approximation(
        KERNEL, f, lambda x: np.tile(w, (len(x), 1)), 0.0, [-1] * 2, [1] * 2
    )
    g = ConfidentGaussianProcess(KERNEL, z, f(z), B, 0.0, 0.05, misfit=zeta)
    L = LearnedMap([g], joint=True, offset=[3.0])
    lo = np.array([[-0.5], [0.2]])
    a, b = L.box_image(lo, lo + 0.1, [0.3])
    assert np.all(a <= 3 + 0.5 * lo + 0.12) and np.all(b >= 3 + 0.5 * (lo + 0.1) + 0.12)
    assert np.all(b - a < 0.2)
    rows = L.box_image(lo, lo + 0.1, np.array([[0.3], [0.3]]))
    assert np.allclose(rows, (a, b))
    abst = build_oracle_abstraction(LearnedMap([g], joint=True), Box([-1], [1]), [[0.0]], [10])
    assert abst.n_states == 10
    with pytest.raises(ValueError, match="numbered actions"):
        learned_transitions(L, RectangularPartition.uniform([-1], [1], [4]))
    assert "subtracting" in L.assumption().statement and L.assumption().confidence == 1.0


def test_rows_with_different_actions(model):
    L = learned()
    lo, hi = X.cell_boxes(np.arange(4))
    ylo, yhi = L.box_image(lo, hi, np.array([[0], [1], [1], [0]]))
    a = [0, 1, 1, 0]
    assert np.allclose(ylo, model.image_lo[np.arange(4), a])
    assert np.allclose(yhi, model.image_hi[np.arange(4), a])
    for bad in ([2], [0.5], [0, 1]):
        with pytest.raises(ValueError):
            L.box_image(lo[:3], hi[:3], bad)
    with pytest.raises(ValueError, match="one process per coordinate"):
        LearnedMap([[], [1]])
    with pytest.raises(ValueError, match="offset"):
        LearnedMap(L.processes, offset=[1.0])


@pytest.mark.parametrize("points", [20, pytest.param(160, marks=pytest.mark.slow)])
@pytest.mark.parametrize("name", ["acc2d_l4dc", "jet_engine_lavaei"])
def test_declared_knowledge_is_true(name, points):
    """The norm bounds and misfits of the comparison entries, recomputed from the maps (the misfit
    needs a fine grid, 20 s)."""
    from ddma import benchmarks
    from ddma.benchmarks.lavaei_frazzoli import TAU
    from ddma.catalogue._knowledge import knowledge

    b = benchmarks.get(name)
    know = knowledge(b).whole_map
    lo, hi = (np.concatenate([getattr(b.sets[s], e) for s in "XU"]) for e in ("lo", "hi"))
    ls = np.array(know.lengthscale)
    if name == "acc2d_l4dc":
        p = b.setup["parameters"]
        T0, M = p["T0"], p["M"]

        def f(z):
            v = z[:, 1]
            drag = (p["f0"] + p["f1"] * v + p["f2"] * v**2) / M
            return np.stack([z[:, 0] + (v - p["v_c"]) * T0, v + (z[:, 2] - drag) * T0], 1)

        def slope(z):
            v, one = z[:, 1], np.ones(len(z))
            dv = 1 - T0 * (p["f1"] + 2 * p["f2"] * v) / M
            return np.stack([one, T0 * one, 0 * one], 1), np.stack([0 * one, dv, T0 * one], 1)

        curvature = (0.0, 2 * p["f2"] * T0 / M * ls[1] ** 2)
    else:

        def f(z):
            a, b_, u = z.T
            return np.stack([a + TAU * (-b_ - 1.5 * a**2 - 0.5 * a**3), b_ + TAU * (a - u)], 1)

        def slope(z):
            a, one = z[:, 0], np.ones(len(z))
            da = 1 - TAU * (3 * a + 1.5 * a**2)
            return np.stack([da, -TAU * one, 0 * one], 1), np.stack([TAU * one, one, -TAU * one], 1)

        curvature = (4.5 * TAU * ls[0] ** 2, 0.0)
    Xd, Ud, Xn = b.sample_data(np.random.default_rng(0), 200)
    assert np.allclose(Xn, f(np.hstack([Xd, Ud])), atol=1e-9)
    kernel = RadialKernel(lengthscale=know.lengthscale)
    for i in range(2):
        B, zeta = rkhs_approximation(
            kernel, lambda z, i=i: f(z)[:, i] - know.centre[i], lambda z, i=i: slope(z)[i],
            curvature[i], lo, hi, centres=5, ridge=1e-8, points=points,
        )  # fmt: skip
        assert points == 20 or zeta <= know.misfit[i]
        assert 1.49 * B <= know.norm_bound[i] <= 1.52 * B


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(REPRO))
    try:
        yield importlib.import_module("tac2025_skovbekk")
    finally:
        sys.path.remove(str(REPRO))


def test_paper_false_steps(paper, capsys):
    paper.part1()
    paper.part2()
    out = capsys.readouterr().out
    assert "norm 0.887, bound 0.505" in out
    assert "staying two steps is 0.96" in out
    assert "0.900, 0.990, 0.999" in out


def test_paper_figure_2(paper, capsys):
    paper.part3(False)
    out = capsys.readouterr().out
    assert out.count("wrong answers 0") == 2
    assert "414 /  567 /   43" in out
