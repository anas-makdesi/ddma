"""Bundles of target points (Coppola et al. 2024, R-0134)."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods.target_bundle_abstraction import (
    BundledRowTransitions,
    _covered,
    _dual_value,
    _lp_value,
    cell_blocks,
    target_bundle_abstraction,
)
from ddma.methods.target_point_abstraction import (
    SharedRowTransitions,
    target_point_abstraction,
)

pytest.importorskip("scipy")

A = np.array([[0.9, 0.3], [-0.1, 0.8]])
B = np.array([[1.0, 0.2], [0.0, 0.5]])
C = np.array([0.05, 0.02])
LAW = GaussianNoise(std=[0.15, 0.15])
GRID = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [6, 5])


def _system(noise=LAW, U=0.45, B=B):
    U = core.Box([-U] * np.shape(B)[1], [U] * np.shape(B)[1])
    nominal = core.LinearSystem(A, B, core.Box([-1, -1], [1, 1]), U, c=C)
    return core.StochasticSystem.from_nominal(nominal, noise)


def _sampled(n, seed=0, **kwargs):
    return _system(SampledNoise(LAW.sample(np.random.default_rng(seed), n)), **kwargs)


def _model(abstraction):
    return abstraction.abstract.stochastic_transitions()


# ------------------------------------------------------------------ the form of the model
def _random_model(rng, joint):
    n = int(rng.integers(2, 8))
    ptr, idx, lower, upper, rest, laws = [0], [], [], [], [], []
    for _ in range(5):
        at = np.sort(rng.choice(n, rng.integers(0, n + 1), replace=False))
        law = rng.dirichlet(np.full(n, 0.5))
        others = np.delete(law, at)
        idx += at.tolist()
        lower += (law[at] * rng.choice([0, 0.5, 1], at.size)).tolist()
        upper += np.minimum(1, law[at] + rng.choice([0, 0.2], at.size)).tolist()
        base = others.sum() if joint else others.max(initial=0.0)
        rest.append(min(1.0, base + rng.choice([0, 0.1])))
        ptr.append(len(idx))
        laws.append(law)
    rows = SharedRowTransitions(n, ptr, idx, lower, upper, rest, np.zeros(n + 1, int), [], joint)
    first = np.append(0, np.cumsum(rng.integers(0, 3, n)))
    size = rng.integers(1, 4, first[-1])
    member = [r for s in size for r in rng.choice(5, s, replace=False)]
    return BundledRowTransitions(rows, first, np.append(0, np.cumsum(size)), member), laws


@pytest.mark.parametrize("joint", [False, True])
def test_union_mean_is_the_extreme_row_and_the_hull_contains_all_rows(joint):
    rng = np.random.default_rng(int(joint))
    looser = 0
    for _ in range(150):
        m, laws = _random_model(rng, joint)
        hull, V = m.hull(), rng.random(m.n_states)
        pairs = np.flatnonzero(m.enabled_mask)
        np.testing.assert_array_equal(hull.enabled_mask, m.enabled_mask)
        low, high = m.mean(V), m.mean(V, True)
        np.testing.assert_array_equal(m.mean(V, pairs=pairs[::-1]), low[::-1])
        support = m.support()
        for i, pair in enumerate(pairs):
            rows = m.rows_of(pair)
            one = [m.rows._row_means(V, h, rows) for h in (False, True)]
            np.testing.assert_allclose([low[i], high[i]], [min(one[0]), max(one[1])], atol=1e-12)
            bounds = [m.rows.row_bounds(r) for r in rows]
            r = int(hull.rows_of(pair))
            np.testing.assert_array_equal(hull.row_bounds(r)[0], np.min([b[0] for b in bounds], 0))
            np.testing.assert_array_equal(hull.row_bounds(r)[1], np.max([b[1] for b in bounds], 0))
            successors = support.successors(*divmod(int(pair), m.n_inputs))
            for r in rows:
                assert m.contains(pair, laws[r]) and hull.contains(pair, laws[r])
                assert set(np.flatnonzero(laws[r] > 1e-9)) <= set(successors.tolist())
        assert np.all(hull.mean(V) <= low + 1e-12) and np.all(hull.mean(V, True) >= high - 1e-12)
        looser += np.any(hull.mean(V) < low - 1e-6)
    assert looser > 50


def test_hull_adds_up_the_bad_cells_of_all_rows():
    """The example of R-0134, item 3: 0.8 in both rows, 0.6 in the hull."""
    p = [0.8, 0.2, 0.8, 0.2]
    rows = SharedRowTransitions(4, [0, 2, 4], [0, 2, 1, 3], p, p, [0, 0], np.zeros(5, int), [])
    m = BundledRowTransitions(rows, [0, 1, 1, 1, 1], [0, 2], [0, 1])
    good = np.array([1.0, 1.0, 0.0, 0.0])
    assert m.mean(good)[0] == pytest.approx(0.8)
    assert m.hull().mean(good)[0] == pytest.approx(0.6)


def test_union_does_not_contain_mixtures_outside_every_row():
    rows = SharedRowTransitions(2, [0, 1, 2], [0, 1], [1.0, 1.0], [1.0, 1.0], [0, 0], [0, 0, 0], [])
    m = BundledRowTransitions(rows, [0, 1, 1], [0, 2], [0, 1])
    assert m.contains(0, [1, 0]) and m.contains(0, [0, 1]) and not m.contains(0, [0.5, 0.5])
    assert m.hull().contains(0, [0.5, 0.5])
    model, looser = m.to_intervals()
    assert looser and model.contains(0, [0.5, 0.5])


@pytest.mark.parametrize(
    "first, ptr, member, message",
    [
        ([0, 1], [0, 1], [0], "first"),
        ([0, 1, 1], [0, 0], [], "at least one row"),
        ([0, 1, 1], [0, 1], [0, 1], "end at"),
        ([0, 1, 1], [0, 1], [2], "not a row"),
    ],
)
def test_model_refuses_bad_tables(first, ptr, member, message):
    rows = SharedRowTransitions(2, [0, 1, 2], [0, 1], [1.0, 1.0], [1.0, 1.0], [0, 0], [0, 0, 0], [])
    with pytest.raises(ValueError, match=message):
        BundledRowTransitions(rows, first, ptr, member)


# ------------------------------------------------------------------ when a bundle is enabled
def test_the_closed_form_and_the_program_agree_with_a_search():
    rng = np.random.default_rng(3)
    z = np.array(list(itertools.product(np.linspace(-1, 1, 81), repeat=2)))
    for _ in range(60):
        b, h = rng.normal(size=(1, 2)), rng.normal(size=(1, 2, 2)) * rng.integers(0, 2, (1, 2, 2))
        want = np.min(b + z @ h[0].T, axis=1).max()
        got = _dual_value(b, h)[0]
        assert want - 1e-12 <= got <= want + 0.1
        assert got == pytest.approx(_lp_value(b[0], h[0]), abs=1e-9)


def _reach(s, X, q, z):
    """(points, targets): which cell centres the points ``z`` in [-1, 1]^2 of cell q can reach."""
    lo, hi = (v[0] for v in X.cell_boxes([q]))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    d = X.cell_centers(X.all_indices())
    u = (d[None] - C - (x @ A.T)[:, None]) @ np.linalg.inv(B).T
    return x, np.all(np.abs(u) <= s.input_space.hi, axis=2)


@pytest.mark.parametrize("shapes", [((1, 2), (2, 1)), ((1, 3), (2, 2))])
def test_a_bundle_is_enabled_exactly_when_the_whole_cell_reaches_it(shapes):
    s, Z = _system(), np.array(list(itertools.product(np.linspace(-1, 1, 61), repeat=2)))
    blocks = cell_blocks(GRID, *shapes)
    a = target_bundle_abstraction(s, GRID, bundles=blocks)
    f, d = a.relation.interface, GRID.cell_centers(GRID.all_indices())
    enabled = several = 0
    for q in range(GRID.n_cells):
        _, reach = _reach(s, GRID, q, Z)
        want = [b for g in blocks for b in g if reach[:, b].any(axis=1).all()]
        n = int(f.first[q + 1] - f.first[q])
        assert n == len(want)
        for p, b in enumerate(want):
            # exactly the points that the rule "first point that can be reached" uses
            used = {b[i] for i in np.unique(reach[:, b].argmax(axis=1))}
            got = {int(np.flatnonzero(np.all(d == t, axis=1))[0]) for t in f.points(q, p)}
            assert used <= got <= set(b.tolist())
            several += len(got) > 1
        enabled += n
    assert enabled > 20 and several > 10


def test_covering_needs_more_than_the_corners():
    """Two members reach the four corners of the square but not its centre."""
    slope = np.array([[1.0, 0.0]])
    assert not _covered(np.array([[-2.0], [0.1]]), np.array([[-0.1], [2.0]]), slope, 1e-9)
    assert _covered(np.array([[-2.0], [0.0]]), np.array([[0.0], [2.0]]), slope, 1e-9)
    three = np.array([[-2.0], [-0.5], [0.5]]), np.array([[-0.5], [0.5], [2.0]])
    assert _covered(*three, slope, 1e-9)
    assert not _covered(three[0] + [[0], [0.01], [0]], three[1], slope, 1e-9)


def test_the_controller_aims_at_the_first_point_it_can_reach():
    s = _system()
    a, rng = target_bundle_abstraction(s, GRID), np.random.default_rng(4)
    f, aims = a.relation.interface, set()
    model = _model(a)
    for q in range(GRID.n_cells):
        z = rng.uniform(-1, 1, (8, 2))
        x, _ = _reach(s, GRID, q, z)
        for p in np.flatnonzero(model.enabled_mask[q]):
            points = f.points(q, p)
            for y in x:
                u = f.concrete_inputs(y, q, p).points[0]
                assert s.input_space.contains(u)
                hit = np.all(np.abs(A @ y + B @ u + C - points) < 1e-8, axis=1)
                raw = (points - C - A @ y) @ np.linalg.inv(B).T
                can = np.all(np.abs(raw) <= s.input_space.hi, axis=1)
                assert hit[np.argmax(can)]
                aims.add(int(np.argmax(can)))
    assert aims == {0, 1}
    with pytest.raises(ValueError, match="not enabled"):
        f.points(0, 10**6)
    json.dumps(a.to_dict())


# ------------------------------------------------------------------ the abstraction
def test_single_cells_give_the_model_with_target_points():
    s = _sampled(400, U=0.6)
    for options in ({"beta": 0.01}, {"alpha": 0.05, "pilot": 100}):
        a = target_point_abstraction(s, GRID, **options)
        b = target_bundle_abstraction(s, GRID, bundles=cell_blocks(GRID, (1, 1)), **options)
        c = target_bundle_abstraction(s, GRID, **options)
        assert a.guarantees[0].confidence == b.guarantees[0].confidence
        # bundles need no further intervals (R-0134, item 4)
        assert a.method.parameters["intervals"] == c.method.parameters["intervals"]
        V = np.random.default_rng(0).random(GRID.n_cells + 1)
        np.testing.assert_array_equal(_model(a).enabled_mask, _model(b).enabled_mask)
        for highest in (False, True):
            np.testing.assert_allclose(
                _model(a).mean(V, highest), _model(b).mean(V, highest), atol=1e-9
            )


@pytest.mark.parametrize("combine", ["rows", "hull"])
def test_known_law_passes_the_relation_check(combine):
    a = target_bundle_abstraction(_system(), GRID, combine=combine)
    assert a.guarantees[0].confidence == 1.0
    report = core.check_relation(a, n=60, rng=np.random.default_rng(0))
    assert report.n_moves > 0 and not report.refuted


def test_order_of_the_bounds():
    """More bundles help, one row at a time is at least as good as the hull, and both enclose
    the bounds that the known law gives for the controller found."""
    s, goal, stay = (
        _sampled(4000),
        core.Box([-0.34, -0.21], [0.34, 0.21]),
        core.Box([-1, -1], [1, 1]),
    )
    options = {"alpha": 0.05, "pilot": 1000}
    points = core.probability_bounds(target_point_abstraction(s, GRID, **options), 6, target=goal,
                                     safe=stay)  # fmt: skip
    rows = core.probability_bounds(target_bundle_abstraction(s, GRID, **options), 6, target=goal,
                                   safe=stay)  # fmt: skip
    hull = core.probability_bounds(target_bundle_abstraction(s, GRID, combine="hull", **options), 6,
                                   target=goal, safe=stay)  # fmt: skip
    assert np.all(points.lower <= rows.lower + 1e-8) and np.all(hull.lower <= rows.lower + 1e-12)
    assert np.any(points.lower < rows.lower - 0.05) and np.any(hull.lower < rows.lower - 0.01)
    # simulation of the controller found
    rng, true = np.random.default_rng(1), _system()
    q = int(np.argmax(np.where(rows.lower[:-1] < 1, rows.lower[:-1], 0)))
    x0 = GRID.cell_centers(GRID.all_indices())[q]
    wins = 0
    for _ in range(400):
        x = x0
        for t in range(7):
            if goal.contains(x):
                wins += 1
                break
            if t == 6 or np.any(np.abs(x) > 1):
                break
            x = np.ravel(true.sample_step(rng, x, rows.controller.choose(x, t)))
    low, high = rows.at(x0)
    assert 0.1 < low and low - 0.07 <= wins / 400 <= high + 0.07


def test_goals_without_a_time_limit_use_the_interval_form():
    a = target_bundle_abstraction(_sampled(300), GRID, beta=0.01)
    model, looser = _model(a).to_intervals()
    assert looser
    goal = np.append(np.arange(GRID.n_cells) == 14, False)
    v = model.reach_avoid_probability(goal, None, None)
    assert np.all(v.lower <= v.upper)


@pytest.mark.parametrize("U", [([0], [np.inf]), ([-np.inf], [np.inf]), ([-1e9], [1e9])])
def test_wide_and_unbounded_input_sets(U):
    """The tolerance stays small against the cells, so single cells give the same bounds as the
    model with target points."""
    nominal = core.LinearSystem([[1.0]], [[1.0]], core.Box([-2], [2]), core.Box(*U))
    X = ddma.RectangularPartition.uniform([-2], [2], [4])
    goal, out = np.arange(5) == 2, np.arange(5) == 4
    samples = np.random.default_rng(0).normal(0, 0.2, (500, 1))
    for noise in (GaussianNoise(std=[0.2]), SampledNoise(samples)):
        s = core.StochasticSystem.from_nominal(nominal, noise)
        options = {} if isinstance(noise, GaussianNoise) else {"alpha": 0.05}
        a = core.probability_bounds(target_point_abstraction(s, X, **options), 2, target=goal,
                                    avoid=out).lower  # fmt: skip
        for bundles in (None, cell_blocks(X, (3,), (1,))):
            m = target_bundle_abstraction(s, X, bundles=bundles, **options)
            b = core.probability_bounds(m, 2, target=goal, avoid=out).lower
            assert np.all(b >= a - 1e-6) and b[1] > 0.8


def test_rounding_of_the_inputs_cannot_hide_a_miss():
    # The second input is a difference of numbers near 1e9, and its rounding error is a millionth
    # of a cell. It can make the rule prefer a point that the first input misses by just as much.
    A, B, c = np.diag([1, 0.887]), np.diag([1, 0.8]), np.array([0, 1.13e8])
    U = core.Box([-0.499999882, -np.inf], [3, 1.8749998309808695])
    X = core.finite_model.rectangular.RectangularPartition([np.arange(4.0), 1e9 + np.arange(3.0)])
    noise = SampledNoise(np.tile([0.499999941, 0.0], (4000, 1)))
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem(A, B, core.Box(X.lo, X.hi), U, c=c), noise
    )
    targets, x = [[0.5, 1e9 + 0.5], [2.5, 1e9 + 1.5]], np.array([0.999999999999, 1e9])
    a = target_bundle_abstraction(system, X, targets=targets, bundles=[[0, 1]], alpha=0.05)
    q = int(np.ravel_multi_index(tuple(X.locate(x[None])[0]), X.shape))
    assert _model(a).enabled_mask[q].tolist() == [True]
    u = a.relation.interface.concrete_inputs(x, q, 0).points[0]
    successor = A @ x + B @ u + c + noise.samples[0]
    lands = int(np.ravel_multi_index(tuple(X.locate(successor[None])[0]), X.shape))
    highest = max(_model(a).rows.row_bounds(r)[1][lands] for r in _model(a).rows_of(q))
    assert highest > 0.99


def test_rounding_errors_that_overflow_are_refused():
    U = core.Box([0, -5], [1e-307, 5])
    X = core.finite_model.rectangular.RectangularPartition(
        [np.array([0, 1, 2, 1e16]), np.arange(4.0)]
    )
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem(np.diag([0, 0.5]), np.eye(2), core.Box(X.lo, X.hi), U, c=[0.5, 0]),
        SampledNoise(np.zeros((1000, 2))),
    )
    targets = [[0.5, 0.5], [0.5, 1.5], [1e16, 1.5]]
    with pytest.raises(ValueError, match="too large"):
        target_bundle_abstraction(system, X, targets=targets, bundles=[[0, 1]], alpha=0.05)


def test_blocks_of_cells():
    pairs, single = cell_blocks(GRID, (1, 2), (1, 1))
    assert pairs.shape == (6 * 4, 2) and np.all(pairs[:, 1] == pairs[:, 0] + 1)
    assert single.ravel().tolist() == list(range(30))
    assert cell_blocks(GRID, (7, 1))[0].shape == (0, 7)
    assert cell_blocks(GRID, (2, 2))[0][0].tolist() == [0, 1, 5, 6]
    for shape in ((1,), (0, 1)):
        with pytest.raises(ValueError, match="positive sizes"):
            cell_blocks(GRID, shape)


def test_refusals():
    s = _sampled(50)
    for kwargs, message in (
        ({"combine": "mix"}, "combine"),
        ({"bundles": []}, "no bundles"),
        ({"bundles": [[0, 0]]}, "twice"),
        ({"bundles": [[0, 30]]}, "not in 0..29"),
        ({"bundles": [[0.5]]}, "numbers of target points"),
        ({"bundles": [[]]}, "numbers of target points"),
        ({"targets": [[0, 0]]}, "bundles of your own"),
        ({"unseen": "maybe"}, "unseen"),
    ):
        with pytest.raises(ValueError, match=message):
            target_bundle_abstraction(s, GRID, **{"beta": 0.1, **kwargs})
    with pytest.raises(TypeError, match="RectangularPartition"):
        target_bundle_abstraction(s, core.FinitePointPartition([[0, 0]]), beta=0.1)


# ------------------------------------------------------------------ the paper's numbers
def _reproduction():
    path = Path(__file__).parent.parent / "reproductions" / "lcss2024_coppola.py"
    spec = importlib.util.spec_from_file_location("lcss2024_coppola", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    return paper


def test_table_1_and_the_first_example():
    paper = _reproduction()
    # single target points are never enabled on the two coarse grids, bundles are; alpha of Table I
    # follows from the number of enabled pairs of a cell and a bundle
    for r, alpha in ((11, 0.0006), (15, 0.002)):
        system, X = paper.double_integrator(r)
        single, bundled = paper.source_models(system, X, paper.PAIRS)
        assert not _model(single).enabled_mask[:-1].any()
        enabled = _model(bundled).enabled_mask[:-1].sum()
        assert paper.BETA * X.n_cells * 2 * enabled == pytest.approx(alpha, rel=0.06)
    system, X = paper.drift()
    single, bundled = paper.source_models(system, X, ((2, 1),))
    assert not _model(single).enabled_mask[:-1].any()
    assert _model(bundled).enabled_mask[:-1].sum() == 49 * 49
    # one target point on the edge between two cells does it alone
    edge = target_point_abstraction(system, X, targets=paper.edge_points(), beta=0.01)
    assert _model(edge).enabled_mask[:-1].sum() == 49 * 49
