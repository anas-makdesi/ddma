"""Scaled target cells reached by sampled inputs (Nazeri et al. 2025, R-0132)."""

from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.finite_model.finite_stochastic import IntervalTransitions
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods import sampled_target_abstraction as sta
from ddma.methods.sampled_target_abstraction import (
    reachable_targets,
    sampled_target_abstraction,
    smallest_scales,
)

pytest.importorskip("scipy")

U = core.Box([-0.5, -0.5], [0.5, 0.5])
GRID = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [8, 5])  # cells that are no squares
LAW = GaussianNoise(std=[0.08, 0.1])
STEPS = np.linspace(-0.5, 0.5, 9)
INPUTS = np.stack([g.ravel() for g in np.meshgrid(STEPS, STEPS)], axis=1)


def _f(x, u, w=None):
    x, u = np.atleast_2d(x), np.atleast_2d(u)
    return np.stack(
        [
            0.9 * x[:, 0] + 0.2 * np.sin(x[:, 1]) + u[:, 0],
            0.7 * np.cos(x[:, 0]) * x[:, 1] + u[:, 1],
        ],
        axis=1,
    )


#: largest absolute partial derivatives on the grid
SLOPES = np.array([[0.9, 0.2], [0.7 * np.sin(1), 0.7]])


def _system(noise=LAW, f=_f, box=U):
    states = core.Box([-1, -1], [1, 1])
    return core.StochasticSystem.from_nominal(core.DiscreteTimeSystem(f, states, box), noise)


def _sampled(n, seed=0, law=LAW):
    return _system(SampledNoise(law.sample(np.random.default_rng(seed), n)))


def _reach(**options):
    options = dict(inputs=INPUTS, states=3) | options
    return reachable_targets(_system(), GRID, SLOPES, **options)


def _model(abstraction):
    return abstraction.abstract.stochastic_transitions()


def _centre(X, q):
    lo, hi = X.cell_boxes(np.array([q]))
    return 0.5 * (lo + hi)[0]


REACH = _reach()


# ------------------------------------------------------------------ the factors
def test_smallest_scales_agrees_with_a_loop_and_with_the_kernel():
    rng = np.random.default_rng(0)
    S, V, A = 200, 6, 5
    x, target = rng.integers(0, A, S), rng.integers(0, 7, S)
    gain, dist, need = rng.random((S, 2)), rng.random((S, 2)), rng.random((A, V, 2))
    gain[50:100], dist[50:100], x[50:100] = gain[:50], dist[:50], x[:50]  # ties
    target[50:100] = target[:50]
    best, arg = smallest_scales(x, target, gain, dist, need, 9, "numpy")
    for j in range(9):
        for v in range(V):
            values = [
                (max(gain[s] * need[x[s], v] + dist[s]), s) for s in range(S) if target[s] == j
            ]
            assert (best[j, v], arg[j, v]) == (min(values) if values else (np.inf, -1))
    if sta._core is not None:
        again = smallest_scales(x, target, gain, dist, need, 9, "cpp")
        np.testing.assert_array_equal(best, again[0])
        np.testing.assert_array_equal(arg, again[1])


@pytest.mark.parametrize("scale", ["coordinates", "ball"])
def test_every_state_of_a_cell_reaches_the_scaled_target(scale):
    r = _reach(scale=scale)
    lo, hi = r.boxes()
    rng = np.random.default_rng(1)
    c_lo, c_hi = GRID.cell_boxes(r.cell_of)
    assert r.scale.size > 100 and r.scale.max() <= 1.5
    for _ in range(40):
        x = c_lo + rng.choice([0, 1, rng.random()], c_lo.shape) * (c_hi - c_lo)
        piece = [r.piece_of(a, q) for a, q in zip(x, r.cell_of)]
        y = _f(x, r.inputs[r.chosen[np.arange(len(x)), piece]])
        assert np.all(y >= lo - 1e-12) and np.all(y <= hi + 1e-12)


def _key(r):
    return r.cell_of * GRID.n_cells + r.target_of


def test_factors_per_coordinate_are_never_larger():
    ball = _reach(scale="ball")
    at = np.searchsorted(_key(REACH), _key(ball))
    np.testing.assert_array_equal(_key(REACH)[at], _key(ball))
    assert REACH.scale.size >= ball.scale.size
    assert np.all(REACH.scale[at] <= ball.scale + 1e-12) and np.any(REACH.scale[at] < ball.scale)


def test_equation_10_is_exact_for_square_cells_only():
    square = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [6, 6])
    a, b = (
        reachable_targets(_system(), square, SLOPES, inputs=INPUTS, states=3, scale=scale)
        for scale in ("ball", "secant")
    )
    np.testing.assert_allclose(a.scale, b.scale, atol=1e-9)
    slow = _system(f=lambda x, u, w=None: _f(0.5 * np.atleast_2d(x), u))
    ball, secant = (
        reachable_targets(
            slow, GRID, 0.5 * SLOPES, inputs=INPUTS, states=3, scale=scale, max_scale=5
        )
        for scale in ("ball", "secant")
    )
    at = np.searchsorted(_key(secant), _key(ball))
    line, exact = secant.scale[at], ball.scale
    between = (exact >= 1) & (exact <= 2)
    assert np.all(line[between] >= exact[between] - 1e-9)
    assert np.all(line[~between] <= exact[~between] + 1e-9)
    assert np.any(line[~between] < exact[~between] - 0.01)


def test_equation_10_misses_the_scaled_cell():
    """R-0132, item 2: a cell with half widths (pi/32, 0.2), successor 0.1 above its centre."""
    X = ddma.RectangularPartition.uniform([-np.pi, -2], [np.pi, 2], [32, 10])
    centre = X.lo + (np.array([20, 5]) + 0.5) * [np.pi / 16, 0.4]
    f = lambda x, u, w=None: 0.01 * np.atleast_2d(x) + np.atleast_2d(u)  # noqa: E731
    s = _system(f=f, box=core.Box([-9, -9], [9, 9]))
    options = dict(inputs=[centre + [0, 0.1]], states=1)
    for scale, inside in (("secant", False), ("ball", True), ("coordinates", True)):
        r = reachable_targets(s, X, 0.01 * np.eye(2), scale=scale, **options)
        q = int(X.index_of(np.array([[0.1, 0.2]]))[0])
        e = np.flatnonzero((r.cell_of == q))[0]
        box = core.Box(*(b[e] for b in r.boxes()))
        assert bool(np.all(box.contains(f(_centre(X, q), r.inputs[r.chosen[e, 0]])))) == inside
    a = sampled_target_abstraction(
        _system(SampledNoise(np.zeros((9, 2))), f, core.Box([-9, -9], [9, 9])),
        X, 0.01 * np.eye(2), scale="secant", alpha=0.1, **options,
    )  # fmt: skip
    assert a.guarantees[0].confidence == 0.0 and "eq. (10)" in a.guarantees[0].note


def test_data_gives_the_same_result_as_the_simulator():
    pairs = []
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    for i in range(3):
        for k in range(3):
            pairs.append(lo + (np.array([i, k]) + 0.5) / 3 * (hi - lo))
    x = np.repeat(np.stack(pairs, axis=1).reshape(-1, 2), len(INPUTS), axis=0)
    u = np.tile(INPUTS, (len(x) // len(INPUTS), 1))
    data = ddma.TransitionData(x, u, _f(x, u))
    r = _reach(inputs=None, states=None, data=data, pieces=3)
    np.testing.assert_array_equal(r.first, REACH.first)
    np.testing.assert_array_equal(r.target_of, REACH.target_of)
    np.testing.assert_allclose(r.scale, REACH.scale, atol=1e-9)
    few = _reach(inputs=None, states=None, data=ddma.TransitionData(x[:81], u[:81], _f(x, u)[:81]))
    assert set(few.cell_of) <= {0}
    with pytest.raises(ValueError, match="states"):
        _reach(inputs=None, states=None, data=ddma.TransitionData(
            None, u, None, outputs=x, successor_outputs=x))  # fmt: skip


# ------------------------------------------------------------------ the abstraction
def test_known_law_passes_the_relation_check():
    a = sampled_target_abstraction(_system(), GRID, SLOPES, inputs=INPUTS, states=3)
    assert a.guarantees[0].confidence == 1.0
    report = core.check_relation(a, n=40, rng=np.random.default_rng(0))
    assert report.n_moves > 0 and not report.refuted
    json.dumps(a.to_dict())
    q, p = 12, 0
    assert a.relation.interface.target(q, p).contains(
        _f(
            _centre(GRID, q),
            a.relation.interface.concrete_inputs(_centre(GRID, q), q, p).points,
        )
    )


@pytest.mark.parametrize("pilot", [0, 80])
def test_true_laws_lie_in_the_model_at_the_stated_confidence(pilot):
    rng = np.random.default_rng(3)
    c_lo, c_hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    e = rng.choice(REACH.scale.size, 60)
    q = REACH.cell_of[e]
    lo, hi = GRID.cell_boxes(q)
    x = lo + rng.random(lo.shape) * (hi - lo)
    piece = [REACH.piece_of(a, b) for a, b in zip(x, q)]
    y = _f(x, REACH.inputs[REACH.chosen[e, piece]])
    laws = [LAW.box_probability(c_lo, c_hi, v[None], None)[0] for v in y]
    laws = [np.append(v, 1 - v.sum()) for v in laws]
    wrong = 0
    for seed in range(40):
        a = sampled_target_abstraction(_sampled(320, seed), GRID, reach=REACH, alpha=0.2,
                                       merge=0.02, pilot=pilot)  # fmt: skip
        m = _model(a)
        pairs = q * m.n_inputs + e - REACH.first[q]
        wrong += not all(m.contains(pair, law) for pair, law in zip(pairs, laws))
    assert a.guarantees[0].confidence == pytest.approx(0.8)
    assert wrong <= 14  # at most 0.2 * 40 = 8 expected; 15 or more has probability below 1 %


def test_number_of_intervals_and_the_rule_for_unseen_cells():
    s, R, K = _sampled(200), REACH.scale.size, GRID.n_cells
    each = sampled_target_abstraction(s, GRID, reach=REACH, alpha=0.1, pilot=0)
    assert each.method.parameters["intervals"] == R * (K + 1)
    a = sampled_target_abstraction(s, GRID, reach=REACH, alpha=0.1)
    assert a.method.parameters["samples"] == 150 and a.method.parameters["pilot"] == 50
    assert a.method.parameters["intervals"] < R * (K + 1)
    assert a.guarantees[0].confidence == pytest.approx(0.9)
    zero = sampled_target_abstraction(s, GRID, reach=REACH, alpha=0.1, unseen="zero")
    assert zero.guarantees[0].confidence == 0.0 and "do not justify" in zero.guarantees[0].note
    m = _model(zero)
    assert isinstance(m, IntervalTransitions)
    pairs = np.flatnonzero(m.enabled_mask[:-1])
    # the outside keeps a positive upper bound everywhere, other cells do not
    outside = m.mean(np.append(np.zeros(K), 1.0), highest=True, pairs=pairs)
    assert np.all(outside > 0)
    count = np.array([(m.mean(v, True, pairs) > 0).sum() for v in np.eye(K + 1)[:-1]])
    assert count.sum() < R * K / 2


def test_bounds_hold_in_simulation_without_a_time_limit():
    goal, avoid = (
        core.Box([-0.251, -0.201], [0.251, 0.201]),
        np.append(np.zeros(GRID.n_cells, bool), True),
    )
    a = sampled_target_abstraction(_sampled(4000), GRID, reach=REACH, alpha=0.05, merge=0.01)
    b = core.probability_bounds(a, None, target=goal, avoid=avoid)
    long = core.probability_bounds(a, 4000, target=goal)
    np.testing.assert_allclose(b.lower[:-1], long.lower[:-1], atol=1e-5)
    rng = np.random.default_rng(5)
    x0 = np.array([0.9, 0.9])
    low = b.at(x0)[0]
    assert low > 0.5
    reached = 0
    for _ in range(300):
        x = x0
        for t in range(200):
            u = b.controller.choose(x, t)
            x = np.ravel(_f(x, u)) + LAW.sample(rng, 1)[0]
            if goal.contains(x) or not np.all(np.abs(x) <= 1):
                break
        reached += bool(goal.contains(x))
    assert reached / 300 >= low - 0.09


def test_no_reachable_target_leaves_an_empty_model():
    a = sampled_target_abstraction(
        _sampled(50), GRID, SLOPES, inputs=INPUTS, max_scale=0.1, alpha=0.1
    )
    assert not _model(a).enabled_mask[:-1].any() and a.guarantees[0].confidence == 1.0
    stay = np.append(np.ones(GRID.n_cells, bool), False)
    assert np.all(core.probability_bounds(a, 3, safe=stay).lower == 0)


def test_outside_the_grid_every_input_answers():
    a = sampled_target_abstraction(_system(), GRID, reach=REACH)
    f = a.relation.interface
    assert f.concrete_inputs([3.0, 0.0], GRID.n_cells, 0) is a.concrete.input_space
    with pytest.raises(ValueError, match="not enabled"):
        f.target(0, 10_000)


def test_inputs_must_lie_in_any_kind_of_input_set():
    few = core.FiniteSet([[0.0, 0.0], [0.5, 0.0]])
    with pytest.raises(ValueError, match="outside the input set"):
        reachable_targets(_system(box=few), GRID, SLOPES, inputs=INPUTS, states=3)
    r = reachable_targets(_system(box=few), GRID, SLOPES, inputs=few.points, states=3)
    assert set(np.unique(r.chosen)) <= {0, 1}
    with pytest.raises(ValueError, match="outside the input set"):
        sampled_target_abstraction(_system(box=few), GRID, reach=REACH)


def test_factors_of_another_system_are_noticed():
    other = _system(f=lambda x, u, w=None: _f(x, -np.atleast_2d(u)))
    with pytest.raises(ValueError, match="do not belong to this system"):
        sampled_target_abstraction(other, GRID, reach=REACH)
    with pytest.raises(ValueError, match="do not belong to this system"):  # wrong slopes
        sampled_target_abstraction(_system(), GRID, 0 * SLOPES, inputs=INPUTS, pieces=3)


def test_recorded_data_needs_no_formula():
    def unknown(x, u, w=None):
        raise NotImplementedError("unknown f")

    rng = np.random.default_rng(4)
    x, u = rng.uniform(-1, 1, (20_000, 2)), rng.uniform(-0.5, 0.5, (20_000, 2))
    x[0], u[0] = 5, 3  # outside the grid: not used
    s = _system(SampledNoise(LAW.sample(rng, 200)), unknown)
    data = ddma.TransitionData(x, u, _f(x, u))
    a = sampled_target_abstraction(s, GRID, SLOPES, data=data, pieces=2, alpha=0.1)
    assert a.guarantees[0].confidence == pytest.approx(0.9)
    assert _model(a).enabled_mask[:-1].any()
    assert "noise_free_samples" in {h.name for h in a.guarantees[0].assumptions}
    u[1] = 3
    with pytest.raises(ValueError, match="outside the input set"):
        reachable_targets(s, GRID, SLOPES, data=ddma.TransitionData(x, u, _f(x, u)))


def test_choice_of_the_cells_does_not_depend_on_the_counted_samples():
    s = LAW.sample(np.random.default_rng(0), 200)
    far = s.copy()
    far[-1] = 1e9
    a, b = (
        sampled_target_abstraction(_system(SampledNoise(v)), GRID, reach=REACH, alpha=0.1)
        for v in (s, far)
    )
    for x, y in zip(_model(a).table()[:2], _model(b).table()[:2]):
        np.testing.assert_array_equal(x, y)


def test_refusals():
    s = _sampled(20)
    for change, message in [
        (dict(scale="line"), "scale must"), (dict(max_scale=0), "max_scale"),
        (dict(inputs=None), "either inputs"), (dict(states=0), "whole numbers"),
        (dict(inputs=[[2.0, 0.0]]), "outside the input set"), (dict(inputs=[[1.0]]), "inputs must"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=message):
            _reach(**change)
    for slopes, message in [(np.ones(3), "shape"), (-SLOPES, "bounds >= 0")]:
        with pytest.raises(ValueError, match=message):
            reachable_targets(s, GRID, slopes, inputs=INPUTS)
    for options, message in [
        (dict(), "alpha"), (dict(alpha=0.1, interval="source"), "interval"),
        (dict(alpha=0.1, unseen="never"), "unseen"), (dict(alpha=0.1, pilot=20), "pilot"),
        (dict(alpha=0.1, pilot=5, unseen="zero"), "pilot is for"),
        (dict(alpha=0.1, states=3), "go into reachable_targets"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=message):
            sampled_target_abstraction(s, GRID, reach=REACH, **options)
    other = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [4, 5])
    with pytest.raises(ValueError, match="another grid"):
        sampled_target_abstraction(s, other, reach=REACH, alpha=0.1)
    with pytest.raises(ValueError, match="slopes"):
        sampled_target_abstraction(s, GRID, alpha=0.1)
    with pytest.raises(ValueError, match="known from samples"):
        sampled_target_abstraction(_system(), GRID, reach=REACH, alpha=0.1)
    with pytest.raises(TypeError, match="from_nominal"):
        reachable_targets(s.nominal if hasattr(s, "nominal") else None, GRID, SLOPES, inputs=INPUTS)


# ------------------------------------------------------------------ the paper's car
def test_car_example_matches_the_map_of_the_paper():
    """Fig. 6(a) with the source's rule, and the start state behind Table 1."""
    path = Path(__file__).parent.parent / "reproductions" / "l4dc2025_nazeri.py"
    spec = importlib.util.spec_from_file_location("l4dc2025_nazeri", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    with np.load(path.parent / "data" / "l4dc2025_nazeri.npz") as data:
        maps = {k: data[k] / 255 for k in data.files}
    case = paper.CASES["car"]
    reach = paper.factors(case)
    _, b = paper.bounds(case, reach, 1_000)
    gap = np.abs(b.lower[:-1] - maps["car_cp1"].ravel())
    assert gap.mean() < 0.04 and b.lower[:-1].mean() == pytest.approx(0.291, abs=0.005)
    cell, off = paper.table_cell("car", maps)
    assert off < 0.004
    x0 = np.mean(case["X"].cell_boxes(np.array([cell])), axis=0)[0]
    assert paper.simulate(case, reach, b, x0, runs=1_000) >= b.lower[cell]


@pytest.mark.parametrize("parts", [8, 11, 14, 30])
def test_a_state_with_much_larger_numbers(parts):
    # the corners of the cells of the first state are rounded to about 1e-6 of a cell, and the
    # second state becomes the first, less 1e9
    grid = np.linspace(0, 1, parts)
    system = _system(f=lambda x, u, w=None: np.stack([0 * x[:, 0] + 1e9 + 0.5, x[:, 0] - 1e9], 1))
    slopes = np.array([[0.0, 0], [1, 0]])
    for shift in np.random.default_rng(0).uniform(-0.3, 0.3, 5) / parts:
        X = core.finite_model.rectangular.RectangularPartition([1e9 + grid, grid + shift])
        reach = reachable_targets(system, X, slopes, inputs=[[0.0, 0.0]], states=1, max_scale=3)
        lo, hi = reach.boxes()
        assert reach.scale.size
        c_lo, c_hi = X.cell_boxes(reach.cell_of)
        assert np.all(lo[:, 1] - 1e-9 <= c_lo[:, 0] - 1e9)  # these differences are exact
        assert np.all(c_hi[:, 0] - 1e9 <= hi[:, 1] + 1e-9)


def test_a_cell_cut_into_many_pieces():
    # one input per piece brings the second state back to 0, so the target cell can be as small as a
    # piece, and the rounded corners of the first state are no longer small against it
    parts, x0 = 1000, 53949.16246139302

    def f(x, u, w=None):
        return np.stack([0 * x[:, 0] + x0 + 0.5, x[:, 0] - x0 - u[:, 0]], 1)

    system = _system(f=f, box=core.Box([0, 0], [1, 1]))
    small = np.linspace(-0.51, 0.51, 2) / parts
    X = core.finite_model.rectangular.RectangularPartition([[x0, x0 + 1], small])
    inputs = np.zeros((parts, 2))
    inputs[:, 0] = x0 + (np.arange(parts) + 0.5) / parts - x0
    slopes = np.array([[0.0, 0], [1, 0]])
    reach = reachable_targets(system, X, slopes, inputs=inputs, states=[parts, 1], max_scale=3)
    lo, hi = reach.boxes()
    corners = x0 + np.arange(parts) / parts
    for x in np.concatenate([corners, np.nextafter(corners[1:], 0)]):
        u = reach.inputs[reach.chosen[0, reach.piece_of([x, 0.0], 0)]][0]
        after = Fraction(x) - Fraction(x0) - Fraction(u)
        assert Fraction(lo[0, 1]) - Fraction(1e-13) <= after <= Fraction(hi[0, 1]) + Fraction(1e-13)
