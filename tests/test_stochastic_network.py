"""Networks with noise as interval models (Adams, Lahijanian and Laurenti 2022)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.methods.formula_refinement import aligned_masks
from ddma.methods.neural_network import LinearBounds, NeuralNetwork
from ddma.methods.stochastic_network import (
    AffineBoundSystem,
    _score,
    network_system,
    refine_for_trace,
    trace_bounds,
    whiten,
)

X = core.Box([-1.0, -1.0], [1.0, 1.0])


def networks(rng, activation="relu", n=2, m=2, size=8):
    out = []
    for _ in range(m):
        W = [rng.normal(0, 0.7, (size, n)), rng.normal(0, 0.4, (n, size))]
        out.append(NeuralNetwork(W, [rng.normal(0, 0.4, size), rng.normal(0, 0.2, n)],
                                 activation=activation))  # fmt: skip
    return out


def linear_network(A, b=(0.0, 0.0)):
    return NeuralNetwork([A], [np.asarray(b)])


def points(A):
    return core.FinitePointPartition(A.input_space)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_bounds_contain_the_true_probabilities(activation):
    rng = np.random.default_rng(1)
    nets = networks(rng, activation)
    noise = core.GaussianNoise(0.0, std=[0.2, 0.3])
    lo = rng.uniform(-1, 0.6, (5, 2))
    hi = lo + rng.uniform(0.05, 0.4, (5, 2))
    cells = RectangularPartition.uniform(X.lo, X.hi, [4, 5])
    t_lo, t_hi = cells.cell_boxes(np.arange(cells.n_cells))
    got = {}
    for hull in ("none", "overlap", "all"):
        s = network_system(nets, X, noise, hull=hull)
        for a in (0.0, 1.0):
            u = np.full((5, 1), a)
            r = got[hull, a] = s.landing_range(lo, hi, u, u, (t_lo, t_hi))
            for i in range(5):
                x = np.vstack([rng.uniform(lo[i], hi[i], (300, 2)), lo[i], hi[i]])
                for j in range(0, cells.n_cells, 3):
                    p = s.landing_probability(
                        x, np.full((len(x), 1), a), core.Box(t_lo[j], t_hi[j])
                    )
                    assert p.min() >= r.lo[i, j] - 1e-12 and p.max() <= r.hi[i, j] + 1e-12
    for a in (0.0, 1.0):
        none, some, every = (got[h, a] for h in ("none", "overlap", "all"))
        assert np.all(some.lo >= none.lo) and np.all(every.lo >= some.lo)
        assert np.any(some.lo > none.lo + 1e-6)
        assert np.array_equal(some.hi, none.hi)


def test_corner_rule_is_the_minimum_over_all_corners_of_the_boxes():
    """Lemma 1 of the source with all 2^n * 2^n points, against the rule per coordinate."""
    rng = np.random.default_rng(2)
    noise = core.GaussianNoise(0.0, std=[0.25, 0.4])
    s = network_system(networks(rng, m=1), X, noise, hull="all")
    lo, hi, u = np.array([[-0.3, 0.1]]), np.array([[0.2, 0.5]]), np.zeros((1, 1))
    B = s.affine_bounds(lo, hi, u, u)
    corner = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1.0]])
    low, high = B.b_lo[0] + corner @ B.A_lo[0].T, B.b_hi[0] + corner @ B.A_hi[0].T
    means = np.array([[low, high][i][:, 0].tolist() + [low, high][j][:, 1].tolist()
                      for i in (0, 1) for j in (0, 1)])  # fmt: skip
    means = np.concatenate([np.c_[m[:4], m[4:]] for m in means])
    still = core.StochasticSystem.from_nominal(  # x^+ = x + noise: the mean is the state
        linear_system(np.eye(2)), noise
    )
    for target in (core.Box([-0.2, -0.3], [0.1, 0.4]), core.Box([-2, -2], [2, 2])):
        p = still.landing_probability(means, np.zeros((len(means), 1)), target).min()
        got = s.landing_range(lo, hi, u, u, target).lo
        box = replace(s, hull="none").landing_range(lo, hi, u, u, target).lo
        assert float(got[0, 0]) == pytest.approx(max(p, float(box[0, 0])), abs=1e-12)


def linear_system(A):
    return core.DiscreteTimeSystem(
        lambda x, u, w=None: x @ A.T, core.Box([-9.0, -9.0], [9.0, 9.0]),
        core.FiniteSet(np.zeros((1, 1))),
    )  # fmt: skip


def test_rotation_shows_the_gain_of_the_hull():
    """For a rotation by 45 degrees the image of a square is a square on its corner; the box
    around it has twice the area, and its corners give a much smaller probability."""
    c = np.sqrt(0.5)
    f = linear_network(np.array([[c, -c], [c, c]]))
    noise = core.GaussianNoise(0.0, std=0.1 * np.ones(2))
    lo, hi, u = np.array([[-0.2, -0.2]]), np.array([[0.2, 0.2]]), np.zeros((1, 1))
    target = core.Box([-0.3, -0.3], [0.3, 0.3])
    box, hull = (
        network_system([f], X, noise, hull=h).landing_range(lo, hi, u, u, target).lo[0, 0]
        for h in ("none", "all")
    )
    x = np.random.default_rng(0).uniform(-0.2, 0.2, (4000, 2))
    x = np.vstack([x, [[0.2, 0.2], [0.2, -0.2]]])
    s = network_system([f], X, noise)
    true = s.landing_probability(x, np.zeros((len(x), 1)), target).min()
    assert hull == pytest.approx(true, abs=1e-9)
    assert box < 0.7 * hull


def test_whitening():
    rng = np.random.default_rng(3)
    cov = np.array([[0.04, 0.015], [0.015, 0.02]])
    nets, noise = networks(rng, "tanh"), core.GaussianNoise([0.1, -0.05], cov)
    T, new, unit = whiten(nets, noise)
    np.testing.assert_allclose(T @ cov @ T.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(unit.cov, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(unit.mean, T @ noise.mean, atol=1e-12)
    x = rng.uniform(-1, 1, (50, 2))
    for f, g in zip(nets, new):
        np.testing.assert_allclose(g(x @ T.T), f(x) @ T.T, atol=1e-10)
    with pytest.raises(TypeError, match="cut off"):
        whiten(nets, core.GaussianNoise(0.0, cov, support=X))
    with pytest.raises(ValueError, match="singular"):
        whiten(nets, core.GaussianNoise(0.0, np.diag([1.0, 0.0])))


# ------------------------------------------------------------------ goals
def corridor(std=0.1, n=8, hull="overlap"):
    """Two moves, right and left, by 0.3 in x_1; both pull x_2 to 0."""
    nets = [linear_network(np.diag([1.0, 0.5]), [v, 0.0]) for v in (0.3, -0.3)]
    s = network_system(nets, X, core.GaussianNoise(0.0, std=[std, std]), hull=hull)
    return s, RectangularPartition.uniform(X.lo, X.hi, [n, n])


SETS = {"d": core.Box([0.5, -1.0], [1.0, 1.0]), "e": core.Box([-1.0, -1.0], [-0.5, 1.0]),
        "o": core.Box([-0.25, 0.5], [0.25, 1.0])}  # fmt: skip


def masks(P, names, outside=True):
    out = aligned_masks(core.AdaptiveBoxPartition(P), {k: SETS[k] for k in names})
    return {k: np.append(v, False) if outside else v for k, v in out.items()}


def test_controller_meets_the_goal_as_often_as_promised():
    s, P = corridor()
    A = core.interval_abstraction(s, P, points(s))
    r = trace_bounds(A, "G !o & F d & F e", masks(P, "deo"))
    assert np.all(r.lower <= r.own_upper) and np.all(r.own_upper <= r.upper)
    x0 = np.array([0.0, -0.1])
    q = int(P.index_of(x0[None])[0])
    assert 0.5 < r.lower[q]
    rng, done, N = np.random.default_rng(0), 0, 400
    final = r.goal.model.automaton.n_states - 1
    for _ in range(N):
        _, memory, _ = r.controller.closed_loop(x0, rng, 60)
        done += final in memory
    slack = 3.5 * np.sqrt(0.25 / N)
    assert r.lower[q] - slack <= done / N <= r.own_upper[q] + slack
    yes, no = r.classify(0.5)
    assert yes[q] and not np.any(yes & no)
    assert r.lower[-1] == 0 and r.upper[-1] == 0  # outside


def test_leaving_counts_only_when_asked():
    s, P = corridor(std=0.3, n=4)
    A = core.interval_abstraction(s, P, points(s))
    sets = masks(P, "d")
    inside, free = (trace_bounds(A, "F d", sets, stay_inside=v) for v in (True, False))
    assert np.all(free.upper >= inside.upper - 1e-9)
    assert free.upper[-1] == 1  # nothing is known about a run that left
    with pytest.raises(ValueError, match="reserved"):
        trace_bounds(A, "F inside_cells", {"inside_cells": sets["d"]})
    with pytest.raises(ValueError, match="no set given"):
        trace_bounds(A, "F d & F e", sets)


def test_refinement_closes_the_gap():
    s, P = corridor(std=0.15, n=4)
    r = refine_for_trace(s, P, "G !o & F d", masks_first(P), rounds=3, per_round=12)
    n, low, high = (np.array(v) for v in zip(*r.history))
    assert np.all(np.diff(n) > 0) and n[-1] == r.cells.n_cells
    assert low[-1] > low[0] + 0.05 and high[-1] - low[-1] < high[0] - low[0]
    assert r.volume(np.ones(n[-1], bool)) == pytest.approx(4.0)
    final = {k: np.append(v, False) for k, v in masks_first(r.cells).items()}
    again = trace_bounds(r.abstraction, "G !o & F d", final)
    np.testing.assert_array_equal(again.lower, r.result.lower)


def masks_first(P):
    sets = {"d": core.Box([0.5, -1.0], [1.0, 1.0]), "o": core.Box([-0.5, 0.5], [0.0, 1.0])}
    return aligned_masks(P, sets)


def test_a_set_that_cuts_through_a_cell():
    s, P = corridor()
    A = core.interval_abstraction(s, P, points(s))
    r = trace_bounds(A, "G !o & F d", {"d": SETS["d"], "o": core.Box([-0.2, 0.4], [0.2, 1.0])})
    x = np.array([-0.19, 0.45])  # in the obstacle, in a cell that is not
    q = int(P.index_of(x[None])[0])
    assert r.lower[q] == 0 and r.upper[q] > 0
    assert r.controller.choose(x, 0) == (None, 0)
    assert r.controller.choose([-0.24, 0.3], 0)[0] is not None


def test_decided_cells_are_not_split_and_the_outside_does_not_count():
    s, P = corridor(std=0.15, n=4)
    r = refine_for_trace(s, P, "G !o & F d", masks_first(P), rounds=2, per_round=200)
    lo, hi = r.cells.cell_boxes(np.arange(r.cells.n_cells))
    goal = lo[:, 0] >= 0.5
    np.testing.assert_allclose((hi - lo)[goal], 0.5)
    np.testing.assert_array_equal(r.result.lower[:-1][goal], 1.0)
    model = r.abstraction.abstract.stochastic_transitions()
    ptr, idx, low, high = model.table()
    row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr)) // model.n_inputs
    width = np.zeros(model.n_states)
    np.add.at(width, idx[row < model.n_states - 1], (high - low)[row < model.n_states - 1])
    gap = r.result.own_upper - r.result.lower
    want = np.where(gap > 1e-7, gap * width, 0.0)[:-1]
    np.testing.assert_allclose(_score(model, r.result, "into"), want, atol=1e-12)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_a_cell_of_one_point(activation):
    rng = np.random.default_rng(5)
    for _ in range(40):
        s = network_system(networks(rng, activation, m=1), X, core.GaussianNoise(0.0, std=[1, 1]))
        x, u = rng.uniform(-1, 1, (3, 2)), np.zeros((3, 1))
        r = s.landing_range(x, x, u, u, X)
        p = s.landing_probability(x, u, X)
        np.testing.assert_allclose(r.lo[:, 0], p, atol=1e-12)
        np.testing.assert_allclose(r.hi[:, 0], p, atol=1e-12)


def test_axis_rule_of_the_source_never_changes_its_mind():
    """x^+ = diag(0.9, 0.8) x: the ratio of image to edge is 0.9 and 0.8 for every cell, so the
    printed rule always halves the first side (R-0113, item 4)."""
    s = network_system([linear_network(np.diag([0.9, 0.8]))], X,
                       core.GaussianNoise(0.0, std=[0.2, 0.2]))  # fmt: skip
    P = RectangularPartition.uniform(X.lo, X.hi, [2, 2])
    sets = {"d": np.array([True, False, False, False])}
    side = {}
    for axis in ("source", "longest_image"):
        r = refine_for_trace(s, P, "F d", sets, rounds=4, per_round=100, axis=axis)
        lo, hi = r.cells.cell_boxes(np.arange(r.cells.n_cells))
        side[axis] = (hi - lo).min(axis=0)
    np.testing.assert_allclose(side["source"], [1 / 16, 1.0])
    np.testing.assert_allclose(side["longest_image"], [1 / 4, 1 / 4])


def test_wrong_inputs():
    rng = np.random.default_rng(0)
    nets, noise = networks(rng), core.GaussianNoise(0.0, std=[0.1, 0.1])
    with pytest.raises(ValueError, match="to itself"):
        network_system([], X, noise)
    with pytest.raises(ValueError, match="hull"):
        network_system(nets, X, noise, hull="some")
    s = network_system(nets, X, noise)
    with pytest.raises(ValueError, match="point as the input cell"):
        s.landing_range([[0, 0]], [[0.1, 0.1]], [[0]], [[1]], X)
    P = RectangularPartition.uniform(X.lo, X.hi, [2, 2])
    d = {"d": np.array([True, False, False, False])}
    for bad in ({"score": "x"}, {"axis": "x"}, {"per_round": 0}):
        with pytest.raises(ValueError):
            refine_for_trace(s, P, "F d", d, **{"rounds": 1, "per_round": 1, **bad})
    plain = core.StochasticSystem.from_nominal(linear_system(np.eye(2)), noise)
    with pytest.raises(TypeError, match="affine bounds"):
        refine_for_trace(plain, P, "F d", d, rounds=1, per_round=1)
    with pytest.raises(TypeError, match="affine_bounds"):
        AffineBoundSystem(plain.dynamics, plain.state_space, plain.input_space, noise=plain.noise)


def test_any_map_with_affine_bounds():
    """The bounds need not come from a network: here x^+ = x^3 / 2 with its tangent and chord."""

    def bounds(lo, hi, u_lo, u_hi):
        f, k = (lambda v: 0.5 * v**3), len(lo)  # convex for lo >= 0
        r = 0.5 * (hi - lo)
        c = 0.5 * (hi + lo)
        A_lo, A_hi = (1.5 * c**2 * r)[:, :, None], (0.5 * (f(hi) - f(lo)))[:, :, None]
        assert k == len(A_lo)
        return LinearBounds(A_lo, f(c), A_hi, 0.5 * (f(hi) + f(lo)))

    base = core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, u, w=None: 0.5 * x**3, core.Box([0.0], [1.0]),
                                core.FiniteSet(np.zeros((1, 1)))),
        core.GaussianNoise(0.0, std=[0.1]),
        nominal_box=lambda *a: bounds(*a).interval(),
    )  # fmt: skip
    s = AffineBoundSystem(base.dynamics, base.state_space, base.input_space, noise=base.noise,
                          affine_bounds=bounds)  # fmt: skip
    lo, hi = np.array([[0.2], [0.5]]), np.array([[0.5], [1.0]])
    u, A = np.zeros((2, 1)), core.Box([0.0], [0.2])
    r = s.landing_range(lo, hi, u, u, A)
    x = np.linspace(lo, hi, 50)  # (50, 2, 1)
    p = s.landing_probability(x.reshape(-1, 1), np.zeros((100, 1)), A).reshape(50, 2)
    assert np.all(p.min(axis=0) >= r.lo[:, 0]) and np.all(p.max(axis=0) <= r.hi[:, 0])


def test_the_published_picture_needs_the_smaller_noise():
    """Experiment 2 on 16 x 16 cells: with the printed covariance the printed lower bounds are
    above what any controller can reach, for the system behind the data as well."""
    from ddma import benchmarks
    from ddma.benchmarks import switched_jackson as sj

    root = Path(__file__).resolve().parent.parent
    printed = np.load(root / "reproductions" / "data" / "lcss2022_adams.npz")["fig4a"]
    inputs = benchmarks.get("random_switched_jackson").sets["U"]
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform(sj.X.lo, sj.X.hi, [16, 16]))
    sets = {k: np.append(v, False) for k, v in aligned_masks(P, sj.SETS).items()}
    g = -2 + (np.arange(32) + 0.5) / 8
    q = P.index_of(np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2))
    share = {}
    for std in (0.2, np.sqrt(0.2)):
        nominal = core.DiscreteTimeSystem(sj.step, sj.X, inputs)
        noise = core.GaussianNoise(0.0, std=[std, std])
        s = core.StochasticSystem.from_nominal(nominal, noise, nominal_box=sj.step_box)
        A = core.interval_abstraction(s, P, points(s))
        upper = trace_bounds(A, "G !o & F d1 & F d2", sets).upper[q]
        share[std] = np.mean(printed.ravel() > upper + 0.03)
    assert share[0.2] == 0 and share[np.sqrt(0.2)] > 0.3
