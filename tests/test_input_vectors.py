"""Finite models that keep the input vectors of a random system (R-0269)."""

from __future__ import annotations

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.finite_model.input_vectors import lowest_mean

GRID = ddma.RectangularPartition.uniform([-2.0], [2.0], [20])
SAFE = core.Box([-1.0], [1.0])
INPUTS = core.Box([-1.0], [1.0])


def _system(inputs=INPUTS, law=None, disturbed=False):
    extra = {"E": [[1.0]], "disturbance": core.Box([-0.05], [0.05])} if disturbed else {}
    nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-2.0], [2.0]), inputs, **extra)
    return core.StochasticSystem.from_nominal(nominal, law or core.GaussianNoise(std=[0.3]))


def _plane(inputs, disturbed=False, size=0.3):
    extra = {"E": np.eye(2), "disturbance": core.Box([-0.02] * 2, [0.02] * 2)} if disturbed else {}
    nominal = core.LinearSystem(
        [[0.8, 0.2], [-0.1, 0.9]], [[1.0, 0.0], [0.3, 1.0]], core.Box([-1, -1], [1, 1]), inputs,
        **extra,
    )  # fmt: skip
    return core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[size, 0.2]))


def _listed(system, X, n):
    """The model with ``n`` inputs per coordinate instead of the whole box."""
    U = system.input_space
    axes = [np.linspace(a, b, n) for a, b in zip(U.lo, U.hi)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, U.dim)
    return core.interval_abstraction(system, X, core.FinitePointPartition(points))


@pytest.fixture(scope="module")
def built():
    return core.vector_input_abstraction(_system(), GRID, tol=1e-4, budget=1000)


# ------------------------------------------------------------------ one mean, one input


def test_lowest_mean_is_that_of_the_interval_model():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.dirichlet(np.ones(6), 4)
        lo, hi = p * rng.random((4, 6)), np.minimum(p + 0.3 * rng.random((4, 6)), 1)
        model = core.IntervalTransitions.from_dense(
            np.vstack([lo, lo[:2]])[:, None], np.vstack([hi, hi[:2]])[:, None]
        )
        V = np.round(rng.normal(size=6), 1)  # with ties
        assert lowest_mean(V, lo, hi) == pytest.approx(model.mean(V)[:4], abs=1e-12)
        assert -lowest_mean(-V, lo, hi) == pytest.approx(model.mean(V, True)[:4], abs=1e-12)


@pytest.mark.parametrize("disturbed", [False, True])
@pytest.mark.parametrize("width", [0.0, 0.01, 0.3])
def test_no_single_input_says_more_than_the_number_for_its_piece(disturbed, width):
    # R-0269, item 2 (b); the cell is wide or narrow against the piece
    rng = np.random.default_rng(3)
    system = _plane(core.Box([-1, -1], [1, 1]), disturbed)
    X = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [5, 7])
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    x_lo, x_hi = X.cell_boxes(rng.integers(0, X.n_cells, 12))
    u_lo = rng.uniform(-1, 0.7, (12, 2))
    u_hi = u_lo + width * np.array([1.0, 0.1])  # also mixed: long in one coordinate only
    r = system.landing_range_per_input(x_lo, x_hi, u_lo, u_hi, (lo, hi))
    for _ in range(20):
        u = rng.uniform(u_lo, u_hi)
        one = system.landing_range(x_lo, x_hi, u, u, (lo, hi))
        assert np.all(one.lo <= r.lo + 1e-14) and np.all(one.hi >= r.hi - 1e-14)
    if width == 0.0 and not disturbed:  # one input: its own range, also for coupled states
        assert r.lo == pytest.approx(one.lo, abs=1e-14)
        assert r.hi == pytest.approx(one.hi, abs=1e-14)


def test_noise_size_that_depends_on_state_and_input():
    def size(x, u, w):
        return 0.2 + 0.1 * np.abs(x) + 0.1 * u**2

    def size_box(x_lo, x_hi, u_lo, u_hi):
        far, near = np.maximum(np.abs(x_lo), np.abs(x_hi)), np.maximum(np.maximum(x_lo, -x_hi), 0)
        big, small = np.maximum(u_lo**2, u_hi**2), np.maximum(np.maximum(u_lo, -u_hi), 0) ** 2
        return 0.2 + 0.1 * near + 0.1 * small, 0.2 + 0.1 * far + 0.1 * big

    nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-2.0], [2.0]), INPUTS)
    system = core.StochasticSystem.from_nominal(
        nominal, core.GaussianNoise(std=[1.0]), scale=size, scale_box=size_box
    )
    rng, lo, hi = np.random.default_rng(1), *GRID.cell_boxes(np.arange(20))
    u_lo = rng.uniform(-1, 0.8, (20, 1))
    r = system.landing_range_per_input(lo, hi, u_lo, u_lo + 0.2, (lo, hi))
    for u in rng.uniform(u_lo, u_lo + 0.2, (20, 20, 1)):
        one = system.landing_range(lo, hi, u, u, (lo, hi))
        assert np.all(one.lo <= r.lo + 1e-14) and np.all(one.hi >= r.hi - 1e-14)


# ------------------------------------------------------------------ the search


@pytest.mark.parametrize("budget", [1, 40, 1000])
def test_the_answers_hold_for_every_input(budget):
    X = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [4, 4])
    system = _plane(core.Box([-0.5, -0.2], [0.5, 0.6]))
    model = core.vector_input_abstraction(system, X, budget=budget).abstract.model
    rng, states = np.random.default_rng(2), np.arange(17)
    for V in (rng.random(17), (rng.random(17) > 0.6).astype(float)):
        best = model.best_input(V, states)
        assert best.mean == pytest.approx(model.input_mean(V, states, best.inputs), abs=1e-13)
        high = model.highest_mean(V, states)
        assert np.all(best.limit >= best.mean) and np.all(high <= V.max())
        for a in rng.uniform(system.input_space.lo, system.input_space.hi, (200, 2)):
            tried = np.tile(a, (17, 1))
            assert np.all(model.input_mean(V, states, tried) <= best.limit + 1e-12)
            assert np.all(model.input_mean(V, states, tried, highest=True) <= high + 1e-12)
        if budget == 1000:
            assert np.all(best.limit - best.mean <= 0.05 * np.ptp(V))


def test_the_best_input_of_a_known_case():
    # one step into a target around 0 from the cell with centre x: the best input is -0.9 x
    X = ddma.RectangularPartition.uniform([-2.0], [2.0], [21])
    model = core.vector_input_abstraction(_system(), X, tol=1e-6, budget=5000).abstract.model
    V = np.zeros(22)
    V[10] = 1.0
    x = 0.5 * np.sum(X.cell_boxes(np.arange(21)), axis=0)[:, 0]
    got = model.best_input(V, np.arange(21))
    assert got.inputs[:, 0] == pytest.approx(np.clip(-0.9 * x, -1, 1), abs=2e-3)
    assert np.all(got.limit - got.mean <= 1.0001e-6)
    assert np.all(got.inputs[[0, 20], 0] == [1.0, -1.0])  # exactly on the edge


def test_good_inputs_are_found_where_the_bounds_say_nothing():
    # a disturbance that is large against the target, one cell
    X = ddma.RectangularPartition.uniform([-1.0], [1.0], [1])
    nominal = core.LinearSystem([[0.0]], [[1.0]], core.Box([-1.0], [1.0]), core.Box([-1.0], [2.0]),
                                E=[[1.0]], disturbance=core.Box([-1.0], [1.0]))  # fmt: skip
    wide = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))

    # the lowest next state comes from the middle of the cell, not from its corners
    def box(x_lo, x_hi, u_lo, u_hi):
        far = np.maximum(np.abs(x_lo), np.abs(x_hi))
        near = np.maximum(np.maximum(x_lo, -x_hi), 0)
        return 2 * near**2 + u_lo, 2 * far**2 + u_hi

    bowl = core.StochasticSystem(
        dynamics=core.AffineNoise(
            nominal=lambda x, u, w: 2 * x**2 + u, scale=np.array([0.1]), nominal_box=box
        ),
        noise=core.GaussianNoise(std=[1.0]),
        state_space=core.Box([-1.0], [1.0]), input_space=core.Box([-2.0], [1.0]),
    )  # fmt: skip
    for system in (wide, bowl):
        model = core.vector_input_abstraction(system, X).abstract.model
        got = model.best_input(np.array([1.0, 0.0]), np.array([0]))
        assert got.mean[0] == pytest.approx(0.5, abs=1e-3) and got.limit[0] >= 0.5


def test_answers_do_not_depend_on_what_was_asked_before(monkeypatch):
    system, states = _system(), np.arange(21)
    V = np.random.default_rng(5).random((4, 21))
    one = core.vector_input_abstraction(system, GRID).abstract.model
    first = [one.best_input(v, states) for v in V]
    again = [one.best_input(v, states) for v in V]
    monkeypatch.setattr(
        "ddma.core.finite_model.input_vectors._REMEMBERED", 500
    )  # hardly any memory
    monkeypatch.setattr("ddma.core.finite_model.input_vectors._CHUNK", 100)
    other = core.vector_input_abstraction(system, GRID).abstract.model
    for v, a, b in zip(V, first, again):
        c = other.best_input(v, states)
        for name in ("inputs", "mean", "limit"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
            assert np.array_equal(getattr(a, name), getattr(c, name))


# ------------------------------------------------------------------ the relation and the bounds


def test_relation_is_not_refuted_and_a_wrong_one_is(built):
    assert not core.check_relation(built, rng=np.random.default_rng(0), n=40).refuted
    assert built.relation.kind == "probabilistic_alternating_simulation"
    assert core.has(built.abstract, core.FiniteStochasticModel)
    assert not core.has(built.abstract, core.FiniteStochasticDynamics)
    # the same record for a system with more noise
    other = _system(law=core.GaussianNoise(std=[0.35]))
    wrong = core.Abstraction(
        core.with_output(other, built.concrete.output_space, built.concrete.output_map),
        built.abstract, built.relation, built.guarantees, built.method,
    )  # fmt: skip
    assert core.check_relation(wrong, rng=np.random.default_rng(0), n=40).refuted


def test_better_than_any_list_of_inputs_and_covers_them_all(built):
    b = core.probability_bounds(built, 8, safe=SAFE)
    assert b.guarantee.claim.conditions == "upper bound: for every controller"
    assert "R-0269" in b.guarantee.results
    assert np.all(b.lower <= b.limit) and np.all(b.limit <= b.upper)
    for n in (5, 101):
        few = core.probability_bounds(_listed(_system(), GRID, n), 8, safe=SAFE)
        assert np.all(few.lower <= b.limit + 1e-12)
        assert np.all(few.upper <= b.upper + 1e-12)
        assert np.all(b.lower >= few.lower - 8e-4)  # tol per step
        if n == 5:
            assert b.lower[10] > few.lower[10] + 0.01
    assert b.limit[10] - b.lower[10] < 2e-3
    # the numbered inputs in reach of the upper bound: a list that is dense enough comes close
    assert np.all(b.upper - few.upper < 2e-3)


def test_the_controller_keeps_its_promise(built):
    b = core.probability_bounds(built, 8, safe=SAFE)
    assert b.controller.policy.shape == (8, 21, 1)
    rng, x0, wins = np.random.default_rng(4), 0.95, 0
    for _ in range(1500):
        xs, us = b.controller.closed_loop([x0], rng)
        assert INPUTS.contains(us).all() and len(us) >= 1
        wins += len(xs) == 9 and bool(np.all(np.abs(xs) <= 1))
    lower, upper = b.at([x0])
    assert lower - 0.03 <= wins / 1500 <= upper + 0.03
    # a run stops where the goal is lost: no input is needed there
    assert b.controller.choose([1.5], 0) is None
    assert b.controller.choose([0.1], 0).shape == (1,)


def test_with_a_disturbance_and_two_inputs():
    X = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [6, 6])
    system = _plane(core.Box([-0.4, -0.4], [0.4, 0.4]), disturbed=True)
    A = core.vector_input_abstraction(system, X, tol=1e-2)
    kw = {"target": core.Box([1 / 3, 1 / 3], [1, 1]), "safe": core.Box([-1, -1], [1, 1])}
    b = core.probability_bounds(A, 3, **kw)
    few = core.probability_bounds(_listed(system, X, 5), 3, **kw)
    assert np.all(few.lower <= b.limit + 1e-12) and np.all(few.upper <= b.upper + 1e-12)
    assert np.all(b.lower >= few.lower - 0.03)
    assert not core.check_relation(A, rng=np.random.default_rng(0), n=8, abstract_inputs=4).refuted


def test_a_smaller_box_of_inputs_is_named_in_the_claim():
    A = core.vector_input_abstraction(_system(), GRID, core.Box([-0.5], [0.5]))
    b = core.probability_bounds(A, 2, safe=SAFE)
    assert "answers an abstract input" in b.guarantee.claim.conditions
    # one input value only: nothing is searched, and it is the model with this input
    one = core.vector_input_abstraction(_system(), GRID, core.Box([0.2], [0.2]))
    want = core.interval_abstraction(
        _system(core.FiniteSet([[0.2]])), GRID, core.FinitePointPartition([[0.2]])
    )
    got, want = (core.probability_bounds(M, 4, safe=SAFE) for M in (one, want))
    assert got.lower == pytest.approx(want.lower, abs=1e-12)
    assert got.upper == pytest.approx(want.upper, abs=1e-12)


def test_sets_that_cut_cells(built):
    cut = core.Box([-0.95], [0.95])
    b = core.probability_bounds(built, 3, safe=cut)
    inner = core.probability_bounds(built, 3, safe=core.Box([-0.8001], [0.8001]))
    outer = core.probability_bounds(built, 3, safe=core.Box([-0.85], [0.85]))
    assert np.array_equal(b.lower, inner.lower) and np.array_equal(b.limit, inner.limit)
    assert np.array_equal(b.upper, outer.upper)


# ------------------------------------------------------------------ no time limit


def test_safe_for_ever_and_reached_at_some_time():
    # bounded noise: some cells can be kept safe for ever, with inputs on the edge too
    small = core.UniformNoise([-0.3], [0.3])
    b = core.probability_bounds(
        core.vector_input_abstraction(_system(law=small), GRID), None, safe=SAFE
    )
    few = core.probability_bounds(_listed(_system(law=small), GRID, 101), None, safe=SAFE)
    assert np.array_equal(b.lower, few.lower) and b.lower[10] == 1.0
    assert np.all(few.upper <= b.upper) and b.controller.policy.shape == (21, 1)
    xs, _ = b.controller.closed_loop([0.95], np.random.default_rng(0), steps=200)
    assert len(xs) == 201 and np.all(np.abs(xs) <= 1)
    # Gaussian noise: the target is reached before the run leaves with some probability
    nominal = core.LinearSystem(
        [[1.1]], [[1.0]], core.Box([-2.0], [2.0]), core.Box([-0.3], [0.3])
    )  # fmt: skip
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
    goal = {"target": core.Box([0.6], [1.0]), "safe": core.Box([-2.0], [2.0])}
    b = core.probability_bounds(core.vector_input_abstraction(system, GRID), None, **goal)
    few = core.probability_bounds(_listed(system, GRID, 31), None, **goal)
    assert np.all(b.lower >= few.lower - 1e-3) and np.all(few.lower <= b.limit + 1e-9)
    assert np.all(few.upper <= b.upper + 1e-9)
    assert np.all(b.limit - b.lower < 1e-2) and 0.05 < b.lower[0] < 0.95


# ------------------------------------------------------------------ wrong calls


def test_wrong_calls(built):
    with pytest.raises(TypeError, match="Box"):
        core.vector_input_abstraction(_system(core.FiniteSet([[0.0]])), GRID)
    with pytest.raises(ValueError, match="leaves the input set"):
        core.vector_input_abstraction(_system(), GRID, core.Box([-2.0], [0.0]))
    with pytest.raises(ValueError, match="leaves the input set"):  # points, not the box between
        core.vector_input_abstraction(
            _system(core.FiniteSet([[-1.0], [1.0]])), GRID, core.Box([-1.0], [1.0])
        )
    with pytest.raises(TypeError, match="bounded"):
        nominal = core.LinearSystem(
            [[0.9]], [[1.0]], core.Box([-2.0], [2.0]), core.Box([-np.inf], [np.inf])
        )
        system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
        core.vector_input_abstraction(system, GRID, core.Box([-np.inf], [0.0]))
    samples = core.SampledNoise(np.random.default_rng(0).normal(size=(50, 1)))
    with pytest.raises(TypeError, match="infinitely many"):
        core.vector_input_abstraction(_system(law=samples), GRID)
    for bad in ({"pieces": 0}, {"pieces": 2.5}, {"tol": -1.0}, {"budget": 0}):
        with pytest.raises(ValueError):
            core.vector_input_abstraction(_system(), GRID, **bad)
    model = built.abstract.model
    with pytest.raises(ValueError, match="not in the input set"):
        model.input_mean(np.zeros(21), np.array([0]), np.array([[1.5]]))
    with pytest.raises(TypeError, match="vectors, not numbers"):
        built.abstract.stochastic_transitions()
    with pytest.raises(TypeError, match="one distribution"):
        built.abstract.sample_step(np.random.default_rng(0), 0, 0)


def test_goals_that_need_numbered_inputs_say_so(built):
    from ddma.synthesis.finite_traces import prefix_automaton, prefix_probability
    from ddma.synthesis.random_goals import automaton_bounds

    with pytest.raises(TypeError, match="numbered inputs"):
        automaton_bounds(built, prefix_automaton("F a"), {"a": SAFE}, solve=prefix_probability)
