"""A heated rod, its small system with a proven error (R-0263), and the grid with exact values."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma.core import (
    Abstraction,
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    HeatedRod,
    LinearSystem,
    PatternExpansion,
    ProductPartition,
    ProductSet,
    RelationError,
    RodState,
    SlowPatterns,
    SmallSystem,
    carry_over,
    compose,
    register_small_system_rule,
    small_system,
    small_system_rules,
)
from ddma.methods.product_grid import product_grid

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "heated_rod.py"


def _example():
    spec = importlib.util.spec_from_file_location("heated_rod", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rod(**k):
    given = {"length": 1.0, "diffusivity": 0.1, "period": 1.0, "temperatures": (15, 25)}
    return HeatedRod(**{**given, "inputs": [15, 25], **k})


def test_numbers_of_the_example_by_hand():
    rod = _rod(inputs=Box([15], [25]))
    s = small_system(rod, memory=2)
    q = 0.1 * np.pi**2 / 4
    f = np.exp(-q * np.array([1, 9, 25]))
    np.testing.assert_allclose(s.system.A[0], [f[0], 0, 0])
    np.testing.assert_allclose(s.system.B[:, 0], [(1 - f[0]) * 4 / np.pi, 1, 0])
    np.testing.assert_allclose(s.system.C, [[1, -0.2277072, -0.0405338]], atol=1e-7)
    assert s.error == pytest.approx(20 / np.pi * (f[1:] ** 2).sum(), rel=1e-6)
    x = rod.at_rest(20, 2)
    for _ in range(2):
        x = rod.step(x, 5.0)
    assert s.state(x) == pytest.approx([2.4796, 5, 5], abs=1e-4)
    assert rod.degrees(rod.output_map(x)) == pytest.approx([21.1384], abs=1e-4)
    assert s.system.output_map(s.state(x)) == pytest.approx(rod.output_map(x), abs=1e-12)


def test_errors_fall_with_the_memory():
    errors = [small_system(_rod(), memory=N).error for N in (1, 2, 3, 4)]
    np.testing.assert_allclose(errors, [0.70434, 0.07502, 0.00814, 0.00088], atol=5e-6)
    assert small_system(_rod(), precision=0.1).memory == 2
    assert small_system(_rod(), patterns=0, memory=12).error == pytest.approx(0.3296, abs=1e-4)


def test_the_error_holds_and_is_nearly_reached_against_finite_differences():
    rod = _rod(points=[0.3, 1.0], length=2.0, diffusivity=0.5)
    s = small_system(rod, memory=2)
    x, step = _example().finite_differences(rod)
    at = np.array([np.argmin(abs(x - p)) for p in rod.points])
    weight = np.full(x.size, x[0] / rod.length)
    weight[-1] /= 2
    slowest = 2 * weight * np.sin(np.pi / 2 * x / rod.length)
    rng, worst = np.random.default_rng(3), np.zeros(2)
    starts = [
        np.sign(np.sin(1.5 * np.pi * x / rod.length))
    ]  # the second pattern as large as can be
    starts += [np.sign(np.sin(rng.uniform(0, 20) * x + rng.uniform(0, 6))) for _ in range(30)]
    for start in starts:
        y, past = 5 * start, []
        for _ in range(2):
            past.insert(0, float(rng.choice([-5, 5])))
            y = step(y, past[0])
        guess = s.system.C @ np.array([slowest @ y, *past])
        worst = np.maximum(worst, abs(y[at] - guess))
    assert np.all(worst <= s.errors + 1e-4)
    assert worst[1] > 0.6 * s.errors[1]


def test_states_of_the_rod():
    rod = _rod()
    x = RodState([5.0, -5.0, 2.0], (5.0, -5.0))
    y = rod.profile_at(x, np.linspace(0.05, 1, 9))
    points, step = _example().finite_differences(rod, 600)
    z = np.array([5.0, -5.0, 2.0])[np.minimum((points * 3).astype(int), 2)]
    for u in x.inputs:
        z = step(z, u)
    np.testing.assert_allclose(y, np.interp(np.linspace(0.05, 1, 9), points, z), atol=2e-2)
    assert rod.profile_at(rod.profile([15, 25]), [0.2, 0.8]).tolist() == [-5, 5]
    X = rod.state_space
    assert X.contains(x) and rod.warmed_up(2).initial.contains(x)
    assert not rod.warmed_up(3).initial.contains(x)
    assert not X.contains(RodState([0.0], (1.0,)))  # 21 degrees is no input
    assert X.contains(RodState([-5.0, 5.5]))  # above the range, but no pattern is too large
    assert not X.contains(RodState([8.0])) and not X.contains(RodState([1e13]))
    assert not X.contains(np.zeros(3))
    assert rod.at_rest(15).inputs == () and rod.at_rest(15, 2).inputs == (-5.0, -5.0)
    assert rod.to_dict()["class"] == "HeatedRod" and X != rod.warmed_up(1).initial
    assert hash(X) == hash(_rod().state_space) and X == _rod().state_space


@pytest.mark.parametrize(
    "change, words",
    [
        ({"inputs": [10, 25]}, "outside of the range"),
        ({"inputs": Box([15, 15], [25, 25])}, "one input"),
        ({"points": [0.0]}, "the input itself"),
        ({"period": 0}, "period must be positive"),
        ({"temperatures": (25, 15)}, "lowest, highest"),
        ({"warm_up": -1}, "warm_up"),
    ],
)
def test_wrong_rods(change, words):
    with pytest.raises(ValueError, match=words):
        _rod(**change)


def test_rounding_at_the_ends_of_the_range():
    """States and inputs exactly at the end of the range are allowed, and no cell loses an input:
    the set of states is never left."""
    for hi in 10 + np.arange(1, 41) / 10:
        rod = _rod(temperatures=(10, hi), inputs=[10, hi], diffusivity=0.2)
        for t in (10, hi):
            assert rod.state_space.contains(rod.profile(t))
            assert rod.state_space.contains(rod.at_rest(t, 1))
        assert product_grid(small_system(rod, memory=1).system, 20).enabled.all()
    with pytest.raises(ValueError):
        rod.profile(hi + 1e-6)


def test_a_rod_of_a_subclass_stays_one():
    class Faster(HeatedRod):
        def pattern_sizes(self, x, count):
            return 2 * super().pattern_sizes(x, count)

    rod = Faster(1.0, 0.1, 1.0, (15, 25), [15, 25])
    s = small_system(rod, memory=1)
    x = rod.at_rest(25, 1)
    assert type(s.equation) is Faster and s.state(x)[0] == rod.pattern_state(x, 1, 1)[0]


def test_wrong_states_and_steps():
    rod = _rod()
    for call, words in (
        (lambda: rod.step(rod.profile(20), 0.0), "not an input"),
        (lambda: rod.step(rod.profile(20), 5.0, [1.0]), "no disturbance"),
        (lambda: rod.profile(30), "must lie in the range"),
        (lambda: rod.at_rest(20), "not an input"),
        (lambda: rod.profile_at(rod.profile(20), [0.0]), "points must lie"),
        (lambda: rod.pattern_state(rod.profile(20), 1, 2), "needs 2"),
        (lambda: RodState([]), "finite temperatures"),
        (lambda: _rod(period=1e-12).patterns(), "longer period"),
    ):
        with pytest.raises(ValueError, match=words):
            call()


def test_rules_can_be_replaced(monkeypatch):
    rod = _rod()
    assert small_system_rules()[HeatedRod] is SlowPatterns

    class Coarser:
        name = "one more tenth"

        def reduce(self, equation):
            s = SlowPatterns(memory=1).reduce(equation)
            return SmallSystem(s.equation, s.system, 1, 1, s.errors + 0.1, self)

    assert small_system(rod, Coarser()).error == pytest.approx(0.80434, abs=1e-5)

    class Plate(HeatedRod):  # a class without a rule of its own takes that of its base
        pass

    plate = Plate(1.0, 0.1, 1.0, (15, 25), [15, 25])
    assert small_system(plate, memory=1).error == pytest.approx(0.70434, abs=1e-5)
    monkeypatch.setattr("ddma.core.guarantee.small_systems._RULES", dict(small_system_rules()))
    register_small_system_rule(Plate, Coarser)
    assert small_system(plate).error == pytest.approx(0.80434, abs=1e-5)
    with pytest.raises(ValueError, match="already has"):
        register_small_system_rule(Plate, Coarser)
    with pytest.raises(TypeError, match="no default rule"):
        small_system(object())
    with pytest.raises(ValueError, match="either a rule or options"):
        small_system(rod, Coarser(), memory=2)
    for options in ({}, {"memory": 0}, {"precision": 0}, {"memory": 1, "patterns": -1}):
        with pytest.raises(ValueError):
            small_system(rod, **options)
    with pytest.raises(ValueError, match="keep more patterns"):
        SlowPatterns(0, precision=1e-9, max_memory=5).reduce(rod)


def test_pattern_expansion_is_checked():
    good = dict(
        decay=[0.5, 0.1], steady=[[1], [1]], values=[[1, 1]], size=[1, 1], gain=[[2]], rest=float
    )
    assert PatternExpansion(**good).n_patterns == 2
    for change in ({"decay": [0.1, 0.5]}, {"size": [1]}, {"size": [1, -1]}):
        with pytest.raises(ValueError):
            PatternExpansion(**{**good, **change})


def test_first_states_and_relation():
    rod = _rod()
    s = small_system(rod, memory=2)
    X0, rng = s.system.initial, np.random.default_rng(0)
    drawn = X0.sample(rng, 50)
    assert X0.contains(drawn).all() and s.system.state_space.contains(drawn).all()
    for _ in range(20):  # every state of the rod gives a first state
        x = RodState(rng.uniform(-5, 5, 4), tuple(rng.choice([-5.0, 5.0], 3)))
        assert X0.contains(s.state(x))
        gap = abs(rod.output_map(x) - s.system.output_map(s.state(x)))
        assert gap <= s.error
        after = rod.step(x, 5.0)  # the same input keeps the pair together
        np.testing.assert_allclose(s.system.step(s.state(x), [5.0]), s.state(after), atol=1e-12)
    assert not X0.contains([6.0, -5.0, -5.0]) and not X0.contains([0.0, 0.0, 5.0])
    with pytest.raises(ValueError):
        X0.contains([1.0])
    assert X0.to_dict()["memory"] == 2
    A = s.as_abstraction()
    assert A.relation.two_sided and A.relation.precision.epsilon == s.error
    assert all(g.results == ("R-0263",) for g in A.guarantees)
    assert A.concrete.warm_up == 2 and A.abstract is s.system


def test_product_partition():
    P = ProductPartition(
        ddma.RectangularPartition.uniform([0], [4], [4]), FinitePointPartition([[1.0, 2], [3, 4]])
    )
    assert (P.ndim, P.shape, P.n_cells) == (3, (4, 2), 8)
    q = P.index_of([[2.5, 3, 4], [0.5, 1, 2]])
    assert q.tolist() == [5, 0]
    lo, hi = P.cell_boxes(q)
    assert lo.tolist() == [[2, 3, 4], [0, 1, 2]] and hi.tolist() == [[3, 3, 4], [1, 1, 2]]
    assert P.covers([[2.5, 3, 4], [2.5, 3, 2], [9, 1, 2]]).tolist() == [True, False, False]
    assert P.cell(5).contains([2.5, 3, 4]) and not P.cell(5).contains([2.5, 1, 2])
    S = ProductSet([Box([0], [4]), FiniteSet([[3.0, 4]])])
    assert P.covers_set(S) and P.cells_meeting(S).tolist() == [1, 3, 5, 7]
    assert P.cells_meeting(Box([0.2, 0, 0], [0.4, 9, 9])).tolist() == [0, 1]
    assert not P.covers_set(ProductSet([Box([0], [5]), FiniteSet([[3.0, 4]])]))
    assert not P.covers_set(ProductSet([Box([0], [4]), Box([1, 2], [3, 4])]))
    assert not P.covers_set(Box([0, 1, 2], [4, 3, 4]))
    for call in (lambda: P.index_of([[0.5, 1, 4]]), lambda: P.cell_boxes([8]), ProductPartition):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError):
        P.covers([[1.0]])
    assert len(P.to_dict()["factors"]) == 2 and "ProductPartition" in repr(P)


def _mixed(A, B=((0.0,), (1.0,)), values=(5.0, 7.0)):
    X = ProductSet([Box([-1], [1]), FiniteSet(list(values))])
    return LinearSystem(A, B, X, FiniteSet([-2.0, 0.0, 2.0]))


def test_product_grid_by_hand():
    """x+ = x/2 on [-1, 1] and a counter that is 5 or 7, moved by -2, 0 or 2."""
    g = product_grid(_mixed([[0.5, 0], [0, 1]]), 4)
    assert g.n_states == 8
    q = g.cell_of([[0.7, 5.0]])[0]  # cell [0.5, 1] with 5
    assert g.enabled[q].tolist() == [False, True, True]  # 3 and 9 are no values
    assert sorted(g.successor_cells(q, 2)) == [5, 7]  # [0.25, 0.5] with 7 touches two cells
    assert g.cell_of([[0.7, 6.0]]).tolist() == [-1]
    rng, T = np.random.default_rng(0), _mixed([[0.5, 0], [0, 1]])
    for x in T.state_space.sample(rng, 50):
        for p, u in enumerate(g.U.points):
            if g.enabled[g.X.index_of(x)[0], p]:
                assert g.X.index_of(T.step(x, u))[0] in g.successor_cells(g.X.index_of(x)[0], p)
    A = g.as_abstraction()
    assert A.concrete.state_space == T.state_space
    inner = LinearSystem([[0.5, 0], [0, 1]], [[0.0], [1.0]], Box([-1, 5], [1, 7]), T.input_space)
    with pytest.raises(RelationError, match="do not cover"):  # 6 is in no cell
        Abstraction(inner, A.abstract, A.relation, A.guarantees, A.method)
    with pytest.raises(ValueError, match="the cells were made for"):
        g.as_abstraction(_mixed([[0.5, 0], [0, 1]], values=(5.0, 8.0)))


def test_product_grid_refuses_values_that_depend_on_the_place():
    assert not product_grid(_mixed([[0.5, 0], [1e-17, 1]]), 4).enabled.any()
    assert not product_grid(_mixed([[3.0, 0], [0, 1]]), 1).enabled.any()  # leaves the box
    good = _mixed([[0.5, 0], [0, 1]])
    wide = ddma.RectangularPartition.uniform([-3], [3], [6])
    g = product_grid(good, wide)
    assert g.enabled.any(axis=1).reshape(6, 2)[:, 0].tolist() == [
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    np.testing.assert_array_equal(product_grid(good, 4, [[0.0]]).enabled.all(), True)
    narrow = ddma.RectangularPartition.uniform([0], [1], [2])
    plane = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [2, 2])
    for cells in (narrow, plane, [wide, wide], [4, 4]):
        with pytest.raises(ValueError):
            product_grid(good, cells)
    with pytest.raises(ValueError, match="not inputs"):
        product_grid(good, 4, [[1.0]])
    box = LinearSystem([[0.5]], [[1.0]], Box([-1], [1]), FiniteSet([0.0]))
    with pytest.raises(TypeError, match="build_box_abstraction"):
        product_grid(box, 4)
    X = ProductSet([Box([-1], [1]), FiniteSet([0.0])])
    with pytest.raises(TypeError, match="successor_box"):
        product_grid(DiscreteTimeSystem(lambda x, u: x, X, FiniteSet([0.0])), 4)
    held = LinearSystem(np.eye(2), [[0.0], [0.0]], X, Box([0], [1]))
    with pytest.raises(TypeError, match="not a finite set"):
        product_grid(held, 4)
    free = ProductSet([Box([-1], [np.inf]), FiniteSet([0.0])])
    with pytest.raises(TypeError, match="bounded"):
        product_grid(LinearSystem(np.eye(2), [[0.0], [0.0]], free, FiniteSet([0.0])), 4)


def test_the_controller_with_8000_states():
    """From the description alone. The design of 2026-12-26 has 1,000 cells on [-6.4, 6.4]; its
    number 0.2248 came from sums cut after 60 terms and is 0.1983 with the exact ones."""
    ex = _example()
    rod = ex.the_rod()
    small = small_system(rod, memory=3)
    wide = ddma.RectangularPartition.uniform([-6.4], [6.4], [1000])
    grid = product_grid(small.system, wide)
    r, controller = ex.smallest_range(rod, small, grid)
    assert grid.n_states == 8000 and r == pytest.approx(0.1983, abs=1.5e-4)
    assert controller.domain.sum() == 8
    chain = compose(small.as_abstraction(), grid.as_abstraction())
    answer = carry_over("safety", chain, "control", inputs=())
    assert answer and answer.margin.epsilon == small.error
    g = answer.guarantee(chain, "safety")
    assert g.status == "new_unproven"
    reached, worst = ex.simulate(rod, small, grid, controller, runs=10, periods=50)
    assert reached == 10 and 0.1 < worst <= r


def test_example():
    out = _example().main()
    assert out["range"] == pytest.approx(0.2024, abs=1.5e-4) and out["winning"] == 12
    assert out["reached"] == 100 and out["worst"] < out["range"]
