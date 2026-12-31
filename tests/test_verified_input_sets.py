"""Input boxes that keep a proven probability, and the cheapest input picked online (Riccardi,
Badings, Laurenti, Abate and De Schutter 2026)."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from ddma import core
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods import verified_input_sets as vis

A, B = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.5], [1.0]])
SMALL_X, SMALL_U = core.Box([-6, -3], [6, 3]), core.Box([-3], [3])
SMALL_GOAL = core.Box([-2, -1], [2, 1])


def script():
    """The reproduction script as a module."""
    path = Path(__file__).resolve().parents[1] / "reproductions" / "arxiv2026_riccardi.py"
    spec = importlib.util.spec_from_file_location("arxiv2026_riccardi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step(x, u, w=None):
    """The double integrator, increasing in state and input."""
    return x @ A.T + u @ B.T


def integrator(std=0.15):
    return core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(step, SMALL_X, SMALL_U),
        core.GaussianNoise(std=[std, std]),
        nominal_box=lambda xl, xh, ul, uh: (step(xl, ul), step(xh, uh)),
    )


GRID = RectangularPartition.uniform(SMALL_X.lo, SMALL_X.hi, (12, 12))


def boxes(radius, counts=13):
    return vis.InputBoxes.grid(SMALL_U, counts, radius)


@pytest.fixture(scope="module")
def sets():
    return vis.reach_avoid_sets(integrator(), GRID, boxes(0.2), target=SMALL_GOAL)


def rotation(spread=0.3):
    """An angle that is turned by the input, with noise; the angle closes on itself."""
    X, U = core.Box([-np.pi], [np.pi]), core.Box([-0.5], [0.5])
    return core.StochasticSystem.from_nominal(
        core.DiscreteTimeSystem(lambda x, u, w=None: x + u, X, U),
        core.GaussianNoise(std=[spread]),
        nominal_box=lambda xl, xh, ul, uh: (xl + ul, xh + uh),
    )


class TestInputBoxes:
    def test_grid_is_cut_at_the_input_set(self):
        U = vis.InputBoxes.grid(core.Box([-1, 0], [1, 4]), (3, 1), [0.5, 1.0])
        assert U.n_cells == 3 and U.ndim == 2
        np.testing.assert_allclose(U.centers, [[-1, 2], [0, 2], [1, 2]])
        np.testing.assert_allclose(U.cell(0).lo, [-1, 1])
        np.testing.assert_allclose(U.cell(0).hi, [-0.5, 3])
        lo, hi = U.cell_boxes(np.array([1, 2]))
        np.testing.assert_allclose(lo, [[-0.5, 1], [0.5, 1]])
        np.testing.assert_allclose(hi, [[0.5, 3], [1, 3]])

    def test_same_as_and_radius(self):
        U = boxes(0.2)
        assert U.same_as(boxes(0.2)) and not U.same_as(boxes(0.1)) and not U.same_as(GRID)
        assert U.with_radius(0.1).same_as(boxes(0.1))
        assert "13 boxes" in repr(U)

    def test_makes_no_claim_to_fill_the_input_set(self):
        """Otherwise probability_bounds would call its upper bound one for every controller."""
        U = boxes(0.2)
        assert np.all(U.lo > U.hi)
        model = core.interval_abstraction(integrator(), GRID, U)
        r = core.probability_bounds(model, 2, target=SMALL_GOAL)
        assert "enabled in the cell" in str(r.guarantee)

    @pytest.mark.parametrize(
        "args",
        [
            ([[3.5]], 0.1, SMALL_U),
            ([[0.0, 0.0]], 0.1, SMALL_U),
            ([[0.0]], -0.1, SMALL_U),
            ([[0.0]], np.inf, SMALL_U),
            ([[0.0]], [0.1, 0.2], SMALL_U),
        ],
    )
    def test_refuses_bad_values(self, args):
        with pytest.raises(ValueError):
            vis.InputBoxes(*args)

    def test_refuses_other_errors(self):
        with pytest.raises(TypeError):
            vis.InputBoxes([[0.0]], 0.1, core.FiniteSet([[0.0]]))
        with pytest.raises(ValueError):
            vis.InputBoxes.grid(SMALL_U, 0, 0.1)
        with pytest.raises(IndexError):
            boxes(0.1).cell(13)


def row(model, q, p):
    """The next states of a pair with their bounds."""
    ptr, idx, lo, hi = model.table()
    k = q * model.n_inputs + p
    return idx[ptr[k] : ptr[k + 1]], lo[ptr[k] : ptr[k + 1]], hi[ptr[k] : ptr[k + 1]]


class TestModel:
    @pytest.mark.parametrize("radius", [0.0, 0.2])
    def test_agrees_with_the_model_of_the_core(self, radius):
        """Same probabilities as interval_abstraction, but for the lumped tails."""
        system, U = integrator(), boxes(radius)
        n = GRID.n_cells
        ours = vis._landing_model(system, GRID, U, np.ones(n, bool), (), 1e-12, 100)
        core_model = core.interval_abstraction(system, GRID, U).abstract.model
        for q, p in itertools.product((0, 30, 77, 143), (0, 4, 12)):
            rows = []
            for m in (ours, core_model):
                idx, lo, hi = row(m, q, p)
                dense = np.zeros((2, n + 1))
                dense[0, idx], dense[1, idx] = lo, hi
                rows.append(dense)
            np.testing.assert_allclose(rows[0][:, :n], rows[1][:, :n], atol=1e-11)
            assert rows[0][1, n] >= rows[1][1, n] - 1e-14
            assert rows[0][1, n] <= rows[1][1, n] + 1e-11

    @pytest.mark.parametrize("radius", [0.0, 0.2, 0.6])
    def test_same_answer_as_the_core_solver(self, radius):
        system, U = integrator(), boxes(radius)
        s = vis.reach_avoid_sets(system, GRID, U, target=SMALL_GOAL)
        r = core.probability_bounds(
            core.interval_abstraction(system, GRID, U), None, target=SMALL_GOAL
        )
        np.testing.assert_allclose(s.lower, r.lower, atol=1e-5)

    def test_a_bound_that_creeps(self):
        """On this grid one step of the recursion gains less than 1e-7 at the start, but the limit
        is above 0.7. A choice of boxes stopped by the small gain would prove only 0.02."""
        X = RectangularPartition.uniform(SMALL_X.lo, SMALL_X.hi, (12, 6))
        U = vis.InputBoxes.grid(core.Box([-2], [2]), 9, 0.0)
        s = vis.reach_avoid_sets(integrator(), X, U, target=SMALL_GOAL)
        assert s.at([-3.5, -0.5]) > 0.7

    def test_periodic_probabilities_contain_the_simulated_ones(self):
        system = rotation()
        X = RectangularPartition.uniform([-np.pi], [np.pi], (9,))
        U = vis.InputBoxes.grid(system.input_space, 3, 0.05)
        model = vis._landing_model(system, X, U, np.ones(9, bool), (0,), 1e-12, 4)
        rng = np.random.default_rng(1)
        for q, p in ((0, 0), (8, 2), (4, 1)):
            idx, lo, hi = row(model, q, p)
            assert np.all(np.diff(idx) > 0)
            for a in (0.01, 0.5, 0.99):
                for b in (0.0, 1.0):
                    x = X.edges[0][q] + a * np.diff(X.edges[0])[q]
                    u = U.cell(p).lo + b * (U.cell(p).hi - U.cell(p).lo)
                    y = x + u + 0.3 * rng.normal(size=100_000)
                    cell = X.index_of((np.mod(y + np.pi, 2 * np.pi) - np.pi)[:, None])
                    share = np.bincount(cell, minlength=10) / 100_000
                    assert np.all(share[idx] >= lo - 0.007) and np.all(share[idx] <= hi + 0.007)
                    others = np.setdiff1d(np.arange(10), idx)
                    assert share[others].sum() == 0

    def test_noise_wider_than_the_circle(self):
        """Every cell is reached after several turns, and nothing is lost."""
        system = rotation(spread=10.0)
        X = RectangularPartition.uniform([-np.pi], [np.pi], (6,))
        U = vis.InputBoxes.grid(system.input_space, 1, 0.0)
        idx, lo, hi = row(vis._landing_model(system, X, U, np.ones(6, bool), (0,), 1e-12, 9), 2, 0)
        assert idx.tolist() == list(range(7))
        assert 0 < hi[-1] < 1e-11  # turns further out than the window count as lost
        np.testing.assert_allclose(lo[:-1], 1 / 6, atol=2e-2)
        assert lo[:-1].sum() <= 1 <= hi[:-1].sum()

    def test_coordinate_without_noise(self):
        """Without noise the bounds are 0 or 1, and a state on an edge belongs to the upper cell."""
        X = core.Box([0.0], [4.0])
        U = core.Box([0.0], [1.0])
        system = core.StochasticSystem.from_nominal(
            core.DiscreteTimeSystem(lambda x, u, w=None: np.zeros_like(x) + 1 + u, X, U),
            core.GaussianNoise(std=[1.0]), scale=[0.0],
            nominal_box=lambda xl, xh, ul, uh: (1 + ul, 1 + uh),
        )  # fmt: skip
        grid = RectangularPartition.uniform(X.lo, X.hi, (4,))
        inputs = vis.InputBoxes([[0.0], [0.5], [1.0]], [0.25], U)
        model = vis._landing_model(system, grid, inputs, np.ones(4, bool), (), 1e-12, 100)
        for p, cells, low in ((0, [1], [1]), (1, [1], [1]), (2, [1, 2], [0, 0])):
            idx, lo, _ = row(model, 0, p)
            assert set(cells) <= set(idx.tolist())
            np.testing.assert_allclose([lo[idx.tolist().index(c)] for c in cells], low, atol=1e-12)

    def test_bound_does_not_grow_with_the_radius(self):
        values = [
            vis.reach_avoid_sets(integrator(), GRID, boxes(r), target=SMALL_GOAL).lower
            for r in (0.0, 0.1, 0.3, 0.6, 2.0)
        ]
        for a, b in itertools.pairwise(values):
            assert np.all(b <= a + 1e-6)
        assert values[0].mean() > values[-1].mean() + 0.1

    def test_finite_steps_give_a_lower_value(self, sets):
        quick = vis.reach_avoid_sets(integrator(), GRID, boxes(0.2), target=SMALL_GOAL, exact=False)
        assert np.all(quick.lower <= sets.lower + 1e-9)
        np.testing.assert_allclose(quick.lower, sets.lower, atol=1e-4)

    def test_forbidden_cells(self):
        wall = core.Box([-6, 0.5], [-4.5, 3])
        s = vis.reach_avoid_sets(integrator(), GRID, boxes(0.2), target=SMALL_GOAL, avoid=wall)
        for x in ([-5.5, 0.2], [-4.6, 2.5]):  # the first lies in a cell that meets the wall
            assert s.at(x) == 0 and s.input_set(x) is None
        # a target cell that meets the forbidden set is lost, not reached
        both = vis.reach_avoid_sets(
            integrator(), GRID, boxes(0.2), target=SMALL_GOAL, avoid=core.Box([0.2, 0.2], [0.4, 1])
        )
        assert both.at([0.7, 0.7]) == 0 and both.at([-0.7, 0.7]) == 1

    def test_everything_decided(self):
        s = vis.reach_avoid_sets(integrator(), GRID, boxes(0.2), target=SMALL_X)
        assert np.all(s.lower[:-1] == 1) and s.lower[-1] == 0 and np.all(s.policy == -1)

    def test_every_input_of_the_boxes_keeps_the_bound(self):
        """Simulated runs with random, extreme and adverse picks (Cor. 1)."""
        s = vis.reach_avoid_sets(integrator(), GRID, boxes(0.4), target=SMALL_GOAL)
        x0 = np.array([-3.5, -1.3])
        assert 0.1 < s.at(x0) < 0.999
        rng = np.random.default_rng(0)
        pickers = (
            lambda lo, hi, x: rng.uniform(lo, hi),
            lambda lo, hi, x: lo,
            lambda lo, hi, x: hi,
            lambda lo, hi, x: np.where(x[:, 1:] > 0, hi, lo),  # speeds up
        )
        for pick in pickers:
            x, won = np.repeat(x0[None], 4000, axis=0), np.zeros(4000, bool)
            going = np.ones(4000, bool)
            for _ in range(200):
                q = s.cell_of(x)
                won |= going & s.target_cells[q]
                going &= s.policy[q] >= 0
                if not going.any():
                    break
                lo, hi = s.inputs.cell_boxes(s.policy[q[going]])
                u = pick(lo, hi, x[going])
                x[going] = step(x[going], u) + rng.normal(size=(going.sum(), 2)) * 0.15
            assert won.mean() >= s.at(x0) - 0.03

    def test_guarantee(self, sets):
        assert "riccardi2026temporal" in str(sets.guarantee.sources)
        assert "R-0140" in sets.guarantee.results
        assert sets.at([[0, 0], [100, 0]]).tolist() == [1.0, 0.0]


class TestAngles:
    X = RectangularPartition.uniform([-np.pi], [np.pi], (30,))

    def solve(self, **goal):
        system = rotation(0.05)
        U = vis.InputBoxes.grid(system.input_space, 11, 0.02)
        return vis.reach_avoid_sets(system, self.X, U, periods=(0,), **goal)

    def test_sets_across_the_end(self):
        """A set that passes the end of the period continues on the other side."""
        s = self.solve(target=core.Box([-1.0], [0.0]), avoid=core.Box([3.0], [3.6]))
        assert s.at([-3.0]) == 0 and s.at([3.05]) == 0 and s.at([-2.0]) > 0.99
        t = self.solve(target=core.Box([2.9], [3.5]))
        assert t.at([-3.0]) == 1 and t.input_set([-2.0]).hi[0] < 0
        np.testing.assert_allclose(np.abs(vis.nearest_target_center(t)([-2.5]) + 3.0), 0, atol=0.2)

    def test_refuses_sets_far_outside(self):
        for a in (9.5, 2e6 * np.pi + 1):
            with pytest.raises(ValueError, match="period"):
                self.solve(target=core.Box([-1.0], [0.0]), avoid=core.Box([a], [a + 0.1]))

    def test_sets_on_two_angles(self):
        X = RectangularPartition.uniform([0.0, 0.0], [1.0, 1.0], (10, 10))
        far = core.Box([2.4, 2.4], [2.6, 2.6])
        for region in (far, core.UnionSet((core.Box([0, 0], [0.1, 0.1]), far))):
            with pytest.raises(ValueError, match="period"):
                vis._tests(region, X, (0, 1))
        near = vis._tests(core.Box([0.4, 0.4], [0.6, 0.6]), X, (0, 1))
        for shift in ([1, 1], [-1, 1], [0, -1]):
            moved = core.Box(np.add([0.4, 0.4], shift), np.add([0.6, 0.6], shift))
            again = vis._tests(moved, X, (0, 1))
            np.testing.assert_array_equal(again[1] | near[1], again[1])

    @pytest.mark.parametrize("end", [2.0, 2.0 + 5e-10])
    def test_a_set_that_ends_one_period_outside(self, end):
        """It holds the angle 0, so the first cell meets it."""
        X = RectangularPartition.uniform([0.0], [1.0], (10,))
        assert vis._tests(core.Box([1.85], [end]), X, (0,))[1][0]
        assert vis._tests(core.Box([-1.0 - end + 2], [-0.95]), X, (0,))[1][0]

    @pytest.mark.parametrize("u", [-0.9, -2.7, -2.6, -1.8, -1.6])
    def test_no_noise_and_an_image_on_an_edge(self, u):
        """0.1 - 1 = -0.9 in floating point, but -0.9 + 1 < 0.1: no cell is sure."""
        U = core.Box([-3.0], [3.0])
        X = RectangularPartition.uniform([0.0], [1.0], (10,))
        system = core.StochasticSystem.from_nominal(
            core.DiscreteTimeSystem(lambda x, u, w=None: 0 * x + u, core.Box([0.0], [1.0]), U),
            core.GaussianNoise(std=[1.0]), scale=[0.0], nominal_box=lambda a, b, c, d: (c, d),
        )  # fmt: skip
        model = vis._landing_model(
            system, X, vis.InputBoxes([[u]], 0.0, U), np.ones(10, bool), (0,), 1e-12, 10
        )
        idx, lo, hi = row(model, 0, 0)
        cell = int(X.index_of([[np.mod(u, 1.0)]])[0])
        assert hi[idx.tolist().index(cell)] == 1 and np.all(lo[idx != cell] == 0)
        assert np.all(lo == 0)


class TestErrors:
    def test_bounds_with_a_wrong_shape(self):
        system = core.StochasticSystem.from_nominal(
            core.DiscreteTimeSystem(step, SMALL_X, SMALL_U), core.GaussianNoise(std=[0.1, 0.1]),
            nominal_box=lambda a, b, c, d: (step(a, c)[:1], step(b, d)[:1]),
        )  # fmt: skip
        with pytest.raises(ValueError, match="shape"):
            vis.reach_avoid_sets(system, GRID, boxes(0.1), target=SMALL_GOAL)

    def test_bounds_the_wrong_way_round(self):
        space = core.Box([-3, -3], [3, 3])
        system = core.StochasticSystem.from_nominal(
            core.DiscreteTimeSystem(lambda x, u, w=None: -x + u, SMALL_X, space),
            core.GaussianNoise(std=[0.1, 0.1]), nominal_box=lambda a, b, c, d: (-a + c, -b + d),
        )  # fmt: skip
        U = vis.InputBoxes([[0.0, 0.0]], 0.4, system.input_space)
        with pytest.raises(ValueError, match="nominal_box"):
            vis.reach_avoid_sets(system, GRID, U, target=SMALL_GOAL)

    @pytest.mark.parametrize(
        "change, error",
        [
            (dict(system=None), TypeError),
            (dict(X=SMALL_X), TypeError),
            (dict(X=RectangularPartition.uniform([0], [1], (2,))), TypeError),
            (dict(inputs=GRID), TypeError),
            (dict(inputs=vis.InputBoxes([[3.5]], 0.1, core.Box([-4], [4]))), ValueError),
            (dict(periods=(2,)), ValueError),
            (dict(tail=0.0), ValueError),
        ],
    )
    def test_refused(self, change, error):
        args = dict(system=integrator(), X=GRID, inputs=boxes(0.1), target=SMALL_GOAL) | change
        with pytest.raises(error):
            vis.reach_avoid_sets(args.pop("system"), args.pop("X"), args.pop("inputs"), **args)

    def test_system_without_bounds_over_a_cell(self):
        system = core.StochasticSystem.from_nominal(
            core.DiscreteTimeSystem(step, SMALL_X, SMALL_U), core.GaussianNoise(std=[0.1, 0.1])
        )
        with pytest.raises(TypeError, match="nominal_box"):
            vis.reach_avoid_sets(system, GRID, boxes(0.1), target=SMALL_GOAL)


class TestLargestRadius:
    x0 = np.array([-3.5, -0.5])

    def test_found_by_halving(self):
        kw = dict(target=SMALL_GOAL)
        s, share = vis.largest_radius(integrator(), GRID, boxes(1.0), self.x0, 0.95, rounds=4, **kw)
        assert 0 < share < 1 and s.at(self.x0) >= 0.95
        np.testing.assert_allclose(s.inputs.radius, share)
        beyond = vis.reach_avoid_sets(integrator(), GRID, boxes(share + 1 / 2**4), **kw)
        assert beyond.at(self.x0) < 0.95

    def test_ends(self):
        kw = dict(target=SMALL_GOAL)
        s, share = vis.largest_radius(integrator(), GRID, boxes(0.01), self.x0, 0.5, **kw)
        assert share == 1.0 and s.inputs.same_as(boxes(0.01))
        with pytest.raises(ValueError, match="single inputs"):
            vis.largest_radius(integrator(), GRID, boxes(0.1), [-5.9, -2.9], 0.99, **kw)


class TestSelector:
    cost = staticmethod(vis.quadratic_cost(np.eye(2), np.eye(1)))

    def selector(self, sets, **kw):
        return vis.PredictiveSelector(
            sets, step, self.cost, vis.nearest_target_center(sets), **({"horizon": 2} | kw)
        )

    def test_cost_and_reference(self, sets):
        a, b = vis.quadratic_cost(np.diag([1, 2]), [[3]])(
            np.array([[1.0, 1.0]]), np.array([[2.0]]), np.zeros(2)
        )
        assert a.tolist() == [3.0] and b.tolist() == [12.0]
        np.testing.assert_allclose(vis.nearest_target_center(sets)([-5, 0.4]), [-1.5, 0.25])

    def test_stays_in_the_box_and_beats_the_middle(self, sets):
        pick = self.selector(sets)
        rng = np.random.default_rng(3)
        gains = []
        for x in rng.uniform(SMALL_X.lo, SMALL_X.hi, (60, 2)):
            u, box = pick.choose(x), sets.input_set(x)
            if box is None:
                assert u is None
                continue
            assert np.all((u >= box.lo) & (u <= box.hi))
            middle = pick.predict(x, np.full((1, 2, 1), 0.5))[0][0]
            first = (u - box.lo) / (box.hi - box.lo)
            plans = np.array([[first, [t]] for t in np.linspace(0, 1, 401)])
            best = pick.predict(x, plans)[0].min()
            assert best <= middle + 1e-9 or np.isinf(middle)
            if np.isfinite(middle):
                gains.append(middle - best)
        assert len(gains) > 10 and np.mean(gains) > 0.01

    def test_close_to_the_best_plan(self, sets):
        """Against a fine grid of all plans of two steps."""
        pick = self.selector(sets)
        t = np.linspace(0, 1, 201)
        plans = np.array(list(itertools.product(t, t)))[:, :, None]
        for x in ([-4.3, 0.7], [3.6, 1.2], [5.0, -1.5]):
            cost, _ = pick.predict(x, plans)
            u, box = pick.choose(x), sets.input_set(x)
            first = (u - box.lo) / (box.hi - box.lo)
            ours = pick.predict(x, np.array([[first, [v]] for v in t]))[0].min()
            assert ours <= cost.min() + 0.02 * (np.median(cost) - cost.min()) + 1e-9

    def test_centres(self, sets):
        x = np.array([-4.3, 0.7])
        p = sets.policy[sets.cell_of(x)[0]]
        want = sets.inputs.centers[p]
        np.testing.assert_allclose(self.selector(sets, horizon=0).choose(x), want)
        single = vis.reach_avoid_sets(integrator(), GRID, boxes(0.0), target=SMALL_GOAL)
        p = single.policy[single.cell_of(x)[0]]
        np.testing.assert_allclose(self.selector(single).choose(x), single.inputs.centers[p])

    def test_run(self, sets):
        pick = self.selector(sets)
        noise = np.random.default_rng(0).normal(size=(50, 2)) * 0.15
        run = pick.run([-3.5, 0.5], noise)
        assert run.reached and sets.target_cells[sets.cell_of(run.states[-1])[0]]
        n = len(run.inputs)
        assert len(run.states) == n + 1 and run.cost > 0
        np.testing.assert_allclose(run.states[1:], step(run.states[:-1], run.inputs) + noise[:n])
        assert run.cost == pytest.approx(run.state_cost.sum() + run.input_cost.sum())
        lost = pick.run([-3.5, 0.5], np.array([[100.0, 0.0]] * 3))
        assert not lost.reached and len(lost.inputs) == 1
        there = pick.run([0, 0], noise)
        assert there.reached and len(there.inputs) == 0
        early = pick.run([-3.5, 0.5], noise, target=core.Box([-3.4, -3], [6, 3]))
        assert early.reached and len(early.inputs) == 1

    def test_a_run_into_a_forbidden_target_cell_is_lost(self):
        s = vis.reach_avoid_sets(
            integrator(), GRID, boxes(0.2), target=SMALL_GOAL, avoid=core.Box([0.2, 0.2], [0.4, 1])
        )
        run = self.selector(s).run(
            [-3.5, 0.5], np.array([[3.3, 0.0]] * 5), target=core.Box([-6, -3], [6, 3])
        )
        assert run.reached and len(run.inputs) == 0
        x = np.array([-3.5, 0.5])
        w = np.array([0.7, 0.7]) - step(x[None], self.selector(s).choose(x)[None])
        run = self.selector(s).run(x, w, target=SMALL_GOAL)
        np.testing.assert_allclose(run.states[-1], [0.7, 0.7])
        assert not run.reached

    def test_three_points_are_refined(self, sets):
        rough, fine = (self.selector(sets, points=3, rounds=k) for k in (1, 8))
        moved = 0
        for x in ([-4.3, 0.7], [2.1, 1.4], [-4.3, 1.1]):
            x = np.array(x)
            box = sets.input_set(x)
            cost = []
            for pick in (rough, fine):
                t = (pick.choose(x) - box.lo) / (box.hi - box.lo)
                plans = np.array([[t, [v]] for v in np.linspace(0, 1, 101)])
                cost.append(pick.predict(x, plans)[0].min())
            assert cost[1] <= cost[0] + 1e-9
            moved += not np.allclose(rough.choose(x), fine.choose(x))
        assert moved > 0

    def test_cost_of_an_angle_takes_the_short_way(self):
        cost = vis.quadratic_cost([[1.0]], [[0.0]], periods={0: 2 * np.pi})
        a, _ = cost(np.array([[-3.0]]), np.array([[0.0]]), np.array([3.0]))
        np.testing.assert_allclose(a, (2 * np.pi - 6) ** 2)
        whole = vis.quadratic_cost([[1]], [[0]], periods={0: 360})
        assert whole(np.array([[1]]), np.array([[0]]), np.array([359]))[0] == 4

    def test_all_plans_fail(self, sets):
        """A predicted loss does not stop the controller: it applies the centre."""
        pick = vis.PredictiveSelector(
            sets, lambda x, u: x + 100, self.cost, vis.nearest_target_center(sets)
        )
        x = np.array([-3.5, 0.5])
        p = sets.policy[sets.cell_of(x)[0]]
        np.testing.assert_allclose(pick.choose(x), sets.inputs.centers[p])

    def test_wraps_an_angle(self):
        system = rotation(0.1)
        X = RectangularPartition.uniform([-np.pi], [np.pi], (30,))
        s = vis.reach_avoid_sets(
            system, X, vis.InputBoxes.grid(system.input_space, 11, 0.05),
            target=core.Box([2.0], [2.8]), periods=(0,),
        )  # fmt: skip
        assert np.all(s.lower[:-1] > 0.999)
        np.testing.assert_allclose(s.wrap([np.pi + 0.5]), [0.5 - np.pi])
        assert s.cell_of([-np.pi]) == s.cell_of([np.pi])
        # from just above -pi the short way is down, across the end of the angle
        assert s.input_set([-3.0]).hi[0] < 0 or s.input_set([-2.5]).hi[0] < 0
        cost = vis.quadratic_cost([[1]], [[1]])
        run = vis.PredictiveSelector(
            s, lambda x, u: x + u, cost, vis.nearest_target_center(s), horizon=2
        ).run([-3.0], np.zeros((40, 1)))
        assert run.reached and np.all(np.abs(run.states) <= np.pi)

    @pytest.mark.parametrize(
        "kw", [dict(points=4), dict(points=1), dict(horizon=-1), dict(rounds=0), dict(horizon=12)]
    )
    def test_refuses_bad_values(self, sets, kw):
        with pytest.raises(ValueError):
            self.selector(sets, **kw)

    def test_no_target_cell(self):
        s = vis.reach_avoid_sets(
            integrator(), GRID, boxes(0.2), target=core.Box([0, 0], [0.1, 0.1])
        )
        assert np.all(s.lower == 0)
        with pytest.raises(ValueError, match="no cell"):
            vis.nearest_target_center(s)


class TestReproduction:
    """Table 1 of the source; the recorded output of the script holds the rest."""

    def test_double_integrator(self):
        paper = script()
        ex = paper.integrator()
        sets = paper.solve(ex, 0.5)
        assert sets.at(ex["x0"]) == pytest.approx(0.9618, abs=2e-4)
        assert paper.solve(ex, 0.3).at(ex["x0"]) == pytest.approx(0.99998, abs=2e-5)
        single = paper.solve(ex, 0.0)
        assert single.at(ex["x0"]) >= 0.999
        costs = [paper.simulate(ex, s, N) for s, N in ((single, 0), (sets, 3))]
        assert costs[0][0] == pytest.approx(141.21, rel=0.02)
        assert costs[1][0] == pytest.approx(126.58, rel=0.02)
        assert costs[0][3] == costs[1][3] == 1.0

    def test_bounds_of_the_car_hold(self):
        """The boxes of the Dubins car contain sampled successors."""
        ex = script().dubins()
        rng = np.random.default_rng(0)
        X, U = ex["X"], vis.InputBoxes.grid(ex["system"].input_space, ex["centers"], (0.2, 0.4))
        q, p = rng.integers(X.n_cells, size=500), rng.integers(U.n_cells, size=500)
        box = (*X.cell_boxes(q), *U.cell_boxes(p))
        lo, hi = ex["system"].noise_form.nominal_box(*box)
        for _ in range(40):
            x = rng.uniform(box[0], box[1])
            u = rng.uniform(box[2], box[3])
            y = ex["step"](x, u)
            assert np.all((y >= lo - 1e-12) & (y <= hi + 1e-12))


def test_rounding_does_not_choose_among_equally_good_boxes():
    table = np.array([[0.2, 0.9, 0.9, 0.1], [0.0, 0.0, 0.0, 0.0], [0.5, 0.5 + 1e-6, 0.3, 0.5]])
    for noise in (0.0, 1e-13, -1e-13):
        best, value = vis._first_best(table * (1 + noise * np.array([0, 1, -1, 0])))
        assert best.tolist() == [1, 0, 1]
        np.testing.assert_allclose(value, [0.9, 0.0, 0.5 + 1e-6], rtol=1e-12)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("c", [1e-9, 1e-7, 1e-3])
def test_a_gain_hidden_among_ties_is_found(c, exact):
    """R-0140, item 4: per step the second box gains less than the tolerance of a tie when ``c`` is
    small, but it reaches the goal with probability 0.9 and not 0.5."""
    p = np.array([c, 1 - 2 * c, c, 0.9 * c, 1 - c, 0.1 * c])  # goal, stay, lost for each box
    goal = np.array([True, False, False])
    model = vis.IntervalTransitions(
        2, np.array([0, 0, 0, 3, 6, 6, 6]), np.tile([0, 1, 2], 2), p, p.copy()
    )
    V, policy = vis._choose_boxes(model, goal, np.array([1]), 200, 1e-7, exact)
    if exact:
        assert policy[1] == 1 and V[1] == pytest.approx(0.9, abs=3e-3)
    else:  # a finite number of steps
        assert 0 < V[1] <= 0.9


def test_a_hidden_gain_leaves_the_ties_elsewhere_alone():
    c, d = 1e-9, 1e-11
    p = [c, 1 - 2 * c, 0, c, 0.9 * c, 1 - c, 0, 0.1 * c]  # state 1: goal, itself, state 2, lost
    p += [0.5, 0, 0, 0.5, 0.5 + d, 0, 0, 0.5 - d]  # state 2: a tie
    ptr = np.array([0, 0, 0, 4, 8, 12, 16, 16, 16])
    p = np.array(p)
    model = vis.IntervalTransitions(2, ptr, np.tile([0, 1, 2, 3], 4), p, p.copy())
    goal = np.array([True, False, False, False])
    _, policy = vis._choose_boxes(model, goal, np.array([1, 2]), 200, 1e-7, True)
    assert policy.tolist() == [-1, 1, 0, -1]
