"""Reach-avoid task of the comparison harness and its model-based reference method
``ddma.symbolic.flow_bound`` (grid abstraction with a growth bound, Reissig et al. 2017)."""

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.benchmarks import Benchmark, Box, Source, Specification
from ddma.catalogue._knowledge import FlowBounds, Knowledge
from ddma.comparison._core import _TASKS
from ddma.comparison._tasks import evaluate_reach_avoid
from ddma.core import DiscreteTimeSystem, FiniteSet, UnionSet
from ddma.methods.grid_reach import build_flow_bound_abstraction

W_BAR = 0.1


def _shift(x, u, w):
    return x + u + w


def _corridor() -> Benchmark:
    """x+ = x + u + w on X = [0, 10]^2, u in [-1, 1]^2, w in [-0.1, 0.1]^2: reach
    [8, 10]^2 from (1, 1) around the wall [4, 6] x [0, 7] (a test entry, not from a
    source)."""
    X, U = Box([0.0, 0.0], [10.0, 10.0]), Box([-1.0, -1.0], [1.0, 1.0])
    X0 = FiniteSet([[1.0, 1.0]])
    system = DiscreteTimeSystem(
        _shift, X, U, disturbance=Box([-W_BAR] * 2, [W_BAR] * 2), initial=X0
    )
    avoid = UnionSet([Box([4.0, 0.0], [6.0, 7.0])])
    return Benchmark(
        id="test_corridor",
        catalogue_id="T",
        title="test",
        system=system,
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid", {"target": Box([8.0, 8.0], [10.0, 10.0]), "avoid": avoid}
        ),
        tags=set(),
        source=Source("reissig2017feedback", "test entry, not from the source"),
        setup={"X0_source": "test"},
    )


def _knowledge(componentwise):
    def make(b):
        # |xi(x, u, w) - xi(c, u, 0)| <= |x - c| + |w| componentwise (exact)
        gb = (lambda r, u: np.asarray(r, float) + W_BAR) if componentwise else None
        return Knowledge(
            growth_bound=gb,
            flow=FlowBounds(L_x=1.0, L_w=1.0, w_bar=np.array([W_BAR] * 2), tau=1.0),
            origin="test entry: exact",
        )

    return make


@pytest.fixture(params=[True, False], ids=["componentwise", "flow_bounds"])
def corridor(request):
    cmp.register_knowledge("test_corridor", _knowledge(request.param))
    yield _corridor()
    cmp.unregister_knowledge("test_corridor")


BUDGET = cmp.Budget(cells=20, n_test=4_000, options={"input_cells": 5})


def test_reference_method_solves_the_corridor(corridor):
    r = cmp.run_method("ddma.symbolic.flow_bound", corridor, BUDGET)
    assert r.status == "ok", r.message
    m = r.metrics
    assert m["winning_fraction"] > 0.5
    assert m["initial_states_won"] == 1.0
    assert m["reach_violation_rate"] == 0.0
    assert m["reach_violation_rate_vertices"] == 0.0
    assert 0 < m["steps_to_target"] < 40
    assert r.refuted is None and r.vacuous is None
    assert r.access == "model"
    assert r.guarantee.claim == "specification_satisfied"


def test_coarse_grid_wins_nothing_and_is_vacuous(corridor):
    r = cmp.run_method("ddma.symbolic.flow_bound", corridor, cmp.Budget(cells=3, n_test=500))
    assert r.status == "ok"
    assert r.metrics["winning_fraction"] == 0.0
    assert r.vacuous == "no test point in the set"


class _Bad:
    """Claims every free state and pushes towards the wall: the task must refute it."""

    def contains(self, x):
        return np.ones(np.atleast_2d(x).shape[0], bool)

    def safe_input(self, x):
        return np.array([1.0, 0.0])


def test_task_refutes_a_controller_that_hits_the_avoid_set():
    b = _corridor()
    out = cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Bad(), {}, "test")
    ctx = cmp.Context(b, cmp.Budget(n_test=2_000, options={"n_check_reach": 50}))
    m = evaluate_reach_avoid(b, out, ctx)
    assert m["winning_fraction"] == 1.0
    assert m["reach_violation_rate"] > 0.3
    assert _TASKS["reach_avoid"].refuted(m)


def test_starts_in_the_target_count_as_reached():
    class _Stay:
        def contains(self, x):
            return np.all(np.atleast_2d(x) >= 8.0, axis=1)

        def safe_input(self, x):
            return np.zeros(2)

    b = _corridor()
    out = cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Stay(), {}, "test")
    m = evaluate_reach_avoid(b, out, cmp.Context(b, cmp.Budget(n_test=2_000)))
    assert m["reach_violation_rate"] == 0.0 and m["steps_to_target"] == 0.0
    assert m["initial_states_won"] == 0.0


def test_task_does_not_apply_to_safety_entries():
    r = cmp.run_method("ddma.symbolic.flow_bound", "lotka_volterra_2d")
    assert r.status == "not_applicable"


def test_abstraction_reach_boxes_and_grids():
    X = Box([0.0, 0.0], [10.0, 10.0])
    flow = FlowBounds(L_x=1.0, L_w=1.0, w_bar=np.array([W_BAR] * 2), tau=1.0)
    inputs = np.array([[0.0, 0.0], [1.0, 0.0]])
    a = build_flow_bound_abstraction(
        lambda x, u, w: _shift(x, u, w), X, inputs, flow, [10, 10], np.zeros(2)
    )
    # cell [0, 1]^2 with u = 0: reach box [0.5 -+ 0.6]^2 leaves X -> disabled
    assert not a.enabled[0, 0]
    # cell [1, 2] x [1, 2] (index 11) with u = (1, 0): box [1.9, 3.1] x [0.9, 2.1] meets
    # cells 1..3 in x1 (closed cells: touching counts) and 0..2 in x2
    q = 1 * 10 + 1
    assert a.enabled[q, 1]
    assert list(a.first[q, 1]) == [1, 0] and list(a.last[q, 1]) == [3, 2]
    assert a.radius.shape == (2, 2) and np.allclose(a.radius, 0.6)
    assert not a.componentwise
    # centred grid: n centres per axis on both ends of X, cells stick out by half a cell
    c = build_flow_bound_abstraction(
        _shift, X, inputs, flow, [11, 11], np.zeros(2), lambda r, u: r + W_BAR, True
    )
    lo, hi = c.X.cell_boxes(np.array([0]))
    assert np.allclose(lo, -0.5) and np.allclose(hi, 0.5)
    assert c.componentwise and np.allclose(c.radius, 0.6)


def test_input_axes_option_and_its_check(corridor):
    b = cmp.Budget(cells=20, n_test=2_000, options={"input_axes": [[-1, 0, 1], [-1, 0, 1]]})
    r = cmp.run_method("ddma.symbolic.flow_bound", corridor, b)
    assert r.status == "ok" and r.metrics["n_abstract_inputs"] == 9
    bad = cmp.Budget(cells=20, n_test=2_000, options={"input_axes": [[-2, 0], [0]]})
    assert cmp.run_method("ddma.symbolic.flow_bound", corridor, bad).status == "error"


def test_maze_entries_run_in_the_quick_preset():
    for bid in ("vehicle_reach_ajeleye", "vehicle_reach_kazemi"):
        r = cmp.run_method("ddma.symbolic.flow_bound", bid, cmp.default_budget(bid))
        assert r.status == "ok", r.message
        assert r.metrics["n_abstract_inputs"] == 49
        # the quick grid is too coarse for the maze: only the 17 target cells on X's face,
        # which fit in the target once the centred grid is cut to X (FP-5), are won; the
        # full preset solves Kazemi's problem (winning set about 74 % of the free states,
        # initial state won; see docs/guides/comparison.md)
        assert r.metrics["representation_size"] == 17
        assert r.metrics["initial_states_won"] == 0.0


@pytest.mark.slow
def test_full_preset_solves_kazemi_maze():
    bid = "vehicle_reach_kazemi"
    r = cmp.run_method("ddma.symbolic.flow_bound", bid, cmp.default_budget(bid, "full"))
    assert r.status == "ok"
    assert r.metrics["initial_states_won"] == 1.0
    assert r.metrics["winning_fraction"] > 0.6
    assert r.metrics["reach_violation_rate"] == 0.0


def test_bad_grid_and_input_options_are_refused(corridor):
    X = Box([0.0, 0.0], [10.0, 10.0])
    flow = FlowBounds(L_x=1.0, L_w=1.0, w_bar=np.array([W_BAR] * 2), tau=1.0)
    u = np.zeros((1, 2))
    with pytest.raises(ValueError):
        build_flow_bound_abstraction(_shift, X, u, flow, [10, 1], np.zeros(2), centred=True)
    with pytest.raises(ValueError):
        build_flow_bound_abstraction(_shift, X, u, flow, [10], np.zeros(2))
    short = cmp.Budget(cells=20, n_test=500, options={"input_axes": [[-1, -0.5, 0.5, 1]]})
    assert cmp.run_method("ddma.symbolic.flow_bound", corridor, short).status == "error"


def test_maze_sampler_is_the_exact_flow():
    from ddma import benchmarks
    from ddma.benchmarks import vehicle_maze
    from ddma.comparison._core import sampled_entry

    b = sampled_entry(benchmarks.get("vehicle_reach_ajeleye"))
    assert "exact" in b.setup["sampled"]["sampler"]
    rng = np.random.default_rng(0)
    x = rng.uniform([0, 0, -3], [10, 10, 3], (50, 3))
    u = rng.uniform(-1, 1, (50, 2))
    w = rng.uniform(-0.15, 0.15, (50, 3))
    # the exact step agrees with fine Runge-Kutta integration of f(x, u) + w
    fine = b.system.step(x, u, w)
    rk = benchmarks.get("vehicle_reach_ajeleye").system.discretize(0.25, 200).step(x, u, w)
    assert np.allclose(fine, rk, atol=1e-9)
    # w = 0 gives the undisturbed flow
    assert np.allclose(b.system.step(x, u, 0 * w), vehicle_maze.flow(x, u, 0.25))


def test_starts_in_the_avoid_set_fail_at_once():
    class _All:
        def contains(self, x):
            return np.ones(np.atleast_2d(x).shape[0], bool)

        def safe_input(self, x):
            return np.zeros(2)

    from ddma.comparison._tasks import _closed_loop

    b = _corridor()
    starts = np.array([[5.0, 3.0], [9.0, 9.0]])  # in the wall, in the target
    failed, steps = _closed_loop(b, _All(), starts, np.random.default_rng(0), None, 5)
    assert failed.tolist() == [True, False] and steps[1] == 0
