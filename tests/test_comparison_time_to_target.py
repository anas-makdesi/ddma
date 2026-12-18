"""Time to target in the comparison's reach-avoid task (CR-5: the default comparison cost):
the proven worst-case number of steps of a controller (``steps_bound``), the metrics
``time_to_target`` and ``time_bound_violation_rate`` and the common-region criterion
``time_to_target_common``."""

import dataclasses

import numpy as np
import pytest
from test_comparison_reach import BUDGET, _corridor, _knowledge
from test_tracking_controllers import AVOID, DOM, TARGET, WBOX, _sets, _step

from ddma import comparison as cmp
from ddma import reach_avoid
from ddma.benchmarks import get
from ddma.catalogue._helpers import CellSet
from ddma.comparison._core import _TASKS, POINTWISE
from ddma.comparison._store import GridWinningSet, _encode_cellset
from ddma.comparison._tasks import evaluate_reach_avoid, proven_steps, time_unit
from ddma.core import tracking_controller


@pytest.fixture
def corridor():
    cmp.register_knowledge("test_corridor", _knowledge(True))
    yield _corridor()
    cmp.unregister_knowledge("test_corridor")


def _flow_bound_outcome(b, budget=BUDGET):
    """The outcome of the reference method on ``b`` (its result has a grid controller)."""
    from ddma.comparison._core import Context, _run_method_body, get_method

    run, out = _run_method_body(get_method("ddma.symbolic.flow_bound"), Context(b, budget), True)
    assert run.status == "ok", run.message
    return run, out


def test_reference_method_reports_a_proven_time(corridor):
    run, out = _flow_bound_outcome(corridor)
    m = run.metrics
    ctrl = out.result.controller
    # the corridor is discrete time without a period: time counted in steps
    assert time_unit(corridor) == 1.0
    x0 = corridor.sets["X0"].points
    assert m["time_to_target"] == float(ctrl.steps_bound(x0).max())
    # the measured runs reach the target no later than their bound
    assert m["time_bound_violation_rate"] == 0.0 and run.refuted is None
    assert m["steps_to_target"] <= m["time_to_target"] + 40
    pts = run.pointwise["time_to_target_bound"]
    assert pts.shape == (BUDGET.n_test,)
    assert np.all(np.isnan(pts) | (pts >= 0))
    assert 0.3 < np.mean(np.isfinite(pts)) <= m["winning_fraction"] + 1e-9


def test_controller_steps_bound_is_the_value_inside_the_domain(corridor):
    _, out = _flow_bound_outcome(corridor)
    c = out.result.controller.ctrl
    assert c.proves_steps
    rng = np.random.default_rng(0)
    x = rng.uniform([0, 0], [10, 10], (500, 2))
    b = c.steps_bound(x)
    inside = out.result.contains(x)
    assert np.all(np.isfinite(b[inside])) and np.all(np.isinf(b[~inside]))
    q = np.ravel_multi_index(tuple(c.abstraction.X.locate(x[inside]).T), c.abstraction.X.shape)
    assert np.array_equal(b[inside], c.value[q].astype(float))
    # outside the grid, and for a value that is only a rank (progress facts): no bound
    assert np.isinf(c.steps_bound([[-5.0, -5.0]])[0])
    ranked = dataclasses.replace(c, progress=("a fact",))
    assert not ranked.proves_steps and np.all(np.isinf(ranked.steps_bound(x)))
    lazy = dataclasses.replace(c, allowed=None)
    assert not lazy.proves_steps


def test_safety_controller_proves_no_time(corridor):
    _, out = _flow_bound_outcome(corridor)
    a = out.result.controller.abstraction
    from ddma import safety

    s = safety(a, np.ones(a.n_states, bool))
    assert not s.proves_steps
    assert np.all(np.isinf(CellSet(s).steps_bound([[1.0, 1.0]])))


class _Liar:
    """Wins the square [7, 8)^2 next to the target and drives into it (two or three
    steps), but claims zero steps everywhere."""

    def contains(self, x):
        x = np.atleast_2d(x)
        return np.all((x >= 7.0) & (x < 8.0), axis=1)

    def safe_input(self, x):
        return np.array([0.5, 0.5])

    def steps_bound(self, x):
        return np.zeros(len(np.atleast_2d(x)))


def test_a_wrong_bound_is_refuted():
    b = _corridor()
    out = cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Liar(), {}, "test")
    m = evaluate_reach_avoid(b, out, cmp.Context(b, cmp.Budget(n_test=2_000)))
    assert m["reach_violation_rate"] == 0.0
    assert m["time_bound_violation_rate"] > 0.5
    assert "time_bound_violation_rate" in _TASKS["reach_avoid"].refuted(m)
    # the initial state (1, 1) is not won: no time over the initial states
    assert "time_to_target" not in m


def test_results_without_a_bound_report_no_time():
    class _Stay:
        def contains(self, x):
            return np.all(np.atleast_2d(x) >= 8.0, axis=1)

        def safe_input(self, x):
            return np.zeros(2)

    b = _corridor()
    out = cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Stay(), {}, "test")
    m = evaluate_reach_avoid(b, out, cmp.Context(b, cmp.Budget(n_test=500)))
    assert proven_steps(_Stay(), [[9.0, 9.0]]) is None
    assert not {"time_to_target", "time_bound_violation_rate"} & set(m)
    assert set(m[POINTWISE]) == {"answer"}  # only the answers (CR-8), no per-point time


def test_time_is_in_seconds_for_a_sampled_entry():
    b = cmp.sampled_entry(get("consensus_network_zamani"), cmp.Budget())
    assert time_unit(b) == pytest.approx(0.05)
    r = cmp.run_method("ddma.compositional.aggregation.reach", "consensus_network_zamani")
    assert r.status == "ok", r.message
    m = r.metrics
    assert m["initial_states_won"] == 1.0
    # a whole number of periods, no earlier than the measured mean
    assert m["time_to_target"] / 0.05 == pytest.approx(round(m["time_to_target"] / 0.05))
    assert m["steps_to_target"] * 0.05 <= m["time_to_target"] + 1e-12
    assert m["time_bound_violation_rate"] == 0.0 and r.refuted is None


def test_common_region_criterion_ranks_the_faster_controller(corridor):
    fine, _ = _flow_bound_outcome(corridor)
    coarse = cmp.run_method(
        "ddma.symbolic.flow_bound",
        corridor,
        dataclasses.replace(BUDGET, options={"input_cells": 3}),
    )
    assert coarse.status == "ok"
    a = dataclasses.replace(fine, method="five inputs")
    b = dataclasses.replace(coarse, method="three inputs")
    d = cmp.dominance([a, b], "reach_avoid", "test_corridor")
    assert "time_to_target_common" in d.criteria
    sa, sb = d.scores["five inputs"], d.scores["three inputs"]
    assert np.isfinite(sa["time_to_target_common"]) and np.isfinite(sb["time_to_target_common"])
    # more inputs never need more steps on the cells both win (larger input set)
    assert sa["time_to_target_common"] <= sb["time_to_target_common"]
    assert 0 < d.common["time_to_target_common"] <= 1


def test_stored_grid_set_keeps_the_bound(corridor):
    _, out = _flow_bound_outcome(corridor)
    arrays, meta = _encode_cellset(out.result, "set")
    stored = GridWinningSet(arrays, meta)
    x = np.random.default_rng(1).uniform([0, 0], [10, 10], (300, 2))
    assert np.array_equal(stored.steps_bound(x), out.result.steps_bound(x))
    # a stored value not marked as a step count gives no bound
    arrays.pop("value_is_steps")
    assert np.all(np.isinf(GridWinningSet(arrays, meta).steps_bound(x)))


def test_tracking_controller_bound_is_the_value_where_it_starts():
    from test_tracking_controllers import AD, BD

    from ddma.methods.incremental_stability import build_symbolic_model, incremental_certificate

    c = incremental_certificate(AD, AD, BD, BD, time="discrete", P=np.eye(2))
    model = build_symbolic_model(
        _step, c, np.linspace(-1, 1, 9)[:, None], DOM, eps=0.12, disturbance=WBOX
    )
    lab = _sets(model, t=TARGET, a=AVOID)
    ctrl = reach_avoid(model, lab.mask("t"), ~lab.mask("!a"))
    tr = tracking_controller(model, ctrl)
    rng = np.random.default_rng(0)
    X = rng.uniform(DOM.lo, DOM.hi, (200, 2))
    b = tr.steps_bound(X)
    inside = tr.contains(X)
    assert inside.any() and np.all(np.isinf(b[~inside]))
    for x0, bx in zip(X[inside][:20], b[inside][:20]):
        assert bx == ctrl.value[tr.start(x0)[0]]
        xs, _, _ = tr.closed_loop(
            x0, lambda x, u, r: _step(x, u)[0] + r.uniform(WBOX.lo, WBOX.hi), 200, rng=rng
        )
        assert len(xs) - 1 <= bx and np.all(TARGET.contains(xs[-1]))
    # a safety controller tracked gives no time
    from ddma import safety

    trs = tracking_controller(model, safety(model, ~lab.mask("!a")))
    assert np.all(np.isinf(trs.steps_bound(X[:5])))


def test_a_result_with_ranks_only_reports_no_time(corridor):
    """A controller whose value is a rank (progress facts) offers steps_bound but no finite
    bound: no time, no per-point values and no violation rate are reported."""
    _, out = _flow_bound_outcome(corridor)
    ranked = dataclasses.replace(out.result.controller.ctrl, progress=("a fact",))
    res = CellSet(ranked)
    assert np.all(np.isinf(res.steps_bound([[1.0, 1.0]]))) and not ranked.proves_steps
    o = cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), res, {}, "test")
    m = evaluate_reach_avoid(corridor, o, cmp.Context(corridor, cmp.Budget(n_test=500)))
    assert m["winning_fraction"] > 0
    assert not {"time_to_target", "time_bound_violation_rate"} & set(m)
    assert set(m[POINTWISE]) == {"answer"}  # only the answers (CR-8), no per-point time


def test_cost_controller_value_is_not_a_step_count(corridor):
    """optimal_control's value is a cost bound, not steps (code review of PR 182)."""
    from ddma import cell_costs, optimal_control

    _, out = _flow_bound_outcome(corridor)
    a = out.result.controller.abstraction
    target = np.asarray(out.result.controller.value) == 0  # the target cells
    costs = cell_costs(a, target, step=0.1)
    c = optimal_control(a, costs)
    assert not c.proves_steps
    assert np.all(np.isinf(c.steps_bound([[1.0, 1.0], [9.0, 9.0]])))
    assert np.isfinite(c.cost_bound([[9.0, 9.0]])[0])
