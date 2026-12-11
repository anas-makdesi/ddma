"""The data-driven growth-bound methods on the reach-avoid task (head-to-head on one grid)."""

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.benchmarks import vehicle_maze as vm
from ddma.comparison import Budget, run_method
from ddma.comparison._core import Context, MethodContext, MethodView, sampled_entry
from ddma.comparison._knowledge import vehicle_jacobian_bounds

pytest.importorskip("scipy")

PTS = list(vm.COURSE_INPUTS)
TINY = Budget(
    n_data=2_000,
    cells=5,
    n_test=2_000,
    options={
        "cells_per_axis": [5, 5, 4],
        "grid": "centred",
        "input_axes": [PTS, PTS],
        "max_pairs": None,
        "n_check_reach": 50,
    },
)
METHODS = (
    "ddma.symbolic.growth_bound.reach",
    "ddma.symbolic.scenario_growth.reach",
    "ddma.symbolic.bounded_derivatives.reach",
    "ddma.symbolic.bounded_derivatives.estimated.reach",
)


@pytest.mark.parametrize("tau, u1, u2", [(0.3, 1.0, 1.0), (0.25, 1.0, 1.0), (1.0, 0.5, 1.3)])
def test_vehicle_jacobian_bounds_hold(tau, u1, u2):
    # finite differences of the exact sampled map stay inside the derived bounds
    w_bar = np.array([0.05, 0.02, 0.03])
    J_lo, J_hi, d_bar = vehicle_jacobian_bounds(tau, u1, u2, w_bar)
    rng = np.random.default_rng(1)
    K = 20_000
    x = rng.uniform([-1, -1, -4], [1, 1, 4], (K, 3))
    u = rng.uniform([-u1, -u2], [u1, u2], (K, 2))
    u[: K // 4] = np.sign(u[: K // 4]) * [u1, u2]  # corners of U
    z = np.hstack([x, u])
    h = 1e-6
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        zp = z + e
        zp[:, 3:] = np.clip(zp[:, 3:], [-u1, -u2], [u1, u2])
        zm = zp - e
        D = (vm.flow(zp[:, :3], zp[:, 3:], tau) - vm.flow(zm[:, :3], zm[:, 3:], tau)) / h
        assert np.all(D <= J_hi[:, [j]].T + 1e-6), j
        assert np.all(D >= J_lo[:, [j]].T - 1e-6), j
    w = rng.uniform(-w_bar, w_bar, (K, 3))
    eff = np.abs(vm.flow(x, u, tau, w) - vm.flow(x, u, tau))
    assert np.all(eff <= d_bar + 1e-12)


def test_vehicle_knowledge_has_jacobian_bounds_and_features():
    b = sampled_entry(benchmarks.get("vehicle_reach_course"))
    k = cmp.knowledge(b)
    assert k.J_lo.shape == (3, 5) and np.all(k.J_lo <= k.J_hi)
    assert k.features == ((0, 2, 3, 4), (1, 2, 3, 4), (2, 3, 4))
    assert np.allclose(-k.w_lo, k.w_hi) and k.w_hi[1] == 0.0  # w only on x1, w3 = 0


def test_simulator_takes_a_chosen_disturbance():
    b = sampled_entry(benchmarks.get("vehicle_reach_course"))
    view = MethodView(b, "simulator", np.random.default_rng(0))
    x = np.array([[0.5, 0.5, 0.0], [1.0, 2.0, 0.3]])
    u = np.array([0.45, -0.45])
    out = view.simulate(x, u, np.array([0.01, 0.0, 0.0]))
    assert np.allclose(out, vm.flow(x, u, 0.3, [0.01, 0.0, 0.0]))
    with pytest.raises(ValueError, match="support"):
        view.simulate(x, u, np.array([0.02, 0.0, 0.0]))


def test_bounded_derivatives_see_the_ajeleye_data():
    # same sub-cell points and same simulator draws (the "same data" of the head-to-head)
    from ddma.comparison._reach_growth import _samples_rng
    from ddma.comparison._reach_methods import reach_grid
    from ddma.methods.growth_bound import growth_bound_samples

    b = sampled_entry(benchmarks.get("vehicle_reach_course"), TINY)
    ctx = Context(b, TINY)
    draws = []
    for _ in range(2):  # one view per run, as run_method makes them
        view = MethodView(b, "simulator", ctx.rng("simulator-disturbance"))
        mctx = MethodContext(ctx)
        Xp, inputs, _ = reach_grid(view, mctx)
        s = list(growth_bound_samples(view.simulate, Xp, inputs, 2, _samples_rng(mctx)))
        draws.append(np.vstack([np.hstack([t[1], t[4]]) for t in s]))
    assert np.array_equal(draws[0], draws[1])


def test_thin_input_cells_hold_the_points():
    from ddma.comparison._reach_growth import thin_input_partition
    from ddma.core import Box

    U = Box([-1.0, -1.0], [1.0, 1.0])
    P, where = thin_input_partition(U, [[-1.0, 0.0, 0.9], [-0.5, 0.5]])
    for j, pts in enumerate([[-1.0, 0.0, 0.9], [-0.5, 0.5]]):
        e = P.edges[j]
        assert e[0] == -1.0 and e[-1] == 1.0
        for p, i in zip(pts, where[j]):
            assert e[i] <= p <= e[i + 1] and e[i + 1] - e[i] < 1e-8


def test_bounded_derivative_boxes_contain_the_successors():
    # every successor of a cell under an input point (any w in W) lies in the model's box
    from ddma.comparison._reach_growth import bounded_derivative_abstraction
    from ddma.comparison._reach_methods import reach_partition
    from ddma.methods.growth_bound import growth_bound_samples

    b = sampled_entry(benchmarks.get("vehicle_reach_course"))
    k = cmp.knowledge(b)
    X, U = b.sets["X"], b.sets["U"]
    Xp = reach_partition(X, [5, 5, 4], centred=True)
    inputs = np.array(np.meshgrid(PTS, PTS, indexing="ij")).reshape(2, -1).T
    rng = np.random.default_rng(3)
    W = b.noise.process

    def sim(x, u):
        return vm.flow(x, u, 0.3, rng.uniform(W.lo, W.hi, (len(x), 3)))

    abst = bounded_derivative_abstraction(
        X, U, Xp, inputs, growth_bound_samples(sim, Xp, inputs, 2, np.random.default_rng(4)),
        k.J_lo, k.J_hi, k.w_lo, k.w_hi, local="slab", features=k.features,
    )  # fmt: skip
    model = abst.model
    lo_c, hi_c = Xp.cell_boxes(np.arange(Xp.n_cells))
    for q in rng.choice(Xp.n_cells, 20, replace=False):
        for p in rng.choice(len(inputs), 5, replace=False):
            xs = rng.uniform(lo_c[q], hi_c[q], (200, 3))
            ws = rng.uniform(W.lo, W.hi, (200, 3))
            nxt = vm.flow(xs, inputs[p], 0.3, ws)
            joint = model.partition.locate(np.hstack([xs[:1], inputs[p][None]]))
            lo, hi = model.f_bounds_at(joint)
            assert np.all(nxt >= lo - 1e-9) and np.all(nxt <= hi + 1e-9)


def test_domain_disables_pairs_outside_the_state_set():
    from ddma.comparison._reach_methods import reach_partition
    from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction
    from ddma.methods.scenario_growth import FlowLipschitz, build_scenario_abstraction

    X = benchmarks.get("vehicle_reach_course").sets["X"]
    Xp = reach_partition(X, [3, 3, 3], centred=True)
    inputs = np.array([[0.9, 0.0]])
    w_bar = np.array([0.15, 0.15, 0.015])

    def sim(x, u, w=None):
        return vm.flow(x, u, 0.3, None if w is None else w)

    a = build_growth_bound_abstraction(sim, Xp, inputs, w_bar, 0.3, LipschitzBounds(1.4, 0.4), 2)
    a_dom = build_growth_bound_abstraction(
        sim, Xp, inputs, w_bar, 0.3, LipschitzBounds(1.4, 0.4), 2, domain=(X.lo, X.hi)
    )
    assert np.array_equal(a.reach, a_dom.reach)
    lo, hi = a_dom.center_succ - a_dom.reach, a_dom.center_succ + a_dom.reach
    inside = np.all(lo >= X.lo, axis=-1) & np.all(hi <= X.hi, axis=-1)
    assert np.array_equal(a_dom.enabled, inside)
    s = build_scenario_abstraction(
        sim, Xp, inputs, w_bar, 0.3, FlowLipschitz(1.8), 0.05, 0.05,
        rng=np.random.default_rng(0), domain=(X.lo, X.hi),
    )  # fmt: skip
    lo, hi = s.nominal_succ - s.reach, s.nominal_succ + s.reach
    inside = np.all(lo >= X.lo, axis=-1) & np.all(hi <= X.hi, axis=-1)
    assert np.array_equal(s.enabled, inside)


def test_parallel_fits_give_the_same_abstraction():
    from ddma.comparison._reach_methods import reach_partition
    from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction

    X = benchmarks.get("vehicle_reach_course").sets["X"]
    Xp = reach_partition(X, [3, 3, 2], centred=True)
    inputs = np.array([[0.9, 0.0], [0.45, 0.45]])
    w_bar = np.array([0.15, 0.15, 0.015])

    def sim(x, u):
        return vm.flow(x, u, 0.3)

    args = (sim, Xp, inputs, w_bar, 0.3, LipschitzBounds(1.4, 0.4), 2)
    a1 = build_growth_bound_abstraction(*args)
    a2 = build_growth_bound_abstraction(*args, workers=2)
    assert np.array_equal(a1.theta, a2.theta) and np.array_equal(a1.enabled, a2.enabled)


@pytest.mark.parametrize("name", METHODS)
def test_reach_methods_run_on_the_shared_grid(name):
    r = run_method(name, "vehicle_reach_course", TINY, raise_errors=True)
    assert r.status == "ok", r.message
    assert r.metrics["n_abstract_states"] == 5 * 5 * 4
    assert r.metrics["n_abstract_inputs"] == 25
    assert r.metrics.get("reach_violation_rate", 0.0) == 0.0
    assert r.guarantee.relation == "feedback_refinement"
    assert r.record.full and r.record.relations == ("feedback_refinement",)


def test_optimised_grid_keeps_cell_volume_and_bounds():
    opts = {**TINY.options, "cells_per_axis": [6, 6, 5], "grid": "aligned", "shape_pairs": 8}
    budget = Budget(n_data=500, cells=6, n_test=500, options=opts)
    r = run_method(
        "ddma.symbolic.growth_bound.reach.optimised_grid", "vehicle_reach_course", budget,
        raise_errors=True,
    )  # fmt: skip
    assert r.status == "ok", r.message
    assert r.guarantee.relation == "feedback_refinement"
    assert r.metrics.get("reach_violation_rate", 0.0) == 0.0
    n = r.metrics["n_abstract_states"]
    assert 0.5 * 180 <= n <= 2 * 180  # about the shared grid's number of cells
    assert "Eq. (16) from 8 fitted pairs" in r.message
    assert r.record.full and r.record.relations == ("feedback_refinement",)


def test_pair_limit_makes_a_run_not_applicable():
    small = Budget(n_data=500, cells=5, n_test=500, options={**TINY.options, "max_pairs": 10})
    r = run_method("ddma.symbolic.growth_bound.reach", "vehicle_reach_course", small)
    assert r.status == "not_applicable" and "max_pairs" in r.message


def test_quick_preset_skips_ajeleye_on_the_course():
    r = run_method(
        "ddma.symbolic.growth_bound.reach",
        "vehicle_reach_course",
        cmp.default_budget("vehicle_reach_course"),
    )
    assert r.status == "not_applicable"


def test_domain_larger_than_the_grid_does_not_enable_pairs_leaving_it():
    # code review finding: a reach box outside the grid has no known cells
    from ddma import RectangularPartition
    from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction
    from ddma.methods.scenario_growth import FlowLipschitz, build_scenario_abstraction

    X = RectangularPartition.uniform([0.0], [1.0], [4])
    a = build_growth_bound_abstraction(
        lambda x, u: x + 0.6, X, np.array([[0.0]]), [0.1], 1.0, LipschitzBounds(0.0, 0.0), 1,
        domain=([0.0], [5.0]),
    )  # fmt: skip
    assert not a.enabled[2:].any()
    s = build_scenario_abstraction(
        lambda x, u, w: x + 0.6, X, np.array([[0.0]]), [0.1], 1.0, FlowLipschitz(0.0),
        0.1, 0.1, rng=np.random.default_rng(0), domain=([0.0], [5.0]),
    )  # fmt: skip
    assert not s.enabled[2:].any()
