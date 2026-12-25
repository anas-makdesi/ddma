"""One sample limit for every method (roadmap M2.2): ddma.core.SampleMeter, Budget.max_samples
and the recipes that choose their own samples."""

import json
from dataclasses import replace

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma.benchmarks import get
from ddma.comparison._core import MethodContext, MethodView, _run_method
from ddma.comparison._store import _run_from_state, _run_state, key_components
from ddma.core import SampleLimitExceeded, SampleMeter, TooFewSamples
from ddma.methods.pac_abstraction import pac_sample_size, pac_violation_level
from ddma.methods.scenario_growth import (
    pair_failure_bound,
    pair_sample_size,
    pair_violation_level,
)

pytest.importorskip("scipy")


# ------------------------------------------------------------------------------ the meter


def test_meter_counts_and_refuses_without_delivering():
    m = SampleMeter(10)
    calls = []
    ask = m.query(lambda x, u: calls.append(len(np.atleast_2d(x))) or x)
    ask(np.zeros((4, 2)), np.zeros(1))
    ask(np.zeros(2), np.zeros(1))  # one state
    assert (m.used, m.left, calls) == (5, 5, [4, 1])
    with pytest.raises(SampleLimitExceeded, match="asks for 6 more samples after 5"):
        ask(np.zeros((6, 2)), np.zeros(1))
    assert (m.used, calls) == (5, [4, 1])  # the system was not asked, nothing was counted
    ask(np.zeros((1, 2)), np.zeros((5, 1)))  # one state under five inputs: five samples
    assert m.left == 0


def test_meter_counts_recorded_rows_once():
    m = SampleMeter(100)
    m.charge_recorded("a", 60)
    m.charge_recorded("a", 40)  # a part of the same rows
    m.charge_recorded("a", 70)
    assert m.used == 70
    with pytest.raises(SampleLimitExceeded):
        m.charge_recorded("b", 31)  # another draw
    m.charge_recorded("b", 30)
    assert m.left == 0


def test_meter_without_limit_only_counts():
    m = SampleMeter()
    m.charge(10**9)
    assert (m.used, m.left) == (10**9, None)
    assert m.fit(lambda k: 10**12, [7, 1]) == 7


def test_meter_fit_takes_the_first_design_that_fits():
    m = SampleMeter(100)
    m.charge(10)
    assert m.fit(lambda k: k**2, range(20, 0, -1)) == 9
    assert m.fit(lambda k: k**2, range(20, 0, -1), limit=30) == 5
    with pytest.raises(SampleLimitExceeded, match="at least 121 more samples where 90 may be used"):
        m.fit(lambda k: k**2, [12, 11])


@pytest.mark.parametrize("bad", [0, -3, 2.5, True])
def test_bad_limits_are_refused(bad):
    with pytest.raises(ValueError, match="sample limit"):
        cmp.Budget(max_samples=bad)


# ---------------------------------------------------------------------------- the harness


@pytest.fixture
def register():
    names = []

    def add(name, run, **kw):
        cmp.register(name, task="invariant_set", **kw)(run)
        names.append(name)
        return cmp.get_method(name)

    yield add
    for n in names:
        cmp.unregister(n)


def _nothing(n):
    return cmp.Outcome(cmp.GuaranteeSummary("none"), None, {"n_samples": n})


def test_recorded_data_are_cut_to_the_limit(register):
    seen = {}

    def run(view, ctx):
        seen["n"], seen["left"] = ctx.budget.n_data, ctx.samples_left
        X, _, _ = ctx.data()
        ctx.transitions()  # the same rows again: no new samples
        seen["X"] = X
        return _nothing(len(X))

    m = register("test.recorded", run)
    r = cmp.run_method(m, "acc2d_l4dc", cmp.Budget(n_data=500, max_samples=120), raise_errors=True)
    assert (seen["n"], seen["left"]) == (120, 120)
    assert r.metrics["samples_drawn"] == 120
    assert "sample limit 120: 120 used" in r.message
    # the first rows of the draw that methods without a limit get
    full = cmp.Context(get("acc2d_l4dc"), cmp.Budget(n_data=500)).data()[0]
    assert np.array_equal(seen["X"], full[:120])


def test_simulator_queries_beyond_the_limit_are_refused(register):
    def greedy(view, ctx):
        x = np.tile(view.sets["X"].lo, (50, 1))
        for _ in range(3):
            view.simulate(x, view.sets["U"].lo)
        return _nothing(150)

    m = register("test.greedy", greedy, access="simulator")
    budget = cmp.Budget(n_data=500)
    r = cmp.run_method(m, "acc2d_l4dc", replace(budget, max_samples=120))
    assert r.status == "not_applicable"
    assert r.message == "sample limit: asks for 50 more samples after 100; the limit is 120"
    r = cmp.run_method(m, "acc2d_l4dc", replace(budget, max_samples=150), raise_errors=True)
    assert (r.status, r.metrics["samples_drawn"]) == ("ok", 150)
    # without a limit the run reads as before: no new metric, no note
    r = cmp.run_method(m, "acc2d_l4dc", budget, raise_errors=True)
    assert "samples_drawn" not in r.metrics and "sample limit" not in r.message
    assert "max_samples" not in r.as_dict()["budget"]


def test_every_timing_repeat_may_use_the_whole_limit(register):
    def run(view, ctx):
        view.simulate(np.tile(view.sets["X"].lo, (100, 1)), view.sets["U"].lo)
        return _nothing(100)

    m = register("test.repeats", run, access="simulator")
    b = cmp.Budget(max_samples=100, options={"timing_repeats": 3})
    r = cmp.run_method(m, "acc2d_l4dc", b, raise_errors=True)
    assert (r.status, r.metrics["samples_drawn"]) == ("ok", 100)


def test_one_limit_for_both_kinds_of_methods():
    b = cmp.Budget(n_data=2_000)
    assert cmp.with_sample_limit(b, None) is b
    same = cmp.with_sample_limit(b, "n_data")
    assert (same.n_data, same.max_samples) == (2_000, 2_000)
    more = cmp.with_sample_limit(b, 50_000)  # recorded data grow to the limit too
    assert (more.n_data, more.max_samples) == (50_000, 50_000)
    with pytest.raises(ValueError, match="n_data"):
        cmp.with_sample_limit(b, "all")
    res = cmp.compare(["acc2d_l4dc"], ["ddma.symbolic.monotone"], b, max_samples=700)
    assert res.runs[0].metrics["n_samples"] == res.runs[0].metrics["samples_drawn"] == 700


def test_command_line_limit(tmp_path, capsys):
    from ddma.comparison.__main__ import main

    out = tmp_path / "r.json"
    args = ["--benchmarks", "acc2d_l4dc", "--methods", "ddma.symbolic.monotone"]
    assert main([*args, "--max-samples", "300", "--json", str(out)]) == 0
    run = json.loads(out.read_text())["runs"][0]
    assert run["metrics"]["samples_drawn"] == 300 and run["budget"]["max_samples"] == 300
    for bad in ("many", "0"):
        with pytest.raises(SystemExit):
            main([*args, "--max-samples", bad])


def test_store_keys_with_and_without_a_limit():
    m = cmp.get_method("ddma.symbolic.monotone")
    b = cmp.Budget(n_data=500)
    entry = get("acc2d_l4dc")
    plain = key_components(m, cmp.Context(entry, b))
    assert "max_samples" not in plain  # keys of runs stored before the limit existed
    limited = replace(b, max_samples=100)
    assert key_components(m, cmp.Context(entry, limited))["max_samples"] == 100
    run, _ = _run_method(m, cmp.Context(entry, limited), True)
    state = _run_state(run)
    assert _run_from_state(state).budget.max_samples == 100
    del state["budget"]["max_samples"]  # a run stored before
    assert _run_from_state(state).budget.max_samples is None


# ------------------------------------------------------------- methods that choose samples


def test_violation_levels_invert_the_sample_sizes():
    for N in (60, 400, 5_000):
        z = pair_violation_level(N, 1e-5, 3)
        assert pair_sample_size(z, 1e-5, 3) == N
        assert pair_failure_bound(N, z * (1 - 1e-9), 3) > 1e-5
        for rule in ({"bound": "paper"}, {"bound": "visited", "max_visited": 9}):
            cells = 20 if rule["bound"] == "paper" else 400
            z = pac_violation_level(cells, 800, N, 0.01, **rule)
            assert pac_sample_size(cells, 800, z, 0.01, **rule) == N
    with pytest.raises(ValueError, match="no violation level"):
        pair_violation_level(0, 1e-5, 3)
    with pytest.raises(ValueError, match="no violation level"):
        pac_violation_level(400, 800, 9, 0.01, bound="visited", max_visited=9)


#: method, entry, a limit below what the method uses on the quick budget
CASES = [
    ("ddma.symbolic.growth_bound", "vehicle_ct_saoud", 20_000),
    ("ddma.symbolic.bounded_derivatives.reach", "polynomial_samari_reach", 20_000),
    ("ddma.symbolic.bounded_derivatives.estimated.reach", "polynomial_samari_reach", 20_000),
    ("ddma.symbolic.bounded_derivatives.estimated.cells.reach", "mountain_car", 4_000),
    ("ddma.sampled_bisimulation.grid.safety", "dc_motor_lavaei", 20_000),
    ("ddma.sampled_bisimulation.iid.safety", "dc_motor_lavaei", 20_000),
    ("ddma.sampled_network.safety", "dc_motor_lavaei", 5_000),
    ("ddma.random_exploration.reach", "mountain_car", 100_000),
    ("ddma.pac_abstraction.reach", "mountain_car", 60_000),
]


@pytest.mark.parametrize("name, entry, limit", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_methods_that_choose_samples_stay_within_the_limit(name, entry, limit):
    budget = replace(cmp.default_budget(entry), max_samples=limit)
    r = cmp.run_method(name, entry, budget, raise_errors=True)
    assert r.status == "ok", r.message
    assert 0 < r.metrics["samples_drawn"] <= limit
    assert r.metrics["samples_drawn"] == r.metrics["n_samples"]  # what the method says it used
    assert not r.refuted
    # far below what the method needs: reported, not an error
    r = cmp.run_method(name, entry, replace(budget, max_samples=20))
    assert r.status == "not_applicable", r.message


def _small_maze_budget(limit, **options):
    b = cmp.default_budget("vehicle_reach_course")
    opts = {**b.options, "cells_per_axis": [3, 3, 3], "input_axes": [[0.0], [0.0]], **options}
    return replace(b, options=opts, max_samples=limit)


@pytest.mark.parametrize(
    "name",
    [
        "ddma.symbolic.growth_bound.reach",
        "ddma.symbolic.growth_bound.reach.optimised_grid",
        "ddma.symbolic.scenario_growth.reach",
    ],
)
def test_vehicle_methods_stay_within_the_limit(name):
    r = cmp.run_method(name, "vehicle_reach_course", _small_maze_budget(2_000), raise_errors=True)
    assert r.status == "ok", r.message
    assert r.metrics["samples_drawn"] == r.metrics["n_samples"] <= 2_000
    r = cmp.run_method(name, "vehicle_reach_course", _small_maze_budget(20))
    assert r.status == "not_applicable" and "sample limit" in r.message


def test_model_track_evaluations_are_not_counted_but_recorded_runs_are():
    r = cmp.run_method(
        "ddma.jacobian_image.safety", "acc2d_l4dc", cmp.Budget(max_samples=1), raise_errors=True
    )
    assert (r.status, r.metrics["samples_drawn"]) == ("ok", 0)
    assert "evaluations of the known equations are not counted" in r.message
    # a method on the model track that learns from recorded trajectories
    entry = get("iss_iss01")
    ctx = cmp.Context(entry, cmp.Budget(max_samples=57))
    from ddma.methods.matrix_zonotope_reachability_recipe import _trajectories

    meter = SampleMeter(57)
    mctx = MethodContext(ctx, meter)
    view = MethodView(ctx.benchmark, "model", ctx.rng("simulator-disturbance"), meter)
    X, U, Xn = _trajectories(view, mctx, 57)
    assert len(X) == len(U) == len(Xn) == meter.used == 57


def test_recorded_runs_of_the_reduced_models_are_whole_runs():
    from ddma.catalogue import NotApplicable
    from ddma.methods.data_reduced_models_recipe import SAMPLES, _transitions

    entry = get("acc2d_l4dc")

    def recorded(limit):
        return _transitions(MethodContext(cmp.Context(entry, cmp.Budget(max_samples=limit))))

    assert recorded(None) == recorded(SAMPLES) == SAMPLES
    assert recorded(57) == 50
    with pytest.raises(NotApplicable, match="sample limit"):
        recorded(9)


def test_the_count_is_a_cost_that_is_not_ranked():
    assert cmp.metrics()["samples_drawn"].family == "cost"
    assert "samples_drawn" not in cmp.criteria() and "n_samples" in cmp.criteria()


@pytest.mark.parametrize("kind, cap", [("corrected", 0.0), ("corrected", 2.0), ("paper", 0.0)])
@pytest.mark.parametrize("n", [1, 2, 3, 30, 3_000])
def test_pair_level_is_the_inverse_for_every_variant(kind, cap, n):
    from ddma.methods.scenario_growth import (
        pair_failure_bound,
        pair_sample_size,
        pair_violation_level,
    )

    try:
        zeta = pair_violation_level(n, 0.05, 2, kind, cap)
    except ValueError:  # no level below 1: the smallest design needs more
        assert pair_failure_bound(n, 1 - 1e-12, 2, kind, cap) > 0.05
        return
    assert pair_sample_size(zeta, 0.05, 2, kind, cap) <= n
    assert pair_failure_bound(n, zeta * (1 - 1e-6), 2, kind, cap) > 0.05


@pytest.mark.parametrize(
    "method, entry",
    [
        ("ddma.matrix_zonotope.lti.safety", "dc_motor_lavaei"),
        ("ddma.matrix_zonotope.polynomial.safety", "acc2d_l4dc"),
        ("ddma.conformance.lti.safety", "dc_motor_lavaei"),
        ("ddma.symbolic.bounded_derivatives.estimated", "acc2d_l4dc"),
    ],
)
def test_too_few_samples_is_not_applicable_only_under_a_limit(method, entry):
    run = cmp.compare([entry], methods=[method], max_samples=2).runs[0]
    assert run.status == "not_applicable" and run.message.startswith("sample limit 2:")
    # recorded data that are too short without a limit are still an error, as before
    budget = replace(cmp.default_budget(entry, "quick"), n_data=2)
    assert cmp.compare([entry], methods=[method], budgets=budget).runs[0].status == "error"


@pytest.mark.parametrize(
    "method",
    [
        "ddma.pac_abstraction.reach",
        "ddma.symbolic.bounded_derivatives.estimated.reach",
    ],
)
def test_the_message_names_a_limit_that_works(method):
    import re

    entry = "polynomial_samari_reach"
    run = cmp.compare([entry], methods=[method], max_samples=20).runs[0]
    assert run.status == "not_applicable"
    need = int(re.search(r"at least ([\d,]+) samples", run.message)[1].replace(",", ""))
    assert cmp.compare([entry], methods=[method], max_samples=need).runs[0].status == "ok"
    below = cmp.compare([entry], methods=[method], max_samples=need - 1).runs[0]
    assert below.status == "not_applicable"


def test_a_limit_that_the_usual_design_fits_changes_nothing():
    entry, method = "polynomial_samari_reach", "ddma.symbolic.bounded_derivatives.estimated.reach"
    budget = cmp.default_budget(entry, "quick")
    free = cmp.compare([entry], methods=[method], budgets=budget).runs[0]
    n = free.metrics["n_samples"]
    exact = cmp.compare([entry], methods=[method], budgets=replace(budget, max_samples=n)).runs[0]
    assert exact.metrics["n_samples"] == exact.metrics["samples_drawn"] == n
    assert exact.metrics["winning_fraction"] == free.metrics["winning_fraction"]


def test_bad_data_stay_an_error_when_the_limit_is_not_the_cause(register):
    def run(view, ctx):
        ctx.data(100)
        raise TooFewSamples("the inputs do not excite the system")

    m = register("test.bad_data", run)
    b = cmp.Budget(n_data=200, max_samples=150)
    assert cmp.run_method(m, "acc2d_l4dc", b).status == "error"
    r = cmp.run_method(m, "acc2d_l4dc", replace(b, max_samples=100))
    assert r.status == "not_applicable" and r.message.startswith("sample limit 100: the inputs")


def test_stored_runs_with_different_limits_are_not_mixed(tmp_path):
    store = cmp.ResultStore(tmp_path)
    for limit in (None, 300):
        cmp.compare(["acc2d_l4dc"], ["ddma.symbolic.monotone"], store=store, max_samples=limit)
    with pytest.raises(ValueError, match="300, None"):
        store.results()
    assert [r.budget.max_samples for r in store.results(max_samples=None).runs] == [None]
    assert [r.budget.max_samples for r in store.results(max_samples=300).runs] == [300]
    from ddma.comparison.store import main

    assert main(["table", str(tmp_path), "--max-samples", "none"]) == 0


def test_sampled_successors_stay_right_for_most_states():
    run = cmp.compare(
        ["mountain_car"], methods=["ddma.pac_abstraction.reach"], max_samples=5_040
    ).runs[0]
    assert run.status == "not_applicable" and "needs at least" in run.message
