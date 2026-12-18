"""Batch H2 of the comparison: controllers that read the state with an error on the
``output_safety_control`` task (entries with ``sets["V"]``): Liu-Ozay / Reissig reading cells,
Majumdar knowledge boxes, and the reduced-model controller with a measuring interface whose
readings carry an error (R-0083)."""

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma import benchmarks
from ddma.core import Box
from ddma.methods.measured_control import knowledge_horizon, reading_cell_horizon
from ddma.methods.reduced_control import (
    balanced_interface,
    balanced_reduction,
    control_through_reduction_measured,
    interface_ranges,
    lqr_gain,
)

READ_ENTRIES = ("bas7_control_read", "bas7_control_12h_3std_read", "thermal_two_zone_read")


def test_read_entries_carry_a_reading_error():
    for bid in READ_ENTRIES:
        b = benchmarks.get(bid)
        V = b.sets["V"]
        assert isinstance(V, Box) and V.lo.size == b.system.A.shape[0]
        assert np.allclose(V.hi, 0.1) and np.allclose(V.lo, -0.1)
        assert b.spec.kind == "output_safety_control"


def test_exact_readers_do_not_apply_to_read_entries():
    res = cmp.compare(
        ["bas7_control_read"],
        methods=[
            "ddma.reduced_control.open_loop_exact",
            "ddma.reduced_control.bt.k2",
            "ddma.reduced_control.measured_plan",
            "ddma.jacobian_image.full_state.horizon",
        ],
    )
    assert all(r.status == "not_applicable" for r in res.runs)
    assert all("reads the exact state" in r.message for r in res.runs)


def test_reading_error_methods_need_a_reading_error():
    res = cmp.compare(
        ["bas7_control"], methods=["ddma.measured.reading_cells.horizon", "ddma.knowledge.horizon"]
    )
    assert all(r.status == "not_applicable" for r in res.runs)


def _plant():
    b = benchmarks.get("bas7_control")
    return b, b.system


def test_zero_reading_error_gives_the_ranges_of_r0038():
    b, s = _plant()
    U, W, X0 = b.sets["U"], b.sets["W"], b.sets["X0"]
    model = balanced_reduction(s, 2, 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi))
    itf = balanced_interface(model, lqr_gain(s, 10.0))
    a = interface_ranges(model, itf, X0, U, W, steps=6)
    z = Box(np.zeros(7), np.zeros(7))
    c = interface_ranges(model, itf, X0, U, W, steps=6, V=z)
    for key in a:
        for i in (0, 1):
            assert np.allclose(a[key][i], c[key][i], atol=1e-12)


def test_reading_error_ranges_contain_simulated_runs():
    """Joint runs with random readings (the same reading used for the start and step 0, and
    independent ones) stay in the ranges of R-0083."""
    b, s = _plant()
    U, W, X0 = b.sets["U"], b.sets["W"], b.sets["X0"]
    V = Box(np.full(7, -0.1), np.full(7, 0.1))
    model = balanced_reduction(s, 2, 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi))
    K = lqr_gain(s, 10.0)
    itf = balanced_interface(model, K)
    N = 6
    rg = interface_ranges(model, itf, X0, U, W, steps=N, V=V)
    (elo, ehi), (glo, ghi) = rg["error"], rg["feedback"]
    rng = np.random.default_rng(3)
    red = model.system
    widened = False
    for t in range(400):
        x = rng.uniform(X0.lo, X0.hi)
        vs = np.where(rng.random(7) < 0.5, V.lo, V.hi)
        xh = model.pair(x + vs)
        for k in range(N + 1):
            err = s.C @ x - model.output(xh)
            assert np.all(err >= elo[k] - 1e-12) and np.all(err <= ehi[k] + 1e-12)
            v = vs if (k == 0 and t % 2 == 0) else np.where(rng.random(7) < 0.5, V.lo, V.hi)
            g = K @ (x + v - itf.P @ xh - itf.p0)
            assert np.all(g >= glo[k] - 1e-12) and np.all(g <= ghi[k] + 1e-12)
            if k == N:
                break
            uh = rng.uniform(U.lo, U.hi)
            u = itf.input(uh, xh, x + v)
            w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
            x = s.A @ x + s.B @ u + s.E @ w + s.c
            xh = red.A @ xh + red.B @ uh + red.c
        widened = True
    assert widened


def test_reading_error_costs_the_reduced_controller_and_stays_sound():
    b, s = _plant()
    U, W, X0 = b.sets["U"], b.sets["W"], b.sets["X0"]
    safe = b.spec.sets["safe_output"]
    V = Box(np.full(7, -0.1), np.full(7, 0.1))
    kw = dict(order=2, cells=(60, 60), inputs=8)
    exact = control_through_reduction_measured(s, X0, U, W, safe, 6, **kw)
    read = control_through_reduction_measured(s, X0, U, W, safe, 6, reading_error=V, **kw)
    assert "R-0083" in read.guarantee.results and read.guarantee.status == "new_unproven"
    pts = np.random.default_rng(0).uniform(X0.lo, X0.hi, (300, 7))
    ce, cr = exact.certified(pts), read.certified(pts)
    assert cr.sum() > 0 and cr.sum() < ce.sum()
    # a zero error box certifies the same states as the exact controller
    zero = control_through_reduction_measured(
        s, X0, U, W, safe, 6, reading_error=Box(np.zeros(7), np.zeros(7)), **kw
    )
    assert np.array_equal(zero.certified(pts), ce)


def test_several_inputs_number_of_points_is_a_product_grid():
    b = benchmarks.get("thermal_two_zone_read")
    s = b.system
    C = b.spec.sets["safe_output"]
    res = control_through_reduction_measured(
        s, b.sets["X0"], b.sets["U"], b.sets["W"], C, 5, order=1, cells=(50,), inputs=3,
        lqr_weight=0.1,
    )  # fmt: skip
    assert res.controller.inputs.shape == (9, 2)
    assert np.all(b.sets["U"].contains(res.controller.inputs))


@pytest.fixture(scope="module")
def thermal():
    b = benchmarks.get("thermal_two_zone_read")
    s = b.system
    C = b.spec.sets["safe_output"]
    u = np.linspace(-1, 1, 5)
    ins = np.stack([g.ravel() for g in np.meshgrid(u, u, indexing="ij")], axis=1)
    return b, s, C, ins


def test_grid_controllers_on_the_thermal_cell(thermal):
    b, s, C, ins = thermal
    V, W = b.sets["V"], b.sets["W"]
    r1 = reading_cell_horizon(s, C, V, W, C, 10, inputs=ins, cells=(22, 22))
    r2 = knowledge_horizon(
        s, C, V, W, C, 10, inputs=ins, reading_cells=(22, 22), knowledge_cells=(20, 20)
    )
    pts = np.random.default_rng(1).uniform(-1, 1, (200, 2))
    assert r1.certified(pts).mean() > 0.9 and r2.certified(pts).mean() > 0.9
    # a state outside X is never certified
    assert not r1.certified(np.array([[1.2, 0.0]]))[0]
    assert not r2.certified(np.array([[1.2, 0.0]]))[0]


@pytest.mark.parametrize("big", [0.8])
def test_too_large_an_error_certifies_nothing(thermal, big):
    """With an error of 0.8 no single input keeps every state that may be read in a cell
    inside the band at the first step (the start box spans opposite corners)."""
    b, s, C, ins = thermal
    V = Box([-big, -big], [big, big])
    r1 = reading_cell_horizon(s, C, V, b.sets["W"], C, 3, inputs=ins, cells=(18, 18))
    assert not r1.certified(np.array([[0.0, 0.0]]))[0]


def test_harness_runs_the_three_controllers_soundly():
    res = cmp.compare(
        ["thermal_two_zone_read", "bas7_control_read"],
        methods=[
            "ddma.measured.reading_cells.horizon",
            "ddma.knowledge.horizon",
            "ddma.reduced_control.bt.k2.measured",
        ],
    )
    by = {(r.benchmark, r.method): r for r in res.runs}
    for key in (
        ("thermal_two_zone_read", "ddma.measured.reading_cells.horizon"),
        ("thermal_two_zone_read", "ddma.knowledge.horizon"),
        ("bas7_control_read", "ddma.reduced_control.bt.k2.measured"),
        ("bas7_control_read", "ddma.measured.reading_cells.horizon"),
    ):
        r = by[key]
        assert r.status == "ok", (key, r.message)
        assert r.metrics["violation_rate"] == 0 and r.metrics["undefined_rate"] == 0
    assert (
        by[("thermal_two_zone_read", "ddma.knowledge.horizon")].metrics["certified_fraction"] > 0.9
    )
    assert (
        by[("bas7_control_read", "ddma.reduced_control.bt.k2.measured")].metrics[
            "certified_fraction"
        ]
        > 0
    )
    assert by[("bas7_control_read", "ddma.knowledge.horizon")].status == "not_applicable"


def test_states_outside_the_start_set_are_not_certified():
    """Independent review (2026-12-18): the ranges hold for x0 in X0 only, so a state outside
    X0 must not be certified even if its paired reduced state lands in a winning cell."""
    b, s = _plant()
    U, W, X0 = b.sets["U"], b.sets["W"], b.sets["X0"]
    safe = b.spec.sets["safe_output"]
    V = Box(np.full(7, -0.1), np.full(7, 0.1))
    for err in (None, V):
        res = control_through_reduction_measured(
            s, X0, U, W, safe, 6, order=2, cells=(60, 60), inputs=8, reading_error=err
        )
        c, r = 0.5 * (X0.lo + X0.hi), 0.5 * (X0.hi - X0.lo)
        far = np.random.default_rng(5).uniform(c - 30 * r, c + 30 * r, (3000, 7))
        out = ~np.all((far >= X0.lo) & (far <= X0.hi), axis=1)
        assert not res.certified(far[out]).any()
        assert res.as_abstraction().__class__.__name__ == ("tuple" if err is None else "NoRecord")
