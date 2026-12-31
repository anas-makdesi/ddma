"""Tests of ddma.core.controller.measurement (CR-6: controllers that read the state with an
error)."""

import numpy as np
import pytest

import ddma
from ddma.core import (
    Assumption,
    Box,
    BoxMeasurement,
    MeasuredController,
    build_measured_abstraction,
    cells_inside,
    cells_meeting,
    label_readings,
)
from ddma.core.bound.oracles import build_oracle_abstraction

X1 = Box([0.0], [10.0])
U1 = np.array([[-1.0], [0.0], [1.0]])


class Shift:
    """x+ = x + u + w, w in [-0.1, 0.1] (exact box image)."""

    name = "shift"
    sources = ()

    def box_image(self, lo, hi, u):
        return lo + u - 0.1, hi + u + 0.1

    def assumption(self):
        return Assumption(name="exact", statement="exact box image", certified=True)


def shift_step(x, u, rng):
    return x + u + rng.uniform(-0.1, 0.1, size=np.shape(x))


class Plane:
    """x1+ = x1 + u + 0.2 x2 w-free coupling; x2+ = x2 (a constant the controller may not
    read). Monotone increasing in both coordinates."""

    name = "plane"
    sources = ()

    def __init__(self, k=0.2):
        self.k = k

    def box_image(self, lo, hi, u):
        a = np.stack([lo[:, 0] + u[:, 0] + self.k * lo[:, 1], lo[:, 1]], 1)
        b = np.stack([hi[:, 0] + u[:, 0] + self.k * hi[:, 1], hi[:, 1]], 1)
        return a, b

    def assumption(self):
        return Assumption(name="exact", statement="exact box image", certified=True)


# ------------------------------------------------------------------ the measurement record


def test_box_measurement_forms_and_errors():
    m = BoxMeasurement(3, 0.5, measured=(2, 0))
    assert m.n_y == 2 and m.unmeasured == (1,)
    assert np.allclose(m.error_lo, [-0.5, -0.5]) and np.allclose(m.error_hi, [0.5, 0.5])
    m2 = BoxMeasurement(2, (0.1, 0.2))  # radii, not a pair (lo, hi)
    assert np.allclose(m2.error_lo, [-0.1, -0.2]) and np.allclose(m2.error_hi, [0.1, 0.2])
    m3 = BoxMeasurement(2, Box([-1.0, -2.0], [1.0, 2.0]))
    assert np.allclose(m3.error_hi, [1.0, 2.0])
    assert "not measured: x2" in m.describe()
    assert m.to_dict()["measured"] == [2, 0]
    with pytest.raises(ValueError):
        BoxMeasurement(2, -0.1)
    with pytest.raises(ValueError):
        BoxMeasurement(2, 0.1, measured=())
    with pytest.raises(ValueError):
        BoxMeasurement(2, 0.1, measured=(0, 0))
    with pytest.raises(ValueError):
        BoxMeasurement(2, 0.1, measured=(2,))
    with pytest.raises(ValueError):
        BoxMeasurement(2, np.inf)


def test_consistent_and_reading_boxes():
    m = BoxMeasurement(2, Box([-0.1], [0.3]), measured=(0,))
    X = Box([0.0, -5.0], [10.0, 5.0])
    xlo, xhi, ok = m.consistent_box([[2.0], [10.25], [20.0]], [[3.0], [11.0], [21.0]], X)
    # y = x1 + v, v in [-0.1, 0.3]  =>  x1 in [y_lo - 0.3, y_hi + 0.1]
    assert np.allclose(xlo[0], [1.7, -5.0]) and np.allclose(xhi[0], [3.1, 5.0])
    # [10.25, 11] - [-0.1, 0.3] = [9.95, 11.1]: meets X; [20, 21]: no state reads there
    assert ok.tolist() == [True, True, False]
    assert np.allclose(xlo[1], [9.95, -5.0]) and np.allclose(xhi[1], [10.0, 5.0])
    ylo, yhi = m.reading_box(np.array([[1.0, 0.0]]), np.array([[2.0, 1.0]]))
    assert np.allclose(ylo, [[0.9]]) and np.allclose(yhi, [[2.3]])
    R = m.reading_space(X)
    assert np.allclose(R.lo, [-0.1]) and np.allclose(R.hi, [10.3])
    rng = np.random.default_rng(0)
    y = m.read(np.full((500, 2), 4.0), rng)
    assert y.shape == (500, 1) and y.min() >= 3.9 and y.max() <= 4.3
    assert np.allclose(m.read([[4.0, 0.0]], error=[[0.2]]), [[4.2]])
    with pytest.raises(ValueError):
        m.read([[4.0, 0.0]], error=[[0.5]])


# ------------------------------------------------------------------ the abstraction


def test_zero_error_is_the_ordinary_grid_abstraction():
    m = BoxMeasurement(1, 0.0)
    a = build_measured_abstraction(Shift(), m, X1, U1, [50])
    b = build_oracle_abstraction(Shift(), X1, U1, [50])
    assert np.array_equal(a.enabled, b.enabled)
    on = a.enabled
    assert np.array_equal(a.first[on], b.first[on]) and np.array_equal(a.last[on], b.last[on])
    safe_a = cells_inside(a, [2.0], [8.0])
    safe_b = b.X.cell_boxes(np.arange(50))
    safe_b = (safe_b[0][:, 0] >= 2.0) & (safe_b[1][:, 0] <= 8.0)
    assert np.array_equal(safe_a, safe_b)
    assert np.array_equal(ddma.safety(a, safe_a).domain, ddma.safety(b, safe_b).domain)


def _winning_states(eps, cells=100):
    m = BoxMeasurement(1, eps)
    a = build_measured_abstraction(Shift(), m, X1, U1, [cells])
    c = ddma.safety(a, cells_inside(a, [2.0], [8.0]))
    return a, c


def test_winning_set_shrinks_with_the_error_and_vanishes():
    sizes = []
    for eps in (0.0, 0.1, 0.3, 0.6):
        a, c = _winning_states(eps)
        lo, hi = a.X.cell_boxes(np.flatnonzero(c.domain))
        sizes.append(0.0 if lo.size == 0 else hi.max() - lo.min())
    assert sizes[0] > sizes[1] > sizes[2] > 0
    # error 1: a reading cell's states span about 2.1 m, its next readings about 4.3 m,
    # more than the 3.84 m of readings that are surely inside [2, 8]
    assert not _winning_states(1.0)[1].domain.any()


def test_feedback_refinement_condition_on_samples():
    """Every successor of every state that may be read in a cell, read with any error, falls
    in a successor cell of the pair (condition (ii) of Def. V.2 for Q-hat)."""
    rng = np.random.default_rng(3)
    m = BoxMeasurement(1, 0.3)
    a = build_measured_abstraction(Shift(), m, X1, U1, [40])
    wit = a.relation.witness
    checked = 0
    for _ in range(400):
        q = int(rng.integers(a.X.n_cells))
        p = int(rng.integers(len(U1)))
        if not a.enabled[q, p]:
            continue
        lo, hi = a.X.cell_boxes(np.array([q]))
        xlo, xhi, ok = m.consistent_box(lo, hi, X1)
        assert ok[0]
        x = rng.uniform(xlo[0], xhi[0])
        assert wit.contains(x, q)
        x2 = shift_step(x, U1[p], rng)
        assert X1.lo[0] <= x2[0] <= X1.hi[0]
        y2 = m.read(x2[None], rng)[0]
        assert wit.reading_cell(y2) in set(a.successor_cells(q, p).tolist())
        checked += 1
    assert checked > 100


def test_closed_loop_stays_safe_with_any_errors():
    a, c = _winning_states(0.3)
    mc = MeasuredController(c)
    rng = np.random.default_rng(7)
    for start in (4.0, 5.0, 6.0):
        if not mc.in_domain(start):  # readings near the start
            continue
        for pick in ("first", "random"):
            x = np.array([start])
            for _ in range(300):
                y = mc.measurement.read(x[None], rng)[0]
                assert mc.in_domain(y)
                u = mc(y, pick=pick, rng=rng)
                x = shift_step(x, u, rng)
                assert 2.0 <= x[0] <= 8.0
    xs, ys, us = mc.closed_loop([5.0], lambda x, u: shift_step(x, u, rng), 50, rng)
    assert xs.shape == (51, 1) and ys.shape == (50, 1) and us.shape == (50, 1)


def test_unmeasured_coordinate_takes_its_whole_range():
    X = Box([0.0, 0.0], [10.0, 1.0])
    full = BoxMeasurement(2, [0.1, 0.01])
    part = BoxMeasurement(2, [0.1], measured=(0,))
    a = build_measured_abstraction(Plane(0.2), full, X, U1, [40, 10])
    b = build_measured_abstraction(Plane(0.2), part, X, U1, [40])
    assert b.X.n_cells == 40
    ca = ddma.safety(a, cells_inside(a, Box([2.0, 0.0], [8.0, 1.0])))
    cb = ddma.safety(b, cells_inside(b, Box([2.0, 0.0], [8.0, 1.0])))
    assert ca.domain.any() and cb.domain.any()
    # reading x1 only: the drift 0.2 x2 is unknown in [0, 0.2] at every step
    lo, hi = b.X.cell_boxes(np.arange(40))
    xlo, xhi, ok = part.consistent_box(lo, hi, X)
    assert np.allclose(xlo[ok, 1], 0.0) and np.allclose(xhi[ok, 1], 1.0)
    # a drift too large for any input: nothing is winning without reading x2
    c = build_measured_abstraction(Plane(1.5), part, X, U1, [40])
    assert not ddma.safety(c, cells_inside(c, Box([2.0, 0.0], [8.0, 1.0]))).domain.any()


def test_labels():
    a, _ = _winning_states(0.3, cells=50)
    inside = cells_inside(a, Box([2.0], [8.0]))
    assert np.array_equal(inside, cells_inside(a, [2.0], [8.0]))
    meeting = cells_meeting(a, [2.0], [8.0])
    assert np.all(meeting[inside])
    lab = label_readings(a, {"safe": Box([2.0], [8.0])})
    assert np.array_equal(lab.mask("safe"), inside)
    assert np.array_equal(lab.mask("!safe"), ~meeting)
    with pytest.raises(KeyError):
        label_readings(a, {"safe": Box([2.0], [8.0])}, names=("other",))


def test_record_and_guarantee():
    a, c = _winning_states(0.3)
    assert a.relation.kind == "feedback_refinement"
    assert a.relation.witness.to_dict()["measurement"]["error_hi"] == [0.3]
    g = a.guarantee
    assert g.status == "published"
    keys = {s.key for s in g.sources}
    assert "reissig2017feedback" in keys and "R-0075" in g.results
    assert len(g.sources) == len(set(g.sources))
    assert np.array_equal(a.cells_inside([2.0], [8.0]), cells_inside(a, [2.0], [8.0]))
    with pytest.raises(TypeError):
        a.cell_of([[5.0]])
    rec = a.as_abstraction()
    assert rec.method.parameters["measurement"]["error_lo"] == [-0.3]
    assert np.allclose(rec.concrete.state_space.lo, X1.lo)
    with pytest.raises(ValueError):
        a.as_abstraction(ddma.core.UnknownSystem(Box([0.0], [5.0]), Box([-1.0], [1.0])))
    gc = MeasuredController(c).guarantee
    assert (
        gc.claim.specification == "safety" and gc.status == "published" and "R-0075" in gc.results
    )


def test_controller_errors():
    a, c = _winning_states(0.3)
    mc = MeasuredController(c)
    with pytest.raises(ValueError):
        mc(0.0)  # reading cell outside the winning set
    with pytest.raises(ValueError):
        mc.cell([100.0])
    b = build_oracle_abstraction(Shift(), X1, U1, [20])
    with pytest.raises(TypeError):
        MeasuredController(ddma.safety(b, np.ones(20, bool)))
    with pytest.raises(ValueError):
        build_measured_abstraction(Shift(), BoxMeasurement(2, 0.1), X1, U1, [10])

    class WithFacts:
        abstraction, value, progress = a, None, ("fact",)

    with pytest.raises(ValueError):
        MeasuredController(WithFacts())


def test_reach_avoid_controller_stops_in_target():
    m = BoxMeasurement(1, 0.2)
    a = build_measured_abstraction(Shift(), m, X1, U1, [100])
    target = cells_inside(a, [6.0], [9.0])
    c = ddma.reach_avoid(a, target)
    mc = MeasuredController(c)  # target taken from the controller's values
    assert np.array_equal(mc.target, target & c.domain) or np.array_equal(mc.target, target)
    rng = np.random.default_rng(2)
    xs, ys, us = mc.closed_loop([2.0], lambda x, u: shift_step(x, u, rng), 100, rng)
    assert mc.knows_reached(ys[-1]) and 6.0 <= xs[-1][0] <= 9.0
    assert len(us) == len(ys) - 1


def test_liu_ozay_reproduction_threshold():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent.parent / "reproductions" / "nahs2016_liu.py"
    spec = importlib.util.spec_from_file_location("nahs2016_liu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.solve(0.2)[1].any()
    assert not mod.solve(0.25)[1].any()
