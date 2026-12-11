"""Control through a reduced model with a measuring interface (ddma.methods.reduced_control, R-0038)
and the measured reference (R-0038, Proposition 4 (b))."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import benchmarks  # noqa: E402
from ddma.core import Box  # noqa: E402
from ddma.methods.reduced_control import (  # noqa: E402
    Interface,
    MeasuredPlan,
    balanced_interface,
    balanced_reduction,
    control_through_reduction,
    control_through_reduction_measured,
    error_range,
    interface_ranges,
    lqr_gain,
    restrict_to_input_margin,
)


@pytest.fixture(scope="module")
def bas():
    return benchmarks.get("bas7_control")


def _joint_runs(model, itf, X0, U_hat, W, steps, n, rng):
    """(y - y_hat, K e, x_hat) along n joint runs of R-0038 with random vertex abstract inputs,
    disturbances and initial states."""
    plant = model.plant
    p, m, r = plant.C.shape[0], plant.B.shape[1], model.order
    ey, ek, xr_all = (np.zeros((n, steps + 1, d)) for d in (p, m, r))
    for i in range(n):
        x = np.where(rng.random(X0.lo.size) < 0.5, X0.lo, X0.hi)
        xr = model.pair(x)
        for k in range(steps + 1):
            ey[i, k] = plant.C @ x - model.output(xr)
            ek[i, k] = itf.K @ itf.error(x, xr)
            xr_all[i, k] = xr
            uh = np.where(rng.random(U_hat.lo.size) < 0.5, U_hat.lo, U_hat.hi)
            w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
            u = itf.input(uh, xr, x)
            x = plant.A @ x + plant.B @ u + plant.E @ w + plant.c
            xr = model.step(xr, uh)
    return ey, ek, xr_all


@pytest.mark.parametrize("weight", [0.0, 100.0])
def test_interface_ranges_contain_runs(bas, weight):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    model = balanced_reduction(s, 3, [18.5], 0.5 * (W.lo + W.hi))
    K = lqr_gain(s, weight) if weight else np.zeros((1, 7))
    rng = np.random.default_rng(3)
    Q = 0.1 * rng.standard_normal((1, 3))  # any Q: no matching condition needed
    itf = balanced_interface(model, K, Q)
    rg = interface_ranges(model, itf, X0, U, W, steps=8)
    ey, ek, xr = _joint_runs(model, itf, X0, U, W, 8, 200, rng)
    for (lo, hi), runs in ((rg["error"], ey), (rg["feedback"], ek), (rg["reduced"], xr)):
        assert np.all(runs >= lo - 1e-12) and np.all(runs <= hi + 1e-12)
        assert np.all(lo <= hi)


def test_ranges_attained_on_small_system():
    """The ranges are exact (R-0038, Proposition 3): the bound is reached by the vertex run that
    follows the signs of the coefficients; checked by enumerating all vertex runs."""
    from itertools import product

    from ddma.core import DiscreteTime, LinearSystem
    from ddma.methods.reduced_control import ReducedModel

    A = np.array([[0.8, 0.1], [0.0, 0.5]])
    B = np.array([[1.0], [0.5]])
    E = np.array([[0.2], [0.0]])
    C = np.array([[1.0, 1.0]])
    box = Box(np.full(2, -np.inf), np.full(2, np.inf))
    plant = LinearSystem(A=A, B=B, E=E, C=C, state_space=box, input_space=Box([-1], [1]),
                         time=DiscreteTime(period=1.0))  # fmt: skip
    red = LinearSystem(A=np.array([[0.8]]), B=np.array([[1.2]]), C=np.array([[1.0]]),
                       state_space=Box([-np.inf], [np.inf]), input_space=Box([-1], [1]),
                       time=DiscreteTime(period=1.0))  # fmt: skip
    model = ReducedModel(plant, red, np.array([[1.0, 1.0]]), np.zeros(1), np.zeros(1), 1)
    itf = Interface(np.array([[-0.3, -0.1]]), np.array([[0.2]]), np.eye(1),
                    np.array([[1.0], [0.0]]), np.zeros(2))  # fmt: skip
    X0, U, W = Box([-1, -1], [1, 1]), Box([-1], [1]), Box([-1], [1])
    steps = 3
    rg = interface_ranges(model, itf, X0, U, W, steps=steps)
    vals_y, vals_k = [], []
    for x0 in product(*zip(X0.lo, X0.hi)):
        for us in product([-1.0, 1.0], repeat=steps):
            for ws in product([-1.0, 1.0], repeat=steps):
                x, xr = np.array(x0), model.pair(np.array(x0))
                for k in range(steps):
                    u = itf.input([us[k]], xr, x)
                    x = A @ x + B @ u + E @ [ws[k]]
                    xr = model.step(xr, [us[k]])
                vals_y.append((C @ x - model.output(xr))[0])
                vals_k.append((itf.K @ itf.error(x, xr))[0])
    (ylo, yhi), (klo, khi) = rg["error"], rg["feedback"]
    assert np.isclose(min(vals_y), ylo[steps, 0], atol=1e-9)
    assert np.isclose(max(vals_y), yhi[steps, 0], atol=1e-9)
    assert np.isclose(min(vals_k), klo[steps, 0], atol=1e-9)
    assert np.isclose(max(vals_k), khi[steps, 0], atol=1e-9)


def test_zero_gain_is_r0036(bas):
    """R-0038, Proposition 4 (a): with K = 0, Q = 0 the error range is R-0036's and the
    certified set is the same."""
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    model = balanced_reduction(s, 2, [18.5], 0.5 * (W.lo + W.hi))
    itf = balanced_interface(model, np.zeros((1, 7)))
    rg = interface_ranges(model, itf, X0, U, W, steps=6)
    lo, hi = error_range(model, X0, U, W, steps=6)
    assert np.allclose(rg["error"][0], lo, atol=1e-6) and np.allclose(rg["error"][1], hi, atol=1e-6)
    assert np.all(rg["feedback"][0] <= 0) and np.all(rg["feedback"][1] >= 0)
    assert np.max(np.abs(rg["feedback"])) < 1e-9
    pts = np.linspace(15, 22, 8)[:, None]
    kw = dict(order=2, cells=(30, 30), inputs=pts)
    a = control_through_reduction(s, X0, U, W, safe, 6, **kw)
    b = control_through_reduction_measured(s, X0, U, W, safe, 6, K=np.zeros((1, 7)), **kw)
    test = np.random.default_rng(0).uniform(X0.lo, X0.hi, (300, 7))
    assert np.array_equal(a.certified(test), b.certified(test))


def test_input_margin_restriction():
    """Condition (E): a pair stays enabled only if u_p + Q[c_q] + [g-, g+] lies in U."""

    class _Grid:
        n_cells = 2
        shape = (2,)

        def cell_boxes(self, idx):
            return np.array([[0.0], [1.0]])[idx], np.array([[1.0], [2.0]])[idx]

    class _Abs:
        X = _Grid()
        enabled = np.ones((2, 3), bool)

    itf = Interface(np.zeros((1, 1)), np.array([[1.0]]), np.eye(1), np.eye(1), np.zeros(1))
    inputs = np.array([[-1.0], [0.0], [1.0]])
    a = _Abs()
    ok = restrict_to_input_margin(a, itf, inputs, Box([-1.5], [2.5]), [[-0.2]], [[0.1]])
    # cell 0: Q x in [0, 1], cell 1: [1, 2], plus [-0.2, 0.1]; U = [-1.5, 2.5]: only
    # input 1 in cell 1 can reach 3.1
    assert ok.tolist() == [[True, True, True], [True, True, False]]
    assert np.array_equal(a.enabled, ok)


def test_measured_controller_closed_loop(bas):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    res = control_through_reduction_measured(
        s, X0, U, W, safe, 6, order=3, cells=(20, 20, 20), inputs=np.linspace(15, 22, 8)[:, None],
    )  # fmt: skip
    ctrl = res.controller
    assert ctrl.measures_plant and res.guarantee.results == ("R-0038",)
    rng = np.random.default_rng(5)
    pts = rng.uniform(X0.lo, X0.hi, (400, 7))
    cert = res.certified(pts)
    assert cert.any()
    for x0 in pts[cert][:40]:
        mem, x = ctrl.start(x0), x0.copy()
        for _ in range(6):
            u, p = ctrl.choose(x, mem, pick="random", rng=rng)
            assert u is not None and U.lo[0] <= u[0] <= U.hi[0]
            w = np.where(rng.random(6) < 0.5, W.lo, W.hi)
            x = s.A @ x + s.B @ u + s.E @ w + s.c
            mem = ctrl.update(mem, p, x)
            assert safe.lo[0] <= (s.C @ x)[0] <= safe.hi[0]
    assert ctrl.choose(pts[0], None) == (None, None)
    # abstract input points lie in U (the ranges are computed for U)
    assert np.all(U.contains(ctrl.inputs))


def test_measured_plan(bas):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    K = lqr_gain(s, 100.0)
    assert np.all(np.abs(np.linalg.eigvals(s.A + s.B @ K)) < 1)
    plan = MeasuredPlan(s, U, W, safe, 6, K)
    assert plan.measures_plant
    rng = np.random.default_rng(6)
    pts = rng.uniform(X0.lo, X0.hi, (30, 7))
    assert plan.certified(pts).all()
    for x0 in pts[:10]:
        mem, x = plan.start(x0), x0.copy()
        for _ in range(6):
            u, k = plan.choose(x, mem)
            assert U.lo[0] <= u[0] <= U.hi[0]
            w = np.where(rng.random(6) < 0.5, W.lo, W.hi)
            x = s.A @ x + s.B @ u + s.E @ w + s.c
            mem = plan.update(mem, k, x)
            assert safe.lo[0] <= (s.C @ x)[0] <= safe.hi[0]
    assert plan.choose(x, mem) == (None, None)
    # K = 0: no measurement, and the plan leaves no input margin
    p0 = MeasuredPlan(s, U, W, safe, 6, np.zeros((1, 7)))
    assert not p0.measures_plant and np.max(p0.ru) < 1e-9


def test_open_loop_reference_accepts_borderline_plans():
    """24 steps (6 h) of bas7_control (+-1 std): plans that the LP solver returns a hair outside
    a constraint used to be rejected (2026-12-08); the tightened solve certifies them."""
    b = benchmarks.get("bas7_control")
    s = b.system
    plan = MeasuredPlan(s, b.sets["U"], b.sets["W"], b.spec.sets["safe_output"], 24,
                        np.zeros((1, 7)))  # fmt: skip
    pts = np.random.default_rng(1).uniform(b.sets["X0"].lo, b.sets["X0"].hi, (60, 7))
    assert plan.certified(pts).all()


def test_harness_long_entry():
    """On the 12-hour, +-3 std entry no input plan fixed at the start works, feedback does."""
    from ddma import comparison as cmp

    r = cmp.compare(
        benchmarks=["bas7_control_12h_3std"],
        methods=["ddma.reduced_control.open_loop_exact", "ddma.reduced_control.measured_plan"],
        raise_errors=True,
    )
    by = {x.method: x.metrics for x in r.runs}
    assert by["ddma.reduced_control.open_loop_exact"]["certified_fraction"] == 0.0
    assert by["ddma.reduced_control.measured_plan"]["certified_fraction"] >= 0.99
    assert by["ddma.reduced_control.measured_plan"]["violation_rate"] == 0.0
