"""Batched safe-input check of the comparison (``safe_inputs`` and ``certified_inputs``):
every batched answer equals the one-state-at-a-time answer, row by row."""

import numpy as np
import pytest

from ddma import benchmarks as bm
from ddma import comparison as cmp
from ddma.comparison._builtin import inputs_one_by_one
from ddma.comparison._core import Context, _run_method
from ddma.core import Box


class _OneByOne:
    """The same result without its batched capability."""

    def __init__(self, res):
        self.res = res

    def safe_input(self, x):
        return self.res.safe_input(x)


def _same_as_one_by_one(res, xs, U, n_u):
    """``safe_inputs`` and ``certified_inputs`` agree with ``safe_input`` row by row."""
    u, has = res.safe_inputs(xs)
    v, h = inputs_one_by_one(res.safe_input, xs)
    if v.shape[1] and h.any():
        h = h & ~np.isnan(v).any(axis=1)  # NaN-row results: NaN means no input
    np.testing.assert_array_equal(np.asarray(has, bool), h)
    if h.any():
        np.testing.assert_array_equal(np.asarray(u, float).reshape(len(xs), -1)[h], v[h])
    a, ok_a = cmp.certified_inputs(res, xs, U, n_u)
    b, ok_b = cmp.certified_inputs(_OneByOne(res), xs, U, n_u)
    np.testing.assert_array_equal(ok_a, ok_b)
    np.testing.assert_array_equal(a[ok_a], b[ok_b])
    return int(h.sum())


def _points(b, rng, n=1500):
    """Points of the entry's X (its data box where X is unbounded), a bit beyond it."""
    X = b.sets["X"]
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    D = b.sets.get("X_data", X)
    lo = np.where(np.isfinite(lo), lo, D.lo)
    hi = np.where(np.isfinite(hi), hi, D.hi)
    pad = 0.05 * (hi - lo)
    return rng.uniform(lo - pad, hi + pad, (n, len(lo)))


@pytest.mark.parametrize(
    "method, entry",
    [
        ("ddma.symbolic.bounded_derivatives", "lotka_volterra_2d_euler"),  # CellSet
        ("ddma.symbolic.monotone", "acc2d_l4dc"),  # CellSet
        ("ddma.switched_symbolic.safety", "dcdc_boost"),  # NaN rows, modes
    ],
)
def test_batched_inputs_equal_one_by_one(method, entry):
    b = bm.get(entry)
    ctx = Context(b, cmp.default_budget(entry, "quick"))
    run, out = _run_method(cmp.get_method(method), ctx, True)
    assert run.status == "ok", run.message
    res = out.result
    assert isinstance(res, cmp.BatchController)
    rng = np.random.default_rng(0)
    xs = _points(ctx.benchmark, rng)
    xs = np.vstack([xs, xs[np.asarray(res.contains(xs), bool)]])  # more rows with inputs
    n_u = ctx.benchmark.system.n_u
    assert _same_as_one_by_one(res, xs, ctx.benchmark.sets["U"], n_u) > 0


def test_wrapped_reach_controllers():
    from ddma.comparison._builtin import CellSet
    from ddma.comparison._reach_growth import GridReachController
    from ddma.comparison._reach_methods import FlowBoundController

    b = bm.get("lotka_volterra_2d_euler")
    ctx = Context(b, cmp.default_budget(b.id, "quick"))
    _, out = _run_method(cmp.get_method("ddma.symbolic.bounded_derivatives"), ctx, True)
    ctrl = out.result.controller
    xs = _points(ctx.benchmark, np.random.default_rng(4))
    U, n_u = ctx.benchmark.sets["U"], ctx.benchmark.system.n_u
    for wrapped in (FlowBoundController(ctrl), GridReachController(ctrl, None)):
        assert _same_as_one_by_one(CellSet(wrapped), xs, U, n_u) > 0


def test_linear_and_incremental_controllers():
    from ddma.methods.incremental_stability import (
        build_symbolic_model,
        incremental_certificate,
        safety_controller,
    )
    from ddma.methods.linear_symbolic import build_linear_symbolic_model, linear_safety_controller

    # the thermal entry of test_linear_symbolic
    A = np.array([[0.85, -0.25], [0.05, 0.60]])
    box = Box([-1.0, -1.0], [1.0, 1.0])
    m = build_linear_symbolic_model(
        A, np.diag([0.15, 0.10]), 0.1 * np.eye(2), box, Box([-0.4, -0.4], [0.4, 0.4]), box,
        eta_x=0.08, eta_u=0.04, scale="perron",
    )  # fmt: skip
    rng = np.random.default_rng(2)
    xs = rng.uniform(-1.1, 1.1, (400, 2))
    assert _same_as_one_by_one(linear_safety_controller(m, box), xs, box, 2) > 0

    # the contracting map of test_incremental_stability
    A = np.array([[0.5, 0.2], [-0.1, 0.4]])
    B = np.array([[0.3], [0.1]])

    def F(X, u):
        X = np.atleast_2d(X)
        return X @ A.T + 0.2 * np.sin(X) + np.atleast_1d(u) @ B.T

    region = Box([-2, -2], [2, 2])
    c = incremental_certificate(A - 0.2 * np.eye(2), A + 0.2 * np.eye(2), B, B,
                                time="discrete", region=region)  # fmt: skip
    W = Box([-0.02, -0.02], [0.02, 0.02])
    sm = build_symbolic_model(F, c, np.linspace(-1, 1, 5)[:, None], region, eta=0.03,
                              disturbance=W)  # fmt: skip
    ctrl = safety_controller(sm, Box([-1.5, -1.5], [1.5, 1.5]))
    xs = rng.uniform(-1.6, 1.6, (400, 2))
    assert _same_as_one_by_one(ctrl, xs, Box([-1], [1]), 1) > 0


def test_lower_closure_and_stored_grid():
    from ddma.comparison._builtin import CellSet, LowerClosure

    b = bm.get("acc2d_l4dc")
    ctx = Context(b, cmp.default_budget(b.id, "quick"))
    _, out = _run_method(cmp.get_method("ddma.symbolic.monotone"), ctx, True)
    inner = out.result
    assert isinstance(inner, CellSet)
    X = inner.X
    q = np.flatnonzero(inner.controller.domain)
    lc = LowerClosure(inner, X.cell_boxes(q), np.ones(X.ndim))
    rng = np.random.default_rng(3)
    xs = _points(ctx.benchmark, rng)
    U, n_u = ctx.benchmark.sets["U"], ctx.benchmark.system.n_u
    assert _same_as_one_by_one(lc, xs, U, n_u) > 0
    # inner set without the batched capability: the closure asks it row by row
    lc1 = LowerClosure(_Wrapped(inner), X.cell_boxes(q), np.ones(X.ndim))
    assert _same_as_one_by_one(lc1, xs, U, n_u) > 0
    # the store's rebuilt grid
    from ddma.comparison import _store

    codec = _store.codecs()["grid_cells"]
    g = codec.decode(*codec.encode(inner, "set"))
    assert _same_as_one_by_one(g, xs, U, n_u) > 0


class _Wrapped:
    def __init__(self, inner):
        self.inner = inner

    def contains(self, x):
        return self.inner.contains(x)

    def safe_input(self, x):
        return self.inner.safe_input(x)


def test_certified_inputs_fallback_and_input_set():
    class Half:
        """Input 2 x_0 where x_0 > 0, none elsewhere."""

        def safe_input(self, x):
            return None if x[0] <= 0 else np.array([2 * x[0]])

    xs = np.array([[-1.0, 0], [0.2, 0], [0.7, 0], [0.4, 1]])
    u, ok = cmp.certified_inputs(Half(), xs, Box([0], [1]), 1)
    np.testing.assert_array_equal(ok, [False, True, False, True])  # 1.4 is outside U
    np.testing.assert_array_equal(u[ok, 0], [0.4, 0.8])
    u, ok = cmp.certified_inputs(Half(), xs[:0], Box([0], [1]), 1)
    assert u.shape == (0, 1) and ok.shape == (0,)

    class Batched(Half):
        def safe_inputs(self, x):
            return inputs_one_by_one(self.safe_input, x)

    v, ok2 = cmp.certified_inputs(Batched(), xs, Box([0], [1]), 1)
    np.testing.assert_array_equal(ok2, [False, True, False, True])
    np.testing.assert_array_equal(v[ok2], [[0.4], [0.8]])
    v, ok3 = cmp.certified_inputs(Batched(), xs[:1], Box([0], [1]), 1)  # no row has one
    assert v.shape == (1, 1) and not ok3.any()


def test_wrapper_without_batched_controller_falls_back():
    from ddma.comparison._builtin import CellSet
    from ddma.comparison._reach_methods import FlowBoundController

    b = bm.get("lotka_volterra_2d_euler")
    ctx = Context(b, cmp.default_budget(b.id, "quick"))
    _, out = _run_method(cmp.get_method("ddma.symbolic.bounded_derivatives"), ctx, True)
    ctrl = out.result.controller

    class Plain:  # a controller with __call__ only
        abstraction, domain, allowed, value = ctrl.abstraction, ctrl.domain, None, None

        def __call__(self, x):
            return ctrl(x)

    xs = _points(ctx.benchmark, np.random.default_rng(5), n=500)
    U, n_u = ctx.benchmark.sets["U"], ctx.benchmark.system.n_u
    assert _same_as_one_by_one(CellSet(FlowBoundController(Plain())), xs, U, n_u) > 0


def test_fallback_takes_the_width_of_the_answers():
    class Mode:
        def safe_input(self, x):
            return np.array([1.0])

    u, ok = cmp.certified_inputs(Mode(), np.zeros((3, 2)), Box([0], [2]), 2)
    assert u.shape == (3, 1) and ok.all()
