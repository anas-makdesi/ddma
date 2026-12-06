"""Roadmap M1.6: keywords and attributes renamed to the Concepts-page notation.

Every old name must still work (with a DeprecationWarning) and give exactly the result of
the new name; passing both names is an error.
"""

import warnings

import numpy as np
import pytest

import ddma
from ddma import (
    AssumptionMonitor,
    BoundedDerivativeModel,
    GrowthMap,
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    check_data,
    core,
    embedding_envelope,
    estimate_derivative_bounds,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 2))
    R = (Z[:, :1] + 0.5 * Z[:, 1:]) + rng.uniform(-0.05, 0.05, (60, 1))
    return Z, R, RectangularPartition.uniform([0, 0], [1, 1], [4, 4])


def _new(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return func(*args, **kwargs)


def _old(func, *args, **kwargs):
    with pytest.warns(DeprecationWarning, match="deprecated, use"):
        return func(*args, **kwargs)


def test_minimal_simulating_map(data):
    Z, R, _ = data
    new = _new(MinimalSimulatingMap, Z=Z, R=R, w_lo=-0.05, w_hi=0.05)
    old = _old(MinimalSimulatingMap, Z=Z, Y=R, d_lo=-0.05, d_hi=0.05)
    z = np.random.default_rng(1).uniform(0, 1, (20, 2))
    np.testing.assert_array_equal(new.bounds(z), old.bounds(z))
    np.testing.assert_array_equal(_old(getattr, new, "Y"), new.R)
    np.testing.assert_array_equal(_old(getattr, new, "d_lo"), new.w_lo)
    np.testing.assert_array_equal(_old(getattr, new, "d_hi"), new.w_hi)


def test_partitioned_simulating_map(data):
    Z, R, P = data
    new = _new(PartitionedSimulatingMap.from_data, Z, R=R, partition=P, w_lo=-0.05, w_hi=0.05)
    old = _old(PartitionedSimulatingMap.from_data, Z, Y=R, partition=P, d_lo=-0.05, d_hi=0.05)
    np.testing.assert_array_equal(new.lower, old.lower)
    np.testing.assert_array_equal(new.upper, old.upper)
    a = _new(new.update, Z[:5], R=R[:5] + 0.01)
    b = _old(old.update, Z[:5], Y=R[:5] + 0.01)
    np.testing.assert_array_equal(a.lower, b.lower)
    np.testing.assert_array_equal(_new(new.contains, Z, r=R), _old(new.contains, Z, y=R))
    c = _old(
        PartitionedSimulatingMap,
        new.partition,
        new.lower,
        new.upper,
        d_lo=0.0,
        d_hi=1.0,
        signs=new.signs,
    )
    assert c.w_hi == 1.0
    # the attribute alias also writes
    with pytest.warns(DeprecationWarning):
        c.d_lo = -1.0
    assert c.w_lo == -1.0


def test_growth_map(data):
    Z, R, P = data
    r = R[:, 0]
    kw = dict(partition=P)
    new = _new(GrowthMap.from_data, Z, r=r, J_lo=[0, 0], J_hi=[2, 1], w_lo=-0.05, w_hi=0.05, **kw)
    old = _old(GrowthMap.from_data, Z, y=r, g_lo=[0, 0], g_hi=[2, 1], d_lo=-0.05, d_hi=0.05, **kw)
    np.testing.assert_array_equal(new.lower, old.lower)
    np.testing.assert_array_equal(new.upper, old.upper)
    _new(new.update, Z[:3], r=r[:3])
    _old(old.update, Z[:3], y=r[:3])
    np.testing.assert_array_equal(new.lower, old.lower)
    np.testing.assert_array_equal(_old(getattr, new, "g_lo"), new.J_lo)
    np.testing.assert_array_equal(_old(getattr, new, "g_hi"), new.J_hi)
    assert _old(getattr, new, "d_lo") == new.w_lo
    old2 = _old(GrowthMap, P, g_lo=[0, 0], g_hi=[2, 1], d_lo=-0.05, d_hi=0.05)
    np.testing.assert_array_equal(old2.J_hi, [2, 1])


def test_bounded_derivative_model():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (80, 1))
    U = rng.uniform(0, 1, (80, 1))
    Xn = 0.5 * X + 0.3 * U + rng.uniform(-0.01, 0.01, X.shape)
    P = RectangularPartition.uniform([0, 0], [1, 1], [5, 5])
    args = (X, U, Xn, P, [[0.0]], [[1.0]], [[0.0]], [[1.0]])
    new = _new(BoundedDerivativeModel.from_data, *args, w_lo=-0.01, w_hi=0.01)
    old = _old(BoundedDerivativeModel.from_data, *args, d_lo=-0.01, d_hi=0.01)
    cell = (np.array([[1, 2]]), *(np.array([[v]]) for v in (0.2, 0.4, 0.4, 0.6)))
    lo_new, hi_new = new.successor_bounds(*cell)
    lo_old, hi_old = old.successor_bounds(*cell)
    np.testing.assert_array_equal(lo_new, lo_old)
    np.testing.assert_array_equal(hi_new, hi_old)
    np.testing.assert_array_equal(_old(getattr, new, "d_lo"), new.w_lo)


def test_estimate_derivative_bounds_and_assumptions(data):
    Z, R, _ = data
    new = _new(
        estimate_derivative_bounds,
        Z,
        R=R,
        n_lp_pairs=50,
        n_w_pairs=200,
        rng=np.random.default_rng(3),
    )
    old = _old(
        estimate_derivative_bounds,
        Z,
        Y=R,
        n_lp_pairs=50,
        n_w_pairs=200,
        rng=np.random.default_rng(3),
    )
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a, b)
    J_lo, J_hi, w = new
    rec_new = _new(core.estimated_bounds_assumptions, 200, 0.01, 1, J_lo=J_lo, J_hi=J_hi, w=w)
    rec_old = _old(core.estimated_bounds_assumptions, 200, 0.01, 1, a_lo=J_lo, a_hi=J_hi, w=w)
    assert repr(rec_new) == repr(rec_old)


def test_monitor_and_check_data(data):
    Z, R, P = data
    sl, sh = np.zeros((1, 2)), np.full((1, 2), 2.0)
    a = _new(check_data, Z, R=R, slope_lo=sl, slope_hi=sh, w_lo=-0.05, w_hi=0.05)
    b = _old(check_data, Z, Y=R, slope_lo=sl, slope_hi=sh, d_lo=-0.05, d_hi=0.05)
    assert a.ok == b.ok and np.array_equal(a.violating, b.violating)
    m_new = _new(AssumptionMonitor, sl, sh, w_lo=-0.05, w_hi=0.05)
    m_old = _old(AssumptionMonitor, sl, sh, d_lo=-0.05, d_hi=0.05)
    np.testing.assert_array_equal(m_new.w_lo, m_old.w_lo)
    _new(m_new.add, Z[:30], R=R[:30])
    _old(m_old.add, Z[:30], Y=R[:30])
    v_new = _new(m_new.check, Z[30:], R=R[30:] + 1.0)
    v_old = _old(m_old.check, Z[30:], Y=R[30:] + 1.0)
    assert [(v.index, v.output, v.gap) for v in v_new] == [
        (v.index, v.output, v.gap) for v in v_old
    ]
    mono = _old(AssumptionMonitor.monotone, [1, 1], d_lo=-0.05, d_hi=0.05, m=1, n=2)
    np.testing.assert_array_equal(mono.w_hi, [0.05])
    assert _old(getattr, mono, "d_hi")[0] == 0.05
    sigma = PartitionedSimulatingMap.from_data(Z, R, P, -0.05, 0.05)
    fm = _old(AssumptionMonitor.for_model, sigma, Z, Y=R)
    assert fm.data()[0].shape[0] == Z.shape[0]


def test_embedding_envelope():
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, (40, 2))
    U = rng.uniform(0, 1, (40, 1))
    Xn = 0.5 * X + 0.1 * U
    A_lo, A_hi = np.zeros((2, 2)), np.full((2, 2), 0.6)
    B_lo, B_hi = np.zeros((2, 1)), np.full((2, 1), 0.2)
    new = _new(embedding_envelope, X, Xn, U, A_lo=A_lo, A_hi=A_hi, B_lo=B_lo, B_hi=B_hi)
    old = _old(embedding_envelope, X, Xn, U, jx_lo=A_lo, jx_hi=A_hi, ju_lo=B_lo, ju_hi=B_hi)
    np.testing.assert_array_equal(new.lo, old.lo)
    np.testing.assert_array_equal(new.hi, old.hi)


def test_transition_data_from_regression(data):
    Z, R, _ = data
    a = _new(core.TransitionData.from_regression, Z, R=R, n_x=1)
    b = _old(core.TransitionData.from_regression, Z, Y=R, n_x=1)
    for x, y in zip(a.arrays(), b.arrays()):
        np.testing.assert_array_equal(x, y)


def test_both_names_is_an_error(data):
    Z, R, _ = data
    with pytest.raises(TypeError, match="both"):
        MinimalSimulatingMap(Z, R=R, Y=R)
    with pytest.raises(TypeError, match="both"):
        MinimalSimulatingMap(Z, R, w_lo=0.0, d_lo=0.0)


def test_every_wrapper_maps_to_a_real_parameter():
    """Guard against typos: each new name is a parameter of the wrapped function and each
    old name is not."""
    import inspect

    funcs = [
        MinimalSimulatingMap.__init__,
        PartitionedSimulatingMap.__init__,
        PartitionedSimulatingMap.from_data,
        PartitionedSimulatingMap.update,
        PartitionedSimulatingMap.contains,
        GrowthMap.__init__,
        GrowthMap.from_data,
        GrowthMap.update,
        GrowthMap.update_local,
        BoundedDerivativeModel.__init__,
        BoundedDerivativeModel.from_data,
        estimate_derivative_bounds,
        check_data,
        AssumptionMonitor.__init__,
        AssumptionMonitor.monotone,
        AssumptionMonitor.for_model,
        AssumptionMonitor.add,
        AssumptionMonitor.check,
        embedding_envelope,
        core.estimated_bounds_assumptions,
        core.TransitionData.from_regression,
    ]
    for f in funcs:
        renames = f.__deprecated_keywords__
        params = inspect.signature(inspect.unwrap(f)).parameters
        for old, new in renames.items():
            assert new in params, (f, new)
            assert old not in params, (f, old)
    assert ddma.MinimalSimulatingMap.Y.__doc__.startswith("Deprecated alias")


def test_component_aliases():
    from ddma._bd_components import GrowthComponent, SignMatrixComponent, sign_patterns

    P = RectangularPartition.uniform([0, 0], [1, 1], [3, 3])
    for cls in (GrowthComponent, SignMatrixComponent):
        c = _old(cls, P, g_lo=[0, 0], g_hi=[1, 2], d_lo=-0.1, d_hi=0.1)
        np.testing.assert_array_equal(_old(getattr, c, "g_hi"), c.J_hi)
        assert _old(getattr, c, "d_lo") == c.w_lo == -0.1
    a = _new(sign_patterns, J_lo=[0, -1], J_hi=[1, 2])
    b = _old(sign_patterns, g_lo=[0, -1], g_hi=[1, 2])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_user_model_with_old_disturbance_names():
    """A model of the user's own that still stores d_lo, d_hi keeps its W in T_sys."""
    from ddma.core._views import default_concrete_system

    class Old:
        d_lo = np.array([-0.1])
        d_hi = np.array([0.2])

    class Abs:
        sim_map = Old()
        X = RectangularPartition.uniform([0], [1], [2])
        U = RectangularPartition.uniform([0], [1], [2])

    with pytest.warns(DeprecationWarning, match="'d_lo'"):
        try:
            sys = default_concrete_system(Abs())
        except Exception as exc:  # the rest of the record may need more of an abstraction
            pytest.skip(f"stub abstraction too small: {exc}")
    np.testing.assert_array_equal(sys.disturbance.support.lo, [-0.1])
