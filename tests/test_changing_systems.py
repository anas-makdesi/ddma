"""Dated measurements and one limit on the change of the system (ddma.core.bound.change, R-0248)."""

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

from ddma import (
    AssumptionMonitor,
    BoundedDerivativeModel,
    RectangularPartition,
    SymbolicAbstraction,
    check_data,
    compiled_backend_available,
    safety,
)
from ddma.core import (
    ChangeLimit,
    Guarantee,
    ModelContainment,
    TransitionData,
    ValidDates,
    after_update,
    update_safety,
)
from ddma.methods.bounded_derivatives import METHODS
from ddma.methods.compatible_mpc import CompatibleModel

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ["numpy"] + (["cpp"] if compiled_backend_available() else [])


def example():
    spec = importlib.util.spec_from_file_location(
        "changing_system", ROOT / "examples" / "changing_system.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# a system with two states and one input whose offsets and gain drift, with a jump at t = 6
A = np.array([[0.6, 0.2], [-0.3, 0.5]])
B = np.array([[0.4], [0.3]])
W = np.array([0.02, 0.01])
LIMIT = ChangeLimit([0.03, 0.02], jumps=[(6.0, [0.2, 0.0])])
GRID = RectangularPartition.uniform([0, 0, 0], [1, 1, 1], [4, 4, 3])


def f(X, U, t):
    """Changes by 0.03 and 0.02 per unit of time at most, and by 0.2 at t = 6."""
    t = np.broadcast_to(np.asarray(t, float), (len(X),))
    drift = np.column_stack([0.03 * t + 0.2 * (t >= 6), 0.02 * np.abs(t - 5)])
    return X @ A.T + U @ B.T + 0.1 * np.sin(X[:, ::-1]) + drift


def slopes():
    pad = np.array([[0.0, 0.1], [0.1, 0.0]])
    return A - 0 * pad, A + pad, B, B


def draw(n, t, seed=0):
    rng = np.random.default_rng(seed)
    X, U = rng.uniform(0, 1, (n, 2)), rng.uniform(0, 1, (n, 1))
    t = np.broadcast_to(np.asarray(t, float), (n,)).copy()
    return X, U, f(X, U, t) + rng.uniform(-W, W, (n, 2)), t


def fit(data, first, last, method="growth", change=LIMIT, **kw):
    X, U, Xn, t = data
    return BoundedDerivativeModel.from_data(
        X, U, Xn, GRID, *slopes(), -W, W, method=method, times=t, change=change,
        valid_dates=(first, last), **kw,
    )  # fmt: skip


# ---------------------------------------------------------------------- the limit
def test_limit_between_two_dates():
    c = ChangeLimit(0.01)
    assert c.between(0, 20, 1)[0, 0] == pytest.approx(0.2)
    assert c.between(20, 0, 1)[0, 0] == pytest.approx(0.2)
    both = ChangeLimit([0.01, 0.0], jumps=[(5.0, 0.3)])
    np.testing.assert_allclose(both.between([0, 5, 6], 10.0, 2), [[0.4, 0.3], [0.05, 0], [0.04, 0]])
    # a transition dated at the jump belongs to the time after it
    np.testing.assert_allclose(both.between(4.0, 5.0, 2), [[0.31, 0.3]])
    assert ChangeLimit.of(0.0) is None and ChangeLimit.of(None) is None
    assert ChangeLimit(0, jumps=[(1, 0.0)]).is_zero
    assert pickle.loads(pickle.dumps(both)) == both and hash(both) == hash(
        pickle.loads(pickle.dumps(both))
    )


def test_limit_over_a_period_is_the_largest():
    rng = np.random.default_rng(1)
    c = ChangeLimit([0.3, 0.1], jumps=[(2.0, 0.5), (7.0, [0.1, 2.0])])
    s = rng.uniform(-3, 12, 40)
    P = ValidDates(1.0, 8.0)
    every = np.stack([c.between(s, t, 2) for t in np.linspace(1, 8, 141)])
    np.testing.assert_allclose(c.over(s, P, 2), every.max(axis=0), atol=1e-12)
    clock = c.clock(s, s[0], 2)
    np.testing.assert_allclose(np.abs(clock - clock[3]), c.between(s, s[3], 2), atol=1e-12)


def test_limit_refuses_bad_numbers():
    for bad in (dict(rate=-1), dict(rate=np.inf), dict(jumps=[(0, -1)]), dict(jumps=[(np.nan, 1)])):
        with pytest.raises(ValueError):
            ChangeLimit(**bad)
    with pytest.raises(ValueError, match="same number"):
        ChangeLimit([1, 2], jumps=[(0, [1, 2, 3])])
    with pytest.raises(ValueError, match="outputs"):
        ChangeLimit([1, 2, 3]).between(0, 1, 2)
    with pytest.raises(AttributeError):
        ChangeLimit(1).rate = 2


# ---------------------------------------------------------------------- the model
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("v", [None, 0.02])
def test_model_contains_the_system_at_every_date_of_its_period(method, v):
    X, U, Xn, t = draw(300, np.random.default_rng(3).uniform(0, 10, 300))
    if v is not None:
        rng = np.random.default_rng(4)
        X, Xn = X + rng.uniform(-v, v, X.shape), Xn + rng.uniform(-v, v, X.shape)
    m = fit((X, U, Xn, t), 5.0, 9.0, method, v_error=v)
    for date in (5.0, 5.9, 6.0, 9.0):
        Xq, Uq, _, _ = draw(400, date, seed=7)
        lo, hi = m.bounds(Xq, Uq)
        y = f(Xq, Uq, date)
        assert np.all(lo <= y - W + 1e-9) and np.all(y + W <= hi + 1e-9)


def test_dates_ignored_would_be_wrong():
    """The same data without a limit miss the system: the reason for the limit."""
    m = fit(draw(300, 0.0), 9.0, 9.0, change=None)
    Xq, Uq, _, _ = draw(400, 9.0, seed=7)
    assert np.any(m.bounds(Xq, Uq)[1] < f(Xq, Uq, 9.0))


@pytest.mark.parametrize("method", METHODS)
def test_limit_zero_changes_no_number(method):
    data = draw(200, np.linspace(0, 10, 200))
    X, U, Xn, _ = data
    old = BoundedDerivativeModel.from_data(X, U, Xn, GRID, *slopes(), -W, W, method=method)
    new = fit(data, 5.0, 9.0, method, change=0.0)
    q = draw(300, 0.0, seed=9)[:2]
    for a, b in zip(old.bounds(*q), new.bounds(*q)):
        np.testing.assert_array_equal(a, b)
    assert new.guarantee.to_dict() == old.guarantee.to_dict()
    assert new.guarantee.valid_dates() is None and "R-0248" not in new.guarantee.results
    np.testing.assert_array_equal(new.data_basis.fingerprints, old.data_basis.fingerprints)


def test_update_equals_one_fit_and_only_tightens():
    first, second = draw(150, 1.0), draw(150, 6.5, seed=1)
    both = tuple(np.concatenate(p) for p in zip(first, second))
    m, once = fit(first, 6, 8), fit(both, 6, 8)
    q = draw(300, 0.0, seed=9)[:2]
    lo0, hi0 = m.bounds(*q)
    X, U, Xn, t = second
    m.update(TransitionData(X, U, Xn, times=t))
    lo, hi = m.bounds(*q)
    assert np.all(lo >= lo0) and np.all(hi <= hi0) and np.any(hi < hi0)
    np.testing.assert_allclose((lo, hi), once.bounds(*q), atol=1e-12)


@pytest.mark.parametrize("local", [None, "cell", "slab"])
def test_windowed_update_is_sound_and_not_tighter(local):
    first, (X, U, Xn, t) = draw(60, 1.0), draw(20, 6.5, seed=1)
    m, full = fit(first, 6, 8, local=local), fit(first, 6, 8, local=local)
    m.update_local(X, U, Xn, window=1, times=t)
    full.update(X, U, Xn, times=t)
    q = draw(300, 0.0, seed=9)[:2]
    lo, hi = m.bounds(*q)
    flo, fhi = full.bounds(*q)
    assert np.all(lo <= flo + 1e-12) and np.all(hi >= fhi - 1e-12)
    for date in (6.0, 8.0):
        assert np.all(hi >= f(*q, date) + W - 1e-9) and np.all(lo <= f(*q, date) - W + 1e-9)


def test_dates_are_asked_for():
    X, U, Xn, t = draw(10, 0.0)
    args = (X, U, Xn, GRID, *slopes(), -W, W)
    with pytest.raises(ValueError, match="needs the date"):
        BoundedDerivativeModel.from_data(*args, change=0.1)
    with pytest.raises(ValueError, match="first <= last"):
        BoundedDerivativeModel.from_data(*args, change=0.1, times=t, valid_dates=(3, 1))
    m = fit((X, U, Xn, t), 0, 1)
    with pytest.raises(ValueError, match="dates"):
        m.update(X, U, Xn)
    with pytest.raises(ValueError, match="dates"):
        m.update_local(X, U, Xn, window=1)
    with pytest.raises(ValueError, match="one date per"):
        m.update(X, U, Xn, times=t[:-1])


# ---------------------------------------------------------------------- until when
def test_result_says_until_when():
    X, U, Xn, t = draw(300, 5.0)
    m = fit((X, U, Xn, t), 5, 9)
    g = m.guarantee
    assert g.status == "new_unproven" and "R-0248" in g.results
    assert [a.name for a in g.assumptions][-1] == "change_limit"
    x = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    a = SymbolicAbstraction(x, RectangularPartition.uniform([0], [1], [3]), m)
    c = safety(a, np.ones(16, bool))
    assert c.guarantee.valid_dates() == ValidDates(5, 9)
    assert "until 9" in c.guarantee.describe()
    assert c.guarantee.to_dict()["valid_dates"] == {"first": 5.0, "last": 9.0}
    assert a.as_abstraction().guarantee.valid_dates() == ValidDates(5, 9)


def test_dates_of_a_chain():
    def g(dates, *on):
        return Guarantee(ModelContainment(), status="new_unproven", dates=dates, depends_on=on)

    a, b = g(ValidDates(0, 5)), g(ValidDates(3, 9))
    assert g(None, a, g(None, b)).valid_dates() == ValidDates(3, 5)
    assert g(None).valid_dates() is None and "valid_dates" not in g(None).to_dict()
    none = g(None, a, g(ValidDates(7, 9))).valid_dates()
    assert none.empty and not none.contains(6) and "no date" in none.describe()


def test_more_data_keep_the_result_and_its_end():
    room = example()
    model = room.heater_model([(0, 1.0)], 20, 30)
    a = SymbolicAbstraction(room.ROOM, room.POSITIONS, model)
    safe = np.ones(room.ROOM.n_cells, bool)
    c = safety(a, safe)
    old = TransitionData([[20.0]], [[0.0]], [[21.0]], times=[0])
    # the same transition again, 20 minutes later: new information in a system that changes
    new = TransitionData([[20.0]], [[0.0]], [[21.0]], times=[20])
    assert after_update(c.guarantee, old).state == "unchanged"
    assert after_update(c.guarantee, old.extend(new)).state == "holds"
    undated = TransitionData([[20.0]], [[0.0]], [[21.0]])
    assert after_update(c.guarantee, undated).state == "to_recompute"
    with pytest.raises(ValueError, match="dates"):
        update_safety(a, c, safe, old, undated)
    r = update_safety(a, c, safe, old, new)
    assert r.kept and r.controller.guarantee.valid_dates() == ValidDates(20, 30)
    assert a.sim_map.f_bounds_at([[0, 0]])[0][0, 0] == pytest.approx(0.9)  # 1.0 - 10 * 0.01


# ---------------------------------------------------------------------- the online check
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("full", ["step", "later"])
def test_no_false_alarm(backend, full):
    lo, hi = np.hstack(slopes()[::2]), np.hstack(slopes()[1::2])
    X, U, Xn, t = draw(300, np.linspace(0, 10, 300))
    kw = dict(backend=backend, full=full, sample=50)
    mon = AssumptionMonitor(lo, hi, -W, W, change=LIMIT, **kw)
    assert mon.observe(X, U, Xn, times=t) == [] and mon.flush() == [] and mon.consistent()
    np.testing.assert_array_equal(mon.times(), t)
    np.testing.assert_array_equal(mon.data()[0], np.hstack([X, U]))
    fixed = AssumptionMonitor(lo, hi, -W, W, **kw)
    fixed.observe(X, U, Xn)
    fixed.flush()
    assert not fixed.ok  # without the limit the drift looks like a broken model


def test_limit_zero_is_the_old_check():
    rng = np.random.default_rng(0)
    Z, Y = rng.uniform(0, 1, (80, 2)), rng.uniform(0, 1.2, (80, 1))
    a = AssumptionMonitor([[0, 0]], [[1, 1]], -0.1, 0.1)
    b = AssumptionMonitor([[0, 0]], [[1, 1]], -0.1, 0.1, change=0.0)
    va, vb = a.check(Z, Y), b.check(Z, Y, times=np.arange(80))
    assert va == vb and va and a.summary() == b.summary() and a.report() == b.report()
    assert set(b.needed()) == {"width", "slope_lo", "slope_hi"} and b.times() is None
    assert set(b.quarantine()) == {"ids", "Z", "Y", "violations"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_heater_measured_twice(backend):
    def watch(second, **kw):
        mon = AssumptionMonitor([[0.0]], [[0.0]], backend=backend, **kw)
        mon.check([[20.0]], [[1.0]], times=0)
        return mon, mon.check([[20.0]], [[second]], times=20)

    mon, alarm = watch(0.9)  # a fixed system: the newer one is set aside
    assert alarm and mon.data()[1][0, 0] == 1.0
    mon, alarm = watch(0.9, change=0.01)
    assert not alarm and len(mon.data()[0]) == 2 and mon.needed()["change"][0] == 1.0
    mon, alarm = watch(0.7, change=0.01)
    assert len(alarm) == 1 and alarm[0].gap == pytest.approx(0.1) and alarm[0].witness == 0
    assert mon.data()[1][0, 0] == 0.7 and mon.times()[0] == 20  # the newer one is trusted
    q = mon.quarantine()
    assert q["ids"].tolist() == [0] and q["times"].tolist() == [0.0] and q["violations"] == alarm
    assert mon.needed()["change"][0] == pytest.approx(1.5) and mon.needs_refit
    assert "1.5 times as large" in mon.report()


def test_same_date_and_late_arrival():
    mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01)
    mon.check([[0.0]], [[1.0]], times=5)
    assert mon.check([[0.0]], [[2.0]], times=5)  # same date: the earlier arrival is trusted
    assert mon.data()[1].tolist() == [[1.0]] and np.isnan(mon.needed()["change"][0])
    assert "cannot explain" in mon.report()
    assert mon.check([[0.0]], [[3.0]], times=1)  # arrives late, is older: set aside itself
    assert mon.data()[1].tolist() == [[1.0]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_several_old_points_are_set_aside(backend):
    mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01, full="later", sample=0, backend=backend)
    mon.check(np.zeros((4, 1)), [1.0, 1.0, 0.5, 0.5], times=[0, 1, 20, 21])
    v = mon.flush()
    assert {a.index for a in v} == {2} and mon.quarantine()["ids"].tolist() == [0, 1]
    assert mon.data()[1].ravel().tolist() == [0.5, 0.5]
    assert mon.needed()["change"][0] == pytest.approx(0.5 / 0.19)


def test_older_point_comes_back_after_a_glitch():
    """1.0 at 0, a wrong 0.5 at 20, 0.9 at 21: the glitch goes, 1.0 agrees with 0.9 and stays."""
    for full in ("step", "later"):
        mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01, full=full, sample=0)
        mon.check(np.zeros((3, 1)), [1.0, 0.5, 0.9], times=[0, 20, 21])
        mon.flush()
        assert mon.data()[1].ravel().tolist() == [1.0, 0.9]
        assert mon.quarantine()["ids"].tolist() == [1] and mon.needs_refit
    mon.check([[0.0]], [[0.5]], times=22)  # contradicts both, agrees with the "glitch"
    mon.flush()
    assert mon.data()[1].ravel().tolist() == [0.5, 0.5]


def test_one_alarm_per_bad_transition():
    calls = []
    mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01, full="later", callback=calls.append)
    mon.add([[0.0]], [[1.0]], times=0)
    assert len(mon.check([[0.0]], [[0.5]], times=10)) == 1
    assert mon.flush() == [] and len(calls) == 1
    assert [(v.index, v.level, v.witness) for v in mon.violations] == [(0, "full", -1)]
    assert mon.data()[1].ravel().tolist() == [0.5] and mon.needs_refit


def test_new_model_needs_its_period():
    m = fit(draw(60, 5.0), 5, 9)
    x, u, _, _ = draw(1, 5.0, seed=2)
    mon = AssumptionMonitor.for_model(m)  # without the data: only the cells can notice
    assert mon.observe(x, u, m.bounds(x, u)[1] + 1.0, times=5)
    assert mon.needs_refit
    with pytest.raises(ValueError, match="valid_dates"):
        mon.set_model(m.bounds, m.partition.contains)
    mon.set_model(m.bounds, m.partition.contains, valid_dates=(5, 9))
    assert not mon.needs_refit and mon.valid_dates == m.valid_dates
    mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01, full="later")
    mon.add([[0.0]], [[1.0]], times=0)
    mon.check([[0.0]], [[0.7]], times=20)
    mon.set_model(None)
    assert mon.flush() == [] and mon.needs_refit  # the old point is only set aside now


def test_online_learning_of_the_compatible_mpc_takes_dates():
    m = fit(draw(60, 5.0), 5, 9)
    cm = CompatibleModel(m, window=1, step=1e-2)
    x, u, xn, t = draw(5, 6.5, seed=4)
    with pytest.raises(ValueError, match="dates"):
        cm.learn(x, u, xn)
    cm.learn(x, u, xn, times=t)
    assert cm.is_compatible()
    lo, hi = m.bounds(x, u)
    assert np.all(lo <= f(x, u, 8.9) - W) and np.all(f(x, u, 8.9) + W <= hi)


def test_slope_bounds_can_be_replaced():
    for change in (None, 0.01):
        mon = AssumptionMonitor([[0.0]], [[1.0]], change=change)
        mon.slope_hi = [[2.0]]
        mon.slope_lo = [[-1.0]]
        assert mon.slope_hi.tolist() == [[2.0]] and mon.slope_lo.tolist() == [[-1.0]]
        with pytest.raises(ValueError):
            mon.slope_hi = np.zeros((2, 2))


def test_large_dates_lose_no_digits():
    t0 = 1.8e9  # seconds since 1970
    mon = AssumptionMonitor([[0.0]], [[0.0]], change=0.01)
    assert not mon.check([[0.0], [0.0]], [[1.0], [0.9]], times=[t0, t0 + 10])
    assert mon.check([[0.0]], [[0.9 - 0.2 - 1e-6]], times=t0 + 30)


def test_monitor_of_a_model_with_a_period():
    X, U, Xn, t = draw(200, 5.0)
    m = fit((X, U, Xn, t), 5, 9)
    Z = np.hstack([X, U])
    mon = AssumptionMonitor.for_model(m, Z, Xn, times=t)
    x, u, xn, _ = draw(20, 6.5, seed=2)
    assert mon.observe(x, u, xn, times=6.5) == [] and not mon.needs_refit
    x, u, xn, _ = draw(20, 9.5, seed=3)
    assert mon.observe(x, u, xn, times=9.5) == []
    assert mon.needs_refit and len(mon.notes) == 1 and "later period" in mon.notes[0]
    wrong = AssumptionMonitor.for_model(m, Z, Xn, times=t)
    alarm = wrong.observe(x[:1], u[:1], xn[:1] + 1.0, times=7.0)
    assert {(v.output, v.level) for v in alarm} == {(0, "full"), (1, "full")}
    with pytest.raises(ValueError, match="comes from the model"):
        AssumptionMonitor.for_model(m, change=0.1)
    with pytest.raises(ValueError, match="dates"):
        AssumptionMonitor.for_model(m, Z, Xn)


@pytest.mark.parametrize("backend", BACKENDS)
def test_check_of_a_data_set(backend):
    kw = dict(slope_lo=[[0.0]], slope_hi=[[0.0]], backend=backend)
    Z, R, t = np.zeros((3, 1)), [1.0, 0.9, 0.7], [0, 20, 40]
    assert check_data(Z, R, times=t, change=0.01, **kw).ok and not check_data(Z, R, **kw).ok
    c = check_data(Z, R, times=t, change=0.005, **kw)
    assert not c.ok and c.needed["slope_lo"].shape == (1, 1)
    assert c.needed["change"][0] == pytest.approx(2.0) and "2 times as large" in c.report()
    with pytest.raises(ValueError, match="date"):
        check_data(Z, R, change=0.01, **kw)


# ---------------------------------------------------------------------- the example
def test_heater_by_hand():
    ex = example()
    assert ex.last_safe_minute([(0, 1.0)], 0) == 30
    assert ex.last_safe_minute([(0, 1.0), (20, 0.9)], 20) == 40
    lo, _ = ex.heater_model([(0, 1.0), (20, 0.9)], 20, 40).f_bounds_at([[0, 0]])
    assert lo[0, 0] == pytest.approx(0.7)
    assert ex.warm_room([(0, 1.0)], 0, 30).guarantee.valid_dates() == ValidDates(0, 30)


def test_heavier_car_stops_only_with_dates():
    ex = example()
    assert ex.drive(dated=False).min() < 0 < ex.drive(dated=True).min()
