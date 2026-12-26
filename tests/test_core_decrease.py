"""The one inequality behind Lyapunov, barrier and simulation functions (R-0295): every conclusion
is compared with the worst run the inequality allows."""

import math

import numpy as np
import pytest

from ddma.core import Decrease, barrier_decrease, exceedance_bound, run_bound


def worst_run(d, v0, n, nu=0.0):
    """The largest V that the inequality allows, step by step."""
    out = [v0]
    for _ in range(n):
        out.append(d.next(out[-1], nu))
    return np.array(out)


def test_worked_example():
    """x+ = 0.5 x + w, |w| <= 1, V = |x|: 10, 6, 4, 3, 2.5, ... towards 2."""
    d = Decrease(0.5, 1.0)
    np.testing.assert_allclose(d.bound(10, np.arange(5)), [10, 6, 4, 3, 2.5])
    assert d.limit() == 2 and d.decreases
    assert d.settling_time(10, 2.5) == 4
    assert d.settling_time(10, 2.0) == math.inf  # approached, never reached
    assert d.keeps(4) and d.keeps(2) and not d.keeps(1.9)
    assert d.next(4) == 3
    assert d.largest(10) == 10 and d.largest(0) == 2


def test_gain_of_the_free_input():
    d = Decrease(0.5, 1.0, gain=2.0)
    assert d.offset(3) == 7 and d.limit(3) == 14
    assert d.at_input(3) == Decrease(0.5, 7.0)
    square = Decrease(0.5, 1.0, gain=lambda nu: nu**2, form="max")
    assert square.offset(3) == 9 and square.offset(0.5) == 1
    assert square.at_input(3).limit() == 9
    with pytest.raises(ValueError, match="nu"):
        d.offset(-1)


@pytest.mark.parametrize("form", ["sum", "max"])
def test_bounds_in_steps_equal_the_worst_run(form):
    rng = np.random.default_rng(0)
    for _ in range(300):
        d = Decrease(rng.choice([0, 0.3, 0.9, 1, 1.2]), rng.choice([-1, 0, 0.7]), form=form)
        v0 = float(rng.choice([-2, -0.5, 0, 0.7, 3]))
        run = worst_run(d, v0, 60)
        np.testing.assert_allclose(d.bound(v0, np.arange(61)), run, atol=1e-9, err_msg=str(d))
        top = d.largest(v0)
        assert top >= run.max() - 1e-9
        if math.isinf(top):
            assert run[-1] > run[-2]  # grows without end
        for level in (-0.4, 0.5, 2.0):
            t = d.settling_time(v0, level)
            if d.keeps(level):
                assert np.all(worst_run(d, level, 60) <= level + 1e-9)
            if math.isfinite(t):
                assert np.all(run[int(t) :] <= level + 1e-9)
                assert t == 0 or run[int(t) - 1] > level
            elif t == math.inf and d.decreases and level > d.limit() + 1e-3:
                pytest.fail(f"{d} from {v0} settles below {level}")


@pytest.mark.parametrize("form", ["sum", "max"])
def test_bounds_in_continuous_time_hold_for_the_worst_run(form):
    rng = np.random.default_rng(1)
    h, n = 1e-3, 4000
    for _ in range(60):
        kappas = [0, 0.5, 2] if form == "max" else [-0.3, 0, 0.5, 2]
        d = Decrease(rng.choice(kappas), rng.choice([-1, 0, 0.7]), form=form, time="continuous")
        v0 = float(rng.choice([-2, -0.5, 0, 0.7, 3]))
        v, run = v0, [v0]
        for _ in range(n):  # the fastest growth allowed, by small steps
            if form == "sum":
                v = v + h * (-d.kappa * v + d.c)
            else:
                v = max(v - h * d.kappa * v, d.c) if v >= d.c else d.c
            run.append(v)
        run = np.array(run)
        b = d.bound(v0, h * np.arange(n + 1))
        assert np.all(run <= b + 1e-2), (d, v0)
        assert np.max(np.abs(run - b)[1:]) < 1e-2, (d, v0)
        assert d.largest(v0) >= run.max() - 1e-2
        t = d.settling_time(v0, 1.0)
        if t < h * n:
            assert np.all(run[int(np.ceil(t / h)) :] <= 1.0 + 1e-2)


def test_settling_time_in_closed_form():
    d = Decrease(2.0, 1.0, time="continuous")
    t = d.settling_time(5.0, 1.0)
    assert d.bound(5.0, t) == pytest.approx(1.0)
    assert Decrease(0.0, -2.0, time="continuous").settling_time(5.0, 1.0) == 2.0
    assert Decrease(1.0, -2.0).settling_time(5.0, 1.0) == 2
    assert Decrease(0.0, 1.0).settling_time(5.0, 1.0) == 1  # kappa = 0: reached in one step


def test_an_inequality_known_only_up_to_a_level():
    d = Decrease(0.5, 1.0, level=4.0)
    assert d.keeps(4) and not d.keeps(5)
    assert d.largest(3) == 3 and d.largest(5) == math.inf
    assert d.bound(3, 1) == 2.5 and d.bound(5, 1) == math.inf and d.bound(5, 0) == 5
    assert d.settling_time(5, 3) == math.inf
    growing = Decrease(2.0, 0.0, level=4.0)
    assert growing.bound(1, 5) == math.inf  # 32 is above the level: nothing is known


def test_barrier_needs_no_decrease():
    b = barrier_decrease(4.0)
    assert b.keeps(4) and not b.keeps(3)
    assert b.largest(1.0) == 4.0  # may grow from 1 to 4
    assert b.settling_time(4.0, 3.0) == math.inf
    with pytest.raises(ValueError):
        barrier_decrease(math.inf)


def test_mean_gives_probabilities_only():
    d = Decrease(0.9, 0.01, average=True)
    assert d.chance(0.1, 1.0, 10) == run_bound(0.1, 1.0, 0.9, 0.01, 10)
    c = Decrease(0.1, 0.01, average=True, time="continuous")
    assert c.chance(0.1, 1.0, 10) == exceedance_bound(0.1, 1.0, 0.1, 0.01, 10)
    assert not d.keeps(1.0)
    assert d.bound(0.1, 1) == pytest.approx(0.1)
    with pytest.raises(TypeError):
        d.settling_time(1, 0.5)
    with pytest.raises(TypeError):
        Decrease(0.9).chance(0.1, 1.0, 10)
    with pytest.raises(ValueError):
        d.bound(-1.0, 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"kappa": -0.1},
        {"kappa": 1, "form": "other"},
        {"kappa": 1, "time": "weeks"},
        {"kappa": math.nan},
        {"kappa": 1, "gain": -1},
        {"kappa": 1, "level": math.nan},
        {"kappa": 1, "form": "max", "average": True},
        {"kappa": 1, "c": -1, "average": True},
    ],
)
def test_wrong_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        Decrease(**bad)


def test_plain_data():
    assert Decrease(0.5, 1).to_dict()["kappa"] == 0.5
    assert Decrease(0.5, 1, gain=lambda nu: nu).to_dict()["gain"] == "function"
