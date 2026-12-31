"""Limits on the temperature of a rod with a reaction (R-0403; Dubljevic et al. 2004)."""

import numpy as np
import pytest

from ddma.core import Box, PlanningController, check_plan, small_system
from ddma.methods.slow_fast_planning import (
    KeptPatterns,
    LimitPlanner,
    ReactionRod,
    ReactionState,
    narrowed_limits,
    propose_inputs,
    settling_end,
)

START = ReactionState(np.array([0.08, 0.001]) * np.sqrt(np.pi / 2))


def rod(**kw):
    data = dict(
        diffusivity=1.0, reaction=1.66, length=np.pi, period=0.001,
        actuators=(np.pi / 3, 2 * np.pi / 3), strengths=(4, 4), points=(1.156,),
        input_space=Box([-10, -10], [10, 10]),
    )  # fmt: skip
    return ReactionRod(**{**data, **kw})


def drive(R, start, inputs):
    x = start
    for u in inputs:
        x = R.step(x, u)
    return x


@pytest.fixture(scope="module")
def small():
    return small_system(rod(), patterns=40, memory=2)


@pytest.fixture(scope="module")
def end(small):
    return settling_end(small, -0.035, 2.0)


def test_rates_and_growing_patterns():
    R = rod()
    assert np.allclose(R.rates(3), [0.66, -2.34, -7.34])
    assert R.growing == 1
    assert rod(reaction=-1.0).growing == 0
    assert rod(reaction=9.5).growing == 3
    with pytest.raises(ValueError, match="do not shrink"):
        rod(reaction=9.5).fast_patterns(2)


@pytest.mark.parametrize("reaction", [1.66, 0.0, -3.0, 9.5])
def test_closed_gain_is_the_sum_of_all_patterns(reaction):
    R = rod(reaction=reaction, points=(1.156, 0.3), length=3.0, diffusivity=0.7)
    K = 200_000
    k = np.arange(1, K + 1)
    lam = reaction - 0.7 * (k * np.pi / 3) ** 2
    phi = np.sqrt(2 / 3) * np.sin(np.outer(np.r_[R.points, R.actuators], k) * np.pi / 3)
    series = (phi[:2] / -lam) @ phi[2:].T * 4
    assert np.allclose(R.gain(), series, atol=1e-5)


def test_outputs_agree_with_finite_differences():
    """An independent simulation: a space grid with the actuators on grid points."""
    n = 599  # inner points; pi/3 and 2 pi/3 are points 200 and 400
    dz = np.pi / (n + 1)
    A = (np.diag(np.full(n - 1, 1.0), 1) + np.diag(np.full(n - 1, 1.0), -1) - 2 * np.eye(n)) / dz**2
    w, Q = np.linalg.eigh(A + 1.66 * np.eye(n))
    B = np.zeros((n, 2))
    B[199, 0] = B[399, 1] = 4 / dz
    z = np.arange(1, n + 1) * dz
    R = rod(points=(z[219],), period=0.004)
    inputs = np.random.default_rng(0).uniform(-10, 10, (12, 2))
    y = 0.08 * np.sin(z) + 0.001 * np.sin(2 * z)
    f = np.exp(w * 0.004)
    for u in inputs:
        y = Q @ (f * (Q.T @ y) + (f - 1) / w * (Q.T @ (B @ u)))
    x = drive(R, START, inputs)
    assert R.output_map(x)[0] == pytest.approx(y[219], abs=2e-3)
    assert abs(y[219]) > 0.05  # the comparison says something


@pytest.mark.parametrize("n, N", [(2, 0), (2, 3), (10, 2), (40, 1), (40, 2)])
def test_error_holds_and_is_nearly_reached(n, N):
    R = rod(points=(1.156, 2.0))
    S = small_system(R, patterns=n, memory=N)
    assert isinstance(S.rule, KeptPatterns)
    rng = np.random.default_rng(1)
    worst = np.zeros(2)
    runs = [rng.choice([-10.0, 10.0], (25, 2)) for _ in range(20)]
    # held long, then switched: old inputs count most
    runs += [np.vstack([np.full((400, 2), s), np.full((N, 2), -s)]) for s in (10.0, -10.0)]
    for inputs in runs:
        z, x = S.state(START), START
        for u in inputs:
            z, x = S.system.A @ z + S.system.B @ u, R.step(x, u)
        assert np.allclose(z, S.state(x), atol=1e-9)
        worst = np.maximum(worst, np.abs(S.system.C @ z - R.output_map(x)))
    assert np.all(worst <= S.errors + 1e-10)
    assert np.max(worst / S.errors) > 0.05


def test_errors_of_the_example(small):
    # 2 patterns alone say nothing about a limit of 0.035; 40 patterns and 2 inputs do
    assert small_system(rod(), patterns=2, memory=0).error > 5
    assert small.error == pytest.approx(0.00139, abs=1e-5)


def test_unmeasured_part_of_the_start_counts_as_error():
    R = rod(start_error=0.01)
    S = small_system(R, patterns=40, memory=2)
    assert S.error == pytest.approx(small_system(rod(), patterns=40, memory=2).error + 0.01)
    c = 0.01 / np.sqrt(2 / np.pi) * (1 - 1e-9)
    x = ReactionState([*START.start, 0, c])  # pattern 4: kept, but not measured
    assert R.initial.contains(x) and not R.initial.contains(R.step(x, [0, 0]))
    assert S.state(x)[3] == 0
    assert abs(S.system.C @ S.state(x) - R.output_map(x))[0] <= S.error
    with pytest.raises(ValueError, match="not a state"):
        S.state(ReactionState([0.1, 0, 0.1, 0.1]))
    with pytest.raises(ValueError, match="growing pattern"):
        rod(reaction=5.0, start_patterns=1, start_error=0.1)


@pytest.mark.parametrize("strengths", [(4, 4), (4, -3)])
def test_bounds_between_the_sampling_instants(strengths):
    R = rod(strengths=strengths, points=(1.156, np.pi / 3), period=0.003)
    inputs = np.random.default_rng(2).uniform(-10, 10, (15, 2))
    x = drive(R, START, inputs)
    low, high = R.between(x, 64)
    y = R.outputs(x, np.linspace(0.002, 1, 700))
    assert np.all(low <= y.min(axis=1) + 1e-9) and np.all(high >= y.max(axis=1) - 1e-9)
    # not far from the truth away from the actuator, where the temperature moves smoothly
    assert np.max(y.min(axis=1)[:, 0] - low[:, 0]) < 0.05
    # one piece is coarse but still a bound
    wide_low, wide_high = R.between(x, 1)
    assert np.all(wide_low <= low + 1e-9) and np.all(wide_high >= high - 1e-9)


def test_the_relation_joins_the_core(small):
    abst = small.as_abstraction()
    assert abst.relation.precision.epsilon == small.error
    assert "R-0403" in abst.guarantees[0].results


def test_slow_controller_breaks_the_limit():
    """Eqs. 40-41 of the source: the limit is read from the slow patterns only."""
    pytest.importorskip("cvxpy")
    R = rod()
    S = small_system(R, patterns=50, memory=0)
    lowest = {}
    for limits, stop in (("slow", "zero"), ("all", None), ("start", None)):
        x = START
        for _ in range(26):
            u = propose_inputs(S, S.state(x), 7, -0.035, 2.0, limits=limits, end=stop)
            x = R.step(x, u[0])
        lowest[limits] = R.outputs(x, [1.0]).min()
    assert lowest["slow"] < -0.06
    # the other two keep the limit up to what their 50 patterns leave out
    assert lowest["all"] == pytest.approx(-0.0357, abs=2e-4)
    assert -0.0355 < lowest["start"] < -0.033


def test_proven_plan_and_run(small, end):
    pytest.importorskip("cvxpy")
    R, safe = rod(), narrowed_limits(small, -0.035, 2.0)
    planner = LimitPlanner(small, -0.035, 2.0, 60, end, room=2e-4)
    plan = planner(small.state(START))
    proven = check_plan(small.system, plan, safe, end, rule="boxes")
    assert proven.guarantee.claim.specification == "safety"
    assert not proven.guarantee.conditional()
    assert {a.name for a in small.as_abstraction().guarantees[0].assumptions} >= {"equation"}
    # after one plan the library fails for ever: the old plan and the end take over
    asked = []

    def once(z):
        asked.append(z)
        return plan if len(asked) == 1 else None

    control, x, sources = PlanningController(small.system, once, end, safe, rule="boxes"), START, []
    for _ in range(120):
        step = control.step(small.state(x))
        assert not step.unexpected
        sources.append(step.source)
        x = R.step(x, step.input)
    assert sources[0] == "new" and sources[59] == "old" and sources[60] == "end"
    assert R.between(x)[0].min() > -0.035 and R.between(x)[1].max() < 2
    assert abs(R.output_map(x)[0]) < 0.005


def test_end_and_limits_refuse_what_cannot_work(small):
    with pytest.raises(ValueError, match="larger than the room"):
        narrowed_limits(small_system(rod(), patterns=2, memory=0), -0.035, 2.0)
    with pytest.raises(ValueError, match="0 must lie strictly inside"):
        settling_end(small, 0.01, 2.0)
    with pytest.raises(ValueError, match="start_patterns"):
        small_system(rod(), patterns=1)


BAD = [
    dict(actuators=(0.0, 1.0)),
    dict(points=()),
    dict(strengths=(1,)),
    dict(period=0),
    dict(input_space=Box([-np.inf] * 2, [1, 1])),
]


@pytest.mark.parametrize("bad", BAD)
def test_bad_rods_are_refused(bad):
    with pytest.raises(ValueError):
        rod(**bad)


def test_a_pattern_that_almost_neither_grows_nor_shrinks():
    """Near a rate of 0 the balance of a pattern is huge; nothing may be computed through it."""

    def lowest(reaction, steps=20):
        R = ReactionRod(1, reaction, np.pi, 0.05, (1.0,), (4,), (1.156,), Box([-10], [10]))
        small, x = small_system(R, patterns=5, memory=4), ReactionState((0.05, 0.001))
        for _ in range(steps):
            x = R.step(x, [10.0])
        y = R.output_map(x)[0]
        assert abs((small.system.C @ small.state(x))[0] - y) <= small.error < 2e-4
        lo, hi = R.between(x)
        assert lo[-1, 0] - 1e-9 <= y <= hi[-1, 0] + 1e-9
        return y, x, R

    y0, x, R = lowest(1.0)  # rate exactly 0: the first pattern adds up its pushes
    push = np.sqrt(2 / np.pi) * np.sin(1.0) * 4 * 10
    assert np.isclose(R.pattern_sizes(x, 1)[0], 0.05 + push * 1.0, rtol=1e-12)
    for d in (4e-8, -4e-8, 2e-7, 1e-9, -1e-12):
        assert abs(lowest(1 + d)[0] - y0) < 30 * abs(d) + 1e-9


@pytest.mark.parametrize("reaction", [1.66, 9.5, 30.0])
def test_the_gain_of_the_fast_patterns(reaction):
    """The form without huge numbers equals the closed form minus the first patterns."""
    R = rod(reaction=reaction)
    n = R.growing + 1
    lam = R.rates(n)
    slow = (R.shapes(R.points, n) / -lam) @ (R.shapes(R.actuators, n).T * np.array(R.strengths))
    G, cut = R._gain_after(n)
    assert np.allclose(G, R.gain() - slow, atol=1e-10)
    assert 0 < cut < 1e-9


def test_slow_must_be_kept_patterns():
    R = rod(start_patterns=1)
    small = small_system(R, patterns=1, memory=2)
    with pytest.raises(ValueError, match="slow must lie"):
        propose_inputs(small, small.state(ReactionState((0.1,))), 3, -1, 1)


def test_a_state_without_a_period():
    with pytest.raises(ValueError, match="no period"):
        rod().between(ReactionState((0.1, 0.0)))


def test_small_corrections_from_the_review():
    # the cut of the gain is part of the bounds: a run at its balance, many patterns grow
    R = rod(reaction=1000.5, period=1e-4, actuators=(1.3,), strengths=(4,), points=(1.3,),
            input_space=Box([-10], [10]))  # fmt: skip
    lo, hi = R.between(R.step(ReactionState((0.0, 0.0)), [10.0]), parts=4)
    assert np.all(hi - lo >= 6 * R._gain_after(R.growing + 1)[1])
    # a tiny loss: the closed form continues the one without reaction
    near, none = rod(reaction=-1e-13), rod(reaction=0.0)
    k = np.arange(1, 20_001)[:, None]
    drop = 2 / np.pi * 4e-13 * np.sum(
        np.sin(k * 1.156) * np.sin(k * np.array(near.actuators)) / k**4.0, axis=0)  # fmt: skip
    assert np.allclose(none.gain() - near.gain(), drop, atol=2e-15)
    with pytest.raises(ValueError, match="grows by more"):
        rod(reaction=2.0, period=800)
    with pytest.raises(ValueError, match="not allowed"):
        rod().between(ReactionState((0.1, 0.0), ((11.0, 0.0),)))
