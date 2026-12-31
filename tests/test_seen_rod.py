"""A heated rod with a heater that is wrong and few thermometers (R-0388, R-0389)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    HeatedRod,
    LinearEstimator,
    PatternExpansion,
    RodProfiles,
    RodState,
    SlowPatterns,
    SmallSystem,
    carry_over,
    compose,
    see_small_system,
    small_system,
)
from ddma.methods.product_grid import product_grid

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "seen_rod.py"


def _example():
    spec = importlib.util.spec_from_file_location("seen_rod", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rod(**k):
    given = {"length": 1.0, "diffusivity": 0.1, "period": 1.0, "temperatures": (15, 25)}
    return HeatedRod(**{**given, "inputs": [15, 25], "heater_error": 0.5, **k})


def _worst_heater(rod, x_point, n, steps, parts):
    """The heater error that adds most to one point through the patterns from ``n`` on:
    in every short part of a period the sign of their pulse response, oldest part first."""
    ages = (np.arange(steps * parts) + 0.5) / parts * rod.period
    mu = (np.arange(n, 400) + 0.5) * np.pi
    pulse = np.exp(-np.outer(ages * rod.diffusivity / rod.length**2, mu**2)) @ (
        mu * np.sin(mu * x_point / rod.length)
    )
    return rod.heater_error * np.sign(pulse)[::-1].reshape(steps, parts)


def test_numbers_of_the_design():
    """Design of 2026-12-31: 0.637 without and 0.312 with one thermometer exact to 0.1."""
    small = small_system(_rod(), memory=2)
    push = small.system.disturbance.support if hasattr(small.system.disturbance, "support") else 0
    assert push.hi == pytest.approx([0.1392], abs=1e-4)
    assert small.error == pytest.approx(0.0750 + 0.5 * (4 / np.pi - 1), abs=2e-4)
    blind = see_small_system(small)
    seen = see_small_system(small, [1.0], 0.1)
    assert blind.slow_error == pytest.approx([0.6366], abs=1e-4)  # 0.5 * 4 / pi
    assert blind.slow_error == pytest.approx([0.5 * 4 / np.pi], abs=1e-6)
    assert seen.slow_error == pytest.approx([0.3117], abs=2e-4)
    assert seen.slow_error[0] == pytest.approx(0.1 + small.error, abs=1e-6)
    assert blind.estimator.gain.size == 0 and seen.estimator.gain[0, 0] == pytest.approx(1.0)


def test_the_best_gain_for_one_pattern():
    """No gain between or beyond the tried ones gives a smaller error, for two thermometers."""
    small = small_system(_rod(), memory=2)
    best = see_small_system(small, [0.6, 1.0], [0.05, 0.1])
    rng = np.random.default_rng(0)
    for _ in range(200):
        try:
            other = see_small_system(small, [0.6, 1.0], [0.05, 0.1], gain=rng.uniform(-1, 2, 2))
        except ValueError:  # no proven error for this gain
            continue
        assert other.slow_error[0] >= best.slow_error[0] - 1e-9


@pytest.mark.parametrize("point, n", [(1.0, 1), (0.5, 1), (0.3, 2), (0.7, 0), (1.0, 3)])
def test_heater_errors_that_change_within_a_period(point, n):
    """The bound on what the heater adds through the fast patterns holds, and the worst heater
    comes close to it."""
    rod = _rod(points=[point])
    bound = rod.patterns(n + 1).pushed(n)[0]
    w = _worst_heater(rod, point, n, 30, 40)
    x = RodState([0.0], (), ())
    free = HeatedRod(1.0, 0.1, 1.0, (15, 25), Box([15], [25]), points=[point], heater_error=0.5)
    for part in w:
        x = free.step(x, 0.0, part)
    slow = np.sin((np.arange(n) + 0.5) * np.pi * point) @ free.pattern_sizes(x, n)
    added = abs(free.output_map(x)[0] - slow)
    assert 0.9 * bound < added <= bound


def test_errors_of_the_heater_against_finite_differences():
    """The steps with a heater error agree with a second computation of the rod."""
    spec = importlib.util.spec_from_file_location("hr", EXAMPLE.with_name("heated_rod.py"))
    hr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hr)
    rod = _rod(points=[0.25, 1.0])
    fine = HeatedRod(1.0, 0.1, 0.25, (15, 25), [15, 25])  # a quarter of a period
    at, step = hr.finite_differences(fine)
    x, y, rng = rod.profile(20), np.zeros(at.size), np.random.default_rng(1)
    for _ in range(5):
        u, w = rng.choice([-5.0, 5.0]), rng.uniform(-0.5, 0.5, 4)
        x = rod.step(x, u, w)
        for v in w:
            y = step(y, u + v)
    np.testing.assert_allclose(rod.output_map(x), np.interp([0.25, 1.0], at, y), atol=2e-3)


def test_small_system_keeps_its_error_under_disturbances():
    """The relation, step by step: the same input, and the push that the heater really gave."""
    rod = _rod(points=[0.4, 1.0])
    small = small_system(rod, memory=2)
    rng, b = np.random.default_rng(2), small.system.disturbance.support.hi[0]
    f = small.system.A[0, 0]
    x = rod.profile(rng.uniform(15, 25, 5))
    for k in range(40):
        u = rng.choice([-5.0, 5.0])
        w = np.full(3, 0.5 * (-1) ** (k // 7)) if k % 2 else rng.uniform(-0.5, 0.5, 3)
        after = rod.step(x, u, w)
        if x.steps >= 2:
            a = small.state(x)
            assert small.system.initial.contains(a) and rod.warmed_up(2).initial.contains(x)
            push = small.state(after)[0] - f * a[0] - small.system.B[0, 0] * u
            assert abs(push) <= b + 1e-12
            np.testing.assert_allclose(small.state(after), small.system.step(a, [u], [push]))
            assert np.all(np.abs(rod.output_map(x) - small.system.C @ a) <= small.errors)
        x = after
    A = small.as_abstraction()
    assert (A.relation.kind, A.relation.left) == ("alternating_simulation", "abstract")
    assert not A.relation.two_sided and A.guarantee.results == ("R-0263", "R-0388")


@pytest.mark.parametrize("n, points, noise", [(1, [1.0], 0.1), (2, [0.5, 1.0], 0.05), (1, [], 0)])
def test_the_estimate_stays_right_and_its_system_follows(n, points, noise):
    rod = _rod()
    small = small_system(rod, patterns=n, memory=3)
    seen = see_small_system(small, points, noise, error=None if points else 0.65)
    rng, r = np.random.default_rng(3), np.zeros(len(points))
    x = rod.profile(rng.uniform(15, 25, 4))
    for _ in range(3):
        x = rod.step(x, rng.choice([-5.0, 5.0]), [0.5])
    est = seen.start(x.inputs[::-1], seen.read(x))
    E, waited = seen.as_abstraction().concrete, 0
    for k in range(80):
        true = seen.small.state(x)
        assert np.all(np.abs(true[:n] - est.state[:n]) <= est.radius)
        u = rng.choice([-5.0, 5.0])
        w = [0.5] if k % 20 < 10 else rng.uniform(-0.5, 0.5, 2)
        r = rng.choice([-noise, noise], len(points))
        x = rod.step(x, u, w)
        if est.ready:
            z = est.state
            est.observe([u], seen.read(x, r))
            jump = est.state - seen.system.A @ z - seen.system.B[:, 0] * u
            assert np.all(np.abs(jump[:n]) <= seen.system.disturbance.support.hi)
            np.testing.assert_array_equal(jump[n:], 0)
            assert E.initial.contains((x, est.state))
            gap = np.abs(rod.output_map(x) - seen.system.C @ est.state)
            assert np.all(gap <= seen.errors)
        else:
            waited += 1
            est.observe([u], seen.read(x, r))
    assert est.ready and waited == (0 if points else 22)


def test_starting_with_a_reading_or_without():
    """One reading replaces a long wait: without it the start fades by 22 % per period."""
    rod = _rod()
    small = small_system(rod, memory=2)
    x = rod.step(rod.step(rod.profile(24), 5.0), -5.0)
    seen = see_small_system(small, [1.0], 0.1, gain=0)
    est = seen.start([-5.0, 5.0], seen.read(x))
    assert est.ready and est.radius == pytest.approx([0.3117], abs=2e-4)
    assert seen.system.disturbance.support.hi == pytest.approx([0], abs=1e-9)
    blind = see_small_system(small).start([-5.0, 5.0], [])
    assert not blind.ready and blind.radius == pytest.approx([0.6105 * 6.366 + 0.6366], abs=1e-3)


def test_step_of_the_rod_with_its_estimator():
    rod = _rod()
    seen = see_small_system(small_system(rod, memory=2), [1.0], 0.1)
    A = seen.as_abstraction()
    x = rod.at_rest(25, 2)
    est = seen.start(x.inputs, seen.read(x))
    after, z = A.concrete.step((x, est.state), [5.0], ([0.3], [-0.1]))
    np.testing.assert_allclose(z, est.observe([5.0], rod.output_map(after) - 0.1))
    assert A.concrete.output_map((after, z)) == pytest.approx(rod.output_map(after))
    still, _ = A.concrete.step((x, est.state), [5.0])
    assert still.pushes == ()
    assert not A.concrete.initial.contains((x, est.state + [1.0, 0, 0]))
    assert not A.concrete.initial.contains((rod.at_rest(25, 1), est.state))
    # -5, -5 bring the pattern to -2.48; 3.89 of the start and 0.64 of the errors can be left,
    # and the estimate is wrong by up to 0.31
    starts, most = seen.system.initial, -2.4796 + 3.8865 + 0.6366 + 0.3117
    assert starts.contains(est.state)
    assert starts.contains([most - 1e-3, -5, -5]) and not starts.contains([most + 1e-3, -5, -5])
    d = A.to_dict()
    assert d["concrete"]["class"] == "EstimatedEquation"
    assert "R-0389" in A.guarantee.results
    assert any(a.name == "reading_error" for a in A.all_assumptions())


def test_the_default_is_ready_with_the_first_reading():
    """A small heater error makes gain 0 the best one, whose smallest error is only approached."""
    small = small_system(_rod(heater_error=0.1), memory=2)
    seen = see_small_system(small, [1.0], 0.1)
    assert seen.estimator.gain[0, 0] == 0 and seen.slow_error == pytest.approx([0.2023], abs=1e-3)
    assert seen.start([5.0, 5.0], [3.0]).ready
    late = see_small_system(small, [1.0], 0.1, error=0.128)
    est, waited = late.start([5.0, 5.0], [3.0]), 0
    while not est.ready:
        est.observe([5.0], [3.0])
        waited += 1
    assert 10 < waited < 30


@pytest.mark.parametrize("heater, points", [(0.5, []), (0.5, [1.0]), (0.5, [0.5, 1.0]), (0, [1.0])])
def test_step_takes_points_of_its_own_disturbance_set(heater, points):
    rod = _rod(heater_error=heater)
    seen = see_small_system(small_system(rod, memory=2), points, 0.1)
    E, x = seen.as_abstraction().concrete, rod.at_rest(25, 2)
    z = np.concatenate([seen.small.state(x)[:1], [5.0, 5.0]])
    w = E.disturbance.support.sample(np.random.default_rng(0), 1)[0]
    assert E.disturbance.support.contains(w) and len(w) == bool(heater) + len(points)
    pair = (w[:1] if heater else None, w[bool(heater) :] if points else None)
    for a, b in zip(E.step((x, z), [5.0], w), E.step((x, z), [5.0], pair)):
        if isinstance(a, RodState):
            a, b = rod.output_map(a), rod.output_map(b)
        np.testing.assert_array_equal(a, b)
    if heater:
        assert rod.disturbance.support.contains([0.5])
    none = see_small_system(small_system(_rod(heater_error=0), memory=2)).as_abstraction().concrete
    with pytest.raises(ValueError, match="one error per sensor"):  # not two values of the heater
        see_small_system(small_system(_rod(), memory=2)).as_abstraction().concrete.step(
            (x, z), [5.0], (0.5, -0.5)
        )
    with pytest.raises(ValueError, match="no disturbance"):
        none.step((x, z), [5.0], [0.1])


def test_limits_touched_exactly():
    """Errors near the rounding errors: the proven error still holds, with the worst heater and the
    worst readings, and estimates that start at once do so."""
    for heater, noise, memory in ((0.0, 0.0, 25), (1e-12, 0.0, 25), (0.5, 0.1, 2)):
        rod = _rod(heater_error=heater)
        small = small_system(rod, memory=memory)
        assert small.error >= 1e-13 * 5
        for sign in (-1, 1):
            seen = see_small_system(small, [1.0], noise)
            x = rod.profile(20 + 5 * sign)
            for k in range(memory):
                x = rod.step(x, 5.0 * (-1) ** k, [sign * heater] if heater else None)
            est = seen.start(x.inputs[::-1][:memory], seen.read(x, [sign * noise]))
            assert est.ready
            for k in range(30):
                u = 5.0 * (-1) ** (k // 3)
                x = rod.step(x, u, [sign * heater] if heater else None)
                est.observe([u], seen.read(x, [sign * noise]))
                assert abs(seen.small.state(x)[0] - est.state[0]) <= seen.slow_error[0]
                assert abs(rod.output_map(x) - seen.system.C @ est.state)[0] <= seen.error
                y = small.system.C @ seen.small.state(x)[: small.system.n_x]
                assert abs(rod.output_map(x) - y)[0] <= small.error


@pytest.mark.parametrize("patterns, memory", [(2, 18), (2, 25), (1, 70), (1, 150)])
@pytest.mark.parametrize("points", [[], [1.0]])
def test_long_memories_leave_only_rounding_errors(patterns, memory, points):
    rod = _rod(heater_error=0.0)
    small = small_system(rod, patterns=patterns, memory=memory)
    seen = see_small_system(small, points, 0.0)
    x = rod.profile(25)
    for k in range(memory):
        x = rod.step(x, 5.0 * (-1) ** (k // 2))
    est = seen.start(x.inputs[::-1][:memory], seen.read(x))
    assert est.ready
    for k in range(20):
        x = rod.step(x, 5.0 * (-1) ** (k // 3))
        est.observe([x.inputs[-1]], seen.read(x))
        gap = np.abs(seen.small.state(x)[:patterns] - est.state[:patterns])
        assert np.all(gap <= seen.slow_error)


def test_a_gain_that_mixes_patterns_without_a_heater_error():
    small = small_system(_rod(heater_error=0.0), patterns=2, memory=6)
    seen = see_small_system(small, [1.0], 0.0, gain=[[0.2], [-0.3]])
    past = [5.0] * 6
    assert seen.start(past, [0.0]).ready and np.all(np.isfinite(seen.slow_error))


def test_several_patterns_ready_with_the_first_reading():
    rod = _rod(heater_error=1e-12, period=3.0)
    small = small_system(rod, patterns=3, memory=6)
    seen = see_small_system(small, [0.48, 0.32, 0.29], 0.0)
    x = rod.at_rest(25, 6)
    assert seen.start([5.0] * 6, seen.read(x)).ready


def test_chain_from_thermometers_to_a_grid():
    rod = _rod(inputs=np.linspace(15, 25, 5))
    seen = see_small_system(small_system(rod, memory=2), [1.0], 0.1, gain=0)
    grid = product_grid(seen.system, 40)
    chain = compose(seen.as_abstraction(), grid.as_abstraction())
    answer = carry_over("safety", chain, "control", inputs=())
    assert answer and answer.margin.epsilon == pytest.approx(seen.error)
    assert answer.guarantee(chain, "safety").status == "new_unproven"
    plain = compose(
        seen.small.as_abstraction(), product_grid(seen.small.system, 40).as_abstraction()
    )
    assert carry_over("safety", plain, "control", inputs=())


def test_without_a_heater_error_nothing_changes():
    a, b = _rod(heater_error=0.0), HeatedRod(1.0, 0.1, 1.0, (15, 25), [15, 25])
    assert a.disturbance is None and "heater_error" not in a.to_dict()
    assert a.patterns().push is None and small_system(a, memory=2).system.disturbance is None
    seen = see_small_system(small_system(b, memory=2), [1.0], 0.1)
    # the known inputs are enough: nothing jumps, and one reading gives the start
    assert seen.estimator.gain[0, 0] == 0 and seen.slow_error == pytest.approx([0.175], abs=1e-3)
    assert seen.start([5.0, 5.0], [5.0 - 1.341]).ready
    blind = see_small_system(small_system(b, memory=2))  # 0.7813^2 of the start is left
    assert blind.slow_error == pytest.approx([3.8865], abs=1e-3)
    assert blind.start([5.0, 5.0], []).ready
    assert _rod().to_dict()["heater_error"] == 0.5


def test_wrong_use():
    rod = _rod()
    small = small_system(rod, memory=2)
    seen = see_small_system(small, [1.0], 0.1)
    x = rod.at_rest(25, 2)

    class Other:
        name = "no other points"

        def reduce(self, equation):
            s = SlowPatterns(memory=1).reduce(equation)
            return SmallSystem(s.equation, s.system, 1, 1, s.errors, self)

    good = dict(decay=[0.5], steady=[[1]], values=[[1]], size=[1], gain=[[1]], rest=float, push=[1])
    for call, error, words in (
        (lambda: _rod(heater_error=-1), ValueError, "heater_error"),
        (lambda: rod.step(x, 5.0, [0.6]), ValueError, "wrong by at most"),
        (lambda: RodState([0.0], (1.0,), ((0.0,), (0.0,))), ValueError, "one entry per input"),
        (lambda: PatternExpansion(**good), ValueError, "go together"),
        (lambda: PatternExpansion(**{**good, "push": [1, 2]}, pushed=float), ValueError, "one"),
        (lambda: see_small_system(small_system(rod, patterns=0, memory=5)), ValueError, "slow"),
        (lambda: see_small_system(small, [1.0], -1), ValueError, "reading_error"),
        (lambda: see_small_system(small, error=0.1), ValueError, "need not stay"),
        (lambda: see_small_system(small, [2.0], 0.1), ValueError, "points must lie"),
        (lambda: see_small_system(small, [1.0], 0.1, gain=5), ValueError, "no largest error"),
        (lambda: see_small_system(small_system(rod, Other()), [1.0]), TypeError, "other points"),
        (lambda: seen.read(x, [0.2]), ValueError, "within its limit"),
        (lambda: seen.start([5.0, 1.0], [0.0]), ValueError, "last inputs"),
        (lambda: seen.start([5.0, 5.0], [np.nan]), ValueError, "must be read"),
        (lambda: seen.start([5.0, 5.0], [0.0]).observe([25.0], [0.0]), ValueError, "not an input"),
        (lambda: small_system(rod, precision=0.1), ValueError, "disturbance alone"),
    ):
        with pytest.raises(error, match=words):
            call()
    assert not RodProfiles(5.0, rod.input_space, 0, 0.1).contains(rod.step(x, 5.0, [0.5]))
    assert isinstance(seen.estimator, LinearEstimator)


def test_example():
    out = _example().main()
    assert out["blind"] == pytest.approx(0.6366, abs=1e-4)
    assert out["seen"] == pytest.approx(0.3117, abs=2e-4)
    assert out["ready"] == 100 and out["worst"] <= out["range"]
