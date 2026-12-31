"""Speed margin between sampling instants (R-0065, after Liu 2021 Prop. 3): the margin, the
strengthened specifications and the harness option ``between_samples``."""

from dataclasses import replace

import numpy as np
import pytest

from ddma.benchmarks import get, vehicle_maze
from ddma.comparison import Budget, compare, default_budget
from ddma.comparison._between import _ltl_roles, between_samples_checks, derived_entry
from ddma.comparison._core import Context, sampled_entry
from ddma.core import ContinuousTime, LinearSystem
from ddma.core.geometry.sets import Box, EmptySet, UnionSet
from ddma.core.guarantee.intersample import (
    SpeedMargin,
    erode,
    grow,
    speed_bound,
    speed_margin,
    walls,
)

ON = {"between_samples": "speed_margin"}


def _on(bid, preset="quick"):
    b = default_budget(bid, preset)
    return replace(b, options={**b.options, **ON})


def test_vehicle_speed_bound_is_the_supremum():
    # U = [-1, 1]^2: speed 1 / cos(arctan(tan(1) / 2)), turning rate tan(1)
    s = get("vehicle_reach_kazemi").system
    v = speed_bound(s, Box([0, 0, -4], [10, 10, 4]))
    s_max = 1.0 / np.cos(np.arctan(np.tan(1.0) / 2.0))
    assert v == pytest.approx([s_max + 0.01, s_max, np.tan(1.0)])
    # no sampled (x, u) exceeds it, and the corners of U reach it
    rng = np.random.default_rng(0)
    x = rng.uniform([0, 0, -4], [10, 10, 4], size=(20_000, 3))
    u = rng.uniform(-1, 1, size=(20_000, 2))
    w = rng.uniform([-0.01, 0, 0], [0.01, 0, 0], size=(20_000, 3))
    f = np.abs(vehicle_maze.dynamics(x, u, w))
    assert np.all(f <= v + 1e-12)
    corner = np.abs(vehicle_maze.vector_field([[0, 0, 0]], [[1, 1]]))[0]
    assert corner[2] == pytest.approx(v[2])


def test_vehicle_margin_matches_the_agreed_numbers():
    # the numbers put to Anas on 2026-12-14: 0.19 in x and y, Liu's single number 0.235
    b = get("vehicle_reach_kazemi")
    m = speed_margin(b.system, b.sets["X"], 0.3)
    assert isinstance(m, SpeedMargin)
    expected = [(1.2674 + 0.01) * 0.15, 1.2674 * 0.15, 1.5574 * 0.15]
    assert m.margin == pytest.approx(expected, abs=1e-3)
    assert max(m.speed) * 0.15 + 0.01 * 0.15 == pytest.approx(0.235, abs=1e-3)


def test_margin_holds_along_exact_trajectories():
    # every state between two instants is within the margin of the nearer instant's state
    b = get("vehicle_reach_kazemi")
    m = speed_margin(b.system, b.sets["X"], 0.3)
    rng = np.random.default_rng(1)
    x0 = rng.uniform([0, 0, -3], [10, 10, 3], size=(500, 3))
    u = rng.choice([-1.0, -0.6, 0.0, 0.6, 1.0], size=(500, 2))
    w = np.column_stack([rng.uniform(-0.01, 0.01, 500), np.zeros(500), np.zeros(500)])
    x1 = vehicle_maze.flow(x0, u, 0.3, w)
    worst = np.zeros(3)
    for t in np.linspace(0.0, 0.3, 61):
        xt = vehicle_maze.flow(x0, u, t, w)
        near = x0 if t <= 0.15 else x1
        worst = np.maximum(worst, np.abs(xt - near).max(axis=0))
    assert np.all(worst <= m.margin + 1e-12)


def _ct_linear(A, B=None, U=None, E=None, W=None):
    from ddma.core import Uncertainty

    n = len(A)
    if B is None:  # no input: one input fixed at 0
        B, U = np.zeros((n, 1)), Box([0.0], [0.0])
    return LinearSystem(
        A=np.asarray(A, float),
        B=np.asarray(B, float),
        state_space=Box(-np.inf * np.ones(n), np.inf * np.ones(n)),
        input_space=U,
        E=None if E is None else np.asarray(E, float),
        disturbance=None if W is None else Uncertainty(support=W),
        time=ContinuousTime(),
    )


def test_linear_speed_bound_is_exact():
    A = [[-1.0, 2.0], [0.5, -3.0]]
    s = _ct_linear(A, B=[[1.0], [0.0]], U=Box([-1], [2]))
    region = Box([0, -1], [1, 2])
    v = speed_bound(s, region)
    # brute force over the vertices
    best = np.zeros(2)
    for x1 in (0, 1):
        for x2 in (-1, 2):
            for u in (-1, 2):
                f = np.asarray(A) @ [x1, x2] + [u, 0]
                best = np.maximum(best, np.abs(f))
    assert v == pytest.approx(best)


def test_linear_margin_region_contains_one_period():
    # first exit: the region Y = X + rho with rho > v(Y) tau
    A = [[-2.0, 1.0], [1.0, -2.0]]
    s = _ct_linear(A, B=np.eye(2), U=Box([-1, -1], [1, 1]))
    X = Box([0, 0], [1, 1])
    m = speed_margin(s, X, 0.1)
    assert isinstance(m, SpeedMargin)
    rho_lo = X.lo - m.region.lo
    assert np.all(m.speed * 0.1 < rho_lo)
    assert np.all(speed_bound(s, m.region) == pytest.approx(m.speed))
    # simulated: trajectories from X stay in Y over one period and within the margin
    from scipy.linalg import expm

    rng = np.random.default_rng(2)
    for _ in range(200):
        x = rng.uniform(0, 1, 2)
        u = rng.choice([-1.0, 1.0], 2)
        xs = []
        for t in np.linspace(0, 0.1, 21):
            # x(t) = e^{At} x + A^{-1}(e^{At} - I) u
            E = expm(np.asarray(A) * t)
            xs.append(E @ x + np.linalg.solve(np.asarray(A), (E - np.eye(2)) @ u))
        xs = np.asarray(xs)
        assert np.all(m.region.contains(xs))
        near = np.where(np.linspace(0, 0.1, 21)[:, None] <= 0.05, xs[0], xs[-1])
        assert np.all(np.abs(xs - near) <= m.margin + 1e-12)


def test_no_margin_without_a_finite_bound():
    s = _ct_linear([[0.0, 1.0], [-1.0, 0.0]])
    assert "no finite speed bound" in speed_margin(s, Box([-np.inf, 0], [0, 1]), 0.1)
    from ddma.core import ContinuousTimeSystem

    other = ContinuousTimeSystem(lambda x, u, w: x, Box([0], [1]), Box([0], [1]))
    assert "no speed bound is known" in speed_margin(other, Box([0], [1]), 0.1)
    # a bound that grows too fast with the region never settles
    fast = _ct_linear([[20.0]])
    assert "did not settle" in speed_margin(fast, Box([1], [2]), 0.1, max_rounds=30)


def test_grow_erode_walls():
    m = [0.1, 0.2]
    b = Box([0, 0], [1, 1])
    assert grow(b, m) == Box([-0.1, -0.2], [1.1, 1.2])
    assert erode(b, m) == Box([0.1, 0.2], [0.9, 0.8])
    assert isinstance(erode(Box([0, 0], [0.1, 1]), m), EmptySet)
    u = UnionSet([b, Box([2, 0], [3, 1])])
    assert grow(u, m).contains([[1.05, 0.5], [1.5, 0.5]]).tolist() == [True, False]
    assert erode(u, m).contains([[0.05, 0.5], [0.5, 0.5]]).tolist() == [False, True]
    slabs = walls(Box([0, -np.inf], [1, np.inf]), Box([0, 0], [1, 5]), m)
    assert len(slabs) == 2
    assert slabs[0] == Box([0, 0], [0.1, 5]) and slabs[1] == Box([0.9, 0], [1, 5])
    with pytest.raises(TypeError):
        grow(object(), m)


def test_ltl_roles():
    assert _ltl_roles("G !avoid & G F target1 & G F target2") == {
        "avoid": "grow",
        "target1": "keep",
        "target2": "keep",
    }
    assert _ltl_roles("!a U (p & !a)") == {"a": "grow", "p": "keep"}
    # plain !a U p is refused: the instant reaching p (kept) may lie within the margin of a
    assert "not covered" in _ltl_roles("!a U p")
    assert "not covered" in _ltl_roles("G (p -> F q)")
    assert "both avoided and visited" in _ltl_roles("G !a & F a")


def test_derived_maze_entry():
    b = get("vehicle_reach_kazemi")
    ctx = Context(b, _on(b.id))
    assert ctx.between_samples_reason is None
    d = ctx.benchmark
    assert d.id == b.id and "all_times" in d.tags
    info = d.setup["between_samples"]
    assert info["margin"] == pytest.approx([0.1916, 0.1901, 0.2336], abs=1e-3)
    assert d.spec.sets["target"] == b.spec.sets["target"]  # targets are not shrunk
    avoid = d.spec.sets["avoid"]
    # grown walls: 0.19 next to an obstacle is avoided now, 0.3 away is not
    assert avoid.contains([[1.2 + 0.18, 5.0, 0.0], [1.2 + 0.3, 5.0, 0.0]]).tolist() == [True, False]
    # the outer walls count: the source's start (0, 1.2, 0) lies on X's edge
    assert avoid.contains([[0.0, 1.2, 0.0]]).tolist() == [True]
    # the orientation has no wall
    assert not avoid.contains([[5.5, 9.5, 3.5]]).tolist()[0]


def test_patrol_entry_has_no_outer_walls_but_grown_obstacles():
    b = get("vehicle_patrol_reissig")
    d = Context(b, _on(b.id)).benchmark
    assert d.spec.sets["target1"] == b.spec.sets["target1"]
    assert d.spec.sets["avoid"].contains([[1.0 - 0.18, 5.0, 0.0]]).tolist() == [True]


@pytest.mark.parametrize(
    "bid, why",
    [
        ("vehicle_ct_saoud", "numerical"),
        ("dcdc_boost", "numerical"),
        ("building_bds01", "no finite speed bound"),
        ("lorenz_tac", "'approximation' scheme"),
        ("scalar_map_tac", "not a sampled continuous-time system"),
    ],
)
def test_where_the_check_does_not_apply(bid, why):
    b = get(bid)
    ctx = Context(b, _on(bid))
    assert why in ctx.between_samples_reason


def test_unknown_check():
    b = get("vehicle_reach_course")
    with pytest.raises(ValueError, match="unknown check"):
        derived_entry(b, sampled_entry(b), "telepathy")
    assert "speed_margin" in between_samples_checks()


def test_compare_reports_both_runs_and_is_off_by_default():
    bid = "vehicle_reach_course"
    method = "ddma.symbolic.bounded_derivatives.reach"
    off = compare([bid], [method], {bid: default_budget(bid)})
    assert [r.benchmark for r in off.runs] == [bid]
    on = compare([bid, "lorenz_tac"], [method], {bid: _on(bid), "lorenz_tac": _on("lorenz_tac")})
    labels = [r.benchmark for r in on.runs]
    assert labels == [bid, bid + ".all_times", "lorenz_tac"]  # discrete time: one run only
    plain, timed = on.runs[0], on.runs[1]
    assert plain.status == "ok" and timed.status == "ok"
    assert plain.metrics.get("winning_fraction") == off.runs[0].metrics.get("winning_fraction")
    assert "between them" not in plain.guarantee.time_scope
    assert "between them (speed margin" in timed.guarantee.time_scope
    assert "speed_bound" in timed.guarantee.assumptions
    assert "R-0065" in timed.guarantee.results and timed.guarantee.status == "new_unproven"
    assert "liu2021closing" in {c.key for c in timed.guarantee.sources}
    assert "strengthened by the speed margin" in timed.message
    # the usual run keeps the usual budget (its stored key is unchanged)
    assert "between_samples" not in plain.budget.options


def test_not_applicable_runs_say_why():
    bid = "vehicle_ct_saoud"
    res = compare([bid], ["ddma.symbolic.bounded_derivatives"], {bid: _on(bid)})
    timed = [r for r in res.runs if r.benchmark.endswith(".all_times")]
    assert timed and all(r.status == "not_applicable" for r in timed)
    assert "between sampling instants: sampled with a 'numerical' scheme" in timed[0].message


def test_budget_option_is_part_of_the_store_key(tmp_path):
    from ddma.comparison import get_method
    from ddma.comparison._store import run_key

    bid = "vehicle_reach_course"
    m = get_method("ddma.symbolic.bounded_derivatives.reach")
    k_off = run_key(m, Context(get(bid), default_budget(bid)))
    k_on = run_key(m, Context(get(bid), _on(bid)))
    assert k_off != k_on
    assert isinstance(Budget(options=ON).options["between_samples"], str)


def test_ltl_entry_without_a_set_for_an_avoided_proposition():
    from ddma.benchmarks import Specification

    b = get("vehicle_patrol_reissig")
    spec = Specification("ltl", {"target1": b.spec.sets["target1"]}, formula="G !wall & F target1")
    bad = replace(b, spec=spec)
    _, why = derived_entry(bad, sampled_entry(bad), "speed_margin")
    assert "names no set for wall" in why


def test_unbounded_vehicle_disturbance_gives_no_margin():
    from ddma.core import Uncertainty

    class Law:
        def sample(self, rng, n):
            return rng.normal(size=(n, 3))

    s = replace(get("vehicle_reach_kazemi").system, disturbance=Uncertainty(distribution=Law()))
    assert np.all(np.isinf(vehicle_maze.speed_bound(s)))
    assert "no finite speed bound" in speed_margin(s, Box([0, 0, -4], [10, 10, 4]), 0.3)


def test_discrete_time_linear_system_has_no_speed():
    from ddma.core import DiscreteTime

    s = replace(_ct_linear([[0.0, 1.0], [-1.0, 0.0]]), time=DiscreteTime(0.1))
    assert speed_bound(s, Box([0, 0], [1, 1])) is None


def test_a_failing_check_is_reported_not_raised():
    from ddma.comparison import register_between_samples

    def broken(original, sampled):
        raise RuntimeError("boom")

    register_between_samples("broken_for_test", broken)
    try:
        bid = "vehicle_reach_course"
        b = default_budget(bid)
        bb = replace(b, options={**b.options, "between_samples": "broken_for_test"})
        ctx = Context(get(bid), bb)
        assert "failed: RuntimeError: boom" in ctx.between_samples_reason
    finally:
        from ddma.comparison._between import _CHECKS

        _CHECKS.pop("broken_for_test", None)


def test_all_times_runs_are_found_in_the_store(tmp_path):
    bid = "vehicle_reach_course"
    method = "ddma.symbolic.bounded_derivatives.reach"
    first = compare([bid], [method], {bid: _on(bid)}, store=tmp_path)
    second = compare([bid], [method], {bid: _on(bid)}, store=tmp_path)
    assert [r.benchmark for r in second.runs] == [bid, bid + ".all_times"]
    for a, b in zip(first.runs, second.runs):
        assert a.metrics.get("winning_fraction") == b.metrics.get("winning_fraction")
    timed = second.runs[1]
    assert "between them (speed margin" in timed.guarantee.time_scope
    # one stored run per label, not a new copy on each call
    assert len(list((tmp_path / (bid + ".all_times")).rglob("run.json"))) == 1
    from ddma.comparison import ResultStore

    store = ResultStore(tmp_path)
    entry = store.entries(benchmark=bid + ".all_times")[0]
    again = store.reevaluate(entry)
    assert again.benchmark == bid + ".all_times"
    assert "between them" in again.guarantee.time_scope
