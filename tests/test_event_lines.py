"""Finite models whose steps end on grid lines (Ding, Hashimoto, Takai 2023; R-0276), the
epidemic entry ``sirs_epidemic`` and the event method ``ddma.event_steps.reach``."""

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks
from ddma.benchmarks import sirs_epidemic as se
from ddma.comparison import Budget, compare, knowledge, sampled_entry
from ddma.core import Box, EventRule, RateFlow, event_steps
from ddma.core.relation.relations import RelationError
from ddma.methods.event_lines import (
    LineTrigger,
    build_line_abstraction,
    line_system,
    reach_and_stay,
)

U3 = [[u] for u in se.RATES]
PLANE = Box([0.0, 0.0], [1.0, 1.0])


def drift(x, x_hat, u):
    """x1 moves at the speed u, x2 at the speed 1/2."""
    return np.stack([u[:, 0], np.full(len(x), 0.5)], axis=1)


@pytest.fixture(scope="module")
def rows():
    X = Box([-4.0, -4.0], [4.0, 4.0])
    return build_line_abstraction(drift, X, [1, 1], 0, [[2.0], [0.0]], [1, 2], dt=0.01, horizon=3)


# ------------------------------------------------------------------ by hand
def test_steps_by_hand(rows):
    # from the line x1 = 0, |x2| <= 1/2: at speed 2 the line x1 = 1 comes after 1/2; then x2
    # lies in [-1/4, 3/4], which meets the cells [-1/2, 1/2] and [1/2, 3/2]
    q = rows.state_of([0.0, 0.0])
    T = rows.transitions
    assert rows.inputs.tolist() == [[2, 1], [2, 2], [0, 1], [0, 2]]
    assert set(T.successors(q, 0)) == {rows.state_of([1.0, 0.0]), rows.state_of([1.0, 1.0])}
    assert 0.48 <= rows.shortest[q, 0] <= 0.5 <= rows.longest[q, 0] <= 0.52
    # two lines away: after 1, x2 in [0, 1]
    assert set(T.successors(q, 1)) == {rows.state_of([2.0, 0.0]), rows.state_of([2.0, 1.0])}
    # from the start box |x1| <= 1/2 the same line comes after 1/4 to 3/4
    s = rows.state_of([0.0, 0.0], start=True)
    assert s == q + rows.n_points
    assert 0.23 <= rows.shortest[s, 0] <= 0.25 and 0.75 <= rows.longest[s, 0] <= 0.77
    assert set(T.successors(s, 0)) == set(T.successors(q, 0))
    # without motion no event comes, and a step off the grid is disabled
    assert not rows.enabled[:, 2:].any()
    assert not rows.enabled[rows.state_of([4.0, 0.0]), 0]


def test_the_core_steps_agree(rows):
    lo, hi = rows.cell_boxes()
    lo[rows.n_points :] += 1e-6  # halfway between two lines belongs to the lower one
    rule = EventRule(LineTrigger(0, 1.0), shortest=0.1, longest=3.0)
    flow = RateFlow(lambda u: [float(u[0]), 0.5])
    s = event_steps(flow, rule, lo, hi, np.array([2.0, 1.0]), pieces=290)
    on = rows.enabled[:, 0]
    np.testing.assert_allclose(s.shortest[on], rows.shortest[on, 0], atol=0.03)
    np.testing.assert_allclose(s.longest[on], rows.longest[on, 0], atol=0.03)


def test_line_trigger():
    t = LineTrigger(0, 0.1)
    u = np.array([[7.0, 2.0]])
    down, up = t.lines([[0.32, 0]], u)  # nearest line 0.3, two steps away
    np.testing.assert_allclose([down[0], up[0]], [0.1, 0.5])
    assert t.holds([[0.5, 0]], [[0.32, 0]], u)[0] and not t.holds([[0.49, 0]], [[0.32, 0]], u)[0]
    assert t.holds([[0.1, 0]], [[0.32, 0]], u)[0]
    assert t == pickle.loads(pickle.dumps(t)) and t != LineTrigger(1, 0.1)
    assert len({t, LineTrigger(0, 0.1)}) == 1 and "0.1" in t.describe()
    with pytest.raises(ValueError):
        t.lines([[0.3, 0]], [[7.0, 0.0]])
    with pytest.raises(ValueError):
        LineTrigger(0, 0.0)


def test_state_numbers_and_restriction(rows):
    assert rows.state_of([9.0, 0.0]) == -1
    with pytest.raises(ValueError):
        rows.state_of([0.3, 0.0])
    lo, hi = rows.cell_boxes()
    N = rows.n_points
    assert np.all(hi[:N, 0] == lo[:N, 0]) and np.allclose(hi[N:] - lo[N:], 1)
    inner = rows.restrict(Box([-4, -4], [1, 4]))
    q = rows.state_of([0.0, 0.0])
    assert inner.enabled[q, 0] and not inner.enabled[q, 1]  # x1 = 2 is outside
    # the state at x2 = 4.5 or higher at the end of the step
    assert not inner.enabled[rows.state_of([0.0, 4.0]), 0]
    assert inner.stays_in is not None and not np.any(inner.enabled & ~rows.enabled)


@pytest.mark.parametrize(
    "change",
    [{"lines": [0]}, {"lines": [1.5]}, {"eta": [1, 0]}, {"axis": 2}, {"dt": 5.0},
     {"X": Box([0.2, 0.2], [0.4, 0.4])}],
)  # fmt: skip
def test_refuses(change):
    kw = dict(X=Box([-4.0, -4.0], [4.0, 4.0]), eta=[1, 1], axis=0, inputs=[[1.0]], lines=[1],
              dt=0.1, horizon=3.0)  # fmt: skip
    with pytest.raises(ValueError):
        build_line_abstraction(drift, **{**kw, **change})


def test_stay_keeps_in_both_boxes():
    # x2 rises to about 0.98 between two readings: allowed by the target, not by the safe set
    def bump(x, x_hat, u):
        v = -20 * x[:, 1] + 20 * np.sin(np.pi * x[:, 0]) ** 2
        return np.stack([u[:, 0], v], axis=1)

    X = Box([-3.0, -3.0], [3.0, 3.0])
    A = build_line_abstraction(bump, X, [1, 1], 0, [[1.0], [-1.0]], [1], dt=0.01, horizon=3)
    q = A.state_of([0.0, 0.0])
    safe, target = Box([-3.0, -1.0], [3.0, 0.7]), Box([-3.0, -1.0], [3.0, 2.0])
    assert reach_and_stay(A, target, target).stay[q]
    assert not reach_and_stay(A, safe, target).stay[q]


# ------------------------------------------------------------------ the epidemic
@pytest.mark.parametrize("d", [se.decomposition, se.tight_decomposition])
def test_decomposition_functions(d):
    rng = np.random.default_rng(0)
    x, y, z = (rng.uniform(0, 1, (400, 2)) for _ in range(3))
    u = rng.choice(se.RATES, (400, 1))
    np.testing.assert_allclose(d(x, x, u), se.vector_field(x, u), atol=1e-14)
    for i in (0, 1):
        up = x.copy()
        up[:, 1 - i] += z[:, 1 - i]  # the other coordinate grows: d_i does not fall
        assert np.all(d(up, y, u)[:, i] >= d(x, y, u)[:, i] - 1e-14)
        assert np.all(d(x, y + z, u)[:, i] <= d(x, y, u)[:, i] + 1e-14)


@pytest.mark.parametrize("d", [se.decomposition, se.tight_decomposition])
def test_first_theorem_needs_both_lines(d):
    # the source's condition (i) looks only at the upper line. Both bounds reach I = 0.04
    # without the lower line having been excluded, yet some runs reach I = 0.02 first
    A = build_line_abstraction(
        d, Box([0.35, 0.0], [0.80, 0.06]), [0.001, 0.01], 1, [[0.26]], [1],
        region=PLANE, exists=se.exists, dt=0.05, horizon=100,
    )  # fmt: skip
    q = A.state_of([0.431, 0.03])
    ends = A.points[A.transitions.successors(q, 0)][:, 1]
    assert np.unique(np.round(ends, 9)).tolist() == [0.02, 0.04]
    S = line_system(benchmarks.get("sirs_epidemic").system, 1, 0.01, 0.05, 100.0, resolution=2000)
    x, t = S.dynamics.run([[0.4305, 0.03], [0.4315, 0.03]], [[0.26, 1.0]] * 2)
    np.testing.assert_allclose(x[:, 1], [0.02, 0.04], atol=1e-9)
    assert 20 < t[0] < 21 and 60 < t[1] < 70


@pytest.fixture(scope="module")
def epidemic():
    return build_line_abstraction(
        se.tight_decomposition, se.SAFE, [0.01, 0.01], 1, U3, [1, 2, 3],
        region=PLANE, exists=se.exists, dt=0.1, horizon=300,
    )  # fmt: skip


def test_runs_follow_the_model(epidemic):
    A, rng = epidemic, np.random.default_rng(3)
    S = line_system(benchmarks.get("sirs_epidemic").system, 1, 0.01, 0.01, 300.0, resolution=3000)
    pairs = np.argwhere(A.enabled)
    pairs = pairs[rng.choice(len(pairs), 300, replace=False)]
    lo, hi = A.cell_boxes()
    x = rng.uniform(lo[pairs[:, 0]], hi[pairs[:, 0]])
    ok = se.exists(x)
    pairs, x = pairs[ok], x[ok]
    y, t = S.dynamics.run(x, A.inputs[pairs[:, 1]])
    assert len(x) > 200
    for (q, p), end, dur in zip(pairs, y, t):
        end[1] = np.round(end[1], 9)
        a, b = lo[A.transitions.successors(q, p)], hi[A.transitions.successors(q, p)]
        assert np.any(np.all((end >= a - 1e-6) & (end <= b + 1e-6), axis=1))
        assert A.shortest[q, p] - 0.02 <= dur <= A.longest[q, p] + 0.02
        assert np.all(end >= A.path_lo[q, p] - 1e-6) and np.all(end <= A.path_hi[q, p] + 1e-6)


def test_reach_and_stay(epidemic):
    c = reach_and_stay(epidemic, se.SAFE, se.TARGET)
    N = epidemic.n_points
    assert c.stay[:N].any() and not np.any(c.stay & ~c.winning)
    assert all(c.winning[epidemic.state_of(s, start=True)] for s in se.STARTS)
    assert np.all(np.isfinite(c.time) == c.winning)
    # the closed loop keeps to the bound, then stays
    S = line_system(benchmarks.get("sirs_epidemic").system, 1, 0.01, 0.01, 300.0, resolution=3000)
    x, clock, first, bound = np.array(se.STARTS[2]), 0.0, True, None
    bound = c.time[epidemic.state_of(x, start=True)]
    there = None
    for _ in range(25):
        if not first and there is None and c.stay[epidemic.state_of(x)]:
            there = clock
        u = c.fastest(x, start=first)
        y, t = S.dynamics.run(x[None], u[None])
        x, clock, first = np.array([y[0, 0], np.round(y[0, 1], 9)]), clock + t[0], False
        assert se.SAFE.contains(x[None])[0]
        assert there is None or se.TARGET.contains(x[None])[0]
    assert there is not None and there <= bound + 0.1
    assert c.fastest([0.46, 0.9], start=True) is None and len(c.inputs([0.46, 0.9], True)) == 0
    names = [r for g in (c.guarantee, c.time_guarantee) for r in g.results]
    assert "R-0276" in names and "R-0067" in names


def test_reproduction_numbers():
    path = Path(__file__).parents[1] / "reproductions" / "arxiv2023_ding.py"
    spec = importlib.util.spec_from_file_location("arxiv2023_ding", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    A = m.model(se.decomposition)
    c = reach_and_stay(
        A, se.SAFE, se.TARGET,
        safe_states=m.interior(A, 0.45, 0.10), target_states=m.interior(A, 0.60, 0.05),
    )  # fmt: skip
    N = A.n_points
    assert int(c.stay[:N].sum()) == 138 and int(c.winning[:N].sum()) == 432
    assert all(c.winning[A.state_of(s, start=True)] for s in se.STARTS)


# ------------------------------------------------------------------ the comparison
def test_knowledge_of_the_epidemic():
    s = sampled_entry(benchmarks.get("sirs_epidemic"))
    G = knowledge(s).growth_bound
    assert G is not None and not G.certified
    rng = np.random.default_rng(1)
    r = np.array([0.02, 0.01])
    c = rng.uniform(se.SAFE.lo + r, se.SAFE.hi - r, (300, 2))
    x, u = c + rng.uniform(-1, 1, c.shape) * r, rng.choice(se.RATES, (300, 1))
    gap = np.abs(s.system.step(x, u) - s.system.step(c, u))
    assert np.all(gap <= np.array([G(r, v) for v in u]) + 1e-9)


@pytest.fixture(scope="module")
def runs():
    names = ["ddma.event_steps.reach", "ddma.symbolic.flow_bound",
             "ddma.symbolic.bounded_derivatives.estimated.reach"]  # fmt: skip
    b = Budget(n_data=2000, cells=40, n_test=1000, options={"event_longest": 20})
    return {r.method: r for r in compare(["sirs_epidemic"], names, b, raise_errors=True).runs}


def test_event_method_in_the_comparison(runs):
    r = runs["ddma.event_steps.reach"]
    m = r.metrics
    assert r.status == "ok", r.message
    assert m["winning_fraction"] > runs["ddma.symbolic.flow_bound"].metrics["winning_fraction"]
    assert m["reach_violation_rate"] == 0.0 and m["time_bound_violation_rate"] == 0.0
    # a finite input set is used as it is, by every method on the shared grid
    assert m["n_abstract_inputs"] == 9
    assert runs["ddma.symbolic.flow_bound"].metrics["n_abstract_inputs"] == 3


def test_event_controller_with_memory():
    from ddma.comparison import Context, get_method
    from ddma.comparison._core import MethodContext, MethodView, SampleMeter
    from ddma.core import Abstraction

    m = get_method("ddma.event_steps.reach")
    b = Budget(cells=40, options={"event_longest": 6, "event_thresholds": [2]})
    ctx, meter = Context(benchmarks.get("sirs_epidemic"), b), SampleMeter(None)
    view = MethodView(ctx.benchmark, m.access, ctx.rng("simulator-disturbance"), meter)
    out = m.run(view, MethodContext(ctx, meter))
    c = out.result
    x = np.array([0.8, 0.055])
    x0, p, n = memory = c.start(x)
    assert n == 0 and np.array_equal(x0, x)
    u, a = c.choose(x, memory)
    assert a == p and any(np.allclose(u, v) for v in U3)
    assert c.update(memory, a, x, x + 1e-6)[2] == 1  # not changed enough: same reading
    new = c.update((x, p, 5), a, x, x + 1e-6)  # the longest wait is over
    assert new[2] == 0 and np.array_equal(new[0], x + 1e-6)
    with pytest.raises(RelationError):
        c.update(memory, a, x, np.array([0.1, 0.9]))
    assert c.start([0.1, 0.9]) is None and c.choose(x, None) == (None, None)
    assert np.isinf(c.steps_bound([[0.1, 0.9]])[0])
    record = out.record()
    assert isinstance(record, Abstraction)
