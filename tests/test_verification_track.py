"""Model-reduction track: output ranges, ARCH-COMP verification entries, the
``output_verification`` task and the balanced-truncation methods registered for it."""

import itertools

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.benchmarks import Specification
from ddma.benchmarks.arch_linear import zoh
from ddma.core import Box, DiscreteTime, LinearSystem
from ddma.methods.reachability import OutputRange, linear_output_range

pytest.importorskip("scipy")

from ddma.comparison._verification import (  # noqa: E402
    evaluate_output_verification,
    exact_range,
    horizon_steps,
)
from ddma.methods.reduction import balanced_truncation, error_range  # noqa: E402

ARCH = ["building_bds01", "building_bdu01", "iss_iss01", "iss_isu01"]


def _random_stable(rng, n, m, p):
    A = rng.normal(size=(n, n))
    A *= 0.9 / max(abs(np.linalg.eigvals(A)))
    return A, rng.normal(size=(n, m)), rng.normal(size=(p, n))


def _corner_runs(A, B, C, X0, U, steps, D=None):
    """Outputs of every run from a corner of X0 with inputs at corners of U (all
    sequences): the exact extremes are among them."""
    n, m = B.shape
    D = np.zeros((C.shape[0], m)) if D is None else D
    xs = [np.array(c) for c in itertools.product(*zip(X0.lo, X0.hi))]
    us = [np.array(c) for c in itertools.product(*zip(U.lo, U.hi))]
    out = []
    for x0 in xs:
        for seq in itertools.product(us, repeat=steps + 1):
            x, ys = x0.copy(), []
            for t in range(steps + 1):
                ys.append(C @ x + D @ seq[t])
                x = A @ x + B @ seq[t]
            out.append(ys)
    return np.array(out)  # (runs, steps + 1, p)


def test_linear_output_range_is_exact():
    rng = np.random.default_rng(1)
    A, B, C = _random_stable(rng, 3, 1, 2)
    D = rng.normal(size=(2, 1))
    X0, U = Box([-1, 0, 0.5], [1, 0.2, 0.5]), Box([0.3], [1.0])
    lo, hi = linear_output_range(A, B, C, X0, U, 4, D=D)
    runs = _corner_runs(A, B, C, X0, U, 4, D)
    np.testing.assert_allclose(lo, runs.min(axis=0), atol=1e-12)
    np.testing.assert_allclose(hi, runs.max(axis=0), atol=1e-12)
    # a random (non-corner) run stays inside
    x = X0.sample(rng, 1)[0]
    for t in range(5):
        u = U.sample(rng, 1)[0]
        y = C @ x + D @ u
        assert np.all(lo[t] - 1e-12 <= y) and np.all(y <= hi[t] + 1e-12)
        x = A @ x + B @ u


def test_linear_output_range_image_and_errors():
    rng = np.random.default_rng(2)
    A, B, C = _random_stable(rng, 2, 1, 1)
    T = rng.normal(size=(2, 3))
    X0 = Box([-1, -1, -1], [1, 1, 1])
    lo, hi = linear_output_range(A, B, C, X0, Box([0.0], [0.0]), 0, T=T)
    assert hi[0, 0] == pytest.approx(np.abs(C @ T).sum())
    with pytest.raises(ValueError, match="bounded box"):
        linear_output_range(A, B, C, Box([-np.inf] * 2, [1, 1]), Box([0.0], [1.0]), 2)
    with pytest.raises(ValueError, match="non-negative"):
        linear_output_range(A, B, C, Box([0, 0], [1, 1]), Box([0.0], [1.0]), -1)


def test_error_range_contains_every_error_and_is_attained():
    rng = np.random.default_rng(3)
    A, B, C = _random_stable(rng, 4, 1, 1)
    X0, U = Box([-0.5, 0, 0, 0], [0.5, 0, 0, 0.2]), Box([-1.0], [1.0])
    s = LinearSystem(A=A, B=B, C=C, state_space=Box([-np.inf] * 4, [np.inf] * 4),
                     input_space=U, time=DiscreteTime())  # fmt: skip
    bt = balanced_truncation(s, 2)
    elo, ehi = error_range(bt, X0, U, steps=3)
    Ab, Bb, Cb = bt.error_system()
    errs = []
    for x0 in itertools.product(*zip(X0.lo, X0.hi)):
        z0 = np.concatenate([x0, bt.W.T @ np.array(x0)])
        for seq in itertools.product([U.lo, U.hi], repeat=4):
            z, e = z0.copy(), []
            for t in range(4):
                e.append(Cb @ z)
                z = Ab @ z + Bb @ seq[t]
            errs.append(e)
    errs = np.array(errs)
    np.testing.assert_allclose(elo, errs.min(axis=0), atol=1e-12)
    np.testing.assert_allclose(ehi, errs.max(axis=0), atol=1e-12)
    # the error system's output is y - y_r for one shared run
    x0, u = X0.sample(rng, 1)[0], U.sample(rng, 4)
    x, xr = x0.copy(), bt.W.T @ x0
    for t in range(4):
        e = C @ x - bt.reduced.C @ xr
        assert np.all(elo[t] - 1e-12 <= e) and np.all(e <= ehi[t] + 1e-12)
        x, xr = A @ x + B @ u[t], bt.reduced.A @ xr + bt.reduced.B @ u[t]


def test_zoh_matches_integration():
    A = np.array([[0.0, 1.0], [-2.0, -0.3]])
    B = np.array([[0.0], [1.0]])
    Ad, Bd = zoh(A, B, 0.1)
    # fine Euler steps of x' = A x + B u with u = 1 from x = (1, 0)
    x, h = np.array([1.0, 0.0]), 1e-5
    for _ in range(10_000):
        x = x + h * (A @ x + B[:, 0])
    np.testing.assert_allclose(Ad @ np.array([1.0, 0.0]) + Bd[:, 0], x, atol=1e-4)


def test_specification_horizon():
    assert Specification("safety", {}).horizon is None
    for bad in (0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="horizon"):
            Specification("safety", {}, horizon=bad)


@pytest.mark.parametrize("bid", ARCH)
def test_arch_entries(bid):
    b = benchmarks.get(bid)
    assert b.spec.kind == "output_safety" and b.spec.horizon == 20.0
    assert b.reported["expected"] in ("safe", "unsafe")
    sb = cmp.sampled_entry(b)
    assert isinstance(sb.system, LinearSystem) and sb.system.time.period == 0.01
    assert horizon_steps(sb) == 2000
    # a period that does not divide the horizon: no instant after 20 s is checked
    sb3 = cmp.sampled_entry(b, cmp.Budget(options={"tau": 0.03}))
    assert horizon_steps(sb3) == 666


def test_arch_exact_verdicts_and_crosscheck():
    """At the sampling instants the exact range gives the report's expected verdict on all
    four instances; the building's peak equals the value JuliaReach's documentation prints
    for the same discrete-time setting (BLDF01, delta = 0.01): 0.004412266117562402."""
    for bid in ARCH:
        b = cmp.sampled_entry(benchmarks.get(bid))
        lo, hi = exact_range(b)
        safe = b.spec.sets["safe_output"]
        is_safe = bool(np.all(lo >= safe.lo) and np.all(hi <= safe.hi))
        assert is_safe == (b.reported["expected"] == "safe"), bid
        if bid == "building_bds01":
            assert hi.max() == pytest.approx(0.004412266117562402, rel=1e-9)


def test_iss_isu01_witness():
    """The sampled ISS leaves |y3| <= 5e-4 (the instance that [tran2017order] calls safe):
    from 13.7 s on, worst 5.98e-4 at 19.2 s; an explicit run with the corner inputs of the
    support function reaches the exact range's maximum."""
    b = cmp.sampled_entry(benchmarks.get("iss_isu01"))
    s, X0, U = b.system, b.sets["X0"], b.sets["U"]
    lo, hi = exact_range(b)
    over = np.flatnonzero(np.maximum(hi[:, 2], -lo[:, 2]) > 5e-4)
    assert over[0] * 0.01 == pytest.approx(13.71, abs=0.01)
    t = int(np.argmax(hi[:, 2]))
    assert t * 0.01 == pytest.approx(19.23, abs=0.01) and hi[t, 2] == pytest.approx(
        5.979e-4, rel=1e-3
    )
    rows = [s.C[2:3]]
    for _ in range(t):
        rows.append(rows[-1] @ s.A)
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    x = cx + np.sign(rows[t][0]) * rx
    for j in range(t):
        g = (rows[t - 1 - j] @ s.B)[0]
        x = s.A @ x + s.B @ (cu + np.sign(g) * ru)
    assert (s.C @ x)[2] == pytest.approx(hi[t, 2], rel=1e-9)


def _run(bid, names, budget=None):
    return cmp.compare([bid], methods=names, raise_errors=True, budgets=budget)


def test_harness_methods_on_building():
    names = [
        "ddma.reachability.exact_linear_range",
        "ddma.reduction.balanced_truncation.k30.horizon",
        "ddma.reduction.balanced_truncation.k10",
    ]
    for bid in ("building_bds01", "building_bdu01"):
        res = _run(bid, names)
        runs = {r.method: r for r in res.runs}
        assert all(r.status == "ok" and r.refuted is None for r in runs.values())
        exact = runs[names[0]].metrics
        assert exact["decided"] == 1 and exact["looseness"] == pytest.approx(1.0)
        hor = runs[names[1]].metrics
        assert hor["decided"] == 1 and hor["wrong_verdict"] == 0
        assert 1.0 <= hor["looseness"] < 1.05
        peak = runs[names[2]]
        assert peak.metrics["decided"] == 0 and peak.vacuous
        assert peak.guarantee.results and "R-0030" in peak.guarantee.results
        expected = benchmarks.get(bid).reported["expected"]
        assert hor[f"proved_{expected}"] == 1


def test_bt_refuses_order_above_dimension():
    m = next(x for x in cmp.methods("output_verification") if x.name.endswith("k40"))

    class V:
        n_x = 40

    assert "not below" in m.applies(V())


def test_unsound_result_is_refuted():
    """A result that claims too narrow a range (or attained values that are not attained)
    is refuted and gets a wrong verdict when it proves the wrong thing."""
    b = cmp.sampled_entry(benchmarks.get("building_bdu01"))
    lo, hi = exact_range(b)
    ctx = cmp.Context(b, cmp.Budget())
    shrunk = OutputRange(lo, hi * 0.8)  # proves "safe" on an unsafe instance
    out = cmp.Outcome(cmp.GuaranteeSummary("reach_set_inclusion"), result=shrunk)
    m = evaluate_output_verification(b, out, ctx)
    assert m["proved_safe"] == 1 and m["wrong_verdict"] == 1 and m["bound_violation"] > 0.1
    task = cmp.tasks()["output_verification"]
    assert "wrong verdict" in task.refuted(m)
    overclaim = OutputRange(lo, hi, lo, hi * 1.5)
    m2 = evaluate_output_verification(b, cmp.Outcome(out.guarantee, result=overclaim), ctx)
    assert m2["bound_violation"] > 0.3 and task.refuted(m2)


def test_task_applies():
    task = cmp.tasks()["output_verification"]
    assert "output-safety" in task.applies(benchmarks.get("thermal_two_zone"))
    b = benchmarks.get("building_bds01")
    assert "discrete-time" in task.applies(b)  # unsampled continuous-time entry
    assert task.applies(cmp.sampled_entry(b)) is None
