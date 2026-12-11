"""Outside reachability tools (CORA, JuliaReach) as successor oracles (ddma.tools.reach).

Most tests use stand-in sessions (the protocol and the bookkeeping); the tests marked
``tools`` run the real tools and are skipped when they are not installed (the workflow
``outside-tools.yml`` installs them).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from ddma.tools.reach import (
    CORAOracle,
    JuliaReachOracle,
    VectorFieldExpression,
    abstraction_from_system,
    cora_available,
    juliareach_available,
    known_expression,
    oracle_from_system,
)

# x' = -x + u + w: x(tau) = e^-tau x0 + (1 - e^-tau)(u + w) for constant u, w
LIN = VectorFieldExpression(("-x1 + u1 + w1",), n_u=1, n_w=1)


def exact_lin(lo, hi, uw_lo, uw_hi, tau):
    a = np.exp(-tau)
    s_lo = uw_lo[:, :1] + uw_lo[:, 1:2]
    s_hi = uw_hi[:, :1] + uw_hi[:, 1:2]
    return a * lo + (1 - a) * s_lo, a * hi + (1 - a) * s_hi


class FakeJulia:
    """Answers the server protocol with the exact boxes of LIN; fails rows whose state
    lower bound is negative (to test failures)."""

    def __init__(self):
        self.requests = []

    def ask(self, req):
        self.requests.append(req)
        if req["cmd"] == "define":
            return {"ok": True, "taylorized": True}
        z_lo, z_hi = np.asarray(req["lo"]), np.asarray(req["hi"])
        n = req["n"]
        ylo, yhi = exact_lin(z_lo[:, :n], z_hi[:, :n], z_lo[:, n:], z_hi[:, n:], req["tau"])
        ok = (z_lo[:, 0] >= 0).tolist()
        return {"lo": ylo.tolist(), "hi": yhi.tolist(), "ok": ok, "errors": []}


class FakeCORA:
    def __init__(self):
        self.calls = []

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        self.calls.append((name, fun, n, m, len(lo), dict(options)))
        ylo, yhi = exact_lin(lo, hi, ulo, uhi, tau)
        return ylo, yhi, np.ones(len(lo), bool), ""


# ------------------------------------------------------------------ expressions


def test_expression_evaluates_and_prints():
    f = VectorFieldExpression(("x2", "-sin(x1) + u1 * w1 ** 2 - pi"), n_u=1, n_w=1)
    x = np.array([[0.3, -1.0], [1.0, 2.0]])
    u = np.array([[2.0], [0.5]])
    w = np.array([[3.0], [-1.0]])
    ref = np.stack([x[:, 1], -np.sin(x[:, 0]) + u[:, 0] * w[:, 0] ** 2 - np.pi], axis=1)
    np.testing.assert_allclose(f(x, u, w), ref)
    jl = f.julia_function("g")
    assert "dx[2] = (((-sin(x[1])) + (x[3] * (x[4] ^ (2)))) - pi)" in jl
    assert "dx[3] = zero(x[1])" in jl and "dx[4] = zero(x[1])" in jl
    assert f.matlab_handle() == "@(x,u) [x(2); (((-sin(x(1)))+(u(1)*(u(2)^(2))))-pi)]"
    assert "(x[1] ^ (-1))" in VectorFieldExpression(("x1 ** -1",)).julia_function("h")


@pytest.mark.parametrize(
    "bad",
    [
        "x1 + y1",
        "x3",
        "u1",
        "__import__('os')",
        "x1 if x1 > 0 else 0",
        "max(x1)",
        "x1[0]",
        "1e999",
        "2e308 * x1",
    ],  # fmt: skip
)
def test_expression_refuses(bad):
    with pytest.raises(ValueError):
        VectorFieldExpression(("x1", bad))


def test_bicycle_expression_matches_benchmark():
    from ddma.benchmarks import vehicle_maze

    f = known_expression(vehicle_maze.dynamics)
    err = f.check(
        vehicle_maze.dynamics, [0, 0, -3.2], [10, 10, 3.2],
        u_lo=[-1, -1], u_hi=[1, 1], w_lo=[-0.1] * 3, w_hi=[0.1] * 3, n=500,
    )  # fmt: skip
    assert err < 1e-12
    assert known_expression(lambda x, u, w: x) is None


# ------------------------------------------------------------------ oracles (stand-ins)


def test_juliareach_oracle_protocol_and_failures():
    s = FakeJulia()
    o = JuliaReachOracle(LIN, 0.5, ([-0.1], [0.2]), session=s, batch=2)
    lo = np.array([[0.0], [1.0], [-1.0]])
    hi = lo + 0.5
    u = np.array([[1.0], [0.0], [2.0]])
    ylo, yhi = o.box_image(lo, hi, u)
    assert s.requests[0]["cmd"] == "define" and s.requests[0]["dim"] == 3
    assert [len(r["lo"]) for r in s.requests[1:]] == [2, 1]  # batches
    assert s.requests[1]["lo"][0] == [0.0, 1.0, -0.1]  # (x, u, w) stacked
    elo, ehi = exact_lin(lo, hi, np.hstack([u, -0.1 + 0 * u]), np.hstack([u, 0.2 + 0 * u]), 0.5)
    np.testing.assert_allclose(ylo[:2], elo[:2])
    np.testing.assert_allclose(yhi[:2], ehi[:2])
    assert ylo[2, 0] == -np.inf and yhi[2, 0] == np.inf  # failed row: no claim
    assert (o.calls, o.failures) == (3, 1)
    o.box_image(lo[:1], hi[:1], u[:1])
    assert sum(r["cmd"] == "define" for r in s.requests) == 1  # defined once


def test_juliareach_assumption_disturbance():
    a = JuliaReachOracle(LIN, 0.5, ([-0.1], [0.2]), session=FakeJulia()).assumption()
    assert not a.certified and "CONSTANT" in a.statement
    c = JuliaReachOracle(
        LIN, 0.5, ([-0.1], [0.2]), session=FakeJulia(), constant_disturbance=True
    ).assumption()
    assert c.certified  # sound method, constant disturbances as in the model
    assert "stated by the caller" in c.statement and c.parameters["method"] == "TMJets"
    assert "bunger2020taylor" in c.statement and "no published soundness" in c.statement
    point = JuliaReachOracle(LIN, 0.5, ([0.1], [0.1]), session=FakeJulia()).assumption()
    assert point.certified  # a single disturbance value is constant


def test_cora_oracle_protocol():
    s = FakeCORA()
    o = CORAOracle(LIN, 0.25, ([-0.1], [0.2]), session=s, batch=4)
    lo = np.linspace(0, 1, 6)[:, None]
    ylo, yhi = o.box_image(lo, lo + 0.1, np.full((6, 1), 0.5))
    assert [c[4] for c in s.calls] == [4, 2]
    assert s.calls[0][1] == "@(x,u) [(((-x(1))+u(1))+u(2))]"
    assert s.calls[0][3] == 2 and s.calls[0][5]["alg"] == "lin"
    assert s.calls[0][5]["timeStep"] == 0.025
    assert np.all(ylo <= yhi)
    a = o.assumption()
    assert a.certified and "Lipschitz continuous" in a.statement
    assert "althoff2008reachability" in a.statement and "Trusted" in a.statement
    assert a.parameters["options"]["tensorOrder"] == 2 and a.parameters["set_order"] == 10


def test_cora_dummy_input():
    s = FakeCORA()
    f = VectorFieldExpression(("-x1",))
    o = CORAOracle(f, 1.0, session=s)
    s.box_images = lambda *a: (a[4] * np.exp(-1), a[5] * np.exp(-1), np.ones(len(a[4]), bool), "")
    ylo, yhi = o.box_image([[1.0]], [[2.0]], np.zeros((1, 0)))
    np.testing.assert_allclose([ylo[0, 0], yhi[0, 0]], [np.exp(-1), 2 * np.exp(-1)])


def test_oracle_validation():
    with pytest.raises(ValueError):
        JuliaReachOracle(LIN, 0.0)
    with pytest.raises(ValueError):
        JuliaReachOracle(LIN, 0.1, ([0.0, 0.0], [1.0, 1.0]))
    o = JuliaReachOracle(LIN, 0.1, session=FakeJulia())
    with pytest.raises(ValueError):
        o.box_image([[0.0, 1.0]], [[1.0, 2.0]], [[0.0]])


# ------------------------------------------------------------------ core system records


class FakeBicycleJulia:
    """Boxes of the vehicle from the exact flow at the cell's corners and centre, widened:
    not a proof, only for the record tests."""

    def ask(self, req):
        from ddma.benchmarks import vehicle_maze

        if req["cmd"] == "define":
            return {"ok": True}
        z_lo, z_hi = np.asarray(req["lo"]), np.asarray(req["hi"])
        n = req["n"]
        ylo, yhi = [], []
        for a, b in zip(z_lo, z_hi):
            pts = np.array(np.meshgrid(*[[a[i], b[i]] for i in range(n)])).reshape(n, -1).T
            y = vehicle_maze.flow(pts, a[n : n + 2], req["tau"])
            ylo.append(y.min(0) - 0.05)
            yhi.append(y.max(0) + 0.05)
        return {"lo": np.array(ylo).tolist(), "hi": np.array(yhi).tolist(), "ok": [True] * len(ylo)}


def test_abstraction_from_system_gives_core_record():
    from ddma.benchmarks import get

    b = get("vehicle_reach_course")
    sys_ = b.system
    X = b.sets["X"]
    inputs = np.array([[0.5, 0.0], [0.5, 0.4]])
    abst = abstraction_from_system(
        sys_, "juliareach", 0.3, X, inputs, [3, 3, 2], session=FakeBicycleJulia()
    )
    assert abst.method_name == "ddma.reach_tools.juliareach"
    assert abst.oracle.calls == 18 * 2
    rec = abst.as_abstraction()
    assert rec.relation.kind == "feedback_refinement"
    assert rec.concrete.time.period == 0.3


def test_oracle_from_system_checks():
    from ddma.benchmarks import get

    sys_ = get("vehicle_reach_course").system
    with pytest.raises(ValueError):
        oracle_from_system(sys_, "spaceex", 0.3)
    wrong = VectorFieldExpression(("x1", "x2", "x3"), n_u=2, n_w=3)
    with pytest.raises(ValueError, match="differs"):
        oracle_from_system(
            sys_, "cora", 0.3, field=wrong, check_box=get("vehicle_reach_course").sets["X"]
        )
    o = oracle_from_system(sys_, "cora", 0.3, session=FakeCORA())
    assert isinstance(o, CORAOracle) and o.field.n_w == 3
    with pytest.raises(ValueError, match="continuous-time"):
        oracle_from_system(sys_.discretize(0.3), "cora", 0.3)


def test_harness_skips_without_tools(monkeypatch):
    from ddma.comparison import Budget, run_method
    from ddma.tools.reach import cora as cora_mod
    from ddma.tools.reach import juliareach as jl_mod

    monkeypatch.setattr(jl_mod, "_julia", lambda: None)
    monkeypatch.setattr(cora_mod, "_AVAILABLE", [None])
    opts = {
        "cells_per_axis": [3, 3, 2], "grid": "centred",
        "input_axes": [[0.45, 0.9], [-0.45, 0.45]],
    }  # fmt: skip
    for name in ("ddma.reach_tools.cora.reach", "ddma.reach_tools.juliareach.reach"):
        r = run_method(name, "vehicle_reach_course", Budget(cells=3, options=opts))
        assert r.status == "not_applicable" and "needs" in r.message


def test_harness_with_standin_julia(monkeypatch):
    import ddma.tools.reach as rt
    from ddma.comparison import Budget, run_method
    from ddma.tools.reach import juliareach as jl_mod

    monkeypatch.setattr(rt, "juliareach_available", lambda: True)
    monkeypatch.setattr(jl_mod, "_session", lambda: FakeBicycleJulia())
    opts = {
        "cells_per_axis": [3, 3, 2], "grid": "centred",
        "input_axes": [[0.45, 0.9], [-0.45, 0.45]],
    }  # fmt: skip
    r = run_method(
        "ddma.reach_tools.juliareach.reach", "vehicle_reach_course", Budget(cells=3, options=opts)
    )
    assert r.status == "ok", r.message
    assert r.metrics["tool_failures"] == 0
    assert r.record.full and r.record.relations == ("feedback_refinement",)


# ------------------------------------------------------------------ the real tools

tools = pytest.mark.tools
REQUIRE = os.environ.get("DDMA_REQUIRE_TOOLS") == "1"


def _need(tool):
    ok = cora_available() if tool == "cora" else juliareach_available()
    if not ok:
        if REQUIRE:
            pytest.fail(f"{tool} required (DDMA_REQUIRE_TOOLS=1) but not available")
        pytest.skip(f"{tool} missing")


@tools
def test_juliareach_linear_contains_exact():
    _need("juliareach")
    o = JuliaReachOracle(LIN, 0.5, ([-0.1], [0.2]), constant_disturbance=True)
    lo = np.array([[0.0], [1.0]])
    hi = lo + 0.5
    u = np.array([[1.0], [-1.0]])
    ylo, yhi = o.box_image(lo, hi, u)
    elo, ehi = exact_lin(lo, hi, np.hstack([u, u * 0 - 0.1]), np.hstack([u, u * 0 + 0.2]), 0.5)
    assert np.all(ylo <= elo + 1e-12) and np.all(yhi >= ehi - 1e-12)
    np.testing.assert_allclose(ylo, elo, atol=1e-4)
    np.testing.assert_allclose(yhi, ehi, atol=1e-4)


@tools
def test_cora_linear_contains_exact():
    _need("cora")
    o = CORAOracle(LIN, 0.5, ([0.0], [0.0]))
    lo = np.array([[0.0], [1.0]])
    hi = lo + 0.5
    u = np.array([[1.0], [-1.0]])
    ylo, yhi = o.box_image(lo, hi, u)
    elo, ehi = exact_lin(lo, hi, np.hstack([u, 0 * u]), np.hstack([u, 0 * u]), 0.5)
    assert o.failures == 0, o.last_error
    assert np.all(ylo <= elo + 1e-9) and np.all(yhi >= ehi - 1e-9)
    np.testing.assert_allclose(ylo, elo, atol=1e-3)
    np.testing.assert_allclose(yhi, ehi, atol=1e-3)


@tools
@pytest.mark.parametrize("tool", ["cora", "juliareach"])
def test_bicycle_boxes_contain_flow(tool):
    _need(tool)
    from ddma.benchmarks import get, vehicle_maze

    sys_ = get("vehicle_reach_course").system
    kw = {} if tool == "cora" else {"constant_disturbance": True}
    o = oracle_from_system(sys_, tool, 0.3, **kw)
    lo = np.array([[1.0, 1.0, 0.0], [2.0, 0.5, -1.0]])
    hi = lo + np.array([0.3, 0.3, 0.2])
    u = np.array([[0.9, 0.45], [-0.45, -0.9]])
    ylo, yhi = o.box_image(lo, hi, u)
    assert o.failures == 0
    rng = np.random.default_rng(1)
    for k in range(2):
        x = lo[k] + (hi[k] - lo[k]) * rng.random((500, 3))
        y = vehicle_maze.flow(x, u[k], 0.3)
        assert np.all(y >= ylo[k] - 1e-9) and np.all(y <= yhi[k] + 1e-9)
    assert np.all(yhi - ylo < 1.0)  # not vacuous


@tools
@pytest.mark.parametrize("tool", ["cora", "juliareach"])
def test_bicycle_zonotopes_contain_flow(tool):
    _need(tool)
    from ddma.benchmarks import get, vehicle_maze

    sys_ = get("vehicle_reach_course").system
    kw = {} if tool == "cora" else {"constant_disturbance": True}
    o = oracle_from_system(sys_, tool, 0.3, set_order=5, **kw)
    lo = np.array([[1.0, 1.0, 0.0], [2.0, 0.5, -1.0]])
    hi = lo + np.array([0.3, 0.3, 0.2])
    u = np.array([[0.9, 0.45], [-0.45, -0.9]])
    ylo, yhi, sets = o.set_image(lo, hi, u)
    assert o.failures == 0
    rng = np.random.default_rng(2)
    for k in range(2):
        assert sets[k] and all(Z.n_generators <= 15 for Z in sets[k])
        x = lo[k] + (hi[k] - lo[k]) * rng.random((500, 3))
        y = vehicle_maze.flow(x, u[k], 0.3)
        inside = np.zeros(len(y), bool)
        for Z in sets[k]:
            inside |= Z.contains(y)
        assert inside.all()


@tools
@pytest.mark.parametrize("tool", ["cora", "juliareach"])
def test_harness_real_tool(tool):
    _need(tool)
    from ddma.comparison import Budget, run_method

    opts = {
        "cells_per_axis": [5, 5, 4], "grid": "centred",
        "input_axes": [[0.45, 0.9], [-0.45, 0.0, 0.45]],
    }  # fmt: skip
    r = run_method(f"ddma.reach_tools.{tool}.reach", "vehicle_reach_course", Budget(options=opts))
    assert r.status == "ok", r.message
    assert r.metrics["tool_failures"] == 0
    assert r.record.full and r.record.relations == ("feedback_refinement",)
    print(tool, dict(r.metrics))


@tools
@pytest.mark.parametrize("tool", ["cora", "juliareach"])
def test_archcomp2023_laub_loomis_reproduction(tool):
    """reproductions/archcomp2023_laub_loomis.py, smallest case: the x4 width at t = 20 is
    within a factor 2 of ARCH-COMP23 NLN Table 4."""
    _need(tool)
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "reproductions" / "archcomp2023_laub_loomis.py"
    spec = importlib.util.spec_from_file_location("lalo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--tool", tool, "--cases", "0.01"]) == 0


def test_juliareach_defines_again_after_restart(monkeypatch):
    from ddma.tools.reach import juliareach as jl_mod

    sessions = [FakeJulia(), FakeJulia()]
    current = [sessions[0]]
    monkeypatch.setattr(jl_mod, "_session", lambda: current[0])
    o = JuliaReachOracle(LIN, 0.5)
    o.box_image([[0.0]], [[1.0]], [[0.0]])
    current[0] = sessions[1]  # the Julia process was restarted
    o.box_image([[0.0]], [[1.0]], [[0.0]])
    assert [r["cmd"] for r in sessions[1].requests] == ["define", "boxes"]


def test_expression_without_inputs_given():
    f = VectorFieldExpression(("-x1 + u1 + w1",), n_u=1, n_w=1)
    np.testing.assert_allclose(f(np.ones((3, 1))), -np.ones((3, 1)))


def test_cora_engine_options_are_doubles():
    from ddma.tools.reach.cora import _doubles

    d = _doubles({"alg": "lin", "taylorTerms": 4, "timeStep": 0.01, "flag": True})
    assert d == {"alg": "lin", "taylorTerms": 4.0, "timeStep": 0.01, "flag": True}
    assert isinstance(d["taylorTerms"], float) and d["flag"] is True
