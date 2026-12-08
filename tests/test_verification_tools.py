"""CORA and JuliaReach as grid-free verifiers (ddma.reach_tools.tubes, comparison methods
``ddma.reach_tools.cora.tube`` / ``.juliareach.tube``).

Stand-in sessions answer the JSON protocol with tubes built from ddma's exact sampled range
(the bookkeeping, the mapping to instants, the harness); the tests marked ``tools`` run the
real tools and are skipped when they are missing (``outside-tools.yml`` installs Julia;
CORA runs there through ``.github/scripts/cora_tube_roundtrip.py``).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from ddma.benchmarks.arch_linear import zoh
from ddma.core import Box
from ddma.reach_tools.tubes import (
    OutputTube,
    TubeError,
    cora_linear_tube,
    juliareach_linear_tube,
    linear_tube_request,
    parse_answer,
    tube_session,
)
from ddma.reachability import linear_output_range


class ExactStandIn:
    """Answers a tube request with sets on [k delta, (k+1) delta] holding the exact sampled
    range at both ends (zero-order hold with step delta), widened by ``pad`` of the width.
    Not a reachability method: a stand-in whose sets contain the sampled range at the
    instants k delta (all the harness checks)."""

    def __init__(self, delta=0.01, pad=0.01, fail=False, gap=False):
        self.delta, self.pad, self.fail, self.gap = delta, pad, fail, gap
        self.requests = []

    def tube(self, req):
        self.requests.append(req)
        if self.fail:
            return {"ok": False, "msg": "stand-in failure"}
        n, m, p = req["n"], req["m"], req["p"]
        A = np.reshape(req["A"], (n, n))
        B = np.reshape(req["B"], (n, m))
        C = np.reshape(req["C"], (p, n))
        K = int(round(req["T"] / self.delta))
        Ad, Bd = zoh(A, B, self.delta)
        lo, hi = linear_output_range(
            Ad, Bd, C, Box(req["x0lo"], req["x0hi"]), Box(req["ulo"], req["uhi"]), K
        )
        slo, shi = np.minimum(lo[:-1], lo[1:]), np.maximum(hi[:-1], hi[1:])
        w = self.pad * (shi - slo) + 1e-12
        t0 = self.delta * np.arange(K)
        t1 = t0 + self.delta
        if self.gap:
            t0[K // 2 :] += self.delta / 2
            t1[K // 2 :] += self.delta / 2
        return {
            "ok": True, "version": "stand-in", "time": 0.0,
            "t0": t0.tolist(), "t1": t1.tolist(),
            "lo": (slo - w).ravel().tolist(), "hi": (shi + w).ravel().tolist(),
        }  # fmt: skip


# x' = -x + u, y = x: from x0 in [0, 1], u in [0, 1]
A1, B1, C1 = np.array([[-1.0]]), np.array([[1.0]]), np.array([[1.0]])
X1, U1 = Box([0.0], [1.0]), Box([0.0], [1.0])


def test_request_layout():
    A = np.array([[0.0, 1.0], [-2.0, -3.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    req = linear_tube_request(A, B, C, Box([0, 0], [1, 1]), Box([-1], [1]), 2.0, {"a": 1})
    assert (req["n"], req["m"], req["p"], req["T"]) == (2, 1, 1, 2.0)
    assert req["A"] == [0.0, 1.0, -2.0, -3.0]  # row-major
    assert req["options"] == {"a": 1}
    with pytest.raises(ValueError, match="bounded"):
        linear_tube_request(A, B, C, Box([0, 0], [1, np.inf]), Box([-1], [1]), 2.0, {})
    with pytest.raises(ValueError, match="positive"):
        linear_tube_request(A, B, C, Box([0, 0], [1, 1]), Box([-1], [1]), 0.0, {})


def test_tube_at_instants_takes_every_containing_set():
    tube = OutputTube([0, 1, 2], [1, 2, 3], [[0], [-1], [5]], [[1], [2], [6]])
    lo, hi = tube.at_instants([0, 0.5, 1, 2, 3])
    assert lo.ravel().tolist() == [0, 0, -1, -1, 5]  # at t = 1 and 2: both sets
    assert hi.ravel().tolist() == [1, 1, 2, 6, 6]
    assert tube.covers(3.0) and not tube.covers(3.5)
    with pytest.raises(TubeError, match="does not cover"):
        tube.at_instants([3.5])
    assert [a.tolist() for a in tube.overall()] == [[-1.0], [6.0]]


def test_tube_rejects_bad_answers():
    with pytest.raises(TubeError, match="failed"):
        parse_answer({"ok": False, "msg": "x"}, 1, 1.0, "T")
    with pytest.raises(TubeError, match="gaps"):
        parse_answer({"ok": True, "t0": [0, 0.6], "t1": [0.5, 1], "lo": [0, 0], "hi": [1, 1]},
                     1, 1.0, "T")  # fmt: skip
    with pytest.raises(TubeError, match="non-finite"):
        OutputTube([0], [1], [[0]], [[np.inf]])
    with pytest.raises(TubeError, match="empty"):
        OutputTube([0], [1], [[1]], [[0]])


def test_cora_and_juliareach_requests():
    s = ExactStandIn(delta=0.1)
    tube = cora_linear_tube(A1, B1, C1, X1, U1, 1.0, error=1e-3, session=s)
    assert s.requests[-1]["options"] == {"linAlg": "adaptive", "error": 1e-3}
    assert tube.tool == "CORA" and tube.n_sets == 10 and tube.covers(1.0)
    tube = juliareach_linear_tube(A1, B1, C1, X1, U1, 1.0, delta=0.1, session=s,
                                  options={"sparse": True})  # fmt: skip
    assert s.requests[-1]["options"] == {"sparse": True, "cache": True, "delta": 0.1}
    assert tube.tool == "JuliaReach"
    with pytest.raises(ValueError, match="error"):
        cora_linear_tube(A1, B1, C1, X1, U1, 1.0, error=0.0, session=s)
    with pytest.raises(TubeError, match="gaps"):
        cora_linear_tube(A1, B1, C1, X1, U1, 1.0, error=1e-3, session=ExactStandIn(0.1, gap=True))


def test_feedthrough_is_added():
    s = ExactStandIn(delta=0.1)
    t0 = cora_linear_tube(A1, B1, C1, X1, U1, 1.0, error=1e-3, session=s)
    t1 = cora_linear_tube(A1, B1, C1, X1, U1, 1.0, error=1e-3, D=[[2.0]], session=s)
    assert np.allclose(t1.lo, t0.lo) and np.allclose(t1.hi, t0.hi + 2.0)  # D U = [0, 2]


def test_harness_skips_without_tools(monkeypatch):
    from ddma.comparison import run_method
    from ddma.reach_tools import cora as cora_mod
    from ddma.reach_tools import juliareach as jl_mod

    monkeypatch.setattr(jl_mod, "_julia", lambda: None)
    monkeypatch.setattr(cora_mod, "_AVAILABLE", [None])
    for name in ("ddma.reach_tools.cora.tube", "ddma.reach_tools.juliareach.tube"):
        r = run_method(name, "building_bds01")
        assert r.status == "not_applicable" and "needs" in r.message


@pytest.mark.parametrize("tool", ["cora", "juliareach"])
def test_harness_with_standin(tool):
    from ddma.comparison import run_method

    s = ExactStandIn(delta=0.01)
    with tube_session(tool, s):
        safe = run_method(f"ddma.reach_tools.{tool}.tube", "building_bds01")
        unsafe = run_method(f"ddma.reach_tools.{tool}.tube", "building_bdu01")
    assert safe.status == "ok", safe.message
    m = safe.metrics
    assert m["proved_safe"] == 1 and m["bound_violation"] == 0 and m["wrong_verdict"] == 0
    assert m["looseness"] >= 1 and m["proved_safe_dense_time"] == 1
    # outer bounds only: a violated instance is not decided
    assert unsafe.status == "ok" and unsafe.metrics["decided"] == 0
    req = s.requests[0]
    assert req["n"] == 48 and req["T"] == pytest.approx(20.0)
    if tool == "cora":
        assert req["options"]["error"] == pytest.approx(0.01 * 5.1e-3)  # ||C||_2 = 1
    else:
        assert req["options"]["delta"] == 0.004  # the tool's documented BLDF01 step


def test_harness_reports_tool_failure():
    from ddma.comparison import run_method

    with tube_session("cora", ExactStandIn(fail=True)):
        r = run_method("ddma.reach_tools.cora.tube", "building_bds01")
    assert r.status == "not_applicable" and "stand-in failure" in r.message


def test_unsound_tube_is_refuted():
    """A tube that misses the sampled range is caught by the harness's exact check."""
    from ddma.comparison import run_method

    class Shrunk(ExactStandIn):
        def tube(self, req):
            a = super().tube(req)
            lo, hi = np.asarray(a["lo"]), np.asarray(a["hi"])
            a["hi"] = (lo + 0.5 * (hi - lo)).tolist()
            return a

    with tube_session("juliareach", Shrunk()):
        r = run_method("ddma.reach_tools.juliareach.tube", "building_bds01")
    assert r.status == "ok" and r.metrics["bound_violation"] > 0
    # the guarantee is conditional on the tool (uncertified), so the harness reports the
    # violation in the soundness metrics without the "refuted" mark of deterministic claims
    assert r.guarantee.conditional and r.refuted is None


# ------------------------------------------------------------------ the real tools
tools = pytest.mark.tools
REQUIRE = os.environ.get("DDMA_REQUIRE_TOOLS") == "1"


@tools
def test_real_juliareach_scalar():
    """x' = -x + u from [0, 1] with u(t) in [0, 1]: every output stays in [0, 1] and the
    tube at t = 1 holds the range [e^-1 * 0, 1] of the extreme runs."""
    from ddma.reach_tools import juliareach_available

    if not juliareach_available():
        if REQUIRE:
            pytest.fail("JuliaReach required (DDMA_REQUIRE_TOOLS=1) but not available")
        pytest.skip("Julia with ReachabilityAnalysis.jl not installed")
    tube = juliareach_linear_tube(A1, B1, C1, X1, U1, 1.0, delta=0.01)
    lo, hi = tube.at_instants([0.0, 0.5, 1.0])
    assert np.all(lo <= 0 + 1e-9) and np.all(hi >= 1 - 1e-9)
    assert np.all(lo > -0.05) and np.all(hi < 1.05)


def test_overlapping_intervals_and_malformed_answers():
    # overlapping intervals whose end times are not ordered (e.g. several CORA branches)
    tube = OutputTube([0, 0.1, 0.2], [0.5, 0.15, 1.0], [[0], [-1], [2]], [[1], [0], [3]])
    assert tube.covers(1.0)
    lo, hi = tube.at_instants([0.12, 0.3, 0.9])
    assert lo.ravel().tolist() == [-1, 0, 2] and hi.ravel().tolist() == [1, 3, 3]
    for bad in (
        {"ok": True, "t0": [], "t1": [], "lo": [], "hi": []},
        {"ok": True, "t0": [0], "t1": [1], "lo": [0, 1], "hi": [1]},
        {"ok": True, "t0": [0], "lo": [0], "hi": [1]},
    ):
        with pytest.raises(TubeError):
            parse_answer(bad, 1, 1.0, "T")


def test_cora_error_is_in_output_space():
    """CORA divides ``error`` by ||C||_2 itself, so ddma passes an output-space bound."""
    from ddma.benchmarks import get
    from ddma.comparison._core import MethodView
    from ddma.comparison._verification_tools import cora_error

    assert cora_error(MethodView(get("iss_iss01"))) == pytest.approx(0.01 * 7e-4)
    assert cora_error(MethodView(get("building_bdu01"))) == pytest.approx(0.01 * 4e-3)
