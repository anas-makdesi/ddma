"""CORA and JuliaReach as grid-free verifiers on ddma's ARCH linear entries (building BLDF01
with BDS01/BDU01, space station ISSF01 with ISS01/ISU01; [althoff2018archcomp]), through
the comparison methods ``ddma.reach_tools.cora.tube`` and ``ddma.reach_tools.juliareach.tube``.

What is reproduced:

- JuliaReach's documented BLDF01 dense-time result (ReachabilityAnalysis.jl example
  "Building": LGG09, delta = 0.004, direction x25): the largest output over [0, 20] is
  0.004860238896785211, so BDS01 (y <= 5.1e-3) holds. Checked to 1e-6 relative.
- The expected verdicts of the report for the safe instances (BDS01, ISS01): the tools
  prove the WHOLE tube (all times, every input signal) inside the safe set, except CORA on
  ISS01 (:data:`NOT_PROVED`: the accuracy needed exhausts the CI runner).
- Soundness against ddma's exact sampled range at every instant (bound_violation = 0) on all
  four entries, and the violated instances (BDU01, ISU01) left undecided (the tubes give
  outer bounds only).

Run:  python reproductions/archcomp_linear_tubes.py --tool juliareach
CORA runs on GitHub Actions through ``.github/scripts/cora_tube_roundtrip.py``, which calls
:func:`run_entries` and :func:`check` with recorded answers. Times are printed, not
compared; tool versions: see the printed lines.
"""

from __future__ import annotations

import argparse
import json

from ddma.comparison._verification import RTOL

ENTRIES = ("building_bds01", "building_bdu01", "iss_iss01", "iss_isu01")
SAFE = {"building_bds01": True, "building_bdu01": False, "iss_iss01": True, "iss_isu01": False}
#: (tool, entry) pairs that are expected NOT to be proved at ddma's settings: CORA's tube on
#: the space station runs with a loose error (the tight one exhausts the CI runner), see
#: ddma.comparison._verification_tools.CORA_SETTINGS
NOT_PROVED = {("cora", "iss_iss01")}
#: ReachabilityAnalysis.jl example "Building", BLDF01 dense time: rho(x25, sol)
JULIAREACH_BLDF01_MAX = 0.004860238896785211


def run_entries(tool: str, entries=ENTRIES) -> dict:
    """``{entry: Run}`` of the tool's tube method on the entries."""
    from ddma.comparison import run_method

    return {e: run_method(f"ddma.reach_tools.{tool}.tube", e) for e in entries}


def summary(tool: str, runs: dict) -> list:
    """One printable row per entry."""
    rows = []
    for e, r in runs.items():
        if r.status != "ok":
            rows.append({"entry": e, "status": r.status, "message": r.message})
            continue
        m = r.metrics
        rows.append(
            {
                "entry": e,
                "status": "ok",
                "sets": m.get("representation_size"),
                "proved_safe": m.get("proved_safe"),
                "proved_safe_dense_time": m.get("proved_safe_dense_time"),
                "decided": m.get("decided"),
                "looseness": m.get("looseness"),
                "bound_violation": m.get("bound_violation"),
                "tool_time_s": m.get("tool_time_s"),
                "runtime_s": m.get("runtime_s"),
                "dense_time_margin": m.get("dense_time_margin"),
            }
        )
    return rows


def check(tool: str, runs: dict) -> list:
    """The failed checks (empty when everything is reproduced)."""
    bad = []
    for e, r in runs.items():
        if r.status != "ok":
            bad.append(f"{e}: {r.status} ({r.message})")
            continue
        m = r.metrics
        if m["bound_violation"] > RTOL:  # the harness's tolerance for rounding
            bad.append(f"{e}: misses the exact sampled range ({m['bound_violation']:.3g})")
        proved = m["proved_safe"] and m["proved_safe_dense_time"]
        if SAFE[e] and (tool, e) not in NOT_PROVED and not proved:
            bad.append(f"{e}: expected safe, not proved")
        if not SAFE[e] and m["proved_safe"]:
            bad.append(f"{e}: proved safe but expected violated")
    r = runs.get("building_bds01")
    if tool == "juliareach" and r is not None and r.status == "ok":
        # the only finite safe bound of BDS01 is y <= 5.1e-3, so the margin gives the peak
        top = 5.1e-3 - float(r.metrics["dense_time_margin"])
        if abs(top - JULIAREACH_BLDF01_MAX) > 1e-6 * JULIAREACH_BLDF01_MAX:
            bad.append(f"building: tube max {top!r}, documented {JULIAREACH_BLDF01_MAX!r}")
    return bad


def report(tool: str, runs: dict) -> int:
    """Print the rows (and the tool's version from the run notes) and the checks; 0 when all
    checks pass."""
    for row in summary(tool, runs):
        print(json.dumps({"tool": tool, **row}))
    bad = check(tool, runs)
    for b in bad:
        print("CHECK FAILED:", b)
    print(f"{tool}: {'all checks passed' if not bad else f'{len(bad)} checks failed'}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tool", choices=("cora", "juliareach"), default="juliareach")
    a = ap.parse_args(argv)
    return report(a.tool, run_entries(a.tool))


if __name__ == "__main__":
    raise SystemExit(main())
