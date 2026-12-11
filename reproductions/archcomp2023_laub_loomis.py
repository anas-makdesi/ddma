"""ARCH-COMP23 nonlinear category, Laub-Loomis benchmark LALO20 ([geretti2023archcomp],
Sec. 3.4, Table 4), recomputed through ddma's oracles of CORA and JuliaReach
(``ddma.tools.reach``; catalogue #17).

The model (Sec. 3.4.1, after Laub and Loomis 1998):
x1' = 1.4 x3 - 0.9 x1,  x2' = 2.5 x5 - 1.5 x2,  x3' = 0.6 x7 - 0.8 x2 x3,
x4' = 2 - 1.3 x3 x4,    x5' = 0.7 x1 - x4 x5,   x6' = 0.3 x1 - 3.1 x6,
x7' = 1.8 x6 - 1.5 x2 x7,
initial box centred at (1.2, 1.05, 1.5, 2.4, 1, 0.1, 0.45) with half-width W in every
coordinate, W in {0.01, 0.05, 0.1}, horizon [0, 20]. Table 4 reports the width of x4 in the
final enclosure: CORA 0.004, 0.047, 0.060; JuliaReach 0.0042, 0.017, 0.033.

Each case is ONE call of the oracle's ``box_image`` (the box at the time point t = 20 from
the initial box), with the tools' settings of the report (p. 76) and of the tools' own
ARCH-COMP scripts: CORA ``lin-adaptive`` for W = 0.01, 0.05 and ``poly-adaptive`` with a
polynomial zonotope for W = 0.1 (CORA's ``benchmark_nonlinear_reach_ARCH23_laubLoomis.m``,
which measures the time-point set at t = 20); JuliaReach TMJets with orderT 7, orderQ 1,
abstol 1e-11 (adaptive) for W = 0.01 and 1e-12 (not adaptive) for W = 0.05, 0.1 (JuliaReach's
ARCH2023_NLN_RE package, ``models/LaubLoomis``, which measures the x4 extent of the zonotope
of the last reach set, a short time INTERVAL ending at t = 20, so its widths are never
smaller than ddma's time-point boxes: for JuliaReach the factor-2 test is in effect
one-sided).

Known issue (literature-errata): JuliaReach's ARCH2023 package writes x7' = 1.8 x6 -
1.6 x2 x7, not 1.5 as the report and CORA's model; the script runs JuliaReach on both
(``spec`` = the report's model, ``package`` = the package's model).

Tool versions differ from 2023 (CORA from GitHub, ReachabilityAnalysis.jl 0.33), so the
widths are compared with tolerance (same order of magnitude); times are printed, not compared.

Run:  python reproductions/archcomp2023_laub_loomis.py [--tool cora|juliareach|both]
      [--cases 0.01 0.05 0.1]
Needs the tools (see ddma.tools.reach); the workflow outside-tools.yml runs it.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from ddma.tools.reach import (
    CORAOracle,
    JuliaReachOracle,
    VectorFieldExpression,
    cora_available,
    juliareach_available,
)

X0 = np.array([1.2, 1.05, 1.5, 2.4, 1.0, 0.1, 0.45])
T = 20.0
TABLE4 = {  # width of x4 in the final enclosure ([geretti2023archcomp], Table 4)
    "CORA": {0.01: 0.004, 0.05: 0.047, 0.1: 0.060},
    "JuliaReach": {0.01: 0.0042, 0.05: 0.017, 0.1: 0.033},
}
#: with DDMA_REQUIRE_TOOLS=1 a missing tool is a failure (the workflow sets it)
REQUIRE = os.environ.get("DDMA_REQUIRE_TOOLS") == "1"
#: accepted ratio ddma / Table 4 (tool versions changed since 2023)
RATIO = (0.5, 2.0)


def laub_loomis(c7: float = 1.5) -> VectorFieldExpression:
    """The LALO20 vector field; ``c7`` is the coefficient of x2 x7 in x7' (1.5 in the
    report, 1.6 in JuliaReach's ARCH2023 package)."""
    return VectorFieldExpression(
        (
            "1.4*x3 - 0.9*x1",
            "2.5*x5 - 1.5*x2",
            "0.6*x7 - 0.8*x2*x3",
            "2 - 1.3*x3*x4",
            "0.7*x1 - x4*x5",
            "0.3*x1 - 3.1*x6",
            f"1.8*x6 - {c7}*x2*x7",
        )
    )


def cora_options(W: float) -> dict:
    """CORA's settings of its ARCH23 script for the case W."""
    if W >= 0.1:
        return {"alg": "poly-adaptive", "R0_type": "polyZonotope"}
    return {"alg": "lin-adaptive"}


def juliareach_options(W: float) -> dict:
    """JuliaReach's settings of its ARCH2023 package for the case W."""
    if W <= 0.01:
        return {"orderT": 7, "orderQ": 1, "abstol": 1e-11, "adaptive": True}
    return {"orderT": 7, "orderQ": 1, "abstol": 1e-12, "adaptive": False}


def width_x4(oracle, W: float):
    """Width of x4 of the oracle's box at t = 20 from the initial box of half-width W, and
    the wall time."""
    t0 = time.perf_counter()
    ylo, yhi = oracle.box_image((X0 - W)[None], (X0 + W)[None], np.zeros((1, 0)))
    return float(yhi[0, 3] - ylo[0, 3]), time.perf_counter() - t0, ylo[0], yhi[0]


def check(tool: str, W: float, width: float) -> str:
    """Ratio to Table 4 and its verdict: within [0.5, 2] for CORA (same measure: time-point
    set); at most 2 for JuliaReach (Table 4 measures a time interval, ddma a time point, so a
    smaller width is expected)."""
    ref = TABLE4[tool][W]
    r = width / ref
    lo = 0.0 if tool == "JuliaReach" else RATIO[0]
    span = f"[{lo:g}, {RATIO[1]:g}]"
    return f"ratio {r:.2f} " + ("ok" if lo <= r <= RATIO[1] else f"OUTSIDE {span}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tool", choices=["cora", "juliareach", "both"], default="both")
    ap.add_argument("--cases", type=float, nargs="*", default=[0.01, 0.05, 0.1])
    a = ap.parse_args(argv)
    bad = 0
    print(f"LALO20, T = {T:g}: width of x4 at t = 20 (ddma) vs Table 4 of ARCH-COMP23 NLN")
    if a.tool in ("cora", "both"):
        if not cora_available():
            print("CORA: not available (MATLAB + CORA needed); skipped")
            bad += REQUIRE
        else:
            for W in a.cases:
                o = CORAOracle(laub_loomis(1.5), T, options=cora_options(W))
                w, dt, *_ = width_x4(o, W)
                if o.failures:
                    print(f"CORA W={W:g}: FAILED ({o.last_error})")
                    bad += 1
                    continue
                c = check("CORA", W, w)
                bad += "OUTSIDE" in c
                print(
                    f"CORA       W={W:<5g} {cora_options(W)['alg']:<14} width {w:.4g} "
                    f"(Table 4: {TABLE4['CORA'][W]:g}; {c}); time {dt:.1f} s"
                )
    if a.tool in ("juliareach", "both"):
        if not juliareach_available():
            print("JuliaReach: not available (Julia + ReachabilityAnalysis.jl needed); skipped")
            bad += REQUIRE
        else:
            for W in a.cases:
                for label, c7 in (("package", 1.6), ("spec", 1.5)):
                    # warm-up on its own oracle (compiles; Table 4 times exclude compilation)
                    width_x4(JuliaReachOracle(laub_loomis(c7), T, options=juliareach_options(W)), W)
                    o = JuliaReachOracle(laub_loomis(c7), T, options=juliareach_options(W))
                    w, dt, *_ = width_x4(o, W)
                    if o.failures:
                        print(f"JuliaReach W={W:g} {label}: FAILED ({o.last_errors})")
                        bad += 1
                        continue
                    c = check("JuliaReach", W, w)
                    bad += "OUTSIDE" in c and label == "package"
                    print(
                        f"JuliaReach W={W:<5g} {label:<14} width {w:.4g} "
                        f"(Table 4: {TABLE4['JuliaReach'][W]:g}; {c}); time {dt:.1f} s"
                    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
