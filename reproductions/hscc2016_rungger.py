"""Rungger and Zamani, HSCC 2016 (the SCOTS tool paper), Sec. 4.1, Table 1: the vehicle
path-planning example run with SCOTS itself, read back into ddma.

The source abstracts the vehicle of [reissig2017feedback] Sec. IX-A (tau = 0.3 as
h * nint = 0.06 * 5 Runge-Kutta steps; grid eta = 0.2 on [0, 10]^2 x [-pi - 0.4, pi + 0.4];
inputs eta = 0.3 on [-1, 1]^2; 15 obstacles and the target [9, 9.5] x [0, 0.5] of the SCOTS
example code) and reports in Table 1

- SCOTS #1 (obstacles handled in the synthesis): 37 316 812 transitions, and
- SCOTS #2 (obstacle cells as overflow symbols, no transitions out of them): 18 991 758
  transitions,

with run times on the authors' machine (not comparable, printed for information). The paper
used SCOTS v0.1 (BDDs); this script runs SCOTS v0.2 (sparse) through ddma's driver
``ddma_scots_vehicle`` (``ddma.abstraction_tools.scots.run_vehicle``), so the grid follows
v0.2's rule (grid points are multiples of eta: 51 x 51 x 35 points).

Then, for each run, it imports SCOTS's transition function into ddma and checks that ddma's
reach-avoid solver gives SCOTS's winning domain, and it counts the transitions of ddma's own
abstraction on the same cells (exact flow instead of Runge-Kutta, closed cells: a cell that
only touches the reach box counts, eq. (24) of [reissig2017feedback]; SCOTS counts it only
on the lower side), for comparison.

Needs the compiled drivers (``DDMA_SCOTS_BIN``); the workflow ``outside-tools-scots.yml``
runs it. Run:  python reproductions/hscc2016_rungger.py [--eta 0.25 0.25 0.5] [--skip-own]
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import ddma  # noqa: E402
from ddma.abstraction_tools import scots  # noqa: E402

PAPER = {False: 37_316_812, True: 18_991_758}  # Table 1: SCOTS #1, SCOTS #2
PAPER_TIMES = {False: (100, 413), True: (53, 210)}  # t_abs, t_syn in s (i7 3.5 GHz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eta",
        type=float,
        nargs="+",
        default=[0.2],
        help="state grid spacing, one value or three (source: 0.2)",
    )
    ap.add_argument("--skip-own", action="store_true", help="skip ddma's own abstraction")
    ap.add_argument("--out", default=None, help="folder for SCOTS's files (default: temp)")
    args = ap.parse_args()
    eta = tuple(args.eta * 3 if len(args.eta) == 1 else args.eta)
    source_grid = eta == (0.2, 0.2, 0.2)
    from test_scots import obstacle_mask, target_mask, vehicle_abstraction

    print("Rungger and Zamani, HSCC 2016, Sec. 4.1, Table 1 (vehicle), with SCOTS v0.2")
    print(f"state grid eta = {eta} (source 0.2), tau = 0.3, 5 RK4 steps")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(args.out) if args.out else Path(tmp)
        for overflow in (False, True):
            name = (
                "SCOTS #2 (obstacles as overflow)"
                if overflow
                else "SCOTS #1 (obstacles in synthesis)"
            )
            out = base / ("overflow" if overflow else "synthesis")
            info = scots.run_vehicle(out, s_eta=(args.eta,) * 3, obstacles_as_overflow=overflow)
            tf = scots.read_transition_function(out / "tf")
            sg, ig, wd = scots.read_controller(out / "controller")
            abst = scots.import_abstraction(tf, sg, ig)
            obst, target = obstacle_mask(sg), target_mask(sg)
            mine = ddma.reach_avoid(abst, target, obst).domain
            theirs = wd.mask(sg) | (target & ~obst)
            same = bool(np.array_equal(mine, theirs))
            row = {
                "name": name,
                "grid": "x".join(map(str, sg.shape)),
                "transitions": info["transitions"],
                "paper": PAPER[overflow] if source_grid else None,
                "winning": int(theirs.sum()),
                "same_domain": same,
                "t_abs": info["t_abs"],
                "t_syn": info["t_syn"],
            }
            if not args.skip_own:
                own, _ = vehicle_abstraction(sg, ig)
                if overflow:  # no transitions out of obstacle cells, as SCOTS #2
                    own.enabled[obst] = False
                row["own"] = own.n_transitions()
                row["own_winning"] = int(ddma.reach_avoid(own, target, obst).domain.sum())
            rows.append(row)
            del tf, abst
    print(
        f"{'run':36s} {'grid':>10s} {'transitions':>12s} {'source':>12s} {'diff':>8s} "
        f"{'winning':>8s} {'ddma=SCOTS':>10s}"
    )
    for r in rows:
        diff = f"{(r['transitions'] / r['paper'] - 1) * 100:+.2f} %" if r["paper"] else "-"
        src = f"{r['paper']:,}" if r["paper"] else "-"
        print(
            f"{r['name']:36s} {r['grid']:>10s} {r['transitions']:>12,d} {src:>12s} {diff:>8s} "
            f"{r['winning']:>8d} {str(r['same_domain']):>10s}"
        )
    print(
        "ddma's solver on SCOTS's abstraction gives SCOTS's winning domain (target cells "
        "added, SCOTS's file leaves them out): "
        + ("yes, both runs" if all(r["same_domain"] for r in rows) else "NO")
    )
    if not args.skip_own:
        print(
            "ddma's own abstraction on the same cells (exact flow, closed cells, pairs "
            "enabled when the reach box lies in the box of the cell centres):"
        )
        for r in rows:
            print(
                f"  {r['name']:36s} transitions {r['own']:>12,d} "
                f"({(r['own'] / r['transitions'] - 1) * 100:+.2f} % vs SCOTS), winning "
                f"{r['own_winning']}"
            )
    print("run times (s, not comparable; source on an i7 3.5 GHz, BDD version):")
    for r, ov in zip(rows, (False, True)):
        print(
            f"  {r['name']:36s} abstraction {r['t_abs']:.1f} (source {PAPER_TIMES[ov][0]}), "
            f"synthesis {r['t_syn']:.1f} (source {PAPER_TIMES[ov][1]})"
        )
    if not all(r["same_domain"] for r in rows) or not all(r["winning"] for r in rows):
        raise SystemExit("ddma's winning domain differs from SCOTS's")


if __name__ == "__main__":
    main()
