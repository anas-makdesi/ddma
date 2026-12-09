"""Rungger and Zamani, HSCC 2016 (the SCOTS tool paper), Sec. 4.1, Table 1: the vehicle
path-planning example run with SCOTS itself, read back into ddma.

The source abstracts a vehicle (tau = 0.3 as h * nint = 0.06 * 5 integration steps; grid
eta = 0.2 on [0, 10]^2 x [-pi - 0.4, pi + 0.4]) and reports in Table 1

- SCOTS #1 (obstacles handled in the synthesis): 37 316 812 transitions, and
- SCOTS #2 (obstacles added to the overflow symbols: by Alg. 1 every pair that starts in an
  obstacle cell or whose box meets one gets no transitions): 18 991 758 transitions,

with run times on the authors' machine (not comparable, printed for information). The paper
used SCOTS v0.1 (BDDs); this script runs SCOTS v0.2 (sparse) through ddma's driver
``ddma_scots_vehicle`` (``ddma.abstraction_tools.scots.run_vehicle``), so the grid follows
v0.2's rule (grid points are multiples of eta: 51 x 51 x 35 points). Not printed in the
paper, taken from the SCOTS v0.2 example code: the vector field and growth bound (those of
[reissig2017feedback] Sec. IX-A), inputs eta = 0.3 on [-1, 1]^2, the 15 obstacles and the
target [9, 9.5] x [0, 0.5]; the integrator is assumed classical Runge-Kutta (5 steps).

SCOTS #2 is derived from SCOTS's abstraction on all cells (#1) by emptying the pairs that
start in, or reach, an obstacle cell. SCOTS v0.2's ``compute_gb`` with the obstacles as its
avoid argument removes only the pairs that start in them; that run is printed as "v0.2
avoid" (its winning domain is the same game).

Then, for each run, it imports SCOTS's transition function into ddma and checks that ddma's
reach-avoid solver gives SCOTS's winning domain, and it counts the transitions of ddma's own
abstraction on the same cells (exact flow instead of Runge-Kutta; closed cells, eq. (24) of
[reissig2017feedback]; pairs enabled when the reach box lies in the box of the cell
centres, half a cell inside SCOTS's grid box), for comparison.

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

PAPER = {"#1": 37_316_812, "#2": 18_991_758}  # Table 1
PAPER_TIMES = {"#1": (100, 413), "#2": (53, 210)}  # t_abs, t_syn in s (i7 3.5 GHz)


def overflow_obstacles(abst, obst):
    """SCOTS #2 from an abstraction on all cells: no transitions out of obstacle cells and
    none for pairs with a successor in an obstacle cell (obstacles as overflow symbols)."""
    n_p = abst.n_inputs
    counts = np.diff(abst.succ_ptr)
    hits = np.bincount(
        np.repeat(np.arange(counts.size), counts),
        weights=obst[abst.succ_idx],
        minlength=counts.size,
    )
    keep = abst.enabled.ravel() & (hits == 0)
    keep.reshape(-1, n_p)[obst] = False
    out = scots.import_abstraction(*scots.export_abstraction(abst))  # a copy
    out.enabled = keep.reshape(abst.enabled.shape)
    return out, int(counts[keep].sum())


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
            out = base / ("avoid" if overflow else "all")
            info = scots.run_vehicle(out, s_eta=eta, obstacles_as_overflow=overflow)
            tf = scots.read_transition_function(out / "tf")
            sg, ig, wd = scots.read_controller(out / "controller")
            abst = scots.import_abstraction(tf, sg, ig)
            obst, target = obstacle_mask(sg), target_mask(sg)
            theirs = wd.mask(sg) | (target & ~obst)
            mine = ddma.reach_avoid(abst, target, obst).domain
            key = "v0.2 avoid" if overflow else "#1"
            rows.append(
                {
                    "name": "v0.2 avoid (no pairs out of obstacles)"
                    if overflow
                    else "SCOTS #1 (obstacles in synthesis)",
                    "key": key,
                    "grid": "x".join(map(str, sg.shape)),
                    "transitions": info["transitions"],
                    "paper": PAPER.get(key) if source_grid else None,
                    "winning": int(theirs.sum()),
                    "same_domain": bool(np.array_equal(mine, theirs)),
                    "t_abs": info["t_abs"],
                    "t_syn": info["t_syn"],
                }
            )
            if not overflow:
                ov, n2 = overflow_obstacles(abst, obst)
                win2 = ddma.reach_avoid(ov, target, obst).domain
                sol2 = scots.solve_with_scots(ov, target=target, avoid=obst)
                rows.append(
                    {
                        "name": "SCOTS #2 (obstacles as overflow)",
                        "key": "#2",
                        "grid": rows[-1]["grid"],
                        "transitions": n2,
                        "paper": PAPER["#2"] if source_grid else None,
                        "winning": int(sol2.winning.sum()),
                        "same_domain": bool(np.array_equal(win2, sol2.winning)),
                    }
                )
                del ov
            del tf, abst
        if not args.skip_own:
            own, _ = vehicle_abstraction(sg, ig)
            own_n = own.n_transitions()
            own_win = int(ddma.reach_avoid(own, target, obst).domain.sum())
    print(
        f"{'run':40s} {'grid':>10s} {'transitions':>12s} {'source':>12s} {'diff':>8s} "
        f"{'winning':>8s} {'ddma=SCOTS':>10s}"
    )
    for r in rows:
        diff = f"{(r['transitions'] / r['paper'] - 1) * 100:+.2f} %" if r["paper"] else "-"
        src = f"{r['paper']:,}" if r["paper"] else "-"
        print(
            f"{r['name']:40s} {r['grid']:>10s} {r['transitions']:>12,d} {src:>12s} {diff:>8s} "
            f"{r['winning']:>8d} {str(r['same_domain']):>10s}"
        )
    print(
        "ddma's solver gives SCOTS's winning domain on every abstraction (target cells "
        "added, SCOTS's file leaves them out): "
        + ("yes" if all(r["same_domain"] for r in rows) else "NO")
    )
    if not args.skip_own:
        n1 = rows[0]["transitions"]
        print(
            "ddma's own abstraction on all cells (exact flow, closed cells, pairs enabled when "
            f"the reach box lies in the box of the cell centres): {own_n:,} transitions "
            f"({(own_n / n1 - 1) * 100:+.2f} % vs SCOTS #1), winning {own_win}"
        )
    print("run times (s, not comparable; source on an i7 3.5 GHz, BDD version):")
    for r in rows:
        if "t_abs" in r:
            t = PAPER_TIMES.get(r["key"])
            src = f" (source {t[0]} / {t[1]})" if t else ""
            print(
                f"  {r['name']:40s} abstraction {r['t_abs']:.1f}, synthesis {r['t_syn']:.1f}{src}"
            )
    if not all(r["same_domain"] for r in rows) or not all(r["winning"] for r in rows):
        raise SystemExit("ddma's winning domain differs from SCOTS's, or a domain is empty")


if __name__ == "__main__":
    main()
