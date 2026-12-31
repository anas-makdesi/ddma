"""How much the box costs: grid transitions from a tool's box vs from its zonotope.

    python .github/scripts/zonotope_vs_box.py run DIR --tool juliareach
    python .github/scripts/zonotope_vs_box.py prepare DIR --tool cora   # write requests
    (run-command: ddma_cora_cli on every DIR/*.in.json)
    python .github/scripts/zonotope_vs_box.py check DIR --tool cora     # read answers

Small settings only (CI minutes, no long runs):

1. ``course``: the small course (entry ``vehicle_reach_course``) on a coarse centred grid
   (``--cells``, default 15 x 15 x 11) with the inputs {0, +-0.9}^2: the whole abstraction
   once from the tool's sets; transitions, winning cells and whether the start is won, with
   successor cells from the box alone and from box and zonotope.
2. ``course_pairs`` and ``maze_pairs``: ``--pairs`` random (cell, input) pairs of the head-to-
   head grids (course 25 x 25 x 21 with 25 inputs; maze 76 x 76 x 41 with 49 inputs, entry
   ``vehicle_reach_kazemi``): successor cells per enabled pair with the box and with the
   zonotope, and a check that sampled exact successors (constant disturbances in W) lie in
   the kept cells.

The results go to DIR/summary.json and DIR/summary.md (printed too). For CORA the requests
are recorded and replayed exactly as in cora_roundtrip.py (MATLAB is licensed only inside
run-command on GitHub Actions).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

from ddma.benchmarks import get, vehicle_maze
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.methods.symbolic import _index_boxes_edges, grid_partition
from ddma.synthesis.controllers import reach_avoid
from ddma.tools.reach import oracle_from_system
from ddma.tools.reach.cora import _BatchSession

COURSE_INPUTS = (-0.9, -0.45, 0.0, 0.45, 0.9)
MAZE_INPUTS = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)


class Recorder:
    """CORA session that writes each request (prepare) or reads its answer (check)."""

    def __init__(self, folder: Path, mode: str):
        self.folder, self.mode, self.i = folder, mode, 0

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        self.i += 1
        stem = self.folder / f"z{self.i:04d}"
        req = _BatchSession.request(name, fun, n, m, lo, hi, ulo, uhi, tau, options)
        k = len(lo)
        if self.mode == "prepare":
            Path(f"{stem}.in.json").write_text(json.dumps(req))
            c = 0.5 * (np.asarray(lo) + np.asarray(hi))
            sets = [[{"c": ci.tolist(), "G": np.zeros((n, 0)).tolist()}] for ci in c]
            return c, c, np.ones(k, bool), "", sets
        if json.loads(Path(f"{stem}.in.json").read_text()) != json.loads(json.dumps(req)):
            raise SystemExit(f"request {stem} changed between prepare and check")
        out = json.loads(Path(f"{stem}.out.json").read_text())
        return _BatchSession.parse(out, k, n)


def oracle(entry, tool, session):
    kw = {"session": session} if session is not None else {}
    if tool == "juliareach":
        kw["constant_disturbance"] = True
    return oracle_from_system(entry.system, tool, entry.setup["tau"], **kw)


def box_only(abst):
    """The same abstraction with successor cells from the boxes alone."""
    b = copy.copy(abst)
    b.succ_ptr = b.succ_idx = None
    return b


def reach(abst, entry):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    avoid = np.zeros(abst.n_states, bool)
    for B in entry.spec.sets["avoid"].members:
        avoid |= np.all((lo <= B.hi) & (hi >= B.lo), axis=1)
    T = entry.spec.sets["target"]
    target = np.all((lo >= T.lo) & (hi <= T.hi), axis=1) & ~avoid
    ctrl = reach_avoid(abst, target, avoid)
    x0 = np.asarray(vehicle_maze.COURSE_START)
    start = np.all((lo <= x0) & (hi >= x0), axis=1)
    return {
        "winning_cells": int(ctrl.domain.sum()),
        "winning_fraction": float(ctrl.domain.mean()),
        "start_won": bool(start.any() and ctrl.domain[start].all()),
    }


def course(tool, session, cells):
    entry = get("vehicle_reach_course")
    X = entry.sets["X"]
    Xp = grid_partition(X, cells, centred=True)
    axes = (-0.9, 0.0, 0.9)
    inputs = np.array(np.meshgrid(axes, axes, indexing="ij")).reshape(2, -1).T
    o = oracle(entry, tool, session)
    t = time.time()
    zon = build_oracle_abstraction(o, X, inputs, Xp, cells_may_leave_X=True, use_sets=True)
    seconds = time.time() - t
    box = box_only(zon)
    return {
        "grid": list(cells),
        "inputs": len(inputs),
        "pairs": int(zon.n_states * zon.n_inputs),
        "enabled_pairs": int(zon.enabled.sum()),
        "tool_failures": int(o.failures),
        "seconds": round(seconds, 1),
        "box": {"transitions": box.n_transitions(), **reach(box, entry)},
        "zonotope": {"transitions": zon.n_transitions(), **reach(zon, entry)},
    }


def pairs(tool, session, entry_id, cells, axis, n_pairs, seed=0):
    entry = get(entry_id)
    X = entry.sets["X"]
    Xp = grid_partition(X, cells, centred=True)
    inputs = np.array(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1).T
    rng = np.random.default_rng(seed)
    q = rng.integers(0, Xp.n_cells, n_pairs)
    p = rng.integers(0, len(inputs), n_pairs)
    lo, hi = Xp.cell_boxes(q)
    u = inputs[p]
    o = oracle(entry, tool, session)
    t = time.time()
    ylo, yhi, sets = o.set_image(lo, hi, u)
    seconds = time.time() - t
    X_lo, X_hi = np.asarray(X.lo), np.asarray(X.hi)
    _, f, g = _index_boxes_edges(ylo, yhi, Xp.edges, X_lo, X_hi)
    # enabled as in build_box_abstraction (with its 2e-12 rounding slack)
    slack_lo, slack_hi = 2e-12 * (1 + np.abs(X_lo)), 2e-12 * (1 + np.abs(X_hi))
    ok = np.all(ylo >= X_lo - slack_lo, axis=1) & np.all(yhi <= X_hi + slack_hi, axis=1)
    ok &= np.all(np.isfinite(ylo), axis=1)
    W = entry.system.disturbance.support
    n_box, n_zon, misses = [], [], 0
    for k in np.flatnonzero(ok):
        grids = np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(f[k], g[k])], indexing="ij")
        cand = np.ravel_multi_index(tuple(m.ravel() for m in grids), Xp.shape)
        clo, chi = Xp.cell_boxes(cand)
        keep = np.zeros(cand.size, bool)
        for Z in sets[k]:
            keep |= Z.meets_boxes(clo, chi)
        if not sets[k]:
            keep[:] = True
        n_box.append(cand.size)
        n_zon.append(int(keep.sum()))
        # exact successors of sampled states under sampled constant disturbances
        x = rng.uniform(lo[k], hi[k], size=(64, 3))
        w = rng.uniform(W.lo, W.hi, size=(64, 3))
        y = vehicle_maze.flow(x, u[k], entry.setup["tau"], w)
        clo_k, chi_k = clo[keep], chi[keep]
        inside = np.any(
            np.all((y[:, None, :] >= clo_k - 1e-9) & (y[:, None, :] <= chi_k + 1e-9), axis=2),
            axis=1,
        )
        misses += int((~inside).sum())
    n_box, n_zon = np.asarray(n_box, float), np.asarray(n_zon, float)
    orders = [Z.n_generators for s in sets for Z in s]
    return {
        "grid": list(cells),
        "inputs": len(inputs),
        "pairs_sampled": int(n_pairs),
        "enabled": int(ok.sum()),
        "tool_failures": int(o.failures),
        "seconds": round(seconds, 1),
        "mean_cells_box": float(n_box.mean()) if n_box.size else None,
        "mean_cells_zonotope": float(n_zon.mean()) if n_zon.size else None,
        "ratio_of_means": float(n_zon.sum() / n_box.sum()) if n_box.size else None,
        "median_ratio": float(np.median(n_zon / n_box)) if n_box.size else None,
        "max_generators": int(max(orders)) if orders else 0,
        "sampled_successors_outside_kept_cells": misses,
    }


def table(res, tool):
    lines = [f"## {tool}: box vs zonotope successor cells", ""]
    c = res.get("course")
    if c:
        lines += [
            f"Course, grid {c['grid']} centred, {c['inputs']} inputs, {c['pairs']:,} pairs "
            f"({c['enabled_pairs']:,} enabled, {c['tool_failures']} tool failures, "
            f"{c['seconds']} s):",
            "",
            "| successor cells from | transitions | winning cells | share | start won |",
            "|---|---|---|---|---|",
        ]
        for k in ("box", "zonotope"):
            r = c[k]
            lines.append(
                f"| {k} | {r['transitions']:,} | {r['winning_cells']:,} | "
                f"{100 * r['winning_fraction']:.1f} % | {r['start_won']} |"
            )
        lines.append("")
    for name in ("course_pairs", "maze_pairs"):
        r = res.get(name)
        if not r:
            continue
        lines += [
            f"{name}: grid {r['grid']}, {r['inputs']} inputs, {r['pairs_sampled']} sampled "
            f"pairs, {r['enabled']} enabled, {r['tool_failures']} tool failures, "
            f"{r['seconds']} s: mean successor cells {r['mean_cells_box']} (box) vs "
            f"{r['mean_cells_zonotope']} (zonotope), ratio {r['ratio_of_means']}, median "
            f"ratio {r['median_ratio']}; sampled successors outside the kept cells: "
            f"{r['sampled_successors_outside_kept_cells']}",
            "",
        ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "prepare", "check"))
    ap.add_argument("folder")
    ap.add_argument("--tool", choices=("cora", "juliareach"), required=True)
    ap.add_argument("--cells", default="15,15,11")
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--skip-course", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.folder)
    d.mkdir(parents=True, exist_ok=True)
    session = None
    if a.tool == "cora":
        if a.mode == "run":
            raise SystemExit("CORA: use prepare / check (see the docstring)")
        session = Recorder(d, a.mode)
    elif a.mode != "run":
        raise SystemExit("JuliaReach: use run")
    cells = tuple(int(v) for v in a.cells.split(","))
    res = {"tool": a.tool}
    if not a.skip_course:
        res["course"] = course(a.tool, session, cells)
    res["course_pairs"] = pairs(
        a.tool, session, "vehicle_reach_course", (25, 25, 21), COURSE_INPUTS, a.pairs
    )
    res["maze_pairs"] = pairs(
        a.tool, session, "vehicle_reach_kazemi", (76, 76, 41), MAZE_INPUTS, a.pairs, seed=1
    )
    if a.mode == "prepare":
        print(f"wrote {session.i} requests to {d}")
        return 0
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    md = table(res, a.tool)
    (d / "summary.md").write_text(md)
    print(md)
    bad = sum(
        res[k]["sampled_successors_outside_kept_cells"] for k in ("course_pairs", "maze_pairs")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
