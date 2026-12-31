"""Timings of ddma's game solvers against outside solvers on the same games.

    python benchmarks/games.py                      # all families, outside tools if found
    python benchmarks/games.py --family random      # random parity games only
    python benchmarks/games.py --json out.json      # also write the rows as JSON

Families (each game is solved by every solver that can take it, and the winning regions are
checked to be equal before a time is reported):

``random``  random max-parity games in the style of PGSolver's ``randomgame``
            (:func:`ddma.tools.games.pgsolver.random_parity_game`; ``--sizes``, ``--prios``).
``traffic`` the product game of Coogan and Arcak 2015, Sec. 5.2 (one Rabin pair; the
            reproduction ``reproductions/hscc2015_coogan_synthesis.py``, grid 5x6x12x10).
``vehicle`` the vehicle reach-avoid game of the SCOTS tool paper (Rungger and Zamani 2016,
            Sec. 4.1) on ddma's own abstraction (exact flow, closed cells; ``--eta``).

Solvers: ``ddma.el numpy`` / ``ddma.el cpp`` = :func:`ddma.synthesis.games.solve_emerson_lei` (any
acceptance) with the NumPy reference and the compiled kernel (both must give the same regions
and the same strategy edges, else the row says DIFFERENT);
``ddma.reach`` = :func:`ddma.reach_avoid` (compiled kernel; reach-avoid only, ``box`` rows
or ``exact`` rows); ``scots`` = SCOTS v0.2's ``solve_reachability_game`` (driver
``ddma_scots_solve``, needs ``DDMA_SCOTS_BIN``; its own solve time, file reading excluded);
``oink.<s>`` = Oink's solver ``s`` (needs ``DDMA_OINK_BIN``; Oink's "total solving time",
which includes its preprocessing but not parsing; ``-w`` workers for the parallel ones).
Times are wall-clock seconds on the machine that runs the script; product/abstraction
building and file writing are listed separately and not counted as solving.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from ddma.synthesis.games import Arena, solve_emerson_lei  # noqa: E402
from ddma.tools.games import pgsolver  # noqa: E402

OINK_SOLVERS = ("zlk", "tl", "fpi", "npp", "pp")
OINK_PARALLEL = ("fpi",)  # solvers that use -w (Oink's parallel fixpoint iteration)

ROWS: list[dict] = []


def row(family, game, solver, seconds, n_v, n_e, agrees=True, note=""):
    r = dict(
        family=family,
        game=game,
        solver=solver,
        seconds=None if seconds is None else round(float(seconds), 4),
        vertices=int(n_v),
        edges=int(n_e),
        agrees=bool(agrees),
        note=note,
    )
    ROWS.append(r)
    s = "-" if seconds is None else f"{seconds:9.3f}"
    print(
        f"{family:8s} {game:28s} {solver:14s} {s:>9s} s  V={n_v:>10,d} E={n_e:>11,d}"
        f"  {'ok' if agrees else 'DIFFERENT'} {note}",
        flush=True,
    )


def timed(f, *a, repeat=1, **k):
    best, out = None, None
    for _ in range(repeat):
        t = time.perf_counter()
        out = f(*a, **k)
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return out, best


def same_solution(a, b) -> bool:
    """Same winning regions and the same strategy edges (both players)."""
    ok = np.array_equal(a.win0, b.win0) and np.array_equal(a.win1, b.win1)
    for x, y in ((a.strategy, b.strategy), (a.strategy1, b.strategy1)):
        ok = ok and (x is None) == (y is None) and (x is None or np.array_equal(x, y))
    return bool(ok)


def el_rows(family, name, arena, acc, ref_win0=None, note=lambda sol: ""):
    """Rows ``ddma.el numpy`` and ``ddma.el cpp``; returns the C++ solution (or NumPy's
    when the kernel is not installed)."""
    from ddma.synthesis import games

    sol_np, t_np = timed(solve_emerson_lei, arena, acc, backend="numpy", repeat=3)
    agrees = ref_win0 is None or np.array_equal(sol_np.win0[: ref_win0.size], ref_win0)
    row(family, name, "ddma.el numpy", t_np, arena.n_vertices, arena.n_edges, agrees, note(sol_np))
    if games._core is None:
        return sol_np
    sol, t = timed(solve_emerson_lei, arena, acc, backend="cpp", repeat=3)
    agrees = same_solution(sol, sol_np)
    build = games._LAST_CPP_BUILD_SECONDS[0]
    extra = f"(arena rows {build:.3f} s, solving {t - build:.3f} s)"
    row(
        family,
        name,
        "ddma.el cpp",
        t,
        arena.n_vertices,
        arena.n_edges,
        agrees,
        f"{note(sol)} {extra}",
    )
    return sol


def run_oink(family, name, pg, ref_win0, workers, timeout):
    if pgsolver.oink_binary() is None:
        return
    for s in OINK_SOLVERS:
        variants = [(s, None)]
        if s in OINK_PARALLEL:
            variants.append((s, workers))
        for solver, w in variants:
            label = f"oink.{solver}" + (f" -w{w}" if w else "")
            try:
                res = pgsolver.solve_with_oink(pg, solver, workers=w, timeout=timeout)
            except Exception as e:  # timeout or failure: report, keep going
                row(
                    family,
                    name,
                    label,
                    None,
                    pg.n_vertices,
                    pg.n_edges,
                    False,
                    f"failed: {e!s:.60}",
                )
                continue
            row(
                family,
                name,
                label,
                res.solve_seconds,
                pg.n_vertices,
                pg.n_edges,
                np.array_equal(res.win0, ref_win0),
                f"wall incl. parse {res.wall_seconds:.2f} s",
            )


# ----------------------------------------------------------------------------- families


def family_random(args):
    for n in args.sizes:
        for d in args.prios:
            pg, arena, acc = pgsolver.random_parity_game(n, d, seed=args.seed)
            name = f"n={n:,} d={d}"
            sol = el_rows("random", name, arena, acc)
            run_oink("random", name, pg, sol.win0, args.workers, args.timeout)


def family_traffic(args):
    sys.path.insert(0, str(ROOT / "reproductions"))
    import hscc2015_coogan_synthesis as C

    from ddma.core.goal.labels import label_cells
    from ddma.synthesis.omega import product_game

    abst, t_abs = timed(C.abstraction)
    aut, props, il = C.traffic_automaton(), C.propositions(), C.input_labels()
    il = {k: np.asarray(v, bool).reshape(-1) for k, v in il.items()}
    names = [a for a in aut.aps if a not in il]
    labels = label_cells(abst.X, dict(props), names=names)
    game, t_prod = timed(product_game, abst, aut, labels, il)
    a = game.arena
    name = f"{abst.n_states} cells x {game.n_aut} aut"
    row("traffic", name, "build.abstraction", t_abs, abst.n_states, 0)
    row("traffic", name, "build.product", t_prod, a.n_vertices, a.n_edges)

    def cells(sol):
        w = sol.win0[: game.n_cells * game.n_aut].reshape(game.n_cells, game.n_aut)
        return f"winning cells {int(w[:, int(aut.initial[0][0])].sum())}"

    sol = el_rows("traffic", name, a, aut.acceptance, note=cells)
    if pgsolver.oink_binary() is not None:
        pg = pgsolver.to_parity_game(a, aut.acceptance)
        run_oink("traffic", name, pg, sol.win0, args.workers, args.timeout)


def reach_arena(abst, target, avoid):
    """Reach-avoid as a Büchi game: cell vertices (controller) -> pair vertices
    (environment) -> successor cells; target cells (outside avoid) loop with colour 0;
    avoid cells and cells without enabled inputs have no edges (the controller loses)."""
    from ddma.core.goal.automata import Acceptance

    nq, npu = abst.enabled.shape
    tgt = np.asarray(target, bool).ravel() & ~np.asarray(avoid, bool).ravel()
    av = np.asarray(avoid, bool).ravel()
    play = ~tgt & ~av
    en = abst.enabled & play[:, None]
    q, p = np.nonzero(en)
    pair = nq + np.arange(q.size)
    ptr = np.asarray(abst.succ_ptr, np.int64)
    rows = q * npu + p
    cnt = ptr[rows + 1] - ptr[rows]
    starts = np.repeat(ptr[rows] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    succ = np.asarray(abst.succ_idx, np.int64)[np.arange(int(cnt.sum())) + starts]
    t_ids = np.flatnonzero(tgt)
    src = np.concatenate([q, np.repeat(pair, cnt), t_ids])
    dst = np.concatenate([pair, succ, t_ids])
    col = np.zeros(src.size, np.uint64)
    col[src.size - t_ids.size :] = 1
    owner = np.concatenate([np.zeros(nq, np.int8), np.ones(q.size, np.int8)])
    return Arena(owner, src, dst, col), Acceptance("Inf", set=0)


def family_vehicle(args):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_scots import obstacle_mask, target_mask, vehicle_abstraction

    import ddma
    from ddma.tools.abstraction import scots

    eta = args.eta
    sg = scots.UniformGrid.scots((0, 0, -np.pi - 0.4), (10, 10, np.pi + 0.4), (eta,) * 3)
    ig = scots.UniformGrid.scots((-1, -1), (1, 1), (0.3, 0.3))
    (own, _), t_abs = timed(vehicle_abstraction, sg, ig)
    obst, target = obstacle_mask(sg), target_mask(sg)
    name = f"eta={eta} {'x'.join(map(str, sg.shape))}"
    n_tr = own.n_transitions()
    row("vehicle", name, "build.abstraction", t_abs, own.n_states, n_tr)
    ref, t = timed(ddma.reach_avoid, own, target, obst, repeat=3)
    win = ref.domain.ravel()
    row("vehicle", name, "ddma.reach box", t, own.n_states, n_tr, True, f"winning {int(win.sum())}")
    ex, t_ex = timed(lambda: scots.import_abstraction(*scots.export_abstraction(own)))
    row("vehicle", name, "build.exact rows", t_ex, own.n_states, int(np.asarray(ex.succ_idx).size))
    r2, t = timed(ddma.reach_avoid, ex, target, obst, repeat=3)
    row(
        "vehicle",
        name,
        "ddma.reach exact",
        t,
        own.n_states,
        n_tr,
        np.array_equal(r2.domain.ravel(), win),
    )
    if _has_scots():
        sol = scots.solve_with_scots(ex, target=target, avoid=obst)
        import re

        m = re.search(r"solve_seconds:\s*([0-9.eE+-]+)", sol.log)
        row(
            "vehicle",
            name,
            "scots",
            float(m.group(1)) if m else None,
            own.n_states,
            n_tr,
            np.array_equal(sol.winning.ravel(), win),
        )
    if args.skip_generic:
        return
    arena, acc = reach_arena(ex, target, obst)
    sol = el_rows("vehicle", name, arena, acc, ref_win0=win)
    if pgsolver.oink_binary() is not None:
        pg = pgsolver.to_parity_game(arena, acc)
        run_oink("vehicle", name, pg, sol.win0, args.workers, args.timeout)


def _has_scots() -> bool:
    from ddma.tools.abstraction import scots

    return scots.driver_path("ddma_scots_solve") is not None


FAMILIES = {"random": family_random, "traffic": family_traffic, "vehicle": family_vehicle}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--prios", type=int, nargs="+", default=[8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.2, help="vehicle grid spacing (source 0.2)")
    ap.add_argument("--skip-generic", action="store_true", help="vehicle: skip ddma.el and Oink")
    ap.add_argument("--workers", type=int, default=4, help="Oink -w for parallel solvers")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    print(
        f"machine: {platform.processor() or platform.machine()}, python {platform.python_version()}"
    )
    print(
        f"oink: {pgsolver.oink_binary() or 'not found'}; "
        f"scots: {'found' if _has_scots() else 'not found'}"
    )
    for f in args.family:
        FAMILIES[f](args)
    if args.json:
        Path(args.json).write_text(json.dumps(ROWS, indent=1))
    bad = [r for r in ROWS if not r["agrees"]]
    if bad:
        print(f"{len(bad)} solver runs gave different winning regions")
        sys.exit(1)


if __name__ == "__main__":
    main()
