"""Time and memory of every registered comparison method, split by stage.

    python benchmarks/profile_methods.py                       # quick preset, all methods
    python benchmarks/profile_methods.py --methods ddma.symbolic.monotone --benchmarks acc2d_l4dc
    python benchmarks/profile_methods.py --json prof.json --markdown prof.md --timeout 120

Every (method, benchmark entry) pair that applies is run once through the comparison
harness (``ddma.comparison.run_method``), each in a fresh Python process so that memory
and caches of one run do not leak into the next. While it runs, a sampling thread looks at
the main thread's Python stack every ``--interval`` seconds and charges the elapsed time to
a *stage*:

- ``data``: drawing the shared data set (cached across methods in a normal harness run);
- ``estimation``: learning bounds or models from data (Lipschitz / Jacobian / growth
  bounds, monotone maps, scenario fits);
- ``transitions``: building the abstraction (successor boxes, cell ranges, reachable
  sets, outside tools);
- ``synthesis``: fixed points, games and controller extraction;
- ``certificates``: Lyapunov / simulation functions, model reduction, linear algebra;
- ``other``: the rest of the method's own code;
- ``evaluation``: the harness's metrics after the method returned (not part of the
  method's cost, shown so the totals add up).

The stage of a sample is that of the innermost ddma frame on the stack that matches a rule
in :data:`RULES` (so lazily computed transitions inside a fixed point count as
transitions). Compiled kernels release the GIL, so time inside them is charged to the
Python function that called them. Peak memory is the resident set size (RSS, includes
NumPy and C++ allocations) sampled during the run, minus the RSS just before it.

Outputs: a table on stdout, optionally JSON (one record per run with the stage times, the
peak memory and the hottest functions) and Markdown. Results of the methods are not
changed or inspected; this script only measures.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter

STAGES = (
    "data",
    "estimation",
    "transitions",
    "synthesis",
    "certificates",
    "other",
    "evaluation",
)

#: (stage, module names, function names). A frame matches when its module (the file name
#: under ``ddma/`` without ``.py``, sub-packages joined with dots) is listed, or its
#: function name is listed; ``None`` means any. Function rules are checked before module
#: rules, in this order, so e.g. ``growth_bound.fit_growth_matrix`` is estimation although
#: ``growth_bound`` is a transitions module.
FUNCTION_RULES: tuple[tuple[str, frozenset], ...] = (
    (
        "estimation",
        frozenset(
            {
                "fit_growth_matrix",
                "growth_bound_samples",
                "_fit_many",
                "fit_scenario_growth",
                "estimate_flow_lipschitz",
                "sample_cell",
                "from_data",
                "estimate_derivative_bounds",
                "estimate_jacobian_box",
                "max_slope_lipschitz",
                "evt_lipschitz",
                "local_disturbance",
            }
        ),
    ),
    (
        "synthesis",
        frozenset(
            {
                "safety",
                "_safety_exact",
                "_safety_lazy",
                "safety_horizon",
                "reach_avoid",
                "_reach_avoid_exact",
                "safety_controller",
                "multilayer_safety",
                "multilayer_reach_avoid",
                "cpre",
                "cooperative_pre",
                "pre",
                "domain",
                "maximal_controller",
                "classical",
                "_monotone_search",
                "monotone_envelope",
                "embedding_envelope",
                "attractor",
                "solve_emerson_lei",
            }
        ),
    ),
)

MODULE_RULES: tuple[tuple[str, frozenset], ...] = (
    ("data", frozenset({"benchmarks", "benchmarks._core", "statespace"})),
    (
        "estimation",
        frozenset(
            {
                "bound_estimators",
                "msm",
                "partitioned",
                "_bd_components",
                "bounded_derivatives",
                "growth",
                "_box_lp",
                "_signs",
            }
        ),
    ),
    (
        "synthesis",
        frozenset({"synthesis", "games", "omega_synthesis", "invariance", "lazy_monotone"}),
    ),
    (
        "certificates",
        frozenset(
            {
                "certificates",
                "reduction",
                "reachability",
                "approximate_bisimulation",
                "hierarchical_control",
                "reduced_control",
                "compositional",
            }
        ),
    ),
    (
        "transitions",
        frozenset(
            {
                "abstraction",
                "symbolic",
                "partition",
                "cell_shape",
                "jacobian_image",
                "interval_reachability",
                "interval",
                "mixed_monotone",
                "embedding",
                "oracles",
                "growth_bound",
                "scenario_growth",
                "multilayer",
                "incremental_stability",
                "linear_symbolic",
                "switched_symbolic",
                "forward_complete",
                "core.zonotope",
                "core.transitions",
            }
        ),
    ),
)
#: whole sub-packages (prefix match)
PACKAGE_RULES = (
    ("transitions", ("reach_tools", "abstraction_tools")),
    ("data", ("benchmarks",)),
)


def _ddma_module(filename: str, root: str) -> str | None:
    """``ddma`` module name of a file (``comparison._core``), or None outside ddma."""
    if not filename.startswith(root):
        return None
    rel = filename[len(root) :].lstrip(os.sep)
    if rel.endswith(".py"):
        rel = rel[:-3]
    rel = rel.replace(os.sep, ".")
    return rel[: -len(".__init__")] if rel.endswith(".__init__") else rel


def classify(stack: list[tuple[str | None, str]]) -> str:
    """Stage of one sample. ``stack``: ``(ddma module or None, function)`` from the
    outermost to the innermost frame."""
    for mod, fn in stack:  # harness phases first (outermost wins)
        if mod == "comparison._core" and fn == "data":
            return "data"
        if mod == "comparison._tasks" or (mod or "").startswith("comparison._criteria"):
            return "evaluation"
    for mod, fn in reversed(stack):  # then the innermost matching ddma frame
        if mod is None or mod.startswith("comparison"):
            continue
        for stage, names in FUNCTION_RULES:
            if fn in names:
                return stage
        for stage, mods in MODULE_RULES:
            if mod in mods:
                return stage
        for stage, prefixes in PACKAGE_RULES:
            if mod.split(".")[0] in prefixes:
                return stage
    return "other"


class Sampler(threading.Thread):
    """Samples the main thread's stack and the process RSS every ``interval`` seconds."""

    def __init__(self, interval: float, root: str):
        super().__init__(daemon=True)
        self.interval = interval
        self.root = root
        self.main = threading.main_thread().ident
        self.stop = threading.Event()
        self.stages: Counter = Counter()
        self.ddma_funcs: Counter = Counter()
        self.leaf_funcs: Counter = Counter()
        self.peak_rss = _rss()
        self.samples = 0

    def run(self):
        last = time.perf_counter()
        while not self.stop.wait(self.interval):
            now = time.perf_counter()
            dt, last = now - last, now
            frame = sys._current_frames().get(self.main)
            if frame is None:
                continue
            stack, leaf, inner = [], None, None
            f = frame
            while f is not None:
                code = f.f_code
                mod = _ddma_module(code.co_filename, self.root)
                stack.append((mod, code.co_name))
                if leaf is None:
                    leaf = f"{os.path.basename(code.co_filename)}:{code.co_name}"
                if inner is None and mod is not None and not mod.startswith("comparison"):
                    inner = f"{mod}.{getattr(code, 'co_qualname', code.co_name)}"
                f = f.f_back
            stack.reverse()
            self.stages[classify(stack)] += dt
            if inner is not None:
                self.ddma_funcs[inner] += dt
            self.leaf_funcs[leaf] += dt
            self.peak_rss = max(self.peak_rss, _rss())
            self.samples += 1


def _rss() -> int:
    """Current resident set size in bytes (Linux /proc; macOS: the peak so far;
    Windows: not measured, 0)."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        try:
            import resource  # Unix only
        except ImportError:
            return 0
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r if sys.platform == "darwin" else r * 1024


def profile_one(method: str, benchmark: str, preset: str, interval: float, top: int = 8):
    """Profile one run in this process; returns a JSON-ready dict."""
    import ddma
    from ddma import comparison as cmp
    from ddma.comparison._core import Context

    root = os.path.dirname(os.path.abspath(ddma.__file__))
    from ddma import benchmarks as bm

    b = bm.get(benchmark)
    ctx = Context(b, cmp.default_budget(benchmark, preset))
    rss0 = _rss()
    s = Sampler(interval, root)
    s.start()
    t0 = time.perf_counter()
    run = cmp.run_method(method, b, context=ctx)
    wall = time.perf_counter() - t0
    s.stop.set()
    s.join()
    peak = max(s.peak_rss, _rss())
    if not any(s.stages.values()):  # over before the first sample (30 ms on a busy machine)
        s.stages["other"] = wall
    sampled = sum(s.stages.values())
    scale = wall / sampled  # spread the last partial interval proportionally
    return {
        "method": method,
        "benchmark": benchmark,
        "preset": preset,
        "status": run.status,
        "message": ((run.message or "").splitlines() or [""])[0][:200]
        if run.status != "ok"
        else "",
        "wall_s": wall,
        "method_runtime_s": (run.metrics or {}).get("runtime_s"),
        "stages_s": {k: s.stages.get(k, 0.0) * scale for k in STAGES},
        "rss_before_mb": rss0 / 2**20,
        "peak_rss_delta_mb": max(0, peak - rss0) / 2**20,
        "samples": s.samples,
        "top_ddma_functions": [(k, v * scale) for k, v in s.ddma_funcs.most_common(top)],
        "top_leaf_functions": [(k, v * scale) for k, v in s.leaf_funcs.most_common(top)],
        "threads": ddma.get_num_threads(),
        "openmp": ddma.openmp_available(),
    }


def applicable_pairs(preset: str, methods=None, benchmarks=None):
    """(method, benchmark) pairs whose task and method apply (cheap checks, no runs)."""
    from ddma import benchmarks as bm
    from ddma import comparison as cmp
    from ddma.comparison._core import Context, _not_applicable

    ms = [cmp.get_method(m) for m in methods] if methods else cmp.methods()
    pairs, skipped = [], []
    for bid in benchmarks or bm.ids():
        try:
            ctx = Context(bm.get(bid), cmp.default_budget(bid, preset))
        except Exception as exc:  # an entry that cannot even be set up
            skipped.extend((m.name, bid, f"context: {exc}") for m in ms)
            continue
        for m in ms:
            why = _not_applicable(m, ctx)
            (pairs.append((m.name, bid)) if why is None else skipped.append((m.name, bid, why)))
    return pairs, skipped


def _child(method, bench, args) -> dict:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--worker",
        method,
        bench,
        "--preset",
        args.preset,
        "--interval",
        str(args.interval),
    ]
    t0 = time.perf_counter()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {
            "method": method,
            "benchmark": bench,
            "preset": args.preset,
            "status": "timeout",
            "wall_s": time.perf_counter() - t0,
            "message": f"stopped after {args.timeout} s",
        }
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if out.returncode != 0 or not lines:
        return {
            "method": method,
            "benchmark": bench,
            "preset": args.preset,
            "status": "crash",
            "wall_s": time.perf_counter() - t0,
            "message": (out.stderr or out.stdout).strip().splitlines()[-1:][0][:200]
            if (out.stderr or out.stdout).strip()
            else f"exit {out.returncode}",
        }
    return json.loads(lines[-1])


def to_markdown(records) -> str:
    """Markdown table: one row per run, slowest first."""
    head = "| method | benchmark | status | wall s | " + " | ".join(STAGES) + " | peak MB |"
    rows = [head, "|" + "---|" * (len(STAGES) + 5)]
    for r in sorted(records, key=lambda r: -r.get("wall_s", 0)):
        st = r.get("stages_s") or {}
        rows.append(
            f"| {r['method']} | {r['benchmark']} | {r['status']} | {r.get('wall_s', 0):.2f} | "
            + " | ".join(f"{st.get(k, 0):.2f}" for k in STAGES)
            + f" | {r.get('peak_rss_delta_mb', float('nan')):.0f} |"
        )
    return "\n".join(rows) + "\n"


def summary(records) -> dict:
    """Totals per stage and the functions with most time over all runs."""
    stages, funcs = Counter(), Counter()
    for r in records:
        stages.update(r.get("stages_s") or {})
        for k, v in r.get("top_ddma_functions") or []:
            funcs[k] += v
    return {"stages_s": dict(stages), "top_ddma_functions": funcs.most_common(25)}


def main(argv=None):
    """Command line; see the module docstring."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", default="quick", choices=["quick", "full"])
    p.add_argument("--methods", nargs="*")
    p.add_argument("--benchmarks", nargs="*")
    p.add_argument("--interval", type=float, default=0.002, help="sampling period (s)")
    p.add_argument("--timeout", type=float, default=300.0, help="per run (s)")
    p.add_argument("--json")
    p.add_argument("--markdown")
    p.add_argument("--in-process", action="store_true", help="no subprocess per run")
    p.add_argument("--worker", nargs=2, metavar=("METHOD", "BENCHMARK"), help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker:
        print(json.dumps(profile_one(*args.worker, args.preset, args.interval)))
        return 0

    pairs, skipped = applicable_pairs(args.preset, args.methods, args.benchmarks)
    print(f"{len(pairs)} runs apply ({len(skipped)} pairs do not)", flush=True)
    records = []
    for i, (m, b) in enumerate(pairs, 1):
        r = profile_one(m, b, args.preset, args.interval) if args.in_process else _child(m, b, args)
        records.append(r)
        st = r.get("stages_s") or {}
        main_stage = max(st, key=st.get) if st else "-"
        print(
            f"[{i}/{len(pairs)}] {b:24s} {m:55s} {r['status']:8s} {r.get('wall_s', 0):7.2f}s "
            f"{r.get('peak_rss_delta_mb', 0):6.0f} MB  main: {main_stage}",
            flush=True,
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {"records": records, "summary": summary(records), "not_applicable": skipped},
                fh,
                indent=1,
            )
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(to_markdown(records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
