"""Command line of the comparison harness.

Run:  python -m ddma.comparison [--preset quick|full] [--benchmarks ID ...]
                                [--methods NAME ...] [--json PATH] [--markdown PATH]
                                [--seeds N] [--show-skipped] [--no-scores] [--dominance]
                                [--timing-repeats N] [--max-samples N|n_data] [--store DIR]
                                [--store-level scores|set|full] [--refresh [NAME ...]]

With --store, runs already stored in DIR (same method version, entry, budget and data) are
loaded instead of computed, and new runs are saved there with their computed sets
(``python -m ddma.comparison.store --help`` lists, imports and archives stored runs).
"""

import argparse
import sys

from . import compare, methods


def main(argv=None):
    """Run the comparison and print (or write) the tables."""
    p = argparse.ArgumentParser(prog="python -m ddma.comparison", description=__doc__)
    p.add_argument("--preset", default="quick", choices=["quick", "full"])
    p.add_argument("--benchmarks", nargs="*", help="benchmark IDs (default: all)")
    p.add_argument("--methods", nargs="*", help="method names (default: all registered)")
    p.add_argument("--json", help="write every run as JSON to this file")
    p.add_argument("--markdown", help="write the tables as Markdown to this file")
    p.add_argument("--list", action="store_true", help="list the registered methods and exit")
    p.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="run with seeds 0..N-1 and show the median and range of each metric",
    )
    p.add_argument(
        "--show-skipped",
        action="store_true",
        help="also list the runs that did not apply, with the reason",
    )
    p.add_argument(
        "--no-scores",
        action="store_true",
        help="leave out the score table over the criteria after each table",
    )
    p.add_argument(
        "--dominance",
        action="store_true",
        help="also show the Pareto dominance matrix and the count over all entries",
    )
    p.add_argument(
        "--timing-repeats",
        type=int,
        default=None,
        help="run each method N times on the same data and report the mean run time",
    )
    p.add_argument(
        "--max-samples",
        metavar="N",
        default=None,
        help="one sample limit for every method: a number (the recorded data get that many "
        "rows too), or 'n_data' for the size of each entry's recorded data",
    )
    p.add_argument(
        "--blas-threads",
        type=int,
        default=None,
        help="threads of NumPy's linear algebra in each run (default 1; 0: the library's "
        "own setting, usually all cores)",
    )
    p.add_argument(
        "--store",
        metavar="DIR",
        help="load runs already stored in DIR instead of computing them; save new runs there",
    )
    p.add_argument(
        "--store-level",
        default="set",
        choices=["scores", "set", "full"],
        help="what --store keeps of new runs: scores only; also the computed set and "
        "controller (default); or also the whole result with its abstraction",
    )
    p.add_argument(
        "--refresh",
        nargs="*",
        metavar="NAME",
        default=None,
        help="with --store: recompute (and store again) these methods, or all if none named",
    )
    a = p.parse_args(argv)
    if a.refresh is not None and not a.store:
        p.error("--refresh needs --store")
    if a.seeds is not None and a.seeds < 1:
        p.error("--seeds needs at least 1")
    if a.max_samples is not None and a.max_samples != "n_data":
        try:
            a.max_samples = int(a.max_samples)
        except ValueError:
            p.error("--max-samples needs a whole number or 'n_data'")
        if a.max_samples < 1:
            p.error("--max-samples needs at least 1")
    if a.list:
        for m in methods():
            src = "; ".join(map(str, m.sources)) or "new, unpublished"
            print(f"{m.name:48s} {m.task:14s} {src}")
            if m.scope is not None:
                print(f"{'':48s} covers: {m.scope.describe()}")
        return 0

    def progress(r):
        t = r.metrics.get("runtime_s")
        extra = f" {t:.2f}s" if t is not None else ""
        if r.status != "not_applicable":
            if "loaded from the result store" in r.message:
                extra += " (stored)"
            print(f"  {r.benchmark:18s} {r.method:48s} {r.status}{extra}", file=sys.stderr)

    seeds = None if a.seeds is None else range(a.seeds)
    budgets = None
    extra_options = {}
    if a.timing_repeats is not None:
        if a.timing_repeats < 1:
            p.error("--timing-repeats needs at least 1")
        extra_options["timing_repeats"] = a.timing_repeats
    if a.blas_threads is not None:
        if a.blas_threads < 0:
            p.error("--blas-threads needs 0 or more")
        extra_options["blas_threads"] = a.blas_threads or None
    if extra_options:
        from dataclasses import replace

        from .. import benchmarks as _bm
        from . import _core

        budgets = {}
        for bid in a.benchmarks or _bm.ids():
            b = _core.default_budget(bid, a.preset)
            budgets[bid] = replace(b, options={**b.options, **extra_options})
    store = None
    if a.store:
        from ._store import ResultStore

        store = ResultStore(a.store, level=a.store_level)
    refresh = False if a.refresh is None else (a.refresh or True)
    res = compare(
        a.benchmarks or None,
        a.methods or None,
        budgets,
        preset=a.preset,
        progress=progress,
        seeds=seeds,
        store=store,
        refresh=refresh,
        max_samples=a.max_samples,
    )
    md = (
        res.coverage()
        + "\n"
        + res.to_markdown(
            show_skipped=a.show_skipped, scores=not a.no_scores, dominance=a.dominance
        )
    )
    if a.dominance:
        md += "\n**Dominance over all entries**\n\n" + res.dominance_counts()
    if a.markdown:
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write(md)
    else:
        print(md)
    if a.json:
        res.to_json(a.json, preset=a.preset)
    return 1 if any(r.status == "error" for r in res.runs) else 0


if __name__ == "__main__":
    sys.exit(main())
