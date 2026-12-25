"""Command line of the comparison result store (:class:`ddma.comparison.ResultStore`).

Run:  python -m ddma.comparison.store list DIR
      python -m ddma.comparison.store import DIR RESULTS.json [--note TEXT]
                                            [--assume-current-version]
      python -m ddma.comparison.store pack DIR ARCHIVE.tar [--benchmark ID] [--method NAME]
      python -m ddma.comparison.store unpack DIR ARCHIVE.tar
      python -m ddma.comparison.store table DIR [--benchmark ID]

``import`` adds the ok runs of a score file written by ``python -m ddma.comparison --json``
(scores only); ``pack`` writes stored runs to one archive file (to keep them outside the
git history, e.g. as a release asset), ``unpack`` adds an archive's runs to a store;
``table`` prints the score tables of the stored runs without running anything.
"""

import argparse
import sys

from ._store import ResultStore


def main(argv=None):
    """Run one store command."""
    p = argparse.ArgumentParser(prog="python -m ddma.comparison.store", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list", help="one line per stored run")
    s.add_argument("store")
    s = sub.add_parser("import", help="import the ok runs of a --json score file")
    s.add_argument("store")
    s.add_argument("json")
    s.add_argument("--note", default="")
    s.add_argument(
        "--assume-current-version",
        action="store_true",
        help="file runs written before method versions were recorded under the current "
        "versions (only if the methods have not changed since)",
    )
    s = sub.add_parser("pack", help="write stored runs to a .tar archive")
    s.add_argument("store")
    s.add_argument("archive")
    s.add_argument("--benchmark")
    s.add_argument("--method")
    s = sub.add_parser("unpack", help="add the runs of an archive to a store")
    s.add_argument("store")
    s.add_argument("archive")
    s = sub.add_parser("table", help="score tables of the stored runs")
    s.add_argument("store")
    s.add_argument("--benchmark")
    s.add_argument(
        "--max-samples",
        type=lambda v: {"none": None, "any": "any"}[v] if v in ("none", "any") else int(v),
        default="any",
        metavar="N|none",
        help="only runs with this sample limit (none: without one)",
    )
    a = p.parse_args(argv)
    store = ResultStore(a.store)
    if a.cmd == "list":
        print(store.summary() or "(empty)")
    elif a.cmd == "import":
        added = store.import_json(
            a.json, note=a.note, assume_current_version=a.assume_current_version
        )
        print(f"{len(added)} runs in {store.root}")
    elif a.cmd == "pack":
        path = store.pack(a.archive, benchmark=a.benchmark, method=a.method)
        print(path)
    elif a.cmd == "unpack":
        added = store.unpack(a.archive)
        print(f"{len(added)} runs added to {store.root}")
    elif a.cmd == "table":
        print(store.results(a.benchmark, max_samples=a.max_samples).to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
