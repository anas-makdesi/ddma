"""Write reference_benchmarks.mat: the Python benchmark entries evaluated on random points.

Run from the repository root:  python matlab/tests/make_reference_benchmarks.py
The MATLAB entries (+ddma/+benchmarks) must give the same values (run_benchmark_tests.m).
"""

from pathlib import Path

import numpy as np
from scipy.io import savemat

from ddma import benchmarks


def box(b):
    return {"lo": b.lo[None, :], "hi": b.hi[None, :]}


def main():
    rng = np.random.default_rng(0)
    out = {"ids": np.array(benchmarks.ids(), dtype=object)}
    for b in benchmarks.all_benchmarks():
        s = b.system
        n = 50
        if s.n_x:
            X, U = b.sets["X"].sample(rng, n), b.sets["U"].sample(rng, n)
        else:
            X, U = np.zeros((n, 0)), b.sets["Z"].sample(rng, n)
        W = b.noise.sample(rng, n)
        out[b.id] = {
            "X": X,
            "U": U,
            "W": W,
            "value": s(X, U, W),
            "n": np.array([s.n_x, s.n_u, s.n_w, s.n_r], float),
            "time": s.time,
            "key": b.source.key,
            "location": b.source.location,
            "status": b.status,
            "tags": np.array(sorted(b.tags), dtype=object),
            "sets": {k: box(v) for k, v in b.sets.items()},
            "spec_kind": b.spec.kind,
            "spec_sets": {k: box(v) for k, v in b.spec.sets.items()} or {"none": 0.0},
            "noise_kind": b.noise.kind,
        }
        if s.known_part is not None:
            out[b.id]["known"] = s.known_part(X, U)
    path = Path(__file__).resolve().parent / "reference_benchmarks.mat"
    savemat(path, out, do_compression=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
