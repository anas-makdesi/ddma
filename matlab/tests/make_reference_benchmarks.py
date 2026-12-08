"""Write reference_benchmarks.mat: the Python benchmark entries evaluated on random points.

Run from the repository root:  python matlab/tests/make_reference_benchmarks.py
The MATLAB entries (+ddma/+benchmarks) must give the same values (run_benchmark_tests.m).
"""

from pathlib import Path

import numpy as np
from scipy.io import savemat

from ddma import benchmarks, core
from ddma.benchmarks import FiniteSet


def box(b):
    if isinstance(b, FiniteSet):
        return {"points": b.points}
    if isinstance(b, core.UnionSet):
        return {
            "members_lo": np.array([m.lo for m in b.members]),
            "members_hi": np.array([m.hi for m in b.members]),
        }
    return {"lo": b.lo[None, :], "hi": b.hi[None, :]}


def state_region(b):
    """The state set, or X_data where X is unbounded (the source's X may be R^n)."""
    X = b.sets["X"]
    if not finite(X) and "X_data" in b.sets:
        return b.sets["X_data"]
    return X


def finite(s):
    """Whether points can be drawn from set ``s`` (finite sets and bounded boxes)."""
    return isinstance(s, FiniteSet) or bool(np.all(np.isfinite([s.lo, s.hi])))


def time_name(s):
    """The time domain as the strings of the M0.3 records ("discrete", "continuous", "map")."""
    if core.is_static_map(s):
        return "map"
    return "continuous" if core.is_continuous_time(s) else "discrete"


def value(s, X, U, W):
    """Point dynamics: the map's values, the vector field or the successor."""
    if core.is_static_map(s):
        return s.evaluate(U, W)
    return s.rhs(X, U, W) if core.is_continuous_time(s) else s.step(X, U, W)


def main():
    rng = np.random.default_rng(0)
    # entries tagged "python_only" have no MATLAB twin yet (large linear models from data files)
    entries = [b for b in benchmarks.all_benchmarks() if "python_only" not in b.tags]
    out = {"ids": np.array([b.id for b in entries], dtype=object)}
    for b in entries:
        s = b.system
        n = 50
        if s.n_x:
            U_set = b.sets["U"]
            X = state_region(b).sample(rng, n)
            U = U_set.sample(rng, n) if finite(U_set) else rng.uniform(-1, 1, (n, s.n_u))
        else:
            X, U = np.zeros((n, 0)), b.sets["Z"].sample(rng, n)
        W = b.noise.sample(rng, n)
        out[b.id] = {
            "X": X,
            "U": U,
            "W": W,
            "value": value(s, X, U, W),
            "n": np.array([s.n_x, s.n_u, s.n_w, getattr(s, "n_r", s.n_x)], float),
            "time": time_name(s),
            "key": b.source.key,
            "location": b.source.location,
            "status": b.status,
            "tags": np.array(sorted(b.tags), dtype=object),
            "sets": {k: box(v) for k, v in b.sets.items()},
            "spec_kind": b.spec.kind,
            "spec_sets": {k: box(v) for k, v in b.spec.sets.items()} or {"none": 0.0},
            "noise_kind": b.noise.kind,
        }
        if getattr(s, "known_part", None) is not None:
            out[b.id]["known"] = s.known_part(X, U)
    path = Path(__file__).resolve().parent / "reference_benchmarks.mat"
    savemat(path, out, do_compression=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
