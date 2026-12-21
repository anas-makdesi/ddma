"""Reproduce Table I of Kopetzki, Schuermann, Althoff (CDC 2017), "Methods for order
reduction of zonotopes", for the methods ddma has: the box method (Girard 2005) and PCA.

Source: `kopetzki2017methods`, Sec. IV-A (random zonotopes: p generators, each a direction
x/||x|| with x standard normal, times a length uniform in [0, 100]; 100 zonotopes per row)
and Table I (uniform distribution). Every zonotope is reduced to order 1 (n generators).
Tightness is R = (V(Z_red) / V(Z))^(1/n) in dimensions 3 and 6, and
R_G = (V(Z_red) / V(Z_G))^(1/n), Z_G the box method's result, from dimension 10 on.
The random zonotopes are generated here (the paper prints no seeds), so the means are
compared, not the individual values.

At order 1 the box method is the interval hull of the whole zonotope, and Combastel's
method (same split, Euclidean norm) gives the same set, so it is not listed separately.

In dimensions 45 and 60 the printed means match the orders 5, 10, 15 run here, not the
printed column labels 10, 15, 30 (finding F-186); both readings are printed.

Run: python reproductions/cdc2017_kopetzki.py           (about 15 s)
     python reproductions/cdc2017_kopetzki.py --full    (adds dimension 6, order 6; about 4 min)
"""

from __future__ import annotations

import argparse

import numpy as np

from ddma.core import Zonotope, reduce_zonotope, zonotope_volume

#: Table I means printed by the source: (dim, order) -> {method: mean}
PRINTED_R = {
    (3, 2): {"girard": 1.647, "pca": 1.374},
    (3, 4): {"girard": 1.387, "pca": 1.302},
    (3, 6): {"girard": 1.329, "pca": 1.283},
    (6, 2): {"girard": 2.108, "pca": 1.708},
    (6, 4): {"girard": 1.747, "pca": 1.619},
    (6, 6): {"girard": 1.666, "pca": 1.586},
}
PRINTED_RG = {
    (10, 5): 0.933, (10, 10): 0.969, (10, 15): 0.978,
    (15, 5): 0.93, (15, 10): 0.968, (15, 15): 0.978,
    (15, 50): 0.994, (15, 100): 0.997, (15, 300): 0.999,
    (45, 10): 0.925, (45, 15): 0.963, (45, 30): 0.976,
    (60, 10): 0.924, (60, 15): 0.963, (60, 30): 0.976,
}  # fmt: skip
SAMPLES = 100
#: dimensions 45 and 60: the printed columns "order 10, 15, 30" match orders 5, 10, 15 here
#: (finding F-186); the script prints both readings
SHIFTED = {10: 5, 15: 10, 30: 15}


def random_zonotope(rng, n: int, order: int) -> Zonotope:
    """Sec. IV-A: p = order * n generators, direction uniform on the sphere, length uniform
    in [0, 100]."""
    p = n * order
    X = rng.standard_normal((n, p))
    X /= np.linalg.norm(X, axis=0)
    return Zonotope(np.zeros(n), X * rng.uniform(0.0, 100.0, size=p))


def logvol_parallelotope(Z: Zonotope) -> float:
    """log of 2^n |det G| for n generators ([kopetzki2017methods], eq. (7))."""
    n = Z.dim
    return n * np.log(2.0) + np.linalg.slogdet(Z.generators)[1]


def table_r(full: bool):
    print("R = (V(Z_red)/V(Z))^(1/n), mean over 100 random zonotopes (Table I, top)")
    out = {}
    for (n, order), printed in PRINTED_R.items():
        if (n, order) == (6, 6) and not full:
            print(f"  dim {n}, order {order}: skipped (needs --full)")
            continue
        rng = np.random.default_rng(1000 * n + order)
        ratios = {m: [] for m in printed}
        for _ in range(SAMPLES):
            Z = random_zonotope(rng, n, order)
            lv = np.log(zonotope_volume(Z, max_terms=3_000_000))
            for m in printed:
                R = reduce_zonotope(Z, 1, method=m)
                ratios[m].append(np.exp((logvol_parallelotope(R) - lv) / n))
        line = []
        for m in printed:
            mean = float(np.mean(ratios[m]))
            out[(n, order, m)] = mean
            line.append(f"{m} {mean:.3f} (printed {printed[m]:.3f})")
        print(f"  dim {n}, order {order}: " + "; ".join(line))
    return out


def table_rg():
    print("R_G = (V(Z_pca)/V(Z_box))^(1/n), mean over 100 random zonotopes (Table I, bottom)")
    out = {}
    for (n, order), printed in PRINTED_RG.items():
        rng = np.random.default_rng(1000 * n + order)
        vals = []
        for _ in range(SAMPLES):
            Z = random_zonotope(rng, n, order)
            lb = logvol_parallelotope(reduce_zonotope(Z, 1, method="girard"))
            lp = logvol_parallelotope(reduce_zonotope(Z, 1, method="pca"))
            vals.append(np.exp((lp - lb) / n))
        mean = float(np.mean(vals))
        out[(n, order)] = mean
        print(f"  dim {n}, order {order}: pca {mean:.3f} (printed {printed:.3f})")
    print("  dimensions 45 and 60 with the printed order o read as the order below:")
    for (n, order), printed in PRINTED_RG.items():
        if n < 45:
            continue
        o = SHIFTED[order]
        rng = np.random.default_rng(1000 * n + order + 7)
        vals = []
        for _ in range(SAMPLES):
            Z = random_zonotope(rng, n, o)
            lb = logvol_parallelotope(reduce_zonotope(Z, 1, method="girard"))
            lp = logvol_parallelotope(reduce_zonotope(Z, 1, method="pca"))
            vals.append(np.exp((lp - lb) / n))
        mean = float(np.mean(vals))
        out[(n, order, "shifted")] = mean
        print(f"  dim {n}, printed order {order} run as order {o}: pca {mean:.3f} "
              f"(printed {printed:.3f})")  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="also dimension 6, order 6")
    args = ap.parse_args(argv)
    r = table_r(args.full)
    rg = table_rg()
    worst = max(
        [abs(v - PRINTED_R[(n, o)][m]) for (n, o, m), v in r.items()]
        + [abs(v - PRINTED_RG[k]) for k, v in rg.items() if k[0] < 45]
        + [abs(v - PRINTED_RG[k[:2]]) for k, v in rg.items() if len(k) == 3]
    )
    pca_better = all(r[(n, o, "pca")] < r[(n, o, "girard")] for (n, o, m) in r if m == "pca")
    print(f"largest gap to a printed mean (dims 45, 60 in the order-as-run reading): {worst:.3f}")
    print(f"PCA tighter than the box method in every R row: {pca_better}")
    all_rg = all(v < 1 for v in rg.values())
    print(f"PCA tighter than the box method on average in every R_G row: {all_rg}")
    return r, rg


if __name__ == "__main__":
    main()
