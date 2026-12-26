"""Makdesi and Zamani, "Rectangular Partitioning Optimization for Data-Driven Abstractions of
Monotone Systems", IEEE CCTA 2026, Sec. VII, recomputed with
``ddma.methods.partition_optimization``.

Settings that the paper does not print (seeds, start partitions, boxes) are those of the
authors' scripts: seed 42 of NumPy's legacy generator, 1000 points for Figs. 2 and 3, uniform
start (Figs. 2, 3) or quantile start (Table I), the box spanned by the data. The figures print no
numbers; the values compared with here are the output of the authors' script, which redraws the
two published figures.

A. Example 1, one coordinate (Fig. 1): the full and the divide-and-conquer dynamic programme
   give the same cost; the number of interval costs they compute (Fig. 1 shows run times,
   which depend on the machine; ``--times`` prints ddma's).
B. Example 1, two coordinates: volume against the number of cells (Fig. 2) and the volume after
   every update (Fig. 3).
C. Example 2 (Table I): 1e5 points in ten coordinates.
D. (Not in the paper.) The model on the optimised partition contains the true map.

The volume (8) is infinite in B and C as it stands, because no data point lies below the lowest
or above the highest corner of the box. As in the authors' script, bounds are cut to the range of
the data widened by the disturbance.

Example 3 (cruise control, Sec. VII-C) is not regenerated, see docs/REPRODUCTION.md.

Run:  python reproductions/ccta2026_makdesi.py [--times]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ddma import PartitionedSimulatingMap, RectangularPartition
from ddma.methods.partition_optimization import (
    optimal_cuts,
    optimize_partition,
    partition_volume,
)

TIMES = "--times" in sys.argv


def timed(label, since):
    if TIMES:
        print(f"   {label}: {time.perf_counter() - since:.2f} s")


def network(dim):
    """The paper's random monotone map: 5 sigmoid units, positive weights (Sec. VII-A)."""
    W1, b1 = np.abs(np.random.randn(dim, 5)), np.random.randn(5)
    W2, b2 = np.abs(np.random.randn(5, 1)), np.random.randn(1)
    return lambda Z: (1 / (1 + np.exp(-(Z @ W1 + b1))) @ W2 + b2).ravel()


# ------------------------------------------------------------------ A. one coordinate, Fig. 1
def one_coordinate():
    print("A. Example 1, one coordinate, 10 cells, 10 data sets per size (Fig. 1)")
    np.random.seed(42)
    delta, cells = 0.05, 10
    print("   points   interval costs, full / divide and conquer   largest cost difference")
    for K in np.linspace(100, 2000, 10).astype(int):
        gap, full_count, fast_count = 0.0, 0, 0
        spent = {"full": 0.0, "divide": 0.0}
        for _ in range(10):
            x = np.sort(np.random.rand(K))
            y = np.sort(np.sort(np.random.rand(K)) + np.random.uniform(-delta, delta, K))
            cost = {}
            for method in ("full", "divide"):
                t = time.perf_counter()
                cost[method], _, count = optimal_cuts(
                    x, y + 2 * delta, y - 2 * delta, cells, method
                )
                spent[method] += time.perf_counter() - t
                if method == "full":
                    full_count += count
                else:
                    fast_count += count
            gap = max(gap, abs(cost["full"] - cost["divide"]))
        ok = "< 1e-9" if gap < 1e-9 else f"{gap:.1e}"
        print(f"   {K:6d}   {full_count // 10:10d} / {fast_count // 10:7d}   {ok}")
        if TIMES:
            print(f"            {spent['full'] / 10:.4f} s / {spent['divide'] / 10:.4f} s")


# ----------------------------------------------------------------- B. two coordinates, Figs. 2-3
#: output of the authors' script: cells per axis -> (uniform, optimised) volume
FIG2 = {
    5: (0.4337, 0.3891), 8: (0.3173, 0.2733), 10: (0.2770, 0.2356),
    12: (0.2510, 0.2130), 15: (0.2237, 0.1896), 20: (0.1971, 0.1686),
}  # fmt: skip


def two_coordinates():
    print("\nB. Example 1, two coordinates, 1000 points (Figs. 2 and 3)")
    np.random.seed(42)
    Z = np.random.rand(1000, 2)
    f = network(2)
    r = f(Z) + np.random.uniform(-0.02, 0.02, 1000)

    def uniform(m):
        # the authors move the uniform cuts to the next data coordinate
        edges = []
        for z in np.sort(Z, axis=0).T:
            at = np.searchsorted(z, np.linspace(0, 1, m + 1)[1:])
            edges.append(z[np.append(0, np.minimum(at, len(z) - 1))])
        return RectangularPartition(edges)

    print("   grid      uniform (authors)    optimised (authors)   smaller by")
    t = time.perf_counter()
    for m, (u, o) in FIG2.items():
        best = optimize_partition(Z, r, m, w_lo=-0.02, w_hi=0.02, start=uniform(m), max_rounds=5)
        v0, v = best.history[0], best.volume
        print(
            f"   {m:2d} x {m:2d}   {v0:.4f} ({u:.4f})      {v:.4f} ({o:.4f})"
            f"       {100 * (1 - v / v0):.1f} %"
        )
    timed("time", t)
    print("   (the authors measure the last uniform cell along the first axis up to 1 instead")
    print("   of the largest data coordinate)")

    best = optimize_partition(Z, r, 15, w_lo=-0.02, w_hi=0.02, start=uniform(15), max_rounds=10)
    print("   Fig. 3, volume after every update of one coordinate, 15 x 15:")
    print("   " + " ".join(f"{v:.4f}" for v in best.history))
    print(f"   never increases: {bool(np.all(np.diff(best.history) <= 0))}")
    return Z, r, f, best.partition


# ------------------------------------------------------------------- C. ten coordinates, Table I
#: target number of cells -> printed cost
TABLE1 = {100: 0.8283, 1000: 0.8280, 10000: 0.7973}


def ten_coordinates():
    print("\nC. Example 2, 1e5 points, ten coordinates, 5 rounds (Table I)")
    np.random.seed(42)
    n, K, delta = 10, 100_000, 0.05
    f = network(n)
    Z = np.random.rand(K, n)
    r = f(Z) + np.random.uniform(-delta, delta, K)
    box = float(np.prod(np.ptp(Z, axis=0)))
    trivial = box * (np.ptp(r) + 4 * delta)
    print(f"   volume when nothing is known but the range of the data: {trivial:.4f}")
    print("   cells    quantile start   optimised   evaluated again   printed")
    for target, printed in TABLE1.items():
        cells = np.ones(n, dtype=int)  # the authors' rule: raise the smallest count
        while cells.prod() < target:
            cells[np.argmin(cells)] += 1
        t = time.perf_counter()
        best = optimize_partition(
            Z, r, cells, w_lo=-delta, w_hi=delta, start="quantile", max_rounds=5
        )
        # an independent way to the same number: fit the model, then sum over its cells
        again = partition_volume(Z, r, best.partition, -delta, delta)
        print(
            f"   {cells.prod():6d}   {best.history[0]:.4f}           {best.volume:.4f}"
            f"      {again:.4f}            {printed:.4f}"
        )
        timed("time", t)


# --------------------------------------------------------------------------- D. the model is sound
def soundness(Z, r, f, partition):
    print("\nD. The model on the optimised 15 x 15 partition against the true map")
    sigma = PartitionedSimulatingMap.from_data(Z, r, partition, -0.02, 0.02)
    rng = np.random.default_rng(0)
    q = partition.lo + rng.random((200_000, 2)) * (partition.hi - partition.lo)
    lo, hi = sigma(q)
    v = f(q)[:, None]
    outside = int(np.sum((v - 0.02 < lo - 1e-12) | (v + 0.02 > hi + 1e-12)))
    print(f"   values of f + W outside the model at 200000 random points: {outside}")


if __name__ == "__main__":
    one_coordinate()
    soundness_data = two_coordinates()
    ten_coordinates()
    soundness(*soundness_data)
