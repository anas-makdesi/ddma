"""IFAC 2026 embeddings paper, Section 7.1: Lotka-Volterra example (NOT reproduced).

Source: A. Makdesi, M. Zamani, S. Jafarpour, "Data-driven controlled invariance via monotone
embeddings", 23rd IFAC World Congress, 2026 ([makdesi2026embeddings]), Sec. 7.1, Fig. 1:

    x_i+ = x_i (1 + r_i (1 - a_ii x_i - a_ij x_j)) + u_i,   r = 1, a_ii = 1.2, a_ij = 0.2,
    x in [0.5, 1.5]^2, u in [-0.1, 0.1]^2, df_i/dx_i in [-1.9, 0.7], df_i/dx_j in [-0.3, -0.1],
    df_i/du_i = 1; 200 points sampled uniformly.

Paper reports: 279 invariant pairs, about 2.5 s; Fig. 1 shows an invariant set covering
roughly [0.51, 1.41] x [0.51, 1.49]. The random seed and the original code are not available.

What this script shows (see docs/REPRODUCTION.md, note 7):

1. The paper's test (Props. 3 and 6, Sec. 6.2: the box spanned by a data pair is kept if the
   embedding's successor interval [g1, g2] lies inside it), as implemented in
   ``ddma.embedding_envelope``, certifies 0 pairs for every seed, on both readings of the
   equation (with a_ii = 1.2 as listed, or a_ii = 1 as printed, then with derivative bounds
   that hold for it), and with more data.
2. Fig. 1 cannot be a controlled invariant set of the system with a_ii = 1.2: every state with
   x1 > 1.333 leaves X for every admissible input (checked on a grid below).
3. Diagnostics, NOT sound: two plausible implementation variants and the counts they give.
   Neither matches 279 and Fig. 1 together, so the cause cannot be pinned down without the
   original code.

Run:  python reproductions/ifac_embeddings_lv.py
"""

import numpy as np
from common import Timer, save

from ddma import benchmarks
from ddma.invariance import _cone_rates, embedding_envelope, max_min_cones

B = benchmarks.get("lotka_volterra_2d")
X_SET, U_SET = B.sets["X"], B.sets["U"]
N_DATA = B.setup["n_data"]  # 200
SEEDS = range(20)


def lv(X, U, a_ii):
    """Lotka-Volterra successor with self-competition a_ii (r = 1, a_ij = 0.2)."""
    x1, x2 = X.T
    return np.stack(
        [x1 * (2 - a_ii * x1 - 0.2 * x2) + U[:, 0], x2 * (2 - a_ii * x2 - 0.2 * x1) + U[:, 1]], 1
    )


def jacobian_bounds(a_ii):
    """(Jx_lo, Jx_hi): the paper's printed bounds for a_ii = 1.2; the tight ones on X for
    a_ii = 1 (df_i/dx_i = 2 - 2 x_i - 0.2 x_j in [-1.3, 0.9]: the printed 0.7 does not hold)."""
    d = B.setup["derivative_bounds"]
    lo_ii, hi_ii = d["dfi_dxi"] if a_ii == 1.2 else (-1.3, 0.9)
    lo_ij, hi_ij = d["dfi_dxj"]
    return np.array([[lo_ii, lo_ij], [lo_ij, lo_ii]]), np.array([[hi_ii, hi_ij], [hi_ij, hi_ii]])


def data(seed, n=N_DATA, a_ii=1.2):
    rng = np.random.default_rng(seed)
    X = X_SET.sample(rng, n)
    U = U_SET.sample(rng, n)
    return X, U, lv(X, U, a_ii)


def certified_pairs(X, U, Xn, a_ii):
    """Pairs kept by the paper's test (sound), via ddma.embedding_envelope."""
    lo, hi = jacobian_bounds(a_ii)
    env = embedding_envelope(
        X, Xn, U, lo, hi, np.eye(2), np.eye(2), x_lo=X_SET.lo, x_hi=X_SET.hi
    )  # fmt: skip
    return env.n_boxes


def variant_counts(X, U, Xn):
    """Two NOT sound variants (a_ii = 1.2): counts and the bounding box of their union."""
    n = len(X)
    i, j = np.triu_indices(n, 1)
    lo, hi = np.minimum(X[i], X[j]), np.maximum(X[i], X[j])
    # (a) only the two data successors are required to lie in the box
    ends = np.all((Xn[i] >= lo) & (Xn[i] <= hi) & (Xn[j] >= lo) & (Xn[j] <= hi), 1)
    # (b) literal z'_ij = (-M y1, M y2) of Sec. 6.1 with y1 = g1 (lower), y2 = g2 (upper):
    #     where x_j^k < x_i^k (M = -1) this asks g1 <= x_i, g2 >= x_j, not inclusion
    Jlo, Jhi = jacobian_bounds(1.2)
    a, b = np.hstack([Jlo, np.eye(2)]), np.hstack([Jhi, np.eye(2)])
    W = np.hstack([X, U])
    au, bu, al, bl = _cone_rates(W[j] - W[i], a, b)
    g2 = max_min_cones(Xn[i], Xn[j], au, bu)
    g1 = -max_min_cones(-Xn[i], -Xn[j], al, bl)
    M = np.where(X[j] >= X[i], 1.0, -1.0)
    literal = np.all(np.hstack([-M * g1, M * g2]) <= np.hstack([-M * X[i], M * X[j]]), 1)

    def summary(ok):
        if not ok.any():
            return int(ok.sum()), None
        return int(ok.sum()), np.round(np.r_[lo[ok].min(0), hi[ok].max(0)], 2)

    return summary(ends), summary(literal)


def local_bound_pairs(X, U, Xn, a_ii=1.2):
    """Pairs kept by the paper's test with the tightest Jacobian bounds over each box,
    taken from the model (sound, but uses the equations; not the paper's setting)."""
    n = len(X)
    i, j = np.triu_indices(n, 1)
    lo, hi = np.minimum(X[i], X[j]), np.maximum(X[i], X[j])
    # a box can only pass if both data successors lie in it
    cand = np.flatnonzero(np.all((Xn[i] >= lo) & (Xn[i] <= hi) & (Xn[j] >= lo) & (Xn[j] <= hi), 1))
    kept = 0
    for p in cand:
        lp, hp = lo[p], hi[p]
        # df_i/dx_i = 2 - 2 a_ii x_i - 0.2 x_j, df_i/dx_j = -0.2 x_i: decreasing in x
        Jlo = np.array(
            [[2 - 2 * a_ii * hp[0] - 0.2 * hp[1], -0.2 * hp[0]],
             [-0.2 * hp[1], 2 - 2 * a_ii * hp[1] - 0.2 * hp[0]]]
        )  # fmt: skip
        Jhi = np.array(
            [[2 - 2 * a_ii * lp[0] - 0.2 * lp[1], -0.2 * lp[0]],
             [-0.2 * lp[1], 2 - 2 * a_ii * lp[1] - 0.2 * lp[0]]]
        )  # fmt: skip
        k = [i[p], j[p]]
        kept += embedding_envelope(X[k], Xn[k], U[k], Jlo, Jhi, np.eye(2), np.eye(2)).n_boxes
    return kept


def max_viable_x1(a_ii=1.2, k=401):
    """Largest x1 on a grid of X from which some input in U keeps f(x, u) in X.

    Since f1 grows with u1 and does not depend on u2, it suffices to try u = (0.1, u2).
    """
    g = np.linspace(X_SET.lo[0], X_SET.hi[0], k)
    P = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    best = np.full(len(P), False)
    for u2 in np.linspace(U_SET.lo[1], U_SET.hi[1], 21):
        Y = lv(P, np.tile([U_SET.hi[0], u2], (len(P), 1)), a_ii)
        best |= np.all((Y >= X_SET.lo) & (Y <= X_SET.hi), 1)
    return P[best, 0].max()


def main():
    out = {"paper": {"invariant_pairs": 279, "time_s": 2.5}}
    print("Paper (Sec. 7.1): 279 invariant pairs from 200 points, about 2.5 s")

    with Timer() as t:
        counts = [certified_pairs(*data(s), 1.2) for s in SEEDS]
    print(
        f"1. paper's test, a_ii = 1.2, printed bounds, {N_DATA} points, {len(SEEDS)} seeds: "
        f"certified pairs min {min(counts)}, max {max(counts)} ({t.dt / len(SEEDS):.3f} s each)"
    )
    out["certified_a12"] = counts
    counts1 = [certified_pairs(*data(s, a_ii=1.0), 1.0) for s in SEEDS]
    print(
        f"   printed equation (a_ii = 1, bounds [-1.3, 0.9] that hold for it): "
        f"min {min(counts1)}, max {max(counts1)}"
    )
    out["certified_a10"] = counts1
    big = {n: certified_pairs(*data(0, n), 1.2) for n in (500, 1000)}
    print(f"   more data, seed 0: {big}")
    out["certified_more_data"] = big

    loc = [local_bound_pairs(*data(s)) for s in SEEDS]
    print(
        f"   paper's test with the tightest Jacobian bounds over each box (from the model): "
        f"min {min(loc)}, max {max(loc)}"
    )
    out["certified_local_bounds"] = loc

    x1max = max_viable_x1()
    print(
        f"2. a_ii = 1.2: no input keeps f(x, u) in X once x1 > {x1max:.3f} "
        f"(grid 401 x 401); Fig. 1 reaches x1 ~ 1.41, so it is not controlled invariant"
    )
    out["max_viable_x1"] = x1max

    print("3. diagnostics, NOT sound (a_ii = 1.2), per seed: count, [lo1 lo2 hi1 hi2] of union")
    ends, lit = zip(*(variant_counts(*data(s)) for s in SEEDS))
    for name, res in (("successors of the two points in the box", ends), ("literal z'_ij", lit)):
        c = [r[0] for r in res]
        print(f"   {name}: counts {min(c)}..{max(c)}; seed 0: {res[0][0]}, {res[0][1]}")
    out["diag_endpoints"] = [r[0] for r in ends]
    out["diag_literal"] = [r[0] for r in lit]
    print("Verdict: NOT reproduced (see docs/REPRODUCTION.md, note 7)")
    save("ifac_embeddings_lv", out)


if __name__ == "__main__":
    main()
