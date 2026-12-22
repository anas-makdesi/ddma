"""Reproduce the linear example of Alanwar, Koch, Allgöwer and Johansson (IEEE TAC 68(5),
2023), Sec. VI-A: data-driven reachable sets of a 5-state system with Algorithms 1, 2 and 3
(matrix zonotope, constrained matrix zonotope, side information), Fig. 2(a).

Source: `alanwar2023datadriven`, Sec. VI-A, eq. (56), Fig. 2(a), Table II (read in full,
2026-12-22); the authors' MATLAB code (github.com/aalanwar/Data-Driven-Reachability-Analysis,
examples-cmz/b_linearDT_sideInfo.m) for what the paper does not print.

Set-up as printed: A_tr, B_tr of eq. (56) (the zero-order-hold discretisation, 0.05 s, of
the system of Althoff's thesis, p. 39, whose continuous-time matrices are in the authors'
code); X0 = <1, 0.1 I>, U_k = <10, 0.25>, Z_w = <0, [0.005 ... 0.005]^T> (one generator);
three trajectories of length 10 (T = 30); side information Q = I, Y = 0 and the printed R
(entries 0.001 off the blocks; the authors' code uses 0.005). Not printed, taken from the
authors' code: Girard reduction to order 200 after every step, uniform random initial
states, inputs and noise. The random draws are not printed: this script uses ddma's seed, and
`tac2023_alanwar_authors.py` uses the authors' saved data (a download);
the number of steps is read off Fig. 2(a) (six sets after X0).

What is printed and compared with the source:

- eq. (56) from the discretisation (4 decimals);
- the true [A_tr B_tr] lies in M_Sigma, N_Sigma and N_s (Lemma 1, Thms. 2-3);
- interval hulls of R_k (model), R^_k (Alg. 1), R-_k (Alg. 2), R-s_k (Alg. 3) on x1, x2,
  step by step, with the step-6 hulls read off Fig. 2(a);
- the step-6 widths of Alg. 1 over 20 data draws against the figure's (the figure shows
  one draw);
- R_k inside every data-driven set (Thms. 1-3): support functions in the coordinate
  directions and 64 random ones (a necessary test of inclusion, exact in the limit);
- Remark 3's order R-s_k in R-_k in R^_k, tested the same way.

Table II (execution times on the authors' computer) is not compared: ddma prints its own
times as (timing) lines.

Run: python reproductions/tac2023_alanwar.py          (about 10 s; Algs. 2-3 for 2 steps)
     python reproductions/tac2023_alanwar.py --full   (all six steps, about 3 min)
     add --plot to draw Fig. 2(a) into reproductions/results/tac2023_alanwar.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ddma.core import Zonotope
from ddma.methods.matrix_zonotope_reachability import (
    consistent_models,
    consistent_models_constrained,
    reachable_sets,
    with_side_information,
)

#: continuous-time matrices (authors' code; Althoff 2010, p. 39) and the sampling time
A_C = np.array(
    [[-1, -4, 0, 0, 0], [4, -1, 0, 0, 0], [0, 0, -3, 1, 0], [0, 0, -1, -3, 0], [0, 0, 0, 0, -2]],
    float,
)
B_C = np.ones((5, 1))
TAU = 0.05
#: eq. (56) as printed
A_56 = np.array(
    [
        [0.9323, -0.1890, 0, 0, 0],
        [0.1890, 0.9323, 0, 0, 0],
        [0, 0, 0.8596, 0.0430, 0],
        [0, 0, -0.0430, 0.8596, 0],
        [0, 0, 0, 0, 0.9048],
    ]
)
B_56 = np.array([[0.0436, 0.0533, 0.0475, 0.0453, 0.0476]]).T
#: side information as printed (Sec. VI-A, item 4)
R_SIDE = np.array(
    [
        [1, 1, 0.001, 0.001, 0.001, 1],
        [1, 1, 0.001, 0.001, 0.001, 1],
        [0.001, 0.001, 1, 1, 0.001, 1],
        [0.001, 0.001, 1, 1, 0.001, 1],
        [0.001, 0.001, 0.001, 0.001, 1, 1],
    ]
)
STEPS = 6
#: steps of Algs. 2-3 in the quick run (their linear programs take most of the time)
QUICK_CMZ_STEPS = 2
#: Girard reduction order of the authors' code (redFact = 200)
ORDER = 200
SEED = 2023
#: data draws for the spread of Alg. 1's step-6 set
DRAWS = 20
#: step-6 interval hulls read off Fig. 2(a) (x1, x2; about +-0.03)
FIG_MODEL = ((0.18, 0.47), (4.18, 4.55))
FIG_HAT = ((-0.08, 0.68), (3.65, 5.02))


def discretise():
    """Zero-order hold of (A_C, B_C) with period TAU."""
    n, m = B_C.shape
    E = expm(np.block([[A_C, B_C], [np.zeros((m, n + m))]]) * TAU)
    return E[:n, :n], E[:n, n:]


def collect(A, B, X0, U, W, rng, trajectories=3, length=10):
    """Rows (x, u, x+) of ``trajectories`` runs of ``length`` steps from uniform points of X0,
    inputs uniform in U and noise uniform in Z_w."""
    xs, us, xn = [], [], []
    for _ in range(trajectories):
        x = X0.sample(rng, 1)[0]
        for _ in range(length):
            u = U.sample(rng, 1)[0]
            x1 = A @ x + B @ u + W.sample(rng, 1)[0]
            xs.append(x)
            us.append(u)
            xn.append(x1)
            x = x1
    return np.array(xs), np.array(us), np.array(xn)


def model_sets(A, B, X0, U, W, steps):
    """The model-based reachable sets R_k = A R_{k-1} + B U + Z_w (exact zonotopes)."""
    R = [X0]
    for _ in range(steps):
        Z = R[-1]
        R.append(
            Zonotope(
                A @ Z.center + B @ U.center + W.center,
                np.hstack([A @ Z.generators, B @ U.generators, W.generators]),
            )
        )
    return R


def hull(S):
    b = S.box_hull()
    return np.asarray(b.lo), np.asarray(b.hi)


def worst_excess(inner, outer, D):
    """max over the directions of h_inner(d) - h_outer(d) (<= 0 when inner is inside outer,
    up to the linear programs' tolerance)."""
    return float(np.max(inner.support(D) - outer.support(D)))


def polygon(S, k=72):
    """Outer polygon of the projection of S on (x1, x2) from k support directions."""
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    D = np.zeros((k, S.dim))
    D[:, 0], D[:, 1] = np.cos(t), np.sin(t)
    h = S.support(D)
    P = []
    for i in range(k):
        j = (i + 1) % k
        M = np.array([D[i, :2], D[j, :2]])
        P.append(np.linalg.solve(M, [h[i], h[j]]))
    return np.array(P + [P[0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="all six steps with Algs. 2-3")
    ap.add_argument("--plot", action="store_true", help="draw Fig. 2(a)")
    args = ap.parse_args()
    order = ORDER
    cmz_steps = STEPS if args.full else QUICK_CMZ_STEPS

    A, B = discretise()
    print("Alanwar et al. 2023 (TAC), Sec. VI-A, linear system of eq. (56)")
    ok56 = np.allclose(np.round(A, 4), A_56) and np.allclose(np.round(B, 4), B_56)
    verdict = "match" if ok56 else "DIFFER"
    print(f"  eq. (56) from the discretisation (0.05 s), 4 decimals: {verdict}")

    X0 = Zonotope(np.ones(5), 0.1 * np.eye(5))
    U = Zonotope(np.array([10.0]), np.array([[0.25]]))
    W = Zonotope(np.zeros(5), 0.005 * np.ones((5, 1)))
    rng = np.random.default_rng(SEED)
    X, Uu, Xn = collect(A, B, X0, U, W, rng)
    print(f"  data: 3 trajectories x 10 steps, T = {len(X)}; Girard reduction to order {order}")

    t0 = time.perf_counter()
    M = consistent_models(X, W, Uu, Xn)
    t_m = time.perf_counter() - t0
    t0 = time.perf_counter()
    N = consistent_models_constrained(X, W, Uu, Xn)
    Ns = with_side_information(N, np.eye(5), np.zeros((5, 6)), R_SIDE)
    t_n = time.perf_counter() - t0
    AB = np.hstack([A, B])
    print(
        f"  M_Sigma: {M.n_generators} generators; N_Sigma: {N.n_generators} generators, "
        f"{N.n_constraints} constraints (independent rows); N_s: {Ns.n_generators} generators, "
        f"{Ns.n_constraints} constraints"
    )
    print(
        f"  true [A_tr B_tr] in M_Sigma: {M.contains(AB)}, in N_Sigma: {N.contains(AB)}, "
        f"in N_s: {Ns.contains(AB)}"
    )

    R = model_sets(A, B, X0, U, W, STEPS)
    runs = {}
    for name, models in (("Alg. 1", M), ("Alg. 2", N), ("Alg. 3", Ns)):
        t0 = time.perf_counter()
        steps = STEPS if models is M else cmz_steps
        runs[name] = reachable_sets(models, X0, U, W, steps, order=order)
        runs[name].info["total"] = time.perf_counter() - t0

    print("  interval hulls on x1 | x2 (model R_k, Alg. 1, Alg. 2, Alg. 3):")
    print(f"  (Algs. 2-3: {cmz_steps} steps{'' if args.full else '; all six with --full'})")
    for k in range(1, STEPS + 1):
        parts = []
        for S in (R[k], *(r.sets[k] for r in runs.values() if k < len(r.sets))):
            lo, hi = hull(S)
            parts.append(f"[{lo[0]:.3f}, {hi[0]:.3f}] x [{lo[1]:.3f}, {hi[1]:.3f}]")
        print(f"    k = {k}: " + " | ".join(parts))
    lo, hi = hull(R[STEPS])
    print(
        f"  step 6, model: x1 [{lo[0]:.2f}, {hi[0]:.2f}], x2 [{lo[1]:.2f}, {hi[1]:.2f}]; "
        f"Fig. 2(a): x1 {list(FIG_MODEL[0])}, x2 {list(FIG_MODEL[1])}"
    )
    lo, hi = hull(runs["Alg. 1"].sets[STEPS])
    print(
        f"  step 6, Alg. 1: x1 [{lo[0]:.2f}, {hi[0]:.2f}], x2 [{lo[1]:.2f}, {hi[1]:.2f}]; "
        f"Fig. 2(a) (other random data): x1 {list(FIG_HAT[0])}, x2 {list(FIG_HAT[1])}"
    )

    widths = []
    for seed in range(DRAWS):
        Xs, Us, Xns = collect(A, B, X0, U, W, np.random.default_rng([SEED, seed]))
        Ms = consistent_models(Xs, W, Us, Xns)
        lo, hi = hull(reachable_sets(Ms, X0, U, W, STEPS, order=order).sets[-1])
        widths.append((hi - lo)[:2])
    widths = np.array(widths)
    fig_w = [FIG_HAT[0][1] - FIG_HAT[0][0], FIG_HAT[1][1] - FIG_HAT[1][0]]
    print(
        f"  step-6 widths of Alg. 1 over {DRAWS} data draws: "
        f"x1 median {np.median(widths[:, 0]):.2f} "
        f"[{widths[:, 0].min():.2f}, {widths[:, 0].max():.2f}], x2 median "
        f"{np.median(widths[:, 1]):.2f} [{widths[:, 1].min():.2f}, {widths[:, 1].max():.2f}]; "
        f"Fig. 2(a): {fig_w[0]:.2f}, {fig_w[1]:.2f}"
    )

    D = np.vstack([np.eye(5), -np.eye(5), np.random.default_rng(0).normal(size=(64, 5))])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    tol = 1e-6
    for name, r in runs.items():
        worst = max(worst_excess(R[k], r.sets[k], D) for k in range(1, r.steps + 1))
        print(
            f"  R_k inside {name} sets at all {r.steps} steps (74 directions): "
            f"{'yes' if worst <= tol else 'NO'}"
        )
    a1, a2, a3 = (runs[k].sets for k in ("Alg. 1", "Alg. 2", "Alg. 3"))
    for label, inner, outer in (("Alg. 3 in Alg. 2", a3, a2), ("Alg. 2 in Alg. 1", a2, a1)):
        bad = [k for k in range(1, cmz_steps + 1) if worst_excess(inner[k], outer[k], D) > tol]
        verdict = f"fails at steps {bad}" if bad else "all steps"
        print(f"  Remark 3, {label} (74 directions): {verdict}")
    for name, r in runs.items():
        print(
            f"  {name}: last set {r.sets[-1].n_generators} generators, "
            f"{getattr(r.sets[-1], 'n_constraints', 0)} constraints"
        )
    print(f"(timing) models: Alg. 1 {t_m:.3f} s, Algs. 2-3 {t_n:.3f} s")
    print(
        "(timing) reachability, all steps: "
        + ", ".join(f"{k} {r.info['total']:.2f} s" for k, r in runs.items())
    )

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 6))
        ax.plot(*polygon(X0).T, "k-", lw=2, label="initial set $X_0$")
        styles = (("Alg. 1", "k-"), ("Alg. 2", "r-"), ("Alg. 3", "r*-"))
        for k in range(1, STEPS + 1):
            P = polygon(R[k])
            ax.fill(P[:, 0], P[:, 1], color="0.8", ec="b", label="model $R_k$" if k == 1 else None)
            for name, st in styles:
                if k > runs[name].steps:
                    continue
                ax.plot(*polygon(runs[name].sets[k]).T, st, ms=3, lw=0.8,
                        label=name if k == 1 else None)  # fmt: skip
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.legend(loc="lower left", fontsize=8)
        out = Path(__file__).resolve().parent / "results" / "tac2023_alanwar.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"figure: {out}")


if __name__ == "__main__":
    main()
