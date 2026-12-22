"""Reproduce the polynomial example of Alanwar, Koch, Allgöwer and Johansson (IEEE TAC 68(5),
2023), Sec. VI-B: data-driven reachable sets of eq. (57) with Algorithm 5 (matrix zonotope of
coefficients) and the polynomial variants of Algorithms 2 and 3 (Remark 8), Fig. 3(b).

Source: `alanwar2023datadriven`, Secs. V-A and VI-B, eq. (57), Fig. 3(b), Table III; the
authors' MATLAB code (github.com/aalanwar/Data-Driven-Reachability-Analysis,
examples-cmz/b_polyDT_sideInfo.m) for what the paper does not print.

Set-up as printed: f_p of eq. (57); X0 = <[1 2], diag(0.05, 0.3)>, U_k = <[0.2 0.3],
diag(0.01, 0.02)>, Z_w = <0, 0.7e-4 [1 1]> (one generator); 20 trajectories of length seven
(T = 140). Not printed: the monomials (all 15 of degree at most 2 in (x, u), as in the code),
Girard reduction to order 200 (code), the side information (read from the authors' saved run
of the figure: |Theta| <= R with R = 0.005 for the monomials absent from eq. (57), and 1 or
1.1 for the others) and the three steps (Fig. 3(b)). The random draws are ddma's; the
authors' own data are used by `tac2023_alanwar_polynomial_authors.py` (a download).

The exact reference: every partial derivative of f_p is >= 0 on the positive orthant, where
all the sets lie, and the noise moves both states together, so the smallest and largest values
of each state at each step are reached by the lowest and highest initial state, inputs and
noise [elementary]. The interval hull of the exact reachable set is therefore known exactly
(the paper compares with an over-approximation by CORA).

Head-to-head with the bounded-derivative method (`makdesi2024datadriven`, growth form) on the
same transitions: it is given the true ranges of the partial derivatives on a box D that holds
all the sets, and no polynomial structure; Alg. 5 is given the list of monomials and no
derivative bounds. Only the transitions that start in D can be used with bounds valid on D.

Run: python reproductions/tac2023_alanwar_polynomial.py          (about 20 s; Alg. 2 for 1 step)
     python reproductions/tac2023_alanwar_polynomial.py --full   (Algs. 2-3, all three steps)
     add --plot to draw Fig. 3(b) into reproductions/results/tac2023_alanwar_polynomial.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ddma import BoundedDerivativeModel, RectangularPartition
from ddma.core import Zonotope
from ddma.methods.matrix_zonotope_nonlinear import (
    MonomialBasis,
    consistent_coefficients,
    consistent_coefficients_constrained,
    contains_coefficients,
    polynomial_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import with_side_information

X0 = Zonotope(np.array([1.0, 2.0]), np.diag([0.05, 0.3]))
U = Zonotope(np.array([0.2, 0.3]), np.diag([0.01, 0.02]))
W_SIZE = 0.7e-4
W = Zonotope(np.zeros(2), W_SIZE * np.ones((2, 1)))
STEPS = 3
#: steps of Alg. 2 in the quick run (linear programs)
QUICK_CMZ_STEPS = 1
ORDER = 200
SEED = 2023
DRAWS = 20
#: interval hulls read off Fig. 3(b) at step 3 (x1, x2; about +-0.03)
FIG_ALG5 = ((1.60, 2.50), (0.45, 2.96))
#: box D of the bounded-derivative comparison: it holds all the sets
D_LO, D_HI = np.array([0.9, 0.2]), np.array([2.7, 3.2])
#: cells per state axis of its partition of each set (the thin input box is one cell)
BD_CELLS = 40

BASIS = MonomialBasis.up_to_degree(2, 2, 2)


def f_p(x, u):
    """Eq. (57) for rows of states and inputs."""
    return np.stack(
        [
            0.7 * x[:, 0] + u[:, 0] + 0.32 * x[:, 0] ** 2,
            0.09 * x[:, 0] + 0.32 * u[:, 1] * x[:, 0] + 0.4 * x[:, 1] ** 2,
        ],
        axis=1,
    )


def true_coefficients(basis=BASIS):
    """Theta_tr of eq. (57) in the order of ``basis``."""
    col = {name: j for j, name in enumerate(basis.names())}
    T = np.zeros((2, len(basis)))
    for i, name, value in (
        (0, "x1", 0.7), (0, "u1", 1.0), (0, "x1^2", 0.32),
        (1, "x1", 0.09), (1, "x1 u2", 0.32), (1, "x2^2", 0.4),
    ):  # fmt: skip
        T[i, col[name]] = value
    return T


def side_information(basis=BASIS):
    """``(Q, Y, R)`` of the authors' saved run (|Theta| <= R)."""
    col = {name: j for j, name in enumerate(basis.names())}
    R = np.full((2, len(basis)), 0.005)
    for i, name, value in (
        (0, "x1", 1.0), (0, "x1^2", 1.0), (0, "u1", 1.1),
        (1, "x1", 1.0), (1, "x2^2", 1.0), (1, "x1 u2", 1.0),
    ):  # fmt: skip
        R[i, col[name]] = value
    return np.eye(2), np.zeros((2, len(basis))), R


def collect(rng, trajectories=20, length=7):
    """Rows (x, u, x+): runs from uniform points of X0, inputs uniform in U, noise in Z_w."""
    xs, us, xn = [], [], []
    for _ in range(trajectories):
        x = X0.sample(rng, 1)
        for _ in range(length):
            u = U.sample(rng, 1)
            x1 = f_p(x, u) + W.sample(rng, 1)
            xs.append(x[0])
            us.append(u[0])
            xn.append(x1[0])
            x = x1
    return np.array(xs), np.array(us), np.array(xn)


def exact_hulls(steps=STEPS):
    """Interval hull of the exact reachable set at steps 0..steps (monotone, see above)."""
    bx, bu = X0.box_hull(), U.box_hull()
    lo, hi = [np.asarray(bx.lo)], [np.asarray(bx.hi)]
    for _ in range(steps):
        lo.append(f_p(lo[-1][None], np.asarray(bu.lo)[None])[0] - W_SIZE)
        hi.append(f_p(hi[-1][None], np.asarray(bu.hi)[None])[0] + W_SIZE)
    return np.array(lo), np.array(hi)


def bounded_derivative_hulls(X, Uu, Xn, steps=STEPS, cells=BD_CELLS):
    """Interval hulls of the reachable sets from the bounded-derivative model, one box per
    step; returns ``(lo, hi, number of transitions used)``."""
    bu = U.box_hull()
    J_lo = np.array(
        [[0.7 + 0.64 * D_LO[0], 0, 1, 0],
         [0.09 + 0.32 * bu.lo[1], 0.8 * D_LO[1], 0, 0.32 * D_LO[0]]]
    )  # fmt: skip
    J_hi = np.array(
        [[0.7 + 0.64 * D_HI[0], 0, 1, 0],
         [0.09 + 0.32 * bu.hi[1], 0.8 * D_HI[1], 0, 0.32 * D_HI[0]]]
    )  # fmt: skip
    use = np.all((X >= D_LO) & (X <= D_HI), axis=1)
    b0 = X0.box_hull()
    lo, hi = [np.asarray(b0.lo)], [np.asarray(b0.hi)]
    for _ in range(steps):
        if np.any(lo[-1] < D_LO) or np.any(hi[-1] > D_HI):
            raise RuntimeError("a set leaves D: the derivative bounds do not cover it")
        part = RectangularPartition.uniform(
            np.r_[lo[-1], bu.lo], np.r_[hi[-1], bu.hi], [cells, cells, 1, 1]
        )
        model = BoundedDerivativeModel.from_data(
            X[use], Uu[use], Xn[use], part, J_lo[:, :2], J_hi[:, :2], J_lo[:, 2:], J_hi[:, 2:],
            -W_SIZE, W_SIZE, method="growth",
        )  # fmt: skip
        idx = np.stack(np.meshgrid(*(np.arange(c) for c in (cells, cells, 1, 1)),
                                   indexing="ij"), axis=-1).reshape(-1, 4)  # fmt: skip
        slo, shi = model.f_bounds_at(idx)
        lo.append(slo.min(axis=0))
        hi.append(shi.max(axis=0))
    return np.array(lo), np.array(hi), int(use.sum())


def text(lo, hi):
    """One interval hull as text."""
    return f"[{lo[0]:.3f}, {hi[0]:.3f}] x [{lo[1]:.3f}, {hi[1]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Algs. 2-3, all three steps")
    ap.add_argument("--plot", action="store_true", help="draw Fig. 3(b)")
    args = ap.parse_args()
    cmz_steps = STEPS if args.full else QUICK_CMZ_STEPS

    print("Alanwar et al. 2023 (TAC), Sec. VI-B, polynomial system of eq. (57)")
    rng = np.random.default_rng(SEED)
    X, Uu, Xn = collect(rng)
    Th = true_coefficients()
    print(f"  data: 20 trajectories x 7 steps, T = {len(X)}; {len(BASIS)} monomials of degree <= 2")

    t0 = time.perf_counter()
    M = consistent_coefficients(X, W, BASIS, Uu, Xn)
    t_m = time.perf_counter() - t0
    t0 = time.perf_counter()
    N = consistent_coefficients_constrained(X, W, BASIS, Uu, Xn)
    side = side_information()
    Ns = with_side_information(N, *side) if args.full else None
    t_n = time.perf_counter() - t0
    print(f"  Theta_tr meets the side information: {bool(np.all(np.abs(Th) <= side[2]))}")
    sets = {"Alg. 5": M, "Alg. 2 (polynomial)": N}
    if args.full:
        sets["Alg. 3 (polynomial)"] = Ns
    else:
        print("  (Alg. 3 and steps 2-3 of Alg. 2: with --full)")
    for name, S in sets.items():
        print(
            f"  {name}: {S.n_generators} generators, {S.n_constraints} constraints; "
            f"Theta_tr in the set: {contains_coefficients(S, Th)}"
        )

    elo, ehi = exact_hulls()
    runs, hulls = {}, {}
    for name, S in sets.items():
        steps = STEPS if S is M else cmz_steps
        runs[name] = polynomial_reachable_sets(S, BASIS, X0, U, W, steps, order=ORDER)
        hulls[name] = runs[name].interval_hulls()
    t0 = time.perf_counter()
    blo, bhi, used = bounded_derivative_hulls(X, Uu, Xn)
    t_b = time.perf_counter() - t0
    hulls["bounded derivatives"] = (blo, bhi)

    print("  interval hulls, x1 x x2:")
    for k in range(1, STEPS + 1):
        print(f"    step {k}: exact {text(elo[k], ehi[k])}")
        for name, (lo, hi) in hulls.items():
            if k < len(lo):
                loose = (hi[k] - lo[k]) / (ehi[k] - elo[k])
                print(
                    f"      {name}: {text(lo[k], hi[k])}, width over the exact width "
                    f"{loose[0]:.3f}, {loose[1]:.3f}"
                )
    print(
        f"  Fig. 3(b), step 3, Alg. 5 (the authors' random data): "
        f"x1 {list(FIG_ALG5[0])}, x2 {list(FIG_ALG5[1])}"
    )
    print(
        f"  bounded derivatives: {used} of the {len(X)} transitions start in "
        f"D = [{D_LO[0]}, {D_HI[0]}] x [{D_LO[1]}, {D_HI[1]}]; true derivative ranges on D x U, "
        f"{BD_CELLS} x {BD_CELLS} cells per set"
    )
    for name, (lo, hi) in hulls.items():
        ok = np.all(lo <= elo[: len(lo)] + 1e-9) and np.all(hi >= ehi[: len(hi)] - 1e-9)
        verdict = "yes" if ok else "NO"
        print(f"  exact hull inside {name} at all {len(lo) - 1} steps: {verdict}")

    widths = {"Alg. 5": [], "bounded derivatives": []}
    for seed in range(DRAWS):
        Xs, Us, Xns = collect(np.random.default_rng([SEED, seed]))
        Ms = consistent_coefficients(Xs, W, BASIS, Us, Xns)
        lo, hi = polynomial_reachable_sets(Ms, BASIS, X0, U, W, STEPS, order=ORDER).interval_hulls()
        widths["Alg. 5"].append((hi - lo)[-1])
        lo, hi, _ = bounded_derivative_hulls(Xs, Us, Xns)
        widths["bounded derivatives"].append((hi - lo)[-1])
    exact = (ehi - elo)[-1]
    for name, w in widths.items():
        w = np.array(w) / exact
        print(
            f"  step-3 width over the exact width, {DRAWS} data draws, {name}: "
            f"x1 median {np.median(w[:, 0]):.2f} [{w[:, 0].min():.2f}, {w[:, 0].max():.2f}], "
            f"x2 median {np.median(w[:, 1]):.2f} [{w[:, 1].min():.2f}, {w[:, 1].max():.2f}]"
        )
    print(f"(timing) sets of coefficients: Alg. 5 {t_m:.3f} s, constrained {t_n:.3f} s")
    print(
        "(timing) reachability: "
        + ", ".join(f"{k} {r.info['seconds']:.2f} s ({r.steps} steps)" for k, r in runs.items())
        + f", bounded derivatives {t_b:.2f} s"
    )

    if args.plot:
        plot(runs, elo, ehi)


def plot(runs, elo, ehi):
    """Fig. 3(b): the sets of each algorithm, the exact hull and the initial set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tac2023_alanwar import polygon

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(*polygon(X0).T, "k-", lw=2, label="initial set $X_0$")
    styles = {
        "Alg. 5": "k-",
        "Alg. 2 (polynomial)": "r-",
        "Alg. 3 (polynomial)": "r.-",
    }
    for k in range(1, STEPS + 1):
        box = np.array([[elo[k][0], elo[k][1]], [ehi[k][0], elo[k][1]], [ehi[k][0], ehi[k][1]],
                        [elo[k][0], ehi[k][1]], [elo[k][0], elo[k][1]]])  # fmt: skip
        ax.plot(*box.T, "b-", label="exact hull" if k == 1 else None)
        for name, r in runs.items():
            if k <= r.steps:
                label = name if k == 1 else None
                ax.plot(*polygon(r.sets[k]).T, styles[name], ms=3, lw=0.8, label=label)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower right", fontsize=8)
    out = Path(__file__).resolve().parent / "results" / "tac2023_alanwar_polynomial.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
