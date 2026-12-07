"""Ajeleye, Lavaei, Zamani, L-CSS 7 (2023): data-driven growth bounds (roadmap M2.1).

Vehicle of the case study (paper Eq. (17), from Reissig et al. 2017):
    x1' = u1 cos(q + x3)/cos(q),  x2' = u1 sin(q + x3)/cos(q),  x3' = u1 tan(u2),
    q = arctan(tan(u2)/2), plus lambda(t) in [-w_bar, w_bar], w_bar = [0.15, 0.15, 0.015],
    tau = 0.25 s, L_x = 1.1697, L_w = 1.21 (paper Sec. IV).

Reproduced here:
1. Fig. 3: the bias ||varrho|| (paper: rho) of Eq. (14) against the number of samples N.
   The figure does not state the cell size; ||eta_x|| = 0.5 matches its curve (inferred).
2. Lemma 1 (||Theta|| <= L_x) checked on the Theta fitted by program (13) on one cell.
3. Table I: a lower bound on the transitions per (cell, input) that Eq. (14) forces, against
   the average implied by Table I.
4. Inequality (3) checked on one cell for the paper's bias and the corrected one.

Table I itself (SCOTS, about 10^8 transitions and 40-100 min) and Fig. 2 are not re-run.

Run:  python reproductions/lcss2023_ajeleye.py
"""

import numpy as np
from common import save

from ddma.growth_bound import (
    LipschitzBounds,
    bias_term,
    fit_growth_matrix,
    growth_bound,
    subcell_points,
)

TAU = 0.25
LAM = np.array([0.15, 0.15, 0.015])
LIP = LipschitzBounds(1.1697, 1.21)
X_LO = np.array([0.0, 0.0, -np.pi - 0.3798])
X_HI = np.array([10.0, 10.0, np.pi + 0.3798])
ETA_STAR = np.array([0.0669, 0.0669, 0.1899])  # optimised grid reported in Sec. IV
# Fig. 3, read off the published plot (approximate)
FIG3_READ = {300: 1.08, 1000: 0.97, 10000: 0.82, 40000: 0.79}


def f(x, u, lam):
    q = np.arctan(np.tan(u[1]) / 2)
    v = np.stack(
        [
            u[0] * np.cos(q + x[:, 2]) / np.cos(q),
            u[0] * np.sin(q + x[:, 2]) / np.cos(q),
            np.full(len(x), u[0] * np.tan(u[1])),
        ],
        1,
    )
    return v + lam


def flow(x, u, lam, steps=50):
    """State at time tau under constant input u and constant disturbance lam (RK4)."""
    h, x = TAU / steps, np.array(x, float)
    for _ in range(steps):
        k1 = f(x, u, lam)
        k2 = f(x + h / 2 * k1, u, lam)
        k3 = f(x + h / 2 * k2, u, lam)
        k4 = f(x + h * k3, u, lam)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def main():
    rng = np.random.default_rng(0)
    out = {}

    # 1. Fig. 3
    print("Fig. 3: ||varrho|| = 4 (L_x eta_hat + L_w ||w_bar||), eta_hat = eta / N^(1/3)")
    fig3 = {}
    for N, read in FIG3_READ.items():
        varrho = bias_term(LIP.L_x, LIP.L_w, 0.5 / N ** (1 / 3), LAM, "paper")
        fig3[N] = float(varrho.max())
        print(f"  N = {N:6d}   ||varrho|| = {fig3[N]:.3f}   (read off the figure: {read:.2f})")
    out["fig3"] = fig3

    # 2. and 4. one cell of the optimised grid, one input
    u = np.array([1.0, 0.9])
    lo = np.array([5.0, 5.0, 0.5])
    hi = lo + ETA_STAR
    c = (lo + hi) / 2
    k = 8  # N = 512 samples, sub-cell centres
    d = float(np.max(ETA_STAR / k / 2))
    pts = subcell_points(lo, hi, k)
    Xp = flow(pts, u, rng.uniform(-LAM, LAM, pts.shape))
    M = 20000
    x = rng.uniform(lo, hi, (M, 3))
    l1 = rng.choice([-1.0, 1.0], (M, 3)) * LAM
    l2 = rng.choice([-1.0, 1.0], (M, 3)) * LAM
    lhs = np.abs(flow(x, u, l1) - flow(np.tile(c, (M, 1)), u, l2))
    print(f"One cell, u = {u.tolist()}, N = {k**3} samples, sub-cell half-width {d:.4f}")
    for kind in ("paper", "corrected"):
        varrho = bias_term(LIP.L_x, LIP.L_w, d, LAM, kind)
        th = fit_growth_matrix(pts, Xp, LAM, TAU, varrho, d if kind == "corrected" else 0.0)
        norm = float(np.abs(th).sum(1).max())
        rhs = (th @ (np.abs(x - c) + LAM * TAU).T).T
        viol = float((lhs > rhs).any(1).mean())
        reach = growth_bound(th, ETA_STAR / 2, LAM, TAU)
        out[kind] = {"theta_norm": norm, "violation_rate": viol, "reach_radius": reach}
        print(
            f"  bias {kind:9s}  ||Theta||_inf = {norm:7.2f} (L_x = {LIP.L_x})"
            f"   violations of (3) on {M} pairs: {viol:.3f}"
            f"   reach radius = {np.round(reach, 3).tolist()}"
        )

    # 3. Table I against Eq. (14). The constraints of (13) with l = l-bar read
    # Theta w_bar tau >= varrho, so chi(eta / 2) = Theta (eta / 2 + w_bar tau) >= varrho, and
    # varrho >= 4 L_w ||w_bar|| whatever the number of samples.
    rmin = bias_term(LIP.L_x, LIP.L_w, 0.0, LAM, "paper")
    per_pair = float(np.prod(np.floor(2 * rmin / ETA_STAR) + 1))
    cells = int(np.prod(np.ceil((X_HI - X_LO) / ETA_STAR)))
    n_u = 7 * 7  # eta_u = 0.3 on [-1, 1]^2: 7 points per axis (assumed)
    implied = 1.6e8 / (cells * n_u)
    print(
        f"Table I: Eq. (14) forces reach radius >= {rmin[0]:.3f}, so >= {per_pair:.0f} "
        f"transitions per (cell, input); Table I implies about {implied:.1f} "
        f"({cells} cells x {n_u} inputs, 1.6e8 transitions)"
    )
    out["table1"] = {"min_per_pair": per_pair, "implied_per_pair": implied, "cells": cells}
    save("lcss2023_ajeleye", out)
    print("saved", "reproductions/results/lcss2023_ajeleye.json")


if __name__ == "__main__":
    main()
