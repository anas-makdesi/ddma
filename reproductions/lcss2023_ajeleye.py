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
5. Grid optimisation, Eq. (16) (ddma.methods.growth_bound.optimal_grid): the optimised grid of
   Sec. IV (eta_x* ~ [0.0669; 0.0669; 0.1899] from the initial eta_x = [0.9; 0.9; 0.001],
   eta_u = 0.3), with the matrices of program (13) fitted on randomly drawn (cell, input)
   pairs of the initial grid (the paper fits all of them; about 4.2e7 pairs here).
   Default: N = 125 samples per pair, 24 pairs; --full: N = 1331 as in the paper, 20 pairs.
6. Fig. 4: N = (eta_x / eta_hat)^3 against the sub-cell size, and the transitions that
   program (13) implies on the grid eta_x = [0.3; 0.3; 0.3] (estimated from drawn pairs).

Table I itself (SCOTS, about 10^8 transitions and 40-100 min) and Fig. 2 are not re-run.

Run:  python reproductions/lcss2023_ajeleye.py [--full]
"""

import sys

import numpy as np
from common import save

from ddma.methods.cell_shape import is_irreducible
from ddma.methods.growth_bound import (
    LipschitzBounds,
    bias_term,
    fit_growth_matrix,
    growth_bound,
    optimal_grid,
    subcell_points,
)

TAU = 0.25
LAM = np.array([0.15, 0.15, 0.015])
LIP = LipschitzBounds(1.1697, 1.21)
X_LO = np.array([0.0, 0.0, -np.pi - 0.3798])
X_HI = np.array([10.0, 10.0, np.pi + 0.3798])
ETA_STAR = np.array([0.0669, 0.0669, 0.1899])  # optimised grid reported in Sec. IV
ETA_0 = np.array([0.9, 0.9, 0.001])  # initial grid of Sec. IV
INPUTS = np.array(np.meshgrid(*[np.arange(-1.0, 1.0001, 0.3)] * 2, indexing="ij")).reshape(2, -1).T
# Fig. 4, read off the published plot (approximate): sub-cell size -> transitions
FIG4_READ = {0.15: 7.7e7, 0.1: 4.5e7, 0.075: 3.3e7, 0.06: 2.7e7}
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
        # Eq. (14) uses the sub-cell size itself; the corrected bias the distance bound d
        dk = float(np.max(ETA_STAR / k)) if kind == "paper" else d
        varrho = bias_term(LIP.L_x, LIP.L_w, dk, LAM, kind)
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
    # Theta w_bar tau >= varrho, so the reach radius Theta (r + w_bar tau) >= varrho. Eq. (14)
    # as printed is a vector, varrho_i = 4 (L_x eta_hat_i + L_w w_bar_i); N = 1331. The cell
    # size eta_x is read two ways: as the cell side (ddma) or as the half-width (the paper's
    # notation Phi_r(c) = c + [-r, r]). An interval of length L meets >= ceil(L / side) cells.
    n_u = 7 * 7  # eta_u = 0.3 on [-1, 1]^2: 7 points per axis (assumed)
    table1 = {}
    for reading, side in (("side", ETA_STAR), ("half-width", 2 * ETA_STAR)):
        eta_hat = side / 1331 ** (1 / 3)
        vr = 4 * (LIP.L_x * eta_hat + LIP.L_w * LAM)
        per_pair = float(np.prod(np.ceil(2 * vr / side)))
        cells = int(np.prod(np.ceil((X_HI - X_LO) / side)))
        implied = 1.6e8 / (cells * n_u)
        table1[reading] = {"min_per_pair": per_pair, "implied_per_pair": implied, "cells": cells}
        print(
            f"Table I, eta_x as {reading}: Eq. (14) forces reach radius >= "
            f"{np.round(vr, 3).tolist()}, so >= {per_pair:.0f} transitions per (cell, input); "
            f"Table I implies about {implied:.1f} ({cells} cells x {n_u} inputs, 1.6e8)"
        )
    out["table1"] = table1

    full = "--full" in sys.argv
    out["eq16"] = eq16(np.random.default_rng(1), k=11 if full else 5, n_pairs=20 if full else 24)
    out["fig4"] = fig4(np.random.default_rng(2))
    save("lcss2023_ajeleye", out)
    print("saved", "reproductions/results/lcss2023_ajeleye.json")


def fit_pairs(rng, eta, k, n_pairs, kind):
    """Matrices of program (13) on ``n_pairs`` random (cell, input) pairs of the grid of
    side ``eta`` on X (sub-cell centres, random constant disturbances); returns the cell
    centres, the observed centre successors, the matrices and the reach radii."""
    d = eta / k  # sub-cell side
    varrho = bias_term(LIP.L_x, LIP.L_w, d.max() if kind == "paper" else d.max() / 2, LAM, kind)
    counts = np.floor((X_HI - X_LO) / eta).astype(int)
    out = []
    for _ in range(n_pairs):
        lo = X_LO + rng.integers(0, counts) * eta
        u = INPUTS[rng.integers(len(INPUTS))]
        pts = subcell_points(lo, lo + eta, k)
        Xp = flow(pts, u, rng.uniform(-LAM, LAM, pts.shape))
        th = fit_growth_matrix(pts, Xp, LAM, TAU, varrho, 0.0 if kind == "paper" else d.max() / 2)
        c = flow((lo + eta / 2)[None], u, rng.uniform(-LAM, LAM, (1, 3)))[0]
        out.append((c, th, growth_bound(th, eta / 2, LAM, TAU)))
    return out


def eq16(rng, k, n_pairs):
    """Section 5: the optimised grid of Eq. (16) on the case study."""
    print(f"Eq. (16): initial grid eta_x = {ETA_0.tolist()}, {len(INPUTS)} inputs, N = {k**3}, "
          f"matrices of (13) on {n_pairs} random (cell, input) pairs")  # fmt: skip
    vol = float(np.prod(ETA_0))
    printed = float(np.prod(ETA_STAR))
    print(f"  printed eta_x* = {ETA_STAR.tolist()}: cell volume {printed:.4g} against the "
          f"initial {vol:.4g} ({100 * (printed / vol - 1):+.1f} %), eta_3 / eta_1 = "
          f"{ETA_STAR[2] / ETA_STAR[0]:.2f}")  # fmt: skip
    res = {"printed_volume_ratio": printed / vol}
    swap = [1, 0, 2]
    for kind in ("paper", "corrected"):
        fits = fit_pairs(rng, ETA_0, k, n_pairs, kind)
        th = np.array([t for _, t, _ in fits])
        s = optimal_grid(th, LAM, TAU, vol)
        # which of the two equal-disturbance columns carries the bias (program (13) does not
        # tell them apart when w_bar_1 = w_bar_2; the solver picks one)
        col2 = int(np.sum(th[:, :, 1].sum(1) > th[:, :, 0].sum(1)))
        # the same matrices with columns (and rows) 1 and 2 averaged with their swap
        sym = 0.5 * (th + th[:, swap][:, :, swap])
        s_sym = optimal_grid(sym, LAM, TAU, vol)
        res[kind] = {
            "eta_star": s.widths.tolist(),
            "unique": bool(s.unique),
            "theorem3_pairs": int(sum(is_irreducible(t) for t in th)),
            "bias_in_column_2": col2,
            "eta_star_symmetrised": s_sym.widths.tolist(),
        }
        print(f"  bias {kind:9s} eta_x* = {np.round(s.widths, 4).tolist()} (unique: {s.unique}; "
              f"Theta irreducible, Thm. 3, in {res[kind]['theorem3_pairs']} pairs); bias column 2 "
              f"in {col2} of {n_pairs} pairs; columns 1, 2 "
              f"averaged: eta_x* = {np.round(s_sym.widths, 4).tolist()}")  # fmt: skip
    return res


def fig4(rng, n_pairs=20):
    """Section 6: Fig. 4, transitions against the sub-cell size on the grid 0.3^3."""
    eta = np.full(3, 0.3)
    # the cells fit_pairs draws from (whole cells inside X)
    n_cells = float(np.prod(np.floor((X_HI - X_LO) / eta)))
    n_pairs_all = n_cells * len(INPUTS)
    print(f"Fig. 4: eta_x = {eta.tolist()}, {n_cells:.0f} cells x {len(INPUTS)} inputs, "
          f"bias paper, {n_pairs} random pairs per sub-cell size")  # fmt: skip
    res = {}
    for k in (2, 3, 4, 5):
        eta_hat = 0.3 / k
        fits = fit_pairs(rng, eta, k, n_pairs, "paper")
        trans, enabled, radius = [], [], []
        for c, _, rr in fits:
            ok = bool(np.all(c - rr >= X_LO) and np.all(c + rr <= X_HI))
            first = np.floor((c - rr - X_LO) / eta)
            last = np.floor((c + rr - X_LO) / eta)
            enabled.append(ok)
            trans.append(float(np.prod(last - first + 1)) if ok else 0.0)
            radius.append(rr)
        est = float(np.mean(trans)) * n_pairs_all
        unclipped = float(np.mean([np.prod(2 * r / eta + 1) for r in radius])) * n_pairs_all
        res[k] = {
            "eta_hat": eta_hat,
            "N": k**3,
            "mean_radius": np.mean(radius, 0).tolist(),
            "enabled": float(np.mean(enabled)),
            "transitions": est,
            "transitions_unclipped": unclipped,
        }
        read = FIG4_READ.get(round(eta_hat, 3))
        print(f"  eta_hat = {eta_hat:.3f}  N = {k**3:4d}  mean reach radius "
              f"{np.round(np.mean(radius, 0), 2).tolist()}  enabled {100 * np.mean(enabled):.0f} %"
              f"  transitions ~ {est:.2g} (boxes on an unbounded grid: {unclipped:.2g}; figure "
              f"about {read:.0e})")  # fmt: skip
    return res


if __name__ == "__main__":
    main()
