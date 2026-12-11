"""Weber, Rungger, Reissig, IEEE TAC 62(11) (2017), "Optimized state space grids for
abstractions" (arXiv:1711.01637, the accepted version, read as its LaTeX source).

The source predicts the number of transitions of a growth-bound grid abstraction by
E(eta) = prod_i (p_i + (A eta)_i) / eta_i (eq. (2); A = I + exp(L tau), p = 2(A z + v),
Thm. IV.1) and picks the cell aspect ratio that minimises it at a fixed cell volume (eqs. (23),
(24); unique by Thms. V.2, V.4). Its only example (Sec. VI) is the double pendulum on a cart of
Graichen, Treuer, Zeitz (2007) on 194e6 cells (206 GB, 2.5 h). This script

A. checks Thm. IV.1 and Lemma IV.2 by Monte Carlo (the claim is an exact expected value);
B. checks Thms. V.1-V.2 numerically: convexity on the volume plane, the lower bound (15), and
   "unique minimiser iff A or (A p; 1 1) irreducible" on an irreducible and a reducible case;
C. recomputes the derived numbers of Sec. VI from the printed ones (cell count, the 46 / 51 /
   35 % reductions, prediction errors, the grid eta');
D. regenerates the claims of Sec. VI on a substitute: the pendulum model is not regenerated
   (its parameters are in Graichen et al. 2007, not available here, and the source's run
   needs 206 GB). The substitute is the aircraft of the same authors' companion paper
   (Reissig, Weber, Rungger 2017, Sec. IX-B; reproductions/tac2017_reissig_aircraft.py),
   which has, like the pendulum, a nonlinear field, disturbances w and measurement errors z:
   predicted vs actual transitions on a naive grid (equal counts per axis) and on the
   optimised grid with the same cell volume, and the reduction;
E. shows where the prediction fails: the vehicle of Reissig et al. 2017, Sec. IX-A, whose
   successor centres are not spread over the cells (zero speed maps a cell onto itself,
   the heading moves by a constant per input).

Run:  python reproductions/tac2017_weber.py [--full]
(--full: the aircraft on the companion paper's 210^3 grid, about 5 min; default 60^3.)
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

from ddma.methods.cell_shape import (
    bordered_matrix,
    cells_for_widths,
    growth_bound_coefficients,
    has_unique_optimum,
    is_irreducible,
    optimal_cell_widths,
    predicted_successors,
    predicted_transitions,
    unclipped_successor_counts,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tac2017_reissig_aircraft as ac  # noqa: E402


# ------------------------------------------------------------------ A. Thm. IV.1 and lemma
def monte_carlo_count(A, p, eta, n_samples, rng):
    """Mean number of grid points eta Z^n in c + [-R, R], R = (p + A eta) / 2, for c
    uniform on a cell (Thm. IV.1: the number of cells met by the successor box)."""
    R = (p + A @ eta) / 2
    c = rng.random((n_samples, eta.size)) * eta
    k = np.floor((c + R) / eta) - np.ceil((c - R) / eta) + 1
    return float(np.prod(k, axis=1).mean())


def part_a(rng):
    print("A. Thm. IV.1 and Lemma IV.2: Monte Carlo mean count vs E(eta) (400k samples each)")
    for n in (1, 2, 4):
        A = np.eye(n) + rng.random((n, n)) * 2
        p = rng.random(n)
        eta = 0.2 + rng.random(n)
        mc = monte_carlo_count(A, p, eta, 400_000, rng)
        e = float(predicted_successors(eta, A, p))
        print(
            f"   n = {n}: Monte Carlo {mc:.4f}, E(eta) {e:.4f}, "
            f"rel. diff {100 * (mc - e) / e:+.2f} %"
        )


# ------------------------------------------------------------------ B. Thms. V.1-V.2
def g(x, A, p):
    return float(predicted_successors(np.exp(x), A, p))


def part_b(rng):
    print("\nB. Thms. V.1-V.2")
    n, gamma = 3, np.log(0.3)
    A = np.eye(n) + np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.7], [0.2, 0.0, 0.0]])
    p = np.array([0.1, 0.0, 0.05])
    worst = np.inf
    for _ in range(2000):  # second differences along the plane (Thm. V.1 (i))
        x = rng.normal(size=n)
        x += (gamma - x.sum()) / n
        h = rng.normal(size=n)
        h -= h.mean()
        h /= np.linalg.norm(h)
        d = 1e-3
        sd = (g(x + d * h, A, p) - 2 * g(x, A, p) + g(x - d * h, A, p)) / d**2
        worst = min(worst, sd / g(x, A, p))
    print(f"   min over 2000 random (x, h) of g''(x)h^2 / g(x): {worst:.3g} (> 0: strictly convex)")
    mu = min(A[A > 0].min(), p[p > 0].min())
    ratio = np.inf
    for _ in range(2000):  # lower bound (15)
        x = rng.normal(size=n) * 3
        x += (gamma - x.sum()) / n
        c = 1 / (n - 1)
        lb = mu**n * np.exp(-abs(gamma) * c) * np.exp(c * np.max(np.abs(x)))
        ratio = min(ratio, g(x, A, p) / lb)
    print(f"   min of g(x) / bound (15) over 2000 random x: {ratio:.3g} (>= 1 as claimed)")
    for name, (Am, pm) in {
        "irreducible A": (A, p),
        "both reducible": (np.eye(2) + np.array([[0.0, 0.0], [0.5, 0.0]]), np.array([0.0, 0.3])),
    }.items():
        u = has_unique_optimum(Am, pm)
        sols = [optimal_cell_widths([(Am, pm)], 0.3, lower=1e-6, upper=ub) for ub in (10.0, 1e3)]
        print(
            f"   {name}: Thm. V.2 says unique = {u} (A irreducible: {is_irreducible(Am)}, "
            f"bordered: {is_irreducible(bordered_matrix(Am, pm))}); minimiser with widths "
            f"<= 10: {np.round(sols[0].widths, 6).tolist()} (E = {sols[0].predicted:.6f}), "
            f"<= 1000: {np.round(sols[1].widths, 6).tolist()} (E = {sols[1].predicted:.6f})"
        )


# ------------------------------------------------------------------ C. Sec. VI numbers
def part_c():
    print("\nC. Derived numbers of Sec. VI (from the printed ones)")
    W = np.array([np.pi / 2 + 0.1, 2 * np.pi, 11.4, 11.4])
    k0, k1 = np.array([118] * 4), np.array([114, 378, 67, 67])
    print(f"   naive grid: {np.prod(k0.astype(float)):.4g} cells (printed: about 194e6)")
    print(
        f"   optimised grid {k1.tolist()}: {np.prod(k1.astype(float)):.4g} cells, cell volume "
        f"{100 * (np.prod(k0 / k1.astype(float)) - 1):+.2f} % vs the naive one (printed: same "
        f"volume); widths {np.round(W / k1, 5).tolist()} (bound 0.17: "
        f"{'exceeded' if np.any(W / k1 > 0.17) else 'kept'} by {W[2] / 67 - 0.17:.1e})"
    )
    for what, a, b, printed in (
        ("transitions", 55.7, 30.3, 46),
        ("cpu time (min)", 150, 73, 51),
        ("RAM (GB)", 206, 134, 35),
    ):
        print(f"   {what}: {a} -> {b}: reduction {100 * (1 - b / a):.1f} % (printed {printed} %)")
    for name, pred, act in (("S2", 54.6, 55.7), ("S2'", 30.0, 30.3)):
        print(f"   prediction error {name}: {100 * (pred - act) / act:+.2f} % (printed: < 2 %)")


# ------------------------------------------------------------------ D. aircraft
def aircraft_actual(cells, chunk=2_000_000):
    """Transitions of the aircraft abstraction on ``cells`` per axis, counted as in Thm. IV.1
    (all cells, the grid taken infinite: no overflow cells), Thm. III.5's test with the
    measurement error z: the successor box c + [-r', r'], r' = beta(eta/2 + z, u), meets
    the inflated cell c' + [-eta/2 - z, eta/2 + z] (closed)."""
    cells = np.asarray(cells)
    span = ac.HI - ac.LO
    eta = span / cells
    r = eta / 2 + ac.Z
    beta = ac.growth_bound()
    grids = np.meshgrid(*[np.arange(c) for c in cells], indexing="ij")
    q = np.stack([a.ravel() for a in grids], axis=1)
    centres = ac.LO + (q + 0.5) * eta
    total = 0
    for u in ac.INPUTS:
        rad = beta(r, u)
        for s in range(0, len(centres), chunk):
            y = ac.flow(centres[s : s + chunk], u)
            k = np.ones(len(y), np.int64)
            for j in range(3):
                first = np.ceil((y[:, j] - rad[j] - ac.Z[j] - ac.LO[j]) / eta[j]) - 1
                last = np.floor((y[:, j] + rad[j] + ac.Z[j] - ac.LO[j]) / eta[j])
                k *= (last - first + 1).astype(np.int64)
            total += int(k.sum())
    return total


def part_d(n_axis):
    print(
        f"\nD. Substitute for Sec. VI: aircraft of Reissig et al. 2017, Sec. IX-B, "
        f"{len(ac.INPUTS)} inputs, w and z as there"
    )
    gb = ac.growth_bound()
    coefs = growth_bound_coefficients(gb, ac.INPUTS, z=ac.Z)
    span = ac.HI - ac.LO
    naive = np.array([n_axis] * 3)
    growth = [(gb.matrix(u), gb.matrices(u)[1], ac.Z) for u in ac.INPUTS]
    shape = optimal_cell_widths(coefs, float(np.prod(span / naive)), growth_matrices=growth)
    opt = cells_for_widths(ac.LO, ac.HI, shape.widths, coefs)
    print(
        f"   unique optimum (Thm. V.4): {shape.unique}; optimal widths "
        f"{np.array2string(shape.widths, precision=5)}; whole counts {opt.tolist()}"
    )
    res = {}
    for name, cells in (("naive", naive), ("optimised", opt)):
        pred = float(predicted_transitions(span / cells, coefs, float(np.prod(cells))))
        act = aircraft_actual(cells)
        res[name] = act
        print(
            f"   {name:>9} {str(cells.tolist()):<16} {int(np.prod(cells)):>10,} cells: predicted "
            f"{pred:.4g}, actual {act:.4g} transitions, error {100 * (pred - act) / act:+.2f} %"
        )
    per_cell = 1 - (res["optimised"] / np.prod(opt)) / (res["naive"] / np.prod(naive))
    print(
        f"   reduction of transitions: {100 * (1 - res['optimised'] / res['naive']):.1f} % "
        f"(per cell {100 * per_cell:.1f} %; whole counts change the cell number by "
        f"{100 * (np.prod(opt) / np.prod(naive) - 1):+.2f} %)"
    )


# ------------------------------------------------------------------ E. vehicle
def part_e():
    from ddma.benchmarks.vehicle_maze import flow
    from ddma.core import Box
    from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction

    print("\nE. Where the prediction fails: vehicle of Reissig et al. 2017, Sec. IX-A (w = 0)")
    tau = 0.3
    levels = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
    inputs = np.array(list(itertools.product(levels, levels)))

    def L(u):
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0, 0, lu], [0, 0, lu], [0, 0, 0.0]])

    gb = LipschitzGrowthBound(L, tau)
    X = Box([0.0, 0.0, -np.pi], [10.0, 10.0, np.pi])
    cells = np.array([40, 40, 40])
    a = build_abstraction(lambda x, u, w: flow(x, u, tau), X, inputs, cells, gb)
    coefs = growth_bound_coefficients(gb, inputs)
    eta = (X.hi - X.lo) / cells
    counts = unclipped_successor_counts(a).mean(axis=0)
    pred = np.array([float(predicted_successors(eta, A, p)) for A, p in coefs])
    for label, sel in (
        ("u1 = 0 (cell maps onto itself)", inputs[:, 0] == 0),
        ("u1 != 0, u2 = 0", (inputs[:, 0] != 0) & (inputs[:, 1] == 0)),
        ("u1 != 0, u2 != 0", (inputs[:, 0] != 0) & (inputs[:, 1] != 0)),
    ):
        print(
            f"   {label:<32} mean successors {counts[sel].mean():6.2f}, predicted "
            f"{pred[sel].mean():5.2f}"
        )
    tot_a, tot_p = counts.sum() * a.n_states, pred.sum() * a.n_states
    print(
        f"   40^3 grid, all inputs: predicted {tot_p:.4g}, actual {tot_a:.4g} "
        f"({100 * (tot_p - tot_a) / tot_a:+.1f} %)"
    )
    print(
        f"   Thm. V.2 for w = 0: unique minimiser for no input "
        f"({sum(has_unique_optimum(A, p) for A, p in coefs)} of {len(coefs)}); the heading "
        "axis has no growth"
    )


def main():
    full = "--full" in sys.argv
    rng = np.random.default_rng(2017)
    print("Weber, Rungger, Reissig 2017: optimized state space grids for abstractions\n")
    part_a(rng)
    part_b(rng)
    part_c()
    part_d(210 if full else 60)
    part_e()


if __name__ == "__main__":
    main()
