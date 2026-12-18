"""Saoud, Makdesi, Maghenem, Girard, Arcak: complete abstractions of monotone control
systems (arXiv 2608.06689, 2026), Sec. VI-B, Figs. 4 and 5, and Thm. 3, with
``ddma.methods.sparse_monotone``.

Vehicle following, eq. (30): ddma's entry ``vehicle_ct_saoud`` (leader velocity d in
[5, 15] m/s, tau = 0.5 s, ddma's Euler sampling, any h above 70 m safe; see the entry's
notes and paper erratum 10: the paper's runs fix d = 5 m/s, and the MATLAB run behind
Fig. 5 used tau = 0.9 s). Order <=_2 (h reversed). Grid [0, 70] x [0, 15] with 20 x 14 cells
(Fig. 4) and 280 x 60 cells (Fig. 5, eta = (0.25, 0.25)), 10 inputs from U_min to U_max.

The figures print no numbers. Claims checked here:
- Thm. 2: the domain of the upper-sparse abstraction lies inside the exact maximal safe set,
  which lies inside the domain of the lower-sparse abstraction (checked on 200,000 random
  states: no yes state is unsafe, no no state is safe);
- Fig. 5: on 280 x 60 cells the upper domain is almost the exact one;
- Thm. 2 exhaustively per cell: the exact safe set is lower closed, so a yes cell must have
  its worst corner (h low, v high) safe and a no cell its best corner (h high, v low) unsafe;
- Thm. 3 with Thm. 1: with eps from eq. (13) (the paper's alpha of Sec. VI-B),
  L_{Sigma_eps} <=^eta_u U_Sigma, so every cell L_{Sigma_eps} wins for the safe set S is won
  by U_Sigma for S widened by eta (Omega_eta(S)). Here S = X and the grid's top faces are
  those of X, so widening changes no cell. Caveat: Thm. 3 needs both abstractions on the same
  cells (Assumption 3); ddma's lower abstraction adds a winning extra state for h > 70, so this
  is a check of the instance (every h > 70 is truly winning here), not an application of the
  theorem (math review 2026-12-15, F2, F3).
The exact maximal safe set of ddma's sampled model: a state is safe iff full braking
(u = U_min) against the slowest leader (d = 5 m/s) keeps h >= 0 at every sampling instant
[elementary]: d = 5 is admissible and, by monotonicity in (x, u), every controller's run
against it has h no larger than the braking run (necessity); against any d >= 5 the braking
run has h at least that of d = 5 (sufficiency). 40 steps = 20 s suffice (the lowest h comes
within 7 steps).
Also shown: with the printed leader range d in [0, 15] the upper abstraction certifies
nothing (erratum 10) while the lower one still proves states unsafe.

Run:  python reproductions/arxiv2026_saoud.py [--plot]
"""

import argparse

import numpy as np

from ddma import RectangularPartition
from ddma.benchmarks import vehicle_saoud as vs
from ddma.methods.sparse_monotone import MonotoneMap, SparsePair, precision_from_cells

SAFE = ([0.0, -np.inf], [np.inf, vs.V_MAX])
SYS = vs.discretize_2d(vs.benchmark_2d().system)
GRIDS = ((20, 14), (280, 60))
ALPHA = [[1.0, 1.0], [0.0, 1.0]]  # Sec. VI-B, in the order's coordinates (-h, v)


def model(d_lo=vs.D_LO):
    return MonotoneMap.from_intervals(
        lambda x, u, d: SYS.step(x, u, d), 2, 1, [([d_lo], [vs.D_HI])], [-1],
        state_signs=[-1, 1], input_signs=[1],
        origin="ddma's sampled eq. (30): h' nonincreasing in v, increasing in h and d; "
        "v' increasing in v and u (vehicle_saoud.discretize_2d)",
    )  # fmt: skip


def inputs():
    return np.linspace(vs.U_MIN, vs.U_MAX, 10)[:, None]


def grid(cells):
    return RectangularPartition.uniform([0.0, 0.0], [vs.H_MAX, vs.V_MAX], cells)


def exact(X, d_lo=vs.D_LO, steps=40):
    """Per row: whether the state lies in the exact maximal safe set (docstring)."""
    x = np.array(X, float)
    ok = np.ones(len(x), bool)
    u = np.full((len(x), 1), vs.U_MIN)
    d = np.full((len(x), 1), d_lo)
    for _ in range(steps):
        ok &= x[:, 0] >= 0
        x = SYS.step(x, u, d)
    return ok


def run(cells, d_lo=vs.D_LO):
    g = grid(cells)
    pair = SparsePair(model(d_lo), g, inputs(), input_box=([vs.U_MIN], [vs.U_MAX]))
    return g, pair, pair.cell_answers(*SAFE)


def figs_4_5():
    print("Figs. 4-5: cells answered yes (upper wins) / undecided / no (lower loses)")
    P = np.random.default_rng(0).uniform([0, 0], [vs.H_MAX, vs.V_MAX], (200_000, 2))
    ex = exact(P)
    print(f"  exact maximal safe set: {100 * ex.mean():.1f} % of [0, 70] x [0, 15]")
    for cells in GRIDS:
        g, _, ca = run(cells)
        q = g.index_of(P)
        yes, no = ca[q] == 1, ca[q] == -1
        bad_yes, bad_no = int((yes & ~ex).sum()), int((no & ex).sum())
        print(f"  {cells[0]} x {cells[1]}: {int((ca == 1).sum())} yes, {int((ca == 0).sum())} "
              f"undecided, {int((ca == -1).sum())} no; upper domain {100 * yes.mean():.1f} %, "
              f"lower domain {100 * (~no).mean():.1f} %; yes but unsafe {bad_yes}, "
              f"no but safe {bad_no}")  # fmt: skip
        assert bad_yes == 0 and bad_no == 0
        lo, hi = g.cell_boxes(np.arange(g.n_cells))
        worst = exact(np.stack([lo[:, 0], hi[:, 1]], axis=1))  # h low, v high
        best = exact(np.stack([hi[:, 0], lo[:, 1]], axis=1))  # h high, v low
        wy, wn = int((ca == 1).sum() - worst[ca == 1].sum()), int(best[ca == -1].sum())
        print(f"    every cell (corner test): yes cells with an unsafe state {wy}, "
              f"no cells with a safe state {wn}")  # fmt: skip
        assert wy == 0 and wn == 0


def theorem_3():
    print("Thm. 3: eps = alpha eta (eq. (13)); cells won by L_{Sigma_eps} (safe set S) but not")
    print("  by U_Sigma (S widened by eta)")
    for cells in GRIDS:
        g = grid(cells)
        eta = np.array([vs.H_MAX / cells[0], vs.V_MAX / cells[1]])
        eps = precision_from_cells(ALPHA, eta)
        ub = ([vs.U_MIN], [vs.U_MAX])
        wide = ([-eta[0], -np.inf], [np.inf, vs.V_MAX + eta[1]])  # Omega_eta(S), order (-h, v)
        up = SparsePair(model(), g, inputs(), ub).upper().safety(*wide).winning
        le = SparsePair(model(), g, inputs(), ub, inflate=eps).lower().safety(*SAFE).winning
        le = le[: g.n_cells]
        print(f"  {cells[0]} x {cells[1]}: eps = ({eps[0]:.3f}, {eps[1]:.3f}) (paper: "
              f"{'(7, 7)' if cells == (20, 14) else '(0.5, 0.5)'}); L_eps wins {int(le.sum())}, "
              f"U wins {int(up.sum())}, outside: {int((le & ~up).sum())}")  # fmt: skip
        assert not np.any(le & ~up)


def stopped_leader():
    print("Printed leader range d in [0, 15] (erratum 10): yes / undecided / no cells")
    P = np.random.default_rng(1).uniform([0, 0], [vs.H_MAX, vs.V_MAX], (100_000, 2))
    ex = exact(P, d_lo=0.0)
    print(f"  exact maximal safe set: {100 * ex.mean():.1f} %")
    for cells in GRIDS:
        g, _, ca = run(cells, d_lo=0.0)
        no = ca[g.index_of(P)] == -1
        print(f"  {cells[0]} x {cells[1]}: {int((ca == 1).sum())} yes, {int((ca == 0).sum())} "
              f"undecided, {int((ca == -1).sum())} no; lower domain {100 * (~no).mean():.1f} %, "
              f"no but safe {int((no & ex).sum())}")  # fmt: skip


def lazy_pair():
    print("Yes from the lazy algorithm (Ivanova et al. 2022), no from the lower abstraction")
    P = np.random.default_rng(2).uniform([0, 0], [vs.H_MAX + 30, vs.V_MAX], (100_000, 2))
    ex = exact(P)
    for cells in GRIDS:
        g, pair, ca = run(cells)
        answers, lazy, _ = pair.lazy_answers(*SAFE)
        ga = pair.grid_answers(answers)
        at = answers.at(P)
        bad = int(((at == 1) & ~ex).sum() + ((at == -1) & ex).sum())
        st = lazy.stats
        print(f"  {cells[0]} x {cells[1]}: {int((ga == 1).sum())} yes, {int((ga == 0).sum())} "
              f"undecided, {int((ga == -1).sum())} no; same as the sparse pair: "
              f"{np.array_equal(ga, ca)}; f evaluated at {st['pairs_evaluated']} of "
              f"{st['pairs_total']} upper corners; wrong answers (h <= 100 m) {bad}")  # fmt: skip
        assert np.array_equal(ga, ca) and bad == 0


def plot(path="arxiv2026_saoud_figs4_5.png"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    hs, vv = np.linspace(0, vs.H_MAX, 701), np.linspace(0, vs.V_MAX, 301)
    H, V = np.meshgrid(hs, vv, indexing="ij")
    pts = np.stack([H.ravel(), V.ravel()], axis=1)
    ex = exact(pts).reshape(H.shape)
    cmap = ListedColormap(["#f47230", "#e6e6e6", "#257de0"])  # no, undecided, yes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, cells, name in zip(axes, GRIDS, ("Fig. 4", "Fig. 5")):
        g, _, ca = run(cells)
        A = ca[g.index_of(pts)].reshape(H.shape)
        ax.pcolormesh(hs, vv, A.T, cmap=cmap, vmin=-1, vmax=1, shading="auto")
        ax.contour(hs, vv, ex.T.astype(float), levels=[0.5], colors="#191919", linewidths=2)
        ax.set_title(f"{name}: {cells[0]} x {cells[1]} cells, 10 inputs")
        ax.set_xlabel("h (m)")
    axes[0].set_ylabel("v (m/s)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Patch(color="#257de0", label="yes: upper-sparse domain"),
        Patch(color="#e6e6e6", label="undecided"),
        Patch(color="#f47230", label="no: outside lower-sparse domain"),
        Line2D([], [], color="#191919", lw=2, label="exact maximal safe set"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Figs. 4-5 analogue saved to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="save the Figs. 4-5 analogue")
    a = ap.parse_args()
    figs_4_5()
    theorem_3()
    stopped_leader()
    lazy_pair()
    if a.plot:
        plot()


if __name__ == "__main__":
    main()
