"""Ivanova, Saoud, Girard: lazy controller synthesis for monotone transition systems and
directed safety specifications (Automatica 135, 2022, 109993), with ``ddma.methods.lazy_monotone``.

Example of Sec. 8.2.1: adaptive cruise control, follower force u in [F_min, F_max] =
[-0.3 m g, 0.2 m g], leader force a in the same range as the disturbance, leader speed in
[0, 30] m/s, safety v <= 30 m/s and d >= 10 m. Model: eqs. (5)-(8) with the parameters of
Table 1 in the monotone coordinates x = (z, h, v) = (-w, -d, v); this is the ddma entry
``acc_force_ifac`` (same equations and parameters), sampled with tau = 0.8 s by an Euler
step with the velocities clipped to their ranges (the source does not say how it samples).

The source gives no state grid box. ddma uses z in [-30, 0], h in [-100, -10] (successors
below -100, i.e. d > 100 m, are projected onto the grid: ddma's choice, see the method
page) and v in [-dv, 30] with an edge at v = 0 (dv = 30 / (n - 1)), so that a stopped
follower sits in a cell whose upper corner is v = 0. Input points: u_l = F_min + l (F_max
- F_min) / (n_u - 1). Cells contain their upper face (ddma's rule for this method).

Hardware-free claims checked here (the source's numbers are MATLAB run times and controller
sizes in KB, Tables 2-5):
- lazy and classical synthesis give the same maximal safety controller (Thms. 2-5);
- the lazy algorithms evaluate a small share of the transitions, falling with n_x and n_u
  (the source's speed-up grows with both, Tables 2 and 4);
- the compact controller (one maximal input per state, Sec. 5.2.3) is smaller than the
  look-up table by a factor growing with n_u (Tables 3 and 5).
Also shown: with ddma's usual cell rule (cells closed at the lower face), or with a grid
that starts at v = 0, nothing is certified.

Run:  python reproductions/automatica2022_ivanova.py [--plot]
"""

import argparse

import numpy as np

import ddma.methods.lazy_monotone as lm
from ddma import RectangularPartition
from ddma.benchmarks import acc_force_ifac as acc

SAFE_LO, SAFE_HI = [-np.inf] * 3, [np.inf, -10.0, 30.0]

# Tables 2-5 of the source: (nx, nu) -> (T_cl^s / T_lm, M_cl / M_lm)
PAPER = {
    (15, 10): (15.52, 18.93),
    (31, 10): (23.19, 20.32),
    (63, 10): (30.85, 21.22),
    (31, 20): (41.08, 26.64),
    (31, 40): (66.67, 39.29),
}


def grid(n, v_from_zero=False):
    """The state grid with n cells per axis (edge at v = 0 with one cell below it)."""
    dv = 30.0 / (n - 1)
    v = np.linspace(0.0, 30.0, n + 1) if v_from_zero else np.r_[-dv, np.linspace(0.0, 30.0, n)]
    return RectangularPartition(
        [np.linspace(-30.0, 0.0, n + 1), np.linspace(-100.0, -10.0, n + 1), v]
    )


def solver(n, nu, v_from_zero=False):
    model = lm.MonotoneCornerModel(
        acc.dynamics, 3, 1, w_lower=[acc.F_MAX], w_upper=[acc.F_MIN],
        origin="acc_force_ifac: Euler step nondecreasing in (z, h, v) and u, z nonincreasing "
        "in the leader force",
    )  # fmt: skip
    U = np.linspace(acc.F_MIN, acc.F_MAX, nu)[:, None]
    return lm.LazyMonotoneSafety(model, grid(n, v_from_zero), U, SAFE_LO, SAFE_HI)


def table():
    print("Sec. 8.2.1, lower-closed specification (v <= 30, d >= 10), Tables 2-5")
    print(" nx  nu  domain    pairs lazy / all    share  all/lazy  (source T_cl^s/T_lm)"
          "  lookup / compact  ratio  (source M_cl/M_lm)  same as classical")  # fmt: skip
    for (n, nu), (t_paper, m_paper) in PAPER.items():
        r = solver(n, nu).solve()
        Z, allowed, st = solver(n, nu).classical()
        same = np.array_equal(Z, r.domain) and np.array_equal(allowed, r.allowed)
        ev, tot = r.stats["pairs_evaluated"], r.stats["pairs_total"]
        lk, cp = r.stats["lookup_entries"], r.stats["compact_entries"]
        print(f"{n:3d} {nu:3d}  {100 * r.winning_fraction():5.1f} %  {ev:8d} / {tot:8d}  "
              f"{100 * ev / tot:5.2f} %  {tot / ev:7.2f}   ({t_paper:6.2f})            "
              f"{lk:8d} / {cp:7d}  {lk / cp:5.2f}  ({m_paper:6.2f})           {same}")  # fmt: skip
        assert same
    print("  share: transitions the lazy algorithms evaluate; compact: one maximal input per")
    print("  state of the domain (the input order is total, Prop. 3 (iii)). The source's")
    print("  ratios are MATLAB run times and sizes in KB (all states stored), not counts.")


def cell_rule():
    print("Cell rule and grid (15 cells per axis, 10 inputs): domain share")

    class LowerFace(lm.LazyMonotoneSafety):
        def _flat_cells(self, y):
            idx = np.empty(y.shape, dtype=np.intp)
            for i, e in enumerate(self.X.edges):
                idx[:, i] = np.clip(np.searchsorted(e, y[:, i], "right") - 1, 0, e.size - 2)
            return np.ravel_multi_index(tuple(idx.T), self.shape)

    rules = (
        ("upper face (ddma's rule here)", lm.LazyMonotoneSafety),
        ("lower face (ddma's usual rule)", LowerFace),
    )
    for name, cls in rules:
        for vz in (False, True):
            s = solver(15, 10, vz)
            s.__class__ = cls
            frac = s.solve(controller="domain").winning_fraction()
            start = "0  " if vz else "-dv"
            print(f"  cells closed at the {name:31s} grid v from {start}: {100 * frac:5.1f} %")


def plot(path="automatica2022_ivanova_fig8.png"):
    import matplotlib.pyplot as plt

    s = solver(31, 50)
    r = s.solve()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    hs = np.linspace(-100, -10, 181)
    vs = np.linspace(0, 30, 121)
    H, V = np.meshgrid(hs, vs, indexing="ij")
    for ax, w in zip(axes, (5.0, 15.0, 25.0)):
        pts = np.stack([np.full(H.size, -w), H.ravel(), V.ravel()], axis=1)
        q = s.cell_of(pts)
        umax = np.full(H.size, np.nan)
        for k in np.flatnonzero(r.domain[q]):
            umax[k] = s.inputs[r.compact[q[k]][-1], 0]
        im = ax.pcolormesh(
            -hs, vs, umax.reshape(H.shape).T, shading="auto", vmin=acc.F_MIN, vmax=acc.F_MAX
        )
        ax.set_title(f"leader speed w = {w:g} m/s")
        ax.set_xlabel("distance d (m)")
    axes[0].set_ylabel("follower speed v (m/s)")
    fig.colorbar(im, ax=axes, label="largest safe force (N)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Fig. 8 analogue (largest safe input, n_x = 31, n_u = 50) saved to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="save the Fig. 8 analogue")
    a = ap.parse_args()
    table()
    cell_rule()
    if a.plot:
        plot()


if __name__ == "__main__":
    main()
