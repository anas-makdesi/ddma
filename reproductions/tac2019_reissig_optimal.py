"""Reissig and Rungger, IEEE TAC 64(6) (2019), Sec. VIII-A: the chaotic minimum-time problem
(``reissig2019symbolic``, Fig. 4).

The logistic map x+ = 4 x (1 - x) on [0, 1] (one input), target D = [0.415, 0.69], no
obstacles, running cost 1 per step, terminal cost 0 on D: V(x) is the number of steps the
orbit of x needs to enter D. The source abstracts it with the cover by the N + 1 cells
(i/N + [-1/(2N), 1/(2N)]) cut to [0, 1], i = 0..N, of conservatism 1/N, for N = 40, 60, 85,
400, and shows in Fig. 4 that the abstract values V_N are upper bounds on V whose
hypographs approach the hypograph of V. It reports no numbers.

This script builds the same covers (exact interval images of the cells), solves the
abstract problems with the source's Algorithm 1 (``ddma.optimal_control``) and computes V
exactly through its sublevel sets {V <= k} = D u f^{-1}(D) u ... u f^{-k}(D) (the source
notes that V can be computed exactly this way). It checks on a fine grid of [0, 1] that
V_N >= V (Thm. VI.4) and prints how much of [0, 1] gets a finite bound and where V_N = V.
The figure (docs/figures/tac2019_reissig_logistic.png) redraws Fig. 4.

Run:  python reproductions/tac2019_reissig_optimal.py
"""

import sys
from pathlib import Path

import numpy as np

import ddma
from ddma import RectangularPartition
from ddma.core import Box
from ddma.methods.symbolic import build_box_abstraction

D = (0.415, 0.69)
NS = (40, 60, 85, 400)
K_MAX = 14  # sublevel sets of V computed exactly up to this many steps
GRID = np.linspace(0.0, 1.0, 20_001)


def f(x):
    """The logistic map."""
    return 4 * x * (1 - x)


def box_image(lo, hi, u):
    """Exact image of a cell [lo, hi] (f is increasing on [0, 1/2], decreasing after)."""
    a, b = f(lo), f(hi)
    yhi = np.where((lo <= 0.5) & (hi >= 0.5), 1.0, np.maximum(a, b))
    return np.minimum(a, b), yhi


def preimage(a, b):
    """f^{-1}([a, b]) in [0, 1] for 0 <= a <= b <= 1: two intervals (one if they touch)."""
    ra, rb = np.sqrt(1 - a), np.sqrt(1 - b)
    return [((1 - ra) / 2, (1 - rb) / 2), ((1 + rb) / 2, (1 + ra) / 2)]


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def exact_value(x):
    """V(x) = least k with f^k(x) in D, through the sublevel sets (inf beyond K_MAX)."""
    V = np.full(x.shape, np.inf)
    level = [D]
    for k in range(K_MAX + 1):
        for a, b in level:
            V[(x >= a) & (x <= b) & ~np.isfinite(V)] = k
        level = merge([iv for a, b in level for iv in preimage(a, b)])
    return V


def abstract_value(N):
    """Cover of the source (N + 1 cells), Algorithm 1; returns (abstraction, controller)."""
    edges = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    A = build_box_abstraction(
        box_image,
        Box([0.0], [1.0]),
        np.zeros((1, 1)),
        RectangularPartition([edges]),
        assume_invariant=True,
    )
    lo, hi = A.X.cell_boxes(np.arange(A.n_states))
    target = (lo[:, 0] >= D[0]) & (hi[:, 0] <= D[1])
    C = ddma.optimal_control(A, ddma.cell_costs(A, target, step=1.0), "minimum_time")
    return A, C


def main(plot=True):
    V = exact_value(GRID)
    print("Sec. VIII-A logistic map, target [0.415, 0.69], cost 1 per step")
    print(
        f"  exact V: finite on {np.isfinite(V).mean():.4f} of [0, 1] "
        f"(steps <= {K_MAX}), largest value {int(V[np.isfinite(V)].max())}"
    )
    curves = {}
    for N in NS:
        A, C = abstract_value(N)
        VN = C.cost_bound(GRID[:, None])
        curves[N] = VN
        fin = np.isfinite(VN)
        below = int(np.sum(VN < V))
        equal = np.mean(VN[np.isfinite(V)] == V[np.isfinite(V)])
        print(
            f"  N = {N:3d}: {A.n_states} cells, finite bound on {fin.mean():.4f} of [0, 1], "
            f"largest bound {int(VN[fin].max())}, points with V_N < V: {below}, "
            f"V_N = V on {equal:.4f} of the points with finite V"
        )
        assert below == 0, "the abstract value must bound V from above (Thm. VI.4)"
    if plot:
        _plot(V, curves)


def _plot(V, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(NS), figsize=(12, 3), sharey=True)
    top = K_MAX + 1
    for ax, N in zip(axes, NS):
        ax.plot(GRID, np.minimum(curves[N], top), color="#2a6f97", lw=1, label="$V_N$ (bound)")
        ax.plot(GRID, np.minimum(V, top), color="k", lw=0.8, label="$V$ (exact)")
        ax.set(title=f"N = {N}", xlabel="x", xlim=(0, 1), ylim=(0, top + 0.5))
    axes[0].set_ylabel("steps to D (top = no bound)")
    axes[0].legend(frameon=False, fontsize=7, loc="center", bbox_to_anchor=(0.56, 0.6))
    fig.suptitle(
        "Logistic map, minimum time to [0.415, 0.69] (Reissig and Rungger 2019, Fig. 4)",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "tac2019_reissig_logistic.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out.name}")


if __name__ == "__main__":
    main(plot="--no-plot" not in sys.argv)
