"""Reproduce the example of Girard and Martin (IEEE TAC 2012): a pendulum on a cart is swung up
and kept upright by a controller that changes when the state reaches a cell border.

Source: `girard2012synthesis`, Sec. 6, Table 1 and Fig. 1, read in arXiv:1103.2612v3 on
2026-12-25. State: angle from the hanging position and angular velocity,

    x1' = x2,   x2' = -sin x1 - u cos x1,   |u| <= alpha,   X = [0, 2 pi] x [-pi, pi],

with x1 = 0 and x1 = 2 pi the same state. X is cut into (2N)^2 squares of side pi/N and each
square into two triangles along a diagonal that the algorithm picks. The target is a hexagon
around the upright position (pi, 0); the question is whether the controller's domain contains the
hanging position (0, 0).

**Two choices for B_p.** The source prints B_p as the mean of g over the vertices. ddma gets two
of the twelve answers wrong with it and all twelve with the middle between the smallest and the
largest value, which the method allows as well. Both are printed.

Not compared: the run times of Table 1 (Pentium 4, Matlab), and the inputs and the trajectory of
Fig. 1 point by point (the choice among several valid inputs and diagonals is not given).

Run: python reproductions/tac2012_girard.py            (N = 10 and 20)
     python reproductions/tac2012_girard.py --full     (the whole table)
     python reproductions/tac2012_girard.py --figure   (also saves docs/figures/tac2012_girard.png)
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box, ContinuousTimeSystem
from ddma.core.geometry.polytope import Polytope
from ddma.methods.simplex_control import grid_triangulation, synthesize

TABLE_1 = {  # (alpha, N): whether (0, 0) is in the domain
    (2, 10): False, (2, 20): True, (2, 30): True, (2, 40): True,
    (3, 10): False, (3, 20): True, (3, 30): True, (3, 40): True,
    (4, 10): True, (4, 20): True, (4, 30): True, (4, 40): True,
}  # fmt: skip


def pendulum(alpha: float) -> ContinuousTimeSystem:
    """The pendulum on a cart with inputs in [-alpha, alpha]."""

    def field(X, U, W=None):
        return np.stack([X[:, 1], -np.sin(X[:, 0]) - U[:, 0] * np.cos(X[:, 0])], axis=1)

    return ContinuousTimeSystem(
        vector_field=field,
        state_space=Box([0, -np.pi], [2 * np.pi, np.pi]),
        input_space=Box([-alpha], [alpha]),
        name="pendulum on a cart",
    )


def error_bounds(V, A, B, a, U_vertices):
    """The exact W_p of Sec. 3 for the pendulum, as (lo, hi).

    The error of the second component is e(x1, u) = -sin x1 - u cos x1 - A21 x1 - B2 u - a2 (the
    triangles have two sides along the axes, so A22 = 0 up to rounding). It is affine in u, so
    its extremes have u = -alpha or alpha; for fixed u they are at the ends of the triangle's
    range of x1 or where the derivative u sin x1 - cos x1 - A21 vanishes."""
    left, right = V[:, 0].min(), V[:, 0].max()
    values = []
    for u in U_vertices[:, 0]:
        x = [left, right]
        R, phase = np.hypot(1, u), np.arctan2(1, u)  # u sin x - cos x = R sin(x - phase)
        if abs(A[1, 0]) <= R:
            root = np.arcsin(A[1, 0] / R)
            for r in (root, np.pi - root):
                k = np.arange(np.floor((left - r - phase) / (2 * np.pi)),
                              np.ceil((right - r - phase) / (2 * np.pi)) + 1)  # fmt: skip
                x += [z for z in r + phase + 2 * np.pi * k if left < z < right]
        x = np.array(x)
        values.append(-np.sin(x) - u * np.cos(x) - A[1, 0] * x - B[1, 0] * u - a[1])
    values = np.concatenate(values)
    return np.array([0.0, values.min()]), np.array([0.0, values.max()])


def target(N: int) -> Polytope:
    """The hexagon X_T."""
    d = np.pi / N
    H = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]]
    return Polytope(H, [np.pi + d, d - np.pi, d, d, np.pi + d, d - np.pi])


def controller(N: int, alpha: float, input_matrix: str = "midrange"):
    """Algorithm 5.4 for the pendulum."""
    # multiples of pi/N with exact zeros on the axis x2 = 0
    x1, x2 = np.arange(2 * N + 1) * np.pi / N, np.arange(-N, N + 1) * np.pi / N
    T = grid_triangulation([x1, x2], periodic=(0,), free=True)
    return synthesize(pendulum(alpha), T, target(N), error_bounds, input_matrix)


def figure(C, t, x, path):
    """Fig. 1 of the source: the inputs as gray levels, the cells and the trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = C.triangulation
    used = np.flatnonzero(C.level >= 0)
    # one colour per triangle: the mean of the inputs at its vertices
    at = [C.target_inputs[T.simplices[s]] if C.level[s] == 0 else C.inputs[s] for s in used]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    p = ax.tripcolor(T.points[:, 0], T.points[:, 1], T.simplices[used],
                     facecolors=np.array([float(u.mean()) for u in at]), cmap="gray",
                     vmin=-8, vmax=4, edgecolors="k", linewidth=0.3)  # fmt: skip
    cut = np.flatnonzero(np.abs(np.diff(x[:, 0])) > np.pi) + 1
    for piece in np.split(x, cut):
        ax.plot(piece[:, 0], piece[:, 1], color="tab:blue", lw=2)
    ax.plot(*x[0], "o", color="tab:blue")
    ax.set(xlabel="$x_1$ (angle)", ylabel="$x_2$ (angular velocity)", xlim=(0, 2 * np.pi),
           ylim=(-np.pi, np.pi))  # fmt: skip
    bar = fig.colorbar(p, ax=ax, label="input $u$ (mean over the triangle)")
    bar.ax.set_ylim(-4, 4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=()):
    """Table 1 and the trajectory of Fig. 1."""
    sizes = (10, 20, 30, 40) if "--full" in argv else (10, 20)
    print("Table 1: is (0, 0) in the domain? (triangles in the domain)")
    kept = None
    for how in ("midrange", "mean"):
        print(f"B_p = {how}" + (" (as printed in the source)" if how == "mean" else ""))
        right = 0
        for alpha in (2, 3, 4):
            row = []
            for N in sizes:
                C = controller(N, alpha, how)
                yes = bool(C.contains([[0.0, 0.0]])[0])
                right += yes == TABLE_1[alpha, N]
                mark = "" if yes == TABLE_1[alpha, N] else " DIFFERS"
                row.append(f"N={N} {'Yes' if yes else 'No'} ({int((C.level >= 0).sum())}){mark}")
                if (N, alpha, how) == (10, 4, "midrange"):
                    kept = C
            print(f"  U = [-{alpha}, {alpha}]: " + ", ".join(row))
        print(f"  equal to the source: {right} of {3 * len(sizes)}")
    t, x, cells = kept.simulate([0.0, 0.0], t_end=60.0)
    arrive = next(i for i, z in enumerate(x) if kept.target.contains(z, tol=1e-9))
    turns = np.where(np.diff(x[:, 0]) > np.pi, -1, 0) + np.where(np.diff(x[:, 0]) < -np.pi, 1, 0)
    angle = x[:, 0] + 2 * np.pi * np.concatenate([[0], np.cumsum(turns)])
    print("Fig. 1: alpha = 4, N = 10, from (0, 0)")
    back = angle[: arrive + 1].min()
    print(f"  swings to {angle.max():.2f} rad, then to {back:.2f} rad")
    print(f"  in the target after {t[arrive]:.1f} time units and {len(cells) - 1} borders")
    stays = all(kept.target.contains(x[arrive:], tol=1e-6))
    print(f"  still in the target up to t = {t[-1]:.0f}: {stays}")
    print(f"  guarantee: {kept.guarantee.status}")
    if "--figure" in argv:
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "docs" / "figures" / "tac2012_girard.png"
        figure(kept, t, x, path)
        print(f"  figure saved: {path.name}")


if __name__ == "__main__":
    main(sys.argv[1:])
