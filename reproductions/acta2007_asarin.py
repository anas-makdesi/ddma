"""Reproduce the two examples of Asarin, Dang and Girard (Acta Informatica 2007): reachable sets
of nonlinear systems through a hybridization, for all times.

Source: `asarin2007hybridization`, Sec. 6, Figs. 1 to 3, read on 2026-12-25 in the copy on Thao
Dang's page. Both results are pictures; the source prints no numbers. ddma compares what can be
read from them and checks the claims made in the text.

**Van der Pol oscillator** (Fig. 1): x' = y, y' = y (1 - x^2) - x, triangles of size h = 0.05 with
the bound of Prop. 2. The initial set is only drawn (dotted, around (2, 2)); its equation is in the
authors' HSCC 2003 paper: the disk (x - 2)^2 + (y - 2)^2 <= 0.25. Claim: the reachable set
contains the limit cycle.

**Biquad lowpass filter** (Figs. 2 and 3), highly damped case, h = 0.1. Claim: uC1 stays in
[-2, 2]. Three things are not as printed or not printed:

- eq. (11) has a factor 7 in front. It is the number "(7)" of the same equation in the source it
  was taken from (Dang, Donze and Maler, FMCAD 2004); ddma leaves it out;
- the input voltage U_i is not given; ddma takes U_i = 0;
- the source works with three variables on the manifold given by the algebraic equations. ddma
  solves them for u_o: with theta(s) the solution of u = Vmax tanh((s - u) Ve / Vmax), it is
  u_o = theta(uC2) - d with |d| <= |V(i_o)| <= 1e-6 here, and d becomes an outside input. All
  states with uC1, uC2 in [-0.3, 0.3] are taken, also those whose u_o is outside the source's
  [-0.2, 0.2].

Run: python reproductions/acta2007_asarin.py            (coarse grid of start cells)
     python reproductions/acta2007_asarin.py --full     (finer grid, both shapes of cell)
     python reproductions/acta2007_asarin.py --figure   (--full, and saves the figure)
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box
from ddma.methods.hybridization import MeshHybridization, reachable_cells

# read from the pictures, to about 0.05: the hull of the reachable set
FIG_1 = Box([-2.10, -2.85], [2.76, 2.85])
FIG_3 = Box([-0.40, -0.29], [0.50, 0.35])

# the filter, Sec. 6
K, K1, K2, VE, VMAX, IS = 0.1e11, 0.1e21, 2e4, 1e4, 1.5, 0.5e-2
C1, C2, R1, R2 = 0.5e-8, 2e-8, 1e6, 1e6
D_MAX = 1e-6  # bound on |V(i_o)|, see offset_bound


def van_der_pol(x):
    """The vector field of the oscillator (rows)."""
    return np.stack([x[:, 1], x[:, 1] * (1 - x[:, 0] ** 2) - x[:, 0]], axis=1)


def van_der_pol_hessian(lo, hi):
    """|f2_xx| = 2 |y|, |f2_xy| = 2 |x|, all others 0, bounded on boxes."""
    m = np.maximum(np.abs(lo), np.abs(hi))
    H = np.zeros((len(m), 2, 2, 2))
    H[:, 1, 0, 0] = 2 * m[:, 1]
    H[:, 1, 0, 1] = H[:, 1, 1, 0] = 2 * m[:, 0]
    return H


def disk_cells(X: Box, cells: int, center, radius) -> np.ndarray:
    """The numbers of the grid cells on X that meet a disk."""
    w = (X.hi - X.lo) / cells
    dist = 0.0
    for i in range(2):
        lo = X.lo[i] + w[i] * np.arange(cells)
        d = np.maximum(np.maximum(lo - center[i], center[i] - lo - w[i]), 0) ** 2
        dist = dist + (d[:, None] if i == 0 else d[None, :])
    return np.flatnonzero(dist <= radius**2 * (1 + 1e-12))


def limit_cycle(n: int = 20_000, dt: float = 1e-3) -> np.ndarray:
    """Points of the limit cycle: a simulated run (RK4) after 20 time units."""
    x = np.array([[2.0, 0.0]])
    out = np.empty((n, 2))
    for k in range(-20_000, n):
        a = van_der_pol(x)
        b = van_der_pol(x + dt / 2 * a)
        c = van_der_pol(x + dt / 2 * b)
        d = van_der_pol(x + dt * c)
        x = x + dt / 6 * (a + 2 * b + 2 * c + d)
        if k >= 0:
            out[k] = x[0]
    return out


def theta(s):
    """The solution u of u = Vmax tanh((s - u) Ve / Vmax), i.e. s = u + (Vmax/Ve) atanh(u/Vmax)."""
    u = np.array(s, float)
    for _ in range(20):  # contracts by a factor below 2e-4 per round for |s| <= 1
        u = s - VMAX / VE * np.arctanh(u / VMAX)
    return u


def lowpass(x):
    """(uC1', uC2') with u_o = theta(uC2) and U_i = 0 (rows)."""
    u1, u2 = x[:, 0], x[:, 1]
    uo = theta(u2)
    through = u2 + uo - u1
    return np.stack([through / (C1 * R2), (-u2 - uo) / (C2 * R1) - through / (C2 * R2)], axis=1)


def lowpass_hessian():
    """|theta''| <= (2 / (Ve Vmax^2)) / (1 - 1/Vmax^2)^2 for |u| <= 1, since theta' <= 1."""
    bend = 2 / (VE * VMAX**2) / (1 - 1 / VMAX**2) ** 2
    H = np.zeros((2, 2, 2))
    H[0, 1, 1] = bend / (C1 * R2)
    H[1, 1, 1] = bend * (1 / (C2 * R1) + 1 / (C2 * R2))
    return H


def offset_bound(largest_current: float) -> float:
    """A bound on |V(i)| of eq. (16) for |i| <= largest_current <= I_s / 2. With K1 = K^2,
    V(i) = K i (1 - 2 K I_s / (s+ + s-)), s+- = sqrt(K^2 (i +- I_s)^2 + K2), and
    2 K I_s <= s+ + s- <= 2 K I_s + 4 K2 / (3 K I_s)."""
    assert K1 == K**2 and largest_current <= IS / 2
    return K * largest_current * (4 * K2 / (3 * K * IS)) / (2 * K * IS)


def show(name, R, picture):
    """Print the hull next to the one read from the figure."""
    h = R.hull()
    print(f"  {name}: {int(R.visited.sum())} cells after {R.steps} rounds, "
          f"for all times: {R.closed}, inside the domain: {R.inside}")  # fmt: skip
    for i, v in enumerate(("first", "second")):
        print(f"    {v} variable in [{h.lo[i]:.3f}, {h.hi[i]:.3f}]"
              f" (figure: about [{picture.lo[i]:.2f}, {picture.hi[i]:.2f}])")  # fmt: skip


def oscillator(cells, shapes):
    """Fig. 1. Returns the reachable sets and the limit cycle."""
    print("Van der Pol oscillator, h = 0.05")
    X, out, cycle = Box([-3.5, -3.5], [3.5, 3.5]), {}, limit_cycle()
    for shape in shapes:
        M = MeshHybridization(van_der_pol, X.lo, X.hi, 140, van_der_pol_hessian, shape=shape)
        print(f"  {shape}: {M.n_pieces} in the mesh, precision {M.precision():.4f}")
        R = reachable_cells(M, disk_cells(X, cells, (2, 2), 0.5), cells, period=0.5, step=0.05)
        show(shape, R, FIG_1)
        print(f"    contains the limit cycle: {bool(R.contains(cycle).all())}; "
              f"contains the origin: {bool(R.contains([[0.0, 0.0]])[0])}")  # fmt: skip
        out[shape] = R
    return out, cycle


def filter_circuit(cells):
    """Fig. 3. Returns the reachable set."""
    print("Biquad lowpass filter, h = 0.1")
    # |uC1|, |uC2|, |uo| <= 1, so |uC2'| <= 2/(C2 R1) + 3/(C2 R2)
    current = C2 * (2 / (C2 * R1) + 3 / (C2 * R2))
    assert offset_bound(current) <= D_MAX
    v = D_MAX * np.array([1 / (C1 * R2), 1 / (C2 * R1) + 1 / (C2 * R2)])
    M = MeshHybridization(lowpass, [-1, -1], [1, 1], 20, lowpass_hessian(), v_lo=-v, v_hi=v)
    print(
        f"  simplices: {M.n_pieces} in the mesh, precision {M.precision():.2g} (speeds up to 600)"
    )
    R = reachable_cells(M, Box([-0.3, -0.3], [0.3, 0.3]), cells, period=5e-3, step=5e-4)
    show("simplices", R, FIG_3)
    print(f"    uC1 stays in [-2, 2]: {bool(R.closed and R.inside)}")
    return R


def figure(sets, cycle, circuit, path):
    """Both reachable sets, for comparison with Figs. 1 and 3."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for a, R in zip(ax, (sets["simplices"], circuit)):
        G = R.grid
        shown = np.where(R.visited, 1.0, np.nan).reshape(G.shape)
        a.pcolormesh(G.edges[0], G.edges[1], shown.T, cmap="Blues", vmin=0, vmax=2.5)
    angle = np.linspace(0, 2 * np.pi, 200)
    ax[0].plot(cycle[:7000, 0], cycle[:7000, 1], "k--", lw=1, label="limit cycle (simulated)")
    ax[0].plot(2 + 0.5 * np.cos(angle), 2 + 0.5 * np.sin(angle), "k:", lw=1.2, label="initial set")
    ax[0].set(
        xlim=(-3, 3), ylim=(-3, 3), xlabel="$x$", ylabel="$y$", title="Van der Pol oscillator"
    )
    ax[1].plot([-0.3, 0.3, 0.3, -0.3, -0.3], [-0.3, -0.3, 0.3, 0.3, -0.3], "k:", lw=1.2,
               label="initial set")  # fmt: skip
    ax[1].set(xlim=(-0.7, 0.7), ylim=(-0.7, 0.7), xlabel="$u_{C1}$", ylabel="$u_{C2}$",
              title="Lowpass filter")  # fmt: skip
    for a in ax:
        a.set_aspect("equal")
        a.legend(loc="lower left" if a is ax[1] else "center", fontsize=8, frameon=False)
    fig.savefig(path, dpi=150)


def main(argv=()):
    full = "--full" in argv or "--figure" in argv
    sets, cycle = oscillator(
        280 if full else 70, ("simplices", "boxes") if full else ("simplices",)
    )
    circuit = filter_circuit(100 if full else 40)
    if "--figure" in argv:
        from pathlib import Path

        figure(sets, cycle, circuit, Path(__file__).parents[1] / "docs/figures/acta2007_asarin.png")
    return sets, circuit


if __name__ == "__main__":
    main(sys.argv[1:])
