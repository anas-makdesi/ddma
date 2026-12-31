"""Mazouz, Mathiesen, Laurenti and Lahijanian (Automatica 189, 2026, read as arXiv:2404.16986v3),
Sec. 6.1, and the random walk of Laurenti and Lahijanian (IEEE TAC 2026, read as
arXiv:2310.01802v3), Table I: barrier functions with one value per cell, beside the grid method on
the same cells.

1. x+ = x + noise (standard deviation 0.1) in [-1, 1] from [-0.25, 0.25], ten steps. Table I prints
   for the grid method 0.751 (cells 0.1) and 0.975 (cells 0.02), and 0.9884 for the true chance.
2. x+ = 0.5 x + noise in the plane, without obstacles: 64, 225 and 900 cells of Table 1.
3. The same with the two printed obstacles, on cells whose edges fit the obstacles. The paper prints
   0.494 (900 cells) to 0.938 (24,336 cells). The set-up as printed gives more, already with 532
   cells; simulated runs agree with ddma. The paper's cells are not printed, so its rows are not
   repeated one by one.

Not repeated: the gradient method (its step sizes are not printed), more than 900 cells, run times,
the learned pendulum (network not printed), the unicycle and the two quadrotors (controller gains
not printed), and the rows of the two other kinds of functions.

Run:  python reproductions/automatica2026_mazouz.py
"""

import numpy as np
from common import save

import ddma
from ddma import core
from ddma.methods.piecewise_barriers import find_barrier

ONE = core.FinitePointPartition([[0.0]])
PLANE = core.Box([-1, -0.5], [0.5, 0.5])
FIRST = core.Box([-0.8, -0.2], [-0.6, 0.0])
OBSTACLES = [core.Box([-0.57, 0.28], [-0.53, 0.32]), core.Box([-0.57, -0.17], [-0.53, -0.13])]
STEPS = 10


def model(slope, grid):
    """x+ = slope x + noise with standard deviation 0.1 on the cells of ``grid``."""
    n = len(grid.lo)
    f = core.LinearSystem(slope * np.eye(n), np.zeros((n, 1)), core.Box(grid.lo, grid.hi), ONE.set)
    system = core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[0.1] * n))
    return core.interval_abstraction(system, grid, ONE)


def both(a, safe, inner):
    """``(best V, limit for V, grid lower, grid upper)`` from the cells that touch the inside of
    ``inner``, a slightly smaller set of first states: cells that only share an edge with it do
    not count, as in the papers."""
    v = find_barrier(a, safe, inner, STEPS)
    g = a.abstract.stochastic_transitions().safety_probability(v.safe, STEPS)
    at = core.random_abstraction._masks(a, inner)[1]
    return v.probability(STEPS, inner), 1 - v.limit, g.lower[at].min(), g.upper[at].min()


def shrink(S, by=1e-9):
    return core.Box(S.lo + by, S.hi - by)


def fitted_edges(lo, hi, marks, width):
    """Edges from ``lo`` to ``hi`` through all ``marks``, at most ``width`` apart."""
    at, out = sorted({lo, hi, *marks}), [lo]
    for a, b in zip(at, at[1:]):
        out += list(np.linspace(a, b, int(np.ceil((b - a) / width - 1e-9)) + 1)[1:])
    return out


def obstacle_cells(width):
    """Cells that fit the obstacles and the first states."""
    return ddma.RectangularPartition([
        fitted_edges(-1, 0.5, [-0.8, -0.6, -0.57, -0.53], width),
        fitted_edges(-0.5, 0.5, [-0.2, 0.0, -0.17, -0.13, 0.28, 0.32], width),
    ])  # fmt: skip


def obstacle_mask(grid):
    """The cells outside the obstacles; the last entry is the outside of the grid."""
    middle = np.mean(grid.cell_boxes(np.arange(grid.n_cells)), axis=0)
    hit = np.any([box.contains(middle) for box in OBSTACLES], axis=0)
    return np.append(~hit, False)


def simulate(x0, n=1_000_000, seed=0):
    """Share of runs from ``x0`` that avoid the obstacles and stay in the plane's box."""
    rng, x = np.random.default_rng(seed), np.tile(np.asarray(x0, float), (n, 1))
    ok = np.ones(n, bool)
    for _ in range(STEPS):
        x = 0.5 * x + 0.1 * rng.standard_normal(x.shape)
        ok &= PLANE.contains(x)
        for box in OBSTACLES:
            ok &= ~box.contains(x)
    return ok.mean()


def main():
    out = {}
    print("1. x+ = x + noise, ten steps        best V   grid from below, above")
    interval, first = core.Box([-1], [1]), core.Box([-0.25], [0.25])
    for n in (20, 100):
        r = both(model(1.0, ddma.RectangularPartition.uniform([-1], [1], [n])), interval,
                 shrink(first))  # fmt: skip
        print(f"  {n:4d} cells                        {r[0]:.4f}   {r[2]:.4f}, {r[3]:.4f}")
        out[f"walk {n}"] = [round(x, 4) for x in r]
    print("2. plane without obstacles          best V   grid from below, above   printed")
    for n, printed in ((8, 0.992), (15, 0.998), (30, 0.999)):
        grid = ddma.RectangularPartition.uniform(PLANE.lo, PLANE.hi, [n, n])
        r = both(model(0.5, grid), PLANE, shrink(FIRST))
        print(f"  {n * n:4d} cells                        {r[0]:.4f}   {r[2]:.4f}, {r[3]:.4f}"
              f"           {printed}")  # fmt: skip
        out[f"plane {n * n}"] = [round(x, 4) for x in r]
    print("3. plane with two obstacles         best V   grid from below, above   printed")
    grid = obstacle_cells(0.06)
    r = both(model(0.5, grid), obstacle_mask(grid), shrink(FIRST))
    print(f"  {grid.n_cells:4d} cells                        {r[0]:.4f}   {r[2]:.4f}, {r[3]:.4f}"
          "           at most 0.938")  # fmt: skip
    out["obstacles"] = [round(x, 4) for x in r]
    share = simulate(FIRST.lo)
    print(f"  a million simulated runs from the corner (-0.8, -0.2): {share:.4f} safe")
    out["obstacles simulated"] = round(float(share), 4)
    save("automatica2026_mazouz", {k: v if isinstance(v, float) else [float(x) for x in v]
                                   for k, v in out.items()})  # fmt: skip


if __name__ == "__main__":
    main()
