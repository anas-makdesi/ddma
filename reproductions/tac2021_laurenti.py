"""Laurenti, Lahijanian, Abate, Cardelli and Kwiatkowska, "Formal and efficient synthesis for
continuous-time linear stochastic hybrid processes", IEEE TAC 66(1), 2021
(``laurenti2021formal``, read in the authors' copy), with ``ddma.methods.switched_diffusion``.

What is regenerated:

- Case Study 1 (Fig. 2a): median and average gap between the bounds, smallest upper bound;
- Case Study 3 (Figs. 2b, 2c): the same with a second mode, and the number of cells;
- Case Study 2 (Fig. 3a): the average gap for 25 pairs of cell width and period, with ``--table``.

The paper prints neither the constant K of its Thm. 3 and Prop. 3 nor how it was computed. K dt has
to bound the root mean square E[(b(s) - b(t))^2]^(1/2). With this value the average gap of Case
Study 1 is 0.59 instead of the printed 0.35. With its square (forgetting the root) it is 0.35. So
the rows "printed formula" below use the square. That is a fit: the closest of the readings tried,
not something the paper says. The constant L is 0, as the paper allows for this system (Case Study
3: also for the second mode, whose matrix is not diagonal, where the paper gives no value).

The last part shows on one coordinate, where the true probability is known, that with this value
the "lower bound" is above the true probability. ddma's bounds (R-0143) are proven, and sharper.

Run:  python reproductions/tac2021_laurenti.py            (about 30 s)
      python reproductions/tac2021_laurenti.py --table    (Case Study 2, 1 to 4 min)
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded

from ddma.core import Box, LinearJumpDiffusion
from ddma.methods.switched_diffusion import (
    DiffusionCells,
    SampledSwitchedDiffusion,
    _Period,
    _rows,
    _sides,
    whitened_grids,
)

F1, F2 = np.diag([-1.0, -0.5]), np.array([[-0.5, 0.1], [0.0, -1.0]])
PERIODS = (0.05, 0.10, 0.15, 0.20, 0.25)
#: Fig. 3a: the averages (black stars), read from the figure to about 0.01
FIG_3A = {
    0.20: (0.23, 0.21, 0.23, 0.26, 0.29),
    0.32: (0.39, 0.27, 0.29, 0.32, 0.36),
    0.40: (0.53, 0.32, 0.33, 0.36, 0.39),
    0.50: (0.72, 0.37, 0.36, 0.39, 0.42),
    0.64: (0.92, 0.47, 0.42, 0.43, 0.47),
}


def diffusion(F):
    F = np.atleast_2d(F)
    n = len(F)
    return LinearJumpDiffusion(
        A=F, G=np.eye(n), input_space=Box([], []), state_space=Box([-np.inf] * n, [np.inf] * n)
    )


def printed_formula(periods, dt, root):
    """The lower bounds of Thm. 3 and Prop. 3 as printed, with L = 0 and K dt the largest root mean
    square increment of the bridge (``root``) or its square. For the systems here the largest
    increment and the largest standard deviation of the bridge are equal up to 1 %."""
    m = periods[0].n
    var, free = dt / 4, max(p.var_free.max() for p in periods)
    K = np.sqrt(var) if root else var
    dudley = 12 * quad(lambda z: np.sqrt(np.log(2 * K / z + 1)), 0, K / 2)[0]
    dudley_unsafe = 12 * quad(lambda z: np.sqrt(np.log(K / (2 * z) + 1)), 0, K / 2)[0]

    def bound(eta, xi):
        e = np.maximum(eta, 0.0)
        return np.where(eta > 0, np.maximum(1 - 2 * m * np.exp(-(e**2) / (2 * xi)), 0.0), 0.0)

    def stay(a, lo, hi, end_lo, end_hi, i, j):
        p = periods[a]
        P, M = np.maximum(p.h, 0.0).T, np.minimum(p.h, 0.0).T
        start, end = ((p.l - (y @ P + x @ M)).min(axis=1) for x, y in ((lo, hi), (end_lo, end_hi)))
        eps = np.maximum(np.maximum(start[i], end[j]), 0.0)
        return bound(eps / m - dudley, var), bound(np.maximum(start, 0.0) - dudley_unsafe, free)

    return stay


def solve(modes, half, dt, width, bound, tau=1.0, min_width=None):
    """``(lower, upper, cells, grids, periods)`` with ``bound`` "ddma", "root" or "square"."""
    n = np.atleast_2d(modes[0]).shape[0]
    system = SampledSwitchedDiffusion(
        [diffusion(F) for F in modes], Box([-half] * n, [half] * n), dt
    )
    grids = tuple(whitened_grids(system, width, min_width=min_width))
    periods = [_Period(m, system.safe_set, dt, 16) for m in system.modes]
    cells = DiffusionCells(grids, tuple(p.T for p in periods), system.safe_set)
    stay = None if bound == "ddma" else printed_formula(periods, dt, bound == "root")
    model = _rows(periods, grids, cells, 256, stay)
    safe = np.arange(cells.n_states) != cells.unsafe
    result = model.safety_probability(safe, round(tau / dt))
    return result.lower, result.upper, cells, grids, periods


def survival(f, b, T, n=4000, steps=2000):
    """P(|x(t)| <= b on [0, T]) for dx = f x dt + dw, by finite differences."""
    x = np.linspace(-b, b, n + 1)
    h, dt = x[1] - x[0], T / steps
    dn, up, di = 0.5 / h**2 - f * x / (2 * h), 0.5 / h**2 + f * x / (2 * h), -1.0 / h**2
    u = np.ones(n + 1)
    u[[0, -1]] = 0
    for k in range(steps):
        th = 1.0 if k < 10 else 0.5
        r = u.copy()
        r[1:-1] += (1 - th) * dt * (dn[1:-1] * u[:-2] + di * u[1:-1] + up[1:-1] * u[2:])
        r[[0, -1]] = 0
        band = np.zeros((3, n + 1))
        band[1] = 1
        band[1, 1:-1] -= th * dt * di
        band[0, 2:], band[2, :-2] = -th * dt * up[1:-1], -th * dt * dn[1:-1]
        u = solve_banded((1, 1), band, r)
    return x, u


def names():
    return (("printed formula", "square"), ("  with the root", "root"), ("ddma", "ddma"))


def one_mode():
    print("Case Study 1: one mode, cells 0.5, period 0.1, 10 steps")
    print("  printed:          median 0.08, average 0.35, upper bounds >= 0.97, 1025 states")
    truth = [survival(f, 8.0, 1.0) for f in (-1.0, -0.5)]
    for name, bound in names():
        low, up, cells, grids, periods = solve([F1], 8.0, 0.1, 0.5, bound)
        gap = (up - low)[:-1]
        print(f"  {name:17s} median {np.median(gap):.2f}, average {gap.mean():.2f}, "
              f"upper bounds >= {up[:-1].min():.3f}, {cells.n_states} states")  # fmt: skip
        # the true probability is a product; over a cell it is smallest at a corner
        lo, hi = grids[0].cell_boxes(np.arange(grids[0].n_cells))
        size = np.diag(periods[0].T)
        least = np.prod([
            np.minimum(np.interp(lo[:, i] / size[i], *t), np.interp(hi[:, i] / size[i], *t))
            for i, t in enumerate(truth)
        ], axis=0)  # fmt: skip
        over = low[:-1] - least
        print(f"    largest lower bound minus true probability: {over.max():+.3f} "
              f"({np.sum(over > 1e-3)} cells above)")  # fmt: skip
        if over.max() > 1e-3:
            q = over.argmax()
            corner = np.maximum(np.abs(lo[q]), np.abs(hi[q])) / size
            print(f"    cell with outer corner {np.round(corner, 2)}: claimed {low[q]:.3f}, "
                  f"true {least[q]:.3f}")  # fmt: skip


def two_modes():
    print("Case Study 3: two modes, cells 0.5, across the border down to 0.1")
    print("  printed:          first grid: median 0.01, average 0.28; upper bounds >= 0.93;"
          " cells 1024 and 1922")  # fmt: skip
    for name, bound in names()[::2]:
        low, up, cells, grids, periods = solve([F1, F2], 8.0, 0.1, 0.5, bound, min_width=0.1)
        n = grids[0].n_cells
        inside, meets = _sides(periods[1], *grids[1].cell_boxes(np.arange(grids[1].n_cells)))
        gap = (up - low)[:n]
        least = min(up[:n].min(), up[n:-1][inside].min())
        print(f"  {name:17s} first grid: median {np.median(gap):.3f}, average {gap.mean():.2f}; "
              f"upper bounds >= {least:.2f}; cells {n} and {inside.sum()} inside, "
              f"{meets.sum() - inside.sum()} across the border")  # fmt: skip


def average_gap(case):
    dt, width, bound = case
    low, up = solve([F1], 8.0, dt, width, bound)[:2]
    return (up - low)[:-1].mean()


def table():
    print("Case Study 2: average gap between the bounds, periods 0.05, 0.10, 0.15, 0.20, 0.25")
    cases = [(dt, w, bound) for w in FIG_3A for _, bound in names()[::2] for dt in PERIODS]
    with ProcessPoolExecutor() as pool:
        gaps = dict(zip(cases, pool.map(average_gap, cases)))
    worst = 0.0
    for width, printed in FIG_3A.items():
        rows = {name: [gaps[dt, width, b] for dt in PERIODS] for name, b in names()[::2]}
        worst = max(worst, np.abs(np.subtract(rows["printed formula"], printed)).max())
        for name, v in (("Fig. 3a", printed), *rows.items()):
            print(f"  cells {width:.2f}  {name:16s}", *(f"{x:.2f}" for x in v))
    print(f"  largest difference between the figure and the printed formula: {worst:.2f}")


def one_coordinate():
    print("One coordinate: dx = -0.5 x dt + dw in [-2, 2], period 0.1, 10 steps, cells 0.1")
    x, u = survival(-0.5, 2.0, 1.0)
    for name, bound in names():
        low, up, _, grids, periods = solve([[[-0.5]]], 2.0, 0.1, 0.1, bound)
        lo, hi = (v[:, 0] / periods[0].T[0, 0] for v in grids[0].cell_boxes(np.arange(40)))
        a, b = np.interp(lo, x, u), np.interp(hi, x, u)
        over = (low[:-1] - np.minimum(a, b)).max()
        under = (np.maximum(a, b) - up[:-1]).max()
        print(f"  {name:17s} largest lower bound minus true probability: {over:+.3f}; "
              f"true minus upper bound: {under:+.3f}; at 0: {low[20]:.2f}")  # fmt: skip
    print(f"  true probability from 0: {u.max():.3f}")


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        table()
    else:
        one_mode()
        two_modes()
        one_coordinate()
