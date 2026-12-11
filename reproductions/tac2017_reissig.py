"""Reissig, Weber, Rungger, IEEE TAC 62(4) (2017), Section IX-A: transition counts of the
vehicle abstraction (benchmark entry ``vehicle_patrol_reissig``, catalogue C2).

The source builds a canonical abstraction of the vehicle sampled with tau = 0.3: cells with
centres (2/10)[0; 50] x (2/10)[0; 50] x (2 pi/35)[-17; 17] and radius (0.1, 0.1, pi/35), the
angle taken modulo 2 pi (Thm. VIII.7), four unbounded cells {x_j >= 10.1}, {x_j <= -0.1}
(j = 1, 2), the 49 inputs {0, +-0.3, +-0.6, +-0.9}^2, no transitions out of a cell that
meets an obstacle, and the growth bound beta(r, u) = r + r3 L13(u) (tau, tau, 0) with
L13 = |u1| sqrt(tan(u2)^2/4 + 1) (Thm. VIII.5; computed here with
``ddma.methods.symbolic.LipschitzGrowthBound``). It reports

- 37 266 181 transitions with this growth bound, and
- 43 288 873 transitions with the bound sup_u L(u) in place of L(u) (then the control
  problem is unsolvable).

This script recounts both. The successor of (cell, input) is the box centred at the exact
solution from the cell centre (``vehicle_maze.flow``) with radius beta(r, u); its successor
cells are the cells that meet that box. Cells are closed, so a cell that only shares a face
with the box meets it (Def. VIII.3, eq. (24): the test is a nonempty intersection with the
closed cell), and a cell that only shares a face with an obstacle meets the obstacle (the
test x2 cap A1,a != empty of Sec. IX-A; Fig. 6 draws those cells in A2,a). This is the
source's convention ("source" below). For inputs with u1 = 0 or u2 = 0 the successor box has
faces exactly on the grid, so the convention moves the counts; the other three conventions
are printed for comparison only.

Run:  python reproductions/tac2017_reissig.py
"""

import itertools

import numpy as np

from ddma.benchmarks import get
from ddma.benchmarks.vehicle_maze import OBSTACLES_2D, flow
from ddma.methods.symbolic import LipschitzGrowthBound

TAU = 0.3
STEP12, R12 = 0.2, 0.1  # cell width and radius in x1, x2
N12 = 51  # centres 0, 0.2, ..., 10
STEP3, R3 = 2 * np.pi / 35, np.pi / 35
N3 = 35  # centres (2 pi/35) k, k = -17..17
LEVELS = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
INPUTS = np.array(list(itertools.product(LEVELS, LEVELS)))
TOUCH = 1e-9  # tolerance in grid units: +TOUCH counts touching cells, -TOUCH does not


def lipschitz_13(u):
    """L13(u) = L23(u) = |u1 sqrt(tan(u2)^2/4 + 1)| (Sec. IX-A)."""
    return np.abs(u[..., 0] * np.sqrt(np.tan(u[..., 1]) ** 2 / 4 + 1))


def lipschitz_matrix(u):
    """L(u) of Sec. IX-A: entries (1, 3) and (2, 3) equal L13(u), all others 0."""
    lu = float(lipschitz_13(np.asarray(u, float)))
    return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])


def growth_bound(sup_l=False):
    """The growth bound of Thm. VIII.5 (``ddma.methods.symbolic.LipschitzGrowthBound``, W = {0})
    with L(u), or with the constant matrix sup_u L(u) (entrywise over the 49 inputs)."""
    if sup_l:
        return LipschitzGrowthBound(lipschitz_matrix(INPUTS[np.argmax(lipschitz_13(INPUTS))]), TAU)
    return LipschitzGrowthBound(lipschitz_matrix, TAU)


def centres():
    c12 = STEP12 * np.arange(N12)
    c3 = STEP3 * np.arange(-17, 18)
    x1, x2, x3 = np.meshgrid(c12, c12, c3, indexing="ij")
    return np.stack([x1.ravel(), x2.ravel(), x3.ravel()], axis=1)


def obstacle_cells(x, touch):
    """Cells (rows of centres x) that meet an obstacle; ``touch`` > 0 counts shared faces."""
    t = touch * STEP12
    hit = np.zeros(len(x), dtype=bool)
    for a, b, c, d in OBSTACLES_2D:
        hit |= (
            (x[:, 0] - R12 <= b + t)
            & (x[:, 0] + R12 >= a - t)
            & (x[:, 1] - R12 <= d + t)
            & (x[:, 1] + R12 >= c - t)
        )
    return hit


def cells_met_12(lo, hi, touch):
    """Compact cells of one planar axis met by [lo, hi], and unbounded cells met (0-2)."""
    first = np.maximum(np.ceil((lo - R12) / STEP12 - touch), 0)
    last = np.minimum(np.floor((hi + R12) / STEP12 + touch), N12 - 1)
    compact = np.maximum(last - first + 1, 0)  # 0 when the box lies wholly outside
    edge = touch * STEP12
    unbounded = (hi > N12 * STEP12 - R12 - edge).astype(int) + (lo < -R12 + edge).astype(int)
    return compact, unbounded


def cells_met_3(lo, hi, touch):
    """Angle cells met by [lo, hi] modulo 2 pi (at most all 35)."""
    first = np.ceil((lo - R3) / STEP3 - touch)
    last = np.floor((hi + R3) / STEP3 + touch)
    return np.minimum(last - first + 1, N3)


def count(touch_successor, touch_obstacle, sup_l=False):
    """Number of transitions of the abstraction, and the number of cells with transitions."""
    x = centres()
    x = x[~obstacle_cells(x, touch_obstacle)]
    beta = growth_bound(sup_l)
    total = 0
    for u in INPUTS:
        r = beta(np.array([R12, R12, R3]), u)
        y = flow(x, u, TAU)
        n1, o1 = cells_met_12(y[:, 0] - r[0], y[:, 0] + r[0], touch_successor)
        n2, o2 = cells_met_12(y[:, 1] - r[1], y[:, 1] + r[1], touch_successor)
        n3 = cells_met_3(y[:, 2] - r[2], y[:, 2] + r[2], touch_successor)
        total += int((n1 * n2 * n3).sum() + (o1 + o2).sum())
    return total, len(x)


def main():
    entry = get("vehicle_patrol_reissig")
    reported = {False: entry.reported["transitions"], True: entry.reported["transitions_sup_L"]}
    print("Reissig et al. 2017, Sec. IX-A: transitions of the vehicle abstraction")
    print(f"{len(INPUTS)} inputs, {N12} x {N12} x {N3} compact cells + 4 unbounded cells")
    for sup_l in (False, True):
        name = "growth bound with sup_u L(u)" if sup_l else "growth bound with L(u)"
        print(f"\n{name}: reported {reported[sup_l]:,}")
        print(
            "  touching counts for   successors  obstacles   free cells   transitions   vs reported"
        )
        counts = []
        for ts, to in itertools.product((TOUCH, -TOUCH), (TOUCH, -TOUCH)):
            n, cells = count(ts, to, sup_l)
            counts.append(n)
            rel = 100.0 * (n - reported[sup_l]) / reported[sup_l]
            print(
                f"  {'':20}{'yes' if ts > 0 else 'no':>11}{'yes' if to > 0 else 'no':>11}"
                f"{cells:>13,}{n:>14,}{rel:>+13.2f} %"
            )
        rel = 100.0 * (counts[0] - reported[sup_l]) / reported[sup_l]
        print(f"  source's convention (first row): {counts[0]:,} ({rel:+.2f} % of the reported)")


if __name__ == "__main__":
    main()
