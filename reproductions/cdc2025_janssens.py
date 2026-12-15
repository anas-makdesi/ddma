"""Janssens, Banse, Calbert, Jungers, CDC 2025 (`janssens2025agile`), Sec. IV-B: time-optimal
path planning in the maze with steps of different length (Table II).

**What the source reports.** The vehicle of Reissig et al. 2017 (model adapted from Astrom
and Murray, Ch. 2.4; bicycle model, inputs
u in [-1, 1]^2, state (x, y, theta) in X = [-0.1, 10.1]^2 x [-pi - 0.4, pi + 0.4]) must
reach a target in the maze from one initial point at the least worst-case time; the running
cost of a step is its duration (c1 = tau). Table II gives the worst-case time of the
controller from the growth-bound abstraction with one duration or with all of them:

    tau = 0.2: infeasible, 0.3: 138.6 s, 0.4: infeasible, 0.5: infeasible,
    {0.2, 0.3, 0.4, 0.5} (the controller picks one per step): 97.2 s.

The source does not give the grid or the input points, and gives the target, the initial point
and the obstacles only graphically (Fig. 3). ddma's choice: the path-planning example of
Dionysos.jl (a toolbox of the same group) as documented (cells of width 0.2 centred on multiples of
0.2, input points on the grid 0.3 Z^2 in U, i.e. {0, +-0.3, +-0.6, +-0.9}^2, initial point
(0.4, 0.4, 0)), the 15 obstacles and the target [9, 9.51] x [0, 0.51] of the SCOTS vehicle
example (``ddma.benchmarks.vehicle_maze``), the exact solution from the cell centre and the
growth bound of Reissig et al. 2017, Thm. VIII.5 (``ddma.methods.symbolic``), cells meeting an
obstacle (closed) removed. Assumed, not printed: the growth bound, the target, the initial
point, and that the cells of the angle are those with centre in X, so the angle is not
periodic (35 cells, [-3.5, 3.5]).

**ddma's version.** For each duration the grid abstraction of the time-tau sampled vehicle
(``build_abstraction``), joined by ``ddma.methods.durations.build_duration_abstraction``
(inputs (u, tau); `janssens2025agile`, Thm. 1; R-0073), costs tau per step
(``ddma.cell_costs`` with ``step=input_durations``), Reissig and Rungger's Algorithm 1
(``ddma.optimal_control``); the number is the abstract value of the cell of the initial point,
a proven upper bound on the time of every closed-loop run (R-0067, R-0068). A closed-loop run
of the concrete vehicle from the initial point checks it. Second grid: the same with the angle
periodic (Reissig et al. 2017, Thm. VIII.7; 35 cells on [-pi, pi]). Last row: the mixed
durations where every step keeps the margin v tau / 2 of its own duration from the obstacles,
so the vehicle also misses them between the chosen instants (R-0074, new; speed bound over
the input points' box [-0.9, 0.9]^2).

Run:  python reproductions/cdc2025_janssens.py
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

import ddma
from ddma.benchmarks import get
from ddma.benchmarks.vehicle_maze import OBSTACLES_2D, flow, obstacles
from ddma.core import Box, input_durations, with_durations
from ddma.methods.durations import build_duration_abstraction, clear_between_instants
from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction

REPORTED = {(0.2,): None, (0.3,): 138.6, (0.4,): None, (0.5,): None, (0.2, 0.3, 0.4, 0.5): 97.2}
LEVELS = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
INPUTS = np.array(list(itertools.product(LEVELS, LEVELS)))
X0 = np.array([0.4, 0.4, 0.0])
TARGET = Box([9.0, 0.0, -np.inf], [9.51, 0.51, np.inf])
GRIDS = {
    "source": (Box([-0.1, -0.1, -3.5], [10.1, 10.1, 3.5]), (51, 51, 35), ()),
    "periodic": (Box([-0.1, -0.1, -np.pi], [10.1, 10.1, np.pi]), (51, 51, 35), (2,)),
}


def lipschitz_matrix(u):
    """L(u) of Reissig et al. 2017, Sec. IX-A: entries (1, 3), (2, 3) equal
    |u1| sqrt(tan(u2)^2 / 4 + 1), all others 0."""
    u = np.asarray(u, float)
    lu = float(abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1))
    return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])


def maker(grid):
    """``make(tau)``: the grid abstraction of the time-tau sampled vehicle."""
    X, cells, periodic = GRIDS[grid]

    def make(tau):
        return build_abstraction(
            lambda x, u, w=None: flow(x, u, tau),
            X,
            INPUTS,
            cells,
            LipschitzGrowthBound(lipschitz_matrix, tau),
            periodic=periodic,
        )

    return make


def obstacle_cells(abst) -> np.ndarray:
    """Cells that meet an obstacle (closed cells: a shared face counts)."""
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    tol = 1e-9  # grid edges such as 1.1 are not exact in floating point
    hit = np.zeros(abst.n_states, bool)
    for a, b, c, d in OBSTACLES_2D:
        hit |= (
            (lo[:, 0] <= b + tol)
            & (hi[:, 0] >= a - tol)
            & (lo[:, 1] <= d + tol)
            & (hi[:, 1] >= c - tol)
        )
    return hit


def solve(abst):
    """Time-optimal controller (cost tau per step) and the bound at the initial point."""
    avoid = obstacle_cells(abst)
    target = abst.cells_inside(TARGET.lo, TARGET.hi) & ~avoid
    costs = ddma.cell_costs(abst, target, avoid, step=input_durations(abst))
    ctrl = ddma.optimal_control(abst, costs, "minimum_time")
    return ctrl, float(ctrl.cost_bound(X0[None])[0])


def closed_loop(abst, ctrl, system):
    """Concrete run from X0 under the controller: (time, steps per duration, hits)."""
    x, t, used, hits = X0.copy(), 0.0, {}, 0
    for _ in range(2000):
        if ctrl.stops_at(x):
            break
        q = int(abst.cell_of(x[None])[0])
        v = abst.U.points[ctrl.policy[q]]
        x = system.step(x, v)
        t += v[-1]
        used[float(v[-1])] = used.get(float(v[-1]), 0) + 1
        hits += int(obstacles().contains(x[None])[0])
    if not ctrl.stops_at(x) or not TARGET.contains(x[None])[0]:
        raise RuntimeError("the closed loop did not reach the target")
    return t, used, hits


def row(grid, T, keep=None):
    abst = build_duration_abstraction(maker(grid), T, keep=keep)
    ctrl, bound = solve(abst)
    return abst, ctrl, bound


def fmt(v):
    return "infeasible" if v is None or not np.isfinite(v) else f"{v:.1f}"


def main():
    car = get("vehicle_patrol_reissig").system
    car = dataclasses.replace(car, input_space=Box([-0.9, -0.9], [0.9, 0.9]))
    print("Janssens et al. 2025, Sec. IV-B, Table II: worst-case time to the target (seconds)")
    for grid in GRIDS:
        print(f"\ngrid '{grid}' ({' x '.join(map(str, GRIDS[grid][1]))} cells)")
        print(
            f"  {'durations':<22}{'reported':>12}{'ddma bound':>13}{'closed loop':>13}  steps used"
        )
        for T, rep in REPORTED.items():
            abst, ctrl, bound = row(grid, T)
            label = "{" + ", ".join(f"{v:g}" for v in sorted(T)) + "}"
            text = f"  {label:<22}{fmt(rep):>12}{fmt(bound):>13}"
            if np.isfinite(bound):
                S = with_durations(car, T, flow=lambda x, u, t, w=None: flow(x, u, t))
                t, used, hits = closed_loop(abst, ctrl, S)
                assert t <= bound + 1e-9 and hits == 0
                steps = ", ".join(f"{k:g}: {n}" for k, n in sorted(used.items()))
                text += f"{fmt(t):>13}  {steps}"
            print(text)
    X = GRIDS["source"][0]
    rule = clear_between_instants(car, X, obstacles())
    T = (0.2, 0.3, 0.4, 0.5)
    abst, ctrl, bound = row("source", T, keep=rule)
    margins = ", ".join(f"{t:g}: {m.margin[0]:.3f}" for t, m in sorted(rule.margins.items()))
    print("\nmixed durations, each step clear of the obstacles between the instants (R-0074)")
    print(f"  margin in x and y per duration: {margins}")
    print(f"  worst-case time: {fmt(bound)}")


if __name__ == "__main__":
    main()
