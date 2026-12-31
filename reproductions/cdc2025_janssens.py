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

**Sec. IV-A, Table I (pendulum, ``--pendulum``).** The frictionless pendulum
(``ddma.benchmarks.pendulum_janssens``) is swung from I1 to the upright target F1 at the least
worst-case effort, cost u^2 tau + eps per step:

    tau = 0.1: infeasible, 0.15: 81.47, 0.2, 0.25, 0.3: infeasible,
    {0.1, 0.15, 0.2, 0.25, 0.3} "with a coarser input space discretization": 65.70.

The source prints neither the rod length, the speed range, the grid, the input points nor eps.
They are in the authors' own script (Dionysos.jl, branch ``aj/memoire_update``, commit 5790e93,
``utils/Single pendulum nowrapper.jl``, read 2026-12-18): l = 1, cells of width 0.1 centred on
0.1 Z^2, input points on (0.3 m) Z with m the number of durations (so 41 inputs for one
duration and 9 for five: the same number of pairs (u, tau), Sec. IV of the source), cost
u^2 tau (eps = 0), growth bound with the matrix ``SMatrix{2, 2}(0, 1, g/l, 0)``. The speed
range |omega| <= 6 and the cells inside X (93 x 119) are read off the drawing commands of the
source's Fig. 2, which match the script's lattice. The script's own pendulum problem is not
Table I's (its defaults: U = [-3, 3], |omega| <= 10, target pi +- 30 deg, durations 0.1 to 0.5),
so X, U, F1 and the durations are the paper's; |omega| <= 6 rests on the figure alone (119 rows
of cells fit any bound in [5.95, 6.05)). The worst case is the largest value over the cells
meeting I1 (cell centres by Runge-Kutta, 20 steps per duration; the growth bound does not cover
its error, so the guarantee is conditional).

Julia's ``SMatrix`` is filled column by column, so the script's matrix is ((0, g/l), (1, 0)),
the transpose of the Lipschitz matrix ((0, 1), (g/l, 0)) of Thm. VIII.5 (Dionysos.jl fixed
this in its pendulum problem on 2026-08-10, PR 601: "transposing them here silently
under-bounds the velocity radius"). With the authors' matrix ddma gets Table I exactly; with
the sound matrix every single duration is feasible and mixing gains little. The script also
counts sampled successors that leave the authors' growth-bound box (the bound is not sound)
and runs the sound controller from the centre and corners of I1.

Run:  python reproductions/cdc2025_janssens.py              (Table II, about 4 min)
      python reproductions/cdc2025_janssens.py --pendulum   (Table I, about 20 s)
"""

from __future__ import annotations

import dataclasses
import itertools
import sys

import numpy as np

import ddma
from ddma.benchmarks import get
from ddma.benchmarks import pendulum_janssens as pj
from ddma.benchmarks.vehicle_maze import OBSTACLES_2D, flow, obstacles
from ddma.core import Box, input_durations, with_durations
from ddma.core.system.statespace import rk4_step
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


# ------------------------------------------------------------------ Sec. IV-A, Table I
P_REPORTED = {(0.1,): None, (0.15,): 81.47, (0.2,): None, (0.25,): None, (0.3,): None}
P_MIXED = (0.1, 0.15, 0.2, 0.25, 0.3)
P_MIXED_REPORTED = 65.70
#: the authors' grid: cells of width 0.1 centred on 0.1 Z^2 that lie inside X (93 x 119)
P_X = Box([-3.05, -5.95], [6.25, 5.95])
P_CELLS = (93, 119)
P_SUBSTEPS = 20
P_MATRICES = {
    # Julia SMatrix{2, 2}(0, 1, g/l, 0) is column-major: ((0, g/l), (1, 0))
    "authors": pj.lipschitz_matrix().T,
    "sound": pj.lipschitz_matrix(),
}


def pendulum_rhs(x, u, w=None):
    return pj.vector_field(x, u)


def pendulum_step(x, u, tau, substeps=P_SUBSTEPS):
    """Runge-Kutta solution at time tau with u held (no error bound)."""
    return rk4_step(pendulum_rhs, x, u, None, tau, substeps)


def pendulum_inputs(m):
    """Input points on (0.3 m) Z inside U = [-6, 6] (the authors' script)."""
    h = 0.3 * m
    k = int(np.floor(6.0 / h + 1e-9))
    return (np.arange(-k, k + 1) * h)[:, None]


def pendulum_part(L, inputs):
    """``make(tau)``: the grid abstraction of the time-tau sampled pendulum."""

    def make(tau):
        gb = LipschitzGrowthBound(
            L, tau, origin="the authors' Dionysos.jl script (as given)", certified=False
        )
        return build_abstraction(
            lambda x, u, w=None: pendulum_step(x, u, tau), P_X, inputs, P_CELLS, gb
        )

    return make


def effort_problem(abst):
    """Target cells (inside F1), cost u^2 tau per step (eps = 0, as the authors' script),
    Algorithm 1; returns the controller and the worst value over the cells meeting I1."""
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    F, I1 = pj.TARGET, pj.I1
    target = np.all((lo >= F.lo - 1e-12) & (hi <= F.hi + 1e-12), axis=1)
    P = abst.U.points
    g = np.repeat((P[:, 0] ** 2 * P[:, -1])[None, :], abst.n_states, axis=0)
    costs = ddma.cell_costs(abst, target, None, running=g)
    ctrl = ddma.optimal_control(abst, costs, "effort, running cost u^2 tau")
    start = np.all((lo <= I1.hi) & (hi >= I1.lo), axis=1)
    return ctrl, float(np.max(ctrl.value[start])), int(target.sum()), int(start.sum())


def pendulum_row(matrix, T):
    inputs = pendulum_inputs(len(T))
    abst = build_duration_abstraction(pendulum_part(P_MATRICES[matrix], inputs), T)
    ctrl, worst, n_target, n_start = effort_problem(abst)
    return abst, ctrl, worst, n_target, n_start


def escapes(matrix, tau, rng, n=20_000):
    """Share of random (x, u) whose successor leaves the growth-bound box of its cell's
    centre (fine Runge-Kutta, 200 steps): 0 for a sound growth bound."""
    L = P_MATRICES[matrix]
    gb = LipschitzGrowthBound(L, tau)
    h = (P_X.hi - P_X.lo) / np.array(P_CELLS)
    x = rng.uniform(P_X.lo, P_X.hi, size=(n, 2))
    idx = np.floor((x - P_X.lo) / h).astype(int)
    c = P_X.lo + (idx + 0.5) * h
    u = rng.choice(pendulum_inputs(1)[:, 0], size=(n, 1))
    out = 0
    for v in np.unique(u[:, 0]):
        rows = u[:, 0] == v
        r = gb(h / 2, np.array([v]))
        d = np.abs(pendulum_step(x[rows], u[rows], tau, 200) - pendulum_step(c[rows], u[rows], tau))
        out += int(np.sum(np.any(d > r * (1 + 1e-6), axis=1)))
    return out / n


def pendulum_closed_loop(abst, ctrl, x0):
    """Run from x0 (Runge-Kutta, 200 steps per duration): (effort, time, steps)."""
    x, effort, t = np.asarray(x0, float)[None], 0.0, 0.0
    for k in range(1000):
        if ctrl.stops_at(x[0]):
            return effort, t, k
        q = int(abst.cell_of(x)[0])
        v = abst.U.points[ctrl.policy[q]]
        x = pendulum_step(x, v[None, :1], v[-1], 200)
        effort += v[0] ** 2 * v[-1]
        t += v[-1]
    raise RuntimeError("the closed loop did not reach the target")


def main_pendulum():
    print("Janssens et al. 2025, Sec. IV-A, Table I: worst-case effort to the target")
    print(f"grid {P_CELLS[0]} x {P_CELLS[1]} cells of width 0.1 (the authors' script)")
    rows = [(T, rep) for T, rep in P_REPORTED.items()] + [(P_MIXED, P_MIXED_REPORTED)]
    results = {}
    for matrix in P_MATRICES:
        print(f"\nLipschitz matrix: {matrix} {P_MATRICES[matrix].tolist()}")
        print(f"  {'durations':<30}{'inputs':>7}{'reported':>12}{'ddma':>12}")
        for T, rep in rows:
            abst, ctrl, worst, n_target, n_start = pendulum_row(matrix, T)
            results[(matrix, T)] = (abst, ctrl, worst)
            label = "{" + ", ".join(f"{v:g}" for v in T) + "}"
            print(f"  {label:<30}{len(pendulum_inputs(len(T))):>7}{fmt2(rep):>12}{fmt2(worst):>12}")
    print(f"\ncells in the target: {n_target}, cells meeting I1: {n_start}")
    rng = np.random.default_rng(0)
    print("\nsampled successors outside the growth-bound box (20,000 random (x, u) each)")
    for matrix in P_MATRICES:
        shares = ", ".join(f"{t:g}: {100 * escapes(matrix, t, rng):.1f} %" for t in P_MIXED)
        print(f"  {matrix}: {shares}")
    abst, ctrl, worst = results[("sound", P_MIXED)]
    print("\nsound matrix, mixed durations: closed-loop runs from the centre and corners of I1")
    for x0 in pj.corners_and_centre(pj.I1):
        effort, t, k = pendulum_closed_loop(abst, ctrl, x0)
        bound = float(ctrl.cost_bound(x0[None])[0])
        assert effort <= bound + 1e-9
        print(
            f"  x0 = ({x0[0]:+.4f}, {x0[1]:+.2f}): effort {effort:.2f} "
            f"(bound {bound:.2f}), {k} steps, {t:.2f} seconds"
        )


def fmt2(v):
    return "infeasible" if v is None or not np.isfinite(v) else f"{v:.2f}"


if __name__ == "__main__":
    if "--pendulum" in sys.argv[1:]:
        main_pendulum()
    else:
        main()
