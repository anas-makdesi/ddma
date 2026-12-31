"""Liu and Ozay, Nonlinear Analysis: Hybrid Systems 22 (2016), Section 6: adaptive cruise
control with measurement errors (theory register R-0075; ddma.core.controller.measurement).

The source's example (read in a copy of the accepted manuscript, 2026-12-15):

    dv/dt = u - c0 - c1 v^2,   dh/dt = v_L - v,

c0 = 0.1, c1 = 0.00016, v_L = 12 m/s, u in [-3, 2] (a = 1), X = [0, 35] x [0, 300],
grid eta = (0.5, 5) (4332 abstract states with the "leaving X" state: 71 x 61 + 1),
tau = 0.5 s; specification "keep a headway of 1 s (h / v >= 1) and eventually reach and
stay in h / v >= 1.2, v <= 35"; the state is read with an error in [-eps, eps] on both v
and h. Reported: realizable for eps in {0, 0.04, ..., 0.2}, the set of start states
shrinking as eps grows (Fig. 4, right), and **unrealizable for eps >= 0.25**.

What ddma does (ddma's choices where the source is silent, all printed):

- the flow over tau from the monotone sign structure (dv/dt does not depend on h, dh/dt
  decreases with v): ddma.methods.interval_reachability.MonotoneReachability (continuous
  time, scipy integration, error not bounded);
- a uniform grid of reading cells of about (0.5, 5) on the reading space
  X + [-eps, eps]^2 (70 x 60 cells at eps = 0, 71 x 60 above 0.15). The source has
  71 x 61 lattice points plus a sink; its spacing (0.5, 5) is twice the eta of its Def. 3.1,
  which bounds the distance to the nearest point;
- inputs u in {-3, -2.5, ..., 2} (the source does not say how it grids U);
- the goal as "stay in h >= v, and reach a set inside h >= 1.2 v, v <= 35 that the
  controller can keep for ever" (reach the largest controlled invariant subset, then stay):
  a sound under-approximation of eventually-always; the source's operators are lost in the
  text copy (only "eventually" survives), its prose says "reach and stay";
- the specification is checked at the sampling instants only. The source also robustifies
  labels between samples (its delta >= M Delta / 2 + eps + eta) and keeps the gamma_2-ball
  of the trajectory in X over the whole step; ddma checks X at the end of the step only.

Printed: for each eps, the number of reading cells from which the goal is guaranteed, and
whether it is realizable from at least one cell.

Run:  python reproductions/nahs2016_liu.py
"""

from __future__ import annotations

import numpy as np

import ddma
from ddma.core import Box, BoxMeasurement, build_measured_abstraction, cells_inside
from ddma.methods.interval_reachability import MonotoneReachability, ode_flow

C0, C1, VL, TAU = 0.1, 0.00016, 12.0, 0.5
X = Box([0.0, 0.0], [35.0, 300.0])
ETA = np.array([0.5, 5.0])
INPUTS = np.arange(-3.0, 2.0 + 1e-9, 0.5)[:, None]
EPS = (0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.25)
REPORTED_STATES = 4332
REPORTED_LIMIT = 0.25


def field(x, u, w):
    """The vector field for rows x (k, 2) = (v, h), u (k, 1)."""
    v = x[:, 0]
    return np.stack([u[:, 0] - C0 - C1 * v * v, VL - v], axis=1)


ORACLE = MonotoneReachability(
    ode_flow(field, TAU), eps=[1, 0], continuous=True, tau=TAU, origin="signs of the field"
)


class Headway:
    """The set {h >= c v} on boxes with v >= 0 (BoxTests capability): a box lies inside when
    its lowest h is at least c times its highest v, meets the set when its highest h is at
    least c times its lowest v [elementary]."""

    def __init__(self, c, v_max=np.inf):
        self.c, self.v_max = float(c), float(v_max)

    def boxes_inside(self, lo, hi):
        return (lo[:, 1] >= self.c * hi[:, 0]) & (hi[:, 0] <= self.v_max)

    def boxes_meeting(self, lo, hi):
        return (hi[:, 1] >= self.c * lo[:, 0]) & (lo[:, 0] <= self.v_max)


def solve(eps):
    """Reading-cell abstraction and the winning cells for one error level."""
    m = BoxMeasurement(2, eps)
    R = m.reading_space(X)
    cells = np.maximum(1, np.round((np.asarray(R.hi) - np.asarray(R.lo)) / ETA)).astype(int)
    abst = build_measured_abstraction(ORACLE, m, X, INPUTS, cells)
    safe = cells_inside(abst, Headway(1.0))
    goal = cells_inside(abst, Headway(1.2, 35.0)) & safe
    core = ddma.safety(abst, goal).domain
    win = ddma.reach_avoid(abst, core, ~safe).domain if core.any() else np.zeros_like(core)
    return abst, win


def main():
    print("Liu and Ozay 2016, Sec. 6: adaptive cruise control with measurement errors")
    print(
        f"source: {REPORTED_STATES} abstract states (71 x 61 + 1), unrealizable for eps >= "
        f"{REPORTED_LIMIT}"
    )
    for eps in EPS:
        abst, win = solve(eps)
        print(
            f"  eps = {eps:4.2f}: {abst.X.n_cells} reading cells, {int(win.sum())} winning "
            f"({'realizable' if win.any() else 'unrealizable'})"
        )


if __name__ == "__main__":
    main()
