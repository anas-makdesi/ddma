"""Sibai, Huriot, Martin and Arcak, "Symmetry-based abstraction algorithm for accelerating
symbolic control synthesis" (NFM 2024, [sibai2024symmetry]): reachable sets transported by
rigid motions of the plane (Sec. 2.2-2.3, Thm. 2, Cor. 1), on the marine vessel of their
Sec. 5 in the set-up of [meyer2021interval], Sec. 10.2 (``book2021_meyer_vessel.py``).

The vessel (book eq. (10.4)) commutes with rigid motions of the plane: turning the position
by phi and adding phi to the heading, with inputs in the body frame and the disturbance
(p1, p2) turned too, maps solutions to solutions (the source's phi_alpha, chi_alpha = id,
psi_alpha, Sec. 5). ddma transports the successor boxes of representative cells
(:class:`ddma.core.SymmetricOracle`, R-0071) in three ways, all on the book's grid
(30 cells per axis, 125 inputs, local Jacobian bounds):

- shifts of (x1, x2) by whole cells (what the book does; 3,750 reachability calls);
- rigid motions, heading turned by whole heading cells (one representative heading cell);
- rigid motions, any heading within a cell (zero-width representative heading).

For rigid motions a disturbance box in the plane is not turn-invariant, so the
representative boxes are computed for the box enclosing every turn of it,
[-0.01 sqrt 2, 0.01 sqrt 2]^2 x [-0.01, 0.01] [elementary]. The script prints the
reachability calls, transitions and winning cells of each, and checks every transported box
on sampled solutions (exact integration from random states of random cells).

Not reproduced: the source's Table 1 (computation times and abstract-state counts of its
Strategies 0-5 on its own docking problem, X = [-3, 13] x [-3, 9.5] x [-pi, pi], 9^3
inputs) needs its merged abstract states (Alg. 4), a later method (Anas, CR-10, Q3); see
docs/REPRODUCTION.md.

Also the maze car of Reissig et al. 2017 (growth bound of Thm. VIII.5): direct
abstraction against the three transports (shifts give the same abstraction).

Source check (App. C): the source encloses the union over a cell of transported sets by the
bounding box of the sets transported with the frames at the cell's vertices. Intermediate
headings can leave that box; the last block prints a small instance. ddma encloses the
turn over the whole heading interval instead (interval arithmetic).

Run:  python reproductions/nfm2024_sibai.py
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

from ddma.benchmarks.vehicle_maze import flow as maze_flow
from ddma.core import Assumption, Box, PlanarRigidSymmetry, SymmetricOracle, TranslationSymmetry
from ddma.core.oracles import build_oracle_abstraction
from ddma.methods.interval_reachability import MixedMonotoneReachability, ode_flow
from ddma.synthesis.controllers import reach_avoid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2021_meyer_vessel as mv  # noqa: E402

MAZE_TAU = 0.3

#: every turn of the disturbance box [-0.01, 0.01]^2 lies in this box (radius 0.01 sqrt 2)
R_W = 0.01 * np.sqrt(2.0) * (1 + 1e-12)
P_COVER_LO = np.array([-R_W, -R_W, mv.P_LO[2]])
P_COVER_HI = np.array([R_W, R_W, mv.P_HI[2]])


def base_oracle(p_lo, p_hi):
    return MixedMonotoneReachability(
        mv.f, mv.bounds(True), (p_lo, p_hi), n_w=3, continuous=True, tau=mv.TAU,
        rtol=1e-8, atol=1e-10,
    )  # fmt: skip


def oracles():
    """The three transported oracles of the module text."""
    step = (mv.X.hi - mv.X.lo) / np.array(mv.CELLS)
    shift = SymmetricOracle(
        base_oracle(mv.P_LO, mv.P_HI),
        TranslationSymmetry(3, (0, 1), step=step[:2], anchor=mv.X.lo[:2]),
    )
    kw = dict(disturbance=(mv.P_LO, mv.P_HI), base_disturbance=(P_COVER_LO, P_COVER_HI))
    whole = SymmetricOracle(
        base_oracle(P_COVER_LO, P_COVER_HI),
        PlanarRigidSymmetry(
            3, heading_step=step[2], heading_anchor=mv.X.lo[2], rotate_disturbance=True
        ),
        **kw,
    )
    anyh = SymmetricOracle(
        base_oracle(P_COVER_LO, P_COVER_HI),
        PlanarRigidSymmetry(3, rotate_disturbance=True),
        **kw,
    )
    return {
        "shifts by whole cells (book)": shift,
        "rigid motions, heading by whole cells": whole,
        "rigid motions, any heading in a cell": anyh,
    }


def solve(abst):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    eps = 1e-9
    target = np.all((lo >= mv.TARGET.lo - eps) & (hi <= mv.TARGET.hi + eps), axis=1)
    avoid = np.zeros(abst.n_states, bool)
    for B in mv.OBSTACLES:
        avoid |= np.all((lo <= B.hi) & (hi >= B.lo), axis=1)
    return reach_avoid(abst, target, avoid)


def sampled_violation(oracle, n_cells=400, n_states=20, seed=1):
    """Largest distance by which a sampled successor leaves its transported box (<= 0:
    every sample inside), exact solutions with a random constant disturbance."""
    rng = np.random.default_rng(seed)
    flow = ode_flow(mv.f, mv.TAU, rtol=1e-10, atol=1e-12)
    w = (mv.X.hi - mv.X.lo) / np.array(mv.CELLS)
    idx = rng.integers(0, mv.CELLS, (n_cells, 3))
    lo = mv.X.lo + idx * w
    hi = lo + w
    u = mv.U[rng.integers(0, len(mv.U), n_cells)]
    ylo, yhi = oracle.box_image(lo, hi, u)
    worst = -np.inf
    for _ in range(n_states):
        x = lo + (hi - lo) * rng.random(lo.shape)
        p = rng.uniform(mv.P_LO, mv.P_HI, lo.shape)
        y = flow(x, u, p)
        worst = max(worst, float(np.max(np.maximum(ylo - y, y - yhi))))
    return worst


class MazeGrowthBound:
    """Successor boxes of the maze car of Reissig et al. 2017, Sec. IX-A: exact solution
    from the cell centre plus the growth bound of Thm. VIII.5, beta(r, u) = r + r3 L13(u)
    (tau, tau, 0), L13 = |u1| sqrt(tan(u2)^2 / 4 + 1)."""

    name = "maze growth bound"
    sources = ()

    def box_image(self, lo, hi, u):
        c, r = (lo + hi) / 2, (hi - lo) / 2
        y = maze_flow(c, u, MAZE_TAU)
        L13 = np.abs(u[:, 0]) * np.sqrt(np.tan(u[:, 1]) ** 2 / 4 + 1)
        b = r.copy()
        b[:, 0] += r[:, 2] * L13 * MAZE_TAU
        b[:, 1] += r[:, 2] * L13 * MAZE_TAU
        return y - b, y + b

    def assumption(self):
        return Assumption("growth_bound", "Reissig et al. 2017, Thm. VIII.5", certified=True)


def maze():
    """The maze car on the box [-0.1, 10.1]^2 x [-pi, pi], 51 x 51 x 35 cells, 49 inputs
    (the source grid of Reissig et al. 2017, Sec. IX-A, without its unbounded cells and
    periodic heading): direct vs transported."""
    X = Box([-0.1, -0.1, -np.pi], [10.1, 10.1, np.pi])
    cells = (51, 51, 35)
    vals = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
    U = np.array(list(itertools.product(vals, vals)))
    w = (X.hi - X.lo) / np.array(cells)
    direct = build_oracle_abstraction(MazeGrowthBound(), X, U, cells)
    rows = [("direct", len(U) * int(np.prod(cells)), direct, True)]
    for name, sym in (
        ("shifts by whole cells", TranslationSymmetry(3, (0, 1), step=w[:2], anchor=X.lo[:2])),
        ("rigid, heading by whole cells",
         PlanarRigidSymmetry(3, heading_step=w[2], heading_anchor=X.lo[2])),
        ("rigid, any heading in a cell", PlanarRigidSymmetry(3)),
    ):  # fmt: skip
        o = SymmetricOracle(MazeGrowthBound(), sym)
        a = build_oracle_abstraction(o, X, U, cells)
        same = (
            np.array_equal(a.enabled, direct.enabled)
            and np.array_equal(a.first, direct.first)
            and np.array_equal(a.last, direct.last)
        )
        rows.append((name, o.n_computed, a, same))
    return rows


def vertex_frames_example():
    """A box [1, 1.2] x [-0.05, 0.05] (heading 0) transported over headings [-0.1, 0.1]:
    the source's vertex frames vs the whole interval."""
    lo = np.array([[1.0, -0.05, 0.0]])
    hi = np.array([[1.2, 0.05, 0.0]])
    g = PlanarRigidSymmetry(3)
    boxes = [g.image_box([[0, 0, a]], [[0, 0, a]], lo, hi) for a in (-0.1, 0.1)]
    vx = max(b[1][0, 0] for b in boxes)
    ilo, ihi = g.image_box([[0, 0, -0.1]], [[0, 0, 0.1]], lo, hi)
    return vx, float(ihi[0, 0])


def main():
    print("Sibai, Huriot, Martin, Arcak 2024: symmetry-transported abstraction of the vessel")
    print(f"(Meyer et al. 2021, Sec. 10.2 set-up: {np.prod(mv.CELLS):,} cells, {len(mv.U)} "
          f"inputs, tau = {mv.TAU} s, local Jacobian bounds)\n")  # fmt: skip
    for name, oracle in oracles().items():
        t = time.perf_counter()
        abst = build_oracle_abstraction(oracle, mv.X, mv.U, mv.CELLS)
        t_abs = time.perf_counter() - t
        ctrl = solve(abst)
        win = int(ctrl.domain.sum())
        print(f"{name}:")
        print(f"  reachability calls {oracle.n_computed:,} of {oracle.n_queries:,} queries; "
              f"transport {'enlarged' if oracle.enlarged else 'aligned'}")  # fmt: skip
        print(f"  transitions {abst.n_transitions():,}; winning cells {win:,} = "
              f"{100 * win / abst.n_states:.1f} %")  # fmt: skip
        print(f"  sampled successors outside their box: {sampled_violation(oracle) > 0}")
        print(f"  time: abstraction {t_abs:.1f} s")
    print("\nMaze car (Reissig et al. 2017 growth bound), 51 x 51 x 35 cells, 49 inputs:")
    for name, calls, a, same in maze():
        print(f"  {name}: reachability calls {calls:,}; transitions {a.n_transitions():,}; "
              f"enabled pairs {int(a.enabled.sum()):,}; same as direct: {same}")  # fmt: skip
    vx, ix = vertex_frames_example()
    print("\nApp. C check: box [1, 1.2] x [-0.05, 0.05] turned over headings [-0.1, 0.1]")
    print(f"  largest x1 at heading 0: 1.2000; vertex-frame box reaches {vx:.4f}; "
          f"interval enclosure reaches {ix:.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
