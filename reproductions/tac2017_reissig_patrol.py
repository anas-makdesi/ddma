"""Reissig, Weber, Rungger, IEEE TAC 62(4) (2017), Section IX-A: the patrol problem
(benchmark entry ``vehicle_patrol_reissig``, specification (28)).

**What the source reports.** The vehicle (bicycle model, sampled with tau = 0.3) starts at
(0.4, 0.4, 0), must never meet an obstacle of the maze and must visit
A_r1 = [0, 0.5]^2 x R and A_r2 = [9, 9.5] x [0, 0.5] x R infinitely often (eq. (28)). The
source builds the abstraction of Thm. VIII.7 (angle periodic) on 51 x 51 x 35 cells with the
49 inputs {0, +-0.3, +-0.6, +-0.9}^2 and the growth bound beta(r, u) = e^{L(u) tau} r
(Thm. VIII.5), and solves the abstract game with the fixed point
nu Z. cap_i mu Y. (pre(Y) cup (A2,ri cap pre(Z))) restricted to the safe cells: "solvable"
(2.25 s abstraction, 0.54 s synthesis, Intel Core i7 2.9 GHz) and Fig. 6 shows a closed loop
patrolling. With the constant bound sup_u L(u) in place of L(u) "we obtain an unsolvable
abstract control problem".

**ddma's version.**

- *Abstraction*: :func:`ddma.methods.symbolic.build_abstraction` with ``periodic=(2,)`` (Thm.
  VIII.7: a cell is a successor when one of its 2 pi shifts meets the reach box), cells of radius
  (0.1, 0.1, pi/35) with centres (2/10)[0; 50] x (2/10)[0; 50] x (2 pi/35)[-17; 17], the 49
  inputs, the exact solution of the vector field from the cell centre
  (``vehicle_maze.flow``) and :class:`ddma.methods.symbolic.LipschitzGrowthBound` with the source's
  L(u) (or sup_u L(u)). Closed cells: a cell that touches the reach box is a successor. A
  pair whose box leaves [-0.1, 10.1]^2 is disabled instead of getting the source's
  unbounded overflow cells as successors: the overflow cells have no transitions
  (Def. VIII.3 (iv)), so a pair with an overflow successor never helps a cell into any
  fixed point iterate, and the winning set is the same [elementary].
- *Specification*: A2,a = cells meeting an obstacle (closed: touching counts), no
  transitions out of them; A2,ri = cells inside A_ri; A2,0 = cells meeting (0.4, 0.4, 0) (one
  cell, (0.4, 0.4) and 0 are centres).
- *Game*: :func:`ddma.synthesis.controllers.generalized_buchi`, the source's two nested fixed points
  (outer greatest, inner least by the reach-avoid kernel); the controller keeps one bit of
  memory (which target is next).
- *Closed loop* (Fig. 6): the concrete sampled vehicle (exact solution) from (0.4, 0.4, 0)
  under the controller with a static quantizer (the cell of the state with the angle taken
  modulo 2 pi, Thm. VIII.7), first allowed input, for ``STEPS`` steps; checked: no sampled
  state meets an obstacle, both targets are visited repeatedly, the state stays winning.

Comparison (``--compare``): the same game on abstractions from Anas's bounded-derivative
box images (``ddma.methods.jacobian_image``, thesis Sec. 3.1.2: exact values at 3 points per
axis of each cell and cones from Jacobian bounds of the sampled map), with the Jacobian
bounds over all of U (``vehicle_jacobian_bounds``, as in the comparison harness) and with
bounds per input point (the same derivation with |u1|, |u2| of the input point).

Run:  python reproductions/tac2017_reissig_patrol.py [--compare] [--figure PATH]
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from ddma.benchmarks import get
from ddma.benchmarks.vehicle_maze import OBSTACLES_2D, flow
from ddma.core import Box
from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction, build_box_abstraction
from ddma.synthesis.controllers import generalized_buchi

TAU = 0.3
GRID = Box([-0.1, -0.1, -np.pi], [10.1, 10.1, np.pi])  # the box of the source's compact cells
CELLS = (51, 51, 35)
LEVELS = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9)
INPUTS = np.array(list(itertools.product(LEVELS, LEVELS)))
X0 = np.array([0.4, 0.4, 0.0])
TARGETS = (
    Box([0.0, 0.0, -np.inf], [0.5, 0.5, np.inf]),
    Box([9.0, 0.0, -np.inf], [9.5, 0.5, np.inf]),
)
STEPS = 600


def lipschitz_13(u):
    """L13(u) = L23(u) = |u1| sqrt(tan(u2)^2/4 + 1) (Sec. IX-A)."""
    u = np.asarray(u, float)
    return np.abs(u[..., 0]) * np.sqrt(np.tan(u[..., 1]) ** 2 / 4 + 1)


def lipschitz_matrix(u):
    """L(u) of Sec. IX-A: entries (1, 3) and (2, 3) equal L13(u), all others 0."""
    lu = float(lipschitz_13(u))
    return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])


def step(x, u, w=None):
    """The sampled vehicle (exact solution over tau, no disturbance)."""
    return flow(x, u, TAU)


def reissig_abstraction(sup_l: bool = False):
    """The source's abstraction (growth bound with L(u), or with sup_u L(u))."""
    if sup_l:
        beta = LipschitzGrowthBound(lipschitz_matrix(INPUTS[np.argmax(lipschitz_13(INPUTS))]), TAU)
    else:
        beta = LipschitzGrowthBound(lipschitz_matrix, TAU)
    return build_abstraction(step, GRID, INPUTS, CELLS, beta, periodic=(2,))


def jacobian_abstraction(per_input: bool):
    """Abstraction from Anas's bounded-derivative box images (``ddma.methods.jacobian_image``) with
    Jacobian bounds of the sampled map over U = [-0.9, 0.9]^2 or per input point."""
    from ddma.catalogue._knowledge import vehicle_jacobian_bounds
    from ddma.methods.jacobian_image import JacobianBoundImage

    images = {}
    for u in map(tuple, INPUTS):
        key = (abs(u[0]), abs(u[1])) if per_input else (0.9, 0.9)
        if key not in images:
            J_lo, J_hi, _ = vehicle_jacobian_bounds(TAU, key[0], key[1], np.zeros(3))
            images[key] = JacobianBoundImage(step, J_lo[:, :3], J_hi[:, :3])
        images[u] = images[key]

    def box_image(lo, hi, u):
        return images[tuple(u[0])].box_image(lo, hi, u)

    return build_box_abstraction(
        box_image, GRID, INPUTS, CELLS, periodic=(2,), margin=JacobianBoundImage.margin
    )


def obstacle_cells(abst) -> np.ndarray:
    """Cells that meet an obstacle (closed cells: a shared face counts), A2,a."""
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    tol = 1e-9
    hit = np.zeros(abst.n_states, bool)
    for a, b, c, d in OBSTACLES_2D:
        hit |= (
            (lo[:, 0] <= b + tol)
            & (hi[:, 0] >= a - tol)
            & (lo[:, 1] <= d + tol)
            & (hi[:, 1] >= c - tol)
        )
    return hit


def free_transitions(abst, avoid) -> int:
    """Transitions out of the cells that meet no obstacle (the source has none out of
    A2,a)."""
    ptr = abst.succ_ptr.reshape(-1)
    lens = (ptr[1:] - ptr[:-1]).reshape(abst.n_states, abst.n_inputs)
    return int(lens[~avoid].sum())


def solve(abst):
    """The patrol game on ``abst``: (controller, avoid mask, target masks, initial cell)."""
    avoid = obstacle_cells(abst)
    targets = np.array([abst.cells_inside(T.lo, T.hi) for T in TARGETS])
    ctrl = generalized_buchi(abst, targets, ~avoid)
    q0 = int(abst.cell_of(X0)[0])
    return ctrl, avoid, targets, q0


def closed_loop(abst, ctrl, steps: int = STEPS):
    """Concrete run from X0 under the controller with a static quantizer: states (steps+1, 3)
    and the number of visits of each target set; raises if the state leaves the domain."""
    x = X0.copy()
    mode = 0
    xs = [x]
    for _ in range(steps):
        q = int(abst.cell_of(x)[0])
        if q < 0:
            raise RuntimeError(f"closed loop left the grid at {x}")
        allowed, mode = ctrl.step(q, mode)
        if allowed.size == 0:
            raise RuntimeError(f"closed loop left the winning set at {x}")
        x = step(x[None], abst.U.points[allowed[0]])[0]
        xs.append(x)
    xs = np.array(xs)
    visits = []
    for T in TARGETS:  # entries: steps at which the state is in T and was not before
        inside = np.asarray(T.contains(xs), bool)
        visits.append(int(inside[0]) + int(np.sum(inside[1:] & ~inside[:-1])))
    return xs, visits


def hits_obstacle(xs) -> int:
    """Number of sampled states inside an obstacle (closed boxes)."""
    n = 0
    for a, b, c, d in OBSTACLES_2D:
        n += int(np.sum((xs[:, 0] >= a) & (xs[:, 0] <= b) & (xs[:, 1] >= c) & (xs[:, 1] <= d)))
    return n


def run(name, make):
    t0 = time.perf_counter()
    abst = make()
    t1 = time.perf_counter()
    ctrl, avoid, targets, q0 = solve(abst)
    t2 = time.perf_counter()
    row = {
        "name": name,
        "transitions": free_transitions(abst, avoid),
        "winning": int(ctrl.domain.sum()),
        "free": int((~avoid).sum()),
        "solvable": bool(ctrl.domain[q0]),
        "iterations": ctrl.iterations,
        "t_abs": t1 - t0,
        "t_syn": t2 - t1,
    }
    return abst, ctrl, row


def print_row(r):
    print(
        f"  {r['name']:<34}{r['transitions']:>14,}{r['winning']:>10,} / {r['free']:,}"
        f"{'yes' if r['solvable'] else 'no':>10}{r['iterations']:>7}"
    )
    print(f"    (build {r['t_abs']:.1f} s, solve {r['t_syn']:.1f} s)")


def figure(abst, xs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(5, 5))
    for a, b, c, d in OBSTACLES_2D:
        ax.add_patch(Rectangle((a, c), b - a, d - c, color="#2b4c7e"))
    for T in TARGETS:
        ax.add_patch(
            Rectangle((T.lo[0], T.lo[1]), T.hi[0] - T.lo[0], T.hi[1] - T.lo[1], color="#d1495b")
        )
    ax.plot(xs[:, 0], xs[:, 1], "-", color="#3a7d44", lw=0.8)
    ax.plot(xs[0, 0], xs[0, 1], "ko", ms=3)
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(-0.1, 10.1)
    ax.set_aspect("equal")
    ax.set_title("Patrol closed loop (Reissig et al. 2017, Fig. 6)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--compare", action="store_true", help="also the bounded-derivative runs")
    ap.add_argument("--figure", default=None, help="save the closed loop (Fig. 6) here")
    args = ap.parse_args(argv)
    entry = get("vehicle_patrol_reissig")
    rep = entry.reported
    print("Reissig et al. 2017, Sec. IX-A: patrol problem (28) on the maze")
    print(f"{len(INPUTS)} inputs, {CELLS[0]} x {CELLS[1]} x {CELLS[2]} cells, angle periodic")
    print(
        f"reported: L(u) {rep['transitions']:,} transitions, solvable; "
        f"sup L {rep['transitions_sup_L']:,} transitions, unsolvable"
    )
    print(
        f"\n  {'abstraction':<34}{'transitions':>14}{'winning / free cells':>23}"
        f"{'start won':>10}{'rounds':>7}"
    )
    runs = [
        ("growth bound L(u) (source)", lambda: reissig_abstraction(False)),
        ("growth bound sup_u L(u) (source)", lambda: reissig_abstraction(True)),
    ]
    if args.compare:
        runs += [
            ("bounded derivatives, J over U", lambda: jacobian_abstraction(False)),
            ("bounded derivatives, J per input", lambda: jacobian_abstraction(True)),
        ]
    first = None
    for name, make in runs:
        abst, ctrl, row = run(name, make)
        print_row(row)
        if first is None:
            first = (abst, ctrl)
        del abst, ctrl
    abst, ctrl = first
    xs, visits = closed_loop(abst, ctrl)
    print(
        f"\nclosed loop from {X0.tolist()}, {STEPS} steps (L(u)): {hits_obstacle(xs)} sampled "
        f"states in an obstacle; entries into A_r1, A_r2: {visits[0]}, {visits[1]}"
    )
    if args.figure:
        figure(abst, xs, args.figure)
        print(f"figure saved to {args.figure}")


if __name__ == "__main__":
    main()
