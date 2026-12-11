"""Meyer, Devonport and Arcak, "Interval Reachability Analysis" (SpringerBriefs 2021,
[meyer2021interval]), Sec. 10.2: reach-avoid control of a marine vessel through a finite
abstraction built with continuous-time mixed monotonicity (book Prop. 4.1), recomputed with
``ddma.methods.interval_reachability`` and ``ddma.core.oracles``.

Kinematic model (10.4): x1' = u1 cos x3 - u2 sin x3 + p1, x2' = u1 sin x3 + u2 cos x3 + p2,
x3' = u3 + p3 on X = [0, 10] x [0, 6.5] x [-pi, pi]; U = [0, 0.18] x [-0.05, 0.05] x
[-0.1, 0.1]; disturbance P = [-0.01, 0.01]^3 (any signal); target
X_r = [7, 10] x [0, 6.5] x [pi/3, 2 pi/3]; obstacles [2, 2.5] x [0, 3] x [-pi, pi] and
[5, 5.5] x [3.5, 6.5] x [-pi, pi]; tau = 3 s; 30 cells per state axis (27,000 cells), 5 input
values per axis (125 inputs).

Jacobian bounds (only J13 = -u1 sin x3 - u2 cos x3 and J23 = u1 cos x3 - u2 sin x3 vary;
J_p = I): **local** bounds per transition from the range of x3 over the period,
[x3_lo + min(0, tau (u3 + p3_lo)), x3_hi + max(0, tau (u3 + p3_hi))], and the extrema of
sin and cos on it (the book's construction), or **global** bounds with sin, cos in [-1, 1].

Reported (Sec. 10.2): winning set 77 % of the state space after 53 iterations of the
reach-avoid operator with local bounds; 71 % after 81 iterations with global bounds; 45 s for
the abstraction, 7.2 h and 15.1 h for the synthesis (MATLAB, 1.7 GHz laptop).

Inferred (not stated in the source): the 5 input values per axis include the ends of U
(np.linspace; the cell centres give 64.2 % with local bounds); target cells are the cells
inside X_r and obstacle cells those meeting an obstacle (closed cells); the percentage is
winning cells over all 27,000 cells; "iterations" is the largest finite value of the
reach-avoid fixed point (the number of rounds needed). Like the book, the abstraction uses
the translation symmetry in (x1, x2): the box of a cell is the box of the reference cell
with the same x3 range, shifted (the dynamics and the local bounds do not depend on x1, x2).

Run:  python reproductions/book2021_meyer_vessel.py [--plot]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ddma.core import Box
from ddma.core.oracles import build_oracle_abstraction
from ddma.methods.interval_reachability import JacobianBounds, MixedMonotoneReachability, ode_flow
from ddma.numerics.interval import Interval
from ddma.synthesis.controllers import reach_avoid

TAU = 3.0
P_LO, P_HI = -0.01 * np.ones(3), 0.01 * np.ones(3)
X = Box([0.0, 0.0, -np.pi], [10.0, 6.5, np.pi])
TARGET = Box([7.0, 0.0, np.pi / 3], [10.0, 6.5, 2 * np.pi / 3])
OBSTACLES = (Box([2.0, 0.0, -np.pi], [2.5, 3.0, np.pi]), Box([5.0, 3.5, -np.pi], [5.5, 6.5, np.pi]))
CELLS = (30, 30, 30)
U = (
    np.array(
        np.meshgrid(
            np.linspace(0, 0.18, 5),
            np.linspace(-0.05, 0.05, 5),
            np.linspace(-0.1, 0.1, 5),
            indexing="ij",
        )  # fmt: skip
    )
    .reshape(3, -1)
    .T
)


def f(x, u, p):
    """Vector field (10.4) for rows."""
    c, s = np.cos(x[:, 2]), np.sin(x[:, 2])
    return np.stack(
        [
            u[:, 0] * c - u[:, 1] * s + p[:, 0],
            u[:, 0] * s + u[:, 1] * c + p[:, 1],
            u[:, 2] + p[:, 2],
        ],
        axis=1,
    )


def bounds(local: bool):
    """Jacobian bounds per box and input point (local) or global."""

    def b(lo, hi, u):
        k = lo.shape[0]
        if local:
            a = lo[:, 2] + np.minimum(0.0, TAU * (u[:, 2] + P_LO[2]))
            z = hi[:, 2] + np.maximum(0.0, TAU * (u[:, 2] + P_HI[2]))
            x3 = Interval(a, z)
            C, S = np.cos(x3), np.sin(x3)
        else:
            C = S = Interval(-np.ones(k), np.ones(k))
        J13 = S * (-u[:, 0]) - C * u[:, 1]
        J23 = C * u[:, 0] - S * u[:, 1]
        x_lo, x_hi = np.zeros((k, 3, 3)), np.zeros((k, 3, 3))
        x_lo[:, 0, 2], x_hi[:, 0, 2] = J13.lo, J13.hi
        x_lo[:, 1, 2], x_hi[:, 1, 2] = J23.lo, J23.hi
        eye = np.broadcast_to(np.eye(3), (k, 3, 3))
        return JacobianBounds(x_lo, x_hi, eye, eye)

    b.origin = (
        "local: sin and cos on the range of x3 over the period (book Sec. 10.2)"
        if local
        else "global: sin, cos in [-1, 1] (book Sec. 10.2)"
    )
    b.certified = True
    return b


class Translated:
    """A successor oracle for dynamics invariant under shifts of (x1, x2): each distinct
    (cell widths, x3 range, input) is computed once at x1 = x2 = 0 and shifted [elementary:
    the vector field and the local bounds do not depend on x1, x2]."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.name = oracle.name + " (translation symmetry in x1, x2)"
        self.sources = oracle.sources
        self.calls = 0

    def assumption(self):
        return self.oracle.assumption()

    def box_image(self, lo, hi, u):
        shift = np.zeros_like(lo)
        shift[:, :2] = lo[:, :2]
        key = np.hstack([hi - lo, lo[:, 2:], u])
        uniq, inv = np.unique(np.round(key, 12), axis=0, return_inverse=True)
        inv = inv.ravel()
        first = np.zeros(len(uniq), int)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        rlo, rhi = (lo - shift)[first], (hi - shift)[first]
        self.calls += len(uniq)
        ylo, yhi = self.oracle.box_image(rlo, rhi, u[first])
        return ylo[inv] + shift, yhi[inv] + shift


def run(local: bool):
    oracle = MixedMonotoneReachability(
        f, bounds(local), (P_LO, P_HI), n_w=3, continuous=True, tau=TAU, rtol=1e-8, atol=1e-10
    )
    tr = Translated(oracle)
    t = time.perf_counter()
    abst = build_oracle_abstraction(tr, X, U, CELLS)
    t_abs = time.perf_counter() - t
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    eps = 1e-9
    target = np.all((lo >= TARGET.lo - eps) & (hi <= TARGET.hi + eps), axis=1)
    avoid = np.zeros(abst.n_states, bool)
    for B in OBSTACLES:
        avoid |= np.all((lo <= B.hi) & (hi >= B.lo), axis=1)
    t = time.perf_counter()
    ctrl = reach_avoid(abst, target, avoid)
    t_syn = time.perf_counter() - t
    iters = int(np.max(ctrl.value[np.isfinite(ctrl.value)]))
    return abst, ctrl, target, avoid, iters, t_abs, t_syn, tr.calls


def simulate(abst, ctrl, x0, steps=60, seed=0):
    """Zero-order-hold closed loop (book Fig. 10.3) with a random constant disturbance per
    period; stops in the target."""
    rng = np.random.default_rng(seed)
    flow = ode_flow(f, TAU, rtol=1e-10, atol=1e-12)
    x = np.asarray(x0, float)
    path = [x]
    for _ in range(steps):
        if np.all((x >= TARGET.lo) & (x <= TARGET.hi)):
            break
        u = np.asarray(ctrl(x), float).reshape(1, -1)
        p = rng.uniform(P_LO, P_HI)[None]
        x = flow(x[None], u, p)[0]
        path.append(x)
    return np.array(path)


def main():
    print("Meyer, Devonport and Arcak 2021, Sec. 10.2: marine vessel reach-avoid\n")
    print(f"cells {np.prod(CELLS):,} ({CELLS[0]} per axis), inputs {len(U)} (5 per axis, ends "
          f"of U included), tau = {TAU} s")  # fmt: skip
    reported = {True: (77, 53), False: (71, 81)}
    keep = None
    for local in (True, False):
        abst, ctrl, target, avoid, iters, t_abs, t_syn, calls = run(local)
        win = int(ctrl.domain.sum())
        pct = 100 * win / abst.n_states
        rp, ri = reported[local]
        print(f"\n{'local' if local else 'global'} Jacobian bounds:")
        print(f"  reachability calls {calls:,} (book: 3,750 with the same symmetry)")
        print(f"  transitions {abst.n_transitions():,}; target cells {int(target.sum()):,}, "
              f"obstacle cells {int(avoid.sum()):,}")  # fmt: skip
        print(f"  winning cells {win:,} = {pct:.1f} % (reported {rp} %), iterations {iters} "
              f"(reported {ri})")  # fmt: skip
        print(f"  time: abstraction {t_abs:.1f} s, synthesis {t_syn:.2f} s")
        if local:
            keep = (abst, ctrl)
    abst, ctrl = keep
    x0 = np.array([0.0, 0.0, 0.0])
    q0 = int(abst.X.index_of(x0[None])[0])
    print(f"\nFig. 10.3: x0 = (0, 0, 0) in the winning set: {bool(ctrl.domain[q0])}")
    path = simulate(abst, ctrl, x0)
    hit = bool(np.all((path[-1] >= TARGET.lo) & (path[-1] <= TARGET.hi)))
    safe = not any(np.any(np.all((path >= B.lo) & (path <= B.hi), axis=1)) for B in OBSTACLES)
    print(
        "  closed loop (one random disturbance per period): target reached after "
        f"{len(path) - 1} periods: {hit}; no sampled state in an obstacle: {safe}"
    )
    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.add_patch(
            plt.Rectangle(TARGET.lo[:2], *(TARGET.hi - TARGET.lo)[:2], color="C0", alpha=0.3)
        )
        for B in OBSTACLES:
            ax.add_patch(plt.Rectangle(B.lo[:2], *(B.hi - B.lo)[:2], color="0.5"))
        ax.plot(path[:, 0], path[:, 1], "r.-")
        ax.quiver(
            path[:, 0], path[:, 1], np.cos(path[:, 2]), np.sin(path[:, 2]), color="C0", width=0.004
        )
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.5)
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig("reproductions/results/book2021_meyer_vessel.png", dpi=150)
        print("figure: reproductions/results/book2021_meyer_vessel.png")


if __name__ == "__main__":
    main()
