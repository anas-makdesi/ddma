"""Hsu, Majumdar, Mallik, Schmuck: multi-layered and lazy abstraction-based controller
synthesis (HSCC 2018; lazy version arXiv:1804.02722, Sec. 4), with ``ddma.methods.multilayer``.

Parameters from the paper and, where it gives none, from the authors' MASCOT examples
(github.com/kylehkhsu/mascot, ``mascot_examples/safety/dcdc/LazySafe/dcdc.cc`` and
``mascot_examples/reachAvoid/performance_comparison/LazyReach/unicycle.cc``):

1. **DC-DC boost converter, safety** (Sec. 4.2, Figs. 4-5): finest grid
   eta_1 = (0.0005, 0.0005), tau_1 = 0.0625, ratio 2, W = [-0.001, 0.001]^2, safe set
   [1.15, 1.55] x [5.45, 5.85] (rescaled state (i_l, 5 v_c)), modes {1, 2}; r_c = r_l / 10
   (MASCOT; the paper prints r_c = 0.5 r_l, a misprint). Growth bound: Thm. VIII.5 of
   Reissig et al. 2017 with the off-diagonal entries of A_p in absolute value (as MASCOT).
   L = 7 needs a box that is a whole number of coarsest cells (0.4 / 0.032 is not), so
   L <= 6 here.
2. **Unicycle, reach-avoid** (Sec. 4.1, Table 1, Fig. 3): L = 3, finest grid
   (0.15, 0.15, 0.075), tau_1 = 0.225, inputs {-1.2, -0.9, ..., 1.2} x {-1.6, -1.4, ..., 1.6}
   (153), W = [-0.05, 0.05]^2 x {0}, six obstacles and the target of MASCOT, m = 2. The
   angle box [-pi - 0.4, pi + 0.4] is widened to [-3.6, 3.6] (a whole number of coarsest
   cells). Growth bound as MASCOT: r_{1,2} + (r_3 |u_1| + w) tau.

The paper's numbers are run times of a C++/BDD tool; ddma's NumPy code is not comparable
in seconds. Hardware-free claims checked here: lazy and eager give the same controller
domain; multi-layered domains contain the single-layer one (complete w.r.t. layer 1); the
lazy runs compute far fewer finest-layer transitions (Fig. 3b: only around the obstacles);
the coarse layers take most of the DC-DC safe set (Fig. 5). Every controller is checked on
its abstraction (``verify``). On the unicycle the source's layer choice (the coarsest layer
whose controller domain contains the state) fails that check: the abstract closed loop has
cycles (literature erratum); ddma's default choice (the cell won first, R-0047) passes.

Run:  python reproductions/hscc2018_hsu.py [--dcdc-only | --unicycle-only] [--eager-unicycle]
"""

import argparse
import time

import numpy as np

from ddma.core import PartitionHierarchy
from ddma.methods.multilayer import (
    MultiLayerAbstraction,
    MultiLayerController,
    multilayer_reach_avoid,
    multilayer_safety,
)
from ddma.methods.symbolic import LipschitzGrowthBound

# ---------------------------------------------------------------- DC-DC (Sec. 4.2)
XC, XL, RL, R0, VS = 70.0, 3.0, 0.05, 1.0, 1.0
RC = RL / 10  # MASCOT dcdc.cc; the paper prints 0.5 r_l
A1 = np.array([[-RL / XL, 0.0], [0.0, -1.0 / XC / (R0 + RC)]])
A2 = np.array(
    [
        [-(RL + R0 * RC / (R0 + RC)) / XL, -R0 / (R0 + RC) / XL / 5],
        [5 * R0 / (R0 + RC) / XC, -1.0 / XC / (R0 + RC)],
    ]
)
B = np.array([VS / XL, 0.0])
TAU_DCDC = 0.0625


def _discrete(A, tau):
    M = np.zeros((3, 3))
    M[:2, :2], M[:2, 2] = A, B
    from scipy.linalg import expm

    E = expm(M * tau)
    return E[:2, :2], E[:2, 2]


def dcdc_step():
    """Exact sampled map of the two affine modes (input 0: mode 1, input 1: mode 2)."""
    D = [_discrete(A1, TAU_DCDC), _discrete(A2, TAU_DCDC)]

    def step(x, u, w):
        out = np.empty_like(x)
        for i, (Ad, bd) in enumerate(D):
            s = u[:, 0] == i
            out[s] = x[s] @ Ad.T + bd
        return out

    return step


def dcdc_growth_bound():
    def L(u):
        A = (A1 if u[0] == 0 else A2).copy()
        A[0, 1], A[1, 0] = abs(A[0, 1]), abs(A[1, 0])
        return A

    return LipschitzGrowthBound(L, TAU_DCDC, w_bar=[0.001, 0.001], origin="A_p, |off-diagonal|")


def run_dcdc(layers_lazy=(1, 3, 6), layers_eager=(1, 3)):
    step, gb = dcdc_step(), dcdc_growth_bound()
    print("DC-DC boost converter, safety of [1.15, 1.55] x [5.45, 5.85]")
    print("  eta_1 = 0.0005, tau_1 = 0.0625; 800 x 800 finest cells, 2 modes")
    print(
        f"  {'algorithm':<10}{'L':>3}{'domain':>9}  layer shares (finest first)   "
        f"{'pairs computed (finest first)':<44}{'iter':>5}  verified  time"
    )
    base = None
    runs = [("EagerSafe", L, False) for L in layers_eager] + [
        ("LazySafe", L, True) for L in layers_lazy
    ]
    for name, L, lazy in runs:
        h = PartitionHierarchy.dyadic([1.15, 5.45], [1.55, 5.85], 0.0005, L)
        A = MultiLayerAbstraction(h, step, [[0.0], [1.0]], gb)
        t0 = time.perf_counter()
        c = multilayer_safety(A, np.ones(h.layers[0].n_cells, bool), lazy=lazy)
        dt = time.perf_counter() - t0
        n = int(c.domain.sum())
        if L == 1 and base is None:
            base = c.domain
        shares = " ".join(f"{100 * v:.1f}" for v in c.layer_shares())
        print(
            f"  {name:<10}{L:>3}{n:>9}  {shares:<29}{str(c.stats['pairs_computed']):<44}"
            f"{c.stats['iterations']:>5}  {c.verify()!s:<8}  {dt:.0f} s"
        )
        if base is not None:
            assert np.all(base <= c.domain), "multi-layered domain must contain layer 1's"
    print()


# ---------------------------------------------------------------- unicycle (Sec. 4.1)
OBSTACLES = [  # MASCOT unicycle.cc (x1 range, x2 range), over-approximated by cells
    (1.9, 2.3, 1.9, 12.0),
    (4.3, 4.7, 0.0, 10.1),
    (6.7, 7.1, 1.9, 12.0),
    (9.1, 9.5, 0.0, 10.1),
    (2.5, 3.2, 3.7, 4.6),
    (5.39, 6.5, 4.9, 6.5),
]
TARGET = (10.79, 11.3, 0.1, 0.61)  # under-approximated by cells
TAU_UNI = 0.225


def unicycle_step(x, u, w):
    """Exact flow of x1' = u1 cos x3, x2' = u1 sin x3, x3' = u2 over tau_1 (w = 0)."""
    u1, u2 = u[:, 0], u[:, 1]
    th = x[:, 2]
    th2 = th + u2 * TAU_UNI
    nz = np.abs(u2) > 1e-12
    us = np.where(nz, u2, 1.0)
    dx = np.where(nz, u1 / us * (np.sin(th2) - np.sin(th)), u1 * TAU_UNI * np.cos(th))
    dy = np.where(nz, -u1 / us * (np.cos(th2) - np.cos(th)), u1 * TAU_UNI * np.sin(th))
    return np.stack([x[:, 0] + dx, x[:, 1] + dy, th2], axis=1)


def unicycle_growth_bound():
    return LipschitzGrowthBound(
        lambda u: np.array([[0, 0, abs(u[0])], [0, 0, abs(u[0])], [0, 0, 0.0]]),
        TAU_UNI,
        w_bar=[0.05, 0.05, 0.0],
        origin="|d f_{1,2} / d x3| <= |u1|",
    )


def run_unicycle(eager=False):
    h = PartitionHierarchy.dyadic([0, 0, -3.6], [11.4, 11.4, 3.6], [0.15, 0.15, 0.075], 3)
    P = h.layers[0]
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    avoid = np.zeros(P.n_cells, bool)
    for a, b, c, d in OBSTACLES:
        avoid |= (lo[:, 0] <= b) & (hi[:, 0] >= a) & (lo[:, 1] <= d) & (hi[:, 1] >= c)
    a, b, c, d = TARGET
    target = (lo[:, 0] >= a) & (hi[:, 0] <= b) & (lo[:, 1] >= c) & (hi[:, 1] <= d)
    inputs = (
        np.array(np.meshgrid(np.linspace(-1.2, 1.2, 9), np.linspace(-1.6, 1.6, 17), indexing="ij"))
        .reshape(2, -1)
        .T
    )
    print("Unicycle, reach-avoid (L = 3, m = 2)")
    print(
        f"  finest layer: {P.n_cells} cells, {len(inputs)} inputs, {int(target.sum())} "
        f"target cells, {int(avoid.sum())} cells meeting obstacles"
    )
    out = {}
    for name, lazy in [("LazyReach_2", True)] + ([("EagerReach_2", False)] if eager else []):
        A = MultiLayerAbstraction(h, unicycle_step, inputs, unicycle_growth_bound())
        t0 = time.perf_counter()
        ctrl = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=lazy)
        dt = time.perf_counter() - t0
        safe_pairs = [int(A.up(k, ~avoid).sum()) * len(inputs) for k in range(3)]
        shares = ", ".join(f"{100 * v:.1f} %" for v in ctrl.layer_shares())
        frac = A.pairs_computed[0] / safe_pairs[0]
        print(f"  {name}: domain {int(ctrl.domain.sum())} finest cells; layer shares {shares}")
        print(
            f"    pairs computed {A.pairs_computed} of {safe_pairs} safe pairs "
            f"(finest layer {100 * frac:.1f} %); calls {ctrl.stats['calls']}; verified "
            f"{ctrl.verify()}; time {dt:.0f} s (abstraction {A.time_abstraction:.0f} s)"
        )
        x0 = np.array([[0.6, 0.6, 0.0]])  # a start state in the free lower-left corner
        coarsest = MultiLayerController(
            A,
            ctrl.domains,
            ctrl.inputs,
            ctrl.ranks,
            "reach_avoid",
            target=target,
            select="coarsest",
        )
        print(
            f"    layer choice 'coarsest' (the source's quantizer) passes the cycle check: "
            f"{coarsest.verify()}; 'rank' (ddma default): {ctrl.verify()}"
        )
        q0 = np.ravel_multi_index(tuple(P.locate(x0).T), P.shape)[0]
        print(f"    start (0.6, 0.6, 0) won: {bool(ctrl.domain[q0])}")
        out[name] = ctrl.domain
    if len(out) == 2:
        print(f"  lazy and eager domains equal: {np.array_equal(*out.values())}")
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcdc-only", action="store_true")
    ap.add_argument("--unicycle-only", action="store_true")
    ap.add_argument("--eager-unicycle", action="store_true", help="also run EagerReach (slow)")
    args = ap.parse_args()
    if not args.unicycle_only:
        run_dcdc()
    if not args.dcdc_only:
        run_unicycle(eager=args.eager_unicycle)
