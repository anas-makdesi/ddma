"""Coogan and Arcak, HSCC 2015, "Efficient finite abstraction of mixed monotone systems":
Example 4 (Sec. 4.1), the insect population model (Sec. 5.1) and the traffic network
abstraction (Sec. 5.2), recomputed with ``ddma.methods.mixed_monotone``.

1. **Example 4.** The system (13) on x in [(0.6, 0.3), (1, 1)], d in [(0, 0), (0.3, 0.3)]: the
   source prints the box [(2, 0.36), (5.423, 4)] (eq. (29)) from two evaluations of the
   decomposition function (18). Recomputed with (18) and with the decomposition of Prop. 1
   from the sign pattern (14)-(17).

2. **Insect population (flour beetle), Sec. 5.1.** x+ = A(x) x (eqs. (37)-(38)), b = 7.88,
   c_ea = 0.011, c_e = 0.014, p = 0.839, q = 0.5, c_pa = 0.0047, on X = [0, (265, 225, 450)]
   (eq. (39), invariant by the source's argument; checked on samples here), decomposition
   d(x, y) = A(y) x (Example 2). The source reports a gridded partition of **2,376**
   intervals, **14** stuttering self-loops removed by Algorithm 4, and that the formula (40)
   G((x1 <= 10 and x3 >= 40) -> F x1 >= 150) is verified (SPIN). The source does not print
   the grid. This script uses 12 x 11 x 18 = 2,376 cells: x1 edges 0, 10, 7 cells to 150,
   4 cells to 265; x2 uniform; x3 edges 0, 40, 17 cells to 450 (the thresholds of (40) are
   cell faces), and counts the stuttering self-loops. It then checks (40) on the abstraction
   (a p-cell meets {x1 <= 10, x3 >= 40}, a q-cell lies in {x1 >= 150}; (40) holds on the
   abstraction iff no p-cell has an infinite path that never enters a q-cell, after
   removing the stuttering self-loops). Finding (literature-errata): (40) is false for
   the concrete system. The equilibrium x_e = (82.74, 69.42, 90.67) has a two-dimensional
   stable manifold that crosses the set {x1 <= 10, x3 >= 40}; from the state on it with
   x1 = 2.5, x3 = 385 (x2 = 210.0209605829540..., found by bisection) the larvae count
   rises to x_e1 = 82.74 and never reaches 150. So no sound abstraction can verify (40);
   the script prints the counterexample in double precision (a 60-digit recomputation is
   in docs/methods/coogan2015.md). The sample trajectory of Fig. 4 from (0, 0, 300) is
   recomputed (x1 >= 150 first at week 26, as the source says).

3. **Traffic network, Sec. 5.2.** Eight links, two signals (modes m in {0, 1}^2), the
   parameters of the source, the demand and supply functions (44)-(45), the dynamics
   (47)-(50), and the disturbance set as the union of three boxes (7 vehicles on links 1
   and 3, or 8 on links 5 and 6, or 8 on links 7 and 8; eq. (32)). Prop. 3 gives the sign
   pattern; for this network no two links share a tail node, so every partial derivative
   is nonnegative (the system is monotone; checked by finite differences here). The source
   reports **3,600** cells, abstraction in 43.8 s, then a Rabin game with 46 automaton
   states (not reproduced: ddma has no Rabin games yet, milestone MS). The source does not
   print the grid; this script uses 10 x 6 x 6 x 10 cells for links 1-4 (width 5 and 10;
   the thresholds 30 and 40 of the specification are faces) and one cell for each of links
   5-8 (= 3,600). The domain X = [0, x_crit] is not invariant under (48) with these
   disturbances (a full queue on link 5 with its signal red grows to 48 > 40), so with
   disabling every pair is disabled; the count with the source's setting (F maps X into X,
   ``assume_invariant``) is printed too.

Run:  python reproductions/hscc2015_coogan.py
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from ddma import RectangularPartition
from ddma.core import Box
from ddma.methods.mixed_monotone import (
    DecompositionFunction,
    build_mixed_monotone_abstraction,
    sign_stable_decomposition,
    stuttering_cells,
)

# ----------------------------------------------------------------------------- Example 4

EX4_REPORTED = ((2.0, 0.36), (5.423, 4.0))


def ex3_F(x, u, w):
    """System (12)-(13)."""
    x1, x2, d1, d2 = x[:, 0], x[:, 1], w[:, 0], w[:, 1]
    return np.stack([5 * x1 - x2**3 + 5 * d1**2, x1**2 + 3 * x2 * x1 - 6 * d1 * d2], axis=1)


def ex3_d(x, w, y, e, u):
    """The decomposition function (18)."""
    return np.stack(
        [5 * x[:, 0] - y[:, 1] ** 3 + 5 * w[:, 0] ** 2, x[:, 0] ** 2 + 3 * x[:, 1] * x[:, 0]
         - 6 * e[:, 0] * e[:, 1]], axis=1,
    )  # fmt: skip


def example4():
    """(box from (18), box from Prop. 1 with the signs (14)-(17))."""
    W = [([0.0, 0.0], [0.3, 0.3])]
    lo, hi = np.array([[0.6, 0.3]]), np.array([[1.0, 1.0]])
    given = DecompositionFunction(ex3_d, n_w=2, W=W, origin="eq. (18)")
    signs = sign_stable_decomposition(ex3_F, [[1, -1], [1, 1]], [[1, 0], [-1, -1]], W=W)
    return given.box_image(lo, hi), signs.box_image(lo, hi)


# ------------------------------------------------------------------------- insect model

B, C_EA, C_E, P_S, Q_S, C_PA = 7.88, 0.011, 0.014, 0.839, 0.5, 0.0047
INSECT_X = Box([0.0, 0.0, 0.0], [265.0, 225.0, 450.0])
INSECT_REPORTED = {"cells": 2376, "stuttering": 14}
COUNTEREXAMPLE = (2.5, 385.0)  # (x1, x3) of the stable-manifold point; x2 by bisection


def insect_A(y):
    """A(y) of eq. (38) for rows y."""
    k = y.shape[0]
    M = np.zeros((k, 3, 3))
    M[:, 0, 2] = B * np.exp(-C_E * y[:, 0] - C_EA * y[:, 2])
    M[:, 1, 0] = P_S
    M[:, 2, 1] = np.exp(-C_PA * y[:, 2])
    M[:, 2, 2] = Q_S
    return M


def insect_F(x):
    """x+ = A(x) x for rows x."""
    x = np.atleast_2d(x)
    return np.einsum("kij,kj->ki", insect_A(x), x)


def insect_decomposition():
    """d(x, y) = A(y) x (Example 2: A >= 0, nonincreasing in y)."""
    return DecompositionFunction(
        lambda x, w, y, e, u: np.einsum("kij,kj->ki", insect_A(y), x),
        origin="Example 2 / Sec. 5.1: d(x, y) = A(y) x",
    )


def insect_partition():
    """The 12 x 11 x 18 grid (2,376 cells) with faces at x1 = 10, 150 and x3 = 40."""
    e1 = np.r_[0.0, np.linspace(10, 150, 8), np.linspace(150, 265, 5)[1:]]
    e2 = np.linspace(0, 225, 12)
    e3 = np.r_[0.0, np.linspace(40, 450, 18)]
    return RectangularPartition([e1, e2, e3])


def insect_abstraction():
    """(abstraction, stuttering mask) of Sec. 5.1 on :func:`insect_partition`."""
    D = insect_decomposition()
    abst = build_mixed_monotone_abstraction(
        D, INSECT_X, None, insect_partition(), assume_invariant=True
    )
    return abst, stuttering_cells(abst, D, n_max=50)


def check_formula_40(abst, stuttering):
    """Cells from which the abstraction has a path that violates (40): (p-cells with a
    violating path, p-cells). A violating path from a p-cell stays out of the q-cells for
    ever (it ends in a cycle of non-q cells; self-loops of stuttering cells removed)."""
    n = abst.n_states
    lo, hi = abst.X.cell_boxes(np.arange(n))
    p_cell = (lo[:, 0] <= 10) & (hi[:, 2] >= 40)
    q_cell = lo[:, 0] >= 150
    succ = []
    for q in range(n):
        s = abst.successor_cells(q, 0)
        succ.append(s[s != q] if stuttering[q] else s)
    # greatest fixed point: non-q cells with a successor in the set (infinite non-q paths)
    bad = ~q_cell
    while True:
        new = bad & np.array([bool(bad[s].any()) for s in succ])
        if np.array_equal(new, bad):
            break
        bad = new
    return int((bad & p_cell).sum()), int(p_cell.sum())


def insect_counterexample(n_bisect=60, n_steps=40):
    """(x0, x_e, max x1 along the trajectory, distance to x_e after n_steps): the
    point with x1, x3 = COUNTEREXAMPLE on the stable manifold of the equilibrium, by
    bisection in x2 on the sign of x1 - x_e1 after n_steps steps."""
    xe = np.array([82.0, 69.0, 90.0])
    for _ in range(200):  # fixed point x = F(x) by Newton with a finite-difference Jacobian
        r = insect_F(xe)[0] - xe
        J = np.empty((3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = 1e-6
            J[:, j] = (insect_F(xe + e)[0] - insect_F(xe - e)[0]) / 2e-6 - (j == np.arange(3))
        xe = xe - np.linalg.solve(J, r)
    x1, x3 = COUNTEREXAMPLE

    def end(x2):
        x = np.array([[x1, x2, x3]])
        for _ in range(n_steps):
            x = insect_F(x)
        return x[0, 0] - xe[0]

    a, b = 209.9, 210.1
    fa = end(a)
    for _ in range(n_bisect):
        m = (a + b) / 2
        fm = end(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    x0 = np.array([x1, (a + b) / 2, x3])
    traj = [x0]
    for _ in range(n_steps):
        traj.append(insect_F(traj[-1])[0])
    traj = np.array(traj)
    return x0, xe, float(traj[:, 0].max()), float(np.linalg.norm(traj[-1] - xe))


def fig4_first_week():
    """Week at which x1 >= 150 first, from (0, 0, 300) (time step two weeks)."""
    x = np.array([[0.0, 0.0, 300.0]])
    for k in range(1, 100):
        x = insect_F(x)
        if x[0, 0] >= 150:
            return 2 * k
    return None


def invariance_samples(n=200_000, seed=0):
    """Largest successor / upper bound of X over uniform samples of X (<= 1: no sample
    leaves X; the source's argument after eq. (39))."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(INSECT_X.lo, INSECT_X.hi, (n, 3))
    y = insect_F(x)
    return float(np.max(y / INSECT_X.hi)), float(np.min(y))


# ------------------------------------------------------------------------- traffic network

C_SAT = np.array([20, 20, 20, 20, 5, 5, 5, 5], float)
X_CRIT = np.array([50, 60, 60, 50, 40, 40, 40, 40], float)
W_SCALE = np.full(8, 0.75)
HEAD = np.array([0, 1, 0, 1, 0, 0, 1, 1])  # eta(l): signal 1 (left) = 0, signal 2 = 1
TAIL = np.array([-1, 0, 1, -1, -1, -1, -1, -1])  # tau(l): -1 = entry link
EW = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
BETA = np.zeros((8, 8))
ALPHA = np.zeros((8, 8))
for _l, _k, _b, _a in [(1, 2, 0.5, 1), (4, 3, 0.5, 1), (5, 2, 0.5, 0.5), (6, 2, 0.5, 0.5),
                       (7, 3, 0.5, 0.5), (8, 3, 0.5, 0.5)]:  # fmt: skip
    BETA[_l - 1, _k - 1], ALPHA[_l - 1, _k - 1] = _b, _a
TRAFFIC_REPORTED = {"cells": 3600, "seconds": 43.8}
TRAFFIC_CELLS = [10, 6, 6, 10, 1, 1, 1, 1]
TRAFFIC_MODES = np.array([[a, b] for a in (0, 1) for b in (0, 1)], float)


def traffic_F(x, m, w):
    """Eqs. (44)-(50) for rows x (k, 8), modes m (k, 2) and disturbances w (k, 8)."""
    x = np.asarray(x, float)
    m = np.asarray(m, float)
    phi_out = C_SAT * (1 - np.exp(-x / C_SAT))
    phi_in = W_SCALE * (X_CRIT - x)
    s = np.where(EW, m[:, HEAD], 1 - m[:, HEAD])
    lim = phi_out.copy()
    for l_, k_ in zip(*np.nonzero(BETA)):
        lim[:, l_] = np.minimum(lim[:, l_], ALPHA[l_, k_] / BETA[l_, k_] * phi_in[:, k_])
    f_out = s * lim
    return x - f_out + f_out @ BETA + w


def traffic_signs():
    """Sign pattern of Prop. 3: -1 where tau(k) = tau(l), k != l (both not entry links),
    +1 otherwise; the disturbance enters with +1 (eq. (56))."""
    S = np.ones((8, 8), int)
    for l_ in range(8):
        for k_ in range(8):
            if k_ != l_ and TAIL[k_] >= 0 and TAIL[k_] == TAIL[l_]:
                S[l_, k_] = -1
    return S


def traffic_disturbance():
    """The three disturbance boxes (eq. (32))."""
    out = []
    for links, ub in [((1, 3), 7.0), ((5, 6), 8.0), ((7, 8), 8.0)]:
        hi = np.zeros(8)
        hi[[i - 1 for i in links]] = ub
        out.append((np.zeros(8), hi))
    return out


def traffic_jacobian_check(n=20_000, seed=0):
    """Smallest finite-difference partial derivative dF_l/dx_k over samples, for the
    entries the sign pattern marks +1 (>= -1e-6: the pattern holds on the samples)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (n, 8)) * X_CRIT
    m = rng.integers(0, 2, (n, 2)).astype(float)
    w = np.zeros((n, 8))
    S = traffic_signs()
    worst = np.inf
    for k_ in range(8):
        e = np.zeros(8)
        e[k_] = 1e-6
        J = (traffic_F(x + e, m, w) - traffic_F(x - e, m, w)) / 2e-6
        worst = min(worst, float((J * S[:, k_]).min()))
    return worst


def traffic_abstractions():
    """((abstraction, seconds) with pairs leaving X disabled, (abstraction, seconds) with
    the source's setting that X is invariant). X is not invariant here, so the second
    abstraction's assumption is marked uncertified (its guarantee is conditional)."""
    D = sign_stable_decomposition(traffic_F, traffic_signs(), np.eye(8), W=traffic_disturbance())
    X = Box(np.zeros(8), X_CRIT)
    out = []
    for inv in (False, True):
        t = time.perf_counter()
        a = build_mixed_monotone_abstraction(
            D, X, TRAFFIC_MODES, TRAFFIC_CELLS, assume_invariant=inv
        )
        if inv:  # the setting is known to be false for this model: count only
            a.assumption = dataclasses.replace(a.assumption, certified=False)
        out.append((a, time.perf_counter() - t))
    return out


def main():
    """Print the recomputed numbers next to the source's."""
    (glo, ghi), (slo, shi) = example4()
    print("Coogan and Arcak, HSCC 2015")
    print("\nExample 4 (eq. (29)): reported [(2, 0.36), (5.423, 4)]")

    def fmt(lo, hi):
        return "[({:.6g}, {:.6g}), ({:.6g}, {:.6g})]".format(*lo[0], *hi[0])

    print(f"  decomposition (18):           {fmt(glo, ghi)}")
    print(f"  Prop. 1 from signs (14)-(17): {fmt(slo, shi)}")

    print("\nSec. 5.1 insect population model")
    mx, mn = invariance_samples()
    print(f"  X invariant on 200,000 samples: max successor / upper bound {mx:.4f}, min {mn:.4f}")
    abst, st = insect_abstraction()
    print(
        f"  cells {abst.n_states:,} (reported {INSECT_REPORTED['cells']:,}), transitions "
        f"{abst.n_transitions():,}"
    )
    print(
        f"  stuttering self-loops removed (Alg. 4, N_max 50): {int(st.sum())} (reported "
        f"{INSECT_REPORTED['stuttering']})"
    )
    bad, n_p = check_formula_40(abst, st)
    print(
        f"  formula (40) on the abstraction: {bad} of {n_p} p-cells have a violating path "
        f"(reported: verified)"
    )
    x0, xe, top, dist = insect_counterexample()
    print(f"  equilibrium x_e = ({xe[0]:.2f}, {xe[1]:.2f}, {xe[2]:.2f})")
    print(
        f"  counterexample to (40): x0 = ({x0[0]}, {x0[1]:.10f}, {x0[2]}), max x1 over 40 "
        f"steps {top:.2f} < 150, |x_40 - x_e| {'< 1e-6' if dist < 1e-6 else f'= {dist:.1e}'}"
    )
    print(f"  Fig. 4 trajectory from (0, 0, 300): x1 >= 150 first at week {fig4_first_week()}")

    print("\nSec. 5.2 traffic network")
    print(
        f"  sign pattern of Prop. 3: {int((traffic_signs() < 0).sum())} negative entries; "
        f"smallest signed partial derivative on samples {traffic_jacobian_check():.2e}"
    )
    (a_dis, t_dis), (a_inv, t_inv) = traffic_abstractions()
    print(
        f"  cells {a_inv.n_states:,} (reported {TRAFFIC_REPORTED['cells']:,}), 4 modes, 3 "
        "disturbance boxes"
    )
    print(
        f"  pairs leaving X disabled: {int(a_dis.enabled.sum())} of {a_dis.enabled.size} "
        "pairs enabled"
    )
    hull = int(np.prod(a_inv.last.astype(np.int64) - a_inv.first + 1, axis=-1).sum())
    print(
        f"  X assumed invariant (source's setting): {a_inv.n_transitions():,} transitions "
        f"(exact unions), hull boxes {hull:,}"
    )
    print(
        f"  time: {t_inv:.2f} s here, reported {TRAFFIC_REPORTED['seconds']} s (different "
        "hardware and grid)"
    )
    print("  Rabin-game synthesis (46-state automaton): not reproduced (needs milestone MS)")


if __name__ == "__main__":
    main()
