"""Pola and Tabuada, "Symbolic models for nonlinear control systems: alternating approximate
bisimulations", SIAM J. Control Optim. 48(2), 719-733, 2009 (arXiv:0707.4205), Sec. 5-6,
recomputed with ``ddma.methods.linear_symbolic``.

The paper's example (Sec. 6) is a DC motor x' = A x + B u + G v with
A = [[-R/L, -kb km/L], [1/J, -kf/J]], B = (km/L, 0)', G = (0, 1/J)', R = 2, L = 0.5,
kb = km = 0.1, kf = 0.2, J = 0.4 (as printed), X = [0, 0.6]^2, U = [0.3, 0.7],
V = [-0.02, 0.02], and the disturbance-rejection problem x(5) in X* = [0, 0.6] x [0.1, 0.6]
with eps = 0.5, tau = 5, mu = 0.3, eta = 0.15.

1. Condition (5.5): ||e^{5A}|| (infinity norm) and both readings of the parameters (the
   text says mu = 0.3, eta = 0.15; the lattice q3 = (0, 2 eta) of X = [0, 0.6]^2 and the
   radius 0.30/2 of Fig. 3 use eta = 0.3, mu = 0.15).
2. The reachable sets (5.1) of the printed system, as box hulls (support function in the
   coordinate directions, exact for measurable inputs), against the polytopes (6.3).
3. Table 1 recomputed from (5.3) with the printed labels a1..a4, b1..b3 and eta = 0.3, and
   the controller (6.5) read from the printed Table 1.
4. Whether problem (6.2) can be solved at all: from x = 0 with v = -0.02 throughout, the
   largest x2(5) over all inputs u(t) in U is below 0.1.
5. ddma's symbolic model of the printed system with the paper's parameters (labels from the
   system itself), and with finer lattices for the problems x2(5) >= 0.05 and >= 0.1; the
   refined controller is checked by exact simulation with piecewise-constant disturbances.

Run: ``python reproductions/sicon2009_pola.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from ddma.core import Box
from ddma.methods.linear_symbolic import build_linear_symbolic_model, one_step_controller

R_, L_, KB, KM, KF, J_ = 2.0, 0.5, 0.1, 0.1, 0.2, 0.4
A = np.array([[-R_ / L_, -KB * KM / L_], [1 / J_, -KF / J_]])
B = np.array([[KM / L_], [0.0]])
G = np.array([[0.0], [1 / J_]])
U, V = Box([0.3], [0.7]), Box([-0.02], [0.02])
X = Box([0.0, 0.0], [0.6, 0.6])
TAU, EPS = 5.0, 0.5

LABELS_A = np.array([[0.15, 0.525], [0.075, 0.45], [0.075, 0.375], [0.075, 0.3]])
LABELS_B = np.array([[0.0, 0.075], [0.0, 0.0], [0.0, -0.075]])
# printed Table 1: rows (a1,b1), (a1,b2), ..., (a4,b3); columns q1..q9; 0 = "-"
TABLE_1 = [
    [6, 3, 3, 3, 3, 3, 0, 0, 0],
    [6, 3, 3, 3, 3, 3, 3, 3, 3],
    [6, 3, 3, 3, 3, 3, 3, 3, 3],
    [3, 3, 3, 3, 3, 3, 3, 3, 3],
    [3, 3, 3, 3, 3, 3, 3, 3, 3],
    [2, 2, 2, 3, 3, 3, 3, 3, 3],
    [2, 3, 3, 3, 3, 3, 3, 3, 3],
    [2, 2, 2, 3, 3, 3, 3, 3, 3],
    [2, 2, 2, 2, 2, 2, 3, 3, 3],
    [2, 2, 2, 3, 3, 3, 3, 3, 3],
    [2, 2, 2, 2, 2, 2, 3, 3, 3],
    [2, 2, 2, 2, 2, 2, 2, 2, 2],
]
P_A = np.array([[0.1627, 0.5524], [0.0908, 0.2320], [0.0220, 0.2474], [0.0939, 0.5678]])
P_B = np.array([[-0.0002, 0.0862], [0.0002, -0.0862]])


def kernel(M_in, steps=20000):
    """Samples of e^{A(tau - t)} M_in on [0, tau] (midpoint rule) and the step."""
    h = TAU / steps
    t = (np.arange(steps) + 0.5) * h
    return np.array([expm(A * (TAU - s)) @ M_in for s in t])[:, :, 0], h


def support(K, h, lo, hi, d):
    """max over measurable inputs in [lo, hi] of d' int e^{A(tau-t)} M u(t) dt."""
    g = K @ d
    return float(np.sum(np.where(g > 0, hi, lo) * g) * h)


def item_1():
    nrm = float(np.max(np.abs(expm(A * TAU)).sum(1)))
    stated = nrm * EPS + 0.3 + 0.15 / 2
    lattice = nrm * EPS + 0.15 + 0.3 / 2
    print(f"(5.5): ||e^(5A)|| = {nrm:.4f}; text (mu 0.3, eta 0.15): {stated:.4f} < 0.5; "
          f"lattice (eta 0.3, mu 0.15): {lattice:.4f} < 0.5")  # fmt: skip


def item_2():
    KA, h = kernel(B)
    KB_, _ = kernel(G)
    for name, K, lo, hi, P in (("R_A", KA, 0.3, 0.7, P_A), ("R_B", KB_, -0.02, 0.02, P_B)):
        box = [(-support(K, h, lo, hi, -e), support(K, h, lo, hi, e)) for e in np.eye(2)]
        txt = ", ".join(f"x{i + 1} in [{a:.4f}, {b:.4f}]" for i, (a, b) in enumerate(box))
        ptxt = ", ".join(
            f"x{i + 1} in [{P[:, i].min():.4f}, {P[:, i].max():.4f}]" for i in range(2)
        )
        print(f"{name} of (6.1): {txt}; (6.3): {ptxt}")


def item_3():
    M = expm(A * TAU)
    eta = 0.3
    Q = [np.array([i * eta, j * eta]) for i in range(3) for j in range(3)]
    agree = 0
    for r, (a, b) in enumerate((a, b) for a in LABELS_A for b in LABELS_B):
        for col, q in enumerate(Q):
            z = M @ q + a + b
            succ = {k + 1 for k, p in enumerate(Q) if np.max(np.abs(z - p)) <= eta / 2 + 1e-9}
            printed = TABLE_1[r][col]
            agree += (printed in succ) if printed else (not succ)
    print(f"Table 1 from (5.3) with the printed labels: {agree} of 108 entries agree")
    target = {3, 6, 9}
    ustar = []
    for col in range(9):
        ok = [i + 1 for i in range(4) if all(TABLE_1[3 * i + j][col] in target for j in range(3))]
        ustar.append(ok)
    print("  U* from the printed Table 1: " + "; ".join(
        f"q{c + 1}: {{{', '.join(f'a{i}' for i in u)}}}" for c, u in enumerate(ustar)))  # fmt: skip


def item_4():
    KA, h = kernel(B)
    KB_, _ = kernel(G)
    # v = -0.02 throughout; the x2 row of e^{A(5 - t)} G keeps one sign (positive), so this
    # constant disturbance is also the worst one against every input
    g = KB_[:, 1]
    best = support(KA, h, 0.3, 0.7, np.array([0.0, 1.0])) + float(np.sum(-0.02 * g) * h)
    print(f"  x2 row of e^(A(5-t)) G: min {g.min():.3f} > 0")
    print(f"(6.2) from x = 0, v = -0.02: largest x2(5) over all inputs = {best:.4f} < 0.1: "
          "no controller solves the problem")  # fmt: skip


def simulate(ctrl, x0, rng, pieces=50):
    """Exact x(tau) under the controller's input sequence and a random piecewise-constant
    disturbance (pieces of tau/pieces, values at the ends of V)."""
    seq = ctrl.input_sequence(x0)  # (N, K, m)
    K = seq.shape[1]
    out = x0.copy()
    hu = TAU / K
    Phi = expm(A * hu)
    Gam = np.linalg.solve(A, Phi - np.eye(2)) @ B
    for k in range(K):
        out = out @ Phi.T + seq[:, k, :] @ Gam.T
    hv = TAU / pieces
    Phv = expm(A * hv)
    Gv = np.linalg.solve(A, Phv - np.eye(2)) @ G
    d = np.zeros_like(out)
    for _ in range(pieces):
        v = rng.choice([-0.02, 0.02], size=(len(x0), 1))
        d = d @ Phv.T + v @ Gv.T
    return out + d


def item_5():
    m = build_linear_symbolic_model(A, B, G, U, V, X, eta_x=0.3, eta_u=0.15, eps=EPS, tau=TAU)
    c = one_step_controller(m, Box([-np.inf, 0.1], [np.inf, np.inf]))
    print(
        "ddma, paper parameters (eta_x 0.3, eta_u = eta_w 0.15, eps 0.5): "
        f"{m.n_states} states, {m.n_controls} control and {m.n_disturbances} disturbance "
        f"labels, relation status {m.guarantee.status}; x2(5) >= 0.1 certified at "
        f"{c.n_winning} states"
    )
    rng = np.random.default_rng(0)
    for thr in (0.05, 0.1):
        m = build_linear_symbolic_model(A, B, G, U, V, X, eta_x=0.01, eta_u=0.002, tau=TAU)
        c = one_step_controller(m, Box([-np.inf, thr], [np.inf, np.inf]))
        xs = rng.uniform(X.lo, X.hi, (20000, 2))
        inside = c.contains(xs)
        msg = (
            f"ddma, eta_x 0.01, eta_u = eta_w 0.002 (eps {m.eps:.4f}), x2(5) >= {thr}: "
            f"{c.n_winning} of {m.n_states} states, {inside.mean():.3f} of X certified"
        )
        if inside.any():
            y = simulate(c, xs[inside], rng)
            msg += f"; simulated min x2(5) = {y[:, 1].min():.4f}"
        print(msg)


if __name__ == "__main__":
    item_1()
    item_2()
    item_3()
    item_4()
    item_5()
