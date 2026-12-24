"""Samari, Zaker and Lavaei, "Abstraction-based control of unknown continuous-space models with
just two trajectories", L4DC 2025, PMLR 283, 1167-1179 (read in the published version and as
arXiv:2412.03892v1, which alone prints the system), Sec. 4, recomputed with
``ddma.methods.data_interface``.

    x1' = x1 + 0.2 x2,    x2' = x2 + 0.2 (x1^2 + u),    u in [-2.5, 2.5].

1. The printed design (P, Theta, feedback) against conditions (14a)-(14c), with two recordings of
   nine transitions, and with one.
2. The printed numbers psi, psi_bar, epsilon against the formulas of the paper.
3. What the printed precision certifies for the two problems of the paper.
4. Safety in [-0.5, 0.5]^2 certified from the first recording, with the printed P and with
   ddma's design; simulated from the start of Fig. 1.
5. The reach-while-avoid problem of Fig. 2 in the same way.
6. Theorem 2 without a condition on the input: a counterexample on the paper's example.
7. The error term of Remark 8: a counterexample.
8. How many experiments the paper's construction of the symbolic model needs.

The recordings are ddma's own (the paper prints none).

Run: ``python reproductions/l4dc2025_samari.py``.
"""

from __future__ import annotations

import numpy as np

from ddma import benchmarks
from ddma.catalogue._reach import lattice_reach
from ddma.methods.data_interface import (
    build_interface_model,
    design_interface,
    given_interface,
    interface_safety_controller,
    record,
    source_conditions,
    source_precision,
)
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis

# printed in the paper, Sec. 4
P = np.array([[5.5818, 1.6117], [1.6117, 6.1267]])
THETA = np.array([[0.1837, -0.0157], [-0.0487, 0.0135]])
K = np.array([[-1.2495, -4.9773]])
MU, DELTA, GAMMA, ETA1 = 0.01, 1e-3, 0.99, 0.99
PSI, PSI_BAR, EPS = 0.0014, 0.1414, 0.1831

BASIS = MonomialBasis(np.array([[1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]), 2)
SAFE = benchmarks.get("polynomial_samari")
REACH = benchmarks.get("polynomial_samari_reach")
U = SAFE.sets["U"]
INPUTS = np.linspace(-2.5, 2.5, 51)[:, None]
FIG1_START, FIG2_START = (0.355, 0.195), (-0.82, -0.63)  # read off the figures


def step(x, u):
    return SAFE.system.step(np.atleast_2d(x), np.atleast_2d(u))


def recording(x0, seed, T=9):
    u = np.random.default_rng(seed).uniform(-2.5, 2.5, (T, 1))
    x = [np.array(x0, float)]
    for t in range(T):
        x.append(step(x[-1], u[t])[0])
    x = np.array(x)
    return record(x[:-1], u, x[1:], BASIS)


def item_1(first, second):
    d = given_interface(first, K, P)
    miss = np.max(np.abs(THETA - d.F @ np.linalg.inv(P)))
    two, one = source_conditions(d, GAMMA, MU, second), source_conditions(d, GAMMA, MU)
    for name, c in (("two recordings", two), ("one recording ", one)):
        worst = max(max(c[k].values()) for k in ("first", "second"))
        print(
            f"1. {name}: (14a), (14b) hold with error below 1e-9: {worst < 1e-9}; smallest "
            f"eigenvalue in (14c) {c['min_eigenvalue']:.5f}"
        )
    print(
        f"   feedback on x1^2, x1 x2, x2^2: {np.round(d.K_nl[0], 6) + 0.0} (printed -1, 0, 0); "
        f"largest difference to the printed Theta {miss:.5f}; contraction factor "
        f"{d.certificate.rate:.4f}"
    )
    return d


def item_2(d):
    s = source_precision(P, DELTA, GAMMA, MU, ETA1)
    print(
        f"2. alpha {s['alpha']:.4f} (printed 4.2197), psi {s['psi']:.3e} (printed {PSI}), "
        f"psi_bar {s['psi_bar']:.4f} (printed {PSI_BAR}), epsilon {s['epsilon']:.4f} "
        f"(printed {EPS})"
    )
    print(
        f"   from the printed psi: psi_bar {PSI / ((1 - GAMMA) * ETA1):.4f}, "
        f"epsilon {np.sqrt(PSI / ((1 - GAMMA) * ETA1) / s['alpha']):.4f}"
    )
    c = d.certificate
    print(f"   ddma's bound with the same P: {c.alpha_hi * DELTA / c.alpha_lo / (1 - c.rate):.4f}")


def item_3(first, d):
    half = np.sqrt(PSI_BAR * np.diag(np.linalg.inv(P)))
    t = REACH.spec.sets["target"]
    print(
        f"3. the printed relation allows errors up to {half.round(3)} per state; half the width of "
        f"the target is {(t.hi[0] - t.lo[0]) / 2:.2f}"
    )
    m = build_interface_model(first, d, INPUTS, REACH.sets["X"], U, eps=EPS)
    ctrl, _ = lattice_reach(m, REACH)
    m1 = build_interface_model(first, d, INPUTS, SAFE.sets["X"], U, eps=EPS)
    c1 = interface_safety_controller(m1, SAFE.sets["X"])
    inside = c1.contains(np.array([FIG1_START]))[0]
    print(
        f"   with that precision {int(ctrl.domain.sum())} lattice points can reach the target; "
        f"safety is certified for {c1.contains(grid(SAFE)).mean():.3f} of the set, "
        f"start of Fig. 1 included: {inside}"
    )


def grid(b, n=101):
    X = b.sets["X"]
    ax = [np.linspace(lo, hi, n) for lo, hi in zip(X.lo, X.hi, strict=True)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)


def item_4(designs):
    X = SAFE.sets["X"]
    for name, d in designs.items():
        m = build_interface_model(d.recording, d, INPUTS, X, U, eta=DELTA)
        c = interface_safety_controller(m, X)
        x, big, worst = np.array([FIG1_START]), 0.0, 0.0
        for _ in range(50):
            u = c.safe_input(x)
            big, x = max(big, np.abs(u).max()), step(x, u)
            worst = max(worst, np.abs(x).max())
        print(
            f"4. {name}: {m.n_states} lattice points, epsilon {m.eps:.4f}, safety certified for "
            f"{c.contains(grid(SAFE)).mean():.3f} of the set; 50 steps from the start of Fig. 1 "
            f"stay in the set: {worst <= 0.5}, inputs in U: {big <= 2.5}"
        )


def item_5(designs):
    X0 = REACH.sets["X0"]
    for name, d in designs.items():
        m = build_interface_model(d.recording, d, INPUTS[::2], REACH.sets["X"], U, eta=0.002)
        ctrl, tr = lattice_reach(m, REACH)
        corners = np.array([[a, b] for a in np.linspace(X0.lo[0], X0.hi[0], 9)
                            for b in np.linspace(X0.lo[1], X0.hi[1], 9)])  # fmt: skip
        won = np.mean([tr.start(x) is not None for x in corners])
        xs, us, _ = tr.closed_loop(np.array(FIG2_START), lambda x, u, rng: step(x, u)[0], 60)
        xs, us = np.array(xs), np.array(us)
        S = REACH.spec.sets
        hit = np.all((xs >= S["target"].lo) & (xs <= S["target"].hi), axis=1)
        first = int(np.argmax(hit)) if hit.any() else None
        met = xs[: None if first is None else first + 1]
        bad = np.any(np.all((met >= S["avoid"].lo) & (met <= S["avoid"].hi), axis=1))
        print(
            f"5. {name}: {m.n_states} lattice points, epsilon {m.eps:.4f}, {won:.2f} of the start "
            f"set certified; from the start of Fig. 2 the target is reached: {bool(hit.any())}, "
            f"obstacle met: {bool(bad)}, inputs in U: {bool(np.abs(us).max() <= 2.5)}"
        )


def item_6():
    def S(e):
        return float(e @ P @ e)

    x, q, v = np.array([0.0, -0.5]), np.zeros(2), 2.5
    succ_q = step(q, v)[0]
    values = [S(step(x, u)[0] - succ_q) for u in np.linspace(-2.5, 2.5, 501)]
    # rounding the model's successor moves it by at most delta
    low = (np.sqrt(min(values)) - np.sqrt(np.linalg.eigvalsh(P)[-1]) * DELTA) ** 2
    print(
        f"6. x = (0, -0.5), model at 0 with input 2.5: the interface asks for the input "
        f"{v + float((K @ x)[0]):.2f}; for every input in U, S of the successors is at least "
        f"{low:.4f}, allowed {GAMMA * S(x - q) + PSI:.4f}"
    )
    x = np.array([0.0, -0.1519])
    values = [S(step(x, u)[0] - succ_q) for u in np.linspace(-2.5, 2.5, 501)]
    low = (np.sqrt(min(values)) - np.sqrt(np.linalg.eigvalsh(P)[-1]) * DELTA) ** 2
    print(
        f"   x = (0, -0.1519) is related to 0 (S = {S(x - q):.4f} <= {PSI_BAR}); after the step S "
        f"is at least {low:.4f}"
    )


def item_7():
    # x+ = x + u, k(x) = -x, P = 1; states 2 Z in [-5, 5], inputs {-3.01, 3.01}, U = [-3.01, 3.01]
    # delta: 1 as the largest distance to a lattice point, 2 as the diameter of a cell (Def. 2)
    beta, mu = 3.01, 100.0
    lattice, uh = np.arange(-4, 5, 2.0), np.array([-beta, beta])
    nxt = lattice[np.abs(uh[:, None] - lattice).argmin(axis=1)]
    S = np.min((0.0 - nxt) ** 2)
    print(
        f"7. x+ = x + u at x = 0 with input 0: S of the successors is {S:.2f} for the best model "
        f"input; Remark 8 allows {(1 + 1 / mu) * (beta**2 + 1):.2f} (delta = 1) or "
        f"{(1 + 1 / mu) * (beta**2 + 4):.2f} (delta = 2); with the cross term and delta = 1: "
        f"{(1 + 1 / mu) * (beta + 1) ** 2:.2f}"
    )


def item_8():
    # square lattice with every state at most delta away from a point: spacing sqrt(2) delta
    n = (np.floor(1 / (np.sqrt(2) * DELTA)) + 1) ** 2
    print(
        f"8. one experiment per lattice point and input: about {n:.1e} for each symbolic input on "
        f"[-0.5, 0.5]^2 (the paper counts 18 samples); ddma needs {len(BASIS) + 1} transitions"
    )


if __name__ == "__main__":
    one, two = recording((0.1, -0.2), 1), recording((-0.3, 0.1), 2)
    printed = item_1(one, two)
    item_2(printed)
    item_3(one, printed)
    both = {"printed design": printed, "ddma's design ": design_interface(one)}
    item_4(both)
    item_5(both)
    item_6()
    item_7()
    item_8()
