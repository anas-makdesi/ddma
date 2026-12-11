"""Tran, Nguyen, Xiang and Johnson, "Order-reduction abstractions for safety verification of
high-dimensional linear systems", Discrete Event Dyn. Syst. 27(2), 2017 (read as
arXiv:1602.06417): balanced truncation of the SLICOT benchmarks with the error bounds of
Table 4, recomputed with ``ddma.methods.reduction``.

1. **Theorem 3 (input part e2), Table 4 "theoretical bound".** e2 = 2 sum_{j>k} (2j - 1)
   sigma_j ||u||_inf with ||u||_inf = 1 (the inputs of Table 3 have largest entry 1). It
   depends only on the Hankel singular values, so it is recomputed for the building (n = 48),
   the international space station (ISS, n = 270), the PDE (n = 84) and the FOM (n = 1006)
   models of Chahlaoui and Van Dooren (2002), and for the 28-dimensional helicopter of the
   SpaceEx examples (Frehse et al. 2011; matrices from ReachabilityModels.jl, MIT licence;
   the outputs y = (x_2, x_3) are inferred, see ``HELI_OUTPUTS``). The motor control
   system is not reproduced: the paper prints no description or matrices and its model
   files (verivital.com/hyst/pass-orderreduction) were not reachable. The helicopter's
   sigma_28 / sigma_1 is about 5e-9, so its Thm. 3 tail sum (k = 20: 0.0017 or 0.0018) and
   whether Thm. 1 is refused as numerically singular depend on the LAPACK build; these
   lines are printed only with ``--helicopter`` and checked in tests/test_reduction.py
   with tolerances (its worst-case lines in item 3 are stable and always printed).
   Tran et al. quote the constant 2j - 1 from Obinata and Anderson (not read by ddma); the
   published bound of Lam and Anderson
   (1992, Cor. 3.1) has 4j - 3, which ddma uses by default and prints next to it. ddma's
   own bound uses the largest Euclidean norm of an input (the norm of Lam and Anderson's
   L1 bound), which differs from the largest entry for the ISS.

2. **Theorem 1 (initial-state part e1), Table 4 "theoretical bound".** The printed statement
   e1_i <= lambda_max(Cbar_i^T Cbar_i) sup ||xbar_0|| lacks a square root: its proof bounds
   e1_i^2 by that product, and Table 4 uses the square root (building: 0.083, 0.078, 0.073
   recomputed with the root; without it 0.015, 0.013, 0.012). Theorem 1 needs the full
   balancing transformation, so nonsingular Gramians: for ISS, PDE and FOM the smallest
   Hankel singular value is below 1e-22 times the largest, and ddma refuses (Table 4's
   values there depend on how MATLAB handled the singular Gramians).

3. **The simulation-based e2 (Table 4 "mixed bound", after Han and Krogh 2004) is not an
   upper bound.** For the input box U of Table 3 and x(0) = 0, the output error at a time T
   (T = 20 s, the paper's verification horizon t_f) is maximised over inputs held constant
   on steps of length h by u = c +/- r following the
   sign of the sampled error impulse response (exact for that input class). The script
   prints that worst error next to the reported e2: it is larger for the building, the FOM
   and the ISS at k = 10 (up to about 8 times; at k = 25 on the first ISS output only), and
   for the ISS it is also larger than the bound (the paper's delta = 1e-3 times
   0.44, 0.28, 0.30) used in its ISS safety verification. One input is replayed by
   simulating the full and the reduced system separately. (literature errata)

4. **ddma's sound alternative**, in discrete time: the building model sampled at 0.1 s
   (exact zero-order hold), reduced to k = 6, 15, 25, with X0 and U of Table 3 and
   ``peak_error_bound(method="exact_sum")``; compared with the worst error reached by the
   explicit worst-case input (the bound is at most 14 % above it). These numbers hold at the
   sampling times for inputs held constant between them, a different setting from Table 4.

Run:  python reproductions/deds2017_tran.py [--quick]   (about 1 min; --quick skips the FOM
      worst-case search)
"""

from __future__ import annotations

import os

import numpy as np
import scipy.linalg as la

import ddma.benchmarks
from ddma.core import Box, ContinuousTime, LinearSystem
from ddma.methods.reduction import (
    balanced_truncation,
    hankel_singular_values,
    peak_error_bound,
    tran2017_bound,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(ddma.benchmarks.__file__), "data")  # SLICOT models (BSD-3)

#: Table 4, "theoretical bound" e2 and e1 and "mixed bound" (simulation) e2, per k
TABLE4 = {
    "building": {
        "e2_thm3": {25: 0.0072, 15: 0.084, 6: 0.21},
        "e1_thm1": {25: [0.083], 15: [0.078], 6: [0.073]},
        "e2_sim": {25: [6.2e-05], 15: [0.00044], 6: [0.00025]},
    },
    "iss": {
        "e2_thm3": {25: 0.47, 10: 1.7},
        "e1_thm1": {25: [0.00043, 0.00026, 0.00026], 10: [0.00042, 0.00022, 0.00021]},
        "e2_sim": {25: [2.1e-05, 0.001, 4.6e-05], 10: [2.4e-05, 5.6e-05, 9e-05]},
    },
    "pde": {
        "e2_thm3": {30: 5e-12, 20: 5.4e-12, 10: 2.7e-11, 6: 5.5e-06},
        "e1_thm1": {30: [1.0], 20: [1.0], 10: [0.92], 6: [0.89]},
        "e2_sim": {30: [5.6e-14], 20: [3.5e-14], 10: [9.8e-13], 6: [3.5e-07]},
    },
    "helicopter": {
        "e2_thm3": {20: 0.0017, 16: 0.029, 10: 1.0},
        "e1_thm1": {20: [0.28, 0.95], 16: [0.28, 0.95], 10: [0.27, 0.93]},
        "e2_sim": {20: [5.7e-05, 3.2e-05], 16: [0.0007, 0.00087], 10: [0.021, 0.031]},
    },
    "fom": {
        "e2_thm3": {20: 1.1e-05, 15: 0.0065, 10: 2.2},
        "e1_thm1": {20: [1.3], 15: [1.3], 10: [1.3]},
        "e2_sim": {20: [2.7e-07], 15: [0.00021], 10: [0.1]},
    },
}
#: helicopter outputs y = (x_2, x_3) (1-based), inferred: the paper does not print C. Among
#: all pairs of state coordinates, only this pair gives Table 4's Thm. 3 e2 (0.0018, 0.029,
#: 1.0 against 0.0017, 0.029, 1) and its Thm. 1 e1 (0.28/0.95, 0.28/0.94, 0.27/0.93 against
#: 0.28/0.95, 0.28/0.95, 0.27/0.93); x_2 and x_3 are also the coordinates that vary in X0.
HELI_OUTPUTS = (2, 3)
#: the bound used in the ISS case study (Sec. 6), k = 10: theoretical e1 + simulation e2
ISS_CASE_DELTA = 1e-3 * np.array([0.44, 0.28, 0.30])


def _load(name):
    if name == "fom":  # defined by formulas in Chahlaoui and Van Dooren (2002), FOM example
        A = la.block_diag(
            *[np.array([[-1.0, w], [-w, -1.0]]) for w in (100.0, 200.0, 400.0)],
            -np.diag(np.arange(1.0, 1001.0)),
        )
        b = np.concatenate([np.full(6, 10.0), np.ones(1000)])
        return A, b[:, None], b[None, :]
    d = np.load(os.path.join(DATA, f"{name}.npz"))
    if name == "helicopter":  # ReachabilityModels.jl (MIT); outputs inferred, see HELI_OUTPUTS
        C = np.zeros((2, d["A"].shape[0]))
        C[[0, 1], [HELI_OUTPUTS[0] - 1, HELI_OUTPUTS[1] - 1]] = 1.0
        return d["A"], d["B"], C
    return d["A"], d["B"], d["C"]


def _boxes(name, n):
    """X0 and U of Table 3 (1-based indices there)."""
    lo, hi = np.zeros(n), np.zeros(n)
    if name == "building":
        lo[:10], hi[:10] = 2e-4, 2.5e-4
        lo[24], hi[24] = -1e-4, 1e-4
        U = Box(np.array([0.8]), np.array([1.0]))
    elif name == "iss":
        lo[:], hi[:] = -1e-4, 1e-4
        U = Box(np.array([0.0, 0.8, 0.9]), np.array([0.1, 1.0, 1.0]))
    elif name == "helicopter":
        lo[[0, 3, 4, 5, 6]] = hi[[0, 3, 4, 5, 6]] = 0.1
        lo[1], hi[1], lo[2], hi[2] = 0.098, 0.11, 0.098, 0.102
        U = Box(-np.ones(6), np.ones(6))
    elif name == "pde":
        lo[63:80], hi[63:80] = 1e-3, 1.5e-3
        lo[80:84], hi[80:84] = -2e-3, -1.5e-3
        U = Box(np.array([0.5]), np.array([1.0]))
    else:  # fom
        lo[:400], hi[:400] = -1e-4, 1e-4
        lo[400:800], hi[400:800] = 2e-4, 2.5e-4
        U = Box(np.array([-1.0]), np.array([1.0]))
    return Box(lo, hi), U


def _system(name, time=None):
    A, B, C = _load(name)
    n, m = B.shape
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=_boxes(name, n)[1],
        time=ContinuousTime() if time is None else time,
        name=name,
    )


def _fmt(v):
    v = np.atleast_1d(v)
    return "(" + ", ".join(f"{x:.2g}" for x in v) + ")"


def zoh(A, B, h):
    """Exact zero-order-hold discretisation (A_d, B_d) of x' = A x + B u with step h."""
    n, m = B.shape
    E = la.expm(np.block([[A, B], [np.zeros((m, n + m))]]) * h)
    return E[:n, :n], E[:n, n:]


def _zoh_sparse(A, B, h):
    """ZOH of a stable x' = A x + B u keeping A's sparsity (block-diagonal FOM):
    A_d = expm(A h), B_d = A^{-1} (A_d - I) B."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    As = sp.csc_matrix(A)
    Ad = spla.expm(As * h)
    Bd = spla.spsolve(As, (Ad - sp.identity(A.shape[0], format="csc")) @ B)
    return sp.csr_matrix(Ad), np.asarray(Bd).reshape(B.shape)


def worst_error_ct(bt, U, h, T):
    """Largest |y_i(T) - y_r,i(T)| from x(0) = 0 over inputs in U held constant on steps of
    length h: |sum_l psi_l c| + sum_l |psi_l| r with psi_l = Cbar_i Ad^l Bd (exact for that
    input class). Returns (value per output, the maximising input sequence per output)."""
    c, r = bt.concrete, bt.reduced
    sparse = np.count_nonzero(c.A) < 0.05 * c.A.size
    Ad, Bd = _zoh_sparse(c.A, c.B, h) if sparse else zoh(c.A, c.B, h)
    Ard, Brd = zoh(r.A, r.B, h)
    N = int(round(T / h))
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    row, rowr = c.C.astype(float).copy(), -r.C.astype(float).copy()
    psi = np.empty((N, c.C.shape[0], c.n_u))
    AdT = Ad.T.tocsr() if sparse else None
    for step in range(N):
        psi[step] = row @ Bd + rowr @ Brd
        row = (AdT @ row.T).T if sparse else row @ Ad
        rowr = rowr @ Ard
    s = np.einsum("lij,j->i", psi, cu)
    worst = np.abs(s) + np.einsum("lij,j->i", np.abs(psi), ru)
    # input at step l (applied on [l h, (l + 1) h]) uses psi_{N - 1 - l}
    sign_s = np.where(s >= 0, 1.0, -1.0)[:, None, None]
    inputs = cu + sign_s * np.sign(psi[::-1].transpose(1, 0, 2)) * ru
    return worst, inputs


def replay(bt, inputs, h):
    """Simulate the full and the reduced system separately (exact ZOH) from 0 under one input
    sequence; returns |y(T) - y_r(T)|."""
    c, r = bt.concrete, bt.reduced
    Ad, Bd = zoh(c.A, c.B, h)
    Ard, Brd = zoh(r.A, r.B, h)
    x, xr = np.zeros(c.n_x), np.zeros(r.n_x)
    for u in inputs:
        x, xr = Ad @ x + Bd @ u, Ard @ xr + Brd @ u
    return np.abs(c.C @ x - r.C @ xr)


def part1_2(names=("building", "iss", "pde", "fom")):
    print("Table 4, theoretical bound (Theorems 1 and 3)")
    for name in names:
        tab = TABLE4[name]
        sysm = _system(name)
        X0, U = _boxes(name, sysm.n_x)
        hsv = hankel_singular_values(sysm)
        for k, rep in tab["e2_thm3"].items():
            try:
                bt = balanced_truncation(sysm, k)
            except ValueError as e:
                print(f"  {name:8s} k={k:2d}  refused: {e} (reported e2 {rep:.2g})")
                continue
            j = np.arange(k + 1, sysm.n_x + 1)
            e2 = 2 * np.sum((2 * j - 1) * bt.hsv[k:])  # with ||u||_inf = 1, as in Table 4
            lam = 2 * np.sum((4 * j - 3) * bt.hsv[k:])  # Lam and Anderson 1992, Cor. 3.1
            # two digits, as reported: the PDE values sum Hankel singular values near rounding
            # level, whose third digit differs between LAPACK builds
            line = f"  {name:8s} k={k:2d}  e2 = {e2:.2g} (reported {rep:.2g}; "
            line += f"with Lam-Anderson's 4j - 3: {lam:.2g})"
            try:
                e1 = tran2017_bound(bt, X0, U).initial_part
                sq = e1 * e1 / float(np.linalg.norm(_xbar_sup(bt, X0)))
                line += f"; e1 = {_fmt(e1)} (reported {_fmt(tab['e1_thm1'][k])}; "
                line += f"as printed, without the root: {_fmt(sq)})"
            except ValueError:
                line += "; e1: Gramians numerically singular, Theorem 1 not applicable"
            print(line)
        ratio = hsv[-1] / hsv[0]
        text = f"{ratio:.1e}" if ratio > 1e-12 else "below 1e-12"
        print(f"  {name:8s} sigma_n / sigma_1 = {text}")


def _xbar_sup(bt, X0):
    _P, _Q, Lc, Lo, Uo, s, Zt = bt._full
    H = ((Lo @ Uo) * s**-0.5).T
    M = np.vstack([H, H[: bt.order]])
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    return np.abs(M @ cx) + np.abs(M) @ rx


#: step and horizon of the worst-case search per benchmark (inputs held on steps of h); the
#: horizon is the paper's t_f = 20 s (Sec. 6), the time over which it verifies safety
SEARCH = {
    "building": (0.01, 20.0),
    "helicopter": (0.01, 20.0),
    "iss": (0.01, 20.0),
    "fom": (2e-4, 20.0),
}


def part3(quick=False):
    print("\nTable 4, simulation-based e2 vs the error reached by a worst-case input (x0 = 0)")
    replayed = None
    for name, (h, T) in SEARCH.items():
        if quick and name == "fom":
            print("  fom: skipped (--quick)")
            continue
        sysm = _system(name)
        U = _boxes(name, sysm.n_x)[1]
        for k, rep in TABLE4[name]["e2_sim"].items():
            bt = balanced_truncation(sysm, k)
            worst, inputs = worst_error_ct(bt, U, h, T)
            ratio = worst / np.asarray(rep)
            print(
                f"  {name:8s} k={k:2d}  worst error {_fmt(worst)} vs reported e2 {_fmt(rep)}:"
                f" {_fmt(ratio)} times"
            )
            if name == "iss" and k == 10:
                replayed = (bt, inputs, h, worst)
    bt, inputs, h, worst = replayed
    i = 1  # second output
    sim = replay(bt, inputs[i], h)[i]
    print(
        f"  ISS k=10, output 2, input replayed on the two systems: |y - y_r| = {sim:.3g} at "
        f"T (closed form {worst[i]:.3g})"
    )
    over = worst > ISS_CASE_DELTA
    print(
        f"  ISS case study bound delta = {_fmt(ISS_CASE_DELTA)}: exceeded on outputs "
        f"{[int(j) + 1 for j in np.flatnonzero(over)]}"
    )


def part4():
    print("\nddma exact-sum bound, building sampled at 0.1 s (exact ZOH), X0 and U of Table 3")
    A, B, C = _load("building")
    Ad, Bd = zoh(A, B, 0.1)
    from ddma.core import DiscreteTime

    n = A.shape[0]
    X0, U = _boxes("building", n)
    sysd = LinearSystem(
        A=Ad,
        B=Bd,
        C=C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=U,
        time=DiscreteTime(period=0.1),
        name="building (sampled)",
    )
    for k in (25, 15, 6):
        bt = balanced_truncation(sysd, k)
        b = peak_error_bound(bt, X0, U)
        reached = _attained_dt(bt, X0, U, b.steps)
        print(
            f"  k={k:2d}  epsilon = {b.epsilon[0]:.4g} (initial/constant part "
            f"{b.initial_part[0]:.3g}, varying input {b.input_part[0]:.3g}; {b.steps} exact "
            f"steps), worst error reached {reached:.4g} ({reached / b.epsilon[0]:.1%} of epsilon)"
        )


def _attained_dt(bt, X0, U, N):
    """max over t <= N of the error reached by the worst initial corner and inputs at t."""
    Ab, Bb, Cb = bt.error_system()
    n = bt.concrete.n_x
    M = np.vstack([np.eye(n), bt.W.T])
    cx, rx = (X0.lo + X0.hi) / 2, (X0.hi - X0.lo) / 2
    cu, ru = (U.lo + U.hi) / 2, (U.hi - U.lo) / 2
    zin = la.solve(np.eye(Ab.shape[0]) - Ab, Bb @ cu)
    d, zc = Cb @ zin, M @ cx - zin
    row, best, acc = Cb[0].copy(), 0.0, 0.0
    for _t in range(N + 1):
        first = abs(row @ zc + d[0]) + np.abs(row @ M) @ rx
        best = max(best, first + acc)
        acc += np.abs(row @ Bb) @ ru  # sum over s < t of |phi(s) B| r, for the next t
        row = row @ Ab
    return best


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="skip the FOM worst-case search")
    ap.add_argument(
        "--helicopter",
        action="store_true",
        help="also print the helicopter's Thm. 1 and Thm. 3 values (LAPACK-dependent)",
    )
    args = ap.parse_args()
    part1_2()
    if args.helicopter:
        print("\nHelicopter (outputs inferred, HELI_OUTPUTS); values depend on the LAPACK build:")
        part1_2(("helicopter",))
    part3(args.quick)
    part4()


if __name__ == "__main__":
    main()
