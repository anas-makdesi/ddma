"""Write reference_reduction.json: balanced truncation and its peak error bounds
(ddma.methods.reduction; Tran et al. 2017).

Run from the repository root:  python matlab/tests/make_reference_reduction.py
run_reduction_tests.m computes the same with ddma.balanced_truncation,
ddma.peak_error_bound, ddma.tran2017_bound and ddma.as_abstraction and compares them with
these values. The matrices of the test systems are stored here, so MATLAB needs no random
generator of Python. The signs of the balanced states depend on the SVD routine, so the
reduced matrices are compared through sign-free quantities (Markov parameters
C_r A_r^t B_r, absolute values of A_r, B_r, C_r, W, V).
"""

import json
import sys
from pathlib import Path

import numpy as np

from ddma.core import Box, ContinuousTime, DiscreteTime, LinearSystem
from ddma.methods.reduction import balanced_truncation, peak_error_bound, tran2017_bound

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproductions"))
import deds2017_tran as repro  # noqa: E402


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _dt(seed, n=8, m=2, p=2, radius=0.9):
    """The discrete-time test system of tests/test_reduction.py."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = radius * A / np.max(np.abs(np.linalg.eigvals(A)))
    return rng.normal(size=(n, m)), rng.normal(size=(p, n)), A


def _ct(seed=1, n=7):
    """The continuous-time test system of tests/test_reduction.py."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = A - (np.max(np.linalg.eigvals(A).real) + 0.5) * np.eye(n)
    return A, rng.normal(size=(n, 1)), rng.normal(size=(1, n))


def _markov(r, N=10):
    out, M = [], r.B
    for _ in range(N):
        out.append((r.C @ M).ravel().tolist())
        M = r.A @ M
    return out


def _bound(b):
    return {
        "epsilon": np.asarray(b.epsilon).tolist(),
        "initial_part": np.asarray(b.initial_part).tolist(),
        "input_part": np.asarray(b.input_part).tolist(),
        "steps": int(b.steps),
    }


def reference() -> dict:
    out = {}
    # discrete time, n = 8, k = 4, X0 and U boxes (exact-sum bound)
    B, C, A = _dt(0)
    sysm = LinearSystem(
        A=A,
        B=B,
        C=C,
        state_space=_free(8),
        input_space=Box(-np.ones(2), np.ones(2)),
        time=DiscreteTime(),
    )
    bt = balanced_truncation(sysm, 4)
    X0 = Box(np.full(8, -0.1), np.full(8, 0.2))
    U = Box(np.array([-1.0, 0.0]), np.array([1.0, 0.5]))
    out["dt"] = {
        "A": A.tolist(),
        "B": B.tolist(),
        "C": C.tolist(),
        "k": 4,
        "X0_lo": X0.lo.tolist(),
        "X0_hi": X0.hi.tolist(),
        "U_lo": U.lo.tolist(),
        "U_hi": U.hi.tolist(),
        "hsv": bt.hsv.tolist(),
        "markov": _markov(bt.reduced),
        "abs_Ar": np.abs(bt.reduced.A).tolist(),
        "abs_Br": np.abs(bt.reduced.B).tolist(),
        "abs_Cr": np.abs(bt.reduced.C).tolist(),
        "abs_W": np.abs(bt.W).tolist(),
        "abs_V": np.abs(bt.V).tolist(),
        "bound": _bound(peak_error_bound(bt, X0, U)),
    }
    # with feedthrough D, default boxes (X0 = {0}, U = input space)
    sysd = LinearSystem(
        A=A,
        B=B,
        C=C,
        D=np.ones((2, 2)),
        state_space=_free(8),
        input_space=Box(-np.ones(2), np.ones(2)),
        time=DiscreteTime(),
    )
    btd = balanced_truncation(sysd, 5)
    out["dt_feedthrough"] = {"k": 5, "bound": _bound(btd.peak_error_bound())}
    # as_abstraction of another system (seed 5), X0 = [-0.1, 0.1]^8
    B5, C5, A5 = _dt(5)
    sys5 = LinearSystem(
        A=A5,
        B=B5,
        C=C5,
        state_space=_free(8),
        input_space=Box(-np.ones(2), np.ones(2)),
        time=DiscreteTime(),
    )
    ab = balanced_truncation(sys5, 4).as_abstraction(Box(np.full(8, -0.1), np.full(8, 0.1)))
    out["abstraction"] = {
        "A": A5.tolist(),
        "B": B5.tolist(),
        "C": C5.tolist(),
        "k": 4,
        "epsilon": np.asarray(ab.relation.precision.epsilon).tolist(),
    }
    # continuous time, n = 7, k = 3 (Tran et al. 2017 bound)
    Ac, Bc, Cc = _ct()
    sysc = LinearSystem(
        A=Ac,
        B=Bc,
        C=Cc,
        state_space=_free(7),
        input_space=Box(-np.ones(1), np.ones(1)),
        time=ContinuousTime(),
    )
    btc = balanced_truncation(sysc, 3)
    X0c = Box(np.full(7, -0.1), np.full(7, 0.1))
    out["ct"] = {
        "A": Ac.tolist(),
        "B": Bc.tolist(),
        "C": Cc.tolist(),
        "k": 3,
        "hsv": btc.hsv.tolist(),
        "markov": _markov(btc.reduced),
        "bound0": _bound(peak_error_bound(btc)),
        "bound": _bound(tran2017_bound(btc, X0c)),
    }
    # the building model of Tran et al. 2017 (SLICOT), Table 4 (continuous time)
    Ab, Bb, Cb = repro._load("building")
    n = Ab.shape[0]
    X0b, Ub = repro._boxes("building", n)
    sysb = repro._system("building")
    bld = {
        "A": Ab.tolist(),
        "B": Bb.tolist(),
        "C": Cb.tolist(),
        "X0_lo": X0b.lo.tolist(),
        "X0_hi": X0b.hi.tolist(),
        "U_lo": Ub.lo.tolist(),
        "U_hi": Ub.hi.tolist(),
        "orders": [25, 15, 6],
    }
    for k in (25, 15, 6):
        btb = balanced_truncation(sysb, k)
        bld[f"k{k}"] = {
            "hsv": btb.hsv.tolist(),
            "bound": _bound(tran2017_bound(btb, X0b, Ub)),
            "bound_tran": _bound(tran2017_bound(btb, X0b, Ub, constant="tran2017")),
        }
    out["building"] = bld
    # the building sampled at 0.1 s (exact ZOH), exact-sum bound (reproduction part 4)
    Ad, Bd = repro.zoh(Ab, Bb, 0.1)
    sysbd = LinearSystem(
        A=Ad, B=Bd, C=Cb, state_space=_free(n), input_space=Ub, time=DiscreteTime(period=0.1)
    )
    btbd = balanced_truncation(sysbd, 25)
    out["building_sampled"] = {
        "A": Ad.tolist(),
        "B": Bd.tolist(),
        "k": 25,
        "bound": _bound(peak_error_bound(btbd, X0b, Ub)),
    }
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_reduction.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
