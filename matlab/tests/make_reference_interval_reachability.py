"""Write reference_interval_reachability.json: the successor oracles of interval
reachability (Meyer, Devonport and Arcak: TIRA 2019 and the book 2021;
ddma.methods.interval_reachability, ddma.core.bound.oracles).

Run from the repository root:  python matlab/tests/make_reference_interval_reachability.py
run_interval_reachability_tests.m builds the same oracles with ddma.monotone_reachability,
ddma.mixed_monotone_reachability, ddma.sampled_data_mixed_monotone,
ddma.growth_bound_reachability, ddma.sensitivity_bounds_interval,
ddma.sensitivity_bounds_sampled and ddma.build_oracle_abstraction and compares boxes,
assumptions and transitions. Continuous-time boxes come from different Dormand-Prince
codes (SciPy RK45, ode45) and agree to the integration tolerance only. Cell arrays are in
MATLAB's column-major order.
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ddma import RectangularPartition, safety
from ddma.core import Box
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.methods.interval_reachability import (
    GrowthBoundReachability,
    JacobianBounds,
    MixedMonotoneReachability,
    MonotoneReachability,
    SampledDataMixedMonotone,
    decomposition_points,
    ode_flow,
    orthant_signs,
    sensitivity_bounds_interval,
    sensitivity_bounds_sampled,
)
from ddma.methods.symbolic import LipschitzGrowthBound

LO = np.array([[0.0, 0.0], [0.5, 1.0], [1.2, 0.3]])
HI = np.array([[0.4, 0.5], [1.0, 1.6], [2.0, 0.9]])
U = np.array([[0.1], [-0.2], [0.0]])
W = ([-0.05, -0.02], [0.05, 0.03])
TAU = 0.3

# linear continuous-time system with an exact flow (A, E: w enters additively)
A_LIN = np.array([[-1.0, 0.5], [0.3, -0.8]])
E_LIN = np.array([[1.0], [0.0]])
W1 = ([-0.1], [0.2])


def lin_flow_matrices():
    n, m = 2, 1
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A_LIN, E_LIN
    Ex = expm(M * TAU)
    return Ex[:n, :n], Ex[:n, n:]


def lin_exact_flow():
    P, G = lin_flow_matrices()

    def flow(x, u=None, w=None):
        x = np.atleast_2d(x)
        w = np.zeros((x.shape[0], 1)) if w is None else np.atleast_2d(w)
        return x @ P.T + w @ G.T

    flow.tau = TAU
    flow.exact = True
    return flow


def lin_f(x, u, w):
    return x @ A_LIN.T + w @ E_LIN.T


def dt_mono(x, u, w):
    """Monotone for eps = (0, 1), delta = (0, 0)."""
    return np.stack(
        [0.5 * x[:, 0] - 0.2 * x[:, 1] + u[:, 0] + w[:, 0],
         -0.3 * x[:, 0] + 0.6 * x[:, 1] - w[:, 1] + 0.1 * x[:, 1] ** 3], axis=1,
    )  # fmt: skip


def dt_mm(x, u, w):
    return np.stack(
        [0.8 * x[:, 0] - 0.2 * x[:, 1] ** 2 + 0.1 * x[:, 0] * x[:, 1] + u[:, 0] + w[:, 0] + 0.3,
         0.5 * x[:, 0] + 0.4 * x[:, 1] + w[:, 1] + 0.2], axis=1,
    )  # fmt: skip


DT_MM_B = JacobianBounds(
    [[0.8, -0.8], [0.5, 0.4]], [[1.0, 0.2], [0.5, 0.4]], np.eye(2), np.eye(2), origin="by hand"
)


def ct_mm(x, u, w):
    return np.stack(
        [-2 * x[:, 0] + 0.5 * np.sin(x[:, 1]) + w[:, 0],
         0.3 * x[:, 0] - x[:, 1] + u[:, 0]], axis=1,
    )  # fmt: skip


CT_MM_B = JacobianBounds(
    [[-np.inf, -0.5], [0.3, -np.inf]],
    [[np.inf, 0.5], [0.3, np.inf]],
    [[1.0], [0.0]],
    [[1.0], [0.0]],
)
CT_W = ([-0.1], [0.1])


def assumption(a):
    return {
        "name": a.name,
        "origin": a.origin,
        "certified": bool(a.certified),
        "results": list(a.results),
        "source": None
        if a.source is None
        else {"key": a.source.key, "location": a.source.location},
    }


def oracle(o, lo=LO, hi=HI, u=U):
    ylo, yhi = o.box_image(lo, hi, u)
    return {
        "ylo": ylo.tolist(),
        "yhi": yhi.tolist(),
        "assumption": assumption(o.assumption()),
        "sources": [{"key": c.key, "location": c.location} for c in o.sources],
        "status": o.guarantee.status,
        "conditional": o.guarantee.conditional(),
    }


def to_matlab_order(arr, shape):
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def reference() -> dict:
    out = {"lo": LO.tolist(), "hi": HI.tolist(), "u": U.tolist(), "tau": TAU}
    # decomposition points (one bounded side, both, diagonal skipped)
    J_lo = np.array([[-1.0, -np.inf, 0.5], [-2.0, 0.0, -0.3], [1.0, -np.inf, -4.0]])
    J_hi = np.array([[2.0, -1.0, np.inf], [1.0, 0.0, 0.2], [3.0, 2.0, np.inf]])
    for skip in (False, True):
        a, h = decomposition_points(J_lo, J_hi, skip_diagonal=skip)
        out[f"points_skip{int(skip)}"] = {"alpha": a.tolist(), "hat": h.astype(int).tolist()}
    out["J_lo"], out["J_hi"] = (
        np.where(np.isinf(J_lo), -1e300, J_lo).tolist(),
        np.where(np.isinf(J_hi), 1e300, J_hi).tolist(),
    )
    # orthants
    cases = {
        "mono": ([[1, -1], [-1, 1]], [[1, 0], [0, -1]], False),
        "none": ([[1, 1, -1], [1, 1, 1], [-1, 1, 1]], None, False),
        "ct_diag": ([[-1, 1], [1, -1]], [[-1], [-1]], True),
        "dt_diag": ([[-1, 1], [1, -1]], None, False),
    }
    out["orthants"] = {}
    for name, (sx, sw, ct) in cases.items():
        r = orthant_signs(sx, sw, continuous=ct)
        out["orthants"][name] = {
            "x_signs": sx,
            "w_signs": sw if sw is not None else [],
            "continuous": ct,
            "ok": r is not None,
            "eps": [] if r is None else r[0].tolist(),
            "delta": [] if r is None else r[1].tolist(),
        }
    # monotone (discrete and continuous time)
    out["dt_monotone"] = oracle(MonotoneReachability(dt_mono, [0, 1], [0, 0], W))
    lin_ode = ode_flow(lin_f, TAU)
    out["ct_monotone"] = oracle(
        MonotoneReachability(lin_ode, [0, 0], [0], W1, continuous=True), u=None
    )
    out["ct_monotone_exact"] = oracle(
        MonotoneReachability(lin_exact_flow(), [0, 0], [0], W1, continuous=True), u=None
    )
    # mixed monotone
    out["dt_mm"] = oracle(MixedMonotoneReachability(dt_mm, DT_MM_B, W))

    def local(lo, hi, u):
        return JacobianBounds(
            np.broadcast_to(DT_MM_B.x_lo, (lo.shape[0], 2, 2)),
            np.broadcast_to(DT_MM_B.x_hi, (lo.shape[0], 2, 2)),
            np.broadcast_to(np.eye(2), (lo.shape[0], 2, 2)),
            np.broadcast_to(np.eye(2), (lo.shape[0], 2, 2)),
        )

    out["dt_mm_local"] = oracle(MixedMonotoneReachability(dt_mm, local, W, n_w=2))
    out["ct_mm"] = oracle(MixedMonotoneReachability(ct_mm, CT_MM_B, CT_W, continuous=True, tau=TAU))
    ct_x = MixedMonotoneReachability(
        ct_mm, CT_MM_B, CT_W, continuous=True, tau=TAU, X=Box([0.0, 0.0], [1.5, 1.8])
    )
    out["ct_mm_X"] = oracle(ct_x)
    # sensitivities: interval analysis (exact parity) and sampling (corners only)
    J = JacobianBounds([[-1.0, 0.4], [0.2, -0.8]], [[-0.6, 0.6], [0.4, -0.5]], [[1.0], [0.0]],
                       [[1.0], [0.0]], origin="by hand")  # fmt: skip
    S = sensitivity_bounds_interval(J, TAU)
    out["sens_interval"] = {
        "x_lo": S.x_lo.tolist(), "x_hi": S.x_hi.tolist(),
        "w_lo": S.w_lo.tolist(), "w_hi": S.w_hi.tolist(), "origin": S.origin,
    }  # fmt: skip
    S3 = sensitivity_bounds_interval(J, TAU, order=6)
    out["sens_interval_order6"] = {"x_lo": S3.x_lo.tolist(), "x_hi": S3.x_hi.tolist()}
    Ss = sensitivity_bounds_sampled(lin_exact_flow(), [0, 0], [1, 1], None, W1, n_samples=0)
    out["sens_sampled"] = {
        "x_lo": Ss.x_lo.tolist(), "x_hi": Ss.x_hi.tolist(),
        "w_lo": Ss.w_lo.tolist(), "w_hi": Ss.w_hi.tolist(),
    }  # fmt: skip
    Sl = sensitivity_bounds_interval(JacobianBounds(A_LIN, A_LIN, E_LIN, E_LIN), TAU)
    out["sd_mm"] = oracle(SampledDataMixedMonotone(lin_exact_flow(), Sl, W1), u=None)
    out["sd_mm_ode"] = oracle(SampledDataMixedMonotone(lin_ode, Sl, W1), u=None)
    # growth bound
    L = np.array([[-1.0, 0.5], [0.3, -0.8]])
    gb = LipschitzGrowthBound(L, TAU, [0.2, 0.0])
    out["growth"] = oracle(
        GrowthBoundReachability(lin_exact_flow(), gb, ([-0.2], [0.2]), n_w=1), u=None
    )
    out["growth_default"] = oracle(
        GrowthBoundReachability(lin_exact_flow(), lambda r, u: 1.5 * r, ([-0.2], [0.2]), n_w=1),
        u=None,
    )
    # grid abstraction from the discrete-time mixed-monotone oracle
    edges = [[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5], [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]]
    inputs = np.array([[-0.3], [0.0], [0.2]])
    o = MixedMonotoneReachability(dt_mm, DT_MM_B, ([-0.02, -0.02], [0.02, 0.02]))
    ab = build_oracle_abstraction(
        o, Box([0.0, 0.0], [1.5, 1.5]), inputs, RectangularPartition(edges)
    )
    shape = ab.X.shape
    g = ab.as_abstraction().guarantee
    out["abstraction"] = {
        "edges": edges,
        "inputs": inputs.tolist(),
        "enabled": to_matlab_order(ab.enabled, shape).astype(int).tolist(),
        "first": to_matlab_order(ab.first, shape).tolist(),
        "last": to_matlab_order(ab.last, shape).tolist(),
        "n_transitions": ab.n_transitions(),
        "safety_domain_size": int(safety(ab, np.ones(ab.n_states, bool)).domain.sum()),
        "status": g.status,
        "sources": [{"key": c.key, "location": c.location} for c in g.sources],
        "method": ab.as_abstraction().method.name,
    }
    return out


if __name__ == "__main__":
    path = Path(__file__).with_name("reference_interval_reachability.json")
    path.write_text(json.dumps(reference(), indent=1) + "\n")
    print(f"wrote {path}")
