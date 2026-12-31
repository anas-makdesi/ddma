"""Write reference_growth_bound.json: data-driven growth bounds (Ajeleye et al. 2023, M2.1).

Run from the repository root:  python matlab/tests/make_reference_growth_bound.py
run_growth_bound_tests.m computes the same sub-cell points, bias terms, fitted matrices and
abstractions with ddma.subcell_points, ddma.bias_term, ddma.fit_growth_matrix and
ddma.build_growth_bound_abstraction and compares them with these values. The simulator is
deterministic (a fixed disturbance pattern), so both languages see the same data. Cell
arrays are written in MATLAB's column-major cell order.
"""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.growth_bound import (
    LipschitzBounds,
    bias_term,
    build_growth_bound_abstraction,
    fit_growth_matrix,
    subcell_points,
)

A = np.array([[-0.5, 0.3], [0.1, -0.4]])
TAU = 0.2
LAM = np.array([0.2, 0.2])


def system():
    """Flow matrices of dx/dt = A x + w + u-shift and the deterministic simulator."""
    P = expm(A * TAU)
    G = np.linalg.solve(A, P - np.eye(2))

    def sim(x, u):  # disturbance pattern in [-LAM, LAM], the same in run_growth_bound_tests.m
        w = LAM * np.sin(7.0 * x + 3.0 * x[:, ::-1])
        return x @ P.T + w @ G.T + u

    return P, G, sim


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def reference() -> dict:
    P, G, sim = system()
    out = {"A": A.tolist(), "tau": TAU, "lam": LAM.tolist(), "P": P.tolist(), "G": G.tolist()}
    out["subcell"] = subcell_points([0, 1], [1, 3], 4).tolist()
    out["subcell3"] = subcell_points([0, 0, 0], [1, 2, 3], 2).tolist()
    out["bias_paper"] = bias_term(1.1697, 1.21, 0.05, [0.15, 0.15, 0.015], "paper").tolist()
    out["bias_corrected"] = bias_term(1.0, 1.0, 0.1, [0.2, 0.1], "corrected").tolist()
    # one fit with and one without the corrected distances
    pts = subcell_points([0, 0], [1, 1], 4)
    Xp = sim(pts, np.zeros(2))
    rho = np.array([0.02, 0.02])
    out["fit_X"], out["fit_Xp"] = pts.tolist(), Xp.tolist()
    out["fit_theta"] = fit_growth_matrix(pts, Xp, LAM, TAU, rho).tolist()
    out["fit_theta_d"] = fit_growth_matrix(pts, Xp, LAM, TAU, rho, d=0.05).tolist()
    # abstractions on a 16 x 16 grid, two inputs, k = 3, both biases
    X = RectangularPartition.uniform([-1, -1], [1, 1], [16, 16])
    inputs = np.array([[0.0, 0.0], [0.05, -0.05]])
    lip = LipschitzBounds(np.abs(P).sum(1).max(), np.abs(G).sum(1).max())
    out["inputs"], out["L_x"], out["L_w"] = inputs.tolist(), lip.L_x, lip.L_w
    for bias in ("corrected", "paper"):
        ab = build_growth_bound_abstraction(sim, X, inputs, LAM, TAU, lip, k=3, bias=bias)
        out[bias] = {
            "theta": to_matlab_order(ab.theta, X.shape).tolist(),
            "reach": to_matlab_order(ab.reach, X.shape).tolist(),
            "center_succ": to_matlab_order(ab.center_succ, X.shape).tolist(),
            "enabled": to_matlab_order(ab.enabled, X.shape).astype(int).tolist(),
            "first": to_matlab_order(ab.first, X.shape).tolist(),
            "last": to_matlab_order(ab.last, X.shape).tolist(),
            "n_transitions": ab.n_transitions(),
            "n_samples": ab.n_samples,
            "status": ab.guarantee.status,
        }
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_growth_bound.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
