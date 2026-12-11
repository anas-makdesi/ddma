"""Write reference_symbolic.json: growth bound of Thm. VIII.5 and the grid abstraction of
Reissig, Weber, Rungger 2017 (ddma.methods.symbolic).

Run from the repository root:  python matlab/tests/make_reference_symbolic.py
run_symbolic_tests.m computes the same Lipschitz matrix, growth radii and abstraction with
ddma.lipschitz_matrix, ddma.lipschitz_growth_bound and ddma.build_symbolic_abstraction and
compares them with these values. Cell arrays are written in MATLAB's column-major order.
"""

import json
from pathlib import Path

import numpy as np

from ddma.core import Box
from ddma.methods.symbolic import LipschitzGrowthBound, build_abstraction, lipschitz_matrix

A = np.array([[-0.5, 0.4], [-0.4, -0.5]])
TAU = 0.4
W_BAR = np.array([0.02, 0.01])
INPUTS = np.array([[0.0, 0.0], [0.3, 0.0], [0.0, -0.3]])


def flow_matrices():
    """P = e^{A tau}, G = int_0^tau e^{A s} ds (Van Loan, numpy only)."""
    from ddma.methods.symbolic import _expm

    M = np.zeros((4, 4))
    M[:2, :2], M[:2, 2:] = A, np.eye(2)
    E = _expm(M * TAU)
    return E[:2, :2], E[:2, 2:]


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def reference() -> dict:
    P, G = flow_matrices()
    out = {"A": A.tolist(), "tau": TAU, "w_bar": W_BAR.tolist(), "P": P.tolist(), "G": G.tolist()}
    A_lo = np.array([[-2.0, -3.0], [0.5, -1.0]])
    A_hi = np.array([[-1.0, 1.0], [2.0, 4.0]])
    out["L_from_bounds"] = lipschitz_matrix(A_lo, A_hi).tolist()

    def L_of_u(u):
        return lipschitz_matrix(A, A) + abs(u[0]) * np.array([[0.0, 1.0], [0.0, 0.0]])

    beta = LipschitzGrowthBound(L_of_u, TAU, W_BAR)
    r = np.array([0.1, 0.2])
    out["beta"] = [beta(r, u).tolist() for u in INPUTS]
    beta_const = LipschitzGrowthBound(lipschitz_matrix(A, A), TAU, W_BAR)
    X = Box([-2.0, -2.0], [2.0, 2.0])

    def step(x, u, w):
        return x @ P.T + w @ G.T + u

    ab = build_abstraction(step, X, INPUTS, [12, 10], beta_const)
    out["inputs"] = INPUTS.tolist()
    out["radius"] = ab.radius.tolist()
    out["center_succ"] = to_matlab_order(ab.centre_successors, ab.X.shape).tolist()
    out["enabled"] = to_matlab_order(ab.enabled, ab.X.shape).astype(int).tolist()
    out["first"] = to_matlab_order(ab.first, ab.X.shape).tolist()
    out["last"] = to_matlab_order(ab.last, ab.X.shape).tolist()
    out["n_transitions"] = ab.n_transitions()
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_symbolic.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
