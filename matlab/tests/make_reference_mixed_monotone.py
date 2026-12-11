"""Write reference_mixed_monotone.json: box images and the abstraction of Coogan and Arcak
2015 (ddma.methods.mixed_monotone).

Run from the repository root:  python matlab/tests/make_reference_mixed_monotone.py
run_mixed_monotone_tests.m computes the same with ddma.sign_stable_decomposition,
ddma.mixed_monotone_box and ddma.build_mixed_monotone_abstraction and compares them with
these values. Cell arrays are written in MATLAB's column-major order.
"""

import json
from pathlib import Path

import numpy as np

from ddma import RectangularPartition, safety
from ddma.core import Box
from ddma.methods.mixed_monotone import build_mixed_monotone_abstraction, sign_stable_decomposition

X_SIGNS = [[1, -1], [1, 1]]
W_SIGNS = [[1, 0], [-1, -1]]
W_BOXES = [([0.0, 0.0], [0.3, 0.3])]
INPUTS = np.array([[-0.2], [0.0], [0.2]])
SYS_SIGNS = [[1, -1], [1, 1]]
SYS_W = [([-0.05, 0.0], [0.05, 0.0]), ([0.0, -0.02], [0.0, 0.03])]
EDGES = [[0.0, 0.3, 0.5, 0.9, 1.2, 1.6, 2.0], [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]]


def ex3_F(x, u, w):
    """Coogan and Arcak 2015, eq. (13)."""
    x1, x2, d1, d2 = x[:, 0], x[:, 1], w[:, 0], w[:, 1]
    return np.stack([5 * x1 - x2**3 + 5 * d1**2, x1**2 + 3 * x2 * x1 - 6 * d1 * d2], axis=1)


def sys_F(x, u, w):
    """A small mixed-monotone test system with an input and an additive disturbance."""
    return np.stack(
        [0.8 * x[:, 0] - 0.2 * x[:, 1] ** 2 + u[:, 0] + w[:, 0] + 0.3,
         0.5 * x[:, 0] + 0.4 * x[:, 1] + w[:, 1] + 0.2], axis=1,
    )  # fmt: skip


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def reference() -> dict:
    D = sign_stable_decomposition(ex3_F, X_SIGNS, W_SIGNS, W=W_BOXES)
    lo = np.array([[0.6, 0.3], [0.0, 0.0], [1.0, 0.5]])
    hi = np.array([[1.0, 1.0], [0.5, 0.2], [1.5, 2.0]])
    ylo, yhi = D.box_image(lo, hi)
    out = {"box_lo": lo.tolist(), "box_hi": hi.tolist(), "ylo": ylo.tolist(), "yhi": yhi.tolist()}
    S = sign_stable_decomposition(sys_F, SYS_SIGNS, np.eye(2), W=SYS_W)
    X = Box([0.0, 0.0], [2.0, 2.0])
    ab = build_mixed_monotone_abstraction(S, X, INPUTS, RectangularPartition(EDGES))
    shape = ab.X.shape
    out["edges"] = EDGES
    out["inputs"] = INPUTS.tolist()
    out["enabled"] = to_matlab_order(ab.enabled, shape).astype(int).tolist()
    out["first"] = to_matlab_order(ab.first, shape).tolist()
    out["last"] = to_matlab_order(ab.last, shape).tolist()
    # parts: (nQ, nP, L, n) in Python -> (nQ, nP, n, L) in MATLAB
    out["parts_first"] = np.moveaxis(to_matlab_order(ab.parts_first, shape), 2, 3).tolist()
    out["parts_last"] = np.moveaxis(to_matlab_order(ab.parts_last, shape), 2, 3).tolist()
    out["n_transitions"] = ab.n_transitions()
    out["safety_domain_size"] = int(safety(ab, np.ones(ab.n_states, bool)).domain.sum())
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_mixed_monotone.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
