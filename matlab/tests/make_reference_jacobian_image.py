"""Write reference_jacobian_image.json: box images and the abstraction of the model-based
bounded-derivative method (ddma.methods.jacobian_image; thesis Ch. 3, Sec. 3.1.2).

Run from the repository root:  python matlab/tests/make_reference_jacobian_image.py
run_jacobian_image_tests.m computes the same with ddma.jacobian_box and
ddma.build_jacobian_bound_abstraction and compares them with these values. Cell arrays are
written in MATLAB's column-major order.
"""

import json
from pathlib import Path

import numpy as np

from ddma import RectangularPartition, safety
from ddma.core import Box
from ddma.methods.jacobian_image import JacobianBoundImage, build_jacobian_bound_abstraction

A_LO = [[1.0, 0.1], [-0.5, 1.0]]
A_HI = [[1.0, 0.1], [0.5, 1.0]]
B = [[0.0], [0.1]]
W_LO, W_HI = [-0.01, 0.0], [0.01, 0.02]
INPUTS = np.array([[-1.0], [0.0], [1.0]])
EDGES = [[-1.0, -0.6, -0.1, 0.3, 0.7, 1.0], [-1.0, -0.5, 0.0, 0.4, 1.0]]


def pend(x, u):
    """The pendulum-like map of tests/test_jacobian_image.py."""
    return np.stack([x[:, 0] + 0.1 * x[:, 1], x[:, 1] - 0.5 * np.sin(x[:, 0]) + 0.1 * u[:, 0]], 1)


def to_matlab_order(arr, shape):
    """Reorder the leading (cell) axis from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(arr)[perm]


def reference() -> dict:
    lo = np.array([[0.6, 0.3], [-1.0, 0.0], [1.0, -0.5]])
    hi = np.array([[1.0, 1.0], [0.5, 0.2], [1.5, 2.0]])
    u = np.array([[0.2], [-0.4], [1.0]])
    u_hi = u + 0.5
    out = {"box_lo": lo.tolist(), "box_hi": hi.tolist(), "u": u.tolist(), "u_hi": u_hi.tolist()}
    for r in (1, 2, 3):
        im = JacobianBoundImage(pend, A_LO, A_HI, B, B, W_LO, W_HI, points_per_axis=r)
        ylo, yhi = im.box_image(lo, hi, u)
        out[f"ylo{r}"], out[f"yhi{r}"] = ylo.tolist(), yhi.tolist()
        ylo, yhi = im.box_image(lo, hi, u, u_hi)
        out[f"ylo{r}_ubox"], out[f"yhi{r}_ubox"] = ylo.tolist(), yhi.tolist()
    im = JacobianBoundImage(pend, A_LO, A_HI, w_lo=W_LO, w_hi=W_HI)
    X = Box([-1.0, -1.0], [1.0, 1.0])
    ab = build_jacobian_bound_abstraction(im, X, INPUTS, RectangularPartition(EDGES))
    shape = ab.X.shape
    out["edges"] = EDGES
    out["inputs"] = INPUTS.tolist()
    out["enabled"] = to_matlab_order(ab.enabled, shape).astype(int).tolist()
    out["first"] = to_matlab_order(ab.first, shape).tolist()
    out["last"] = to_matlab_order(ab.last, shape).tolist()
    out["n_transitions"] = ab.n_transitions()
    out["safety_domain_size"] = int(safety(ab, np.ones(ab.n_states, bool)).domain.sum())
    return out


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_jacobian_image.json")
    out.write_text(json.dumps(reference(), separators=(",", ":")) + "\n")
    print(f"wrote {out}")
