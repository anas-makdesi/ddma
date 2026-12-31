"""Write reference_statespace.json: state-space system records (roadmap M1.5).

Run from the repository root:  python matlab/tests/make_reference_statespace.py
run_statespace_tests.m builds the same systems with ddma.linear_system,
ddma.discrete_time_system, ddma.continuous_time_system and ddma.sample_system and compares
the records, steps, successor boxes and sampled steps with these values.
"""

import json
from pathlib import Path

import numpy as np

from ddma.core import ContinuousTimeSystem, LinearSystem
from ddma.core.geometry.sets import Box


def reference() -> dict:
    """A discrete-time linear system with a disturbance, a continuous-time nonlinear one."""
    X = Box([0.0, 0.0], [1.0, 1.0])
    U = Box([0.0], [1.0])
    W = Box([-0.01, -0.02], [0.01, 0.02])
    A = np.array([[0.5, -0.1], [0.2, 0.6]])
    B = np.array([[0.2], [-0.3]])
    L = LinearSystem(A, B, X, U, E=np.eye(2), c=[0.3, 0.2], disturbance=W, name="lin")
    x = np.array([[0.1, 0.2], [0.7, 0.3], [1.0, 0.0]])
    u = np.array([[0.5], [1.0], [0.0]])
    w = np.array([[0.01, -0.02], [0.0, 0.0], [-0.01, 0.02]])
    x_hi = x + 0.1
    u_hi = u + 0.25
    lo, hi = L.successor_box(x, x_hi, u, u_hi)

    def vdp(x, u, w):  # Van der Pol oscillator with an input on the velocity
        return np.c_[x[:, 1], (1 - x[:, 0] ** 2) * x[:, 1] - x[:, 0] + u[:, 0]]

    V = ContinuousTimeSystem(vdp, Box([-3, -3], [3, 3]), Box([-1], [1]), name="vdp")
    T = V.discretize(0.1, substeps=5)
    y = np.array([[1.0, 0.0], [0.5, -1.0], [-2.0, 2.0]])
    v = np.array([[0.0], [0.5], [-1.0]])
    return {
        "linear": L.to_dict(),
        "x": x.tolist(),
        "u": u.tolist(),
        "w": w.tolist(),
        "step": L.step(x, u, w).tolist(),
        "box_lo": lo.tolist(),
        "box_hi": hi.tolist(),
        "vdp": V.to_dict(),
        "vdp_x": y.tolist(),
        "vdp_u": v.tolist(),
        "vdp_rhs": V.rhs(y, v).tolist(),
        "vdp_sampled": T.to_dict(),
        "vdp_step": T.step(y, v).tolist(),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_statespace.json")
    out.write_text(json.dumps(reference(), indent=1) + "\n")
    print(f"wrote {out}")
