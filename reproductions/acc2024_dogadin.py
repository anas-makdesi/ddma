"""Dogadin, Peregudin and Shirokih (ACC 2024), Section IV: the best observer and gain for a plant
with bounded disturbances, Table I and Figures 1 and 2 (read as arXiv:2409.12252).

    x+ = A x + B1 w + B2 u,   y = C1 x + D1 w,   z = C2 x + D2 u,   |w| <= 1 (Euclidean length)

The controller reads y, estimates the state, and uses u = K x_hat. The runs from 0 stay in an
ellipsoid; its size in the coordinates of z, the root of the sum of the squared half axes, is the
paper's epsilon-norm. The paper compares the best (K, L) of its Theorem 6 with an older method.

ddma computes the same numbers and proves each ellipsoid with one matrix inequality in exact
arithmetic (R-0307), for the closed loop with four states.

Run:  python reproductions/acc2024_dogadin.py
"""

import math

import numpy as np
from common import save

from ddma.core import Box, Ellipsoid, LinearSystem
from ddma.methods.invariant_ellipsoids import output_feedback

PRINTED = {
    "optimal": 241.2,
    "K": [0.0928, -0.0643],
    "L": [[0.626, 0.281], [0.5, 0.0]],
    "older": 299.0,
    "K older": [0.0919, -0.0661],
    "L older": [[1.32, 0.407], [0.681, 0.0927]],
    # read off the figures: Fig. 1 to about 5, Fig. 2 (largest |z_1| and |z_2|) to about 3
    "Fig. 1": {0.2: 295, 0.4: 243, 0.6: 257, 0.8: 337},
    "Fig. 2": [157, 184],
    "Fig. 2 older": [219, 204],
}


def plant():
    """The plant, and the matrices of y and z."""
    whole = [Box(np.full(n, -np.inf), np.full(n, np.inf)) for n in (2, 1)]
    system = LinearSystem(
        [[0, 1], [-1, 0]], [[4], [8]], *whole, E=[[8, 0], [8, 0]],
        disturbance=Ellipsoid.ball([0.0, 0.0]),
    )  # fmt: skip
    C_y, D_y = [[2, 0], [-6, -2]], [[0, 0], [0, 2]]
    return system, C_y, D_y, ([[8, 6], [6, -4], [0, 0]], [[0], [0], [4]])


def half_widths(result):
    """The largest |z_1| and |z_2| on the ellipsoid (the extent of Fig. 2)."""
    C = result.closed_loop.C[:2]
    return np.sqrt(np.einsum("ij,jk,ik->i", C, np.linalg.inv(result.found.P), C))


def report(name, r, norm, K, L, extent):
    print(name)
    print(f"  size     {math.sqrt(r.found.size):8.2f}   printed {norm}")
    print(f"  K        {np.round(r.K, 4).tolist()}   printed {[K]}")
    print(f"  L        {np.round(r.L, 4).tolist()}   printed {L}")
    w = half_widths(r)
    print(f"  largest |z_1|, |z_2|: {w[0]:.1f}, {w[1]:.1f}   read off Fig. 2: {extent}")
    slack = r.found.certificate.slacks["decrease"]
    print(f"  proven in exact arithmetic: {slack >= 0}")
    return {"size": round(math.sqrt(r.found.size), 3), "K": r.K.round(5), "L": r.L.round(5),
            "alpha": round(r.found.alpha, 4), "extent": w.round(2)}  # fmt: skip


def main():
    problem, p = plant(), PRINTED
    out = {}
    out["optimal"] = report("Theorem 6, best observer and gain", output_feedback(*problem),
                            p["optimal"], p["K"], p["L"], p["Fig. 2"])  # fmt: skip
    older = output_feedback(*problem, K=[p["K older"]], L=p["L older"])
    out["older"] = report("Older method, with its printed (rounded) numbers", older, p["older"],
                          p["K older"], p["L older"], p["Fig. 2 older"])  # fmt: skip
    # how much the rounding of the printed numbers can matter: the corners of what they stand for
    rng = np.random.default_rng(0)
    sizes = []
    for _ in range(40):
        K = np.array([p["K older"]]) + 5e-5 * rng.choice([-1, 1], (1, 2))
        L = np.array(p["L older"]) + [[5e-3, 5e-4], [5e-4, 5e-5]] * rng.choice([-1, 1], (2, 2))
        sizes.append(math.sqrt(output_feedback(*problem, K=K, L=L, alpha=older.found.alpha)
                               .found.size))  # fmt: skip
    print(f"  over the rounding of K and L: {min(sizes):.1f} to {max(sizes):.1f}")
    out["older over the rounding"] = [round(min(sizes), 2), round(max(sizes), 2)]
    print("Fig. 1, best size for a given alpha")
    out["Fig. 1"] = {}
    for a, read in p["Fig. 1"].items():
        size = math.sqrt(output_feedback(*problem, alpha=a).found.size)
        out["Fig. 1"][str(a)] = round(size, 2)
        print(f"  alpha = {a}: {size:6.1f}   read off the figure: about {read}")
    save("acc2024_dogadin", out)


if __name__ == "__main__":
    main()
