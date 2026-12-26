"""Dinh, Dogadin and Peregudin (arXiv:2609.39937, 2026), Section V-A: the gain that keeps a
disturbed position-speed system in the smallest ellipsoid.

    x+ = [1 0.2; 0 1] x + [0.02; 0.2] (u + w),   z = (x_1, 0.3 u),   |w| <= 1

The paper learns the gain from exact data and bounds how far it is from the best one. Here the
gain comes from the model (Riccati equation), as in the paper's reference value. Not repeated: the
learning from data, its lower bound 0.30464773 and the run times of Table I.

ddma proves the ellipsoid with one matrix inequality in exact arithmetic (R-0307).

Run:  python reproductions/arxiv2026_dinh.py
"""

import numpy as np
from common import save

from ddma.core import Box, LinearSystem
from ddma.methods.invariant_ellipsoids import smallest_ellipsoid

PRINTED = {"reference": 0.30564346, "alpha": 0.5574, "J": 0.30564354, "alpha hat": 0.5572,
           "K": [-6.3577, -4.2834], "P": [[0.0388, -0.0587], [-0.0587, 0.2504]],
           "margin": 0.5146}  # fmt: skip


def main():
    whole = [Box(np.full(n, -np.inf), np.full(n, np.inf)) for n in (2, 1)]
    B = [[0.02], [0.2]]
    system = LinearSystem([[1, 0.2], [0, 1]], B, *whole, E=B, disturbance=Box([-1], [1]))
    output = ([[1, 0], [0, 0]], [[0], [0.3]])
    p, out = PRINTED, {}
    best = smallest_ellipsoid(system, design=True, output=output)
    print(f"best gain: size {best.size:.6f} at alpha = {best.alpha:.4f}")
    print(f"  printed reference {p['reference']} near {p['alpha']}")
    given = smallest_ellipsoid(system, [p["K"]], output=output, alpha=p["alpha hat"])
    X = np.linalg.inv(given.P)
    F = system.A + system.B @ [p["K"]]
    margin = 1 - np.max(np.abs(np.linalg.eigvals(F))) ** 2 / p["alpha hat"]
    print(f"printed gain {p['K']} at alpha = {p['alpha hat']}")
    print(f"  size {given.size:.6f}   printed {p['J']}")
    print(f"  P = {X.round(4).tolist()}   printed {p['P']}")
    print(f"  margin {margin:.4f}   printed {p['margin']}")
    for name, r in (("best", best), ("printed", given)):
        print(f"  {name}: proven in exact arithmetic: {r.certificate.slacks['decrease'] >= 0}")
        out[name] = {"size": round(r.size, 6), "alpha": round(r.alpha, 4), "K": r.K.round(4)}
    save("arxiv2026_dinh", out)


if __name__ == "__main__":
    main()
