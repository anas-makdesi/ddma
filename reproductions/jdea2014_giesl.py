"""Giesl and Hafstein (J. Difference Equ. Appl. 20(4), 2014), Sec. 5, and Li, Hafstein and Kellett
(same journal, 21(6), 2015), Secs. 4.2 to 4.4: Lyapunov functions that are affine on the simplices
of a mesh, and the region from which runs settle at 0.

1. Giesl and Hafstein, x+ = 0.5 x + x^2 - y^2, y+ = -0.5 y + x^2: the ball of a quadratic function
   (printed radius sqrt(5)/10 = 0.224) and the regions of the two runs of their linear program, on
   the boxes [-0.33, 0.33]^2 and [-0.4, 0.4]^2.
2. Li et al., Example 1, linear: their matrix P solves the equation with A and its transpose
   exchanged. It still is a Lyapunov function.
3. Li et al., Example 2, x+ = 0.7 x^2 on [-1.375, 1.375].
4. Li et al., Example 3, the system of 1 on the printed set O: one step leaves the printed domain D,
   which their Definition 2.5 forbids, and some runs that start in O do not settle.

Run:  python reproductions/jdea2014_giesl.py
"""

from fractions import Fraction

import numpy as np
from common import save

from ddma.core import Box, Decrease, LinearSystem, PolynomialSystem, Quadratic, check_certificate
from ddma.methods.lyapunov_functions import (
    MeshFunction,
    find_lyapunov,
    linear_program_function,
    settling_region,
)


def step(x, u=None, w=None):
    a, b = x
    return [a * Fraction(1, 2) + a * a - b * b, b * Fraction(-1, 2) + a * a]


def planar(box):
    return PolynomialSystem.of(step, box)


def linear_programs():
    out = {}
    for name, domain, region, hole, h in (
        ("first run", 0.396, 0.33, 0.066, 0.011),
        ("second run", 0.6, 0.4, 0.1, 0.0125),
    ):
        s = planar(Box([-domain] * 2, [domain] * 2))
        near = find_lyapunov(s)
        radius = float(np.sqrt(near.decrease.level / np.linalg.eigvalsh(near.V.M)[-1]))
        # the paper: |x|_P with P = 4/3, decrease 0.108 |x| = 0.0935 |x|_P
        printed = check_certificate(
            s, Quadratic(np.eye(2) * 4 / 3), Decrease(0.7, level=0.01), rule="slopes"
        )
        mesh = MeshFunction.over(s.state_space, h)
        printed_box = Box([-region] * 2, [region] * 2)
        V = linear_program_function(s, mesh, printed, hole, rate=0.0935, region=printed_box)
        start = find_lyapunov(s, kappa=0.625)
        r = settling_region(s, start, mesh=V, kappa=0.9)
        P = V.points()
        inside = np.max(np.abs(P), axis=1) <= region + 1e-6
        share = float(np.mean(r.contains(P[inside])))
        print(f"{name}: quadratic function up to the radius {radius:.3f} (printed 0.224); the "
              f"function of the linear program covers {100 * share:.0f} % of "
              f"[-{region}, {region}]^2")  # fmt: skip
        out[name] = {"radius": round(radius, 3), "share": round(share, 2)}
    return out


def linear_example():
    A = np.array([[0.25, 0.25], [-0.125, -0.25]])
    P = np.array([[0.2815, -0.0235], [-0.0235, 0.2698]])
    as_stated = float(np.max(np.abs(A.T @ P @ A - P + 0.25 * np.eye(2))))
    exchanged = float(np.max(np.abs(A @ P @ A.T - P + 0.25 * np.eye(2))))
    print(f"linear example: the printed P misses A'PA - P = -0.25 I by {as_stated:.4f} and "
          f"APA' - P = -0.25 I by {exchanged:.5f}")  # fmt: skip
    none = Box(np.zeros(0), np.zeros(0))
    s = LinearSystem(A, None, Box([-0.3] * 2, [0.3] * 2), none)
    claim = check_certificate(s, Quadratic(P), Decrease(0.3)).settles_at(0.01).claim
    print(f"  it is a Lyapunov function all the same: V+ <= {claim.kappa} V")
    return {"as stated": round(as_stated, 4), "exchanged": round(exchanged, 5)}


def scalar_example():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * x[0] * 0.7], Box([-1.375], [1.375]))
    r = settling_region(s, step=0.025)
    x = np.linspace(-1.375, 1.375, 1101)[:, None]
    far = float(np.max(np.abs(x[r.contains(x)])))
    print(f"scalar example: every run from |x| <= {far:.3f} settles at 0 (printed domain 1.375, "
          f"other equilibrium at {1 / 0.7:.3f})")  # fmt: skip
    return round(far, 3)


def printed_set():
    """Definition 2.5 (iii) asks that one step from O = [-0.65, 0.575] x [-0.65, 0.6] stays in
    D = [-0.675, 0.6] x [-0.675, 0.625].

    A run with |x| >= 4 never comes back: |(x1^2 - x2^2, x1^2)| >= |x|^2 / sqrt(5) (with
    t = x1^2 / |x|^2: (2 t - 1)^2 + t^2 >= 1 / 5) and the linear part has the size |x| / 2, so
    |x+| >= (4 / sqrt(5) - 1 / 2) |x| > 1.28 |x|."""
    corner = [Fraction("-0.65"), Fraction("-0.65")]
    after = [float(v) for v in step(corner)]
    print(f"Example 3: from (-0.65, -0.65) the next state is ({after[0]:.4f}, {after[1]:.4f}), "
          "outside of D")  # fmt: skip
    x, k = [Fraction("0.575"), Fraction("0.0325")], 0
    while x[0] ** 2 + x[1] ** 2 < 16:  # with 200 bits
        x = [Fraction(round(v * 2**200), 2**200) for v in step(x)]
        k += 1
    print(f"  from (0.575, 0.0325) the run has |x| >= 4 after {k} steps and runs away")
    s = planar(Box([-0.675, -0.675], [0.6, 0.625]))
    r = settling_region(s, step=0.025)
    X = np.random.default_rng(0).uniform([-0.65, -0.65], [0.575, 0.6], (20000, 2))
    share = float(np.mean(r.contains(X)))
    print(f"  ddma proves on their mesh that runs settle from {100 * share:.0f} % of O")
    return {"after": [round(v, 4) for v in after], "steps": k, "share": round(share, 2)}


def main():
    out = {
        "linear programs": linear_programs(),
        "linear example": linear_example(),
        "scalar example": scalar_example(),
        "printed set": printed_set(),
    }
    save("jdea2014_giesl", out)


if __name__ == "__main__":
    main()
