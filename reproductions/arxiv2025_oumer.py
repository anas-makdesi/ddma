"""Oumer, Alanwar and Zamani (arXiv:2504.01007, 2025), Section V: runs of linear systems known only
from noisy data never enter an unsafe box, proven by a polynomial B ("barrier certificate").

Definition 3 of the paper asks: B <= 0 on the first states, B > 0 on the unsafe states, and
B(next state) <= B(state) for every state of X that is not unsafe, every input and every error.

1. Two states (Table I). No polynomial can do this for the printed system: ddma proves a ball in X
   without unsafe states that is never left, and the rest is the result R-0317 (new).
2. Five states (Table II). With the printed errors |d_i| <= 2.173 a first state can step into the
   unsafe box at once, so no B exists, polynomial or not.
3. With B(next state) <= k B(state), k < 1, ddma finds and proves B for all matrices in the printed
   intervals of the two-state system (X must be larger, since runs leave the printed X), and for
   five states from our own data.

Run:  python reproductions/arxiv2025_oumer.py
"""

from fractions import Fraction as Q

import numpy as np
from common import save

from ddma.core import Box, LinearSystem, PolynomialFunction, barrier_decrease, check_certificate
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.methods.polynomial_certificates import find_barrier, model_from_data, model_from_intervals

# Table I
A = np.array([[0.932, -0.189], [0.189, 0.932]])
B = np.array([[0.0436], [0.0533]])
LOW = [[0.928, -0.194, 0.0418], [0.185, 0.927, 0.0514]]
HIGH = [[0.935, -0.184, 0.0452], [0.192, 0.937, 0.0549]]
X, U, NOISE = Box([-4, 0], [2, 5]), Box([9.75], [10.25]), 0.005
START, UNSAFE = Box([0.9, 0.9], [1.1, 1.1]), Box([1.5, 0], [2, 2.5])

# Table II, the matrices A_c and B_c
AC = [
    ["0.931", "-0.188", "-0.0109", "0.00579", "0.00557"],
    ["0.188", "0.933", "-0.0109", "0.0058", "0.0056"],
    ["-0.0012", "0.00061", "0.849", "0.0488", "0.00557"],
    ["-0.0012", "0.00061", "-0.0539", "0.865", "0.00557"],
    ["-0.0012", "0.00061", "-0.0109", "0.00579", "0.91"],
]
BC = ["0.0437", "0.0533", "0.0476", "0.0453", "0.0476"]
# the real system: two printed rotations; the first row of A is missing in Table II
A5 = np.zeros((5, 5))
A5[:2, :2] = [[0.9323, -0.1890], [0.1890, 0.9323]]
A5[2:4, 2:4] = [[0.8596, 0.0430], [-0.0430, 0.8596]]
A5[4, 4] = 0.9048
B5 = np.array([0.0436, 0.0533, 0.0475, 0.0453, 0.0476])
START5 = Box([0.9] * 5, [1.1] * 5)
UNSAFE5 = Box([1.5, 0, 0, 2.5, 0], [2, 0.5, 0.5, 3, 0.5])


def two_states(out):
    center = np.linalg.solve(np.eye(2) - A, 10 * B[:, 0]).round(2)
    system = LinearSystem(A, B, X, U, E=np.eye(2), disturbance=Box([-NOISE] * 2, [NOISE] * 2))
    a, b = center.tolist()
    ball = PolynomialFunction.of(lambda x, y: ((x - a) ** 2 + (y - b) ** 2) / Q("0.36"), 2)
    proof = check_certificate(system, ball, barrier_decrease(1.0))
    proof.safety(X, avoid=[UNSAFE])
    print("two states, Table I")
    print(f"  the ball around {center.tolist()} with radius 0.6 is never left and has no unsafe "
          f"state: proven with the rule {proof.rule!r}")  # fmt: skip
    print("  with R-0317 (new): no polynomial satisfies Definition 3")
    out["ball"] = {"center": center, "radius": 0.6}


def five_states(out):
    x, u = [Q(1)] * 5, Q(10)
    y = [sum(Q(a) * v for a, v in zip(row, x)) + Q(b) * u for row, b in zip(AC, BC)]
    target = [Q(7, 4), Q(1, 4), Q(1, 4), Q(11, 4), Q(1, 4)]
    d = [a - b for a, b in zip(target, y)]
    print("five states, Table II")
    print(f"  from (1, 1, 1, 1, 1) with u = 10 the step without error goes to "
          f"{[round(float(v), 3) for v in y]}")  # fmt: skip
    print(f"  the error {[round(float(v), 3) for v in d]} leads to the unsafe state "
          f"{[float(v) for v in target]}")  # fmt: skip
    print(f"  every part is at most 2.173: {all(abs(v) <= Q('2.173') for v in d)}")
    out["five states"] = {"error": [round(float(v), 3) for v in d]}


def own(out):
    linear = MonomialBasis(np.eye(3, dtype=int), 2)
    larger = Box([-4.5, 0], [2, 6])
    model = model_from_intervals(LOW, HIGH, NOISE, linear, larger, U)
    found = find_barrier(model, START, UNSAFE, degree=4, kappas=(0.95,))
    print("two states, all matrices in the printed intervals, X = [-4.5, 2] x [0, 6]")
    print(f"  degree 4: proven with the rule {found.rule!r}")
    big = Box([-4.5, 0, 0, 0, 0], [2, 6, 5, 4, 6])
    rng = np.random.default_rng(1)
    x, u = rng.uniform(big.lo, big.hi, (60, 5)), rng.uniform(U.lo, U.hi, (60, 1))
    y = x @ A5.T + u @ B5[None] + rng.uniform(-NOISE, NOISE, (60, 5))
    model = model_from_data(x, NOISE, MonomialBasis(np.eye(6, dtype=int), 5), big, U, inputs=u,
                            successors=y)  # fmt: skip
    size = model.system.disturbance.support.hi.max()
    found = find_barrier(model, START5, UNSAFE5, degree=2, kappas=(0.95,))
    print(
        "five states, 60 transitions of our own, X = [-4.5, 2] x [0, 6] x [0, 5] x [0, 4] x [0, 6]"
    )
    print(f"  largest error of the model {size:.3f} (noise {NOISE}, printed 2.173)")
    print(f"  degree 2: proven with the rule {found.rule!r}")
    out["own"] = {"error": round(float(size), 4)}


def main():
    out = {}
    two_states(out)
    five_states(out)
    own(out)
    save("arxiv2025_oumer", out)


if __name__ == "__main__":
    main()
