"""Gunasingam and Wong (Electronic Communications in Probability 2025), Examples 6.2 and 6.3: how
far apart are two Gaussian processes when they may be drawn together step by step only (read as
arXiv:2404.06625v4); and the room of ddma's guide.

    Example 6.2: covariances [1 2; 2 5] and [1 -2; -2 5] of two steps, printed AW = 2, KR = 4
    Example 6.3: covariances [1 1; 1 2] and [1 -1; -1 2], optimal value from Theorem 1.1: AW^2 = 4

AW is the root of the smallest average sum of squared gaps; KR the same when both processes use the
same draws. As linear systems the processes are x+ = 2x + xi against x+ = -2x + xi (Example 6.2) and
x+ = x + xi against x+ = -x + xi (Example 6.3), from 0. The printed W = 1.75 lets the draws look
into the future; it is no distance of ddma and is computed here from the covariances only.

Run:  python reproductions/ecp2025_gunasingam.py
"""

import numpy as np

from ddma import core

NONE = core.Box(np.zeros(0), np.zeros(0))
LINE = core.Box([-np.inf], [np.inf])


def process(a, f):
    s = core.LinearSystem(A=[[a]], state_space=LINE, input_space=NONE)
    return core.StochasticSystem.from_nominal(s, core.GaussianNoise(std=f))


def root(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(w)) @ V.T


def main():
    print("Example 6.2 (printed: W 1.75, KR 4, AW 2)")
    x, y = process(2.0, 1.0), process(-2.0, 1.0)
    A, B = np.array([[1.0, 2], [2, 5]]), np.array([[1.0, -2], [-2, 5]])
    w2 = np.trace(A + B - 2 * root(root(A) @ B @ root(A)))
    kr = core.GaussianPair(x, y, 2, draws="same").average_squares()
    aw = core.GaussianPair(x, y, 2).average_squares()
    print(f"  W {np.sqrt(w2):.2f}, KR {np.sqrt(kr):.4f}, AW {np.sqrt(aw):.4f}")
    aw = core.GaussianPair(process(1.0, 1.0), process(-1.0, 1.0), 2).average_squares()
    print(f"Example 6.3: AW^2 {aw:.4f} (Theorem 1.1: 4)")

    print("Room 0.9 x + 0.25 xi against its model 0.9 x + 0.20 xi, 60 steps")
    p = core.GaussianPair(process(0.9, 0.25), process(0.9, 0.20), 60)
    quiet = core.LinearSystem(A=[[0.9]], state_space=LINE, input_space=NONE)
    V = core.Quadratic([[1.0, -1.0], [-1.0, 1.0]])
    cert = core.check_certificate(core.SystemPair(quiet, quiet), V, core.Decrease(0.81))
    zero = (np.zeros(1), np.zeros(1))
    print("  gap above   certificate   steps added up   falling function")
    for eps in (0.2, 0.3, 0.4, 0.5):
        c = core.certificate_chance(cert, p, eps, 60, zero).claim.value
        print(f"  {eps:9.1f}   {c:11.3f}   {p.chance(eps, 'steps'):14.4f}   "
              f"{p.chance(eps, 'falling'):16.4f}")  # fmt: skip
    print(f"  average largest gap at most {p.average_largest():.3f}")
    inside = 1 - core.GaussianPair(process(0.9, 0.20), quiet, 60).chance(1.6)
    d = p.distance(core.GapAbove(0.4))
    goal = core.Goal("safety", horizon=60)
    g = core.carry_probability(d, goal, inside, harder_by=0.4)
    print(f"  model within 1.6: {inside:.4f}; room within 2: at least {g.claim.probability:.4f}")


if __name__ == "__main__":
    main()
