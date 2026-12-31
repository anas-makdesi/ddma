"""Liu and Ozay, "Safety control with preview automaton", CDC 2019, pp. 1557-1564 (read as
arXiv:1907.04935v2): every example, with polytopes and finite systems.

Source: `liu2019safety`.

1. Examples 3 and 4 (Figs. 3 and 4): a finite system with two modes.
2. Sec. IV-A, cruise control on a road with three grades; also without any notice.
3. Sec. IV-B, lane keeping with five ranges of the road's curvature: rounds of Table I, and which
   sets lie in which (Figs. 6 and 7). The paper takes the numbers of the car from a source that
   could not be read. Used instead: the numbers of two other lane keeping papers with the same
   equations, `xu2018correctness`, Table I (car 1), and `chou2018using`, Table 2 (car 2), and the
   sampling period of 0.1 s of Sec. IV-A.
4. What the printed Algorithm 2 leaves out when a change is not announced.

Run: python reproductions/cdc2019_liu.py [--full]   (car 2 only with --full)
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box, ExplicitTransitions, LinearSystem, PreviewAutomaton
from ddma.core.system.exponential import matrix_exponential
from ddma.methods.preview_control import preview_safe_sets


def finite(table):
    rows = [r for row in table for r in row]
    enabled = np.ones((len(table), len(table[0])), bool)
    ends = np.cumsum([0] + [len(r) for r in rows])
    return ExplicitTransitions(enabled, ends, np.concatenate(rows))


def examples_3_and_4():
    f1 = finite([[[0], [1]], [[2], [2]], [[2], [2]]])
    f2 = finite([[[2], [2]], [[1], [0]], [[2], [2]]])
    road = PreviewAutomaton(["1", "2"], {("1", "2"): 1, ("2", "1"): 1}, stay=3)
    safe = np.array([True, True, False])
    for words, P in (("no notice", road.without_notice()), ("notice 1", road)):
        W = preview_safe_sets([f1, f2], P, safe).start
        names = [["s" + str(q + 1) for q in np.flatnonzero(w)] for w in W]
        print(f"1. {words}: W1 = {names[0]}, W2 = {names[1]}")
    print("   printed: empty without notice; W1 = {s1}, W2 = {s2} with notice 1")


def cruise():
    m, f0, f1, g, dt = 1650.0, 0.1, 5.0, 10.0, 0.1
    X = Box([31.95], [32.0])
    U = Box([-0.65 * m * g], [0.66 * m * g])

    def grade(lo, hi):
        W = Box([np.sin(np.deg2rad(lo))], [np.sin(np.deg2rad(hi))])
        return LinearSystem([[1 - dt * f1 / m]], [[dt / m]], X, U, c=[-dt * f0 / m],
                            E=[[-dt * g]], disturbance=W)  # fmt: skip

    ranges = [(-30.5, -29.5), (-0.5, 0.5), (29.5, 30.5)]
    road = PreviewAutomaton(3, {(0, 1): 1, (1, 0): 1, (1, 2): 1, (2, 1): 1}, stay=2)

    def shown(S):
        if S.is_empty():
            return "empty"
        b = S.box_hull()
        return f"[{b.lo[0]:.4f}, {b.hi[0]:.4f}]"

    one = preview_safe_sets([grade(-30.5, 30.5)], PreviewAutomaton(1, {}), X)
    print(f"2. grade unknown: {shown(one.start[0])} (printed: empty)")
    r = preview_safe_sets([grade(*a) for a in ranges], road, X)
    print(f"   notice 1, stay 2: {', '.join(map(shown, r.start))} (printed: all of X)")
    bare = PreviewAutomaton(3, dict.fromkeys(road.notice, 0), stay=1)
    r = preview_safe_sets([grade(*a) for a in ranges], bare, X)
    print(f"   present grade known, notice 0, stay 1: {', '.join(map(shown, r.start))}")


CARS = {  # mass, front, rear, stiffness front, stiffness rear, inertia
    "car 1": (1650.0, 1.11, 1.59, 133000.0, 98800.0, 2315.3),
    "car 2": (1462.0, 1.08, 1.62, 85400.0, 90000.0, 2500.0),
}
SAFE = Box([-0.9, -1.2, -0.05, -0.3], [0.9, 1.2, 0.05, 0.3])
TABLE = {(1, 2): 4, (2, 2): 4, (1, 1): 5, (5, 5): 3}


def lane(car, lo, hi, u=30.0, dt=0.1):
    """States: offset, sideways speed, heading, yaw rate; input: steering angle; disturbance: yaw
    rate of the road (`chou2018using`, eq. (14)). Exact for inputs held over ``dt``."""
    m, a, b, Cf, Cr, Iz = CARS[car]
    A = np.array([
        [0, 1, u, 0],
        [0, -(Cf + Cr) / (m * u), 0, (b * Cr - a * Cf) / (m * u) - u],
        [0, 0, 0, 1],
        [0, (b * Cr - a * Cf) / (Iz * u), 0, -(a**2 * Cf + b**2 * Cr) / (Iz * u)],
    ])  # fmt: skip
    BE = np.array([[0, 0], [Cf / m, 0], [0, -1.0], [a * Cf / Iz, 0]])
    M = matrix_exponential(dt * np.block([[A, BE], [np.zeros((2, 6))]]))
    limit = Box([-np.pi / 2], [np.pi / 2])
    return LinearSystem(
        M[:4, :4], M[:4, 4:5], SAFE, limit, E=M[:4, 5:6], disturbance=Box([lo], [hi])
    )


def share(S):
    return S.volume() / np.prod(SAFE.hi - SAFE.lo)


def lane_keeping(car):
    borders = np.linspace(-0.06, 0.06, 6)
    modes = [lane(car, lo, hi) for lo, hi in zip(borders[:-1], borders[1:])]
    one = preview_safe_sets([lane(car, -0.06, 0.06)], PreviewAutomaton(1, {}), SAFE).start[0]
    print(f"3. {car}, curvature unknown: {100 * share(one):.2f} % of the safe set")
    sets = {}
    for a, h in [(1, 2), (2, 2), (1, 1), (5, 5), (1, 5), (0, 2), (0, 1)]:
        near = {(i, j): a for i in range(5) for j in range(5) if abs(i - j) == 1}
        r = preview_safe_sets(modes, PreviewAutomaton(5, near, stay=h), SAFE)
        sets[a, h] = r.start
        parts = ", ".join(f"{100 * share(S):.2f}" for S in r.start[:3])
        printed = f" (printed {TABLE[a, h]})" if (a, h) in TABLE else ""
        print(f"   notice {a}, stay {h}: {r.rounds} rounds{printed}; modes 1 to 3: {parts} %")

    def within(P, Q):
        return Q.contains_set(P, tol=1e-5)

    W = {key: S[1] for key, S in sets.items()}
    chain = within(one, W[1, 2]) and within(W[1, 2], W[2, 2])
    print(f"   mode 2: unknown in (1, 2) in (2, 2): {chain}")
    chain = within(one, W[1, 1]) and within(W[1, 1], W[1, 5])
    print(f"   mode 2: unknown in (1, 1) in (1, 5): {chain}")
    same = [within(sets[5, 5][m], sets[1, 5][m]) for m in range(5)]
    print(f"   (5, 5) equal to (1, 5) in modes 1 to 5, up to 1e-5: {same}")


def printed_algorithm():
    """Mode 1 leads from A to B, B is not safe there; mode 2 leads from B to A, both safe."""
    go, back = finite([[[1]], [[1]]]), finite([[[0]], [[0]]])
    safe = [np.array([True, False]), np.array([True, True])]
    W = [s.copy() for s in safe]
    for _ in range(5):  # lines 2 to 17 with T = 0 and H = 1
        for m, f in enumerate((go, back)):
            C = f.safety(W[1 - m]).winning  # line 9: the safe set of mode m is not used
            W[m] = f.pre(C) & safe[m]
    P = PreviewAutomaton(2, {(0, 1): 0, (1, 0): 0})
    ours = preview_safe_sets([go, back], P, safe).start

    def names(w):
        return ["AB"[q] for q in np.flatnonzero(w)]

    print(f"4. printed Algorithm 2, no notice: W1 = {names(W[0])}, although A leads to B in mode 1")
    print(f"   with the safe set in line 9: W1 = {names(ours[0])}")


if __name__ == "__main__":
    examples_3_and_4()
    cruise()
    lane_keeping("car 1")
    if "--full" in sys.argv[1:]:
        lane_keeping("car 2")
    printed_algorithm()
