"""Girard and Gössler, "Safety synthesis for incrementally stable switched systems using
discretization-free multi-resolution abstractions", Acta Informatica 57, 2020, Sec. 5,
recomputed with ``ddma.methods.adaptive_sequences``.

The paper prints neither the section length, the speed and the sampling period of the
five-section road nor the start states of its searches. The printed source state gives
v / l = 280 per hour, and the curves of Fig. 6 give a period of 10 seconds (item 1). For the
ring road the "time unit" is not printed and cannot be read off; 30 seconds is ddma's choice.

1. Road: the decay rate of the printed matrix M; the swings of the five sections under the
   schedule of Fig. 6, relative to section 1.
2. Table 1: the numbers of sequences, from all start states.
3. Table 2: the printed schedules against the bounds, and the best total throughput.
4. Ring road with 20 segments and 16 modes: source state, the two printed schedules, and a
   controller that starts on the first of them.

Run: ``python reproductions/acta2020_girard.py`` (about 80 s; with ``--quick`` only the second
and fourth rows of the tables, about 35 s).
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box
from ddma.methods.adaptive_sequences import (
    SwitchingRule,
    adaptive_safety_controller,
    adaptive_sequences,
)
from ddma.methods.switched_symbolic import affine_flow, switched_certificate

V = 280.0  # v / l per hour, from the printed source state
ROAD_A = V * np.array(
    [
        [-1.0, 0, 0, 0, 0],
        [1, -1, 0, 0, 0],
        [0, 0.5, -1, 0, 0],
        [0, 0, 1, -1, 0],
        [0, 0, 0, 1, -1],
    ]
)
R = 5000.0
ROAD_B = [np.array([R + R * (p in (1, 3)), 0, 0, R * (p in (2, 3)), 0]) for p in range(4)]
ROAD_M = np.array(
    [
        [4.4295, 1.6556, 1.4513, 0.1861, -0.1101],
        [1.6556, 1.8611, 0.9576, 0.2494, -0.1414],
        [1.4513, 0.9576, 2.6822, 0.7420, -0.4135],
        [0.1861, 0.2494, 0.7420, 1.4219, -0.2338],
        [-0.1101, -0.1414, -0.4135, -0.2338, 1.1296],
    ]
)
ROAD_XS = np.array([26.7857, 26.7857, 13.3929, 22.3214, 22.3214])
ROAD_TAU = 10 / 3600
SCHEDULE = (1, 2, 3, 2, 1, 2, 3, 2, 1, 2)
#: section k at step 1 minus step 0 over the same for section 1, read off the curves of Fig. 6
FIG6 = (1, 0.0942, -0.0181, -1.0848, -0.2685)

NO_MODE_0 = SwitchingRule.without_modes(4, [1])
RED_ONCE = SwitchingRule.allowed_pairs([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 1, 1]])
#: bound, rule, its name, printed sizes and lengths of X^# and X^natural, printed best cycles
TABLE = [
    (23, None, "any", (14876, (8, 10)), (331, (8, 8)), (0,), 0.0),
    (24, None, "any", (22265, (8, 10)), (799, (8, 8)), (2, 0, 0, 0), 0.25),
    (30, NO_MODE_0, "mode 0 forbidden", (78549, (6, 10)), (745, (6, 10)), (1, 2, 2), 1.0),
    (32, NO_MODE_0, "mode 0 forbidden", (120506, (5, 10)), (191, (5, 10)), SCHEDULE, 1.2),
    (32, RED_ONCE, "red at most once", (177853, (5, 10)), (270, (5, 9)), (1, 2), 1.0),
]

# ---------------------------------------------------------------- ring road
RING_TAU = 30 / 3600
_out = np.zeros(20)
_out[[0, 3, 10, 13]] = 0.2, 0.5, 0.3, 0.1
RING_A = 700.0 * (np.roll(np.eye(20), 1, axis=0) * (1 - _out) - np.eye(20))
RING_ENTRY = np.zeros((20, 4))
RING_ENTRY[[1, 4, 11, 14], range(4)] = 3600.0  # the segments after the exits (Fig. 7)
LIGHTS = np.array([[p >> 3 & 1, p >> 2 & 1, p >> 1 & 1, p & 1] for p in range(16)], float)
RING_XS = -np.linalg.solve(RING_A, RING_ENTRY @ np.full(4, 0.5))
RING_CYCLES = ((0b1101, 0b0010), (0b1001, 0b0110))


def flows(A, B, tau):
    return [affine_flow(A, b, tau) for b in B]


def orbit(F, cycle, x, laps: int = 200) -> np.ndarray:
    """The periodic run of a schedule: one lap, after many laps from ``x``."""
    for p in cycle * laps:
        x = F[p](x[None])[0]
    out = [x]
    for p in cycle:
        out.append(F[p](out[-1][None])[0])
    return np.array(out)


def best_throughput(ctrl, score) -> float:
    """The largest mean of ``score[p]`` over the loops of the controller: the linear program
    of the circulations with total 1."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, vstack

    number = {z: i for i, z in enumerate(ctrl.moves)}
    E = np.array(
        [(number[z], number[t], p - 1) for z, go in ctrl.moves.items() for p, t in go.items()]
    )
    k, one = len(E), np.ones(len(E))
    col = np.arange(k)
    n = len(number)
    flow = coo_matrix((one, (E[:, 0], col)), (n, k)) - coo_matrix((one, (E[:, 1], col)), (n, k))
    res = linprog(
        -np.asarray(score, float)[E[:, 2]],
        A_eq=vstack([flow, coo_matrix(one[None])]).tocsr(),
        b_eq=np.append(np.zeros(n), 1.0),
        method="highs-ipm",
    )
    if res.status:
        raise RuntimeError(res.message)
    return -float(res.fun)


def road_model():
    F = flows(ROAD_A, ROAD_B, ROAD_TAU)
    c = switched_certificate([ROAD_A] * 4, P=ROAD_M)
    return F, adaptive_sequences(
        F, c, ROAD_XS, min_depth=5, max_depth=10, tau=ROAD_TAU, exact_flow=True
    )


def item_1(F, m):
    print(f"1. road: decay rate of the printed M {m.switched.rate:.2f} per hour")
    X = orbit(F, SCHEDULE, ROAD_XS)
    d = (X[1] - X[0]) / (X[1] - X[0])[0]
    print("   first step of Fig. 6 relative to section 1, tau = 10 s:", np.round(d, 4))
    print("   read off the figure:                                   ", np.array(FIG6))
    print("   (the axis of section 5 is drawn 1 % larger than the others)")


def item_2(m, row):
    ub, rule, name, sharp, natural, _, _ = TABLE[row]
    safe = Box([-1e6] * 5, [float(ub)] * 5)
    out = []
    for coarsest, (n, lengths) in ((False, sharp), (True, natural)):
        c = adaptive_safety_controller(m, safe, rule=rule, coarsest=coarsest)
        out.append(c)
        print(
            f"2. x <= {ub}, {name}, {'X^natural' if coarsest else 'X^#'}: {c.n_states} "
            f"sequences of lengths {c.lengths}, {len(c.starts)} of them starts "
            f"(printed {n}, {lengths})"
        )
    assert out[0].starts == out[1].starts
    return out


def item_3(F, row, sharp, natural):
    ub, _, name, _, _, cycle, best = TABLE[row]
    top = orbit(F, cycle, ROAD_XS).max()
    green = (0, 1, 1, 2)
    print(
        f"3. x <= {ub}, {name}: printed schedule {cycle} reaches {top:.2f}, throughput "
        f"{np.mean([green[p] for p in cycle]):.2f} (printed {best}); best in ddma's X^natural "
        f"{best_throughput(natural, green):.3f}, in X^# {best_throughput(sharp, green):.3f}"
    )


def item_4(max_depth: int = 12):
    F = flows(RING_A, [RING_ENTRY @ u for u in LIGHTS], RING_TAU)
    # a diagonal P from the two eigenvectors of the slowest eigenvalue (A is Metzler)
    vecs = []
    for M in (RING_A, RING_A.T):
        ev, W = np.linalg.eig(M)
        vecs.append(np.abs(W[:, np.argmax(ev.real)]))
    d = vecs[1] / vecs[0]
    c = switched_certificate([RING_A] * 16, P=np.diag(d / d.min()))
    m = adaptive_sequences(
        F, c, RING_XS, min_depth=4, max_depth=max_depth, tau=RING_TAU, exact_flow=True
    )
    print(
        f"4. ring road: x_s = [{RING_XS[0]:.2f}, {RING_XS[1]:.2f}, ..., {RING_XS[-1]:.2f}] "
        f"(printed [9.78, 10.40, ..., 9.78]); decay rate {c.rate:.2f} per hour; the whole model "
        f"has {m.n_states:.1e} sequences"
    )
    for cyc in RING_CYCLES:
        print(
            f"   printed schedule {[LIGHTS[p].astype(int).tolist() for p in cyc]} with periods "
            f"of 30 s: largest segment {orbit(F, cyc, RING_XS).max():.2f} (limit 14)"
        )
    ok = [[(i | j) == 15 and i > 0 and j > 0 for j in range(16)] for i in range(16)]
    x = orbit(F, RING_CYCLES[0], RING_XS)[0]
    ctrl = adaptive_safety_controller(
        m, Box([-1e6] * 20, [14.0] * 20), rule=SwitchingRule.allowed_pairs(ok), start=x,
        one_start=True,
    )  # fmt: skip
    print(
        f"   ddma: controller with {ctrl.n_states} sequences of lengths {ctrl.lengths}, "
        f"{ctrl.explored} looked at (printed 10413, lengths (5, 12))"
    )
    plan, top = ctrl.plan(x, 200), 0.0
    for p in plan:
        x = F[p - 1](x[None])[0]
        top = max(top, x.max())
    print(f"   its plan over 200 periods: largest segment {top:.2f}")
    return ctrl, top


if __name__ == "__main__":
    F, m = road_model()
    item_1(F, m)
    for row in (1, 3) if "--quick" in sys.argv else range(len(TABLE)):
        item_3(F, row, *item_2(m, row))
    item_4()
