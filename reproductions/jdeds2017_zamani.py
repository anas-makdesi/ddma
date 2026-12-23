"""Symbolic models without a grid, recomputed with ``ddma.methods.input_sequences`` for the
noise-free systems of the two sources (ddma's models have no noise):

- Zamani, Tkachev and Abate, "Towards scalable synthesis of stochastic control systems",
  Discrete Event Dynamic Systems 27(2), 2017 (read as arXiv:1602.01358v1), Sec. 6: a road with
  5 cells and two traffic lights;
- Zamani, Abate and Girard, "Symbolic models for stochastic switched systems: a
  discretization and a discretization-free approach", Automatica 55, 2015 (author copy and
  arXiv:1407.2730v1), Sec. 6.1: a building with six rooms and two heaters.

1. Road: decay rate of the printed V, the largest step error eta of (5.3) and the precision
   for sequences of 14 modes (Remark 6.1: 0.01 without noise).
2. Road: the printed periodic schedule from the printed start state, and ddma's controller
   that keeps every cell at 16 vehicles or fewer with at most 3 equal red lights in a row.
3. Six rooms: eta for sequences of 13 modes (printed: at most 0.1144) and the length that
   precision 1 needs.

Run: ``python reproductions/jdeds2017_zamani.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box
from ddma.methods.input_sequences import build_sequence_model, sequence_safety_controller
from ddma.methods.switched_symbolic import affine_flow, switched_certificate

# ---------------------------------------------------------------- road (Sec. 6, (6.1))
ROAD_A = 1e4 * np.array(
    [
        [-0.0541, 0, 0, 0, 0],
        [0.3224, -0.1370, 0, 0, 0],
        [-0.7636, 0.3224, -0.0541, 0, 0],
        [2.1122, -0.7636, 0.1260, -0.0541, 0],
        [-6.2132, 2.1122, -0.2205, 0.1260, -0.0541],
    ]
)
ROAD_B = 1e4 * np.array(
    [
        [0.0696, 0, 0, 0, 0],
        [-0.2743, 0.1402, 0, 0, 0],
        [0.7075, -0.2743, 0.0696, 0, 0],
        [-2.0081, 0.7075, -0.0924, 0.0696, 0],
        [5.9802, -2.0081, 0.1911, -0.0924, 0.0696],
    ]
)
ROAD_P = 1e4 * np.array(
    [
        [76763.4393, -2101.1583, 3790.9182, -155.6576, -125.9871],
        [-2101.1583, 10676.9437, 1237.3552, -86.6855, 100.5718],
        [3790.9182, 1237.3552, 1823.02431, 171.1549, -71.1162],
        [-155.6576, -86.6855, 171.1549, 229.2134, -5.5649],
        [-125.9871, 100.5718, -71.1162, -5.5649, 33.3977],
    ]
)
#: both lights green, second light red, first light red (vehicles per 10 s)
ROAD_U = np.array([[6.0, 0, 8, 0, 0], [6.0, 0, 0, 0, 0], [0.0, 0, 8, 0, 0]])
ROAD_TAU = 0.00277  # hours, as printed (10 seconds)
ROAD_XS = np.array([3.8570, 3.3750, 3.3750, 8.5177, 8.5177])
ROAD_X0 = np.array([1.417, 4.993, 10.962, 9.791, 14.734])
ROAD_SCHEDULE = [0, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 2]
ROAD_FLOWS = [affine_flow(ROAD_A, ROAD_B @ u, ROAD_TAU) for u in ROAD_U]
ROAD_SAFE = Box([0.0] * 5, [16.0] * 5)

# ---------------------------------------------------------------- six rooms (Sec. 6.1)
DOORS = [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (3, 5)]
ROOMS_TAU = 30.0
ROOMS_XS = np.array([18, 17.72, 17.72, 18, 17.46, 17.46])


def rooms():
    """``(A, b)`` per mode: heaters off, first on, second on."""
    a, ae, af = 5e-2, np.array([5e-3, 3.3e-3, 3.3e-3, 5e-3, 3.3e-3, 3.3e-3]), 3.6e-3
    A = np.zeros((6, 6))
    for i, j in DOORS:
        A[i, j] = A[j, i] = a
    A -= np.diag(A.sum(1) + ae)
    out = []
    for heated in (None, 0, 3):
        Ah, b = A.copy(), 10.0 * ae
        if heated is not None:
            Ah[heated, heated] -= af
            b[heated] += 100.0 * af
        out.append((Ah, b))
    return out


def eta(flows, model) -> float:
    """The largest Euclidean step error (5.3) of ``model``."""
    s = model.successor
    return max(
        float(np.linalg.norm(F(model.points) - model.points[s[:, p]], axis=1).max())
        for p, F in enumerate(flows)
    )


def item_1(depth: int = 14):
    c = switched_certificate([ROAD_A] * 3, P=ROAD_P)
    m = build_sequence_model(
        ROAD_FLOWS, c, ROAD_XS, depth=depth, tau=ROAD_TAU, flow_error_certified=True
    )
    print(
        f"1. road, N = {depth}: {m.n_states} states; decay rate of ||.||_P {c.rate:.2f} "
        f"(printed kappa 300 for V = ||.||_P^2 / 2); eta = {eta(ROAD_FLOWS, m):.3e} "
        f"(printed <= 6.0776e-06); precision {m.eps:.2e} (printed 0.01)"
    )
    return m


def item_2(m):
    x, top = ROAD_X0, ROAD_X0.max()
    for k in range(20 * len(ROAD_SCHEDULE)):
        x = ROAD_FLOWS[ROAD_SCHEDULE[k % len(ROAD_SCHEDULE)]](x[None])[0]
        top = max(top, x.max())
    print(
        f"2. road, printed schedule for 280 periods without noise: largest cell {top:.4f} (limit 16)"
    )
    ok = m.without_runs(2, 4) & m.without_runs(3, 4)
    ctrl = sequence_safety_controller(m, ROAD_SAFE, admissible=ok)
    q = np.flatnonzero(ctrl.winning)
    print(
        f"   ddma: {int(ok.sum())} of {m.n_states} sequences respect the limit on red lights, "
        f"{ctrl.n_winning} of them are winning"
    )
    x = m.points[q[0]]
    plan = ctrl.plan(x, 280)
    top = x.max()
    for p in plan:
        x = ROAD_FLOWS[p - 1](x[None])[0]
        top = max(top, x.max())
    text = "".join(str(p - 1) for p in plan)
    fine = "1111" not in text and "2222" not in text
    print(
        f"   plan of 280 periods from one start: largest cell {top:.4f}, both lights green in "
        f"{text.count('0')} periods (printed schedule: {20 * ROAD_SCHEDULE.count(0)}), limit "
        f"on red lights respected: {fine}"
    )
    return ctrl


def item_3():
    modes = rooms()
    flows = [affine_flow(A, b, ROOMS_TAU) for A, b in modes]
    c = switched_certificate([A for A, _ in modes], P=np.eye(6))
    m = build_sequence_model(flows, c, ROOMS_XS, depth=13, tau=ROOMS_TAU, flow_error_certified=True)
    first = m.first_step
    print(
        f"3. six rooms, N = 13: {m.n_states} states; decay rate {c.rate:.5f} (printed 0.0038); "
        f"eta = {m.gap:.4f} (printed <= 0.1144), precision {m.eps:.2f} (printed 1)"
    )
    twice = first * np.exp(-2 * 0.0038 * 13 * ROOMS_TAU)
    print(
        f"   the bound of Lemma 5.3 is {first * np.exp(-0.0038 * 13 * ROOMS_TAU):.4f} with the "
        f"rate 0.0038 and {twice:.4f} with twice the rate"
    )
    room = 1 - c.step_factor(ROOMS_TAU)
    # one source of the gap is enough for a lower bound: the same mode N times
    n = 13
    while True:
        worst = 0.0
        for F in flows:
            for G in flows:
                y, z = ROOMS_XS[None], G(ROOMS_XS[None])
                for _ in range(n):
                    y, z = F(y), F(z)
                worst = max(worst, float(np.linalg.norm(y - z)))
        if worst <= room:
            break
        n += 1
    print(f"   precision 1 needs eta <= {room:.4f}, so sequences of at least {n} modes (3^{n})")
    return m, n


if __name__ == "__main__":
    item_2(item_1())
    item_3()
