"""Kazemi, Perez, Somenzi, Soudjani, Trivedi, Velasquez (AAAI 2024), the room example.

Read as arXiv:2312.09938. Sixteen rooms in a ring, eq. (12), without noise as printed:

    T_j+ = T_j + 0.45 (T_(j+1) + T_(j-1) - 2 T_j) + 0.045 (-1 - T_j) + 0.09 (50 - T_j) u_j

Goal of every room: stay in [17, 23] for 40 steps and be in [21, 22] at some step. The paper trains
controllers under the assumption that the neighbours reach the same goal, and shows in Fig. 6 how
often they succeed in simulation. ddma computes the guarantee itself. Without noise a probability is
0 or 1, so the controllers for sure promises (ddma.methods.promise_control) answer it:

1. with the promise of the paper: "in [21, 22] at some step up to 40";
2. with a timetable: "so many degrees after so many steps".

Run:  python reproductions/aaai2024_kazemi.py
"""

import numpy as np

from ddma.core import (
    Box,
    Contract,
    LinearCoupling,
    Promise,
    check_contracts,
    falsify_contracts,
    interconnect,
)
from ddma.core.system.statespace import DiscreteTimeSystem
from ddma.methods.promise_control import control_part

SAFE, GOAL, N = Box([17.0], [23.0]), Box([21.0], [22.0]), 40
HEAT = np.linspace(0, 1, 101)[:, None]


class Room(DiscreteTimeSystem):
    """One room; it receives the temperatures of its two neighbours."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """The four corners in (T, neighbours) for one input: T+ is affine in T and grows with the
        neighbours' temperatures."""
        W = self.disturbance.support
        x_lo, x_hi, u_lo, u_hi = (np.atleast_2d(v) for v in (x_lo, x_hi, u_lo, u_hi))
        if not np.array_equal(u_lo, u_hi):
            raise ValueError("one input at a time")
        lo = [step(x, u_lo, W.lo[None]) for x in (x_lo, x_hi)]
        hi = [step(x, u_lo, W.hi[None]) for x in (x_lo, x_hi)]
        return np.minimum(*lo), np.maximum(*hi)


def step(x, u, w):
    """Eq. (12)."""
    return (
        x + 0.45 * (w.sum(axis=1, keepdims=True) - 2 * x) + 0.045 * (-1 - x) + 0.09 * (50 - x) * u
    )


def main():
    room = Room(
        step, SAFE, Box([0.0], [1.0]), disturbance=Box([17.0] * 2, [23.0] * 2), initial=SAFE
    )
    goal = Promise.deadline(GOAL, N, before=SAFE)
    c = control_part(room, Contract(goal, disturbances=Promise.stack([goal, goal])), 600, HEAT)
    lo, hi = c.grid.cell_boxes(np.flatnonzero(c.winning))
    print(f"promise of the paper: kept for sure from {lo.min():.2f} to {hi.max():.2f} degrees")
    cold = step(np.array([[17.0], [23.0]]), np.ones((2, 1)), np.full((2, 2), 17.0)).max()
    print(f"  with both neighbours at 17 and full heating a room reaches at most {cold:.2f}")

    low, high, slack = 17.0, 23.0, 0.04
    table = [Box([low], [high])]
    while low < 21 or high > 22:
        # the unknown part of what the neighbours send shrinks by a tenth per step; the room's own
        # heating moves the middle towards 21.5 as far as it can from every temperature, below 23
        aim = min(21.5 - 0.45 * (low + high), 23 - slack - 0.9 * high)
        own = np.clip(aim, 0.055 * high - 0.045, 4.455 - 0.035 * high)
        low, high = 0.9 * low + own - slack, 0.9 * high + own + slack
        table.append(Box([low], [high]))
    table.append(GOAL)
    promise = Promise.timetable(table)
    contract = Contract(promise, disturbances=Promise.stack([promise, promise]))
    c = control_part(room, contract, 600, HEAT)
    print(f"timetable: kept for sure from {100 * c.winning_fraction():.0f} % of the start cells")
    first = len(table) - 2
    loop = c.closed_loop(SAFE)
    n = 16
    F = np.zeros((2 * n, n))
    for i in range(n):
        F[2 * i, (i - 1) % n] = F[2 * i + 1, (i + 1) % n] = 1.0
    net = interconnect([loop] * n, disturbance_coupling=LinearCoupling(F), contracts=[contract] * n)
    report = check_contracts(net)
    print(f"  all 16 rooms in [21, 22] from step {first} on, proven: {report.proven}")
    print(f"  broken promises in simulation: {falsify_contracts(net, steps=N, runs=50)}")


if __name__ == "__main__":
    main()
