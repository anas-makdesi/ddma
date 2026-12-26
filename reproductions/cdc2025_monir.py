"""Monir, Ait Si, Das, Jagtap, Saoud, Soudjani (CDC 2025), Examples 2 and 3 with a time limit.

    x_1+ = A x_1 + 0.001 x_2,   x_2+ = A x_2 + 0.0004 x_1,   A = [[0.1, -1], [-0.5, -0.2]]
    target 1: [-14, 10]^2, target 2: [-9, 9]^2

Example 2: be in the target exactly at step 3. Example 3: be in the target at some step up to 4.

Source: ``monir2025computation`` (docs/references.bib).

The paper searches the assumptions with a resilience metric and shows random runs (Figs. 3, 4). It
does not print the start sets, and the targets in Figs. 3 and 4 do not have the printed size, so
those figures cannot be redone (docs/REPRODUCTION.md). ddma starts from the other side: it takes a
box of start states and proves the promises, with everything the neighbour may do before the limit
in the contract. Printed: the largest start box [-s, s]^2 (one digit) for which the proof goes
through, a start box that is too large with a run that misses the target, and random runs.

Run:  python reproductions/cdc2025_monir.py
"""

import numpy as np

from ddma.core import (
    Box,
    Contract,
    LinearCoupling,
    LinearSystem,
    Promise,
    check_contracts,
    falsify_contracts,
    interconnect,
)

A = np.array([[0.1, -1.0], [-0.5, -0.2]])
C = (0.001, 0.0004)
TARGET = (Box([-14.0, -14.0], [10.0, 10.0]), Box([-9.0, -9.0], [9.0, 9.0]))
WIRES = LinearCoupling(np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]]))
NO_INPUT = {
    "input_space": Box([0.0], [0.0]),
    "input_coupling": LinearCoupling(None, np.zeros((2, 1))),
}


def network(s, promises):
    """Two parts, each started in [-s, s]^2, with the promise of each."""
    big = Box([-1e3, -1e3], [1e3, 1e3])
    parts = [
        LinearSystem(
            A,
            np.zeros((2, 1)),
            E=c * np.eye(2),
            input_space=Box([0.0], [0.0]),
            state_space=big,
            disturbance=big,
            initial=Box([-s, -s], [s, s]),
        )
        for c in C
    ]
    contracts = [Contract(promises[i], disturbances=promises[1 - i]) for i in (0, 1)]
    return interconnect(
        parts, disturbance_coupling=WIRES, reads="state", contracts=contracts, **NO_INPUT
    )


def sizes(s, steps):
    """Bounds |x_i(k)| <= b for k = 0, ..., steps, from one box to the next (as the check does)."""
    b = [[np.full(2, float(s))] for _ in C]
    for k in range(steps):
        for i, now in enumerate([v[k] for v in b]):
            b[i].append((np.abs(A) @ now + C[i] * b[1 - i][k]) * (1 + 1e-9))
    return b


def exact_time(s, N=3):
    """ "In the target at step N", with the bounds of the steps before."""
    out = []
    for i, b in enumerate(sizes(s, N)):
        out.append(Promise.timetable([Box(-v, v) for v in b[:N]] + [TARGET[i]], then=FREE))
    return out


def deadline(s, N=4):
    """ "In the target at some step up to N", never outside a box before."""
    out = []
    for i, b in enumerate(sizes(s, N)):
        largest = 1.01 * np.max(b, axis=0)  # the neighbour may be this large until its deadline
        out.append(Promise.deadline(TARGET[i], N, before=Box(-largest, largest), then=FREE))
    return out


FREE = Box([-1e3, -1e3], [1e3, 1e3])


def main():
    rng = np.random.default_rng(0)
    print("largest start boxes [-s, s]^2 with a proof, in steps of 0.5")
    for name, promise in (("example 2, at step 3", exact_time), ("example 3, by step 4", deadline)):
        best = None
        for s in np.arange(5.0, 40.0, 0.5):
            if not check_contracts(network(s, promise(s))).proven:
                break
            best = s
        net = network(best, promise(best))
        print(
            f"{name}: s = {best}; random search for a run that breaks it: {falsify_contracts(net)}"
        )
        x = rng.uniform(-best, best, (1000, 4))
        inside = []
        for _ in range(5):
            inside.append(
                [np.all((v >= T.lo) & (v <= T.hi), 1) for v, T in zip((x[:, :2], x[:, 2:]), TARGET)]
            )
            x = net.system.step(x, np.zeros((1000, 1)))
        inside = np.array(inside)  # step, part, run
        hits = inside[3] if promise is exact_time else inside.any(axis=0)
        print(f"  1000 random runs: part 1 in {hits[0].sum()}, part 2 in {hits[1].sum()}")
        print(f"  in the target at step 0: {inside[0, 0].sum()}, {inside[0, 1].sum()}")
        s = 40.0
        print(
            f"  s = {s}: broken in a run: {falsify_contracts(network(s, promise(s))) is not None}"
        )


if __name__ == "__main__":
    main()
