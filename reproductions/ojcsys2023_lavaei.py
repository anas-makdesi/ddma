"""Lavaei, Perez, Kazemi, Somenzi, Soudjani, Trivedi, Zamani (IEEE OJCSYS 2023), Table 1.

Read as arXiv:2208.03485. Two networks in a ring, one controller per part, neighbours as worst case:

    20 rooms:  T+ = (1 - 2 psi - beta - gamma u) T + psi (T_left + T_right)
                    + gamma T_h u + beta T_e + 0.1 noise,   stay in [17, 18] for 5 steps
    7 cells of a road:  x+ = 0.05 x + 0.45 x_before + 5 u + 1.7 noise,   stay in [0, 20] for 2 steps

Theorem 3.3 multiplies the probabilities of the parts and subtracts what their grid may be wrong by.
The paper learns the controllers, so its numbers for one part (p+) are those of its learned
controllers, which are not printed; ddma computes the best controller on a grid, with the grid error
already inside the number. Printed: the arithmetic of Table 1 from its own p+ and epsilon, ddma's
proven numbers, and a simulation of the whole network.

Run:  python reproductions/ojcsys2023_lavaei.py
"""

import numpy as np

from ddma.core import (
    Box,
    Contract,
    DiscreteTimeSystem,
    GaussianNoise,
    LinearCoupling,
    LinearSystem,
    StochasticSystem,
    check_contracts,
    estimate_contracts,
    interconnect,
)
from ddma.methods.random_promise_control import control_random_part

PSI, BETA, GAMMA, T_E, T_H = 0.001, 0.4, 0.5, -1.0, 30.0
HEAT = [1.1542, 1.1625, 1.1708, 1.1792, 1.1875, 1.1958]
# parts, p+ (dynamic programming), epsilon, p_low, share of 10^6 simulated runs
TABLE = {
    "rooms": (20, 0.999943, 0.004807, 0.902585, 0.998880),
    "road": (7, 0.996837, 0.006571, 0.932064, 0.999999),
}


def room() -> StochasticSystem:
    """One room; it receives the temperatures of its two neighbours."""

    def step(x, u, w):
        keep = 1 - 2 * PSI - BETA - GAMMA * u
        return keep * x + PSI * w.sum(axis=1, keepdims=True) + GAMMA * T_H * u + BETA * T_E

    def box(x_lo, x_hi, u_lo, u_hi):  # increasing in x (keep > 0) and in w; u is a point
        cold, warm = np.full((1, 2), 17.0), np.full((1, 2), 18.0)
        return step(x_lo, u_lo, cold), step(x_hi, u_hi, warm)

    nominal = DiscreteTimeSystem(
        step, Box([17.0], [18.0]), Box([1.15], [1.2]), disturbance=Box([17.0] * 2, [18.0] * 2)
    )
    return StochasticSystem.from_nominal(nominal, GaussianNoise(std=[0.1]), nominal_box=box)


def road() -> StochasticSystem:
    """One cell of the road; it receives the density of the cell before it."""
    nominal = LinearSystem(
        [[0.05]],
        [[5.0]],
        E=[[0.45]],
        state_space=Box([0.0], [20.0]),
        input_space=Box([0.0], [1.0]),
        disturbance=Box([0.0], [20.0]),
    )
    return StochasticSystem.from_nominal(nominal, GaussianNoise(std=[1.7]))


def ring(n: int, sides) -> LinearCoupling:
    """Part i receives the signals of the parts i + s, s in ``sides``."""
    F = np.zeros((n * len(sides), n))
    for i in range(n):
        for k, s in enumerate(sides):
            F[i * len(sides) + k, (i + s) % n] = 1.0
    return LinearCoupling(F)


def paper_bound(n: int, p: float, eps: float) -> float:
    """Eq. (6) of the paper for equal parts."""
    return p**n - 0.5 * ((1 + eps) ** n - (1 - eps) ** n)


def main(runs: int = 4000):
    cases = {
        "rooms": (room(), HEAT, 200, 5, (-1, 1), Box([17.5], [17.5])),
        "road": (road(), [0.0, 1.0], 400, 2, (-1,), Box([10.0], [10.0])),
    }
    for name, (part, inputs, cells, steps, sides, start) in cases.items():
        n, p_paper, eps, low, simulated = TABLE[name]
        print(f"{name}: {n} parts, {steps} steps")
        print(f"  Table 1, one part {p_paper}, network at least {low}, simulated {simulated}")
        print(f"  eq. (6) with the numbers of the paper: {paper_bound(n, p_paper, eps):.4f}")
        X = part.state_space
        contract = Contract(X, disturbances=part.disturbance.support, horizon=steps)
        c = control_random_part(part, contract, inputs, cells=cells)
        print(f"  ddma, one part, worst start: {c.value.min():.6f}, best start {c.value.max():.6f}")
        for where, box in (("any start", X), (f"start {start.lo[0]:g}", start)):
            loop = c.closed_loop(box)
            net = interconnect(
                [loop] * n, disturbance_coupling=ring(n, sides), contracts=[loop.contract] * n
            )
            report = check_contracts(net)
            assert report.proven
            sim = estimate_contracts(net, runs=runs)
            assert not sim.contradicts(report.probability)
            print(f"  ddma, network, {where}: at least {report.probability:.4f}")
            if where == "any start":
                print(f"    share of {runs} simulated runs: {sim.frequency:.3f}")


if __name__ == "__main__":
    main()
