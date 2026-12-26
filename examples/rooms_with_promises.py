"""Heated rooms in a ring that promise each other comfort with a probability.

The rooms of examples/five_rooms.py: x_i is the distance from 20 degrees C,

    x_i+ = 0.865 x_i + 0.045 (x_(i-1) + x_(i+1)) + u_i + 0.2 noise_i.

There, one finite model holds all five rooms. Here every room promises "I stay within 1 degree for
10 steps, as long as my neighbours do", with a probability that is computed from the room alone. The
promises are then combined (ddma.core.check_contracts, theory page R-0241), so 100 equal rooms
cost no more than one.

Run: python examples/rooms_with_promises.py        (about 5 seconds)
"""

import numpy as np

from ddma.core import (
    Box,
    Contract,
    GaussianNoise,
    LinearCoupling,
    LinearSystem,
    Promise,
    StochasticSystem,
    check_contracts,
    estimate_contracts,
    interconnect,
)
from ddma.methods.random_promise_control import control_random_part

COMFORT = Box([-1.0], [1.0])


def room(limit: float) -> StochasticSystem:
    """One room; it receives the temperatures of its two neighbours."""
    quiet = LinearSystem(
        [[0.865]],
        [[1.0]],
        E=[[0.045, 0.045]],
        state_space=Box([-limit], [limit]),
        input_space=Box([-1.0], [1.0]),
        disturbance=Box([-limit] * 2, [limit] * 2),
    )
    return StochasticSystem.from_nominal(quiet, GaussianNoise(std=[0.2]))


def ring(loop, n: int, noise=None):
    """``n`` equal rooms in a ring."""
    F = np.zeros((2 * n, n))
    for i in range(n):
        F[2 * i, (i - 1) % n] = F[2 * i + 1, (i + 1) % n] = 1.0
    return interconnect(
        [loop] * n,
        disturbance_coupling=LinearCoupling(F),
        contracts=[loop.contract] * n,
        noise=noise,
    )


def main():
    here = Box([0.0], [0.0])
    contract = Contract(COMFORT, disturbances=Promise.stack([COMFORT, COMFORT]), horizon=10)
    print("cells  one room   5 rooms   100 rooms   (10 steps from 20 degrees)")
    for cells in (11, 41, 201):
        c = control_random_part(room(1.1), contract, [-0.4, 0.0, 0.4], cells=cells)
        loop = c.closed_loop(here)
        p = [check_contracts(ring(loop, n)).probability for n in (5, 100)]
        print(f"{cells:5d}  {loop.contract.probability:.4f}     {p[0]:.4f}    {p[1]:.4f}")
    print(
        f"share of 2000 simulated runs, 5 rooms: {estimate_contracts(ring(loop, 5)).frequency:.3f}"
    )

    # the same weather in all rooms: every noise is half weather, half its own
    n = 5
    weather = GaussianNoise(cov=0.04 * (0.5 * np.eye(n) + 0.5 * np.ones((n, n))))
    same = check_contracts(ring(loop, n, weather)).probability
    print(f"5 rooms that share half of their noise: at least {same:.4f}")

    # a cold start: a timetable, with a probability
    limits = [max(1.0, 3.0 - 0.25 * k) for k in range(13)]
    table = Promise.timetable([Box([-s], [s]) for s in limits])
    warm = Contract(table, disturbances=Promise.stack([table, table]), horizon=20)
    c = control_random_part(room(3.0), warm, np.linspace(-1, 1, 11), cells=300)
    loop = c.closed_loop(Box([-2.5], [2.5]))
    low = check_contracts(ring(loop, n)).probability
    print(f"5 rooms up to 2.5 degrees off, within 1 degree from step 8 to 20: at least {low:.4f}")


if __name__ == "__main__":
    main()
