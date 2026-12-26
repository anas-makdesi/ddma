"""Five heated rooms in a ring, with noise: one controller, and a proven probability of comfort.

Every room loses heat to the outside and exchanges heat with its two neighbours. x_i is the
distance of its temperature from 20 degrees C, u_i the heating (in degrees per step) beyond what
holds 20 degrees, and the noise stands for doors, windows and people:

    x_i+ = 0.865 x_i + 0.045 (x_(i-1) + x_(i+1)) + u_i + 0.2 noise_i.

The numbers are chosen for illustration (the heat exchange is that of the benchmark
"rooms3_swikir").
How likely can all rooms be kept within 1 degree for 10 steps?

A finite model with 11 cells per room has 161,051 states and 243 joint inputs. Its full table would
have about 6e12 numbers. ddma keeps one small table per room, 219,615 numbers in total
(ddma.core.FactoredTransitions, theory page R-0227).

Run: python examples/five_rooms.py        (about 10 seconds on 4 cores)
"""

import numpy as np

import ddma
from ddma import core
from ddma.methods.coupling_compensator import robust_bounds
from ddma.methods.lifted_network import SlopeSystem, reduce_part, relate_network

N = 5


def main():
    room = SlopeSystem(A=[[0.865]], B=[[1.0]], G=[[0.2]], D=[[0.045]])
    cells = ddma.RectangularPartition.uniform([-1.1], [1.1], [11])
    small = reduce_part(room, [[1.0]], cells=cells)
    neighbours = {(i, j): [[1.0]] for i in range(N) for j in ((i - 1) % N, (i + 1) % N)}
    net = relate_network([small] * N, neighbours, delta=0.0)
    print(f"each room stays within {net.radii[0]:.3f} degrees of its model")

    a = net.as_abstraction([[-0.4, 0.0, 0.4]] * N)
    model = a.abstract.stochastic_transitions()
    print(f"{model.n_states} states, {model.n_inputs} inputs, {model.n_numbers()} numbers stored")

    comfort = core.Box([-1.0] * N, [1.0] * N)
    bounds = robust_bounds(a, 10, safe=comfort, recovery=lambda x, t: np.zeros(N))
    low, _ = bounds.at(np.zeros(N))
    print(f"all rooms within 1 degree for 10 steps from 20 degrees: at least {low:.4f}")

    rng = np.random.default_rng(0)
    runs = [bounds.controller.closed_loop(np.zeros(N), rng)[0] for _ in range(200)]
    good = np.mean([np.all(np.abs(x) <= 1.0) for x in runs])
    print(f"the share of 200 simulated runs is above that: {good >= low}")


if __name__ == "__main__":
    main()
