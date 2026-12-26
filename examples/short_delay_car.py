"""Following a car when the chosen acceleration starts late, by less than one period
(ddma.methods.short_delays, theory register R-0267).

The cars of ``late_readings_car.py``, now between the readings too: the gap g to the car in front
and the speed difference v follow

    dg/dt = v,    dv/dt = w - u,

with an acceleration u in {-3, ..., 3} m/s^2 chosen every second and any acceleration w in
[-0.5, 0.5] m/s^2 of the other car. Keep the gap between 5 and 35 m and |v| <= 6 m/s for
ever. The gap is read within 0.2 m and the speed difference within 0.1 m/s. The system
and all numbers are ddma's own illustration.

Reading, computing and sending takes time: the new acceleration starts r seconds after the
reading, and until then the old one goes on. For each r the script prints the share of true
start states (old acceleration 0) from which the goal is guaranteed, when the start of the new
input

- is known: the actuator waits until exactly r, or
- is not known: it is anywhere between 0 and r.

Before this a delay of any length counted as a full period (last row). Then a hard case runs
with random moments.

Run:  python examples/short_delay_car.py
"""

import numpy as np

from ddma.core import Box, BoxMeasurement, build_measured_abstraction, cells_inside
from ddma.methods.late_readings import late_safety, simulate_late
from ddma.methods.networked_control import NetworkDelays
from ddma.methods.short_delays import MonotoneFlow, ShortDelay, SwitchedInputOracle, input_pairs

X = Box([5.0, -6.0], [35.0, 6.0])
CELLS = [76, 41]
INPUTS = np.arange(-3.0, 4.0)[:, None]
COAST = 3  # index of u = 0, the input that acts before the first chosen one
ERROR = BoxMeasurement(2, [0.2, 0.1])


def flow_over(t):
    """The exact solution after the time t with u and w held."""

    def flow(x, u, w):
        a = w[:, 0] - u[:, 0]
        return np.stack([x[:, 0] + x[:, 1] * t + a * t * t / 2, x[:, 1] + a * t], axis=1)

    flow.exact = True
    return flow


# g and v increase with g, v and w and decrease with u [elementary]
FLOW = MonotoneFlow(flow_over, [0, 0], [1], [0], Box([-0.5], [0.5]), origin="signs")


def start_states():
    """A grid of true states."""
    g, v = np.meshgrid(np.linspace(5, 35, 31), np.linspace(-6, 6, 25), indexing="ij")
    return np.stack([g.ravel(), v.ravel()], axis=1)


def solve(delay):
    """The controller for one delay, a number or (least, largest)."""
    oracle = SwitchedInputOracle(FLOW, 1.0, delay)
    a = build_measured_abstraction(oracle, ERROR, X, input_pairs(INPUTS), CELLS)
    model = ShortDelay(a, INPUTS)
    return late_safety(model, NetworkDelays(0, 0), cells_inside(a, X), initial_input=COAST)


def main():
    pts = start_states()
    print("share of start states from which the gap stays in 5 to 35 m for ever")
    print("  new input starts after         exactly r   0 to r")
    for r in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        known, unknown = (100 * solve(d).guaranteed(pts).mean() for d in (r, (0.0, r)))
        print(f"  r = {r:4.2f} seconds              {known:6.1f} %   {unknown:6.1f} %")
    c = solve((0.0, 0.2))
    ok = c.guaranteed(pts)
    rng = np.random.default_rng(1)
    x0 = pts[ok][0]

    def plant(x, old, u):
        """One second: the old input until a random moment, then the new one."""
        w, start = rng.choice([-0.5, 0.5], (1, 1)), rng.uniform(0, 0.2)
        y = flow_over(start)(x[None], old[None], w)
        return flow_over(1 - start)(y, u[None], w)[0]

    run = simulate_late(c, plant, x0, 400, rng=rng)
    g = run["x"][:, 0]
    print(
        f"0 to 0.2 seconds, from gap {x0[0]:.0f} m, speed difference {x0[1]:.1f} m/s, 400 seconds: "
        f"gap between {g.min():.1f} and {g.max():.1f} m"
    )


if __name__ == "__main__":
    main()
