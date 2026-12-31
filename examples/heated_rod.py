"""Keep the far end of a heated rod within 0.2 degrees of 20, with a proof.

One end of a rod is held at 15 or 25 degrees, chosen once per period. No heat leaves through the
other end, where the temperature should stay near 20. The state is a temperature for every point of
the rod. ddma gets the description of the rod and nothing else:

1. ``small_system`` finds four numbers that are enough (the slowest pattern and the last three
   inputs) and proves how far the far end can be from what they say: 0.0081 degrees;
2. ``product_grid`` makes a finite model of the small system with 1000 x 2 x 2 x 2 = 8,000 cells;
3. ``ddma.safety`` finds the smallest range in which the finite model can stay for ever;
4. the controller runs on the rod, computed here in a second way: with finite differences on
   400 points, not with the patterns that ddma uses.

Run: python examples/heated_rod.py (about 5 seconds).
"""

import numpy as np

import ddma
from ddma.core import Box, HeatedRod, carry_over, compose, refine, small_system
from ddma.methods.measured_control import output_safe_boxes
from ddma.methods.product_grid import product_grid

TARGET = 20.0


def the_rod():
    """The rod of this example."""
    return HeatedRod(
        length=1.0, diffusivity=0.1, period=1.0, temperatures=(15, 25), inputs=[15, 25]
    )


def smallest_range(rod, small, grid):
    """The smallest r for which the finite model can keep the far end within TARGET +- r for ever,
    to 1e-4, and its controller. The model has to keep r minus the proven error."""
    lo, hi = grid.X.cell_boxes(np.arange(grid.n_states))
    middle = float(rod.from_middle(TARGET))

    def solve(r):
        left = r - small.error
        if left <= 0:
            return None
        safe = output_safe_boxes(lo, hi, small.system.C, Box([middle - left], [middle + left]))
        controller = ddma.safety(grid, safe)
        return controller if controller.domain.any() else None

    bad, good = 0.0, rod.half_range + small.error
    while good - bad > 1e-4:
        r = (bad + good) / 2
        bad, good = (bad, r) if solve(r) else (r, good)
    return good, solve(good)


def finite_differences(rod, points=400):
    """``(x, step)``: the rod on ``points`` points, ``step(y, u)`` one period later. A check of the
    patterns that does not use them (all values from the middle)."""
    h = rod.length / points
    A = -2 * np.eye(points) + np.eye(points, k=1) + np.eye(points, k=-1)
    A[-1, -2] = 2  # no heat through the end
    scale = np.ones(points)
    scale[-1] = np.sqrt(0.5)  # makes the matrix symmetric
    values, Q = np.linalg.eigh(rod.diffusivity / h**2 * A * scale[:, None] / scale)
    E = (Q * np.exp(rod.period * values)) @ Q.T / scale[:, None] * scale
    return np.arange(1, points + 1) * h, lambda y, u: u + E @ (y - u)


def simulate(rod, small, grid, controller, runs=100, periods=60, seed=1):
    """Runs from random profiles. Before the winning set is reached, a simple rule heats when the
    slowest pattern is negative. Returns the number of runs that got there and the largest
    distance from TARGET after that."""
    x, step = finite_differences(rod)
    weight = np.full(x.size, x[0])
    weight[-1] /= 2
    slowest = 2 * weight * np.sin(np.pi / 2 * x / rod.length) / rod.length
    feedback = refine(controller, grid.as_abstraction())
    rng, low, high = np.random.default_rng(seed), *rod.input_space.points.ravel()
    middle, reached, worst = float(rod.from_middle(TARGET)), 0, 0.0
    for _ in range(runs):
        waves = np.sin(rng.uniform(0, 20) * x + rng.uniform(0, 6))
        y, past, inside = rod.half_range * rng.uniform(0, 1) * np.sign(waves), [], False
        for _ in range(periods):
            state = np.array([slowest @ y, *past[::-1][: small.memory]])
            u = None
            if len(past) >= small.memory:
                u, _ = feedback.choose(state)
            if u is not None:
                inside, worst = True, max(worst, abs(y[-1] - middle))
            elif inside:
                raise RuntimeError("the run left the winning set")
            u = float(np.ravel(u)[0]) if u is not None else (high if state[0] < 0 else low)
            y = step(y, u)
            past.append(u)
        reached += inside
    return reached, worst


def main():
    """Print the steps of the module docstring; returns the numbers."""
    rod = the_rod()
    small = small_system(rod, memory=3)
    print(f"small system: {small.system.n_x} states, proven error {small.error:.4f} degrees")
    grid = product_grid(small.system, 1000)
    r, controller = smallest_range(rod, small, grid)
    n = int(controller.domain.sum())
    print(
        f"finite model: {grid.n_states} cells; proven range {TARGET:g} +- {r:.4f} ({n} cells win)"
    )
    chain = compose(small.as_abstraction(), grid.as_abstraction())
    guarantee = carry_over("safety", chain, "control", inputs=()).guarantee(chain, "safety")
    print(
        f"guarantee for the rod itself: {guarantee.status}, rests on {len(chain.steps)} relations"
    )
    reached, worst = simulate(rod, small, grid, controller)
    print(f"finite differences: {reached} of 100 runs got there, then at most {worst:.4f} away")
    return {"error": small.error, "range": r, "winning": n, "reached": reached, "worst": worst}


if __name__ == "__main__":
    main()
