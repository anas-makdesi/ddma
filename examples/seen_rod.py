"""Keep the far end of a rod near 20 degrees when the heater is wrong and there is one thermometer.

The rod of ``heated_rod.py``: one end is heated, no heat leaves through the other end, where the
temperature should stay near 20. Now

- the heater can be set to 15, 16, ..., 25, but is wrong by up to 0.5 degrees, also within a period;
- nobody sees the whole profile. One thermometer at the far end is wrong by up to 0.1 degrees.

ddma keeps one number for the slowest pattern of the profile and the last two inputs. The inputs are
known; the number has to be estimated. This script

1. gives the proven error of the estimate without and with the thermometer: 0.637 and 0.312;
2. finds the smallest range in which the far end can be kept for ever, for three ways to use the
   thermometer: never, only for the start, and at every step;
3. runs the best one 100 times on the rod, computed in a second way (finite differences), with
   heater errors that change four times per period and random reading errors.

Run: python examples/seen_rod.py (about 10 seconds).
"""

import importlib.util
from pathlib import Path

import numpy as np

import ddma
from ddma.core import (
    Box,
    HeatedRod,
    carry_over,
    compose,
    refine,
    see_small_system,
    small_system,
)
from ddma.methods.measured_control import output_safe_boxes
from ddma.methods.product_grid import product_grid

TARGET = 20.0
READING = 0.1
HEATER = 0.5


def _heated_rod():
    """The script ``heated_rod.py`` next to this one (its finite differences are used)."""
    spec = importlib.util.spec_from_file_location(
        "heated_rod", Path(__file__).with_name("heated_rod.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def the_rod(period=1.0):
    """The rod of this example."""
    return HeatedRod(1.0, 0.1, period, (15, 25), np.arange(15.0, 26.0), heater_error=HEATER)


def smallest_range(system, error, grid, middle=0.0):
    """The smallest r for which the grid can keep the far end within r of the target for ever, to
    1e-3, and its controller. The model has to keep r minus the proven error."""
    lo, hi = grid.X.cell_boxes(np.arange(grid.n_states))

    def solve(r):
        left = r - error
        if left <= 0:
            return None
        safe = output_safe_boxes(lo, hi, system.C, Box([middle - left], [middle + left]))
        controller = ddma.safety(grid, safe)
        return controller if controller.domain.any() else None

    bad, good = 0.0, 6.0
    while good - bad > 1e-3:
        r = (bad + good) / 2
        bad, good = (bad, r) if solve(r) else (r, good)
    return good, solve(good)


def simulate(rod, seen, grid, controller, runs=100, periods=60, seed=1):
    """Runs from random profiles, computed with finite differences. Before the controller works, a
    simple rule steers the estimate to the middle. Returns how many runs got to the controller and
    the largest distance from the target after that."""
    quarter = the_rod(rod.period / 4)
    x, step = _heated_rod().finite_differences(quarter)
    feedback = refine(controller, grid.as_abstraction())
    inputs, rng = rod.input_space.points.ravel(), np.random.default_rng(seed)
    reached, worst = 0, 0.0

    def period(y, u, side):
        for _ in range(4):
            y = step(y, u + HEATER * (side if rng.random() < 0.8 else rng.uniform(-1, 1)))
        return y

    def read(y):
        return [y[-1] + READING * rng.choice([-1, 1])]

    for _ in range(runs):
        y = rod.half_range * np.sign(np.sin(rng.uniform(0, 20) * x + rng.uniform(0, 6)))
        side, past, inside = rng.choice([-1, 1]), [], False
        for _ in range(seen.small.memory):
            past.insert(0, float(rng.choice(inputs)))
            y = period(y, past[0], side)
        estimate = seen.start(past, read(y))
        for _ in range(periods):
            u = feedback.choose(estimate.state)[0] if estimate.ready else None
            if u is not None:
                inside, worst = True, max(worst, abs(y[-1]))
                u = float(np.ravel(u)[0])
            elif inside:
                raise RuntimeError("the run left the winning set")
            else:
                u = float(inputs[np.argmin(abs(inputs + 2 * estimate.state[0]))])
            side = -side if rng.random() < 0.1 else side
            y = period(y, u, side)
            estimate.observe([u], read(y))
        reached += inside
    return reached, worst


def main():
    """Print the steps of the module docstring; returns the numbers."""
    rod = the_rod()
    small = small_system(rod, memory=2)
    print(f"small system: {small.system.n_x} states, proven error {small.error:.3f} degrees")
    ways = {
        "no thermometer": see_small_system(small, error=0.65),
        "thermometer for the start only": see_small_system(small, [1.0], READING, gain=0),
        "thermometer at every step": see_small_system(small, [1.0], READING),
    }
    blind = see_small_system(small).slow_error[0]
    full = ways["thermometer at every step"].slow_error[0]
    print(f"slowest pattern known up to {blind:.3f} without, {full:.3f} with a thermometer")
    ranges, found = {}, {}
    grid = product_grid(small.system, 200)
    ranges["whole profile seen"] = smallest_range(small.system, small.error, grid)[0]
    for name, seen in ways.items():
        grid = product_grid(seen.system, 200)
        ranges[name], controller = smallest_range(seen.system, seen.error, grid)
        found[name] = seen, grid, controller
    for name, r in ranges.items():
        print(f"  {name}: far end within {TARGET:g} +- {r:.3f}")
    name = "thermometer for the start only"
    seen, grid, controller = found[name]
    chain = compose(seen.as_abstraction(), grid.as_abstraction())
    guarantee = carry_over("safety", chain, "control", inputs=()).guarantee(chain, "safety")
    print(f"guarantee for the rod itself: {guarantee.status}")
    ready, worst = simulate(rod, seen, grid, controller)
    print(f"finite differences: {ready} of 100 runs got there, then at most {worst:.3f} away")
    return {
        "blind": blind,
        "seen": full,
        "ranges": ranges,
        "range": ranges[name],
        "ready": ready,
        "worst": worst,
    }


if __name__ == "__main__":
    main()
