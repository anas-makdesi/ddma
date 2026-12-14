"""History abstraction of the two-zone thermal cell from simulated readings (core change CR-1).

The plant is the benchmark ``thermal_two_zone`` (hierarchical-control manuscript, Sec. II,
eq. (1)): x+ = A x + B u + E w in deviation coordinates about 20 degC, inputs in [-1, 1]^2,
disturbances in [-0.4, 0.4]^2. Each zone is read only as cold (x_i < -0.5), fine or hot
(x_i > 0.5): these thresholds are a choice for this illustration, not from the manuscript.
The abstract state is the last l readings of both zones (Moor and Raisch 1999, Thm. 12),
built from observed runs, so it carries no guarantee for runs not observed: the script
counts how many fresh runs it admits.

Run:  python examples/history_thermal.py
"""

import numpy as np

from ddma.benchmarks import thermal_two_zone
from ddma.core import Signal, admits, history_abstraction

STEPS = 50


def reading(x):
    """-1 cold, 0 fine, +1 hot, per zone."""
    return np.where(x < -0.5, -1.0, np.where(x > 0.5, 1.0, 0.0))


def runs(system, rng, n):
    """``n`` runs of ``STEPS`` steps from states drawn in the comfort band, inputs and
    disturbances drawn uniformly at every step."""
    out = []
    for _ in range(n):
        x0 = rng.uniform(-1, 1, 2)
        u = rng.uniform(-1, 1, (STEPS, 2))
        w = rng.uniform(-0.4, 0.4, (STEPS, 2))
        out.append(Signal(reading(system.simulate(x0, u, w))))
    return out


def main():
    system = thermal_two_zone.benchmark().system
    rng = np.random.default_rng(0)
    train, fresh = runs(system, rng, 200), runs(system, rng, 200)
    print(f"{len(train)} training runs and {len(fresh)} fresh runs of {STEPS} steps")
    for length in (1, 2, 3):
        h = history_abstraction(train, length)
        ok = sum(bool(admits(h.system, s)) for s in fresh)
        print(
            f"l = {length}: {len(h.alphabet)} readings, {len(h.strings)} states, "
            f"{h.windows} windows of {length + 1} readings; fresh runs admitted: {ok}/200"
        )


if __name__ == "__main__":
    main()
