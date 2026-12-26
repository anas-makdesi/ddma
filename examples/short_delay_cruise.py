"""The cruise control of the TAC 2024 paper when a new input starts to act less than one period
after the reading (theory register R-0267).

The example is ``measured_cruise.py``: gap, follower's speed, leader's speed; the gap read within
0.1 m, both speeds exactly; the paper's one-step model with period T0 = 0.7 s, in which the
follower's acceleration enters through its sum over the period. An input that switches after r
seconds then acts like the average ((r u_old + (T0 - r) u_new) / T0). This is a model of the
delay inside the paper's own step, not a solution of the differential equation, and the numbers
depend on that choice.

Printed: the share of a grid of 30 x 20 x 10 true states from which the safety goal is guaranteed
(old input 0), when the switch happens at exactly r, or at an unknown moment from 0 to r.

Run:  python examples/short_delay_cruise.py [cells_d cells_vf cells_vl]   (about 10 min)
"""

from __future__ import annotations

import sys

import measured_cruise as cruise
import numpy as np

from ddma.core import BoxMeasurement, build_measured_abstraction, cells_inside
from ddma.methods.late_readings import late_safety
from ddma.methods.networked_control import NetworkDelays
from ddma.methods.short_delays import ShortDelay, input_pairs

COAST = int(np.flatnonzero(cruise.INPUTS[:, 0] == 0)[0])


class AverageInput:
    """Successor oracle for (old, new) rows. The one-step map is monotone in the acceleration, so
    the hull of the boxes for the ends of the delay range covers every moment between them."""

    margin, sources = cruise.ORACLE.margin, cruise.ORACLE.sources

    def __init__(self, least, largest):
        self.delays = (least, largest)
        self.name = f"average input, switch after {least:g} to {largest:g}"

    def assumption(self):
        return cruise.ORACLE.assumption()

    def box_image(self, lo, hi, u):
        T0 = cruise.T0
        boxes = [
            cruise.ORACLE.box_image(lo, hi, (r * u[:, :1] + (T0 - r) * u[:, 1:]) / T0)
            for r in self.delays
        ]
        return np.minimum(*(b[0] for b in boxes)), np.maximum(*(b[1] for b in boxes))


def share(least, largest, cells):
    """Percentage of the test states with a guarantee."""
    X = cruise.X
    a = build_measured_abstraction(
        AverageInput(least, largest),
        BoxMeasurement(3, [0.1, 0, 0]),
        X,
        input_pairs(cruise.INPUTS),
        cells,
    )
    c = late_safety(
        ShortDelay(a, cruise.INPUTS),
        NetworkDelays(0, 0),
        cells_inside(a, X.lo, X.hi),
        initial_input=COAST,
    )
    axes = [np.linspace(lo, hi, k) for lo, hi, k in zip(X.lo, X.hi, (30, 20, 10))]
    pts = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    return 100 * c.guaranteed(pts).mean()


def main():
    cells = [int(c) for c in sys.argv[1:4]] or [90, 90, 30]
    print(f"TAC 2024 cruise control, cells {cells}, gap read within 0.1 m, old input 0")
    for least, largest in ((0, 0), (0, 0.05), (0, 0.07), (0, 0.1), (0.1, 0.1), (0.35, 0.35)):
        print(
            f"  switch after {least:g} to {largest:g} seconds: {share(least, largest, cells):.1f} %"
        )


if __name__ == "__main__":
    main()
