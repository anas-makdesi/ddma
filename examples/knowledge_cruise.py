"""Cruise control with the leader's speed unmeasured: a controller that remembers its readings
(core requirement 1, CR-6, step 2).

The follower car of the TAC 2024 cruise-control example (Makdesi, Girard, Fribourg 2024,
Sec. V-B, eq. (38); the model and the box X of ``examples/measured_cruise.py``). The
controller reads the gap within 0.1 m and its own speed exactly, but **not the leader's
speed**. Without memory no controller exists (``examples/measured_cruise.py``, case (d)): the
leader may drive at any speed in [5, 25] m/s at every step.

Here the controller keeps a *knowledge box*: the states consistent with all its readings so
far (``ddma.core.build_knowledge_abstraction``, R-0076; idea of Majumdar, Ozay, Schmuck 2020).
Two gap readings one step apart say how fast the leader drove; the leader's speed is then
known to a few m/s, and the box is updated at every step. At the start the controller knows
nothing about the leader's speed, so it applies one blind input (a = 0) before it acts.

Reported: the number of knowledge boxes, how many are winning, and the share of true states
(test grid as in ``measured_cruise.py``) from which the loop is guaranteed to stay in X. Then
a closed-loop run with random errors and a random leader.

Expected (reading cells 113 x 90, knowledge cells 450 x 90 x 40, about 11 min, 8 GB):
1 679 020 knowledge boxes, 317 766 winning; 0.0 % guaranteed from the first reading, 10.3 %
after one blind step (docs/guides/measurements.md, "Controllers that remember their readings").
The gap's reading cells (0.4 m) and its error (0.1 m) are multiples of the knowledge cells
(0.1 m), so the set of states consistent with a reading is a union of knowledge cells and the
rounding loses nothing; with knowledge cells that are not lined up no box is winning.

Run:  python examples/knowledge_cruise.py [reading_d reading_vf know_d know_vf know_vl]
"""

import sys

import numpy as np
from measured_cruise import INPUTS, ORACLE, X, step

import ddma
from ddma.core import BoxMeasurement, KnowledgeController, build_knowledge_abstraction

BLIND = 3  # index of a = 0 m/s^2 in INPUTS


def main():
    cells = [int(c) for c in sys.argv[1:6]] if len(sys.argv) >= 6 else [113, 90, 450, 90, 40]
    meas = BoxMeasurement(3, [0.1, 0.0], measured=(0, 1))
    abst = build_knowledge_abstraction(
        ORACLE, meas, X, INPUTS, cells[:2], cells[2:], first_inputs=(BLIND,)
    )
    ctrl = ddma.safety(abst, abst.inside(X))
    kc = KnowledgeController(ctrl)
    axes = [np.linspace(lo, hi, k) for lo, hi, k in zip(X.lo, X.hi, (30, 20, 10))]
    pts = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    g0 = kc.guaranteed(pts)
    g1 = kc.guaranteed(pts, first_input=BLIND)
    print(f"{meas.describe()}, with memory")
    print(
        f"{abst.n_states} knowledge boxes, {int(ctrl.domain.sum())} winning; guaranteed for "
        f"{100 * g0.mean():.1f} % of the test states from the first reading, "
        f"{100 * g1.mean():.1f} % after one blind step with a = 0"
    )
    rng = np.random.default_rng(1)
    starts = pts[g1]
    if len(starts) == 0:
        return
    x0 = starts[len(starts) // 2]

    def plant(x, u):
        return step(x[None], u[None], rng.uniform(-2, 2, (1, 1)))[0]

    run = kc.closed_loop(x0, plant, 300, rng, pick="random", first_input=BLIND)
    lo, hi = abst.boxes(run.states)
    width = hi[:, 2] - lo[:, 2]
    print(
        f"closed loop from gap {-x0[0]:.1f} m, v_f {x0[1]:.1f}, v_l {x0[2]:.1f} m/s, 300 steps: "
        f"gap in [{-run.xs[:, 0].max():.2f}, {-run.xs[:, 0].min():.2f}] m (X: 5 to 50 m); "
        f"leader speed known within {np.median(width[1:]):.1f} m/s (median box width)"
    )


if __name__ == "__main__":
    main()
