"""Cruise control when the controller only sees noisy measurements (core requirement 1, CR-6).

The follower car of the TAC 2024 cruise-control example (Makdesi, Girard, Fribourg 2024,
Sec. V-B, eq. (38) and the values after it: T0 = 0.7 s, M_C = 1370 kg, drag
f0 + f1 v + f2 v^2), with the leader's speed held in [5, 25] m/s (the assumption of contract
(39), made true here by saturation, as in ``examples/unknown_mass_cruise.py``):

    d+ = d + (v_f - v_l) T0,   v_f+ = v_f + T0 (a - (f0 + f1 v_f + f2 v_f^2) / M_C),
    v_l+ = min(max(v_l + w T0, 5), 25),

on X = [-50, -5] x [0, 30] x [5, 25] (d is minus the gap), with the leader's acceleration
w in [-2, 2] m/s^2 and 7 accelerations a in {-3, ..., 3} m/s^2. Task: keep the state in X
for ever. The measurement errors are ddma's own illustration (the paper's controller reads
the exact state).

The script compares what the controller reads:

(a) the exact state (reading cells = state cells, error 0);
(b) the gap with an error of at most 0.1 m, the two speeds exactly;
(c) the gap with an error of at most 0.5 m (the size of a gap cell), the speeds exactly;
(d) the gap with an error of at most 0.1 m and the follower's speed exactly; the leader's
    speed is not measured, so the controller must act the same way for every v_l in [5, 25].

Expected (90 x 90 x 30 cells, about 2 minutes per 3-D case): (a) 26.8 %, (b) 25.3 %,
(c) and (d) nothing. In (d) the leader's speed may be anything in [5, 25] at every step for
a controller without memory, so the gap may change by 14 m per step; a controller that
remembers past readings estimates v_l from the change of the gap
(examples/knowledge_cruise.py, CR-6 step 2).

For each case it builds the abstraction on reading cells (``ddma.core.build_measured_abstraction``:
the error is paid at the start and at the end of each step; R-0075), solves safety, and
reports the fraction of true states from which the controller is guaranteed to keep the car
in X whatever the readings (every reading cell such a state may be read in is winning),
on a test grid of true states. Then it runs the case (b) controller in closed loop with
random errors.

Run:  python examples/measured_cruise.py [cells_d cells_vf cells_vl]
"""

import sys

import numpy as np

import ddma
from ddma.core import Box, BoxMeasurement, MeasuredController, build_measured_abstraction
from ddma.methods.interval_reachability import MonotoneReachability

T0, M, F0, F1, F2 = 0.7, 1370.0, 51.0, 1.2567, 0.4342
X = Box([-50.0, 0.0, 5.0], [-5.0, 30.0, 25.0])
W = Box([-2.0], [2.0])
INPUTS = np.arange(-3.0, 4.0)[:, None]


def step(x, u, w):
    """One step for rows x (k, 3), u (k, 1), w (k, 1)."""
    d, vf, vl = x[:, 0], x[:, 1], x[:, 2]
    a = u[:, 0]
    return np.stack(
        [
            d + (vf - vl) * T0,
            vf + T0 * (a - (F0 + F1 * vf + F2 * vf**2) / M),
            np.clip(vl + w[:, 0] * T0, 5.0, 25.0),
        ],
        axis=1,
    )


# monotone: d+ increases with d and v_f, decreases with v_l; v_f+ increases with v_f on
# [0, 30] (1 - T0 (f1 + 2 f2 v_f) / M > 0); v_l+ increases with v_l and w [elementary]
ORACLE = MonotoneReachability(step, eps=[0, 0, 1], delta=[1], W=W, origin="signs of eq. (38)")


def guaranteed_fraction(abst, ctrl, n=(30, 20, 10)):
    """Fraction of a test grid of true states all of whose possible readings lie in winning
    reading cells."""
    axes = [np.linspace(lo, hi, k) for lo, hi, k in zip(X.lo, X.hi, n)]
    pts = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    wit = abst.relation.witness
    ok = np.array([ctrl.domain[wit.abstract_states(x)].all() for x in pts])
    return ok.mean()


def run(name, measurement, cells):
    """Build, solve, report."""
    abst = build_measured_abstraction(ORACLE, measurement, X, INPUTS, cells)
    safe = ddma.core.cells_inside(abst, X.lo, X.hi)
    ctrl = ddma.safety(abst, safe)
    frac = guaranteed_fraction(abst, ctrl)
    print(
        f"({name}) {measurement.describe()}: {abst.X.n_cells} reading cells, "
        f"{int(ctrl.domain.sum())} winning; guaranteed for {100 * frac:.1f} % of the test states"
    )
    return abst, ctrl


def main():
    cells = [int(c) for c in sys.argv[1:4]] if len(sys.argv) >= 4 else [90, 90, 30]
    run("a", BoxMeasurement(3, 0.0), cells)
    abst, ctrl = run("b", BoxMeasurement(3, [0.1, 0.0, 0.0]), cells)
    run("c", BoxMeasurement(3, [0.5, 0.0, 0.0]), cells)
    run("d", BoxMeasurement(3, [0.1, 0.0], measured=(0, 1)), cells[:2])
    mc = MeasuredController(ctrl)
    rng = np.random.default_rng(1)
    x0 = np.array([-30.0, 15.0, 15.0])
    if not mc.in_domain(mc.measurement.read(x0[None], rng)[0]):
        print("the start state is not guaranteed for case (b)")
        return

    def plant(x, u):
        return step(x[None], u[None], rng.uniform(-2, 2, (1, 1)))[0]

    xs, _, _ = mc.closed_loop(x0, plant, 300, rng, pick="random")
    print(
        f"closed loop (b), 300 steps with random errors and leader: gap in "
        f"[{-xs[:, 0].max():.2f}, {-xs[:, 0].min():.2f}] m, v_f in "
        f"[{xs[:, 1].min():.2f}, {xs[:, 1].max():.2f}] m/s (X: gap 5 to 50 m)"
    )


if __name__ == "__main__":
    main()
