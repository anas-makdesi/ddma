"""Following a car when the gap is read with an error, one period late or not at all
(ddma.methods.late_readings, theory register R-0266).

Two states: the gap g to the car in front and the speed difference v (its speed minus ours).
Every second we choose an acceleration u in {-3, ..., 3} m/s^2; the other car accelerates by
any w in [-0.5, 0.5] m/s^2:

    g+ = g + v + (w - u) / 2,    v+ = v + w - u.

Keep the gap between 5 and 35 m and |v| <= 6 m/s for ever. The gap is read within 0.2 m and
the speed difference within 0.1 m/s. The system and all numbers are ddma's own illustration.

For each kind of late or lost reading the script prints the share of true start states from
which the goal is guaranteed. The controller acts on the cells of the last reading that
arrived and on its inputs since. Then the hardest case runs with explicit packets.

The fourth line covers a lost reading the way a late one is covered: each packet repeats the
reading before, and the controller always waits one period. That costs as much as a late
reading. The third line uses each reading at once and plans for a loss only when it comes.

Run:  python examples/late_readings_car.py
"""

import numpy as np

from ddma.core import (
    Box,
    BoxMeasurement,
    ReadingLosses,
    build_measured_abstraction,
    cells_inside,
)
from ddma.methods.interval_reachability import MonotoneReachability
from ddma.methods.late_readings import LostReadings, late_safety, simulate_late
from ddma.methods.networked_control import NetworkDelays

X = Box([5.0, -6.0], [35.0, 6.0])
CELLS = [76, 41]
INPUTS = np.arange(-3.0, 4.0)[:, None]
COAST = 3  # index of u = 0, the input that acts until the first chosen one does
ERROR = BoxMeasurement(2, [0.2, 0.1])


def step(x, u, w):
    """One period for rows x (k, 2), u (k, 1), w (k, 1)."""
    a = w[:, 0] - u[:, 0]
    return np.stack([x[:, 0] + x[:, 1] + a / 2, x[:, 1] + a], axis=1)


# g+ and v+ increase with g, v and w [elementary]
ORACLE = MonotoneReachability(
    step, eps=[0, 0], delta=[0], W=Box([-0.5], [0.5]), origin="signs of the two equations"
)
NOW, LATE = NetworkDelays(0, 0), NetworkDelays((0, 1), 0)
ONE = ReadingLosses.in_a_row(1)
CASES = [
    ("every reading at once", NOW, None),
    ("every reading up to one period late", LATE, None),
    ("one reading may be lost, not two in a row", NOW, ONE),
    ("the same, covered by repeating readings", NetworkDelays(0, 0, sensor_losses=1), None),
    ("late, and one may be lost", LATE, ONE),
]


def start_states():
    """A grid of true states."""
    g, v = np.meshgrid(np.linspace(5, 35, 31), np.linspace(-6, 6, 25), indexing="ij")
    return np.stack([g.ravel(), v.ravel()], axis=1)


def solve(delays, losses):
    """The controller for one kind of late or lost readings."""
    a = build_measured_abstraction(ORACLE, ERROR, X, INPUTS, CELLS)
    model = a if losses is None else LostReadings(a, losses)
    return late_safety(model, delays, cells_inside(a, X), initial_input=COAST)


def main():
    pts = start_states()
    print("share of start states from which the gap stays in 5 to 35 m for ever")
    for name, delays, losses in CASES:
        c = solve(delays, losses)
        ok = c.guaranteed(pts)
        print(f"  {name}: {100 * ok.mean():.1f} % ({c.game.n_states} states of the game)")
    rng = np.random.default_rng(1)
    x0 = pts[ok][ok.sum() // 2]

    def plant(x, u):
        return step(x[None], u[None], rng.choice([-0.5, 0.5], (1, 1)))[0]

    run = simulate_late(c, plant, x0, 400, rng=rng)
    lost = np.isnan(run["readings"][:, 0]).sum()
    print(
        f"last case from gap {x0[0]:.0f} m, speed difference {x0[1]:.1f} m/s, 400 s, "
        f"{lost} readings lost: gap between {run['x'][:, 0].min():.1f} and "
        f"{run['x'][:, 0].max():.1f} m"
    )


if __name__ == "__main__":
    main()
