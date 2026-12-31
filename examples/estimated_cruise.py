"""Cruise control when the speed of the car in front is estimated from the gap.

The car of ``examples/measured_cruise.py`` (Makdesi, Girard, Fribourg 2024, Sec. V-B) reads the gap
with an error of at most 0.1 m and its own speed exactly. The speed of the car in front is never
read. Two gap readings, T0 = 0.7 s apart, tell it: the gap changes by T0 (v_f - v_l), so

    s = v_f - (y+ - y) / T0   is v_l up to 2 * 0.1 / T0 = 0.29 m/s,

and until the next reading v_l can change by T0 times the leader's acceleration. That is the
estimator ``SpeedFromGaps`` below: it is written here, not in ddma, to show what an estimator of
your own must answer (``ddma.core.Estimator``).

The controller plans in two ways (``ddma.core.build_estimate_abstraction``):

- as a sensor: "v_l is within E of the estimate", and every step forgets what was known;
- followed: the next reading and the next estimate come from the same s, and s is limited by the
  present estimate.

Task: keep the gap in [5, 50] m and v_f in [0, 30] m/s for ever. Reported: the share of 6000 true
start states that are guaranteed. The first step is driven blind with a = 0, because one gap reading
says nothing about v_l.

Expected (leader at most 1 m/s^2, 113 x 90 x 40 cells, 8 pieces, about a minute): as a sensor 0 %,
followed 24.4 %. A 0 % can come from the grid: on 226 x 180 x 80 cells and with a leader of at most
0.5 m/s^2 the first way gives 26.2 % and the second 34.1 %.

Run:  python examples/estimated_cruise.py [leader_acceleration cells_d cells_vf cells_vl pieces]
"""

import sys

import numpy as np
from measured_cruise import F0, F1, F2, INPUTS, T0, M, X, step

import ddma
from ddma.core import (
    Box,
    EstimateSensor,
    EstimatingController,
    build_estimate_abstraction,
    cells_inside,
)
from ddma.methods.interval_reachability import MonotoneReachability

GAP_ERROR = 0.1
X_SPEED = (X.lo[2], X.hi[2])


class SpeedFromGaps:
    """Estimate z = (last gap reading, own speed, estimated speed of the car in front)."""

    name = "speed_from_two_gaps"

    def __init__(self, leader, pieces=1):
        self.pieces = pieces
        self.slack = 2 * GAP_ERROR / T0
        error = [GAP_ERROR, 0.0, T0 * leader + self.slack]
        within = Box(X.lo - [GAP_ERROR, 0, 0], X.hi + [GAP_ERROR, 0, 0])
        self.sensor = EstimateSensor(3, error, name="estimate", within=within)

    def start(self, y, guess=None):
        """The first estimate needs a range of v_l that is short enough."""
        lo, hi = guess.lo[2], guess.hi[2]
        if hi - lo > 2 * self.sensor.error_hi[2]:
            raise ValueError("drive one step blind first")
        return np.array([y[0], y[1], (lo + hi) / 2])

    def update(self, z, u, y):
        """s from the two gap readings."""
        s = z[1] - (y[0] - z[0]) / T0
        return np.array([y[0], y[1], np.clip(s, X.lo[2], X.hi[2])])

    def fitting(self, z, X):
        """Box of the states that fit."""
        lo, hi, _ = self.sensor.consistent_box(z[None], z[None], X)
        return lo[0], hi[0]

    def next_estimates(self, zlo, zhi, xlo, xhi, u):
        """s lies in the present range of v_l, widened by the slack; cut into pieces."""
        a, b = xlo[:, 2] - self.slack, xhi[:, 2] + self.slack
        k = np.arange(self.pieces + 1)[:, None] / self.pieces
        s = a + k * (b - a)
        s1, s2 = s[:-1], s[1:]
        speed = [v + T0 * (u[:, 0] - (F0 + F1 * v + F2 * v**2) / M) for v in (zlo[:, 1], zhi[:, 1])]
        lo = [zlo[:, 0] + T0 * (zlo[:, 1] - s2), np.broadcast_to(speed[0], s1.shape), s1]
        hi = [zhi[:, 0] + T0 * (zhi[:, 1] - s1), np.broadcast_to(speed[1], s1.shape), s2]
        W = self.sensor.within
        return np.clip(np.stack(lo, 2), W.lo, W.hi), np.clip(np.stack(hi, 2), W.lo, W.hi)

    def describe(self):
        """One line."""
        return f"the leader's speed from two gap readings (error {self.sensor.error_hi[2]:.2f} m/s)"

    def to_dict(self):
        """Plain data."""
        return {"type": "estimator", "name": self.name, "sensor": self.sensor.to_dict()}


def guaranteed_share(abst, domain, estimator, n=(30, 20, 10)):
    """Share of start states from which, after one blind step with a = 0, every estimate that can
    come out lies in a winning cell."""
    axes = [np.linspace(lo, hi, k) for lo, hi, k in zip(X.lo, X.hi, n)]
    x = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    y = step(x, np.zeros((len(x), 1)), np.zeros((len(x), 1)))[:, :2]
    ok = np.all((y >= X.lo[:2]) & (y <= X.hi[:2]), axis=1)
    e = np.array([GAP_ERROR, 0.0])
    s = np.clip(np.stack([x[:, 2] - estimator.slack, x[:, 2] + estimator.slack], 1), *X_SPEED)
    lo = np.column_stack([y - e, s[:, 0]])
    hi = np.column_stack([y + e, s[:, 1]])
    shape = np.array(abst.X.shape)
    W = estimator.sensor.within
    width = (W.hi - W.lo) / shape
    i = np.clip(np.floor((lo - W.lo) / width - 1e-9), 0, shape - 1).astype(int)
    j = np.clip(np.floor((hi - W.lo) / width + 1e-9), 0, shape - 1).astype(int)
    win = domain.reshape(shape)
    for r in np.flatnonzero(ok):
        ok[r] = win[tuple(slice(a, b + 1) for a, b in zip(i[r], j[r]))].all()
    return ok.mean()


def solve(leader, cells, pieces, follow):
    """Build the grid of estimates and solve the safety game."""
    W = Box([-leader], [leader])
    oracle = MonotoneReachability(step, eps=[0, 0, 1], delta=[1], W=W, origin="signs of eq. (38)")
    est = SpeedFromGaps(leader, pieces)
    abst = build_estimate_abstraction(oracle, est, X, INPUTS, cells, follow=follow)
    ctrl = ddma.safety(abst, cells_inside(abst, X))
    return est, abst, ctrl, guaranteed_share(abst, ctrl.domain, est)


def main():
    leader = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    cells = [int(c) for c in sys.argv[2:5]] if len(sys.argv) > 4 else [113, 90, 40]
    pieces = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    for follow in (False, True):
        est, abst, ctrl, share = solve(leader, cells, pieces, follow)
        print(
            f"{'followed' if follow else 'as a sensor'}: {100 * share:.1f} % guaranteed", flush=True
        )
    if not share:
        return
    rng = np.random.default_rng(1)
    car = EstimatingController(ctrl)
    x = np.array([-30.0, 15.0, 15.0])
    push = rng.uniform(-leader, leader)

    def drive(x, u):
        nonlocal push
        if rng.random() < 0.1:
            push = rng.uniform(-leader, leader)
        return step(x[None], u[None], np.array([[push]]))[0]

    def read(x):
        return np.array([x[0] + rng.uniform(-GAP_ERROR, GAP_ERROR), x[1]])

    guess = Box([-50, 0, 14.5], [-5, 30, 15.5])
    xs, _, zs = car.closed_loop(x, drive, read, 300, guess=guess, rng=rng, pick="random")
    off = np.abs(np.array(zs)[:, 2] - xs[:, 2]).max()
    print(
        f"300 steps: gap in [{-xs[:, 0].max():.1f}, {-xs[:, 0].min():.1f}] m, estimated speed "
        f"off by at most {off:.2f} m/s (proven: {est.sensor.error_hi[2]:.2f})"
    )


if __name__ == "__main__":
    main()
