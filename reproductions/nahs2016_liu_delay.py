"""Liu and Ozay, Nonlinear Analysis: Hybrid Systems 22 (2016), Section 6, Fig. 4 (left) and
Fig. 5: adaptive cruise control when readings come late by less than a period (theory register
R-0267; ddma.methods.short_delays).

The example is that of ``nahs2016_liu.py`` (dv/dt = u - c0 - c1 v^2, dh/dt = 12 - v, period
0.5 s, headway h / v >= 1 always, h / v >= 1.2 and v <= 35 from some moment on), read
exactly, with a delay of at most r seconds. The section was read again on 2026-12-26 through an
automatic web reader, not in the original PDF. Reported: a controller exists for r = 0, 0.03,
..., 0.15, for fewer start states as r grows (Fig. 4, left), and none for r >= 0.2; a run from
h = 200 m, v = 28 m/s with delays up to 0.12 s over 250 control cycles meets the goal, with
an input that does not change at regular times (Fig. 5).

Three ways to treat the delay:

(1) the source's (Thm. 4.2): the next reading comes 0.5 s after the new input starts, the
    controller forgets the old input, so the start of a step is widened by r M. M bounds the
    speed of each coordinate for every input during the delay. On X it is 3.3 m/s^2 for v and
    23 m/s for h; v can pass 35 m/s during the delay, so 3.31 and 23.95 are used, which hold for
    every delay up to the period;
(2) the same clock, and the controller remembers the old input;
(3) readings every 0.5 s, and the controller remembers the old input.

Printed: from how many of the 4,200 cells the goal is guaranteed ((2) and (3): with the old
input 0), and the largest delay, in steps of 0.005 s up to the period, for which there is any.
(1) is also run without the margin on v. That is NOT sound; it shows which margin decides.

The labels hold at the instants of the readings. Column "between" strengthens them for (1) by the
distance moved in half a cycle, (r + 0.5) M / 2, as in the source's margin delta. The run of Fig. 5
uses this controller.

Run:  python reproductions/nahs2016_liu_delay.py
"""

from __future__ import annotations

import numpy as np
from nahs2016_liu import INPUTS, ORACLE, TAU, Headway, X, field

import ddma
from ddma.core import BoxMeasurement, build_measured_abstraction, cells_inside
from ddma.methods.interval_reachability import ode_flow
from ddma.methods.short_delays import (
    MonotoneFlow,
    ShortDelay,
    SwitchedInputOracle,
    WidenedStartOracle,
    input_pairs,
)

CELLS = [70, 60]
# From v in [0, 35] at most 0.5 s with dv/dt in [-3.31, 1.9]: v stays in [-1.7, 35.95], where
# |u - c0 - c1 v^2| <= 3.307 and |12 - v| <= 23.95
SPEED = np.array([3.31, 23.95])
LEVELS = (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2)
# dv/dt grows with u and does not depend on h; dh/dt falls with v
FLOW = MonotoneFlow(lambda t: ode_flow(field, t), [1, 0], [1], origin="signs of the field")
COAST = int(np.flatnonzero(INPUTS[:, 0] == 0)[0])


class Shrunk:
    """The set, made smaller by a margin per coordinate (sound for a box test)."""

    def __init__(self, inner, margin):
        self.inner, self.m = inner, np.asarray(margin, float)

    def boxes_inside(self, lo, hi):
        return self.inner.boxes_inside(lo - self.m, hi + self.m)

    def boxes_meeting(self, lo, hi):
        return self.inner.boxes_meeting(lo + self.m, hi - self.m)


def solve(oracle, inputs=INPUTS, margin=(0.0, 0.0)):
    """``(abstraction, stay controller, reach controller)``; the controllers are None when the
    goal can not be kept anywhere."""
    pairs = inputs is not INPUTS
    a = build_measured_abstraction(oracle, BoxMeasurement(2, 0.0), X, inputs, CELLS)
    safe = cells_inside(a, Shrunk(Headway(1.0), margin))
    goal = cells_inside(a, Shrunk(Headway(1.2, 35.0), margin)) & safe
    game = ShortDelay(a, INPUTS) if pairs else a
    if pairs:
        safe, goal = game.lift(safe), game.lift(goal)
    stay = ddma.safety(game, goal)
    if not stay.domain.any():
        return a, None, None
    return a, stay, ddma.reach_avoid(game, stay.domain, ~safe)


def source_form(r, speed=SPEED, margin=(0.0, 0.0)):
    """Way (1)."""
    return solve(WidenedStartOracle(ORACLE, r, speed), margin=margin)


def remembering(r, clock):
    """Ways (2) and (3)."""
    o = SwitchedInputOracle(FLOW, TAU, (0.0, r), clock=clock, speed=SPEED)
    return solve(o, input_pairs(INPUTS))


def winning(solution, pairs=False):
    """Number of winning cells (with the old input 0 for pairs)."""
    _, _, reach = solution
    if reach is None:
        return 0
    won = reach.domain
    return int(won.reshape(-1, len(INPUTS))[:, COAST].sum() if pairs else won.sum())


def largest_delay(works):
    """The largest delay on the grid of 0.005 s up to which ``works`` holds (bisection; here a
    larger delay only makes the boxes larger)."""
    lo, hi = 0, round(TAU / 0.005)
    if works(0.005 * hi):
        return 0.005 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if works(0.005 * mid) else (lo, mid)
    return 0.005 * lo


def run_fig5(r=0.12, cycles=250, seed=0):
    """The loop of Fig. 5 with random delays, followed also between the readings. Returns the
    times, states (v, h) and the moments at which the input may change."""
    a, stay, reach = source_form(r, margin=(r + TAU) * SPEED / 2)
    rng = np.random.default_rng(seed)
    cell = a.relation.witness.reading_cell
    x, u = np.array([28.0, 200.0]), np.zeros(1)
    assert reach.domain[cell(x)]
    t, times, path, starts = 0.0, [0.0], [x], []

    def drive(duration, parts):
        nonlocal t, x
        flow = ode_flow(field, duration / parts)
        for _ in range(parts):
            x = flow(x[None], u[None])[0]
            t += duration / parts
            times.append(t)
            path.append(x)

    for _ in range(cycles):
        q = cell(x)
        ctrl = stay if stay.domain[q] else reach
        p = int(ctrl.allowed_inputs(q)[0])
        drive(rng.uniform(1e-3, r), 3)  # the old input goes on until the new one arrives
        u = INPUTS[p]
        starts.append(t)
        drive(TAU, 10)
    return np.array(times), np.array(path), np.array(starts)


def main():
    print(
        "Liu and Ozay 2016, Sec. 6: cruise control, readings late by less than a period "
        "(0.5 seconds)"
    )
    print("source: a controller for r <= 0.15 seconds, none for r >= 0.2")
    print("winning cells of 4200")
    print("   r     (1) source's form  (1) between  (2) remembers  (3) remembers, fixed clock")
    for r in LEVELS:
        print(
            f"  {r:4.2f}  {winning(source_form(r)):10d}"
            f"  {winning(source_form(r, margin=(r + TAU) * SPEED / 2)):15d}"
            f"  {winning(remembering(r, 'restart'), True):13d}"
            f"  {winning(remembering(r, 'fixed'), True):13d}"
        )
    only_h = SPEED * [0, 1]
    for name, works in (
        ("(1) source's form", lambda r: winning(source_form(r)) > 0),
        ("(1) without the margin on v (not sound)", lambda r: winning(source_form(r, only_h)) > 0),
        ("(2) remembers the old input", lambda r: winning(remembering(r, "restart"), True) > 0),
        ("(3) remembers, fixed clock", lambda r: winning(remembering(r, "fixed"), True) > 0),
    ):
        print(f"largest delay with a controller, {name}: {largest_delay(works):.3f} seconds")
    t, x, starts = run_fig5()
    v, h = x[:, 0], x[:, 1]
    good = (h >= 1.2 * v) & (v <= 35)
    since = t[np.flatnonzero(~good)[-1] + 1] if not good.all() else 0.0
    gaps = np.diff(starts)
    print(
        f"Fig. 5, from v = 28, h = 200, delays up to 0.12 seconds, 250 cycles "
        f"({t[-1]:.0f} seconds): "
        f"least h / v {np.min(h / v):.2f} seconds, h / v >= 1.2 from {since:.1f} seconds on, "
        f"v between {v.min():.1f} and {v.max():.1f} m/s, "
        f"{gaps.min():.2f} to {gaps.max():.2f} seconds between input changes"
    )


if __name__ == "__main__":
    main()
