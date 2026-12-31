"""From which starts is a finished PID or H-infinity controller safe?
(ddma.methods.given_controller, theory register R-0352)

1. By hand: x+ = 1.2 x + u, the motor allows |u| <= 1, safe means |x| <= 6. The controller u = -x,
   cut off at 1, looks perfect near 0, but it is safe from [-5, 5] only: at 5.5 the motor is at its
   limit, x+ = 5.6, and x grows until it leaves the safe set.

2. A pendulum held upright, one simple step every tau = 0.1 s:

       th+ = th + tau om,   om+ = om + tau (9 sin th - 0.5 om + u + w),   |u| <= 6, |w| <= push.

   The angle th must stay within 0.5 rad and the speed om within 1.5 rad/s for ever. For a PD, a PID
   and an H-infinity controller the script prints the share of starts proven safe, the share
   that survives some simulated pushes (the true share is at most about that), and the share for the
   best controller found on the same cells of (th, om), which may choose one of 25 inputs each step.

The H-infinity controller sees only the angle and acts every 0.05 s. It was found with
control.hinfsyn of python-control for the linear pendulum (outputs th and 0.1 u, reading error with
weight 0.1); its very fast state was replaced by its steady value, so it has one state.
The system and all numbers are ddma's own illustration.

Run:  python examples/finished_controllers.py
"""

import control
import numpy as np

from ddma.core import Box, DiscreteTimeSystem, LinearSystem
from ddma.methods.given_controller import (
    FinishedController,
    check_controller,
    controller_from_control,
    pid_controller,
)

GRAVITY, FRICTION = 9.0, 0.5
SAFE = Box([-0.5, -1.5], [0.5, 1.5])


def pendulum(tau, push):
    """The pendulum and the limits of its slopes in (th, om, u, w)."""

    def step(x, u, w):
        th, om = x.T
        turn = GRAVITY * np.sin(th) - FRICTION * om + u[:, 0] + w[:, 0]
        return np.stack([th + tau * om, om + tau * turn], axis=1)

    def slopes(lo, hi):
        J = np.tile([[1, tau, 0, 0], [0, 1 - tau * FRICTION, tau, tau]], (len(lo), 1, 1))
        a, b = np.cos(lo[:, 0]), np.cos(hi[:, 0])  # the cosine is largest at 0
        low, high = J.copy(), J.copy()
        low[:, 1, 0] = tau * GRAVITY * np.minimum(a, b)
        top = np.where((lo[:, 0] <= 0) & (hi[:, 0] >= 0), 1.0, np.maximum(a, b))
        high[:, 1, 0] = tau * GRAVITY * top
        return low, high

    system = DiscreteTimeSystem(
        step, SAFE, Box([-6.0], [6.0]), disturbance=Box([-push], [push]), n_w=1, name="pendulum"
    )
    return system, slopes


def by_hand():
    line = LinearSystem([[1.2]], [[1.0]], Box([-6.0], [6.0]), Box([-1.0], [1.0]))
    found = check_controller(
        line, FinishedController([[-1.0]], limits=1.0), line.state_space, [600]
    )
    lo, hi = found.cells.cell_boxes(np.flatnonzero(found.starts))
    print(f"1. x+ = 1.2 x + u with u = -x cut off at 1: safe from {lo.min():.2f} to {hi.max():.2f}")
    print(f"   best controller on the same cells: {found.best_share:.1%} of [-6, 6]")


def show(label, controller, push, cells, tau=0.1, **more):
    system, slopes = pendulum(tau, push)
    found = check_controller(system, controller, SAFE, cells, slopes=slopes, **more)
    starts = SAFE.sample(np.random.default_rng(1), 4000)
    fails = found.loop.leaves(starts, SAFE, steps=300)
    assert not np.any(fails & found.contains(starts))
    print(f"   {label:34s} {found.share:6.1%} {1 - fails.mean():9.1%} {found.best_share:9.1%}")


def main():
    by_hand()
    pd = pid_controller(20, 0, 6, tau=0.1, limits=6, rate=True)
    pid = pid_controller(20, 5, 6, tau=0.1, limits=6, rate=True, integral_limits=0.3)
    print("2. pendulum, share of starts          proven  survives  best on the grid")
    show("PD 20, 6, push 0.2", pd, 0.2, [400, 400])
    show("PID 20, 5, 6, push 0.2", pid, 0.2, [160, 160], memory_cells=41)
    hinf = control.ss([[-10.095]], [[6.507]], [[8.226]], [[-20.148]])
    hinf = controller_from_control(hinf, tau=0.05, limits=6)
    more = {"reading": [[1.0, 0.0]], "memory_cells": 100, "tau": 0.05}
    show("H-infinity, angle only, push 0.2", hinf, 0.2, [200, 200], **more)
    show("PD 20, 6, push 1", pd, 1.0, [300, 300])
    show(
        "PD 40, 5, push 1", pid_controller(40, 0, 5, tau=0.1, limits=6, rate=True), 1.0, [300, 300]
    )


if __name__ == "__main__":
    main()
