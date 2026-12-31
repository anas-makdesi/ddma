"""The check of a finished controller when the equation is not known, only measurements
(ddma.methods.measured_controller, theory register R-0260)

The pendulum of examples/finished_controllers.py, push up to 0.2, |u| <= 6. The transitions
(state, input, next state) were recorded with random inputs, not with the controller. Known are
only: how much the push can change the next state, and limits of the slopes. "Exact" slopes are the
smallest and largest slopes on the safe set; "20 % loose" ones allow 20 % more on both sides for the
speed. The model has as many cells per axis (angle, speed, input) as the grid.

The script prints the share of starts proven safe, with the share proven with the equation on the
same cells beside it, and the share that survives simulated pushes. "Joined only" leaves the
slopes out of the check of the controller (rule 1 of R-0260 alone). The simulation uses the true
equation and is no part of any proof.

Run:  python examples/measured_controllers.py
"""

import sys
from pathlib import Path

import numpy as np

from ddma import BoundedDerivativeModel, RectangularPartition
from ddma.methods.given_controller import ControlledLoop, check_controller, pid_controller

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finished_controllers import FRICTION, GRAVITY, SAFE, pendulum  # noqa: E402

TAU, PUSH = 0.1, 0.2


def measurements(number, seed=3):
    """Transitions from random states and random inputs."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(SAFE.lo, SAFE.hi, (number, 2))
    u, w = rng.uniform(-6, 6, (number, 1)), rng.uniform(-PUSH, PUSH, (number, 1))
    return x, u, pendulum(TAU, PUSH)[0].step(x, u, w)


def learned(number, cells, loose=0.0):
    """The model from the measurements; ``loose``: how much wider the slopes of the speed are."""
    pull = TAU * GRAVITY * np.array([np.cos(0.5), 1.0])
    lo = np.array([[1, TAU, 0], [pull[0], 1 - TAU * FRICTION, TAU]])
    hi = np.array([[1, TAU, 0], [pull[1], 1 - TAU * FRICTION, TAU]])
    lo[1], hi[1] = (1 - loose) * lo[1], (1 + loose) * hi[1]
    grid = RectangularPartition.uniform([*SAFE.lo, -6], [*SAFE.hi, 6], [cells] * 3)
    w = np.array([0.0, TAU * PUSH])
    return BoundedDerivativeModel.from_data(
        *measurements(number), grid, lo[:, :2], hi[:, :2], lo[:, 2:], hi[:, 2:], -w, w,
        method="growth",
    )  # fmt: skip


class CellsOnly:
    """The same model without its slopes."""

    def __init__(self, model):
        self.partition, self.successor_bounds = model.partition, model.successor_bounds
        self.guarantee, self.n_x = model.guarantee, model.n_x


def main():
    pd = pid_controller(20, 0, 6, tau=TAU, limits=6, rate=True)
    pid = pid_controller(20, 5, 6, tau=TAU, limits=6, rate=True, integral_limits=0.3)
    system, slopes = pendulum(TAU, PUSH)
    starts = SAFE.sample(np.random.default_rng(1), 4000)
    print("controller, slopes, measurements, cells           proven  with equation  survives")
    cases = (
        ("PD 20, 6", pd, "exact", 20_000, 201),
        ("PD 20, 6", pd, "20 % loose, joined only", 20_000, 201),
        ("PD 20, 6", pd, "20 % loose", 20_000, 201),
        ("PD 20, 6", pd, "20 % loose", 2_000, 201),
        ("PD 20, 6", pd, "20 % loose", 2_000, 21),
        ("PD 20, 6", pd, "20 % loose, joined only", 2_000, 21),
        ("PID 20, 5, 6", pid, "exact", 20_000, 81),
        ("PID 20, 5, 6", pid, "20 % loose", 20_000, 81),
    )
    known, fails = {}, {}
    for label, controller, how, number, cells in cases:
        if (label, cells) not in known:
            known[label, cells] = check_controller(
                system, controller, SAFE, [cells] * 2, slopes=slopes, inputs=None
            ).share
            loop = ControlledLoop(system, controller, None, slopes)
            fails[label] = loop.leaves(starts, SAFE, steps=300)
        model = learned(number, cells, 0.0 if how == "exact" else 0.2)
        model = CellsOnly(model) if "only" in how else model
        found = check_controller(model, controller, SAFE, inputs=None)
        assert not np.any(fails[label] & found.contains(starts))
        name = f"{label}, {how}, {number:,}, {cells}"
        survives = 1 - fails[label].mean()
        print(f"{name:48s} {found.share:7.1%} {known[label, cells]:14.1%} {survives:9.1%}")


if __name__ == "__main__":
    main()
