"""Learning and controlling a heated room through a thermometer with an error.

The room's temperature x (in degrees C) follows x+ = x + 0.2 (15 - x) + 2 u + w, with heater
power u in [0, 1] and |w| <= 0.02. ddma does not know this law. It knows that a warmer room
or more heating gives a warmer room later (monotone model), or bounds on the slopes, and it
sees 4,000 transitions read by a thermometer that is wrong by up to v. The controller reads
the same thermometer and must keep the true temperature in [19.5, 20.5].

For each v the script prints which share of [19.5, 20.5] is guaranteed, and how many of 5,000
true transitions break the learned model, with the correction for the sensor error
(theory register R-0206) and without it.

Run:  python examples/sensor_error_room.py
"""

import numpy as np

import ddma
from ddma import BoundedDerivativeModel, MinimalSimulatingMap, RectangularPartition
from ddma.core import (
    Box,
    BoxMeasurement,
    DiscreteTimeSystem,
    MeasuredController,
    build_measured_abstraction,
    cells_inside,
)

W = 0.02
X = Box([19.5], [20.5])
INPUTS = np.linspace(0, 1, 11)[:, None]
JOINT = RectangularPartition.uniform([17, 0], [23, 1], [120, 10])


def room(x, u, w):
    """The true law, used only to make data and to test."""
    return x + 0.2 * (15 - x) + 2.0 * u + w


class Learned:
    """A learned map (state, input) -> next state as a successor oracle."""

    name, sources = "learned from readings", ()

    def __init__(self, model):
        self.model = model

    def box_image(self, lo, hi, u):
        """Boxes of next states from the boxes ``[lo, hi]`` under the inputs ``u``."""
        return self.model.box_bounds(np.hstack([lo, u]), np.hstack([hi, u]))

    def assumption(self):
        """The first assumption of the model (monotone)."""
        return self.model.guarantee.assumptions[0]


def readings(v, n=4000, seed=0):
    """Transitions as the thermometer shows them."""
    sys_ = DiscreteTimeSystem(
        room,
        Box([17.0], [23.0]),
        Box([0.0], [1.0]),
        disturbance=Box([-W], [W]),
        measurement_noise=Box([-v], [v]),
        name="heated room",
    )
    return sys_.sample_transitions(np.random.default_rng(seed), n).readings()


def broken(bounds, n=5_000):
    """How many of ``n`` true transitions lie outside the model."""
    rng = np.random.default_rng(1)
    x, u = rng.uniform(17.5, 22.5, (n, 1)), rng.uniform(0, 1, (n, 1))
    lo, hi = bounds(x, u)
    y = room(x, u, rng.uniform(-W, W, (n, 1)))
    return int(np.sum((y < lo - 1e-9) | (y > hi + 1e-9)))


def guaranteed(model, v):
    """Share of the true temperatures in [19.5, 20.5] from which the loop is guaranteed."""
    meas = BoxMeasurement(1, v)
    abst = build_measured_abstraction(Learned(model), meas, X, INPUTS, [80])
    ctrl = MeasuredController(ddma.safety(abst, cells_inside(abst, X)))
    x = np.linspace(19.5, 20.5, 401)[:, None]
    ok = np.ones(len(x), bool)
    for e in np.linspace(-v, v, 21):  # every reading of x must be a winning one
        ok &= np.array([ctrl.in_domain(y) for y in x + e])
    return float(ok.mean())


def run(v):
    """The row of the table for the sensor error ``v``."""
    Xr, Ur, Xn = readings(v)
    Z = np.hstack([Xr, Ur])
    fixed = MinimalSimulatingMap(Z, Xn, -W, W, z_error=[v, 0.0], r_error=v)
    naive = MinimalSimulatingMap(Z, Xn, -W, W)
    slopes = dict(A_lo=0.7, A_hi=0.9, B_lo=1.8, B_hi=2.2, w_lo=-W, w_hi=W, method="growth")
    b_fixed = BoundedDerivativeModel.from_data(Xr, Ur, Xn, JOINT, **slopes, v_error=v)
    b_naive = BoundedDerivativeModel.from_data(Xr, Ur, Xn, JOINT, **slopes)
    return {
        "v": v,
        "guaranteed": guaranteed(fixed, v),
        "broken": broken(lambda x, u: fixed.bounds(np.hstack([x, u]))),
        "broken_naive": broken(lambda x, u: naive.bounds(np.hstack([x, u]))),
        "slopes_broken": broken(b_fixed.bounds),
        "slopes_broken_naive": broken(b_naive.bounds),
    }


def main():
    """Print the table."""
    print("error  guaranteed | broken transitions of 5,000: monotone   bounded slopes")
    print("                  |                        corrected  not   corrected  not")
    for v in (0.0, 0.05, 0.1, 0.2, 0.4):
        r = run(v)
        print(
            f"{v:5.2f}  {100 * r['guaranteed']:8.1f} % | {r['broken']:26d} {r['broken_naive']:6d}"
            f" {r['slopes_broken']:9d} {r['slopes_broken_naive']:6d}"
        )


if __name__ == "__main__":
    main()
