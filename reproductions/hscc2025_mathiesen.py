"""Mathiesen, Haesaert and Laurenti, "Scalable control synthesis for stochastic systems via
structural IMDP abstractions", HSCC 2025 (``mathiesen2025scalable``, read as arXiv:2411.11803v2),
with ``ddma.methods.product_form``.

What is regenerated:

- Figs. 2 and 6: one step on a model with 2 x 2 slices, 2.16 with one interval per slice and 2.06
  with their products;
- Table 3 for eight of the ten benchmarks: the mean over the states of the guaranteed probability,
  the mean gap to the upper bound for the same controller, and the gain over the interval model
  of the same grid;
- Table 4: the mean gap for car parking on finer grids.

Not regenerated: the cartpole network and the Dubins car (they need the authors' trained network
and Gaussian process), and the columns for run time and memory of other tools.

Readings where the paper is not explicit:

1. Terminal states (reach, avoid, outside) are left out of the means, as Sec. 7.1 says. For a safe
   set that is only the outside;
2. "epsilon" is the upper minus the lower bound for the controller of the lower bound;
3. A cell counts as reach when it lies inside the reach region and as avoid when it meets the
   avoid region;
4. Building: the paper prints no constant term, and then no controller stays in the safe set. With
   the constant of the case study it cites (`wooding2024impact`, Sec. 8.4) the numbers match;
5. The order of the coordinates changes the numbers. Eq. (15) optimises the last coordinate first.
   Table 3 has the numbers of the opposite order, the first coordinate first, and so has this
   script (car parking: V 0.269 and gap 0.3885 as printed, against 0.272 and 0.3803);
6. Linear systems: "N(0, 0.1 I)" is read as standard deviation 0.1. With variance 0.1 the 6D mean
   is 0.027 instead of the printed 0.958;
7. Switched linear system: the region of interest is not given; [-2, 2]^2 is used.

Close but not equal, cause unknown: the linear systems (0.971 for 0.958) and Van der Pol (0.113 for
0.069; the paper does not say how it bounds the dynamics over a cell, and a wider bound lowers V).
The switched system differs (0.120 for 0.411), and no region that was tried gives the printed pair.

Run:  python reproductions/hscc2025_mathiesen.py             (about 1 min)
      python reproductions/hscc2025_mathiesen.py --full      (7D, finest grids; 10 min)
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    FiniteSet,
    GaussianNoise,
    StochasticSystem,
    interval_abstraction,
)
from ddma.core.finite_model.partitions import FinitePointPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.product_form import (
    MarginalRows,
    MixtureSystem,
    ProductTransitions,
    mixture_abstraction,
    product_abstraction,
)

HORIZON = 10


def combine(*axes):
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


def linear(A, B=None, q=0.0):
    """``(step, box)`` of x+ = A x + B u + q, and the box of its values over cells."""
    A, q = np.asarray(A, float), np.asarray(q, float)
    B = np.zeros((len(A), 1)) if B is None else np.asarray(B, float)

    def step(x, u, w=None):
        return x @ A.T + u @ B.T + q

    def box(x_lo, x_hi, u_lo, u_hi):
        # term by term, so that a coordinate that does not depend on x_j has the same bits for all
        lo = np.minimum(x_lo[:, None] * A, x_hi[:, None] * A).sum(axis=2)
        hi = np.maximum(x_lo[:, None] * A, x_hi[:, None] * A).sum(axis=2)
        return lo + u_lo @ B.T + q, hi + u_hi @ B.T + q

    return step, box


def oscillator():
    tau = 0.1

    def step(x, u, w=None):
        x1, x2 = x.T
        return np.column_stack([x1 + tau * x2, x2 + tau * (-x1 + (1 - x1**2) * x2) + u[:, 0]])

    def box(x_lo, x_hi, u_lo, u_hi):
        a, b = x_lo[:, 0], x_hi[:, 0]
        ends = []
        for x2 in (x_lo[:, 1], x_hi[:, 1]):  # affine in x2; for a fixed x2 a parabola in x1
            with np.errstate(divide="ignore", invalid="ignore"):
                top = np.where(x2 == 0, a, np.clip(-1 / (2 * x2), a, b))
            ends += [x2 + tau * (-x1 + (1 - x1**2) * x2) for x1 in (a, b, top)]
        lo = [a + tau * x_lo[:, 1], np.min(ends, axis=0) + u_lo[:, 0]]
        hi = [b + tau * x_hi[:, 1], np.max(ends, axis=0) + u_hi[:, 0]]
        return np.column_stack(lo), np.column_stack(hi)

    return step, box


@dataclass
class Case:
    """A benchmark; ``printed``: Table 3, (mean V, epsilon) of the source's model, the same of the
    interval model, and the least, largest and mean gain."""

    f: Any
    noise: Any  # the variances
    lo: Any
    hi: Any
    cells: Any
    inputs: Any = field(default_factory=lambda: np.zeros((1, 1)))
    reach: Any = None
    avoid: Any = None
    printed: tuple = ()


def chain(n):
    return 0.7 * np.eye(n) - 0.1 * np.eye(n, k=1) - 0.1 * np.eye(n, k=1 - n)


U11, U21 = np.linspace(-1, 1, 11), np.linspace(-1, 1, 21)


def turned(axis):  # the robot's input u1 (cos u2, sin u2)
    u = combine(axis, axis)
    v = u[:, :1] * np.column_stack([np.cos(u[:, 1]), np.sin(u[:, 1])])
    return np.unique(np.round(v, 12) + 0.0, axis=0)  # u1 = 0 gives the same input many times


BAS = (
    [[0.6682, 0, 0.02632, 0], [0, 0.683, 0, 0.02096],
     [1.0005, 0, -0.000499, 0], [0, 0.8004, 0, 0.1996]],
    [[0.1320], [0.1402], [0], [0]],
    [3.4378, 2.9272, 13.0207, 10.4166],
)  # fmt: skip
CASES = {
    "car parking": Case(
        linear(0.9 * np.eye(2), 0.7 * np.eye(2)), [1, 1], [-10] * 2, [10] * 2, [40, 40],
        combine([-1, 0, 1], [-1, 0, 1]), ([4, -4], [10, 0]), ([4, 0], [10, 4]),
        (0.269, 0.3885, 0.213, 0.5315, 0.0040, 0.1428, 0.0560),
    ),
    "robot, reach": Case(
        linear(np.eye(2), 10 * np.eye(2)), [0.75] * 2, [-10] * 2, [10] * 2, [20, 20],
        turned(U11), ([5, 5], [7, 7]), None,
        (0.889, 0.1108, 0.881, 0.1186, 0.0060, 0.0119, 0.0079),
    ),
    "robot, reach-avoid": Case(
        linear(np.eye(2), 10 * np.eye(2)), [0.75] * 2, [-10] * 2, [10] * 2, [40, 40],
        turned(U21), ([5, 5], [7, 7]), ([-2, -2], [2, 2]),
        (0.980, 0.0199),  # the interval model has 10^9 entries, 25 GB in ddma: not run
    ),
    "building, 4D": Case(
        linear(*BAS), [1 / 12.9199, 1 / 12.9199, 1 / 2.5826, 1 / 3.2276],
        [18.75, 18.75, 29.5, 29.5], [21.25, 21.25, 36.5, 36.5], [5, 5, 7, 7],
        np.array([[17.0], [18], [19], [20]]),
        printed=(0.263, 0.7336, 0.090, 0.9076, 0.0510, 0.2297, 0.1733),
    ),
    "Van der Pol": Case(
        oscillator(), [0.2, 0.2], [-4] * 2, [4] * 2, [50, 50], U11[:, None],
        ([-1.4, -2.9], [-0.7, -2.0]), None,
        (0.069, 0.3367, 0.051, 0.4178, 0.0, 0.0529, 0.0177),
    ),
    "linear, 6D": Case(
        linear(chain(6)), [0.01] * 6, [-1] * 6, [1] * 6, [8] * 6, printed=(0.958, 0.0419)
    ),
    "linear, 7D": Case(
        linear(chain(7)), [0.01] * 7, [-1] * 7, [1] * 7, [8] * 7, printed=(0.952, 0.0483)
    ),
}  # fmt: skip
SWITCHED = Case(
    None, None, [-2] * 2, [2] * 2, [40, 40], reach=([1, 0], [2, 1]), avoid=([-1, -1], [0, 1]),
    printed=(0.411, 0.2828, 0.366, 0.3605, 0.0, 0.0979, 0.0456),
)  # fmt: skip
#: Table 4: the number of states and the mean gap of the source's model
FINER = ((50, 0.0204), (100, 0.0107), (150, 0.0070), (300, 0.0028), (600, 0.0014))


def system(f, variances, inputs):
    step, box = f
    n = len(variances)
    plane = Box([-np.inf] * n, [np.inf] * n)
    return StochasticSystem.from_nominal(
        DiscreteTimeSystem(step, plane, FiniteSet(inputs)),
        GaussianNoise(np.zeros(n), np.diag(variances)),
        nominal_box=box,
    )


def switched():
    parts = (
        ([[0.1, 0.9], [0.8, 0.2]], [0.3**2, 0.2**2]),
        ([[0.8, 0.2], [0.1, 0.9]], [0.2**2, 0.1**2]),
    )
    u = np.zeros((1, 1))
    return MixtureSystem([system(linear(A), v, u) for A, v in parts], [0.7, 0.3])


def masks(case, X):
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    tol, none = 1e-9, np.zeros(X.n_cells, bool)
    reach, avoid = none, none
    if case.reach is not None:
        a, b = np.subtract(case.reach[0], tol), np.add(case.reach[1], tol)
        reach = np.all((lo >= a) & (hi <= b), axis=1)
    if case.avoid is not None:
        a, b = np.add(case.avoid[0], tol), np.subtract(case.avoid[1], tol)
        avoid = np.all((hi > a) & (lo < b), axis=1)
    return np.append(reach, False), np.append(avoid, True)


def solve(model, case, reach, avoid, horizon=HORIZON):
    """Guaranteed probabilities, and the upper bound for the controller that gives them."""
    goal = (lambda **k: model.safety_probability(~avoid, horizon, **k)) if case.reach is None else (
        lambda **k: model.reach_avoid_probability(reach, avoid, horizon, **k)
    )  # fmt: skip
    best = goal(upper=False)
    return best.lower, goal(policy=best.policy).upper


def grid(case):
    return RectangularPartition.uniform(case.lo, case.hi, case.cells)


def run(case, intervals: bool, horizon=HORIZON):
    """``(mean V, epsilon, ...)`` as in Table 3."""
    X, U = grid(case), FinitePointPartition(case.inputs)
    reach, avoid = masks(case, X)
    free = ~(reach | avoid)
    order = np.arange(X.ndim)[::-1]
    if case.f is None:
        model = mixture_abstraction(switched(), X, U, order=order).abstract.model
    else:
        s = system(case.f, case.noise, case.inputs)
        model = product_abstraction(s, X, U, order=order).abstract.model
    lower, upper = solve(model, case, reach, avoid, horizon)
    out = [lower[free].mean(), (upper - lower)[free].mean()]
    if intervals:
        if case.f is None:
            other = model.to_intervals()[0]
        else:
            other = interval_abstraction(s, X, U).abstract.model
        low, up = solve(other, case, reach, avoid, horizon)
        gain = (lower - low)[free]
        out += [low[free].mean(), (up - low)[free].mean(), gain.min(), gain.max(), gain.mean()]
    return out


def example():
    rows = [
        MarginalRows.from_dense([[0.6, 0.2]], [[0.8, 0.4]]),
        MarginalRows.from_dense([[0.4, 0.5]], [[0.5, 0.6]]),
    ]
    model = ProductTransitions(4, 1, rows, [0], [[0, 0]])
    V = np.array([1.0, 3.0, 4.0, 2.0])
    print("Figs. 2 and 6, one step from the values 1, 3, 4, 2 (paper: 2.16 and 2.06)")
    product = model.to_intervals()[0].mean(V)[0]
    print(f"  intervals per slice {model.mean(V)[0]:.4f}, multiplied {product:.4f}")


def table3(names):
    print("\nTable 3: mean guaranteed probability and mean gap (printed values in brackets)")
    print("  benchmark                       V             gap |  intervals:   V             gap |"
          "  gain: least       largest          mean")  # fmt: skip
    for name in names:
        case = SWITCHED if name == "switched, mixture" else CASES[name]
        printed = case.printed
        begin = time.perf_counter()
        ours = run(case, len(printed) > 2)
        digits = [3, 4, 3, 4, 4, 4, 4]
        cells = [f"{a:.{d}f} ({b:.{d}f})" for a, b, d in zip(ours, printed, digits)]
        text = " ".join(f"{c:>15}" for c in cells)
        print(f"  {name:<20}{text}")
        SECONDS[name] = time.perf_counter() - begin


SECONDS: dict = {}


def table4(sizes):
    print("\nTable 4: car parking, mean gap over the free cells after 100 steps")
    case = CASES["car parking"]
    for size, printed in FINER[:sizes]:
        finer = Case(**{**case.__dict__, "cells": [size, size]})
        _, gap = run(finer, False, 100)
        print(f"  {size**2:>7,} states: {gap:.4f} ({printed:.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seconds", action="store_true", help="print the run times")
    args = parser.parse_args()
    example()
    names = [*CASES, "switched, mixture"]
    table3(names if args.full else [n for n in names if n != "linear, 7D"])
    table4(4 if args.full else 2)
    if args.seconds:
        print({k: round(v, 1) for k, v in SECONDS.items()})


if __name__ == "__main__":
    main()
