"""Riccardi, Badings, Laurenti, Abate, De Schutter, "Temporal Logic Control of Nonlinear Stochastic
Systems with Online Performance Optimization" (arXiv:2604.01372v2), Sec. 8: Table 1 and Fig. 3.

    python reproductions/arxiv2026_riccardi.py            # double integrator, 1 min
    python reproductions/arxiv2026_riccardi.py --full     # and Dubins car and mountain car, 10 min

For every radius of the input boxes the script prints the proven probability at the start and the
mean cost of 100 runs, for the usual controller (the centre of each box) and with the input picked
online. The numbers of the paper stand in brackets. The authors' code was not read.

Choices where the paper leaves a gap or does not agree with its own figures (docs/theory/R-0140.md,
item 6):

- the starts are read off Figs. 7 to 9: (0, -8), (-0.6, 0) and (-9.5, -2.5, 0);
- the numbers given as covariances are used as standard deviations, but for the Dubins car, where
  0.01 is a variance (closest to the printed costs in both cases);
- double integrator: the second state coordinate is cut into cells of width 1 on [-10.5, 10.5] as in
  Fig. 7, not of width 2 on [-21, 21]; the target cells are those inside the target;
- mountain car: gravity acts with cos(3 p) as in Gymnasium, not cos(p);
- Dubins car: the obstacle is read off Fig. 9;
- the cost of a run is counted from the first state after the start.
"""

import argparse
import time

import numpy as np

from ddma.core import Box, DiscreteTimeSystem, StochasticSystem, UnionSet
from ddma.core.finite_model.finite_stochastic import IntervalTransitions
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise
from ddma.methods import verified_input_sets as vis

RUNS = 100


def cos_range(a, b):
    """The range of the cosine over [a, b]."""
    ends = np.stack([np.cos(a), np.cos(b)])

    def passes(s):
        return np.floor((b - s) / (2 * np.pi)) >= np.ceil((a - s) / (2 * np.pi))

    return np.where(passes(np.pi), -1.0, ends.min(0)), np.where(passes(0.0), 1.0, ends.max(0))


def product_range(a, b):
    """The range of the product of two intervals."""
    p = np.stack([v * w for v in a for w in b])
    return p.min(0), p.max(0)


# --------------------------------------------------------------------------- the three systems
A, B = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.5], [1.0]])


def integrator(std=0.15):
    """Eq. (18)."""
    X, U = Box([-21, -10.5], [21, 10.5]), Box([-5], [5])
    step = lambda x, u, w=None: x @ A.T + u @ B.T  # noqa: E731
    system = StochasticSystem.from_nominal(
        DiscreteTimeSystem(step, X, U),
        GaussianNoise(std=[std, std]),
        nominal_box=lambda xl, xh, ul, uh: (step(xl, ul), step(xh, uh)),  # increasing
    )
    return dict(
        system=system, step=step, X=RectangularPartition.uniform(X.lo, X.hi, (21, 21)),
        centers=21, goal=dict(target=Box([-4, -2], [4, 2])), x0=[0, -8], std=[std, std],
        cost=vis.quadratic_cost(np.eye(2), np.eye(1)), steps=100,
    )  # fmt: skip


PUSH, GRAVITY, TAU = 0.0015, 0.0025, 2.0


def mountain_car(slope=3.0):
    """Eqs. (19), (20)."""
    X, U = Box([-1.2, -0.07], [0.6, 0.07]), Box([-1], [1])

    def step(x, u, w=None):
        v = x[:, 1] + TAU * (PUSH * u[:, 0] - GRAVITY * np.cos(slope * x[:, 0]))
        return np.column_stack([x[:, 0] + TAU * v, v])

    def box(xl, xh, ul, uh):
        # the position grows with p (its slope is 1 + 0.03 sin(3 p) > 0), v and u
        c = cos_range(slope * xl[:, 0], slope * xh[:, 0])
        v_lo = xl[:, 1] + TAU * (PUSH * ul[:, 0] - GRAVITY * c[1])
        v_hi = xh[:, 1] + TAU * (PUSH * uh[:, 0] - GRAVITY * c[0])
        return (
            np.column_stack([step(xl, ul)[:, 0], v_lo]),
            np.column_stack([step(xh, uh)[:, 0], v_hi]),
        )

    std = [0.005, 0.0005]
    system = StochasticSystem.from_nominal(
        DiscreteTimeSystem(step, X, U), GaussianNoise(std=std), nominal_box=box
    )
    return dict(
        system=system, step=step, X=RectangularPartition.uniform(X.lo, X.hi, (360, 140)),
        centers=5, goal=dict(target=Box([0.45 - 1e-9, -0.07], [0.6, 0.07]), tail=1e-9, sweeps=100),
        x0=[-0.6, 0], std=std, cost=vis.quadratic_cost(np.diag([1, 0]), np.eye(1)), steps=400,
    )  # fmt: skip


def dubins():
    """Eq. (2); the angle closes on itself."""
    X = Box([-10, -10, -np.pi], [10, 10, np.pi])
    U = Box([-np.pi / 2, -3], [np.pi / 2, 3])

    def step(x, u, w=None):
        return np.column_stack([
            x[:, 0] + u[:, 1] * np.cos(x[:, 2]), x[:, 1] + u[:, 1] * np.sin(x[:, 2]),
            x[:, 2] + 0.85 * u[:, 0],
        ])  # fmt: skip

    def box(xl, xh, ul, uh):
        speed = ul[:, 1], uh[:, 1]
        dx = product_range(cos_range(xl[:, 2], xh[:, 2]), speed)
        dy = product_range(cos_range(xl[:, 2] - np.pi / 2, xh[:, 2] - np.pi / 2), speed)
        return tuple(
            np.column_stack([x[:, 0] + dx[i], x[:, 1] + dy[i], x[:, 2] + 0.85 * u[:, 0]])
            for i, (x, u) in enumerate(((xl, ul), (xh, uh)))
        )

    d = 1e-9  # cells that only touch the obstacle are free
    wall = UnionSet((
        Box([-10, -1 + d, -4], [1 - d, 1 - d, 4]), Box([-1 + d, -3 + d, -4], [1 - d, -1, 4]),
    ))  # fmt: skip
    system = StochasticSystem.from_nominal(
        DiscreteTimeSystem(step, X, U),
        GaussianNoise(std=[1.0, 1.0, 0.1]),
        scale=[0.0, 0.0, 1.0],
        nominal_box=box,
    )
    return dict(
        system=system, step=step, X=RectangularPartition.uniform(X.lo, X.hi, (20, 20, 11)),
        centers=(7, 5), x0=[-9.5, -2.5, 0], std=[0, 0, 0.1], steps=200,
        goal=dict(target=Box([-10, 5, -4], [-5, 10, 4]), avoid=wall, periods=(2,)),
        cost=vis.quadratic_cost(np.diag([1, 1, 0]), np.eye(2)),
    )  # fmt: skip


# --------------------------------------------------------------------------- one row of Table 1
def solve(ex, radius):
    boxes = vis.InputBoxes.grid(ex["system"].input_space, ex["centers"], radius)
    return vis.reach_avoid_sets(ex["system"], ex["X"], boxes, **ex["goal"])


def simulate(ex, sets, horizon, points=5):
    """Mean cost, its two parts, and the share of runs that reach the target."""
    rng = np.random.default_rng(0)  # the same noise for every radius and controller
    pick = vis.PredictiveSelector(
        sets, ex["step"], ex["cost"], vis.nearest_target_center(sets), horizon, points, rounds=3
    )
    noise = rng.normal(size=(RUNS, ex["steps"], len(ex["std"]))) * ex["std"]
    runs = [pick.run(ex["x0"], w) for w in noise]
    parts = np.mean([[r.cost, r.state_cost.sum(), r.input_cost.sum()] for r in runs], axis=0)
    return *parts, np.mean([r.reached for r in runs])


def table(name, ex, rows, horizons=(3,), points=5):
    """``rows``: radius, printed probability, and per horizon the printed (J, J_state, J_input)."""
    print(f"{name}, start {ex['x0']}")
    print("  radius         proven probability   horizon  cost               "
          "state part         input part         reached")  # fmt: skip
    for radius, lam, *printed in rows:
        t = time.perf_counter()
        sets = solve(ex, radius)
        text = np.array2string(np.atleast_1d(np.asarray(radius, float)))
        print(f"  {text:14s} {sets.at(ex['x0']):.5f} ({lam:.3f})"
              f"      [{time.perf_counter() - t:.1f} s]")  # fmt: skip
        if sets.at(ex["x0"]) == 0:
            print("    no guarantee from this start, so no runs")
            continue
        for N in (0, *horizons):
            if N and not np.any(np.asarray(radius)):
                continue
            c, s, u, ok = simulate(ex, sets, N, points)
            if N or not np.any(np.asarray(radius)):
                p = printed[horizons.index(N) if N else 0]
                print(f"{'':38s}{N or 'centre':>6}  {c:8.2f} ({p[0]:7.2f}) {s:8.2f} ({p[1]:7.2f}) "
                      f"{u:8.2f} ({p[2]:6.2f})  {ok:.2f}")  # fmt: skip
            else:
                print(f"{'':38s}centre  {c:8.2f}           {s:8.2f}           {u:8.2f}"
                      f"           {ok:.2f}")  # fmt: skip


INTEGRATOR = [
    (0.0, 0.999, (141.21, 74.32, 66.90), (141.21, 74.32, 66.90)),
    (0.1, 0.992, (137.42, 73.48, 63.93), (137.49, 73.17, 64.31)),
    (0.3, 0.892, (137.61, 74.99, 62.62), (136.84, 74.48, 62.37)),
    (0.5, 0.898, (126.58, 71.05, 55.53), (124.79, 70.38, 54.41)),
]
MOUNTAIN = [
    (0.0, 0.991, (192.80, 107.42, 85.38)),
    (0.1, 0.987, (90.96, 58.02, 32.94)),
    (0.15, 0.964, (91.82, 59.02, 32.80)),
    (0.2, 0.744, (92.38, 59.14, 33.23)),
]
DUBINS = [
    ((0.0, 0.0), 0.997, (1770.68, 1642.67, 128.01)),
    ((0.1, 0.2), 0.995, (1743.48, 1622.85, 120.63)),
    ((0.15, 0.3), 0.992, (1729.71, 1614.11, 115.60)),
    ((0.2, 0.4), 0.121, (1909.15, 1790.50, 118.65)),
]


def why_the_probabilities_differ():
    """The printed probabilities are lower than the proven ones. Two things that can cause it."""
    ex = integrator()
    X, system = ex["X"], ex["system"]
    print("Double integrator, proven probability at the start against two shortcuts")
    print("  radius   proven    leaving never below 1e-4   recursion stopped at a change of 1e-4, "
          "1e-6 (steps)")  # fmt: skip
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    goal = np.all((lo >= [-4, -2]) & (hi <= [4, 2]), axis=1)
    target, rows, q = np.append(goal, False), np.flatnonzero(~goal), X.index_of([[0, -8.0]])[0]
    for radius, *_ in INTEGRATOR:
        boxes = vis.InputBoxes.grid(system.input_space, 21, radius)
        model = vis._landing_model(system, X, boxes, ~goal, (), 1e-12, 5000)
        ptr, idx, lower, upper = model.table()
        floor = np.where(idx == X.n_cells, np.maximum(upper, 1e-4), upper)
        numbers = [
            vis._choose_boxes(m, target, rows, 200, 1e-7, True)[0][q]
            for m in (model, IntervalTransitions(model.n_inputs, ptr, idx, lower, floor))
        ]
        V, stops = target.astype(float), []
        pairs = (rows[:, None] * model.n_inputs + np.arange(model.n_inputs)).ravel()
        for k in range(1, 5000):
            new = V.copy()
            new[rows] = model.mean(V, False, pairs).reshape(rows.size, -1).max(axis=1)
            change, V = np.max(np.abs(new - V)), new
            if len(stops) == 0 and change < 1e-4:
                stops.append(f"{V[q]:.4f} ({k})")
            if change < 1e-6:
                stops.append(f"{V[q]:.4f} ({k})")
                break
        print(f"  {radius:<8} {numbers[0]:.5f}   {numbers[1]:.4f}                     "
              + ", ".join(stops))  # fmt: skip


def noise_reading():
    """0.15 as a variance or as a standard deviation."""
    for text, std in (("standard deviation", 0.15), ("variance", 0.15**0.5)):
        ex = integrator(std)
        c, s, u, _ = simulate(ex, solve(ex, 0.0), 0)
        print(f"  0.15 as {text:18s}: cost with single inputs {c:.2f} = {s:.2f} + {u:.2f}"
              "   (141.21 = 74.32 + 66.90)")  # fmt: skip


def printed_gravity():
    """With cos(p) as printed, full push without noise from the best place left of the hill."""
    ex = mountain_car(slope=1.0)
    best = -np.inf
    for p in np.linspace(-1.2, 0.0, 121):
        x = np.array([[p, 0.0]])
        for _ in range(500):
            x = ex["step"](x, np.array([[1.0]]))
            best = max(best, x[0, 0])
            if not -1.2 <= x[0, 0] <= 0.6:
                break
    print(f"Mountain car with cos(p) as printed: from rest at p <= 0 and full push, no noise, the "
          f"car gets to p = {best:.3f} at most (target 0.45)")  # fmt: skip


def curve():
    """Fig. 3, probability only."""
    print("Dubins car, Fig. 3: product of the two radii and proven probability (figure, by eye)")
    ex = dubins()
    for share, read in ((0.15, 0.99), (0.16, 0.92), (0.17, 0.90), (0.18, 0.74), (0.2, 0.12)):
        sets = solve(ex, (share, 2 * share))
        print(f"  {2 * share**2:.4f}  {sets.at(ex['x0']):.4f}  ({read:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", action="store_true", help="also the two larger examples")
    parser.add_argument("--only", choices=["dubins", "mountain", "curve"], help="one large part")
    a = parser.parse_args()
    if a.only is None:
        table("Double integrator", integrator(), INTEGRATOR, (3, 5))
        noise_reading()
        why_the_probabilities_differ()
        printed_gravity()
    if a.full or a.only == "dubins":
        table("Dubins car", dubins(), DUBINS)
    if a.full or a.only == "curve":
        curve()
    if a.full or a.only == "mountain":
        table("Mountain car", mountain_car(), MOUNTAIN)


if __name__ == "__main__":
    main()
