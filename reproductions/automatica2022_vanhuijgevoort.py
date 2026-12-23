"""The coupling compensator (van Huijgevoort and Haesaert 2022, Automatica, read in arXiv v2),
Sec. 6.

1. The pairs (epsilon, delta) of Figs. 1 and 2, from the program (20).
2. Fig. 1: the probability of parking the car in one dimension, for three pairs. The figure is
   read off to about 0.02. The number of steps (40) and the inputs -1, 0, 1 are from arXiv v1.
3. ddma's interval abstraction on the same grid, with the same inputs and steps.
4. The building with 7 states: 2 states, then a grid. The source's smaller model is not printed,
   so the one here is ddma's own; the source's 0.9035 is 1 - 6 delta
   up to the rounding of delta = 0.0161.
5. Fig. 2 (with --full): the car in two dimensions, at the points that carry a number.

Not reproduced (docs/REPRODUCTION.md): 0.95 in Fig. 2a, the source's smaller model of the building
with its (0.2413, 0.0161) and (0.1087, 0), and the times and memory.

Run: python reproductions/automatica2022_vanhuijgevoort.py [--full]
     (about half a minute; about 3 minutes with --full)
"""

import argparse

import numpy as np
import scipy.linalg as sl

import ddma
from ddma import benchmarks, core
from ddma.benchmarks import building_control as building
from ddma.methods.coupling_compensator import compensated_relation, robust_bounds
from ddma.methods.linear_gaussian_reduction import LinearGaussianSystem, decoupled

# the source rounds delta; these give its epsilon
MORE_DIGITS = {0.018: 0.01796, 0.016: 0.0163, 0.051: 0.05075}


def car(bid):
    b = benchmarks.get(bid)
    s = b.setup
    points = [s["input_points"]] * b.system.n_x
    inputs = np.stack(np.meshgrid(*points, indexing="ij"), -1).reshape(-1, len(points))
    cells = ddma.RectangularPartition.uniform(s["region"].lo, s["region"].hi, s["cells"])
    goal = {k: b.spec.sets[k] for k in ("target", "avoid")}
    return b, LinearGaussianSystem(s["nominal"], s["noise_matrix"]), cells, inputs, goal


def success(xs, goal):
    """Whether a run reaches the target and no earlier state is forbidden."""
    for x in np.asarray(xs):
        if goal["target"].contains(x):
            return True
        if goal["avoid"].contains(x):
            return False
    return False


def pairs_and_bounds(bid, points, runs=0, drop=0.0):
    b, system, cells, inputs, goal = car(bid)
    for epsilon, delta in b.reported["epsilon_delta"]:
        r = compensated_relation(system, cells=cells, delta=MORE_DIGITS.get(delta, delta))
        print(f"  printed ({epsilon}, {delta}): epsilon {r.epsilon:.3f}, delta {r.delta:.3f}")
        # M is a multiple of the identity here; F with two digits makes the rest independent of the
        # solver's rounding
        n = len(r.M)
        r = compensated_relation(system, cells=cells, F=np.round(r.F, 2), M=np.eye(n),
                                 K=np.zeros((n, n)), R=np.eye(n))  # fmt: skip
        print(f"    with F = {r.F[0, 0]:.2f} I: epsilon {r.epsilon:.4f}, delta {r.delta:.4f}")
        bounds = robust_bounds(r.as_abstraction(inputs, drop=drop), b.spec.horizon, **goal,
                               recovery=lambda x, t: np.zeros(len(x)))  # fmt: skip
        low, high = bounds.at(points)
        print("    at least " + " ".join(f"{v:.2f}" for v in low))
        if runs:
            rng = np.random.default_rng(0)
            print("    at most  " + " ".join(f"{v:.2f}" for v in high))
            share = [
                np.mean([success(bounds.controller.closed_loop(x, rng)[0], goal)
                         for _ in range(runs)]) for x in points[::2]
            ]  # fmt: skip
            print(
                "    simulated " + " ".join(f"{v:.1f}" for v in share),
                f"({runs} runs from every second point)",
            )


def intervals(bid, points):
    b, _, cells, inputs, goal = car(bid)
    a = core.interval_abstraction(b.system, cells, core.FinitePointPartition(inputs))
    low, high = core.probability_bounds(a, b.spec.horizon, **goal).at(points)
    print("    at least " + " ".join(f"{v:.2f}" for v in low))
    print("    at most  " + " ".join(f"{v:.2f}" for v in high))


def whole(n):
    return core.Box(np.full(n, -np.inf), np.full(n, np.inf))


def building_models(n_small=2):
    """The building around the steady state with y = 20, and a smaller model: balanced truncation
    of the loop closed by the regulator with weight 0.098 on the input."""
    A, B = building.A, building.B
    G = building.BW * np.sqrt(building.VARIANCE)
    n, C = len(A), np.eye(len(A))[:1]
    left = np.block([[np.eye(n) - A, -B], [C, np.zeros((1, 1))]])
    steady = np.linalg.solve(left, np.append(building.Q + building.BW @ building.MU, 20.0))[-1]
    X = sl.solve_discrete_are(A, B, C.T @ C, np.array([[0.098]]))
    closed = A - B @ np.linalg.solve(0.098 + B.T @ X @ B, B.T @ X @ A)
    drive = np.hstack([B, G])
    reach = np.linalg.cholesky(sl.solve_discrete_lyapunov(closed, drive @ drive.T))
    observe = sl.solve_discrete_lyapunov(closed.T, C.T @ C)
    V, s, _ = np.linalg.svd(reach.T @ observe @ reach)
    T = (reach @ V / s**0.25)[:, :n_small]
    Ti = (np.linalg.solve(reach.T, V) * s**0.25)[:, :n_small].T
    U = core.Box([15.0 - steady], [33.0 - steady])  # the source's enlarged input set
    large = LinearGaussianSystem(core.LinearSystem(A, B, whole(n), U, C=C), G)
    small = core.LinearSystem(Ti @ closed @ T, Ti @ B, whole(n_small), core.Box([-1], [1]), C=C @ T)
    return steady, large, decoupled(LinearGaussianSystem(small, Ti @ G))[0]


def office():
    steady, large, small = building_models()
    print(f"  input that holds 20 degrees: {steady:.2f}")
    # the first state of the smaller model is the temperature
    for cells, delta in (((40, 40), 0.0161), ((60, 60), 0.0161), ((60, 40), 0.001)):
        X = ddma.RectangularPartition.uniform([-0.5, -1.0], [0.5, 1.0], cells)
        r = compensated_relation(
            large, small, cells=X, delta=0.0, delta_noise=delta, feedback_limit=1.0
        )
        a = r.as_abstraction([-1, 0, 1], drop=1e-12)
        low = robust_bounds(a, 6, safe=core.Box([-0.5], [0.5])).at(np.zeros(7))[0]
        print(f"  {cells[0]} x {cells[1]} cells: epsilon {r.epsilon:.2f}, delta {r.delta:.4f}, "
              f"at least {low:.4f} (1 - 6 delta = {1 - 6 * delta:.4f})")  # fmt: skip


def main(full):
    points = np.array([[-9.95], [-4.5], [-0.5], [3.5], [4.6]])
    print("1, 2. Car in one dimension, from", *points.ravel())
    print("  Fig. 1, read off at the first and the last point: 0.34 0.79 / 0.43 0.77 / 0.49 0.63")
    pairs_and_bounds("car_parking_1d", points, runs=200)
    print("3. Interval abstraction, same grid")
    intervals("car_parking_1d", points)
    print("4. Building with 7 states through 2 states, 6 steps; printed: (0.35, 0.0161), 0.9035")
    office()
    if full:
        points = np.array([[1.0, 2.0], [1.0, -5.0], [7.6, -5.0]])
        print("5. Car in two dimensions, about where Fig. 2 has its numbers")
        print("  Fig. 2: 0.43 0.55 0.95 / 0.50 0.67 0.91 / 0.56 0.72 0.84")
        pairs_and_bounds("car_parking_2d", points, drop=1e-9)
        print("   Interval abstraction, same grid")
        intervals("car_parking_2d", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
