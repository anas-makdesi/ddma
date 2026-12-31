"""Bayesian synthesis for a system learned from data (Schoen, van Huijgevoort, Haesaert and
Soudjani 2024, IEEE TAC, read in arXiv v2), Sec. VI.

1. The credible set: eq. (7) as printed, and with the number of unknown parameters.
2. Package delivery, Figs. 7, 9, 10: the source's own computation (a grid with the output error
   epsilon_2 and the errors delta_1 + delta_2 per step), with delta_1 as printed and corrected.
   The figures are read off to about 0.02.
3. Fig. 11 and Fig. 12: simulated runs of the controller for the largest data set.
4. Van der Pol oscillator, Figs. 14 and 15, in the same way.
5. ddma's finite model of the same idea (cells with intervals) on a coarse grid, against the usual
   treatment of an unknown parameter as a disturbance. Both hold for the whole credible set.
6. The same for the package delivery (with --full).

The source's data are not published, so ours are drawn anew; its grid of 2500 x 2500 points is
replaced by a coarser one, whose effect is printed.

Not reproduced (docs/REPRODUCTION.md): the building with 7 states (Fig. 13), the comparison with
Gaussian processes, and the run times.

Run: python reproductions/tac2024_schoen.py [--full]
     (about a minute and a half; about a quarter of an hour with --full)
"""

import argparse

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import ndtr
from scipy.stats import chi2

from ddma.core import Box, FinitePointPartition, FiniteSet, interval_abstraction, probability_bounds
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.credible_set_abstraction import (
    credible_set_abstraction,
    credible_set_system,
    overlap_error,
)
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.methods.stochastic_network import trace_bounds
from ddma.numerics.bayesian_regression import BayesianLinearModel

ALPHA, SIZES = 0.1, (10**4, 10**5, 10**6)


class Case:
    """A case study: x+ = theta' f(x, u) + w, w ~ N(0, var I), on the square [-L, L]^2."""

    def __init__(self, theta, exponents, var, L, epsilon, delta):
        self.theta, self.var, self.L = np.array(theta, float), var, L
        self.epsilon, self.delta = epsilon, delta  # the source's epsilon_2 and delta_2
        self.features = MonomialBasis(exponents, 2)
        self.n_u = self.features.n_u

    def learn(self, N, seed=0):
        """The posterior after N transitions from uniform states and inputs."""
        rng = np.random.default_rng(seed)
        z = np.hstack([rng.uniform(-self.L, self.L, (N, 2)), rng.uniform(-1, 1, (N, self.n_u))])
        F = self.features.evaluate(z)
        Y = F @ self.theta + rng.normal(0, np.sqrt(self.var), (N, 2))
        return BayesianLinearModel.fit(F, Y, self.var * np.eye(2), prior_variance=10.0)

    def inputs(self, k):
        axes = [np.linspace(-1, 1, k)] * self.n_u
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.n_u)


PACKAGE = Case(
    [[0.6, 0.2], [0.3, 0.7], [1.2, 0], [0, 1.4]], np.eye(4, dtype=int), np.sqrt(0.1), 6.0, 0.034,
    0.004,
)  # fmt: skip
P1, P2, P3 = Box([3, -2.5], [6, 1]), Box([-1, -4], [1, 3]), Box([-6, -6], [-3, -3])
VAN_DER_POL = Case(
    [[1, -0.1], [0.1, 1.09], [0, -0.09], [0, 1]], [[1, 0, 0], [0, 1, 0], [2, 1, 0], [0, 0, 1]],
    0.2, 3.0, 0.1, 0.0125,
)  # fmt: skip
P_T = Box([2, -1], [3, 1])


# ------------------------------------------------------------------ delta_1
def printed_gap(model, f, alpha=ALPHA):
    """Eq. (22): r = |Sigma^-1| |Sigma_N| n chi^-1(1 - alpha | n), times |f|^2, square root."""
    n = model.n_x
    r = np.linalg.norm(np.linalg.inv(model.noise_cov), 2) * np.linalg.norm(model.covariance, 2)
    return np.sqrt(r * n * chi2.isf(alpha, n)) * np.linalg.norm(f, axis=1)


def corrected_gap(model, f, alpha=ALPHA):
    return model.gap(f, alpha)


# ------------------------------------------------------------------ the source's computation
class Grid:
    """The source's second model: k x k representative points, and landing probabilities as a
    product over the two coordinates (interpolated in the mean on a fine line)."""

    def __init__(self, case, model, k, inputs):
        self.case, self.k, L = case, k, case.L
        edges = np.linspace(-L, L, k + 1)
        c = 0.5 * (edges[1:] + edges[:-1])
        self.x = np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(-1, 2)
        line = np.linspace(-L - 3, L + 3, 601)
        self.kernel = np.diff(ndtr((edges - line[:, None]) / np.sqrt(case.var)), axis=1)
        self.f = [
            case.features.evaluate(np.hstack([self.x, np.tile(u, (k * k, 1))])) for u in inputs
        ]
        self.at = [((f @ model.mean - line[0]) / (line[1] - line[0])).T for f in self.f]

    def near(self, A):
        """Whether the ball of radius epsilon around each point lies in (meets) the box; sides on
        the border of the square do not count."""
        x, e, L = self.x, self.case.epsilon, self.case.L
        inside = np.all(((x - e >= A.lo) | (A.lo <= -L)) & ((x + e <= A.hi) | (A.hi >= L)), 1)
        gap = np.maximum(np.maximum(A.lo - x, x - A.hi), 0)
        return inside, np.linalg.norm(gap, axis=1) <= e

    def values(self, delta, labelled, modes, steps):
        """The recursion (13), (14): the largest lower bound per point and automaton state, for
        ``delta`` (inputs, points), and the last inputs. ``labelled(V)`` gives, per mode, the value
        after reading the label of the new point, the smallest over the ball of radius epsilon."""
        V = np.zeros((modes, self.k**2))
        for _ in range(steps):
            table = []
            for W in labelled(V):
                mean = self.kernel @ W.reshape(self.k, -1) @ self.kernel.T
                table.append([
                    map_coordinates(mean, at, order=1, mode="nearest") - d
                    for at, d in zip(self.at, delta)
                ])  # fmt: skip
            table = np.array(table)
            V = np.clip(table.max(1), 0, 1)
        return V, table.argmax(1)


def choose(options):
    """The smallest value over the labels that are possible: pairs (sure, possible, value)."""
    out = None
    for sure, possible, value in options:
        out = (
            value
            if out is None
            else np.where(sure, value, np.where(possible, np.minimum(out, value), out))
        )
    return out


def package(grid):
    """eventually (P1 and not P2 until P3): mode 0 without, mode 1 with a parcel, 1 = delivered."""
    (i1, m1), (i2, m2), (i3, m3) = (grid.near(A) for A in (P1, P2, P3))
    always = np.ones(grid.k**2, bool)

    def labelled(V):
        return [
            choose([(always, always, V[0]), (i1, m1, V[1])]),
            choose([(always, always, V[1]), (i3, m3, np.ones_like(V[1])), (i2, m2, V[0])]),
        ]

    return labelled


def reach(grid):
    """stay in [-3, 3]^2 until the target; the grid ends at the border, where the ball leaves."""
    e, L = grid.case.epsilon, grid.case.L
    # the target ends where the safe set ends, so here that side counts
    inside = np.all((grid.x >= P_T.lo + e) & (grid.x <= P_T.hi - e), axis=1)
    safe = np.all(np.abs(grid.x) <= L - e, axis=1)

    def labelled(V):
        return [np.where(inside, 1.0, np.where(safe, V[0], 0.0))]

    return labelled


def bounds(case, goal, modes, model, k, n_inputs, gap, steps=80):
    """``n_inputs``: inputs per axis, or an array of inputs."""
    inputs = n_inputs if np.ndim(n_inputs) else case.inputs(n_inputs)
    grid = Grid(case, model, k, inputs)
    first = [overlap_error(gap(model, f)) for f in grid.f]
    V, policy = grid.values([d + case.delta for d in first], goal(grid), modes, steps)
    return grid, np.max(first, axis=0), goal(grid)(V)[0], policy


# ------------------------------------------------------------------ the sections
def credible_sets():
    print("1. Credible set for 1 - alpha = 0.9: squared radius, and its real probability")
    for name, n, d in (
        ("package, Van der Pol", 2, 8),
        ("building, n = 7 states", 7, 16),
        ("building, n = 2 rows", 2, 16),
    ):
        printed, right = n * chi2.isf(ALPHA, n), chi2.isf(ALPHA, d)
        print(f"  {name:22s} {d:2d} unknowns: printed {printed:.2f} ({chi2.cdf(printed, d):.3f}), "
              f"correct {right:.2f} (0.900)")  # fmt: skip


def package_figures(k, n_inputs=5):
    print(f"2. Package delivery, {k} x {k} points, {n_inputs} inputs per axis")
    print("  read off: Fig. 7 largest delta_1 0.18 for N = 1e4; Fig. 10 min/max "
          "0/0.04, 0.21/0.47, 0.66/0.77")  # fmt: skip
    last = None
    for N in SIZES:
        model = PACKAGE.learn(N)
        for name, gap in (("printed", printed_gap), ("corrected", corrected_gap)):
            grid, d, V, policy = bounds(PACKAGE, package, 2, model, k, n_inputs, gap)
            print(f"  N = {N:7d} {name:9s} largest delta_1 {d.max():.3f}, "
                  f"probability from {V.min():.2f} to {V.max():.2f}")  # fmt: skip
            if name == "printed":
                last = model, grid, V, policy
        few = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]], float)
        V = bounds(PACKAGE, package, 2, model, k, few, printed_gap)[2]
        print(f"  N = {N:7d} printed, only 5 inputs (corners and 0): "
              f"probability from {V.min():.2f} to {V.max():.2f}")  # fmt: skip
    return last


def simulate(last, n_inputs=5, runs=500):
    _, grid, V, policy = last
    rng = np.random.default_rng(1)
    inputs, k, L = PACKAGE.inputs(n_inputs), grid.k, PACKAGE.L

    def success(x0, runs, steps):
        x, mode = np.tile(np.asarray(x0, float), (runs, 1)), np.zeros(runs, int)
        for _ in range(steps + 1):
            in1, in2, in3 = (np.all((x >= A.lo) & (x <= A.hi), axis=1) for A in (P1, P2, P3))
            mode = np.select(
                [mode == 2, (mode == 0) & in1, (mode == 1) & in3, (mode == 1) & in2], [2, 1, 2, 0],
                mode,
            )  # fmt: skip
            cell = np.clip(((x + L) / (2 * L) * k).astype(int), 0, k - 1) @ [k, 1]
            z = np.hstack([x, inputs[policy[np.minimum(mode, 1), cell]]])
            x = z @ PACKAGE.theta + rng.normal(0, np.sqrt(PACKAGE.var), x.shape)
        return np.mean(mode == 2)

    print("3. Simulated runs of the controller for N = 1e6, printed delta_1")
    for steps in (60, 100):
        corner = [success([a, b], runs, steps) for a in (-6, -2, 2, 6) for b in (-6, -2, 2, 6)]
        print(f"  {steps} steps, 16 starting points: met in {min(corner):.2f} to {max(corner):.2f} "
              f"of {runs} runs (guaranteed: {V.min():.2f} to {V.max():.2f}); from (-5, -5): "
              f"{success([-5, -5], 1000, steps):.2f} of 1000 (Fig. 12: 99 of 100)")  # fmt: skip


def van_der_pol(k):
    points = np.array([[-2.0, 0.0], [0.0, 0.0], [0.0, 2.0], [1.5, 0.0]])
    print(f"4. Van der Pol, {k} x {k} points, 5 inputs, from (-2, 0), (0, 0), (0, 2), (1.5, 0)")
    for N in SIZES:
        model = VAN_DER_POL.learn(N)
        for name, gap in (("printed", printed_gap), ("corrected", corrected_gap)):
            _, d, V, _ = bounds(VAN_DER_POL, reach, 1, model, k, 5, gap)
            cell = ((points + 3) / 6 * k).astype(int) @ [k, 1]
            print(f"  N = {N:7d} {name:9s} largest delta_1 {d.max():.3f}, probability "
                  + " ".join(f"{v:.2f}" for v in V[cell]))  # fmt: skip


def both_models(case, model, k, n_inputs):
    """ddma's two finite models that hold for the whole credible set."""
    L = case.L
    X = RectangularPartition([np.linspace(-L, L, k + 1)] * 2)
    inputs = case.inputs(n_inputs)
    U, square = FinitePointPartition(inputs), Box([-L, -L], [L, L])
    family = credible_set_system(model, case.features, square, FiniteSet(inputs), alpha=ALPHA)
    overlap = credible_set_abstraction(model, case.features, X, U, alpha=ALPHA)
    return (("overlap", overlap), ("disturbance", interval_abstraction(family, X, U)))


def finite_models(sizes, grids):
    print("5. ddma, Van der Pol, 5 inputs, 60 steps, at least, from the points of section 4")
    points = np.array([[-2.0, 0.0], [0.0, 0.0], [0.0, 2.0], [1.5, 0.0]]) + 1e-3
    for k in grids:
        for N in sizes:
            for name, a in both_models(VAN_DER_POL, VAN_DER_POL.learn(N), k, 5):
                bound = probability_bounds(a, 60, target=P_T, safe=Box([-3, -3], [3, 3]))
                low, _ = bound.at(points)
                print(f"  {k} x {k} cells, N = {N:7d}, {name:11s} "
                      + " ".join(f"{v:.2f}" for v in low))  # fmt: skip


def package_model(k=24):
    """The regions end on cell faces for k = 24. A cell that only touches a region with its closed
    side shares no volume with it: the masks leave such cells out. Regions given as closed sets
    leave the choice to the adversary."""
    print(f"6. ddma, package delivery, {k} x {k} cells, 3 inputs per axis, no time limit, N = 1e6")
    edges = np.linspace(-6, 6, k + 1)
    lo, hi = RectangularPartition([edges] * 2).cell_boxes(np.arange(k * k))
    goal = {
        name: np.append(np.all((lo >= A.lo - 1e-9) & (hi <= A.hi + 1e-9), axis=1), False)
        for name, A in (("p1", P1), ("p2", P2), ("p3", P3))
    }
    models = both_models(PACKAGE, PACKAGE.learn(SIZES[-1]), k, 3)
    for regions, labels in (("masks", goal), ("closed sets", {"p1": P1, "p2": P2, "p3": P3})):
        for name, a in models:
            low = trace_bounds(a, "F (p1 & (!p2 U p3))", labels).lower[:-1]
            print(f"  {regions:11s} {name:11s} probability at least {low.min():.3f} "
                  f"to {low.max():.3f}")  # fmt: skip


def main(full):
    credible_sets()
    last = package_figures(100)
    if full:
        package_figures(300)
    simulate(last)
    van_der_pol(200 if full else 100)
    finite_models(SIZES if full else (10**4, 10**6), (24, 48) if full else (24,))
    if full:
        package_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
