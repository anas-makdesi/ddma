"""Esmaeil Zadeh Soudjani, Abate and Majumdar, "Dynamic Bayesian networks as formal abstractions of
structured stochastic processes", CONCUR 2015 (``soudjani2015dynamic``, read as arXiv:1507.00509v1),
with ``ddma.methods.bayesian_network``.

- Table 1: slices per coordinate, stored numbers and operations for the error 0.2, for the network
  and for one table over all cells (formulas; the paper computes no probabilities);
- the bound itself on a system small enough to compute: the error of Thm. 9 against the error
  that a finer grid shows, and against the interval model per coordinate on the same grid.

Run:  python reproductions/concur2015_soudjani.py        (about 15 s)
"""

from math import pi, sqrt

import numpy as np

from ddma.core import Box, DiscreteTimeSystem, FiniteSet, GaussianNoise, StochasticSystem
from ddma.core.finite_model.partitions import FinitePointPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.bayesian_network import network_safety, slices_needed
from ddma.methods.product_form import product_abstraction

N, ALPHA, SIGMA, ERROR = 10, 1.0, 0.2, 0.2
#: Table 1, n = 1..8: slices (one table, network), stored numbers, operations
PRINTED = {
    "slices": ([1.2e3, 1.1e4, 6.0e4, 2.9e5, 1.3e6, 5.8e6, 2.5e7, 1.1e8],
               [1.2e3, 3.6e3, 6.0e3, 8.5e3, 1.1e4, 1.3e4, 1.6e4, 1.8e4]),
    "numbers": ([1.5e6, 1.5e16, 4.8e28, 4.8e43, 1.5e61, 1.5e81, 4.3e103, 3.5e128],
                [1.5e6, 4.8e10, 4.4e11, 1.8e12, 5.2e12, 1.2e13, 2.3e13, 4.2e13]),
    "operations": ([2.9e7, 3.1e17, 1.0e30, 1.1e45, 3.7e62, 3.7e82, 1.1e105, 9.5e129],
                   [2.9e7, 1.9e12, 8.0e16, 3.5e21, 1.7e26, 8.9e30, 5.2e35, 3.4e40]),
}  # fmt: skip


def chain(n):
    return np.eye(n) + np.eye(n, k=-1)


def table():
    print("Table 1, chain of n states (printed values in brackets)")
    for n in range(1, 9):
        Phi = chain(n)
        net = float(slices_needed(Phi, [SIGMA] * n, [2 * ALPHA] * n, N, ERROR)[0])
        # one table: error = N e^(-1/2) |Phi| delta (2 alpha)^n / ((2 pi)^(n/2) sigma^(n+1)),
        # with delta the diagonal of a cell
        slope = np.exp(-0.5) * np.linalg.norm(Phi, 2) / (sqrt(2 * pi) ** n * SIGMA ** (n + 1))
        flat = N * slope * (2 * ALPHA) ** n * sqrt(n) * 2 * ALPHA / ERROR
        ours = {
            "slices": (flat, net),
            # the first coordinate depends on one state, the others on two
            "numbers": (flat ** (2 * n), net**2 + (n - 1) * net**3),
            # building the one table multiplies n numbers per entry
            "operations": ((2 * N + n - 1) * flat ** (2 * n), 2 * N * n * net ** (n + 1)),
        }
        text = [
            f"{name}: {a:.1e} ({pa[n - 1]:.1e}) {b:.1e} ({pb[n - 1]:.1e})"
            for name, (a, b) in ours.items()
            for pa, pb in [PRINTED[name]]
        ]
        print(f"  n={n}  " + "  ".join(text))


def small_system():
    A = np.array([[0.7, 0.0], [-0.2, 0.7]])
    plane = Box([-np.inf] * 2, [np.inf] * 2)

    def box(lo, hi, u_lo, u_hi):
        ends = np.stack([lo[:, None] * A, hi[:, None] * A])
        return ends.min(axis=0).sum(axis=2), ends.max(axis=0).sum(axis=2)

    return A, StochasticSystem.from_nominal(
        DiscreteTimeSystem(lambda x, u, w=None: x @ A.T, plane, FiniteSet(np.zeros((1, 1)))),
        GaussianNoise([0, 0], 0.4**2 * np.eye(2)), nominal_box=box,
    )  # fmt: skip


def compare():
    A, s = small_system()
    steps = 5
    fine = RectangularPartition.uniform([-1, -1], [1, 1], [183, 183])
    true = network_safety(s, fine, A, steps).probability
    print("\nStaying in [-1, 1]^2 for 5 steps, noise 0.4: errors over the centres of the cells")
    print("  slices   Thm. 9   centres   largest seen | interval model per coordinate: largest gap")
    for m in (15, 61, 183):
        X = RectangularPartition.uniform([-1, -1], [1, 1], [m, m])
        r = network_safety(s, X, A, steps)
        lo, hi = X.cell_boxes(np.arange(X.n_cells))
        seen = np.abs(r.probability - true[fine.index_of(0.5 * (lo + hi))]).max()
        a = product_abstraction(s, X, FinitePointPartition(np.zeros((1, 1)))).abstract.model
        b = a.safety_probability(np.arange(X.n_cells + 1) < X.n_cells, steps)
        gap = (b.upper - b.lower).max()
        note = f"{seen:14.5f}" if m < 183 else "     reference"
        print(f"  {m:>6} {r.source_error:8.3f} {r.error:9.3f} {note} | {gap:.4f}")


if __name__ == "__main__":
    table()
    compare()
