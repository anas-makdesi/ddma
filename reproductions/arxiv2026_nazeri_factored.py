"""Nazeri, Mathiesen, Soudjani and Abate, "Data-driven factored abstractions of stochastic
systems" (``nazeri2026factored``, read as arXiv:2611.24663v1), with
``ddma.methods.sampled_product``.

The double integrator of Sec. 6.1: 51 x 51 cells, 21 inputs, reach [-4, 4] x [-2, 2] from (0, -8),
1,000 transitions per cell and input, confidence 0.95. Table 2 prints 91.76 % for the model per
coordinate and 90.14 % for the model per cell.

**The printed numbers are not reproduced.** They depend on what happens to slices that no
transition meets (R-0144, item 7):

- "each": the paper's eq. (22b), each such slice may have the probability 1 - beta^(1/N) = 0.019.
  There are about 45 of them per coordinate: nothing is guaranteed;
- "zero": they get the probability 0. The guarantee is about 1, but it has no confidence;
- "joint": ddma's default, also a bound for all of them together. It is a valid guarantee.

The paper says that its models are sparse, but not how these slices are treated. The other systems
(pendulum, mountain car, unicycle, planar robot) are not run.

Run:  python reproductions/arxiv2026_nazeri_factored.py             (about 1 min)
      python reproductions/arxiv2026_nazeri_factored.py --full      (also 5,000 transitions and the
                                                                     model per cell, 10 min)
"""

import argparse

import numpy as np

from ddma.core.finite_model.partitions import FinitePointPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.sampled_product import TransitionCounts

X = RectangularPartition.uniform([-21, -10.5], [21, 10.5], [51, 51])
U = FinitePointPartition(np.linspace(-5, 5, 21)[:, None])
#: how far (position, speed) of the successor move, times the Euclidean distance of the states
SLOPE = [np.sqrt(2), 1.0]
STEPS = 30  # the paper has no time limit; more steps do not change the printed digits
PRINTED = {("factored", 1_000): 91.76, ("factored", 5_000): 98.47, ("intervals", 1_000): 90.14}


def count(product: str, n: int) -> TransitionCounts:
    """``n`` transitions from uniform random states of every cell, under every input."""
    rng = np.random.default_rng(0)
    counts = TransitionCounts(X, U, SLOPE, product=product)
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    for u in U.points[:, 0]:
        for cells in np.array_split(np.arange(X.n_cells), 4 * max(1, n // 1_000)):
            q = np.repeat(cells, n)
            p, v = (lo[q] + rng.random((q.size, 2)) * (hi - lo)[q]).T
            noise = 0.15 * (rng.random((q.size, 2)) - rng.random((q.size, 2)))  # triangular
            y = np.column_stack([p + v + u / 2, v + u]) + noise
            counts.add(np.column_stack([p, v]), np.full((q.size, 1), u), y)
    return counts


def guarantee(counts, unseen) -> float:
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    goal = np.append(np.all((lo >= [-4, -2]) & (hi <= [4, 2]), axis=1), False)
    outside = np.arange(X.n_cells + 1) == X.n_cells
    model = counts.model(0.05, unseen=unseen)
    result = model.reach_avoid_probability(goal, outside, STEPS, upper=False)
    return 100 * result.lower[int(X.index_of(np.array([[0.0, -8.0]]))[0])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print("Double integrator, guaranteed probability from (0, -8) in %")
    print("  model      transitions   paper |  joint    each    zero")
    runs = [("factored", 1_000)]
    if args.full:
        runs += [("factored", 5_000), ("intervals", 1_000)]
    for product, n in runs:
        counts = count(product, n)
        ways = ("joint", "each", "zero") if product == "factored" else ("each", "zero")
        cells = [f"{guarantee(counts, w):6.2f}" for w in ways]
        text = "  ".join(cells if len(cells) == 3 else ["     -", *cells])
        print(f"  {product:<10} {n:>10,}  {PRINTED[product, n]:6.2f} | {text}")


if __name__ == "__main__":
    main()
