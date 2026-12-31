"""Coppola, Peruffo, Romao, Abate and Mazo, "Enhancing data-driven stochastic control via bundled
interval MDP", IEEE L-CSS 8 (2024) (``coppola2024bundled``; settings and printed values from the
preprint arXiv:2404.08344v1), with ``ddma.methods.target_bundle_abstraction``.

What is regenerated:

- Example 1 (Fig. 6): a grid that does not fit the dynamics. No single target point is enabled,
  pairs of adjacent cells are; number of transitions, confidence, and the map of Fig. 6 at some
  cells (values read off the figure);
- Table I: the double integrator on five grids, with single targets ("STP") and pairs ("MTP").

"Source" is the paper's model: one interval per next state for the whole pair, the intervals of its
Thm. 1 with beta = 1e-8 each, and the probability 0 for cells that no sample reached. The text of
the paper does not say the last point; the printed numbers of transitions are possible only with it.
It has no confidence (theory page R-0101, item 3). "ddma" picks one row at a time and has 95 %
confidence for the whole model, with 5,000 of the 20,000 samples used to choose cells.

The share of states with a positive guarantee in Table I comes closer to the paper if the lower
bounds of possible transitions are raised to 1e-4, as the code of Badings et al. does, on which the
paper's is based (docs/methods/badings2023robust.md). Neither gives all printed values.

The noise samples are ours, so numbers that depend on them agree only within their spread.

Run:  python reproductions/lcss2024_coppola.py      (about 20 s)
"""

import numpy as np

from ddma.core import Box, LinearSystem, StochasticSystem, probability_bounds
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods.target_bundle_abstraction import cell_blocks, target_bundle_abstraction
from ddma.methods.target_point_abstraction import (
    SharedRowTransitions,
    target_point_abstraction,
)

BETA = 1e-8  # per interval (Sec. VI)
N = 20_000
SOURCE = {"beta": BETA, "interval": "scenario", "unseen": "zero"}
DDMA = {"alpha": 0.05, "pilot": N // 4}
LAW = GaussianNoise(0.0, 0.15 * np.eye(2))
PAIRS = ((1, 2), (2, 1))  # two adjacent cells, in both directions
#: grid: transitions STP, MTP; share of states [%] STP, MTP; alpha (Table I)
TABLE = {
    11: (None, 1907, None, 61.9, 0.0006),
    15: (None, 5592, None, 62.2, 0.002),
    18: (6423, 26511, 54.3, 66.0, 0.01),
    20: (13155, 52580, 62.5, 68.5, 0.03),
    22: (22422, 90896, 61.1, 66.9, 0.05),
}
#: the map of Fig. 6 at the six cells of :func:`example_1`, from the colours of its pixels
FIG_6 = (0.84, 0.69, 0.00, 0.76, 0.24, 0.36)


def _with_samples(nominal, seed=0):
    samples = LAW.sample(np.random.default_rng(seed), N)
    return StochasticSystem.from_nominal(nominal, SampledNoise(samples))


def drift(seed=0):
    """Example 1, eq. (13): x+ = x - u + noise on [-25, 25]^2 with 50 x 50 cells."""
    X = RectangularPartition.uniform([-25, -25], [25, 25], [50, 50])
    U = Box([0, 0.5], [1, 1.5])
    return _with_samples(LinearSystem(np.eye(2), -np.eye(2), Box(X.lo, X.hi), U), seed), X


def double_integrator(r, seed=0):
    """Eq. (19) on [-11, 11]^2 with r x r cells."""
    X = RectangularPartition.uniform([-11, -11], [11, 11], [r, r])
    A, B, U = [[1, 1], [0, 1]], [[0.5, 0], [0, 1]], Box([-2, -3], [4, 3])
    return _with_samples(LinearSystem(A, B, Box(X.lo, X.hi), U), seed), X


def source_models(system, X, shapes):
    """The paper's two models: single targets, and pairs with one interval per next state."""
    bundles = cell_blocks(X, *shapes)
    return (
        target_point_abstraction(system, X, **SOURCE),
        target_bundle_abstraction(system, X, bundles=bundles, combine="hull", **SOURCE),
    )


def edge_points():
    """Target points for Example 1: the middle of each edge between two cells of a row."""
    x, y = np.meshgrid(np.arange(-24, 25.0), np.arange(-24.5, 25), indexing="ij")
    return np.stack([x.ravel(), y.ravel()], axis=1)


def raised(model, floor=1e-4):
    """The model with the lower bounds of its entries raised to ``floor``."""
    ptr, idx, lower, upper, rest = model.table()
    inputs = model.enabled_mask.sum(axis=1)
    lower = np.maximum(lower, floor * (upper > 0))
    first = np.append(0, np.cumsum(inputs))
    return SharedRowTransitions(model.n_states, ptr, idx, lower, np.maximum(lower, upper), rest,
                                first, model.input_rows)  # fmt: skip


def outside(X):
    """The mask of the state outside the grid."""
    return np.arange(X.n_cells + 1) == X.n_cells


def transitions(model, goal):
    """Entries of all pairs, without those of the goal and of the outside, where a run ends."""
    state = np.repeat(np.arange(model.n_states), model.enabled_mask.sum(axis=1))
    size = np.diff(model.table()[0])[model.input_rows]
    return int(size[~goal[state] & (state < model.n_states - 1)].sum())


def example_1():
    system, X = drift()
    goal = np.append(X.cell_centers(X.all_indices())[:, 1] < -24, False)
    single, pairs = source_models(system, X, ((2, 1),))
    enabled = int(pairs.abstract.model.enabled_mask[:-1].sum())
    print("Example 1: reach the lowest row of 50 x 50 cells within 50 steps")
    print(f"  single targets: {int(single.abstract.model.enabled_mask[:-1].sum())} enabled "
          f"(printed: none); pairs: {enabled}")  # fmt: skip
    got = transitions(pairs.abstract.model, goal)
    print(f"  transitions {got} (printed 42391, ratio {got / 42391:.2f}); "
          f"alpha = beta N M L = {BETA * 2500 * 2450 * 2:.2f} (printed 0.12)")  # fmt: skip
    bundles = cell_blocks(X, (2, 1))
    known = StochasticSystem.from_nominal(system.noise_form.nominal.__self__, LAW)
    edges = edge_points()
    models = {
        "source": pairs,
        "source, one row at a time": target_bundle_abstraction(
            system, X, bundles=bundles, **SOURCE
        ),
        "ddma, hull": target_bundle_abstraction(system, X, bundles=bundles, combine="hull", **DDMA),
        "ddma": target_bundle_abstraction(system, X, bundles=bundles, **DDMA),
        "single targets on edges": target_point_abstraction(system, X, targets=edges, **DDMA),
        "known law, hull": target_bundle_abstraction(known, X, bundles=bundles, combine="hull"),
        "known law": target_bundle_abstraction(known, X, bundles=bundles),
        "known law, edges": target_point_abstraction(known, X, targets=edges),
    }
    points = [[0.5, -15.5], [0.5, -5.5], [0.5, 4.5], [15.5, 4.5], [-15.5, -15.5], [24.5, -15.5]]
    print("  guarantee: average over the cells, and at six cells with centres")
    labels = [f"({a:.1f}, {b:.1f})" for a, b in points]
    print(f"  {'':28s}average   " + "  ".join(labels))
    print(f"  {'printed (colours of Fig. 6)':28s}  0.344   "
          + "  ".join(f"{v:{len(k)}.2f}" for v, k in zip(FIG_6, labels)))  # fmt: skip
    for name, a in models.items():
        b = probability_bounds(a, 50, target=goal, avoid=outside(X))
        at = [b.at(np.array(p))[0] for p in points]
        cells = "  ".join(f"{v:{len(label)}.3f}" for v, label in zip(at, labels))
        print(f"  {name:28s}{b.lower[:-1].mean():7.3f}   {cells}")


def table_1():
    print("Table I: double integrator, reach [-2, 2]^2 within 5 steps; printed values in brackets")
    print("  grid     transitions STP    transitions MTP    alpha of the MTP")
    rows = []
    for r, (stp, mtp, share_s, share_m, alpha) in TABLE.items():
        system, X = double_integrator(r)
        centres = X.cell_centers(X.all_indices())
        goal, avoid = np.append(np.all(np.abs(centres) <= 2, axis=1), False), outside(X)
        single, pairs = source_models(system, X, PAIRS)
        n = [transitions(m.abstract.model, goal) for m in (single, pairs)]
        enabled = int(pairs.abstract.model.enabled_mask[:-1].sum())
        bundles = 2 * r * (r - 1)
        print(f"  {r} x {r}  {n[0]:6d} ({stp or '-'!s:>5})    {n[1]:6d} ({mtp:5d})    "
              f"Thm. 2: {BETA * r**2 * bundles * 2:.4f}; enabled pairs in place of N M: "
              f"{BETA * r**2 * enabled * 2:.4f} ({alpha})")  # fmt: skip
        share = []
        for m in (single, pairs):
            for model in (m.abstract.model, raised(m.abstract.model)):
                v = model.reach_avoid_probability(goal, avoid, 5).lower[:-1]
                share.append(100 * np.mean(v > 0))
        mean = [
            probability_bounds(a, 5, target=goal, avoid=avoid).lower[:-1].mean()
            for a in (
                single, pairs, target_point_abstraction(system, X, **DDMA),
                target_bundle_abstraction(system, X, combine="hull", **DDMA),
                target_bundle_abstraction(system, X, **DDMA),
            )
        ]  # fmt: skip
        rows.append((r, share, share_s, share_m, mean))
    print("  states with a positive guarantee [%], as computed / with lower bounds raised to 1e-4")
    print("  grid     STP                     MTP")
    for r, s, a, b, _ in rows:
        print(f"  {r} x {r}  {s[0]:.1f} / {s[1]:.1f} ({a or '-'!s:>4})     "
              f"{s[2]:.1f} / {s[3]:.1f} ({b})")  # fmt: skip
    print("  guarantee, average over the cells")
    print("  grid     STP     MTP     ddma: single  pairs, hull  pairs")
    for r, *_, m in rows:
        print(f"  {r} x {r}  {m[0]:.3f}   {m[1]:.3f}   {m[2]:.3f}         {m[3]:.3f}        "
              f"{m[4]:.3f}")  # fmt: skip


def main():
    example_1()
    table_1()


if __name__ == "__main__":
    main()
