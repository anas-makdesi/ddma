# Nazeri et al. 2026: probability intervals per coordinate from data

**Source:** `nazeri2026factored` (preprint; read as arXiv:2611.24663v1). **Code:** {mod}`ddma.methods.sampled_product`; tests
`tests/test_sampled_product.py`; reproduction `reproductions/arxiv2026_nazeri_factored.py`. **Theory:** [R-0144](../theory/R-0144.md), item 7.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x_i^+ = f_i(x, u, \varsigma)$ with $f$ and the law of the noise unknown. Needed are

- recorded transitions $(x, u, x^+)$, with noise that is independent between transitions and coordinates, and of all states and inputs together. So
  the states and inputs are chosen before the transitions are recorded. One long run does not qualify, because each state depends on earlier noise. The grid, the inputs, the slopes and
  the number of transitions are also fixed before the successors are seen;
- bounds on how far each $f_i$ moves when $x$ (and $u$) change, for the same noise.

## Idea

The model is that of [Mathiesen et al. 2025](mathiesen2025scalable.md), one interval per slice. Each transition from a cell is widened to an interval per
coordinate that contains the successors of *all* states of the cell. Counting the intervals that lie inside a slice gives a lower bound of its
probability, and counting those that meet it an upper bound (Clopper and Pearson's formula). A slice is hit much more often than a single cell, so the same
data say more.

```python
import numpy as np
from ddma import core
from ddma.methods.sampled_product import TransitionCounts

rng = np.random.default_rng(0)
A = np.array([[0.5, 0.2], [0.0, 0.5]])  # used to make data and as the bound on the slopes
X = core.finite_model.rectangular.RectangularPartition.uniform([-2, -2], [2, 2], [10, 10])
U = core.FinitePointPartition([[-0.5], [0.5]])
x, u = rng.uniform(-2, 2, (300_000, 2)), U.points[rng.integers(0, 2, 300_000)]
x_next = x @ A.T + 0.3 * u + rng.uniform(-0.3, 0.3, x.shape)

counts = TransitionCounts(X, U, state_slope=A).add(x, u, x_next)
model = counts.model(alpha=0.05)
low, high = X.cell_boxes(np.arange(100))
goal = np.append(np.all((low > -0.81) & (high < 0.81), axis=1), False)
outside = np.arange(101) == 100
r = model.reach_avoid_probability(goal, outside, 5, upper=False)
r.lower[X.index_of(np.array([[1.9, 1.9]]))]  # 0.910, with confidence 95 %
```

With a record of the system, `counts.abstraction(system, alpha)` adds the relation and works with {func}`ddma.core.probability_bounds`.

## Guarantee

With confidence $1 - \alpha$ over the transitions the bounds hold for the unknown system, for every number of steps. The bounds on the
slopes are assumed, not checked.

## What ddma found when checking the source

1. **Slices that no transition meets.** By the paper's formula each of them may still have a small probability, 0.019 in its smallest example. There are about 45 of them per
   coordinate, and together they can take most of the probability. With this formula our guarantee for the double integrator is 0.00 %, where the paper prints
   91.76 %. If they get the probability 0, it is 100 %, but the data do not justify that. The paper says that every upper bound is non-zero, which does not fit its numbers. ddma also bounds
   the *sum* over all slices outside the range of what was seen (R-0144, item 7(c)), which gives 70.76 % with the promised confidence.
2. **It is not better for every goal.** With a model per cell from the same data, the lowest guarantee over all cells to reach a set was 0 instead of 0.38 in our test.
   But the risk to leave the grid was only half as large, since that model has one bound for it and not one per coordinate.
3. The paper treats the learning error correctly as one event over the data, not one per step.

## Reproduction

`reproductions/arxiv2026_nazeri_factored.py`: the double integrator, 2,601 cells, 21 inputs, 1,000 transitions for each pair, from $(0, -8)$. **The printed
numbers are not reproduced** (see above). With 5,000 transitions ddma guarantees 94.18 %, the paper's formula 68.70 %, and the paper prints 98.47 %. The pendulum, the mountain car, the unicycle and the planar robot are not run, since the same open question decides their numbers.

## Complexity

Counting: (transitions) x (coordinates). Memory: (cells) x (inputs) x (sum of the slices). The number of transitions needed for the confidence grows with the number of cells times
inputs only through a logarithm.

## When to use it

- Many transitions from chosen or random states of a nonlinear system in about 2 to 4 dimensions, and slopes that are known roughly.
- Noise-free simulations are possible: [Nazeri et al. 2025](nazeri2025formal.md) needs far fewer data.
- Known dynamics: [the model without data](mathiesen2025scalable.md).
