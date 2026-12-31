# Barrier functions with one value per cell (Mazouz, Mathiesen, Laurenti and Lahijanian 2026)

**Source:** `mazouz2026piecewise` (Automatica 189, 113020, 2026; read as arXiv:2404.16986v3), Thm. 1, Thm. 2, Alg. 1 to 3; `laurenti2026unifying` (IEEE TAC; read as arXiv:2310.01802v3), Lemma 1 and Table I, the comparison with grids.
Theory register [R-0334](../theory/R-0334.md).
**Code:** {mod}`ddma.methods.piecewise_barriers`; reproduction `reproductions/automatica2026_mazouz.py`; tests `tests/test_piecewise_barriers.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## Problem

A system has random noise. From a set of first states, bound the chance that it leaves the safe states within $N$ steps.

## Idea

Give every cell of a grid a number $V \ge 0$, a kind of danger level, and every unsafe state at least 1. If the mean of $V$ grows by at most $c$ per step, then from a start with $V \le \eta$ at most a share $\eta + c N$ of the runs becomes unsafe. A linear program finds the numbers with the smallest $\eta + c N$. A small example with two cells is on the [theory page](../theory/R-0334.md).

## Steps

1. {func}`~ddma.core.interval_abstraction` bounds the chance of going from each cell to each other cell.
2. {func}`~ddma.methods.piecewise_barriers.find_barrier` alternates two steps: the best numbers for the distributions seen so far, and the worst distribution of every cell for these numbers.
3. {func}`~ddma.methods.piecewise_barriers.check_barrier` computes $c$ again from the numbers alone.

```python
import numpy as np
import ddma
from ddma import core
from ddma.methods.piecewise_barriers import find_barrier

one = core.FinitePointPartition([[0.0]])  # an input without effect
f = core.LinearSystem([[0.5]], [[0.0]], core.Box([-1], [1]), one.set)
system = core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[0.2]))
grid = ddma.RectangularPartition.uniform([-1], [1], [40])
model = core.interval_abstraction(system, grid, one)

first = core.Box([-0.25], [0.25])
V = find_barrier(model, core.Box([-1], [1]), first, steps=10)
V.probability(10, first)  # safe for 10 steps with at least this chance
V.probability(100, first)  # the same table for 100 steps
V.safety(10, first)  # the guarantee
```

With several inputs, `inputs=` names one input per cell (a controller). Without it the result holds for every controller.

## Guarantee

{class}`~ddma.core.SatisfiedWithProbability`, from every state of the set of first states, for noise that is independent over time and every disturbance of the model. $V$ can be used for every number of steps; it is the best one only for the number that the search was given.

## Comparison with the grid method

{func}`~ddma.core.probability_bounds` uses the same cells and goes through the steps one by one. For the same inputs it is **never worse** ([R-0334](../theory/R-0334.md), item 3), and it needs no optimisation. With several inputs the two calls answer different questions: `find_barrier` without `inputs=` covers *every* controller, the lower number of `probability_bounds` only the controller that it returns. The examples here have no input. Ten steps:

| example | cells | best $V$ | grid method | true chance |
|---|---|---|---|---|
| $x^+ = x + \varsigma$ on $[-1, 1]$ | 20 | 0.355 | 0.756 | 0.988 (printed) |
| the same | 100 | 0.782 | 0.975 | 0.988 (printed) |
| $x^+ = 0.5\,x + \varsigma$ in the plane | 64 | 0.9938 | 0.9959 | |
| the same | 900 | 0.9994 | 0.9995 | |
| the same with two obstacles | 532 | 0.9917 | 0.9919 | 0.9924 (simulated, worst corner) |

The gap is large when the danger grows at different speed in different places: one number $c$ must cover the fastest growth, and it is paid in every step. It is small when runs settle quickly. So for a grid that is there anyway, use the grid method. $V$ is useful when one small table shall speak about every number of steps, or when somebody else must check the result: one pass over the cells is enough. Functions that need no grid, such as polynomials, are another matter.

## Reproduction

- *Plane without obstacles* (Table 1): at least the printed numbers, 0.9938 / 0.9987 / 0.9994 for 64 / 225 / 900 cells (printed 0.992 / 0.998 / 0.999).
- *Random walk* (`laurenti2026unifying`, Table I): grid method 0.756 and 0.975. The table prints 0.751 and 0.975, the text beside its Fig. 2 0.756.

## Known issues

- **With two obstacles the printed numbers for fine grids are not the best values of the printed set-up.** The paper prints 0.938 for the best function with 24,336 cells. A uniform grid with that many cells and the printed rule (every cell that overlaps an obstacle is unsafe) gives at least 0.988, in a separate check that is not part of the script. 532 cells that fit the obstacles give 0.991, the grid method on them too, and simulated runs from the corner (-0.8, -0.2) are safe in 99.24 %. The printed numbers are valid lower bounds. Its rows for coarse grids (0.494 with 900 cells) can't be judged: they depend strongly on the cells, which are not printed. On uniform grids we get at least 0.985 with 1,225 cells (printed 0.800), but 0 with 900 and with 1,444, where one cell meets both an obstacle and the first states. The three arXiv versions agree in the set-up. The published journal version was not read.
- The paper calls the set of allowed distributions a simplex; it is a polytope. Nothing depends on it.
- Not reproduced: the gradient method, more than 900 cells, run times, the learned pendulum, the unicycle and the quadrotors, see {doc}`../about/follow-ups` and the reproduction page.
- The choice of inputs together with $V$ (`mazouz2025piecewise`) is not built.
