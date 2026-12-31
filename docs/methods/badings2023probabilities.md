# Badings et al. 2023: noise samples and uncertain matrices

**Source:** `badings2023probabilities` (AAAI 2023; read as arXiv:2210.05989v2). **Code:**
{mod}`ddma.methods.target_set_abstraction`; tests `tests/test_target_set_abstraction.py`; reproduction
`reproductions/aaai2023_badings.py`. **Theory:** [R-0126](../theory/R-0126.md) on top of
[R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = A(\lambda) x + B(\lambda) u + c + w + \varsigma$, where

- $A(\lambda) = \sum_i \lambda_i A_i$ and $B(\lambda) = \sum_i \lambda_i B_i$ with known vertices and unknown weights
  $\lambda$ (non-negative, sum 1), constant or changing at every step;
- $u$ lies in a polytope, and there may be fewer inputs than states;
- $w$ lies in a box (worst case, for example the influence of neighbouring rooms);
- $\varsigma$ is random noise with an unknown law, of which $N$ samples are given, or with a law whose box
  probabilities are known.

This extends [Badings et al. 2023 (JAIR)](badings2023robust.md), which needs known matrices and as many inputs as
states.

## Idea

Plan with one nominal pair $\hat A, \hat B$. The abstract input $a$ means "bring the nominal successor
$\hat A x + \hat B u + c$ into the box $T_a$". It is enabled in a cell if this is possible from every state of it. The
true noise-free successor then lies in a slightly larger box $R$ that also covers the effect of the unknown matrices.
Each noise sample moves this box. The share of the samples for which it lies *inside* a cell gives a lower bound on the
probability of the cell, the share for which it *meets* the cell an upper bound. The finite model with these intervals is
solved by {func}`~ddma.core.probability_bounds`.

```python
import numpy as np
from ddma import core
from ddma.core.system.noise import SampledNoise
from ddma.methods.target_set_abstraction import target_set_abstraction, uncertain_linear_system

rng = np.random.default_rng(0)
noise = SampledNoise(rng.laplace(0, 0.02, (2000, 1)))
one = core.Box([-1], [1])
system = uncertain_linear_system([[[0.8]], [[0.9]]], [[[1.0]], [[1.1]]], one, one, noise)
X = core.finite_model.rectangular.RectangularPartition.uniform([-1], [1], [20])
a = target_set_abstraction(system, X, alpha=0.05)
stay = np.append(np.ones(20, bool), False)  # every cell, not the outside
core.probability_bounds(a, 10, safe=stay).at([0.0])
```

## Guarantee

With confidence $1 - \alpha$ over the samples, the controller found reaches its goal with at least the lower
probability, for every $\lambda$ and every $w$. The confidence is about the samples and is never multiplied with a
probability.

## What ddma found when checking the source

1. **Cells without samples.** The text gives each such cell the upper bound of Lemma 2. The authors' code gives it the
   probability 0, as in the earlier paper, and no number of samples justifies that. The printed model sizes and
   results are those of the code. With the bounds of the text, every guarantee in the paper's drone example is 0
   outside the goal. ddma lets a first batch of samples (`pilot`) choose the cells that get an interval each, and gives
   all others one common bound. The guarantees are then close to those of the code, at 95 % confidence for the whole
   model.
2. **The number of intervals in Thm. 2** is counted as if the probabilities did not depend on the cell the state is in.
   In the text they do, through the effect of the unknown matrices. So the stated confidence is not proved. No example
   is known in which it fails. ddma counts all intervals, or uses one box per target set (`rows="target"`), as the
   authors' code does.
3. **Smaller boxes.** The source lets the input take any allowed value when it bounds the effect of the unknown
   matrices. But the input is the one that steers into $T_a$. Using this raises the average guarantee of the drone
   example (table below, "ddma" against "ddma, input set").
4. **Physical parameters.** The guarantee covers the hull of the matrices $A_i, B_i$. For a continuous-time model that is
   sampled in time, the matrices at the corners of a parameter box do not enclose all others in general. In the
   paper's anesthesia example the gap exists but is tiny (0.09 % of the spread of an entry).
5. **Merging samples** (App. B): the merged set must contain the *union* of the two sets, not the intersection as
   printed. The code does it right.
6. **Differences between text and code:** the friction of the drone is 0.1 in the text and 0.05 in the code; the
   mass in the example with two parameters is 0.9 to 1.1 against 0.8 to 1.2 (and the second parameter, a spring
   coefficient, is called friction in Sec. 6); the radiator power is uncertain by 10 % in Sec. 6 and by 20 % in App. C
   and the code; the anesthesia example has uncertain parameters and 20 cells per axis in the text, known matrices and
   25, 40, 40 cells in the code, and two entries of its input matrix, 0.005 and 0.003, are far from what the model
   gives (0.0002 and 0.00001). The code raises all lower bounds to at least $10^{-4}$ and rounds upper bounds down to 5
   decimals. From reading the current public code: a cell in which no input is enabled is not marked as a failure,
   so in "stay inside" problems it would count as safe with probability 1. And the test whether a sample box that
   covers several goal cells also leaves the grid looks at the wrong sample (`partially_out[x]` in
   `compute_probabilities.py`, where the index should be `c`; the same slip is in the branch for the failure states), so the lower bound for the goal can be too high.

## Results

"Code" is the authors' code rebuilt (own noise draws, and without some details that are listed in the script), "text" uses the bounds as printed, and "ddma" the defaults with
$\alpha = 0.05$. All use 20,000 samples.

**Drone with uncertain mass**, guarantee to reach the goal within 12 steps, average over the 480 cells:

| version | mass 0.75 to 1.25 | mass 1 only | confidence |
|---|---|---|---|
| code | 0.790 | 0.904 | none |
| text | 0.250 (the goal cells only) | 0.250 | 96 % |
| ddma | 0.850 | 0.903 | 95 % |
| ddma, input set | 0.788 | 0.903 | 95 % |
| ddma, one box per target set | 0.797 | 0.903 | 95 % |

**Fig. 5**, start cells (%) for which 100 simulated runs do at least as well as guaranteed. The deviation is 1 at the
mass 0.75 (edge of the box) and 2 at 0.5:

| planned with | version | 0 | 0.4 | 0.8 | 1.0 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| uncertain mass | paper | 99.8 | 100 | 100 | 100 | 100 | 97.5 | 83.2 |
| | code | 100 | 100 | 100 | 100 | 100 | 99.4 | 79.8 |
| | ddma | 100 | 100 | 100 | 100 | 100 | 99.0 | 94.0 |
| mass 1 only | paper | 99.8 | 100 | 97.7 | 94.5 | 91.7 | 82.9 | 56.9 |
| | code | 100 | 100 | 99.4 | 99.0 | 96.5 | 89.0 | 53.1 |
| | ddma | 100 | 100 | 99.4 | 99.0 | 96.0 | 87.1 | 53.1 |

So the paper's main message holds: planning with the uncertainty is safe in the whole box, and planning without it is
not. The share of unsafe start cells at the edge is smaller than printed for the mass (1.0 % against 5.5 %). It
depends on details: with twice the level $\beta$ the rebuilt code has 4.0 %, presumably because other inputs of almost equal value
are then chosen. Fig. 10 (mass and spring coefficient) gives the same picture: without the uncertainty 90.4 % (paper), 89.4 %
(code) and 88.8 % (ddma) at the edge of the box.

**One room (Table 1 and Fig. 7)**, staying between 18.5 and 23.5 degrees for 15 steps, with uncertain radiator power
and unknown neighbours. With ddma, one box per target set, the average guarantee grows with the grid from 0.81 (15 x 25
cells) to 0.92 (50 x 70), and is 0.90 for 70 x 100. The rebuilt code has 0.80 to 1.02 times the printed number of transitions, but much
lower guarantees than the maps of Fig. 7 show (0.08 and 0.62 on average for these two grids). The reason is not known.
**Fig. 11 (anesthesia)** is not reproduced either: the rebuilt code guarantees at most 0.14, the figure shows values
near 1.

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

One row of intervals per cell and enabled target set, or per target set with `rows="target"`. The samples are counted
with one pass over the boxes and cumulative sums, so the time per row grows with the number of merged samples plus the
number of cells, not with their product. The finest room model (7,000 cells, 390,000 pairs) takes about 13 s.
