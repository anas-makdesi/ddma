# Badings et al. 2023: target points and probabilities counted from noise samples

**Source:** `badings2023robust` (JAIR 76, 2023; read as arXiv:2301.01526v1). **Code:**
{mod}`ddma.methods.target_point_abstraction`; tests `tests/test_target_point_abstraction.py`;
reproduction `reproductions/jair2023_badings.py`. **Theory:** [R-0101](../theory/R-0101.md) on top of
[R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = A x + B u + q_0 + \varsigma$ with $u$ in a box and random noise whose law is unknown. Only $N$
samples of the noise are given. $B$ needs full row rank; with fewer inputs than states,
{func}`~ddma.methods.target_point_abstraction.group_steps` first turns several steps into one.

## Idea

Choose target points $d_a$, by default the centres of the cells. The abstract input $a$ means "steer
the noise-free successor exactly to $d_a$", with $u = B^+(d_a - q_0 - A x)$. The next state is then
$d_a + \varsigma$, wherever in the cell $x$ is. So one row of probabilities per target point is
enough, and each noise sample gives one observed landing for every target point. An input is enabled
in a cell if $u \in U$ for all its states. Counting the landings gives an interval for each
probability, and the finite model with these intervals is solved by
{func}`~ddma.core.probability_bounds`.

```python
import numpy as np
from ddma import core
from ddma.core.system.noise import SampledNoise
from ddma.methods.target_point_abstraction import target_point_abstraction

rng = np.random.default_rng(0)
nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-1], [1]), core.Box([-1], [1]))
system = core.StochasticSystem.from_nominal(nominal, SampledNoise(rng.laplace(0, 0.05, (2000, 1))))
X = core.finite_model.rectangular.RectangularPartition.uniform([-1], [1], [20])
a = target_point_abstraction(system, X, alpha=0.05, pilot=500)
stay = np.append(np.ones(20, bool), False)  # every cell, not the outside
core.probability_bounds(a, 10, safe=stay).at([0.0])
```

## Guarantee

With confidence $1 - \alpha$ over the samples, the controller found reaches its goal with at least the
lower probability, and no controller that steers to a target point at every step does better than the
upper one. The confidence is about the samples and is never multiplied with a probability.

## What ddma found when checking the source

1. **Cells without samples get the probability 0.** This is in the text after Fig. 7 and in the
   authors' code. The samples do not justify it. Take 25 samples and a cell that the noise reaches
   with probability 0.05: with probability 28 % no sample lands there, and the model then calls the
   cell impossible to reach. So the verdict "unsatisfiable" can be wrong. The guaranteed (lower)
   number can also be higher than the true probability of the controller found: R-0101, item 3, has
   an example with two steps and 95 % stated confidence where this happens in practically every draw.
   The example is artificial and its probabilities are tiny. In the docking and drone examples
   below every simulated success rate lies above the guaranteed number. ddma keeps the upper bound for these cells.
   A later tool paper of the same group (Badings et al. 2026, `badings2026darsy`, Remark 3) also notes
   that this bound is not zero.
2. **What this costs, and how to win it back.** The kept bounds add up over thousands of cells. With
   `pilot`, a first batch of samples picks the cells that get an interval each, and all others share
   one bound. With the paper's $\beta$, this gives equal or higher guarantees than the paper's own
   model in most of the cases below.
3. **The interval is wider than needed.** It is the Clopper-Pearson interval at $\beta / N$ in place
   of $\beta$ (shown before by Meggendorfer et al. 2024, `meggendorfer2024odds`). ddma uses the latter.
4. **The confidence of the whole model is not stated in most experiments.** With $\beta = 0.01$ per
   interval the smallest example has 1823 intervals, so Thm. 2 gives $\alpha = 18$, which says
   nothing. The columns "whole" below use $\alpha = 0.05$ for the whole model.
5. **Drawing more samples until the result is good enough** (Algorithm 1) needs a share of $\alpha$
   for every round.
6. **The merged scheme of Sec. 5.3** needs the original $\alpha = \beta |Act| |S|$, not the smaller
   one stated, and the authors' code counts samples differently from the text (R-0101). It is not
   implemented.
7. **Goals and obstacles are checked only at every second step** in the drone and docking examples.
8. **In the code:** the goal of the docking example (its numbers are only in the code) is enlarged to
   whole cells, 20 times its area; in the drone example one sample of turbulence stands for a pair of
   steps; the two-zone example uses the coefficient $-0.024$ where its own parameter file has $0.025$,
   and eq. (50) makes this coupling positive; lower bounds are raised to at least $10^{-4}$ and upper
   bounds rounded down to 5 decimals.

## Results

"Source" is the paper's model rebuilt, "kept" ddma's default, "pilot" uses a quarter of the samples to
choose cells, and "whole" does so at 95 % confidence for the whole model. The first three use
$\beta = 0.01$ per interval. The noise draws are ddma's own.

**Model sizes (Table 2).** States and choices are equal to the printed ones for all three systems (381
and 1,511; 35,722 and 1,611,162; 25,516 and 1,228,749). The number of transitions depends on the draw:
0.88 to 1.07 times the printed one for one zone, 0.73 to 1.06 for two zones, 1.00 to 1.17 for the
drone. The intervals of Fig. 7 are equal to the printed ones.

**Spacecraft docking (Table 3, our method), median of three draws.** 16 steps as in the authors' script;
App. F.2 speaks of 8 time steps.

| noise | $N$ | paper | source | simulated | kept | pilot | whole |
|---|---|---|---|---|---|---|---|
| x1 | 25 | 0.44 | 0.36 | 1.00 | 0.53 | 0.43 | 0.16 |
| x1 | 100 | 0.81 | 0.74 | 1.00 | 0.85 | 0.81 | 0.62 |
| x1 | 400 | 0.95 | 0.92 | 1.00 | 0.95 | 0.93 | 0.86 |
| x1 | 1600 | 0.98 | 0.98 | 1.00 | 0.99 | 0.99 | 0.97 |
| x10 | 25 | 0.19 | 0.14 | 0.69 | 0.06 | 0.02 | 0.00 |
| x10 | 100 | 0.36 | 0.35 | 0.70 | 0.18 | 0.24 | 0.09 |
| x10 | 400 | 0.52 | 0.48 | 0.71 | 0.32 | 0.51 | 0.38 |
| x10 | 1600 | 0.62 | 0.60 | 0.71 | 0.48 | 0.64 | 0.57 |

**Drone under turbulence (Sec. 6.2), guaranteed probability within 64 steps, one draw.** The paper says
that 0.75 is guaranteed for $N \ge 3200$. This needs the authors' noise file, so it is run by hand. The
start is that of the authors' code; from the start in the caption of Fig. 10 ($p_z = -6$) "source" gives
0.579 for $N = 3200$. The samples are drawn with replacement from a file of 1000, so the confidence of
"whole" is about the law of that file, not about turbulence.

| $N$ | source | kept | pilot | whole | simulated (source) |
|---|---|---|---|---|---|
| 25 | 0.002 | 0.000 | 0.000 | 0.000 | 0.734 |
| 100 | 0.115 | 0.006 | 0.032 | 0.001 | 0.789 |
| 400 | 0.383 | 0.061 | 0.374 | 0.119 | 0.792 |
| 1600 | 0.672 | 0.223 | 0.688 | 0.496 | 0.906 |
| 3200 | 0.751 | 0.326 | 0.777 | 0.650 | 0.910 |
| 12800 | 0.847 | 0.535 | 0.871 | 0.825 | 0.912 |

**One-zone temperature (Figs. 13 and 15), average over the cells.** With $N = 12800$ and 64 steps:
source 0.811, kept 0.792, pilot 0.837, whole 0.811; the model with the known law gives 0.878. Without a
time limit source and kept give the same three decimals (the paper: the difference is marginal).

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

One row per target point: the model of the drone has 25,515 rows in place of 1.2 million pairs. On an
even grid the samples are counted once as cell offsets and shifted to every target point.
