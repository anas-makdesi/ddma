# Interval models by cutting the noise into pieces (Skovbekk, Laurenti, Frew and Lahijanian 2023)

**Source:** `skovbekk2023formal` (Skovbekk, Laurenti, Frew and Lahijanian, "Formal abstraction of general
stochastic systems via noise partitioning", IEEE Control Systems Letters 7, 2023), read in arXiv
2309.10702v1 on 2026-12-23. Theory register: [R-0125](../theory/R-0125.md).
**Code:** {mod}`ddma.methods.noise_partitioning`
({func}`~ddma.methods.noise_partitioning.component_noise_system`,
{func}`~ddma.methods.noise_partitioning.piecewise_landing_range`,
{func}`~ddma.methods.noise_partitioning.cluster_bounds`); reproduction
`reproductions/lcss2023_skovbekk.py`; tests `tests/test_noise_partitioning.py`.

Wave 9 of the abstraction-methods plan, catalogue #168, roadmap M4.13.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, comparison phase).

## What it answers

A random system has noise that multiplies the state, or a law with two peaks. With which probability does it reach a goal
and avoid obstacles, from every state? The usual formulas for interval models need added noise with one peak.

**The idea.** Cut the noise values into pieces. A piece that sends the *whole* cell into the target surely counts, a piece that sends
*some* state of the cell there possibly does. The two sums of probabilities bound the chance of landing in the target.

*Example.* $x^+ = 0.5\,x\,\varsigma$ with $\varsigma$ uniform on $[0.5, 1.5]$, the cell $[2, 3]$ and the target $[1, 2]$. Then
$z = 0.5x \in [1, 1.5]$. The noise values in $[1, 1.33]$ lead every state into the target, those in $[0.67, 1.5]$
(cut off from $[0.67, 2]$) lead some state there. So the probability is between 0.33 and 0.83.

```python
import numpy as np
import ddma
from ddma import core
from ddma.methods.noise_partitioning import Mixture1D, cluster_bounds, component_noise_system

X = core.Box([0.0], [4.0])
nominal = core.DiscreteTimeSystem(lambda x, u, w: 0.5 * x, X, core.FiniteSet([[0.0]]))
noise = core.IndependentNoise(  # two peaks
    [Mixture1D([0.5, 0.5], [core.Uniform1D(0.5, 0.8), core.Uniform1D(1.2, 1.5)])]
)
system = component_noise_system(
    nominal, noise, enters="multiply", nominal_box=lambda a, b, u, v: (0.5 * a, 0.5 * b)
)

grid = ddma.RectangularPartition.uniform(X.lo, X.hi, [16])
model = core.interval_abstraction(system, grid, core.FinitePointPartition(system.input_space))
goal = np.append(grid.cell_boxes(np.arange(16))[1][:, 0] <= 0.5, False)  # [0, 0.5]
r = cluster_bounds(system, model, 3, target=goal)
r.lower[grid.index_of(np.array([[2.1]]))], r.upper[grid.index_of(np.array([[2.1]]))]
```

**Which rule.** `rule="pieces"` is the formula of the source and needs only distribution functions. `rule="shift"` is
the smallest and largest probability over the box of successors ([R-0090](../theory/R-0090.md)) and works for mixtures of laws with one
peak each. It is never worse and should be used when the law allows it, because the pieces have a limit that no finer grid
removes (see "Known issues").

**Other dynamics.** When the noise enters neither as a sum nor as a product, choose the pieces yourself and give
{func}`~ddma.methods.noise_partitioning.piecewise_landing_range` a box around the successors of each pair of cell and piece.

**Better bounds without a finer grid.** {func}`~ddma.methods.noise_partitioning.cluster_bounds` (Alg. 1) reads several
neighbouring successors as one larger target, for which the bounds are tighter. It is for systems without a choice of input on a full grid.

## What differs from the source

| Source | ddma |
|---|---|
| product: "without loss of generality" positive numbers | any sign; the possible noise values can then be two intervals (R-0125, item 2) |
| uncorrelated noise coordinates (Thm. 2) | independent ones: the product of the probabilities needs it |
| best pieces only | also the exact range over the box of successors, for mixtures too |
| which cells to join: left open | boxes that grow layer by layer from the best successor; the best of them is kept |
| Alg. 1 updates the numbers in place, also with a time limit | one sweep per step with a time limit (R-0125, item 5) |
| Alg. 1 is one pass that can be repeated until nothing improves | repeated until no number changes by more than `tol`, at most `sweeps` times |
| Taylor models for the Duffing oscillator | sampled derivatives in the reproduction, without proof |

## Reproduction

The paper shows pictures; each was read at the centres of small squares. "Equal" is the share of these points
with the same answer (yes, no, undecided), "opposite" a yes against a no.

| Picture | cells | equal | opposite | remark |
|---|---|---|---|---|
| Fig. 2(a), linear system, printed formula | 3814 | 97.2 % | 0 of 65,322 | undecided on more than twice the area |
| the same with `rule="shift"` | 2596 | 99.5 % | 0 | |
| Fig. 3, noise multiplies, 0.1 as variance | 2308 | 89.6 % | 1 of 16,365 | see below |
| the same, 0.1 as standard deviation | 2215 | 89.1 % | 5 | |
| Fig. 4(d), known linear system | 556 | 96.7 % | 1 of 4,096 | |
| Fig. 5, Duffing oscillator, 10 steps | 8419 | 94.9 % | 0 of 65,366 | no proof for the boxes |

- **The system of Fig. 2** is taken from another paper and not printed. Case Study 1 of `lahijanian2015formal` gives the picture.
- **Fig. 3.** In the upper left corner the state walks down to the goal in many steps. The picture has yes on 65 % of it, ddma on 94 %
  (95 % with 0.1 as standard deviation). On a uniform grid of $64 \times 64$ cells and with 0.1 as standard deviation it is 90 % without a step limit and 67 % with only 11 steps, so the iteration behind the picture was probably stopped early (inferred).
- **Alg. 1** on the 64 cells of Fig. 4(a), with the known system: 12 cells become 16 with yes, 16 undecided become 12; the
  lower bound rises by 0.073 on average in 24 cells. The paper has 0.10 in 8 cells for its learned model.

## Known issues

- **The printed accuracy of Fig. 2 could not be obtained from Cor. 2. Important.** The paper reports that its lower bounds differ
  from those of a method with the exact range by $8 \cdot 10^{-4}$ on average and 0.02 at most. It does not say on which grid. On uniform grids the formula gives 0.061 on average and
  0.30 at most for $16 \times 16$ cells, and the difference grows on finer ones: 0.106 and 0.45 for $64 \times 64$. Reason: images are half as wide as the cells.
  In each coordinate only half of the noise values that lead from the middle of the image into a target are sure, whatever the size of the cells, and 75 % of the probability
  stays open (R-0125, item 4). Joining cells (Alg. 1) removes the average gap for $16 \times 16$ cells (−0.002), but not the largest (0.098).
  The picture agrees with the exact range on 99.5 % of the square, so it may have been made with it (inferred).
  `gracia2026optimality`, Thm. 4, shows a related limit. The bounds are correct, only loose.
- **Eqs. (4b) and (7b)** are printed with $= \emptyset$ where $\ne \emptyset$ is meant.
- **Thm. 2** counts up to $(3 + 2d)\,n$ pieces. For each pair of cells two are enough for the lower and two for the upper bound (R-0125, item 1). The cases of Cor. 2 for
  $\epsilon_3, \epsilon_4$ all give $A - C$ and $B - D$, except Case 1, where that interval is empty and the source prints 0, 0.
- **Uncorrelated is not enough.** Thm. 2 asks for uncorrelated coordinates. Working coordinate by coordinate, as Cors. 2 and 3 do,
  needs the product of the probabilities, hence independence (example in R-0125).
- **Alg. 1 with a time limit** can return a lower bound that is too large (example in R-0125, item 5). The figures that use it have no limit.
- **More than one input** and split cells are not covered by `cluster_bounds`.
- **Learned systems are not covered.** Thm. 1 and Alg. 1 are about a known $f$ and noise drawn anew in every step, and so is ddma. The learned example
  (Figs. 4(a) to 4(c)) also needs a bound on the learning error, which the paper does not print; it refers to `jackson2021strategy` (read as arXiv:2104.02172).
  There, Thm. 1 puts the probability that the learning error is small into the probability of a step, and Thm. 2 uses the result for whole runs. But this error does not change along a run, so
  its probability must not be multiplied from step to step. If the figures were made that way (inferred, not stated), their answers are not guaranteed.
  With a learned $f$, use an error bound that holds for all steps at once and keep its confidence apart.

## Not reproduced

- Figs. 4(a) to 4(c): the learned model needs error bounds of a Gaussian process with random noise, and its 200 data points are not published.
- Fig. 6 (car, noise with two peaks): speed, turning rate and sampling time are not printed. With values of our own
  (`--own`, 5120 cells) 27.5 % of the cells get yes and 46.2 % no.
- The printed accuracy of Fig. 2 (above), and the run times (90 s, 2 min, 4.5 h).
