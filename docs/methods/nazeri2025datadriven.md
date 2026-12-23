# Nazeri et al. 2025: nonlinear systems from samples of dynamics and noise

**Source:** `nazeri2025datadriven` (L4DC 2025; read as arXiv:2501.01191v3). **Code:**
{mod}`ddma.methods.sampled_target_abstraction`; tests `tests/test_sampled_target_abstraction.py`; reproduction
`reproductions/l4dc2025_nazeri.py`. **Theory:** [R-0132](../theory/R-0132.md) on top of
[R-0096](../theory/R-0096.md) and [R-0101](../theory/R-0101.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = f(x, u) + \varsigma$, where

- $f$ may be nonlinear, also in $u$. Its formula is not used: needed are values $f(x, u)$ without noise, from a
  simulator or as recorded data, and bounds $J_q$ on the absolute partial derivatives in $x$ on each cell (or a
  Lipschitz constant);
- $\varsigma$ is random noise with an unknown law, of which $N$ samples are given, or with a law whose box
  probabilities are known.

This extends [Badings et al. 2023](badings2023probabilities.md), which needs a linear system, but covers there also
unknown matrices and disturbances.

## Idea

The abstract input $j$ means "bring the noise-free successor into cell $j$, scaled by a factor $\lambda$ about its
centre". To find out from which cells this is possible, each cell is cut into small pieces. For each piece one sample
$(x_s, u_s, f(x_s, u_s))$ is chosen. If $u_s$ is applied anywhere in the piece, the successor differs from the sampled one by
at most $J_q$ times the distance, and this gives the factor needed. The largest factor over the pieces belongs to the
cell. If it is above a limit $\Lambda$, the input is not enabled there. A larger $\Lambda$ gives more inputs but larger boxes.

The probabilities come from moving the scaled cell by each noise sample. The share of the samples for which it lies
*inside* a cell gives a lower bound, the share for which it *meets* the cell an upper bound. The controller looks up
the piece that holds the state and applies its input.

```python
import numpy as np
from ddma import core
from ddma.methods.sampled_target_abstraction import sampled_target_abstraction

f = lambda x, u, w: x + 0.3 * np.sin(x) + u  # only evaluated, its formula is not used
noise = core.SampledNoise(np.random.default_rng(0).laplace(0, 0.03, (4000, 1)))
one = core.Box([-1], [1])
system = core.StochasticSystem.from_nominal(core.DiscreteTimeSystem(f, one, one), noise)
X = core.rectangular.RectangularPartition.uniform([-1], [1], [20])
a = sampled_target_abstraction(
    system, X, slopes=[[1.3]], inputs=np.linspace(-1, 1, 81), states=5, alpha=0.05
)
outside = np.append(np.zeros(20, bool), True)
goal = core.Box([0.399], [0.601])
b = core.probability_bounds(a, None, target=goal, avoid=outside)  # None: no time limit
b.at([-0.8])  # at least 0.991, with confidence 95 %
```

## Guarantee

With confidence $1 - \alpha$ over the noise samples, the controller found reaches its goal with at least the lower
probability. This needs the bounds $J_q$ to be right, which ddma cannot check. The confidence is about the samples and
is never multiplied with a probability.

## What ddma found when checking the source

1. **The formula for the factor, eq. (10), can be too small** when the cells are not squares (cubes) and the factor is
   below 1 or above 2. Example: a cell with half widths 0.098 and 0.2, a sampled successor 0.1 above its centre, a needed margin
   of 0.01. Eq. (10) gives 0.10, but the cell scaled by 0.10 has the half height 0.02 and does not contain the successor. The right
   factor is 0.55. A guarantee built on it can be wrong (R-0132, item 2). ddma computes the factor exactly, for each
   coordinate.
2. **Cells without samples** got the probability 0 in the experiments, and the error 5 % was split over the transitions seen. The
   paper's own Thm. 9 gives such cells a positive upper bound. So the reported numbers do not have the stated 95 %
   confidence. This is the same rule as in the group's earlier papers ([R-0101](../theory/R-0101.md)). ddma lets a first batch of
   samples (`pilot`) choose the cells that get an interval each, and gives all others one common bound.
3. **The pendulum and the oscillator are not described completely.** With the printed equations no input at all is enabled
   for $\Lambda = 1$, but Fig. 5 shows clearly positive probabilities. The angle after one step does not
   depend on the torque, and over a cell it varies by more than a cell. The figures come out if one step of the model is
   two time steps, with an input each. This is a guess.

## Reproduction

@@TABLE@@

## Complexity

For each cell, all samples of its states and inputs are compared with all pieces: time
(cells) x (samples per cell) x (pieces) x $n$, in an optional C++ kernel. The number of pieces needed grows exponentially with the
dimension. Counting the noise samples takes (inputs of the model) x (merged samples) x (cells met). Memory: one row
per pair of cell and enabled target.

## When to use it

- Nonlinear dynamics that can be simulated without noise, noise only as samples, dimension up to about 3.
- Linear systems: [target points or target sets](badings2023probabilities.md) need no sampling of the dynamics.
- Cells that are long in one coordinate are fine with ddma's factor.
- Not covered: noise that multiplies or enters inside $f$, data with noise in the successors, measurement noise.
