# Nazeri et al. 2025: nonlinear systems from samples of dynamics and noise

**Source:** `nazeri2025formal` (L4DC 2025; read as arXiv:2501.01191v3). **Code:**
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
X = core.finite_model.rectangular.RectangularPartition.uniform([-1], [1], [20])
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
   paper's own Thm. 9 gives such cells a positive upper bound. So the stated 95 % confidence is not justified for the
   reported numbers. This is the same rule as in the group's earlier papers ([R-0101](../theory/R-0101.md)). ddma lets a first batch of
   samples (`pilot`) choose the cells that get an interval each, and gives all others one common bound.
3. **The pendulum and the oscillator are not described completely.** With the printed equations no input at all is enabled
   for $\Lambda = 1$, but Fig. 5 shows clearly positive probabilities. The angle after one step does not
   depend on the torque, and over a cell it varies by more than a cell. The figures come out if one step of the model is
   two time steps, with an input each. This is a guess.

## Reproduction

`reproductions/l4dc2025_nazeri.py` compares with the 15 maps of the paper, read cell by cell from the colours of its figures
(accurate to 0.01). The paper does not say from which state Table 1 is. It is the cell whose five colours match the five numbers
to 0.006: around $(-1.75, -6.75)$ for the car (or a neighbour with the same values), $(-3.04, -0.2)$ for the pendulum, $(8.25, -8.25)$ for the
oscillator. "Source" is the paper's rule for cells without samples (no confidence), "ddma" the default with 95 %
confidence for the whole model. The noise samples are ours. All numbers are lower bounds of the probability to reach the goal at some time,
averaged over all cells; "difference" is the average absolute difference between the maps "paper" and "source".

| System | Figure | $N$ | Interval | $\Lambda$ | Paper | Source | Difference | ddma | Table 1 | Source in that cell |
|---|---|---|---|---|---|---|---|---|---|---|
| car | 6(a) | 1,000 | Clopper-Pearson | 1.5 | 0.323 | 0.291 | 0.031 | 0.080 | 0.016 | 0.005 |
| car | 2(a) | 10,000 | Clopper-Pearson | 1.5 | 0.768 | 0.738 | 0.029 | 0.631 | 0.572 | 0.469 |
| car | 6(b) | 1,000 | scenario | 1.5 | 0.204 | 0.172 | 0.032 |  | 0.001 | 0.000 |
| car | 2(b) | 10,000 | scenario | 1.5 | 0.727 | 0.695 | 0.032 |  | 0.490 | 0.382 |
| car | 5(a) | 10,000 | Clopper-Pearson | 1.0 | 0.570 | 0.565 | 0.024 | 0.287 | 0.224 | 0.192 |
| pendulum | 7(a) | 1,000 | Clopper-Pearson | 2.0 | 0.579 | 0.490 | 0.090 | 0.187 | 0.343 | 0.320 |
| pendulum | 3(a) | 10,000 | Clopper-Pearson | 2.0 | 0.938 | 0.924 | 0.015 | 0.852 | 0.761 | 0.733 |
| pendulum | 7(b) | 1,000 | scenario | 2.0 | 0.410 | 0.321 | 0.089 |  | 0.203 | 0.186 |
| pendulum | 3(b) | 10,000 | scenario | 2.0 | 0.918 | 0.890 | 0.029 |  | 0.732 | 0.694 |
| pendulum | 5(b) | 10,000 | Clopper-Pearson | 1.0 | 0.096 | 0.072 | 0.029 | 0.070 | 0.000 | 0.000 |
| oscillator | 8(a) | 1,000 | Clopper-Pearson | 3.0 | 0.374 | 0.412 | 0.044 | 0.277 | 0.225 | 0.792 |
| oscillator | 4(a) | 10,000 | Clopper-Pearson | 3.0 | 0.441 | 0.494 | 0.053 | 0.477 | 0.471 | 0.978 |
| oscillator | 8(b) | 1,000 | scenario | 3.0 | 0.345 | 0.369 | 0.042 |  | 0.149 | 0.687 |
| oscillator | 4(b) | 10,000 | scenario | 3.0 | 0.436 | 0.488 | 0.052 |  | 0.437 | 0.967 |
| oscillator | 5(c) | 10,000 | Clopper-Pearson | 1.0 | 0.249 | 0.364 | 0.115 | 0.348 | 0.000 | 0.203 |

![Maps of the paper, with the source's rule, and of ddma, for 10,000 samples](../../reproductions/results/l4dc2025_nazeri.png)

- **Car:** as described (time step 1 assumed). The maps agree up to 0.03 on average. 20,004 inputs (paper 17,770), 450,380 transitions
  (452,574). In the cell of Table 1 ours is lower (0.47 against 0.57).
- **Pendulum:** two time steps per step of the model, noise added once, torque multiplied by the time step. The maps agree
  up to 0.02 for $N = 10{,}000$, but only up to 0.09 for $N = 1{,}000$. 4,846 inputs (4,599), 45,400 transitions (108,193).
  With one radius for both coordinates, as Thm. 7 and eq. (10) are written, the average is only 0.32 (exact factor) and 0.49 (eq. (10)) instead of 0.94.
- **Oscillator:** two time steps, standard deviation 0.25. The shape of the maps is right, but the bounds are not reproduced everywhere: difference
  0.05 on average, 0.12 for $\Lambda = 1$, and in the cell of Table 1 ours is 0.98 instead of 0.47. 29,640 inputs (25,929), 1,011,854 transitions
  (669,727). With the printed covariance 0.25 the average is 0.24 instead of 0.44. So something in the paper's set-up is still unknown to us.
- **Runs:** 10,000 simulated runs from the cell of Table 1 reach the goal in 100 % (car, oscillator) and 86 % (pendulum), never less than
  the bound.
- **The price of a valid confidence** is moderate for 10,000 samples (car 0.63 instead of 0.74, pendulum 0.85 instead of 0.92, oscillator 0.48
  instead of 0.49) and large for 1,000 (car 0.08 instead of 0.29).
- As in the paper, the scenario interval gives lower bounds than Clopper and Pearson's, and $\Lambda = 1$ lower ones than a larger $\Lambda$.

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
