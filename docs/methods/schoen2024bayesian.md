# Schön et al. 2024: Bayesian synthesis with robust simulation relations

**Source:** `schoen2024bayesian` (IEEE Transactions on Automatic Control 70(3), 2025; read as
arXiv:2304.07428v2, the journal version was not compared). **Code:**
{mod}`ddma.numerics.bayesian_regression`, {mod}`ddma.methods.credible_set_abstraction`; tests
`tests/test_bayesian_regression.py`, `tests/test_credible_set_abstraction.py`; reproduction
`reproductions/tac2024_schoen.py`. **Theory:** [R-0145](../theory/R-0145.md) on top of
[R-0096](../theory/R-0096.md) and [R-0095](../theory/R-0095.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

$x^+ = \theta^\top f(x, u) + \varsigma$ with $\varsigma \sim N(0, \Sigma)$. The functions $f$ and the covariance
$\Sigma$ are known, the matrix $\theta$ is not (single entries may be known). The data are transitions
$(x, u, x^+)$, and $\theta$ has a Gaussian prior.

## Idea

The data give a posterior for $\theta$ and a set $\Theta$ that contains $\theta$ with posterior probability
$1 - \alpha$. Build a finite model of one system only, the one with the posterior mean. For another
$\theta \in \Theta$ the next state is a Gaussian with the same shape and a slightly shifted mean. The two
Gaussians overlap except for a small share $\delta$ of the probability. So in each step the adversary may
take the share $\delta$ of the probability and put it on the worst state.

```python
import numpy as np
from ddma import core
from ddma.methods.credible_set_abstraction import credible_set_abstraction
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.numerics.bayesian_regression import BayesianLinearModel

rng = np.random.default_rng(0)
z = np.column_stack([rng.uniform(-2, 2, 2000), rng.uniform(-1, 1, 2000)])  # states, inputs
y = z @ [[0.9], [0.5]] + rng.normal(0, 0.3, (2000, 1))  # next states of the unknown system
model = BayesianLinearModel.fit(z, y, [[0.09]], prior_variance=10.0)

f = MonomialBasis([[1, 0], [0, 1]], n_x=1)  # the features x and u
X = core.finite_model.rectangular.RectangularPartition.uniform([-2], [2], [80])
U = core.FinitePointPartition([[-1.0], [0.0], [1.0]])
a = credible_set_abstraction(model, f, X, U, alpha=0.1)
b = core.probability_bounds(a, 10, safe=core.Box([-1], [1]))
b.at([0.01])  # (0.86, 1.0): holds for every parameter of the 0.9 credible set
```

`credible_set_system` gives the same family of systems with $\theta$ as a worst-case disturbance. Put it
into `core.interval_abstraction` for the usual treatment of an unknown parameter.

## Guarantee

For every $\theta \in \Theta$ the controller reaches its goal with at least the lower probability $p$. That
the real $\theta$ lies in $\Theta$ has the posterior probability $1 - \alpha$; this rests on the prior and
is stated separately by `credible_assumption`. Over both together the goal is met with probability
at least $(1 - \alpha)\, p$. The factor enters once, not once per step, because $\theta$ is the same in
every step.

## Which of the two models to use

On the same grid the usual treatment (disturbance) gave lower bounds at least as large in every case tried.
Van der Pol, $48 \times 48$ cells, from $(0, 0)$: 0.30 against 0.21 for $N = 10^4$, and 0.51 against 0.49 for
$N = 10^6$. Package delivery without a time limit, $24 \times 24$ cells, $N = 10^6$: at least 0.997
against 0.63 from every start. With the overlap the adversary may send the share $\delta$ anywhere, for example out of the grid, in each step,
although the real shift of the mean is tiny. The disturbance only shifts the mean. In favour of the
overlap: it needs a finite model of one system only, whatever the number of unknown parameters is, and it
fits together with the grid of the source, which has far more cells.

A closed set that ends on a cell face touches the next cell too, and ddma then lets the adversary decide
whether that cell counts. In the package delivery this costs much (0.67 and 0.11 instead of the numbers
above). Give masks of the cells instead when that single face does not matter.

## Choices of ddma

- *Credible set.* The number of degrees of freedom is that of the unknown entries of $\theta$ (see below).
- *Error $\delta$.* The exact maximum over the set instead of a product of matrix norms (R-0145,
  item 2). In the package delivery the largest $\delta$ falls from 0.18 to 0.05 with $N = 10^4$, in spite
  of the larger set.
- *Grid.* The source chains a second relation, from a grid with an output error $\varepsilon_2$ and an
  error $\delta_2$ per step. ddma has intervals per cell, without an error per step from the grid, so
  goals without a time limit need no second $\delta$.
- *Worst distribution.* The share $\delta$ is taken from the best next cells and put on the worst state.
  The source subtracts $\delta$ and cuts off at 0, which is never better.
- *Noise.* The regression takes any covariance; the finite model needs a diagonal one, so change the
  coordinates first.

## Known issues

1. **The credible set of the source is too small in its two-state examples.** Eq. (7) uses $n$ times
   the quantile of the chi-square law with $n$ degrees of freedom, $n$ the number of states. The
   quadratic form there is the squared length of a vector with one entry per unknown parameter, 8 in
   the examples. For $1 - \alpha = 0.9$ the printed squared radius is 9.21 instead of 13.36, and the set has
   the posterior probability 0.675. For the building, 16 parameters are unknown and the right value is 23.5.
   The paper does not say which $n$ was used there: with the 7 states the formula gives 84.1, more than
   enough; with the 2 unknown rows it gives 9.21, and the set has the probability 0.096. The proof of Thm. 4
   uses that the set has probability $1 - \alpha$, so with the printed set of the two-state examples it gives
   $0.675\, p$ instead of $0.9\, p$.
2. **Eq. (26) is not a convex program.** It maximises a convex function. Its exact solution is a largest
   singular value. The source does not use (26) for its numbers but the bound (22), which is right
   for the set it is given.
3. **Error that depends on the state.** Thm. 3 (chaining two relations) is stated for a constant
   $\delta$. The examples use $\delta_1(\hat x, \hat u) + \delta_2$. With $\varepsilon_2 > 0$ the first
   error should be the largest one over the ball of radius $\varepsilon_2$ around the grid point. The
   effect is small in the examples.

## Results

The data of the source are not published, so ddma draws its own; the figures are read off to about
0.02. "Printed" is the source's computation with $\delta_1$ from eq. (22), on ddma's grid of $300
\times 300$ points instead of $2500 \times 2500$; "corrected" has the right set and the exact maximum.

| package delivery | $N = 10^4$ | $N = 10^5$ | $N = 10^6$ |
|---|---|---|---|
| largest $\delta_1$: figure / printed / corrected | 0.18 / 0.18 / 0.05 | 0.05 / 0.06 / 0.02 | 0.02 / 0.02 / 0.005 |
| smallest probability: figure / printed / corrected | 0 / 0 / 0 | 0.21 / 0.24 / 0.54 | 0.66 / 0.66 / 0.76 |
| largest probability: figure / printed / corrected | 0.04 / 0.18 / 0.32 | 0.47 / 0.56 / 0.73 | 0.77 / 0.80 / 0.86 |

The largest $\delta_1$ agrees. The probabilities agree within 0.03 for $N = 10^6$; for less data ddma's largest
values are higher, 0.56 against 0.47 and 0.18 against 0.04. A possible cause: the source divides the inputs
"into 5 partitions", ddma's grid has 5 values per axis, 25 in all. With only 5 inputs (the corners and 0) the
largest values are 0.12, 0.50 and 0.78, closer to the figure, but the smallest ones are 0, 0.15 and 0.63,
further from it.

In simulation the controller for $N = 10^6$ delivers in 94 % to 98 % of the runs within 60 steps, and in
at least 99 % within 100 steps (source: 99 of 100 runs from $(-5, -5)$, "over infinite-horizon runs").

Van der Pol oscillator, corrected and printed, from $(0, 0)$: 0.24 and 0.01 ($N = 10^4$), 0.53 and 0.38
($10^5$), 0.62 and 0.57 ($10^6$). The largest $\delta_1$ is 0.52 for $N = 10^4$, about 0.5 in Fig. 14. Fig. 15
is a surface in perspective, from which no numbers can be read reliably.

**Not reproduced** (`docs/REPRODUCTION.md`): the building with 7 states (Fig. 13), the comparison with Gaussian
processes, and the run times.

## Complexity

The regression solves one linear system in the $d$ unknown entries. $\delta$ costs up to $2^k$ singular values
per cell and input, $k \le 8$ the number of features that vary over a cell (above 8 a coarser bound is
used). Each step of the computation sorts the next cells of each cell and input, as for interval models.
