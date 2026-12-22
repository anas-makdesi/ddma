# Markov chains on adaptive grids (Soudjani and Abate 2013)

**Source:** `soudjani2013adaptive` (Soudjani and Abate, "Adaptive and sequential gridding
procedures for the abstraction and verification of stochastic processes", SIAM Journal on
Applied Dynamical Systems 12(2), 2013), read in the authors' copy on 2026-12-22. Theory
register: [R-0102](../theory/R-0102.md). **Code:** {mod}`ddma.methods.density_gridding`
({class}`~ddma.methods.density_gridding.GaussianSlopes`,
{func}`~ddma.methods.density_gridding.cell_errors`,
{func}`~ddma.methods.density_gridding.uniform_grid`,
{func}`~ddma.methods.density_gridding.adaptive_grid`,
{func}`~ddma.methods.density_gridding.density_abstraction`); reproduction
`reproductions/siads2013_soudjani.py`; tests `tests/test_density_gridding.py`.

Catalogue entry #29 of the abstraction-methods plan, wave 6, roadmap M4.6.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, wave 6, core thread 5).

## What it answers

A random system without inputs, $x^+ \sim t(\cdot \mid x)$, and a box $S$: with what probability
does the state stay in $S$ for $N$ steps? Every cell of a grid on $S$ gets one representative
state, and the cells become the states of a finite Markov chain. The chain's answer is wrong by at
most $E = N \max_i \sum_j k(i, j) \mathcal L(A_j)$, where $k(i, j)$ bounds how much the density
at a point of cell $j$ changes while the present state moves inside cell $i$. The answer is one
number with an error, where an interval model
({func}`~ddma.core.interval_abstraction`) gives a lower and an upper number.

```python
import numpy as np
from ddma import core
from ddma.methods.density_gridding import GaussianSlopes, adaptive_grid, density_abstraction

box = core.Box([-1], [1])
only = core.FinitePointPartition([[0.0]])  # an input without effect
f = core.LinearSystem([[0.8]], [[0.0]], box, only.set)
system = core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[0.3]))

slopes = GaussianSlopes(system, [[0.8]], u=[0.0])  # x+ = 0.8 x + noise
grid = adaptive_grid(slopes, box, horizon=10, eps=0.2)
answer = density_abstraction(slopes, grid, kind="variation").safety(10)
answer.value, answer.lower, answer.upper  # per cell
```

## The bounds

| `kind` | Source | What it takes |
|---|---|---|
| `"norm"` | (3.7), with `scaling` (3.8) | largest gradient norm times the diameter |
| `"cell"` | (3.8) scaled by the cell's edges, (6.4) | same, after making the cell a cube |
| `"directional"` | (3.9) | largest change along the cell |
| `"range"` | (3.12) | largest minus smallest density, if smaller than (3.9) |
| `"variation"` | half of (3.14) | total variation distance, closed form; no volume, no slope |

The source finds the maxima by numerical optimisation. ddma bounds them in closed form for
Gaussian noise, so that the error is a bound also when an optimiser would miss the maximum; the
price is a larger number (local form, (3.7): 10340 instead of 9201 in Table 6.2; (3.9): 110.8
instead of 66.4 in Table 6.3, the worst case seen). On the
examples tried, `"variation"` is the tightest by a factor of about two and the cheapest.

## The grids

- {func}`~ddma.methods.density_gridding.uniform_grid`: Alg. 2, one constant for all of $S$.
- {func}`~ddma.methods.density_gridding.adaptive_grid`: Alg. 3 (one constant per pair of cells,
  the worst cell is halved along its longest edge, until every cell has an error of at most
  $\varepsilon$) and, with `pairwise=False, cut="above"`, Alg. 4 (one constant per cell, all cells
  above $\varepsilon$ are halved in each round: more cells, much faster).

Transition probabilities below `drop_below` can be left out (Sec. 5.2). The source gives no error
for this; ddma adds the probability it moved to the error.

## Reproduction

- **Sampling interval of the gene model.** The source does not print it with the model. The
  numbers $l_1$, $l_2$, $p_1$ of Sec. 6.2.2 give 1.00 s, the value ddma had assumed.
- **Tables 6.2 and 6.3** (errors E1 to E5, bounds (3.7), (3.8), (3.9), (3.12), (3.14), ten steps):

  | | E1 | E2 | E3 | E4 | E5 |
  |---|---|---|---|---|---|
  | Table 6.2, global, printed | 7095.1 | 1376.5 | 799.3 | 230.9 | 13.6 |
  | ddma | 13950 | 2753 | 1595 | 230.9 | 13.56 |
  | ddma, slope in the mean halved | 7095 | 1376 | 799.2 | 230.9 | 13.56 |
  | Table 6.2, local, printed | 1577.3 | 283.4 | 167.3 | 48.6 | 13.5 |
  | ddma | 9201 | 1624 | 958 | 146.3 | 13.57 |
  | ddma, halved, no neighbours along $x_3$ | 1559 | 280.5 | 165.8 | 49.41 | - |
  | Table 6.3, global, printed | 864.3 | 402 | 300 | 219.2 | 13.6 |
  | ddma | 1700 | 788.9 | 580.3 | 230.9 | 13.56 |
  | ddma, halved | 864.3 | 401.7 | 296.6 | 230.9 | 13.56 |
  | Table 6.3, local, printed | 90.3 | 42.4 | 33.5 | 24.1 | 7.8 |
  | ddma | 176.6 | 84.05 | 66.39 | 24.37 | 7.286 |
  | ddma, halved | 89.75 | 42.79 | 34.04 | 24.37 | 7.286 |

- **Fig. 6.6** (safety probability of the gene model): on an adaptive grid of 3240 cells the
  largest probability is 0.00207 (0.00206 by direct integration), and the level sets 0.0015,
  0.0013 and 0.0011 extend as in the figure. The error bound is 28.8 and says nothing about a
  probability of 0.002; the source's own run has 15236 cells and an error of 1.94, also above 1.
- **Sec. 6.1**, dimension 2: 437 cells for the uniform grid at error 1, against about 430 in
  Fig. 6.1(a).

## Known issues

- **E1 to E3 of Tables 6.2 and 6.3 look about half as large as they should be.** The global ones are
  matched within about 1 % if the derivative of a Gaussian density with respect to its mean is taken as
  $(z - \mu)/(2 \sigma^2)$ times the density; the right factor is $(z - \mu)/\sigma^2$. This
  is inferred from the numbers; the authors' code was not seen. The theorems are not affected.
- **The local errors of Table 6.2 are too small.** They come out within about 2 % when the cells above and
  below along $x_3$ are left out of the sum. With all cells, E4 is 146.3 instead of 48.6. Again
  inferred from the numbers.
- **Fig. 6.1(a), adaptive.** About 30 cells at error 1 in dimension 2 cannot be reached with
  boxes and the bound (3.7) on systems like those whose uniform grid has 430 cells: at least 88 are needed on average
  (R-0102, item 5). ddma's Alg. 3 needs 365. The source does not print its random matrices, nor
  the law they are drawn from in full, so this is a suspicion, not a proven error.

## Not reproduced

- Sec. 6.2.2 (random mode switches: Tables 6.4, 6.5, Fig. 6.7) and Sec. 4 (theory for them): ddma
  has no random modes.
- Figs. 6.1 to 6.5 beyond the point above: the random matrices are not printed.
- The 15236-cell grid of Fig. 6.6 with its errors 7.68 and 1.94, and all run times.

## Beside ddma's interval models

$x^+ = 0.8 x + 0.3 \varsigma$, stay in $[-1, 1]$ for 10 steps, from 0 (true value about 0.8287):

| cells | chain | (3.9) | (3.12) | (3.14)/2 | interval model |
|---|---|---|---|---|---|
| 50 | 0.8284 | ±0.964 | ±0.962 | ±0.425 | [0.7948, 0.8576] |
| 200 | 0.8287 | ±0.220 | ±0.220 | ±0.106 | [0.8207, 0.8364] |
| 800 | 0.8287 | ±0.0535 | ±0.0535 | ±0.0266 | [0.8267, 0.8307] |

The chain itself is accurate; its proven error is 13 times as wide as the interval model's in this
example. The reason is that the error adds up the worst cell at every step, while the
interval model follows where the state really goes.
