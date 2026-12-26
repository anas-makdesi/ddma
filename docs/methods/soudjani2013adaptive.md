# Markov chains on adaptive grids (Soudjani and Abate 2013)

**Source:** `soudjani2013adaptive` (Soudjani and Abate, "Adaptive and sequential gridding
procedures for the abstraction and verification of stochastic processes", SIAM Journal on
Applied Dynamical Systems 12(2), 2013), read in the authors' copy on 2026-12-22. Theory
register: [R-0102](../theory/R-0102.md), [R-0286](../theory/R-0286.md). **Code:** {mod}`ddma.methods.density_gridding`
({class}`~ddma.methods.density_gridding.GaussianSlopes`,
{func}`~ddma.methods.density_gridding.cell_errors`,
{func}`~ddma.methods.density_gridding.uniform_grid`,
{func}`~ddma.methods.density_gridding.adaptive_grid`,
{func}`~ddma.methods.density_gridding.density_abstraction`); reproduction
`reproductions/siads2013_soudjani.py`, `reproductions/siads2013_soudjani_modes.py`; tests `tests/test_density_gridding.py`.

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
| `"variation"` | half of the integral in (3.14), over the whole space | total variation distance, closed form (shift of the mean: `vanhuijgevoort2020similarity`, Lemma 6); no volume, no slope |

The source finds the maxima by numerical optimisation. ddma bounds them in closed form for
Gaussian noise, so that the error is a bound also when an optimiser would miss the maximum; the
price is a larger number: up to 1.7 times in the local form of the tables below, up to 4.5 times on
one cell as large as $S$. `"variation"` is the cheapest, and about half of (3.9) when the noise
is small beside $S$; with large noise it is the worse one (R-0102, examples).

## Random modes

If the mode changes at random (Sec. 4 of the source), give a {class}`~ddma.core.JumpSystem` and the slopes of each mode to
{func}`~ddma.methods.density_gridding.mode_density_abstraction`. The chances of the next mode may depend on the state, and a change of the mode may have a
reset. The error per step is that of the landing plus the distance by which the chances change over a cell. The source
counts the landing once for every next mode, so $M$ times without resets ([R-0286](../theory/R-0286.md)).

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
  numbers $\ell_1 = -\ell_2 = 3.0902$ of Sec. 6.2.2 give $\Delta = (1 - \Phi(\ell_1)) / k_d = 1.000$ s,
  the value ddma had assumed.
- **Tables 6.2 and 6.3** (errors E1 to E5, bounds (3.7), (3.8), (3.9), (3.11), (3.14), ten steps):

  | | E1 | E2 | E3 | E4 | E5 |
  |---|---|---|---|---|---|
  | Table 6.2, global, printed | 7095.1 | 1376.5 | 799.3 | 230.9 | 13.6 |
  | ddma | 13950 | 2753 | 1595 | 230.9 | 13.56 |
  | ddma, slope in the mean halved | 7095 | 1376 | 799.2 | 230.9 | 13.56 |
  | Table 6.2, local, printed | 1577.3 | 283.4 | 167.3 | 48.6 | 13.5 |
  | ddma | 9270 | 1647 | 972.1 | 143.2 | 13.57 |
  | ddma, halved, no neighbours along $x_3$ | 1580 | 284 | 167.6 | 48.56 | - |
  | Table 6.3, global, printed | 864.3 | 402 | 300 | 219.2 | 13.6 |
  | ddma | 1700 | 788.9 | 583.1 | 230.9 | 13.57 |
  | ddma, halved | 864.3 | 401.7 | 301 | 230.9 | 13.57 |
  | Table 6.3, local, printed | 90.3 | 42.4 | 33.5 | 24.1 | 7.8 |
  | ddma | 178 | 85.02 | 66.86 | 24.11 | 7.319 |
  | ddma, halved | 90.52 | 43.25 | 34.3 | 24.11 | 7.319 |

  E1 to E3, E5 and the local E4 are maxima found by search, so slightly too small if anything;
  E4 is (3.11), as in the source.

- **Fig. 6.6** (safety probability of the gene model): on an adaptive grid of 3240 cells the
  largest probability is 0.00207 (0.00206 by direct integration), and the level sets 0.0015,
  0.0013 and 0.0011 have the extents seen in the figure. The error bound is 28.8 and says nothing about a
  probability of 0.002; the source's own run has 15236 cells and an error of 1.94, also above 1.
- **Tables 6.4 and 6.5** (Sec. 6.2.2, the gene switches between two modes at random, 5 and 30 cells
  per side; the source counts the landing error twice, once per next mode):

  | | E1 | E2 | E3 | E4 | E5 |
  |---|---|---|---|---|---|
  | Table 6.4, global, printed | 3352 | 1420.1 | 1003.8 | 364.7 | 15.59 |
  | ddma | 6671 | 2817 | 1970 | 364.7 | 31.19 |
  | ddma, slope in the mean halved | 3352 | 1409 | 1005 | 364.7 | 31.19 |
  | Table 6.4, local, printed | 614.89 | 250.18 | 178.95 | 66.04 | 15.58 |
  | ddma | 3617 | 1462 | 1047 | 195.4 | 31.19 |
  | ddma, halved, no neighbours along $x_3$ | 614.9 | 249.6 | 179.2 | 66.02 | - |
  | Table 6.5, global, printed | 558.67 | 236.68 | 167.30 | 111.56 | 15.59 |
  | ddma, halved | 558.6 | 234.8 | 167.5 | 364.7 | 31.19 |
  | Table 6.5, local, printed | 53.67 | 28.58 | 20.69 | 20.04 | 8.36 |
  | ddma | 106.9 | 57.19 | 41.37 | 27.31 | 16.74 |
  | ddma, halved | 53.69 | 28.59 | 20.68 | 27.31 | 16.74 |

  So the same two slips as in Tables 6.2 and 6.3 explain E1 to E3 and the local E4 of Table 6.4. The
  printed E5 is half of the text's formula $2 N H$, so the factor 2 for the two modes was left out. By
  [R-0286](../theory/R-0286.md) that factor is not needed, so these printed numbers are valid bounds up to rounding in the last digit.
- **Fig. 6.7 (a), (c)** (probability of staying in the safe set for ten steps): 0.0060 to 0.0276 in the first
  mode, 0.0038 to 0.0167 in the second, over the cells of the 30 x 30 grid; the color bars run from 0.008 to 0.026 and from
  0.004 to 0.016. The largest values of a direct integration are the same to four digits.
- **Sec. 6.1**, dimension 2, error 1: 531 cells for the uniform grid on average over 30 random
  systems (121 to 1296), against about 430 in Fig. 6.1(a). The source does not say how it draws
  the matrices, and other laws give other means (thousands for normal entries), so only the order of magnitude can be compared.

## Known issues

- **E1 to E3 of Tables 6.2 and 6.3 look about half as large as they should be.** The global ones are
  matched within 0.5 % if the derivative of a Gaussian density with respect to its mean is taken as
  $(z - \mu)/(2 \sigma^2)$ times the density; the right factor is $(z - \mu)/\sigma^2$. This
  is inferred from the numbers; the authors' code was not seen. The theorems are not affected.
- **The local errors of Table 6.2 are too small.** They come out within 0.3 % when the cells above and
  below along $x_3$ are left out of the sum (E1 to E3 with the halved slope). With all cells, E4 is
  143 instead of 48.6. Again inferred from the numbers.
- **Table 6.3.** The global E4 does not depend on the grid, so 219.2 here and 230.9 in Table 6.2
  cannot both be right; ddma gets 230.9. The local E5, 7.8, is about 7 % above the largest value
  found (7.32).
- **Fig. 6.1(a), adaptive.** About 30 cells at error 1 in dimension 2 cannot be reached with
  boxes and the bound (3.7) on systems like those whose uniform grid has about 430 cells: on average at least
  100 are needed for ddma's random systems (R-0102, item 5). ddma's Alg. 3 needs 487. The source does not print its random matrices, nor
  the law they are drawn from in full, so this is a suspicion, not a proven error.

## Not reproduced

- Fig. 6.7 (b), (d): an adaptive grid of its own for each random mode (3504 cells, errors 14.47 and 5.21).
  ddma needs the same cells in all modes.
- E4 of Table 6.5: 111.56 (global) and 20.04 (local) are printed, ddma gets 364.7 and 27.31. Taken over
  the whole safe set the global number does not depend on the grid; read as the largest change inside one cell it is about 278.
  Neither gives the printed one.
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
