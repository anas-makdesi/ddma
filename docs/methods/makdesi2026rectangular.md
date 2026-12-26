# Grid lines where they help most (Makdesi and Zamani 2026)

**Source:** `makdesi2026rectangular` (A. Makdesi and M. Zamani, *Rectangular Partitioning
Optimization for Data-Driven Abstractions of Monotone Systems*, IEEE CCTA 2026, pp. 719-724;
read in full on 2026-12-25). **Code:** {mod}`ddma.methods.partition_optimization`
({func}`~ddma.methods.partition_optimization.optimize_partition`,
{func}`~ddma.methods.partition_optimization.optimal_cuts`,
{func}`~ddma.methods.partition_optimization.partition_volume`); comparison methods
`ddma.optimized_partition.map` (task `model`) and `ddma.optimized_partition.symbolic` (task
`invariant_set`); reproduction `reproductions/ccta2026_makdesi.py`; tests
`tests/test_partition_optimization.py`; theory page [R-0210](../theory/R-0210.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.optimized_partition.map`, `ddma.optimized_partition.symbolic`).

## Problem

For data of a monotone map and a fixed grid, the tightest interval model
$\sigma(q) = [\underline S_m(\inf D_q), \overline S_m(\sup D_q)]$ is known (TAC 2024, Thm. 2,
{class}`ddma.PartitionedSimulatingMap`). Equal cells waste lines where the map is flat and lack
them where it is steep. For given numbers of cells $M_1, \dots, M_n$, choose the lines that make
the volume of the model small (Problem 1, eq. (8)):

$$
\min \sum_{q} \operatorname{Vol}(D_q)\,\operatorname{Vol}(\sigma(q)).
$$

## Method

- **Where to look** (Prop. 2): lines through data coordinates are enough.
- **One coordinate** (Sec. IV): a dynamic programme over the sorted data coordinates finds the
  best cuts. The best last cut never moves to the left as the interval grows (Lemma 1), so each row
  can be computed by divide and conquer (Algorithm 1): $O(M K \log K)$ costs instead of
  $O(M K^2)$ for $K$ points, with the same result.
- **Several coordinates** (Sec. V): fix the lines of all coordinates but one, add up the bounds
  over the "tubes" along that coordinate (eq. (17)), and solve the problem in one coordinate.
  Repeat over the coordinates until nothing improves (Algorithm 2). The volume never grows. The
  result depends on the start and need not be the best grid.

```python
from ddma import PartitionedSimulatingMap
from ddma.methods.partition_optimization import optimize_partition

best = optimize_partition(Z, R, cells=15, lo=0, hi=1, w_lo=-0.02, w_hi=0.02)
model = PartitionedSimulatingMap.from_data(Z, R, best.partition, -0.02, 0.02)
```

## In ddma, beyond the source

- **Several outputs.** The step to one coordinate needs one output (see
  [R-0210](../theory/R-0210.md)). For several, ddma minimises the weighted sum of the side
  lengths instead of the volume of the output box.
- **Signs.** Each output may increase, decrease or not depend on a coordinate.
- **Cells without data on one side.** Their bounds are infinite, and (8) is then infinite for
  every grid. This happens in the paper's Examples 1 (two coordinates) and 2. While choosing the
  lines, ddma cuts the bounds to the range of the data widened by the disturbance
  (`value_range`), as the script behind the paper does. The fitted model keeps its true bounds.
- **Large data sets.** `max_points` tries only so many data coordinates as cuts; the bounds still
  use all data. The tubes are swept with a running bound per tube that is only touched when it
  drops: ten coordinates, $10^5$ points and 11,664 cells take about 5 s for five rounds.
- **Restarts** from random lines, for a better end point.

## Guarantee

None new, and none lost: the model on any grid is a simulating map
([R-0024](../theory/R-0024.md)), so abstractions and controllers built on it keep their
guarantees. The volume is a measure of how much the model leaves open. A smaller volume does not
imply a larger winning set (Sec. VI of the source says so too); see the comparison.

## Complexity

Sec. V-B: $O(nK\log K + T\sum_d (K \prod_{j \ne d} M_j + M_d K \log K))$ for $T$ rounds, which
is also the worst case of ddma's sweep.

## Reproduction (`reproductions/ccta2026_makdesi.py`, about 15 s)

- **Fig. 1:** the two programmes agree within $10^{-9}$ for all sizes. At 2000 points divide and
  conquer computes 192,434 costs instead of 17.9 million.
- **Figs. 2 and 3:** redrawn. The optimised volumes agree with those behind the figures in all
  four digits, the uniform ones within 0.0004. The volume is 10 to 15 % below that of equal
  cells (15 x 15 cells: 0.1896 against 0.2235).
- **Table I, cost column: not reproduced.** The volume (8) of the optimised grids is larger than
  printed:

  | cells | equal numbers of points per cell | optimised | printed |
  |---|---|---|---|
  | 128 | 1.0490 | 1.0490 | 0.8283 |
  | 1,024 | 1.0483 | 1.0395 | 0.8280 |
  | 11,664 | 1.0449 | 1.0189 | 0.7973 |

  A model that knows nothing but the range of the data has volume 1.0490. So in ten coordinates
  this grid of 128 cells learns nothing beyond that range from these $10^5$ points, and 11,664
  cells gain 2.9 %. (With 128 cells three coordinates are not divided, so every cell reaches the
  largest data coordinate in all three, and no single point does: every upper bound is infinite
  before the cut to the range, and every lower bound for the same reason.) The two ways to compute (8) in ddma agree with each other and with a
  cell-by-cell evaluation of the definition in the tests.
- **Example 3 (cruise control): not regenerated**, see
  [Not yet reproduced](../guides/reproduction.md). The comparison below gives other control
  examples.

## Comparison

Same data, same number of cells, equal cells against optimised lines. Share of the safe set that
the controller wins (`invariant_set`, quick preset, 20 cells per axis), seeds 0 to 4, no
violation in any run:

| benchmark | `ddma.symbolic.monotone` | `ddma.optimized_partition.symbolic` |
|---|---|---|
| `thermal_two_zone` | .783 .785 .787 .791 .793 | .939 .956 .954 .959 .948 |
| `dc_motor_lavaei` | .808 .809 .807 .814 .813 | .945 .944 .933 .934 .955 |
| `vehicle_ct_saoud` | .470 .518 .526 .571 .569 | .640 .636 .625 .644 .612 |
| `acc2d_l4dc` (cruise control) | .335 .510 .513 .000 .555 | .570 .726 .647 .720 .533 |
| `dc_motor_pola`, `jet_engine_lavaei`, `rooms3_swikir` (seed 0) | 0 | 0 |

The optimised lines win more in 19 of the 20 runs of the first four rows, and less in one
(`acc2d_l4dc`, seed 4: 0.533 against 0.555). On the map `scalar_map_tac` the precision measure
$\mu$ falls from 10.19 to 9.31.

```
python -m ddma.comparison --seeds 5 --benchmarks thermal_two_zone dc_motor_lavaei vehicle_ct_saoud acc2d_l4dc --methods ddma.symbolic.monotone ddma.optimized_partition.symbolic
```

## Known issues in the source

- **Table I, cost column.** The printed costs are below what eq. (8) gives for the data of the
  authors' script (seed 42; the paper prints no seed), see above. Figs. 1 to 3, the method and its proofs are not affected.
- **Finite cost.** The paper assumes that a grid of finite cost exists, which fails in Examples 1
  (two coordinates) and 2; the cut to the range of the data is not mentioned.
- **Several outputs** and **the proof of Prop. 2**: see [R-0210](../theory/R-0210.md).
