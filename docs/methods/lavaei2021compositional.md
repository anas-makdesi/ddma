# Networks of random systems, compared part by part (Lavaei, Soudjani and Zamani)

**Source:** `lavaei2021compositional` (Nonlinear Analysis: Hybrid Systems 39, 2021), read in arXiv v1.
**Code:** {mod}`ddma.methods.lifted_network`; theory register [R-0162](../theory/R-0162.md),
[R-0100](../theory/R-0100.md), [R-0127](../theory/R-0127.md), [R-0227](../theory/R-0227.md); reproduction `reproductions/nahs2021_lavaei.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no measure yet for answers that are probabilities; that is
  core thread 5 of wave 6). The two earlier methods the source compares with are not in ddma.

## System class

A network of parts $x_i^+ = A x_i + E \varphi(F x_i) + D w_i + B u_i + G \varsigma_i$, $y_i = C x_i$, where $w_i = \sum_j H_{ij} x_j$ is what a part gets from the others. The noise is Gaussian and
independent between parts, the slopes of $\varphi$ lie between two known numbers, and the inputs are not limited.

## Idea

A finite model of the whole network is hopeless when the network is large, so every part gets its own small model. A part and its small model run on the same noise and stay close, *as long as what they hear from
their neighbours is close too*. So the errors depend on each other. With one number per part, for two parts with errors $r_1$, $r_2$:

$$
r_1 = 0.5\, r_1 + 0.2\, r_2 + 0.05, \qquad r_2 = 0.4\, r_1 + 0.5\, r_2 + 0.05 .
$$

The first number is how much of its own error a part keeps, the second what it takes over from its neighbour, the third the rounding to the centre of a cell of width 0.1. Here $r_1 = 0.206$ and $r_2 = 0.265$. If the parts pass on more than they
forget, these equations have no solution with $r_1, r_2 \ge 0$ and ddma finds no errors. A sharper bound may still confirm errors that the user gives (`radii=`).

The failure probabilities per step multiply: four parts that each fail with probability at most 0.001 fail together with at most $1 - 0.999^4 = 0.004$.

```python
import numpy as np

import ddma
from ddma import benchmarks, core
from ddma.methods.coupling_compensator import robust_bounds
from ddma.methods.lifted_network import SlopeSystem, reduce_part, relate_network

b = benchmarks.get("gmdp_network_lavaei")
part = SlopeSystem(**b.setup["part"], phi=np.sin, slope=(-1, 1))  # 3 states
cells = ddma.RectangularPartition.uniform([-3], [3], [40])
small = reduce_part(part, b.setup["P"], **b.setup["small"], cells=cells)  # 1 state, 40 cells

ring = relate_network([small] * 4, b.setup["wiring"], delta=1e-3)
ring.epsilon, ring.delta  # 0.0023, 0.0040: all four outputs together, per step

# a finite model of two of them that listen to each other, and a controller found on it
two = relate_network([small] * 2, {(0, 1): part.C, (1, 0): part.C}, delta=1e-4)
model = two.as_abstraction([[-0.5, 0.0, 0.5]] * 2, drop=1e-9)
safe = core.Box([-0.04] * 2, [0.04] * 2)
bounds = robust_bounds(model, 10, safe=safe)
bounds.at(np.zeros(6))  # at least 0.924
```

`bounds.controller` controls the real network; it remembers the cells of the small models.

The whole ring of four has 2.56 million states. Its finite model is then kept as one small table per part instead of one full table; nothing else changes:

```python
four = relate_network([small] * 4, b.setup["wiring"], delta=1e-4)
model = four.as_abstraction([[-0.5, 0.0, 0.5]] * 4)  # 768,000 numbers instead of 5e14
bounds = robust_bounds(model, 1, safe=core.Box([-0.04] * 4, [0.04] * 4))
```

## Abstraction and relation

- *Smaller model of a part:* given by a matrix $P$ (states are compared through $x_i - P \hat x_i$), optionally on a grid. The user can fix its matrices; ddma computes those not given, from the matching equations of R-0162.
- *Relation* (kind `stochastic_simulation`): $\lVert L_i (x_i - P_i \hat x_i) \rVert \le r_i$ for every part. *Interface:* the source's (9.3), one feedback per part. It needs the state of the own part and the cells of the small models only.
- *Finite network:* one state per combination of cells and one more for the outside. Small networks are written out as one full table (the two parts above have 1600 states). Larger ones are kept as one small table per part, with the same probabilities ([R-0227](../theory/R-0227.md); `form=`): this reaches about four or five parts with small models. The number of states still grows with every part, and goals then need a time limit. The relation itself costs next to nothing for many parts.

## Guarantee

From a related start, a controller found on the network of small models meets a goal over $N$ steps on the real network with at least its probability there, for the goal shrunk by $\varepsilon$, minus $1 - (1 - \delta)^N$
({func}`~ddma.methods.lifted_network.failure_probability`), or with $\delta$ subtracted only until the goal is decided ({func}`~ddma.methods.coupling_compensator.robust_bounds`).
A finite model needs a grid for every part; without grids there is the relation but no probability yet. {func}`~ddma.core.probability_bounds` is not for these finite models, because it refuses goals given as sets, and for goals given as masks it counts leaving the grid as a failure also in its upper bound.
It needs exactly known matrices, slopes within the given bounds, independent Gaussian noise and an exact measurement of the state, and holds up to rounding in double precision.

## Results in ddma

| Quantity | Source | ddma |
|---|---|---|
| ring of 4 nonlinear parts, 3 states each: radii 1.25 | hold | hold; after a step at most 0.641 |
| smallest radius found, cells of width 0.1 | | 0.064 (0.045 with ddma's feedback) |
| output error of the network | 6 | 0.0433 at radius 1.25; 0.0022 at the smallest radius |
| $\delta$, and failure within 10 steps | 0.003, 0.04 | 0.003994, 0.0431 |
| ring of 4 linear parts, 5 states each: radii 5 | hold | hold; after a step at most 0.708 |
| smallest radius found | | 0.360 (0.341 with ddma's feedback) |
| output error of the network | 20 | 1.12 at radius 5; 0.080 at the smallest radius |
| $\delta$, and failure within 5 steps | 0.005, 0.03 | 0.003994, 0.0237 |
| ring of 2 nonlinear parts, both outputs within 0.04 for 10 steps | | at least 0.924, simulated 0.95 |
| the whole ring of 4 nonlinear parts (12 states), all four outputs within 0.04 for 10 steps | | at least 0.768, at most 0.945 |

The errors of the source are much larger because it takes the radius of the states as the bound for the outputs, which are 0.01 or 0.05 times a sum of states.

**Errors in the source** (details in R-0162): the printed proof of the radii uses one multiplier for all terms, and no multiplier satisfies it; the radii hold all the same. The printed output matrix 0.0371 of the first smaller model should be 0.0153. The printed $\delta = 0.003$ and
"at least 96 %" are rounded the wrong way: 0.003994 and 95.7 %.

## Differences from the source

- The error a part gets from each neighbour is a term of its own, in place of one ball for the whole signal [elementary] (R-0162, item 3).
- The radii of all parts are found together, not chosen [elementary] (item 5).
- The error of the network is $(\sum_i \varepsilon_i^2)^{1/2}$ in place of $\sum_i \varepsilon_i$ [elementary] (item 2).
- The finite network is computed from one table per part (R-0227); the source does not say how it computes on the network.
- The outside of the grids is a state of the finite model [elementary] (item 6).
- Several nonlinear terms per part, which the source mentions (Remark 5.3), with any bounds on the slopes.

Not reproduced (`docs/REPRODUCTION.md`): the numbers 87.94, 0.0117 and 0.8911 of the two earlier methods in Sec. 6.1 (printed as percentages; they add up only as $0.8794 + 0.0117 = 0.8911$, that is 89.11 %). The journal version was not at hand.

## Later work

`schoen2023verifying` uses the same composition for parts with unknown parameters and noise that is not Gaussian. Composition for relations without a failure probability is in {doc}`zamani2018compositional`.
