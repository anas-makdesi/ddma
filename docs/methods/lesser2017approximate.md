# A heated room seen through a noisy thermometer (Lesser and Oishi 2017)

**Source:** `lesser2017approximate` (IEEE TAC 62(1), pp. 81-96; read as arXiv:1410.8054v3), Secs. II to V. What ddma proves: theory register [R-0233](../theory/R-0233.md).
**Code:** {mod}`ddma.synthesis.noisy_systems` ({func}`~ddma.synthesis.noisy_systems.plan_bounds`), {func}`ddma.core.sensed_abstraction`;
reproduction `reproductions/tac2017_lesser.py`; tests `tests/test_noisy_systems.py`.

How to use it is explained in {doc}`../guides/noisy-readings`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks give the controller the exact state.

## Problem

A room should stay between 17.5 and 22 degrees for five steps. The controller switches the heater, but sees the temperature only through a thermometer with a random error. With which probability can it succeed?

$$x^+ = (1 - b)\,x + c\,q^+ + b\,x_a + v, \qquad y = x + w, \qquad b = 0.0167,\ c = 0.8,\ x_a = 6,$$

with the heater $q \in \{0, 1\}$ off or on, which is seen exactly. A command changes the heater only with some probability.

## Idea

The paper cuts temperature and readings into small cells and gives each cell one temperature. On this finite model it searches for a good controller with a method for hidden states that starts from single probabilities of the state (point-based value iteration). A second method uses sums of Gaussians instead of cells.

ddma does the first with its own search, and changes one thing: it keeps the lowest and the highest probability over the whole cell.

## Guarantee

The paper bounds the distance between its grid and the real room by an error that falls with the cell size (Thms. 1 and 2). It says itself (Sec. V) that the grid values may lie above the true ones. ddma's number is a proven lower bound for the controller that it returns.

## Reproduction

**The paper does not print** the variances of $v$ and $w$, nor how often a command works. ddma uses the variance 0.06 of the benchmark that the paper cites for the room (Abate et al. 2008, `abate2008probabilistic`), and a standard deviation of 1 for the thermometer, which hardly matters (0.5 to 2 give the same within 0.015). A command changes the heater with probability 0.1. **This number is fitted to Fig. 1(a)**; the cited benchmark has 0.8, which gives values more than 0.2 too high.

The start is normal around $\mu_0$ with variance 1, the heater is off. Fig. 1(a) was read from the picture (the red curve, cells of 0.01 degrees). ddma's row "one temperature per cell" uses cells of 0.1 degrees and their middle; the paper uses end points of the cells.

| $\mu_0$ | 17.5 | 18 | 18.5 | 19 | 19.5 | 20 | 20.5 | 21 | 21.5 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|
| paper, Fig. 1(a) | 0.247 | 0.391 | 0.546 | 0.691 | 0.811 | 0.879 | 0.882 | 0.811 | 0.668 | 0.488 |
| ddma, one temperature per cell | 0.243 | 0.389 | 0.547 | 0.697 | 0.821 | 0.889 | 0.892 | 0.820 | 0.677 | 0.489 |
| ddma, proven, 45 cells | 0.193 | 0.317 | 0.463 | 0.622 | 0.760 | 0.848 | 0.868 | 0.805 | 0.667 | 0.481 |
| ddma, proven, 450 cells | 0.238 | 0.381 | 0.539 | 0.690 | 0.815 | 0.886 | 0.890 | 0.819 | 0.676 | 0.488 |
| ddma, simulated | 0.243 | 0.386 | 0.548 | 0.698 | 0.820 | 0.891 | 0.892 | 0.822 | 0.678 | 0.489 |

The heater is switched on at first for $\mu_0$ up to 18.6; Fig. 2 shows about 18.7.

## Known issues

- Not reproduced: the method with sums of Gaussians (Figs. 1(b), 2(b)), and Tables I and II (computation times and errors).
- With the heater's delay as fitted, the controller can do little in five steps, so this example says little about the value of good readings. The guide uses a heater that obeys.
