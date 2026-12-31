# Coppola et al. 2024: inputs that aim at several target points

**Source:** `coppola2024bundled` (IEEE L-CSS 8, 2024; read as the preprint arXiv:2404.08344v1, "Data-driven Interval
MDP for Robust Control Synthesis"). **Code:** {mod}`ddma.methods.target_bundle_abstraction`; tests
`tests/test_target_bundle_abstraction.py`; reproduction `reproductions/lcss2024_coppola.py`. **Theory:**
[R-0134](../theory/R-0134.md) on top of [R-0101](../theory/R-0101.md) and [R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

As for [Badings et al. 2023](badings2023robust.md): $x^+ = A x + B u + q_0 + \varsigma$ with $u$ in a box, $B$ of
full row rank, and random noise with an unknown law of which $N$ samples are given (or a known law). The source
allows any known dynamics $f(x, u)$. ddma has the linear case only.

## Idea

In Badings et al. an abstract input means "steer the noise-free successor to the target point $d_a$", and it needs to be
possible from every state of a cell. If the input set is small or the grid does not fit the dynamics, no cell may have
such an input. Here an abstract input stands for a *bundle* of target points, such as the centres of two adjacent cells. It is
enabled if every state of the cell can reach *one* of them. The controller uses the first point of the list that can be
reached. The finite model does not know which one that is, so it lets an adversary pick among the rows of
probabilities of the bundle.

```python
import numpy as np
from ddma import core
from ddma.core.system.noise import SampledNoise
from ddma.methods.target_bundle_abstraction import target_bundle_abstraction

rng = np.random.default_rng(0)
nominal = core.LinearSystem([[1.0]], [[-1.0]], core.Box([-5], [5]), core.Box([0], [1]))
system = core.StochasticSystem.from_nominal(nominal, SampledNoise(rng.normal(0, 0.2, (2000, 1))))
X = core.finite_model.rectangular.RectangularPartition.uniform([-5], [5], [10])
a = target_bundle_abstraction(system, X, alpha=0.05, pilot=500)  # pairs of adjacent cells
goal = np.arange(11) < 5  # the cells below 0; the last entry is the outside
core.probability_bounds(a, 10, target=goal, avoid=np.arange(11) == 10).at([2.5])
```

## Guarantee

With confidence $1 - \alpha$ over the samples, the controller found reaches its goal with at least the lower probability. No
controller that follows the same rule with the given bundles does better than the upper one.

## What ddma changes or found

1. **One row at a time.** The source merges the rows of a bundle into one interval per next state, and names a better
   algorithm as future work. ddma keeps the rows (`combine="rows"`), which costs no more time and is never worse. In the
   source's first example the average guarantee rises from 0.35 to 0.40.
2. **Bundles cost no confidence.** The source's failure probability grows with the number of cells times bundles times
   members. The intervals belong to the target points, so the number of bundles does not matter.
3. **Single target points on the edges do better in the paper's own example.** It shows a grid on which no cell centre is a
   possible target. The middle of the edge between two cells is one, and it gives 0.59 on average, against 0.40 with bundles.
   So try other target points (`targets`) before bundles.
4. **On grids where single targets work, pairs add nothing here.** For the double integrator with 18 x 18 cells and
   more, the average guarantees with and without pairs agree to three decimals. The advantage printed in Table I may partly be an
   effect of the code, if it raises all lower bounds to at least $10^{-4}$ as the code it is based on does (a guess; R-0134).
5. **Cells without samples** get the probability 0 in the paper's experiments, which the samples do not justify (R-0101).
   ddma uses `pilot` instead.
6. The confidence values printed in Table I do not follow from the formula of Thm. 2 (R-0134, item 5).

## Results

**Example 1 (Fig. 6)**, reach the lowest row of 50 x 50 cells within 50 steps. Average over all cells and the guarantee at
four of them. The printed values are read from the colours of the figure.

| model | average | (0.5, -15.5) | (0.5, -5.5) | (15.5, 4.5) | (-15.5, -15.5) | confidence |
|---|---|---|---|---|---|---|
| paper | 0.344 | 0.84 | 0.69 | 0.76 | 0.24 | none, printed 88 % |
| source's model rebuilt | 0.341 | 0.839 | 0.682 | 0.756 | 0.230 | none |
| ddma, hull | 0.353 | 0.841 | 0.725 | 0.774 | 0.267 | 95 % |
| ddma | 0.395 | 0.867 | 0.816 | 0.827 | 0.430 | 95 % |
| single targets on edges | 0.591 | 0.862 | 0.840 | 0.819 | 0.851 | 95 % |
| ddma, law known | 0.441 | 0.902 | 0.889 | 0.901 | 0.533 | 100 % |
| single targets on edges, law known | 0.666 | 0.902 | 0.902 | 0.902 | 0.898 | 100 % |

The model has 46,945 transitions (printed 42,391).

**Table I**, double integrator, reach $[-2, 2]^2$ within 5 steps. "STP" is the model with single targets, "MTP" that with pairs of
adjacent cells, both as in the source. Printed values in brackets.

| grid | transitions STP | transitions MTP | states with a guarantee above 0, STP | same, MTP | same, MTP, bounds raised to $10^{-4}$ |
|---|---|---|---|---|---|
| 11 x 11 | 0 (none) | 2,240 (1,907) | 7.4 % (none) | 57.9 % (61.9 %) | 63.6 % |
| 15 x 15 | 0 (none) | 5,462 (5,592) | 4.0 % (none) | 54.2 % (62.2 %) | 62.2 % |
| 18 x 18 | 6,339 (6,423) | 22,871 (26,511) | 54.3 % (54.3 %) | 54.3 % (66.0 %) | 60.5 % |
| 20 x 20 | 15,550 (13,155) | 55,256 (52,580) | 64.5 % (62.5 %) | 64.5 % (68.5 %) | 66.8 % |
| 22 x 22 | 23,869 (22,422) | 83,587 (90,896) | 62.8 % (61.1 %) | 62.8 % (66.9 %) | 65.5 % |

The 7.4 % and 4.0 % are the goal cells themselves. The numbers of transitions depend on the noise draw and on the rounding in the authors'
code. The share of states on the coarse grids also does: 57.9, 46.3 and 53.7 % for three draws on 11 x 11, and 63.6, 62.0 and
63.6 % with raised bounds.

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

The rows are those of the model with single targets. The test of all cells against all bundles takes 0.3 s for 2,500 cells
and 2,450 pairs. Bundles of three or more points need linear programs and are much slower.
