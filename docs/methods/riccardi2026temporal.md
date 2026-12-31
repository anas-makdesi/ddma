# Sets of inputs with a proven probability, the best one picked online (Riccardi, Badings, Laurenti, Abate and De Schutter 2026)

**Source:** `riccardi2026temporal` (Riccardi, Badings, Laurenti, Abate and De Schutter, "Temporal Logic Control of Nonlinear
Stochastic Systems with Online Performance Optimization", preprint), read in arXiv 2604.01372v2 on 2026-12-23. Theory
register: [R-0140](../theory/R-0140.md).
**Code:** {mod}`ddma.methods.verified_input_sets`
({func}`~ddma.methods.verified_input_sets.reach_avoid_sets`,
{func}`~ddma.methods.verified_input_sets.largest_radius`,
{class}`~ddma.methods.verified_input_sets.PredictiveSelector`); reproduction
`reproductions/arxiv2026_riccardi.py`; tests `tests/test_verified_input_sets.py`.

Wave 9 of the abstraction-methods plan, catalogue #207, roadmap M4.27.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## What it answers

A random system has to reach a target and avoid obstacles with a high probability, and should also use little energy or arrive fast.
A finite model gives a controller with a proven probability, but it fixes one input per cell and leaves nothing to improve.

**The idea.** Prove the probability for a small *box* of inputs per cell. Online, any input of the box may be applied, so a second goal can be
pursued while the system runs, for example by predicting a few steps ahead. The proven probability does not depend on how well this is done.

*Example.* $x^+ = x + u + \varsigma$, $\varsigma$ Gaussian with standard deviation 0.1, the cell $[2, 3]$ and the box $u \in [-1.2, -0.8]$. The next state without
noise lies in $[0.8, 2.2]$. The probability to land in $[0, 3]$ is at least $1 - 6 \cdot 10^{-16}$ for every state of the cell and every input of the box. An
online rule may pick $-0.8$ to save effort or $-1.2$ to hurry.

```python
import numpy as np
from ddma import core
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.verified_input_sets import (
    InputBoxes,
    PredictiveSelector,
    nearest_target_center,
    quadratic_cost,
    reach_avoid_sets,
)

X, U = core.Box([-6.0], [6.0]), core.Box([-1.5], [1.5])
system = core.StochasticSystem.from_nominal(
    core.DiscreteTimeSystem(lambda x, u, w=None: x + u, X, U),
    core.GaussianNoise(std=[0.1]),
    nominal_box=lambda xl, xh, ul, uh: (xl + ul, xh + uh),
)
grid = RectangularPartition.uniform(X.lo, X.hi, (24,))
boxes = InputBoxes.grid(U, 13, radius=0.2)
sets = reach_avoid_sets(system, grid, boxes, target=core.Box([-1.0], [1.0]))
sets.at([4.2]), sets.input_set([4.2])  # the proven probability and the allowed inputs

pick = PredictiveSelector(
    sets,
    lambda x, u: x + u,
    quadratic_cost([[1.0]], [[1.0]]),
    nearest_target_center(sets),
    horizon=3,
)
pick.choose([4.2])  # an input of the box
run = pick.run([4.2], np.random.default_rng(0).normal(size=(50, 1)) * 0.1)
run.cost, run.reached
```

{func}`~ddma.methods.verified_input_sets.largest_radius` finds the largest boxes that keep a probability you ask for.

**With the solvers of the core.** {class}`~ddma.methods.verified_input_sets.InputBoxes` can also be given to
{func}`ddma.core.interval_abstraction` in place of the inputs. The result carries the relation, works for every goal of
{func}`ddma.core.probability_bounds` and the automaton solvers, and its controller may use any input of the box. `reach_avoid_sets` gives the same numbers for
reach-avoid without a time limit, handles much larger grids (50,400 cells for the mountain car) and coordinates that close on themselves.

## What differs from the source

| Source | ddma |
|---|---|
| robust value iteration in the model checker Storm | a first choice of boxes by value iteration, then evaluated without a time limit and improved; a small change per step is not taken as a sign of being done (R-0140, item 4) |
| online: a mixed-integer quadratic program on a piecewise affine approximation of the system, commercial solver | a grid of plans, refined around the best one, on the system itself; the best plan may be missed |
| all transitions kept | landings beyond a probability of $10^{-12}$ per axis are counted as lost (R-0140, item 3) |
| radius chosen by eye at the "elbow" of a curve | halving for a wanted probability (R-0140, item 2) |
| goals of temporal logic through an automaton, in principle | reach-avoid here, as in all experiments of the source; other goals through the core |

## Reproduction

The probability is the proven one at the start, the cost is the mean of 100 runs, "centre" the controller that applies the centre of each box. Paper in brackets.

| System | radius $\epsilon$ | probability | cost, online choice with 3 steps | cost, centre |
|---|---|---|---|---|
| Double integrator | 0 | 1.00000 (0.999) | | 142.1 (141.2) |
| | 0.1 | 1.00000 (0.992) | 138.1 (137.4) | 142.1 |
| | 0.3 | 0.99998 (0.892) | 137.4 (137.6) | 140.4 |
| | 0.5 | 0.96180 (0.898) | 125.8 (126.6) | 139.6 |
| Dubins car | (0, 0) | 1.00000 (0.997) | | 1734.1 (1770.7) |
| | (0.1, 0.2) | 0.99996 (0.995) | 1685.8 (1743.5) | 1817.4 |
| | (0.15, 0.3) | 0.99989 (0.992) | 1689.4 (1729.7) | 1833.0 |
| | (0.2, 0.4) | 0 (0.121) | no guarantee, not run (1909.2) | |
| Mountain car | 0 | 1.00000 (0.991) | | 89.0 (192.8) |
| | 0.1 | 1.00000 (0.987) | 86.1 (91.0) | 90.5 |
| | 0.15 | 1.00000 (0.964) | 99.9 (91.8) | 95.8 |
| | 0.2 | 1.00000 (0.744) | 121.9 (92.4) | 125.4 |

- **Double integrator:** all costs within 5 % of the printed ones, for predictions of 3 and 5 steps, most within 2 %. Picking the input online saves 10 % with the
  largest boxes and 3 % with the smallest. The cost also depends on which of many equally safe boxes the solver takes: an earlier version of ddma's solver
  had the same probabilities and 143.9 in place of 138.1 for $\epsilon = 0.1$.
- **Dubins car:** the probability falls sharply behind the same box size as in Fig. 3, $\epsilon_1 \epsilon_2 = 0.045$ (the source calls this product the area), but not in the same way. At 0.051, 0.058,
  0.065 and 0.08 the figure shows about 0.92, 0.90, 0.74 and 0.12, ddma finds 0. So the settings are not all the same as the source's.
- **Mountain car:** no drop to 0.744 in ddma, and the costs do not follow the table. The printed cost of single inputs (192.8) is twice ddma's (89.0), while the printed costs
  with boxes are close to ddma's for the smallest box. In ddma the cost grows with the box size, as the controller that proves the most drives in another way.

## Known issues

- **The printed probabilities are lower than the best ones of the model. Important.** With the settings above ddma proves more in every row but one, for example 0.99998 in place of 0.892.
  The printed row also rises from 0.892 to 0.898 when the boxes grow, which the best value cannot do (R-0140, item 2). For the Dubins car with large boxes the printed numbers are higher than ddma's best (see above). The cause is
  not known. Giving "leaving the grid" at least the probability $10^{-4}$ gives 0.9987 and 0.9921 for the first two rows, close to the printed 0.999 and 0.992, but 0.001 and 0 for the others.
- **Settings read from the figures.** Text and figures do not agree: the grid of the double integrator, $\cos(p)$ in place of $\cos(3p)$ in the mountain car, and
  variances used as standard deviations (double integrator and mountain car, not the Dubins car). See R-0140, item 6. The authors' code could not be opened from here, so these readings are inferred.
- **Thm. 1** is stated for every event, which is too general; it holds for reach-avoid without a time limit, the only goal the source treats (R-0140, item 6).
- **Ties.** Many boxes prove nearly the same probability, and the cost depends on which one the solver takes. The source does not say how it breaks ties. ddma
  takes the first box whose value is within a relative $10^{-8}$ of the best, so that rounding, which differs between processors, does not choose.
- **The prediction has no noise,** and it does not see the probability. A plan that looks cheap can lead through cells with a low bound. The bound at the *start* holds all the same.

## Not reproduced

- The printed probabilities of Table 1 (above), and the drop of the mountain car's probability from 0.987 to 0.744.
- The costs of the mountain car and the Dubins car in Table 1, and the cost curve of Fig. 3.
- Run times (the source's table of abstraction and solver times) and the optimiser with mixed-integer programs, which needs a commercial solver.
