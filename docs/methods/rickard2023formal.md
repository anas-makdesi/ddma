# Rickard et al. 2023: systems whose mode jumps at random

**Source:** `rickard2023formal` (QEST 2023; read as the preprint arXiv:2212.00679v5). **Code:**
{mod}`ddma.methods.jump_abstraction`; tests `tests/test_jump_abstraction.py`; reproduction
`reproductions/qest2023_rickard.py`. **Theory:** [R-0135](../theory/R-0135.md) on top of
[R-0101](../theory/R-0101.md) and [R-0096](../theory/R-0096.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

A state $(z, x)$ with a mode $z$ and a continuous part $x$. In mode $z$

$$x^+ = A_z x + B_z u + q_z + \varsigma_z, \qquad z^+ \sim t(\cdot \mid z, b).$$

The controller sees $z$ and $x$, and picks $u$ in a box and a switching action $b$. The noise law of each mode is known from
samples only (or exactly). The jump probabilities are known exactly, up to intervals, or not at all. $x^+$ and $z^+$ are
independent. ddma also allows modes with any other dynamics for which it has an abstraction of random systems.

## Idea

Build a finite model for each mode, as in [Badings et al. 2023](badings2023robust.md): an abstract input means "steer to the
target point $d$". Then put the models together. The next pair of mode and cell is a jump times a landing.

When nothing is known about the jumps, the source drops the mode from the finite model and asks for bounds that hold for all modes
at once. ddma offers this model too, but keeping the mode and allowing every jump never gives a lower guarantee.

```python
import numpy as np
from ddma import core
from ddma.core.system.noise import SampledNoise
from ddma.methods.jump_abstraction import JumpSystem, jump_target_abstraction

rng = np.random.default_rng(0)
X, U = core.Box([-5], [5]), core.Box([-2], [2])
modes = [
    core.StochasticSystem.from_nominal(
        core.LinearSystem([[1.0]], [[1.0]], X, U), SampledNoise(rng.normal(0, std, (2000, 1)))
    )
    for std in (0.2, 1.0)
]
jumps = core.IntervalTransitions.from_dense(  # mode, action, next mode
    [[[0.85, 0.05]], [[0.2, 0.6]]], [[[0.95, 0.15]], [[0.4, 0.8]]]
)
system = JumpSystem(modes, jumps, modes=["calm", "windy"])
grid = core.finite_model.rectangular.RectangularPartition.uniform([-5], [5], [10])
a = jump_target_abstraction(system, grid, alpha=0.05, pilot=500)
w = a.relation.witness
goal, inside = w.lift(np.arange(10) == 5), w.lift(np.ones(10, bool))
bounds = core.probability_bounds(a, 5, target=goal, avoid=~inside)
bounds.at(system.state("calm", [-3.5])), bounds.at(system.state("windy", [-3.5]))
```

## Guarantee

With confidence $1 - \alpha$ over the samples, the controller found reaches its goal with at least the lower probability, whatever the
jump probabilities are within the given intervals, also if they change over time.

## What ddma changes or found

1. **A sharper product.** The source multiplies the intervals of jump and landing. This forgets that both are independent. ddma
   keeps them apart (`product="factored"`, default), an idea published by Mathiesen et al. 2025 (`mathiesen2025scalable`) for the
   coordinates of the state. In the source's example with jump probabilities between 0.4 and 0.6 the average guarantee rises from 0.76
   to 0.89.
2. **Unknown jumps.** Keeping the mode (with the sharper product) never gives a lower guarantee than the source's model. In its example the average rises from 0.25 to 0.34.
3. **A formula with two parts.** The source finds one controller for each part and chooses one when the system runs. Then only
   that part is guaranteed. Example: with input 1 the system goes to $a$, with input 2 to $b$. Both "reach $a$ next" and "reach $b$ next"
   have a controller, but no controller does both. In the source's example each part has a controller in 64 % and 69 % of the
   initial states (for the two initial modes), and one controller for both was found in 59 % and 62 %. It comes from a simple rule, so a
   better one may cover more.
4. **The drone.** The source takes two time steps as one and keeps the mode fixed in between, although the wind can change after each step. The
   guarantee is then not justified. In a small example with the drone's numbers the model promises 0.999 and the true
   probability is about 0.92.
5. **More inputs than states.** The source's controller uses the pseudo-inverse, which can ask for an input outside $U$ although another input would do. ddma does not
   enable such a target point.
6. **Cells without samples.** The paper does not say how it treats them. The rows "source" below assume the probability 0, the rule of
   Badings et al. 2023, which has no confidence (R-0101).

## Results

**Two rooms**, both temperatures between 22 and 23 degrees within 32 steps, never below 20 or above 25. Average guarantee over 1,600 cells
and both modes. The paper does not print the number of samples, the confidence, one constant, or how often a switching action fails.
ddma uses 6,400 samples, because Fig. 5 fits then, and success with probability 0.9. So the agreement is a fit.

| what is known about the jumps | model | guarantee | printed | confidence |
|---|---|---|---|---|
| nothing | source, without the mode (Fig. 5) | 0.247 | 0.259 | none |
| nothing | samples as in "source", with the mode, sharper product | 0.338 | | none |
| nothing | ddma | 0.302 | | 95 % |
| steered, success 0.9 | source (Fig. 7) | 0.934 | 0.932 | none |
| steered, success in $[0.8, 0.9]$ | source | 0.901 | | none |
| same | samples as in "source", sharper product | 0.931 | | none |
| same | ddma | 0.852 | | 95 % |
| not steered, $[0.4, 0.6]$ | source (Fig. 9) | 0.758 | 0.885 | none |
| same | samples as in "source", sharper product | 0.885 | 0.885 | none |

Printed values are averages of the colours of the figures. For success 0.9 exactly both products give 0.934. The model
without the mode has 19 times fewer transitions than the product (printed: about 18).

**General formula (17)**, share of the initial states for the two initial modes:

| | fan in room 1 | fan in room 2 |
|---|---|---|
| white in Fig. 8 | 0.656 | 0.698 |
| one controller for each part | 0.639 | 0.688 |
| one controller for both | 0.591 | 0.623 |

The first two rows agree in 98 % and 96 % of the cells, if the lower limit of 21 degrees is for room 2, as the axis
labels of Fig. 8 say. The text and the labels of Fig. 6 say room 1.

**Drone**: 51,030 states, as printed. Transitions in millions, without the goal and the obstacles, which are not printed:

| samples | noise at both steps | one noise for the pair | printed |
|---|---|---|---|
| 100 | 79.6 | 106.4 | 92.7 |
| 200 | 136.7 | 198.1 | 154 |

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

The factored model stores only the rows of the single modes. A step of the solver costs $M$ means per pair of a state and a target
point, whatever the number of switching actions is. The rooms take about 10 s per model.
