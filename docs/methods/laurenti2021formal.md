# Laurenti et al. 2021: random systems that must stay safe at all times

**Source:** `laurenti2021formal` (IEEE TAC 66(1), 2021; read in the authors' copy). **Code:**
{mod}`ddma.methods.switched_diffusion`; tests `tests/test_switched_diffusion.py`; reproduction
`reproductions/tac2021_laurenti.py`. **Theory:** [R-0143](../theory/R-0143.md) on top of
[R-0096](../theory/R-0096.md) and [R-0090](../theory/R-0090.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no task yet whose answer is a probability).

## System class

Linear systems with random noise in continuous time and several modes,

$$dx = (F_a x + c_a)\,dt + G_a\,dw .$$

Every $\Delta t$ the controller sees $x$ and picks the mode $a$. The noise must reach every direction within one period. The safe
set $X$ is a box or a bounded polytope.

## What it answers

With which probability does $x(t)$ stay in $X$ at **all** times up to $\tau$, and which modes should be picked for that? The other methods for random
systems in ddma speak about the instants $k \Delta t$ only.

*Example.* A random path $dx = dw$ starts at 0.9 and is at 0.9 again after 0.1 time units. Between the two instants it has crossed 1 with
probability $e^{-2 \cdot 0.1 \cdot 0.1 / 0.1} = 0.82$. A model that looks only at the instants does not see this.

## Idea

Cut $X$ into cells. For a start cell and an end cell multiply two probabilities, each bounded from below and above: that the system lands in the end cell, and
that it does not leave $X$ on the way, given where it starts and ends. Every exit goes to a state "unsafe". The result is a finite model with intervals
of probabilities, which ddma's solvers for such models can use.

Each mode has its own grid, in coordinates in which the noise of that mode acts independently on each axis.

```python
import numpy as np
from ddma import core
from ddma.methods.switched_diffusion import (
    SampledSwitchedDiffusion,
    all_time_safety,
    diffusion_abstraction,
    whitened_grids,
)


def mode(F):
    plane = core.Box([-np.inf] * 2, [np.inf] * 2)
    return core.LinearJumpDiffusion(
        A=F, G=np.eye(2), state_space=plane, input_space=core.Box([], [])
    )


modes = [mode([[-1.0, 0.0], [0.0, -0.5]]), mode([[-0.5, 0.1], [0.0, -1.0]])]
system = SampledSwitchedDiffusion(modes, core.Box([-8, -8], [8, 8]), period=0.1)
model = diffusion_abstraction(system, whitened_grids(system, 0.5, min_width=0.1))
bounds = all_time_safety(model, 1.0)
bounds.at([6.0, 6.0])  # lower and upper bound on the probability
bounds.controller.choose(bounds.start([6.0, 6.0]), 0)  # the first mode to pick
```

## Guarantee

The controller found keeps $x(t)$ in $X$ for all $t \in [0, \tau]$ with at least the lower probability. No controller that picks modes at the instants
$k \Delta t$ does better than the upper one.

## What ddma changes or found

1. **The bound for the way between two instants.** The source allows setting a constant to 0 for simple systems. The bound is then wrong: a path that starts
   on the border of $X$ leaves it at once, but the formula promises a probability of staying of 0.9999. A step in the
   proof also fails, which matters only for extreme systems. ddma uses another bound, put together from published theorems: it compares the distance to each face with a Brownian motion.
2. **The printed numbers.** Of the readings tried, they fit best if a root in the definition of another constant is left out (the averages, not the smallest upper bounds). With this value the "lower bound" is
   above the true probability in some cells, by up to 0.006 in Case Study 1 and 0.020 in a system with one state. The paper does not say what was
   computed, so this is an inference.
3. **Times between the instants.** For the upper bound the number of steps must be rounded down, not up.
4. **Cells across the border** stand for their part in $X$, so no state of $X$ is left out of the model. (The source says that its own upper bound can be too small there.)

## Results

Average gap between the bounds over all cells, for $\tau = 1$ and $X = [-8, 8]^2$:

| | printed | printed formula, rebuilt | same with the root | ddma |
|---|---|---|---|---|
| Case Study 1 (one mode), average | 0.35 | 0.35 | 0.59 | 0.24 |
| Case Study 1, median | 0.08 | 0.08 | 0.82 | 0.03 |
| Case Study 3 (two modes), average on the first grid | 0.28 | 0.26 | | 0.14 |
| Case Study 3, median on the first grid | 0.01 | 0.002 | | 0.000 |
| lower bounds guaranteed | | no | no (constant set to 0) | yes |

Case Study 2 (Fig. 3a) varies the cell width and the period:

| cells | | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 |
|---|---|---|---|---|---|---|
| 0.20 | figure | 0.23 | 0.21 | 0.23 | 0.26 | 0.29 |
| | printed formula, rebuilt | 0.22 | 0.21 | 0.24 | 0.26 | 0.29 |
| | ddma | 0.17 | 0.12 | 0.13 | 0.13 | 0.13 |
| 0.40 | figure | 0.53 | 0.32 | 0.33 | 0.36 | 0.39 |
| | printed formula, rebuilt | 0.53 | 0.30 | 0.29 | 0.32 | 0.34 |
| | ddma | 0.47 | 0.19 | 0.16 | 0.15 | 0.15 |
| 0.64 | figure | 0.92 | 0.47 | 0.42 | 0.43 | 0.47 |
| | printed formula, rebuilt | 0.91 | 0.44 | 0.37 | 0.37 | 0.41 |
| | ddma | 0.87 | 0.32 | 0.23 | 0.20 | 0.20 |

The columns are periods. The figure was read by eye, to about 0.01. All 25 values fit to within 0.06.

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

Case Study 1 takes about 1 s for model and solution (printed: 175 s on another computer), Case Study 3 about 10 s. The number of cells grows
exponentially with the number of states. The time for one row grows with the number of cells within 8 standard deviations.
