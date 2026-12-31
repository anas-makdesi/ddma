# Ait Si, Girard, Saoud 2026: how much extra disturbance a grid controller tolerates

**Source:** `aitsi2026specification` (arXiv:2606.28143v1, preprint). It extends `aitsi2025symbolic` (European Journal of Control,
2025). **Code:** {mod}`ddma.methods.robustness_margins`; tests
`tests/test_robustness_margins.py`; reproduction `reproductions/arxiv2026_aitsi.py`. **Theory:** [R-0148](../theory/R-0148.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method makes no abstraction or controller of its own. It grades a finished controller of any grid abstraction.

## What it answers

A controller was made on a grid, for disturbances of a known size. The real disturbance turns out larger. Does the controller still work?

The method gives a number for each cell and input. As long as the extra disturbance stays below it in every step, the same controller still meets the same goal.
Nothing is computed again.

*Example.* A cart on $[0, 6]$ with speeds in $[-6, 6]$ must stay in this range. The model allows disturbances that move the state by at most 0.005 in one step. At position 0.5 and speed 1
the state may be pushed by up to 0.99 in both coordinates in the next step without losing the guarantee.

## System class and goals

Discrete-time systems $x^+ = f(x, u, w)$ on a grid, with a box around the successors of each cell and input. The extra disturbance is added to $x^+$. The goals, for a set $T$ of cells:

| name | meaning |
|---|---|
| `"safety"` | stay in $T$ for ever |
| `"reachability"` | enter $T$ |
| `"persistence"` | from some time on, stay in $T$ |
| `"recurrence"` | visit $T$ again and again |

Cells to be avoided can be given for each goal (`safe=`).

## Idea

The controller comes from a list of growing or shrinking sets of cells. It stays the same as long as each successor box stays inside the smallest set of the list that contained it before. So the
margin is the distance from the box to the nearest cell outside that set. For safety this is the distance to the nearest cell where the controller has no input.

The earlier paper measured the distance to the nearest cell that is not a *successor* (`abstraction_margins`). That number holds for every goal, but it
shrinks when the grid gets finer. The new one does not.

```python
import numpy as np
import ddma
from ddma.methods.robustness_margins import ReachBoxes, layered_controller, robustness_margins


def image(lo, hi, u):  # successors of the boxes [lo, hi]: x+ = (x1 + x2 / 2, x2 + u / 2)
    def step(x, w):
        return np.stack([x[:, 0] + x[:, 1] / 2, x[:, 1] + u[:, 0] / 2 + w], axis=1)

    return step(lo, -0.01), step(hi, 0.01)


X = ddma.RectangularPartition.uniform([0, -2], [6, 2], [60, 40])
reach = ReachBoxes.from_box_image(image, X, [[-1.0], [0.0], [1.0]])
controller = layered_controller(reach, "safety", np.ones(X.n_cells, bool))
margins = robustness_margins(reach, controller)
margins.at([3.0, 0.0])  # the extra disturbance tolerated at this state
margins([3.0, 0.0])  # the input that tolerates it
margins.uniform  # one number that is good for all states
```

For a grid abstraction of ddma use `ReachBoxes.from_abstraction(abstraction)`. The margins of a controller made by `ddma.safety` or `ddma.reach_avoid` are
`robustness_margins(reach, controller)`. Grids in a linear frame, grids larger than the state set and models that hold for most states only are refused.

When the system changes slowly, the smallest margin says until when an old controller is still proven: `end_date(controller, change)`, see
{doc}`/guides/changing-systems` (R-0358, not from the source).

## Guarantee

If in every step the added disturbance is smaller than the margin of the current cell and the input used, the controller meets its goal for the perturbed system (Thms. 4 to 7 of the source, R-0148).
Where the margin is 0, nothing may be added.

## What ddma changes or found

1. **Two formulas hold only for the inputs the controller uses.** Props. 5 and 7 give the margin of every winning pair by a short formula. For an input that also wins, but later than the best one, the
   formula gives 0 where the right margin is 0.4 (examples in R-0148). For reachability it also fails in the target. It is never too large. The controllers use only inputs for which the formulas are right.
2. **The row "This paper" of Table II is not eq. (4).** It agrees with the distance measured from the successor *cells* instead of the box of successors. This is a valid but smaller margin: 1.35 instead of 1.42 on the 80 x 80 grid.
   `ReachBoxes.on_cells` gives this version. The same holds for the largest margin of the robot, 0.7.
3. **Only the inputs the controller uses need to respect the margin** (elementary).
4. **"Tight" means less than it sounds.** Above the margin the sets of the computation change. For goals other than safety the controller can still work (example in R-0148).

## Results

Double integrator, largest margin over all states and inputs (Table II, 5 inputs):

| cells | 40 x 40 | 80 x 40 | 80 x 80 | 80 x 160 |
|---|---|---|---|---|
| printed | 0.899 | 0.975 | 1.35 | 1.5 |
| ddma, measured from the cells | 0.900 | 0.975 | 1.350 | 1.500 |
| ddma, eq. (4) | 0.995 | 1.195 | 1.424 | 1.520 |
| earlier paper, printed | 0.118 | 0.056 | 0.056 | 0.031 |
| earlier paper, ddma | 0.149 | 0.074 | 0.074 | 0.036 |

From $(0.5, 1)$, 1000 runs of 100 steps with random signs of the added disturbance: none leaves the domain just below the margin, all do at 1.5 times the margin.

Mobile robot (720,000 cells, 15 inputs): the controllers for "go to C2 and stay", "go to C1 and stay" and "visit C3 again and again" meet their goals in 200 runs each, with and without the largest allowed
disturbance. For C3:

| | layers | smallest | largest | mean |
|---|---|---|---|---|
| printed | 32 | 0 | 0.7 | 0.0794 |
| ddma, measured from the cells | 38 | 0 | 0.700 | 0.115 (0.082 if cells without a controller count as 0) |
| ddma, eq. (4) | 38 | 0.0005 | 0.787 | 0.151 |

What is not regenerated is listed in `docs/REPRODUCTION.md`.

## Complexity

One margin needs a binary search per side of the box, with a table of counts of forbidden cells: $O(n^2 2^n \log N)$ for $N$ cells per axis. For each set of the list the table is
built once. The three robot problems take about 1 min together.
