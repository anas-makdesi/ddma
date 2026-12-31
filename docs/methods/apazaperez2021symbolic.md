# Control with an observer: a grid on the estimate (Apaza-Perez, Girard, Combastel and Zolghadri 2021)

**Source:** `apazaperez2021symbolic` (IEEE Control Systems Letters 5(4), 2021; read as HAL hal-02995397), Thm. 3, eqs. (11), (12), (19) to (24), Prop. 4, Sec. IV. Theory register [R-0349](../theory/R-0349.md), item 5.
The controller comes from Girard and Eqtami, "Least-violating symbolic controller synthesis for safety, reachability and attractivity specifications" (Automatica 2021; read as HAL hal-02533407).
**Code:** {mod}`ddma.core.estimators` ({class}`~ddma.core.BoundedErrorEstimator`, {func}`~ddma.core.build_estimate_abstraction`); reproduction `reproductions/lcss2021_apazaperez.py`; tests `tests/test_core_estimators.py`.

Estimators in general are explained in {doc}`../guides/measurements`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks with reading errors read every state, so there is nothing to estimate.

## Problem

A car follows another one. It reads its distance and its own speed with small errors, and never the speed of the car in front. It must not crash, must keep a legal speed, and should drive 20 m/s or stay 1.5 s behind.

## Idea

An observer estimates all states from the readings. Somebody proves how wrong it can be, for example within 0.6 m/s for the speed in front. Then the estimate is a sensor with a known error, and a grid of cells is put on the estimates. A move is allowed in a cell when it is right for every true state that fits an estimate of this cell.

## Assumptions

- The equation of the plant and the limits of the disturbance hold.
- The largest estimation error is true, also at the first instant. The paper proves it with a matrix inequality; ddma takes it as given and lists it as an assumption. For linear systems in discrete time ddma proves it itself ({class}`~ddma.core.LinearEstimator`).

## Guarantee

A goal of the grid holds for the true state at the sampling instants, when each cell is labelled by all true states that fit it ({func}`~ddma.core.cells_inside`).

## Use

```python
import numpy as np

import ddma
from ddma.core import Box, EstimatingController, LinearEstimator
from ddma.core import build_estimate_abstraction, cells_inside
from ddma.methods.interval_reachability import MonotoneReachability

# a cart: position and speed; only the position is read, within 0.1
A, B, C = [[1, 1], [0, 1]], [[0], [1]], [[1, 0]]
X = Box([-5, -3], [5, 3])
observer = LinearEstimator(A, B, C, gain=[[0.8], [0.4]], W=[0, 0.05], V=[0.1], within=X)
observer.error  # proven: position within 0.21, speed within 0.43


def step(x, u, w):
    return x @ np.transpose(A) + u @ np.transpose(B) + w @ [[0, 1]]


oracle = MonotoneReachability(step, eps=[0, 0], delta=[0], W=Box([-0.05], [0.05]))
push = np.linspace(-0.6, 0.6, 7)[:, None]
grid = build_estimate_abstraction(oracle, observer, X, push, (50, 60))
ctrl = ddma.safety(grid, cells_inside(grid, X))
ctrl.domain.mean()  # 0.26; with follow=False, the way of this paper: 0

run = EstimatingController(ctrl)
run.start(y=[0.0], guess=Box([-0.1, -0.2], [0.1, 0.2]))
u = run.choose()
run.observe(u, y=[0.05])
```

## Complexity

One grid on the estimates, of the same size as a grid on the states.

## Reproduction

Section IV: 50 x 50 x 40 cells, 11 inputs, a step of 0.5 s. The controller finds the smallest deviation from the wish that can be kept for ever.

| | smallest deviation, observer | with the exact state |
|---|---|---|
| paper | 1.8286 | 1.1 |
| ddma | 1.8286 | 1.07 |

The sets of Figure 2 come out within about one cell in distance and two in speed, for the three printed speeds of the car in front. All safe cells reach the set that can be kept.

- The number needs the estimation error calculated from the printed matrix, (0.0449, 0.0572, 0.5978). The paper prints (0.04, 0.06, 0.59). The first and the last are cut off, so the printed limit is slightly too small to be true. The second is rounded up, and this alone would give 2.03, because it moves cells across an edge of the grid. The dashed lines in Figure 3 fit the unrounded numbers.
- With the printed digits of all matrices the inequality (24) is missed by a little (largest eigenvalue 0.0033), so the limit cannot be confirmed exactly from the paper. ddma also needs that the *box* of errors leads into itself over one step. A numerical calculation shows this with room to spare: from any error in the box to at most (0.025, 0.012, 0.465).
- Equation (19) has the sign of the distance the wrong way round, and divides an acceleration by the mass.
- The table says that the car in front brakes with at most 1.7 and speeds up with at most 3 m/s². In Figure 3 it is the other way round. With 3 in both directions the deviation is the same.
- Figure 3 starts with an error as large as the limit in all three parts. The proof does not cover this start. In ddma's simulation the error of the speed in front then grows to 0.79 for a moment, above the limit of 0.6.
- The same observer, started without an error, has a smaller error (calculated by a numerical integral, not proven): (0.025, 0.012, 0.464). The deviation would be 1.63.

## Limits

- ddma does not build or check observers in continuous time.
- The way the estimate itself moves is not used here. For linear observers ddma can use it (`follow=True`, `R-0257`), which can turn "nothing is guaranteed" into a controller.
