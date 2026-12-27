# Hierarchical control through a monotone model of twice the size (Makdesi, Zamani and Jafarpour 2026)

**Source:** `makdesi_hierarchical` (accepted at IEEE CDC 2026, read in full), Def. 1, Prop. 1, Thm. 1, Cor. 1, Prop. 2, eqs. (13) to (24), Sec. VI.
**Code:** {mod}`ddma.methods.monotone_hierarchy` (model and tracking), {mod}`ddma.methods.monotone_barrier` (barrier, check, controller); reproduction `reproductions/cdc2026_makdesi.py`; tests `tests/test_monotone_hierarchy.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.monotone_hierarchy.barrier`, linear systems with at most 3 states). The training takes minutes, so the method runs only when the budget asks for it with `options={"barrier": {}}`.

## Problem

Keep a linear system $x^+ = A x + B u + E w$ in a box, for ever, against every disturbance in a box, with inputs in a box. (The source writes $D$ for $E$.) If all entries of $A$ were non-negative, "more now" would mean "more later", and the worst case of a whole box of states would be its upper corner. Here some entries are negative.

## Idea

**1. Double the state.** Keep an upper bound of $x$ and an upper bound of $-x$: $\hat x = (\hat x_1, \hat x_2)$ stands for the interval $[-\hat x_2, \hat x_1]$. A negative entry of $A$ takes one bound to the other, so all matrices of this *monotone embedding* are non-negative:

$$\hat x^+ = \begin{bmatrix} A^+ & A^- \\ A^- & A^+ \end{bmatrix} \hat x + \begin{bmatrix} B^+ & B^- \\ B^- & B^+ \end{bmatrix} \hat u + \begin{bmatrix} E^+ & E^- \\ E^- & E^+ \end{bmatrix} \begin{bmatrix} \overline w \\ -\underline w \end{bmatrix}, \qquad M^+ = \max(M, 0),\ M^- = \max(-M, 0).$$

By hand: $x^+ = -0.5\,x + u + w$ with $|w| \le 0.1$, from $x \in [0, 1]$ with $u \in [0.2, 0.3]$. The upper bound is $-0.5 \cdot 0 + 0.3 + 0.1 = 0.4$, the lower bound $-0.5 \cdot 1 + 0.2 - 0.1 = -0.4$.

**2. Let the real system follow.** With $P \hat x$ the midpoint of the interval and $R \hat u$ the midpoint of the input interval, the *interface* $u = R \hat u + K (x - P \hat x)$ keeps the real state close to the midpoint:

$$V(x, \hat x) = \lVert x - P \hat x \rVert_M, \qquad V^+ \le (1 - \alpha) V + \gamma_w, \qquad \text{so } V \le \bar\gamma_w = \gamma_w / \alpha \text{ is never left.}$$

**3. Control the monotone model.** Shrink the safe box by the largest error $\delta$ and the input box by the largest correction $\eta$. In what is left, look for a *monotone barrier*: a function $\mathcal B$ that never decreases when $\hat x$ grows, such that every interval with $\mathcal B \le 0$ (among those that one step from the shrunk box can reach) lies in the shrunk box and has an input after which $\mathcal B \le 0$ again. One step from the upper corner of a box of intervals then decides for the whole box, so finitely many corners prove it for all states. The function is a small neural network with non-negative weights.

## Assumptions and guarantee

- The matrices are known, the state is read exactly, the sets are boxes.
- $A + BK$ is stable, and something is left of both boxes after shrinking.
- **Guarantee** (Prop. 2): from every $x_0$ in the certified initial set $S_0$ (the states $z$ of the shrunk box with $\mathcal B(z, -z) \le 0$) the state stays in the safe box and the input in its box, at every step, for every disturbance. The controller keeps the abstract state as memory.
- The training proves nothing. Only the check counts. It works with ordinary computer numbers and a margin of $10^{-9}$; rounding is not certified, and the guarantee says so. The margin suits states of ordinary size, not values like $10^8$.
- A constant offset, $x^+ = A x + B u + E w + c$, is allowed. The source does not have it. It moves the state and the midpoint by the same amount, so their distance stays as it is.

**What ddma had to choose.** The paper does not print how its network was trained or which boxes its check used. In ddma, a linear program labels random intervals (how far must the shrunk box be widened so that some inputs keep the interval in it for 20 steps?), a network is fitted to the labels, and the training goes on with intervals where the conditions fail. The check covers all intervals that one step from the shrunk box can reach; boxes are halved until each one is settled. The gain $K$ is given by the user; the comparison takes the best of seven linear-quadratic regulators.

## Use

```python
import numpy as np

from ddma.core import Box, LinearSystem
from ddma.methods.monotone_barrier import HierarchicalController, learn_barrier
from ddma.methods.monotone_hierarchy import HierarchicalModel, track

unit = Box([-1.0], [1.0])
room = LinearSystem([[0.8]], [[0.5]], unit, unit, E=[[1.0]], disturbance=Box([-0.05], [0.05]))
model = HierarchicalModel(room, unit, track(room, K=[[-1.5]], Q_lyap=[[10.0]]))
model.tracking.radius, model.tight_safe  # how far the room can be from the midpoint, what is left

found = learn_barrier(model, hidden=(12, 12), samples=500, rounds=1200, refine_rounds=600)
found.contains([[0.5], [0.99]])  # [True, False]
controller = HierarchicalController(found)
controller.start([0.5])
u = controller.act([0.5])
```

`model.as_abstraction()` is the relation of step 2 alone (kind `simulation_function`), for use with any other controller of the monotone model.

## Reproduction

Two rooms, 20 °C in both is the origin, comfort band $[-1, 1]^2$ (benchmark `thermal_two_zone`). The recovery unit takes heat from room 1 when room 2 needs it: $A_{12} = -0.25$.

| | printed | ddma |
|---|---|---|
| $\alpha$ | 0.332 | 0.3317 |
| $\bar\gamma_w$ | 0.662 | 0.6621 |
| $\delta$ | 0.184, 0.175 | 0.1838, 0.1754 |
| $\eta$ | 0.551, 0.351 | 0.5513, 0.3509 |
| area of the shrunk box | 2.692 | 2.6921 |
| area of $S_0$ | 2.560 | 2.581 (ddma's own network) |

**Not reproduced.** The area 2.560 belongs to one trained network. Its weights, the training and the boxes of the check are not printed, and the original training code was not found. The set drawn in Fig. 1 of the paper has the printed area: 2.56, measured on the lines of the drawing.

## What it costs

Two rooms, one processor core: 5 to 10 minutes of training, then seconds for the check. Three trainings with different random numbers all passed, with areas 2.47, 2.58 and 2.58; the stored network needs 58,000 boxes. The number of boxes grows quickly with the number of states, because the check works in twice the dimension.
