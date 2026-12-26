# Invariant sets of monotone systems from their corners (Saoud and Arcak 2023)

**Source:** `saoud2023characterization` (arXiv 2306.13822v1, 2023, read in full), Def. 7, Props. 6, 7 and 10, Algs. 1 and 2, Sec. 8. The journal version (Math. Control Signals Syst. 36, 2024) could not be opened. Theory register [R-0309](../theory/R-0309.md).
**Code:** {mod}`ddma.methods.monotone_invariants`; the check itself is the rule `"pieces"` of {func}`ddma.core.check_certificate`; reproduction `reproductions/arxiv2023_saoud.py`; tests `tests/test_box_union.py`, `tests/test_monotone_invariants.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.monotone_invariants.largest`).

## Problem

Keep a system in a safe set for ever, when "more" is always worse: a car that is closer or faster, a room that is hotter, a longer queue.

## Idea

If the next state grows with the state (a *monotone* system), the worst state of a set "everything below the corner $a$" is $a$ itself. One step from each corner decides whether the set can be kept, in any dimension. And a run that comes back below itself gives such a set for free: all states below the states of the run.

To find the *largest* set, halve boxes of states: a box whose top is kept is kept, a box whose bottom is lost is lost, small undecided boxes are left open.

## Assumptions and guarantee

- The system is monotone in an order $\sigma_i x_i \le \sigma_i y_i$ (signs $\sigma_i = \pm 1$). ddma does not prove this; `violation` looks for a counterexample, and the guarantee names the assumption.
- The safe set is lower closed in this order: no lower limits.
- There is one largest disturbance. The source does not ask for this in Algorithm 2, but its conclusion about lost states needs it (R-0309, item 7).
- The set found can be kept for ever, with the inputs that are returned. `precision` says how far it can be from the largest one.

**Differences from the source.** The boxes are halved; the source refers to a search from multi-criteria optimisation. A run that climbs towards a limit may be continued from a slightly higher state (R-0309, item 4). The result is checked once more, corner by corner.

## Use

```python
import numpy as np

from ddma.core import Box, FiniteSet
from ddma.methods.monotone_invariants import MonotoneStep, check_lower_set, largest_invariant

A = {1: np.array([[1.2, 0.1], [0.2, 0.5]]), 2: np.array([[0.4, 0.1], [0.1, 1.1]])}


def step(x, u, d):
    return np.where(u == 1, x @ A[1].T, x @ A[2].T) + d


model = MonotoneStep(step, n=2, m=1, d_least=[0, 0], d_largest=[0.2, 0.2])
modes = FiniteSet([[1.0], [2.0]])
system = model.system(Box([0, 0], [50, 50]), modes)
certificate = check_lower_set(system, [[50, 25], [25, 50], [36, 31]])
certificate.safety()  # from every state below a corner, for ever
certificate.correct([20.0, 45.0], [2.0])  # 1.0: the checked input at this state

everything = Box([-np.inf, -np.inf], [50, 50])
front = largest_invariant(model, everything, Box([0, 0], [50, 50]), modes, precision=1.0)
front.contains([[30.0, 30.0]])
```

`corner_above(model, start, safe)` looks for a set with one corner above a given state, for systems with very many states.

## Reproduction

**Sec. 8.1** (the system above). The set can be kept, as in the paper.

| corner | input | next state in the worst case | printed |
|---|---|---|---|
| $(50, 25)$ | 2 | $(22.7, 32.7)$ | $(22.7, 35.2)$ |
| $(25, 50)$ | 1 | $(35.2, 30.2)$ | $(35.2, 30.1)$ |
| $(36, 31)$ | 1 | $(46.5, 22.9)$ | $(35.2, 30.1)$ |

The first printed point is a slip, the second is off by one in the last digit, the third repeats the second. By hand for the first: $0.1 \cdot 50 + 1.1 \cdot 25 + 0.2 = 32.7$. The set can also be kept without the corner $(50, 25)$, but not without one of the others.

**Sec. 8.2**, a vehicle behind a vehicle that may stop at once. State: distance $h \ge 0$ and speed $v \le 15$ m/s; the best input is full braking. The largest set is known: $h \ge \frac{m}{2 f_2} \ln(1 + \frac{f_2 v^2}{f_0 - U_{\min}})$, for example 37.32 m at 15 m/s. The paper does not say how it steps the system. The runs drawn in its figures are those of the exact solution, to all digits of the drawing, and the green curve is the formula to 0.2 mm.

| precision | corners | steps of the system | farthest state of the largest set |
|---|---|---|---|
| 1.5 (Fig. 5) | 58 | 268 | 0.81 |
| 0.1 | 724 | 3,331 | 0.063 |
| 0.01 (Fig. 6) | 6,714 | 34,395 | 0.0070 |

The last column is in the largest coordinate (m, m/s). In all three cases it is below the precision, as proven. In metres at the same speed the first set is up to 4.6 m too careful, because the curve is flat there.

**Not reproduced.** The computing times (0.18 s, and 1 s with a grid; another computer). The caption of Fig. 5 names the first states $(33.75, 13.5)$ and $(16.25, 9.75)$, but the drawn runs start at $(33.33, 12)$ and $(16.67, 9)$. The states below the two drawn runs alone reach only to 3.1 from the largest set, not to 1.5, so more runs must stand behind the blue region, or it is drawn between the points of the runs.

## Comparison

On `vehicle_ct_saoud` (20 cells per axis for the grid methods, the width of a cell as precision here):

| method | states kept | proven lost | steps of the system |
|---|---|---|---|
| `ddma.monotone_invariants.largest` | 94.1 % | 4.2 % | 98 |
| `ddma.lazy_monotone.safety` | 82.0 % | - | 323 |
| `ddma.sparse_monotone.pair` | 82.0 % | 0.9 % | 7,460 |

A grid rounds each next state up to a cell. The method here keeps the next state as it is, so it loses less. It says nothing about goals other than staying safe.

## What it costs

One step per corner for the check. For the search, the number of corners decides: with a curved boundary it grows like $(1/\text{precision})^{n-1}$ for $n$ states. If one corner is enough, the number of states hardly matters: `tests/test_monotone_invariants.py` proves a set for 1,000 states with fewer than 60 steps of the system. That shows that the check is cheap. It does not show that problems with 1,000 states are easy.
