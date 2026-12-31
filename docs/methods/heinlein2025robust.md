# Predictive control with boxes for monotone systems (Heinlein, Subramanian, Lucia 2025)

**Source:** `heinlein2025robust` (IEEE TAC 70(9), 2025, read as arXiv:2408.17348v3), Def. 2, Prop. 2, problems (5) and (8), Assumptions 3 and 4, Thms. 1 and 2, Sec. V; its supplementary material, eq. (1). For decomposition functions from slopes: `meyer2019tira`, eqs. (5), (6), (8).
Theory register [R-0394](../theory/R-0394.md), [R-0346](../theory/R-0346.md).
**Code:** {mod}`ddma.methods.monotone_mpc`; plans and their check in {mod}`ddma.core`; test system {mod}`ddma.benchmarks.reactor_cascade`; reproduction `reproductions/tac2025_heinlein.py`; tests `tests/test_monotone_mpc.py`. Needs CasADi with IPOPT: `pip install "ddma[mpc]"`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.monotone_mpc.kept_box`: the largest box that is kept, cut into at most 64 pieces). Largest kept box as a share of the safe set, 10 test systems: 100 % for seven of them (motor, rooms, population models, the chain with ten states), 47 % for `lotka_volterra_2d`, 27 % for `jet_engine` (a grid: 18.7 %), 6 % for `lorenz` (a grid: 49 %). It finds none for three systems with position and speed.

## Problem

A controller plans some hours ahead, but the disturbance is not known. A grid over all states is impossible for 15 or 25 states. A plan for every possible disturbance is impossible too: with 20 uncertain numbers there are $2^{20}$ corners, at every step.

## Idea

1. *Two evaluations give a box.* If $f$ increases in $x$ and $w$, all next states of a box $[a, b]$ lie between $f(a, u, \underline w)$ and $f(b, u, \overline w)$. If it increases in some and decreases in others, a decomposition function $d$ does the same: the box is $[d(a, \underline w, b, \overline w, u),\ d(b, \overline w, a, \underline w, u)]$.
2. *A plan is a chain of such boxes.* It grows with the number of states and steps, not with a grid.
3. *Cuts.* One input for a whole box can't react to what will be measured. So each box is cut into a few pieces with one input each. The optimization decides where. All pieces lead into one common next box, so their number does not grow from step to step.
4. *A last box that is kept.* Its own pieces lead back into it.

For $x^+ = 2x + u + w$ with $|w| \le 0.9$ a box of width $\delta$ becomes one of width $2\delta + 1.8$. Two halves still give $\delta + 1.8$. With four pieces $[-1.8, 1.8]$ is kept: $2 \cdot 0.9 + 1.8 = 3.6$.

## Guarantee

The optimization is not trusted. {func}`~ddma.core.check_plan` proves each plan, also with a model that knows only the equations of the system. Then the run is safe for ever, also if the solver finds nothing later ({class}`~ddma.core.PlanningController`). The state must be measured exactly. For a system in continuous time the proof is about the moments at which the state is measured, and it assumes that the check integrates the equations exactly.

"No plan" does not mean "not safe". And some systems have no box that is kept: for example position and speed, with an input that acts only on the speed (R-0394, item 5).

## Use

```python
import numpy as np
from ddma.core import Box, LinearSystem, PlanningController, check_plan
from ddma.methods.monotone_mpc import BoxPlanner

X, U, W = Box([-10], [10]), Box([-5], [5]), Box([-0.9], [0.9])
system = LinearSystem([[2.0]], [[1.0]], X, U, E=[[1.0]], disturbance=W)
planner = BoxPlanner(
    lambda x, w, xh, wh, u: [2 * x[:, 0] + u[:, 0] + w[:, 0]],  # d(x, w, x_hat, w_hat, u)
    state_space=X,
    input_space=U,
    disturbance=W,
    horizon=4,
    cuts=[(0, 4)],
    stage=lambda x, u, before: x[:, 0] ** 2 + 0.1 * u[:, 0] ** 2,
)
controller = PlanningController(system, planner)
step = controller.step([3.0])

check_plan(system, planner.kept_box()).plan.sets[0]  # [-4.1, 4.1]
```

`cuts=[(0, 4), (1, 2)]` cuts axis 0 in four parts and each part in two along axis 1. {func}`~ddma.methods.monotone_mpc.decomposition_from_slopes` makes $d$ from the equations and limits of the slopes. In continuous time give `tau`, the decomposition function of the vector field, and some `room`: the solver moves the boxes only approximately, and the room must cover that error.

`exact` matters for the cost. The cost is taken at both corners of a box. If it likes large values, a box that is larger than necessary looks better, although nothing gets better. Without cuts this is ruled out, as in the authors' script. With cuts it is not.

## Complexity

One nonlinear program with $O(N\,p\,(n_x + n_u))$ unknowns for $N$ steps and $p$ pieces, plus $2 n_x$ per piece and collocation point in continuous time. IPOPT gives no bound on its iterations. The check needs $O(N p)$ boxes of the model.

## Reproduction

One to five stirred tanks in a row, five states each. A and B react to a product and a side product, and the reactions make heat. Four numbers per tank are known only to 30 %.

Cost of a run of 75 hours, compared with a controller that knows these numbers (100 %):

| Tanks | Table I, no cuts | Table I, cuts | from the authors' stored runs |
|---|---|---|---|
| 1 | 149 % | 129 % | 149.4 %, 129.1 % |
| 3 | 161 % | 114 % | 161.4 %, 113.6 % |
| 5 | 142 % | 122 % | 141.9 %, 121.4 % |

The robust plans never went above 79.98 degrees (limit 80). Without robustness up to 90.6 degrees were reached, as in Fig. 4.

Own runs in single scenarios, compared with the same full-knowledge runs. "Script" is the formula of the authors' scripts, "printed" the one of the paper (the difference is explained below):

| Tanks, scenario | cuts | authors | ddma, script | ddma, printed |
|---|---|---|---|---|
| 1, most heat | no | 155.9 % | 155.7 % | 152.3 % |
| 1, most heat | yes | 129.5 % | 129.5 % | 129.8 % |
| 1, random number 0 | no | 160.0 % | 160.6 % | 155.2 % |
| 1, random number 0 | yes | 134.4 % | not run | 135.0 % |
| 3, most heat | no | 166.4 % | 166.7 % | **114.7 %** |
| 3, most heat | yes | 115.1 % | not run | 114.0 % |
| 3, random number 0 | no | 180.3 % | 180.6 % | **119.6 %** |
| 5, most heat | no | 135.6 % | not run | 107.4 % |

So for one tank the cuts help as the paper says. For three tanks they gain less than one percentage point in the scenario tried, when the printed formula is used. The large gain in Table I (161 to 114 %) comes from the slip there.

Both first plans, for one and for three tanks (15 states), are proven by ddma from the equations alone, in 11 and 34 seconds.

## What ddma found when checking the source

- *Two slips in the authors' scripts; the printed formula is right.* All three scripts compute the upper bound of a box with a formula that differs from eq. (1) of the supplementary material.
  - *Temperature from the second tank on:* the small value of the reaction heat of the side reaction is used, 35 in place of 65. So the bound can be too low. Example with three tanks: after an hour the second tank is at 68.25 degrees, and the scripts' bound says at most 67.04. With the printed formula it says at most 80.11. In the stored runs of the authors no limit was broken.
  - *Side product in the first tank:* its outflow is computed with the lower bound. This bound is safe but too large.
- *The cuts for one tank* are not those of the text. Sec. V names four parts in the side product and two in A; the script makes two in the side product and four in A. This matters: with the cuts of the text the run with the most heat costs 152 % (no cuts: 152 %, the authors' run: 130 %). With the cuts and the bounds of the script ddma's first inputs agree with the authors' to three decimals at six states of that run.
- *The "full knowledge" runs*, to which Table I compares, start as if the jacket had been at 0 degrees before (60 in all other runs). Then their cost is 2 to 3 % higher for one tank, and the percentages of the table are lower than with an equal start.
- *Averages.* The percentages of Table I are those of all 55 stored runs for one and three tanks and those of the 50 random ones for five tanks, as far as the rounding shows.
