# Bujarbaruah et al. 2021: plans for a system with an unknown push that changes slowly

M. Bujarbaruah, X. Zhang, M. Tanaskovic, F. Borrelli, "Adaptive MPC under Time Varying Uncertainty: Robust and Stochastic", [arXiv:1909.13473](https://arxiv.org/abs/1909.13473) (`bujarbaruah2019adaptive`), published as "Adaptive Stochastic MPC Under Time-Varying Uncertainty", IEEE Transactions on Automatic Control 66(6), pp. 2840-2845, 2021, [doi:10.1109/TAC.2020.3009362](https://doi.org/10.1109/TAC.2020.3009362). ddma follows version 4 on arXiv; the journal version was not read.

A linear system is known up to an offset: the slope of a road, a heater that gets weaker. The offset may change while the system runs, but only slowly. The method learns from every step what the offset can be, and plans again with that. The plan of a moment ago stays valid, so the limits hold for ever ({mod}`ddma.methods.drifting_offset`; proof on [R-0406](../theory/R-0406.md)).

## Status

- MATLAB: planned (later stage).
- Comparison: not comparable, because every shared benchmark is a system that stays the same. The script below compares with a controller that does not learn.

## An example by hand

$x^+ = x + u + \theta + w$, $|w| \le 0.1$. The offset $\theta$ is unknown, at most 0.5 in size, and changes by at most 0.05 per step. The limits are $|x| \le 1$, $|u| \le 1$.

At $x = 0$ the input 0 leads to 0.45. So $\theta$ was in $[0.35, 0.55]$, and with its limit in $[0.35, 0.5]$. Now it is in $[0.30, 0.5]$, one step later in $[0.25, 0.5]$. An old measurement still counts, but less with every step.

At $x = 1$ a controller that knows nothing must brake with $u \le -0.6$, since $1 - 0.6 + 0.5 + 0.1 = 1$. If the last step has shown $\theta \le -0.3$, then $u \le 0.2$ is enough.

## Use

```python
from ddma.core import Box, LinearSystem
from ddma.methods.drifting_offset import OffsetController, OffsetModel, OffsetPlanner

system = LinearSystem(
    [[1.0]],
    [[1.0]],
    Box([-1], [1]),  # limits of the state
    Box([-1], [1]),  # limits of the input
    E=[[1.0]],
    disturbance=Box([-0.1], [0.1]),  # noise
)
model = OffsetModel(
    system,
    offsets=Box([-0.5], [0.5]),  # where the offset can be
    change=Box([-0.05], [0.05]),  # how much it can change per step
)
planner = OffsetPlanner(model, steps=3)
planner.guarantee  # safe for ever, from every state with a first plan

control = OffsetController(planner)
step = control.step([0.0])
x = step.input + 0.45  # one step of the real system
step = control.step(x)
step.input, step.source
step.known.offsets().box_hull()  # 0.30 to 0.5
```

- **An offset in several places:** `E` of the model says how it enters. Limits of offset and change can be boxes or polytopes, also one-sided (a road that only gets steeper). A change of 0 must be allowed.
- **With a risk:** `OffsetPlanner(model, risk=0.1)` lets the state miss its limits with at most this probability at each step. The noise must then be a {class}`~ddma.core.UniformNoise`, or give `quantile`. The input keeps its limits always. A probability per step adds up: at 0.1 per step, a miss within 20 steps is likely if the state stays at the limit.
- **No end set** ({class}`~ddma.core.CertificateNotProven`): the rule $u = K x$ can't hold the state within the limits for every offset. Another gain `K`, other weights or wider limits can help.
- **A step that nothing explains** is reported (`step.unexpected`): one of the limits you gave is wrong.
- **Planning** needs CVXPY (`pip install 'ddma[sdp]'`), about 20 ms per plan here. If the solver fails, the old plan goes on.
- **Other planners** can use the same knowledge: `step.known.schedule(5)` is a {class}`~ddma.core.SystemSchedule` for {func}`~ddma.core.check_plan`.

## The paper's example

`reproductions/tac2021_bujarbaruah.py` (`--runs 100` for as many runs as the paper). Two states, one input, 20 steps from $(-3.21, -0.25)$; both offsets start at 0.49 and fall by 0.0395 per step.

**The figures can't be repeated from the printed numbers**, and no code of the authors was found. Three checks by hand:

1. *No end set.* The paper takes the gain of the quadratic regulator with $R = 10$, $K = (-0.299, -1.362)$. With the constant offset $(0.5, 0.5)$ and no noise the state then rests where $x = (A + BK) x + (0.5, 0.5)$. The matrix $I - A - BK$ is $\begin{pmatrix} -0.2 & -1.5 \\ 0.299 & 1.062 \end{pmatrix}$ with determinant 0.236, so $x_1 = 0.5\,(1.062 + 1.5) / 0.236 = 5.42$. The limit is 5. So no set within the limits is kept, although the paper's eqs. (16) and (24) ask for one.
2. *The first step of Fig. 2.* After one step $x_1$ can be $1.2 \cdot (-3.21) + 1.5 \cdot (-0.25) - 0.6 = -4.827$. To stay above $-5$ in the step after that, $x_2$ must be at least $(-5 + 5.792 + 0.6)/1.5 = 0.928$ for every offset. So $-0.325 + u - 0.6 \ge 0.928$ and $u \ge 1.853$. With the first offset 0.49 and noise of at least $-0.1$, $x_2$ is then at least 1.92. The figure shows about 0.15. (Figs. 2 and 3 draw the limit of $x_1$ at about 4.5 in place of the printed 5. With 4.5 the first input would have to be even larger, 2.19.)
3. *Fig. 5.* It shows costs per step of up to about 420. Within the limits $\lVert x \rVert^2 + 10 u^2$ is at most $25 + 6.25 + 160 = 191.25$.

**ddma on the printed system**, with an end set from the regulator with $R = 2$:

| | paper | ddma, 100 runs |
|---|---|---|
| limits, robust | kept in 100 runs (Fig. 2) | kept in 100 runs |
| limits, with a risk of 0.4 per step | missed with about 18 % (Fig. 3) | kept in 100 runs. With the input weight 0.01 in place of 10, 18 of 100 runs miss once (by hand 15 % at the first step) |
| mean cost with the risk against robust | 13 % less (Fig. 4, costs from about 600 to 800) | 1 % less (249.5 against 251.9) |
| the true offset is in the known set | always (Fig. 1) | always |
| mean cost without learning | not given | no difference (251.6 against 251.9) |
| states with a plan, before and after one measured step | not given | 58 % and 64 % of a grid |

So the limits hold as Thm. 1 says, and the gain in cost does not show up with the printed numbers. That does not say that it is wrong for the numbers the authors used. The paper does not say if its 18 % counts runs or steps.

## Limits

- Limits on $x$ and on $u$, not on sums of both, which the paper allows.
- $A$, $B$ and $E$ are known and constant. Only the offset is open.
- You must know how fast the offset can change. Data can show that the limit is too small, never that it is large enough.
- The state is measured exactly.
- The number of unknowns grows with the square of the length of a plan.
- The paper also states that the closed loop is input-to-state stable (Thm. 2). ddma does not claim this ([R-0406](../theory/R-0406.md), last item).

## Later work

Searched on 2026-12-31: about 106 papers that cite this one in OpenAlex, Crossref (no correction), two rounds of web search. No paper corrects it. Xie, Berberich and Allgöwer (arXiv 2603.06536, 2026) let the matrices $A$ and $B$ change as well, with known limits of the change, and look for a feedback gain in place of a plan.

## Not reproduced

Figs. 1 to 5 as curves, the 18 % of missed limits and the 13 % lower cost.
