# Random differential equations as grids without noise (Zamani et al. 2014)

**Source:** `zamani2014symbolic` (Zamani, Mohajerin Esfahani, Majumdar, Abate and Lygeros, "Symbolic
control of stochastic systems via approximately bisimilar finite abstractions", IEEE Transactions on
Automatic Control 59(12), 2014), read in the author's copy on 2026-12-22. Theory register:
[R-0109](../theory/R-0109.md), with [R-0107](../theory/R-0107.md). **Code:**
{mod}`ddma.methods.moment_symbolic`
({func}`~ddma.methods.moment_symbolic.moment_certificate`,
{func}`~ddma.methods.moment_symbolic.build_moment_model`,
{class}`~ddma.methods.moment_symbolic.MomentPlan`); benchmarks `pendulum_zamani` and
`dc_motor_zamani`; reproduction `reproductions/tac2014_zamani.py`; tests
`tests/test_moment_symbolic.py`.

Catalogue entry #32 of the abstraction-methods plan, wave 6, roadmap M4.11.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, wave 6, core thread 5).

## What it answers

A system with Brownian noise, $dx = f(x, u)\,dt + \sum_i (F_i x + G_i)\,dB_i$, whose runs forget their start.
Which list of inputs brings it where it should go, and how far does the real state stray from the
plan? The abstraction is a grid on which each point moves to the grid point nearest to where the flow
**without** noise takes it. A plan is found on the grid with ddma's usual solvers. At every sampling
instant the average distance between the random state and the planned point is at most $\varepsilon$.

```python
import numpy as np
from ddma import benchmarks
from ddma.methods.moment_symbolic import build_moment_model, moment_certificate

motor = benchmarks.get("dc_motor_zamani")
certificate = moment_certificate(motor.system, M=motor.setup["M"])  # or leave M out
model = build_moment_model(
    motor.system,
    certificate,
    motor.setup["inputs"][:, None],
    motor.setup["domain"],
    tau=0.01,
    spacing=0.05,
)
model.epsilon  # 0.67: average distance at every sampling instant

goal = model.cells_in(motor.spec.sets["goal"])
limits = model.cells_in(motor.spec.sets["limits"])
plan = model.plan_visits([-5, 0], [], stay=goal, safe=limits, stay_steps=70)
plan.inputs, plan.average_gap  # the inputs, and a sharper bound at each instant
plan.probability_at(1.0)  # within 1 of the plan, one number per instant
plan.probability_all(1.0)  # within 1 of the plan at all instants together
```

For a nonlinear system give bounds on the Jacobian of $f$ and the region where they hold
(`jacobian=(lo, hi)`, `region=`); see `reproductions/tac2014_zamani.py` for the pendulum.

## What it does not cover

- The plan is applied without looking at the real state. A controller that measures the state and
  picks another grid point is not covered, and neither is anything between the sampling instants.
- With Jacobian bounds that hold only on a region, the random runs might leave it. ddma lists this
  as an assumption that is not certified.
- The relation holds from starts near a grid point. When the random system can start outside the
  grid, the relation has one side only.
- No random jumps, worst-case disturbances or noise that depends on the input.

## Changes to the source

- **The step.** The source passes through a bound on the slope of the Lyapunov function (V.2) and uses
  constants that are too small. ddma applies the triangle inequality in the weighted average distance
  itself, with correct constants. This is right and also less pessimistic: for the motor, precision 1 needs a spacing of 0.126, not 0.01.
- **The noise in one period** is exact for linear systems.
- **Along a plan** ddma adds up the noise and the rounding of the steps really taken.
- **Whole runs.** Prop. 5.9 with corrected constants (R-0109, item 5).

## Reproduction

| | printed | paper's formulas, recomputed | ddma |
|---|---|---|---|
| **DC motor**: decay rate | 40 | 39.998 | 39.998 |
| grid points | 1002001 | | 1002001 |
| precision at spacing 0.01 | 1 | not reached with Cor. 3.11 in the maximum norm; spacing 0.006 in the 2-norm | 0.497 |
| precision without noise | 0.08 | 0.080 | |
| Prop. 5.7, no input, within 1 for ever | 79 % | 78.7 % | |
| within 1 at all instants of 1 s | 70 % | 68.7 % (condition not met) | 53.7 % |
| **Pendulum**: decay rate | 0.7691 | -15.3 (grows) | 1.34 with another matrix |
| grid points at spacing 0.0033 | 370881 | | 368449 |
| precision there | 0.085 | | 0.077 |
| within 0.31 at all instants of 27 s | 70 % | 67.9 %; 45.7 % with the right noise | 53.1 % |
| within 0.5 at all instants of 15 s | 92 % | 92.2 %; 84.8 % with the right noise | 89.6 % |
| within 0.28 at one instant | 70 % | | 92.1 % |
| within 0.6 at one instant | 86 % | | 98.3 % |

Both tasks are solved on the grid: the motor enters its goal after 0.27 s and stays; the pendulum
goes to 0.53 rad, to -0.53 rad and back with the inputs 1.5, -1.5, 1.5. In 1000 random
runs under each plan the average gap is 0.12 (motor) and 0.027 (pendulum), and no run is further from the plan
than 1 and 0.31.

## Known issues

- **The pendulum's Lyapunov function does not work for the printed parameters** (R-0109, item 6). Other
  values of the length and the friction were tried and none gives the printed decay rate 0.7691.
- **The noise term behind the pendulum's precision is not printed.** The printed precisions and the spacing
  fit each other for $\sqrt h = 0.0353$. The formula of Lemma 3.8, (IX.7), gives 0.072 (0.085 if the input
  enters squared) and the one of Lemma 3.10 gives 0.55.
- **Prop. 5.9 is used outside its condition for the motor, and with half the noise for the
  pendulum** (R-0109, item 6).
- **Thm. 5.1 and the bound $h$ are false as printed** ([R-0107](../theory/R-0107.md), item 4).
