# How far apart are two random systems?

A model of a random system is never exact. This page shows how ddma says how far off it is, with one number for a **whole run** of $N$ steps. The
statements are R-0242 and R-0243 in the [theory register](../theory/index.md). For systems without inputs the number is known as the nested or
adapted distance (Backhoff-Veraguas et al. 2017); new and unpublished is only its form with inputs, disturbances and sets of probabilities.

## Two fans

The fan of a real room fails with 1.2 % per step, the fan of its model with 1.0 %. Both are repaired within a step with 50 %. How likely is it that at
some point in 60 steps one of them runs and the other does not?

```python
import numpy as np
from ddma import core


def fan(p):  # states: 0 runs, 1 broken; one input
    return core.MarkovTransitions.from_dense([[[1 - p, p]], [[0.5, 0.5]]])


real, model = fan(0.012), fan(0.010)
gap = core.output_gaps([0.0, 1.0], [0.0, 1.0])  # gap[real state, model state]

d = core.random_distance(real, model, gap, 60, core.GapAbove(0.5), start=(0, 0))
d.values[0, 0]  # 0.111
```

The answer depends on how the two are drawn together. Drawn independently, they differ at some point with 73 %. But the
question is how well the model can stand for the real fan, so ddma takes the **best** way of drawing them together: both fail in the
same 1.0 % of cases, and only the 0.2 % that are left over make a difference. That gives 11 % in 60 steps.

## What the number means

In each step the model gets any input (the worst one), the controller answers with an input of the real system (the best one), a
disturbance acts on the real system (the worst one), and the two next states are drawn together (the best way, which may use the past only).
The distance is the average cost of the two runs. You choose the cost:

| cost | the distance is |
|---|---|
| `core.GapAbove(eps)` | the chance that the gap is ever above `eps` |
| `core.LargestGap()` | the average of the largest gap of the run |
| `core.SumOfGaps()` | the average of all gaps added up |
| `core.Mismatch()` | the chance that the outputs ever differ |

A class of your own works too, if it can follow the run with finitely many notes ({class}`~ddma.core.CostTracker`).

The number is **one way**: the real system has to be able to copy the model, which is what a controller needs. A real heater with half power copies a
model that is only off or on, not the other way round. `both_ways=True` gives the larger of the two numbers.

## Chances for all sizes of the gap

`core.gap_chances` gives a table. Take a room that shows 1 or 2 °C, each with 50 %, and a model that shows 0 or 1 °C:

```python
split = core.MarkovTransitions.from_dense([[[0, 0.5, 0.5]], [[0, 1, 0]], [[0, 0, 1]]])
gap = core.output_gaps([1, 1, 2], [1, 0, 1])  # both start by showing 1

best = core.gap_chances(split, split, gap, 1, start=(0, 0)).claim
best.epsilons, best.chances  # (0, 1, 2), (0.5, 0, 0)

one = core.gap_chances(split, split, gap, 1, start=(0, 0), shared=True).claim
one.chances  # (0.5, 0.5, 0)
one.average_bound(largest=2.0)  # 1.0
```

Each entry of `best` is the smallest chance possible, but each uses its own way of drawing the two together. Adding these
entries up gives an average gap of 0.5 °C, which is wrong: the room is 1 °C warmer on average, so the average gap is at least 1 °C. ddma refuses to
add them up. With `shared=True` one way serves the whole table, and the sum is right.

## Reading the relations of ddma

`core.relation_distance(abstraction, horizon)` reads a relation that a method of ddma has proven:

| relation kind | what it stores | distance over $N$ steps |
|---|---|---|
| `stochastic_simulation` | an error $\delta$ **per step** | at most $1 - (1 - \delta)^N$ |
| `stochastic_simulation_function` | an error $\delta$ of the **whole run** | at most $\delta$ |
| `probabilistic_alternating_simulation` | an exact relation | 0 |

So 1 % per step is 45 % after 60 steps. The stored relation does not change.

Two things to read in the claim before using the number:

- `claim.until` says when a run ends early. A model on a grid knows nothing outside the grid, so its run ends when the grid is left, and a method that
  knows its system only inside a set stops counting when the set is left. For the chance of a gap at *any* step, add the chance of leaving.
- `claim.cost` says how the gap is measured, for example with the 2-norm. In the third row the outputs are the numbers of the cells: 0 means that the real
  state is always in the cell that the model names, not that both show the same value.

## Linear systems with Gaussian noise

Systems with infinitely many states can't be solved exactly, but for linear ones with Gaussian noise ddma proves a bound (R-0312). A room and its
model lose a tenth of the difference to the outside in every step; the noise of the room has the standard deviation 0.25, the model says 0.20:

```python
line, no_input = core.Box([-np.inf], [np.inf]), core.Box([], [])
quiet = core.LinearSystem(A=[[0.9]], state_space=line, input_space=no_input)
room = core.StochasticSystem.from_nominal(quiet, core.GaussianNoise(std=0.25))
model = core.StochasticSystem.from_nominal(quiet, core.GaussianNoise(std=0.20))

pair = core.GaussianPair(room, model, 60)  # both start at 0
pair.chance(0.4)  # 0.0131: a gap above 0.4 at some point in 60 steps
pair.average_largest()  # 0.250: the largest gap on average
```

With the same draws the gap follows $e^+ = 0.9 e + 0.05 \xi$. After one step its standard deviation is 0.05, after two
$0.05 \sqrt{1 + 0.81} = 0.067$. From these numbers ddma takes the smaller of two bounds. This table compares them with a third one, which needs only the
variance of the noise, and with simulation:

| gap above | `certificate_chance` | steps added up | falling function | 4 million runs |
|---|---|---|---|---|
| 0.3 | 0.816 | 0.449 | 0.170 | 0.167 |
| 0.4 | 0.611 | 0.0236 | 0.0131 | 0.0126 |
| 0.5 | 0.453 | 0.0006 | 0.0004 | 0.0004 |

- *Steps added up* always applies: several states and outputs, inputs, a disturbance, a model of another size or with other matrices.
- The *falling function* is sharper. It applies when each output gap is a process of its own, as here.
- {func}`~ddma.core.certificate_chance` starts from a certificate of the two systems without noise, proven by {func}`~ddma.core.check_certificate`. Pass it the pair, so that the
  covariances of all steps are used.

A model with inputs needs a rule that answers them, $u = R \hat u + Q \hat x + K (x - P \hat x)$: pass `interface=`
({class}`~ddma.methods.hierarchical_control.LinearInterface`). The input set of the model has to be bounded, unless the two systems react to it in the same way.
`pair.controller(policy, rng)` turns a controller of the model into one of the real system. It keeps the model's state, so it has to
see the disturbance after each step if there is one.

By default the noises are drawn together so that the sum of the squared gaps is as small as possible. Without inputs and disturbances, and
if the outputs tell which noise has acted, this is the adapted Wasserstein distance of two Gaussian processes (Gunasingam and Wong 2025, Acciaio, Hou
and Pammer 2025).

## From the model to the real system

The goal: the room stays within 2 for 60 steps. The gap is above 0.4 with at most 1.31 %, so look at a **harder** goal on the model, to stay
within $2 - 0.4 = 1.6$. Then subtract:

```python
inside = 1 - core.GaussianPair(model, quiet, 60).chance(
    1.6
)  # 0.9869, the model against a room at rest
d = pair.distance(core.GapAbove(0.4))
goal = core.Goal("safety", horizon=60)
g = core.carry_probability(d, goal, inside, harder_by=0.4)
g.claim.probability  # 0.9738; the true number is 0.9874
```

{func}`~ddma.core.carry_cost` does the same for an average cost: if the cost changes by at most $L$ per unit of the gap, add $L$ times the average
gap (R-0313).

If a run can end early (`claim.until`), both functions ask for two more things. On the model such a run must have counted as failed
(`model_end_fails=True`), and the chance that the *real* system ends its run is subtracted too (`real_end`; for a `GaussianPair`:
`pair.input_exit`, the chance that the answer leaves the input set).

## Limits

- The exact numbers are for small models: one linear program per pair of states, choice of inputs and disturbance in each step, and for the largest gap also per
  size of the gap. `max_programs` stops larger problems.
- The real system needs exact probabilities, with one model per value of the disturbance. The abstraction may also be an
  {class}`~ddma.core.IntervalTransitions` or {class}`~ddma.core.SetValuedTransitions`.
- The controller's answer is not randomised. In rare cases a randomised answer would give a smaller distance.
- Bounds for linear systems with Gaussian noise hold up to floating-point rounding, for noise without a cut-off, and for equations that hold at every state. In
  the 2-norm they are looser.
- Not built yet: chains of several distances, and bounds for nonlinear systems.
