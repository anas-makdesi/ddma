# Yang and Ozay 2021: readings that are inexact, late or missing

**Source:** `yang2021missing` (Yang and Ozay, Safety control synthesis for systems with missing measurements, ADHS 2021,
IFAC-PapersOnLine 54(5), pp. 97-102), read through an automatic web reader, not in the original PDF. For
late readings: `chen2018unsure`, Lemma 1 and Remark 1. **Code:** {mod}`ddma.methods.late_readings`,
{class}`ddma.core.ReadingLosses`, {class}`ddma.core.Observation` (sensor and losses, for {func}`ddma.core.build_knowledge_abstraction`); tests
`tests/test_late_readings.py`; reproduction `reproductions/adhs2021_yang.py`; example `examples/late_readings_car.py`.
**Theory:** [R-0266](../theory/R-0266.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.late_readings.knowledge.horizon`), for the task `output_safety_control`.

## System class

A sampled plant $x^+ \in F(x, u)$ with a disturbance, for which ddma has a successor oracle or a finite model. The controller
reads the state, or some of its coordinates, with an error in a box. A reading arrives up to $s$ periods late or never,
and an input reaches the plant up to $a$ periods late. The source has a disturbance, exact readings, no delay, and
losses whose number in a row is bounded; the sensor error and the delay are added by ddma.

## Idea

*Late.* The controller waits until even the slowest packet must have arrived. It then knows what was
true $s$ periods ago and which inputs it has sent since, and plans with inputs that act $s + a$ periods later.

*Lost.* Which readings may be lost is a pattern, such as "never two in a row" or "at most 2 of any 4". The
controller remembers where it is in the pattern. After a lost reading it goes on with everything that may have happened, a larger box or a
set of cells, until the next reading makes it small again.

```python
import numpy as np
from ddma.core import Box, BoxMeasurement, ReadingLosses, build_measured_abstraction, cells_inside
from ddma.methods.interval_reachability import MonotoneReachability
from ddma.methods.late_readings import LostReadings, late_safety, simulate_late
from ddma.methods.networked_control import NetworkDelays

X, W = Box([0.0], [12.0]), Box([-0.4], [0.4])  # a gap and an unknown push
oracle = MonotoneReachability(lambda x, u, w: x + u + w, eps=[0], delta=[0], W=W)
gap = build_measured_abstraction(oracle, BoxMeasurement(1, 0.2), X, [[-1.0], [0.0], [1.0]], [25])

model = LostReadings(gap, ReadingLosses.in_a_row(1))  # never two lost in a row
delays = NetworkDelays(sensor=(0, 1), actuator=0)  # up to one period late
c = late_safety(model, delays, cells_inside(gap, X), initial_input=1)
c.guaranteed([[6.0], [0.1]])
run = simulate_late(c, lambda x, u: x + u + np.random.uniform(-0.4, 0.4), [6.0], 100)
```

`late_reach_avoid_known` brings the state to a target, and the controller knows it ([reached and known](../getting-started/concepts.md#reached-or-reached-and-known)). With `build_knowledge_abstraction(oracle, Observation(sensor, losses), ...)` in place of
the two first models the controller also remembers earlier readings, and coordinates may be unmeasured.

## Guarantee

From every true state that `c.guaranteed` accepts the goal is met at the sampling instants, for every error, disturbance,
delay and loss within the bounds. The bounds of the network are assumptions, listed in `c.guarantee`.

## What late and lost readings cost

`examples/late_readings_car.py`: keep the gap to the car in front between 5 and 35 m for ever, one input per second, gap read within
0.2 m, speed difference within 0.1 m/s.

| readings | share of starts guaranteed | states of the game |
|---|---|---|
| all at once | 85.3 % | 3,116 |
| up to one period late | 59.5 % | 21,812 |
| one may be lost, not two in a row | 85.3 % | 11,549 |
| the same, each packet repeats the last reading and the controller always waits one period | 59.5 % | 21,812 |
| late, and one may be lost | 58.5 % | 80,843 |

A loss that the controller plans for costs nothing in this table. The usual way to treat a loss as a longer delay costs as much as a late
reading.

Late readings cost much when the period is long and the grid coarse. For the cruise control of the TAC 2024 paper (gap read within 0.1 m,
90 × 90 × 30 cells) the share falls from 25.3 % to 0 % when readings come one period of 0.7 s late. This says
nothing about finer grids or about delays shorter than a period.

## Differences from the source

- The source plans a word of inputs until the next reading. ddma keeps the set of possible states in the game,
  which gives the same winning starts (R-0266, item 3; compared in a test on random systems).
- The source's game is exact for a finite system. With sensor errors or a grid the answer "no controller"
  only speaks about the finite model.
- For a target, a run may pass it while readings are lost, without the controller knowing. The goal here is "reached and known", so ddma counts only what the controller knows. The plain goal "reached" from more starts is not built for lost readings.

## Results

Example 3 (a car and a pedestrian; at most 2 of any 4 readings of the pedestrian missing). As reported, the winning set is the same with and
without missing readings, the car is more careful when readings are missing, and it never passes the crossing when no reading arrives after the
first. In ddma's numbers: 4,364 of 4,653 states win, and the car has passed after 5 periods with every reading and after 9 with missing ones. The source does not print the
sizes of the sets; 47 positions, speeds up to 8 and 11 pedestrian positions are chosen here.

**Not reproduced** (`docs/REPRODUCTION.md`): Example 4 (its safe set is not printed).

## Related work

For exactly known states see [Zamani et al. 2018](zamani2018symbolic.md). `borri2019design` treats rounding of the readings, delays and lost packets
together, without a disturbance. `liu2016finite` allows a delay shorter than a
period together with a sensor error, for continuous time ([its page](liu2016finite.md)). Late, lost and partial
observations of discrete event systems: `zhu2023overview`.

## Gaps

- Delays shorter than a period: done, {mod}`ddma.methods.short_delays` ([Liu and Ozay 2016](liu2016finite.md)); they combine
  with everything on this page.
- Early packets are not used before their largest delay.
- A blind first input together with delays.
- Probabilities of losses.

## Complexity

The game has $N \cdot M^{s+a}$ states, $M$ the number of inputs, $N$ the number of states of the model. A loss pattern
multiplies the number of boxes by at most its number of states and adds the larger boxes after losses; the sets of
cells after a loss number at most one per cell, sequence of inputs and pattern state.
