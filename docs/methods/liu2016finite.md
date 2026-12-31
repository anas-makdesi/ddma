# Controllers that read the state with an error (Liu and Ozay; Reissig, Weber and Rungger)

**Sources:** `liu2016finite` (Nonlinear Analysis: Hybrid Systems 22, 2016), read in a copy
of the accepted manuscript on 2026-12-15: Def. 3.1, Thm. 4.1, Thm. 4.2, Sec. 6.
`reissig2017feedback` (IEEE TAC 62(4), 2017), Sec. VI-B: Thm. VI.4, Cor. VI.5, Example VI.6.
**Code:** {mod}`ddma.core.controller.measurement`, with {func}`~ddma.core.build_measured_abstraction`,
{class}`~ddma.core.BoxMeasurement` and {class}`~ddma.core.MeasuredController`; delays:
{mod}`ddma.methods.short_delays`. Theory
register: [R-0075](../theory/R-0075.md), [R-0267](../theory/R-0267.md) (delays). Reproductions:
`reproductions/nahs2016_liu.py`, `reproductions/nahs2016_liu_delay.py`.
Examples: `examples/measured_cruise.py`, `examples/short_delay_car.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.measured.reading_cells.horizon`), without delays: the shared entries with a reading
  error are discrete-time models, inside whose step no input can change.

## System class

The system is $x^+ \in F(x, u)$, or $\dot x = f(x, u)$ sampled with period $\tau$, with the
disturbance inside $F$. The controller does not read $x$. It reads
$\hat y = x_I + v$, where $I$ are the measured coordinates and $v$ lies in a box $V$ of
errors. Coordinates outside $I$ are not measured. Liu and Ozay read the whole state with
$|e| \le \varepsilon$ componentwise, and they also allow a round-trip delay $r$. Reissig et
al. allow any measurement map $P_2$, which may land in a different space.

## Assumptions

The successor oracle must contain every successor of every state of the boxes it is asked
about (as for every grid in ddma). The error box $V$ must contain every error the sensor
makes: this is an assumption on the sensor, which ddma cannot check.

## Abstraction and relation

The abstract state is the cell the controller reads.
- **Start of a step.** The states that may be read in a cell $\Omega$ are the cell widened
  by the error. On an unmeasured coordinate they are the whole range of $X$.
- **End of a step.** Their successors are widened by the error again. Every reading cell
  that meets the widened box is a successor of $\Omega$.
- **Disabled pairs.** A pair whose successors may leave $X$ is disabled.
- **Relation.** "$x$ may be read in $\Omega$", the composition $\hat Q = Q \circ P_2$, is a
  feedback refinement relation (R-0075, item 3).

For a symmetric error box this is the discrete-time counterpart of Liu and Ozay's Def. 3.1
with $\gamma_1 = \gamma_2 = \varepsilon + \eta$, without delay. Their transitions use exact
trajectories between lattice points; ddma uses over-approximating boxes on a grid of
readings (R-0075, item 4).

**Pitfall** (Reissig et al., Example VI.6). Widening only the successors, while the
controller keeps using the cells of the state, is not sound. The start of the step must be
widened too.

## Delays shorter than a period

The input chosen from a reading starts to act a little later, at an unknown moment $r_k \in [\underline r, \overline r]$ after the
reading. Until then the old input goes on. So the next state depends on two inputs.

```python
import numpy as np
from ddma.core import Box, BoxMeasurement, build_measured_abstraction, cells_inside
from ddma.methods.interval_reachability import ode_flow
from ddma.methods.late_readings import late_safety
from ddma.methods.networked_control import NetworkDelays
from ddma.methods.short_delays import MonotoneFlow, ShortDelay, SwitchedInputOracle, input_pairs


def field(x, u, w):  # a gap, an input and an unknown push
    return u + w


X, U = Box([0.0], [12.0]), np.array([[-1.0], [0.0], [1.0]])
flow = MonotoneFlow(
    lambda t: ode_flow(field, t), eps=[0], input_signs=[0], delta=[0], W=Box([-0.2], [0.2])
)
oracle = SwitchedInputOracle(flow, tau=1.0, delay=(0.0, 0.5))  # up to half a period late
gap = build_measured_abstraction(oracle, BoxMeasurement(1, 0.2), X, input_pairs(U), [60])
c = late_safety(ShortDelay(gap, U), NetworkDelays(0, 0), cells_inside(gap, X), initial_input=1)
c.guaranteed([[6.0], [0.1]])
```

- **Boxes.** The successor oracle takes pairs (old input, new input). While the switch may happen, the input may take any
  value between the two. For a monotone system with one input this gives the smallest possible box (R-0267, item 2).
- **Game.** The controller remembers the old input ({class}`~ddma.methods.short_delays.ShortDelay`). This works for grids,
  reading cells, knowledge boxes and lost readings. Whole periods of delay are added with `NetworkDelays`.
- **The source's form** (Thm. 4.2) forgets the old input and widens the start of a step by $\overline r M$, $M$ the largest speed:
  {class}`~ddma.methods.short_delays.WidenedStartOracle`. Its next reading comes one period after the new input starts. The same
  clock with memory is `clock="restart"`.

What a short delay costs, in `examples/short_delay_car.py` (the car following of [Yang and Ozay 2021](yang2021missing.md),
one input per second):

| new input starts after | exactly $r$ | anywhere from 0 to $r$ |
|---|---|---|
| 0 s | 85.3 % | 85.3 % |
| 0.1 s | 83.5 % | 83.5 % |
| 0.2 s | 81.7 % | 81.7 % |
| 0.5 s | 75.7 % | 75.7 % |
| 1 s (a full period) | 59.5 % | 0 % |

Until now every delay counted as a full period: 59.5 %.

## Main results

- Reissig et al. 2017, Thm. VI.4 and Cor. VI.5: a controller of the abstraction for
  $\hat Q$, fed a cell that contains the reading, solves the concrete problem with
  measurement errors.
- Liu and Ozay 2016, Thm. 4.2: the same for LTL without the next operator, in continuous
  time with a delay, under
  $\gamma_1 \ge rM + \varepsilon + \eta$, $\gamma_2 \ge \varepsilon + \eta$ and
  $\delta \ge (r + \Delta) M / 2 + \varepsilon + \eta$.
- The labels: a reading cell is safe, or in the target, only if every state that may be
  read there is. This is done by {func}`~ddma.core.cells_inside` and
  {func}`~ddma.core.label_readings`.

## Guarantee

{attr}`MeasuredController.guarantee <ddma.core.MeasuredController.guarantee>` gives the
claim `SpecificationSatisfied`. From every state whose first reading falls in a winning
cell, the loop that reads with errors keeps the specification. The claim holds at
the sampling instants and is published (R-0075). Between samples, see
{mod}`ddma.core.guarantee.intersample`.

## Complexity

The cost is the same as a grid on the reading space $X_I + V$, which is smaller than the
state grid when coordinates are left unmeasured. There is one oracle call per reading cell
and input.

## What ddma found

- **Liu and Ozay's threshold is reproduced** (`reproductions/nahs2016_liu.py`). On their
  cruise example a controller exists up to an error of 0.22 and none from 0.23 on. The
  source reports realizable for $\le 0.2$ and unrealizable for $\ge 0.25$. The input grid
  and the reachability method are ddma's own, since the source does not state them.
- **An unmeasured coordinate can make the controller useless** (`examples/measured_cruise.py`,
  case (d)). On the TAC 2024 cruise example, leaving the leader's speed unmeasured lets it
  be anything in [5, 25] m/s at every step for a controller without memory, so the gap may
  change by 14 m per step. No controller exists, while reading the gap with 0.1 m error and
  both speeds keeps 25.3 % of the states (26.8 % with exact readings). Memory of past
  readings recovers part of it ({doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`).
- **The error costs about two cells of margin per step.** An error the size of one gap cell
  (0.5 m on a 0.5 m grid) already leaves no controller on that example.
- **A controller that remembers its last input tolerates longer delays** (`reproductions/nahs2016_liu_delay.py`). On the
  cruise example with a period of 0.5 s, the form of Thm. 4.2 has a controller for delays up to 0.125 s in ddma. The source
  reports one for 0.15 s and none from 0.2 s on. Remembering the old input gives 0.255 s on the same clock. With readings every
  0.5 s there is a controller for every delay up to the full period, and at 0.2 s it still wins 3,189 of the 3,226 cells won without a
  delay.
- **The cruise control of the TAC 2024 paper** (as in the item above), with a gap reading error of 0.1 m and 90 x 90 x 30 cells, wins 25.3 % of the start
  states without a delay and none one full period (0.7 s) late. A switch anywhere from 0 to 0.05 s still gives 24.2 %, up to 0.07 s
  23.9 %, and up to 0.1 s none. A switch at exactly 0.1 s gives 23.3 %, and at exactly 0.35 s none. So on this grid not knowing the
  moment costs more than the delay itself. (`examples/short_delay_cruise.py`,
  old input 0. The delay is put into the paper's one-step model, where the follower's input counts through its average over the period; with another
  model of the time between the readings the percentages change.)
- **In the comparison** (batch H2, task `output_safety_control`, entries with a reading error
  `sets["V"]`; table on {doc}`reduced-control </methods/reduced-control>`): the reading-cell
  grid with a finite horizon (`ddma.measured.reading_cells.horizon`, robust safe labels,
  {func}`ddma.safety_horizon`) certifies every test state of the two-zone thermal cell read
  with an error of 0.1, and none of the 7-state building (6·4⁶ reading cells are too coarse
  for a 1 °C band, as for the full-state grid with exact readings), where the reduced-model
  controllers of R-0038 / R-0083 certify up to 38 %. On the thermal cell an error of 0.8
  leaves no controller: one input must then suit states at opposite corners of the band.

## Gaps

- Short delays: the controller does not learn when the input switched; the goal is checked at the readings (the margin for the times
  between them is R-0267, item 8, applied by hand in the reproduction); flows need a model in continuous time.
- Delays of whole periods and lost readings, together with measurement errors: [Yang and Ozay 2021](yang2021missing.md).
- Linear or nonlinear output maps, and error sets that are not boxes: the
  {class}`~ddma.core.Measurement` protocol leaves room for them.
- Readings with memory: done in CR-6 step 2, {doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`.
- The "Not yet reproduced" rows in `docs/REPRODUCTION.md` (the threshold for delays, Fig. 4 maps, timings).
