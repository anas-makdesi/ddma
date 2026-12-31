# Controllers that read with an error

By default a ddma controller reads the exact state. Real controllers read sensors: a
distance with an error of a few centimetres, and some quantities not at all.
{mod}`ddma.core.controller.measurement` builds abstractions and controllers for that case. For the math
see [R-0075](../theory/R-0075.md); for the method page see
[Liu and Ozay 2016](../methods/liu2016finite.md).

## In short

- The controller reads $\hat y = x_I + v$, with $v$ in an error box $V$ and $I$ the measured
  coordinates. This is {class}`~ddma.core.BoxMeasurement`.
- The abstraction lives on a grid of *reading cells* over $X_I + V$. The error is paid
  twice per step: once on the states that may be read in a cell, and once on the next
  readings.
- A coordinate that is not measured may take any value of its range at every step.
- Safe and target cells must be labelled robustly: every state that may be read in the cell
  must lie in the set. Use {func}`~ddma.core.cells_inside` or
  {func}`~ddma.core.label_readings`.

```python
import ddma
from ddma.core import BoxMeasurement, MeasuredController, build_measured_abstraction, cells_inside

# gap read within 0.1 m, follower speed exactly, leader speed exactly
meas = BoxMeasurement(3, [0.1, 0.0, 0.0])
abst = build_measured_abstraction(oracle, meas, X, inputs, [90, 90, 30])
ctrl = ddma.safety(abst, cells_inside(abst, X))
mc = MeasuredController(ctrl)
u = mc(reading)  # one allowed input for the reading
mc.guarantee  # SpecificationSatisfied("safety"), R-0075
```

`oracle` is any successor oracle on states ({mod}`ddma.core.bound.oracles`). The examples use
{class}`ddma.methods.interval_reachability.MonotoneReachability`.

## One record for what the controller sees

{class}`~ddma.core.Observation` puts three things together: the sensor, which readings get lost, and how late the
others come. Everything that takes a sensor also takes this record.

```python
from ddma.core import Box, BoxMeasurement, Observation, ReadingLosses

seen = Observation(BoxMeasurement(1, 0.3), losses=ReadingLosses.in_a_row(1))
seen.possible_states([[19.9]], [[19.9]], Box([10.0], [30.0]))  # the state is in [19.6, 20.2]
seen.describe()
```

- The sensor may be a {class}`~ddma.core.NoisySensor` whose noise has a hard limit, for example a uniform one. The
  methods on this page then use only the limit. Noise without a limit, such as a normal law, is refused here and handled in
  {doc}`noisy-readings`.
- A method that cannot handle losses or delays refuses them and says what to use instead.
- `model.seen` and `controller.seen` tell what a finished model or controller was built for.

## Reaching a target, and knowing it

With a target, the controllers on this page guarantee **reached and known**: the controller names an
instant at which the system was in the target. The system may have been there before without the controller being able to
tell. A room of 20.1 degrees has reached "at least 20", but a thermometer that shows 19.9 and may be wrong by 0.3 does not prove it. See
[Concepts](../getting-started/concepts.md#reached-or-reached-and-known).

## What it costs (`examples/measured_cruise.py`)

These results are for the TAC 2024 cruise control on 90 x 90 x 30 cells. The percentage is
the share of true states from which the controller is guaranteed to keep the car in $X$:

| the controller reads | guaranteed |
|---|---|
| the exact state | 26.8 % |
| the gap within 0.1 m, both speeds exactly | 25.3 % |
| the gap within 0.5 m (one cell), both speeds exactly | 0 % |
| the gap within 0.1 m and its own speed; the leader's speed not at all | 0 % |

The last row is the limit of a controller without memory. The leader's speed may then be
anything in [5, 25] m/s at every step.

## When the model is learned through the same sensor

The abstraction above needs a successor oracle for the true state. If the model is itself learned
from readings, correct the data first ([data guide](data.md#data-read-by-a-sensor-with-an-error)).
The two corrections are independent. `examples/sensor_error_room.py` uses both.

## Controllers that remember their readings

{mod}`ddma.core.controller.knowledge` gives the controller a memory: a *knowledge box*, the box of
states consistent with every reading so far (idea of Majumdar, Ozay and Schmuck 2020; the
math is [R-0076](../theory/R-0076.md), the method page is
[Majumdar, Ozay and Schmuck 2020](../methods/majumdar2020abstraction.md)).

- At the first reading the box is the set of states that may be read in its cell. On the
  unmeasured coordinates that is their whole range.
- At each step the box is split into knowledge cells along the unmeasured coordinates. The
  pieces that cannot explain the next reading are dropped. For example, two gap readings
  0.7 s apart pin down the leader's speed of the step before. The leader may then change it
  by at most 1.4 m/s.
- The abstraction's states are these boxes, and only those reached from the start are
  built. The controller updates its box from each reading cell exactly as the abstraction
  does, so its boxes are a run of the abstraction. The true state is always in the box.

```python
import ddma
from ddma.core import BoxMeasurement, KnowledgeController, build_knowledge_abstraction

meas = BoxMeasurement(3, [0.1, 0.0], measured=(0, 1))  # gap, own speed; leader not read
abst = build_knowledge_abstraction(
    oracle, meas, X, inputs, [90, 90], [90, 90, 40], first_inputs=(3,)
)
ctrl = ddma.safety(abst, abst.inside(X))
kc = KnowledgeController(ctrl)
kc.guaranteed(states, first_input=3)  # True where the loop is guaranteed
run = kc.closed_loop(x0, plant, 300, first_input=3)
```

At the start the controller knows nothing about the leader's speed. In the cruise example
no start box is winning, since a leader 10 m/s faster than the follower would open the gap
beyond 50 m. The controller therefore applies one blind input ($a = 0$) and acts from the
second reading on (`first_inputs`, `first_input`).

Results of `examples/knowledge_cruise.py`, for the same cruise control with the leader's
speed unmeasured:

| controller | guaranteed |
|---|---|
| without memory | 0 % |
| knowledge boxes, from the first reading | 0 % |
| knowledge boxes, after one blind step (a = 0) | 14.9 % |
| reads every speed (for comparison) | 25.3 % |
| exact state (for comparison) | 26.8 % |

Treating an estimate of the leader's speed as a noisy reading does not work. The estimate
from two gap readings has an error of up to 1.69 m/s. The memoryless construction above pays
that error twice per step, and gives 0 % even for an error of 0.7 m/s. The knowledge box
pays the error only once.

## Controllers that act on an estimate

An estimator turns all readings so far into one estimate. For ddma it has to answer three questions: how does it start, how does a new reading change it, and which true states still fit it? A controller may trust it when *the estimate stays right*: if the true state fits now, it fits after the next step too ({class}`~ddma.core.Estimator`).

| estimator | how it is known to be right |
|---|---|
| {class}`~ddma.core.LinearEstimator` | an observer for a known linear system; ddma proves its largest error ([R-0349](../theory/R-0349.md)) |
| {class}`~ddma.core.BoundedErrorEstimator` | any observer; you give its largest error, and the guarantee names it as an assumption |
| {class}`~ddma.core.LastReading` | the last reading alone, as in the first part of this page |
| {class}`~ddma.core.KnowledgeEstimator` | the knowledge boxes above |

{func}`~ddma.core.build_estimate_abstraction` puts a grid on the estimates. There are two ways to say where the next estimate can be:

- *The estimate is a sensor with an error* (`follow=False`): anywhere near a possible next state. This works for every estimator, but the error is paid twice in each step ([Apaza-Perez et al. 2021](../methods/apazaperez2021symbolic.md)).
- *Follow the estimate* (`follow=True`, the default when the estimator allows it): the new estimate is the old one, moved by the input and corrected by a reading. The correction is small, so far fewer estimates are possible (`R-0257`; for piecewise affine systems Mickelin, Ozay and Murray 2014).

For the cruise control with the leader's speed unmeasured (`examples/estimated_cruise.py`; the leader changes its speed by at most 1 m/s² there, so the shares are not comparable with the tables above):

| controller | guaranteed |
|---|---|
| estimate as a sensor | 0 % |
| estimate followed | 24.4 % |

The guarantee starts when the first estimate is right. {meth}`~ddma.core.LinearEstimator.settling_steps` says how many steps an observer needs from a rough guess; these steps are driven without a guarantee.

## Readings that come late or not at all

{mod}`ddma.methods.late_readings` takes any of the abstractions above except grids of estimates. A reading may arrive some periods late,
an input may act some periods late, and readings may be lost in a pattern such as "never two in a row"
({class}`~ddma.core.ReadingLosses`). In a car-following example 85.3 % of the starts are guaranteed when every
reading comes at once, 59.5 % when readings come up to one second late, and 85.3 % when one may be lost
but not two in a row. See [Yang and Ozay 2021](../methods/yang2021missing.md) and
[R-0266](../theory/R-0266.md). For exact states without disturbance:
[Zamani et al. 2018](../methods/zamani2018symbolic.md).

A delay shorter than a period, for example the time the controller needs to compute, does not have to count as a full
one. {mod}`ddma.methods.short_delays` lets the old input act until an unknown moment within the period and then the new
one; the controller remembers the old input. See [Liu and Ozay 2016](../methods/liu2016finite.md) and
[R-0267](../theory/R-0267.md).

## Not built yet

- Error sets that are not boxes.
- Other knowledge families: unions of boxes, the window of the last readings, KAM's
  partition refinement.
- Controllers that keep a probability distribution over the state (wave 6).
