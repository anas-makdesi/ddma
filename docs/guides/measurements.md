# Controllers that read with an error

By default a ddma controller reads the exact state. Real controllers read sensors: a
distance with an error of a few centimetres, and some quantities not at all.
{mod}`ddma.core.measurement` builds abstractions and controllers for that case. For the math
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
mc.guarantee     # SpecificationSatisfied("safety"), R-0075
```

`oracle` is any successor oracle on states ({mod}`ddma.core.oracles`). The examples use
{class}`ddma.methods.interval_reachability.MonotoneReachability`.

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
anything in [5, 25] m/s at every step. A controller that remembers the last readings can
estimate it from the change of the gap; that is the next step of CR-6.

## Not built yet

- Delays and dropped packets.
- Output maps other than reading coordinates.
- Error sets that are not boxes.
- Controllers with memory of the readings.
- Controllers that keep a probability distribution over the state (wave 6).
