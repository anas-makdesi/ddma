# One controller per part from the goals of the others (Saoud, Girard and Fribourg 2021)

**Source:** `saoud2021contract` (IEEE TAC 66(3), 2021, pp. 1055-1070; read as HAL hal-02132070v2), Defs. 1 to 4, Thms. 1 and 2, Props. 1 to 5,
Sec. V. Theory register [R-0240](../theory/R-0240.md).
**Code:** {func}`ddma.methods.promise_search.one_pass`, and `sees` in {func}`~ddma.methods.promise_search.find_promises` and
{func}`~ddma.methods.promise_control.control_part`; reproduction `reproductions/tac2021_saoud.py`; tests `tests/test_promise_search.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks ask for one controller of a whole system, not for one controller per part with promises between the parts.

## Problem

A building with many rooms, or 20 vehicles on a ring road. One controller for everything is too large to compute. Give each part its own controller, which
sees its own part and perhaps some neighbours.

## Idea

Each part assumes that the others are anywhere in their goals, and computes the largest set of states from which it can stay in its own goal. If no set is empty, the
controllers work together. This takes one pass over the parts. What the controller reads of its neighbours matters: it can react to a cold neighbour
instead of preparing for the coldest and the warmest one at once.

## Assumptions and guarantee

`one_pass` works in discrete time: discrete-time parts with `successor_box`, a linear coupling, bounded goals. All promises hold for ever from the start states in
`controllers[i].winning`. An empty set says nothing about smaller promises: {func}`~ddma.methods.promise_search.find_promises` searches for them.

**Differences from the source.** The source is in continuous time. Its parts may have different sampling periods, the goals also hold between the
samples, and the model of a part includes how the neighbours move that its controller reads. In ddma's library function the parts step together,
and a neighbour may be anywhere in its promise at the next step. The reproduction script does follow the source for the rooms and the vehicles.

## Use

```python
import numpy as np

from ddma.core import Box, LinearCoupling, LinearSystem, interconnect
from ddma.methods.promise_search import find_promises, one_pass

part = LinearSystem(  # x+ = 1.2 x + u + 0.5 (other part)
    [[1.2]],
    [[1.0]],
    E=[[0.5]],
    state_space=Box([-1], [1]),
    input_space=Box([-0.4], [0.4]),
    disturbance=Box([-1], [1]),
)
net = interconnect(
    [part, part],
    names=["left", "right"],
    reads="state",
    disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]),
)
goals = [Box([-1], [1])] * 2
push = [np.linspace(-0.4, 0.4, 81)[:, None]] * 2
one_pass(net, goals, push, cells=200).found  # False: 0.5 from the other part beats the input 0.4
find_promises(net, goals, push, cells=200).shares  # (0.55, 0.55)
```

## Reproduction

**Table II**, four rooms in a ring, 5 cells per room, 3 inputs: share of the states from which the goals can be kept.

| controller sees | paper | ddma |
|---|---|---|
| all rooms (one controller) | 99 % | 98.6 % |
| its room and both neighbours | 98 % | 83.0 % |
| its own room | 0 % | 0 % |

The middle row does not come out. ddma counts the states of the building from which all four controllers work. Room by room the shares are 100, 85.6, 100 and
90.4 %, on average 94 %. A possible reason is what a controller expects of its neighbours' heaters
during the step. ddma allows every input in $[0, 0.6]$, as in eq. (4) of the source. If the neighbours always heat at least 0.1, the share is 89.8 %, and with
at least 0.2 it is 98.6 %, which would fit the printed value. The source does not say this, nor how it counts. The order of the three rows is the same.

**What the search adds.** With the neighbours held during a step and 50 cells per room, rooms that see only themselves fail in one pass: rooms 2 and 4 have no
good start state. `find_promises` succeeds with the same information. Rooms 1 and 3 promise a little more than their goals ask for, $[17.125, 21.875]$ instead of
$[17, 22]$ and $[19.2, 22.8]$ instead of $[19, 23]$, and then rooms 2 and 4 can keep their whole goals. This is another
model than that of Table II (there the neighbours move during a step), so it does not contradict its 0 %.

**20 vehicles** on a ring road (Figs. 7 and 8), distances at least 10 m and speeds from 0 to 15 m/s, each vehicle sees the speed of the one in front.
With the same period of 2 s, distances stay between 30 and 67 m and become nearly equal, 48 to 55 m, as in Fig. 7. With periods from
1.9 to 5.8 s all goals hold too, the vehicles drive more slowly and the distances stay unequal, 39 to 102 m, as in Fig. 8. The start of the runs is not printed, so the curves
differ.

## Known issues

- The integration error of the rooms and vehicles in the reproduction script is not bounded (steps of 1/40 of a period).
- Several sampling periods and goals between the samples are in the script only, not in the library function.
