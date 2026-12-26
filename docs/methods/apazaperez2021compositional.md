# Bringing every part of a network into its target, part by part (Apaza-Perez and Girard 2021)

**Source:** `apazaperez2021compositional` (IEEE CDC 2021, pp. 2008-2013; read as HAL hal-03349984v1), Defs. 1 to 4, eqs. (1) to (7),
Alg. 1, Thms. 7 and 10, Sec. V. Theory register [R-0239](../theory/R-0239.md), item 5.
**Code:** {mod}`ddma.methods.attractivity_contracts` ({func}`~ddma.methods.attractivity_contracts.attractivity_contracts`), and
{mod}`ddma.methods.promise_control` ({func}`~ddma.methods.promise_control.control_part`) for controllers of one part with any promise;
reproduction `reproductions/cdc2021_apazaperez.py`; tests `tests/test_promise_control.py`.

Contracts with a time limit are explained in {doc}`../guides/composition`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks ask for one controller of a whole system, not for one controller per part with promises between the parts.

## Problem

Four rooms, two controllers (the set-up of the paper). Each controller sees two rooms and knows that the others also try to get to 20 degrees. Bring all rooms
into $[19, 21]$ and keep them there. A controller that prepares for neighbours anywhere between 16 and 24 degrees for ever cannot do
it: with both neighbours at 24, a room without heating stays at about 23.

## Idea

First, each part finds the smallest zone around its target in which it can stay with *any* neighbour. After some steps everybody is in this
zone. From then on, the neighbours are closer to the target, so each part can reach a smaller zone, and so on. The guarantee is a
timetable for each part: "in zone 0 from step $T^0$ on, in zone 1 from step $T^1$ on, ...".

## Assumptions

- Discrete time, parts with `successor_box` (bounds of one step), bounded state sets.
- The parts read each other's states through a linear coupling. The inputs belong to the parts.
- Every controller sees the state of its own part only. It needs no clock.

## Guarantee

From every state of the basins, the closed loop keeps the timetables. ddma proves this again after the search, from the final
controllers ({meth}`~ddma.methods.attractivity_contracts.CellController.follow`), so a mistake in the search could not go unnoticed. The
controllers can be put back into a network and checked with {func}`ddma.core.check_contracts`. When the zones stop shrinking before they
reach the targets, `found` is False. This does not prove that no controller exists.

## Use

```python
from ddma.core import Box, LinearCoupling, LinearSystem, interconnect
from ddma.methods.attractivity_contracts import attractivity_contracts

room = LinearSystem(  # x+ = 0.7 x + u + 0.25 (other room), degrees away from 20
    [[0.7]],
    [[1.0]],
    E=[[0.25]],
    state_space=Box([-4], [4]),
    input_space=Box([-0.3], [0.3]),
    disturbance=Box([-4], [4]),
)
net = interconnect(
    [room, room], disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]), reads="state"
)
heat = [[-0.3], [0.0], [0.3]]
r = attractivity_contracts(net, [Box([-1], [1])] * 2, [160] * 2, [heat] * 2)
r.found  # True
r.steps  # from which step on both rooms are in zone 0, 1, ...
[r.attractor_box(0, k).hi[0] for k in range(r.rounds + 1)]  # the zones of room 1
```

## Complexity

One grid per part. Each round solves, per part, about $\log_2$ of the number of distances safety and reachability games on that grid. The
number of parts adds up; their grids are never multiplied.

## Reproduction

Section V: four rooms, 100 cells per room, 5 inputs per heater. The paper reports 6 rounds and shows the zones in Figure 1.

| | rounds | last zone of rooms 1 and 2 | time |
|---|---|---|---|
| paper (Fig. 1) | 6 | about $[19.2, 20.85]$ | 45 s |
| ddma, every room a part of its own | 6 | $[19.20, 20.80]$ | 0.1 s |
| ddma, two parts with two rooms each | 3 | $[19.04, 20.96]$ | 6 s |

All seven zones and the basin of Figure 1 come out, to about one cell, when **every room is a part of its own**. Then a room only knows that
*both* rooms next to it are in their current zones, also the one in the same part. With the two parts of the text, a controller sees both of its rooms, and 3 rounds are enough; more start states
are won too (87.6 % instead of 71.6 %). So the figure seems to come from an abstraction that treats the rooms of a part one at a time. The
paper does not say this, but it takes its abstractions from Meyer, Girard and Witrant 2018 ({doc}`meyer2018compositional`), where small models treat some states like disturbances.
The last zone of the figure is smaller than the target requires. It comes out when the distance is measured to 20 degrees (`aims`), although the paper asks for a distance that is zero in all of
$[19, 21]$. With such a distance the first six zones are the same and the last one is $[19.04, 20.96]$.

## Limits

- ddma holds the neighbours' values constant during one step. In the four rooms they move, and the simulation of the paper's continuous model is a test, not a proof.
- The neighbours' zones enter through the boxes around them.
- Dynamics or couplings that are not linear: the part may be nonlinear, the coupling may not.
- One target box per part. The order of the rounds is that of the source, all parts at the same time.
