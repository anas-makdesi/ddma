# Promises that fit together, found by a search over their sizes (Eqtami and Girard 2019)

**Source:** `eqtami2019quantitative` (ECC 2019, pp. 536-541; read as HAL hal-02148745v1), Def. 3.3, Prop. 3.1, Thms. 4.1 and 4.2,
Algs. 1 and 2, Sec. V. Theory register [R-0240](../theory/R-0240.md).
**Code:** {mod}`ddma.methods.promise_search` ({func}`~ddma.methods.promise_search.find_promises`, {class}`~ddma.methods.promise_search.PromiseFamily`);
reproduction `reproductions/ecc2019_eqtami.py`; tests `tests/test_promise_search.py`.

Contracts between parts are explained in {doc}`../guides/composition`. The simpler one-pass method is on the page {doc}`saoud2021contract`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks ask for one controller of a whole system, not for one controller per part with promises between the parts.

## Problem

Each part of a network should stay in its own goal, for example room $i$ between 19 and 22 degrees. The parts disturb each other, and each
controller sees only its own part. What should each part promise to the others, so that every part can keep its promise?

## Idea

A small promise helps the neighbours, but may be hard to keep. Start with the smallest promises. Each part looks for the smallest promise that it
can keep while the others keep theirs. If a part has to promise less precisely, the others look again. The promises only grow, so this ends:
either in the smallest promises that fit together, or with the proof that none of the listed ones do.

ddma adds the opposite wish: promises as **large** as possible, so that the parts are restricted as little as possible. Usually there is no
largest choice. ddma takes the largest share $t$ such that every part gets at least $t$ of its goal, times a weight if you give
one, and then enlarges single promises as long as nobody else has to give way.

## Assumptions

- Discrete time, parts with `successor_box` (bounds of one step), a linear coupling between the parts, inputs that belong to the parts.
- Goals are bounded boxes. Every promise is the goal shrunk around its centre, or an own list of nested boxes or timetables.
- Every controller sees its own part. With `sees`, it also sees the present state of the parts that you name.

## Guarantee

If `found` is True, all promises hold in the network for ever, from every combination of start states. {func}`ddma.core.check_contracts` proves this again
from the controllers. If `found` is False, no choice among the listed sizes works on these grids with these inputs. Finer grids can still work.
(In principle the final check of the network could also fail, by rounding; then `reason` says so.)

## Use

```python
import numpy as np

from ddma.core import Box, LinearCoupling, LinearSystem, interconnect
from ddma.methods.promise_search import find_promises

part = LinearSystem(  # x+ = 1.2 x + u + 0.3 (other part): grows by 20 % a step without control
    [[1.2]],
    [[1.0]],
    E=[[0.3]],
    state_space=Box([-1], [1]),
    input_space=Box([-0.4], [0.4]),
    disturbance=Box([-1], [1]),
)
net = interconnect(
    [part, part], reads="state", disturbance_coupling=LinearCoupling([[0, 1], [1, 0]])
)
goals = [Box([-1], [1])] * 2
push = [np.linspace(-0.4, 0.4, 81)[:, None]] * 2
r = find_promises(net, goals, push, cells=200)
r.found, r.shares  # True, (0.8, 0.8): each part promises to stay within 0.8
find_promises(net, goals, push, cells=200, weights=[2, 1]).shares  # (1.0, 0.5)
```

`prefer="small"` gives the smallest promises, `starts=` the boxes from which the parts really start (then a promise need not hold from all its
states), and `r.closed_network()` the network with the controllers inside.

## Complexity

One small grid per part; the grids are never multiplied. A round computes at most a few controllers per part, and equal parts with equal neighbours share
them. The largest equal share needs about $\log_2$ of the number of sizes such searches.

## Reproduction

Section V, two rooms, 1000 cells per room and 21 inputs. $\delta_i$ is what is cut off from the goal of room $i$ on both sides (negative in the paper).

| | $\delta_1$ | $\delta_2$ | room 1 | room 2 |
|---|---|---|---|---|
| paper | $-1.3750$ | $-1.3620$ | $[23.3750, 23.6250]$ | $[21.3620, 21.6380]$ |
| ddma | $-1.3750$ | $-1.3620$ | $[23.3750, 23.6250]$ | $[21.3620, 21.6380]$ |

The largest equal shares are the whole goals in this example: $[22, 25]$ and $[20.005, 22.995]$ (whole cells). So both rooms can stay anywhere in their
goals, and the narrow bands of the paper are not needed for safety.

## Known issues

- Not regenerated: the curves of Fig. 1 step by step. ddma starts from the smallest cells around the middle and not from $\delta = -1.5$; the end is the same.
- A search over sizes knows only the shapes that you list. A valid promise of another shape is not found.
