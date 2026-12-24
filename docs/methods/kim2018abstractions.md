# Kim, Arcak, Zamani 2018: abstractions built from modules

**Source:** `kim2018abstractions` (Kim and Arcak, preprint arXiv:1807.09973v1), the open extension of `kim2018constructing` (Kim, Arcak and
Zamani, HSCC 2018), whose text is not openly available and was not read. The predecessor used by the controllers is that of
`kim2019flexible` (CAV 2019). **Code:** {mod}`ddma.methods.modular_abstraction`, {mod}`ddma.numerics.decision_diagrams`; tests
`tests/test_modular_abstraction.py`, `tests/test_decision_diagrams.py`; reproduction `reproductions/arxiv2018_kim.py`. **Theory:**
[R-0160](../theory/R-0160.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.modular_abstraction.safety`, `ddma.modular_abstraction.reach`).

## Idea

A grid over all states and inputs of a system grows exponentially with their number. Six states with 32 cells each and four values for each of six
inputs give $4.4 \cdot 10^{12}$ pairs of a cell and an input, too many to visit.

But the next value of each state usually depends on few numbers. If six rooms influence each other only through the average temperature $l$,
then $x_1^+$ depends on $x_1$, $u_1$ and $l$. The method cuts the system into such pieces, called **modules**, grids each on its own, and connects
the results. Nine modules with at most three inputs replace one with twelve.

Two operations connect modules. **Composition** joins the output of one to the input of another, in series, or puts them side by side, in parallel. **Hiding** forgets an inner quantity
such as $l$. Both keep the relation between the finite model and the real system, so the result needs no new proof.

One point needs care. A module may refuse inputs, for example a square root refuses negative numbers. If a module can send it *some* negative number, the composition must refuse, even if other
outputs would be fine. *Example:* $y$ is within 2 of $x$, and $z = \sqrt y$. For $x = -1$ the value $y = 1$ is possible and fine, but so is $y = -1$. Only $x \ge 2$ is safe.

## What ddma builds

```python
import numpy as np
from ddma.core import Box
from ddma.methods.modular_abstraction import Module, Wire, modular_abstraction

# two rooms that are heated separately and exchange heat through their average m
modules = [
    Module.monotone(["x1", "x2"], "m", lambda z: z.mean(axis=1)),
    Module.monotone(["x1", "m", "u1"], "x1'", lambda z: z @ [0.8, 0.15, 1.0]),
    Module.monotone(["x2", "m", "u2"], "x2'", lambda z: z @ [0.7, 0.25, 1.0]),
]
temperature, heater = Wire.grid(-1, 1, 20), Wire(values=[-0.2, 0, 0.2])
wires = {"x1": temperature, "x2": temperature, "m": temperature, "u1": heater, "u2": heater}
abstraction = modular_abstraction(modules, wires, states=["x1", "x2"], inputs=["u1", "u2"])
controller = abstraction.reach_avoid(Box([-0.2, -0.2], [0.2, 0.2]))
x = [0.9, -0.7]
controller.contains([x]), controller.steps_bound([x]), controller(x)
```

A module is given by its input and output wires and a box around its outputs for each box of inputs: from a function that is monotone in each input
({meth}`Module.monotone <ddma.methods.modular_abstraction.Module.monotone>`), from bounds on its slopes
({meth}`Module.lipschitz <ddma.methods.modular_abstraction.Module.lipschitz>`), or from any function that returns boxes. A wire is an interval cut into cells, also an angle, or a list of values.

The finite model is kept as **decision diagrams**, graphs that store equal parts once, as in the sources. The usual Python library for them, `dd`, has a ready-made compiled version for Linux only, so ddma has its own small one, usable for other methods.

The controllers never need the full transition relation. To find the inputs that surely lead into a set, ddma goes through the modules backwards, one after the
other. The CAV paper does this for modules in parallel; ddma also does it in series [elementary].

## Guarantee

If the box of each module is right, "the state lies in the cell" is a feedback refinement relation from the connected system to the finite model, and the controllers keep the state in the safe set
for ever, or reach the target without entering the sets to avoid, at every sampling instant. Limits of rounding at the border of the grid: R-0160.

## What ddma found

1. **A shared quantity should be hidden once.** The source hides the average separately for each of the six states. This forgets that all six see the *same* average. Hiding it once, at the end, leaves
   24 % fewer transitions in the source's example and 12 % fewer with four states, where a safety controller then wins 61,292 cells in place of 59,796. It is the default in ddma (`share_inner=True`);
   counting all transitions takes longer that way.
2. **Grids of finite size.** The theorems ask that every value lies in some cell. A bounded grid cannot do this for a system on an unbounded space, and then they can fail. What is needed is weaker, and the
   source's algorithm ensures it, because it refuses steps that leave the grid (R-0160, item 4).
3. **The vehicle of the CAV paper.** The printed target $[-0.4, 0.4]^2$ gives 73,728 cells, not the printed 131 thousand; $[-0.5, 0.5]^2$ gives exactly 131,072.

## Results

| example | source | ddma |
|---|---|---|
| six states, transitions | $8.80 \cdot 10^{14}$ | $8.75 \cdot 10^{14}$; $6.63 \cdot 10^{14}$ with the average hidden once |
| same, time to build | 365 s (2018 laptop) | about 11 s |
| same, stay in the lower half of every state | not in the source | 12.9 of 16.8 million cells win, about 40 s |
| vehicle, $128^3$ cells, target $[-0.5, 0.5]^2$ | 631 thousand winning cells | 670,424 |

The first number needs a word. The preprint cuts $[0, 32]$ into 32 bins and gives two ranges for its logistic function. With those bins, the range $[0, 31]$ gives $8.9 \cdot 10^{14}$ and the range $[0, 32]$ gives $1.0 \cdot 10^{15}$, or $1.4 \cdot 10^{15}$ when
cells that only touch count. The number in the table belongs to cells around 0, 1, ..., 31 and the range $[0, 31]$. It was chosen because it comes closest to the printed one. For the vehicle, the source's sampling and the rule for cells that only touch are not stated, and the difference of 6 % is not explained.

**Against ddma's other methods.** On the shared benchmarks each state coordinate is one module, with the box images of `ddma.jacobian_image` (Anas Makdesi's bounded-derivative method with a known model) on the
same grid. The winning cells and the number of transitions are the same on all 15 entries, as they must be; what changes is the work:

| entry, quick grid | evaluations of the model | time |
|---|---|---|
| `vehicle_reach_ajeleye` | 4,817,435 to 183,505 | 1.3 s to 0.08 s |
| `thermal_two_zone` | 672,400 to 67,240 | 0.32 s to 0.03 s |
| `lorenz_tac` | 941,192 to 1,081,266 | 0.3 s to 2.0 s |

So the method pays when each state depends on few others. For the Lorenz system one coordinate depends on everything and decision diagrams cost more than arrays.

## Complexity

One table per module, exponential in the number of *its* inputs only. The size of the decision diagrams has no useful bound in advance: it depends on the system and on the order of the variables
(option `order`).
