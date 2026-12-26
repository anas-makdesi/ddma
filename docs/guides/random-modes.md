# Random modes: parts that fail or switch by chance

A fan that fails, a motor that loses one winding, a road that is dry or icy: the system has a *mode* that changes at random, and in
each mode it moves differently. The controller sees the mode. This page shows how to get a finite model and a guaranteed
probability for such a system with **any** method of ddma that abstracts a random system on cells. The proofs are on [R-0284](../theory/R-0284.md) and
[R-0285](../theory/R-0285.md); the system is the discrete-time stochastic hybrid system of `abate2008probabilistic`, Def. 1.

## A fan that fails more often when it is hot

The room warms up by itself. The fan can be set between 0 and 1. At $x$ degrees it fails within a step with the chance
$0.01 + 0.005 (x - 20)$, so 1 % at 20 degrees and 6 % at 30. A broken fan is repaired within a step with the chance 0.3.

```python
import numpy as np
import ddma
from ddma import core


def room(cooling):
    f = core.LinearSystem([[0.9]], [[-cooling]], core.Box([15], [45]), core.Box([0], [1]), c=[5.0])
    return core.StochasticSystem.from_nominal(f, core.GaussianNoise(std=[0.5]))


def chances(z, b, x, u):  # rows: states, columns: next mode
    broken = 0.01 + 0.005 * (x[:, 0] - 20) if z == 0 else np.full(len(x), 0.7)
    broken = np.clip(broken, 0, 1)
    return np.column_stack([1 - broken, broken])


system = core.JumpSystem(
    [room(3.0), room(0.0)],
    core.ModeChances(2, chances, monotone=True),
    modes=("works", "broken"),
)
grid = ddma.RectangularPartition.uniform([15], [45], [60])
inputs = core.FinitePointPartition([[0.0], [0.5], [1.0]])

model = core.random_mode_abstraction(
    system, lambda mode: core.interval_abstraction(mode, grid, inputs)
)
b = core.probability_bounds(model, 10, safe=core.Box([15], [35]))
b.at(system.state("works", [25.0]))  # 0.955, 0.987
```

From 25 degrees with a working fan the controller keeps the room below 35 degrees for 10 steps with probability at least 0.955. One thousand
simulated runs gave 0.965. With one interval for the chance of a failure, the same for all temperatures, the number is only 0.837.

`monotone=True` promises that every chance only rises or only falls in each coordinate. Then its smallest and largest value over a cell lie at corners
of the cell. For other chances give `bounds`, a function that returns bounds over boxes. ddma cannot check either promise and lists it as an
assumption of the guarantee.

## What the chances may be

| You know | Give |
|---|---|
| the chances, the same everywhere | `core.MarkovTransitions` |
| the chances up to intervals | `core.IntervalTransitions` |
| chances that depend on the state (or the input, `uses_input=True`) | `core.ModeChances` |
| nothing | `None` |

The controller may also influence the mode by a *switching action*, for example "repair now": the inputs of the first two and `n_inputs` of the
third. An input of the whole system is the vector $(b, u)$ of the action and the input.

If the state lands elsewhere in a step in which the mode changes, for example because a tank is emptied when its valve breaks, give the
system for this step as a reset: `resets={("works", "broken"): other_system}`.

## Which methods

The second argument of {func}`~ddma.core.random_mode_abstraction` is a function that abstracts one mode. These work, and are tested with random modes:

- {func}`~ddma.core.interval_abstraction`, also on {class}`~ddma.core.AdaptiveBoxPartition` and with noise from samples;
- {func}`~ddma.core.vector_input_abstraction` (inputs from a box; no resets) and {func}`~ddma.core.markov_abstraction` (known chances only);
- {func}`~ddma.methods.product_form.product_abstraction`, {func}`~ddma.methods.polytopic_abstraction.polytopic_abstraction`,
  {func}`~ddma.methods.polytopic_abstraction.set_valued_abstraction`, {func}`~ddma.methods.wasserstein_abstraction.wasserstein_abstraction`;
- {func}`~ddma.methods.target_point_abstraction.target_point_abstraction`,
  {func}`~ddma.methods.target_bundle_abstraction.target_bundle_abstraction`,
  {func}`~ddma.methods.target_set_abstraction.target_set_abstraction` (no resets).

Any other method that returns the relation of {func}`~ddma.core.interval_abstraction` on cells works too. A list with one abstraction per mode is also
accepted, and the methods may differ between modes. A disturbance in the worst case is allowed if it has the same set in all modes. With noise from
samples each mode needs its own share of the error probability: `alpha=0.05` in each of two modes gives a confidence of 0.90.

For a system without inputs and Gaussian noise {func}`~ddma.methods.density_gridding.mode_density_abstraction` gives one number with an error
({doc}`/methods/soudjani2013adaptive`). The source's own model of {doc}`/methods/rickard2023formal` is
{func}`~ddma.methods.jump_abstraction.jump_target_abstraction`.

## Goals

A set of $x$ means "in every mode". To name a mode use a product:

```python
works = core.ProductSet(
    (core.FiniteSet([[0.0]]), core.Box([20], [24]))
)  # mode 0 and 20 to 24 degrees
core.probability_bounds(model, 10, target=works)
```

Temporal goals ({mod}`ddma.synthesis.pctl`) take the same sets. Goals without a time limit take `horizon=None`
([R-0300](../theory/R-0300.md)):

```python
cool = core.probability_bounds(model, None, target=core.Box([20], [24]), safe=core.Box([15], [35]))
cool.at(system.state("works", [34.0]))  # 0.610, 0.842
```

From 34 degrees with a working fan the controller brings the room to between 20 and 24 degrees, at some time and without ever passing 35 degrees, with probability at least 0.610. One
thousand simulated runs gave 0.746. With `product="intervals"`, which multiplies the bounds of chance and landing, the number is 0.446. With 240 cells instead of 60 it is 0.721 (0.685 with multiplied intervals).

## Limits

- The finite model has as many copies of the grid as there are modes. All modes have the same dimension and the same cells.
- `product="shared"` is a little sharper when the chances depend on the state, and slower: it asks one question per cell. In the example above it changes nothing.
- Goals without a time limit need a finite model that says which states a run can stay in for ever.
  {func}`~ddma.methods.target_bundle_abstraction.target_bundle_abstraction` has none, and the other two target methods need `pilot` samples. Input vectors work with a time limit only.
- Refinement loops ({func}`~ddma.methods.goal_refinement.answer_goal`), relations with a distance $\varepsilon > 0$, and random modes in continuous time
  are not covered yet.
