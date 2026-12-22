# From a finite random model to the system

A finite random model ({doc}`stochastic`) gives probabilities about itself. This page is about what
they say of the random system it was built from ({doc}`random-systems`). The proofs are on the
theory page [R-0096](../theory/R-0096.md).

## Bounds on a probability

```python
import numpy as np
import ddma
from ddma import core

nominal = core.LinearSystem(
    [[0.9]],
    [[1.0]],
    core.Box([-2], [2]),
    core.FiniteSet([[-0.5], [0], [0.5]]),
    E=[[1.0]],
    disturbance=core.Box([-0.05], [0.05]),
)
system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
grid = ddma.RectangularPartition.uniform([-2], [2], [40])
inputs = core.FinitePointPartition([[-0.5], [0], [0.5]])

model = core.interval_abstraction(system, grid, inputs)
b = core.probability_bounds(model, 10, safe=core.Box([-1], [1]))
b.at([0.05])  # (0.935, 0.998)
b.guarantee.claim.conditions  # 'upper bound: for every controller'
```

From $x = 0.05$ the controller `b.controller` keeps the state in $[-1, 1]$ for 10 steps with
probability at least 0.935, whatever the disturbance does, and no controller gets above 0.998.
`b.controller.closed_loop(x0, rng, disturbance)` simulates it. For a target give `target=`, and
`avoid=` or `safe=` if needed.

- The noise must be independent from step to step, and the controller must see the exact state.
- A finer grid brings the two numbers closer.
- States outside the grid are one extra state of the model, about which nothing is assumed.
- The upper number covers the controllers named in the claim. If you give only some of the inputs,
  it covers only controllers that use those.
- For noise known only from samples, give `alpha`. The bounds then hold with confidence $1 - \alpha$
  over the samples, if you chose the grid and the inputs without looking at them. This is not a
  probability of the system, and ddma never multiplies the two.

## Unknown noise and a linear system

If the system is linear and the input can move the state in every direction, use
{func}`~ddma.methods.target_point_abstraction.target_point_abstraction`
({doc}`Badings et al. 2023 </methods/badings2023robust>`). It steers to target points, so the
probabilities depend on the input only and all cells share the same samples. Its result goes into
`probability_bounds` as above.

## Worst-case methods for a random system

Cut the noise off at a box and treat it as a disturbance. Every method of ddma for bounded
disturbances can then be used:

```python
bounded, p = core.with_bounded_noise(system, core.Box([-0.9], [0.9]))  # p = 0.9973
# ... find a controller for `bounded`; its guarantee is g ...
# core.bounded_noise_guarantee(g, p, 10): probability at least p**10 = 0.973
```

A larger box gives a larger $p$ and a harder problem. The number falls with the horizon, so nothing
is claimed for a goal without a time limit.

## One chain instead of bounds

{func}`~ddma.core.markov_abstraction` takes one distribution per cell and states how far it can be
from the system: with probability at least $1 - \delta$ per step the two stay in the same cell.
`probability_bounds` accepts it as well and moves both numbers by $1 - (1 - \delta)^N$. The bounds
are usually wider than those from intervals.
{func}`~ddma.core.smallest_delta` finds the smallest $\delta$ between two finite chains.
{func}`~ddma.core.lipschitz_error` gives the classical error bound $N \cdot h \cdot \mathcal L(S)
\cdot d$ from a Lipschitz constant of the density (`soudjani2013adaptive`).

## Testing a relation

`core.check_relation(model, rng=rng)` computes the law of the next cell at random states and tests
that the model allows it. It rejects, for example, a model built without the disturbance, one with a
lower bound that is too high, or a $\delta$ that is too small. A pass is not a proof.
