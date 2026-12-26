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

## Inputs that can take any value

Above the controller has three inputs, and the upper number says nothing about a controller with more. If the input of your system can take any value in a box, keep it that way:

```python
nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-2], [2]), core.Box([-1], [1]))
system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[0.3]))
model = core.vector_input_abstraction(system, grid)
b = core.probability_bounds(model, 10, safe=core.Box([-1], [1]))
b.at([0.05])  # (0.985, 0.9997)
b.guarantee.claim.conditions  # 'upper bound: for every controller'
b.controller.choose([0.95], 0)  # an input vector
```

With the three inputs $-1, 0, 1$ the same system gets only 0.846, with five inputs 0.963. The room example on
[R-0269](../theory/R-0269.md) shows the effect by hand.

- **How it works.** The box of inputs is split where a better input may still hide. `tol` and `budget` say when to stop. They change how good the numbers are, not whether they hold.
- **`b.limit`**: no controller of the finite model guarantees more than this, so `b.limit - b.lower` is what the search may have missed. It is loose when the system has a disturbance, or when an extreme next state comes from the inside of a cell.
- **Size.** Made for one or two inputs. Each further input multiplies the number of pieces.
- **No time limit** (`horizon=None`) works too; the controller then uses the same input in a cell at every step.
- **Not yet:** noise known only from samples. Use numbered inputs there.
- **Costs** instead of probabilities: next section.

Goals with an order work too ({doc}`stochastic`, section on temporal logic): *first the gate, then the train, and never leave the track*. The automaton below is the memory of the controller. State 0 waits for the gate, state 1 for the train, state 2 is done.

```python
from ddma.core import read_hoa
from ddma.synthesis.random_goals import automaton_bounds

order = read_hoa("""HOA: v1
States: 3
Start: 0
AP: 3 "gate" "train" "track"
Acceptance: 1 Inf(0)
--BODY--
State: 0
[0&2] 1
[!0&2] 0
State: 1
[1&2] 2
[!1&2] 1
State: 2
[t] 2 {0}
--END--""")
sets = {
    "gate": core.Box([0.6], [1.0]),
    "train": core.Box([-1.0], [-0.6]),
    "track": core.Box([-1.0], [1.0]),
}
model = core.vector_input_abstraction(system, grid, tol=0.01)
b = automaton_bounds(model, order, sets)
b.at([0.05])  # (0.805, 0.999)
u, memory = b.controller.choose([0.75], 0)  # at the gate: the memory goes from 0 to 1
```

The three inputs $-1, 0, 1$ guarantee only 0.597 here, five inputs 0.725. `b.model.limit` is 0.814: no other choice of inputs guarantees more than that on this grid. The proof is on
[R-0288](../theory/R-0288.md). The search takes seconds for tens of cells and about half a minute for 256 cells with two inputs; a larger `tol` makes it faster.

## What a run costs on average

Instead of a probability you can bound the average cost of a run. Say every step costs 1, an input $u$ costs $2 u^2$ more, the run ends when the state is in $[-0.25, 0.25]$, and leaving the grid costs 50:

```python
grid40 = ddma.RectangularPartition.uniform([-2], [2], [40])
model = core.vector_input_abstraction(system, grid40)
cost = core.QuadraticCost(constant=1.0, input_weight=2.0)
b = core.expected_cost_bounds(model, None, cost, target=core.Box([-0.25], [0.25]), outside=50.0)
b.at([1.5])  # (3.78, 5.10)
b.controller.choose([1.5], 0)  # -0.59: not at full power, -1 would cost too much
```

From $x = 1.5$ the controller pays at most 5.10 on average, and no controller with any inputs in $[-1, 1]$ pays less than 3.78. With 20 cells the numbers are 3.12 and 5.38.

- `horizon=None`: until the run ends in the target or outside the grid. A run that never ends counts as infinitely expensive, so a finite `b.upper` also proves that the run ends. With a number of steps `N`, `final=` is the price of the state after the last step.
- {class}`~ddma.core.QuadraticCost` has a constant, a quadratic part in the state, and a quadratic and a linear part in the input. The cost must be at least 0 everywhere.
- `outside` must be a finite price. The bounds are about this price too: with a small one, leaving the grid can be the cheapest way to end a run.
- `b.limit`: as above, no controller of the finite model guarantees less.
- The proof, and a room heater calculated by hand, are on [R-0289](../theory/R-0289.md). For costs of your own on the finite model see {class}`~ddma.core.InputCosts` and {func}`~ddma.core.expected_cost`.

## Independent noise in each coordinate

If the noise acts independently on the coordinates and the grid is a full one, replace `core.interval_abstraction` by
{func}`~ddma.methods.product_form.product_abstraction` ({doc}`/methods/mathiesen2025scalable`). It takes the same arguments, stores much
less in three or more dimensions, and its bounds are never worse.

## Splitting single cells

A finer grid everywhere is expensive. You can also split only the cells whose answer is still open:

```python
cells = core.AdaptiveBoxPartition(ddma.RectangularPartition.uniform([-2], [2], [8]))
model = core.interval_abstraction(system, cells, inputs)
b = core.probability_bounds(model, 10, safe=core.Box([-1], [1]))

unclear = (b.lower < 0.8) & (b.upper >= 0.8)  # is the probability at least 0.8?
finer = cells.split(unclear[:-1])  # the last entry is the outside of the grid
model2 = core.interval_abstraction(system, finer, inputs, previous=model)
b2 = core.probability_bounds(model2, 10, safe=core.Box([-1], [1]))

old = core.refinement_map(finer, cells)  # the old cell of each new one
lower = np.maximum(b2.lower[:-1], b.lower[old])
upper = np.minimum(b2.upper[:-1], b.upper[old])
```

`previous` copies the bounds between cells that did not change. Both results are valid, so take the
better number per cell, as above: a split can also make a number worse (`dutreix2021specification`,
Sec. VI; example on [R-0096](../theory/R-0096.md)). A lower number belongs to the controller of the
result it comes from, and that controller must be used for the whole run. The smaller upper number
is only right if both models enable the same inputs, as here. With noise known only from samples, do
not choose the cells to split from a result: the confidence would no longer hold.

For a system without inputs {func}`~ddma.methods.goal_refinement.answer_goal` does these rounds by
itself, for a temporal goal, and splits only the cells that keep the answer open
({doc}`/methods/dutreix2021specification`).

## Unknown noise and a linear system

If the system is linear and the input can move the state in every direction, use
{func}`~ddma.methods.target_point_abstraction.target_point_abstraction`
({doc}`Badings et al. 2023 </methods/badings2023robust>`). It steers to target points, so the
probabilities depend on the input only and all cells share the same samples. Its result goes into
`probability_bounds` as above.

If few cells have an enabled input, first try other target points, for example on the edges between
cells (`targets`). {func}`~ddma.methods.target_bundle_abstraction.target_bundle_abstraction` also
allows inputs that aim at one of several points, whichever the state can reach
({doc}`Coppola et al. 2024 </methods/coppola2024bundled>`).

If the matrices are uncertain, or there are fewer inputs than states, use
{func}`~ddma.methods.target_set_abstraction.target_set_abstraction`
({doc}`/methods/badings2023probabilities`). It steers to target sets, and its guarantees hold for all
matrices in the hull of the given ones.

If the system also has a mode that changes at random (a fan that fails, calm or strong wind), any of these
methods can be used for each mode, and {func}`~ddma.core.random_mode_abstraction` puts the results together:
{doc}`random-modes`.

## Safe between the sampling instants too

The bounds above speak about the instants $k \Delta t$. A random path can leave the safe set and come back in between. For a linear
system in continuous time, with one or several modes, {func}`~ddma.methods.switched_diffusion.all_time_safety`
({doc}`Laurenti et al. 2021 </methods/laurenti2021formal>`) bounds the probability of staying safe at all times.

## Unknown noise and a nonlinear system

If the dynamics are nonlinear, and known from a simulator or from noise-free data together with bounds on their
partial derivatives, use {func}`~ddma.methods.sampled_target_abstraction.sampled_target_abstraction`
({doc}`/methods/nazeri2025formal`). It finds inputs that steer a whole cell into a scaled target cell from samples.

The models of these three functions work with `horizon=None` as they are when `pilot` is used (always the default of the last
two).

If the dynamics are unknown and only noisy transitions $(x, u, x^+)$ were recorded, use
{class}`~ddma.methods.sampled_product.TransitionCounts` ({doc}`/methods/nazeri2026factored`). It needs bounds on how fast the dynamics change,
independent noise coordinates, and many transitions from states that were chosen beforehand (not one long run).

## Noise that enters a nonlinear system in any way

If you can bound $f$ over boxes of states and noise values, cut the noise into pieces:

- with a known law, {func}`~ddma.methods.polytopic_abstraction.set_valued_abstraction` gives the tightest bounds;
- with samples only, use {func}`~ddma.methods.polytopic_abstraction.polytopic_abstraction`, which bounds
  the probability of blocks of cells as well.

Give the target and the obstacles as `apart=`: this often helps more than smaller cells
({doc}`Gracia et al. 2025 and 2026 </methods/gracia2025temporal>`).

## A noise law that may be off

If a noise law is given but may not be exact, or if you have a few measured noise values and a distance
that surely covers the true law, use
{func}`~ddma.methods.wasserstein_abstraction.wasserstein_abstraction`
({doc}`Gracia et al. 2023 and 2025 </methods/gracia2025efficient>`). The bounds then hold for every law
within that distance. The system need not be linear. Mass moves between touching cells for free, so
use cells that are small compared with the obstacles.

## Too many cells: start from a learned controller

If the grid on all states does not fit, train a controller first and keep only the cells it visits, their neighbours
and a few inputs in each: {func}`~ddma.methods.guided_abstraction.guided_abstraction`
({doc}`Nazeri et al. 2026 </methods/nazeri2026learning>`). The law of the noise must be known. The result is proven even
if the learned controller is bad; then the probability is just low.

## Unknown parameters and data

If the system is $x^+ = \theta^\top f(x, u) + \varsigma$ with known functions $f$, Gaussian noise and an unknown
matrix $\theta$, fit {class}`~ddma.numerics.bayesian_regression.BayesianLinearModel` to measured transitions.
{func}`~ddma.methods.credible_set_abstraction.credible_set_system` then gives the family of all systems of
the credible set for `interval_abstraction`, and
{func}`~ddma.methods.credible_set_abstraction.credible_set_abstraction` a finite model made from the
posterior mean ({doc}`Schön et al. 2024 </methods/schoen2024bayesian>`). Try the family first: it gave the
better numbers on the grids we tried. The posterior probability of the set is not a probability of the
noise. Keep the two apart, or multiply the final number once.

## Goals without a time limit

`horizon=None` asks for ever: stay safe for ever, or reach the target at some time. Temporal logic
goals are given as an automaton ({doc}`stochastic`, section on temporal logic):

```python
from ddma.core import read_hoa
from ddma.synthesis.random_goals import automaton_bounds

noise = core.UniformNoise([-0.2], [0.2])
model = core.interval_abstraction(core.StochasticSystem.from_nominal(nominal, noise), grid, inputs)
both = read_hoa("""HOA: v1
States: 1
Start: 0
AP: 2 "left" "right"
Acceptance: 2 Inf(0)&Inf(1)
--BODY--
State: 0
[0&1] 0 {0 1}
[0&!1] 0 {0}
[!0&1] 0 {1}
[!0&!1] 0
--END--""")
b = automaton_bounds(
    model, both, {"left": core.Box([-1.2], [-0.4]), "right": core.Box([0.4], [1.2])}
)
b.at([0.0])  # (1, 1): both sets again and again, for certain
xs, memory, us = b.controller.closed_loop([0.0], np.random.default_rng(0), steps=100)
```

If only the values that the noise can take are known, or if exactly 1 must be told from nearly 1, use
{func}`~ddma.methods.support_games.almost_sure_control`: it finds the cells where a controller meets
such a goal with probability 1 ({doc}`/methods/majumdar2024symbolic`).

**When a result carries over to the real system:**

- *Interval models* ({func}`~ddma.core.interval_abstraction`): always. The model contains the exact law
  of the next cell, so nothing is lost per step, and `lower` and `upper` hold for ever.
- *Models with an error $\delta$ per step* ({func}`~ddma.core.markov_abstraction`): only when
  $\delta = 0$. Otherwise the two can separate in every step. A model that never leaves the safe set
  says nothing about a system that leaves it with probability 0.01 per step: safe for 50 steps with
  probability 0.605, for ever with probability 0. ddma refuses the question, also when $\delta$ is only
  rounding, such as $10^{-15}$; use an interval model there. For reaching a target, a lower bound within
  $N$ steps is also one without a limit.
- With Gaussian noise that is added to the state and not cut off, every bounded set is left in the
  end. "Safe for ever" then has probability 0 on the system too.

## Probabilistic formulas

A formula such as "with probability at least 0.9 reach a destination, and until then avoid states from
which an obstacle is hit in the next step with probability 0.05 or more" sorts the cells into yes, no
and undecided. {func}`~ddma.synthesis.pctl.formula_bounds` does this for every controller,
{func}`~ddma.synthesis.pctl.synthesize_formula` looks for one, and
{func}`~ddma.methods.formula_refinement.refine_for_formula` splits cells until the answers are close:

```python
r = refine_for_formula(system, cells, inputs, "P>=0.9 [(!obs & P<0.05 [X obs]) U des]", sets)
```

A complete example is on the page {doc}`/methods/lahijanian2015formal`.

## Goals on finite runs

"Visit A and B in any order and avoid C until then" is over when it is done. LTLf reads such a formula
on a finite run, and a run succeeds when one of its prefixes satisfies it.
{func}`~ddma.synthesis.finite_traces.prefix_automaton` makes an automaton of it for every solver of ddma,
and {func}`~ddma.methods.stochastic_network.trace_bounds` finds a controller for it on an interval model:

```python
r = trace_bounds(abstraction, "G !c & F a & F b", sets)
r.lower, r.own_upper  # what the controller found gets, per cell
```

See {doc}`/methods/adams2022formal`, where the dynamics are neural networks.

When the system is learned from noisy data, the error of the learned model is not noise: it is the same at every
visit of a state, so it must not be drawn again in every step.
{func}`~ddma.methods.deep_kernel.fixed_error_system` treats it as a disturbance, and
{doc}`/methods/reed2023promises` shows an example where the other way promises 0.88 and the truth is 0.14.

## Noise that multiplies the state, or has several peaks

{func}`~ddma.methods.noise_partitioning.component_noise_system` makes a random system whose noise is added to or
multiplies each coordinate, with laws such as a mixture of two uniform ones; every function above accepts it.
{func}`~ddma.methods.noise_partitioning.cluster_bounds` improves the two numbers without a finer grid. See
{doc}`/methods/skovbekk2023formal`.

## Room to improve while the system runs

{func}`~ddma.methods.verified_input_sets.reach_avoid_sets` proves one probability for a whole box of inputs per cell. Any
input of the box may then be applied, for example the one that starts the cheapest predicted plan
({class}`~ddma.methods.verified_input_sets.PredictiveSelector`). See {doc}`/methods/riccardi2026temporal`.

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

## A controller with a memory

A smaller model can have many states that fit one state of the system. The controller then has to
remember which one it is following ({class}`~ddma.core.RememberingPolicy`). It measures $x$, applies an
input that answers the one the smaller model would use, and draws the next remembered state so that the two stay
close. For linear systems with Gaussian noise {doc}`../methods/haesaert2017verification` builds the relation. Continuing
the example there, where the output is the first state of the smaller model:

```python
import numpy as np
import ddma

y = np.r_[-3, np.linspace(-0.5 + r.epsilon, 0.5 - r.epsilon, 31), 3]
grid = ddma.RectangularPartition([y, np.linspace(-0.25, 0.25, 13)])
inputs = core.FinitePointPartition(np.linspace(-0.2, 0.2, 9)[:, None])
grid_model = core.interval_abstraction(model.system, grid, inputs)
b = core.probability_bounds(
    r.as_abstraction(),
    6,
    safe=core.Box([-0.5], [0.5]),
    model=grid_model,
    recovery=lambda x, t: [0.0],
)
low, high = b.at(np.zeros(5))  # low = 0.993
xs, memory, us = b.controller.closed_loop(np.zeros(5), np.random.default_rng(0))
```

Sets are given for the outputs of the real system; ddma shrinks and grows them by $\varepsilon$. `recovery` gives
the input after the two have separated, or when the controller of the smaller model has none.
The upper number does not cover runs that use it before a separation. `resume=True` in {class}`~ddma.core.RememberingPolicy` makes the controller
start a new memory then, which helps in practice and is not part of the guarantee. The proofs are on
[R-0100](../theory/R-0100.md).

{doc}`../methods/vanhuijgevoort2020similarity` also couples the two noises, so that $\varepsilon$ can be made smaller at the
price of a larger $\delta$, and puts the system or a smaller one on a grid in one step. Its
{func}`~ddma.methods.coupling_compensator.robust_bounds` subtracts $\delta$ only until the goal is decided.

For a network of random systems, {doc}`../methods/lavaei2021compositional` gives every part its own smaller or finite model and
bounds the error of the whole network from the errors of the parts.

## How far apart two random systems are

{doc}`random-distance` reads these relations as one kind of number, the distance over a whole run, and computes it exactly for
small finite models.

## Testing a relation

`core.check_relation(model, rng=rng)` computes the law of the next cell at random states and tests
that the model allows it. It rejects, for example, a model built without the disturbance, one with a
lower bound that is too high, or a $\delta$ that is too small. A pass is not a proof.
