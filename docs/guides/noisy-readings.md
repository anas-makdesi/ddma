# Controllers that see only noisy readings

A robot is in room A or in room B and thinks that A has a chance of 70 %. It succeeds if it takes the exit that belongs to its room. Before that it may look at the door sign, but a look names the right room only with probability 0.85.
What should it do, and how often does it succeed?

In {doc}`stochastic` the controller sees the state. Here it sees only a **reading** after every step. ddma looks for a **plan**, a small table that says which input to apply and which line of the table comes next for each reading, and
then proves how often the plan succeeds from each starting state (theory page [R-0234](../theory/R-0234.md)). The first sections are about finite models; [a real system](#a-real-system-a-room-and-its-thermometer) comes after them.

If the reading has an error with a hard limit and no probabilities, see {doc}`measurements`.

## The two rooms

```python
import numpy as np
from ddma.core import IntervalReadings, MarkovTransitions, ReadingModel
from ddma.synthesis.noisy_readings import reach_avoid_plan

A, B, OUT, LOST = range(4)
LOOK, EXIT_A, EXIT_B = range(3)
move = np.zeros((4, 3, 4))  # [state, input, next state]
move[[A, B], LOOK, [A, B]] = 1  # looking changes nothing
move[A, EXIT_A, OUT] = move[B, EXIT_B, OUT] = 1
move[A, EXIT_B, LOST] = move[B, EXIT_A, LOST] = 1
move[[OUT, LOST], :, [OUT, LOST]] = 1
says = np.array([[0.85, 0.15], [0.15, 0.85], [0.5, 0.5], [0.5, 0.5]])  # [state, reading]
model = ReadingModel(MarkovTransitions.from_dense(move), IntervalReadings(says))

start = [0.7, 0.3, 0, 0]
r = reach_avoid_plan(model, [False, False, True, False], horizon=3, start=start)
r.lower[:2]  # [0.9775, 0.7225]: from A, from B
r.average  # 0.901
r.plan.inputs, r.plan.following  # the table
```

The plan looks twice (leaving at once after a first look that says A would be just as good) and takes exit B only if both looks say B. From A it fails only after two wrong looks, $1 - 0.15^2 = 0.9775$; from B it needs two right ones, $0.85^2 = 0.7225$; and
$0.7 \cdot 0.9775 + 0.3 \cdot 0.7225 = 0.901$.

- **`lower` does not depend on the 70 %.** The starting probability chooses the plan and weights these numbers. The robot carries out the table without using it.
- **`upper`**: this plan does not succeed more often. **`ceiling`**: no controller does, not even one that sees the state. It can be far too high, here 1.
- **`best`**: whether ddma is sure that no plan does better. This compares plans that do not draw at random. For exactly known probabilities that loses nothing in the average; for ranges, or for the worst place, drawing can help (R-0234, item 2).
- If the start is only known roughly, `r.average_between([0.6, 0.2, 0, 0], [0.8, 0.4, 0, 0])` gives the lowest average, 0.8755.

## If you do not trust the starting probability

```python
w = reach_avoid_plan(model, [False, False, True, False], horizon=3, start=start, choose="worst")
w.lower[:2], w.worst  # [0.85, 0.85], 0.85
```

This plan is the best one in the worst starting place: one look, then follow the sign. The start only says which places are possible (or give `places`). Drawing one of several plans at random can guarantee more
(`bovy2025multi`); ddma does not do this yet.

## A sensor that is known only roughly

Give a lower and an upper bound per reading, and the same for the next states with {class}`~ddma.core.IntervalTransitions` or any other form of {doc}`stochastic`:

```python
low = np.array([[0.8, 0.1], [0.1, 0.8], [0.5, 0.5], [0.5, 0.5]])
high = np.array([[0.9, 0.2], [0.2, 0.9], [0.5, 0.5], [0.5, 0.5]])
rough = ReadingModel(model.transitions, IntervalReadings(low, high))
reach_avoid_plan(rough, [False, False, True, False], horizon=3, start=start).average  # 0.864
```

The numbers hold even if the quality changes at every step inside its range. If it is in truth constant they still hold, but may be too low.

- **What is read may depend on the input**: give arrays `(inputs, states, readings)`.
- **A reading before the first input**: `ReadingModel(..., first=...)`.
- **Errors**: whatever happened before, the probabilities of the next reading must lie in the ranges for the state. For an exactly known sensor this means independent errors. A constant unknown offset has to be part of the state.

## Being there, or knowing it

A robot vacuum has cleaned a dirty spot when it was there, whether it noticed or not. This is the goal **reached**, and it is the default. A parcel has to be left at the right door, so the controller must know. This is another goal, **reached and known**. With `must_know=True` the plan has to end the run itself, and
succeeds only if the system is in the target at that moment.

Say the right door is the one in front of the robot with probability 0.7, and otherwise the next one, and there is no sensor. Walking past both has been at the right door for sure; leaving the parcel succeeds with 0.7.

## Safety, and your own plan

{func}`~ddma.synthesis.noisy_readings.safety_plan` finds plans for staying in a set. Both functions check a {class}`~ddma.core.Plan` of your own with `plan=`.

## Without a time limit

With `horizon=None` the plan may go through its lines again and again:

```python
r = reach_avoid_plan(model, [False, False, True, False], horizon=None, start=start)
r.average, r.plan.n_lines  # above 0.9999, about 20
```

The simplest plan of this kind: look until one room leads by two looks, then take its exit. Say the lead is 0. Two looks later it is decided rightly with probability $0.85^2 = 0.7225$, wrongly with $0.15^2 = 0.0225$, and otherwise the lead is 0 again. So the plan leaves rightly with probability $0.7225 / (0.7225 + 0.0225) = 0.970$. A lead of three looks gives 0.995.

```python
from ddma.core import Plan

lead = Plan(  # lines: lead 0, A leads by one, B leads by one, exit A, exit B
    np.array([LOOK, LOOK, LOOK, EXIT_A, EXIT_B]),
    np.array([[1, 2], [3, 0], [0, 4], [3, 3], [4, 4]]),
)
reach_avoid_plan(model, [False, False, True, False], None, None, start, plan=lead).lower[:2]
# [0.970, 0.970]
```

- **The check is a proof** for this plan, also with ranges and for "reached and known" (new in this form: `R-0282`). It does not iterate until little changes; it solves the plan as a set of linear equations and checks the result.
- **The search is not.** Whether a plan with a wanted probability exists cannot be decided in general, so `best` is only true if the plan reaches the ceiling. ddma improves a plan line by line (`hansen1998solving`).
- `safety_plan(..., horizon=None)` looks for plans that stay in a set for ever.

## A real system: a room and its thermometer

The temperature $x$ of a room is a real number, and so is the reading $y$ of the thermometer:

$$x^+ = x + 0.0167\,(6 - x) + 0.8\,u + \varsigma, \qquad y = x + v.$$

The heater $u$ is off (0) or on (1). The errors $\varsigma$ and $v$ are normal with standard deviations 0.5 and 1. The temperature should stay between 17.5 and 22 degrees for five steps, and it starts around 20 degrees with standard deviation 1.

ddma cuts the temperature into cells and the readings into intervals. For every cell it computes the lowest and the highest probability of each next cell and of each reading interval, over all temperatures in the cell. Then the finite model above applies, and what
it proves holds for the real room ([R-0233](../theory/R-0233.md)).

```python
from ddma import RectangularPartition
from ddma.core import (
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    NoisySensor,
    StochasticSystem,
    interval_abstraction,
    sensed_abstraction,
)
from ddma.synthesis.noisy_systems import plan_bounds

heater = FinitePointPartition([[0.0], [1.0]])
step = lambda x, u, w=None: x + 0.0167 * (6 - x) + 0.8 * u
room = StochasticSystem.from_nominal(
    DiscreteTimeSystem(
        step, state_space=Box([-np.inf], [np.inf]), input_space=FiniteSet(heater.points)
    ),
    GaussianNoise(0.0, std=[0.5]),
    nominal_box=lambda lo, hi, u_lo, u_hi: (step(lo, u_lo), step(hi, u_hi)),
)
cells = RectangularPartition.uniform([17.5], [22.0], [18])
readings = RectangularPartition.uniform([13.5], [26.0], [25])  # the ends reach to infinity
thermometer = NoisySensor(GaussianNoise(0.0, std=[1.0]))
model = sensed_abstraction(interval_abstraction(room, cells, heater), thermometer, readings)

start = GaussianNoise(20.0, std=[1.0])
r = plan_bounds(model, 5, safe=Box([17.5], [22.0]), start=start, search="beliefs", limit=300)
r.average  # 0.845: proven, on average over the start
r.at([20.0])[0]  # 0.939: proven when the room starts at 20 degrees
```

`r.controller` is the controller: it takes the reading in degrees and gives the heater input. In simulation it succeeds in about 91 % of the runs:

```python
rng = np.random.default_rng(0)
x, lines = r.controller.simulate(start.sample(rng, 20_000), rng)
np.mean(np.all((x >= 17.5) & (x <= 22), axis=(1, 2)))  # about 0.91
```

Smaller cells bring the proven number closer to the truth:

| cells | 9 | 18 | 45 | 90 | 180 |
|---|---|---|---|---|---|
| proven | 0.733 | 0.845 | 0.888 | 0.899 | 0.904 |

No controller does better than 0.945, not even one that sees the temperature itself (`r.average_ceiling`, 180 cells).

- **Smaller reading intervals can lower the proven number**, although the controller knows more (R-0233, item 4). For every interval ddma takes the worst temperature of the cell separately. Smaller cells help.
- **Other sensors**: `NoisySensor.linear(C, noise)` for $y = Cx + v$, so that for example only the position is measured and not the speed. `NoisySensor(noise, reading_map, map_box)` for $y = h(x, u) + v$, with the bounds of $h$ over a cell. {class}`~ddma.core.BoxMeasurement` for an error with a hard limit and no probabilities. `offset` for an additional error with a known limit and no probabilities, `scale` for an error whose
  size depends on the state or input.
- **A sensor without any error in one coordinate**: choose reading intervals that are wider than the cells. If both have the same edges, a temperature on an edge could give either reading, and little can be proven.
- **Outside the grid** nothing is known: every reading may come there with any probability. Choose the grid at least as large as the safe set.
- **The errors must be independent** from step to step. Every input must be allowed in every cell, because the controller does not know the cell.
- The number of cells grows quickly with the dimension of the state, as in {doc}`stochastic`.
- **Without a time limit**: `plan_bounds(model, None, target=..., safe=...)`. A room that starts around 17 degrees should come into 20.5 to 21.5 degrees without leaving 15 to 25 (40 cells, 12 reading intervals): proven 0.674 within 10 steps, 0.856 within 40 and 0.995 without a limit; in simulation 0.996 after 200 steps. The controller then has no number of steps of its own, so `simulate` needs `steps`. To stay in a bounded set *for ever* has probability 0 with normal noise.

The example is the heated room of Lesser and Oishi 2017 with other noise sizes ({doc}`../methods/lesser2017approximate`).

## More coordinates: act on an estimate

A drone in space has six coordinates: three positions and three speeds. Grids for the state *and* tables with a memory are out of reach. If the system is linear and all noise is normal, there is another way. A **Kalman filter** turns the readings into an estimate and says how far off it may be. The controller only has to look at the estimate.

A drone on a line, with the position $x_1$ and the speed $x_2$. Only the position is read. It starts at $-8$ and has to reach $[5, 11]$ within 16 steps without being in $[-2, -1]$ after any second step:

```python
import numpy as np
from ddma import RectangularPartition
from ddma.core import (
    Box,
    GaussianFilter,
    GaussianNoise,
    LinearSystem,
    NoisySensor,
    StochasticSystem,
)
from ddma.methods.kalman_abstraction import kalman_bounds
from ddma.methods.target_point_abstraction import group_steps

inf = np.inf
drone = StochasticSystem.from_nominal(
    LinearSystem(
        [[1, 0.95], [0, 0.9]], [[0.48], [0.94]], Box([-inf, -inf], [inf, inf]), Box([-4], [4])
    ),
    GaussianNoise(0.0, np.diag([0.1, 0.02])),
)
sees = NoisySensor.linear([[1, 0]], GaussianNoise(0.0, [[0.1]]))
start = GaussianNoise([-8.0, 0.0], np.diag([2.0, 0.01]))
# two steps as one: two pushes can move both coordinates
estimate = GaussianFilter(group_steps(drone, 2), sees, start)

cells = RectangularPartition.uniform([-11, -3.75], [11, 3.75], [22, 5])  # cells of the estimate
goal = dict(target=Box([5, -inf], [11, inf]), avoid=Box([-2, -inf], [-1, inf]))
r = kalman_bounds(estimate, cells, 8, **goal)
r.proven  # 0.997
kalman_bounds(estimate, cells, 8, account="margins", **goal).proven  # 0.971
```

- **What is proven**: the drone is in the target when the controller says so, and never was in the forbidden strip at a checked step, with at least this probability. It holds for a first state drawn from `start`.
- **How the error of the estimate is counted.** The state is spread around the estimate like a bell curve whose width is known beforehand. By default ddma counts the risk without a fixed distance (new, reviewed: `R-0281`). `account="margins"` is the published way: keep a fixed distance from everything ([R-0235](../theory/R-0235.md)).
- **Which one is larger?** Mostly the default. It can prove less when a danger lasts many steps: for the room above it proves 0.821, while the finite model of the state proves 0.904. If `account="margins"` proves more, raise `pieces`. Every number is right for its own controller, so take the largest.
- **Inputs**: by default the controller steers the estimate to a point, which needs a box of inputs that can move every coordinate. `inputs=[[0.0], [1.0]]` is for a finite list such as heater off and on.
- **Without a time limit**: `kalman_bounds(estimate, cells, None, **goal)` (new: `R-0283`). After some steps the filter hardly changes any more, and one table serves for all later steps. Waiting costs nothing, so the controller may wait long for a small gain. Staying safe for ever is refused, and so is `account="margins"`.
- **Limits**: linear, normal noise, one known model.

`r.controller` holds the filter and the table: `decide(k, mean)`, `inputs`, `update(k, mean, u, y)`, and `simulate(runs, rng)`. More examples, up to six coordinates, are in {doc}`../methods/badings2023correct`.

## How the search works, and its limits

- `search="all"` goes through all plans backwards and drops those that another plan beats in every state. The number of plans grows very quickly with the readings; `limit` stops the search.
- `search="beliefs"` keeps only plans that are best for some probability of the state that can occur. It is certain to find the best average when all probabilities are exactly known and nothing had to be dropped.
- `search="auto"` tries to be certain and otherwise takes good plans it found. The proven numbers never depend on the search.
- The check has (states) x (lines of the plan) states.
- Without a time limit the search is a heuristic; see above.

An outside check: {func}`ddma.tools.probabilistic.prism.check_readings` asks PRISM for bounds on the best average, for exactly known probabilities.
