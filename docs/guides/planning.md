# Planning again at every step

Predictive control (MPC) plans the next few steps, uses the first input and plans again. The planning is an optimization, and good libraries exist for it. ddma does the other half: it *proves* the plan, and it keeps the system safe when the library fails. The mathematics is [R-0346](../theory/R-0346.md).

## A plan is a chain of sets

$x^+ = 0.8\,x + u + w$ with $|w| \le 0.5$. The state must stay at 10 or above, and now it is 12. One planned path would not be enough, because $w$ is not known. So a plan says in which *set* the state will be after each step: with $u = 0.9$ in $[10, 11]$, and then with $u = 2.5$ in $[10, 11.8]$.

What comes after the plan? $[10, 12]$ is never left with the rule $u = 11 - 0.8\,x$, because then $x^+ = 11 + w$. A [certificate](certificates.md) proves this once, before the run. The plan ends inside this set, so it is safe for ever.

```python
import numpy as np
from ddma.core import (
    AffineFeedback,
    Box,
    LinearSystem,
    MaxAffine,
    SetPlan,
    barrier_decrease,
    check_certificate,
    check_plan,
)

system = LinearSystem(
    [[0.8]], [[1.0]], Box([-100], [100]), Box([0], [4]), E=[[1.0]], disturbance=Box([-0.5], [0.5])
)
safe = Box([10], [np.inf])
end = check_certificate(  # |x - 11| <= 1 is never left
    system, MaxAffine.distance([11.0]), barrier_decrease(1.0), AffineFeedback([[-0.8]], [11.0])
)

plan = SetPlan([Box([12], [12]), Box([10], [11.1]), Box([10], [11.95])], [[0.95], [2.55]])
proven = check_plan(system, plan, safe, end)
proven.guarantee.claim  # safety, for ever
proven.slacks[0]  # the room left in the first step: 0.05
```

The sets have a little room here. With the tight numbers of the text the check succeeds too, but its guarantee then rests on an assumption called "rounding", because 0.8 is not an exact computer number. Without `end`, the claim is only about the two steps of the plan.

If the library gives only inputs, `SetPlan.forward(system, start, rules)` computes the sets.

A rule may depend on the state: `AffineFeedback(K, k0)` is $u = K x + k_0$. This matters. With fixed inputs the sets of this system get wider at every step ($1, 1.8, 2.44, \dots$), and after three steps they do not fit into $[10, 12]$ any more. With $u = v - 0.4\,x$ the widths are $1, 1.4, 1.56, \dots$ and stay below 1.67.

A plan can also bring its own end. With `SetPlan(sets, rules, loop=j)` the last set must lie in set number $j$, and from then on the rules $j, j + 1, \dots$ are repeated ([R-0394](../theory/R-0394.md)). No certificate is needed, but a little room is: such a plan gets no allowance for rounding.

```python
from ddma.core import PieceInputs

double = LinearSystem(  # x+ = 2x + u + w
    [[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]), E=[[1.0]], disturbance=Box([-0.4], [0.4])
)
edges = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
u = [[1.5], [0.5], [-0.5], [-1.5]]
four = PieceInputs(edges[:-1], edges[1:], u, u)  # one input in each quarter of [-1, 1]
kept = Box([-1], [1])
check_plan(double, SetPlan([Box([1.5], [1.5]), kept, kept], [[-3.0], four], loop=1))
```

## The controller

A planner is any function that takes the state and returns a `SetPlan`, or None. This one asks SciPy for the least total input over four steps:

```python
from scipy.optimize import linprog
from ddma.core import PlanningController

N, room = 4, 1e-6


def planner(x):
    """Rule u = v_k - 0.4 x, so x+ = 0.4 x + v_k + w. Unknowns: v_k and the sets [lo_k, hi_k]."""

    def row(k, v=0.0, lo=0.0, hi=0.0):
        r = np.zeros((3, N + 1))
        r[:, k] = v, lo, hi
        return r

    equal, value = [row(0, lo=1), row(0, hi=1)], [x[0], x[0]]
    most, limit = [row(N, hi=1)], [12 - room]
    for k in range(N):
        equal += [row(k, 1, lo=0.4) - row(k + 1, lo=1), row(k, 1, hi=0.4) - row(k + 1, hi=1)]
        value += [0.5 + room, -0.5 - room]
        most += [row(k, -1, hi=0.4), row(k, 1, lo=-0.4), row(k + 1, lo=-1)]  # 0 <= u <= 4, x >= 10
        limit += [-room, 4 - room, -10 - room]
    cost = sum(row(k, 1, -0.2, -0.2) for k in range(N))
    flat = [np.array([r.ravel() for r in rows]) for rows in (most, equal)]
    found = linprog(cost.ravel(), flat[0], limit, flat[1], value, (None, None))
    if found.status != 0:
        return None
    v, lo, hi = found.x.reshape(3, N + 1)
    sets = [Box(x, x)] + [Box([a], [b]) for a, b in zip(lo[1:], hi[1:])]
    return SetPlan(sets, [AffineFeedback([[-0.4]], [a]) for a in v[:N]])


controller = PlanningController(system, planner, end, safe)
step = controller.step([14.0])
step.input, step.source  # the first input, "new"
```

Every plan is checked before it is used. If the planner raises an error, finds nothing, or returns a plan that is not proven, the controller uses the rest of the old plan (`source` is `"old"`) and after that the safe end (`"end"`). `step.why` keeps the reason. So one proven plan at the start is enough for a run that is safe for ever.

The proof rests on the model, on the limits of the disturbance and on an exact measurement of the state. If the state is found where the old plan excludes it, one of these is wrong. The controller then sets `step.unexpected`, and raises {class}`~ddma.core.NoSafePlan` if there is no new plan either. It does not limit the time of the planner: set a time limit in the library.

Without `end`, the planner must return plans with a `loop`. That works only for a system that stays the same: with another model at each step (below) a `loop` is refused.

## A planner without a grid

For monotone and mixed-monotone systems ddma has a planner: {class}`~ddma.methods.monotone_mpc.BoxPlanner` (Heinlein, Subramanian and Lucia 2025, page {doc}`/methods/heinlein2025robust`). It finds a chain of boxes, cuts each box into a few pieces with one input each, and ends in a box that is kept. It needs CasADi: `pip install "ddma[mpc]"`.

## From where is it safe?

A state is a safe start if a plan from it is found and proven. No grid is needed, and no formula for the set:

```python
controller.starts.contains([[9.9], [14.0], [20.0], [60.0]])  # False, True, True, False
```

"True" is a proof. "False" only says that this planner found no plan: a longer plan, or another rule, may still work.

## Another model at each step

A heater gets weaker, or another car announces what it will do in the next three steps. Then every step of the plan has its own model. A {class}`~ddma.core.SystemSchedule` is a list with one system per step, and one system, `after`, that holds from then on.

A room must stay at 19 °C. The heater adds at least 0.9 degrees in the first minute, 0.89 in the second, and never less than 0.5. A door takes up to 0.7 per minute and is closed after 40 minutes. With the worst heater in every minute, 8 degrees are lost. With a model per minute, 0.2 degrees are left over at the end:

```python
from ddma.core import SystemSchedule

nothing = Box(np.zeros(0), np.zeros(0))  # no input


def room(heater, door):  # x+ = x + (at least the heater) - (0 to door)
    noise = Box([-door], [1.0])
    everywhere = Box([-np.inf], [np.inf])
    return LinearSystem(
        [[1.0]], None, everywhere, nothing, c=[heater], E=[[1.0]], disturbance=noise
    )


least = [0.9 - 0.01 * k for k in range(40)]
closed = room(0.5, 0.0)
minutes = SystemSchedule([room(h, 0.7) for h in least], after=closed)

warm = Box([19], [np.inf])
stays_warm = check_certificate(closed, MaxAffine([[-1.0]], [19.0]), barrier_decrease(0.0))
low = 19 + np.r_[0, np.cumsum(np.array(least) - 0.7 - 1e-9)]  # 19, 19.2, ..., 21.1, ..., 19.2
chain = SetPlan([Box([a], [np.inf]) for a in low], [[]] * 40)
check_plan(minutes, chain, warm, stays_warm).guarantee.claim  # safety, for ever
```

- **The number of the step counts.** `check_plan(..., first_step=5)` checks a plan that starts at step 5. The same sets can be right at step 0 and wrong at step 5.
- **The end must be kept by the system of every step after the plan,** not only by the last one. ddma proves the certificate again for each of them. Here the end holds only once the door is closed, so a plan that stops after 39 minutes is refused. The planner must look at least that far ahead.
- **Without `after`,** nothing is known about later steps, and only the steps of the plan are claimed.
- **The controller** calls the planner with the state and the number of the step: `planner(x, t)`. `controller.starts` are the safe starts at the present step; they can grow or shrink with time.
- **New measurements during the run:** `controller.update(schedule)` takes sharper models for the steps to come. The old plan stays in use until there is a new one, because the old models are still true. If they turned out to be wrong, use `keep_plan=False`.
- **When the last model holds only for a period,** the controller stops with {class}`~ddma.core.NoSafePlan` after its last date instead of going on without a proof. Every call of `step` counts as one step, also one that raises this error.

For **another car's announcement**, build one {class}`~ddma.core.Players` per step, with the limits that the other car announced for this step:

```python
from ddma.core import Players

road = LinearSystem(
    np.eye(2),
    [[0.0, 1.0], [1.0, 0.0]],  # gap + (other car), side + (me)
    Box([-np.inf, 0], [np.inf, 4]),
    Box([-0.7, -1.4], [0.7, 1.4]),
)


def me(least):  # the other car changes the gap by least to 1.4
    limits = {"other": Box([least], [1.4])}
    return Players(road, {"me": [0], "other": [1]}, limits).view("me")


start, steer = Box([5.1, 1.0], [5.1, 1.0]), [[0.7]] * 3
announced = SystemSchedule([me(1.0)] * 3, after=me(-1.4))
[
    round(float(S.lo[0]), 6) for S in SetPlan.forward(announced, start, steer).sets
]  # 5.1, 6.1, 7.1, 8.1
[
    round(float(S.lo[0]), 6) for S in SetPlan.forward(me(-1.4), start, steer).sets
]  # 5.1, 3.7, 2.3, 0.9
```

With the announcement the gap is at least 5.1 m during these three steps, and I am in my lane at the end of them. There the gap does not matter any more, so the lane is the safe end:

```python
from ddma.core import UnionSet

in_lane = check_certificate(  # side >= 3 is never left when I stop steering
    me(-1.4),
    MaxAffine([[0.0, -1.0]], [3.0]),
    barrier_decrease(0.0),
    AffineFeedback([[0.0, 0.0]], [0.0]),
)
wide, lane = Box([4, 0], [np.inf, 4]), Box([-np.inf, 3], [np.inf, 4])
no_crash = UnionSet([Box([-np.inf, 0], [np.inf, 1.5]), wide, lane])
change = SetPlan.forward(announced, start, steer)
check_plan(announced, change, no_crash, in_lane).guarantee.claim  # safety, for ever
```

With `me(-1.4)` in place of `announced` the plan is refused. The proof holds as long as the other car does what it announced; the guarantee lists this as the assumption "schedule".

For **models learned from dated measurements** ([changing systems](changing-systems.md)), build one model per step with `valid_dates=(t, t)` and use `DataDrivenSystem(X, U, model=model.on_boxes())`. A model is refused for a step outside of its period. The argument `dates=(d, p)` of the schedule says that step $t$ starts at the date $d + p\,t$.

A planner that learns an unknown push during the run is in {doc}`../methods/bujarbaruah2019adaptive`.

The statements, and what is not proven, are in [R-0382](../theory/R-0382.md).

## How a step is proven

| rule | system and input rule | sets | result |
|---|---|---|---|
| `"linear"` | `LinearSystem`, affine rule or fixed input | polytopes, boxes, zonotopes, unions of them | exact up to rounding when the disturbance set is a polytope |
| `"boxes"` | anything with `successor_box`, also models learned from data; a rule with `bounds`, or `PieceInputs` | the same, bounded; they are cut into boxes | sufficient; few dimensions when the sets must be cut |

{func}`~ddma.core.register_plan_rule` adds a rule. In a union each part must go into one part of the next union. An end can also be any object with the methods of {class}`~ddma.core.PlanEnd`.

## Not yet

A safe set that differs from step to step, sensor errors, random disturbances with a probability, continuous time between the steps, and further planning methods from the literature. For linear systems, also those known only from measurements, {doc}`/methods/farjadnia2024robust` brings its own planner and proves when the state arrives; for other systems there is no proof yet that the state *arrives* somewhere.
