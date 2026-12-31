# Systems that change while they run

A heater wears out, a car gets heavier. A measurement of such a system is true for the moment it was taken, and later it can be wrong. ddma keeps the **date** of every measurement and asks you for **one limit**: how much the system can differ between two dates.

## Example by hand

A heater warms a room by 1.0 °C per minute at 10:00. What it gives changes by at most 0.01 °C per minute in every minute. An open door takes between 0 and 0.7 °C per minute.

1. After 30 minutes the heater still gives at least $1.0 - 30 \cdot 0.01 = 0.7$. So "the room stays warm" is proven until 10:30, and not longer.
2. At 10:20 you measure again and get 0.9. The two measurements differ by 0.1, and $20 \cdot 0.01 = 0.2$ is allowed, so both are kept.
3. For 10:40 the old measurement says at least $1.0 - 0.4 = 0.6$, the new one at least $0.9 - 0.2 = 0.7$. The better number counts, and the proof lasts until 10:40.

If the second measurement were 0.7, the difference 0.3 would be more than 0.2. Then something you assumed is wrong, most likely the limit, and there is an alarm.

## The limit

```python
from ddma.core import ChangeLimit

ChangeLimit(0.01)  # at most 0.01 per unit of time, every output
ChangeLimit([0.01, 0.0])  # one number per output
ChangeLimit(0.01, jumps=[(45.0, 0.2)])  # and a sudden change of at most 0.2 at time 45
```

The limit is about the map of **one step**, $\lvert f_i(z, t) - f_i(z, s) \rvert \le \rho_i(s, t)$ at every measured state and input $z = (x, u)$. The date of a transition is the moment at which its step starts. A transition dated exactly at a jump belongs to the time after it. For a sampled system with period $\tau$, a change of the differential equation by at most $r$ per unit of time gives roughly $\tau r$ for the step; the number you pass must cover the step. When a jump falls *inside* a step, list it at the start of that step and of the next, with sizes that also cover this mixed step (it can differ from both the old and the new system by more than they differ from each other). The unit of time is yours, as long as the dates and the limit share it.

## A model for a period

```python
model = ddma.BoundedDerivativeModel.from_data(
    X,
    U,
    Xnext,
    partition,
    A_lo,
    A_hi,
    B_lo,
    B_hi,
    w_lo,
    w_hi,
    method="growth",
    times=t,
    change=ChangeLimit(0.01),
    valid_dates=(20, 40),
)
room = ddma.SymbolicAbstraction(x_partition, u_partition, model)
controller = ddma.safety(room, safe)
controller.guarantee.valid_dates()  # ValidDates(first=20.0, last=40.0)
controller.guarantee.describe()  # "... for steps that start from 20 until 40"
```

A measurement counts with a margin: the largest change that is possible between its date and any date of the period. So the model holds at every date of the period, and every method that takes such a model works with it. It works with all five versions of the model and with readings that have an error (`v_error`). The statement is new and unpublished, with a proof checked inside this project (R-0248 in the [theory register](../theory/index.md)); for linear systems with a changing offset it is published (Bujarbaruah et al. 2019, Assumption 1 and eq. (6)).

What the end means:

- "Stays safe until 40" covers every step that starts from 20 until 40, and the state after it. It says nothing about steps outside of this period. When a new model and controller take over, the state at that moment must lie where the new controller works.
- For a goal that must be *reached*, compare the number of steps the controller needs (`controller.value`) with the period. A target that is reached later is not proven.
- New data (`model.update(..., times=...)`, {func}`~ddma.core.update_safety`) make the model sharper but never move the end. For a later period build a new model from all the data.
- The derivative bounds must hold at every date of the period, $W$ and the known part $g$ also at the date of every measurement.
- One model for a long period uses the worst date of the whole period. A plan can use a model per date instead: give {func}`~ddma.core.check_plan` a {class}`~ddma.core.SystemSchedule` with `model.on_boxes()` for each step ([planning](planning.md), section "Another model at each step").

With the limit 0, or without one, the system is a fixed one. Dates and period are then not used, the result has no end, and every number is as before.

## The online check

```python
monitor = ddma.AssumptionMonitor.for_model(model, Z, R, times=t)  # takes the limit of the model
monitor.observe(x, u, x_next, times=now)
Z, R = monitor.data()
t = monitor.times()  # for the next model
```

- Two points contradict each other only when they differ by more than the system can have changed in between.
- When they do, **the newer one is trusted** and the older ones are set aside. Of two points with the same date the one that arrived first is kept. An older point comes back when the only points it contradicted are set aside themselves. (For a fixed system nobody can say which one is wrong, and ddma keeps the first, as before.)
- After any contradiction `needs_refit` is True, because something you assumed is wrong and the results that rest on it have lost their proof. `needed()["change"]` says how many times larger the limit would have to be. **Raise the limit (or the assumption that is wrong) before you build the next model**: the points that are left agree with the old limit again, so a new model would look fine.
- Give a new model to the monitor with its period: `monitor.set_model(bounds, inside, valid_dates=model.valid_dates)`.
- After the last date of the model its cell bounds are no longer checked, and `needs_refit` is True.

{func}`ddma.check_data` takes `times` and `change` in the same way.

## Example: a car that gets heavier

`examples/changing_system.py` runs the heater and a car whose mass grows from 1200 to 1700 kg in ten minutes. Every 30 seconds it drives at 72 km/h towards a wall 100 m away, brakes as late as its model allows, and learns from the stop. The allowed change is 1 kg per second.

| Measurements | Wall hit in 20 drives | Smallest distance left |
|---|---|---|
| count for ever | 19 times | (hit) |
| with dates and the limit | never | 1.3 m |

This is a simulation of one made-up car, not a proof.

## What it can't do

- You must know the limit. Data can show that it is too small, never that it is large enough.
- A sudden change that nobody listed is noticed only after it happened. It needs a permanent margin, for example a larger $W$.
- Only {class}`~ddma.BoundedDerivativeModel` uses dates. The monotone models and the estimated bounds do not.
- MATLAB: planned.
