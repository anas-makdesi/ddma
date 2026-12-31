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

A measurement counts with a margin: the largest change that is possible between its date and any date of the period. So the model holds at every date of the period, and every method that takes such a model works with it. It works with all five versions of the model and with readings that have an error (`v_error`). The statement is new and unpublished, with a proof checked inside this project (R-0248 in the [theory register](../theory/index.md)); for linear systems with a changing offset it is published (Bujarbaruah et al. 2021, Assumption 1 and eq. (6)).

What the end means:

- "Stays safe until 40" covers every step that starts from 20 until 40, and the state after it. It says nothing about steps outside of this period. When a new model and controller take over, the state at that moment must lie where the new controller works.
- For a goal that must be *reached*, compare the number of steps the controller needs (`controller.value`) with the period. A target that is reached later is not proven.
- New data (`model.update(..., times=...)`, {func}`~ddma.core.update_safety`) make the model sharper but never move the end, and after the end {func}`~ddma.core.after_update` answers "to recompute". For a later period build a new model from all the data.
- The derivative bounds must hold at every date of the period, $W$ and the known part $g$ also at the date of every measurement.
- One model for a long period uses the worst date of the whole period. A plan can use a model per date instead: give {func}`~ddma.core.check_plan` a {class}`~ddma.core.SystemSchedule` with `model.on_boxes()` for each step ([planning](planning.md), section "Another model at each step").

With the limit 0, or without one, the system is a fixed one. Dates and period are then not used, the result has no end, and every number is as before.

## An end date for an old result

A controller that was proven once usually has some **room left**: it would also work if every step were pushed a little more. When you know how fast the system changes, you know when that room is used up. No new model and no new controller is needed.

By hand: $x^+ = 2x + u + w$ with $\lvert w \rvert \le 0.9$, proven to stay in $\lvert x \rvert \le 4$. From $x = 4$ the controller uses $u = -5$, so the next state is at most $8 - 5 + 0.9 = 3.9$. The room up to 4 is 0.1. If the system shifts by at most 0.01 more in every step, the shifts are 0, 0.01, ..., 0.09 in the first ten steps. All are below 0.1, so ten steps are proven.

```python
from ddma.methods.robustness_margins import end_date

old = end_date(controller, 0.01, since=0, inputs="best")
old.room  # how much each coordinate of the next state may move
old.dates  # ValidDates(first=0, last=...)
old.dates.steps()  # how many steps in a row that covers
old.controller  # the controller this holds for
```

The heater from above gives the same end by both ways. The proof for minute 0 alone has the room 0.3 (the room gains at least $1.0 - 0.7$ degrees per minute), and $0.3 / 0.01 = 30$ minutes: the 30 steps before 10:30. (The model for the whole period covers the step at 10:30 as well.)

- `since` is the date for which the proof was made. Leave it out when the result names its dates; the new end is then counted from the old one.
- `inputs="all"` (the default) speaks about the controller as it is. Then the input with the least room counts, and the room is often 0. `inputs="best"` keeps, in every cell, only inputs with enough room, which often gives a later end.
- **The limit must hold everywhere**: for the whole step, with the known part $g$ and the disturbances, at every state of the grid and every input. For a model from dated measurements the limit has to hold at measured points only, so ask yourself again whether your number is good enough.
- The end is safe, not exact. When successors touch a cell that is not allowed, or the border of the grid, there is no room, and the end stays where it was. A finer grid can help.
- It works for "stay safe" and for "reach a target" (which counts only when it is reached before the end), with controllers of {func}`ddma.safety` and {func}`ddma.reach_avoid`. Other methods that know their room can use {func}`ddma.core.with_end_date`.

**After new data.** {func}`~ddma.core.after_update` now looks at the dates:

```python
after_update(old.guarantee, all_data)  # "holds" until the end, "to_recompute" after it
after_update(controller.guarantee, all_data, change=0.01)  # "to_recompute": it names no end
```

"Now" is the date of the last transition, or `now=`. The verdict names the period (`valid_dates`). New data never move the end, and a result can't get an end date twice, because its room is used up at the end. When `change=` is larger than the limit behind the dates, the answer is "to recompute" too. That includes the limit the model was built with, so use the same number in both places. The update steps ({func}`~ddma.core.update_safety` and the others) judge the old result in the same way when you pass `guarantee=old.guarantee`. "Holds" is then about `old.controller` only: the new controller they return has the dates of its own model. They refuse new data when the result has an end but the model counts every measurement for ever.

The statement is new and elementary, with a proof checked inside this project (R-0358). Its two parts are published: the room of a controller on a grid (Ait Si, Girard and Saoud 2026, eq. (5), Thms. 4 and 5) and the life of any certificate that changes at a limited speed (Malik 2026, Defs. 3.1 and 3.4), from which "room divided by speed" follows.

## Changes that are announced

Sometimes the change is known a little ahead: a car sees the hill before it is on it. Then there are several models, one per mode, and a promise about how early each change is announced and how long a mode lasts. {class}`~ddma.core.PreviewAutomaton` writes the promise down, and {func}`~ddma.methods.preview_control.preview_safe_sets` finds the safe starts and a controller that uses the notices. In a small example a start at $x = 1.7$ is safe when changes are announced two steps ahead, and not proven with one step. The numbers are calculated by hand on the page {doc}`/methods/liu2019safety`.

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

## A known system with an unknown push

If you know the system up to an offset that drifts (the slope of a road), you can also plan ahead with what is known about it: {doc}`Bujarbaruah et al. 2021 <../methods/bujarbaruah2019adaptive>`. At $x = 0$ the input 0 leads to 0.45, with a noise of 0.1. So the offset was at least 0.35, and if it changes by at most 0.05 per step, it is at least 0.30 now and at least 0.25 one step later.

## What it can't do

- You must know the limit. Data can show that it is too small, never that it is large enough.
- A sudden change that nobody listed is noticed only after it happened. It needs a permanent margin, for example a larger $W$.
- Only {class}`~ddma.BoundedDerivativeModel` uses dates. The monotone models and the estimated bounds do not.
- MATLAB: planned.
