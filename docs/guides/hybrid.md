# Hybrid systems

A hybrid system has *modes* (heater on, heater off). In each mode its state flows by that mode's
dynamics, and now and then it jumps to another mode. This page says how ddma stores such a
system, how flow and jump make one step of a sampled controller, and what a guarantee is
worth. The system follows Tabuada 2009 (`tabuada2009verification`), Def. 7.3 and 7.5; the
steps of fixed length and their finite model are new and unpublished (R-0181 and R-0230 in the
{doc}`theory register <../theory/index>`).

## The system

{class}`~ddma.core.HybridSystem` has, per mode, a system (its dynamics) and a *region* in which
the state must stay, and a list of {class}`~ddma.core.ModeJump` records. A jump has a source and
a target mode, a *guard* (where it may be taken), a *reset* (the state after it) and says who
decides: the controller or the surroundings (`chosen_by="environment"`).

- A jump **may** happen in its guard. It **must** happen only when the flow cannot go on in the
  region (Tabuada 2009, Ex. 7.4).
- Flow and jump are separate moves (`flow`, `jump`), as in the source.

## The running example: a heater

The temperature rises by 1 °C per minute when the heater is on and falls by 1 °C when it is
off. After a switch, two minutes must pass before the next one. The temperature must stay
between 18 and 22 °C.

```python
import numpy as np
import ddma
from ddma.core import (
    AffineReset,
    Box,
    HybridStep,
    HybridSystem,
    ModeJump,
    RateFlow,
    StepRule,
    build_hybrid_abstraction,
)

region = Box([18, 0], [22, np.inf])  # temperature, timer
ready = Box([-np.inf, 2], [np.inf, np.inf])  # the timer has reached 2 minutes
reset = AffineReset.assign(2, {1: 0.0})  # the timer goes back to 0
off, on = RateFlow([-1, 1]), RateFlow([1, 1])
H = HybridSystem(
    modes=["off", "on"],
    systems=(off.system(region), on.system(region)),
    jumps=(ModeJump("off", "on", ready, reset), ModeJump("on", "off", ready, reset)),
    flows=(off.flow, on.flow),
)
S = HybridStep(H, StepRule("jump_first", period=1.0))
X = ddma.UnboundedGrid([[18, 19, 20, 21, 22], [0, 1, 2, np.inf]])
A = build_hybrid_abstraction(S, X, flows=(off, on))
C = ddma.safety(A, np.ones(A.n_states, bool))
print(A.n_states, C.domain.sum())  # 24 18
```

From 24 states (2 modes, 4 temperature cells, 3 timer cells) the controller can keep the goal in
18. The six lost ones are those where the heater was switched too recently and the temperature is
too near the edge: on for less than a minute at 20 °C or more, on for less than two minutes at 21 °C
or more, and the same the other way round.

## One step

A sampled controller acts once per period $\tau$. {class}`~ddma.core.StepRule` puts flow and
jump together:

| rule | one step | from off, 19 °C, timer 2, "switch on" |
|---|---|---|
| `jump_first` (default) | the ordered jump, then flow for $\tau$ | on, 20 °C, timer 1 |
| `flow_first` | flow for $\tau$, then the ordered jump | on, 18 °C, timer 0 |
| `until_event` | flow until something happens; no fixed length | methods bring their own construction |

Rules of fixed length allow `max_jumps` jumps per step, one by default. See
[Several jumps in one step](#several-jumps-in-one-step).

**What happens inside the step.** The builder bounds the state over the whole step, not only at
its end. Example: a safety switch turns the heater off at 21.5 °C. From 21 °C the state after one minute
is again 21 °C (half a minute up, half a minute down), while a step that looks only at the end says 22 °C.
So:

- a pair of cell and input is refused when the state could leave the mode's region, or when
  the surroundings could jump on the way. With `inside="tubes"` the jump of the surroundings is
  computed instead (in the example the model then has the true end among its successors);
- a pair is refused when the controller's jump and those of the surroundings could be more than
  `max_jumps` in the same step;
- where the jumps of the surroundings are computed, a system in which more than `max_jumps` could
  follow each other in the same step is refused with an error.

The limit of one jump has a precedent: Zutshi, Sankaranarayanan and Tiwari 2012 (*Timed relational
abstractions for sampled data control systems*, CAV) verify sampled hybrid systems with at most one
jump of the plant per period, which they assume for simplicity from a least time between two jumps
(p. 350; `zutshi2012timed` in the bibliography).

**When the surroundings jump.** By default at any time of the step (`environment="anytime"`).
`"step_instants"` says that they jump only at $t = k\tau$, at most once at each. ddma cannot check
that, so the guarantee lists it as an assumption and is conditional. (Girard, Pola and Tabuada
2010, Sec. 4, assume the same instants for a switching done by a controller; asking it of the
surroundings is ddma's reading.) Discrete-time modes have step instants only; by default the
builder checks that no second jump could follow at the same instant.

## Several jumps in one step

A thermostat turns the heater off at 21.5 °C and on again at 20.5 °C. The temperature moves by 1 °C per
minute, and one step lasts two minutes. From 21 °C with the heater on, it goes off after half a minute,
on again after one and a half, and ends the step at 21 °C with the heater on: two jumps of the
surroundings in one step.

```python
on_region, off_region = Box([18], [21.5]), Box([20.5], [23])
cool, warm = RateFlow([-1.0]), RateFlow([1.0])
H = HybridSystem(
    modes=["off", "on"],
    systems=(cool.system(off_region), warm.system(on_region)),
    jumps=(
        ModeJump("on", "off", Box([21.5], [np.inf]), chosen_by="environment"),
        ModeJump("off", "on", Box([-np.inf], [20.5]), chosen_by="environment"),
    ),
    flows=(cool.flow, warm.flow),
)
S = HybridStep(H, StepRule(period=2.0, max_jumps=3))
X = (
    ddma.RectangularPartition([np.arange(20.5, 23.25, 0.25)]),
    ddma.RectangularPartition([np.arange(18, 21.75, 0.25)]),
)
A = build_hybrid_abstraction(S, X, flows=(cool, warm), inside="tubes")
print(S.step(("on", [21.0]), [0], event=[(0, 0.5), (1, 1.5)]))  # (1, array([21.]))
print(A.transitions.enabled_mask.all())  # True
```

- **What counts.** All jumps of the step count, the controller's (one at most, since it acts once
  per step) and those of the surroundings, also at the very start and end. From exactly 21.5 °C the
  thermostat jumps after 0, 1 and 2 minutes, so this example needs `max_jumps=3`. With at least
  $T_D$ between any two jumps, a step has at most $\lfloor \tau / T_D \rfloor + 1$ of them; the
  builder may ask for more, because it works with boxes that are larger than the true sets.
- **How they are found.** After each jump the builder keeps the box where the state landed and the
  earliest and latest time at which that can happen, and looks for the next jump only in the time that
  is left. From a start between 21 and 21.25 °C: off between 0.25 and 0.5 minutes, on again one minute
  later, and at the end between 21 and 21.25 °C again. Enclosing the times at which a guard is
  crossed is known from reachability analysis (Ramdani and Nedialkov 2011, *Computing reachable
  sets for uncertain nonlinear hybrid systems using interval constraint-propagation techniques*,
  Nonlinear Analysis: Hybrid Systems 5(2)). Its use in a model for controllers was not found and
  is marked new (R-0230).
- **When the limit is too low** the build stops and says so, or refuses the pair if the controller
  also jumps in that step or if leaving the region would need the extra jump. If the surroundings
  can jump without end at one instant, no limit is enough.
- **What it needs.** `inside="tubes"`, and bounds that know where the state is between two times:
  {class}`~ddma.core.RateFlow` does, {class}`~ddma.core.OracleFlow` with `between=`. Other bounds
  stay correct but coarse: a next jump may then follow at once.

A shorter step often avoids all this, but it also makes the controller act more often.

## Bounds on the flow

The builder needs one object per mode that bounds its flow ({class}`~ddma.core.ModeFlowBounds`):
{class}`~ddma.core.RateFlow` for constant rates or rates between two bounds, and
{class}`~ddma.core.OracleFlow` for any successor oracle of ddma together with a *tube*, a function
that returns boxes holding the state at every time of the step. Without a tube a
continuous-time mode is refused. ddma does not check a tube: unless you say why it is right
(`tube_assumption=`), the guarantee lists it as an assumption and is conditional. Discrete-time linear modes need nothing.

## When the guarantee holds

A controller found on the model keeps its goal at the step instants. The regions hold at all
times of every enabled step (discrete-time modes: a step may end outside its region where the
system must then jump into another one). For another set, {meth}`~ddma.core.HybridAbstraction.restrict`
disables the steps that could leave it on the way and returns the matching
{class}`~ddma.core.TimeScope`:

- `"end"`: at the step instants;
- `"jump_sides"`: also just before and just after every jump;
- `"all_times"`: always.

In the heater example the region is the goal, so the goal holds at all times.

## Reading the other mode records

- {meth}`~ddma.core.HybridSystem.from_switched`: a switched system may jump from every mode to
  every other one, everywhere. With `jump_first` its step is the old one.
- {meth}`~ddma.core.HybridSystem.from_piecewise`: a piecewise system jumps into the mode whose
  region the state has entered. With `flow_first` its step is the old one, with two
  differences: on a shared boundary both modes are possible (the old record takes the
  lowest), and a state that ends in no region blocks (in the old record it stays there).

Both readings are tested against the old records; the old ones are unchanged.

## Room left

- Jumps taken with a probability: the chooser `"chance"` is registered, no builder yet.
- Two or more jumps ordered by the controller for different times of one step.
- Steps until an event: the rule and the time scope `event_order` are there. The controllers of
  {doc}`Girard and Martin 2012 <../methods/girard2012synthesis>` use the rule: their mode changes
  when the state reaches a cell border. {doc}`Timed automata
  <../methods/alur1994theory>` (Alur and Dill 1994) use both: their steps end with an event, and
  what is checked is the order of the events. The {doc}`hybridization of a
  nonlinear system on a mesh <../methods/asarin2007hybridization>` (Asarin, Dang and Girard 2007)
  is a hybrid system in continuous time with one mode per cell and no controller.
- Cells that are not boxes. Boxes of any size and place work in every mode
  ({class}`~ddma.core.AdaptiveBoxPartition`, {class}`~ddma.core.BoxPartition`).
- MATLAB has no hybrid systems yet.
