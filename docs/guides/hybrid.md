# Hybrid systems

A hybrid system has *modes* (heater on, heater off). In each mode its state flows by that mode's
dynamics, and now and then it jumps to another mode. This page says how ddma stores such a
system, how flow and jump make one step of a sampled controller, and what a guarantee is
worth. The system follows Tabuada 2009 (`tabuada2009verification`), Def. 7.3 and 7.5; the
steps of fixed length and their finite model are new and unpublished (R-0181 in the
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

Rules of fixed length allow **one jump per step** at most (`max_jumps`, a limit that can be
raised later).

**What happens inside the step.** The builder bounds the state over the whole step, not only at
its end. Example: a safety switch turns the heater off at 21.5 °C. From 21 °C the state after one minute
is again 21 °C (half a minute up, half a minute down), while a step that looks only at the end says 22 °C.
So:

- a pair of cell and input is refused when the state could leave the mode's region, or when
  the surroundings could jump on the way. With `inside="tubes"` the jump of the surroundings is
  computed instead (in the example the model then has the true end among its successors);
- a pair is refused when the controller's jump and one of the surroundings could fall into
  the same step;
- where the jump of the surroundings is computed, a system in which a second one could follow in
  the same step is refused with an error.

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
- More than one jump per step.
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
