# Time: sampling instants and between samples

Core change 5 of the wave-6 architecture review: a guarantee says where in time it holds.
A result about the time-$\tau$ sampled system of a continuous-time system holds for the
continuous-time system **at the sampling instants** $t = k\tau$ only; ddma now states this in
the record instead of a note. Design document (11 Dec 2026, thread "State sampled guarantees
at sampling instants"): "Sampled guarantees: at sampling instants and between samples". The
record design is ddma's own (no published source).

## The sampling link

A discrete-time time domain {class}`~ddma.core.DiscreteTime` may carry a
{class}`~ddma.core.SampledFrom` record: how the discrete-time system was made from a
continuous-time one.

| scheme | the step is | a guarantee on it holds for the continuous-time system |
|---|---|---|
| `exact` | the flow over one period (closed form, matrix exponential) | at the sampling instants (for disturbances held constant over each period, when the link says so) |
| `numerical` | an integrator's approximation of that flow (error not bounded) | at the sampling instants for the integrated model only: no bound links it to the true flow, and the description says so |
| `approximation` | a discretisation taken as the system (one Euler step) | nowhere: the claim is about the discretised model only |

The schemes form an open registry ({func}`~ddma.core.register_link_scheme`). The record also
says that the input is held constant over a period (zero-order hold) and whether the
disturbance is held constant (`"constant"`, ddma's samplers) or may vary within the period
(`"varying"`, the sampled system of `reissig2017feedback`, Def. VIII.1, eq. (22)). The link
decides what the claim covers: with a constant disturbance, an exact step is only part of
Reissig's sampled system (the disturbances constant on each period). It does not take part in equality, hashing, `repr` or `to_dict` of the time domain, so chaining
two steps, stored run keys and the MATLAB parity references are unchanged.

Who records it: {meth}`ddma.core.ContinuousTimeSystem.discretize` (scheme `numerical`, the
Runge-Kutta steps), the exact zero-order-hold sampler of the ARCH linear entries (`exact`),
the comparison harness for every continuous-time entry it samples (the scheme given to
{func}`ddma.comparison.register_sampler`; `exact` for the vehicle maze and network entries,
`numerical` otherwise), and the four Euler entries (`lorenz_tac`,
`lotka_volterra_2d_euler`, `acc_force_ifac`, `unicycle_mpc_online`: `approximation`).

## The time scope

{func}`ddma.core.time_scope` reads the scope off a system or time domain
({class}`~ddma.core.TimeScope`, kinds from an open registry):

| kind | when | description |
|---|---|---|
| `all_times` | continuous time | at all times |
| `sampling_instants` | discrete time linked to a continuous-time system by an `exact` or `numerical` scheme | at sampling instants (tau = ...; with the link's qualifiers: numerically integrated model, disturbance held constant over each period) |
| `chosen_instants` | discrete time with `durations` (steps of different length chosen by the controller, below), linked by an `exact` or `numerical` scheme | at chosen instants (tau_k in {...}) |
| `event_instants` | discrete time whose steps end when a condition on the state holds ({class}`~ddma.core.EventTime`, below), linked by an `exact` or `numerical` scheme | at event instants (tau_k in [..., ...]) |
| `one_time` | a probability bound at one time fixed in advance, on a continuous-time random system ({mod}`ddma.methods.stochastic_deviation`) | says nothing about other times or several times together |
| `steps` | discrete time with no link, or an `approximation` link | at every step (of the discretised model, not of the continuous-time system) |
| `none` | a static map | no time |
| `jump_sides` | a hybrid system whose steps were restricted so ({doc}`hybrid`) | at sampling instants (tau = ...) and on both sides of every jump |
| `event_order` | methods on hybrid systems without fixed steps | in the order of events, whatever their times |

Where it appears:

- {attr}`ddma.core.Abstraction.time_scope`: the scope set on the first guarantee, else the
  scope of the concrete system. `describe()` prints it; `to_dict()` adds it when it is
  stated on the guarantee or is "at sampling instants".
- {class}`ddma.core.Guarantee` has an optional `time_scope` (for results with no abstraction
  record); `describe()` and `to_dict()` give it when set.
- The comparison harness fills `GuaranteeSummary.time_scope` (a sentence) for every run on
  an entry linked to a continuous-time system, so result tables read, for example,
  `specification_satisfied (deterministic) at sampling instants (tau = 0.3; disturbance held
  constant over each period)`.

What a method is (sampled, continuous to continuous, discrete time) is never stored on the
method: it follows from the system it is given. The same grid method gives "at every step"
on a discrete-time model and "at sampling instants" on the sampled vehicle.

## Between samples

`TimeScope.between_samples` is a slot for a guarantee that the claim also holds between the
instants. Published arguments (read at the source, 11 Dec 2026):

- **A speed bound** (`liu2021closing`, Prop. 3, Sec. 3.2, proof in App. F). With
  $\lVert f(x, u) \rVert_\infty \le M$ on the domain $X$ and an additive disturbance of
  size at most $\delta$, every time $t$ lies within $\tau/2$ of an instant $i\tau$, so
  $\lVert x(t) - x(i\tau) \rVert_\infty \le (M + \delta)\tau/2$, and a specification
  strengthened by $\varepsilon \ge (M + \delta)\tau/2$ (in the same norm) on the sampled
  path holds in continuous time. Conditions to keep when ddma uses it: the bound must hold
  wherever the trajectory can be between two instants (Liu takes the whole domain $X$ and
  trajectories that stay in it; a bound on the safe set alone needs a first-exit argument);
  times after the last checked instant are not covered; the strengthening uses the norm of
  the bound.
- **A bound on how fast a signal changes** (`fainekos2007robust`, Thm. 1, Cor. 1,
  Assumptions 1-3). If $d(s(t), s(t')) \le E(\lvert t - t' \rvert)$ and the samples are at
  most $\Delta\tau$ apart, a sampled signal that satisfies the strengthened formula
  $H(\varphi)$ with robustness above $E(\Delta\tau)$ satisfies $\varphi$ in continuous time
  (Assumption 2: $\Delta\tau$ below the shortest length of the time windows of $\varphi$ and
  $H(\varphi)$, a third of the shortest window of $\varphi$ being sufficient; Assumption 3,
  finite windows, only on a bounded time domain).
  The margin is $E(\Delta\tau)$, for example $L\,\Delta\tau$, not half of it.
- **A reach tube over the period**. For autonomous linear systems $\dot x = Ax$ the tube
  $R_{[0,\tau]}(Z)$ of a zonotope $Z$ is enclosed by an inflated zonotope
  (`tabuada2009verification`, Prop. 7.31), which Sec. 10.3 (p. 161) proposes for the
  inter-sample question; `li2015computing` (Def. 1, Thm. 1) builds abstractions whose
  conditions use local tubes over each transition's duration (chosen per cell and input).
- **The general frame** (`reissig2017feedback`, Sec. VI-B, the remark before Thm. VI.4,
  pointing to Fainekos, Girard, Kress-Gazit and Pappas 2009): perturbation maps on the
  outputs give a robust specification, so that properties of the sampled behaviour carry
  over to continuous time. Thm. VI.4 itself is about the sampled closed loop.

- **Random systems**: for linear systems with Brownian noise the exits between the instants can be
  bounded in probability ({doc}`/methods/laurenti2021formal`, [R-0143](../theory/R-0143.md)). The speed margin
  does not apply to them, since a Brownian path has no bounded speed.

The CORA and JuliaReach tube entries check the time between samples themselves (metric
`proved_safe_dense_time`). For every other method the comparison harness offers the speed
margin as an option (below).

## The speed margin (option `between_samples`)

Agreed with Anas on 14 Dec 2026: off by default; when it is on, a run reports both the
result at the sampling instants and the result at all times.

```python
from dataclasses import replace
from ddma.comparison import compare, default_budget

b = default_budget("vehicle_reach_kazemi")
on = replace(b, options={**b.options, "between_samples": "speed_margin"})
res = compare(["vehicle_reach_kazemi"], budgets={"vehicle_reach_kazemi": on})
# runs under "vehicle_reach_kazemi" (sampling instants, the usual run and stored key) and
# under "vehicle_reach_kazemi.all_times" (strengthened specification, all times)
```

**The result used** (R-0065, new; ddma's own proof after `liu2021closing`, Prop. 3(1), and
the estimate (19) of its App. F, which sits in the proof of part (2): Liu proves the
direction ddma uses only by reference to an earlier paper of his). Let the continuous-time system satisfy $|\dot x_j| \le v_j$ on a box $Y$ for every
input of $U$ and disturbance of $W$, and let $Y \supseteq X \oplus \rho$ with
$\rho_j > v_j\tau$. Then a trajectory with $x(i\tau) \in X$ stays in $Y$ over the period,
and every time $t$ of the period lies within $\tau/2$ of an instant $s$ with
$|x_j(t) - x_j(s)| \le m_j := v_j\tau/2$. Hence, if the sampled states avoid $A \oplus m$
and keep to $S \ominus m$, the trajectory avoids $A$ and keeps to $S$ at all times; a sampled
state in a target is the continuous-time state at that instant, so targets are not shrunk.
The sampled states must lie in $X$ at every instant (the harness's tasks and the grid
methods ensure it). What is ddma's own, compared with Liu's statement: one margin per coordinate (Liu: one number
$(M + \delta)\tau/2$ in the infinity norm), the region $Y$ (Liu's transitions stay in $X$ by
definition) and the targets kept. Fainekos and Pappas (2007, Thm. 1) use the full $E(\Delta\tau)$
because their theorem covers every time within $\Delta\tau$ of a sample on both sides, which
timed formulas and unequal sample spacing need; for untimed specifications with equal steps
the nearer instant is at most $\tau/2$ away.

**What the harness does** (`ddma.comparison._between`, `ddma.core.guarantee.intersample`):

| specification | strengthened |
|---|---|
| reach-avoid | avoid set grown by $m$; target unchanged |
| safety | safe set eroded by $m$ |
| LTL, a conjunction of $G\,\neg a$, $F\,p$, $G F\,p$, $\neg a\;U\;(p \wedge \neg a)$ | $a$ grown by $m$; $p$ unchanged (a plain $\neg a\;U\;p$ is refused: with $p$ kept, the state that reaches $p$ must also keep the margin from $a$) |
| a set the state must not leave at any time (`register_stay_in`) | the slabs of $X$ within $m$ of its faces added to the avoid set |

The speed bound comes from the model: exact for continuous-time linear systems (the maximum of
$|(Ax + Bu + Ew + c)_j|$ over the boxes), and from a registered rule otherwise
(`register_speed_bound`; the vehicle: $(1.267 + \bar w_1, 1.267 + \bar w_2, 1.557 + \bar w_3)$ on
$U = [-1, 1]^2$). Data-driven methods use the same known bound; their all-times result names
the assumption `speed_bound`. The outer walls of the maze count (the three reach-avoid maze
entries; Anas, 14 Dec 2026), so starts on the edge of $X$, such as Kazemi's $(0, 1.2, 0)$,
cannot be certified at all times.

**Where it does not apply** (the run is reported as not applicable, with the reason):
entries sampled with a numerical integrator (`dcdc_boost`, the Saoud vehicles: the sampled
result is about the integrator's model) or an Euler step; entries whose state set is
unbounded (the ARCH building and ISS entries: no finite speed bound on $X$; a reach tube is
needed there); other specification kinds (output safety). On the consensus network the
bound over the box is loose (a margin wider than $X$), so nothing is certified at all times.

| entry | margin $m$ (x, y, heading) |
|---|---|
| `vehicle_reach_kazemi`, `vehicle_reach_course` ($\tau = 0.3$, $\bar w_1 = 0.01$) | 0.192, 0.190, 0.234 |
| `vehicle_reach_ajeleye` ($\tau = 0.25$, $\bar w = (0.15, 0.15, 0.015)$) | 0.177, 0.177, 0.197 |
| `vehicle_patrol_reissig` ($\tau = 0.3$, no disturbance) | 0.190, 0.190, 0.234 |

## Steps of different length (CR-7)

Core change CR-7 (requirement 3; Anas, 15 Dec 2026: the controller chooses the durations
now, durations decided by the system later). The controller picks, at every step, an input
$u$ **and** how long to hold it, $\tau$, from a finite set $\mathcal{T}$
(`janssens2025agile`, eqs. (6)-(7)). The concrete system is then the discrete-time system with
inputs $(u, \tau)$ and step $x^+ = \varphi(\tau, x, u, w)$; with $\mathcal{T} = \{\tau\}$ it is
the usual time-$\tau$ sampled system.

```python
from ddma.core import with_durations, input_durations
from ddma.methods.durations import build_duration_abstraction
import ddma

S = with_durations(car, (0.2, 0.3, 0.4, 0.5), flow=exact_flow)  # inputs (u, tau)
A = build_duration_abstraction(make, (0.2, 0.3, 0.4, 0.5), system=S)  # make(tau): grid
costs = ddma.cell_costs(A, target, avoid, step=input_durations(A))  # time to target
C = ddma.optimal_control(A, costs, "minimum_time")
C.cost_bound(x0)  # proven worst-case time, the sum of the chosen durations
```

- **Time domain**: {class}`~ddma.core.DiscreteTime` with `durations` (and no period); the
  time scope is `chosen_instants`: a result holds at $t_k = \tau_0 + \dots + \tau_{k-1}$, where
  $\tau_i$ is the duration chosen at step $i$, and nothing is claimed between them unless the
  per-step margin below is used. The joined abstraction's guarantee says "at chosen instants"
  only when it is given the system with durations (`system=S`, made with an exact or
  numerical flow); without it the scope is plain `steps`.
- **Abstraction**: one grid abstraction per duration on the same grid, joined
  ({func}`ddma.methods.durations.stack_durations`); the input $(u, \tau)$ has the transitions
  of $u$ in the abstraction of $\tau$. "x lies in the cell" stays a feedback refinement
  relation (`janssens2025agile`, Thm. 1; theory register [R-0073](../theory/R-0073.md)).
  {class}`~ddma.core.StackedTransitions` does the same for any finite systems.
- **Costs**: the running cost of $(u, \tau)$ is $\tau$, so the value of Reissig and Rungger's
  Algorithm 1 is a proven upper bound on the time to the target (R-0067, R-0068). The proven
  bound with all durations is never larger than with one alone, on the same grid
  [elementary]: on the maze of
  `reproductions/cdc2025_janssens.py` some single durations cannot reach the target at all.
- **Between the chosen instants** (R-0074, new): the speed margin of the previous section
  with each step's own length. Every time of a step of length $\tau$ lies within $\tau/2$ of
  one of its two ends, so both ends must keep the margin $v\tau/2$ from the unsafe sets. That
  is a condition on the step (its start cell and all its successor cells), not on a state:
  {func}`ddma.methods.durations.clear_between_instants` gives, per duration, the steps that
  meet it ({func}`ddma.core.keep_clear`), the others are disabled, and the abstraction's
  time scope then says "at chosen instants ... and between them" (with `system=S`; the
  guarantee's status is then that of R-0074, new). Long steps need more room than short
  ones.

## Steps whose length the system decides (events)

Core part 11a (Anas, 25 Dec 2026). So far a clock or the controller said when a step ends. Many
sensors work differently: they report when something has happened. A room thermometer sends the
temperature when it has changed by one degree since the last message. After such a message the
controller sets the heater and waits, without knowing for how long.

**A step by hand.** A tank fills with 2 cm per minute and a bell rings at 6 cm. The controller
knows only that the level is now between 3 and 4 cm. From 4 cm the bell rings after
$(6 - 4)/2 = 1$ minute, from 3 cm after $(6 - 3)/2 = 1.5$ minutes. So the step lasts between 1 and
1.5 minutes, and at its end the level is 6 cm, whatever it was before. The finite model stores
exactly that: per cell and input an *interval* of durations, and the cells where the step can end.

```python
from ddma.core import Box, EventRule, RateFlow, SetTrigger, event_steps

bell = EventRule(SetTrigger(Box([6.0], [float("inf")])), shortest=0.1, longest=10.0)
tank = RateFlow(lambda u: [u[0]])  # the level rises with u cm per minute
s = event_steps(tank, bell, [[3.0]], [[4.0]], [2.0], pieces=990)
s.shortest, s.longest  # about 1 and 1.5; the level at the end is s.lo = s.hi = 6
```

**The rule** ({class}`~ddma.core.EventRule`) has a condition, a shortest wait and a longest wait.
The shortest wait must be positive, so that not infinitely many events come in a finite time.
The longest wait makes sure that the controller hears something. With `every=h` the condition is
looked at only every $h$ (periodic checks).

| condition | the step ends when |
|---|---|
| {class}`~ddma.core.ChangeTrigger` | a coordinate has changed by its threshold since the last reading (`ding2023synthesis`); the threshold may be part of the input |
| {class}`~ddma.core.SetTrigger` | the state is in a set, for example a level is reached |
| {class}`~ddma.core.RelativeErrorTrigger` | the state has moved far compared with its size (`tabuada2007event`, `sharifikolarijani2018formal`) |
| {class}`~ddma.core.AnyMoment` | nobody knows why; the result then holds for every reason |

Any object with the methods of {class}`~ddma.core.StepTrigger` works too.

**A room with a heater** (`examples/room_event_readings.py`). The room cools towards 10 °C
outside, $\dot x = -0.05 (x - 10) + u$ in degrees per minute, with heater $u \in \{0, 0.5, 1\}$.
From 16.03 °C the goal is 19.5 to 21 °C.

```python
from ddma.methods.event_steps import build_event_abstraction

rule = EventRule(ChangeTrigger([1.0]), shortest=0.1, longest=10.0)
system = event_system(room, rule, flow=flow)
tubes = OracleTubes(bounds, room, longest=10.0)  # bounds(t): an oracle for the time t
A = build_event_abstraction(tubes, X, heaters, [100], rule, pieces=64, stay_in=X, system=system)

ddma.reach_avoid(A, target)  # counts readings
costs = ddma.cell_costs(A, target, step=step_durations(A)[1])  # the longest duration
ddma.optimal_control(A, costs).cost_bound(x0)  # proven time, although no step has a known one
```

| a reading | proven number of readings | proven time | one run |
|---|---|---|---|
| after a change of 1 °C | at most 4 | at most 8.0 min | 4 readings, 6.7 min |
| after a change of 0.5 °C | at most 9 | at most 10.2 min | 7 readings, 5.8 min |
| every minute | at most 7 | at most 7 min | |

- **What is proven.** "x lies in the cell" is a feedback refinement relation from the system with
  events to the model (new, reviewed: R-0275), so every solver for
  safety, reaching and temporal logic applies. Results count readings, not minutes: the time
  scope is `event_instants`, and a goal such as "within 5 minutes" does not carry over
  ({func}`~ddma.core.carry_over`). A bound on the time comes from the costs, as above.
- **Between the readings.** `avoid` and `stay_in` keep only the steps in which the state is clear
  at *all* times, checked on the states of the whole step and not with the speed margin.
- **Bounds on the flow.** {class}`~ddma.core.RateFlow` for constant rates,
  {class}`~ddma.core.OracleFlow` with `between`, or {class}`~ddma.core.OracleTubes`, which makes
  bounds for all times out of any successor oracle and a bound on the speed (R-0065).
- **`pieces`**: into how many parts the waiting time is cut. More parts give shorter intervals and
  take longer. Doubling never makes the interval longer, if the bounds on the flow do not get worse.
- **Sources.** Sharifi Kolarijani and Mazo (2018, Sec. III) compute such intervals for a linear loop
  with a given feedback, Ding, Hashimoto and Takai (2023, Defs. 5 and 6) look for a controller of an
  epidemic model. The general form here is ddma's own; the two waits are too.
- **Cells on lines.** When one coordinate alone triggers, by whole grid steps, every event after the
  first lies on a grid line. {func}`ddma.methods.event_lines.build_line_abstraction` uses pieces of
  these lines as cells, which is sharper than boxes ({doc}`Ding, Hashimoto and Takai 2023
  </methods/ding2023synthesis>`).
- **Cones as cells.** For a linear loop with a given feedback and a condition such as
  {class}`~ddma.core.RelativeErrorTrigger`, only the direction of the state decides how long a step
  lasts. {func}`ddma.methods.event_cones.cone_model` uses cones as cells, gives sharp intervals and
  a timed automaton ({doc}`Sharifi Kolarijani and Mazo 2018 </methods/sharifikolarijani2018formal>`).
- **In the comparison.** `ddma.event_steps.reach` lets the controller choose an input and a
  threshold on every reach entry with a Lipschitz matrix.
- **Networks.** Parts with events of their own end their steps at different times, so
  {func}`~ddma.core.interconnect` refuses them. Wire the continuous-time systems and give the
  network one rule. Controllers that act at fixed times can be wired to continuous-time parts
  ({doc}`composition`); the network then speaks at the instants of the controllers.
- **Late or lost readings.** {mod}`ddma.methods.late_readings` counts delays in steps. On a model
  with events that means "so many readings later"; a delay given in minutes is not covered.
- **Time domain.** {class}`~ddma.core.EventTime` is a kind of {class}`~ddma.core.DiscreteTime`
  with no period: moves are counted. It is never equal to a clock with a period, so the two are
  not chained by accident.

## Room left

Not built:

- *Distances that allow a mismatch in timing* between recorded signals (the Skorokhod distance,
  `deshmukh2017quantifying`): signals carry their own time stamps (CR-1), so such a distance
  is a new function beside {func}`~ddma.core.signal_distance`.
- Costs that grow with the true duration of a step inside the solvers' lower bounds, and timed
  models that keep the clock for steps with inputs to choose (for a loop with a given feedback
  {meth}`ddma.methods.event_cones.ConeModel.timed_automaton` gives one).
- MATLAB has no durations and no events yet.
