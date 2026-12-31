# Data and how it was sampled

Core change 9 of the wave-6 architecture review: one record for the data every data-driven
method learns from, and one record for **how the data were drawn**, so that a method can
say what it needs of its data and the core can check it. This page is the design: what is
built, the source of every rule, and where the parts that are not built yet will go.
**No computed result of any method changes.**

## Why the draw matters

The same transitions can support very different statements depending on how they were
collected:

- A **worst-case model built from given bounds** (a simulating map, `makdesi2024datadriven`,
  Def. 3, Thm. 1; the bounded-derivative models, Sec. III-C, Prop. 8) holds for *any* set
  of true transitions: these results assume only that every data point comes from the map.
  Anas's ADHS 2024 paper says it in words for its method (`makdesi2024online`, Sec. 2),
  and ddma reads it for every worst-case model from given bounds: the data may be
  independent samples, "however, our approach does not require the use of
  independent samples. Instead, we can collect the data by recording the evolution of the
  true system over a given period. In that case, we would have $x'_k = x_{k+1}$."
- An **estimate with a confidence level** $1 - \beta$ (the Jacobian and disturbance bounds of
  `makdesi2024datadriven`, Prop. 9, and the other scenario statements of ddma) rests on the
  scenario theorem of Campi and Garatti (`campi2008exact`, Thm. 1), which assumes
  independent, identically distributed (i.i.d.) samples. In Prop. 9 the samples are the
  quadruples $(z_k, y_k, z'_k, y'_k)$, pairs formed from disjoint rows of i.i.d. points
  $z_i \sim \mu$; its violation level is about a fresh sample from the **same law**.
- The **scenario growth bounds** of Kazemi et al. (`kazemi2024datadriven`, Alg. 1) draw, for
  each pair of a state cell and an input point, $N$ i.i.d. points uniformly on the cell
  times $W$ with the input fixed; the confidence is split over the pairs (union bound), so
  no independence across pairs is assumed. The whole data set is not one i.i.d. draw.
- **Conformal** statements need less than i.i.d.: exchangeable data, whose joint law does not
  change when the points are permuted (`shafer2008tutorial`, Sec. 3 and App. A). No ddma
  method uses this yet; the record has room for it.

Until now the i.i.d. assumption was a sentence in a guarantee, written by each method.
Trajectory data (runs of the real system) would have been accepted by a scenario estimate
without complaint.

## What is built

| object | class | what it is |
|---|---|---|
| how the data were drawn | {class}`~ddma.core.Sampling` | the scheme, the laws, how $w$ was drawn, which fields are measured through the noise $v$, unknown constants, the sampling period $\tau$, the coordinate frames applied, the source |
| kinds of sampling | {func}`~ddma.core.register_sampling_scheme`, {func}`~ddma.core.sampling_schemes` | an open registry, like the relation kinds: `unknown`, `iid`, `per_cell`, `stratified`, `trajectory`, `exchangeable`, `designed`; each says whether its points are independent, exchangeable, random |
| laws | {class}`~ddma.core.SetLaw`, {class}`~ddma.core.ProductLaw`, {class}`~ddma.core.ImageLaw`, {class}`~ddma.core.PerCellLaw` | the law of the points a set draws, independent parts, the image law under a map ($\mu \circ (\Phi \times \Psi)^{-1}$ for data), and points placed cell by cell on a grid (uniform, one per sub-cell, or sub-cell centres; one law per cell, not one law of the data set) |
| unknown constants | {class}`~ddma.core.UnknownConstants` | $\lambda \in \Lambda$, one value for the whole data set; used by {class}`~ddma.core.ParametricSystem` and shrunk from data by {func}`~ddma.core.consistent_constants` ({doc}`constants`) |
| what a method needs | {class}`~ddma.core.DataNeeds`, {data}`~ddma.core.ANY_TRUE_TRANSITIONS`, {data}`~ddma.core.INDEPENDENT_DRAWS`, {func}`~ddma.core.require` | the schemes it accepts, or "independent" / "exchangeable"; exact states; states at all |
| a limit on samples | {class}`~ddma.core.SampleMeter`, {class}`~ddma.core.SampleLimitExceeded` | counts the samples taken from a system (recorded rows and simulator queries) and refuses more than the limit; the comparison gives every method the same one ({doc}`comparison`) |
| the data | {class}`~ddma.core.TransitionData` (extended) | `sampling`; `run` and `step` per row (trajectories, chaining checked); `batch` per row (update batches); `times` (time stamps) |

### The rules

| need | accepted | source |
|---|---|---|
| {data}`~ddma.core.ANY_TRUE_TRANSITIONS` (worst-case models from given bounds) | every scheme, exact states | `makdesi2024datadriven`, Def. 3, Thm. 1, Prop. 8; `makdesi2024online`, Sec. 2 |
| {data}`~ddma.core.INDEPENDENT_DRAWS` (a confidence level over the draw) | `iid` only | `makdesi2024datadriven`, Prop. 9; `campi2008exact`, Thm. 1 |
| exchangeable (`DataNeeds(exchangeable=True)`, for conformal statements later) | `iid`, `exchangeable` | `shafer2008tutorial`, Sec. 3 |

Data with no record (plain arrays, or a `TransitionData` built by hand) have the scheme
`unknown`: worst-case methods accept them, an estimate with a confidence level does not. The
record describes the draw; ddma cannot test independence from a finite sample, so it is
stated by whoever produced the data (as the i.i.d. assumption of a guarantee always was).

### Who records what

- {meth}`ddma.core.DiscreteTimeSystem.sample_transitions` (also through a discrete-time
  {class}`~ddma.core.LinearSystem` and a sampled continuous-time system): `iid`, the product law of the state and input sets'
  own draws (uniform on a box), the disturbance's law (uniform on its support when none is
  given, a choice of ddma), the period $\tau$ of a sampled system. Same arrays as before.
- {meth}`ddma.core.DiscreteTimeSystem.sample_trajectories` (new): `trajectory`, runs from
  $X_0$ with inputs drawn at every step; rows chain, $x_k^+ = x_{k+1}$.
- {meth}`ddma.core.SetValuedMap.sample_pairs`: `iid` on the domain.
- {meth}`ddma.benchmarks.Benchmark.sample_transitions` and the new
  {meth}`~ddma.benchmarks.Benchmark.data_sampling` (the record without drawing): `iid`, the
  entry as source, the source's data law in the note.
- The comparison harness: `ctx.transitions()` and `ctx.sampling` give the shared draw as a
  record. Every method on the data track declares `data_needs` at registration; the harness
  checks it before the run (a method whose needs are not met is "not applicable", with the
  reason). Today all harness data are i.i.d., so every check passes: the estimated
  bounded-derivative methods (data, simulator and bound-estimator variants) declare
  {data}`~ddma.core.INDEPENDENT_DRAWS`, the worst-case ones
  {data}`~ddma.core.ANY_TRUE_TRANSITIONS`. Methods on the simulator track that draw their
  own points (Kazemi et al., Ajeleye et al.) state no need on the shared data.
- The simulator-track grid builders record their own draw (final pass FP-4) as the
  abstraction's `sampling`, also in its record's method parameters:
  {func}`~ddma.methods.scenario_growth.build_scenario_abstraction` (Kazemi et al. 2024,
  Alg. 1) `per_cell`, $N$ i.i.d. points uniform on each cell, drawn again for every input
  point, $w$ i.i.d. uniform on $W$;
  {func}`~ddma.methods.growth_bound.build_growth_bound_abstraction` (Ajeleye et al. 2023,
  one representative point per sub-cell, Sec. III-C) `designed` for the sub-cell centres
  (ddma's default), `stratified` for one uniform point per sub-cell; ddma uses one set of
  points per cell for all inputs (its choice, not the source's); the simulator's
  disturbance is unknown to the method; the bounded-derivative reach grids that learn from
  the same points carry the same record. `keep_draws=True` also keeps the drawn
  transitions as a {class}`~ddma.core.TransitionData` (`draws`; $|Q|\,|P|\,N$ rows, so
  off by default; the drawn $w$ of Kazemi et al. are not stored, the data record has no
  field for them). The centre successors stay the builders' own arrays.
- Functions that take a `TransitionData` (`transitions_to_data`,
  `BoundedDerivativeModel.update`) check {data}`~ddma.core.ANY_TRUE_TRANSITIONS`
  (refuse output-only data and states read through noise; a model built with `v_error`
  takes readings).

### Trajectories and incremental data

{meth}`TransitionData.from_trajectories <ddma.core.TransitionData.from_trajectories>` builds
the rows $(x_k, u_k, x_{k+1})$ of runs, and the constructor checks that two rows of one run
with consecutive steps chain exactly (`makdesi2024online`, Sec. 2). {meth}`extend
<ddma.core.TransitionData.extend>` appends an update batch (numbered rows, runs renumbered),
and {meth}`since <ddma.core.TransitionData.since>` gives the rows a model has not seen yet:
for the minimal simulating map the map of the union of two data sets is the intersection of
their maps (`makdesi2024datadriven`, Prop. 3), the paper states the same for the
partitioned map (Sec. II-C, after Thm. 2), and it carries over to the bounded-derivative
maps of Prop. 8 because their transform acts on each point separately (elementary; the
docstring of `BoundedDerivativeModel.update`, which learns one batch at a time). When two
parts are combined, ddma cannot tell whether they are independent draws of one law
(`d.extend(d)` is not), so the combined record is `unknown` unless the caller passes one;
two trajectory data sets stay trajectory data (every row is still a step of a true run). A
rule of ddma, conservative.

### Coordinate changes

{meth}`TransitionData.transform <ddma.core.TransitionData.transform>` gives
$(\Phi(x_i), \Psi(u_i), \Phi(x_i^+))$ for bijections $\Phi$, $\Psi$: if
$x_i^+ = f(x_i, u_i, w_i)$, then $\Phi(x_i^+)$ is the successor of $\Phi(x_i)$ under
$\Psi(u_i)$ for the system written in the new coordinates, so only forward evaluations at
the data points are needed [elementary]. The sampling record gets the frame's name and the
image law $\mu \circ (\Phi \times \Psi)^{-1}$ (bijections measurable with measurable
inverses); an event of the new data is an event of the old data, so a statement about a
fresh sample carries over to the image law [elementary]. What does not carry over by itself:
the assumptions of a method (monotone, Jacobian bounds) are statements in one frame, and
every step that turns probability into geometry (a uniform density on a cell, a covering
radius) must be redone in the new frame; a uniform law stays uniform under an affine
bijection and in general not under a nonlinear map. What relations and guarantees become
under a coordinate change is new work (theory register R-0050, new; it belongs to the later
core change on frames and cones). Data whose states are measured through noise are refused
(the noise is not transported).

### Data read by a sensor with an error

A system with `measurement_noise` gives readings $\hat x = x + v$, $v \in V$, instead of states.
A model that takes them for exact makes false claims. The models below correct for the error
([R-0206](../theory/R-0206.md)) and contain the true $f + g + W$:

```python
data = system.sample_transitions(rng, 4000)  # system with measurement_noise=Box([-0.1], [0.1])
X, U, Xn = data.readings()  # data.arrays() refuses: these states are not exact
model = ddma.BoundedDerivativeModel.from_data(
    X, U, Xn, partition, A_lo, A_hi, B_lo, B_hi, w_lo, w_hi, v_error=data.reading_error
)
```

For monotone maps, {class}`ddma.PartitionedSimulatingMap` and {class}`ddma.MinimalSimulatingMap`
take the error box of $z = (x, u)$ as `z_error` (0 on the inputs) and that of the values as
`r_error`. If a known part $g$ was subtracted from the values, `r_error` must also cover the change
of $g$ between the true state and its reading. Data that are combined keep an error box that covers all parts. The slope and
disturbance bounds must be given: the estimates of ddma assume exact states.

`examples/sensor_error_room.py` learns a heated room from 4,000 readings of a thermometer and
controls it through the same thermometer. The temperature must stay in [19.5, 20.5] °C. The table
shows how many of 5,000 true transitions lie outside the learned model:

| sensor error | monotone, corrected | not corrected | bounded slopes, corrected | not corrected | share of the band guaranteed |
|---|---|---|---|---|---|
| 0 °C | 0 | 0 | 0 | 0 | 100 % |
| 0.05 °C | 0 | 220 | 0 | 539 | 100 % |
| 0.1 °C | 0 | 1,843 | 0 | 4,127 | 100 % |
| 0.2 °C | 0 | 4,728 | 0 | 5,000 | 0 % |

The guaranteed share is for the corrected monotone model. At 0.2 °C the band is too narrow for this
sensor and this grid.

## Room left, and where it goes

| requirement (accepted 11 Dec 2026) | where it goes |
|---|---|
| trajectory data and incremental updates (core requirements, item 12) | built: scheme `trajectory`, `run`/`step`, `batch`, `extend`, `since`. Methods that learn from trajectories (Willems' fundamental lemma, `willems2005note`) register what they need, e.g. `DataNeeds(schemes=("trajectory",))` |
| unknown constants vs disturbances (item 8) | {class}`~ddma.core.UnknownConstants` in the record ($\Lambda$, optional prior). Built in CR-4 ({doc}`constants`): families $\Sigma_\lambda$, the constant as a disturbance, one result per range of values, set membership from data; a Bayesian method (wave 6) reads the prior |
| Bayesian and conformal statements beside confidence levels (item 8) | conformal: scheme `exchangeable` and `DataNeeds(exchangeable=True)`. Bayesian statements need a prior (`UnknownConstants.prior`) and a new statement kind in the guarantee record (a later change; the guarantee keeps $1 - \beta$ for the frequentist confidence) |
| measurement noise: noisy data | built: see [Data read by a sensor with an error](#data-read-by-a-sensor-with-an-error). A method that learns from readings declares `DataNeeds(exact_states=False)` ({data}`~ddma.core.ANY_TRUE_TRANSITIONS_READ`) |
| measurement noise: controllers that see only noisy outputs | not a data question: the system's `measurement_noise` and output map (core change 3 page, and requirement 1); the data record only says what was measured |
| data move with a coordinate frame, with their sampling law (cones requirement T) | built: `transform`, `Sampling.transformed`, `frame` (elementary steps only) |
| distance as a general metric (later core change) | nothing in the data contract measures a distance; estimators that do (Lipschitz constants, nearby pairs) keep their own norm until the metric object exists |
| sampled continuous-time systems as a recorded link (core change 5) | built: the time domain's {class}`~ddma.core.SampledFrom` link and the time scope of guarantees ([time guide](time.md)); `Sampling.period` and `TransitionData.times` hold $\tau$ and time stamps; for a system that changes the time stamps are the dates of the measurements ({doc}`changing-systems`) |
| per-cell and designed sampling (Kazemi et al.; simulator queries) | built: schemes `per_cell`, `stratified`, `designed` and {class}`~ddma.core.PerCellLaw`; the simulator-track grid builders record their draw (`sampling`, `keep_draws`) |

Not built: the MATLAB side of the new fields
(the MATLAB struct holds the arrays only; `to_dict` adds the new keys only when they are
set, so the parity reference is unchanged).

## Notation

$\mu$ is the law of the data points $z_i = (x_i, u_i)$ (Concepts page: "a probability
distribution"); $\lambda \in \Lambda$ are unknown constants ($\theta$ is taken by the
disturbance width of Step 1 on the Concepts page); $v$ is measurement noise, $\tau$ the
sampling period, $\Phi$, $\Psi$ the maps of a coordinate change.
