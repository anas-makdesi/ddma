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
  Def. 3, Thm. 1; the bounded-derivative models, Sec. III-C) holds for *any* set of true
  transitions. Anas's ADHS 2024 paper says it in words (`makdesi2024online`, Sec. 2): the
  data may be independent samples, "however, our approach does not require the use of
  independent samples. Instead, we can collect the data by recording the evolution of the
  true system over a given period. In that case, we would have $x'_k = x_{k+1}$."
- An **estimate with a confidence level** $1 - \beta$ (the Jacobian and disturbance bounds of
  `makdesi2024datadriven`, Prop. 9, and the other scenario statements of ddma) rests on the
  scenario theorem of Campi and Garatti (`campi2008exact`, Thm. 1), which assumes
  independent, identically distributed (i.i.d.) points. Its violation level is about a
  fresh sample from the **same law** $\mu$ the data came from.
- The **scenario growth bounds** of Kazemi et al. (`kazemi2024datadriven`, Alg. 1) draw
  i.i.d. points separately in every cell, uniformly on the cell times $W$; the points of one
  cell are i.i.d., the whole data set is not one i.i.d. draw.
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
| kinds of sampling | {func}`~ddma.core.register_sampling_scheme`, {func}`~ddma.core.sampling_schemes` | an open registry, like the relation kinds: `unknown`, `iid`, `per_cell`, `trajectory`, `exchangeable`, `designed`; each says whether its points are independent, exchangeable, random |
| laws | {class}`~ddma.core.SetLaw`, {class}`~ddma.core.ProductLaw`, {class}`~ddma.core.ImageLaw` | the law of the points a set draws, independent parts, the image law $\mu \circ \Phi^{-1}$ |
| unknown constants | {class}`~ddma.core.UnknownConstants` | $\lambda \in \Lambda$, one value for the whole data set (a slot; no method uses it yet) |
| what a method needs | {class}`~ddma.core.DataNeeds`, {data}`~ddma.core.ANY_TRUE_TRANSITIONS`, {data}`~ddma.core.INDEPENDENT_DRAWS`, {func}`~ddma.core.require` | the schemes it accepts, or "independent" / "exchangeable"; exact states; states at all |
| the data | {class}`~ddma.core.TransitionData` (extended) | `sampling`; `run` and `step` per row (trajectories, chaining checked); `batch` per row (update batches); `times` (time stamps) |

### The rules

| need | accepted | source |
|---|---|---|
| {data}`~ddma.core.ANY_TRUE_TRANSITIONS` (worst-case models from given bounds) | every scheme, exact states | `makdesi2024online`, Sec. 2; `makdesi2024datadriven`, Thm. 1 |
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
- Functions that take a `TransitionData` (`transitions_to_data`,
  `BoundedDerivativeModel.update`) check {data}`~ddma.core.ANY_TRUE_TRANSITIONS`
  (refuse output-only data and states read through noise, which they cannot use).

### Trajectories and incremental data

{meth}`TransitionData.from_trajectories <ddma.core.TransitionData.from_trajectories>` builds
the rows $(x_k, u_k, x_{k+1})$ of runs, and the constructor checks that two rows of one run
with consecutive steps chain exactly (`makdesi2024online`, Sec. 2). {meth}`extend
<ddma.core.TransitionData.extend>` appends an update batch (numbered rows, runs renumbered),
and {meth}`since <ddma.core.TransitionData.since>` gives the rows a model has not seen yet:
for the simulating maps the map of the union of two data sets is the intersection of their
maps (`makdesi2024datadriven`, Prop. 3), which is what `BoundedDerivativeModel.update` does
with one batch at a time. When two parts are combined, ddma keeps the sampling record only
if both were drawn with the very same law objects (two draws of one generator are
independent draws of one law); otherwise the combined record is `unknown` (a rule of ddma,
conservative: `concatenate(d, d)` is not an i.i.d. sample).

### Coordinate changes

{meth}`TransitionData.transform <ddma.core.TransitionData.transform>` gives
$(\Phi(x_i), \Psi(u_i), \Phi(x_i^+))$: transitions of the transformed system, from forward
evaluations at the data points only (theory register R-0050, Prop. 6, new). The sampling
record gets the frame's name and the image law $\mu \circ (\Phi \times \Psi)^{-1}$: a
statement about events of a fresh sample holds verbatim for the image law (R-0050, Sec. 7,
item 3, new), but every step that turns probability into geometry (a uniform density on a
cell, a covering radius) must be redone in the new frame, and a uniform law stays uniform
only under an affine bijection. The assumptions of a method are statements in one frame
(R-0050, Sec. 7, item 1). Data whose states are measured through noise are refused (the
noise is not transported).

## Room left, and where it goes

| requirement (accepted 11 Dec 2026) | where it goes |
|---|---|
| trajectory data and incremental updates (core requirements, item 12) | built: scheme `trajectory`, `run`/`step`, `batch`, `extend`, `since`. Methods that learn from trajectories (Willems' fundamental lemma, `willems2005note`) register what they need, e.g. `DataNeeds(schemes=("trajectory",))` |
| unknown constants vs disturbances (item 8) | {class}`~ddma.core.UnknownConstants` in the record ($\Lambda$, optional prior). Nothing uses it yet; a set-membership or Bayesian method reads it |
| Bayesian and conformal statements beside confidence levels (item 8) | conformal: scheme `exchangeable` and `DataNeeds(exchangeable=True)`. Bayesian statements need a prior (`UnknownConstants.prior`) and a new statement kind in the guarantee record (a later change; the guarantee keeps $1 - \beta$ for the frequentist confidence) |
| measurement noise: noisy data | `Sampling.measured` names the fields read through $v$ (default: the measured outputs; states exact), `measurement_noise` its support and law. A method that learns from noisy states declares `DataNeeds(exact_states=False)` |
| measurement noise: controllers that see only noisy outputs | not a data question: the system's `measurement_noise` and output map (core change 3 page, and requirement 1); the data record only says what was measured |
| data move with a coordinate frame, with their sampling law (cones requirement T) | built: `transform`, `Sampling.transformed`, `frame` |
| distance as a general metric (later core change) | nothing in the data contract measures a distance; estimators that do (Lipschitz constants, nearby pairs) keep their own norm until the metric object exists |
| sampled continuous-time systems as a recorded link (later change) | `Sampling.period` and `TransitionData.times` hold $\tau$ and time stamps; what a guarantee says between sampling instants belongs to that change |
| per-cell and designed sampling (Kazemi et al.; simulator queries) | schemes `per_cell`, `designed`; the simulator-track methods draw their own points and do not record them yet |

Not built: noisy-output sampling in `sample_transitions` (still raises, roadmap M4.1),
records of the points that simulator-track methods draw, the MATLAB side of the new fields
(the MATLAB struct holds the arrays only; `to_dict` adds the new keys only when they are
set, so the parity reference is unchanged).

## Notation

$\mu$ is the law of the data points $z_i = (x_i, u_i)$ (Concepts page: "a probability
distribution"); $\lambda \in \Lambda$ are unknown constants ($\theta$ is taken by the
disturbance width of Step 1 on the Concepts page); $v$ is measurement noise, $\tau$ the
sampling period, $\Phi$, $\Psi$ the maps of a coordinate change (R-0050).
