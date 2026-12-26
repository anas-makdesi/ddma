---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
mystnb:
  render_markdown_format: myst
---

# Comparing methods

`ddma.comparison` runs every registered method against every other one on the entries of
the {doc}`benchmark suite <benchmarks>` (roadmap item M0.6). Methods are compared within a
*task*, on the same benchmark, with the same data draw and the same metrics. Any method can
be registered, ddma's own or another group's, with one call. The methods themselves are
described in the method catalogue, `ddma.catalogue` (each entry: name, task, sources, track,
complexity, data needs, version and its standard recipe); the harness reads the catalogue
and does not own it. The tables on this page are computed when the documentation is built,
so they always show the current code.

## What is compared

A **task** names what a method computes. It owns the metrics that are estimated the same way
for every method, from the result's capabilities only:

| task | result needs | shared metrics |
|---|---|---|
| `model` | `bounds(z) -> (lo, hi)` | `mu`, `bounded_fraction`, `soundness_rate`, `soundness_rate_vertices`, `query_time_s` |
| `invariant_set` | `contains(x)`, `safe_input(x)`, optionally `answer_at(x)` | `safe_set_fraction`, `invariance_violation_rate`, `invariance_violation_rate_vertices`, `invariance_violation_rate_boundary`, `invariance_violation_rate_boundary_vertices`, `disturbance_margin`, answers (below) |
| `reach_avoid` | `contains(x)`, `safe_input(x)`, optionally `steps_bound(x)`, `answer_at(x)` | `winning_fraction`, `initial_states_won`, `reach_violation_rate`, `reach_violation_rate_vertices`, `steps_to_target`, `time_to_target`, `time_bound_violation_rate` (criterion `time_to_target_common`), answers (below) |
| `output_verification` | `output_bounds()`, optionally `attained_bounds()` | `decided`, `proved_safe`, `proved_unsafe`, `looseness`, `bound_violation`, `wrong_verdict` |
| `output_safety_control` | `certified(x0)`, `controller_object()` (start, choose, update; may keep memory) | `certified_fraction`, `violation_rate`, `undefined_rate` (an entry with a box `sets["V"]` has the state read with that error: the controller gets readings, `certified` is asked about true states, and methods that read the exact state do not apply) |
| `online_control` | `act(x, goal)`, `learn(x, u, x_next)`, optionally `predict(X, U)` | `unsafe_steps`, `laps_completed`, `steps_first_lap`, `steps_last_lap`, `lap_improvement`, `time_per_step`, `time_per_step_max`, `steps_over_period`, `prediction_error_visited`, `prediction_undefined_fraction` (an open list, below) |

A task also decides where it applies at all, before any method is asked: `model` needs a
static map with a domain `sets["Z"]`; `invariant_set` needs a discrete-time system, a
safety specification and box sets, with the safe set inside $X$; `reach_avoid` needs a
discrete-time (or sampled) system, a reach-avoid specification with a target, a bounded box
$X$ and an input set. A continuous-time entry
with a sampling period (`setup["tau"]`, or `Budget.options["tau"]`) is compared through its
sampled system: the harness replaces it by the time-$\tau$ sampled system before any
method or task sees it (input and disturbance held constant over a period; classical
Runge-Kutta steps unless the entry registers its own sampler with `register_sampler`), so
the one-step checks test the sampled system, not the behaviour between samples. A result without the task's capabilities is reported without the task's metrics,
with a note.

**Output verification (model-reduction track).** Entries with an output-safety
specification (`spec.kind == "output_safety"`, a box `safe_output` in the output space and a
`horizon`): does the output stay safe for every initial state in $X_0$ and every input
sequence in $U$ (the inputs are not chosen)? A method returns a
`ddma.methods.reachability.OutputRange`: outer bounds on the outputs at each step and, optionally,
values some run is known to reach. The harness calls the instance *proved safe* when the outer
bounds stay in the safe box, *proved unsafe* when an attained value leaves it, and undecided
otherwise (vacuous). For linear entries it computes the exact range itself (support functions,
Le Guernic and Girard 2010, Props. 1-2; not shown to methods): `wrong_verdict` and
`bound_violation` (exact range outside the outer bounds, or attained values beyond it) refute
a run, and `looseness` (summed widths over the exact ones) measures tightness. Entries: the
ARCH-COMP 2018 building and ISS instances (`building_bds01`, `building_bdu01`, `iss_iss01`,
`iss_isu01`), sampled exactly at 0.01 s (sampling instants only, inputs held over a period:
weaker than the source's continuous-time instance). Methods: the exact full-order range
(reference) and balanced truncation at orders 10-40 with two error bounds; results on the
method page {doc}`../methods/tran2017order`.

**Online learning controllers (`online_control`).** For schemes that keep learning while
they control, such as Makdesi, Girard and Fribourg 2024 (ADHS; {doc}`../methods/makdesi2024online`).
The entry states a closed-loop scenario: goal sets of its specification visited in order
(`setup["visit_order"]`), a number of laps (`setup["laps"]`, overridden by
`Budget.options["laps"]`), a start state (`setup["start"]`), and periodic state axes
(`setup["periodic"]`, reduced after each step); `spec.sets["avoid"]` is the set to avoid. The
method's result is a *learning controller*: at each step the harness asks `act(x, goal)` for
an input towards the current goal, applies it to the true system with a disturbance from
the stream `"online-disturbance"` (the same for every method), and hands the transition to
`learn(x, u, x_next)`. The goal moves on when the state lies in it (a start inside the
first goal counts as its visit). A lap is a full cycle, from a visit of the first goal through
every goal back to it, so all laps have the same legs; the steps before the first visit of
the first goal belong to no lap. The run ends after the last lap, at `Budget.options["max_steps"]`, or when the controller gives no input.
Each method learns from its own run, so the data differ between methods on purpose.

The scores were agreed with Anas on 2026-12-18 "for now" and will be revised in the
comparison phase, so they are an open list (`ddma.comparison.ONLINE_SCORES`;
`register_online_score(OnlineScore(metric, compute))` adds one, `retire_online_score`
removes one; `compute(run, context)` gets the run's states, inputs, visits and step times):

- safety while learning: `unsafe_steps`, steps that end outside $X$ or in the avoid set
  (sampling instants only); any refutes the run;
- real time: `time_per_step` (mean wall time of `act` plus `learn`), `time_per_step_max`
  and `steps_over_period` (share of the steps slower than the sampling period; machine
  dependent, soft criteria);
- getting better at the task: `steps_first_lap`, `steps_last_lap`, `lap_improvement`
  (first over last);
- learning where it matters: `prediction_error_visited`, the RMS one-step prediction error
  of the controller's model (`predict`) at the visited states and applied inputs, with the
  model at the end of the run, against the true successor without disturbance, each
  coordinate divided by the width of $X$ on it (the period on a periodic axis), so that
  metres and radians are not added; `prediction_error_visited_per_state` gives it per
  coordinate in its own units. It is in-sample: a learning scheme has learnt from exactly
  these transitions, a frozen one has not.

The size of the certified safe set is not scored (an online scheme gives up volume for a
small update window), and online schemes are not ranked against offline methods. The
baseline `ddma.compatible_mpc.frozen` is the same MPC without learning. On the unicycle
(`unicycle_mpc_online`, quick budget, one lap on a 20 x 20 x 40 grid): both are safe; the
online scheme takes 64 steps against 81 and predicts the visited transitions with a
(scaled) error of 0.0091 against 0.033, but needs about 0.14 s per step against 0.013 s
(some of its steps exceed the 0.2 s period on CI-sized machines). Full run (paper grid, ten laps):
`reproductions/online_control_compare.py`.

**Reach-avoid.** `winning_fraction` is the share of the free states ($X$ minus the avoid
set) in the result's set; `initial_states_won` the share of the source's initial states in
it (only when the source states one), which says whether the method solves the source's own
problem. The closed loop then runs from up to 300 states of the set (`n_check_reach`; the
won initial states first) with
the certified input, a random disturbance per step (or a random vertex of $W$ for the
`_vertices` rate), for at most 1,000 steps (`horizon`); a run fails when it hits the avoid
set, leaves $X$, gets no input, or misses the target. Avoid set and $X$ are checked at the
sampling instants only. `steps_to_target` is the mean number of steps of the successful
runs (shown, not ranked: each method averages over its own set).

**Time to target** (the default comparison cost, chosen with Anas for core change CR-5). A
result whose controller proves a worst-case number of steps to the target offers
`steps_bound(x)` (`inf` where it proves none). Every grid reach controller of ddma does
({meth}`ddma.Controller.steps_bound`): at a cell of value $k$ every allowed input leads to
cells of smaller value, so the closed loop is in a target cell after at most $k$ steps for
every disturbance in $W$ (with cost 1 per step this is the bound of Reissig and Rungger 2019,
Thm. IV.1, and equals their Algorithm 1; ddma test
`test_minimum_time_equals_reach_avoid_steps`). So do the tracking controllers of the lattice
models (the value of the abstract state they start from) and the aggregation method (the
bound at $\Pi x$). A controller whose value is only a rank (progress facts), a
sample-and-hold controller (multi-layered) or a result without a controller gives no bound,
and its runs show no time. Three numbers come from the bound, in seconds (steps times the
sampling period; in steps for a discrete-time entry without a period):

- `time_to_target`: the largest bound over the source's initial states, only when the result
  wins all of them (ranked, lower is better);
- `time_to_target_common`: the bound averaged over the test points where every compared
  method proves one (a common-region criterion, as `mu_common`; ranked);
- `time_bound_violation_rate`: the share of the checked closed-loop runs with a finite bound
  that reached the target later than their start's bound (a soundness check: above 0 the run
  is refuted). A sound run whose bound exceeds the horizon is counted as a reach failure
  instead, so choose `horizon` above the bounds.

A bound is only as strong as the result's guarantee: published for the grid methods, new
(R-0057) for the tracking controllers, new and conditional (R-0053) for the aggregation
method. A result with no finite bound (a rank, a cost such as
{func}`ddma.optimal_control`'s, which has its own `cost_bound`) reports no time.

**Yes, no or undecided** (core requirement 9, CR-8; see the
[families guide](families.md)). Both tasks report, over their test points (the evaluation
region for `invariant_set`, the free states for `reach_avoid`), the fractions the result
answers **yes** (in its set: a controller is certified under the result's guarantee, which may
be new or probabilistic; a set found on a relation that holds for most states only, R-0097,
certifies no given state and answers yes nowhere), **no** (proven that no controller exists, under the conditions of
its no guarantee) and **undecided** ({func}`ddma.comparison.answer_metrics`); they sum to 1
less the conflicts below. Only a
result with `answer_at(x)` (capability {class}`ddma.catalogue.Answering`; 1, 0 or -1 per state)
can answer no, today the methods with a lower abstraction: `ddma.sparse_monotone.pair` and
`ddma.sparse_monotone.lazy_lower` (Saoud et al. 2026; the latter takes its yes side from the
lazy method of Ivanova et al. 2022), and `ddma.monotone_invariants.largest` (Saoud and Arcak
2023), which finds states from which every input sequence fails. Every other method answers yes or undecided, so its
`answer_no_fraction` is 0. The answers are fractions of the same test points, so they compare
methods whatever their grids. A result with `answer_at` also reports `answer_conflict_rate`,
the points it calls both yes and no (0 for a sound result; above 0 the run is refuted).
Between methods, {meth}`Results.answer_conflicts <ddma.comparison.Results.answer_conflicts>`
lists the test points where one method answers yes and another no. When both answers are about
the same system and specification, each such point refutes one of the two guarantees or an
assumption or open result it rests on (it does not say which). The three fractions are shown, **not ranked** (they take no part in the
dominance relation): a proposal, on Anas's review queue (D31).

The reference method is `ddma.symbolic.flow_bound` (model track): a grid abstraction
of the known sampled system with a growth bound (Reissig et al. 2017, Defs. VIII.2-3, Thm.
VIII.4; the entry's componentwise one per input when known, as Thm. VIII.5, else one from
flow bounds),
then the reach-avoid fixed point. On the vehicle maze the quick preset's grid is too coarse
(empty set, vacuous); the full preset (76 x 76 x 41 cells, centres on the bounds of $X$)
solves Kazemi et al.'s problem (`vehicle_reach_kazemi`: about 74 % of the free states, the
initial state won, no violation) but not Ajeleye et al.'s, whose disturbance is 15 times
larger (`vehicle_reach_ajeleye`: under 1 %, initial state not won; the source used cells of
0.067).

The data-driven growth-bound methods run on the same task, on the reference's grid and input
points (budget options `cells_per_axis`, `grid`, `input_axes`), so that the runs differ only
in the method (a design of ddma for a fair head-to-head, no source). The option `grid` is
`"aligned"` (default: cells tile $X$), `"centred"` (cell centres on both ends of every axis
of $X$, as Reissig et al. 2017, Sec. IX-A, with the face cells cut to $X$,
{class}`ddma.ClippedGrid`, so every method's cells, growth bounds, box images and data are taken on $X$ only, except `ddma.multilayer.lazy_reach`, whose dyadic layers keep the uncut lattice (open); final
pass FP-5) or `"centred_unclipped"` (the same lattice sticking out of $X$ by half a cell,
the grid before FP-5):

- `ddma.symbolic.growth_bound.reach`: Ajeleye et al. 2023 (corrected bias), $3^{n_x}$
  uniform sub-cell points per (cell, input), simulator track;
- `ddma.symbolic.growth_bound.reach.optimised_grid`: the same on a grid with the shared
  grid's cell volume and the aspect ratio of the paper's grid optimisation, Eq. (16)
  (matrices fitted on `shape_pairs` random pairs of the shared grid; widths within a factor
  `shape_ratio_bound` of the shared ones), so its grid differs from the reference's;
- `ddma.symbolic.scenario_growth.reach`: Kazemi et al. 2024 (corrected variant, constant
  bound), $N$ i.i.d. samples of $(x, w)$ per pair with the disturbance set by the method
  (`simulate(x, u, w)`), confidence $1 - \beta$ over the whole abstraction;
- `ddma.random_exploration.reach`: Coppola et al. 2026, words of outputs and inputs seen in random
  runs, entries without disturbance and with few inputs; right for most starts only, so it also
  answers yes at no state (R-0105);
- `ddma.pac_abstraction.reach`: Devonport et al. 2021, the cells hit by i.i.d. samples of each
  (cell, input) pair, entries without disturbance; right for most states of a cell only, so
  it answers yes at no state and is grouped apart from the methods with a guarantee for
  every state;
- `ddma.conformance.lti.safety`: Lützow et al. 2026, the linear model with the smallest disturbance
  box that explains every transition of the data, linear safety entries; it is told no noise bound, and
  is right only up to a probability per transition (R-0153);
- `ddma.symbolic.bounded_derivatives.reach`: the bounded-derivative model (TAC 2024,
  Sec. III-C; thesis Ch. 3, approach 4) with the entry's Jacobian bounds, learned from the
  **same data** as the Ajeleye run (same points, same simulator draws), on the joint grid of
  the state cells and thin input cells around the input points;
- `ddma.symbolic.bounded_derivatives.estimated.reach`: the same with the bounds estimated
  from the entry's i.i.d. data (TAC 2024, Sec. IV).

The vehicle entries' Jacobian bounds of the sampled map are derived from the vector field
(`vehicle_jacobian_bounds`; new, elementary, checked by an independent review). A method
whose cost depends on the grid declines grids above its pair limit (budget option
`max_pairs`; the full preset lifts it, and `workers="auto"` solves Ajeleye's linear programs
on all cores). Full preset on the small course `vehicle_reach_course` (25 x 25 x 21 cells,
centres on the bounds of $X$, 25 inputs, 2026-12-07):

| method | free states won | start won | successor half-size $(x_1, x_2)$ |
|---|---|---|---|
| `ddma.symbolic.flow_bound` (model) | 90.6 % | yes | at most 0.097 |
| `ddma.symbolic.bounded_derivatives.reach` | 22.2 % | no | 0.104 (mean) |
| `ddma.symbolic.scenario_growth.reach` | 3.0 % | no | 0.13 (mean) |
| `ddma.symbolic.bounded_derivatives.estimated.reach` | 1.6 % (target only) | no | 0.24, 0.17 (mean) |
| `ddma.symbolic.growth_bound.reach` | 1.6 % (target only) | no | about 7 (no pair enabled) |

No run violated the specification in the closed-loop checks. Ajeleye et al.'s program bounds
the gap between nearby sample points only by $\Theta \bar w \tau$; with $\bar w$ zero in
$x_2$ and $x_3$ its growth matrix becomes large and every pair leaves $X$, at any grid of
this size.

- `mu` is the conservatism criterion of TAC 2024, Sec. V-A [makdesi2024datadriven]: the
  volume of the model's value set over the volume of $W$, averaged over the part of the
  domain where the model is bounded. For a sound model $\mu \ge 1$ (the value set
  contains $f(z) + W$); a value below 1 shows that the model is unsound. The harness estimates it with
  uniform test points, so it applies to any model, not only to models on a grid. Read it
  together with `bounded_fraction`: a model that declines to bound the hard part of the
  domain gets a lower $\mu$ (M1 review, finding H3). For that reason it is shown in the
  score table but not used for the Pareto front; `mu_common` is used instead (below).
- `soundness_rate` and `invariance_violation_rate` are empirical checks: random points
  whose true value falls outside the model, and random states of the set whose certified
  input leads outside the set for a random disturbance. A sound method scores 1 and 0. A
  random check can only find a violation, not prove there is none.
- `soundness_rate_vertices` and `invariance_violation_rate_vertices` repeat the same checks
  at every vertex of the disturbance box $W$ as well: a point counts as sound only if it
  passes for the random $w$ and for all vertices ($2^{n_w}$ of them; above 64, the two
  extreme corners and random vertices shared by all points). So they are never better
  than the random checks. They are reported next to them, and only for entries with a
  disturbance. Random $w$ rarely reaches the corners, where the worst case sits for an
  additive disturbance and a convex set: a model built for half of $W$ scores about 0.5
  on the random check of `scalar_map_tac` but 0 at the vertices.

  Why vertices: with an additive disturbance, as in `scalar_map_*` ($f(z) + w$) and
  `lorenz_tac` ($f(x, u) + T_0 w$), the model form of [makdesi2021efficient] (Sec. 3,
  eq. (2)), the values over a box $W = [\underline w, \overline w]$
  form the box $[f(z) + \underline w, f(z) + \overline w]$, so a box contains all of them
  exactly when it contains the vertex values. The same holds for a convex set and any
  $f$ affine in $w$, since the values are then the convex hull of the vertex values. This
  step is elementary (no source). For a non-convex set, such as a union of cells, or $f$
  not affine in $w$, the vertex check is not exact: a gap of the set inside the successors
  can be missed by every vertex (which is why the random check is folded in). The vertex
  metrics are not a soundness test for probabilistic or scenario-based guarantees: those
  tolerate a small violation set, and the vertices have probability zero.
- `invariance_violation_rate_boundary` (and its `_vertices` form) repeats the one-step
  check at states on the boundary of the set, found by bisection between a test state in
  the set and one of the safe set outside it, using only `contains`. A set computed with
  too small a disturbance fails only where a successor lies within about the size of $W$
  of the set's boundary; for a slowly moving system those states lie near the boundary
  too, where uniform states almost never fall. The part of the set's boundary that lies on
  the boundary of the safe set is not sampled. On `lorenz_tac`, a symbolic set built with $W = 0$ is
  larger than the sound one and scores 0 on both uniform checks (M1 review, finding H1).
- `disturbance_margin` (entries with a disturbance) is the smallest factor by which $W$,
  scaled about its centre, makes a vertex lead a tested state outside the set or the safe
  set. A local search starts from the uniform and boundary states and perturbs the ones
  closest to failing. At most 1 is a counterexample to a worst-case claim (0: a tested
  state had no valid input); the built-in sets of `lorenz_tac` score 20, the $W = 0$ set
  above scores 1. Scales up to 2 are tested one by one; above, a bisection that is exact
  for a convex set and an additive disturbance (the successors at a smaller scale are
  convex combinations of those at the larger scale and the nominal one) and a heuristic
  for unions of cells, where it can overstate the margin. It is a search for
  counterexamples (new, not from a source) and proves nothing.
- Every successor check uses the safe set as specified. A safety specification whose safe
  set is not inside $X$ is ill-posed, and the `invariant_set` task does not apply to it.
  The safe set may be unbounded, for example a lower-closed safe set
  [makdesi2026synthesis], Sec. 2.2 and 3 (its Sec. 6.1 example is unbounded), inside a
  lower-closed $X$ (ddma's encoding). The method gets both sets unchanged. The harness
  measures on the safe set with each infinite bound replaced by that of the entry's
  evaluation box, `sets["X_eval"]`, else the data box `sets["X_data"]`; finite bounds of
  the safe set are kept. The method is not given that box (with `X_data` it is implicit
  in the data), and states of the set outside it are never tested. Without such a box
  the task does not apply. Methods that grid or bound
  the state set (the symbolic methods, `ddma.embedding_envelope`) need a bounded $X$ and
  safe set and are not applicable otherwise.
- The guarantee column adds `vacuous: ...` when the result certifies nothing (no test point
  in the set, a model bounded at no test point, a result without the task's
  capabilities), and `refuted: ...` when a deterministic claim met a
  counterexample (a soundness rate below 1, a violation rate above 0, or a margin of at
  most 1). Both are also fields of each run in the JSON export.
- `safe_set_fraction` is the volume of the certified set over the volume of the safe set,
  estimated with uniform points in the safe set (when the safe set is unbounded, both within the
  safe set with its infinite bounds taken from the evaluation box). It needs only `contains`, so sets of any
  shape (cells, boxes, lower sets, zonotopes, ...) are measured with the same ruler. On
  `lotka_volterra_2d_euler` and both `nonlinear_chain_10d` entries the safe set itself is
  invariant under the input 0, so the fraction 1 is attainable trivially; their runs say
  so (M1 review, finding H8).

Each method also reports what only it knows: `n_samples` (data used),
`representation_size` (cells, corners, boxes, ... in the method's own unit), the sizes of
its finite abstraction if it builds one, and a **guarantee summary**: the claim
(`model_containment`, `specification_satisfied` for every safety result, ...), the relation it rests on if any, the
confidence ($1$ for deterministic, $1 - \beta$ for probabilistic, none if a worst-case
claim rests on estimated assumptions), the assumptions and the sources. A guarantee without
a source is reported as new and unproven. The harness adds `runtime_s`. The built-in
methods build this summary with `GuaranteeSummary.from_guarantee` from the core
guarantee of the object they return, over its whole chain (assumptions, sources and
theory-register IDs of every guarantee it depends on), so the table and the object agree.

```{note}
Assumptions that the methods need but the benchmark records do not hold yet (monotonicity
signs, Jacobian bounds, the disturbance in state units) are kept in
`ddma.comparison.knowledge`, each with where it comes from, until the core records of
roadmap M1 carry assumptions. A discrete-time linear entry (`thermal_two_zone`) gets its
exact knowledge from the system: Jacobian $(A, B)$, the box hull of $E W$. An entry can be
excluded with a reason: `acc_force_ifac` is, because its published certificate does not
hold (see the erratum on the entry). Assume-guarantee entries (`acc3d_*`) are not compared
yet.
```

## The quick comparison

```{code-cell} ipython3
from IPython.display import Markdown

from ddma import comparison as cmp

# every method, every entry, CI size; the entries in parallel processes (one per core)
res = cmp.compare(preset="quick", workers=0)
Markdown(res.coverage())
```

`-` means the method does not apply to the entry (for instance, a monotone method on the
Lorenz system); the reason is stored with the run:

```{code-cell} ipython3
[(r.method, r.benchmark, r.message) for r in res.runs if r.status == "not_applicable"][:4]
```

The tables, one per task and entry:

```{code-cell} ipython3
Markdown(res.to_markdown())
```

The quick preset is small so that it runs on every CI build in seconds. `preset="full"`
(about a minute and a half) is closer to the experiments of the sources; run it with
`python -m ddma.comparison --preset full` or `pytest -m slow`; add `--show-skipped` to list
the runs that did not apply, with the reason.

One run is one draw of data and test points, and some results move a lot between draws
(on `acc2d_l4dc` the safe set fraction of `ddma.symbolic.monotone` ranges from 0 to 0.555
over seeds 0 to 4 at the quick size). `compare(..., seeds=range(5))` (command line:
`--seeds 5`) runs everything once per seed, and the tables then show each metric as
median [min, max] over the seeds. The one-step checks use up to
`Budget.options["n_check"]` states (default 2,000).

## Scores over the criteria

The harness does not reduce a run to one score. Each metric with a *criterion family* and an
order is a criterion, and every table above is followed by a **score table**: one row per
method, one column per criterion (grouped by family; `↓` lower is better, `↑` higher is
better), each value followed by its difference from the best sound value in that column,
in % of the best (or a factor, `×20`, for a lower-is-better value at least ten times the
best), so small differences are visible as small. A last column says whether the result
passed the soundness checks.

Methods can also be compared by **Pareto dominance** over these criteria: method A
dominates B when A is better on at least one criterion and no worse on any other
criterion that both report. The methods no other method dominates (the Pareto front) are
marked `*` in the score table; the full dominance matrix is shown on request
(`to_markdown(dominance=True)`, command line `--dominance`). The design was agreed with
the maintainer on 2026-12-07 (criteria decision doc); the criteria come from the
published sources named in the metric descriptions, while ranking abstraction methods by
dominance, the seed rule and the tie tolerances below are new.

- **Soundness is a gate, not a criterion.** A run whose deterministic claim is refuted by
  the checks, or whose result certifies nothing (vacuous), is listed but never ranked; so
  is a method that failed in some seed. A tighter but unsound result cannot win.
- **Families are open.** The starting families are soundness (the gate), guarantee,
  coverage, tightness, outcome and cost; each criterion is also tagged *semantic*
  (depends only on the result's behaviour), *representation* (depends on its data
  structure) or *cost*. `cmp.register_family` and `cmp.register_criterion` add new ones
  from any package; a criterion may have a partially ordered value (`order=`), for
  example a pair (epsilon, confidence).
- **Only shared criteria count.** A criterion that one of the two methods does not report
  (its result lacks the capability) is left out of that pair; it is not a loss.
- **No weights.** Nothing is summed. Across benchmarks, `Results.dominance_counts()` counts
  how often a method is on the front, dominates or is dominated.
- **Seeds.** With several seeds, A is better on a numeric criterion when A's worst seed is
  better than B's median (a proposal, no source); otherwise the pair ties on it.
- **Soft criteria and ties.** Wall times are *soft* criteria (maintainer, 2026-12-07): they
  are noisy, so they are not fully trusted. Over several seeds they compare means, timings
  within 20 % or 10 ms of each other tie (a proposal, no source), and a verdict that holds
  only because of a soft criterion is marked `~` in the matrix; the front without soft
  criteria is shown when it differs. `Budget.options["timing_repeats"]` (command line
  `--timing-repeats N`) runs each method N times on the same data and reports the mean
  run time.
- **Groups and subsets.** Methods are ranked only within a group of runs. By default
  methods that see the true system (model track) are ranked apart from data-driven ones,
  and deterministic, probabilistic and conditional guarantees apart from each other
  (`group_by=("track", "guarantee")`); `group_by=("track",)` ranks guarantee kinds
  together, `group_by=()` ranks everything together, and `cmp.register_grouping` adds
  any other grouping. The gate tests deterministic claims only: probabilistic and
  conditional claims are ranked but marked "soundness not gated" until a statistical
  test of the claimed confidence is added.
  `Results.dominance(task, benchmark, criteria=..., kinds=..., include=...)` ranks a
  chosen subset of runs on chosen criteria, for comparisons that only make sense within
  a group.
- **Common region (decision D2).** `mu_common` is $\mu$ averaged over the test points
  where *every* compared method gives finite bounds, so that no method gains by
  declining the hard part of the domain. In the score table the region is the one
  common to all ranked methods of the group (a note under the table gives its size); in
  the dominance relation it is the one common to each pair, so adding a method changes no
  other pair's verdict. Below 10 % of the test points (a proposal, no source) the
  criterion is not scored, and a pair is not compared on it. Own-region `mu` and
  `bounded_fraction` stay in the table next to it. The averaging over a common region is
  the TAC 2024 criterion [makdesi2024datadriven] restricted to a smaller domain; using it
  for comparison is new (criteria decision doc). Any other criterion can be measured the
  same way: a task returns per-point values (`cmp.POINTWISE`) and
  `cmp.register_common_criterion` names them.
- **Computational complexity.** Each method states its complexity when it is registered
  (`register(..., complexity=cmp.Complexity([...]))`): one `cmp.ComplexityStep` per step
  (build, query, abstraction, synthesis, ...), each with the place in its source that
  states the bound (paper, section, proposition or page), or with no source when ddma
  derived it, which is then marked `†` (new, unproven). The score table shows it as a
  column, with the sources listed under the table; it is never ranked, since bounds in
  O-notation of different methods are not comparable in general (maintainer, 2026-12-07).
  Symbols (`cmp.COMPLEXITY_SYMBOLS`): $K$ data points, $n$ dimension of $z = (x, u)$,
  $n_x$ state dimension, $m$ outputs, $|Q|$ state cells, $|P|$ input cells, $K_j$ cells
  along axis $j$, $|V|$ grid vertices.
- **Criteria change as comparisons teach us.** `register_criterion(...,
  replace_existing=True)` changes a criterion (its order, tolerances or family) and
  `retire_criterion` stops ranking by it while keeping it in the tables.

```{code-cell} ipython3
from ddma import comparison as cmp

sorted(cmp.criteria())  # the ranked criteria
```

Only the semantic criteria, with the dominance matrix (row against column: `>`
dominates, `<` is dominated, `=` equal on every shared criterion, `∥` incomparable, `?` no
shared criterion; `~` the verdict rests on soft criteria), for one entry and the methods
that learn from data (the model-track methods, which evaluate the true map, form a group
of their own; `res.dominances()` gives every group):

```{code-cell} ipython3
d = res.dominance(
    "model", "scalar_map_thesis", kinds=["semantic"], include=lambda r: r.access == "data"
)
Markdown(d.score_table() + "\n" + d.to_markdown())
```

Across all entries, how often each method is on the front, dominates or is dominated:

```{code-cell} ipython3
Markdown(res.dominance_counts())
```

## One sample limit for every method

Some methods learn from recorded data, others ask a simulator for as many samples as they
like. A larger safe set then may only show that a method used more samples. `max_samples`
gives every method the same limit (design of ddma, no source):

```python
cmp.compare(["polynomial_samari_reach"], max_samples=20_000)  # or max_samples="n_data"
```

On the command line: `--max-samples 20000` or `--max-samples n_data`.

- **One sample** is one observed transition $(x, u, x^+)$: a row of the recorded data or one
  answer of `view.simulate`. The harness counts them ({class}`ddma.core.SampleMeter`) and
  reports the count as `samples_drawn`; rows that a method reads twice count once.
- A **number** is the limit on every entry, and the recorded data get that many rows too, so
  both kinds of methods may use the same number. `"n_data"` keeps the recorded data of each
  entry and takes its size as the limit. `Budget(max_samples=...)` sets a limit alone; it cuts
  recorded data that are longer.
- **No limit** is the default, and then every result is what it was before.

A method that chooses its own samples picks fewer of them. The grid of the entry stays:

| method | under the limit |
|---|---|
| growth bounds (Ajeleye et al. 2023), bounded derivatives on their data | fewer sub-cells per axis, at least one |
| bounded derivatives with estimated bounds | if the usual numbers do not fit: at most half of the limit for the grid data, the rest recorded data for the bounds (a choice of ddma) |
| scenario growth bounds (Kazemi et al. 2024), sampled successors (Devonport et al. 2021) | fewer samples per pair, with the smallest violation level $\zeta$ that this number supports for the same $\beta$ (sampled successors: at most 1/2, so that the result stays right for most states of a cell) |
| sampled bisimulation (Lavaei and Frazzoli 2023), agents of a network (Samari et al. 2026) | fewer samples; the precision $\varepsilon$ is computed for that number and is usually larger |
| random exploration (Coppola et al. 2026) | fewer runs |
| methods that record runs of a linear system (matrix zonotopes, reduced models, balanced truncation) | fewer transitions |

The number of samples behind a guarantee with a probability is fixed before they are drawn, so
each such guarantee holds as before, with its new numbers [elementary]. When even the
smallest design is too large, the run is "not applicable" and the message says why. The grid is
not made coarser: choose `cells` or `cells_per_axis` for that.

Runs with and without a limit have different keys in the result store, and one table shows one
limit: `store.results(max_samples=20_000)`, or `max_samples=None` for the runs without one.

Not counted: evaluations of the known equations on the model track (`view.system`; such a
method shows `samples_drawn` 0 unless it records data), the harness's own test points, given
bounds such as Jacobian bounds, and what a learning controller observes while it runs in the
`online_control` task.

## Adding a method

The result object is read only through optional capabilities, each a protocol:
`BoxBounds` (`bounds(z)`, the box form of a model), `Membership` (`contains(x)`) and
`StaticController` (`safe_input(x)`, the fast path for static full-state controllers).
A controller that can answer many states at once also gives `BatchController`
(`safe_inputs(x) -> (u, has)`: the inputs at all rows of `x` and whether each row has one);
the comparison then checks all test states in one call
({func}`ddma.comparison.certified_inputs`) instead of one state at a time. Row `i` must
equal `safe_input(x[i])` where `has[i]`, so the metrics do not change; without it the
comparison asks `safe_input` state by state.
`ValueSet` (`value_set(z)`, a set-valued model of any shape) and `ControllerProvider`
(`controller()`, a controller that may carry its own state or use outputs) are reserved for
methods that do not fit the box and static forms. A guarantee with a relation states its
direction (`relation_left`), its precision (`epsilon`, `delta`) and whether it is
`two_sided`; `GuaranteeSummary.from_guarantee` fills all of it from a
{class}`ddma.core.Guarantee`.

Register a function `run(view, ctx) -> Outcome`. The view
({class}`ddma.comparison.MethodView`) holds what a method may use of the entry: its sets,
specification, dimensions and declared prior knowledge (`view.knowledge`), not the true
system. `ctx.data()` returns the data draw shared by all methods on that entry; `ctx.budget`
is the run's budget without its seed, and `ctx.rng(purpose)` refuses the purposes of the
test points (M1 review, finding H6; a convention that Python cannot enforce, not a
sandbox). A model-based
method registers with `access="model"`: its view also has `view.system`, the true system,
and its runs are marked `(model)` in the tables and `access` in the JSON, so data-driven
and model-based methods are not mixed up. A method that chooses where to sample (a
black-box simulator or an experiment, as the data-driven growth bounds of
[ajeleye2023datadriven]) registers with `access="simulator"`: its view has
`view.simulate(x, u)`, one observed successor per state row with a disturbance the harness
draws from the entry's noise, and its runs form the simulator track. It should pick its number
of samples with `ctx.fit_design(cost, designs)`, which returns the first design that the sample
limit allows (without a limit, the first). A method that needs more data than it was
given raises {class}`ddma.core.TooFewSamples`, which reads as "not applicable" when the sample limit
is used up. A benchmark or
comparison may use only one track when that compares its methods better. `applies` returns `None` or the reason the method
cannot run on an entry. The result only needs the capabilities of its task: here, a
disc-shaped "invariant set" with a constant input, and a probabilistic guarantee.

```{code-cell} ipython3
import numpy as np


class Disc:
    def __init__(self, c, r, u):
        self.c, self.r, self.u = np.asarray(c), r, np.asarray(u)

    def contains(self, x):
        x = np.atleast_2d(x)
        return np.sum(((x - self.c) / [10.0, 1.0]) ** 2, axis=1) <= self.r**2

    def safe_input(self, x):
        return self.u


@cmp.register(
    "example.disc",
    task="invariant_set",
    applies=lambda b: None if b.id == "acc2d_l4dc" else "example for acc2d_l4dc only",
)
def disc(view, ctx):
    X, U, Xn = ctx.data(100)
    guarantee = cmp.GuaranteeSummary("specification_satisfied", confidence=0.99)
    return cmp.Outcome(guarantee, Disc([20.0, 20.0], 0.5, [0.0]), {"n_samples": len(X)}, "discs")


out = cmp.compare(["acc2d_l4dc"])
cmp.unregister("example.disc")
Markdown(out.to_markdown(task="invariant_set"))
```

A built-in method also gives its **record** in `Outcome.record` (core change 2: every
method takes a system and returns the full record): the
{class}`ddma.core.Abstraction` of its result (concrete system, abstract system, relation,
guarantees, method), a tuple of them when the result is a family of abstractions used
together (for example one approximate bisimulation per output), or a
{class}`ddma.core.NoRecord` saying why there is none (kinds `no_abstract_system`,
`design_helper`, and `pending` for methods not moved yet; the list of kinds is open). A
zero-argument function that returns the record is also accepted; the harness calls it
after the run time is measured. The run keeps a summary in `Run.record`
({class}`ddma.core.RecordSummary`, not written to JSON), and a registry-wide test checks
that every registered method gives one. On the model track the concrete side is the entry's
sampled system (restricted to the grid's box for grid abstractions,
{func}`ddma.core.restrict`); on the data and simulator tracks the method does not see the
system, so it is an unknown system on the method's own sets (a grid record states the
entry's input set $U$, with the abstract input points in it). A model of a static map (model
task) relates the map ({class}`ddma.core.UnknownMap` on the data track, the entry's map on
the model track) to the model as a {class}`ddma.core.ModelMap`, with no relation and the
model's containment guarantee; a lattice model (Pola, Girard and Tabuada 2008; Pola and
Tabuada 2009; Girard, Pola and Tabuada 2010) is a {class}`ddma.core.FiniteTransitionSystem`
whose states output their lattice points, related to the entry's system by the model's
approximate alternating simulation, symbolic input $p$ answered by the input point $u_p$
({class}`ddma.core.InputPoints`). Builders take a system record
({func}`ddma.core.as_system` wraps a bare step function), and a method states which systems
it covers with a {class}`ddma.core.Scope` (time domain, disturbance, measurement noise,
outputs, dynamics it needs; slots for coordinate frames and orders are reserved). Every
catalogue entry declares its scope (`register(..., scope=Scope(...))`, final pass FP-8):
the harness checks it against the entry's system, as the run sees it, after the task's own
check and before the method's `applies`, and reports a system outside it as not applicable
with a reason starting `scope:`. This holds on every track: a data-track method does not
see the system, but its scope is its own statement of what its guarantee accounts for
(for example `disturbance="none"` for a method that ignores disturbances). The time domain
`"sampled"` names a discrete-time system linked to the continuous-time system it samples,
for methods that read the continuous-time system itself (the vector field between samples,
outside reachability tools). Methods that use only the step map and a bound on it declare
discrete time, even when their source states the result for a sampled system. `python -m ddma.comparison --list` shows each
method's scope.

The one-step check catches the example: a constant input does not keep the disc invariant,
and its guarantee has no source, so it is reported as new and unproven
(`GuaranteeSummary.status`). A method from a paper also adds a reproduction script and a
test of the paper's reported results (project rule: every implemented method regenerates its
paper's results).

## Command line and export

```text
python -m ddma.comparison --list                          # registered methods and sources
python -m ddma.comparison --preset quick --json runs.json # tables to stdout, runs to JSON
python -m ddma.comparison --benchmarks lorenz_tac --methods ddma.symbolic.bounded_derivatives
```

`Results.to_json` writes every run with its budget, metrics and guarantee, and every
dominance relation with its scores; `--no-scores` leaves the score tables out and
`--dominance` adds the dominance matrices;
`Results.table(task, benchmark)` gives the rows for plots.

## Stored results and figures

Slow runs are computed once. Pass a folder as `store=` (or `--store DIR` on the command
line) and every run already stored there is loaded instead of recomputed; new runs are
saved:

```text
python -m ddma.comparison --preset full --benchmarks vehicle_reach_course --store runs/store
python -m ddma.comparison.store list runs/store       # what is stored, sizes, dates
python -m ddma.comparison.store table runs/store      # score tables, nothing recomputed
```

A run is found again by its *key*: the method's name, its `version` (raise it in
`register(..., version="2")` whenever a change can change the method's results), its fixed
parameters, the entry (ID and a fingerprint of its sets, specification and setup), the
budget (sizes, seed, the sample limit if set, the options that change results; `workers` and `timing_repeats` are
left out) and a digest of the shared data draw. The code version (git commit, ddma
version) and the machine are recorded with each run but are not part of the key, so an
unrelated change does not throw away an overnight run. `refresh=True` (or
`--refresh [NAME ...]`) recomputes anyway.

What is kept of each run is the store's *level*:

- `"scores"`: the run record (metrics, guarantee, budget, messages, provenance);
- `"set"` (default): also the per-test-point values of the evaluation and the computed set
  with its controller, so figures and set-based criteria never need a rerun. A *codec*
  writes a result kind it knows as plain arrays (`portable-<codec>.npz`; built in: winning
  cells of grid controllers and their lower closures, about 0.3 MB for the full vehicle
  maze); a result no codec knows is kept whole, in its own form, when its compressed pickle
  is at most 5 MB;
- `"full"`: also the whole result with its abstraction (about 20 to 30 MB per method on
  the full maze).

Nothing assumes boxes: codecs are an open registry (`register_codec`), and what to keep for
which test will be fixed when the comparison phase starts. `ResultStore.reevaluate`
evaluates a stored set again with the task's current evaluation (new metrics, no rerun).
Large stores stay out of the git history: keep them where they were computed and archive
them with `python -m ddma.comparison.store pack DIR FILE.tar` (for example as a release
asset); `unpack` adds an archive's runs to a store, `import` adds the scores of a `--json`
file written without a store. Unpickling runs code, so load only stores you trust.

`ddma.comparison.figures` draws publication figures from stored runs (or from any objects
with `contains`): `plot_sets` gives one panel per method with its certified set over two
state coordinates, the specification on top (avoid set grey, target hatched, safe set
dashed, start as a circle) and hidden coordinates projected as the share of their samples
in the set; `plot_scores` gives one small panel per criterion with the methods in a fixed
colour (`method_color`), the best value marked. Both use the shared `style()` (sizes for a
3.5 in column and a 7.16 in page; save as `.pdf` for vector output).

```python
from ddma import comparison as cmp
from ddma.comparison import figures

store = cmp.ResultStore("runs/store")
figures.plot_sets(store.entries("vehicle_reach_course")).savefig("course_sets.pdf")
figures.plot_scores(store.results("vehicle_reach_course")).savefig("course_scores.pdf")
```

```{note}
The harness is Python only for now. A MATLAB entry point (running the MATLAB twins of the
methods on `ddma.benchmarks.entry`) is a follow-up.
```
