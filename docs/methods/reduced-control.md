# Control through a reduced model (model-reduction track, step 2)

**Sources:** the scheme of `girard2009hierarchical` (Sec. 2, Thm. 1: abstract system, interface,
simulation function; continuous time, no disturbance), here in discrete time and **without
measurements**; balanced truncation as in [Tran et al. 2017](tran2017order.md)
(`tran2017order`, Sec. 3.1); box images from Anas Makdesi's bounded-derivative cones
(`makdesi2023thesis`, Sec. 3.1.2; [method page](makdesi2023bounded.md)); feedback refinement and
transfer of the controller (`reissig2017feedback`, Def. V.2, Thm. VI.3). The composition is
theory register result R-0036 (new, reviewed 2026-12-08; elementary).
**Code:** {mod}`ddma.methods.reduced_control` ({func}`~ddma.methods.reduced_control.control_through_reduction`,
{func}`~ddma.methods.reduced_control.error_range`, {class}`~ddma.methods.reduced_control.ReducedModelController`,
{func}`~ddma.methods.reduced_control.full_state_horizon`), {func}`ddma.safety_horizon`; benchmark
{mod}`ddma.benchmarks.building_control`; harness task `output_safety_control`; tests
`tests/test_reduced_control.py`.

Step 1 of the track ([Tran et al. 2017](tran2017order.md), task `output_verification`) showed
that for *verification* of a linear system a certified reduction error costs at least as much as
the exact full-order range. Reduction pays off in *control*, where the grid of a full-order
plant explodes with the dimension. This page is the control route.

## Status

- MATLAB: ported (`ddma.balanced_reduction`, `ddma.control_through_reduction`, `ddma.full_state_horizon`; the comparison task stays Python only).
- Comparison: registered (`ddma.reduced_control.bt.k2`, `ddma.reduced_control.bt.k3`, `ddma.reduced_control.bt.k1.measured`, `ddma.reduced_control.bt.k2.measured`, `ddma.reduced_control.bt.k3.measured`, `ddma.reduced_control.measured_plan`, `ddma.reduced_control.open_loop_exact`, `ddma.jacobian_image.full_state.horizon`).

## Problem

A stable discrete-time linear plant

$$x_{k+1} = A x_k + B u_k + E w_k + c, \qquad y_k = C x_k,$$

$x_0 \in X_0$, inputs $u_k \in U$ (chosen), disturbances $w_k \in W$ (not measured), boxes.
Find a controller and a large set of initial states from which
$y_k \in S = [s^-, s^+]$ for $k = 0, \dots, N$, for **every** disturbance sequence.

## The route (R-0036)

1. **Reduce.** Balanced truncation of $(A, B, C)$ to order $r$ in deviation coordinates around
   the steady state $x_s$ at a reference input and disturbance (the centres of $U$ and $W$):
   $\hat x^+ = \hat A \hat x + \hat B u + \hat c$, $\hat y = \hat C \hat x + C x_s$, paired by
   $\hat x_0 = W_r^\top (x_0 - x_s)$. The disturbance is left out: the controller never sees it.
2. **Error range** (R-0036, Proposition 4). The output error $y_k - \hat y_k$ at the end of a joint
   run is affine in $(x_0, u_0, \dots, u_{k-1}, w_0, \dots, w_{k-1})$, which range over boxes, so
   its exact range is the centre value $\pm$ the sum of absolute coefficients times the
   half-widths:
   $e^\pm(k) = \bar e_k \pm \big(|G^0_k| r_{X_0} + \sum_{j<k} |G^u_{k,j}| r_U + \sum_{j<k} |C A^{k-1-j} E| r_W\big)$,
   with $G^0_k = C A^k - \hat C \hat A^k W_r^\top$ and
   $G^u_{k,j} = C A^{k-1-j} B - \hat C \hat A^{k-1-j} \hat B$ (the form of
   `leguernic2010reachability`, Props. 1-2). The unmeasured disturbance enters in full.
3. **Shrink and synthesise.** The shrunk specification is
   $\hat S_k = [s^- - e^-(k), s^+ - e^+(k)]$. A uniform grid of the box hull of the reduced
   states reachable in $N$ steps (5 % margin) with the source's input points; box images from the
   bounded-derivative cones with the reduced model's exact Jacobian (equal to the exact box hull
   $\hat A \gamma + \hat B u + \hat c \pm |\hat A| \rho$); backward recursion
   $\mathcal W_N = \{q : \hat C[c_q] + C x_s \subseteq \hat S_N\}$,
   $\mathcal W_k = \{q : \text{output of } c_q \subseteq \hat S_k,\ \exists p \text{ enabled (image inside the grid box)},\ \text{all successor cells in } \mathcal W_{k+1}\}$
   (R-0036, Theorem 2; an instance of `reissig2017feedback` Thm. VI.3 with a step counter).
4. **Refine.** The controller reads $x_0$ once, sets its memory $\hat x_0 = W_r^\top (x_0 - x_s)$,
   and at each step applies an allowed input point of the cell of $\hat x_k$ and updates
   $\hat x_{k+1} = \hat A \hat x_k + \hat B u_k + \hat c$. It never measures the plant again.

**Guarantee** (R-0036, Theorem 1 and Corollary 3). Every $x_0 \in X_0$ whose paired state lies in
a cell of $\mathcal W_0$ is certified: under the controller, $y_k \in S$ for $k \le N$, for every
disturbance sequence in $W$. Proof in one line: the reduced run stays in $\hat S_k$ and the error
stays in $[e^-(k), e^+(k)]$, because the inputs are the same and the error range holds for every
input sequence. The guarantee is marked new (R-0036 is ddma's, elementary); it rests on the
exact range plus a relative rounding margin of $10^{-9}$ (which also covers the unrounded cell
output intervals and the floating-point memory).

**Relation.** The pairs (plant state, reduced state) of joint runs behave like the approximate
alternating simulation of R-0030 (Corollary 4 with a step counter), with the reduced model as
controller memory. R-0030 is stated for a metric bound; here the error bound is an asymmetric,
step-dependent box, so it is an analogue, and R-0036 proves the transfer directly. The run's
record states this relation with a step counter and a per-step error range (section "Record"
below). The
controller is not a function of the plant state (it never reads it after $x_0$).

## Measured version: the plant state fed back through an interface (R-0038)

{func}`~ddma.methods.reduced_control.control_through_reduction_measured` keeps the reduced model as
controller memory but **measures the plant state at every step** and applies

$$ u_k = \hat u_k + K\,(x_k - V \hat x_k - x_s), $$

the interface of `girard2009hierarchical` (Thm. 2: $u = Rv + Qz + K(x - Pz)$, here $R = I$,
$Q = 0$, $P = V$ the truncation's lifting basis, offset $x_s$ the reference steady state), in
discrete time, with unmeasured disturbances and **without** the source's matching condition
$PF = AP + BQ$ (which balanced truncation does not satisfy). The abstract input $\hat u_k$ comes
from the grid controller of the reduced model, as before; the feedback $K e_k$ on the measured
deviation $e_k = x_k - V\hat x_k - x_s$ rejects the disturbance.

**Ranges.** Along a joint run the pair $(\hat x_k, e_k)$ is a linear system driven by the
abstract inputs and the disturbances,
$e_{k+1} = (A + BK) e_k + (AV - V\hat A)\hat x_k + (B - V\hat B)\hat u_k + E w_k + \text{const}$,
so the output error $y_k - \hat y_k = C e_k$ and the feedback part $K e_k$ of the input are
affine in $(x_0, \hat u_0, \dots, w_0, \dots)$ and their exact per-step ranges follow as in R-0036
({func}`~ddma.methods.reduced_control.interface_ranges`; R-0038, Prop. 3, new, reviewed, elementary).
The gain $K$ shrinks the disturbance's share of the error (it enters through $A + BK$ instead of
$A$) but its effort must fit next to the abstract input: the abstract input points are placed in
$[U^- - \min_k g^-(k),\ U^+ - \max_k g^+(k)]$ and every cell-input pair is checked with
{func}`~ddma.methods.reduced_control.restrict_to_input_margin` (R-0038, condition (E)), so the plant input
stays in $U$. $K$: discrete-time LQR gain ({func}`~ddma.methods.reduced_control.lqr_gain`, output weight
10 by default). With $K = 0$ the method is R-0036 exactly (R-0038, Prop. 4 (a); tested).

**Measured reference.** {class}`~ddma.methods.reduced_control.MeasuredPlan` (harness method
`ddma.reduced_control.measured_plan`): no reduction, one LP per initial state for a nominal
input plan, applied as $u_k = \hat u_k + K(x_k - \hat x_k)$ around the nominal run, with output
and input constraints tightened by the exact ranges of $C e_k$ and $K e_k$,
$e_{k+1} = (A + BK)e_k + E(w_k - \bar w)$ (R-0038, Prop. 4 (b)). This is the idea of
constraint tightening in tube-based robust MPC, known also with reduced-order models (for
example Kögel and Findeisen, IFAC-PapersOnLine 48(8), 2015). With $K = 0$ it is
`open_loop_exact`; it is not the best any measuring controller can do (a fixed linear feedback
plus a plan).

**Fix in the open-loop reference (2026-12-08).** `open_loop_exact` rejected a plan when the LP
solver returned it about 1e-15 outside a constraint. Both LP references now solve with every
constraint tightened by 1e-9 and accept a plan only if it meets the untightened constraints
exactly. The 6-step results do not change; on 24 steps the old code missed about a quarter of the
certifiable test points.

**Other reduced models.** {func}`~ddma.methods.reduced_control.control_through_reduction_measured`
accepts any {class}`~ddma.methods.reduced_control.ReducedModel` (argument `model`). The
$A$-invariant abstraction of Girard and Pappas 2009, Sec. 4.3
({func}`ddma.methods.hierarchical_control.invariant_reduction`) is registered as
`ddma.hierarchical_control.invariant.k<r>.measured`; results on the
[method page](girard2009hierarchical.md).

## Full-state comparison

{func}`~ddma.methods.reduced_control.full_state_horizon` runs the same synthesis on a grid of the full
plant with the disturbance box added to the box images and a controller that **measures** the
plant state every step (feedback refinement, `reissig2017feedback` Thm. VI.3). It has more
information but a grid in $n_x$ dimensions.

The harness also computes an exact reference, `ddma.reduced_control.open_loop_exact`: without
measurements the inputs are a sequence fixed by $x_0$, the outputs are affine in that sequence and
the disturbances, so $x_0$ is certifiable by some controller without measurements exactly when a
linear program in the $N$ inputs (continuous values in $U$) is feasible with the constraints
tightened by the worst-case disturbance effect [elementary]. It is the best any controller without
measurements can do (with continuous inputs) and is computed per test point.

## Benchmark: building automation system, 7 states

`bas7_control` (and `bas7_control_2std`): the ARCH-COMP stochastic benchmark CS2BAS
(`abate2018archcomp` Sec. 2.2.3, model library `cauchi2018benchmarks`; matrices from
`mathiesen2025archcompstochasticmodels`, region, inputs and horizon from `abate2025archcomp`
Sec. 5.3.2). Zone 1 must stay in $[19.5, 20.5]$ °C for 6 steps of 15 minutes, supply air in
$[15, 22]$ °C with 8 evenly spaced input points, $X_0 = [19.5, 20.5] \times [19, 22] \times [18, 22]^5$.
The source is stochastic (Gaussian disturbances, maximise the probability of safety); ddma's
entries are deterministic versions with the disturbance in the box mean $\pm$ 1 standard
deviation (Anas's choice, 2026-12-08) and mean $\pm$ 2 standard deviations. The source's
probabilities are therefore not comparable. Hankel singular values of the deviation system
(input to zone 1): 0.35, 0.016, 3.7e-4, 1.0e-6, 3.8e-10, then numerically zero, so order 2 or 3
captures the input-output behaviour.

**Results** (full preset: 2,000 test points of $X_0$, 200 closed-loop runs each with random
disturbance vertices; no run violated the specification or lost its input):

| method | entry ±1 std: certified | ±2 std: certified | cells | time |
|---|---|---|---|---|
| `open_loop_exact` (reference, no measurements) | 100 % | 99.95 % | | LP per state |
| `reduced_control.bt.k3` (60³ grid) | 91.6 % | 90.1 % | 216,000 | 8.5 s |
| `reduced_control.bt.k2` (200² grid) | 77.1 % | 77.1 % | 40,000 | 0.6 s |
| `jacobian_image.full_state.horizon` (6·4⁶ grid) | 0 % | 0 % | 24,576 | 25 s |

Largest per-step output error: 0.228 °C at order 2 (dominated by the initial state, step 0),
0.030 °C (±1 std) and 0.060 °C (±2 std) at order 3. The full-state grid certifies nothing: a
zone cell is 0.34 °C wide against a 1 °C band, and a finer grid in 7 dimensions does not fit
(IntervalMDP.jl's 4.9 million cells for this benchmark also gave lower bounds below 1e-10,
`abate2025archcomp` Sec. 5.3.2). The reduced route certifies 92 % of the exact best with a grid
of 216,000 cells in 3 dimensions.

**Measuring the plant** (same preset; `bas7_control_12h_3std` is a variant chosen in ddma, 48
steps = 12 h, disturbance mean $\pm$ 3 std, to separate controllers that measure from those
that do not; LQR output weight 10):

| method | ±1 std, 6 steps | ±2 std, 6 steps | ±3 std, 48 steps |
|---|---|---|---|
| `open_loop_exact` (reference, no measurements) | 100 % | 99.95 % | 0 % |
| `measured_plan` (reference, measured, fixed gain) | 100 % | 99.95 % | 99.95 % |
| `bt.k3` (no measurement) | 91.6 % | 90.1 % | 0 % |
| `bt.k3.measured` | 90.1 % | 85.9 % | 0 % |
| `bt.k2` (no measurement) | 77.1 % | 77.1 % | 0 % |
| `bt.k2.measured` | 77.1 % | 77.1 % | 73.5 % |
| `jacobian_image.full_state.horizon` (measured, full grid) | 0 % | 0 % | 0 % |

No closed-loop run violated the specification or the input box. Largest output error on the
long entry: 0.71 °C (order 2) and 0.68 °C (order 3) without measurement, more than the half
band of 0.5 °C, against 0.34 °C with measurement; the feedback takes up to 0.98 °C of the 7 °C
input range. On the 6-step entries the building is slow and well damped, the disturbance's
share of the error is small (0.03 to 0.06 °C) and the open-loop plan already certifies almost
everything, so measuring cannot help and the input margin it costs makes order 3 slightly
worse. On the long entry measuring is what makes control possible at all; order 3 still
certifies nothing there because its grid (60³ cells over a reachable box 48 steps wide) is too
coarse, while order 2 (200² cells) is fine enough.

**Reading with an error** (batch H2 of the comparison, 2026-12-18; full preset). In the
entries `bas7_control_read` and `bas7_control_12h_3std_read` the controller reads every
temperature with an error of at most 0.1 °C (`sets["V"]`, ddma's choice, about a good room
sensor), at every step and at the start; `thermal_two_zone_read` is the two-zone cell of the
hierarchical manuscript (2 states, 2 inputs) for 20 steps, both temperatures read with the
same error. The task feeds the controllers readings and certifies *true* initial states (a
state counts only if the loop is safe for every reading of it). Three families meet here: the
reduced-model controllers of R-0038 with the reading error carried through their ranges
(R-0083, new, reviewed), the reading-cell grid of Liu and Ozay 2016 / Reissig et al. 2017
(`ddma.measured.reading_cells.horizon`, no memory, {doc}`liu2016finite </methods/liu2016finite>`)
and the knowledge boxes of Majumdar et al. 2020 (`ddma.knowledge.horizon`, memory of past
readings, {doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`). Methods that read
the exact state (open-loop plan, `measured_plan`, `bt.k<r>`, full-state grid) do not apply to
these entries.

| method | ±1 std, 6 steps: exact | read ±0.1 °C | ±3 std, 48 steps: exact | read ±0.1 °C | thermal cell, read ±0.1 |
|---|---|---|---|---|---|
| `measured_plan` (reference, exact reading only) | 100 % | n/a | 99.95 % | n/a | n/a |
| `bt.k3.measured` (60³) | 90.1 % | 27.6 % | 0 % | 0 % | n/a |
| `bt.k2.measured` (200²) | 77.1 % | 30.2 % | 73.5 % | 0 % | n/a |
| `hierarchical_control.invariant.k2.measured` (200²) | 83.6 % | 37.6 % | 58.5 % | 0 % | n/a |
| `bt.k1.measured` (200 cells; thermal 400) | 25.4 % | 0 % | 16.9 % | 0 % | 0 % |
| `measured.reading_cells.horizon` (6·4⁶ reading cells; thermal 44²) | n/a | 0 % | n/a | 0 % | 100 % |
| `knowledge.horizon` (thermal: 44² readings, 40² knowledge cells) | n/a | not run (7 states) | n/a | not run | 100 % |

No closed-loop run violated the specification or the input box, or lost its input. Reading
with an error of 0.1 °C costs the reduced controllers more than half of the certified states on
the 6-step entry and all of them on the 48-step entry: at order 2 the largest output error
grows from 0.34 to 0.41 °C and the input margin the feedback needs from 0.98 to 1.33 °C (the
error enters through $K$ at every step and through the start). The grid methods certify nothing
in 7 dimensions, as the full-state grid does with exact readings, and everything on the
two-state cell, where the reduced model of order 1 certifies nothing (its output error, 1.04,
is larger than the half band). Knowledge boxes add nothing over reading cells on the thermal
cell, where every coordinate is read; they pay off when a coordinate is not read
({doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`). Script:
`python -m ddma.comparison --preset full --benchmarks bas7_control_read
bas7_control_12h_3std_read thermal_two_zone_read`.

## Record (relation and guarantee)

`ReducedControlResult.as_abstraction()` gives the run's record as a family of two
abstractions, read left to right:

1. **Reduction step.** Both the plant and the reduced model get a step counter $k$ and stop
   at the horizon $N$ (`ddma.core.with_step_counter`). The step-counted reduced model is
   alternatingly simulated by the step-counted plant (relation from the model to the plant,
   plant disturbances in the box $W$ of the error range); the outputs are compared at
   equal steps by their deviation $y(k) - \hat y(k)$, which lies in the error range
   $[e^-(k), e^+(k)]$ of step $k$ (output match `AtStep(Deviation())`, precision
   `PerStep(ErrorRange(...))`). Initial states: the plant's $X_0$ and the reduced model's
   image $\hat x_0 = M x_0 + m$ of it (the pairing of R-0036). Interface: the same input on both sides
   (`SameInput`); for the measured version the measuring interface
   $u = R\hat u + Q\hat x + K(x - P\hat x - p_0)$ (R-0038, `MeasuringInterface`).
   This is ddma's reading of R-0036 / R-0038 **[elementary]**: under the hypothesis that the
   per-step error ranges hold for every run, the pairs visited by a joint run form the
   relation. Status new, unproven (R-0036, R-0038). What the relation alone does **not** carry:
   Thm. 1's guarantee without measurement (the controller never sees the plant state) and
   R-0038's input constraint; these stay in the controller's own guarantee (the safety
   guarantee of the result), not in the error-range guarantee the record depends on.
2. **Grid step.** The feedback refinement of the reduced model's grid abstraction, as for the
   grid methods (Reissig et al. 2017).

## Complexity

Reduction $O(n_x^3)$ (Lyapunov equations, SVD); error range $N$ products with $A$,
$O(N p n_x^2)$; grid $K^r$ cells, $P$ input points, box images $O(K^r P r^2)$, backward
recursion $O(N K^r P 2^r)$ (one summed-area query per pair and step). Controller: one reduced
step and one cell lookup per step.

## Gaps and next steps

- **Measurements.** Done for the full state (R-0038, above), also read with an error in a box
  (R-0083, new, reviewed: the error is one more unmeasured input of the joint run). Open: the
  open-loop and measured-plan references with a reading error (they read the exact state
  now), the error entering only at the start, measuring only outputs
  (an observer adds its own error), choosing $K$ for the task instead of by LQR, a
  step-dependent input margin, $Q \ne 0$ designs, and comparison with SySCoRe's interface for
  model-order reduction (`vanhuijgevoort2023syscore`, stochastic relation). A better measured
  reference (affine disturbance feedback, robust dynamic programming) would show how far the
  fixed-gain plan is from the best measuring controller.
- **Initial-state error.** At order 2 the error is largest at $k = 0$ (the truncated part of
  $x_0$). Pairing by a least-squares fit of the output instead of $W_r^\top$ is not done.
- **Other reductions.** Any reduced model with an exact error range works (R-0036, Remark 3),
  for example the two-sided reduced models (R-0033, private) or other methods of the catalogue.
- **Continuous time** between samples: the source model is discrete (Euler, 15 minutes), so
  nothing is lost here; other entries would need it.
- **MATLAB parity**: the module is ported (`ddma.balanced_reduction`, `ddma.reduced_error_range`, `ddma.control_through_reduction`, `ddma.full_state_horizon`, `ddma.safety_horizon`, ...; `matlab/tests/run_reduced_control_tests.m`); the comparison task and the `bas7_control` entries stay Python only (MATLAB has no harness).
