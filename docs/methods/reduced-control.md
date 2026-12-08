# Control through a reduced model (model-reduction track, step 2)

**Sources:** the scheme of `girard2009hierarchical` (Sec. 2, Thm. 1: abstract system, interface,
simulation function; continuous time, no disturbance), here in discrete time and **without
measurements**; balanced truncation as in [Tran et al. 2017](tran2017order.md)
(`tran2017order`, Sec. 3.1); box images from Anas Makdesi's bounded-derivative cones
(`makdesi2023thesis`, Sec. 3.1.2; [method page](makdesi2023bounded.md)); feedback refinement and
transfer of the controller (`reissig2017feedback`, Def. V.2, Thm. VI.3). The composition is
theory register result R-0036 (new, reviewed 2026-12-08; elementary).
**Code:** {mod}`ddma.reduced_control` ({func}`~ddma.reduced_control.control_through_reduction`,
{func}`~ddma.reduced_control.error_range`, {class}`~ddma.reduced_control.ReducedModelController`,
{func}`~ddma.reduced_control.full_state_horizon`), {func}`ddma.safety_horizon`; benchmark
{mod}`ddma.benchmarks.building_control`; harness task `output_safety_control`; tests
`tests/test_reduced_control.py`.

Step 1 of the track ([Tran et al. 2017](tran2017order.md), task `output_verification`) showed
that for *verification* of a linear system a certified reduction error costs at least as much as
the exact full-order range. Reduction pays off in *control*, where the grid of a full-order
plant explodes with the dimension. This page is the control route.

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
step-dependent box, so it is an analogue, and R-0036 proves the transfer directly. The
controller is not a function of the plant state (it never reads it after $x_0$).

## Full-state comparison

{func}`~ddma.reduced_control.full_state_horizon` runs the same synthesis on a grid of the full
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

## Complexity

Reduction $O(n_x^3)$ (Lyapunov equations, SVD); error range $N$ products with $A$,
$O(N p n_x^2)$; grid $K^r$ cells, $P$ input points, box images $O(K^r P r^2)$, backward
recursion $O(N K^r P 2^r)$ (one summed-area query per pair and step). Controller: one reduced
step and one cell lookup per step.

## Gaps and next steps

- **Measurements.** The controller does not use the plant after $x_0$, so all of the
  disturbance counts against the band. An interface that measures the plant (Girard and Pappas
  2009; SySCoRe's interface for model-order reduction, `vanhuijgevoort2023syscore`) can reject
  it; it needs a simulation function, a different relation. Natural next method.
- **Initial-state error.** At order 2 the error is largest at $k = 0$ (the truncated part of
  $x_0$). Pairing by a least-squares fit of the output instead of $W_r^\top$ is not done.
- **Other reductions.** Any reduced model with an exact error range works (R-0036, Remark 3),
  for example the two-sided reduced models (R-0033, private) or other methods of the catalogue.
- **Continuous time** between samples: the source model is discrete (Euler, 15 minutes), so
  nothing is lost here; other entries would need it.
- **MATLAB parity**: the module is ported (`ddma.balanced_reduction`, `ddma.reduced_error_range`, `ddma.control_through_reduction`, `ddma.full_state_horizon`, `ddma.safety_horizon`, ...; `matlab/tests/run_reduced_control_tests.m`); the comparison task and the `bas7_control` entries stay Python only (MATLAB has no harness).
