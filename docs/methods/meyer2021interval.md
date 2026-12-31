# Interval reachability as a successor oracle (Meyer, Devonport and Arcak; TIRA)

**Sources:** `meyer2021interval` (the book *Interval Reachability Analysis*, SpringerBriefs
2021), Chs. 3-6, Ch. 10 and App. A, and `meyer2019tira` (TIRA toolbox paper, HSCC 2019),
Secs. 2-5 and App. A, both read at the source (published PDFs) on 2026-12-08; the
sampled-data method goes back to `meyer2018sampled`. **Code:** {mod}`ddma.methods.interval_reachability`
(the reachability methods), {mod}`ddma.core.bound.oracles` (the oracle protocol and the grid abstraction
built from any oracle); comparison methods `ddma.interval_reachability.dt_mixed_monotone`
(safety), `ddma.interval_reachability.ct_mixed_monotone.reach` and
`ddma.interval_reachability.ct_mixed_monotone.local.reach` (reach-avoid), all model track;
reproductions `reproductions/hscc2019_tira.py` and `reproductions/book2021_meyer_vessel.py`.

The sources compute a box that contains the reachable set of a box of initial states
(Problems 1.1-1.2 of the book, Problems 1-2 of TIRA). ddma treats each method as a
**successor oracle**: a map $(\underline x, \overline x, u) \mapsto [\underline y,
\overline y]$ with a stated assumption, from which {func}`ddma.core.bound.oracles.build_oracle_abstraction`
builds a grid abstraction (the book's Ch. 10, eq. (10.2)). The same protocol is meant for
outside reachability tools (CORA, JuliaReach: catalogue #17,
[outside reachability tools](outside-reachability-tools.md)).

Relation to Anas Makdesi's methods: the discrete-time mixed-monotone method with Jacobian
bounds is the model-based parent of the bounded-derivative models (TAC 2024, thesis Ch. 3):
both turn bounds $[\underline J, \overline J]$ on the Jacobian into a box image of a cell;
ddma's {mod}`ddma.methods.jacobian_image` does it with $r^n$ points per cell, this method with two
evaluations of a decomposition function. For monotone systems both reduce to the two-corner
bound (book Prop. 3.1).

## Status

- MATLAB: ported (see the MATLAB section below; the comparison entries stay Python only).
- Comparison: registered (`ddma.interval_reachability.dt_mixed_monotone`, `ddma.interval_reachability.ct_mixed_monotone.reach`, `ddma.interval_reachability.ct_mixed_monotone.local.reach`).

## System class

Discrete time, $x^+ = F(x, u, w)$, or continuous time, $\dot x = f(x, u, w)$ over one
period $\tau$ with the input $u$ held constant. $x \in X \subseteq \mathbb R^{n_x}$, the
disturbance $w$ in a box $W = [\underline w, \overline w]$ (the sources write $p$ for it and
call it an input; ddma keeps $u$ for the control input, a point per call, and $w$ for the
disturbance, as on the Concepts page). In continuous time $w$ may be any (piecewise continuous, as in the sources)
signal $[0, \tau] \to W$, except for the sampled-data method (constant $w$ only, book
Sec. 5.1).

**Jacobian bounds** (book Assumptions 4.1, 4.2; TIRA Assumptions 5, 10): for every
$i, j$ the entry $\partial f_i / \partial x_j$ (and $\partial f_i/\partial w_k$) has a lower
or an upper bound on $X \times W$ for an invariant $X$ (over $[0, \tau]$ in continuous
time; the diagonal $\partial f_i/\partial x_i$ is unconstrained there). In continuous time
this is too weak (see Known issues): ddma requires the bounds on the box of the embedding
system during the period. ddma takes them as boxes
$[\underline J, \overline J]$ ({class}`~ddma.methods.interval_reachability.JacobianBounds`, entries may
be $\pm\infty$ on one side), global or per box (a callable `bounds(lo, hi, u)`, the book's
"local" bounds of Sec. 10.2).

## The methods

- **Monotone systems** (book Props. 3.1, 3.2; TIRA App. A, Prop. 13):
  {class}`~ddma.methods.interval_reachability.MonotoneReachability`. If $F$ (or the flow) is monotone
  with respect to orthant orders $\le_\varepsilon$ on $x$ and $\le_\delta$ on $w$, the box
  between the successors of the two opposite corners contains the reachable set, and it is
  the tightest box (both corners are reached). {func}`~ddma.methods.interval_reachability.orthant_signs`
  finds $\varepsilon, \delta$ from a sign pattern of the Jacobian (TIRA solves the same
  parity equations in GF(2)).
- **Mixed monotonicity** (book Sec. 4, Props. 4.1, 4.2; TIRA Props. 6, 11):
  {class}`~ddma.methods.interval_reachability.MixedMonotoneReachability`. With the shift $\alpha_{ij}
  \ge 0$ and the evaluation point $\xi^i_j \in \{x_j, \hat x_j\}$ chosen per entry (below),
  $$g_i(x, w, \hat x, \hat w) = f_i(\xi^i, \pi^i) + \textstyle\sum_j \alpha_{ij}(x_j - \hat x_j)
  + \sum_k \beta_{ik}(w_k - \hat w_k)$$
  is a decomposition function (book eq. (4.2), TIRA eq. (5)). Discrete time: the box
  $[g(\underline x, \underline w, \overline x, \overline w), g(\overline x, \overline w,
  \underline x, \underline w)]$ (Prop. 4.2). Continuous time: one solution of the
  $2n_x$-dimensional embedding system $\dot x = g(x, \underline w, \hat x, \overline w)$,
  $\dot{\hat x} = g(\hat x, \overline w, x, \underline w)$ from $(\underline x, \overline x)$
  (book eq. (4.1) and Prop. 4.1, TIRA eq. (7) and Prop. 6). The continuous-time result covers
  every disturbance signal in $W$.
- **Sampled-data mixed monotonicity** (book Prop. 5.1, TIRA Prop. 9, `meyer2018sampled`):
  {class}`~ddma.methods.interval_reachability.SampledDataMixedMonotone`, the discrete-time method on
  the flow $\Phi_\tau$ with bounds on its sensitivity matrices $\partial \Phi_\tau/\partial x$,
  $\partial\Phi_\tau/\partial w$. The bounds come from interval analysis of the variational
  equation (book Prop. 5.2 with Prop. 2.2: interval Taylor series of the matrix exponential
  with remainder; {func}`~ddma.methods.interval_reachability.sensitivity_bounds_interval`, sound) or
  from sampled finite differences (book Sec. 5.3;
  {func}`~ddma.methods.interval_reachability.sensitivity_bounds_sampled`, *no guarantee*, recorded as
  an uncertified assumption). Constant disturbance only.
- **Growth bound** (book Sec. 6.1, Prop. 6.1; Sec. 6.3, Assumption 6.3, Prop. 6.3,
  eq. (6.5); TIRA Prop. 4):
  {class}`~ddma.methods.interval_reachability.GrowthBoundReachability`, the centre's successor plus or
  minus a growth bound, here the componentwise bound of `reissig2017feedback` Thm. VIII.5
  ({class}`ddma.methods.symbolic.LipschitzGrowthBound`). Matrix-measure (contraction) bounds of book
  Secs. 6.2, 6.4 are not implemented.
- {func}`~ddma.methods.interval_reachability.select_method` mirrors TIRA's hub function
  (Algorithm 1), which picks a method from what the user supplies.

**Evaluation points and shifts.** ddma follows TIRA eqs. (6) and (8): for the bounds
$[\underline J_{ij}, \overline J_{ij}]$ of an entry, if its centre is nonnegative (or the
range is unbounded above) then $\xi^i_j = x_j$ and $\alpha_{ij} = \max(0, -\underline
J_{ij})$, otherwise $\xi^i_j = \hat x_j$ and $\alpha_{ij} = \max(0, \overline J_{ij})$; in
continuous time the diagonal is skipped ($\xi^i_i = x_i$, $\alpha_{ii} = 0$). This gives the
shifts of the book's App. A. The book's own rule for the point (eqs. (4.3), (4.4), (4.6),
(5.4)) is not used; see Known issues.

## Abstraction and relation

{func}`ddma.core.bound.oracles.build_oracle_abstraction` asks the oracle for the box of every (cell,
input point) of a grid on $X$ and calls {func}`ddma.methods.symbolic.build_box_abstraction`: the
successor cells of a pair are the cells the box meets (book eq. (10.2)). If the oracle's
box contains every successor of the cell under that input and every disturbance, the map
from states to their cells is a **feedback refinement relation** from the concrete
(sampled) system to the abstraction (`reissig2017feedback` Def. V.2), as for
[Reissig et al. 2017](reissig2017.md) and [Coogan and Arcak 2015](coogan2015.md); pairs whose
box leaves $X$ are disabled (Reissig et al. Prop. VII.1; the book's "Out" state), unless the
caller states that $X$ is invariant. Controllers of the abstraction composed with the
quantizer solve the concrete problem (Reissig et al. Thm. VI.3); the harness uses
{func}`ddma.synthesis.controllers.reach_avoid` and {func}`ddma.safety`. The only new result used is
R-0037 (continuous time with local Jacobian bounds, see Guarantee type); everything else is
published.

## Guarantee type

Deterministic, conditional (labelled new, unproven in code when R-0037 is cited, as for
every unpublished result): claim {class}`~ddma.core.ModelContainment` for the oracle (the
box contains the successors), {class}`~ddma.core.RelationHolds` (feedback refinement) for the
abstraction, {class}`~ddma.core.SpecificationSatisfied` for a controller. The assumptions
are the Jacobian bounds (or the orthant signs, or the growth bound) with their origin, and
in continuous time an **uncertified integration assumption**: like TIRA ("the associated
errors are currently neglected", TIRA Sec. 2), ddma integrates with an adaptive Runge-Kutta
method ({func}`scipy.integrate.solve_ivp`, relative tolerance $10^{-9}$) and does not bound
the error. Sampled sensitivity bounds make the guarantee uncertified too. Every box is
widened by a relative $10^{-12}$ against rounding (not interval arithmetic).

In continuous time ddma requires the Jacobian bounds on the whole box
$[x(t), \hat x(t)]$ of the embedding system for $t \in [0, \tau]$, not only on an invariant
$X$ as the sources state (Known issues). Global bounds (valid on all of $\mathbb R^{n_x}$)
satisfy this, and then the sources' proof applies with $X = \mathbb R^{n_x}$. Local bounds
on the embedding box are the book's own practice (Sec. 10.2); that they suffice is
theory-register result R-0037 (new, reviewed, 2026-12-08; private proof): with $f$
locally Lipschitz in $x$ and the bounds on the hull of the embedding's box for $t \in [0,
\tau]$, the box stays ordered and contains every trajectory. Sufficient: global bounds,
bounds on a region checked against both embedding curves (the `X` check), or bounds that
depend only on coordinates whose range over the period is known beforehand (the vessel's
and the bicycle's $x_3$). The guarantee cites R-0037 for local bounds or a given `X`. With
bounds on a box $X$, ddma checks the embedding's solution against $X$ at 21
times per period and treats a pair that leaves $X$ as leaving (box around $X$, so the
grid builder disables it); this check between the sample times is not rigorous (part of the
integration assumption). Local bounds per cell must cover the whole tube, as in the book's
vessel example (range of $x_3$ over the period).

## Complexity

Book Ch. 10 and Secs. 4.1-4.2: discrete-time mixed monotonicity costs two evaluations of the
decomposition function per (cell, input), each $n_x$ evaluations of $F$ in ddma's
implementation; continuous time costs one solution of a $2n_x$-dimensional ODE per (cell,
input) (each right-hand side $2 n_x$ evaluations of $f$). ddma integrates all pairs of a grid
as one stacked ODE (adaptive step for the stiffest row). Sampled-data mixed monotonicity
adds the sensitivity bounds, $O(n^3 r)$ for an interval Taylor series of order $r$
(book Prop. 2.2 needs $r > \|A\|_\infty \tau - 2$; ddma takes the smallest order with
remainder width at most $10^{-12}$, a ddma choice). The number of cells grows exponentially
with $n_x$.

## Reproduction of the reported results

**TIRA Sec. 5, traffic network** (`reproductions/hscc2019_tira.py`, numbers pinned in
`reproductions/expected/hscc2019_tira.txt`). The source shows the four boxes for $n = 3$
only in Fig. 2 (no coordinates), reports run times for $n = 3$ and $n = 99$ (Table 1), and
omits the Jacobian bounds it gave TIRA. ddma derives global bounds of the generalised
Jacobian of the min functions (inferred; $f$ is not differentiable, and using these bounds
for the growth bound and the sensitivities rests on a smoothing argument that neither the
source nor ddma writes down), computes the four boxes and checks that each contains 1000 sampled successors
(yes for all four). Continuous-time mixed monotonicity and sampled-data mixed monotonicity
with sampled sensitivities give the same box, about 3.4 times smaller in volume than the
growth bound's. Interval-analysis sensitivities give the largest box. For $n = 99$ the
sampled-data method with interval sensitivities is by far the slowest (about 50 s here with
`--full`, 338 s reported; other hardware).

**Book Sec. 10.2, marine vessel** (`reproductions/book2021_meyer_vessel.py`, figure in
`reproductions/results/book2021_meyer_vessel.png`). 27,000 cells, 125 inputs, $\tau = 3$ s,
continuous-time mixed monotonicity, reach-avoid.

| quantity | reported | ddma |
|---|---|---|
| reachability calls (translation symmetry) | 3,750 | 3,750 |
| winning set, local Jacobian bounds | 77 %, 53 iterations | 78.9 %, 54 iterations |
| winning set, global Jacobian bounds | 71 %, 81 iterations | 72.9 %, 82 iterations |
| Fig. 10.3: from $x_0 = (0, 0, 0)$ | reaches the target | reaches it after 25 periods, no obstacle hit |

Not stated in the source and inferred: the input grid includes the ends of $U$ (the cell
centres give 64.2 %), target cells are the cells inside $X_r$, obstacle cells those meeting
an obstacle, the percentage counts all 27,000 cells, and "iterations" is the number of
rounds of the fixed point. The two-point gap is within what these unstated choices change.

## Comparison (harness)

- `ddma.interval_reachability.dt_mixed_monotone` (safety, the entry's global Jacobian
  bounds, the grid of `ddma.mixed_monotone.sign_stable`): sound on the five bounded safety
  entries (no violation of invariance at sampled, boundary or vertex points). On the three
  sign-stable entries it equals Coogan and Arcak's method (the same decomposition). On
  `lorenz_tac` it certifies 0.49 of the safe set against 0.55 (immrax Jacobian embedding) and
  0.56 (`ddma.jacobian_image.safety`, the bounded-derivative image with 27 points per cell);
  on `lotka_volterra_2d` 0.49 against 0.50 for both. Two evaluations per cell are cheaper
  than the 27 points but looser when the Jacobian bounds straddle zero.
- `ddma.interval_reachability.ct_mixed_monotone.reach` (reach-avoid on the bicycle entries,
  where $\pm L(u)$ bounds the Jacobian on all of $\mathbb R^3$,
  the same Lipschitz matrix $L(u)$ as the reference `ddma.symbolic.flow_bound`, read as
  Jacobian bounds $\pm L_{ij}(u)$): looser than the growth bound with the same knowledge,
  because the shifts $\alpha_{ij} = L_{ij}$ add to the spread of $f$ itself. Full preset,
  maze of `vehicle_reach_kazemi` (236,816 cells, 49 inputs): winning fraction 0.63 against
  0.74 for `flow_bound`, both win $x_0$, no violation; about 4 min against 8 s.
- `ddma.interval_reachability.ct_mixed_monotone.local.reach` (local bounds per cell from the
  bicycle model, as the book's vessel): on the course (full preset) 0.915 against 0.909 for
  `flow_bound` and 0.23 for `ddma.jacobian_image.reach`, no violation; full maze of `vehicle_reach_kazemi`: 0.745 against 0.743 for `flow_bound`,
  $x_0$ won, no violation (about 4 min). With the same grid and inputs, mixed monotonicity
  with local bounds and the growth bound certify about the same set.

The quick preset skips the maze entries (more than 200,000 (cell, input) pairs; budget
option `max_pairs`, `None` for no limit).

## Known issues

- **Book Assumption 4.1 / Prop. 4.1 and TIRA Assumption 5 / Prop. 6: the continuous-time
  hypothesis is too weak (MAJOR for the statement; found by ddma's independent math
  review, 2026-12-08).** Both ask for the Jacobian bounds only on an invariant state space
  $X$. The proof applies the monotone result (Prop. 3.2) to the embedding system, whose box
  $[x(t), \hat x(t)]$ is larger than the reachable set and can leave $X$; outside $X$ the
  decomposition function need not be monotone. Counterexample (numerical):
  $\dot x_1 = -2x_1 + 0.9 \sin 5x_2$, $\dot x_2 = -2x_2 + c(x_1)$ with $c(x) = x$ for
  $x \ge -1.05$ and $c(x) = -x - 2.1$ below; $X = [-1, 1]^2$ is invariant and
  $\partial f_1/\partial x_2 \in [-4.5, 4.5]$, $\partial f_2/\partial x_1 = 1$ hold on a
  neighbourhood of $X$; for the whole of $X$ and $\tau = 0.2$ the method returns
  $x_2 \ge -0.765$ while successors reach $-0.791$ ($\tau = 1$: $\ge 0.079$ against
  $-0.31$). Not affected: global bounds (valid on $\mathbb R^{n_x}$), and the book's
  vessel and ddma's bicycle bounds, which cover the embedding box. ddma states the stronger
  hypothesis in its assumption and checks the embedding box against $X$ when $X$ is given.
- **Book eqs. (4.3), (4.4), (4.6), (5.4): evaluation points by the sign of the shift
  (minor).** The book picks $\xi^i_j = x_j$ when $L_{x,ij} \ge 0$. Its App. A sets the shift
  $L_{x,ij} = 0$ for an entry whose range is already nonpositive, so the rule picks $x_j$
  although $\partial f_i/\partial x_j \le 0$, and $g_i$ is then increasing in $\hat x_j$, not
  a decomposition function. Example: $F(x) = -1.5x$ on $[0, 1]$ with bounds $[-2, -1]$
  (App. A: no shift); Prop. 4.2 returns $[0, -1.5]$, an inverted interval. (With exact bounds
  $[-1, -1]$ App. A also allows a shift that repairs it, so the example needs a strict
  range.) TIRA's eqs. (6), (8)
  choose the point by the sign of the shifted range and are correct; ddma uses them. The
  book's text around Assumption 4.1 ("$J + L$ either $\ge 0$ or $\le 0$") states the right
  condition, so this is a slip in the formula for $\xi$, not in the method.
- **TIRA Sec. 5: the Jacobian bounds of the traffic example are not printed** and Fig. 2 has
  no numbers; the reproduction checks containment only (minor, reproducibility).
- **Book Sec. 10.2: input grid, labelling and the count behind "77 %" not stated** (minor,
  reproducibility; ddma's inferred choices above).
- **Integration error neglected** in both sources (stated by them); in ddma an uncertified
  assumption.

## Not implemented yet

- Catalogue #17: CORA and JuliaReach as successor oracles (same protocol).
- Matrix-measure (contraction) growth bounds (book Secs. 6.2, 6.4), the hybrid
  sensitivity bounds (Sec. 5.4), sampling-based methods with probabilistic guarantees
  (Ch. 7), safety verification and falsification (Ch. 8), robustness to parameter
  uncertainty (Ch. 9).
- Verified integration (interval Taylor models) to remove the integration assumption.

## MATLAB

`ddma.monotone_reachability`, `ddma.mixed_monotone_reachability` (discrete and continuous
time, global or per-box bounds, optional check box X), `ddma.sampled_data_mixed_monotone`,
`ddma.growth_bound_reachability`, `ddma.sensitivity_bounds_interval`,
`ddma.sensitivity_bounds_sampled`, `ddma.decomposition_points`, `ddma.orthant_signs`,
`ddma.jacobian_bounds`, `ddma.ode_flow` (ode45), `ddma.select_reachability_method` and
`ddma.build_oracle_abstraction`. Parity test `matlab/tests/run_interval_reachability_tests.m`
against `reference_interval_reachability.json`: discrete-time boxes, interval sensitivity
bounds and transitions agree to 1e-12; continuous-time boxes to 1e-7 (two Dormand-Prince
codes). The comparison-harness methods and the reproductions stay Python only.

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the book's examples outside Sec. 10.2, whose
methods (Secs. 6.2, 6.4, Chs. 7-9) are not in ddma. TIRA Sec. 5 is reproduced with our own
data (the Jacobian bounds derived here): every box contains the sampled successors, and the
scalability statement of Table 1 holds (the interval matrix exponential takes over 80 % of the
sampled-data method's time at n = 21 and 40; `sdmm_cost_split`); Fig. 2's box coordinates are
not printed.
