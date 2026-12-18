# Bound estimators: how data-driven methods get their constants

Most data-driven abstraction methods need a few numbers about the unknown map: Jacobian
bounds, a Lipschitz constant, a disturbance bound. This page lists how the methods in the
literature obtain them, what each estimate is worth, and which ones ddma implements
({mod}`ddma.methods.bound_estimators`). Notation: data $r_k \in f(z_k) + [-w, w]$ with
$z = (x, u)$, pairs $(z_a, z_b)$, $(\cdot)^+ = \max(\cdot, 0)$,
$(\cdot)^- = \min(\cdot, 0)$.

## Status

- MATLAB: partly ported: the TAC estimate (`ddma.estimate_derivative_bounds`, `ddma.scenario_confidence`); the set-membership, largest-slope, extreme-value and per-cell estimators are planned (full parity, later stage).
- Comparison: registered (`ddma.symbolic.bounded_derivatives.estimated.reach`, `ddma.symbolic.bounded_derivatives.estimated.jacobian_box.reach`, `ddma.symbolic.bounded_derivatives.estimated.max_slope.reach`, `ddma.symbolic.bounded_derivatives.estimated.evt.reach`, `ddma.symbolic.bounded_derivatives.estimated.cells.reach`, `ddma.symbolic.bounded_derivatives.estimated.local_w.cells.reach`).

## Survey

| family | estimate | used or cited by | what is claimed | in ddma |
|---|---|---|---|---|
| Linear program on pairs, Jacobian box and $w$ | LP (32) gives $[\underline J, \overline J]$, then $w$ = half the largest residual over pairs (33) | `makdesi2024datadriven` Sec. IV | fresh pair violates with prob. $\le 1-\beta^{1/N}$ w.p. $\ge 1-\beta$ (Prop. 9; $N$ independent pairs, see R-0008) | {func}`~ddma.estimate_derivative_bounds` |
| Same, mixed-integer, known noise | MILP (17) over pairs with noise margins $2\varepsilon$ | `jin2022datadriven` Eq. (17) | "close to the true bounds" with high probability, by a PAC result for linear separators (stated informally) | {func}`~ddma.methods.bound_estimators.estimate_jacobian_box` (LP form, TAC objective, least summed width) |
| Set membership validation | smallest derivative bound $\gamma^*$ for which the data are not falsified, given a noise bound | `milanese2004set` Sec. 3, Thm. 1, Eq. (14) (gradient 2-norm) | necessary and sufficient for consistency; $\hat\gamma$ is then *chosen* $\ge \gamma^*$ (e.g. from a fitted model) | same function (a box instead of a norm bound) |
| Largest observed slope | $\hat L_i = \max_{a \ne b} (\lvert r_{a,i}-r_{b,i}\rvert - 2\varepsilon) / \lVert z_a - z_b\rVert$ | `jin2020datadriven` Eq. (12); `calliess2020lazily` Eq. (1) ($\lambda = 2\varepsilon$); `alanwar2023datadriven` Rem. 9 (no noise term) | PAC "close to the true constant" (Jin 2020, Prop. 3); none (Alanwar: "a good approximation") | {func}`~ddma.methods.bound_estimators.max_slope_lipschitz` (infinity norm; the sources use the 2-norm, a p-norm or a metric to a power) |
| Extreme value theory | reverse Weibull fit to batch maxima of slopes of nearby pairs; location = estimate | `wood1996estimation`; `weng2018evaluating`; `kazemi2024datadriven` Alg. 2; cited by `ajeleye2023datadriven` (case study) | asymptotic only | {func}`~ddma.methods.bound_estimators.evt_lipschitz`, {func}`~ddma.methods.scenario_growth.estimate_flow_lipschitz` |
| Kernel density support | top of the support of a kernel density estimate of pairwise slopes | `chakrabarty2021safe` Alg. 1 | lower-bound type finite-sample result; overestimation only observed | not implemented |
| Assumed known | Lipschitz constants or other bounds given a priori | `ajeleye2023datadriven` (Rem. 2), `alanwar2023datadriven` (Assumption 2) | the method's guarantee is conditional on them | the harness `Knowledge` records |

Checked at the sources: Alanwar et al. (2023, Sec. V-B, Rem. 9-10; full text), Milanese
and Novara (2004, Sec. 3 and 8; full text), Jin et al. (2020, Eq. (12), Prop. 3; arXiv
2003.11662), Jin et al. (2022, Sec. IV-C; accepted manuscript), Calliess et al. (arXiv
1701.00178v2, Eq. (1), Rem. 2.2), Chakrabarty et al. (arXiv 1907.02151, Eqs. (9)-(12),
Thm. 1). Two papers of the catalogue take the constants as given and point elsewhere:
Lavaei and Frazzoli (arXiv 2206.09397, Rem. 5.7: estimate by Wood and Zhang) and Nazeri
et al. (arXiv 2508.15543, Assumption 1).

## What the estimates are worth

None of these gives the statement an abstraction needs, that the bounds hold for **all**
points: no finite data set can give it. Two kinds of statement are available:

- **Scenario statement** for a *fresh pair* of independent samples (Campi and Garatti
  2008, Thm. 1). It needs independent pairs: a disjoint matching of i.i.d. points
  ({func}`~ddma.methods.bound_estimators.matching_pairs`), never all pairs of one data set (see the
  confidence finding of the TAC estimate, R-0008), and nothing else fitted on the same
  points. With one decision variable (the TAC $w$ step, the largest slope over a matching)
  the violation level is $1 - \beta^{1/N}$. The Jacobian box gets **no** statement: its
  cost weights come from the same pairs, and Campi and Garatti need a fixed objective and
  a unique solution or a tie-break rule (a minimum-norm rule would do; not implemented).
  {func}`~ddma.methods.bound_estimators.scenario_violation` gives the bound for $d$ variables.
- **None**: the Jacobian box, the largest slope about a least-squares fit, extreme value
  fits (asymptotic), and any estimate from pairs chosen by distance (they share points).
  The cell-local variant inherits the TAC number in its notes, but that number is about a
  fresh pair of independent samples, which almost never lies in one cell.

Every estimate says which statement it has: {meth}`~ddma.methods.bound_estimators.BoundEstimate.as_guarantee`
returns a guarantee with claim {class}`ddma.core.PairInequality` ("a fresh pair satisfies the
inequality with probability at least $1 - m\zeta$, with confidence $1 - m\beta$", $m$ outputs,
union bound), or nothing when there is no finite-sample statement;
{meth}`~ddma.methods.bound_estimators.BoundEstimate.as_assumption` gives the assumption record that a
model built on the bounds rests on (never certified, so a worst-case result on it is
conditional; confidence 0 and the reason when there is no statement).

| estimate | statement | source |
|---|---|---|
| TAC estimate ({func}`ddma.estimate_derivative_bounds`) | fresh pair, growth inequality (31) | TAC 2024, Prop. 9 ([R-0008](../theory/R-0008.md)) |
| largest slope over a matching (or over all pairs, via a matching inside them), no centring | fresh pair with $z \ne z'$, Lipschitz inequality, hence (31) for the box $\pm L$ | Campi and Garatti 2008, Thm. 1, $d = 1$ ([R-0039](../theory/R-0039.md)) |
| Jacobian box (set membership) | none (heuristic) | |
| largest slope about a fit, or over given pairs | none (heuristic) | |
| extreme value (reverse Weibull) | asymptotic only, no finite-sample confidence | Wood and Zhang 1996 |
| local disturbance bound (near pairs) | none (heuristic; new, unproven) | |
| any of these, then {func}`~ddma.methods.bound_estimators.validate_on_holdout` | fresh pair, growth inequality (31) | TAC 2024, Prop. 9 ([R-0008](../theory/R-0008.md)) |

{func}`~ddma.methods.bound_estimators.validate_on_holdout` is the second step of the TAC estimate with
the Jacobian bounds of any other estimate kept fixed: $w$ is re-estimated (and only ever
raised) on a disjoint matching of data that the estimate did not see
({func}`~ddma.methods.bound_estimators.split_data`). Prop. 9's proof only needs the Jacobian bounds to
be fixed before that data is drawn, so the statement holds for any estimate
**[elementary]**. In the harness the option `holdout` (a share of the data) does this for
the Jacobian box, the largest slope and the extreme-value estimate. The local disturbance
bound has no such fix: re-estimating $w$ on far pairs gives back the global $w$ it was meant
to avoid. A statement for it would need pairs matched inside fixed regions; with 20,000
points on the course a region of one cell and a quarter input step holds about one such
pair, so the numbers would be empty (not pursued).

The PAC arguments of Jin et al. (2020, Prop. 3; 2022, Sec. IV-C) apply a result for
*independent* samples; with all pairs of one data set the pairs are not independent, the
same gap as in the TAC estimate. See the literature errata.

## The cell-local variant (new, unproven)

On the vehicle maze the TAC estimate gives Jacobian ranges *narrower* than the true ones
(15-80 % of their width) and a disturbance bound about 30 times the true one, because its
second step compares pairs spread over the whole domain, where the curvature the narrow
Jacobian bounds miss adds up. A model that only compares each cell with the data inside it
needs the bounds only for near pairs. Two pieces, both new and unproven:

- {func}`~ddma.methods.bound_estimators.local_disturbance`: $w$ from pairs at most one cell (and
  one input step) apart;
- the harness model `CellConeModel` (`ddma.methods.bound_estimators_recipe`): successor box of
  a cell = intersection of the cones $r_k \pm 2w + [\underline J, \overline J](x - x_k)$
  of the grid data $x_k$ inside the cell only (thesis eqs. (3.10)-(3.11) restricted to the
  cell, without the growth across the grid).

## Comparison

Registered in the harness as `ddma.symbolic.bounded_derivatives.estimated.<estimator>.reach`
(estimators `jacobian_box`, `max_slope`, `evt`, `cells`, `local_w.cells`); same i.i.d. data,
grid, input points and grid data as `ddma.symbolic.bounded_derivatives.estimated.reach`.
The set-membership and Lipschitz estimators get the entry's disturbance bound as prior
knowledge (their sources assume a known noise bound); the TAC estimate does not.

Small course (`vehicle_reach_course`, full preset: 25 x 25 x 21 cells, 25 inputs, 20,000
i.i.d. transitions for the estimates, seed 0; 2026-12-08). Winning share of the free test
points; true disturbance effect (0.003, 0, 0); cells 0.12 x 0.12 x 0.19.

| bounds | w | mean successor radius | won | start won | violations |
|---|---|---|---|---|---|
| model-based reference (`ddma.symbolic.flow_bound`) | | | 90.9 % | yes | 0 |
| true Jacobian bounds | (0.003, 0, 0) | 0.10, 0.10, 0.10 | 23.4 % | no | 0 |
| TAC estimate | estimated | 0.23, 0.17, 0.20 | 1.7 % | no | 0 |
| Jacobian box (least summed width), true noise bound | (0.003, 0, 0) | 0.06, 0.07, 0.09 | 95.0 % | yes | **19 %: refuted** |
| largest slope (Lipschitz) | (0.003, 0, 0) | 0.23, 0.22, 0.14 | 1.6 % | no | 0 |
| extreme value (Lipschitz) | (0.003, 0, 0) | 0.24, 0.23, 0.18 | 1.6 % | no | 0 |
| TAC estimate, cell-local model | (0.111, 0.063, 0.053) | 0.30, 0.21, 0.21 | 1.6 % | no | 0 |
| TAC Jacobian bounds, local $w$, cell-local model (new) | (0.014, 0.006, 0.021) | 0.11, 0.09, 0.14 | **23.9 %** | no | 0 |

Each run takes about 70 s here (4 cores). The local $w$ closes the gap to the run with the
true Jacobian bounds, with no prior knowledge. It needs enough near pairs: 20,000 points
give about 1,000 pairs within one cell and a quarter input step on the course, but only
about 25 on the Kazemi maze (whose state box is 11 times larger), where $w$ then depends
strongly on the radius; the maze run is still to do.

## Known issues

- The maximum-likelihood fit of the three-parameter reverse Weibull law is irregular (the
  likelihood is unbounded at the largest maximum for shape below 1): on the vehicle data
  the plain fit runs off to locations of $10^5$-$10^7$. ddma starts the fit above the
  largest maximum and falls back to the largest observed slope when the location is
  further than ten spreads above it (`fit_ok` in the result).
- Lipschitz constants turn into a Jacobian box $\pm L_i$ in every entry: sound, but it
  forgets the sign and the sparsity of the Jacobian, so it is much wider than the box
  estimates.
- Jin, Khajenejad and Yong (2020, Prop. 3; 2022, Sec. IV-C) quote a PAC result for
  independent samples, but apply it to maxima or constraints over all pairs of one data
  set, which share points; the confidence they state does not follow (suspected,
  literature errata 47-48). ddma's scenario statements use a disjoint matching instead.
- The Jacobian box of least summed width consistent with the data (*true* noise bound) is
  narrower (in summed width) than the true Jacobian box: long pairs only see averages of the Jacobian along
  the segment. On the course its abstraction claims more than the model-based reference
  and is refuted by the harness (literature errata 48).

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the estimates reported in the sources' own examples (Jin et al. 2020, 2022; Wood and Zhang 1996; Weng et al. 2018; Calliess et al. 2020; Milanese and Novara 2004); no script regenerates them yet.
