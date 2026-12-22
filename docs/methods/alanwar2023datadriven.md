# Data-driven reachability with matrix zonotopes (Alanwar et al. 2023)

**Source:** `alanwar2023datadriven` (Alanwar, Koch, Allgöwer and Johansson, "Data-driven
reachability analysis from noisy data", IEEE TAC 68(5), 2023, pp. 3054-3069), read in full
on 2026-12-22: Secs. II-IV-B, Defs. 1-5, Lemma 1, Thms. 1-3, Props. 1-2, Algs. 1-3,
Remarks 3-5, Appendix A-B, Sec. VI-A (eq. (56), Fig. 2(a)), and Sec. IV-C (Props. 3-4, Alg. 4,
Remark 6, Fig. 3(a)). The authors' MATLAB code
(github.com/aalanwar/Data-Driven-Reachability-Analysis, folder `examples-cmz`) was read for
the settings the paper does not print. Theory register: [R-0088](../theory/R-0088.md),
[R-0093](../theory/R-0093.md) (noisy measurements).
**Code:** {mod}`ddma.methods.matrix_zonotope_reachability`
({func}`~ddma.methods.matrix_zonotope_reachability.consistent_models`,
{func}`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`,
{func}`~ddma.methods.matrix_zonotope_reachability.with_side_information`,
{func}`~ddma.methods.matrix_zonotope_reachability.reachable_sets`,
{class}`~ddma.methods.matrix_zonotope_reachability.MatrixZonotopeOracle`,
{class}`~ddma.methods.matrix_zonotope_reachability.ConstrainedMatrixZonotopeOracle`) and, for
noisy measurements, {mod}`ddma.methods.matrix_zonotope_measurement_noise`; comparison
recipes {mod}`ddma.methods.matrix_zonotope_reachability_recipe`; core sets from
{class}`ddma.core.MatrixZonotope`, {class}`ddma.core.ConstrainedMatrixZonotope` and
{class}`ddma.core.ConstrainedZonotope` (see the [sets guide](../guides/sets.md)); reproductions
`reproductions/tac2023_alanwar.py` and `reproductions/tac2023_alanwar_authors.py` (the
authors' own data), `reproductions/tac2023_alanwar_measurement_noise.py` (Fig. 3(a)); tests
`tests/test_matrix_zonotope_reachability.py`, `tests/test_matrix_zonotope_measurement_noise.py`.

Catalogue entry #12 of the abstraction-methods plan, wave 5, roadmap M3.3. This page covers
the linear part of the paper (Secs. II-IV, Algs. 1-4). Polynomial systems (Sec. V-A, Alg. 5) and Lipschitz nonlinear systems (Sec. V-B,
Alg. 6) are not built yet (see Reproduction).

## Status

- MATLAB: planned (full parity, later stage); the authors' own code uses CORA's
  `matZonotope` and `conZonotope`, which a MATLAB port can call directly.
- Comparison: registered (`ddma.matrix_zonotope.lti`, `ddma.matrix_zonotope.lti.safety`,
  `ddma.matrix_zonotope.lti.constrained.safety`); Props. 3-4 and Alg. 4 are not, because the
  benchmark entries give exact states as data.

## Problem

A linear system $x(k+1) = A_{tr} x(k) + B_{tr} u(k) + w(k)$ with unknown $A_{tr}$,
$B_{tr}$ and process noise $w(k) \in \mathcal{Z}_w$, a known zonotope. Given $T$ recorded
transitions $X_-$, $U_-$, $X_+$ (columns; any number of trajectories), an initial set
$\mathcal{X}_0$ and input sets $\mathcal{U}_k$, compute sets $\mathcal{R}_k$ that contain
every state the true system can reach at step $k$ (Def. 4).

## Method (Algs. 1-3)

1. **Set of models (Lemma 1).** With $H = [X_-; U_-]$ of full row rank and
   $\mathcal{M}_w$ the matrix zonotope of noise matrices (one factor per noise generator and
   data column, eqs. (8)-(10)), every model consistent with the data and the noise bound lies
   in $\mathcal{M}_\Sigma = (X_+ - \mathcal{M}_w) H^\dagger$, a matrix zonotope.
2. **Constrained set of models (Alg. 2).** The noise actually present also satisfies
   $(X_+ - W_-) K = 0$ for a basis $K$ of $\ker H$; these equalities on the noise factors make
   a constrained matrix zonotope $\mathcal{N}_\Sigma \subseteq \mathcal{M}_\Sigma$.
3. **Side information (Alg. 3).** Known bounds $|\bar Q [A\ B] - \bar Y| \le \bar R$ add
   factors and equalities, giving $\mathcal{N}_s$.
4. **Reachable sets.** $\mathcal{R}_{k+1} = \mathcal{M}(\mathcal{R}_k \times \mathcal{U}_k)
   + \mathcal{Z}_w$, with the product enclosed by Prop. 2; an order reduction after each step
   keeps the sets small.

ddma's own choices, all keeping the guarantee (R-0088 steps 5-8): the vectorised constraints
are compressed to their rank by an SVD; data that no noise in $\mathcal{Z}_w$ explains are
refused (a linear program checks that the constrained noise set is not empty), and so are side
information that no model meets and almost rank-deficient data; side
information entries with $\bar R_{ij} = 0$ get no factor; the reduction (Girard's by
default, any registered method) is optional.

## Noisy measurements (Sec. IV-C)

The data are $y(k) = x(k) + v(k)$ with $v(k) \in \mathcal{Z}_v$, so $Y_+ = [A_{tr}\ B_{tr}] [Y_-; U_-]
+ W_- + O$ with $O = V_+ - A_{tr} V_-$.

- **Props. 3 and 4 (with a guarantee).** Given a set $\mathcal{M}_o$ that contains $O$
  (Assumption 1), the model sets of Algs. 1 and 2 with the noise $\mathcal{M}_w +
  \mathcal{M}_o$ contain the true model, and the reachable sets of the state follow as before.
  The paper gives no way to find $\mathcal{M}_o$ without knowing $A_{tr}$, and its example uses
  $A_{tr}$ itself;
  {func}`~ddma.methods.matrix_zonotope_measurement_noise.measurement_error_zonotope` also takes an
  interval or a matrix zonotope that contains it (elementary, R-0093 item 3).
- **Alg. 4 (without a guarantee).** A least-squares model $\tilde M$ plus a set
  $\mathcal{Z}_{AV}$ read from its residuals. It needs no knowledge of $A_{tr}$ and gives much
  smaller sets. They are guaranteed to contain the exact ones if the data show the largest
  mismatch (Remark 6; R-0093 item 4), which neither the paper nor ddma checks. The guarantee object carries this as an assumption that is
  not certified.

## Guarantee

{func}`~ddma.methods.matrix_zonotope_reachability.reachable_sets` returns a
{class}`~ddma.methods.matrix_zonotope_reachability.DataDrivenReach` whose guarantee is a
`ReachSetInclusion`: every $\mathcal{R}_k$ contains the exact reachable set, under the
assumptions that the system is linear (not checked by ddma), that the noise of the data and
of the run lies in $\mathcal{Z}_w$, for Alg. 3 that the side information is true, and for Props. 3
and 4 that $O \in \mathcal{M}_o$ (Assumption 1).

## Comparison harness

- `ddma.matrix_zonotope.lti` (task output_verification, linear discrete-time entries with a
  noise box). It simulates $\max(100, 8(n_x + n_u))$ transitions from $\mathcal{X}_0$ with inputs drawn
  uniformly from $\mathcal{U}$, builds $\mathcal{M}_\Sigma$ (Alg. 1) and propagates the
  sets over the horizon, then reads the output bounds through $C$ and $D$. It uses the model
  access track because it reads $C$, $D$ and simulates; it never reads $A$ or $B$. Default
  without reduction (Girard reduction over 2000 steps blew the bounds up by $10^{11}$ on
  `building_bds01`); applies up to 100 states.
- `ddma.matrix_zonotope.lti.safety` (task invariant_set, data track): $\mathcal{M}_\Sigma$
  from the entry's transitions gives one-step box images (R-0088 step 8), an abstraction on
  the grid and a safety controller.
- `ddma.matrix_zonotope.lti.constrained.safety` (same task): the constrained set
  $\mathcal{N}_\Sigma$ of Alg. 2 from 300 transitions by default. The one-step box (R-0093 item 5)
  is ddma's: it contains the one-step image under every model, and at the points where its linear
  programs are solved it is not larger than the interval hull of the source's Prop. 2 set.

Results: `building_bds01` proved safe with looseness 1.0 (the data are noise-free, so
$\mathcal{M}_\Sigma$ is the true model up to rounding); `thermal_two_zone` safe-set
fraction 0.969 with no violations (1.0 with the model known,
`ddma.interval_reachability.dt_mixed_monotone`); `dc_motor_pola` empty (0.98 with the model
known): the noise bound on the current is 0.09 on a range of 0.6, which leaves the entries of
the current row of $\mathcal{M}_\Sigma$ uncertain by about 0.4 against true values of 0.06 to
0.22. The set is still correct (it contains the true model), only too large to certify a cell.
With Alg. 2's set the same two entries reach the result of the known model:

| entry | Alg. 1 (100 transitions) | Alg. 1 (300) | Alg. 2 (100) | Alg. 2 (300) | model known |
|---|---|---|---|---|---|
| `dc_motor_pola` | 0 | 0 | 0 | 0.982 | 0.982 |
| `thermal_two_zone` | 0.969 | 0.975 | 1.0 | 1.0 | 1.0 |

(safe-set fraction, 20 cells per axis; no violations in simulation). Alg. 1 stays at 0 on
`dc_motor_pola` with 1000 transitions too.

## Reproduction (`reproductions/tac2023_alanwar.py`)

Sec. VI-A, Fig. 2(a): the five-state system of eq. (56) (ddma's zero-order hold of the
printed continuous-time matrices matches eq. (56) to its printed digits), 3 trajectories of
10 steps, noise $\mathcal{Z}_w = \langle 0, 0.005 \cdot \mathbf{1} \rangle$ (one generator, the same
  noise in all five states), order 200 reduction as in the authors' code.

- The true model lies in $\mathcal{M}_\Sigma$, $\mathcal{N}_\Sigma$ and $\mathcal{N}_s$.
- Every set contains the model-based reachable set (checked in 74 directions) at every step;
  Remark 3's ordering holds at every step.
- Step 6 of the model-based set matches the figure ($x_1 \in [0.18, 0.46]$, $x_2 \in [4.12,
  4.54]$ against $[0.18, 0.47]$, $[4.18, 4.55]$ read from the figure).
- **With the authors' own data** (`tac2023_alanwar_authors.py`; the MATLAB workspace of the
  figure is in their repository, not copied here because it has no licence): the model-based
  sets and the Alg. 1 sets agree with the sets the authors computed to rounding ($10^{-13}$)
  at all six steps. Algs. 2-3 differ by a sign slip in their code (Known issues).
- With ddma's own random data the Alg. 1 set depends on the draw: over 20 draws its step-6 width is $x_1$ median
  0.94 (range 0.58-2.15), $x_2$ median 1.72 (1.07-3.72); the figure's set (0.76, 1.37) lies in
  this range (readings; the authors' saved set has widths 0.81 and 1.36). The quick tier runs Algs. 2-3 for two steps; `--full` runs all six (about two
  minutes).

**Fig. 3(a), noisy measurements** (`reproductions/tac2023_alanwar_measurement_noise.py`):
$\mathcal{Z}_v = \langle 0, 0.002 \cdot \mathbf{1} \rangle$, $\mathcal{M}_o = \mathcal{M}_v - A_{tr}
\mathcal{M}_v$, 10 trajectories of 2 steps, order 390 (the last two from the authors' code).

- With the authors' saved data (a download, as above): the model-based and Prop. 3 sets equal
  theirs to $10^{-12}$ at all six steps. The Alg. 4 sets do so once the first step leaves out
  $\mathcal{Z}_v$, as their code does (0.002 apart otherwise). The Prop. 4 sets equal theirs only when the
  sign of their code is repeated (Known issues).
- The true model lies in both model sets, and the exact sets lie in the sets of Props. 3 and 4
  at every step (74 directions).
- Alg. 4 covers the exact sets on the authors' data, as the paper says. Over 200 other draws of
  the same experiment it fails to in 35, by at most 0.12 (finding F-239): the condition of Remark 6
  is not only a formality.

Not yet reproduced (listed in `docs/REPRODUCTION.md`): Fig. 2(b) (N4SID comparison), Fig.
2(c) (reachset conformance), Table II (run times), polynomial systems (Sec. V-A, Fig. 3(b), Table III), Lipschitz systems (Sec. V-B, Fig. 3(c)),
and the SVEA vehicle experiment (Sec. VI-D, Fig. 5).

## Known issues in the source

- **Remark 4** calls the matrix zonotope times zonotope product in Alg. 1 exact. It is an
  enclosure: $\{(1 + \beta)(1 + \xi)\} = [0, 4]$, while the formula gives $[-2, 4]$ (finding
  F-184). The theorems only need the enclosure.
- **Remark 3**'s chain $\bar{\mathcal{R}}^s_k \subseteq \bar{\mathcal{R}}_k \subseteq
  \hat{\mathcal{R}}_k$ is stated without proof. It holds without order reduction and can fail
  with it (R-0088, finding F-189): at low order Alg. 2 can give a larger set than Alg. 1. It
  held in the example of Fig. 2(a) at order 200.
- **Alg. 3, line 11** lets $i$ run to $n_x$ and $j$ to $n_u$; eq. (33) needs $i \le n_s$ and $j \le
  n_x + n_u$ (ddma uses the latter).
- **Sign slip in the authors' code** (not in the paper; ddma finding F-188). Eq. (27) needs
  $X_+ - \mathcal{N}_w$. The code (`examples-cmz/b_linearDT_sideInfo.m`, and the same line in
  `b_polyDT_sideInfo.m`) subtracts the centre but keeps the noise generators $+G^{(i)}$. For
  a matrix zonotope this is harmless, because $\beta_i$ and $-\beta_i$ are both allowed; with the
  constraints of eq. (31), which fix the sign of $\beta$, the generators must be
  $-G^{(i)}$. On the authors' own data the set of models of their code does not contain the
  true $[A_{tr}\ B_{tr}]$ (ddma's does), so the sets $\bar{\mathcal{R}}_k$ and
  $\bar{\mathcal{R}}^s_k$ drawn in Fig. 2(a) do not carry the guarantee of Thms. 2-3. The error is
  small there: those sets still contain the model-based ones, and the corrected hulls
  differ by at most 0.04 (Alg. 2) and 0.06 (Alg. 3) over the six steps. Repeating the slip
  in ddma gives the authors' sets back (0.0008 and 0.0017).
- **The same slip in the measurement-noise code** (finding F-238; not in the paper).
  `examples-cmz/b_linearDT_measnoise.m` builds the constraints of eq. (41) with the negated
  generators but keeps the right-hand side $+Y_+ K$, so the constraints fix $-\beta$ instead of
  $\beta$. On the authors' saved data the resulting set misses the true $[A_{tr}\ B_{tr}]$ (it would need
  factors up to 1.24, where 1 is allowed; the correct set needs 0.88), so the
  sets $\bar{\mathcal{R}}^m_k$ of Fig. 3(a) do not carry the guarantee of Prop. 4. The error is
  small: the correct interval hulls differ from theirs by at most 0.03 over the six steps, and
  theirs still contain the exact sets in the directions tested.
- **Alg. 4, line 7** adds $\mathcal{Z}_v$ to the set in every step; the authors' code leaves it
  out in the first one. ddma follows the paper.
- **Fig. 3(a)**: the text says "the same problem setup" as Fig. 2(a) (3 trajectories of 10 steps);
  the data behind the figure are 10 trajectories of 2 steps.
- **Fig. 2(a)**: the paper's text says 3 trajectories of 10 steps; the data behind the figure are 10
  trajectories of 3 steps (the text has the two numbers swapped). The published version of
  the code uses 0.005 in the side information and 3 steps; the figure uses the printed 0.001
  and 6 steps.

## Deviations from the source

- Constraint compression, the emptiness check and zero side-information entries (above).
- Alg. 1's set $\mathcal{M}_\Sigma$ does not shrink with more data (the sum of the absolute
  rows of $H^\dagger$ stays about constant), so more data do not help on `dc_motor_pola`.
  Alg. 2's set does shrink (Comparison harness).
- The harness entry of Alg. 2 uses ddma's one-step box instead of the hull of Prop. 2 (above).
