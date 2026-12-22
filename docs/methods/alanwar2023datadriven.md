# Data-driven reachability with matrix zonotopes (Alanwar et al. 2023)

**Source:** `alanwar2023datadriven` (Alanwar, Koch, Allgöwer and Johansson, "Data-driven
reachability analysis from noisy data", IEEE TAC 68(5), 2023, pp. 3054-3069), read in full
on 2026-12-22: Secs. II-IV-B, Defs. 1-5, Lemma 1, Thms. 1-3, Props. 1-2, Algs. 1-3,
Remarks 3-5, Appendix A-B, Sec. VI-A (eq. (56), Fig. 2(a)). The authors' MATLAB code
(github.com/aalanwar/Data-Driven-Reachability-Analysis, folder `examples-cmz`) was read for
the settings the paper does not print. Theory register: [R-0088](../theory/R-0088.md).
**Code:** {mod}`ddma.methods.matrix_zonotope_reachability`
({func}`~ddma.methods.matrix_zonotope_reachability.consistent_models`,
{func}`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`,
{func}`~ddma.methods.matrix_zonotope_reachability.with_side_information`,
{func}`~ddma.methods.matrix_zonotope_reachability.reachable_sets`,
{class}`~ddma.methods.matrix_zonotope_reachability.MatrixZonotopeOracle`); comparison
recipes {mod}`ddma.methods.matrix_zonotope_reachability_recipe`; core sets from
{class}`ddma.core.MatrixZonotope`, {class}`ddma.core.ConstrainedMatrixZonotope` and
{class}`ddma.core.ConstrainedZonotope` (see the [sets guide](../guides/sets.md)); reproductions
`reproductions/tac2023_alanwar.py` and `reproductions/tac2023_alanwar_authors.py` (the
authors' own data); tests `tests/test_matrix_zonotope_reachability.py`.

Catalogue entry #12 of the abstraction-methods plan, wave 5, roadmap M3.3. This page covers
the linear part of the paper (Secs. II-IV-B, Algs. 1-3) and, in its last two sections,
polynomial systems (Sec. V-A, Alg. 5) and Lipschitz systems (Sec. V-B, Alg. 6, corrected).
Measurement noise (Sec. IV-C, Alg. 4) is not built yet (see Reproduction).

## Status

- MATLAB: planned (full parity, later stage); the authors' own code uses CORA's
  `matZonotope` and `conZonotope`, which a MATLAB port can call directly.
- Comparison: registered (`ddma.matrix_zonotope.lti`, `ddma.matrix_zonotope.lti.safety`,
  `ddma.matrix_zonotope.polynomial.safety`, `ddma.matrix_zonotope.polynomial.mean_value.safety`).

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

## Guarantee

{func}`~ddma.methods.matrix_zonotope_reachability.reachable_sets` returns a
{class}`~ddma.methods.matrix_zonotope_reachability.DataDrivenReach` whose guarantee is a
`ReachSetInclusion`: every $\mathcal{R}_k$ contains the exact reachable set, under the
assumptions that the system is linear (not checked by ddma), that the noise of the data and
of the run lies in $\mathcal{Z}_w$, and, for Alg. 3, that the side information is true.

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

Results: `building_bds01` proved safe with looseness 1.0 (the data are noise-free, so
$\mathcal{M}_\Sigma$ is the true model up to rounding); `thermal_two_zone` safe-set
fraction 0.969 with no violations (1.0 with the model known,
`ddma.interval_reachability.dt_mixed_monotone`); `dc_motor_pola` empty (0.98 with the model
known): the noise bound on the current is 0.09 on a range of 0.6, which leaves the entries of
the current row of $\mathcal{M}_\Sigma$ uncertain by about 0.4 against true values of 0.06 to
0.22. The set is still correct (it contains the true model), only too large to certify a cell.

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

Not yet reproduced (listed in `docs/REPRODUCTION.md`): Fig. 2(b) (N4SID comparison), Fig.
2(c) (reachset conformance), Table II (run times), measurement noise (Sec. IV-C, Fig. 3(a)),
Table III (run times) and the SVEA vehicle experiment (Sec. VI-D, Fig. 5).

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
- The paper's text says 3 trajectories of 10 steps; the data behind the figure are 10
  trajectories of 3 steps (the text has the two numbers swapped). The published version of
  the code uses 0.005 in the side information and 3 steps; the figure uses the printed 0.001
  and 6 steps.

- **Theorem 5 (Lipschitz systems) is false as printed**: the margin of Alg. 6 is too small. See
  the last section and [R-0099](../theory/R-0099.md).

## Deviations from the source

- Constraint compression, the emptiness check and zero side-information entries (above).
- Alg. 1's set $\mathcal{M}_\Sigma$ does not shrink with more data (the sum of the absolute
  rows of $H^\dagger$ stays about constant), so more data would not help on `dc_motor_pola`.
  Alg. 2, whose set does shrink, is not in the harness yet.

## Polynomial systems (Sec. V-A, Alg. 5)

**Code:** {mod}`ddma.methods.matrix_zonotope_nonlinear`, recipes
{mod}`ddma.methods.matrix_zonotope_nonlinear_recipe`; theory [R-0092](../theory/R-0092.md);
tests `tests/test_matrix_zonotope_nonlinear.py`. Read on 2026-12-22: Secs. V-A and VI-B.

The system is $x(k+1) = \Theta_{tr} h(x(k), u(k)) + w(k)$ with unknown coefficients
$\Theta_{tr}$ and a known list $h$ of monomials that includes all those present, for example
every monomial up to a known degree. With $\Omega = [h(x_1, u_1) \dots h(x_T, u_T)]$ of full
row rank:

1. $\mathcal{M}^p_\Sigma = (X_+ - \mathcal{M}_w)\, \Omega^\dagger$ contains $\Theta_{tr}$
   (Lemma 2); the constraints of Alg. 2 and the side information of Alg. 3 carry over
   (Remark 8).
2. $\mathcal{R}_{k+1} = \mathcal{M}^p_\Sigma\, h(\mathrm{int}(\mathcal{R}_k),
   \mathrm{int}(\mathcal{U}_k)) + \mathcal{Z}_w$: interval hulls, then the range of each
   monomial, then the product of Prop. 2 (our reading; Alg. 5 does not say how the product is
   computed). Every $\mathcal{R}_k$ contains the exact reachable
   set (Thm. 4).

The assumption that $h$ misses no monomial is not checked, but the constrained set is empty,
and ddma refuses the data, when no coefficients explain them within the noise bound.

**Mean value form (standard in interval analysis, applied here by ddma, not in the source).**
The box of monomial ranges treats $x$ and
$x^2$ as independent. For grid cells the oracle can also use the mean value form, which keeps
the link and is quadratically tight in the cell size where the slopes cancel (R-0092 item 6).

### Fig. 3(b)

`reproductions/tac2023_alanwar_polynomial.py` uses ddma's random data, and
`reproductions/tac2023_alanwar_polynomial_authors.py` the authors' saved run (`run_poly2.mat`
in their repository, a download).

- On the authors' data the Alg. 5 sets equal theirs to $10^{-11}$ at all three steps.
- Their constrained sets repeat the sign slip F-188. At step 1 ddma gives them back with the
  slip ($10^{-7}$ for Alg. 2, $4 \cdot 10^{-6}$ for Alg. 3); with the right sign the hulls
  differ by $3 \cdot 10^{-5}$ and $6 \cdot 10^{-3}$. With the slip the set of coefficients
  misses $\Theta_{tr}$, so those sets do not carry the guarantee, although they contain the
  exact hull here.
- Their data matrix lists the constant monomial twice (rank 15 with 16 rows), against the rank
  condition of Lemma 2; the sets are unaffected (R-0092).
- Their model-based sets add the noise once, after the last step, instead of at every step. The
  exact reachable set therefore sticks out by about $3 \cdot 10^{-4}$ at step 3
  ($x_1 \le 2.2496$ against $2.2493$).

### Comparison with the bounded-derivative method

The two methods use different prior knowledge: Alg. 5 the list of monomials, the
bounded-derivative method (`makdesi2024datadriven`) ranges of the partial derivatives.

- Fig. 3(b)'s system, the same 140 transitions, true derivative ranges, step 3, width over the
  exact width, median of 20 data draws: Alg. 5 2.06 ($x_1$) and 1.23 ($x_2$), bounded
  derivatives 1.33 and 1.19. The spread over the draws is larger for bounded derivatives
  (1.16-1.55 and 1.07-1.67, against 1.95-2.13 and 1.21-1.25).
- Safety on the shared entries, quick preset, certified fraction of the safe set (no violation
  in any run). Alg. 5 uses 100 transitions; the bounded-derivative method uses the preset's
  data.

| Entry | Alg. 5 | Alg. 5, mean value form | bounded derivatives (transitions) | estimated bounds | map known (`ddma.jacobian_image.safety`) |
|---|---|---|---|---|---|
| `acc2d_l4dc` | 0.905 | 0.905 | 0.895 (2,000) | 0.884 | 0.905 |
| `lotka_volterra_2d` | 0.416 | 0.530 | 0.437 (2,000) | 0.427 | 0.504 |
| `lotka_volterra_2d_euler` | 1.000 | 1.000 | 1.000 (2,000) | 1.000 | 1.000 |
| `lorenz_tac` | 0.558 | 0.564 | 0.410 (500,000) | 0.208 | 0.560 |

Three of these entries are noise-free, so there 100 transitions give the coefficients up to
rounding and the comparison is between ways of bounding a known polynomial. On `lorenz_tac`,
which has noise, the known degree gives a larger certified set from 100 transitions than the
derivative ranges from 500,000 (one data draw, one grid).

## Lipschitz systems (Sec. V-B, Alg. 6)

**Code:** {mod}`ddma.methods.matrix_zonotope_lipschitz`; theory [R-0099](../theory/R-0099.md);
tests `tests/test_matrix_zonotope_lipschitz.py`. Read on 2026-12-22: Secs. V-B, VI-C and VI-D.

The system is $x(k+1) = f(x(k), u(k)) + w(k)$ with $f$ unknown and Lipschitz. At every step the
method fits an affine model $M'$ around the centre of the current set by least squares, adds the
range of its residuals at the data (minus the noise set), and adds a margin $\epsilon_i$ per
output for the points between the data.

**The printed margin $\epsilon_i = L_i \delta / 2$ is too small** ($\delta$: covering radius of the
data). Going from a point to its nearest data point changes $f_i$ by up to $L_i \delta$, not half
of it, and also changes the affine model, which the proof leaves out. For $f(x) = \sin(\pi x) /
\pi$ with data at $-1, 0, 1$ and $\mathcal{R}_0 = [-1, 1]$, Alg. 6 gives $[-0.25, 0.25]$ and the
exact set is $[-0.318, 0.318]$. ddma uses one of two corrected margins (R-0099):

- from the paper's knowledge, $(L_i + \|M'_{z,i}\|_2)\, \delta$ (`margin="lipschitz"`);
- from bounds on the partial derivatives, the change of $f - M'$ along each axis
  (`margin="jacobian"`).

ddma computes an upper bound of $\delta$ on the current set. The estimate of Remark 9 is no upper
bound.

### Fig. 3(c)

`reproductions/tac2023_alanwar_lipschitz.py`: the stirred-tank reactor of Bravo, Alamo and
Camacho (Automatica 42(10), 2006, Sec. 6) with the discretisation of the CORA model that the
authors' code calls, sampling time 0.015 (code; not printed).

- The figure's three sets of Alg. 6 come out, to about 0.001 in $x_1$ and 0.04 in $x_2$, with the
  printed margin and $\delta = 0.016$. This one number is fitted to the figure; the paper does not
  give it. The covering radius of ddma's draw of the same data on $\mathcal{X}_0 \times
  \mathcal{U}$ is about 0.26, so the figure's sets do not follow from Thm. 5, although they
  contain the exact ones.
- With the corrected margin from Lipschitz constants the sets grow so fast that they leave the
  region where the constants hold before step 3.
- As in the paper, the linear method (Alg. 1) misses the exact sets. Alg. 5 with monomials of
  degree 2 contains them here, without a guarantee, since the reactor is not polynomial. The
  authors' inputs take two values per axis, so $u_i^2$ cannot be told apart from $1$ and $u_i$, and
  the data matrix with all monomials of degree 2 lacks the rank that Lemma 2 needs.

### Comparison with the bounded-derivative method

Same 600 transitions, same true derivative ranges, step 3, width over the exact width, median of
10 data draws (one draw for the first row):

| Method | $x_1$ | $x_2$ |
|---|---|---|
| Alg. 6 with the derivative margin, all data | 1.04 | 1.36 |
| Alg. 6 with the derivative margin, data near the current set (`near=0.5`) | 1.01 | 1.10 |
| bounded derivatives (`makdesi2024datadriven`, growth form, 20 x 20 cells) | 1.00 | 1.05 |

Knowing a range for each partial derivative instead of one Lipschitz constant is what makes the
method usable here: the constant mixes the axes, and the affine model already removes most of
the slope.

**Comparison harness:** not registered. The shared entries ask for one-step boxes from every cell
of a grid. Alg. 6 adds the residual range of all its data to every image, so for a cell it can
only be coarser than bounding $f - M'$ from the nearest data point, which is the bounded-derivative
method applied to $f - M'$. The comparison above is on reachable sets, the task of the source.
