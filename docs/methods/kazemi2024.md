# Scenario growth bounds (Kazemi, Majumdar, Salamati, Soudjani, Wooding 2024)

**Source:** `kazemi2024datadriven` (Nonlinear Analysis: Hybrid Systems 52, 2024, 101467),
read in the arXiv version 2206.08069 (16 June 2022) on 2026-12-07; the journal version could
not be opened from here, so equation and theorem numbers are those of the preprint. Built on
the scenario results of `mohajerinesfahani2015performance` and `campi2008exact`, growth-bound
abstractions and feedback refinement relations `reissig2017feedback`, and Lipschitz
estimation by extreme value theory `wood1996estimation`, `weng2018evaluating`.
**Code:** {mod}`ddma.methods.scenario_growth`; reproduction `reproductions/nahs2024_kazemi.py`
(roadmap M2.3). This page covers Sec. IV (fixed grid, Alg. 1 and Alg. 2); the abstraction
refinement of Sec. V is not implemented yet.

## Status

- MATLAB: planned (full parity, later stage); only `ddma.scenario_confidence` exists in MATLAB.
- Comparison: registered (`ddma.symbolic.scenario_growth.reach`).

## System class

A continuous-time system with unknown vector field and additive disturbance,

$$\dot x(t) = f(x(t), u(t)) + w(t), \qquad w(t) \in W = [-\bar w, \bar w],$$

$x \in X \subset \mathbb{R}^{n_x}$, $f(\cdot, u)$ locally Lipschitz, inputs **and disturbances**
piecewise constant over the sampling period $\tau$ (paper Sec. II-A, Eq. (1)).
$\phi(x, u, w)$ is the state at time $\tau$ from $x$ under constant $u$ and $w$ (the paper writes
$\varphi$); $\phi(x, u, 0)$ is the *nominal* successor. Data are triples $(x_k, u, x_k')$ with
$x_k' = \phi(x_k, u, w_k)$ (paper Assumption 1); Sec. IV also needs the nominal successor of
each cell centre.

## Assumptions

- **Lipschitz constant of the sampled flow** in $(x, w)$ and the infinity norm (paper
  Eq. (15)): $\|\phi(x, u, w) - \phi(x', u, w')\|_\infty \le L_\phi \|(x, w) - (x', w')\|_\infty$
  on each cell. The paper *estimates* $L_\phi$ by extreme value theory (Sec. IV-C, Alg. 2:
  maxima of slope samples, a reverse Weibull fit, its location parameter;
  {func}`~ddma.methods.scenario_growth.estimate_flow_lipschitz`). An estimate has no formal bound, so
  ddma records it as an {class}`~ddma.core.Assumption` with `certified=False`, and the
  guarantee is then conditional (no overall confidence number). This is the point of the
  comparison "estimate a few bounds versus a probabilistic guarantee end to end" that ddma
  plans: here the probabilistic guarantee itself rests on an estimated bound.
- **Sampling law:** for each cell $X_q$ and input $u$, the pairs $(x_k, w_k)$ are i.i.d.
  uniform on $D = X_q \times W$ (paper Sec. IV-B). The disturbance must therefore be drawn
  by the experimenter, or be known to be uniform and independent; this is stronger than the
  bounded disturbance of {doc}`ajeleye2023`.
- **Disturbance bound** $w \in [-\bar w, \bar w]$, constant over each period.

## Abstraction and relation

Uniform grid of cells $X_q$ with centre $x_q$ and half-widths $r$ (ddma: the cells of
{class}`~ddma.RectangularPartition`), finite input set. A *growth bound* (paper
Def. IV.1, Eq. (7)) is $\kappa$ with

$$|\phi(x, u, w) - \phi(x_q, u, 0)| \le \kappa(|x - x_q|) \qquad \forall x \in X_q,\ w \in W,$$

parametrised as $\kappa(s) = \Theta s + \vartheta$ with $\Theta \in \mathbb{R}^{n_x \times n_x}$,
$\vartheta \in \mathbb{R}^{n_x}$ (paper Eq. (10); the paper writes $\theta_1, \theta_2$), one
pair per cell and input. The abstraction has a transition from $q$ to every cell met by the box
$\phi(x_q, u, 0) \oplus [-\lambda, \lambda]$ (paper Alg. 1, lines 13-15); a pair whose box leaves
$X$ is disabled (as in {doc}`ajeleye2023`). With $\kappa$ a growth bound, every successor of the
cell lies in the box with $\lambda = \kappa(r)$, so $R = \{(x, q) : x \in X_q\}$ is a feedback
refinement relation in the sense of `reissig2017feedback`, Def. V.2 **[elementary]**: an input
enabled at $q$ is an input of the concrete system at every $x \in X_q$, and every successor
$x' = \phi(x, u, w)$ of such an $x$ lies in the box inside $X$, so the cell $q'$ with
$x' \in X_{q'}$ meets the box and is a successor of $q$. (Thm. VIII.4 there is not applied
directly: it assumes a growth bound on the whole state set, time-varying disturbances and
overflow symbols; disabled pairs replace the overflow symbols here.)

**Robust and scenario programs.** For fixed $(q, u)$ let

$$g(\theta, d) = \max_i \big( |\phi_i(x, u, w) - \phi_i(x_q, u, 0)| - (\Theta |x - x_q|)_i - \vartheta_i \big), \qquad d = (x, w) \in D.$$

The robust program (paper Eq. (11)) minimises $\mathbf 1^\top \theta$ over $\theta \in T$
subject to $g(\theta, d) \le 0$ for all $d \in D$; any feasible $\theta$ is a growth bound. The
scenario program $\mathrm{SCP}_\gamma$ (paper Eq. (12)) keeps $N$ sampled constraints, each
tightened by a margin $\gamma \ge 0$:

$$|x_k' - x_{\mathrm{nom}}'| + \gamma \le \Theta |x_k - x_q| + \vartheta, \qquad k = 1, \dots, N,
\qquad x'_{\mathrm{nom}} = \phi(x_q, u, 0).$$

(The preprint prints $+\theta_2$ inside "$\le 0$"; the sign of its Eq. (14), used here, is the
one consistent with the robust program; see Known issues.) The program is a linear program; row
$i$ of $(\Theta, \vartheta)$ appears only in row $i$ of the constraints and of the objective, so
ddma solves it as $n_x$ linear programs with $n_x + 1$ variables each **[elementary]**; the
optimum is the same as for the joint program.

**Main results** (paper Thm. 1, Thm. 3, Cor. 1). Thm. 1 combines three results of
`mohajerinesfahani2015performance`: Thm. 2.2 there (from `campi2008exact`, Thm. 1: with
$N \ge N(\zeta, \beta)$ samples the scenario solution violates the constraint with probability
at most $\zeta$, with confidence $1 - \beta$), Lemma 3.2 (a point that violates with
probability at most $\zeta$ violates by at most $h(\zeta)$ everywhere, $h$ a uniform level-set
bound, Def. 3.1) and Prop. 3.8 ($h(\zeta) = L_d\, \pi^{-1}(\zeta)$ when $d \mapsto g(\theta, d)$
is $L_d$-Lipschitz uniformly in $\theta \in T$ and $P(B_\rho(d)) \ge \pi(\rho)$ for all $d$,
$B_\rho$ the open ball, $\pi$ strictly increasing). Standing hypotheses there: $T$ compact and
convex; $g$ measurable, convex in $\theta$, bounded in $d$; every scenario program feasible
with a unique optimiser (`mohajerinesfahani2015performance`, Assumption 2.1;
`campi2008exact`, Thm. 1 and Sec. 2.1, item 5, where a minimum-norm tie-break rule may select the optimiser). In Sec. IV,
$T$ is the box $[0, \bar\theta]$ (compact, convex) and $g$ is continuous in $d$ on the compact
$D$. The source paper does not tighten constraints by a margin; applied to
$g + \gamma$ with $\gamma = h(\zeta)$ (the level-set bound is unchanged by a constant shift), the
three give: the optimiser of $\mathrm{SCP}_\gamma$ is feasible for the robust program with
confidence $1 - \beta$. Here

$$N(\zeta, \beta) = \min\Big\{ N : \sum_{i=0}^{q-1} \binom{N}{i} \zeta^i (1 - \zeta)^{N - i} \le \beta \Big\}
\qquad \text{(paper Eq. (6))},$$

$q$ (ddma: $n_\theta$) the number of decision variables, and the paper's $\varepsilon$ is ddma's violation level
$\zeta$ (Concepts page). Thm. 3 instantiates it with the uniform law on $D$ and
$\gamma = 4 L_\phi \big(\zeta \prod_i \eta_x(i) \prod_i \bar w(i)\big)^{1/(2n)}$ (paper Eq. (13)),
from $L_d = 2 L_\phi$ and the corner-ball probability $(\rho/2)^{2n} / \prod \eta_x(i) \prod
\bar w(i)$; Remark 4 drops disturbance components that are zero (the sample space has dimension
$n_x$ plus the number of non-zero $\bar w_i$). Cor. 1: with confidence $1 - \beta$ split over the
$|Q|\,|P|$ pairs (Alg. 1, line 4), all growth bounds hold at once (union bound), so the
abstraction is related to the sampled system with confidence $1 - \beta$.

### ddma's variants

| | `kind="paper"` | `kind="corrected"` (default) |
|---|---|---|
| decision set $T$ | $0 \le \theta \le \bar\theta$ | $0 \le \theta \le \bar\theta$ and row sums of $\Theta \le s$ (default $s = 0$) |
| Lipschitz constant of $g$ in $d$ | $L_d = 2 L_\phi$ (paper) | $L_d = L_\phi + s$ |
| ball radius $\pi^{-1}(\zeta)$ | closed form $2(\zeta \prod a_i)^{1/m}$, refused when invalid | exact inverse of $\prod_i \min(1, \rho / 2a_i)$ |
| decision variables $n_\theta$ | $n_x^2 + n_x$ | $n_x^2 + n_x$, or $n_x$ when $s = 0$ |
| failure bound of one pair | $B(N, \zeta, n_\theta)$, the sum in Eq. (6) | $\min\{B(N, \zeta, n_\theta),\ n_x B(N, \zeta, n_{\text{row}})\}$, $n_{\text{row}} = 1$ when $s = 0$, else $n_x + 1$ (`R-0028`) |
| reach radius $\lambda$ | $\kappa(r) + \gamma$ (Alg. 1, line 14) | $\kappa(r)$ |
| status | published, with a note | **new, reviewed** (`R-0028`) |

Both take $a$ = the half-widths of $X_q$ and the non-zero $\bar w_i$ ($m$ of them: the
sample-space dimension), and split $\beta$ over the pairs. ddma runs the **corrected** variant by default, not the paper's formulas. Its guarantee is
ddma's own result `R-0028` of the [theory register](../theory/index.md): **new, reviewed** (a
full written proof, checked by an independent review on 7 Dec 2026; not published, so the proof
is kept in private notes and the code label stays `new_unproven`, as for every new result). The
proof covers $s = 0$ (the default) in full, and $s > 0$ when every cell half-width is below 1
(the optimiser is then unique, with $\Theta = 0$); for $s > 0$ with larger cells it needs a
unique optimiser or the minimum-norm rule of `campi2008exact`, which the code does not
enforce (open). On a fixed grid $s > 0$ never gives a smaller reach box than $s = 0$.
*Outline of the derivation:* for $d, d' \in D$ and
$\theta \in T$, each term of the max changes by at most
$|\phi_i(d) - \phi_i(d')| + \sum_j \Theta_{ij} \big||x_j - x_{q,j}| - |x'_j - x_{q,j}|\big|
\le (L_\phi + s)\|d - d'\|_\infty$, so $L_d = L_\phi + s$ uniformly on $T$. For the uniform law
on a box with half-widths $a_i > 0$, an infinity-norm ball of radius $\rho$ centred at a corner
has the smallest probability, $\prod_i \min(1, \rho / 2a_i)$, which is therefore a lower
bound $\pi$ for all $\rho$ and equals the paper's for $\rho \le 2 \min_i a_i$ (beyond that the
paper's closed form exceeds the true probability). This $\pi$ is strictly increasing on
$[0, 2 \max_i a_i]$ and equal to 1 after; for $\zeta < 1$ the strictly increasing minorants
$\pi_\lambda(\rho) = \pi(\rho)\,(\lambda + (1 - \lambda)\rho/(1 + \rho))$ satisfy Prop. 3.8 and
$\pi_\lambda^{-1}(\zeta) \to \pi^{-1}(\zeta)$ as $\lambda \to 1$, so Lemma 3.2 gives
$\sup_d g \le L_d \pi^{-1}(\zeta) - \gamma = 0$ in the limit. Thm. 1
then makes $\kappa$ a growth bound, so $\lambda = \kappa(r)$ suffices; adding $\gamma$ again is
sound but conservative. With $s = 0$, $\Theta = 0$ is fixed, the program has $n_x$ variables
and returns the smallest constant bound $\vartheta_i = \max_k |x_k' - x'_{\mathrm{nom}}|_i +
\gamma = \kappa_i(r)$, which is exactly what Alg. 1 uses; the general $\Theta$ only matters for
the refinement of Sec. V. The scenario program is always feasible here ($\vartheta$ can absorb
every constraint for $\bar\theta$ large). Uniqueness of the optimiser holds for $s = 0$
($\vartheta_i$ is a maximum). For $s > 0$ with a cell half-width of 1 or more, and for the paper's variant, the linear
program can have several optima and ddma takes the one HiGHS returns; that is not one of the tie-break
rules of the sources (minimum norm in `campi2008exact`, a strictly convex second stage in
`mohajerinesfahani2015performance`, Sec. 3.3), so for those settings the confidence also
rests on this gap (open).

**Centred grids cut to $X$ (final pass FP-5).** On the harness's centred grid
({class}`ddma.ClippedGrid`) the cells on the faces of $X$ are cut to $X$: their samples are
drawn uniformly on the cut cell (inside $X$), and their margin $\gamma$ and reach radius
$\kappa(r)$ use the cut cell's half-widths $r$ and centre. The source builds its grid from
"uniformly sized rectangular partitioning" (Sec. II), but Thm. 3 is stated for one
representative point $\hat x$ and its box $\Omega_{\eta_x}(\hat x)$ (sample space
$D = \Omega_{\eta_x}(\hat x) \times W$, margin (13) in that box's radii), and Alg. 1 splits the
confidence evenly over the pairs; so applying Thm. 3 (and ddma's corrected margin, R-0028)
to each cell with its own centre and radii covers cells of different sizes **[elementary]**. The abstraction's attribute `gamma` is the margin
of a whole lattice cell, the largest one. With `kind="paper"` the closed-form margin can be
refused on a cut cell (its ball would exceed the cell's smallest width); the default
`"corrected"` has no such limit.

## Guarantee type

**Probabilistic** over the draw of the samples: the abstraction is related to the sampled
system by $R$ with confidence $1 - \beta$ (a scenario guarantee on the whole state set, not a
PAC guarantee that may fail on a small set; paper Sec. I and Sec. VI-D), **conditional** on the
Lipschitz constant and the sampling law. ddma's guarantee: claim
{class}`~ddma.core.RelationHolds` (feedback refinement), `confidence` $= 1 - \beta$, assumptions
`flow_lipschitz_joint`, `disturbance_bounds`, `uniform_iid_samples`. With an estimated
$L_\phi$, {meth}`~ddma.core.Guarantee.overall_confidence` returns no number. Unlike
{doc}`ajeleye2023` (deterministic given Lipschitz constants), the number of samples here
changes the confidence, not only the conservatism.

The draw the confidence rests on is recorded as the abstraction's `sampling` (scheme
`per_cell`: $N$ i.i.d. points uniform on each cell, drawn again for every input point, $w$
i.i.d. uniform on $W$; see the [data guide](../guides/data.md)) and in the record's method
parameters; `keep_draws=True` keeps the drawn transitions.

## Complexity

The paper states none. Derived here (new, elementary counting): per (cell, input) pair $N$
simulations plus one nominal one and $n_x$ linear programs with $N$ constraints and $n_x + 1$
variables (one variable when $s = 0$, then a maximum over the samples). $N$ is the least
number whose failure bound (table above) is at most $\beta / (|Q|\,|P|)$, so it grows only
logarithmically with the number of pairs. On the DC-DC grid with $\zeta = \beta = 0.01$: paper
variant $N = 2{,}784$ ($n_\theta = 6$); corrected variant $N = 1{,}651$ for $s = 0$ (row by row;
Eq. (6) with $n_\theta = 2$ would give $1{,}880$) and $2{,}209$ for $s > 0$. Overall $O(|Q|\,|P|\,N)$ simulations. Alg. 2 costs $2nm$ simulations per
input plus one reverse Weibull fit.

## Findings when checking the source (known issues)

Two of the findings are **major**: finding 1 (the sample sizes reported in the paper are too
small for the stated confidence) and finding 4 (the proof of the paper's Thm. 3, hence Cor. 1,
does not hold as written, so the paper's margin is not justified). ddma's default avoids both.

Checked with `reproductions/nahs2024_kazemi.py`. Logged in the project's literature errata.

1. **(Major.) Figs. 11 and 12 reproduced exactly, but with $q = n_x$ or $2 n_x$ instead of the number
   of decision variables.** With $q = 3$ (no disturbance) and $q = 6 = 2n_x$ (disturbance;
   the sample-space dimension of Thm. 3, although by Remark 4 it is 4 for
   $\bar w = (0.01, 0, 0)$; Sec. VI-E says the sample complexity grows "as the dimension of the
   sample space becomes larger"), $\beta$ not split over the pairs, Eq. (6)
   gives $N = 838, 628, 531, 471, 427$ and $1307, 1049, 926, 848, 790$ against $\beta$, and
   $838, 418, 165, 81, 39$ and $1307, 652, 259, 127, 62$ against $\zeta$, matching the plots.
   Thm. 1 needs $q$ = number of decision variables, $n_x^2 + n_x = 12$, so the paper's own
   choice gives $N = 2{,}144$ at $\zeta = \beta = 0.01$, and $4{,}328$ once $\beta$ is split over
   the $88{,}500 \times 24$ pairs as Alg. 1 says. The sample sizes in the paper are therefore too
   small for the stated confidence (the dimension of the uncertainty plays no role in the
   scenario bound).
2. **Fig. 13 (no disturbance) reproduced** with $\eta_x = 0.025$ in every coordinate (inferred:
   $\gamma = 0.0315$ and $0.0854$ at $\zeta = 0.01, 0.2$; read off $0.031$, $0.085$). The curve with
   disturbance has the exponent $1/6$ of Eq. (13) (its ratio between $\zeta = 0.2$ and $0.01$ is
   $20^{1/6}$), but with $\bar w = (0.01, 0, 0)$ the product $\prod \bar w(i)$ in Eq. (13) is zero,
   and Remark 4 would give the exponent $1/4$; the values used are not identified.
3. **Table column $N$:** the DC-DC values 1,807 and 2,285 are Eq. (6) with $q = 2$ and $q = 4$
   ($n_x$ and $2n_x$, although $\bar w_2 = 0$, against Remark 4) and $\beta$ divided by the
   40,000 cells only (the 2 inputs not counted, against Alg. 1). The power system with a fixed
   grid (3,290) is close to $q = 2n_x = 6$ with $\beta$ split over all pairs (3,262) but not
   equal. Path planning and the power refinement use the Sec. V method, so Eq. (6) is not
   expected to give their $N$.
4. **(Major.) The Lipschitz constant in the proof of Thm. 3.** The proof bounds $\|\theta_1\|$ by
   $L_\phi$ to get $L_d = 2 L_\phi$, but $T = [0, \bar\theta]$ with $\bar\theta$ "sufficiently
   large" does not enforce it, and Remark 2 itself offers $\theta_1 = L_\phi \mathbf 1_{n \times
   n}$, whose norm is $n L_\phi$. Prop. 3.8 needs the constant uniformly on $T$. The corrected
   variant bounds the row sums and uses $L_\phi + s$.
5. **Sign in Eq. (12):** $+\theta_2(\hat x, \hat u)$ should be $-\theta_2$ (as in Eq. (14) and
   the robust program (11)); with $+$ the offset could only hurt.
6. **$\gamma$ added twice:** Alg. 1, line 14 sets $\lambda = \kappa(\eta_x) + \gamma$, although
   the margin is already in the constraints of (12) and Thm. 1 makes $\kappa$ itself a growth
   bound. Sound but conservative. On a DC-DC patch ($\eta_x = 0.005$, $\zeta = \beta = 0.01$,
   $\bar w = 0$) the reach radius is at most $5.63 \cdot 10^{-3}$ with the paper's variant and
   $3.33 \cdot 10^{-3}$ with the corrected one; the exact radius of this linear system is
   $2.57 \cdot 10^{-3}$ (cell half-width $2.5 \cdot 10^{-3}$).
7. **The DC-DC Lipschitz constant 0.9935 is not the one of Eq. (15).** It equals the largest
   spectral norm of $e^{A_p \tau}$ over the two modes ($0.99345$, with $\tau = 0.5$ as in SCOTS),
   a constant in $x$ alone and in the Euclidean norm. Eq. (15) asks for $(x, w)$ and the infinity
   norm: $\max_p \|[e^{A_p\tau}\ G_p]\|_\infty = 1.53$; on the domain of the check
   ($\bar w_2 = 0$) the true constant of mode 2 is 1.52 and Alg. 2 estimates 1.51, below it, an
   example of why an estimate is not certified. With the disturbance the margin used is about
   1.5 times too small; even without it the infinity-norm constant in $x$ is
   $\max_p \|e^{A_p\tau}\|_\infty = 1.03 > 0.9935$ (inference from one number).
8. **$\eta_x$ is used two ways:** as the radius of $\Omega_{\eta_x}(\hat x)$ in Sec. II and
   Eq. (13), but the cell counts (DC-DC: 40,000 cells of side 0.005) take it as the grid spacing
   of SCOTS. ddma samples on the cell itself and uses its half-widths in $\gamma$.
9. **Closed-form ball probability:** $h(\varepsilon) = (\varepsilon/2)^{2n} / \prod \eta_x(i) \prod
   \bar w(i)$ is a valid lower bound only while the radius is below the smallest width of $D$;
   ddma's paper variant refuses other cases, the corrected one uses the exact corner formula.
10. **The objective of program (12) depends on the units of the state.** When every cell
   half-width is below 1 the optimiser always has $\theta_1 = 0$ (raising an entry of $\theta_1$
   by $t$ costs $t$ and saves less than $t$ in $\theta_2$); with larger numbers it can be
   non-zero.

Not reproduced: Tables I-III runtimes and winning domains, Figs. 1-10 (closed loops, SCOTS),
the abstraction refinement of Sec. V and the PAC comparison of Table IV.

## Open

- Sec. V (abstraction refinement with pairwise samples, margin of paper Eq. (19)).
- MATLAB parity (planned, full parity at a later stage). The method is registered in the
  comparison harness (`ddma.symbolic.scenario_growth.reach`, see Status above).
- For $s > 0$ with cell half-widths of 1 or more: a tie-break rule (minimum norm) in the solver.
