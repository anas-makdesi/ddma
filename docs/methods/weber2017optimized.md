# Optimized state space grids (Weber, Rungger and Reissig 2017)

**Sources:** `weber2017optimized` (IEEE Trans. Autom. Control 62(11), 2017; read in full as
the LaTeX source of arXiv:1711.01637, the accepted version, on 2026-12-09; numbers below
follow the arXiv text, which numbers results per section: Thm. III.5 (abstraction), Thm. IV.1
and Lemma IV.2 (size), Thms. V.1, V.2, V.4 and Lemmas V.3, V.5 (optimisation), eqs. (1)-(26)). The grid abstraction itself is that of
[Reissig et al. 2017](reissig2017.md). **Code:** {mod}`ddma.methods.cell_shape`
({func}`~ddma.methods.cell_shape.predicted_successors`,
{func}`~ddma.methods.cell_shape.predicted_transitions`,
{func}`~ddma.methods.cell_shape.optimal_cell_widths`, {func}`~ddma.methods.cell_shape.cells_for_widths`,
{func}`~ddma.methods.cell_shape.has_unique_optimum`,
{func}`~ddma.methods.cell_shape.unique_optimum_from_growth`); comparison method
`ddma.cell_shape.flow_bound` (task `reach_avoid`, model track); reproduction
`reproductions/tac2017_weber.py`; tests `tests/test_cell_shape.py`.

Catalogue entry #14 of the abstraction-methods plan, wave 4 (partitions and resolution).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.cell_shape.flow_bound`).

## Problem

A growth-bound abstraction on a uniform grid with cell widths
$\eta = (\eta_1, \dots, \eta_n)$ costs memory and time in proportion to its number of
transitions. For a fixed cell volume $\prod_i \eta_i = e^\gamma$ (so a fixed number of
cells), choose the aspect ratio that makes the abstraction smallest.

## Prediction (Thm. IV.1)

For a growth bound $\beta(r, u) = e^{L(u)\tau} r + v(u)$ (eq. (7); $L(u)$ essentially
nonnegative, as Thm. VIII.5 of Reissig et al. gives) and measurement errors $[-z, z]$, the
successor box of a cell meets the cells whose centres lie within
$\eta/2 + z + \beta(\eta/2 + z, u)$ of the successor centre (Thm. III.5, eq. (8)). If that
centre is uniformly distributed over a cell, the expected number of successor cells is

$$
E(\eta) = \prod_{i=1}^n \frac{1}{\eta_i}\Big(p_i + \sum_{j=1}^n A_{ij}\eta_j\Big),
\qquad A = I + e^{L(u)\tau}, \quad p = 2(Az + v(u))
$$

(eqs. (2), (10)); the lemma behind it: for $c$ uniform on an interval of length $\eta$, the
mean number of points of $\eta\mathbb Z$ in $[c - r, c + r]$ is $2r/\eta$. For several growth
bounds (one per input point, or per cell and input), the prediction is the sum
$\widetilde E = \sum_i E_{A^{(i)}, p^{(i)}}$ (eq. (24)). The prediction ignores the overflow
cells (the source assumes $\bar X_2 = X_2$).

## Optimisation (Thms. V.1-V.4)

$$
\min_{\eta > 0} \widetilde E(\eta) \quad\text{subject to}\quad \prod_i \eta_i = e^\gamma
\qquad\text{(eqs. (12), (23))}.
$$

In $x = \log\eta$ the constraint is the plane $V_\gamma = \{x : \sum_i x_i = \gamma\}$ and
$g(x) = E(e^x)$ is convex (Thm. V.1, citing the authors' conference paper for convexity).

- **Thm. V.1** ($n \ge 2$): if $A$ has a positive diagonal and $A$ or
  $\begin{pmatrix} A & p \\ \mathbf 1^\top & 1 \end{pmatrix}$ is irreducible, then $g$ is
  strictly convex along $V_\gamma$ ($g''(x)h^2 > 0$ for $h \in V_0 \setminus \{0\}$) and
  coercive there: $g(x) \ge \mu^n e^{-|\gamma|/(n-1)} e^{\|x\|_\infty/(n-1)}$ (eq. (15)),
  $\mu$ the smallest nonzero entry of $A$ and $p$.
- **Thm. V.2:** for $A$ with a positive diagonal, (12) has a unique minimiser **if and only
  if** one of those two matrices is irreducible. Irreducible here means: for $r \ne s$ a path
  of distinct indices along positive entries (Sec. II), so only off-diagonal entries count.
- **Thm. V.4:** for the sum (24), with $A^{(i)} = I + e^{L^{(i)}\tau}$ and
  $p^{(i)} = 2(A^{(i)}z + v^{(i)})$, if for **some** $i$ the matrix $L^{(i)}$ or
  $\begin{pmatrix} L^{(i)} & z + L^{(i)}z + v^{(i)} \\ \mathbf 1^\top & 1 \end{pmatrix}$
  (eq. (25)) is irreducible, then (23) has a unique solution, and standard methods find it.
  The source's remark that $z > 0$ in every component suffices, whatever the dynamics, is
  about the hypothesis of Thm. V.1 on $(A^{(i)}, p^{(i)})$ (then every $p_i > 0$), not about
  the $L$-form condition (25), which can fail for $z > 0$ (e.g. $L$ diagonal with negative
  entries). ddma checks Thm. V.1's hypothesis on each summand directly, as the proof of
  Thm. V.4 does, and the $L$-form condition when $L$ is given.

## In ddma

- {func}`~ddma.methods.cell_shape.growth_bound_coefficients` reads $(\Phi, v)$ from a growth bound
  with a `matrices(u)` method ({class}`ddma.methods.symbolic.LipschitzGrowthBound`), so the
  coefficients are exactly those of the bound ddma's abstraction uses.
- {func}`~ddma.methods.cell_shape.optimal_cell_widths` minimises $\log\widetilde E(e^x)$ on
  $V_\gamma$, optionally with width bounds (the source's example bounds every width by
  0.17), by projected gradient with Armijo steps. Each $E(e^x)$ is a product of sums of
  exponentials, so log-convex, and a sum of log-convex functions is log-convex
  [elementary], so this is a convex problem. The solver is ddma's; the source only says
  standard methods converge.
- {func}`~ddma.methods.cell_shape.cells_for_widths` turns optimal widths into whole cell counts on a
  state box (**new, ddma's rule**; the source picks whole counts without saying how): among
  the $2^n$ floor/ceil choices, the one whose cell count is nearest the target in log scale,
  ties broken by fewer predicted transitions (cell number is never traded for predicted
  transitions, since fewer cells always predict fewer).
- The choice of grid does not touch soundness: every grid gives a feedback refinement
  relation (Reissig et al., Thm. VIII.4), so the abstraction keeps the guarantee of
  {func}`ddma.methods.symbolic.build_abstraction`. ddma's grid abstractions model no measurement
  error; $z$ enters only the prediction.

## Guarantee

None new. The prediction is an expected value under a modelling assumption (uniform
successor centres), a cost heuristic; the abstraction's guarantee is Reissig et al.'s
(feedback refinement, conditional on the growth bound).

## Complexity

The source states none. Derived here: one $E$ costs $O(n^2)$, so each solver iteration
costs $O(|P|\,n^2)$ for $|P|$ growth bounds (plus the matrix exponentials once,
$O(|P|\,n^3)$); rounding costs $2^n$ evaluations of $\widetilde E$. Negligible next to the
abstraction.

## Reproduction (`reproductions/tac2017_weber.py`)

The source's only example (Sec. VI) is the double pendulum on a cart of Graichen, Treuer and
Zeitz (2007) on $118^4 \approx 1.94\cdot 10^8$ cells: naive grid $55.7\cdot10^9$ transitions
(predicted $54.6\cdot10^9$), 206 GB, 2.5 h; optimised grid $(114, 378, 67, 67)$ cells per
axis $30.3\cdot10^9$ (predicted $30.0\cdot10^9$), 134 GB, 73 min. **Not regenerated**: the
pendulum's parameters are in the Graichen et al. paper (not available here) and the run needs
206 GB. The script instead

- A. checks Thm. IV.1 by Monte Carlo (400k samples): within 0.02 % for $n = 1, 2, 4$;
- B. checks Thms. V.1-V.2 numerically (second differences on $V_\gamma$ positive, bound (15)
  holds, a reducible case whose minimiser runs to the width bounds);
- C. recomputes the derived numbers: reductions 45.6 / 51.3 / 35.0 % (printed 46 / 51 /
  35 %), prediction errors $-1.97$ and $-0.99$ % (printed "less than 2 %");
- D. regenerates the claims on a substitute with the same ingredients (nonlinear field,
  disturbance, measurement error): the aircraft of Reissig et al. 2017, Sec. IX-B (same
  authors, same $L(u)$, $w$, $z$ as `reproductions/tac2017_reissig_aircraft.py`). On
  $60^3$ cells: prediction error $-1.48$ % (naive) and $+0.91$ % (optimised $123 \times 20
  \times 87$, 0.9 % fewer cells from whole counts), transitions down **24.5 %** (23.8 % per
  cell); `--full` runs the companion paper's $210^3$ grid;
- E. shows where the prediction fails (see below).

## Comparison

`ddma.cell_shape.flow_bound` is `ddma.symbolic.flow_bound` with the same number of cells and
the optimised aspect ratio, each width within a factor `shape_ratio_bound` (default 2) of the
shared grid's width. Small vehicle course (`vehicle_reach_course`, centred grid, 2026-12-09):

| shared grid | method | transitions | winning share |
|---|---|---|---|
| 24 x 24 x 20 | flow_bound | 5.67e6 | 85.0 % |
| 24 x 24 x 20 | cell_shape (factor 2) | 5.03e6 (-11 %) | 91.0 % |
| 24 x 24 x 20 | cell_shape (factor 4) | 4.67e6 (-18 %) | 0 % |
| 48 x 48 x 40 | flow_bound | 5.31e7 | 97.6 % |
| 48 x 48 x 40 | cell_shape (factor 2) | 4.54e7 (-15 %) | 93.2 % |
| 48 x 48 x 40 | cell_shape (factor 4) | 4.30e7 (-19 %) | 88.0 % |

Fewer transitions do not mean more won states: the vehicle's heading has no growth, so the
optimum makes heading cells thin and position cells wide, and wide position cells lose the
gaps between obstacles. The source's claim that the optimised abstraction made the pendulum
problem solvable is specific to its example.

## Known issues in the source

See also `literature-errata.md` (project files), entries 96-99.

- **Prediction needs spread successor centres** (scope, not an error). Thm. IV.1 assumes the
  successor centre uniform over a cell. On the vehicle (Reissig et al., Sec. IX-A, $w = 0$,
  $40^3$ cells) zero speed maps every cell onto itself, so the closed successor box touches
  all neighbours: 27 successors against the predicted 8; with zero steering 15 against 8.9;
  only with both inputs nonzero 9.0 against 9.0. Total prediction error $-28$ %. For
  dynamics with translations or fixed points on the grid the "less than 2 %" of Sec. VI
  does not carry over.
- **Minor:** in the proof of Thm. V.2, eq. (21) omits the factor $\prod_i 1/x_i$ of $E$; it is
  constant on the feasible set, so the argument stands.
- **Minor:** in the proof of Lemma V.5, eq. (26) reads
  $(L_{ij} \ne 0, t > 0) \Rightarrow \exp(Lt)_{ij} \ge 0$ where
  $(i \ne j, L_{ij} > 0, t > 0) \Rightarrow \exp(Lt)_{ij} > 0$ is needed (and true); and
  "$\exp(Lt)$ arises from $Lt$ by adding nonnegative values" is false for a negative
  diagonal. With the corrected implication the conclusion holds (only the off-diagonal
  positive pattern matters for irreducibility).
- **Minor:** the optimised grid of Sec. VI, $11.4/67 = 0.17015$, exceeds the stated bound
  $\xi_i \le 0.17$, and its cell volume is 0.23 % larger than the naive one (whole counts;
  the source does not say how it rounds).
