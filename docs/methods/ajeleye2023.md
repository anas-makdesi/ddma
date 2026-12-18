# Data-driven growth bounds (Ajeleye, Lavaei, Zamani 2023)

**Source:** `ajeleye2023datadriven` (IEEE Control Systems Letters 7, 2023,
pp. 3453-3458), read at the source on 2026-12-07. Built on growth-bound abstractions and
feedback refinement relations `reissig2017feedback` and optimised grids
`weber2017optimized`. **Code:** {mod}`ddma.methods.growth_bound`; reproduction
`reproductions/lcss2023_ajeleye.py` (roadmap M2.1).

## Status

- MATLAB: ported (see the MATLAB section below).
- Comparison: registered (`ddma.symbolic.growth_bound`, `ddma.symbolic.growth_bound.paper_bias`, `ddma.symbolic.growth_bound.reach`, `ddma.symbolic.growth_bound.reach.optimised_grid`).

## System class

A continuous-time system with unknown vector field and additive bounded disturbance,

$$\dot x(t) = f(x(t), u(t)) + w(t), \qquad w(t) \in W = [-\bar w, \bar w],$$

$x \in X \subset \mathbb{R}^{n_x}$ compact, $u \in U$, $f$ locally Lipschitz (paper Def. 3;
the paper writes $\lambda$, $\Lambda$, $\bar\lambda$ for $w$, $W$, $\bar w$). Inputs are held
constant over the sampling period $\tau$; $\xi(x, u, w)$ is the state at time $\tau$ from $x$
under input $u$ and disturbance signal $w$, and the time-$\tau$ sampled system $T_\tau$ has a
transition $x \to x'$ under $u$ when $x' = \xi(x, u, w)$ for some signal $w$ (paper Def. 4).
Only samples $(x_l, u_l, x_l')$ with $x_l' = \xi(x_l, u_l, w_l)$, $w_l$ unknown, are
available.

## Assumptions

- **Lipschitz constants of the sampled flow** (paper Eq. (7)): for each abstract input $u$,
  $\|\xi(x, u, w_1) - \xi(x', u, w_2)\|_\infty \le L_x \|x - x'\|_\infty
  + L_w \|w_1 - w_2\|_{[0, \tau]}$. The paper assumes correct upper bounds are known
  (Remark 2); in its case study they are *estimated* (Wood and Zhang; Nejati et al.,
  Alg. 2), so in practice the guarantee is conditional on that estimate. ddma records them
  as an {class}`~ddma.core.Assumption` (`flow_lipschitz`; `certified=False` when estimated).
- **Disturbance bound** $w(t) \in [-\bar w, \bar w]$ for all $t$.

## Abstraction and relation

The state set is covered by a uniform grid of cells $X_q$ (centre $\hat x_q$), the inputs by
a finite set. ddma takes $\eta_x$ as the cell *side* (half-widths $r = \eta_x/2$) and uses
the half-open cells of {class}`~ddma.RectangularPartition`. The paper is ambiguous here: its
notation $\Phi_{\bar r}(c) = c \oplus [-\bar r, \bar r]$ makes $\eta_x$ the *half-width*
of the cells $\Phi_{\eta_x}(\hat x)$, which fits Def. 6 and Alg. 1 applying
$\chi(\eta_x)$, while Thm. 2 speaks of "a cell with length $\eta$". A *growth bound*
$\chi$ (paper Def. 5, Eq. (3)) satisfies
$|\xi(x, u, w_1) - \xi(\hat x_q, u, w_2)| \le \chi(|x - \hat x_q|)$ componentwise for all
$x \in X_q$ and all disturbance signals. The abstraction has a transition from $q$ to every
cell met by the box $c \oplus [-\chi(r), \chi(r)]$, $c$ the observed successor of the centre
(paper Def. 6, Alg. 1, there $\chi(\eta_x)$; ddma applies $\chi$ to the half-width $r$, the
same under the half-width reading); a pair whose box leaves $X$ is disabled. Then
$T_\tau \preccurlyeq_R T_a$ with $R = \{(x, q) : x \in X_q\}$, a feedback refinement
relation (paper Thm. 1, from `reissig2017feedback`, Defs. VIII.2, VIII.3, Thm. VIII.4). The
source's construction is not literally Reissig's: Reissig's growth bound holds on the whole
state set and is applied around the *undisturbed* successor of the centre, while here
$\chi$ is local to the cell and the centre's successor is observed under an unknown
disturbance. Inequality (3) with $w_2$ arbitrary still puts every successor of the cell in
$c \oplus [-\chi(r), \chi(r)]$, so the box is sound whenever (3) holds; disabling pairs only
removes admissible inputs, which keeps the relation a feedback refinement relation
([elementary]).

**Centred grids cut to $X$ (final pass FP-5).** The source asks only for cells that cover
$X$ (Sec. II-C: "a partition of $X$ into cells") and states Thm. 2 cell by cell (its data,
sub-cells and bias belong to one cell). On the harness's centred grid
({class}`ddma.ClippedGrid`) the cells on the faces of $X$ are cut to $X$, so their data are
drawn inside $X$ (before, half of a face cell lay outside $X$, where the simulator was
queried anyway); each cell's program, bias (sub-cell size) and reach radius use that cell's
own widths and centre. The relation is the same cell membership on $X$.

The growth bound is parametrised as (paper Eq. (6))

$$\chi_\Theta(s) = \Theta\,(s + \bar w\,\tau), \qquad \Theta \in \mathbb{R}^{n_x \times n_x}_{\ge 0},$$

one $\Theta$ per cell and input ($\Theta$ is the paper's $\vartheta_1$; $\vartheta$ is its
stacked vector), fitted by the scenario program (paper Eq. (13)): with $N$ samples, one in
each sub-cell of size $\hat\eta = \eta_x / N^{1/n_x}$,

$$\min_{0 \le \Theta \le \bar\Theta} \mathbf 1^\top \Theta \mathbf 1 \quad \text{s.t.} \quad
|x_l' - x_{\bar l}'| + \varrho \le \Theta\,(|x_l - x_{\bar l}| + \bar w \tau)
\quad \forall l, \bar l \in \{1, \dots, N\},$$

$$\varrho = 4\,(L_x \hat\eta + L_w \bar w) \qquad \text{(paper Eq. (14))}.$$

The bias $\varrho$ is the paper's own symbol (its $\rho$ is the reach radius of Alg. 1). With
the infinity-norm constants of (7), ddma takes $\|\hat\eta\|_\infty$ and
$\|\bar w\|_\infty$ in $\varrho$ (all components equal); the paper's vector form has no
justification from (7) for components with smaller $\hat\eta_i$ or $\bar w_i$.

**Main claim** (paper Thm. 2): any feasible $\Theta$ gives a growth bound, so the abstraction
is related to $T_\tau$ by $R$ with confidence 1 (no probability involved).

**Grid optimisation** (paper Sec. III-D, Eq. (16), Thm. 3, after `weber2017optimized`):
choose an initial grid $\eta_x$, fit $\Theta^j$ by (13) for every (cell, input) pair
$j = 1, \dots, J$ of it, then pick the cell sides $\eta = e^\alpha$ of the same cell volume
that minimise the expected number of transitions

$$\min_\alpha \sum_{j=1}^J E_j(e^\alpha) \quad\text{s.t.}\quad \sum_{l} \alpha_l = \varsigma
= \ln(\eta_{x,1} \cdots \eta_{x,n}), \qquad
E_j(\eta) = \prod_{i=1}^n \frac{\big[2\Theta^j \bar w \tau + (I + \Theta^j)\eta\big]_i}{\eta_i}.$$

$E_j$ is the count $E$ of Weber et al., eq. (2), with $A = I + \Theta^j$ and
$p = 2\Theta^j \bar w\tau$: the mean number of cells of side $\eta$ met by the reach box
$c \oplus [-\chi(\eta/2), \chi(\eta/2)]$ when $c$ is uniform over a cell. So Eq. (16) fits
ddma's reading of $\eta_x$ as the cell **side** (with half-widths it would have
$p = \Theta^j\bar w\tau$; derived here). The problem is convex in $\alpha$; paper Thm. 3
states a unique optimiser when some $\Theta^j$ is irreducible, with the proof omitted and a
pointer to Weber et al., Thm. V.4. That pointer covers it: $I + \Theta^j$ has a positive
diagonal and is irreducible exactly when $\Theta^j$ is (only off-diagonal entries count), so
Weber et al., Thm. V.1 applies to that summand, and the proof of their Thm. V.4 goes through
unchanged (derived here, since the paper omits the proof). More holds (new, elementary, from
the same theorem): Thm. V.1 also accepts an irreducible bordered matrix
$\begin{pmatrix} A & p \\ \mathbf 1^\top & 1 \end{pmatrix}$, which is irreducible as soon as
$p > 0$; the pairs $l = \bar l$ of (13) force $p = 2\Theta^j \bar w\tau \ge 2\varrho > 0$,
so (16) has a unique optimiser for every output of (13), irreducible or not. ddma reports
this flag (`unique`); the reproduction also counts the pairs that meet Thm. 3's own
condition. The grid does not touch soundness: on any grid the abstraction has the guarantee
above.

In ddma: {func}`~ddma.methods.growth_bound.grid_coefficients` (the $(A, p)$ of each $E_j$),
{func}`~ddma.methods.growth_bound.optimal_grid` (solves (16) with the solver of
{func}`ddma.methods.cell_shape.optimal_cell_widths`, optional width bounds; reports whether Thm. 3's
condition holds) and {func}`~ddma.methods.growth_bound.optimise_grid` (the paper's procedure: fit on
the initial grid, optimise, optionally round to whole cell counts with
{func}`ddma.methods.cell_shape.cells_for_widths`). **ddma's addition (new):** `pairs=m` fits only
$m$ randomly drawn pairs and minimises the scaled sum over them, because each pair costs
$n$ linear programs with $N(N+1)/2$ constraints (about 10 s per pair at $N = 1331$ here, so
the case study's $11 \times 11 \times 7042 \approx 8.5 \cdot 10^5$ initial cells times 49
inputs, about $4.2 \cdot 10^7$ pairs, are out of reach). The matrices are
fitted once, on the initial grid, and held fixed while the widths move, as in the paper;
program (13) on the new grid has other data and another bias, so the predicted count is a
heuristic for cost only.

## Guarantee type

Deterministic (confidence 1), **conditional** on the Lipschitz constants and the disturbance
bound. It is not a scenario or PAC guarantee: the number of samples only changes
conservatism, through $\hat\eta$ in $\varrho$. ddma's guarantee: claim
{class}`~ddma.core.RelationHolds` (feedback refinement) with the two assumptions above.

## Complexity

The paper states none. Derived here (new, elementary counting): per (cell, input) pair, $N$
simulations plus one for the centre, and one linear program. The program splits by rows:
row $i$ of $\Theta$ appears only in row $i$ of the constraints, so it is $n_x$ linear programs
with $n_x$ variables and $N(N+1)/2$ constraints each. Overall
$O(|Q|\,|P|\,N)$ simulations and $|Q|\,|P|\,n_x$ linear programs of size
$n_x \times N^2/2$; the transitions of a pair are at least
$\prod_i \lceil 2\chi_i(r)/\eta_i \rceil$ and at most $\prod_i (\lceil 2\chi_i(r)/\eta_i \rceil + 1)$;
their expected number is what the grid optimisation minimises. In the case study $N = 1331 = 11^3$.

**Solver.** Each row program has only $n_x$ unknowns, so ddma solves it with its own
simplex method for such small programs (`ddma.numerics._small_lp`, C++ kernel or NumPy with identical results; the
primal simplex on the dual program, whose basis is $n_x \times n_x$; textbook method,
`bertsimas1997introduction`, Secs. 3.2-3.4, 4.3), not with a general solver: each step costs
$O(N^2 n_x / 2)$, and a general solver's start-up dominated the run before (HiGHS: 1.8 ms
per program, 14 of 20 s on `vehicle_ct_saoud`). `fit_growth_matrix(..., solver="highs")`
keeps the old route; a row the simplex does not finish goes to HiGHS. In tests both reach
the same optimal value to rounding (relative 8e-15 on 3,673 random programs); where the
optimum is not unique they can return different matrices (Known issues), and the repair step after the solver makes every
constraint hold as evaluated, whichever solver is used.

## Findings when checking the source

Checked with `reproductions/lcss2023_ajeleye.py` on the case-study vehicle (paper Eq. (17),
$\tau = 0.25$, $\bar w = [0.15, 0.15, 0.015]$, $L_x = 1.1697$, $L_w = 1.21$).

1. **Fig. 3 reproduced** with $\|\eta_x\| = 0.5$, which the figure does not state (inferred
   from the curve): $\|\varrho\| = 1.075, 0.960, 0.835, 0.794$ at
   $N = 300, 10^3, 10^4, 4 \cdot 10^4$; the figure shows about 1.08, 0.97, 0.82, 0.79.
2. **Lemma 1 does not hold for the fitted $\Theta$.** The lemma states
   $\|\Theta\| \le L_x$. On one cell of the optimised grid ($N = 512$), the optimum of (13) has
   $\|\Theta\|_\infty = 24.5$ against $L_x = 1.17$. This is forced: the constraints with
   $l = \bar l$ read $\Theta \bar w \tau \ge \varrho \ge 4 L_w \|\bar w\|$, so
   $\|\Theta\|_\infty \ge 4 L_w / \tau = 19.4$ (row of the largest $\bar w_i$; without
   the pairs $l = \bar l$, neighbouring sub-cells still force about 16). The lemma's proof by contradiction does not
   go through (from (10) and (11) it derives $\|\Theta\| \le \tau$, which contradicts
   nothing). The proof of Thm. 2 uses the lemma where it bounds
   $\Theta|x_1 - x_l|$ by $L_x|x_1 - x_l|$, so Thm. 2 as proven does not cover the fitted
   $\Theta$. In the check on the vehicle, inequality (3) still held on 20,000 random pairs
   with extreme constant disturbances (the bound is very conservative there).

   **Counterexample when the samples are not the sub-cell centres.** If each sample is an
   arbitrary point of its sub-cell (as ddma allows; the paper's notation takes the
   representative points, the centres), an optimal solution of (13) can violate (3):
   $\dot x = (3 x_2, -3 x_1) + w$, $\tau = 0.5$, cell $[-0.5, 0.5]^2$, $16 \times 16$
   sub-cells with one random point each, $\bar w = 3 \cdot 10^{-5}\,\mathbf 1$, data
   without disturbance, $L_x = 1.068$, $L_w = 0.642$ (exact) and
   $\varrho = 4(L_x \hat\eta + L_w \|\bar w\|)$ with $\hat\eta$ the sub-cell side. The
   pairs $l = \bar l$ force each row of $\Theta$ to sum to about 17,809, and one optimal
   solution puts it all in the first column; for $x = (0, 0.5)$ against the centre the
   bound in (3) is 0.267 while the true distance of the successors is 0.499, without any
   disturbance. So "any feasible solution of (13) results in a growth bound" (end of the
   proof of Thm. 2) is false for such samples. With the sub-cell centres as samples no
   violation was found (about 2,500 trials), and the reach box of Alg. 1 was never
   violated, so whether Thm. 2 holds as stated remains open; its proof does not. The
   corrected program below gives a growth bound on the same data
   (`tests/test_growth_bound.py`).
3. **Table I is not consistent with Eq. (14) as printed.** Since
   $\Theta \bar w \tau \ge \varrho$, the reach radius is $\chi(r) \ge \varrho$ in every
   coordinate, with the printed vector $\varrho_i = 4(L_x \hat\eta_i + L_w \bar w_i)$
   and $N = 1331$. On the grid $\eta_x^* = [0.0669, 0.0669, 0.1899]$ that is at least 1,058
   transitions per enabled (cell, input) pair if $\eta_x$ is the cell side, while Table I's
   $1.6 \cdot 10^8$ transitions over about $8.6 \cdot 10^5$ cells and 49 inputs (input count
   assumed: $\eta_u = 0.3$ on $[-1, 1]^2$) give about 4 per pair; if $\eta_x$ is the
   half-width, at least 288 against about 31. The implementation behind Table I must differ
   from (13)-(14) (for example in how the bias enters), so ddma does not try to reproduce
   Table I. Neither reading of $\eta_x$ matches the reported controller domain of 927,916
   states either (more than the $8.6 \cdot 10^5$ or $1.1 \cdot 10^5$ cells of $X$). Its row
   for Kazemi et al. ($1.7 \cdot 10^{10}$) is of the order the bound predicts.

4. **The optimised grid of Sec. IV is not reproduced, and with program (13) as printed it
   is decided by the linear-programming solver.** From the initial grid
   $\eta_x = [0.9, 0.9, 0.001]$ the paper reports $\eta_x^* \approx [0.0669, 0.0669, 0.1899]$
   (`reproductions/lcss2023_ajeleye.py`, part 5, 49 inputs, the paper's bias, matrices
   fitted on randomly drawn pairs). Because $\bar w_1 = \bar w_2$, the pairs $l = \bar l$
   of (13) bind only $\Theta_{i1} + \Theta_{i2}$, and the solver (HiGHS) puts the whole
   bias weight (about 30 per row at $N = 1331$, 31 to 42 at $N = 125$) into one of the two
   columns, the same column for every
   pair of a run; which column depends on the data. With $N = 1331$ it chose column 2 in
   all 20 pairs and (16) gives $\eta^* = [0.278, 0.0055, 0.529]$; with $N = 125$ it chose
   column 1 and (16) gives $[0.0045, 0.306, 0.595]$; averaging columns 1 and 2 gives
   $[0.021, 0.021, 1.77]$. The corrected bias behaves the same way. (These numbers are from
   HiGHS. Since ddma's own simplex method replaced it as the default solver (2026-12-10,
   above, under Complexity), the paper-bias run at $N = 125$ gives the same $\eta^*$, while the corrected
   run splits differently: column 2 in 4 of 24 pairs, $\eta^* = [0.0156, 0.0452, 1.15]$,
   against $[0.0058, 0.296, 0.473]$ with HiGHS. The grid of (16) depends on the solver,
   as said under Known issues.) None is near the
   printed grid: the paper has square position cells ($\eta_1 / \eta_2 = 1$), the fitted
   matrices give $\eta_1 / \eta_2 \approx 50$ or $1/68$, and only an artificial average of
   the two columns gives square ones (with $\eta_3 / \eta_1$ of 52 to 84 against the
   paper's 2.84). So the
   matrices behind the paper's (16) were not those of (13) as printed, consistent with
   finding 3. The printed $\eta_x^*$ also has a cell volume 4.9 % larger than the initial
   grid's, while (16) keeps the volume; neither rounding of the printed digits nor whole
   cell counts explains it.
5. **Fig. 4 is not consistent with (13)-(14) either.** On the grid
   $\eta_x = [0.3, 0.3, 0.3]$ the relation $N = (0.3 / \|\hat\eta_x\|)^3$ of the figure
   holds (8 samples at $\hat\eta = 0.15$, about $10^5$ at 0.006). But program (13) gives
   mean reach radii of 5.2 to 7.3 in every coordinate for $\hat\eta$ from 0.06 to 0.15
   (part 6, 20 random pairs each), so the reach box never fits in $X$ and every pair is
   disabled (no transition), while the figure shows about $2.7 \cdot 10^7$ to
   $7.7 \cdot 10^7$ transitions in that range. This holds for every pair, not only the drawn
   ones: with $r_j = 0.15 \ge 4 \bar w_j \tau$, the radius
   $\chi_i = \sum_j \Theta_{ij}(r_j + \bar w_j\tau) \ge 5(\Theta\bar w\tau)_i \ge
   5\varrho_i \ge 20 L_w \|\bar w\|_\infty = 3.63$, more than the half-extent 3.52 of $X$
   in $x_3$, at any sub-cell size and for both biases. Counting the boxes on an unbounded
   grid gives $5.6 \cdot 10^{10}$ to $1.5 \cdot 10^{11}$. The figure's times (700 to 1,400 s for the whole abstraction with
   up to $10^5$ samples per pair) are also out of reach for (13), which has $N(N+1)/2$
   constraints per row and pair (about $5 \cdot 10^9$ at $N = 10^5$). Only the trends can
   be compared: fewer samples as the sub-cells grow holds by construction ($N = k^3$), and
   more transitions as they grow is seen only in the unbounded count.

## ddma's corrected variant (new, reviewed: R-0027)

`bias="corrected"` (the default) avoids Lemma 1. Let $d$ bound $|x - x_l|$ for $x$ in the
sub-cell of $x_l$ ($\hat\eta$ for arbitrary sample points, $\hat\eta/2$ for sub-cell
centres). For $x_1, x_2$ in the cell, with $x_l, x_{\bar l}$ the samples of their sub-cells,
the triangle inequality and (7) give
$|\xi(x_1, u, w_1) - \xi(x_2, u, w_2)| \le |x_l' - x_{\bar l}'| + 2(L_x d + 2 L_w \|\bar w\|)\mathbf 1$,
and $|x_1 - x_2| \ge \max(|x_l - x_{\bar l}| - 2d\,\mathbf 1, 0)$ componentwise. Since
$\Theta \ge 0$, the constraints

$$|x_l' - x_{\bar l}'| + \varrho_c \le \Theta\,(\max(|x_l - x_{\bar l}| - 2d\,\mathbf 1, 0) + \bar w\tau),
\qquad \varrho_c = 2(L_x d + 2 L_w \|\bar w\|_\infty)\,\mathbf 1,$$

for all $l, \bar l$ (including $l = \bar l$) imply $\chi_\Theta$ is a growth bound for pairs of
points of the cell, with no bound on $\Theta$. Taking $x_2 = \hat x_q$ gives (3), hence the
reach box and, directly from the definition (`reissig2017feedback`, Def. V.2), the feedback
refinement relation $R$.

This is result R-0027 of the [theory register](../theory/index.md): it holds for **every**
non-negative $\Theta$ that satisfies the constraints, so optimality is not needed and
every minimiser, whichever the solver returns, gives a sound abstraction. It assumes that
the Lipschitz constants hold on the cell, that solutions exist over a sampling period, and
that the data are exact. The result is ddma's, not from a published source; its written
proof passed an independent review (an automated one, not by a person, 2026-12-07) and is
kept private until published, so the status is *new, reviewed* and guarantees built with it
stay `new_unproven` in code. A solver satisfies the constraints only up
to its tolerance (violations up to about $10^{-10}$ were seen), so ddma repairs each row of
the fitted matrix until the constraints hold as evaluated in floating point (it adds the
largest violation, divided by the smallest row sum of the coefficients, to the row). On the
vehicle cell it gives $\|\Theta\|_\infty = 22.9$ and a reach radius about 6 % smaller than
the paper's bias. The paper's bias is not covered by this argument: it lacks the term
$2d\,\Theta\mathbf 1$.

`bias="paper"` keeps (13)-(14) for reproduction (with $\hat\eta$ the sub-cell side); with
the sub-cell centres as samples its guarantee is labelled *published* with a note that
Thm. 2's proof rests on Lemma 1, and with other sample points (which the source does not
cover, see the counterexample in finding 2) it is labelled *new, unproven*. Default
chosen by the maintainer on 2026-12-07: the corrected bias.

## Known issues

Problems found in the source; each is also logged in the project's literature errata.

- **Major.** Lemma 1 ($\|\vartheta_1\| \le L_x$) does not hold for the matrices program
  (13) produces, and its proof does not establish it; the proof of Thm. 2 uses it, so the
  paper's main guarantee is unproven. With samples that are not the sub-cell centres,
  inequality (3) fails for an optimal solution of (13) (counterexample in finding 2); with
  the centres no violation is known. ddma's default is the corrected program (R-0027).
- Table I is not consistent with Eq. (14) and program (13) as printed (finding 3).
- The meaning of $\eta_x$ (cell side or half-width) is ambiguous; Fig. 3 does not state the
  cell size (ddma infers $\|\eta_x\| = 0.5$, finding 1).
- Eq. (14) is stated componentwise with $\bar w$ as a vector, while the Lipschitz constants
  (7) are in the infinity norm.
- The abstraction is a variant of Reissig et al.'s construction (local growth bound,
  disturbed centre successor); the source cites Reissig et al.'s theorem without the
  adaptation (see "Abstraction and relation").
- The optimised grid of Sec. IV and Fig. 4 are not reproduced with (13)-(14) as printed
  (findings 4 and 5); the optimised grid depends on which minimiser of (13) the solver
  returns, and its printed cell volume differs from the initial grid's by 4.9 %.
- Minor: Eq. (16) and Alg. 1 as printed fit neither reading of $\eta_x$ together: under
  the side reading (which (16) fits) Alg. 1's $\chi(\eta_x)$ would give $A = I + 2\Theta$,
  and under the half-width reading (which Alg. 1 fits) (16) would need
  $p = \Theta\bar w\tau$. Eq. (16) is Weber et al.'s eq. (2) carried over.
- Minor: in Eq. (16) the first term of the bracket, $2\vartheta_1^j\bar\lambda\tau$, is a
  vector without the index $i$ that the product needs (read as its $i$-th entry). Thm. 3's
  proof is omitted; Weber et al., Thm. V.1 and the proof of Thm. V.4 cover it (see
  "Grid optimisation").
- Program (13) need not have a unique minimiser. The constraints of the pairs $l = \bar l$
  bound only a weighted sum of each row of $\vartheta_1$ from below (weights $\bar w \tau$, a
  plain row sum when the disturbance bounds are equal), and when they are the active ones
  any split of that sum that meets the other constraints is optimal. The paper does not say
  which minimiser is used, and the reach radius $\vartheta_1 (r + \bar w \tau)$ depends on
  the split unless $r + \bar w \tau$ has equal components (square cells and equal
  disturbance bounds). So different linear-programming solvers can give different
  abstractions from the same data. For the corrected program each of them is covered by
  R-0027, which holds for every matrix that satisfies the constraints (up to the solver's
  tolerance, which R-0027 does not cover); for the paper's program this is as unproven as
  Thm. 2. Found when porting to MATLAB: HiGHS (Python) and
  GLPK (Octave) return the same optimal values but different matrices on the test data.

## MATLAB

The same method is in MATLAB (`ddma.lipschitz_bounds`, `ddma.subcell_points`,
`ddma.bias_term`, `ddma.fit_growth_matrix`, `ddma.methods.growth_bound`,
`ddma.build_growth_bound_abstraction`, with both bias terms and the corrected one as the
default). The abstraction struct has the fields of `ddma.methods.data_abstraction`, so `ddma.safety` and
`ddma.reach_avoid` take it. `matlab/tests/run_growth_bound_tests.m` checks the sub-cell
points, bias terms, optimal values of the fitted matrices, reach boxes and transitions
against Python on a deterministic simulator (the matrices themselves are compared through
their optimal values, see "Known issues"), and soundness on random disturbances.

## In the comparison harness

Registered as `ddma.symbolic.growth_bound` (corrected bias) and
`ddma.symbolic.growth_bound.paper_bias` for the `invariant_set` task, on the simulator
track: the method queries the sampled system at the sub-cell points and cell centres it
chooses (`view.simulate`; the sub-cell points are random, so the paper-bias method is
labelled *new, unproven* there too), with disturbances drawn by the harness, and needs the flow
bounds $L_x$, $L_w$, $\bar w$ as prior knowledge of the entry. It builds the abstraction
on a uniform grid with the centres of the input grid as abstract inputs, then the maximal
safety controller ({func}`ddma.methods.growth_bound.safety_controller`: the greatest fixed point of
the safety operator, Tabuada 2009, Thm. 6.6, refined through the cells by Reissig et al.
2017, Thm. VI.3; the abstract specification "stay in cells inside the safe set" is
associated with the concrete one [elementary]). Continuous-time entries are compared through
their sampled system (comparison guide).

How the points were drawn is recorded as the abstraction's `sampling` (scheme `designed` for
the sub-cell centres, `stratified` for one uniform point per sub-cell; one set of points per
cell for all inputs, a choice of ddma; see the [data guide](../guides/data.md)) and in the record's method
parameters; `keep_draws=True` keeps the drawn transitions. The record's concrete system has
the entry's input set $U$ (the abstract inputs are points of it), as for every grid record.

For the `reach_avoid` task, `ddma.symbolic.growth_bound.reach` (corrected bias, shared
grid of the reach methods) and `ddma.symbolic.growth_bound.reach.optimised_grid`: the same
method on a grid with the shared grid's cell volume and the aspect ratio of (16), each width
within a factor `shape_ratio_bound` (default 2) of the shared width, with the matrices
fitted on `shape_pairs` (default 64) random pairs of the shared grid (ddma's estimate of the
sum over all pairs) and the same rounding as `ddma.cell_shape.flow_bound`. On
`vehicle_reach_course` (shared grid 12 x 12 x 10 with centres on the bounds, 25 inputs,
2026-12-09) it chose 23 x 7 x 9 cells and predicted fewer transitions, but as on the shared
grid no (cell, input) pair is enabled (mean reach radius 15 to 20 per coordinate, against 32
to 34 on the shared grid; $X$ is 3 x 3 x 4), so both runs win only target cells (2.9 % and 0.7 % of the cells, start not won). The
entry's disturbance acts on $x_1$ only, and the infinity-norm constants put it into every
coordinate's bias (see below), so the grid shape cannot help there.

No shipped entry runs the `invariant_set` method yet. The method needs a disturbance ($\bar w \tau > 0$, else
the pairs $l = \bar l$ are infeasible) and room: those pairs force
$\Theta\bar w\tau \ge \varrho$, so the reach radius is at least $\varrho$ in every
coordinate, with $\varrho \ge 4 L_w \|\bar w\|_\infty$ for the corrected bias and the
paper's alike (it also grows with $\Theta r$). On the vehicle-following entry
`vehicle_ct_saoud` (leader velocity in $[0, 15]$ m/s, $\tau = 0.5$ s, flow bounds
$L_x = 1.5$, $L_w = 0.5$), $\varrho > 15$ for both biases, so the reach box is more than 30
wide in $v$ on a velocity range of 15 and every pair is disabled, whatever the grid. The
radius in $h$ shrinks as the grid is refined (mean about 59, 37 and 28 m with 10, 20 and 40
cells per axis, corrected bias, 3 sub-cells per axis, 10 inputs; independent check). That
entry is not yet compared by any method, since its safe set is unbounded in $h$. The infinity-norm constants of (7) put the
whole disturbance into every coordinate's bias; componentwise constants would shrink the
bias of coordinates the disturbance does not enter (not in the source; not implemented).

## Not yet reproduced

Table I (finding 3), the optimised grid of Sec. IV (finding 4), Fig. 4 apart from its
sample counts (finding 5), and Fig. 2. The case study is the entry `vehicle_reach_ajeleye`
(maze of the SCOTS vehicle example), but with (13)-(14) the reach boxes on the paper's
optimised grid are wide: on one sampled cell (part 2 of the script, $N = 512$) the reach
radius is 1.75, 1.73, 1.69 with the paper's bias and 1.63, 1.61, 1.58 with the corrected
one, about three times the width of the target $[9, 9.51] \times [0, 0.51]$, and the full maze
run with the corrected bias (2026-12-08, ddma's own grids) won no state outside the target.
All four are in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md), with the reason and what would unblock
them.
