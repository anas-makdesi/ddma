# Growth-bound abstractions and feedback refinement (Reissig, Weber, Rungger 2017)

**Source:** `reissig2017feedback` (IEEE Transactions on Automatic Control 62(4), 2017,
pp. 1781-1796), Secs. V-VI and VIII-IX, read at the source (the published PDF) on
2026-12-07. **Code:** {mod}`ddma.methods.symbolic` (MATLAB `ddma.lipschitz_matrix`,
`ddma.lipschitz_growth_bound`, `ddma.build_symbolic_abstraction`); comparison method
`ddma.symbolic.flow_bound` (model track); reproductions `reproductions/tac2017_reissig.py`
(Sec. IX-A) and `reproductions/tac2017_reissig_aircraft.py` (Sec. IX-B).

This is the model-based *parent* of the data-driven growth-bound methods in ddma:
Ajeleye et al. 2023 ([page](ajeleye2023.md)) and Kazemi et al. 2024
([page](kazemi2024.md)) build the same abstraction with a growth bound fitted from samples
instead of the bound of Thm. VIII.5 below.

## System class

A perturbed control system

$$\dot x \in f(x, u) + W, \qquad f: \mathbb R^{n_x} \times U \to \mathbb R^{n_x},
\quad W \subseteq \mathbb R^{n_x},$$

with $U$ nonempty, $0 \in W$ and $f(\cdot, u)$ locally Lipschitz for every $u$ (paper
eq. (22)). Inputs are held constant over the sampling period $\tau$; the *sampled system*
$S_1$ has a transition $x \to x'$ under $u$ when some solution of (22) on $[0, \tau]$ goes
from $x$ to $x'$ (Def. VIII.1). $\varphi(t, x, u)$ is the solution of the unperturbed
system $\dot x = f(x, u)$.

## Growth bound and abstraction

A map $\beta: \mathbb R^{n_x}_{\ge 0} \times U' \to \mathbb R^{n_x}_{\ge 0}$ is a *growth bound*
on $K, U'$ for $\tau$ (Def. VIII.2) if it is increasing in $r$,
$[0, \tau] \times K \times U' \subseteq \operatorname{dom}\varphi$, and every solution $\xi$
of (22) on $[0, \tau]$ with input $u \in U'$ and $\xi(0), p \in K$ satisfies, componentwise,

$$|\xi(\tau) - \varphi(\tau, p, u)| \le \beta(|\xi(0) - p|, u). \tag{23}$$

The state set is covered by closed boxes (cells); a subset of compact cells carries the
transitions, the others are *overflow* symbols with no enabled input. For a compact cell
$[\![a, b]\!]$ with centre $c = (a + b)/2$ and half-widths $r = (b - a)/2$, the
abstraction $S_2$ has a transition to every cell met by

$$\varphi(\tau, c, u) + [\![-\beta(r, u), \beta(r, u)]\!] \tag{24}$$

(Def. VIII.3). **Thm. VIII.4:** if $\beta$ is a growth bound on the union of the compact
cells, then $S_1 \preccurlyeq_Q S_2$ with $Q = \{(x, q) : x \in q\}$, a *feedback
refinement relation* (Def. V.2; ddma writes it $R$). A controller of $S_2$ composed with
the quantizer $Q$ then solves the concrete problem (Thm. VI.3).

ddma's construction ({func}`ddma.methods.symbolic.build_abstraction`): uniform grid of closed cells
on a box $X$ (optionally with cell centres on both ends of each axis, the grid of
Sec. IX-A); a pair is enabled only when its box (24) lies in $X$.

**Centred grids cut to $X$ (`clip=True`, {class}`ddma.ClippedGrid`; final pass FP-5).** The
grid of Sec. IX-A sticks out of $X$ by half a cell, so the growth bound must hold on that
larger box (Thm. VIII.4 asks for a growth bound on the union of the cells), where an entry's
bounds may not be stated. With `clip=True` each cell is intersected with $X$: the cells are
still a cover of $X$ by non-empty closed hyper-intervals, which is all Def. VIII.3 (i) asks
(the cells need not be equal), the cells on the faces of $X$ are smaller and have their own
centre $c$ and half-width $r$ in (24), and the growth bound is then needed on $X$ only
(Thm. VIII.4 with $ar X_2$ the cut cells). The lattice's index arithmetic still finds the
successor cells: a box inside $X$ meets a cut cell exactly when it meets the lattice cell
[elementary]. The comparison harness uses the cut grid for its option `grid="centred"` (the
lattice not cut stays available as `"centred_unclipped"`); the reproduction of Sec. IX-A keeps
the source's grid, on which the vehicle's growth bound holds everywhere. Def. VIII.3 (iii) would
make the met overflow cells successors instead; disabling the pair only removes inputs,
which keeps a feedback refinement relation (Def. V.2 via Prop. VII.1; footnote 2 of the
source allows an empty transition set) [elementary], and the overflow cells stay implicit,
as in SCOTS. Each state is related to the one cell that contains it
(a sub-relation of $Q$, still a feedback refinement [elementary]). For
$W = [w_{lo}, w_{hi}]$ not centred at 0, $f$ is shifted by the centre of $W$ and the
centre successor uses that centre [elementary]; this needs the step function to add $w$ to
the vector field as in (22) and to be the exact solution (or an integration error the
growth bound absorbs; the guarantee does not cover integration error).

## The growth bound of Thm. VIII.5

Let $W = [\![-\bar w, \bar w]\!]$, $f(\cdot, u)$ continuously differentiable, $K \subseteq K'$
with $K'$ convex such that every solution of (22) on any $[0, \tau']$, $\tau' \le \tau$,
with $\xi(0) \in K$ stays in $K'$, and

$$L_{ii}(u) \ge D_i f_i(x, u), \qquad L_{ij}(u) \ge |D_j f_i(x, u)| \ (i \ne j)
\qquad \forall x \in K',\ u \in U'.$$

Then

$$\beta(r, u) = e^{L(u)\tau} r + \int_0^\tau e^{L(u)s}\, \bar w \, ds$$

is a growth bound on $K, U'$ (Thm. VIII.5; proof via Lemma VIII.6, a componentwise
comparison lemma). It bounds each coordinate separately and may depend on the input;
Sec. IX-A shows that the input dependence matters (and remarks on the componentwise form).

In ddma ({class}`ddma.methods.symbolic.LipschitzGrowthBound`): $L$ is a matrix or a function of the
input point; the off-diagonal entries must be nonnegative (then $e^{L\tau} \ge 0$,
[44, Th. 7.7] of the source, and $\beta$ is increasing). Both terms come from one matrix
exponential, $\exp\!\big(\begin{smallmatrix} L & \bar w \\ 0 & 0\end{smallmatrix}\tau\big)$
(Van Loan's block formula [elementary]), computed in floating point by scaling and squaring
and widened by a relative $10^{-9}$; this is not interval arithmetic, so the bound is
sound up to rounding of that order (a stiff $L$, with large negative diagonal entries, can
lose more accuracy than the margin covers). {func}`ddma.methods.symbolic.lipschitz_matrix` builds $L$ from
Jacobian bounds $A_{lo} \le \partial f / \partial x \le A_{hi}$ on $K'$:
$L_{ii} = (A_{hi})_{ii}$, $L_{ij} = \max(|(A_{lo})_{ij}|, |(A_{hi})_{ij}|)$, which
satisfies the hypothesis directly. Choosing the enclosure $K'$ and bounding the
Jacobian on it is the user's part (the source suggests interval arithmetic); the
guarantee records it as the assumption `lipschitz_matrix` (`certified=False` when $L$ is
estimated, making the guarantee conditional).

Other growth bounds plug into the same construction: {func}`ddma.methods.symbolic.flow_bound_growth`
gives the input-independent $\beta(r) = (L_x\|r\|_\infty + L_w\|\bar w\|_\infty)\mathbf 1$
from flow Lipschitz constants (a growth bound when those bounds hold [elementary]; the
assumption of the data-driven methods), and the remark after Thm. VIII.5 notes that any
over-approximation of the attainable sets can be used.

## Guarantee type

Deterministic (confidence 1): claim {class}`~ddma.core.RelationHolds` (feedback refinement
from the sampled system to the abstraction), conditional on the hypothesis of Thm. VIII.5
(or on whatever growth bound is passed), and on the sampled system being the one whose
centre successors were computed (the comparison harness uses exact solutions for the
vehicle entries).

## Complexity

The source states run times, not a complexity. Derived here (elementary counting):
one matrix exponential of size $n_x + 1$ per input point, one solution of the unperturbed
system per (cell, input) pair, and per pair the index box of the met cells, so
$O(|P|\,n_x^3 + |Q|\,|P|\,(T_\varphi + n_x))$ with $T_\varphi$ the cost of one solution.
With closed cells a pair has between $\prod_i \lceil 2\beta_i(r, u)/\eta_i \rceil$ and
$\prod_i (\lfloor 2\beta_i(r, u)/\eta_i \rfloor + 2)$ transitions ($\eta$ the cell widths;
a box equal to one cell meets three cells per axis).

## Reproduction of the reported results

**Sec. IX-A, vehicle** (`reproductions/tac2017_reissig.py`, test
`test_reissig_transition_counts`). Grid of the source (51 x 51 x 35 cells with the angle
periodic, Thm. VIII.7; 49 inputs; no transitions out of cells meeting an obstacle). The
growth bound is computed with {class}`~ddma.methods.symbolic.LipschitzGrowthBound` with the
source's $L(u)$ ($L_{13} = L_{23} = |u_1|\sqrt{\tan^2(u_2)/4 + 1}$, all others 0, so
$e^{L\tau} = I + L\tau$).

| growth bound | reported | ddma, closed cells (the source's Def. VIII.3) | gap |
|---|---|---|---|
| $e^{L(u)\tau} r$ | 37,266,181 | 38,879,942 | +4.3 % |
| $e^{(\sup_u L)\tau} r$ | 43,288,873 | 41,670,917 | -3.7 % |

The gaps are not explained. Many successor boxes have faces exactly on the grid (inputs
with $u_1 = 0$ or $u_2 = 0$), so whether touching cells count moves the totals by up to
35 %; neither convention, nor a fourth-order Runge-Kutta solution instead of the exact
one, matches both numbers. (These counts include the pairs whose box leaves the grid, with
their overflow cells; the builder below disables those pairs, which gives other totals.)

**Sec. IX-A, the patrol problem** (`reproductions/tac2017_reissig_patrol.py`, slow test
`test_reissig_patrol_reproduction`; quick check `tac2017_reissig_patrol` in
`check_numbers.py`). Specification (28): from $(0.4, 0.4, 0)$, no sampled state in an obstacle (the obstacles
are those of the SCOTS vehicle example, which match Fig. 6 by eye; the source does not
print them), and the sampled states visit $A_{1,r1} = [0, 0.5]^2 \times \mathbb R$ and
$A_{1,r2} = [9, 9.5] \times [0, 0.5] \times \mathbb R$ infinitely often. ddma builds the
abstraction with {func}`ddma.methods.symbolic.build_abstraction` and `periodic=(2,)` (Thm. VIII.7,
below), on the source's 51 x 51 x 35 cells covering $[-0.1, 10.1]^2 \times [-\pi, \pi]$
with the 49 inputs, and solves the game with {func}`ddma.generalized_buchi`, the source's
fixed point $\nu Z.\bigcap_{i} \mu Y.\,(\mathrm{pre}(Y) \cup (A_{2,ri} \cap
\mathrm{pre}(Z)))$ inside the safe cells (Sec. IX-A; the source obtains it from the GR(1)
fixed point of `bloem2012synthesis`, Sec. 3.2, Eq. (3), which is stated in vector form
$Z_1, \dots, Z_n$ with Bloem's own predecessor operator; that the scalar form is the
special case is the source's statement, not checked further here). The growth bound uses
$L_{13} = L_{23} = |u_1|\sqrt{\tan^2(u_2)/4 + 1}$; the printed formula reads
$|u_1 \tan^2(u_2)/4 + 1|$, which is not zero at $u_1 = 0$ and is not a bound on
$|\partial f_1/\partial x_3| = |u_1 \sin(\alpha + x_3)|/\cos\alpha \le |u_1|/\cos\alpha =
|u_1|\sqrt{1 + \tan^2(u_2)/4}$; ddma reads it as this square root (a typesetting loss,
our reading [elementary]). $A_{2,a}$ = cells meeting an obstacle (closed cells; no transitions out of them),
$A_{2,ri}$ = cells inside $A_{1,ri}$, $A_{2,0}$ = the one cell containing $(0.4, 0.4, 0)$.
Times on the 4-core cloud container (NumPy, one process):

| growth bound | source | ddma transitions | winning cells (of 65,345 safe) | start won | build / solve |
|---|---|---|---|---|---|
| $e^{L(u)\tau} r$ | 37,266,181, solvable (2.25 s / 0.54 s) | 37,080,782 (-0.5 %) | 65,114 | **yes** | 7 s / 11 s |
| $e^{(\sup_u L)\tau} r$ | 43,288,873, unsolvable | 39,642,556 (-8.4 %) | **0** | **no** | 7 s / 10 s |

**Reproduced:** the source's conclusion holds (with the SCOTS obstacles): with $L(u)$
the problem is solvable (and from almost every safe cell), with $\sup_u L$ no cell is winning. A closed
loop of the concrete sampled vehicle (exact solution, static quantizer with the angle
taken modulo $2\pi$, first allowed input) from $(0.4, 0.4, 0)$ runs 600 steps without a
sampled state in an obstacle and enters $A_{1,r1}$ twice and $A_{1,r2}$ once (Fig. 6
shows one patrol round; ddma's figure: `--figure`). Here pairs whose box leaves
$[-0.1, 10.1]^2$ are disabled instead of getting the source's overflow cells, which does
not change the winning set: the source's overflow cells have no transitions
(Def. VIII.3 (iv)), so they lie in no $\mathrm{pre}(\cdot)$, no target and no fixed point
iterate, and a pair with an overflow successor never helps a cell into $\mathrm{pre}(Y)$;
dropping such pairs leaves every iterate unchanged [elementary]. (The growth-bound builder
widens radii by a relative $10^{-9}$, so a box whose face lies on $x_j = \pm 10.1$, which
meets the closed overflow cell in the source, is disabled too.) That
convention is also why the transition counts differ from the recount above (+4.3 % /
-3.7 % with overflow pairs, -0.5 % / -8.4 % without); the source's count lies between the
two conventions for $L(u)$, so which pairs it counted is still not known.

**Comparison with Anas's bounded-derivative abstraction** (`--compare`; thesis Sec. 3.1.2,
{mod}`ddma.methods.jacobian_image`: exact values of the sampled map at 3 points per axis of each
cell, cones from Jacobian bounds of the map). The Jacobian bounds are those of the
comparison harness (`vehicle_jacobian_bounds`: $|\partial x_i^+/\partial x_3| \le \tau c$,
$c = |u_1| \sqrt{1 + \tan^2(u_2)/4}$), taken over all of $U = [-0.9, 0.9]^2$ or per input
point:

| abstraction | transitions | winning cells | start won | build |
|---|---|---|---|---|
| bounded derivatives, bounds over $U$ | 39,642,556 | 0 | no | 56 s |
| bounded derivatives, bounds per input point | 37,837,832 | 65,114 | **yes** | 56 s |

Checked row by row (a one-off script, not in CI): with bounds over $U$ the abstraction
has exactly the rows and enabled pairs of the $\sup_u L$ one; with bounds per input point
it has exactly the rows of the $L(u)$ one on every pair both enable, plus 49,000 pairs that
only the box builder enables: $u_1 = 0$ (the vehicle stands still) in the 7,000 cells on
the grid's planar boundary, whose box equals the cell. The growth-bound builder widens radii
by a relative $10^{-9}$ and so disables them; in the source's convention their box touches
a closed overflow cell, so they never help (see above). They add 757,050 transitions out of
safe cells and change no winning cell. On this
vehicle the input dependence the source stresses is what Anas's method needs too: the
per-input Jacobian bounds of the research ideas list solve the problem, global ones do not
[observation on one example].

**Periodic coordinates (Thm. VIII.7).** `periodic=(j, ...)` in
{func}`ddma.methods.symbolic.build_abstraction` and {func}`ddma.methods.symbolic.build_box_abstraction`: the
grid's extent on axis $j$ is the period $p_j$ and $f(x + p_j e_j, u) = f(x, u)$ is the
caller's claim. A cell $\Omega$ stands for $\pi(\Omega) = \Omega + \mathbb Z p_j e_j$, a
cell is a successor of a pair when one of its shifts meets the pair's box (condition (b) of
Thm. VIII.7 with the box of Thm. VIII.4), and no pair is disabled along a periodic axis. A
box that is not finite or spans a whole period meets every cell of the axis. The grid must
cover exactly $X$ on a periodic axis (no centring there), else ValueError. For
{func}`~ddma.methods.symbolic.build_box_abstraction` the caller also claims that the box images
commute with the period ($F(x + p_j e_j, u) = F(x, u) + p_j e_j$, the discrete-time form of
the hypothesis). The relation's witness is
{class}`ddma.core.relations.PeriodicCellMembership`, and the controllers of
{func}`ddma.safety` and {func}`ddma.reach_avoid` locate states modulo the period too. The
successor rows are stored exactly (`succ_ptr`/`succ_idx`, sorted; the index box is the whole
axis when the cells wrap), so {func}`ddma.safety`, {func}`ddma.reach_avoid` and
{func}`ddma.generalized_buchi` work unchanged; {meth}`~ddma.methods.symbolic.GridAbstraction.cell_of`
locates a concrete state after reducing it modulo the period (the quantizer of the
refined controller). A test compares the rows with a brute-force search over shifts.

**The game.** {func}`ddma.generalized_buchi` computes the inner least fixed points inside
the current $Z$ (reach-avoid with avoid set $\neg Z$) instead of inside the safe set $S$.
Same result [elementary]: every iterate contains the winning region $W$ (from a cell of $W$
the winning strategy keeps the play in $W \subseteq Z$ and forces a visit of
$A_{2,ri} \cap W \subseteq A_{2,ri} \cap \mathrm{pre}(Z)$, so the cell is in the
attractor), and at the fixed point every inner set equals $Z$, so the controller below wins
from every cell of $Z$. The controller keeps one memory value $i$ (the next target, as the counter of
`bloem2012synthesis`, Sec. 4.1): at a cell of $A_{2,ri} \cap \mathrm{pre}(Z)$ it applies an
input whose successors stay in $Z$ and moves to target $i + 1$; elsewhere it applies the
reach-avoid input towards that set (successors closer to it, inside $Z$). Every play stays in
$Z \subseteq S$ and visits each target infinitely often. Refined with the quantizer it
solves (28) on the sampled vehicle by Thm. VI.3 (the source's argument: $\Sigma_2$ is an
abstract specification associated with $\Sigma_1$). Cross-checks in the tests: the same
winning cells as the product game with a deterministic Büchi automaton
({func}`ddma.synthesis.omega.synthesize_omega`) on a periodic 20 x 20 x 20 vehicle grid,
and as box abstractions solved without stored rows.

**Sec. IX-B, aircraft landing** (`reproductions/tac2017_reissig_aircraft.py`, tests
`test_aircraft_reproduction_small_grid` and the slow `test_aircraft_reproduction_full`).
The source reports **about $9.38 \cdot 10^9$ transitions** for $210^3$ cells covering
$[58, 83] \times [-3°, 0°] \times [0, 56]$, cells inflated by the measurement error
$z = \tfrac1{20}(0.25, 0.05°, 1)$ (Sec. VI-B), 20 inputs, $\bar w = (0.108, 0.002, 0)$ and
"a suitable a priori enclosure". It does not print $L(u)$; ddma takes the matrix of the SCOTS
v0.2 aircraft example `rungger2016scotsaircraft` (same authors' tool, same system, $\bar w$
and $z$; $L_{i3} = 0$). **Finding:** that matrix's entry
$L_{21} = 0.002933 + 0.004802\,u_2$ is below $\sup |D_1 f_2|$: from
$f_2 = (u_1 \sin u_2 + 68.6\,c\,x_1^2 - m g \cos x_2)/(m x_1)$, $c = 1.25 + 4.2 u_2$,
$D_1 f_2 = 68.6 c/m + g\cos x_2/x_1^2 - u_1 \sin u_2/(m x_1^2)$, whose supremum for
$x_1 \ge 57.56$ is $68.6 c/m + 9.81/57.56^2$; SCOTS's value misses $68.6 \cdot 1.25/m$
[elementary; found by the independent math review]. The other entries fit an enclosure
with $x_1 \in [57.56, 83.22]$ and flight path angle in about $[-4°, 1.2°]$. ddma's default
uses that valid $L_{21}$ (a test checks the hypothesis of Thm. VIII.5 on that enclosure
by finite differences); the SCOTS matrix is kept for comparison and marked uncertified.

| $L_{21}$ | closed cells, overflow cells count (Def. VIII.3) | SCOTS's conventions (pairs leaving the grid disabled, faces once) |
|---|---|---|
| valid (default) | **9,553,204,133 (+1.85 %)** | 9,311,701,501 (-0.73 %) |
| SCOTS example | 9,224,846,638 (-1.65 %) | 8,997,046,727 (-4.08 %) |

All counts use 8,998,912 cells ($208^3$: the boundary cells, once inflated, meet the avoid
set and carry none). The reported value is "about $9.38 \cdot 10^9$", so with the valid
matrix the source's own convention lands within 2 %; which convention and which enclosure
the source used is not stated. Assumptions not in the source: one unbounded overflow cell
per side and axis, the 10 angles include $0°$ and $8°$, fourth-order Runge-Kutta with 5
steps (as SCOTS) for the centre successors, whose error the growth bound does not cover.
Each count takes about 4 minutes on one core.

**SCOTS as an outside cross-check.** The growth bound of SCOTS integrates
$\dot\rho = L(u)\rho + \bar w$ with a Runge-Kutta scheme; a test checks that ddma's matrix
exponential agrees with that integration to $10^{-8}$ relative on the aircraft's $L(u)$.
Running the SCOTS binary itself on the same grid was not done in this environment
(compiling downloaded third-party code was not permitted here); it can be run on the
maintainer's computer.

## Not implemented yet

- Periodic coordinates on non-uniform grids, in the compiled kernels (the periodic
  abstraction stores exact rows, solved in NumPy) and in MATLAB.
- Measurement errors (Sec. VI-B, Cor. VI.5) in the builder (the aircraft script counts with
  them).
- Finer covers of a cell (the remark after Thm. VIII.4) and explicit unbounded overflow
  cells.
- A growth bound for discrete-time entries from Jacobian bounds of the map (would let this
  parent run on every entry where Anas's bounded-derivative methods run).

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): Sec. IX-B, the aircraft's reach-avoid controller and the closed loop of Fig. 7 (synthesis on the full abstraction of about $9.5 \cdot 10^9$ transitions not attempted; a run on the maintainer's computer or a coarser grid would unblock it).
