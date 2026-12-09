# Growth-bound abstractions and feedback refinement (Reissig, Weber, Rungger 2017)

**Source:** `reissig2017feedback` (IEEE Transactions on Automatic Control 62(4), 2017,
pp. 1781-1796), Secs. V-VI and VIII-IX, read at the source (the published PDF) on
2026-12-07. **Code:** {mod}`ddma.symbolic` (MATLAB `ddma.lipschitz_matrix`,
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

ddma's construction ({func}`ddma.symbolic.build_abstraction`): uniform grid of closed cells
on a box $X$ (optionally with cell centres on both ends of each axis, the grid of
Sec. IX-A); a pair is enabled only when its box (24) lies in $X$. Def. VIII.3 (iii) would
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

In ddma ({class}`ddma.symbolic.LipschitzGrowthBound`): $L$ is a matrix or a function of the
input point; the off-diagonal entries must be nonnegative (then $e^{L\tau} \ge 0$,
[44, Th. 7.7] of the source, and $\beta$ is increasing). Both terms come from one matrix
exponential, $\exp\!\big(\begin{smallmatrix} L & \bar w \\ 0 & 0\end{smallmatrix}\tau\big)$
(Van Loan's block formula [elementary]), computed in floating point by scaling and squaring
and widened by a relative $10^{-9}$; this is not interval arithmetic, so the bound is
sound up to rounding of that order (a stiff $L$, with large negative diagonal entries, can
lose more accuracy than the margin covers). {func}`ddma.symbolic.lipschitz_matrix` builds $L$ from
Jacobian bounds $A_{lo} \le \partial f / \partial x \le A_{hi}$ on $K'$:
$L_{ii} = (A_{hi})_{ii}$, $L_{ij} = \max(|(A_{lo})_{ij}|, |(A_{hi})_{ij}|)$, which
satisfies the hypothesis directly. Choosing the enclosure $K'$ and bounding the
Jacobian on it is the user's part (the source suggests interval arithmetic); the
guarantee records it as the assumption `lipschitz_matrix` (`certified=False` when $L$ is
estimated, making the guarantee conditional).

Other growth bounds plug into the same construction: {func}`ddma.symbolic.flow_bound_growth`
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
growth bound is computed with {class}`~ddma.symbolic.LipschitzGrowthBound` with the
source's $L(u)$ ($L_{13} = L_{23} = |u_1|\sqrt{\tan^2(u_2)/4 + 1}$, all others 0, so
$e^{L\tau} = I + L\tau$).

| growth bound | reported | ddma, closed cells (the source's Def. VIII.3) | gap |
|---|---|---|---|
| $e^{L(u)\tau} r$ | 37,266,181 | 38,879,942 | +4.3 % |
| $e^{(\sup_u L)\tau} r$ | 43,288,873 | 41,670,917 | -3.7 % |

The gaps are not explained. Many successor boxes have faces exactly on the grid (inputs
with $u_1 = 0$ or $u_2 = 0$), so whether touching cells count moves the totals by up to
35 %; neither convention, nor a fourth-order Runge-Kutta solution instead of the exact
one, matches both numbers. The source's conclusion (the patrol problem is solvable with
$L(u)$, unsolvable with $\sup_u L$) is not yet checked: it needs periodic coordinates and a
Büchi game in ddma (roadmap MS.6).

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

- Periodic coordinates (Thm. VIII.7): the vehicle reproduction counts them in its own
  script; the builder and the synthesis would need wrapped index boxes.
- Measurement errors (Sec. VI-B, Cor. VI.5) in the builder (the aircraft script counts with
  them).
- Finer covers of a cell (the remark after Thm. VIII.4) and explicit unbounded overflow
  cells.
- A growth bound for discrete-time entries from Jacobian bounds of the map (would let this
  parent run on every entry where Anas's bounded-derivative methods run).

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): Sec. IX-A, the patrol problem (solvable with $L(u)$, not with $\sup_u L$; Fig. 6), which needs Büchi/GR(1) games and periodic coordinates (MS.6); Sec. IX-B, the aircraft's reach-avoid controller and the closed loop of Fig. 7 (synthesis on the full abstraction of about $9.5 \cdot 10^9$ transitions not attempted; a run on the maintainer's computer or a coarser grid would unblock it).
