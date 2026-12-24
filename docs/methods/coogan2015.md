# Mixed-monotone finite abstractions (Coogan and Arcak 2015)

**Source:** `coogan2015efficient` (Proc. HSCC '15, ACM, 2015, pp. 58-67), Secs. 3-5, read
at the source (the published PDF) on 2026-12-08. **Code:** {mod}`ddma.methods.mixed_monotone`
(MATLAB `ddma.mixed_monotone_box`, `ddma.build_mixed_monotone_abstraction`); the generic
builder {func}`ddma.methods.symbolic.build_box_abstraction`; comparison method
`ddma.mixed_monotone.sign_stable` (model track); reproduction
`reproductions/hscc2015_coogan.py`.

This is a model-based *parent* of Anas Makdesi's monotone methods in ddma: for a monotone
system the decomposition function below is the system itself (the sentence after Def. 3;
Corollary 1 gives the resulting corner bound), which is the
two-corner bound used by {class}`~ddma.PartitionedSimulatingMap` (TAC 2024) and
{func}`~ddma.monotone_envelope`, there learned from data instead of evaluated from a model.
The source covers *sign-stable* systems (Prop. 1) and user-given decomposition functions;
Jacobian bounds of any sign, as in {func}`~ddma.embedding_envelope` and the bounded-derivative
models, are the subject of later work (not implemented here, see the end of the page).

## Status

- MATLAB: ported (`ddma.mixed_monotone_box`, `ddma.build_mixed_monotone_abstraction`; see the parity guide for the synthesis gap with several disturbance boxes).
- Comparison: registered (`ddma.mixed_monotone.sign_stable`).

## System class

A discrete-time system with disturbance,

$$x^+ = f(x, u, w), \qquad x \in X \subseteq \mathbb R^{n_x},\ w \in W \subseteq
\mathbb R^{n_w},$$

with a finite set of inputs (the source's switched system (3), $x^+ = F_m(x, d)$ with mode
$m \in M$; ddma writes $u$ for $m$, $w$ for the source's $d$ and $f$ for its $F$, the
Concepts page reserving $F$ for learned set-valued maps). $f(\cdot, u, \cdot)$ is
continuous, $X$ and $W$ are boxes or, for $W$, a finite union of boxes
$W = \bigcup_{l=1}^{L} [\underline w^l, \overline w^l]$ (eq. (32)). The orders are the
orders of positive cones; ddma implements the componentwise order (other orthant orders by
flipping coordinates [elementary]).

**Decomposition function** (Defs. 2-3). For each input $u$, a function
$d(x, w, \hat x, \hat w)$ with

- C1: $d(x, w, x, w) = f(x, u, w)$,
- C2: $d$ nondecreasing in $(x, w)$,
- C3: $d$ nonincreasing in $(\hat x, \hat w)$.

The system is *mixed monotone* if it has one. A monotone system has
$d(x, w, \hat x, \hat w) = f(x, u, w)$ (the sentence after Def. 3).

**Prop. 1 (sign-stable systems).** If $X$, $W$ are boxes, $f$ is continuously
differentiable and every partial derivative $\partial f_i/\partial x_j$ and
$\partial f_i/\partial w_j$ has a constant sign on $X \times W$ (eqs. (7)-(8)), then the
system is mixed monotone, with the decomposition function (eqs. (9)-(11), componentwise
order)

$$d_i(x, w, \hat x, \hat w) = f_i(z^i, u, v^i), \quad
z^i_j = \begin{cases} x_j & \partial f_i/\partial x_j \ge 0 \\ \hat x_j &
\partial f_i/\partial x_j \le 0\end{cases}, \quad
v^i_j = \begin{cases} w_j & \partial f_i/\partial w_j \ge 0 \\ \hat w_j &
\partial f_i/\partial w_j \le 0\end{cases}$$

(an identically zero entry may take either). The signs must hold for every input point and,
with several disturbance boxes, on $X \times W_l$ for each box $l$. The source remarks after
Example 3 that a continuous, piecewise differentiable $f$ suffices (used in its traffic
example); as stated this needs a further hypothesis, such as finitely many $C^1$ pieces or
local Lipschitz continuity (a continuous function whose derivative has one sign almost
everywhere need not be monotone; inherited overstatement, see Known issues). The traffic
model, a minimum of smooth maps, satisfies it.
{func}`ddma.methods.mixed_monotone.sign_stable_decomposition` builds this $d$ from $f$ and the sign
pattern; {func}`ddma.methods.mixed_monotone.signs_from_jacobian_bounds` reads the pattern off
Jacobian bounds $[\underline A, \overline A]$ and refuses entries that can take both
signs.

## Abstraction and relation

**Thm. 1 (two-point box image).** For $\underline x \le \overline x$ and
$\underline w \le \overline w$,

$$f([\underline x, \overline x], u, [\underline w, \overline w]) \subseteq
[\, d(\underline x, \underline w, \overline x, \overline w),\
d(\overline x, \overline w, \underline x, \underline w) \,] \tag{27}$$

(proof: C2 and C3 on the diagonal $x = \hat x$, $w = \hat w$). For the decomposition of
Prop. 1 the box is the tightest box around the reachable set (Prop. 2: each bound is
attained at some $z^i, v^i$ in the boxes). Computed by
{meth}`ddma.methods.mixed_monotone.DecompositionFunction.box_image`, widened by a relative
$10^{-12}$ against rounding in the evaluations of $d$ (not interval arithmetic).

**Thm. 2 (interval finite state abstraction).** For an interval partition $\{I_q\}$ of
$X$ (Def. 5; a grid of boxes is one), the map
$\delta(q, u) = \{q' : \exists l,\ [d(\underline x^q, \underline w^l, \overline x^q,
\overline w^l), d(\overline x^q, \overline w^l, \underline x^q, \underline w^l)] \cap
I_{q'} \ne \emptyset\}$ (eq. (34)) satisfies

$$\exists x \in I_q, w \in W:\ f(x, u, w) \in I_{q'} \implies q' \in \delta(q, u),
\tag{33}$$

so $T = (Q, U, \delta)$ over-approximates the system (Def. 6): every trajectory has a cell
sequence that is a path of $T$. Algorithm 1 builds $\delta$ with $2L$ evaluations of $d$
per cell and input; on a gridded partition the met cells come per coordinate
(Algorithm 3).

**Relation.** With each state of $X$ related to the cell that contains it, (33) gives
condition (ii) of the feedback refinement relation of `reissig2017feedback`, Def. V.2 (the
successors of related states are related only to successor cells); condition (i) holds
because the concrete system accepts every input point at every state and the abstraction
enables an input only where (33) was checked. The relation is defined on $X$ only, so the
successors of enabled pairs must stay in $X$: ddma disables the pairs whose image leaves
$X$ (Prop. VII.1 of the same source), or the caller states that $X$ is invariant
(`assume_invariant`) [elementary]. ddma records a feedback refinement relation from the
concrete system to $T$, as for the growth-bound abstraction of
[Reissig et al. 2017](reissig2017.md). Controllers of $T$ composed with the quantizer
$x \mapsto q(x)$ solve the concrete problem (Reissig et al. 2017, Thm. VI.3);
{func}`ddma.methods.mixed_monotone.safety_controller` computes the maximal safety controller
(Tabuada 2009, Thm. 6.6) with {func}`ddma.safety`.

**ddma's construction** ({func}`ddma.methods.mixed_monotone.build_mixed_monotone_abstraction`,
which calls {func}`ddma.methods.symbolic.build_box_abstraction`): a uniform grid on $X$ or any
{class}`~ddma.RectangularPartition` of exactly $X$ (no centred grid sticking out of $X$: its
cells would be evaluated where $d$ need not be a decomposition function; a centred grid cut
to $X$, {class}`ddma.ClippedGrid`, is a partition of exactly $X$ and is accepted), closed cells (a cell that only touches the box
counts, as in (34)). The source assumes $f$ maps $X$ into $X$ (Sec. 3.1). ddma offers two
settings:

- default: a pair whose box leaves $X$ (the box as computed, before it is widened by the
  rounding margin below) is disabled (removing inputs keeps a feedback refinement, Reissig et
  al. 2017, Def. V.2 and Prop. VII.1) [elementary];
- `assume_invariant=True`: the source's setting; the caller states that $f(X, u, W)
  \subseteq X$, the part of a box outside $X$ holds no successor, and the statement is
  recorded in the guarantee's assumption.

With $L > 1$ disturbance boxes, the successors of a pair are the union of (34) over the
boxes (each widened by a relative $10^{-12}$ against rounding):
`successor_cells`, `n_transitions`, {func}`ddma.safety`, {func}`ddma.reach_avoid`,
{func}`ddma.generalized_buchi`, the transition-system view and the product game all read
it (decision F-60, 2026-12-11). `first`/`last` hold the hull of the parts; with
`successor_sets="hull"` synthesis reads that hull instead, a superset of the transitions
of Thm. 2, which keeps controllers correct but can be coarser [elementary] (fewer, larger
rows: faster and sparser).

**Stuttering self-loops** (Sec. 4.3, Algorithm 4). A pair $(q, M')$ is stuttering when no
trajectory stays in $I_q$ for ever under inputs from $M'$. Algorithm 4 iterates the box
image of $S_0 = I_q$, intersected with $I_q$; if after some iteration no image meets $I_q$,
the pair is stuttering. By eq. (36) each new box contains the images under **every** mode
of $M'$ intersected with $I_q$, so the answer also holds when the inputs switch;
{func}`ddma.methods.mixed_monotone.is_stuttering` keeps one such box. {func}`ddma.methods.mixed_monotone.stuttering_cells` marks the
cells whose self-loop can be removed (for properties without "next", Sec. 4.3).

## Guarantee type

Deterministic (confidence 1): claim {class}`~ddma.core.RelationHolds` (feedback refinement
from the concrete system to the abstraction), conditional on the assumption
`decomposition_function` ($d$ satisfies C1-C3 on $X \times W$; for Prop. 1, the sign pattern
holds on $X \times W$); with `assume_invariant=True` the same assumption also states that
$X$ is invariant (parameter `X_invariant`). A safety controller
adds {class}`~ddma.core.SpecificationSatisfied` ("safety") on top. No new results are used
(theory register: none).

## Complexity

Sec. 4.4 of the source: $2L$ evaluations of $d$ per (cell, input), so the abstraction is
linear in $|M|$ and $L$; successors cost $2|Q|$ order comparisons per box with the
universal Algorithm 2 (quadratic in $|Q|$ overall) or $\sum_i N_i$ scalar comparisons with
Algorithm 3 on a grid (linear in $|Q|$ overall). The cost of one evaluation of $d$ is
counted as constant there; with the Prop. 1 decomposition, ddma evaluates $f$ once per
output, so one $d$ costs $n_x$ evaluations of $f$. ddma's index arithmetic on a uniform
grid is $O(n_x)$ per box (a binary search per axis on a non-uniform one). The number of
cells $|Q|$ still grows exponentially with $n_x$.

## Reproduction of the reported results

`reproductions/hscc2015_coogan.py`, tests in `tests/test_mixed_monotone.py`; numbers
pinned in `reproductions/expected/hscc2015_coogan.txt`.

**Example 4.** The system (13) on $x \in [(0.6, 0.3), (1, 1)]$,
$w \in [(0, 0), (0.3, 0.3)]$: the source prints $[(2, 0.36), (5.423, 4)]$ (eq. (29)). ddma
gets exactly this box both from the decomposition function (18) and from Prop. 1 with the
signs (14)-(17).

**Sec. 5.1, flour beetle population** ($x^+ = A(x)x$, eqs. (37)-(38), $d(x, \hat x) =
A(\hat x)x$ as in Example 2, $X = [0, (265, 225, 450)]$, invariant by the source's argument
after (39); checked on $2 \cdot 10^5$ samples).

| quantity | reported | ddma |
|---|---|---|
| cells (gridded partition) | 2,376 | 2,376 (12 x 11 x 18, see below) |
| stuttering self-loops removed (Alg. 4) | 14 | 14 ($N_{max} = 50$) |
| formula (40) verified | yes | **no**: 352 of 396 cells meeting $\{x_1 \le 10, x_3 \ge 40\}$ have a violating abstract path |
| Fig. 4: larvae reach 150 from (0, 0, 300) | "around week 26" | week 26 |

The source does not print its grid; ddma's has faces at the thresholds of (40):
$x_1$: $[0, 10]$, 7 cells to 150, 4 cells to 265; $x_2$: 11 uniform cells; $x_3$:
$[0, 40]$, 17 cells to 450. It also gives 14 stuttering self-loops; this is weak evidence
about the source's grid (uniform grids with 2,376 cells give 10 to 24, independent review).

**Finding (MAJOR for the case study, not for the method): formula (40) is false for the
model.** The equilibrium $x_e = (82.745, 69.423, 90.669)$ has Jacobian eigenvalues of moduli
1.158, 0.290 and 0.004, so a two-dimensional stable manifold. That manifold crosses the
set $\{x_1 \le 10, x_3 \ge 40\}$: with $x_1 = 2.5$, $x_3 = 385$ and
$x_2 = 210.02096058295400169\ldots$ (bisection on the sign of $x_1 - x_{e,1}$ after 150
steps, in 60-digit arithmetic with mpmath), the trajectory reaches $x_e$ (distance
$1.7 \cdot 10^{-51}$ after 100 steps) with $x_1$ rising monotonically from 2.5 to 82.745,
never near 150. So $(x_1 \le 10) \wedge (x_3 \ge 40)$ holds at time 0 and $x_1 \ge 150$
never does: (40) fails, and no sound abstraction can verify it. In double precision the
reproduction script finds the same state (bisection after 40 steps) and checks
$\max x_1 < 150$. The independent review recomputed the state in 80-digit arithmetic
(the same $x_2$ for 60, 100 and 150 steps). This is a numerical argument, not
interval-verified. The counterexamples lie on a two-dimensional manifold (measure zero):
the review found that $2 \cdot 10^5$ random states converge to a 2-cycle with $x_1$
alternating between 7.08 and 238.68, and that all $2 \cdot 10^5$ samples from
$\{x_1 \le 10, x_3 \ge 40\}$ reach $x_1 \ge 150$ within 87 steps; a check from sampled
or particular initial states may be what the source observed (not stated). Why the source's check succeeded is not known (the grid, the labelling of
cells by the atomic propositions and the translation to SPIN are not printed). Logged in
the project's literature errata.

**Sec. 5.2, traffic network** (8 links, 2 signals, modes $\{0, 1\}^2$, eqs. (41)-(50) and
the source's parameters, disturbance set of 3 boxes). For this network no two links share a
tail node, so the sign pattern of Prop. 3 has no negative entry (the system is monotone);
a finite-difference check on $2 \cdot 10^4$ samples confirms it. The source reports 3,600
cells and 43.8 s for the abstraction; ddma, with $10 \times 6 \times 6 \times 10$ cells on
links 1-4 (faces at the specification's thresholds 30 and 40) and one cell per link 5-8 (the
grid is not printed), builds it in about 0.3 s (different hardware; 691,269 transitions).
**Finding:** $X = [0, x^{crit}]$ is not invariant under (48) with these disturbances (a
full queue on link 5 with its signal red grows to $40 + 8 = 48 > 40$), so the source's
setting ($F$ maps $X$ into $X$) does not hold; with ddma's default every pair is then
disabled. The transitions above use `assume_invariant=True`, i.e. the source's setting, for
the count only (the reproduction marks that assumption uncertified).

**Sec. 5.2, controller synthesis** (`reproductions/hscc2015_coogan_synthesis.py`, tests in
`tests/test_games.py`; solver on the [Games](../guides/games.md) page). The specification
("infinitely often the cross streets 5, 6 are actuated, and 7, 8; eventually links 2 and 3
stay below 40; whenever link 1 or 4 exceeds 40 it eventually drops below 30") is written as
`GF ns1 & GF ns2 & FG q23 & G(h1 -> F l1) & G(h4 -> F l4)`, with propositions on the inputs
(`ns1`: left signal actuates links 5, 6) and on the states (closed boxes: "exceeds 40" read as
$x \ge 40$, which only adds obligations, "less than 30/40" as $x \le 30$/$x \le 40$,
which is weaker than the source on the hyperplanes $x = 30$, $x = 40$: the guarantee covers
this reading). ddma's deterministic automaton has 16 states and one Rabin pair (the source's,
from another translator, has 46); Spot checks in CI that it accepts exactly the formula's
words.

The domain has to change first: under the disturbance box "8 vehicles on links 5 and 6", link 5
gains 8 vehicles per step and loses at most $c_5 = 5$, so **no controller keeps the state in
the source's $X = [0, x^{crit}]$** and the game on $X$ has an empty winning set. The entry
links 5-8 never use their capacity in the model (nothing flows into them), so ddma gives them
the domain $[0, \infty]$, in the coordinates $z = 1 - e^{-x/c}$ (an increasing change of
coordinates; the sign pattern of Prop. 3 carries over [elementary]); links 1-4 keep
$[0, x^{crit}]$ and pairs leaving it are disabled.

| quantity | reported | ddma |
|---|---|---|
| cells | 3,600 (grid not printed) | 3,600: 5 x 6 x 12 x 10 on links 1-4, one cell per link 5-8 |
| automaton | deterministic Rabin, 46 states | deterministic, 16 states, $\mathrm{Fin}(0) \wedge \mathrm{Inf}(1)$ |
| controller exists | yes | yes: winning from 3,480 of 3,600 cells (96.7 %); losing: $x_1 \ge 40$ with $x_2 \ge 50$ |
| Fig. 6: a closed-loop run with maximal arrivals satisfies the specification | yes | guaranteed from every winning cell (transfer argument on the Games page); as a check, runs of 300 steps from $x_0 = (45, 45, 45, 45, 0, 0, 0, 0)$ for 4 arrival patterns (each box held, boxes in turn) and 100 random runs stay in the winning region and show the Rabin pair on steps 150-300 |
| time | 43.8 s (abstraction) | about 0.3 s abstraction, 12 s game (different hardware) |

**Finding: the result depends strongly on the grid.** Of eight 3,600-cell grids with faces at the
thresholds 30 and 40, only 5 x 6 x 12 x 10 gives a controller; the other seven (including
10 x 6 x 6 x 10 used for the abstraction count above) give an empty winning set. On
10 x 12 x 12 x 10 (14,400 cells, width 5) the controller wins from 14,160 cells (98.3 %).
In this table a controller appears only when links 3 and 4 have width 5 and link 2 width at
most 10 (why exactly is not analysed; coarse cells cannot show that a queue drains back below a
threshold after a red phase). Run with `--grids` for the table and `--figure` for the Fig. 6
analogue.

## Known issues

- **Sec. 5.1, (40) is false** for the model (above): MAJOR for the case study's claim; the
  method (Thms. 1-2, Algorithms 1-4) is not affected.
- **Sec. 5.2, $X$ not invariant** under (48) with the stated disturbances, so the
  abstraction on $X$ assumes something the model does not satisfy; how the source treated
  successors outside $X$ is not stated. Stronger: no controller keeps link 5 in $[0, 40]$
  (it gains at least 3 vehicles per step under one disturbance box), so a sound synthesis on
  $X$ finds no controller; ddma extends the entry links to $[0, \infty]$, where the
  specification is enforceable (above). A controller for the source's claim exists only on
  the extended domain, not on $X$ (moderate).
- **Sec. 5.2, grid not printed**, and the synthesis result depends on it (above): seven of
  eight 3,600-cell grids give no controller (minor, reproducibility).
- **Disturbance on links 1 and 3** (Sec. 5.2): link 3 is an internal link (from the right
  to the left signal); arrivals on the entry links 1 and 4 would be the natural reading.
  ddma follows the text (possible typo, minor).
- **Piecewise differentiable $f$** (remark after Example 3): needs a further hypothesis
  (finitely many $C^1$ pieces or local Lipschitz continuity) for Prop. 1 (minor).
- **Typos:** in the proof of Thm. 1, eqs. (20)-(21) write $\le_X$ for the disturbance
  order $\le_D$; line 16 of Algorithm 4 ranges $l$ over $\{0, \dots, L\}$ instead of
  $\{1, \dots, L\}$.

## Outside cross-check

immrax (Harapanahalli, Jafarpour, Coogan) implements decomposition-function embeddings in
JAX; running it here was not attempted (a separate dependency). Example 4 matches the
printed numbers exactly, which checks Thm. 1 directly.

## Not implemented yet

- Decomposition functions from Jacobian bounds of any sign (later work of the same group,
  e.g. tight decomposition functions; would let this method run on every entry where the
  bounded-derivative methods run, such as Lorenz and the chains). Needs its own source
  check.
- The universal successor search (Algorithm 2) for interval partitions that are not grids,
  and orthant orders other than the componentwise one (flip coordinates for now).
- Continuous-time mixed-monotone systems (embedding systems).
