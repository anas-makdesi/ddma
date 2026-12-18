# Complete abstraction pairs for monotone systems (Saoud, Makdesi, Maghenem, Girard and Arcak 2026)

**Source:** `saoud2026complete` (Saoud, Makdesi, Maghenem, Girard and Arcak, "Complete
abstractions of monotone control systems: from model-based to data-driven systems", arXiv
2608.06689, 2026; read in full on 2026-12-15): Def. 3 (the relation), Prop. 1, Thm. 1,
Sec. IV-A eqs. (6) and (7), Thm. 2, Assumptions 3-5, Thm. 3, Lemma 1, Sec. VI-A/B.
**Code:** {mod}`ddma.methods.sparse_monotone`
({class}`~ddma.methods.sparse_monotone.MonotoneMap`,
{class}`~ddma.methods.sparse_monotone.SparsePair`,
{class}`~ddma.methods.sparse_monotone.OpenBelowGrid`,
{class}`~ddma.methods.sparse_monotone.GridAndBelow`); the order relation
{class}`ddma.core.CornerOrder` and output condition {class}`ddma.core.OrderedOutputs`;
comparison methods `ddma.sparse_monotone.pair` and `ddma.sparse_monotone.lazy_lower` (task
`invariant_set`, model track); reproduction `reproductions/arxiv2026_saoud.py`; tests
`tests/test_sparse_monotone.py`, `tests/test_lazy_lower_pair.py`.

This is the first method in ddma whose abstraction may answer **no** in the
[families guide](../guides/families.md): a start state from which no controller exists.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.sparse_monotone.pair`, `ddma.sparse_monotone.lazy_lower`).

## Problem

A discrete-time system $x^+ = f(x, u, d)$, monotone (Def. 2: $x_1 \preceq x_2$,
$u_1 \preceq u_2$, $d_1 \preceq d_2$ give $f(x_1, u_1, d_1) \preceq f(x_2, u_2, d_2)$; ddma's
orthant form $x \preceq y \iff \sigma_i x_i \le \sigma_i y_i$), with $U$ a box and $D$ a finite
union of boxes $[d^m_1, d^m_2]$ (Assumption 1), a lower-closed state set $X$ and a
lower-closed specification $\varphi$ (Sec. II-B). Decide, per start state, whether a controller
enforces $\varphi$.

## Relation

$S_2 \preccurlyeq^\varepsilon_u S_1$ (Def. 3, $\varepsilon$-approximate strong upper alternating
simulation, ASUAS; relation kind `upper_alternating_simulation`, R-0009) asks: every initial
state of $S_2$ is related to one of $S_1$; related outputs are ordered,
$H_1(x_1) \preceq H_2(x_2) + \varepsilon$; every input of $S_2$ lies above some input of
$S_1$ and every $u_1 \preceq u_2$ is enabled in $S_1$; and every successor of $S_1$ under any
$u_1 \preceq u_2$ is related to a successor of $S_2$ under $u_2$. A controller of $S_2$ for a
lower-closed $\varphi$ refines to one of $S_1$ for $\Omega_\varepsilon(\varphi)$ (Thm. 1;
hypothesis $U_c \subseteq U_1$), and the relation composes (Prop. 1, when
$U_1 \subseteq U_2$ or $U_3 \subseteq U_2$ for the middle system $S_2$). ddma checks the
conditions that do not involve the dynamics when it builds a record of this kind (ordered
outputs in one output set, input points in the input order
{class}`ddma.core.OrderedInputPoints`, a bounded input box, and condition (iii) on the
inputs); the rest is what the guarantee asserts.

## The two abstractions (Sec. IV-A)

On a partition into boxes $q = [x^q_1, x^q_2]$ (lower and upper corner in the order), with
finitely many inputs $u_0 = \min U, \dots, u_{n_u - 1} = \max U$ and output space $X$:

| | transitions | output | relation (proof of Thm. 2) |
|---|---|---|---|
| upper-sparse $U_\Sigma$, eq. (6) | $q' \in \Delta_U(q, u) \iff f(x^q_2, u, d^m_2) \in q'$ for some $m$ | $x^q_2$ | $U_\Sigma \preccurlyeq^0_u S_\Sigma$, $R = \{(x, q) : x \preceq x^q_2\}$, eq. (10) |
| lower-sparse $L_\Sigma$, eq. (7) | $q' \in \Delta_L(q, u) \iff f(x^q_1, u, d^m_2) \in q'$ for some $m$ | $x^q_1$ | $S_\Sigma \preccurlyeq^0_u L_\Sigma$, $R = \{(q, x) : x^q_1 \preceq x\}$, eq. (9) |

Both use the top $d^m_2$ of each disturbance interval (the worst disturbance for a
lower-closed specification). By Thm. 2 the winning set of $U_\Sigma$ refines to a controller
of the system (**yes**), and a cell that $L_\Sigma$ loses has no controller (**no**, the text
after Thm. 2). Thm. 3: with Jacobian bounds $0 \le \partial f_i / \partial x_j \le \alpha_{ij}$
(Assumption 5) and largest cell widths $\eta$, $L_{\Sigma_\varepsilon} \preccurlyeq^\eta_u
U_\Sigma$ for $\varepsilon_i \ge \sum_j \alpha_{ij} \eta_j$ (eq. (13); $\Sigma_\varepsilon$ the
system perturbed by $\Omega_\varepsilon(0)$, eq. (11)). Through Thm. 1 this says: every cell
that $L_{\Sigma_\varepsilon}$ wins for $\varphi$, $U_\Sigma$ wins for the **widened**
specification $\Omega_\eta(\varphi)$ (equivalently, Corollary 1: where $U_\Sigma$ loses
$\varphi$, the perturbed system has no controller for the narrowed $\Omega_{-\eta}(\varphi)$).
It does not say that $U_\Sigma$ wins $\varphi$ itself there: for $x^+ = x/2$ on $[0, 10]$ with
10 cells ($\eta = 1$, $\varepsilon = 0.5$) and safe set $x \le 5.5$, $L_{\Sigma_\varepsilon}$
wins cells 0-5 but $U_\Sigma$ only cells 0-4 (the upper corner 6 of cell 5 is unsafe); with
the safe set widened to $x \le 6.5$ it wins 0-5 (independent review, 2026-12-15).
Thm. 3 also needs both abstractions on one partition (Assumption 3); for ddma's pair see
below.

## ddma's implementation

- **Grid.** A product grid of a box $G$ with closed cells: an image on a shared face moves to
  every cell that contains it (the source's closed intervals; its footnote 3 ignores faces).
  Images are placed in cells with exact floating-point comparisons, not outward rounding: an
  image that rounding moves across a face can give a wrong answer (a measure-zero effect, as
  in ddma's other grid methods).
  The state set must be $X = \downarrow G$ (the top faces of $G$ in the order are those of $X$,
  and $X$ is unbounded below), as for the vehicle (every $h$ above the grid is safe). An image
  above $G$ (outside $X$) disables the pair in both abstractions.
- **Below the grid.** The upper abstraction uses {class}`~ddma.methods.sparse_monotone.OpenBelowGrid`:
  the cells on the lower faces of $G$ extend to $-\infty$ in the order, so the cells partition
  $X$ and Thm. 2 applies unchanged (its proof for $U_\Sigma$ uses only upper corners and
  $q' \subseteq X$) [elementary]. The lower abstraction uses
  {class}`~ddma.methods.sparse_monotone.GridAndBelow`: the bounded cells plus one extra state
  for $X \setminus G$ that is safe and keeps every input. It makes $L_\Sigma$ only more
  optimistic, so its losing cells still lose [elementary: the relation of eq. (9) plus all
  pairs (extra state, $x$) satisfies Def. 3, with output $-\infty$ for the extra state].
  So ddma does not need the projection step R-0025 that the lazy method uses on this entry.
  **Cost of the extra state.** It is sound only for a no (R-0077, hypothesis H7), and it can
  remove every no: for $f(x) = (x_1 - 5, x_2 + 1)$ on $G = [0, 10]^2$ with safe set $X$, every
  state loses (since $x_2$ grows without bound), yet $L_\Sigma$ wins all 100 cells, because
  each lower-corner run leaves $G$ downwards in $x_1$ into the extra state. For the vehicle it
  costs nothing: below $G$ means $h > 70$ m, which is truly safe. The two partitions also
  differ (Assumption 3), so Thm. 3 holds for ddma's pair only when no run of
  $L_{\Sigma_\varepsilon}$ from the cells compared reaches the extra state; in the counterexample
  above $L_{\Sigma_\varepsilon}$ wins 74 cells that $U_\Sigma$ loses.
- **Specification masks.** Upper: a cell is safe when its upper corner is (all its states
  are); lower: when its lower corner is (some state is); the safe set is lower closed
  [elementary].
- **Answers.** {meth}`~ddma.methods.sparse_monotone.SparsePair.answers` gives
  {class}`ddma.core.Answers` (yes pieces from $U_\Sigma$, no pieces from $L_\Sigma$; a state
  that were both raises), {meth}`~ddma.methods.sparse_monotone.SparsePair.family` the two
  members of an {class}`ddma.core.AbstractionFamily`. The relation witness
  {class}`ddma.core.CornerOrder` contains cell membership, which is all that per-cell answers
  read [elementary].
- **Conditions of a no.** A no rules out **every** controller of the system (any input in
  $U$, any memory), for a lower-closed safe box, as the text after Thm. 2 says. The printed
  Thm. 1 only covers controllers whose inputs lie in the abstraction's finite input set; ddma
  proves the general statement by rounding each input of a controller down to an abstract
  input and following a "shadow run" of the lower corner (R-0077, new, decided with Anas
  2026-12-15, hypotheses H1-H7: the least input of $U$ among the abstract inputs, a pair
  disabled when one interval's image leaves $X$, no disturbance preview, a lower-closed safe
  box read on lower corners, closed cells, the extra state below $G$). Two independent reviews
  checked it (2026-12-15). A lower abstraction built for the perturbed system
  $\Sigma_\varepsilon$ (`inflate`, for Thm. 3) gives no answers: that system is harder to
  control, so its losses say nothing about $\Sigma$.

## Paired with the lazy method (yes from Ivanova et al. 2022, no from $L_\Sigma$)

{meth}`~ddma.methods.sparse_monotone.SparsePair.lazy_answers` takes the yes side from the
lazy algorithm of Ivanova, Saoud and Girard 2022 ({doc}`ivanova2022lazy`) and the no side from
$L_\Sigma$, both about the **same system**: $f$ on $\downarrow G$. The lazy algorithm computes
the domain of the maximal safety controller of an upper-sparse abstraction (their Sec. 7.3,
Algs. 1-2, Thms. 3-4) and evaluates $f$ only at the upper corners it needs. In ddma that
abstraction is $U_\Sigma$ with one difference: each cell owns its upper face in the order,
so an image on a shared face moves only to the lower of the cells that contain it
(`SparsePair(..., faces="upper")`; the tests check that its maximal safety domain is the lazy
domain). Thm. 2 holds for it with the same relation $\{(x, q) : x \preceq x^q_2\}$
[elementary]: its proof uses the image only in two ways, that it lies in $X$ (condition (iii);
a pair whose image is above $G$ is disabled) and that it lies below the successor's upper
corner (condition (iv)), and both face rules give that (the source leaves the face rule open,
footnote 3). So by Thm. 1 ($\varepsilon = 0$, R-0009) a lazy winning cell
is yes for $f$ from every state below its upper corner, also below the grid: unlike the lazy
method alone ({meth}`MonotoneSafetyResult.answers
<ddma.methods.lazy_monotone.MonotoneSafetyResult.answers>`, about the projected system
$p \circ f$ on $G$), this needs neither the projection nor the lower closure R-0025. The yes
piece lives on {class}`~ddma.methods.sparse_monotone.OpenBelowGrid` (every state that partition
puts in a cell lies below the cell's upper corner), the no pieces on
{class}`~ddma.methods.sparse_monotone.GridAndBelow`, and
{meth}`~ddma.methods.sparse_monotone.SparsePair.grid_answers` reads both on the bounded grid
cells. Needs one disturbance interval. An undefined (NaN) image of $f$ disables its pair under
both face rules (before this change the closed rule placed it in a cell; no ddma result had
one).

| grid (10 inputs) | yes / undecided / no cells | $f$ evaluated by the yes side | wrong answers |
|---|---|---|---|
| $20 \times 14$ (Fig. 4) | 229 / 49 / 2 (as the sparse pair) | 186 of 2,800 (lazy) vs 2,800 ($U_\Sigma$) | 0 |
| $280 \times 60$ (Fig. 5) | 15,749 / 314 / 737 (as the sparse pair) | 2,907 of 168,000 (lazy) vs 168,000 | 0 |

The no side still evaluates every lower corner; on these grids the pair costs about half the
evaluations of the sparse pair. **The face rule matters on other systems.** For $x^+ = x$ on
$[0, 2]$ with 4 cells and safe set $x \le 1$ (exact: safe iff $x \le 1$), every upper corner is
its own image and lies on a shared face. With closed cells $U_\Sigma$ then also moves to the
cell above, so it loses everything (0 yes, 3 undecided, 1 no); with upper faces the lazy side
wins both safe cells (2 yes, 1 undecided, 1 no). Both are sound; closed cells only add
successors.

In the comparison harness the pair is the method `ddma.sparse_monotone.lazy_lower`: on
`vehicle_ct_saoud` (quick grid, 20 cells per axis) it reports the same yes / no / undecided
fractions as `ddma.sparse_monotone.pair` (0.819 / 0.008 / 0.172 of the test points), with
224 instead of 3,730 transitions on the yes side.

## Guarantee and complexity

Yes: `SpecificationSatisfied("safety")`, from the relation guarantee (Thm. 2, R-0009).
No: `NoController("safety", conditions)` (results R-0009, R-0077). Each abstraction costs one
image of $f$ per (cell, input, disturbance interval) and a safety fixed point over at most
$M \cdot 2^n$ successors per pair ($M$ disturbance intervals). The record
(`as_abstraction`) is a {class}`ddma.core.Abstraction` per abstraction, with the cell's
corner as abstract output.

## Reproduction (Sec. VI-B, Figs. 4 and 5, Thm. 3)

Entry `vehicle_ct_saoud` (leader velocity in $[5, 15]$ m/s, $\tau = 0.5$ s, ddma's Euler
sampling; the paper's runs fix the leader at 5 m/s and the MATLAB run behind Fig. 5 used
$\tau = 0.9$ s, paper erratum 10). The figures print no numbers; ddma checks the inclusions
they show against the exact maximal safe set of its sampled model (full braking against the
slowest leader keeps $h \ge 0$ [elementary]), on 200,000 random states and, per cell, on its
corners (the yes cells' upper corners and the no cells' lower corners, which bound every state
of the cell by monotonicity [elementary]):

| grid (10 inputs) | yes / undecided / no cells | upper domain | exact | lower domain | wrong answers |
|---|---|---|---|---|---|
| $20 \times 14$ (Fig. 4) | 229 / 49 / 2 | 81.8 % | 94.8 % | 99.3 % | 0 |
| $280 \times 60$ (Fig. 5) | 15,749 / 314 / 737 | 93.8 % | 94.8 % | 95.7 % | 0 |

As in Fig. 5, the upper domain is almost the exact one on the fine grid. Thm. 3, checked
in its widened form: with the paper's $\alpha$ ($\alpha_{11} = \alpha_{12} = \alpha_{22} = 1$,
$\alpha_{21} = 0$) eq. (13) allows $\varepsilon = (4.571, 1.071)$ and $(0.5, 0.25)$, and every
cell won by $L_{\Sigma_\varepsilon}$ for the safe set is won by $U_\Sigma$ for the safe set widened
by $\eta$ (215 and 15,662 cells). Here the widened and the plain safe set give the same cells
of $U_\Sigma$ (the safe set is $X$ and the grid's top faces are its boundary), and no run of
$L_{\Sigma_\varepsilon}$ needs the extra state to win (below $G$ is truly safe).
With the printed leader range $[0, 15]$ m/s the upper abstraction wins nothing (erratum 10),
but the lower one still proves states unsafe: 12 and 2,678 no cells, lower domain 95.7 % and
84.1 % against the exact 82.2 %, no wrong answer. Figure:
`reproductions/results/arxiv2026_saoud_figs4_5.png` (`--plot`).

The comparison harness gives the same yes set as `ddma.lazy_monotone.safety` on its quick grid
(328 of 400 cells, no violation), as it should: both are the upper-sparse abstraction.

## Known issues (checked against the source)

- Sec. VI-B: the printed precisions satisfy eq. (13): $(7, 7)$ for $20 \times 14$ cells, and
  $(0.5, 0.5)$ for $280 \times 60$ (the paper fixes $\varepsilon$ first and then picks
  $\eta$). The smallest ones eq. (13) allows are $(4.571, 1.071)$ and $(0.5, 0.25)$; $(7, 7)$
  is loose, not wrong.
- Assumption 5 asks for a continuously differentiable $f$. The continuous-time right-hand
  side of eq. (29) jumps at $v = 0$ (braking stops at rest), and the paper never states the
  sampled map. Lemma 1 only needs the coordinatewise increment bounds
  $0 \le f_i(x + t e_j) - f_i(x) \le \alpha_{ij} t$; ddma's sampled map (Euler step, then
  $v \ge 0$) is continuous and piecewise $C^1$ with $\partial(-h^+)/\partial(-h) = 1$,
  $\partial(-h^+)/\partial v \in [0, \tau]$, $\partial v^+/\partial h = 0$,
  $\partial v^+/\partial v \in [0, 1]$, so the paper's $\alpha$ ($\alpha_{12} = 1 \ge \tau$)
  is valid and Thm. 3 applies [elementary].
- Thm. 1 carries a controller only when its inputs lie in the abstraction's input set, so the
  printed theorems give the no answer of Thm. 2 only for controllers with the finitely many
  abstract inputs; the text claims it for all controllers. ddma proves the claim as R-0077
  (new; see "Conditions of a no").
- The proof of Thm. 2 for several disturbance intervals ($M > 1$) needs a pair to be disabled
  when **one** interval's image leaves $X$; with eq. (6) read literally (disabled only when
  all images leave) the upper abstraction can keep a pair whose run leaves $X$ for some
  disturbance. ddma disables on any interval (module docstring).
- Thm. 3 widens the specification (see "The two abstractions"). Sec. VI-B calls Fig. 5
  "consistent with our theoretical results" without saying which specification; comparing the
  winning sets for the same safe set is right for the vehicle only because its safe set is $X$
  (not an error in the paper, a trap for a reader).
- The run constants of Sec. VI (leader speed, $\tau$) differ from the text: paper erratum 10.

## Not yet in ddma

The data-driven abstractions of Sec. V (Thms. 4, 5, Prop. 2, Figs. 8-10), the 3-D example of
Sec. VI-C (Figs. 6-7), reach-avoid and other lower-closed temporal specifications, and the
refine step on adaptive grids (Assumption 4 for non-uniform cells) are listed in
`docs/REPRODUCTION.md` (Not yet reproduced).
