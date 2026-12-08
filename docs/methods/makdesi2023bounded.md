# Bounded-derivative abstraction of a known system (Makdesi 2023, Ch. 3)

**Source:** `makdesi2023thesis` (PhD thesis, Université Paris-Saclay, 2023), Chapter 3,
Secs. 3.1-3.1.2 (Def. 8, Props. 7, 10, 11, eqs. (3.3)-(3.5), (3.10)-(3.11),
(3.24)-(3.27)), read at the source (the thesis PDF) on 2026-12-08; TAC 2024
(`makdesi2024datadriven`), Sec. III-C, Prop. 8 for the two-matrix form. **Code:**
{mod}`ddma.jacobian_image` (MATLAB `ddma.jacobian_box`,
`ddma.build_jacobian_bound_abstraction`); comparison methods
`ddma.jacobian_image.points`, `ddma.jacobian_image.lp` (model task),
`ddma.jacobian_image.safety` (invariant-set task) and `ddma.jacobian_image.reach`
(reach-avoid task), all on the model track; reproduction `reproductions/thesis_ch3_model.py`.

The thesis builds over-approximations of a map with bounded partial derivatives from
**measured data** ({class}`~ddma.BoundedDerivativeModel`, approaches 1-5). This page is the
**model-based parent** of those methods: the same bounds, with the map known, so that the
data are exact values of $f$ at points ddma chooses. It is ddma's use of the thesis' results
(the thesis does not state a model-based version); every bound below is a thesis bound for
a particular data set. Comparing parent and child gives the "price of data" of the
data-driven methods.

## System class

A discrete-time system (or a static map, with $z$ alone)

$$x^+ \in f(x, u) + W, \qquad W = [\underline w, \overline w] \subseteq \mathbb R^{n_x},$$

with $f$ **known** (it can be evaluated) and differentiable, and its partial derivatives in
known intervals (the Jacobian bounds of the [Concepts](../getting-started/concepts.md)
page; any sign)

$$\frac{\partial f}{\partial x} \in [\underline A, \overline A], \qquad
\frac{\partial f}{\partial u} \in [\underline B, \overline B] \quad\text{entrywise},$$

on every box used (for an abstraction: on the cells times the inputs). With
$z = (x, u)$ ddma writes $J = [A \;\, B]$, $\partial f/\partial z \in [\underline J,
\overline J]$. The thesis' (3.1) writes $F(z) = f(z) + D$; ddma's $W$ is its $D$.
Inputs are finitely many points (as for the other parents, [Reissig et al.
2017](reissig2017.md) and [Coogan and Arcak 2015](coogan2015.md)), or boxes (then
$[\underline B, \overline B]$ is needed).

## The bound

**Growth cone** ([makdesi2023thesis] Def. 8 and Prop. 7). For a point $p$ with known value
$f(p)$ and any $z$ (the mean value theorem along the segment):

$$f_i(z) \le f_i(p) + \sum_j \begin{cases} \overline J_{ij} (z_j - p_j) & z_j \ge p_j \\
\underline J_{ij} (z_j - p_j) & z_j < p_j \end{cases}$$

and the lower cone with $\underline J$ and $\overline J$ swapped. (The thesis prints
(3.3)-(3.5) with the slopes and the sign of $z - p$ exchanged, which agrees with this form
only for symmetric bounds $\underline J = -\overline J$; the proof of Prop. 7 and Fig. 3.4
use the form above. See Known issues.)

**Box bound** (eqs. (3.10)-(3.11), Prop. 10). On a box $[\underline z, \overline z]$ that
contains $p$, the cone is largest at a vertex, chosen coordinate by coordinate:

$$\overline y_i = \min_{p \in P} \Big( f_i(p) + \sum_j \max\big(
\max(\overline J_{ij}, 0)(\overline z_j - p_j),\ \max(-\underline J_{ij}, 0)(p_j -
\underline z_j) \big) \Big),$$

$$\underline y_i = \max_{p \in P} \Big( f_i(p) - \sum_j \max\big(
\max(-\underline J_{ij}, 0)(\overline z_j - p_j),\ \max(\overline J_{ij}, 0)(p_j -
\underline z_j) \big) \Big),$$

and $f([\underline z, \overline z]) + W \subseteq [\underline y + \underline w,
\overline y + \overline w]$. Prop. 10 proves this for any data set (here $P$ with the exact
values, noise set $D = \{0\}$); adding $W$ is a Minkowski sum [elementary].
{meth}`JacobianBoundImage.box_image <ddma.jacobian_image.JacobianBoundImage.box_image>`
evaluates it.

- `points_per_axis` chooses $P$: a uniform grid of $r$ points per non-degenerate axis, ends
  included. $r = 2$: the vertices, where the formula is eqs. (3.26)-(3.27) with
  $\sigma_1(v) = f(v)$ (exact data at the vertices are the optimal vertex values (3.20)-(3.21)).
  $r = 3$ (the default) adds the edge midpoints and the centre; for an entry with symmetric
  bounds $[-a, a]$ the centre's cone spreads $a$ times half the width on each side, the
  vertices' cones the full width, so this halves that part of the bound. Each value of
  $r$ is the same theorem for another data set.
- `final="lp"` (eqs. (3.24)-(3.25)): the exact $\max_{z}\min_{v}$ of the $2^d$ vertex
  cones, which are affine on the box (the sign of $z_j - v_j$ is fixed there). One small
  linear program per output, bound and box ({func}`ddma._box_lp.max_min_affine`, certified
  through the dual), capped by the point bound. Never looser than the vertex bound.

**Relation to other bounds** (each [elementary], checked in `tests/test_jacobian_image.py`):

- *Two-matrix form* (TAC 2024 Prop. 8; thesis Prop. 9, eqs. (3.8)-(3.9), approach 1).
  With exact values it bounds $f$ on the box by the cones of the two corners
  $\underline z$, $\overline z$ only, so it is never tighter than the point bound with
  $r \ge 2$, and strictly looser on some boxes of the thesis' example.
- *Mixed-monotone bound* (Coogan and Arcak 2015, Thm. 1 with the decomposition of Prop. 1).
  When every entry of $[\underline J, \overline J]$ has one sign, the best vertex of each
  output is the corner $z^i$ of their Prop. 1, so for $r \ge 2$ the point bound **equals**
  their two-point bound, the tightest box (their Prop. 2) (new observation, elementary;
  the harness gives identical transitions on the three sign-stable entries). The
  bounded-derivative bound also covers Jacobian bounds of both signs, which Prop. 1 does
  not.
- *Data-driven children.* The data-driven growth models fitted on exact samples of the
  same map are never tighter (test with 20,000 samples); with dense data they reach the
  parent (reproduction below).

## Abstraction and relation

{func}`ddma.jacobian_image.build_jacobian_bound_abstraction` calls
{func}`ddma.symbolic.build_box_abstraction`: for each cell $q$ of a grid on $X$ and each
input point $u$, the box above; the successors are the closed cells meeting it; a pair
whose box leaves $X$ is disabled. With each state related to the cell that locates it,
this is a feedback refinement relation from the concrete system to the abstraction
(`reissig2017feedback`, Def. V.2, as in Thm. VIII.4; disabling inputs keeps it, Prop. VII.1)
[elementary], as for the other two parents. `cells_may_leave_X=True` accepts a grid whose
box contains $X$ (a centred grid, as in the vehicle reach-avoid entries), when the Jacobian
bounds hold on all its cells. Controllers of the abstraction refine through the quantizer
(Reissig et al. 2017, Thm. VI.3); {func}`ddma.jacobian_image.safety_controller` computes
the maximal safety controller (Tabuada 2009, Thm. 6.6), {func}`ddma.reach_avoid` the
reach-avoid one (Thm. 6.10).

## Guarantee type

Deterministic (confidence 1), conditional on the assumption `jacobian_bounds` (the bounds
and $W$ hold on the boxes used). Claims: {class}`~ddma.core.ModelContainment` for
{class}`~ddma.jacobian_image.JacobianBoundImage` (every value of $f + W$ on a box lies in
its image), {class}`~ddma.core.RelationHolds` (feedback refinement) for the abstraction,
{class}`~ddma.core.SpecificationSatisfied` for controllers. No new results are used
(theory register: none); the statements marked [elementary] are one-line arguments.

## Complexity

Not stated in the source for this use (derived, new): $r^d$ evaluations of $f$ per box
($d$ non-degenerate coordinates) plus $O(r^d\, n_x d)$ arithmetic; for a grid abstraction
$|Q|\,|P|$ boxes. Points shared by neighbouring cells are evaluated again (a shared grid
would need about $(r-1)^{n_x} \prod_j K_j$ evaluations per input). `final="lp"` adds
$2 n_x$ linear programs ($d + 1$ variables, $2^d$ constraints) per box.

## Reproduction

The thesis reports only data-driven results. `reproductions/thesis_ch3_model.py` (numbers
pinned in `reproductions/expected/thesis_ch3_model.txt`, test in
`tests/test_jacobian_image.py`) runs the Sec. 3.4 example ($f(z) = \cos z_1 + 0.5 \cos
z_2$, $W = [-0.1, 0.1]$, bounds $[-1, 1]$ and $[-0.5, 0.5]$, the TAC partition with
$51 \times 51$ cells) with the map known:

| bound | $\mu$ |
|---|---|
| model, vertices ((3.26)-(3.27)) | 2.267 |
| model, LP ((3.24)-(3.25)) | 1.933 |
| model, 3 points per axis | 1.933 |
| data, approach 4 "growth", $10^7$ points (`reproductions/thesis_ch3.py`) | 2.305 |
| data, approach 5 "lin_growth", $10^7$ points | 1.966 |

The data-driven values decrease towards the model values as data are added
($10^3$, $10^4$, $10^5$ points: 3.10, 2.64, 2.44 for approach 4), and stay above them: the
model-based bound is the limit of the thesis' Fig. 3.6. On the Fig. 3.9 cell counts the
model values fall from 16.3 (36 cells) to 2.29 (2,500 cells) for the vertices, from 12.3 to
1.95 for the LP. All are sound on $2 \cdot 10^5$ random points.

## In the comparison harness

Quick preset (`python -m ddma.comparison`; model track):

- maps: on `scalar_map_thesis` $\mu$ = 3.52 (`ddma.jacobian_image.points`, $r = 3$) and
  3.48 (`ddma.jacobian_image.lp`), against 4.81 and 3.87 for the data-driven approaches 4
  and 5 with $10^4$ points; on the monotone `scalar_map_tac` both give 7.81 (data-driven
  8.69).
- safety (`ddma.jacobian_image.safety`): identical to `ddma.mixed_monotone.sign_stable` on
  `acc2d_l4dc` (0.905), `lotka_volterra_2d_euler` and `thermal_two_zone` (1.0); where the
  Jacobian changes sign it runs where the mixed-monotone method cannot: `lorenz_tac` 0.56
  (data-driven `ddma.symbolic.bounded_derivatives` 0.41), `lotka_volterra_2d` 0.504
  (0.437).
- reach-avoid, `vehicle_reach_course`, full preset: 23.4 % of the cells won, exactly as the
  data-driven `ddma.symbolic.bounded_derivatives.reach` (the Ajeleye run's data are dense
  enough to reach the parent), against 90.9 % for the growth-bound reference
  `ddma.symbolic.flow_bound`. The gap is the global Jacobian bounds over $U$ (the
  dependence on the heading is zero at speed 0 but bounded by its worst case); with $r = 2$
  (vertices only) the method wins only 4.0 %.

## Known issues

- **Thesis eqs. (3.3)-(3.5) sign convention** (minor): as printed the cone adds
  $-\underline J_{ij}|z_j - p_j|$ above the data point, where the bound needs
  $+\overline J_{ij}|z_j - p_j|$; correct only for symmetric bounds (counterexample
  $f(z) = 2z$, $\underline J = \overline J = 2$, data $(0, 0)$: (3.3) gives $-2$ at
  $z = 1$). The proof of Prop. 7 and Fig. 3.4 use the correct form, and so does ddma. The
  same form recurs in (3.22)-(3.27).
- **Thesis Algorithm 1, lines 9-10** (minor): the update of $\overline\sigma_1$ uses a max
  of lower-bound terms and line 10 updates $\underline\sigma_1(q^\star)$; Prop. 11, eqs.
  (3.22)-(3.23), give the intended min/max form (typos).

Both are logged in the project's errata of Anas's papers.

## Gaps and next steps

- The Jacobian bounds are global over the inputs; bounds per input point (or input cell)
  would close most of the gap to the growth-bound reference on the vehicle (research idea,
  not done).
- MATLAB has the point bound only (no `final="lp"`).
- A shared evaluation grid would cut the evaluations by about $2^{n_x}$ for $r = 3$.
- Measurement errors, other relations (approximate (bi)simulation) and continuous-time
  systems directly (here only their sampled maps) are not covered.
