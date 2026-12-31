# Sets in the core: boxes, zonotopes, polytopes, constrained and matrix zonotopes

ddma's core asks a set for one thing, a membership test (`contains`); everything else is an
optional capability that a kernel asks for with {func}`ddma.core.has` (Concepts page, core
interface spec of 6 Dec 2026). Four set instances of $\mathbb{R}^n$ exist today, plus sets
of matrices:

| set | class | representation | source |
|---|---|---|---|
| box $[\underline{x}, \overline{x}]$ | {class}`~ddma.core.Box` | two corners | |
| zonotope $\{c + G a : a \in [-1, 1]^p\}$ | {class}`~ddma.core.Zonotope` | centre and generators | `althoff2021set`, Def. 3 |
| polyhedron $\{x : \mathsf{H} x \le \mathsf{k},\ \mathsf{H}_{=} x = \mathsf{k}_{=}\}$, polytope $\operatorname{hull}(V(X))$ | {class}`~ddma.core.Polytope` | H-representation, vertices on demand | `belta2017formal`, App. A.1, Def. A.5, eqs. (A.1)-(A.3) |
| constrained zonotope $\{c + G \xi : \|\xi\|_\infty \le 1,\ A \xi = b\}$ | {class}`~ddma.core.ConstrainedZonotope` | centre, generators, constraints | `scott2016constrained`, Def. 3 |
| matrix zonotope $\{C + \sum_i \beta_i G_i : |\beta_i| \le 1\}$ | {class}`~ddma.core.MatrixZonotope` | centre matrix, generator matrices | `alanwar2023datadriven`, Def. 2 |
| constrained matrix zonotope, the same with $\mathsf{A} \beta = \mathsf{b}$ | {class}`~ddma.core.ConstrainedMatrixZonotope` | as above, constraints vectorised | `alanwar2023datadriven`, Def. 5 |

Each converts exactly to a polytope with {func}`~ddma.core.as_polytope` (a box by its
facets, a zonotope as the hull of the $2^p$ points $c + G s$, $s \in \{-1, 1\}^p$, by
`belta2017formal` eq. (A.4)). A finite set of points is **not** converted (its convex hull is
a different set).

A constrained zonotope converts exactly to a polytope and back (`to_polytope`,
{func}`~ddma.core.as_constrained_zonotope`); a zonotope or a box is a constrained zonotope
without constraints.

Capabilities: `Euclidean` (all), `BoxBounded` (all non-empty), `Sampleable` (box, zonotope,
bounded polytope; not yet constrained zonotopes), `MeetsBoxes` (zonotope, polytope,
constrained zonotope; grid abstractions use it to drop cells a successor set cannot reach),
and `SupportFunction` (all four; new with the polytopes):
$h_S(d) = \sup_{s \in S} d^\top s$, which the Pontryagin difference and the inclusion test
need from the other set.

## Polytopes (roadmap M3.1b)

**Representation.** The rows $\mathsf{H}, \mathsf{k}$ (and optional equality rows
$\mathsf{H}_{=}, \mathsf{k}_{=}$) are what is stored; the vertices $V(X)$ are computed on
first use (Qhull's half-space intersection, inside the affine hull) and cached, and
{meth}`~ddma.core.Polytope.from_vertices` builds the rows of a hull (Qhull). Two
generalisations of the source's definition leave room to grow: equality rows give
lower-dimensional sets (the image of a polytope under a singular map, a segment, a point),
and missing rows give unbounded polyhedra (half-spaces, the semi-linear sets of Tabuada and
Pappas 2006). Methods that need a bounded set say so and raise `ValueError` otherwise.

The sans-serif $\mathsf{H}, \mathsf{k}$ follow the source's $H, K$ and stay apart from the
output map $H$ and the number of data points $K$ of the notation table.

**Operations.** Each docstring names its source; [elementary] marks a step that follows in a
line from the definitions (the line is in the docstring).

| operation | method | exact? | source |
|---|---|---|---|
| membership, emptiness, boundedness | `contains`, `is_empty`, `is_bounded` | up to the tolerance | definition |
| support function | `support` | LP | [elementary] |
| box hull | `box_hull` | LP, checked in exact arithmetic | `guilbeau2017review`, eqs. (2), (5); [elementary] |
| vertices, facets, redundant rows | `vertices`, `facets`, `minimal` | Qhull, LP | `belta2017formal`, eq. (A.1) |
| intersection | `intersection` | yes | rows stacked |
| affine pre-image $\{x : Ax + b \in X\}$ | `affine_preimage` | yes, any $A$ | `belta2017formal`, eqs. (A.6)-(A.7) |
| affine image $AX + b$ | `affine_image` | yes | invertible $A$: [elementary]; otherwise hull of vertex images, eq. (A.4) |
| projection onto coordinates | `projection` | bounded sets | eq. (A.4) with a selection matrix |
| Minkowski sum $X \oplus Y$ | `minkowski_sum` | bounded sets | Def. A.7; hull of vertex sums [elementary] |
| reflection $-X$; the source's "Minkowski difference" $X \oplus (-Y)$ | `reflect` | yes | Def. A.8 |
| Pontryagin difference $X \ominus W = \{x : x + W \subseteq X\}$ | `pontryagin_difference` | yes | rows $h_i^\top x \le k_i - h_W(h_i)$ [elementary] |
| inclusion $Y \subseteq X$ | `contains_set` | up to the tolerance | $h_Y(h_i) \le k_i$ [elementary] |
| set difference $X \setminus Y$ | `difference` | cover by closed pieces | Def. A.6; pieces [elementary, new statement] |
| Chebyshev ball | `chebyshev_ball` | LP | Def. A.9; LP [elementary] |
| meets a box | `meets_boxes` | LP | definition |
| volume | `volume` | Qhull | |

Two names to keep apart: `belta2017formal` (Def. A.8) calls $X \oplus (-Y)$ the Minkowski
difference and notes it differs from the Pontryagin difference; ddma calls the first
`minkowski_sum(Y.reflect())` and the second `pontryagin_difference`.

**Set difference.** With the rows $h_j^\top x \le k_j$ of $Y$ (an equality as two rows),
piece $j$ is $X \cap \{h_j^\top x \ge k_j\} \cap \{h_i^\top x \le k_i,\ i < j\}$; a piece on
which $h_j^\top x - k_j$ never exceeds 0 is dropped. The pieces cover $X \setminus Y$ (a
point of $X \setminus Y$ violates a first row $j$ and lies in piece $j$), each piece lies in
the closure of $X \setminus Y$ (a convex piece that has points with $h_j^\top x > k_j$ is
the closure of those points), and two pieces meet only on a hyperplane of $Y$. This is the
usual construction; ddma has not found it stated with these three properties in a source,
so it is marked new and elementary.

**Numerics and soundness.** Floating point throughout: linear programs by SciPy's HiGHS and
Qhull through SciPy (the optional extra `ddma[lp]`). `contains` allows a relative $10^{-9}$ per row
and `meets_boxes` errs only towards True (by that and by the linear program's feasibility
tolerance, about $10^{-7}$ in HiGHS): the safe side when the test decides whether a
successor set *may* reach a cell. `contains_set` compares proven support values, which are never
too small, with a tolerance; for a decision that a set is *inside* another, pass a negative
`tol` (a margin), and keep in mind that an inclusion in a set with equality rows then only
holds exactly. `difference` drops pieces thinner than the tolerance. Exact rational arithmetic
checks the answers of `box_hull`, `support` and `is_empty`; a method whose guarantee needs it
elsewhere should say so on its page.

`box_hull` and `support` hold every point of the set as stored, also with coefficients near $10^{-9}$, which
HiGHS takes for zero. The linear programs only propose multipliers $y \ge 0$, $\mu$; with
$r = \pm e_j - \mathsf{H}^\top y - \mathsf{H}_{=}^\top \mu$ the side of the box is
$y^\top \mathsf{k} + \mu^\top \mathsf{k}_{=} + \max r^\top x$, evaluated in fractions and
rounded outward (`guilbeau2017review`, eqs. (2) and (5); [elementary: linear programming
duality]). Bounds of $x$ for the last term come from the same multipliers, by an argument given with its
proof in `ddma.core.geometry._lp_bounds` (elementary; not found in a source). Solver errors can
only make the box larger, or infinite. A set made with `from_vertices` has the smallest box around
the points given.

`is_empty` says "empty" only with multipliers $y \ge 0$, $\mu$ for which
$y^\top \mathsf{k} + \mu^\top \mathsf{k}_{=} + \max r^\top x < 0$ with
$r = -\mathsf{H}^\top y - \mathsf{H}_{=}^\top \mu$, again in fractions: a point of the set would make
the left side at least 0 [elementary; Farkas' lemma. Checking such a certificate after the solver
is known from `neumaier2004safe`]. `meets_boxes` answers False only with the same proof. So
$\{10^{-10} x \le -1, -x \le 10^{11}\}$, the interval $[-10^{11}, -10^{10}]$, is not empty, although HiGHS
finds no point in it. A set that misses by less than the solver's tolerance can still count
as not empty. `vertices` and `chebyshev_ball` are Qhull's and the solver's own answers: keep
the numbers of a set between about $10^{-4}$ and $10^4$ when you rely on them.

## Zonotopes, constrained zonotopes and matrix zonotopes (for roadmap M3.3)

Alanwar et al. 2023 (`alanwar2023datadriven`) propagate reachable sets of a system whose
model is only known to lie in a set of matrices consistent with noisy data:
$\hat R_{k+1} = \mathcal{M}_\Sigma (\hat R_k \times U_k) + Z_w$ (Alg. 1), with constrained
matrix zonotopes and constrained zonotopes in Algs. 2-3. The sets and operations it uses are
in the core; the method itself is its own thread.

**Zonotopes** ({class}`~ddma.core.Zonotope`, notation $\langle c, G \rangle$ of the source):

| operation | method | exact? | source |
|---|---|---|---|
| linear and affine map $LZ = \langle Lc, LG \rangle$ | `linear_map`, `affine_map`, `translate`, `reflect` | yes | `alanwar2023datadriven`, Sec. II-A |
| Minkowski sum $\langle c_1 + c_2, [G_1\ G_2] \rangle$ | `minkowski_sum` | yes | eq. (2) |
| Cartesian product | `cartesian_product` | yes | eq. (3) |
| box as zonotope | `from_box` | yes | [elementary] |
| intersection, with a half-space | `intersection`, `intersect_halfspace` | yes, a constrained zonotope | see below |
| membership by linear program | `contains(x, exact=True)` | LP | `scott2016constrained`, eq. (20) |
| polytope | `to_polytope` | yes | `belta2017formal`, eq. (A.4) |

**Constrained zonotopes** ({class}`~ddma.core.ConstrainedZonotope`):

| operation | method | exact? | source |
|---|---|---|---|
| linear and affine map | `linear_map`, `affine_map`, `translate`, `reflect` | yes | `scott2016constrained`, Prop. 1, eq. (11) |
| Minkowski sum | `minkowski_sum` | yes | eq. (12) |
| generalized intersection $\{z \in Z : Rz \in Y\}$ | `intersection(Y, R)` | yes | eq. (13) |
| intersection with a polytope | `intersection(P)` | yes | half-spaces one by one, equalities by eq. (13) |
| half-space $\{h^\top x \le f\}$ | `intersect_halfspace` | yes | `raghuraman2022setoperations`, Thm. 1, eqs. (5), (10) |
| Cartesian product | `cartesian_product` | yes | [elementary] |
| from a bounded polytope | `from_polytope` | yes | `scott2016constrained`, Thm. 1, eq. (21) |
| to a polytope | `to_polytope` | yes (at most 16 generators) | image of the factor polytope |
| emptiness, membership | `is_empty`, `contains` | LP | Prop. 2, eqs. (19)-(20) |
| factor bounds $[\xi^L, \xi^U]$ | `factor_bounds` | LP | eqs. (25)-(26) |
| support function, box hull | `support`, `box_hull` | LP | [elementary]; Sec. 5 |
| meets a box | `meets_boxes` | LP | definition |

Membership, emptiness, boxes: `contains` answers no only with a proof, a direction $y$ with
$y r > \|y M\|_1$, where $M = [G; A]$ and $r = [x - c; b]$ stack the equations of the set (then
no $\|\xi\|_\infty \le 1$ solves $M \xi = r$) [elementary]. A linear program proposes $y$; the
inequality is checked on the data of the set, with a small slack in each equation: $10^{-7}$,
plus $10^{-12}$ times its numbers and, for constraints, $10^{-14}$ times the largest number of the
set (and with the factor $1 + $ `tol` on $\|y M\|_1$, `tol` $= 10^{-9}$ by default). So the answer
errs only towards yes for the set as stored. Scale sets with numbers near $10^{-7}$ up first: the
slack covers them. When equations nearly depend on each other, a point accepted by mistake can be
further away than the slack.

`is_empty` and `meets_boxes` follow the same rule: "empty" and "does not meet the box" need such a
proof, with the bounds of the box in place of $x$ and without `tol`. The values from `support` and
`factor_bounds` are the solver's own: keep the numbers of a set between about $10^{-4}$ and $10^4$ when
you rely on them. `box_hull` evaluates its sides on the data, as bounds for every point:
$g\xi \le y b + \|g - yA\|_1 + \sum_i |y_i| e_i$ for every row vector $y$ and every $\xi$ that meets
constraint $i$ up to $e_i$ [elementary: linear programming duality], so solver errors can only make
the box larger.

Here $e_i$ is the rounding in constraint $i$, an estimate that each set keeps and every operation
passes on: 1e-14 times the numbers the constraint was computed from. It matters when a constraint is
the small difference of large numbers, for example after a cut far from the origin or when two
constraints nearly depend on each other. `intersect_halfspace` keeps a set that the plane only
touches. `reduce` does not solve for a factor a constraint that is mostly rounding: it keeps it as it
is or, when `max_constraints` asks for fewer, drops it, which gives a larger set. A constraint that
repeats the others up to a relative 1e-10 is dropped. The result contains every point of the set up to
rounding: a step may move a point by at most the slack that `contains` allows.

Half-space intersection: the source asks that the zonotope $\{c + G\xi\}$ meet the
hyperplane; its proof uses this only for $d_m \ge 0$, so ddma applies the formula whenever
$d_m \ge 0$ and returns the empty set when $d_m < 0$ (the whole zonotope is then beyond the
hyperplane) [elementary: the proof unchanged]. Raghuraman and Koeln's Example 1 is a test.

**Matrix zonotopes** ({class}`~ddma.core.MatrixZonotope`,
{class}`~ddma.core.ConstrainedMatrixZonotope`). The constraints of Def. 5,
$\sum_i \beta_i A_i = B$, are stored as $\mathsf{A}\beta = \mathsf{b}$ with columns
$\mathrm{vec}(A_i)$ and $\mathsf{b} = \mathrm{vec}(B)$ (`from_matrix_constraints` builds
them from the source's matrices); this also allows constraints that are not one matrix
equation.

| operation | method | exact? | source |
|---|---|---|---|
| $L\mathcal{N}$, $\mathcal{N}R$ | `left_multiply`, `right_multiply` | yes | `alanwar2023datadriven`, Prop. 1, eq. (13); right side [elementary] |
| $\mathcal{N}_1 + \mathcal{N}_2$, $\mathcal{N} + X$ | `minkowski_sum` | yes | Prop. 1, eq. (14) |
| $\mathcal{N} S = \{Xs\}$ for a (constrained) zonotope, box or vector $S$ | `times` | enclosure | Prop. 2, eqs. (15)-(21) |
| noise matrix from $Z_w$ | `MatrixZonotope.from_zonotope_columns` | yes | eqs. (8)-(10) |
| membership, interval matrix, polytope | `contains`, `interval_matrix`, `to_polytope` | LP; enclosure; yes | vectorised set; interval matrices: `alanwar2021matrix`, Def. 3 (no formula there; ours [elementary]) |

The product `times` has centre $Cc$ and generators $G_i c$, $CG$ and
$\bar d_{ij} G_i g_j$, where $\bar d_{ij}$ is the largest $|\beta_i \xi_j|$ over the factor
bounds of both sets (eq. (17)); with no constraints $\bar d_{ij} = 1$ and the result is a
zonotope (the source prints no formula for Alg. 1, line 4; ddma reads it as Prop. 2
without constraints). Factor bounds from linear programs are widened outward by $10^{-6}$
so that rounding cannot shrink $\bar d_{ij}$, and further when the rounding of the set's constraints asks for it. Remark 4 of the source calls this product
exact; read literally it is not (the set of products is bilinear and in general not
convex), and the formula is an enclosure, because the factor $\beta_i \xi_j$ is treated as
free: for $\{1 + \beta\}$ times
$\{1 + \xi\}$ in one dimension the products fill $[0, 4]$ and the result is $[-2, 4]$ (a
test). Soundness (every product inside) is Prop. 2 and is tested on samples.

**Order reduction** ({mod}`ddma.core.geometry.zonotope_reduction`). Every method returns a
superset with fewer generators (and, for constrained zonotopes, fewer constraints); the
methods are interchangeable behind one interface, `Zonotope.reduce(order, method=...)` and
`ConstrainedZonotope.reduce(order, max_constraints=..., method=...)`, and new ones are added
with `register_zonotope_reduction(name, fn, source)`.

| method | what it does | source |
|---|---|---|
| `"girard"` (default) | keep the $m - n$ generators with the largest $\|g\|_1 - \|g\|_\infty$, replace the others by their interval hull $\mathrm{diag}(\sum_i \lvert g_i\rvert)$ | `girard2005reachability`, Sec. 3.4 (one order at a time: the $2n$ smallest); general form `kopetzki2017methods`, Sec. II-A, eqs. (2)-(4) |
| `"combastel"` | the same with the Euclidean norm | `combastel2003state`, Sec. 3.2, eqs. (18)-(22) |
| `"pca"` | the boxed part $Z_1$ becomes $U\,\mathrm{IH}(U^\top Z_1)$, $U$ from the SVD of $X^\top X$, $X = [G_1\ {-G_1}]^\top$ | `kopetzki2017methods`, Sec. III-A, Algorithm 2 (higher orders split as in Sec. II-A) |
| constrained: rescaling | factors rescaled to interval enclosures from Algorithm 1 (exact) | `scott2016constrained`, Sec. 4.1, Prop. 4, eq. (24); Appendix, Algorithm 1 |
| constrained: constraint elimination | one constraint and one factor removed per step: drop the bound $\lvert\xi_j\rvert \le 1$ and solve a constraint for $\xi_j$; exact when the bound is implied ($r_j = 0$), otherwise $j$ minimises the Hausdorff estimate $H_j^*$ | Sec. 4.2, Prop. 5, eqs. (27)-(29); Appendix, eqs. (A.6)-(A.7) |
| constrained: generator reduction | any zonotope method above on the lifted zonotope $\langle [c; -b], [G; A] \rangle$ | Sec. 4.3, eq. (30), Prop. 3 |
| volume | $2^n \sum \lvert\det\rvert$ over all $n$-subsets of generators | `gover2014congruence`, Prop. 3.1 (segments $[0, g]$; the $2^n$ [elementary]) |

The constrained-zonotope order is the degrees-of-freedom order $(p - n_c)/n$; after
generator reduction at least $n + n_c$ generators remain (the lifted zonotope has dimension
$n + n_c$). Not implemented: the exhaustive-search and optimisation methods of
`kopetzki2017methods` (ExSe, NSe, LineCl, HybridPC, CoOpt), the Chisci-based reduction of
`scott2016constrained` (Appendix) compared in `yang2018comparison` (only its abstract read),
and the exact redundancy removal of `raghuraman2022setoperations`. Kopetzki et al.'s
Table I is reproduced for the box method and PCA (`reproductions/cdc2017_kopetzki.py`).

**Not yet.** Redundancy removal, sampling of constrained zonotopes, MATLAB parity (CORA's
`conZonotope`, `matZonotope` and `reduce` are the counterparts; `to_dict` writes their
fields).

## What wave 5 needs, checked

| method (catalogue #, milestone) | needs | where in the source | in ddma |
|---|---|---|---|
| Yordanov et al. 2012, PWA systems (#25, M3.6; read in `belta2017formal`, Ch. 7-9, which presents it) | $\mathrm{Post}(X_l) = A_l X_l \oplus P_l$, intersection and emptiness, $\mathrm{Post} \not\subseteq X$, $\mathrm{Pre}$ through $A^{-1}$ applied to the source's "Minkowski difference" $X \oplus (-P)$, refinement of states by set difference, the test $0 \in \mathrm{Post} \oplus (-X_{l'})$, Chebyshev ball, admissible inputs from the vertices of $X_l$ | eqs. (7.3)-(7.5), Sec. 7.1 (Algs. 5-6), Ch. 8 eq. (8.12), Prop. 9.1 eq. (9.6), eq. (9.9) | all; Prop. 9.1 uses strict inequalities ($Hx < K$), so ddma's closed rows give a superset of the admissible inputs there |
| Kloetzer and Belta 2008, control to facets (#24, M3.5) | partition of a polytope by linear predicates (open half-spaces) into full-dimensional cells, V- and H-representations, vertices, facets and their normals, cells that share a facet, linear programs at the vertices; triangulation only as an alternative | Secs. II-A, IV-A, IV-B, VI, VII (read in the TAC text) | all; the method added `arrangement_cells` (cells and their signs) and `Polytope.triangulation` (pulling, on the polytope's own vertices); shared facets come from flipping the signs of the propositions whose hyperplane holds the facet |
| Tabuada and Pappas 2006, linear systems (#23, M3.4) | semi-linear sets: unions, intersections, complements of half-spaces, so unbounded sets and strict inequalities | Def. 2.11, Sec. V | closed polyhedra, unbounded allowed; unions through {class}`~ddma.core.UnionSet`; **strict inequalities not yet** |
| van der Schaft 2004, Megawati and van der Schaft 2018 (#4, #5) | linear subspaces (bisimulation relations of linear systems and DAEs), not polytopes | | not here (linear algebra) |
| Alanwar et al. 2023 (#12, M3.3) | zonotopes, matrix zonotopes, constrained zonotopes and constrained matrix zonotopes; linear maps, Minkowski sums, Cartesian products, products of a (constrained) matrix zonotope with a (constrained) zonotope, interval hulls | Defs. 1-3, 5, eqs. (2)-(3), Props. 1-2, Algs. 1-6 | all, in the section above, with order reduction |

## Open

- Strict inequalities (open faces) for semi-linear sets and half-open partition cells.
- Rays of unbounded polyhedra; Fourier-Motzkin projection and Minkowski sums of unbounded
  sets.
- MATLAB parity (MPT's `Polyhedron` is the natural counterpart; `to_dict` writes its
  fields).
- Grid kernels accept a successor set that `MeetsBoxes` today only through the outside-tool
  oracles; polytope successors reach them the same way when a method needs it.
