# Sets in the core: boxes, zonotopes, polytopes

ddma's core asks a set for one thing, a membership test (`contains`); everything else is an
optional capability that a kernel asks for with {func}`ddma.core.has` (Concepts page, core
interface spec of 6 Dec 2026). Three set instances exist today:

| set | class | representation | source |
|---|---|---|---|
| box $[\underline{x}, \overline{x}]$ | {class}`~ddma.core.Box` | two corners | |
| zonotope $\{c + G a : a \in [-1, 1]^p\}$ | {class}`~ddma.core.Zonotope` | centre and generators | `althoff2021set`, Def. 3 |
| polyhedron $\{x : \mathsf{H} x \le \mathsf{k},\ \mathsf{H}_{=} x = \mathsf{k}_{=}\}$, polytope $\operatorname{hull}(V(X))$ | {class}`~ddma.core.Polytope` | H-representation, vertices on demand | `belta2017formal`, App. A.1, Def. A.5, eqs. (A.1)-(A.3) |

Each converts exactly to a polytope with {func}`~ddma.core.as_polytope` (a box by its
facets, a zonotope as the hull of the $2^p$ points $c + G s$, $s \in \{-1, 1\}^p$, by
`belta2017formal` eq. (A.4)). A finite set of points is **not** converted (its convex hull is
a different set).

Capabilities: `Euclidean` (all), `BoxBounded` (all non-empty), `Sampleable` (bounded),
`MeetsBoxes` (zonotope, polytope; grid abstractions use it to drop cells a successor set
cannot reach), and `SupportFunction` (all three; new with the polytopes):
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
| support function, box hull | `support`, `box_hull` | LP | [elementary] |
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
successor set *may* reach a cell. `contains_set` compares support values from linear
programs, whose error (about $10^{-7}$) can go either way; for a decision that a set is
*inside* another, pass a negative `tol` (a margin), and keep in mind that an inclusion in a
set with equality rows then only holds exactly. `difference` drops pieces thinner than the
tolerance. Exact rational arithmetic (as in cdd) is not used; a method whose
guarantee needs it should say so on its page.

## What wave 5 needs, checked

| method (catalogue #, milestone) | needs | where in the source | in ddma |
|---|---|---|---|
| Yordanov et al. 2012, PWA systems (#25, M3.6; read in `belta2017formal`, Ch. 7-9, which presents it) | $\mathrm{Post}(X_l) = A_l X_l \oplus P_l$, intersection and emptiness, $\mathrm{Post} \not\subseteq X$, $\mathrm{Pre}$ through $A^{-1}$ applied to the source's "Minkowski difference" $X \oplus (-P)$, refinement of states by set difference, the test $0 \in \mathrm{Post} \oplus (-X_{l'})$, Chebyshev ball, admissible inputs from the vertices of $X_l$ | eqs. (7.3)-(7.5), Sec. 7.1 (Algs. 5-6), Ch. 8 eq. (8.12), Prop. 9.1 eq. (9.6), eq. (9.9) | all; Prop. 9.1 uses strict inequalities ($Hx < K$), so ddma's closed rows give a superset of the admissible inputs there |
| Kloetzer and Belta 2008, control to facets (#24, M3.5) | partition of a polytope by linear predicates (open half-spaces) into full-dimensional cells, V- and H-representations, vertices, facets and their normals, cells that share a facet, linear programs at the vertices; triangulation only as an alternative | Secs. II-A, IV-A, IV-B, VI, VII (read in the TAC text) | all; the method added `arrangement_cells` (cells and their signs) and `Polytope.triangulation` (pulling, on the polytope's own vertices); shared facets come from flipping the signs of the propositions whose hyperplane holds the facet |
| Tabuada and Pappas 2006, linear systems (#23, M3.4) | semi-linear sets: unions, intersections, complements of half-spaces, so unbounded sets and strict inequalities | Def. 2.11, Sec. V | closed polyhedra, unbounded allowed; unions through {class}`~ddma.core.UnionSet`; **strict inequalities not yet** |
| van der Schaft 2004, Megawati and van der Schaft 2018 (#4, #5) | linear subspaces (bisimulation relations of linear systems and DAEs), not polytopes | | not here (linear algebra) |
| Alanwar et al. 2023 (#12, M3.3) | matrix zonotopes, constrained zonotopes | | not yet; a constrained zonotope is a polytope, so it can convert through this class |

## Open

- Strict inequalities (open faces) for semi-linear sets and half-open partition cells.
- Rays of unbounded polyhedra; Fourier-Motzkin projection and Minkowski sums of unbounded
  sets.
- MATLAB parity (MPT's `Polyhedron` is the natural counterpart; `to_dict` writes its
  fields).
- Grid kernels accept a successor set that `MeetsBoxes` today only through the outside-tool
  oracles; polytope successors reach them the same way when a method needs it.
