# Coordinate frames and order cones in the core

Core change "frames and order cones": the core can describe a state space read in other
coordinates, a grid laid out in those coordinates, and orders given by any cone, not only by
an orthant. This page is the design: what is built, where each piece comes from, and what is
not built yet. No method uses it yet, so **no computed result changes**.

The mathematics is in two notes of the theory register, R-0050 (relations and guarantees
under a change of coordinates) and R-0051 (general order cones), both new and reviewed. This
page states only the published facts and the elementary steps the code relies on.

## What is built

| object | class | source | what it is |
|---|---|---|---|
| change of coordinates $\xi = \Phi(x)$ | {class}`~ddma.core.Frame` | design new; transfer table R-0050 | a forward map (always), optional inverse, derivative and inverse enclosure, and a kind |
| cell $\Phi^{-1}(B)$ of a box $B$ | {class}`~ddma.core.FrameCell` | `reissig2017feedback`, Prop. VII.1 (any cover by non-empty sets; for a lifting, cells with no point are related to no state, R-0050) | membership by the forward map; a parallelotope for a linear frame |
| grid in new coordinates | {class}`~ddma.core.FramePartition` | as above | a partition of the frame read as a partition of the state space; same cell numbers |
| order cone $\mathcal K$ | {class}`~ddma.core.OrderCone` | `hirsch2005monotone`, Sec. 2; `angeli2003monotone`, Sec. 2 | orthant, simplicial, polyhedral or general cone and its order $x \preceq_{\mathcal K} y$ |
| monotonicity test for interval Jacobians | {func}`~ddma.core.maps_cone` | `hirsch2005monotone`, Lemma 2.2; R-0051 | whether every Jacobian in the bounds maps one cone into another (sufficient for monotonicity) |
| sound labels of cells by sets | {meth}`~ddma.core.FramePartition.cell_tests`, {func}`~ddma.core.cell_set_tests` | elementary | inside and disjoint tests, exact for linear frames and polytopes |
| precision in a frame | {meth}`~ddma.core.Frame.pullback`, {meth}`~ddma.core.Frame.precision_factor` | R-0050 | the metric of the new coordinates read in the old ones, or a factor |

The requirement list of the cones study (R-0051, Sec. 9) maps onto these pieces as follows.

1. **Frame object.** `Frame.linear(M, b)` reads the kind off the matrix (identity, scaled
   permutation, linear, affine, lifting, projection); `Frame.from_maps` takes any map with a
   stated kind (diffeomorphism, homeomorphism, bijection). Separate frames can be used for
   states and inputs (`domain`, `codomain` of `jacobian_bounds`; `input_frame` of
   `transform_data`).
2. **Cells are not boxes.** A `FramePartition` offers the partition protocol (number of cells,
   cell of a point, cell as a set, cells meeting a set) but deliberately not the box capability
   `BoxCells`: its cells are boxes only in the frame (`frame_boxes`). Box hulls in the
   original space (`hull_boxes`) exist but overlap, so no box kernel picks them up by
   accident. An order interval of a cone is a set of its own (`OrderCone.interval`); cells and
   hull pairs stay separate.
3. **Order object.** `OrderCone` holds a membership test, the facet matrix and generators
   when known, and its class. Infimum and supremum exist only for orthant and simplicial
   cones (`is_lattice`).
4. **Assumptions name their frame and order.** {class}`~ddma.core.Assumption` has two new
   optional fields, `frame` and `order` (None: the system's own coordinates; no order or the
   standard orthant order). They appear in the plain-data form only when set.
5. **Precision belongs to a metric.** `Frame.pullback(metric)` gives the exact statement: a
   precision $\varepsilon'$ in the new coordinates is the same $\varepsilon'$ for the
   distance $\rho'(\Phi(x), \Phi(\hat x))$ of the original system. `precision_factor(new, old)`
   converts it into another norm of the original space through a linear bijection, with the
   induced norm of $M^{-1}$ (exact for the usual norm pairs, an upper bound otherwise; see
   {func}`~ddma.core.induced_norm`). Other frames have no general factor.
6. **Finite contract at index level.** Already true since core change 1
   ({mod}`ddma.core.finite_model.finite`): the contract sees only cell numbers, so a grid in any frame
   numbers its cells as the grid does.
7. **Data transform with the frame.** `Frame.transform_data(data)` evaluates only the forward
   maps and records the frame in the sampling record
   ({meth}`ddma.core.TransitionData.transform`, core change 9).
8. **Labelling through the frame.** {func}`ddma.core.label_cells` now also accepts a partition
   that tests its own cells (`cell_tests`); `FramePartition` does so (below).

## Facts the code uses

All [elementary] unless a source is named.

- **Membership.** $x \in \Phi^{-1}(B)$ iff $\Phi(x) \in B$. Only the forward map is needed, for
  cells, for running a controller and for data.
- **Affine cells.** For $\Phi(x) = Mx + b$ the cell of $B$ is
  $\{x : lo \le Mx + b \le hi\}$; for invertible $M$ a parallelotope with support function
  $h(d) = h_B(M^{-\top} d) - d^\top M^{-1} b$, box hull centre $M^{-1}(c - b)$ and radius
  $|M^{-1}| r$, and a uniform point of $B$ mapped back is uniform in the cell.
- **Box image.** The smallest box containing $\Phi(B)$ for affine $\Phi$ has centre $Mc + b$
  and radius $|M| r$ (how a disturbance box moves into a linear frame; larger than the
  parallelotope unless $M$ is a scaled permutation).
- **Jacobian bounds** under a linear frame: centre $M A_c M^{-1}$, radius
  $|M| A_r |M^{-1}|$, each entry attained (R-0050, new, reviewed). A round trip loses
  information unless $M$ is a scaled permutation.
- **Cones.** For $\mathcal K = \{x : Mx \ge 0\}$, $x \preceq_{\mathcal K} y$ iff
  $Mx \le My$, so the frame $\xi = Mx$ makes the order componentwise and order intervals are
  parallelotopes. For $\mathsf H$ with more rows than columns the lifting $\xi = \mathsf H x$
  is an order embedding into $(\mathbb R^k, \le)$ (R-0051, new, reviewed).
- **Interval Jacobians and cones.** $J \mathcal K_z \subseteq \mathcal K$ for every $J$ in
  $[J_c - J_r, J_c + J_r]$ iff $\mathsf H J_c \mathsf V - |\mathsf H| J_r |\mathsf V| \ge 0$
  ($\mathsf V$ generators of the domain cone, $\mathsf H$ facets of the codomain cone;
  R-0051, new, reviewed). For a $C^1$ map whose Jacobian lies in the bounds on a convex
  open set this is sufficient for monotonicity (`hirsch2005monotone`, Lemma 2.2 for one
  cone); a failed test does not show that the map is not monotone.
- **Induced norms.** $\|A\|_{p \to q}$ is exact for $p = q \in \{1, 2, \infty\}$, for
  $p = 1$ (largest column norm) and for $q = \infty$ (largest dual row norm); otherwise ddma
  uses the upper bound $\|A\|_{1 \to q}\, n^{1 - 1/p}$.

## Labelling cells in a frame

A cell carries the literal "a" only if it lies in the set $A$, and "!a" only if it is disjoint
from $A$, as for grids ({mod}`ddma.core.goal.labels`). In a frame:

- identity and scaled permutation frames: the cells are boxes, and the usual box tests apply;
- invertible affine frames with a box or polytope $A$: "inside" compares the support function
  of the parallelotope with every inequality of $A$; "disjoint" first looks for a separating
  face of $A$ or of the cell and then solves one linear program for each remaining boundary
  cell, with $A$ enlarged by a relative margin of $10^{-6}$ (above the solver's tolerance),
  so a "disjoint" answer is not wrong. Both are exact up to these margins;
- liftings: the same on the cell polytopes, one linear program per inequality (slow); a cell
  with no point is reported as disjoint;
- other frames: the box tests on the inverse enclosure of each cell when the frame has one
  (sound, not exact), else an error: no sound test is known.

## What carries over along a frame

`Frame.transfers()` lists the relation kinds that carry over and in which direction, from the
table of R-0050, Sec. 9: along a bijection every exact relation carries over in both
directions; along a lifting or a projection only a feedback refinement *from* the original
system *to* an abstraction built in the new coordinates, under the conditions listed in
`Frame.transfers` (over-approximation on the image for a lifting, of the image system for a
projection). `Frame.results` gives the register
IDs a guarantee must cite when it uses the frame.

## The first method in a frame

`ddma.methods.frame_abstraction.FrameSymbolicAbstraction` runs Anas Makdesi's data-driven
monotone abstraction ([makdesi2024datadriven] Thm. 1-3; [makdesi2023thesis] Thm. 3) for a
system that is monotone for a simplicial cone $\{x : Mx \ge 0\}$ instead of the orthant:

```python
from ddma.core.geometry.frames import Frame
from ddma.methods.frame_abstraction import FrameSymbolicAbstraction

frame = Frame.linear(M)  # xi = M x
ab = FrameSymbolicAbstraction.from_data(frame, X, 60, (x, None, x_next), w_lo, w_hi)
ctl = ddma.safety(ab, ab.safe_cells(X))  # X: a box or polytope of the original space
```

The grid lives in the frame coordinates on the frame hull of $MX$; cells are the
parallelograms $M^{-1}(B_q - b)$ cut to $X$ ($b$ the frame's offset, if any); the data are transformed by $M$; the disturbance box
is replaced by the interval hull of $MW$; a pair is enabled when its successor parallelogram
lies in $X$. The controller finds the cell of a state through the frame. The guarantee
(alternating simulation, thesis Thm. 3) cites R-0056 (cut cells, corners outside $MX$,
the hull of $MW$), so it is new, unproven. Its monotonicity assumption names the frame and
the cone. Data alone cannot confirm the monotonicity. In the comparison harness it is `ddma.frame.monotone`, on the entries that
declare an order cone (method page [frame-abstraction](../methods/frame-abstraction.md));
`input_signs` reads an input as decreasing (R-0019).

Points to know: the top input cell needs data with inputs above it (as for the plain method);
the corner formula is not the tightest map on cut cells (R-0056 Sec. 2.2); a cone whose
parallelograms are long and thin wraps small sets into large ones, so it needs finer grids
and more data (finding F-105).

## Not built yet

- Only one method runs in a frame (above). Before another method uses a published result
  in a new frame, each of its hypotheses must be checked one by one (R-0056 did this for the
  monotone results of the register).
- Lifted grids are sparse (many empty cells, `FramePartition.nonempty`); storing a lifted
  abstraction by index box plus mask in the finite contract is not built.
- Nonlinear frames: Jacobian bounds through the chain rule with interval products, growth
  bounds under a linear map, and cone-monotone models learned from data are in R-0050 and
  R-0051 but not in code.
- MATLAB has none of this yet.
