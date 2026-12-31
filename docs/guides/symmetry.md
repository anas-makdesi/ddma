# Symmetries

A **symmetry** of a system is a family of invertible maps on the states (with matching
maps on inputs and disturbances) under which the dynamics do not change: if $x$ moves to
$x^+$, then $g(x)$ moves to $g(x^+)$. The maze car is the standard example: its motion does
not depend on where it is, so shifting it by one cell shifts its successors by one cell.
It is the same kind of object as a [coordinate change](frames.md), a change of coordinates
of the state space onto itself that leaves the dynamics unchanged. Math and sources:
[R-0071](../theory/R-0071.md); method page:
[Sibai et al. 2024](../methods/sibai2024symmetry.md).

## What ddma offers

| Object | Maps | Grid |
|---|---|---|
| {class}`~ddma.core.TranslationSymmetry` | shifts along chosen coordinates | aligned with `step` (shift by whole cells), else enlarged |
| {class}`~ddma.core.PlanarRigidSymmetry` | turns and shifts of a plane with a heading coordinate; optionally turns the disturbance | enlarged (a turned cell is not a cell) |
| {class}`~ddma.core.LinearSymmetry` | one linear map $(M, N, P)$, e.g. exchanging identical parts | declaration and exact check only |
| {class}`~ddma.core.SymmetricOracle` | wraps any successor oracle: computes it once per orbit, caches, transports | accepted by `build_oracle_abstraction` unchanged |

```python
from ddma.core import SymmetricOracle, TranslationSymmetry
from ddma.core.bound.oracles import build_oracle_abstraction

shift = TranslationSymmetry(3, axes=(0, 1), step=cell_width[:2], anchor=X.lo[:2])
# F(x, u, w): step map, or vector field with continuous=True (w None without disturbance)
shift.check_on_samples(lambda x, u, w: vector_field(x, u), X_box, U_box, continuous=True)
oracle = SymmetricOracle(my_oracle, shift)
abst = build_oracle_abstraction(oracle, X, inputs, cells)
oracle.n_computed, oracle.n_queries  # e.g. 1,715 of 4,460,715 on the maze
```

## Rules (agreed with Anas, CR-10, 2026-12-14)

1. A declared symmetry is an **assumption** of the result. ddma tests it on samples, and
   decides it only for linear systems (exact up to an absolute tolerance); the guarantee
   is certified only after that check.
2. Symmetries that do not map cells onto cells are allowed. The transported box then
   encloses a union of images: the result is sound, marked "enlarged" in the assumption
   (`parameters["transport"]`), and can have more transitions than computing directly.
3. This layer only speeds up the usual abstraction. Merging symmetric cells (Sibai et al.,
   Alg. 4) is a method on top of it, {mod}`ddma.methods.merged_symmetry` (below).

## Merged cells that guide synthesis

```python
from ddma.methods.merged_symmetry import guided_reach_avoid, merge_symmetric_cells

# oracle: a SymmetricOracle with PlanarRigidSymmetry; abst built from it
merged = merge_symmetric_cells(oracle, abst, target, avoid, (target_lo, target_hi), inputs=u)
result = guided_reach_avoid(abst, target, avoid, merged=merged)
result.controller  # wins the same cells as ddma.reach_avoid(abst, target, avoid)
result.pairs_examined  # how many (cell, input) pairs were tried
```

Cells with the same best input in the vehicle's frame share a list of inputs that worked.
The list only orders the search, so the guarantee is that of `abst`. The controller keeps
the first input that works, not the fastest; use {func}`ddma.reach_avoid` for the fewest
steps.

## Pitfalls

- Inputs must be fixed by the maps: give inputs in the body frame for rigid motions.
- A symmetry that turns the disturbance needs the oracle for representative cells to hold
  for a box containing every turn of the disturbance box; pass `disturbance=` and
  `base_disturbance=`, which are checked on every query.
- With a cheap closed-form oracle the transport costs more than it saves; it pays off for
  expensive oracles (continuous-time reachability, outside tools).
- Representatives are matched after rounding to `decimals` (default 9, at least 6): shifts
  by whole cells differ from the anchor by rounding only. Give an `anchor` on a grid edge.

## Room left

Permutation symmetries of many identical parts and counting abstractions (Nilsson and
Ozay 2020) can be built on {class}`~ddma.core.LinearSymmetry`; quotient abstractions by
orbits fit the finite contract as a new abstraction with a map from cells to orbits.
