# Lazy controller synthesis for monotone systems and directed safety (Ivanova, Saoud and Girard 2022)

**Source:** `ivanova2022lazy` (Ivanova, Saoud and Girard, "Lazy controller synthesis for
monotone transition systems and directed safety specifications", Automatica 135 (2022)
109993; the accepted manuscript was read in full on 2026-12-09): Defs. 1-7, Lemmas 1-4,
Cors. 1-4, Thms. 1-5, Props. 1-8, Algs. 1-3, Sec. 8. The sparse abstractions extend
`kim2017symbolic`. The feedback refinement step is
[Reissig et al. 2017](reissig2017.md), Def. V.2 and Thm. VI.3. **Code:**
{mod}`ddma.methods.lazy_monotone` ({class}`~ddma.methods.lazy_monotone.MonotoneCornerModel`,
{class}`~ddma.methods.lazy_monotone.LazyMonotoneSafety`,
{func}`~ddma.methods.lazy_monotone.lazy_monotone_safety`); comparison method
`ddma.lazy_monotone.safety` (task `invariant_set`, model track); reproduction
`reproductions/automatica2022_ivanova.py`; tests `tests/test_lazy_monotone.py` and
`tests/test_lazy_vs_finite_contract.py` (the lazy controller equals the shared finite
contract's fixed point, {mod}`ddma.core.finite_model.finite`, on the upper-sparse and on the box
abstraction: Thms. 3-5, Prop. 8, Cor. 4).

Catalogue entry #27 of the abstraction-methods plan, wave 4 (scaling). The other lazy
method in ddma, [Hsu et al. 2018](hsu2018multilayered.md), saves work through coarse layers;
this one through the order of a monotone system. ddma's lazy
{class}`ddma.SymbolicAbstraction` with {func}`ddma.safety` (stop at the first good input)
is the third, order-free kind (the three-valued approach the source compares with,
Hussien and Tabuada, CDC 2018, works the same way).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.lazy_monotone.safety`).

## Problem

Given a transition system $T = (X, U, \Delta)$ (Def. 3) and a safe set $X_S \subseteq X$,
compute the maximal safety controller $C^*$ (Def. 6): $\mathrm{dom}(C^*) \subseteq X_S$,
every allowed input keeps all successors in $\mathrm{dom}(C^*)$, and every other safety
controller allows less. The classical method (Alg. 2 with eq. (1), then eq. (3)) tests
every state and every input in every round. For a monotone system and a lower-closed $X_S$
most of these tests are implied by others.

## Monotone transition systems

$X$ carries a partial order $\preceq$ (ddma: an orthant order $x \preceq y \iff
\sigma_i x_i \le \sigma_i y_i$, $\sigma \in \{\pm 1\}^n$). $T$ is lower state monotone
(LSM, Def. 4) if $x_1 \preceq x_2$ implies that every $u$-successor of $x_1$ lies below some
$u$-successor of $x_2$; equivalently $\Delta(\downarrow x, u) \subseteq \downarrow
\Delta(x, u)$ (Cor. 1). With an order on $U$ too it is lower input-state monotone (LISM,
Def. 5, Thm. 1): $\Delta(\downarrow x, \downarrow u) \subseteq \downarrow\Delta(x, u)$. A
set is lower closed if $\downarrow A = A$; a finite lower-closed set is the lower closure
of its basis $\mathrm{Bas}(A) = \max(A)$ (Def. 2).

## Algorithms

- **Predecessors** (Lemma 2, Thm. 2): for LSM $T$ and lower-closed $Z_1, Z_2$,
  $\mathrm{Pre}(Z_1, V, Z_2) = \{x \in Z_1 : \exists u \in V,\ \Delta(x, u) \subseteq Z_2\}$
  is lower closed, and a lower-closed $A \subseteq Z_1$ lies in it iff every basis
  element of $A$ has such a $u$ (condition (2)).
- **Alg. 1** computes $\mathrm{Pre}$ from the top: test the basis of $Z_1$, keep the
  controllable elements, remove the others, test the basis of what is left, until every
  basis element is controllable; inputs are tried in turn and the first good one stops the
  search. Removing only maximal elements keeps the remaining set lower closed (ddma's
  reading of line 8, where the source applies $\mathrm{Bas}$ to $Z_1 \setminus S^{unc}$),
  so the result is the remaining set.
- **Alg. 2** iterates $Z \leftarrow \mathrm{Pre}(Z, U, Z)$ from $X_S$ to
  $\mathrm{dom}(C^*)$, which is lower closed (Prop. 2).
- **Maximal controller.** LSM: $u_i \in C^*(x) \iff x \in \mathrm{Pre}(\mathrm{dom}(C^*),
  u_i, \mathrm{dom}(C^*))$ (Thm. 3), one lazy $\mathrm{Pre}$ per input. LISM: the domain
  needs only the minimal inputs $U_{min}$ (Thm. 4), $C^*(x)$ is lower closed in $U$ and
  $C^*(x_2) \subseteq C^*(x_1)$ for $x_1 \preceq x_2$ (Prop. 3); Alg. 3 visits the inputs
  in a linear extension of the order and tests $u_i$ only on the states where every smaller
  input is allowed (Lemma 3, Thm. 5).
- **Compact controller** (Sec. 5.2.3): since $C^*(x)$ is lower closed, store only its
  maximal elements; for a totally ordered input set, one input per state.

ddma's implementation stores sets as masks over the grid; the basis of a lower-closed mask
is the set of its cells whose next cell along every axis (in the order) is outside it,
which is exact on a product grid [elementary]. Each (cell, input) transition is computed at
most once (cache), only when one of the algorithms asks for it.

## Abstraction (Sec. 7)

For $x^+ = f(x, u, d)$ monotone in $x$, $u$ and $d$ (Def. 7, Sec. 7.1), on a grid $X_d$ of
interval cells $q = [x^q_1, x^q_2]$ whose order satisfies Assumptions 1 and 2 (any product
grid does), the box abstraction (Sec. 7.2.2) has $q' \in \Delta_d(q, u)$ iff
$[f(x^q_1, u, d_1), f(x^q_2, u, d_2)]$ meets $q'$; it is related to the system by a
feedback refinement relation (`reissig2017feedback`) and is LISM (Prop. 6). For a
lower-closed safe set only the largest successors matter: the upper-sparse abstraction
$\Delta^{US}_d(q, u) = \max\Delta_d(q, u)$, the cell of $f(x^q_2, u, d_2)$ (Remark 2), has
the same maximal safety controller (Prop. 8). ddma evaluates exactly that cell, so one
evaluation of $f$ per (cell, input) pair. {class}`~ddma.methods.lazy_monotone.MonotoneCornerModel`
also gives the full box (the {class}`ddma.core.BoxDynamics` contract).

ddma's choices where the source leaves the details open:

- **Cell faces.** Each cell owns its upper face in the order (half-open the other way
  round from ddma's usual grids), so the upper corner, whose image defines the transition,
  is a point of the cell. On the cruise-control example this decides everything (Known
  issues).
- **Leaving the grid.** A pair whose upper-corner image leaves the grid through an upper
  side (in the order) is disabled. Successors below the grid are projected onto it, so the
  abstraction is one of $p \circ f$, $p$ raising each coordinate to the grid's lower bound
  in the order, as {class}`ddma.SymbolicAbstraction` with `projection`; for $f$ itself the
  certified set is the lower closure of the domain (new, unproven, R-0025; the comparison
  harness does this with `LowerClosure`). When the dynamics never leave the grid through a
  lower side, $p \circ f = f$ on the grid.
- **One disturbance interval** ($M = 1$ in Sec. 7.2.2), given by its two ends in the order
  in which $f$ increases. Several intervals are not implemented yet.
- **Upper-closed and intersection specifications** (Sec. 6: $X_L \cap X_U$, incremental
  synthesis, Props. 4-5) are not implemented yet: with a finite grid the upper and lower
  parts need different treatments of the grid's sides (handoff).

## Main results

- (Thm. 2, Remark 1.) Condition (2) on the basis characterises $\mathrm{Pre}$ for LSM
  systems and lower-closed sets; the correctness of Alg. 1 is argued in the text of
  Sec. 4.2 (no separate theorem).
- (Props. 2-3, Thms. 3-5.) Alg. 2 with Alg. 1, and Alg. 3, return the domain and the
  maximal safety controller (completeness w.r.t. the classical algorithm).
- (Props. 6-8, Cors. 2-4.) Box abstractions of monotone systems on grids satisfying
  Assumptions 1-2 are monotone; the sparse abstraction gives the same maximal controller.

## Guarantee

`SpecificationSatisfied("safety")` from every state of a domain cell, for $p \circ f$, by
the feedback refinement relation "x lies in the cell" of the box abstraction
(`reissig2017feedback`, Thm. VI.3) and Props. 6 and 8. Status: published; the steps ddma
adds are elementary (the cell rule keeps cells intervals; an orthant order is a partial
order, so the source applies directly; the projection is R-0025 when the dynamics leave
through a lower side). It rests on the model's monotonicity, stated as an assumption of
{class}`~ddma.methods.lazy_monotone.MonotoneCornerModel`. Floating point is not outward-rounded.
The tests check soundness on sampled points and that the lazy controller (domain and
every allowed pair) is identical to the classical one and to the shared contract's maximal
safety controller on both the upper-sparse and the box abstraction.

## Record

`MonotoneSafetyResult.as_abstraction()` (and `LazyMonotoneSafety.as_abstraction(system)`)
relates $p \circ f$ on the grid box (`concrete_system`) to the box abstraction of Sec. 7.2.2 by
the feedback refinement relation "x in the cell" (this method's cell rule) with the input
points (`reissig2017feedback`, Def. V.2; Prop. 6). The box abstraction is evaluated on demand
(`pair_boxes`: the projected images of the cell's two corners), never during the run; the
algorithms work on the upper-sparse abstraction, whose maximal safety controller is the box
abstraction's for a lower-closed safe set (Prop. 8; a test checks that both give the same
domain). Status published, with the elementary steps listed under Guarantee.

## Complexity

Classical: $|Q||P|$ transitions and $O(T|Q||P|)$ tests for $T$ rounds. Lazy: at most the
same, typically the basis cells times the inputs tried; in each round only basis cells are
tested, and with LISM the domain uses $|U_{min}|$ inputs. In ddma's NumPy code the
transitions of the cruise-control model are cheap and vectorised, so the classical code is
about as fast in seconds; the lazy saving is in transitions evaluated, which is what costs
when a transition is a numerical integration or a reachability call.

## Reproduction (`reproductions/automatica2022_ivanova.py`)

Sec. 8.2.1: adaptive cruise control (the ddma entry `acc_force_ifac`, same equations and
Table 1 parameters, $\tau = 0.8$ s; ddma samples with an Euler step, the source does not
say how it samples), lower-closed safety $v \le 30$ m/s,
$d \ge 10$ m, leader force $a \in [F_{min}, F_{max}]$ as disturbance, grid
$z \in [-30, 0]$, $h \in [-100, -10]$, $v \in [-\delta v, 30]$ (ddma's choice, see Known
issues). Lazy and classical controllers are identical in every row.

| $n_x$ | $n_u$ | domain | transitions evaluated (lazy / all) | all / lazy | source $T^s_{cl}/T_{lm}$ | look-up / compact entries | ratio | source $M_{cl}/M_{lm}$ |
|---|---|---|---|---|---|---|---|---|
| 15³ | 10 | 51.3 % | 2,719 / 33,750 (8.1 %) | 12.4 | 15.5 | 14,718 / 1,730 | 8.5 | 18.9 |
| 31³ | 10 | 58.8 % | 18,740 / 297,910 (6.3 %) | 15.9 | 23.2 | 157,904 / 17,512 | 9.0 | 20.3 |
| 63³ | 10 | 66.0 % | 127,056 / 2,500,470 (5.1 %) | 19.7 | 30.9 | 1,501,802 / 164,937 | 9.1 | 21.2 |
| 31³ | 20 | 58.8 % | 21,753 / 595,820 (3.7 %) | 27.4 | 41.1 | 315,865 / 17,512 | 18.0 | 26.6 |
| 31³ | 40 | 58.8 % | 27,788 / 1,191,640 (2.3 %) | 42.9 | 66.7 | 631,979 / 17,512 | 36.1 | 39.3 |

The source's ratios are MATLAB run times against the classical algorithm on the sparse
abstraction, and controller sizes in KB; ddma's are counts. Both grow with $n_x$ and $n_u$
in the same way. With `--plot` the script draws the largest safe input over $(d, v)$ for
three leader speeds (the analogue of Fig. 8).

## Comparison

`ddma.lazy_monotone.safety` applies to entries whose safety specification is lower closed
in the order of a monotone system (with the corner images of the true step and the
entry's additive disturbance bounds, as `ddma.mixed_monotone.sign_stable`); today that is
`vehicle_ct_saoud` (box-shaped safe sets are intersections, Sec. 6, not implemented).
Quick preset, 20 × 20 cells, 10 inputs:

| method | certified share | violations | transitions |
|---|---|---|---|
| `ddma.lazy_monotone.safety` (model) | 81.9 % | 0 | 224 evaluated of 4,000 |
| `ddma.symbolic.bounded_derivatives` (Makdesi et al., known Jacobian bounds) | 74.5 % | 0 | 29,004 |
| `ddma.symbolic.monotone` (Makdesi et al., data) | 47.0 % | 0 | 67,466 |
| `ddma.symbolic.bounded_derivatives.estimated` | 17.8 % | 0 | 62,829 |
| `ddma.monotone_envelope` (IFAC 2026) | 32.2 % | 0 | (grid-free) |

The lazy method uses the exact model (corner images), so it is the model-based parent of
the monotone data-driven methods on this entry; the gap to the bounded-derivative run is
the price of knowing only Jacobian bounds, the gap to `symbolic.monotone` the price of data.

## On the families of abstractions (CR-8)

`MonotoneSafetyResult.answers()` gives yes on the domain (never no: the box abstraction
is a feedback refinement, so a lost cell may be won on a finer grid), about the record's
concrete system $p \circ f$. `LazyMonotoneSafety.member()` is the box abstraction as a
family member ({doc}`../guides/families`); solved with the shared fixed point it gives the
same domain as the lazy algorithms (Prop. 8, tested). `refine_lazy_monotone` is the refine
step: the grid intervals under the undecided cells are halved (the grid stays a product
grid, {func}`~ddma.core.split_grid`), each round is the method's own result on its grid and
every round's yes answers are kept; `UpperFaceCells.parent_cells` reads coarser answers
exactly on the finer grids. Answers about $p \circ f$ are not combined with the sparse
pair's answers about $f$ on $\downarrow G$ ({doc}`saoud2026complete`). No computed result
changed.

## Known issues in the source

Logged in `literature-errata.md` (entries 91-95):

- Misprints: Alg. 1 line 5 and the proof of Thm. 3 ("$\in$" for "$\subseteq$"), the
  lower-sparse transition written $\Delta^{US}_d$, Prop. 7 and Cor. 3 naming it $T^{US}_d$,
  and smaller slips in the proofs of Props. 6-7, two "Remark 1" (minor).
- The proof of Thm. 4 cites Prop. 2 (iii), which does not exist; it is Prop. 3 (iii) (minor).
- The proof of Prop. 6 says the upper corner's image lies in $q_1'$; only the box meets
  $q_1'$. The conclusion still follows with a point of $q_1'$ in the box (minor).
- The grid box, the treatment of successors leaving the grid, which cell owns a shared face
  and the sampling are not stated. In ddma's model the example certifies nothing unless the
  speed grid has an edge at $v = 0$ with a cell below it and cells own their upper face; with
  either other choice the domain is empty (a stopped follower sits in a cell whose upper
  corner moves, so the distance creeps every step). Not checked against the authors' code.
- Tables 3 and 5: $M_{cl}/M_{lm} = 18.9$ at $n_u = 10$ exceeds what counting stored inputs
  allows (at most 10); the KB figures include undescribed overhead (minor).
