# Temporal-logic control of affine systems by control to facets (Kloetzer and Belta 2008)

**Source:** `kloetzer2008fully` (Kloetzer and Belta, "A fully automated framework for control
of linear systems from temporal logic specifications", IEEE TAC 53(1), 2008, pp. 287-297),
read in full (the authors' copy) on 2026-12-21: Secs. II-VIII, Defs. 1-10, Lemma 1,
Thms. 1-3, Cors. 1-2, Props. 1-2, eqs. (1)-(11), Figs. 1-4. Thm. 1 is Thm. 4.7 with Remark
4.8 of `habets2004control`. Theory register: [R-0084](../theory/R-0084.md). **Code:**
{mod}`ddma.methods.facet_control` ({class}`~ddma.methods.facet_control.AffinePolytopeSystem`,
{func}`~ddma.methods.facet_control.generator_transition_system`,
{func}`~ddma.methods.facet_control.find_runs`,
{class}`~ddma.methods.facet_control.FacetController`); core helpers
{func}`ddma.core.geometry.polytope.arrangement_cells` and {meth}`ddma.core.Polytope.triangulation`;
reproduction `reproductions/tac2008_kloetzer.py`; tests `tests/test_facet_control.py`.

Catalogue entry #24 of the abstraction-methods plan, wave 5 (polytopes), roadmap M3.5. It is
the first method in ddma for continuous time without sampling: the finite system is related
to the trajectories through the order in which they cross cell facets, not through a time
step, and each transition is a continuous state feedback (not a held input).

## Status

- MATLAB: planned (full parity, later stage); needs vertex/facet enumeration and a
  triangulation in MATLAB (MPT or `convhulln`/`delaunayn`).
- Comparison: planned (the harness checks sample-and-hold inputs over a sampling period;
  this method's controllers are continuous state feedbacks in continuous time, so a fair
  check needs a closed-loop integrator in the `invariant_set` and `reach_avoid` tasks; see
  the handoff of the wave 5 thread).

## Problem

Problem 1 of the source: for the affine system

$$\dot x = A x + b + B u, \qquad x \in P,\ u \in U \quad (3)$$

with $P$ a full-dimensional polytope and $U$ a polytope, and an LTL formula without "next"
($\mathrm{LTL}_{-X}$) over propositions $[[\pi_i]] = \{x : c_i^\top x + d_i < 0\}$ (5), find
initial states and a feedback strategy so that every closed-loop trajectory satisfies the
formula and stays in $P$. The word of a trajectory is the sequence of sets of propositions
it visits (Def. 4); it never repeats a symbol finitely often, which is why the "next"
operator is left out.

## Abstraction: the generator transition system (Sec. IV, Def. 6)

- **States:** the cells, the closures of the non-empty sets of $\operatorname{int} P$ where
  every $c_i^\top x + d_i$ has a fixed strict sign; each is a full-dimensional sub-polytope
  of $P$, labelled with the propositions true in it. ddma splits $P$ one hyperplane at a
  time, as the source's implementation does (Sec. VII), with
  {func}`~ddma.core.geometry.polytope.arrangement_cells`.
- **Self-loop** at a cell (Cor. 2 of Thm. 2): inputs $u_j \in U$ at its vertices $v_j$ with
  $n_i^\top(A v_j + B u_j + b) < 0$ for every facet $i \in W_j$ at $v_j$ (outward unit
  normals $n_i$). Then the affine interpolation of the $u_j$ keeps the interior invariant.
- **Edge** to a cell that shares a facet $F_1$ (Cor. 1 of Thm. 1):
  $n_1^\top(A v_j + B u_j + b) > 0$ for every vertex and $n_i^\top(A v_j + B u_j + b) < 0$
  for every other facet $i \in W_j \setminus \{1\}$. Then every state of the cell leaves it
  through the interior of $F_1$ in finite time.
- The neighbour across a facet has the signs of the cell with those of the propositions
  whose hyperplane contains the facet flipped (none for a facet on the boundary of $P$; no
  edge leaves $P$).

ddma decides each strict system by a linear program that maximises a margin $t \le$ (a
velocity scale) with the left sides $\ge t$ or $\le -t$, and accepts when $t > 10^{-9}$ of
that scale. The vertex inputs are then chosen as in Sec. VI: maximise the projections of
the inputs on the unit vector from the cell's centre to the neighbour's centre (edge) or
from the vertex to the cell's centre (self-loop), keeping margin $t/2$ [elementary: any
feasible point of the strict system serves]. With $B \ne I$ the direction is mapped to
inputs by $B^+$ (the source's example has $B = I$ and says no more).

## Runs (Sec. V, Alg. 1) and control strategy (Sec. VI)

The formula is given as a Büchi automaton ({class}`ddma.core.Automaton`, acceptance
`Inf(i)` on edges, or `t`); ddma has no LTL translator in its dependencies (the source uses
LTL2BA; Spot is on the project's tools line). The product with $T_g$ follows Def. 9 (the
automaton reads the label of the cell entered, from a dummy start). From every cell, the
shortest accepting run in prefix-suffix form (fewest cells: Dijkstra with unit costs, i.e.
breadth-first search) is kept. The set of initial states (10) is the union of the cells with
a run. The strategy (Def. 10) applies, in each location of the run, the feedback of that
step (the affine interpolation (7)-(8) on a triangulation of the cell on its own vertices,
{meth}`~ddma.core.Polytope.triangulation`) until the state leaves the cell, then moves on;
on a terminal self-loop it keeps the invariance feedback forever. Thm. 3: every trajectory
from the interior of a cell with a run satisfies the formula and stays in $P$.

ddma's run search differs from Alg. 1 in two points (R-0084):

- **Self-loops only at the end** [elementary]. A self-loop is never an intermediate step,
  only "stay here forever", accepted when the automaton accepts the cell's label repeated
  forever. The source reaches the same runs only with an *optimal* Büchi automaton (Prop. 2
  and its footnote); this rule needs none.
- **No reversals** [elementary, new: not found in the source or in the works checked, see
  R-0084]. A run never goes from cell $j$ straight back to the cell it came from (below,
  Known issues, item 2). `find_runs(..., allow_reversals=True)` gives the source's runs.

## Guarantee

`SpecificationSatisfied` from every state in the interior of a cell of (10): Thm. 3
(**published**), for ddma's runs with the two elementary steps of R-0084. Assumptions
carried: initial states off every proposition hyperplane (Remark 1); the strict inequalities
are decided in floating point (margin $> 10^{-9}$ of the velocity scale), not certified, so ddma calls the guarantee
*conditional*. A
strategy built on runs with reversals gets `new_unproven` and a note that Thm. 3 does not
cover it.

## Record

No full {class}`ddma.core.Abstraction` record yet: the relation between $T_g$ and the
continuous-time system is "the closed loop's word is the run's word" (facet crossings, no
time step), which is not one of ddma's relation kinds. The no-record kind
`time_abstract_relation` (registered by the module) says so.

## Complexity

Cells: at most $2^n$ for $n$ propositions, far fewer in practice (one LP per tried piece);
per cell one LP with $M m + 1$ variables ($M$ vertices, $m$ inputs) for the self-loop and
one per neighbour; the product has at most |edges of $T_g$| × |automaton states| states
(the previous cell is part of the state), searched by breadth-first search from each cell.
The source's bound (Sec. VII) is $n 2^n (2^n + 1)$ product states. Example of Sec. VIII:
$T_g$ in about 2 s, runs in 0.01 s (source: 0.9 s, 2.2 s for the automaton, 11 s for the
runs, on 2007 hardware).

## Reproduction (`reproductions/tac2008_kloetzer.py`)

Quick tier (about 3 s), checked by `reproductions/check_numbers.py`.

| Example of Sec. VIII | Source | ddma | Verdict |
|---|---|---|---|
| cells of $P$ | 33 | 33 (with $c_{10} = [-6\ 4.5]^\top$; 35 with the printed $c_{10}$) | ✅ (erratum, item 1) |
| regions $r_1, r_2, r_3, o_1, o_2, o_3$ | $q_1$; $q_{20,21,29}$; $q_{32}$; $q_{13,14,16,17,18}$; $q_{19,28}$; $q_{10}$ | same cells, same numbering | ✅ |
| $x_0 = [-4.17\ 1.19]^\top$, centroid of $q_{15}$ | | centroid $[-4.172\ 1.188]$ | ✅ |
| initial states (Fig. 3) | 24 cells (read off the figure) | the same 24 cells | ✅ |
| run from $q_{15}$, Alg. 1 as printed | prefix $q_{15} q_2$, suffix of 14 cells | exactly that run (`allow_reversals=True`) | ✅ |
| run from $q_{15}$, ddma | | prefix $q_{15} q_2$, suffix of 16 cells without reversals; the closed loop from $x_0$ follows it through 35 cells and stays in $P$ | ✅ |
| the source's run in closed loop | Fig. 4 | at $q_{23} \to q_{20} \to q_{23}$ the state cannot enter $q_{20}$ | ❌ (item 2) |
| times | 0.9 s / 2.2 s / 11 s | about 2 s / hand-written automaton / 0.01 s | not comparable (hardware, tools) |
| 4-D example ($n = 15$, 295 cells, 68 s) | | data not printed | not reproduced (docs/REPRODUCTION.md) |

The Büchi automaton is hand-written (`reproductions/data/kloetzer2008/example1.hoa`, three
states, accepting when $r_1$ is read while waiting for it); with acceptance placed there the
prefix and suffix are the source's. The automaton is checked on words by the tests.

## Known issues in the source

1. **$c_{10}$ printed with a wrong sign (typo, minor for the method, needed to reproduce).**
   Sec. VIII prints $c_{10} = [-6\ -4.5]^\top$, $d_{10} = -12$. With it $P$ has 35 cells and
   the regions differ from the text ($r_2$ has 2 cells, $o_1$ 7, $o_3$ 2). Fig. 2 draws the
   hyperplane of $\pi_{10}$ with positive slope through $(-2, 0)$, which is $c_{10} = [-6\
   4.5]^\top$; with it, the cell count, every region, $x_0$ as the centroid of $q_{15}$, the
   run from $q_{15}$ and the initial set of Fig. 3 all match.
2. **Thm. 3 does not cover runs that go back through the facet just crossed (MAJOR for the
   statement; new, elementary, R-0084).** If a run contains $q_i\, q_j\, q_i$, the
   trajectory reaches the facet $F$ shared by $q_i$ and $q_j$ under the feedback of $q_i$
   (pointing across $F$ into $q_j$), but the feedback of $q_j$ toward $q_i$ satisfies
   $n_F^\top \dot x > 0$ on all of $F$ (Cor. 1 with exit facet $F$), pointing back into
   $q_i$. So the state cannot enter the interior of $q_j$: either it is pushed straight back
   or, read as a switched system, it slides along $F$, which lies on a proposition
   hyperplane; in both cases the word of Def. 4 misses the label of $q_j$ (or is not
   defined, Remark 1). The proof of Thm. 3 says the state "hit[s] $h^{-1}(r_i(2))$" without
   checking the facet through which it entered. The source's own run of Sec. VIII has two
   such steps, $q_3 q_1 q_3$ and $q_{23} q_{20} q_{23}$, each at a region the formula asks
   to visit ($r_1 = q_1$, $q_{20} \subset r_2$). Every other step is fine: the entry facet
   is one where Cor. 1 asks $n^\top \dot x < 0$, so the state enters the interior. ddma
   refuses reversals in the run search; in the example the initial set is unchanged and the
   run from $q_{15}$ is two cells longer.
3. **Prop. 2 needs an optimal Büchi automaton** (footnote 1: not guaranteed by LTL2BA; the
   source suggests collapsing repetitions). ddma's run search does not need it (R-0084,
   step 1; minor).
4. **Sec. VI cost of the vertex inputs** is stated for the projection of the input itself
   on a state-space direction; this needs $m = N$ (minor; ddma uses $B^+$).

## Deviations from the source

- Strict inequalities by a margin LP in floating point.
- Self-loops only at the end of a run; no reversals (R-0084).
- Hand-written Büchi automaton instead of LTL2BA.
- Triangulation by pulling (`deloera2010triangulations`) instead of the source's package
  (it names the one of its refs. [36], [37], [32]).
