# Finite bisimulations of controllable linear systems (Tabuada and Pappas 2006)

**Source:** `tabuada2006linear` (Tabuada and Pappas, "Linear time logic control of
discrete-time linear systems", IEEE TAC 51(12), 2006). The author's copy was read through a
text extraction on 2026-12-21: Secs. II-V (Defs. 2.7, 4.1, 5.1, 5.2; Thm. 2.8; Alg. 2.10;
Cor. 2.12; Props. 4.2, 4.3; Thm. 5.3; Examples 2.13, 2.14, 3.7, 4.4, 5.4); its figures and some
symbols were not legible there. The textbook version, `tabuada2009verification` Sec. 8.3
(Def. 8.8, Thm. 8.10 with its proof, Alg. 8.1, the construction (8.13)-(8.18), Examples 8.9,
8.11-8.13), was read in full and is followed where the extraction was unclear. Theory
register: [R-0085](../theory/R-0085.md). **Code:** {mod}`ddma.methods.linear_bisimulation`
({class}`~ddma.methods.linear_bisimulation.FlatCoordinates`,
{func}`~ddma.methods.linear_bisimulation.adapted_vectors`,
{class}`~ddma.methods.linear_bisimulation.AdaptedSet`,
{func}`~ddma.methods.linear_bisimulation.bisimulation_quotient`,
{func}`~ddma.methods.linear_bisimulation.synthesize`,
{class}`~ddma.methods.linear_bisimulation.QuotientController`); reproduction
`reproductions/tac2006_tabuada.py`; tests `tests/test_linear_bisimulation.py`.

Catalogue entry #23 of the abstraction-methods plan, wave 5, roadmap M3.4. It is the first
method in ddma whose abstraction is an **exact bisimulation** of an infinite system (no
precision, no robustness margin), and the first whose cells are unbounded sets cut by
hyperplanes chosen by the system's own structure rather than by a grid of the state space.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method needs unconstrained inputs ($U =
  \mathbb{R}^m$) and specification sets adapted to the system (conditions on
  $\upsilon_r^\top A^l x$ only); no harness entry has both, and boxes in the state
  coordinates are not adapted in general.

## System and adapted sets

$x(t+1) = A x(t) + B u(t)$, $x \in \mathbb{R}^n$, $u \in \mathbb{R}^m$ unconstrained, $B$ of
full column rank (assumption A.II). Vectors $\upsilon_1, \dots, \upsilon_m$ (the rows of the
paper's observation map $\Upsilon$; the book writes $c_r$) are **adapted** with numbers
$\nu_r \ge 1$ when

$$\upsilon_r^\top A^l B = 0 \ (l < \nu_r - 1), \qquad D_\Upsilon = \begin{bmatrix}
\upsilon_1^\top A^{\nu_1 - 1} B \\ \vdots \\ \upsilon_m^\top A^{\nu_m - 1} B \end{bmatrix}
\text{ invertible}$$

(the property (8.10) that the proof of the book's Thm. 8.10 uses; see Known issues for the
printed Def. 8.8). In the **flat coordinates** $\chi_{r,l} = \upsilon_r^\top A^l x$, $l = 0,
\dots, \nu_r - 1$ ($\chi = \Phi_\Upsilon x$), the system is a set of shift registers:
$\chi_{r,l}^+ = \chi_{r,l+1}$ for $l < \nu_r - 1$ and $\chi_{r,\nu_r-1}^+ = (G_\Upsilon x)_r
+ (D_\Upsilon u)_r$ with $G_\Upsilon$ the matrix of rows $\upsilon_r^\top A^{\nu_r}$, so the
last coordinate of every chain can be set to any value. For a controllable pair,
{func}`~ddma.methods.linear_bisimulation.adapted_vectors` builds such vectors from the
controllability indices (book (8.13)-(8.18)); they give $\sum_r \nu_r = n$.

A set is **adapted** (book Def. 8.8) when it is a finite union of conjunctions of conditions
$\pm \upsilon_r^\top A^l x \pm e \sim 0$ with $\sim \in \{=, >\}$ and $l < \nu_r$. ddma
writes each conjunction as a box in the flat coordinates
({class}`~ddma.methods.linear_bisimulation.AdaptedBox`: one interval with open or closed ends
per named $\chi_{r,l}$). The observations are a finite partition of $\mathbb{R}^n$ into named
adapted sets; one of them may be the complement of the others
({data}`~ddma.methods.linear_bisimulation.REST`).

## Abstraction (Thm. 2.8, Alg. 2.10; book Thm. 8.10, Alg. 8.1)

The system as a transition system $S_Q(\Sigma)$ (book Sec. 8.3): states $\mathbb{R}^n$,
$x \to x'$ when $x' = Ax + Bu$ for some $u$, output the observation set containing $x$.

1. **Grid** (proof of Thm. 8.10). $E_r$ is the set of all constants $e$ used on chain $r$, at
   any $l$. Cutting every $\chi_{r,l}$ at the points of $E_r$ into open intervals and single
   points gives finitely many cells: the classes of "same sign of every $\pm
   \upsilon_r^\top A^l x \pm e$". This equivalence is a bisimulation of $S_Q(\Sigma)$ with
   itself (Thm. 8.10). Its transitions are exact and need no geometry: cell $g$ reaches cell
   $g'$ iff in every chain the first $\nu_r - 1$ intervals of $g'$ are the last $\nu_r - 1$
   intervals of $g$, and then **every** state of $g$ reaches $g'$.
2. **Merging** (Alg. 2.10 / Alg. 8.1). Starting from the observation partition, a block is
   split by $\mathrm{Pre}$ of another block until no split is left. ddma runs this on the
   grid's finite graph, in rounds (a cell's new block is its block together with the set of
   blocks it reaches). On the grid, $\mathrm{Pre}$ of a union of cells is a union of cells,
   computed exactly, so the stable partition is a bisimulation (book, text after Thm. 8.10),
   and it is the coarsest one that respects the observations (claimed by the paper's text on
   Alg. 2.10 and the book's caption of Alg. 8.1; proof in R-0085 step 2). The default
   tolerance reads a flat coordinate within $10^{-9}$ (relative to the largest cut point) of
   a cut point as on it, so that an input that puts the state on a cut point is read there
   despite rounding.

The quotient's states are the blocks. Its size is at most $\prod_r (2|E_r| + 1)^{\nu_r}$
(grid cells); the book bounds the merged partition by $|\mathcal{P}|^{\nu}$ with $\nu =
\max_r \nu_r$.

ddma's choices: unions and complements are taken on the grid, so a user never writes them
as inequalities; the grid is built once and merging works on cell indices only.

## Synthesis and refinement (Secs. III-V)

The abstract system has the blocks as states and as inputs: abstract input $p$ at block $q$
is enabled when $q \to p$ and leads to $p$ exactly (the quotient relabelled with the
destination as input, as in the book's Example 8.13). The specification is a deterministic
automaton over the observation names; the paper translates an LTL formula into a Büchi
automaton and composes it with the quotient (Def. 4.1, Props. 4.2-4.3). ddma has no LTL
translator in its dependencies, so the automaton is given (deterministic, any Emerson-Lei
acceptance with positional strategies) and the game is solved by
{func}`ddma.synthesis.omega.synthesize_omega`.

The refined controller (Sec. V, the input sets $U(q, x)$ of (5.1)-(5.6)) reads the block of
the state and the automaton state, takes the strategy's target block $p$, and applies an
input with $Ax + Bu \in p$: $G_\Upsilon x + D_\Upsilon u$ must lie in one of finitely many
boxes ({meth}`~ddma.methods.linear_bisimulation.BisimulationQuotient.input_boxes`), and ddma
applies the representative point of a box whose intervals are open, so that the next state is
off every cut point.

## Guarantee and record

- The quotient: an exact alternating simulation with the quotient on the left, two-sided
  (an alternating bisimulation, `tabuada2009verification` Def. 4.24, since $S_Q(\Sigma)$ is
  deterministic: book Sec. 8.3, text after the proof of Thm. 8.10, and Example 8.13), outputs equal, witness "the block containing $x$",
  interface "every $u$ with $Ax + Bu \in p$". **Published** (Thm. 2.8, Alg. 2.10; book Thm.
  8.10). Record: {meth}`~ddma.methods.linear_bisimulation.BisimulationQuotient.as_abstraction`.
- The controller: `SpecificationSatisfied` from every state of a winning block. **Published**
  (Prop. 4.3, Sec. V, Thm. 5.3); the automaton-level transfer is the product argument of
  {mod}`ddma.synthesis.omega` (R-0085 step 3).

Assumptions carried: the system is exactly $x^+ = Ax + Bu$ with unconstrained inputs; floating
point in the flat coordinates, the cell tests and the input choice is not certified (a state
within rounding of a cut point can be read in the neighbouring cell; `tol` reads such states
as on the cut point).

## Reproduced results

`reproductions/tac2006_tabuada.py` (quick tier of `check_numbers.py`):

| Source | Printed | ddma |
|---|---|---|
| Paper Ex. 2.13 (spacing of two vehicles) | 4 states $S_{11}, S_{12}, S_{21}, S_{22}$ | 4 states, each equal to the printed set; 8 transitions, equal to those implied by the text's $\mathrm{Pre}$ sets |
| Paper Ex. 3.7 | 4-state automaton for "at least every 3 steps" | 4-state deterministic Büchi automaton (`reproductions/data/tabuada2006/within3.hoa`) |
| Paper Ex. 4.4 | controllers exist; the first keeps $S_{12}$ with $U = (-1/2, 1/2)$ | all 4 states win; inputs keeping $S_{12}$: $u \in (-0.5, 0.5)$; closed loops never go 4 steps without $S_1$ |
| Paper Ex. 2.14 | $\nu = (2, 1)$; 8 states $q_1, \dots, q_8$ (sign patterns); $\mathrm{Pre}(S_1) = \{-x_1 - 11x_2 + 5x_3 > 0\}$, $\mathrm{Pre}(S_1) \cap S_1 = q_1$ | the same |
| Book Ex. 8.11 (national income) | 5 states $P_{1a}, P_{1b}, P_2, P_3, P_4$; $P_2$ unreachable from $P_4$ without $P_1$ | the same |
| Book Ex. 8.12 | $c_1 = \frac{1}{144}(8, -8, 8, 24)$, $c_2 = \frac{1}{144}(0, 18, 18, 36)$ | the same |
| Book Ex. 8.13 (camera) | 5 states $P_1, \dots, P_5$ | the same |

Not reproduced (listed in `docs/REPRODUCTION.md`): the paper's figures (not legible in the
text extraction; Fig. 3 was compared through the text's $\mathrm{Pre}$ sets) and Ex. 5.4 (the
second controller's input sets; the extraction's text and figure disagree on one set), and
the book's Example 8.13 controller with the heater model (Figs. 8.3, 8.5, strings
(8.21)-(8.30)).

## Known issues

1. **Book Def. 8.8 as printed is weaker than its proof needs** (literature erratum, found
   2026-12-21). Condition 1 asks $c_r^\top A^l b_r = 0$ only for the column $b_r$, and
   condition 2 is written with $A^{\nu_r}$, while the proof of Thm. 8.10 uses $c_r^\top A^l B
   = 0$ for every column ((8.10)) and the matrix of rows $c_r^\top A^{\nu_r - 1} B$. With
   $x_1^+ = x_2 + u_2$, $x_2^+ = x_2 + u_1$, $x_3^+ = x_3 + u_2$, $c_1 = e_1$, $c_2 = e_3$ both
   printed conditions hold ($\nu = (2, 1)$), but the states $(2, 1.5, 0)$ and $(2, 10, 0)$
   have the same sign of every function of the proof ($x_1 - 1$, $x_2 - 1$, $x_3 + 5$) and only
   the second reaches the adapted set $\{x_1 > 1, x_3 \le -5\}$ in one step, so the proof's
   relation is not a bisimulation. The failure comes from condition 1 alone (the matrix of
   rows $c_r^\top A^{\nu_r - 1} B$ is invertible too), and for this partition the theorem's
   conclusion still holds (one split gives a stable partition); whether it holds for every
   partition adapted to such vectors is open. ddma checks the condition the proof uses
   ({class}`~ddma.methods.linear_bisimulation.FlatCoordinates` refuses these vectors). The
   paper is not affected: its observations are sets of the outputs $y = \Upsilon x$ only
   ($l = 0$), with $\Upsilon$ built from the Brunovsky form and a linear change of the outputs
   that may mix chains, and it never needs the per-row condition.
2. **General semi-linear observations are not built.** Thm. 2.8 allows any finite partition
   of the observation space into semi-linear sets (e.g. $y_1 + y_2 > 0$); then $\mathrm{Pre}$
   needs quantifier elimination (Cor. 2.12) and the cells are polyhedra with strict
   inequalities. ddma builds the adapted case (each condition on one flat coordinate), which
   covers every example of the paper and the book. The general case needs strict inequalities
   and projection in the polytope core (open since M3.1b).
3. **Comparison.** The roadmap asked for a comparison with Pola and Tabuada 2009 (M2.11) on
   linear benchmarks; the two methods need different problems (unconstrained inputs and
   adapted sets here, bounded sets and stability there). A benchmark posed for both
   (a double integrator with a bounded adapted safe set, inputs bounded only for M2.11) is
   left open.

## Complexity

Grid: $\prod_r (2|E_r| + 1)^{\nu_r}$ cells, built in one pass; merging: at most as many rounds
as blocks, each $O(N \cdot |\text{blocks}|)$ with $N$ grid cells (dense signature matrices);
synthesis: the product game of {mod}`ddma.synthesis.omega` on at most $N$ states and $N^2$
edges. The source gives the bound $|\mathcal{P}|^{\nu}$ on the number of blocks (book, text
before Alg. 8.1) and calls the quotient effectively computable for rational data (Cor.
2.12); ddma's grid is exponential in $\sum_r \nu_r = n$ for controllable systems, so it is
for small $n$ or few cut points.
