# Temporal-logic control of piecewise-affine systems (Yordanov et al. 2012)

**Source:** `yordanov2012temporal` (Yordanov, Tůmová, Černá, Barnat and Belta, "Temporal
logic control of discrete-time piecewise affine systems", IEEE TAC 57(6), 2012), followed
statement by statement in its book version `belta2017formal` (Belta, Yordanov and Aydin Gol,
*Formal Methods for Discrete-Time Dynamical Systems*, Springer 2017): Ch. 6 (Defs. 6.1, 6.2,
6.6, 6.7, Examples 6.1, 6.2) and Ch. 9 (eqs. (9.1)-(9.16), Props. 9.1-9.6, Alg. 17, Remark
9.1, Defs. 9.1-9.4, Prop. 9.4, Examples 9.2-9.4), read in full on 2026-12-10. The TAC text
itself could not be read from here (its PDF is encrypted); its case studies are the book's
Examples 9.2-9.4. Polytope operations: `belta2017formal`, App. A (ddma's
{class}`ddma.core.Polytope`). Theory register: [R-0048](../theory/R-0048.md). **Code:**
{mod}`ddma.methods.pwa_control` ({class}`~ddma.methods.pwa_control.PWASystem`,
{func}`~ddma.methods.pwa_control.control_abstraction`, {func}`~ddma.methods.pwa_control.synthesize`,
{class}`~ddma.methods.pwa_control.PWAController`); comparison method `ddma.pwa_control.safety`
(task `invariant_set`, model track); reproduction `reproductions/tac2012_yordanov.py`;
tests `tests/test_pwa_control.py`.

Catalogue entry #25 of the abstraction-methods plan, wave 5 (polytopes), roadmap M3.6. It is
the first method in ddma whose cells are general polytopes given by the system (the regions
of a piecewise-affine map) instead of a grid chosen by the user, and whose abstraction
inputs are *sets* of inputs (input regions) instead of sampled points.

## Status

- MATLAB: planned (full parity, later stage); needs a polytope toolbox in MATLAB (MPT).
- Comparison: registered (`ddma.pwa_control.safety`).

## Problem

Given a piecewise-affine (PWA) control system and an LTL formula $\varphi$ over the regions,
find a set of initial states and a feedback strategy such that every closed-loop trajectory
from those states satisfies $\varphi$ (book Sec. 9, "Problem 9.1"). The method is
conservative: it returns a subset of the states from which a strategy exists.

## System

A PWA control system (Def. 6.2): polytopes $X_l$, $l \in L$, with disjoint interiors whose
union is the polytope $X$, a polytope $U$ of inputs, and

$$x(k+1) = A_l x(k) + B_l u(k) + c_l \quad \text{for } x(k) \in X_l,\ u(k) \in U.$$

A trajectory that leaves $X$ enters the absorbing mode Out. The book takes the regions open
and ignores trajectories that touch a boundary (Sec. 6.3); ddma stores their closures and
keeps that assumption ({class}`~ddma.methods.pwa_control.PWASystem` checks that the union is convex,
by volume). ddma adds an optional additive disturbance $w(k) \in W$ (a bounded polytope;
[elementary], R-0048 step 2), which is $W = \{0\}$ in the book.

## Abstraction (Sec. 9.1, Alg. 17)

The control transition system $T_c$ has the regions as states. With $P_l = A_l X_l + c_l
\oplus W$ (the image of the region):

- **Inputs that stay in $X$** (Prop. 9.1): $\Sigma^l = \{u \in U : B_l u \in X \ominus
  P_l\}$, computed as a Pontryagin difference, a pre-image under $B_l$ and an intersection
  (the book's vertex form (9.6) is the same set).
- **Inputs that may lead into $X_{l'}$** (Prop. 9.2): $U^{X_l \to X_{l'}} = \{u : B_l u \in
  X_{l'} \oplus (-P_l)\}$ (the hull (9.13) of vertex differences is this Minkowski sum).
- **Inputs that lead exactly into the set of regions $C$** (Prop. 9.3, (9.16)):
  $U_l^C = \Sigma^l \cap \bigcap_{l' \in C} U^{X_l \to X_{l'}} \setminus \bigcup_{l'
  \notin C} U^{X_l \to X_{l'}}$, a finite union of polytopes. ddma intersects with
  $\Sigma^l$ explicitly (Known issues, item 6). It computes all non-empty $U_l^C$ at once
  by splitting $\Sigma^l$ along each $U^{X_l \to X_{l'}}$ in turn (only targets whose box
  hull meets that of $P_l \oplus B_l \Sigma^l$), instead of enumerating the subsets $C$ of
  line 5. For one or two inputs the splitting clips vertex lists exactly
  (Sutherland-Hodgman); otherwise it uses `Polytope.difference`. Pieces without interior
  are dropped.
- **Robust inputs** (Alg. 17 line 7, (9.4)): an input region enters when the largest
  Chebyshev ball of one of its pieces has radius $r > \varepsilon$; the abstract input is
  that ball's centre, and every concrete input within distance $\varepsilon$ of it leads
  only into regions of $C$ (R-0048 step 1 for closed sets).
- **Blocking** (line 13): regions without inputs are removed recursively, with every input
  of other regions that may lead into them.
- **Reduction** (Remark 9.1): an input whose successor set contains that of another input of
  the same kind (both stuttering or both not) is dropped.

## Stuttering (Sec. 9.3)

An input region with $l \in C$ can loop at $l$. It is *stuttering* (Def. 9.2) when no input
sequence from it keeps the state in $X_l$ forever; then a play that loops at $l$ forever is
not realisable and may be ignored by the synthesis. Prop. 9.5 recognises it when $0 \notin
\operatorname{hull}\{(A_l - I)v_x + B_l v_u + c_l\}$ over the vertices $v_x$ of $X_l$ and
$v_u$ of the input set. ddma uses only that "if" direction, by the separating-hyperplane LP
(maximise $t$ subject to $a^\top z \ge t$ on all those points, $\lVert a \rVert_\infty \le
1$), with a margin $t > \delta_0$ so that the closed set used is stuttering too (R-0048
step 3, which also bounds how long a trajectory can stay). When the whole region is not
stuttering, Prop. 9.6 proposes the subsets $\hat U_l^C = \{u \in U_l^C : a^\top(B_l u
+ (A_l - I)v_x + c_l) > 0\ \forall v_x\}$ for a direction $a$; as stated, with a strict
inequality and no margin, such a set need not be stuttering (Known issues, item 9). ddma
uses Prop. 9.6 with its margin, $\ge \delta$ instead of $> 0$ (R-0048 step 3). The book
gives no rule for choosing $a$ (Ch. 8, Prop. 8.3, samples parameters by "uniform sampling";
nothing similar is said in Ch. 9); ddma tries `n_directions` (default 32) evenly spaced directions in
the plane (seeded random unit vectors in higher dimension) plus the LP direction at the
region's centre input, and keeps the subset with the largest Chebyshev radius when it
exceeds $\varepsilon$.

## Synthesis (Sec. 9.2 and Ch. 5)

The specification is a deterministic automaton ({class}`ddma.core.Automaton`, any
Emerson-Lei acceptance with positional strategies: Büchi, co-Büchi, Rabin, parity) reading
the word of regions; propositions are sets of regions. The book translates the LTL formula
to a Rabin automaton and solves a Rabin game on the product with $T_c$ (Algs. 10-11, with
the modified attractors of Defs. 9.3-9.4 for stuttering inputs). ddma:

- builds the product game (controller picks an abstract input, environment a successor in
  its $C$; the automaton reads the region; a missing automaton edge loses for the
  controller);
- encodes stuttering instead of modifying the attractors (R-0048 step 4): a controller
  vertex remembers the stuttering input that has just looped at its region; every edge
  except "repeat that input on that loop" carries an extra colour `change`; the winning
  condition is the automaton's condition or $\mathrm{Fin}(\mathtt{change})$;
- solves it with {func}`ddma.synthesis.games.solve_emerson_lei` (Zielonka-tree recursion).

The controller (Def. 9.1) reads the region of the state, keeps the automaton state and the
one stuttering memory, and applies the centre of the chosen input region. Prop. 9.4: from
every state of a winning region, every closed-loop trajectory satisfies $\varphi$ for every
perturbation of the applied input of size below $\varepsilon$ (and every $w \in W$).

The book's specifications are given as LTL formulas. ddma has no LTL-to-automaton
translator in its dependencies (Spot is used in CI only, tools line of the project map), so
the reproduction stores hand-written deterministic automata in HOA format
(`reproductions/data/yordanov2012/`), each checked by tests against small words.

## Guarantee

`SpecificationSatisfied` (LTL, through the automaton) from every state of a winning region,
under input perturbations below $\varepsilon$. Status:

- **published** without stuttering inputs and without a disturbance: Prop. 9.4 with
  Props. 9.1-9.3 and (9.4), on ddma's closed-set computation (R-0048 step 1, elementary);
- **new, reviewed (R-0049)** when stuttering inputs are used (ddma's margin and game
  encoding, R-0048 steps 3-4): a full proof with input perturbations and disturbances was
  written and independently reviewed on 2026-12-10 (private note R-0049). The code label
  stays `new_unproven` until the result is published, as for every new result;
- **new, unproven (R-0048)** when $W \ne \{0\}$ without stuttering inputs (step 2,
  elementary and written out on the register page, reviewed with the method's pull request,
  but without a published proof).

Assumptions carried by the guarantee: no state on a region boundary (the book's assumption);
linear programs and hulls in floating point, not certified (sets are not outward-rounded).
The tests check the abstraction's successor sets by sampling states and perturbed inputs,
and the reproduction checks every closed loop by simulation.

## Record

`PWAControlAbstraction.as_abstraction(system)` (default `system`: `PWASystem.to_system()`, the
core `PiecewiseSystem` of the PWA system, one affine mode per region) puts the control
transition system $T_c$ on the
left of an alternating simulation (`tabuada2009verification`, Def. 4.19) of the concrete system:
region membership as the relation (`RegionMembership`, the region `region_of` gives a state),
the region index as output on both sides, and the interface "any input within $\varepsilon$ of
the centre of the abstract input" (`InputBall`). That every such input sends the whole region
into the regions of its successor set and keeps it in $X$ is (9.4) with Props. 9.1-9.3; reading
it as an alternating simulation is elementary. Status as the abstraction's guarantee (R-0048;
new, unproven with a disturbance). The harness gives this record for `ddma.pwa_control.safety`.

## Complexity

Per region: one Pontryagin difference and pre-image ($|$rows of $X| \cdot |V(P_l)|$
support evaluations), one Minkowski sum per target region that passes the box test, and a
split whose pieces can grow exponentially with the number of targets in the worst case
(the book: $2^{|L|}$ subsets $C$ per region); in practice the successor sets are small.
Each piece costs one Chebyshev-ball LP, each stuttering test one LP. The game has at most
$|L| \cdot |S| \cdot (1 + \#\text{stuttering inputs per region})$ controller vertices
($S$ automaton states). Two tanks (49 regions): 8 s; toggle switch (36 regions, 887
non-empty input regions): about 50 s, almost all in the stuttering subsets.

## Reproduction (`reproductions/tac2012_yordanov.py`)

Full tier (about 3 minutes). `--figure PATH` draws the regions, the winning sets and sample
closed loops.

| Example | Book | ddma | Verdict |
|---|---|---|---|
| 6.1, 1-D PWA, $x(0) = 5$ | word 1 1 1 2 3 1 2 3 2 3 2 | same | ✅ |
| 6.2, 2-D PWA, $x(0) = (7.7, 2.5)$ | word 3 1 1 1 2 Out, $x(5) = (0.5489, 1.2808)$ | same | ✅ (mode labels read off Fig. 6.2a: the only assignment that gives the word) |
| 9.2, two tanks, $G(\varphi_1 \to F \varphi_2)$, with stuttering | strategy from regions 1-48 | regions 1-44 | ❌ differs (Known issues, item 1) |
| 9.2, without stuttering | regions 29-48 | regions 10-14, 16-44 | ❌ differs (item 2) |
| 9.3/9.4, toggle switch, abstraction | 949 non-empty, 684 with $r > \varepsilon$, 222 kept (42 deterministic, 109 stuttering) | 887, 560, 259 (23 deterministic, 110 stuttering; 212 stuttering subsets added); 173 other regions have a radius equal to $\varepsilon$ up to rounding and are not counted as larger | ≈ (thresholds inferred, item 3) |
| 9.3, $FG\varphi_1 \wedge G\neg\varphi_2$, with stuttering | no strategy from regions 13-20 | no strategy from regions 17-20 | ≈ (ddma wins more) |
| 9.3, without stuttering | no strategy except from region 10 | same | ✅ |
| 9.4, $G(F\varphi_1 \wedge F\varphi_2 \wedge \neg(\varphi_3 \vee \varphi_4))$, with stuttering | no strategy from regions 1-4, 33-36 | same | ✅ |
| 9.4, without stuttering | no strategy anywhere | same | ✅ |

Every closed loop simulated (two tanks: 88 and 68 runs of 400 steps; toggle: 64 runs of 600
and 56 runs of 1000 steps, inputs perturbed uniformly in the open $\varepsilon$-ball)
satisfies its specification, and a one-step check of the abstraction (6,750 and 12,850
sampled pairs of a state and a perturbed input) finds no successor outside the input's
$C$. The book's figures (closed-loop trajectories) are shown as simulations only; their
initial states are not printed.

## Comparison

`ddma.pwa_control.safety` (model track, task `invariant_set`) treats a linear benchmark
entry as a one-mode PWA system on a uniform grid of regions (at most 6 per axis), with the
entry's box disturbance as $W$, $\varepsilon = 10^{-3}$ times the smallest input range, no
stuttering, and the safety automaton "always safe". It applies to discrete-time linear
entries with at most two states and two inputs and a box input set; today that is
`thermal_two_zone`, where it certifies the whole safe set (fraction 1.0, 0 violations, about
9 s on the quick preset; `ddma.linear_symbolic.safety` 0.98). Its strength is elsewhere:
genuinely piecewise-affine systems and LTL specifications, for which ddma has no benchmark
entries yet (the book's tanks and toggle switch are candidates, handoff).

## Known issues in the source

Logged in `literature-errata.md` (entries 107-116):

1. **Example 9.2, winning set with stuttering (suspected error).** The book reports a
   strategy from every region except 49. In region 49 (the top corner, both tanks between
   0.6 and 0.7) the only input that keeps the whole region in $X$ is $u = 0$:
   $\Sigma^{49} = \{0\}$ (any inflow pushes the corner $(0.7, 0.7)$ out), so no input region
   has Chebyshev radius above $\varepsilon$ and Alg. 17 line 13 removes the region. Every
   input of region 48 may lead into 49 (example: from $(0.599, 0.699)$ with $u = 0$ the
   successor is $(0.616, 0.656)$, in region 49), so 48 goes too, and then 47, 46 and 45
   recursively through the regions already removed. The book's result is inconsistent
   with its own line 13 unless the example data differ from the printed ones.
   Not checked against the TAC paper or the authors' tool (conPAS2).
2. **Example 9.2 without stuttering.** The book reports regions 29-48; ddma finds a
   different set, 10-14, 16-44 (more regions, but without 45-48, see item 1). ddma's set is checked by simulation (68 runs, 0 violations), so the
   difference is not unsoundness in ddma, but its cause is not found (possibly a different
   $\varepsilon$ handling, or the book's Remark 9.1 reduction across kinds).
3. **Toggle switch thresholds not printed** (Examples 9.3-9.4). ddma infers them (script
   docstring); the counts of the abstraction differ by 6-15 % and Ex. 9.3 with stuttering
   wins four more regions, which may come from the inferred thresholds or the direction
   sampling.
4. **Example 6.1:** $w_L(11)$ is listed twice in the text (typo, minor).
5. **Prop. 9.5 "only if":** fails when $U_l^C$ is not convex or the fixed point lies on the
   region's boundary (minor; ddma uses only the "if" direction).
6. **(9.15)-(9.16)** do not intersect with $\Sigma^l$, so read literally $U_l^C$ contains
   inputs that leave $X$; Alg. 17 implies the intersection (minor; ddma intersects).
7. **Proof of Prop. 9.2:** the upper limits of the sums over $\lambda$ and $\mu$ are
   swapped (typo, minor).
8. **Prop. 9.6 gives no rule for the direction $a$**; ddma's choice is stated above
   (minor).
9. **Prop. 9.6 is false as stated (MAJOR for the statement, not for ddma).** With the strict
   inequality and no margin, $\hat U_l^C$ need not be stuttering: for $X_l = (0, 1)$,
   $x^+ = x + u$, $a = 1$, $\hat U_l^C = \{u > 0\}$ and the inputs $u(i) = 0.1 \cdot
   2^{-i}$ keep the state in $X_l$ forever. The proof's step "$0 \notin$ hull of the
   vertex combinations" fails because the closure's vertices lie on $a^\top z = 0$. With a
   uniform margin $\delta > 0$ (ddma, R-0048 step 3), or with inputs restricted to a
   compact subset as the $\varepsilon$-robust centres are, it holds (proved in R-0049, new,
   reviewed: so the inputs the book's algorithm applies are still stuttering). A complete
   example in the book's own terms: regions $(0,1)$, $(1,2)$, $x^+ = x + u$,
   $U = [-1, 1]$ give $U_1^{\{1,2\}} = (0, 1)$, which for $a = 1$ is its own subset of
   Prop. 9.6 ("stuttering") while the hull of Prop. 9.5 is $[0, 1] \ni 0$ ("not
   stuttering").
10. **Def. 9.2** reads "$k > 1$" where $k \ge 1$ is meant, and Prop. 9.6 writes
    "$- c_l$" for "$- a^\top c_l$" (typos, minor).

## Deviations from the source

- Closed regions and input sets instead of open ones (R-0048 step 1).
- All $U_l^C$ by splitting $\Sigma^l$ instead of enumerating subsets $C$ (same sets).
- Stuttering only through the margin test (Prop. 9.5 "if", Prop. 9.6 with a margin) and the
  game encoding instead of modified attractors (R-0048 steps 3-4).
- Every non-empty target region splits $\Sigma^l$, also one reached only through a thin
  set of inputs; only pieces without interior are dropped.
- Optional additive disturbance (R-0048 step 2).
- Hand-written deterministic automata instead of an LTL translator.
