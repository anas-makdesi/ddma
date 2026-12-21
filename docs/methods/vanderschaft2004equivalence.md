# Bisimulation of continuous-time linear systems (van der Schaft 2004)

**Source:** `vanderschaft2004equivalence` (van der Schaft, "Equivalence of dynamical systems
by bisimulation", IEEE TAC 49(12), 2004, pp. 2160-2172), read in full on 2026-12-21 from the
open copy in the University of Groningen repository. That copy is the author's 24-page
version marked "to appear"; the numbers of definitions, theorems and equations on this page
are those of that copy (the journal version was not compared). The same results, for
descriptor systems, are in `megawati2018bisimulation` (Megawati and van der Schaft, IJC
91(1), 2018; arXiv 1512.04689v3); with the descriptor matrices equal to the identity they
reduce to the ones here (their Remark 5). Theory register: [R-0086](../theory/R-0086.md).
**Code:** {mod}`ddma.methods.subspace_bisimulation`
({class}`~ddma.methods.subspace_bisimulation.SubspaceRelation`,
{func}`~ddma.methods.subspace_bisimulation.check_relation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_bisimulation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_simulation`,
{func}`~ddma.methods.subspace_bisimulation.bisimilar`,
{func}`~ddma.methods.subspace_bisimulation.simulated_by`,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction`,
{func}`~ddma.methods.subspace_bisimulation.bisimulation_reduction`); reproduction
`reproductions/tac2004_vanderschaft.py`; tests `tests/test_subspace_bisimulation.py`.

Catalogue entry #4 of the abstraction-methods plan, wave 5, roadmap M5.10. It is the first
method in ddma whose relation is a **linear subspace** between two continuous systems (no
grid, no finite system on either side), checked and computed by linear algebra alone. The
descriptor (DAE) version, Megawati and van der Schaft 2018 (#5, M5.11), builds on the same
code.

## Status

- MATLAB: planned (full parity, later stage; needs only `orth`, `null` and `svd`).
- Comparison: not comparable because the method relates two linear systems with
  unconstrained inputs and disturbances by an exact relation, with no finite abstraction and
  no control or verification task on a bounded set. The model-reduction track could compare
  {func}`~ddma.methods.subspace_bisimulation.bisimulation_reduction` (an exact reduction:
  the smallest bisimilar system) with balanced truncation (an approximate one).

## Systems

$$\Sigma_i:\quad \dot x_i = A_i x_i + B_i u + E_i w_i, \qquad y_i = C_i x_i, \qquad i = 1, 2,$$

with a common input $u \in \mathbb{R}^{n_u}$ and a common output space; the disturbances
$w_i$ are free and model each system's non-determinism (the paper writes $G_i d_i$, eq.
(3)). Inputs and disturbances are unconstrained (the paper allows, for example, piecewise
$C^\infty$ functions with continuous states); the input and disturbance sets of a
{class}`ddma.core.LinearSystem` are not used. ddma refuses discrete time (the paper says
the same conditions hold there, Remark 2.13, but ddma has not checked that), a constant
term $c$ and a feedthrough $D$. Build such a system with
{func}`~ddma.methods.subspace_bisimulation.unconstrained_system`.

## Relation (Def. 2.1, Thm. 2.10)

A subspace $\mathcal{R} \subseteq \mathbb{R}^{n_1} \times \mathbb{R}^{n_2}$ is a bisimulation
relation when, from every pair in $\mathcal{R}$ and for every common input function, each
trajectory of one system (for some disturbance function) is matched by a trajectory of the
other (for some disturbance function) with the pair staying in $\mathcal{R}$ and $C_1 x_1 =
C_2 x_2$ (Def. 2.1). With $\mathcal{E} = \operatorname{im} E_1 \times \operatorname{im} E_2$
this holds iff (Thm. 2.10, eq. (14))

- (a) $\mathcal{R} + (\operatorname{im} E_1 \times 0) = \mathcal{R} + (0 \times
  \operatorname{im} E_2)$;
- (b) $\operatorname{diag}(A_1, A_2)\, \mathcal{R} \subseteq \mathcal{R} + \mathcal{E}$;
- (c) $\operatorname{im} \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} \subseteq \mathcal{R} +
  \mathcal{E}$;
- (d) $\mathcal{R} \subseteq \ker [C_1,\ -C_2]$.

(The paper writes $\mathcal{R}_e = \mathcal{R} + (\operatorname{im} E_1 \times 0)$ in (b),
(c); under (a) it equals $\mathcal{R} + \mathcal{E}$.) A simulation relation of $\Sigma_1$ by
$\Sigma_2$ (Def. 5.1, Prop. 5.2) has (a) replaced by $\mathcal{R} + (\operatorname{im} E_1
\times 0) \subseteq \mathcal{R} + (0 \times \operatorname{im} E_2)$ and $\mathcal{R} + (0
\times \operatorname{im} E_2)$ in (b), (c), which equals $\mathcal{R} + \mathcal{E}$ under
the one-sided (a). Bisimilar (Def. 2.5): some bisimulation relation projects onto both
state spaces; $\Sigma_1$ is simulated by $\Sigma_2$: some simulation relation projects onto
$\mathbb{R}^{n_1}$. Bisimilar systems have the same input-output behaviour (Prop. 2.14), not
conversely with disturbances (Example 2.15); without disturbances equal behaviours imply
bisimilarity (Thm. 6.2) and a bisimulation relation exists iff the transfer matrices are
equal (Thm. 6.3).

{func}`~ddma.methods.subspace_bisimulation.check_relation` checks (a)-(d) for any given
subspace and says which fail.

## Largest relation (Algorithm 3.3, Thm. 3.4, eq. (44))

$$\mathcal{R}^0 = \mathbb{R}^{n_1 + n_2}, \qquad \mathcal{R}^{j+1} = \{z \in \mathcal{R}^j
\cap \ker[C_1, -C_2] : \operatorname{diag}(A_1, A_2) z \in \mathcal{R}^j + \mathcal{E}\}$$

stops after at most $n_1 + n_2 + 1$ steps at the largest subspace $\mathcal{R}^*$ with (b) and
(d). Algorithm 3.3 builds condition (a) into every step (a step whose subspace fails it is
empty, Thm. 3.4); ddma checks (a) once on $\mathcal{R}^*$, which gives the same answer
[elementary, R-0086 step 1]. If $\mathcal{R}^*$ satisfies (a) and (c) it is the largest
bisimulation relation, otherwise there is none (text after Thm. 3.4; Cor. 3.5 for
bisimilarity). The same recursion with the one-sided (a) gives the largest simulation
relation (eq. (44)); when each system simulates the other, the largest simulation relations
and the largest bisimulation relation coincide (Prop. 5.4).

## Reduction by bisimulation (Sec. 4)

The bisimulation equivalence relations of $\Sigma$ with itself correspond one to one to the
subspaces $\bar{\mathcal{R}}$ with $A \bar{\mathcal{R}} \subseteq \bar{\mathcal{R}} +
\operatorname{im} E$ and $\bar{\mathcal{R}} \subseteq \ker C$ (Thm. 4.2, eq. (29)).
{func}`~ddma.methods.subspace_bisimulation.bisimulation_reduction` factors such a subspace
out: with $K$ such that $(A + EK)\bar{\mathcal{R}} \subseteq \bar{\mathcal{R}}$ (eq. (31))
and $\Pi$ an orthonormal basis of $\bar{\mathcal{R}}^\perp$ as rows (ddma's coordinates on
the quotient $\mathbb{R}^n / \bar{\mathcal{R}}$, eq. (30)),

$$\Sigma_R:\quad \dot x_R = \Pi (A + EK) \Pi^\top x_R + \Pi B u + \Pi E w, \qquad
y = C \Pi^\top x_R \qquad \text{(eqs. (32)-(35))},$$

is bisimilar to $\Sigma$ through $\{(x, \Pi x)\}$ (Prop. 4.3, eq. (36)). By default
$\bar{\mathcal{R}}$ is $\bar{\mathcal{R}}^* = \{x : (x, 0) \in \mathcal{R}^*\}$ for the
largest bisimulation $\mathcal{R}^*$ of $\Sigma$ with itself, the largest controlled
invariant subspace in $\ker C$; $\Sigma_{R^*}$ is then the smallest system bisimilar to
$\Sigma$ by reduction (Prop. 4.3). Without disturbances $\bar{\mathcal{R}}^*$ is the
unobservable subspace and $\Sigma_{R^*}$ is observable (Cor. 6.4).

## Abstraction by a linear map (Sec. 5)

For a surjective $H$ with $\ker H \subseteq \ker C$ and $K$ a basis of $\ker H$,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction` returns the abstraction of
eqs. (45)-(49),

$$\dot z = H A H^+ z + H B u + [H E,\ H A K]\, \bar w, \qquad y = C H^+ z,$$

(the paper writes $\bar C$ with $C = \bar C H$, which is $C H^+$ since $H H^+ = I$), and the
graph $\{(x, Hx)\}$ is a simulation relation of $\Sigma$ by it (text after eq. (49), there
credited to `pappas2003bisimilar` (Pappas, "Bisimilar linear systems", Automatica 39(12), 2003), for $B = 0$, not read here; proof written out in R-0086 step 2). The graph is
a bisimulation relation iff $\ker H$ is controlled invariant, $A \ker H \subseteq \ker H +
\operatorname{im} E$ (same place, via Thm. 4.2). When $\ker H$ is $A$-invariant the added
disturbance $HAK$ is zero.

## Guarantee

`LinearRelationHolds` (a claim of the module): the returned subspace is a bisimulation
(simulation) relation. Status **published** (`vanderschaft2004equivalence`;
`megawati2018bisimulation` restates it), with the elementary step 1 of R-0086. Assumptions
carried: unconstrained inputs and disturbances; rank decisions in floating point on
matrices scaled to norm 1 (singular values below $10^{-10}$ count as zero in the recursion,
residual norms below $10^{-7}$ in the membership checks), not exact arithmetic. Systems
whose stacked matrices have nonzero entries below $10^{-7}$ of their norm (time scales or
gains too far apart) are refused rather than decided wrongly. Round-off is refused too
(for example the structural zeros of $T A T^{-1}$ computed in floating point): size alone
cannot tell it from a real small gain (a coupling of $10^{-15}$ would otherwise make two
systems with different transfer functions bisimilar), so set known zeros to zero first. The guarantee of a given relation
({func}`~ddma.methods.subspace_bisimulation.relation_guarantee`) is issued only after
{func}`~ddma.methods.subspace_bisimulation.check_relation` passes, and names the two systems.

## Record

No {class}`ddma.core.Abstraction` record: the relation holds for all input *functions* in
continuous time between two infinite systems, and ddma's relation kinds are step-based
(transition systems). A relation kind for continuous-time linear relations is still open; it
would serve M5.11 (the descriptor version) too.

## Complexity

At most $n_1 + n_2 + 1$ rounds, each a few singular value decompositions of matrices with
$n_1 + n_2$ rows: $O((n_1 + n_2)^4)$ flops in the worst case. The reduction runs the
recursion on $\Sigma$ with itself ($2n$ rows) plus one least-squares solve.

## Reproduction (`reproductions/tac2004_vanderschaft.py`)

Quick tier (well under a second), checked by `reproductions/check_numbers.py`. The paper
has two examples and no numerical results; the script reproduces both and checks the main
statements on constructed systems:

- **Example 2.15:** $\dot x_1 = x_2$, $\dot x_2 = d_1$, $y = x_1$ against $\dot z = d_2$,
  $y = z$: no bisimulation relation; the output-equality relation fails (a), as the paper
  says ("consider condition (14a)"). ddma also finds that the first is simulated by the
  second and not conversely (not stated in the paper).
- **Example 7.10, last sentence:** with $\dot x_1 = x_2 + d_1$ the system is bisimilar to
  $\dot z = d$, $y = z$; the reduction factors out $\operatorname{span}\{e_2\}$ and leaves one
  state, bisimilar to $\dot z = d$.
- Cor. 6.4 and Prop. 4.3 (a 3-state system with a 2-dimensional unobservable subspace:
  factored out, the 1-state result is observable, bisimilar, keeps the transfer function and
  is minimal); Thm. 6.3 with eq. (54) (an uncontrollable pair with equal Markov parameters:
  a relation exists, not bisimilar); Remark 6.6, eq. (57) (the kernel of the stacked
  $[C_1 A_1^k, -C_2 A_2^k]$, $k < \max(n_1, n_2)$, is $\mathcal{R}^*$; with the second system
  observable it is the graph of $W_2^{-1} W_1$); Cor. 6.5, eq. (56) (both observable: the
  graph of the similarity); Sec. 5 (the graph of $H$ is a bisimulation exactly when $\ker H$
  is controlled invariant, one case each way).
- Part A of the script keeps the earlier checks in the numbering of Megawati and van der
  Schaft 2018.

The tests also compare $\bar{\mathcal{R}}^*$ with Wonham's recursion for the largest
controlled invariant subspace on random systems, the largest relation with the unobservable
subspace of the product system without disturbances (Kalman), and outputs along sampled
trajectories (Prop. 2.14).

**Not yet reproduced** (`docs/REPRODUCTION.md`): Sec. 7 (nonlinear systems, including the
nonlinear system (71) of Example 7.10, whose "deadlock" at $x_2 = 0$ prevents the reduction);
Thm. 4.4 (the reduced relation (40) between two reduced systems; not built).

## Reading notes (typos in the open copy)

- Thm. 3.4, item 3, refers to "Proposition 2.10"; it is Theorem 2.10.
- Eq. (40) reads $\Pi_{R_1} x_2 = x_{R_2}$; $\Pi_{R_2}$ is meant.
- Cor. 6.7 writes the relation as $\{(x_1, S x_2) \mid x_1 \in X_1\}$; $\{(x_1, S x_1)\}$ is
  meant (as in Cor. 4.5).

None affects ddma.

## Known issues and open points

- Thm. 4.4 (reduce both systems of a relation, eq. (40)) is not built.
- Nonlinear systems (Sec. 7): outside the module (linear subspaces only).
- Descriptor systems: done in M5.11, {doc}`megawati2018bisimulation` (the same functions
  take {class}`ddma.core.LinearDescriptorSystem` records).
