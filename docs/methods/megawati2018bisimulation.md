# Bisimulation of linear differential-algebraic systems (Megawati and van der Schaft 2018)

**Source:** `megawati2018bisimulation` (Megawati and van der Schaft, "Bisimulation
equivalence of differential-algebraic systems", International Journal of Control 91(1),
2018, pp. 45-56; arXiv 1512.04689v3, read in full on 2026-12-21; the journal version was not
available to compare). Eq. (2), Defs. 1-4, Thm. 2, Algorithms 1-2, Props. 3-7, Cors. 2-4,
Thms. 4-5, Example 1, Sec. 3.2 and Sec. 5. Theory register:
[R-0087](../theory/R-0087.md) (and [R-0086](../theory/R-0086.md) for ordinary systems).
**Code:** {mod}`ddma.methods.subspace_bisimulation`, the same functions as for ordinary
systems ({func}`~ddma.methods.subspace_bisimulation.check_relation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_bisimulation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_simulation`,
{func}`~ddma.methods.subspace_bisimulation.bisimilar`,
{func}`~ddma.methods.subspace_bisimulation.simulated_by`,
{func}`~ddma.methods.subspace_bisimulation.relation_guarantee`,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction`), now accepting
{class}`ddma.core.LinearDescriptorSystem` records, and
{func}`~ddma.methods.subspace_bisimulation.unconstrained_descriptor_system`; reproduction
`reproductions/ijc2018_megawati.py`; tests `tests/test_subspace_bisimulation_dae.py`.

Catalogue entry #5 of the abstraction-methods plan, wave 5, roadmap M5.11. It extends
{doc}`vanderschaft2004equivalence` (M5.10) from $\dot x = Ax + Bu + Ew$ to implicit
equations, using the descriptor record and the consistent subspace of the core (CR-3,
{doc}`../guides/implicit`). The ordinary case is the special case $M_i = I$ (Remark 5): the
code gives the same answers as before for ordinary systems, and a descriptor system can be
compared with an ordinary one.

## Status

- MATLAB: planned (full parity, later stage; together with M5.10 and the descriptor record).
- Comparison: not comparable because the method (as M5.10) relates two linear systems
  with unconstrained inputs and disturbances by an exact relation, with no finite abstraction
  and no control or verification task on a bounded set.

## Systems

$$\Sigma_i:\quad M_i \dot x_i = A_i x_i + B_i u + E_i w_i, \qquad y_i = C_i x_i, \qquad i =
1, 2,$$

with $M_i, A_i$ of size $q_i \times n_i$ ($q_i$ equations, possibly singular or not square),
a common input $u$ and output space, and free disturbances $w_i$ (the source writes $E_i
\dot x_i = A_i x_i + B_i u + G_i d_i$; ddma keeps $E$ for the disturbance matrix, Concepts,
Notation). Inputs are piecewise-continuous and unconstrained. ddma refuses discrete time,
a feedthrough $D$ and custom output maps. Build such a system with
{func}`~ddma.methods.subspace_bisimulation.unconstrained_descriptor_system` or any
continuous-time {class}`~ddma.core.LinearDescriptorSystem` (its sets are not used).

**Consistent subspace** $\mathcal{V}_i^*$ (eq. (2)): the largest subspace $\mathcal{V}$ with
$A_i \mathcal{V} \subseteq M_i \mathcal{V} + \operatorname{im} E_i$ and $\operatorname{im}
B_i \subseteq M_i \mathcal{V} + \operatorname{im} E_i$, or empty: the initial states from
which, for every input function, some disturbance and a solution exist
({meth}`~ddma.core.LinearDescriptorSystem.consistent_basis`).

## Relation (Def. 1, Thm. 2)

A subspace $\mathcal{R}$ with $\pi_i(\mathcal{R}) \subseteq \mathcal{V}_i^*$ is a
bisimulation relation when, from every related pair and for every common input function,
each solution of one system is matched by a solution of the other staying in $\mathcal{R}$,
and $C_1 x_1 = C_2 x_2$ on $\mathcal{R}$. With $\mathcal{G}_i = M_i^{-1}(\operatorname{im}
E_i) \cap \mathcal{V}_i^*$ and $\mathcal{E} = \operatorname{im} E_1 \times \operatorname{im}
E_2$ (in the space of the $q_1 + q_2$ equations) this holds iff (eq. (30))

- (a) $\mathcal{R} + (\mathcal{G}_1 \times 0) = \mathcal{R} + (0 \times \mathcal{G}_2)$;
- (b) $\operatorname{diag}(A_1, A_2)\, \mathcal{R} \subseteq \operatorname{diag}(M_1, M_2)\,
  \mathcal{R} + \mathcal{E}$;
- (c) $\operatorname{im} \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} \subseteq
  \operatorname{diag}(M_1, M_2)\, \mathcal{R} + \mathcal{E}$;
- (d) $\mathcal{R} \subseteq \ker [C_1,\ -C_2]$.

Simulation (Def. 4, Prop. 5): (a) one-sided, $\mathcal{R} + (\mathcal{G}_1 \times 0)
\subseteq \mathcal{R} + (0 \times \mathcal{G}_2)$. Bisimilar (Def. 2): some bisimulation
relation with $\pi_i(\mathcal{R}) = \mathcal{V}_i^*$ (not $\mathbb{R}^{n_i}$: inconsistent
states are never related). When a consistent subspace is empty there is no relation at all
({func}`~ddma.methods.subspace_bisimulation.check_relation` reports `consistent=False`).

## Largest relation (Algorithms 1-2, Prop. 3)

$$\mathcal{R}^0 = \mathbb{R}^{n_1 + n_2}, \qquad \mathcal{R}^{j+1} = \{z \in \mathcal{R}^j
\cap \ker[C_1, -C_2] : \operatorname{diag}(A_1, A_2) z \in \operatorname{diag}(M_1, M_2)
\mathcal{R}^j + \mathcal{E}\},$$

then (a) and (c) checked once on the limit [elementary, R-0087 step 1, as R-0086 step 1].

## Special cases from the source, checked

- **Disturbance eliminated** (Sec. 3.2, eqs. (45)-(49)): $\dot x = Ax + Bu + Gd$ and
  $G^\perp \dot x = G^\perp(Ax + Bu)$ have the same bisimulation relations. Checked on random
  pairs (tests) and in the reproduction (item 3).
- **Regular, invertible $M_i$** (Thm. 5): a bisimulation relation exists iff the transfer
  matrices are equal, through the Krylov space of eq. (55). The printed eq. (55) has
  $E_2^{-1}A_1$ where $E_2^{-1}A_2$ is meant (R-0087 step 3); the printed version fails (b)
  and (d) on the reproduction's pair.
- **Example 1** (regular, equal transfer matrices, singular $M_i$): both consistent subsets
  are empty, so no relation; Thm. 5 needs invertible $M_i$.

## Abstraction by a linear map (Sec. 5)

For a surjective $H$ with $\ker H \subseteq \ker C$ and $K$ a basis of $\ker H$,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction` returns the descriptor
system of eq. (63),

$$M H^+ \dot z = A H^+ z + B u + [E,\ MK,\ AK]\, \bar w, \qquad y = C H^+ z,$$

with the relation $\{(x, Hx) : x \in \mathcal{V}^*\}$. **Restriction added:** Sec. 5 states that the
whole graph $\{(x, Hx)\}$ is a simulation relation. It does map solutions to solutions, but
Def. 4 asks a simulation relation to project into $\mathcal{V}^*$, and when $\mathcal{V}^*
\ne \mathbb{R}^n$ the whole graph does not, and fails condition (59b) (example: $\dot x_1 =
-x_1 + u$, $0 = x_2 - x_1$, $y = x_1 + x_2$, $H = (1\ 1)$). The graph restricted to
$\mathcal{V}^*$ is a simulation relation in the sense of Def. 4 and relates every consistent
state [elementary, R-0087 step 2]. For an ordinary system
({class}`~ddma.core.LinearSystem`) the function keeps the explicit form of M5.10.

## Guarantee

`LinearRelationHolds`, as for M5.10, citing Thm. 2 (eq. (30)) or Prop. 5 (eq. (59)) and
naming R-0086 and R-0087. Status **published**, with the elementary steps of R-0087.
Assumptions: unconstrained inputs and disturbances; before the rank decisions each
descriptor system is brought to $\operatorname{diag}(I, 0)$ form by its singular value
decomposition (equations multiplied on the left, orthogonal change of state; the relations
are mapped back), because otherwise the recursion loses accuracy by about the condition
number of $M_i$ per round; floating-point rank decisions on matrices scaled to norm 1 (each of $A_\times$, $M_\times$, $B_\times$, $C_\times$ by its own
norm; the conditions do not change), with nonzero entries below $10^{-7}$ of the norm
refused.

## Record

No {class}`ddma.core.Abstraction` record, for the reason given on the M5.10 page: the
relation is between two continuous-time systems for all input functions, and ddma's
relation kinds are step-based. A relation kind for continuous-time linear relations is left
open (handoff; it would serve M5.10 and M5.11 together).

## Complexity

The consistent subspaces (at most $n_i + 1$ rounds each) and then at most $n_1 + n_2 + 1$
rounds of singular value decompositions of matrices with $q_1 + q_2$ or $n_1 + n_2$ rows:
$O((q_1 + q_2 + n_1 + n_2)^4)$ flops in the worst case.

## Reproduction (`reproductions/ijc2018_megawati.py`)

Quick tier, checked by `reproductions/check_numbers.py`. **Example 1**, the paper's only
numerical example, is now fully reproduced: regular pencils, transfer matrix $-1$ for both,
empty consistent subsets, and no bisimulation relation (Algorithm 1 returns none). The
script also checks Thm. 5 with eq. (55) (corrected) on an equivalent pair with invertible
$M_i$, Sec. 3.2 on a pair with a disturbance, an index-1 DAE against its ordinary system,
and the abstraction of Sec. 5 (restricted graph holds, whole graph fails (b)).

## Known issues and open points

- The journal version (IJC 91(1)) was not compared with arXiv v3; the typo in eq. (55) and
  the missing restriction in Sec. 5 may be corrected there.
- No quotient (minimal bisimilar descriptor system) yet; not in the source.
- Thm. 4 (a bisimulation relation between regular systems forces equal transfer matrices)
  is used in the tests only through Example 1 and Thm. 5; no separate check.
- Discrete-time descriptor systems are refused (the source is continuous time).
