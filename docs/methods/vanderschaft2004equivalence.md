# Bisimulation of continuous-time linear systems (van der Schaft 2004)

**Source:** `vanderschaft2004equivalence` (van der Schaft, "Equivalence of dynamical systems
by bisimulation", IEEE TAC 49(12), 2004, pp. 2160-2172). **Not read yet:** its open copies
(University of Groningen and Twente repositories) are on hosts this project's cloud
environment cannot reach (2026-12-21). Everything below is taken from
`megawati2018bisimulation` (Megawati and van der Schaft, IJC 91(1), 2018; arXiv
1512.04689v3, read in full on 2026-12-21), specialised by ddma to the descriptor matrices
equal to the identity: Def. 1-2, 4, Thm. 2, Algorithms 1-2, Props. 3-7, Cor. 2, Thms. 4-5,
Sec. 5. Only one part is stated there to be van der Schaft's: by Remark 5, their Thm. 2
then reduces to van der Schaft's Thm. 2.10; the proofs of their Prop. 3 and Prop. 7 are
said to be analogous to his Thm. 3.4 and Prop. 5.4. Theory register: [R-0086](../theory/R-0086.md). **Code:**
{mod}`ddma.methods.subspace_bisimulation`
({class}`~ddma.methods.subspace_bisimulation.SubspaceRelation`,
{func}`~ddma.methods.subspace_bisimulation.check_relation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_bisimulation`,
{func}`~ddma.methods.subspace_bisimulation.maximal_simulation`,
{func}`~ddma.methods.subspace_bisimulation.bisimilar`,
{func}`~ddma.methods.subspace_bisimulation.simulated_by`,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction`); reproduction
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
  no control or verification task on a bounded set; the model-reduction track could compare
  {func}`~ddma.methods.subspace_bisimulation.projected_abstraction` with balanced
  truncation once a bisimulation-based reduction is chosen (handoff of the wave 5 thread).

## Systems

$$\Sigma_i:\quad \dot x_i = A_i x_i + B_i u + E_i w_i, \qquad y_i = C_i x_i, \qquad i = 1, 2,$$

with a common input $u \in \mathbb{R}^{n_u}$ and a common output space; the disturbances
$w_i$ are free and model each system's non-determinism (the sources write $G_i d_i$). Inputs
and disturbances are unconstrained (piecewise-continuous functions); the input and
disturbance sets of a {class}`ddma.core.LinearSystem` are not used. ddma refuses discrete
time, a constant term $c$ and a feedthrough $D$. Build such a system with
{func}`~ddma.methods.subspace_bisimulation.unconstrained_system`.

## Relation (Def. 1, Thm. 2 with Remark 5)

A subspace $\mathcal{R} \subseteq \mathbb{R}^{n_1} \times \mathbb{R}^{n_2}$ is a bisimulation
relation when, from every pair in $\mathcal{R}$ and for every common input function, each
trajectory of one system (for some disturbance function) is matched by a trajectory of the
other (for some disturbance function) with the pair staying in $\mathcal{R}$, and $C_1 x_1 =
C_2 x_2$ on $\mathcal{R}$. With $\mathcal{E} = \operatorname{im} E_1 \times
\operatorname{im} E_2$ this holds iff (eq. (37))

- (a) $\mathcal{R} + (\operatorname{im} E_1 \times 0) = \mathcal{R} + (0 \times
  \operatorname{im} E_2)$;
- (b) $\operatorname{diag}(A_1, A_2)\, \mathcal{R} \subseteq \mathcal{R} + \mathcal{E}$;
- (c) $\operatorname{im} \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} \subseteq \mathcal{R} +
  \mathcal{E}$;
- (d) $\mathcal{R} \subseteq \ker [C_1,\ -C_2]$.

A simulation relation of $\Sigma_1$ by $\Sigma_2$ (Def. 4, Prop. 5) has (a) replaced by
$\mathcal{R} + (\operatorname{im} E_1 \times 0) \subseteq \mathcal{R} + (0 \times
\operatorname{im} E_2)$. Bisimilar (Def. 2): some bisimulation relation projects onto both
state spaces; $\Sigma_1$ is simulated by $\Sigma_2$: some simulation relation projects onto
$\mathbb{R}^{n_1}$. Bisimilar systems have the same input-output behaviour (Prop. 4); without
disturbances, a bisimulation relation exists iff the transfer matrices are equal (Thms. 4-5),
the converse direction through $\mathcal{R} = \operatorname{im}\begin{bmatrix} B_1 & A_1 B_1 &
\cdots \\ B_2 & A_2 B_2 & \cdots\end{bmatrix}$ (eq. (55)).

{func}`~ddma.methods.subspace_bisimulation.check_relation` checks (a)-(d) for any given
subspace and says which fail.

## Largest relation (Algorithms 1-2, Prop. 3)

$$\mathcal{R}^0 = \mathbb{R}^{n_1 + n_2}, \qquad \mathcal{R}^{j+1} = \{z \in \mathcal{R}^j
\cap \ker[C_1, -C_2] : \operatorname{diag}(A_1, A_2) z \in \mathcal{R}^j + \mathcal{E}\}$$

stops after at most $n_1 + n_2 + 1$ steps at the largest subspace $\mathcal{R}^*$ with (b) and
(d). The sources check (a) at every step; ddma checks it once on $\mathcal{R}^*$, which gives
the same answer [elementary, R-0086 step 1]. If $\mathcal{R}^*$ satisfies (a) and (c) it is
the largest bisimulation relation, otherwise there is none (text after Prop. 3). The same
recursion with the one-sided (a) gives the largest simulation relation (Algorithm 2); when
each system simulates the other, the largest simulation relations and the largest
bisimulation relation coincide (Prop. 7).

## Abstraction by a linear map (Sec. 5)

For a surjective $H$ with $\ker H \subseteq \ker C$ and $K$ a basis of $\ker H$,
{func}`~ddma.methods.subspace_bisimulation.projected_abstraction` returns

$$\dot z = H A H^+ z + H B u + [H E,\ H A K]\, \bar w, \qquad y = C H^+ z,$$

and the graph $\{(x, Hx)\}$ is a simulation relation of $\Sigma$ by it. The source gives
a corresponding abstraction in descriptor form ($H^+ \dot z = A H^+ z + B u + [E, K, AK] d$, eq. (63));
ddma's explicit form and its check against Prop. 5 are [elementary, R-0086 step 2]. When
$\ker H$ is $A$-invariant the added disturbance $HAK$ is zero.

## Guarantee

`LinearRelationHolds` (a claim of the module): the returned subspace is a bisimulation
(simulation) relation. Status **published** (`megawati2018bisimulation` with the descriptor
matrices equal to the identity; van der Schaft 2004 as restated there), with the two
elementary steps of R-0086. Assumptions carried: unconstrained inputs and disturbances; rank
decisions in floating point on matrices scaled to norm 1 (singular values below $10^{-10}$
count as zero in the recursion, residual norms below $10^{-7}$ in the membership checks),
not exact arithmetic. Systems whose stacked matrices have nonzero entries below $10^{-7}$
of their norm (time scales or gains too far apart) are refused rather than decided wrongly.
The guarantee of a given relation ({func}`~ddma.methods.subspace_bisimulation.relation_guarantee`)
is issued only after {func}`~ddma.methods.subspace_bisimulation.check_relation` passes, and
names the two systems.

## Record

No {class}`ddma.core.Abstraction` record: the relation holds for all input *functions* in
continuous time between two infinite systems, and ddma's relation kinds are step-based
(transition systems). A relation kind for continuous-time linear relations is still open; it
would serve M5.11 (the descriptor version) too.

## Complexity

At most $n_1 + n_2 + 1$ rounds, each a few singular value decompositions of matrices with
$n_1 + n_2$ rows: $O((n_1 + n_2)^4)$ flops in the worst case.

## Reproduction (`reproductions/tac2004_vanderschaft.py`)

Quick tier (well under a second), checked by `reproductions/check_numbers.py`. It checks the
restated results on constructed systems: Thm. 5 with eq. (55) (a minimal system against a
non-minimal realization whose extra state is unobservable: eq. (55) gives a relation, and
bisimilarity, checked additionally, holds; the largest relation contains eq. (55)); no relation for
a different transfer matrix; the non-determinism pair $\dot x = w$ against $\dot x = 0$
(output $x$): simulation one way only, the diagonal fails (a); Prop. 7 on a pair with a
disturbance; and the abstraction by $z = Hx$. The tests also check the largest relation
against the unobservable subspace of the product system when there are no disturbances
(Kalman), and outputs along sampled trajectories (Prop. 4).

**Not yet reproduced:** the examples and results of van der Schaft 2004 itself (the paper has
not been read; see the reason above). Listed in `docs/REPRODUCTION.md`, "Not yet reproduced".

## Known issues and open points

- The 2004 paper must still be read to check that ddma's statements match it (theorem
  numbers, the exact form of the algorithm, its examples, and its parts on nonlinear
  systems and on transfer matrices with disturbances).
- No quotient (minimal bisimilar system) yet: the largest self-bisimulation of a system
  gives one, but the construction is not in the sources read.
- Descriptor systems: done in M5.11, {doc}`megawati2018bisimulation` (the same functions
  take {class}`ddma.core.LinearDescriptorSystem` records).
