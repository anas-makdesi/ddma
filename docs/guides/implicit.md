# Implicit equations

Some systems are given by equations that mix derivatives with plain constraints. In an
electrical circuit, Kirchhoff's current law ties branch currents together, and the law has no
derivative in it. ddma holds the linear ones as {class}`~ddma.core.LinearDescriptorSystem`:

$$
M \dot x = A x + B u + E w \quad\text{(continuous time)}, \qquad
M x^+ = A x + B u + E w \quad\text{(discrete time)}, \qquad y = C x + D u .
$$

$M$ and $A$ are $q \times n_x$: there are $q$ equations in $n_x$ unknowns, and $M$ may be
singular or not square. A zero row of $M$ is an algebraic equation. The source writes the same
system as $E \dot x = A x + B u + G d$ (Megawati and van der Schaft 2018, eq. (1),
`megawati2018bisimulation`). ddma keeps $E$ for the disturbance matrix and $w$ for the
disturbance (see [Notation](../getting-started/concepts.md#notation)), and writes $M$ for the
matrix on the left. Numerical DAE solvers call this matrix the mass matrix.

## Example: a circuit

A voltage source $u$ drives a coil $L$. The coil current $i_L$ splits at a node into a
capacitor branch $i_C$ and a resistor branch $i_R$. With state $x = (v, i_L, i_C, i_R)$, where
$v$ is the capacitor voltage:

| equation | row of $M x' = A x + B u$ |
|---|---|
| capacitor | $C\, \dot v = i_C$ |
| coil | $L\, \dot i_L = u - v$ |
| Kirchhoff's current law at the node | $0 = i_L - i_C - i_R$ |
| Ohm's law | $0 = v - R\, i_R$ |

So $M = \mathrm{diag}(C, L, 0, 0)$. Not every state is allowed: only those with
$i_R = v/R$ and $i_C = i_L - v/R$. On those states the system is the familiar RLC circuit
$C \dot v = i_L - v/R$, $L \dot i_L = u - v$. ddma finds both facts by itself
(`tests/test_descriptor.py`). The circuit is ddma's own example; the source has none.

## Consistent states

The **consistent subspace** $\mathcal{V}^*$ is the largest subspace $\mathcal{V}$ of
$\mathbb{R}^{n_x}$ with

$$
\text{(i)}\; A \mathcal{V} \subseteq M \mathcal{V} + \operatorname{im} E, \qquad
\text{(ii)}\; \operatorname{im} B \subseteq M \mathcal{V} + \operatorname{im} E .
$$

It is called *empty* when no subspace satisfies both. That is different from
$\mathcal{V}^* = \{0\}$ (Megawati and van der Schaft 2018, Sec. 2, eq. (2) and Remark 1).

- **Continuous time.** $\mathcal{V}^*$ is the set of initial states $x_0$ from which, for
  every piecewise-continuous input, some disturbance and a solution exist. Here solutions are
  continuous and piecewise differentiable (same place; Thm. 1 and Cor. 1 build the solutions).
  For inputs and disturbances continuous at time 0, the velocities at a consistent state are
  the vectors $f \in \mathcal{V}^*$ with $M f = A x_0 + B u(0) + E w(0)$ (their Cor. 1,
  eq. (20)).
- **Discrete time** [elementary, below]. $\mathcal{V}^*$ is exactly the set of states from
  which the system never gets stuck, whatever the inputs. ddma takes as successors the
  solutions $x^+ \in \mathcal{V}^*$ of $M x^+ = A x + B u + E w$: those that keep the system
  running. Other solutions of the equation may exist, but from them some input sequence gets
  stuck.

Inputs range over all of $\mathbb{R}^{n_u}$ and disturbances over all of $\mathbb{R}^{n_w}$,
as in the source. Bounded sets change the set of never-stuck states in opposite ways
[elementary, below]:

- a bounded **disturbance** set can shrink it (it stays inside $\mathcal{V}^*$, not always a
  subspace);
- a bounded **input** set whose affine hull is all of $\mathbb{R}^{n_u}$ (for example a box
  with interior) leaves it equal to $\mathcal{V}^*$;
- a **smaller input set** can enlarge it beyond $\mathcal{V}^*$.

A bounded state space $X$ is a further, separate restriction.

**An empty consistent subspace can hide a working system.** In the source's Example 1,
system 1 is $\dot x_1 = x_1$, $0 = x_2 + u$. For a continuous input there is a solution when
$x_2(0) = -u(0)$. But no single initial state works for every input, and an input that jumps
admits no continuous solution, so $\mathcal{V}^*$ is empty. In discrete time with the input
fixed to $u = 0$, every state with $x_2 = 0$ is never stuck: an example of the third case
above. The source's Remark 2 adds the input to the state, which handles input restrictions.

### Computing it

{func}`~ddma.core.consistent_subspace` runs the recursion

$$
\mathcal{V}_0 = \mathbb{R}^{n_x}, \qquad
\mathcal{V}_{j+1} = \mathcal{V}_j \cap A^{-1}\big(M \mathcal{V}_j + \operatorname{im} E\big),
$$

until the dimension stops falling, and then checks (ii). With $E = 0$ this is the Wong
sequence $\mathcal{V}_{j+1} = A^{-1}(M \mathcal{V}_j)$ (Berger and Trenn 2012, Def. 2.1 and
eq. (2.1), `berger2012quasi`), which is nested without the intersection.

**Claim** [elementary]. The recursion stops after at most $n_x$ strict steps. Its limit
$\mathcal{V}_\infty$ is the largest subspace satisfying (i). $\mathcal{V}^*$ is
$\mathcal{V}_\infty$ when (ii) holds for it, and is empty otherwise.

*Proof.* The sequence is nested by construction. Each strict step lowers the dimension, so
there are at most $n_x$ strict steps. At the limit
$\mathcal{V}_\infty \subseteq A^{-1}(M \mathcal{V}_\infty + \operatorname{im} E)$, which is (i).
Let $\mathcal{W}$ satisfy (i). Then $\mathcal{W} \subseteq \mathcal{V}_0$. If
$\mathcal{W} \subseteq \mathcal{V}_j$, then
$A\mathcal{W} \subseteq M\mathcal{W} + \operatorname{im} E \subseteq M\mathcal{V}_j + \operatorname{im} E$,
so $\mathcal{W} \subseteq \mathcal{V}_{j+1}$. Hence $\mathcal{W} \subseteq \mathcal{V}_\infty$.
For such a $\mathcal{W}$,
$M \mathcal{W} + \operatorname{im} E \subseteq M \mathcal{V}_\infty + \operatorname{im} E$. So if
(ii) fails for $\mathcal{V}_\infty$, it fails for every subspace satisfying (i), and no
subspace satisfies both. ∎

Rank decisions are numerical. Each of $M, A, B, E$ is first divided by its own norm, which
changes neither condition, so a capacitance of $10^{-12}$ next to a resistance of 50 is not
mistaken for zero. Singular values below `rtol` (default $10^{-10}$) then count as zero.

### Discrete time

**Claim** [elementary]. Let $U \subseteq \mathbb{R}^{n_u}$ be an input set whose affine hull
is $\mathbb{R}^{n_u}$, and let disturbances be free. Call $x$ *never stuck* if there is a
rule that, at each step $k$, given the inputs $u_0, \dots, u_k \in U$ so far, picks $w_k$ and
$x_{k+1}$ with $M x_{k+1} = A x_k + B u_k + E w_k$, starting from $x_0 = x$, for every input
sequence in $U$. Let $K$ be the set of never-stuck states. Then $K = \mathcal{V}^*$ (both
empty or both equal).

*Proof.* ($\mathcal{V}^* \subseteq K$.) Let $x \in \mathcal{V}^*$ and $u \in U$. By (i) and
(ii), $A x + B u \in M \mathcal{V}^* + \operatorname{im} E$. So $A x + B u = M x^+ - E w$ for
some $x^+ \in \mathcal{V}^*$ and some $w$. Pick these, and repeat from $x^+$.

($K \subseteq \mathcal{V}^*$.) Let $x \in K$ and $u \in U$. The rule for $x$ picks some $x^+$
after $u$, and the rest of the rule shows $x^+ \in K$. So every state of $K$ has, for every
$u \in U$, a successor in $K$ for some disturbance. If $K$ is empty, there is nothing to
prove. Otherwise let $\mathcal{S}$ be the span of $K$. For $x \in K$ and $u, u' \in U$, the
two successors satisfy $M(x^+ - x'^+) = B(u - u') + E(w - w')$. So
$B(u - u') \in M\mathcal{S} + \operatorname{im} E$. The differences $u - u'$ span
$\mathbb{R}^{n_u}$, because the affine hull of $U$ is $\mathbb{R}^{n_u}$, which gives (ii)
for $\mathcal{S}$. Then $A x = M x^+ - B u - E w \in M\mathcal{S} + \operatorname{im} E$ for
every $x \in K$, and by linearity for every $x \in \mathcal{S}$: this is (i). Hence
$\mathcal{S}$ satisfies (i) and (ii), so $\mathcal{V}^*$ is not empty and
$K \subseteq \mathcal{S} \subseteq \mathcal{V}^*$. ∎

The same argument gives the other two cases above. With a bounded disturbance set, the step
$\mathcal{V}^* \subseteq K$ may fail, while $K \subseteq \mathcal{S} \subseteq \mathcal{V}^*$
still holds. With a smaller input set, the differences no longer give (ii), and Example 1
shows that $K$ can then leave $\mathcal{V}^*$.

**Looking ahead does not help** [elementary]. Suppose the rule may also see future inputs,
with $U = \mathbb{R}^{n_u}$. The states with an infinite run under the zero input form a
subspace satisfying (i), so they lie in $\mathcal{V}_\infty$. A never-stuck $x$ lies there.
Give $x$ the input $u_0$ followed by zeros, and also the all-zero input. Both successors lie
in $\mathcal{V}_\infty$, and subtracting the two step equations gives
$B u_0 \in M\mathcal{V}_\infty + \operatorname{im} E$. So (ii) holds, and the set is again
$\mathcal{V}^*$.

## What the record offers

| question | method | answer |
|---|---|---|
| which states are consistent | `consistent_basis()`, `consistent_set()`, `is_consistent(x)` | an orthonormal basis $V$ of $\mathcal{V}^*$ (None when empty); the set (a Polytope of equality rows, all of $\mathbb{R}^{n_x}$ as a Box, or an EmptySet) |
| where a state can move | `moves(x, u, w)` | $\{f \in \mathcal{V}^* : M f = A x + B u + E w\}$: the successors (discrete time) or velocities (continuous time). Empty when this $w$ admits none |
| is the move unique | `has_unique_moves()` | true when $\mathcal{V}^* \cap \ker M = \{0\}$ [elementary: two moves differ by a vector of it] |
| run it (discrete time, unique moves) | `step`, `simulate` | the successor of a consistent state; point dynamics are offered as a capability when moves are unique and every disturbance value admits one ($\operatorname{im} E \subseteq M\mathcal{V}^*$), and they are defined on $\mathcal{V}^* \cap X$ only |
| as an ordinary system | `as_linear_system()` | $z^+ = \hat A z + \hat B u + \hat E w$ on $x = V z$, with $\hat A = (MV)^+ A V$, $\hat B = (MV)^+ B$, $\hat E = (MV)^+ E$. Needs unique moves and $\operatorname{im} E \subseteq M\mathcal{V}^*$ [elementary]. When $M$ is square and invertible, $V = I$ and this is $x^+ = M^{-1}(Ax + Bu + Ew)$ |
| pencil | `is_regular()`, `transfer_matrix(s)` | $\det(sM - A) \not\equiv 0$ (Megawati and van der Schaft 2018, Def. 3); $C(sM - A)^{-1}B + D$ (their Thm. 4 uses $C(sE - A)^{-1}B$; the $D$ term is ddma's output equation) |

`is_regular` evaluates $\det(sM - A)$ at $n_x + 1$ points on a circle. A nonzero polynomial
of degree at most $n_x$ cannot vanish at all of them [elementary].

## Methods and implicit systems

A method that reads `A` and `B` as $x^+ = Ax + Bu$ would misread an implicit system. So
{class}`~ddma.core.Scope` has a field `equations`. The default is `"explicit"`, which refuses
systems marked `implicit`. A method that handles implicit equations declares
`equations="any"`. No method in the catalogue does yet. To use one of them, turn the system
into an ordinary one with `as_linear_system()` when that exists.

## Reproduction

`reproductions/ijc2018_megawati.py` recomputes Example 1 of the source. Its two systems,
$M_1 = \mathrm{diag}(1, 0)$, $B_1 = (0, 1)^\top$ and $M_2 = \mathrm{diag}(0, 1)$,
$B_2 = (1, 0)^\top$, both with $A = I$ and $C = (1\; 1)$, have regular pencils, the same
transfer matrix $-1$, and empty consistent subspaces, as the paper states. The paper's
conclusion that no bisimulation relates them needs its bisimulation relation (Thm. 2,
Algorithm 1). That relation comes with roadmap item M5.11 and is listed under "Not yet
reproduced" in the reproduction report.

## Not yet covered

- **Nonlinear implicit equations** $0 = g(x, u, w)$ next to $\dot x = f(x, u, w)$, and the
  general $0 = F(x^+, x, u, w)$: thread CR-3b, decided by Anas on 14 Dec 2026, starts after
  this record and before wave 5. The consistent set is then not a subspace, so methods
  receive it as a set (`consistent_set`), not only as a basis.
- **Bisimulation of linear implicit systems** (a subspace relation, Megawati and van der
  Schaft 2018, Sec. 3): roadmap item M5.11.
- **Bounded input and disturbance sets** in the consistent set, and systems in which an
  algebraic equation ties a state to the current input, as in Example 1 (the source's
  Remark 2 adds the input to the state).
