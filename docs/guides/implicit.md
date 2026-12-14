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
$\mathcal{V}^* = \{0\}$ (Megawati and van der Schaft 2018, Sec. 2, eq. (2)).

- **Continuous time.** $\mathcal{V}^*$ is the set of initial states $x_0$ from which, for
  every piecewise-continuous input, some disturbance and a solution exist. Here solutions are
  continuous and piecewise differentiable (same place; Thm. 1 and Cor. 1 build the solutions).
  The velocities at a consistent state are the vectors $f \in \mathcal{V}^*$ with
  $M f = A x_0 + B u(0) + E w(0)$ (their eq. (20)).
- **Discrete time** [elementary, below]. $\mathcal{V}^*$ is exactly the set of states from
  which the system never gets stuck, whatever the inputs. Here the next state and the
  disturbance are chosen step by step, knowing only the inputs so far, as in every transition
  system of ddma. The successors of a state are the vectors $x^+ \in \mathcal{V}^*$ with
  $M x^+ = A x + B u + E w$.

Inputs range over all of $\mathbb{R}^{n_u}$ and disturbances over all of $\mathbb{R}^{n_w}$,
as in the source. When the input or disturbance set is bounded, the states that can run for
ever may form a smaller set (not always a subspace), which lies inside $\mathcal{V}^*$.

**An empty consistent subspace can hide a working system.** In the source's Example 1,
system 1 is $\dot x_1 = x_1$, $0 = x_2 + u$. Every input has a solution, $x_2 = -u$, but
$x_2$ must jump whenever $u$ jumps. No state is consistent for *every* input, so
$\mathcal{V}^*$ is empty. The source's Remark 2 adds the input to the state to handle such
systems.

### Computing it

{func}`~ddma.core.consistent_subspace` runs the recursion

$$
\mathcal{V}_0 = \mathbb{R}^{n_x}, \qquad
\mathcal{V}_{j+1} = \mathcal{V}_j \cap A^{-1}\big(M \mathcal{V}_j + \operatorname{im} E\big),
$$

until the dimension stops falling, and then checks (ii). With $E = 0$ this is the Wong
sequence $\mathcal{V}_{j+1} = A^{-1}(M \mathcal{V}_j)$ (Berger and Trenn 2012, Def. 2.1 and
eq. (2.1), `berger2012quasi`).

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
A subspace satisfying (i) and (ii) lies in $\mathcal{V}_\infty$, and
$M \mathcal{W} + \operatorname{im} E \subseteq M \mathcal{V}_\infty + \operatorname{im} E$. So if
(ii) fails for $\mathcal{V}_\infty$, it fails for every subspace. ∎

Rank decisions are numerical: singular values below `rtol` times the largest matrix norm
count as zero.

### Discrete time

**Claim** [elementary]. Call $x$ *never stuck* if there is a rule that, at each step $k$,
given the inputs $u_0, \dots, u_k$ so far, picks $w_k$ and $x_{k+1}$ with
$M x_{k+1} = A x_k + B u_k + E w_k$, starting from $x_0 = x$, for every input sequence. Let
$K$ be the set of never-stuck states. Then $K = \mathcal{V}^*$ (both empty or both equal).

*Proof.* ($\mathcal{V}^* \subseteq K$.) Let $x \in \mathcal{V}^*$ and $u$ be an input value.
By (i) and (ii), $A x + B u \in M \mathcal{V}^* + \operatorname{im} E$. So
$A x + B u = M x^+ - E w$ for some $x^+ \in \mathcal{V}^*$ and some $w$. Pick these, and
repeat from $x^+$.

($K \subseteq \mathcal{V}^*$.) Let $x \in K$ and $u$ be an input value. The rule for $x$
picks some $x^+$ after $u$, and the rest of the rule shows $x^+ \in K$. So every state of
$K$ has, for every input value, a successor in $K$ for some disturbance. If $K$ is empty,
there is nothing to prove. Otherwise, let $x = \sum_i a_i x_i$ be a linear combination of
states $x_i \in K$, with $a_1 \neq 0$ (the zero vector is $x_1 - x_1$), and let $u$ be an
input value. Give $x_1$ the input $u / a_1$ and the other $x_i$ the input 0. Their
successors $x_i^+ \in K$ (with disturbances $w_i$) combine to
$M \sum_i a_i x_i^+ = A x + B u + E \sum_i a_i w_i$. So the span $\mathcal{S}$ of $K$ has
$A\mathcal{S} + \operatorname{im} B \subseteq M\mathcal{S} + \operatorname{im} E$ (take
$u = 0$ for (i), and $x = 0$ for (ii)). Hence $\mathcal{S}$ satisfies (i) and (ii), so
$\mathcal{V}^*$ is not empty and $K \subseteq \mathcal{S} \subseteq \mathcal{V}^*$. ∎

A rule that may look at future inputs can keep more states running. Such non-causal
behaviour is possible for implicit equations in discrete time, but it is not a transition
system, and ddma does not model it.

## What the record offers

| question | method | answer |
|---|---|---|
| which states are consistent | `consistent_basis()`, `consistent_set()`, `is_consistent(x)` | an orthonormal basis $V$ of $\mathcal{V}^*$ (None when empty); the set (a Polytope of equality rows, all of $\mathbb{R}^{n_x}$ as a Box, or an EmptySet) |
| where a state can move | `moves(x, u, w)` | $\{f \in \mathcal{V}^* : M f = A x + B u + E w\}$: the successors (discrete time) or velocities (continuous time). Empty when this $w$ admits none |
| is the move unique | `has_unique_moves()` | true when $\mathcal{V}^* \cap \ker M = \{0\}$ [elementary: two moves differ by a vector of it] |
| run it (discrete time, unique moves) | `step`, `simulate` | the successor; point dynamics are then offered as a capability |
| as an ordinary system | `as_linear_system()` | $z^+ = \hat A z + \hat B u + \hat E w$ on $x = V z$, with $\hat A = (MV)^+ A V$, $\hat B = (MV)^+ B$, $\hat E = (MV)^+ E$. Needs unique moves and $\operatorname{im} E \subseteq M\mathcal{V}^*$ [elementary]. When $M$ is square and invertible, $V = I$ and this is $x^+ = M^{-1}(Ax + Bu + Ew)$ |
| pencil | `is_regular()`, `transfer_matrix(s)` | $\det(sM - A) \not\equiv 0$ (Megawati and van der Schaft 2018, Def. 3); $C(sM - A)^{-1}B + D$ (their Thm. 4) |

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
- **Bounded input and disturbance sets** in the consistent set, and outputs that depend on
  the input through an algebraic equation (the source's Remark 2).
