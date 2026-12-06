# Core ideas

This page fixes the vocabulary used everywhere else: the kind of system ddma handles, what you
must know about it, what ddma computes, and what each result guarantees.

## The system

ddma handles discrete-time systems of the form

$$
x^+ \in f(x, u) + g(x, u) + W, \qquad W = [\underline{w}, \overline{w}],
$$

- $x \in X \subseteq \mathbb{R}^{n_x}$ is the state and $u \in U \subseteq \mathbb{R}^{n_u}$ the
  input;
- $f$ is **unknown**: it is what ddma learns from data;
- $g$ is an optional **known** part (often the kinematics, e.g. $\theta^+ = \theta + T\omega$),
  passed as a function for the data and as {func}`~ddma.affine_bounds` for the abstraction;
- $W$ is a **bounded disturbance** set with known bounds $\underline{w} \le \overline{w}$,
  which can also absorb external inputs such as another vehicle's speed.

The data are transitions $(x_i, u_i, x_i^+)$, $i = 1, \dots, K$. With $z = (x, u) \in Z$ and
the **data target** $r = x^+ - g(x, u)$ ({func}`~ddma.transitions_to_data`) every data point
satisfies $r_i \in F(z_i) = f(z_i) + W$, and learning $f$ becomes learning a set-valued map
$F$ from pairs $(z_i, r_i)$. (The symbol $y$ is kept for outputs $y = H(x)$, see
[Notation](#notation).)

## What you must know about $f$

ddma fits no model class. Instead it uses one structural assumption about $f$:

| assumption | meaning | where it comes from | ddma class |
|---|---|---|---|
| **monotone** | $z \le z' \Rightarrow f(z) \le f(z')$ (componentwise); each dependence can also be decreasing or absent (`signs=`) | physics: more heat in, higher temperature; more throttle, more speed | {class}`~ddma.PartitionedSimulatingMap`, {class}`~ddma.MinimalSimulatingMap` |
| **bounded derivatives** | $\partial f/\partial x \in [\underline{A}, \overline{A}]$, $\partial f/\partial u \in [\underline{B}, \overline{B}]$ (entrywise) | physics, or estimated from data with a probabilistic guarantee ({func}`~ddma.estimate_derivative_bounds`) | {class}`~ddma.BoundedDerivativeModel`, {class}`~ddma.GrowthMap` |

plus the disturbance bounds $\underline{w}, \overline{w}$. **Every guarantee below holds as long as these
assumptions hold.** If the real system is not monotone, or a derivative leaves its bounds, the
model can exclude the truth and the guarantees are lost.

To check monotonicity from a model: for a continuously differentiable $f$, a sufficient
condition is that **all** entries of $\partial f/\partial x$ and $\partial f/\partial u$ are
$\ge 0$, the diagonal of $\partial f/\partial x$ included (Saoud et al. 2026, Sec. II-C; with
`signs=`, each entry has the sign of its $s_{ij}$). The continuous-time (Kamke) condition, which
asks this only of the off-diagonal entries ("cooperative" systems), is not enough in discrete
time: $x^+ = -x$ has no off-diagonal entries and is not monotone.

## Step 1: the tightest model consistent with the data

For a monotone $f$, the **minimal simulating map** (TAC paper) is

$$
S_m(z) = \Big[\, \sup_{z_i \le z} \big(r_i - \theta\big),\;
                 \inf_{z_i \ge z} \big(r_i + \theta\big) \,\Big], \qquad \theta = \overline{w} - \underline{w}.
$$

Read it as: a data point *below* $z$ is a floor for every monotone function at $z$ (minus the
width of the disturbance, because the measurement may have been lucky); a data point *above* $z$
is a ceiling. Two properties make it the right object:

- **sound**: $F(z) \subseteq S_m(z)$ for every monotone system that could have produced the
  data, so in particular for the true one;
- **minimal** (almost everywhere): for almost every $z$, no sound map gives a smaller set
  (TAC 2024, Def. 4 and Remark 2). Soundness is required at every $z$, so $S_m$ always
  over-approximates $F$.

Where no data point lies below (above) $z$, the lower (upper) bound is $-\infty$ ($+\infty$).

In practice ddma computes the tightest such bound **per cell of a grid**
({class}`~ddma.RectangularPartition`), which is what the abstraction needs: one interval per
cell, computed for all cells at once in $O(K \log |Q| + |Q|)$ time, and refined by
intersection when new data arrive. For bounded-derivative systems, each data point bounds $f$
inside a cone set by the derivative bounds instead; {doc}`../tutorials/03-pendulum` compares
the five ways ddma does this.

## Step 2: a finite abstraction

The state and input spaces are cut into cells, $q \in Q$ for states and $p \in P$ for inputs
(the sets $X_q$ and $U_p$). For every
pair $(q, p)$ the model gives a box that contains every possible successor of every state in
$q$ under every input in $p$; the abstraction ({class}`~ddma.SymbolicAbstraction`) stores the
cells that box meets. A pair whose box leaves the grid is disabled: ddma cannot say where it
goes.

This finite system **over-approximates** the real one: every real trajectory is matched by a
trajectory of the abstraction, which is enough to transfer verification results. Controllers
transfer because the abstraction is moreover related to the real system by an **alternating
simulation** (thesis, Thm. 3): for every input cell the abstraction allows, every input in it
keeps the real successor inside a cell the abstraction predicts. A controller synthesized on
the abstraction is therefore correct for the real system.

## Step 3: a certified controller

- {func}`~ddma.safety` computes the **maximal controlled invariant set of the abstraction**
  inside a safe set: the cells from which some input keeps every successor inside the set, forever. It returns a
  {class}`~ddma.Controller` with the allowed input cells of every state cell. Its cells form a
  sound controlled invariant set of the real system, which in general is smaller than the real
  system's maximal controlled invariant set.
- {func}`~ddma.reach_avoid` computes the cells that can be driven into a target while avoiding
  a set, with the number of steps.

A controller can drive the system itself (`ctrl(x)`) or act as a **safety filter** around any
other controller (`ctrl.filter(x, u_wanted)`): it returns the wanted input when it is safe and
the closest safe input otherwise. From any state in `ctrl.domain`, the real system then stays
safe forever, whatever the other controller does. {doc}`../tutorials/05-rl-safety-filter` puts
a learning agent inside such a filter.

## Without a grid: safe envelopes

Grids grow exponentially with the dimension. {mod}`ddma.invariance` computes a controlled
invariant set **directly from the data points**, without a grid and without a model:
corners of lower sets for monotone systems ({func}`~ddma.monotone_envelope`), boxes spanned by
pairs of data points for systems with bounded Jacobians ({func}`~ddma.embedding_envelope`).
See {doc}`../tutorials/06-gridless-envelopes`.

(notation)=
## Notation

One symbol means one thing in the code, the docs and the papers built on ddma. The tables
below fix the symbols for what ddma does today **and** for what its general core will hold
(other people's methods, continuous time, stochastic systems, relations between systems), so
that adding those later does not force a rename. Rows marked *planned* name concepts that have
no code yet; their symbols are reserved. Where a symbol differs from a source, the source's
own symbol is given in the last column.

**Conventions.**

- Lower and upper bounds of anything are written $\underline{\cdot}$ and $\overline{\cdot}$ on
  paper and `_lo`, `_hi` in code: $W = [\underline{w}, \overline{w}]$ is `w_lo`, `w_hi`.
  Inequalities between vectors and matrices are entrywise; $\preceq$ is a general partial order.
- A dimension is $n$ with the variable as subscript: $n_x, n_u, n_w, n_y, n_z = n_x + n_u$
  (as in TAC 2024, Sec. III-C).
- Indices: $i = 1, \dots, K$ numbers data points, $k$ numbers time steps, $j$ numbers
  coordinates. Data points need not be consecutive in time, so they get their own index.
- Subscripts $c$ and $a$ mark the **concrete** and the **abstract** system of a relation.
- Sets are upper case, their elements lower case ($x \in X$, $q \in Q$); set-valued maps are
  written $F : Z \rightrightarrows \mathbb{R}^{n_r}$.

### Systems and data

| symbol | meaning | source | code today |
|---|---|---|---|
| $x \in X \subseteq \mathbb{R}^{n_x}$, $x^+$ | state, successor state | TAC 2024 | `x`, `X`; dimension `n` |
| $u \in U \subseteq \mathbb{R}^{n_u}$ | control input | TAC 2024 | `u`, `U`; dimension `p` or `m` |
| $w \in W \subseteq \mathbb{R}^{n_w}$, $W = [\underline{w}, \overline{w}]$ | disturbance (process noise), bounded | TAC 2024 | `d_lo`, `d_hi`; `w_lo`, `w_hi` in {mod}`ddma.invariance` |
| $x^+ \in f(x, u) + g(x, u) + W$ | ddma's current system class | thesis, Ch. 4 | |
| $x^+ = f(x, u, w)$ | general discrete-time system (non-additive disturbance), *planned* | Saoud et al. 2026 (Eq. 1, with $d$) | |
| $f$, $g$ | unknown part, known part | thesis | `g`, `g_bounds` |
| $[\underline{g}, \overline{g}]$ | interval image of $g$ over a cell pair | | `g_lo`, `g_hi` in {mod}`ddma.abstraction` |
| $y = H(x) \in Y$ | output and output map | Tabuada 2009 | |
| $v \in \mathcal{V}$ | measurement noise on the data, *planned* | | |
| $z = (x, u) \in Z \subseteq \mathbb{R}^{n_z}$ | regressor of the learned map | TAC 2024 | `Z` (K, n_z) |
| $\mathcal{D} = \{(x_i, u_i, x_i^+)\}_{i=1}^K$ | data set of transitions | TAC 2024 ($\mathcal{D}$, pairs $(z, y)$) | `X`, `U`, `Xnext` |
| $r_i = x_i^+ - g(x_i, u_i)$ | data target, $r_i \in F(z_i)$ | TAC 2024 (there $y$) | `Y` (K, n_r) |
| $\tau$, $t$ | sampling period, continuous time, *planned* | Pola and Tabuada 2009 | |
| $\dot x = f(x, u, w)$, $T_\tau$ | continuous-time system and its time-$\tau$ sampled transition system, *planned* | Pola and Tabuada 2009, Def. 3.2 | |
| $(A, B, C, D)$, $G(s)$ | linear state-space realization, transfer matrix, *planned* | | `affine_bounds(A, B, c)` for $g = Ax + Bu + c$ |
| $x^+ = Ax + Bu + Ew$ | linear system with disturbance; $E$ is the disturbance matrix, *planned* | hierarchical manuscript (there $D$) | |

### Models learned from data

| symbol | meaning | source | code today |
|---|---|---|---|
| $F : Z \rightrightarrows \mathbb{R}^{n_r}$, $F(z) = f(z) + W$ | set-valued map that generated the data (only for learned models, never a transition map) | TAC 2024 | |
| $S$, $S_m$ | a simulating map ($F \subseteq S$), the minimal one | TAC 2024, Def. 3, 4 | {class}`~ddma.MinimalSimulatingMap` |
| $\sigma$, $\sigma_m$ | simulating map on a partition | TAC 2024 | {class}`~ddma.PartitionedSimulatingMap` |
| $s_{ij} \in \{-1, 0, +1\}$ | monotonicity sign of $f_i$ in $z_j$ | | `signs` |
| $\partial f / \partial x \in [\underline{A}, \overline{A}]$, $\partial f / \partial u \in [\underline{B}, \overline{B}]$ | Jacobian bounds (one name for all derivative bounds); for a linear $f$, $\underline{A} = \overline{A} = A$ | TAC 2024, Sec. III-C ($a_{ij}, b_{ij}$); IFAC 2026 embeddings | `A_lo`… in {class}`~ddma.BoundedDerivativeModel`; `jx_lo`, `ju_lo`; `a_lo` |
| $\partial f / \partial z \in [\underline{J}, \overline{J}]$, $J = [A \; B]$, row $\underline{J}_i$ | Jacobian bounds in $z$ (all inputs together) | TAC 2024, Sec. IV ($\underline{a}_i$) | `g_lo`, `g_hi` in {class}`~ddma.GrowthMap`; `a_lo`, `a_hi` from {func}`~ddma.estimate_derivative_bounds` |
| $L$ | Lipschitz constant, *planned* | | |
| $1 - \beta$ | confidence that a learned model holds (sampling guarantee) | | `estimate_derivative_bounds` (implicit) |

### Partitions and abstractions

| symbol | meaning | source | code today |
|---|---|---|---|
| $q \in Q$, $X_q$ | state cell, the set it covers | thesis | {class}`~ddma.RectangularPartition` |
| $p \in P$, $U_p$ | input cell | thesis | |
| $q(x)$ | cell containing $x$ (quantizer) | | {meth}`RectangularPartition.locate <ddma.RectangularPartition.locate>` |
| $\eta_x$, $\eta_u$ | cell sizes (state, input) | Pola and Tabuada 2009 ($\eta$, $\mu$) | |
| $T = (X, X_0, U, \Delta, Y, H)$ | transition system | Tabuada 2009; thesis | {class}`~ddma.SymbolicAbstraction` (finite case) |
| $\Delta(x, u) \subseteq X$ | transition map (set of successors) | thesis | {meth}`SymbolicAbstraction.successors <ddma.SymbolicAbstraction.successors>` (finite case) |
| $\operatorname{enab}(x) = \{u : \Delta(x, u) \ne \emptyset\}$ | enabled inputs | thesis | disabled pair = box leaves the grid |
| $T_c$, $T_a$ | concrete system, abstraction | | |
| $\mathcal{C}$ | controller (state $\mapsto$ set of allowed inputs); $C$ is the output matrix of $(A, B, C, D)$ | | {class}`~ddma.Controller` (`domain`, `allowed`) |
| $X_{\text{safe}}$, $X_{\text{goal}}$, $X_{\text{avoid}}$, $X_{\text{inv}}$ | safe set, target, obstacles, controlled invariant set | | `safe`, `target`, `avoid`, `ctrl.domain` |
| $\varphi$ | specification | Saoud et al. 2026 | |

### Relations between systems

Every relation is a set of **(concrete, abstract) pairs**, $R \subseteq X_c \times X_a$, also
where a source orders them differently; the relation symbol carries the direction. Note that
the literature writes simulation with the concrete system on the left and alternating
simulation with the abstraction on the left (thesis, Def. 10, 11).

| symbol | meaning | source |
|---|---|---|
| $R \subseteq X_c \times X_a$ | relation (any kind) | |
| $T_c \preceq_S T_a$, $T_c \cong_S T_a$ | simulation, bisimulation | Tabuada 2009; thesis, Def. 10 |
| $T_a \preceq_{AS} T_c$, $T_a \cong_{AS} T_c$ | alternating simulation, alternating bisimulation | Alur et al. 1998; thesis, Def. 11 |
| $T_c \preccurlyeq_R T_a$ | feedback refinement relation (the source names the relation $Q$; ddma keeps $Q$ for the set of cells) | Reissig et al. 2017, Def. V.2 |
| $T_a \preceq^{\varepsilon}_{AS} T_c$ | $\varepsilon$-approximate alternating simulation | Pola and Tabuada 2009, Def. 3.5 |
| $T_a \preccurlyeq^{\varepsilon}_{u} T_c$ | $\varepsilon$-approximate strong upper alternating simulation (monotone systems) | Saoud et al. 2026, Def. 3 |
| $\varepsilon$ | precision: a vector $\varepsilon \in \mathbb{R}^{n_y}_{\ge 0}$ (componentwise) for ordered relations, a scalar $\varepsilon \ge 0$ with a metric otherwise | Saoud et al. 2026 (vector); Pola and Tabuada 2009 (scalar) |
| $\rho$ | metric on outputs, $\rho(y, y')$ | Pola and Tabuada 2009 ($\mathbf{d}$) |
| $V(x_c, x_a)$ | simulation function | Girard and Pappas 2009; hierarchical manuscript, Def. 1 |
| $\mathcal{K}(x_c, x_a, u_a)$ | interface: concrete input from the abstract one | Girard and Pappas 2009 ($u_V$) |
| $\mathcal{B}(T)$ | output behaviours of $T$ | |

### Stochastic systems (planned)

| symbol | meaning | source |
|---|---|---|
| $M = (X, \pi, \kappa, U, H, Y)$ | Markov decision process | Haesaert et al. 2017, Def. 1 ($t$ for the kernel) |
| $\kappa(\cdot \mid x, u)$ | stochastic kernel | Haesaert et al. 2017 ($t$) |
| $\pi$ | initial distribution | Haesaert et al. 2017 |
| $[\underline{\kappa}, \overline{\kappa}](q' \mid q, p)$ | interval MDP: bounds on transition probabilities between cells | Givan et al. 2000; Lahijanian et al. 2015 |
| $M_a \preceq^{\delta}_{\varepsilon} M_c$ | $(\varepsilon, \delta)$-approximate probabilistic simulation, abstraction on the left; the interface maps abstract inputs to distributions over concrete inputs, $U_a \times X_a \times X_c \to \mathcal{P}(U_c)$, so an abstract policy refines to a concrete one (Thm. 3) | Haesaert et al. 2017, Def. 9, Sec. 3.3 ($M_1$ abstract, $M_2$ concrete) |
| $\delta$ | probability error of a stochastic relation | Haesaert et al. 2017 |
| $N$ | horizon of a finite-horizon guarantee | Haesaert et al. 2017 |
| $\mu$ | a probability distribution | |

Two kinds of probability stay apart: $\delta$ (the **system** is stochastic) and $1 - \beta$
(a **model** holds with a confidence level because it was learned from samples).

### Why these choices

- $y$ is reserved for outputs, because every relation is defined on outputs (Tabuada 2009).
  The data target, called $y$ in TAC 2024 and on earlier versions of this page, is now $r$.
- The disturbance is $w \in W$, as in the ddma papers (TAC 2024, IFAC 2026 embeddings,
  hierarchical manuscript); the code's `d_lo`, `d_hi` will follow. $D$ stays the
  feedthrough matrix of a realization $(A, B, C, D)$, so a linear system with disturbance is
  written $x^+ = Ax + Bu + Ew$; the hierarchical manuscript writes $D$ for that matrix.
- $\Delta$ is the transition map of a system and $F$ only a learned set-valued model, so the
  same symbol never names both the system and its model, as it did in L4DC and ADHS 2021.
- Derivative bounds are Jacobian bounds $[\underline{A}, \overline{A}]$,
  $[\underline{B}, \overline{B}]$ (or $[\underline{J}, \overline{J}]$ in $z$), which reduce to
  the matrices of a linear system when the bounds are tight; the code uses five names today.
- The stochastic kernel is $\kappa$, not $t$ or $P$, because $t$ is time and $P$ the set of
  input cells.

### From code names to symbols

The code keeps its current keywords until roadmap item M1.6, which renames them with the old
names kept as deprecated aliases. The planned names below are a proposal for M1.6.

| code today | where | symbol | planned name |
|---|---|---|---|
| `Y` | data targets in most functions | $r_i$ | `R` |
| `d_lo`, `d_hi` | models, abstraction, monitor | $\underline{w}$, $\overline{w}$ | `w_lo`, `w_hi` |
| `w_lo`, `w_hi` | {mod}`ddma.invariance` | $\underline{w}$, $\overline{w}$ | unchanged |
| `A_lo`, `A_hi`, `B_lo`, `B_hi` | {class}`~ddma.BoundedDerivativeModel` | $\underline{A}$, $\overline{A}$, $\underline{B}$, $\overline{B}$ | unchanged |
| `jx_lo`, `jx_hi`, `ju_lo`, `ju_hi` | {func}`~ddma.embedding_envelope` | $\underline{A}$, $\overline{A}$, $\underline{B}$, $\overline{B}$ | `A_lo`, `A_hi`, `B_lo`, `B_hi` |
| `g_lo`, `g_hi` | {class}`~ddma.GrowthMap`, bounded-derivative components | $\underline{J}_i$, $\overline{J}_i$ | `J_lo`, `J_hi` |
| `a_lo`, `a_hi` (returned) | {func}`~ddma.estimate_derivative_bounds` | $\underline{J}$, $\overline{J}$ | `J_lo`, `J_hi` |
| `g_lo`, `g_hi` | `g_bounds` in {class}`~ddma.SymbolicAbstraction` | $\underline{g}$, $\overline{g}$ | unchanged |
| `a_lo`, `a_hi` (internal) | `assumption` box in {class}`~ddma.SymbolicAbstraction` | environment assumption box | internal, any name |
| `n`, `m`, `p` | dimensions in docstrings | $n_x$, $n_u$, $n_r$ | `n_x`, `n_u`, `n_r` |

`g_lo`, `g_hi` is the one real clash in the code today: it names derivative bounds in
{class}`~ddma.GrowthMap` and bounds of the known part $g$ in the abstraction.

### Python and MATLAB names

| on paper | in Python | in MATLAB |
|---|---|---|
| data $(z_i, r_i)$ | `Z` (K, n_z), `Y` (K, n_r) | `Z`, `Y` |
| disturbance $[\underline{w}, \overline{w}]$ | `d_lo`, `d_hi` | `d_lo`, `d_hi` |
| monotonicity pattern $s$ | `signs` ($+1$, $-1$, $0$ per output and input) | `signs` |
| grid $Q$ | {class}`~ddma.RectangularPartition` | cell array of edge vectors (`ddma.uniform_partition`) |
| model on the grid, $\sigma$ | {class}`~ddma.PartitionedSimulatingMap` | struct from `ddma.fit` |
| abstraction $T_a$ | {class}`~ddma.SymbolicAbstraction` | struct from `ddma.abstraction` |
| controller $\mathcal{C}$ | {class}`~ddma.Controller` (`domain`, `allowed`) | `[domain, allowed] = ddma.safety(...)` |

## Where the methods come from

- A. Makdesi, A. Girard, L. Fribourg, *Data-Driven Models of Monotone Systems*, IEEE TAC 69,
  2024: minimal simulating maps, grids, bounded derivatives (Sec. III-C), derivative bounds
  from data.
- L4DC 2021 and ADHS 2021 (same authors): data-driven abstractions of monotone systems,
  assume-guarantee contracts.
- A. Makdesi, *Data-driven abstractions for the safe learning of nonlinear systems*, PhD
  thesis, Université Paris-Saclay, 2023, Chapter 3: the five bounded-derivative models.
- A. Makdesi, M. Zamani (and S. Jafarpour), IFAC World Congress 2026: the gridless envelopes.

Sources of the notation tables (full entries in `docs/references.bib`): Tabuada 2009 (book,
transition systems and simulation); Alur, Henzinger, Kupferman, Vardi 1998 (alternating
relations); Pola and Tabuada 2009 (approximate alternating bisimulation, sampled systems);
Girard and Pappas 2009 (simulation functions, interfaces); Reissig, Weber, Rungger 2017
(feedback refinement relations); Givan, Leach, Dean 2000 and Lahijanian, Andersson, Belta 2015
(interval MDPs); Haesaert, Soudjani, Abate 2017 (MDPs and $(\varepsilon, \delta)$-simulation);
Saoud, Makdesi, Maghenem, Girard, Arcak 2026 (ordered approximate relations); the
hierarchical-control manuscript of Makdesi, Zamani, Jafarpour (simulation functions with
disturbances).
