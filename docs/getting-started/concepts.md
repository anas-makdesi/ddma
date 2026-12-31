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
| **bounded derivatives** | $\partial f/\partial x \in [\underline{A}, \overline{A}]$, $\partial f/\partial u \in [\underline{B}, \overline{B}]$ (entrywise) | physics, or estimated from data ({func}`~ddma.estimate_derivative_bounds`; TAC 2024, Prop. 9 is a sampling statement about the growth inequality, so results built on estimated bounds are conditional on them) | {class}`~ddma.BoundedDerivativeModel`, {class}`~ddma.GrowthMap` |

plus the disturbance bounds $\underline{w}, \overline{w}$. **Every guarantee below holds as long as these
assumptions hold.** If the real system is not monotone, or a derivative leaves its bounds, the
model can exclude the truth and the guarantees are lost.

To check monotonicity from a model: for a continuously differentiable $f$, a sufficient
condition is that **all** entries of $\partial f/\partial x$ and $\partial f/\partial u$ are
$\ge 0$, the diagonal of $\partial f/\partial x$ included (Saoud et al. 2026, Sec. II-C, where it
is called the Kamke–Müller condition; with `signs=`, each entry has the sign of its $s_{ij}$).
The continuous-time condition for cooperative systems, which asks this only of the
off-diagonal entries, is not enough in discrete time: $x^+ = -x$ has no off-diagonal entries and is not monotone.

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

This finite system **over-approximates** the real one on the pairs it enables: for every
input cell $p$ enabled at $q$, every real successor of every state in $X_q$ under every input
in $U_p$ lies in a cell the abstraction stores. In the terms of the
[Definitions](#definitions), the abstraction is related to the real system by an
**alternating simulation** (thesis, Thm. 3), and a controller synthesized on the abstraction
is therefore correct for the real system.

This holds for an abstraction built from a simulating map of the data, as in the thesis. Two
options of {class}`~ddma.SymbolicAbstraction` go beyond that proof:

- With an `assumption` box, successor sets are clipped to the box, so the abstraction no
  longer contains every real successor. The guarantee is then conditional: it holds for
  trajectories that respect the assumption (an assume-guarantee result, not an unconditional
  alternating simulation).
- With a model that has `successor_bounds` (for example {class}`~ddma.BoundedDerivativeModel`),
  there is no $T_{\text{data}}$ built from a simulating map, so the chain below does not apply
  as stated. If the bounds contain every true successor of every $x \in X_q$ under every
  $u \in U_p$, ddma claims $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$ directly; this is
  ddma's own result, **new and unproven** ([R-0010](../theory/index.md)). The bisimulation
  statement below does not hold.

The relation does not say that every real trajectory has a counterpart in the abstraction:
an input that the real system could use may belong to a disabled pair. So what transfers is
every property of the closed loop under a controller that uses enabled pairs only, not a
verification result about all behaviours of the real system.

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

Grids grow exponentially with the dimension. {mod}`ddma.methods.invariance` computes a controlled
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
| $w \in W \subseteq \mathbb{R}^{n_w}$, $W = [\underline{w}, \overline{w}]$ | disturbance (process noise), bounded | TAC 2024 | `w_lo`, `w_hi` (before M1.6: `d_lo`, `d_hi`) |
| $\rho_i(s, t) = \lvert C_i(t) - C_i(s) \rvert$ | limit on how much output $i$ of the one-step map $f$ can differ between the dates $s$ and $t$ of a system that changes; not to be confused with a metric $\rho(y, y')$ | ddma (R-0248); constant offset limits: Bujarbaruah et al. 2021 | {class}`~ddma.core.ChangeLimit`, `change`; dates: `times`; period: `valid_dates` |
| $x^+ \in f(x, u) + g(x, u) + W$ | ddma's current system class | thesis, Ch. 4 | |
| $x^+ = f(x, u, w)$ | general discrete-time system (non-additive disturbance) | Saoud et al. 2026 (Eq. 1, with $d$) | {class}`~ddma.core.DiscreteTimeSystem` (`dynamics`, `step`) |
| $f$, $g$ | unknown part, known part | thesis | `g`, `g_bounds` |
| $[\underline{g}, \overline{g}]$ | interval image of $g$ over a cell pair | | `g_lo`, `g_hi` in {mod}`ddma.methods.data_abstraction` |
| $y = H(x) \in Y$ | output and output map | Tabuada 2009 | |
| $\hat x = x + v$, $v \in V$ | reading of a state in the data, with a sensor error in the box $V$ (the same symbols as for a controller's reading, next row) | Jin, Khajenejad and Yong 2022, eqs. (5), (6) ($\tilde y$, $\varepsilon_v$) | `Sampling.measured`, `Sampling.measurement_noise`, {meth}`~ddma.core.TransitionData.readings`; `v_error` (R-0206) |
| $\hat y = x_I + v$, $v \in V$ | what a controller reads: the measured coordinates $I$ with an error in the box $V$; coordinates outside $I$ are not measured; $\hat Q = Q \circ P_2$ relates $x$ to every reading cell it may be read in | Reissig et al. 2017, Sec. VI-B ($P_2$, $Q$); Liu and Ozay 2016, Sec. 4.2 ($\hat x$, $\varepsilon$) | {class}`~ddma.core.BoxMeasurement`, {class}`~ddma.core.ReadingConsistency` (R-0075) |
| $N^{sc}_{\min}, N^{sc}_{\max}$, $N^{ca}_{\min}, N^{ca}_{\max}$ | least and largest delay, in sampling periods, of a state on its way from the sensor to the controller and of an input on its way from the controller to the actuator | Zamani et al. 2018, Sec. 4 ({class}`~ddma.methods.networked_control.NetworkDelays`) |
| $(P, \text{losses}, s)$ | what a controller sees: the sensor $P$ (a set of possible readings per state, or their probabilities), which readings never arrive, and after how many sampling periods $s$ at most the others do | ddma's own record of the rows around this one | {class}`~ddma.core.Observation` (`sensor`, `losses`, `delay`; {doc}`R-0303 </theory/R-0303>`); `seen` on models and controllers |
| $r_k \in [\underline r, \overline r]$ | moment, counted from the reading of instant $k$, at which the input chosen from it starts to act, at most one period; until then the old input acts | Liu and Ozay 2016, Sec. 4.2 ($r$) | {class}`~ddma.methods.short_delays.SwitchedInputOracle` (R-0267) |
| $s$, $a$, $d = s + a$; $\bot$; $j \cdot 1$, $j \cdot \bot$ | largest delay, in sampling periods, of a reading and of an input ($N^{sc}_{\max}$, $N^{ca}_{\max}$ plus packets lost in a row); a lost reading; next state of the loss pattern after a reading that arrives and after a lost one | Yang and Ozay 2021, Sec. 4 (the pattern as an automaton) | {mod}`ddma.methods.late_readings`, {class}`~ddma.core.ReadingLosses` (R-0266) |
| $z = (x, u) \in Z \subseteq \mathbb{R}^{n_z}$ | regressor of the learned map | TAC 2024 | `Z` (K, n_z) |
| $\mathcal{D} = \{(x_i, u_i, x_i^+)\}_{i=1}^K$ | data set of transitions | TAC 2024 ($\mathcal{D}$, pairs $(z, y)$) | `X`, `U`, `Xnext`; {class}`~ddma.core.TransitionData` |
| $z_i \sim \mu$ i.i.d.; runs with $x_k^+ = x_{k+1}$ | how the data were drawn: independent points of one law $\mu$ (Prop. 9 uses i.i.d. pairs of such points), or trajectories (any true transitions serve a worst-case model) | TAC 2024, Prop. 9; ADHS 2024 (`makdesi2024online`), Sec. 2 | {class}`~ddma.core.Sampling` (`"iid"`, `"trajectory"`, ...), {class}`~ddma.core.DataNeeds`; {doc}`../guides/data` |
| $\lambda \in \Lambda$; $\Sigma_\lambda$ | unknown constants: one value for the whole run and the whole data set, unlike $w$ ($\theta$ is taken by the disturbance width of Step 1); $\Sigma_\lambda$ the member of a family $x^+ = f(x, u, w, \lambda)$; $\Lambda_D$ the values consistent with data | Milanese and Novara 2004, Def. 1 (feasible systems set) | {class}`~ddma.core.UnknownConstants`, {class}`~ddma.core.ParametricSystem`, {class}`~ddma.core.ConstantScope`, {func}`~ddma.core.consistent_constants`; {doc}`../guides/constants` |
| $r_i = x_i^+ - g(x_i, u_i)$ | data target, $r_i \in F(z_i)$ | TAC 2024 (there $y$) | `R` (K, n_r) (before M1.6: `Y`) |
| $\tau$, $t$ | sampling period, continuous time | Pola and Tabuada 2009 | `DiscreteTime(period=tau)`, `ContinuousTime()` |
| $\dot x = f(x, u, w)$, $T_\tau$ | continuous-time system and its time-$\tau$ sampled transition system | Pola and Tabuada 2009, Def. 3.2 | {class}`~ddma.core.ContinuousTimeSystem` (`vector_field`, `rhs`); `discretize(tau)` approximates the constant-signal labels of $T_\tau$ numerically |
| $\mathcal{T}$; $(u, \tau)$; $t_k = \tau_0 + \dots + \tau_{k-1}$ | finite set of step durations the controller chooses from; input with its duration (held for $\tau$); the chosen instants (steps of different length) | Janssens, Banse, Calbert and Jungers 2025, eqs. (6), (7) ($\mathcal{T}$) | {class}`~ddma.core.Durations`, {func}`~ddma.core.with_durations`, `DiscreteTime(durations=...)`, time scope `"chosen_instants"`; {doc}`../guides/time` |
| $C(x, \hat x, u)$; $\tau_{\min}, \tau_{\max}$; $[\underline\tau(q, p), \overline\tau(q, p)]$ | condition that ends a step (current state, state seen last, input); shortest and longest wait; bounds on the duration of a step from cell $q$ under $p$ | Sharifi Kolarijani and Mazo 2018, (5), Sec. II-B; Ding, Hashimoto and Takai 2023, (15) | {class}`~ddma.core.EventRule`, {class}`~ddma.core.EventTime`, {func}`~ddma.core.step_durations`, time scope `"event_instants"`; {doc}`../guides/time` |
| $(A, B, C, D)$, $G(s)$ | linear state-space realization, transfer matrix ($G(s)$ enters through a realization) | | {class}`~ddma.core.LinearSystem`, `LinearSystem.from_control`; `affine_bounds(A, B, c)` for $g = Ax + Bu + c$ |
| $x^+ = Ax + Bu + Ew + c$ | linear system with disturbance; $E$ is the disturbance matrix, $c$ a constant offset | Makdesi, Zamani and Jafarpour 2026 (there $D$; no $c$) | {class}`~ddma.core.LinearSystem` (`A`, `B`, `E`, `c`) |
| $\upsilon_r$, $\Upsilon$; $\nu_r$; $\chi_{r,l} = \upsilon_r^\top A^l x$, $\chi = \Phi_\Upsilon x$; $D_\Upsilon$, $G_\Upsilon$ | adapted vectors of a linear system (rows of the observation map $\Upsilon$) with their numbers $\nu_r$; flat coordinates ($l < \nu_r$; not the regressor $z$); decoupling matrix (rows $\upsilon_r^\top A^{\nu_r - 1} B$, not the feedthrough $D$) and the matrix of rows $\upsilon_r^\top A^{\nu_r}$ | Tabuada and Pappas 2006 ($\Upsilon$); Tabuada 2009, Def. 8.8 and (8.9) ($c_r$, $\nu_r$, $D$) | {class}`~ddma.methods.linear_bisimulation.FlatCoordinates` (`Upsilon`, `nu`, `Phi`, `decoupling`, `drift`, `chi`) |
| $M x^+ = Ax + Bu + Ew$, $M \dot x = \dots$; $\mathcal{V}^*$ | linear system given by implicit equations ($M$ may be singular or not square; a zero row is an algebraic equation); its consistent subspace | Megawati and van der Schaft 2018, eq. (1), (2) (there $E \dot x = Ax + Bu + Gd$) | {class}`~ddma.core.LinearDescriptorSystem`, {func}`~ddma.core.consistent_subspace`; {doc}`../guides/implicit` |
| $\mathcal{R} \subseteq \mathbb{R}^{n_1} \times \mathbb{R}^{n_2}$ (a subspace) | linear bisimulation or simulation relation between two continuous-time linear systems $\dot x_i = A_i x_i + B_i u + E_i w_i$, $y_i = C_i x_i$ with free $u$, $w_i$ | van der Schaft 2004, Defs. 2.1, 5.1, Thm. 2.10 (there $G_i d_i$); Megawati and van der Schaft 2018, eq. (37) | {class}`~ddma.methods.subspace_bisimulation.SubspaceRelation`; {doc}`../methods/vanderschaft2004equivalence` |
| $\bar{\mathcal{R}} \subseteq \mathbb{R}^n$, $\Pi$, $\Sigma_R$ | subspace factored out in a reduction by bisimulation ($A \bar{\mathcal{R}} \subseteq \bar{\mathcal{R}} + \operatorname{im} E$, $\bar{\mathcal{R}} \subseteq \ker C$), projection onto the quotient, reduced system | van der Schaft 2004, Sec. 4, eqs. (28)-(36) | {func}`~ddma.methods.subspace_bisimulation.bisimulation_reduction` |
| $\mathcal{V}_i^*$, $\mathcal{G}_i = M_i^{-1}(\operatorname{im} E_i) \cap \mathcal{V}_i^*$ | consistent subspace of a descriptor system $M_i \dot x_i = A_i x_i + B_i u + E_i w_i$ and the part of it that the disturbance moves freely, used in the bisimulation conditions of descriptor systems | Megawati and van der Schaft 2018, eq. (2), Thm. 2, eq. (38) (there $E_i \dot x_i = \dots + G_i d_i$, $\mathcal{G}_i^\times$) | {doc}`../methods/megawati2018bisimulation` |
| $x^+ = f(x, \xi, u, w)$ or $\dot x = f(x, \xi, u, w)$, $0 = g(x, \xi, u, w)$; $\xi \in \Xi \subseteq \mathbb{R}^{n_\xi}$ | nonlinear system given by implicit equations, semi-explicit; $\xi$ are the algebraic variables (no derivative); index 1 where $\partial g / \partial \xi$ is invertible, then locally $\xi = h(x, u, w)$ (globally where the solution in $\Xi$ is unique and exists) | Althoff and Krogh 2014 (semi-explicit, index 1); Kunkel and Mehrmann 2006, Sec. 1.2 (index) | {class}`~ddma.core.SemiExplicitSystem`, {func}`~ddma.core.unique_algebraic_solution`; {doc}`../guides/implicit` |
| $m \in \mathcal{M}$ | mode of a switched or hybrid system, mode set (ddma does not use the source's $p \in P$: $p$ is an input cell) | Girard, Pola and Tabuada 2010, Def. 2.1 ($p \in P$) | {class}`~ddma.core.Modes`, {class}`~ddma.core.SwitchedSystem` |
| $(m, x)$, $x \in \mathrm{In}_m$ | state of a hybrid system: a mode and a point of the mode's region (the source's invariant) | Tabuada 2009, Def. 7.3, 7.5 ($(x_a, x_b)$, $\mathrm{In}_{x_a}$) | {class}`~ddma.core.HybridSystem` (`regions`), {class}`~ddma.core.ModeRegions`; {doc}`../guides/hybrid` |
| $e : m \to m'$, $G_e$, $R_e$ | jump between two modes, its guard (where it may be taken) and its reset (the state after it) | Tabuada 2009, Def. 7.3 ($\mathrm{Gu}$, $\mathrm{Re}$) | {class}`~ddma.core.ModeJump`, {class}`~ddma.core.AffineReset` |
| $(a, u)$ | input of a step of a hybrid system: $a = 0$ no jump, $a = e + 1$ take jump $e$; $u$ held during the flow | new (R-0181) | {class}`~ddma.core.HybridStep`, {class}`~ddma.core.HybridInputs`, {class}`~ddma.core.StepRule` |
| $\nu$, $c_x$, $\alpha$ | reading of the clocks of a timed automaton, largest constant that clock $x$ is compared with, clock region (a set of readings); here $x$ is a clock, not a state | Alur and Dill 1994, Defs. 3.6, 4.3 | {class}`~ddma.methods.timed_automata.TimedAutomaton`, {class}`~ddma.methods.timed_automata.Region` |
| $L(x)$, $U(x)$; $x_i - x_j \prec c_{ij}$ | largest number that clock $x$ is compared with from below and from above; bounds of a zone, $x_0 = 0$ | Behrmann et al. 2006, Def. 4, Sec. 2 | {func}`~ddma.methods.clock_zones.clock_bounds`, {class}`~ddma.methods.clock_zones.Zone` |
| $\varepsilon^*(L)$, $h$, $\Delta_k$ | smallest $\varepsilon$ for which two controllers are $(L, \varepsilon)$-conformant on a set; growth factor $\lVert A\rVert + \lVert B\rVert L$; bound on the one-norm distance of the two closed loops after $k$ steps | Habeeb et al. 2024, Def. 2, Thm. 1 ($\varepsilon^*$ is ddma's) | {class}`~ddma.methods.controller_conformance.ConformanceGap`, {func}`~ddma.methods.controller_conformance.deviation_bound` |
| $X_1 \times \dots \times X_N$ | product set (a vector of concatenated coordinates when all factors are Euclidean, else a tuple) | Tabuada 2009, Def. 1.6 | {class}`~ddma.core.ProductSet`, {func}`~ddma.core.product` |
| $S_a \times_I S_b$, $S_a \times S_b$ | composition with interconnection relation $I$; product (trivial $I$) | Tabuada 2009, Def. 1.6 | {func}`~ddma.core.interconnect` |
| $y_i = h_i(x_i, u_i)$ | output that depends directly on the input of the same instant, such as the command of a PI controller; linear: $y = C x + D u$ | Broman et al. 2013, Sec. 3.1 (direct dependency of an output on an input) | {class}`~ddma.core.DirectOutput` |
| $u = \alpha(y, u_e)$, $w = \beta(y, w_e)$ | couplings of a network: component inputs from component outputs $y$ and the external input $u_e$ / disturbance $w_e$ ($v$ is kept for measurement noise) | Zamani and Arcak 2018, Def. 4.1 (linear: $w = M [h_{21}(x_1); \dots; h_{2N}(x_N)]$, internal outputs $h_{2i}$) | {class}`~ddma.core.Network`, {class}`~ddma.core.LinearCoupling`; from one system: {func}`~ddma.core.split_system` |

### Models learned from data

| symbol | meaning | source | code today |
|---|---|---|---|
| $F : Z \rightrightarrows \mathbb{R}^{n_r}$, $F(z) = f(z) + W$ | set-valued map that generated the data (only for learned models, never a transition map); ddma's record also allows the general form $F(z) = \{f(z, w) : w \in W\}$ (a ddma generalisation, new) | TAC 2024 | {class}`~ddma.core.SetValuedMap` |
| $S$, $S_m$ | a simulating map ($F \subseteq S$), the minimal one | TAC 2024, Def. 3, 4 | {class}`~ddma.MinimalSimulatingMap` |
| $\sigma$, $\sigma_m$ | simulating map on a partition | TAC 2024 | {class}`~ddma.PartitionedSimulatingMap` |
| $s_{ij} \in \{-1, 0, +1\}$ | monotonicity sign of $f_i$ in $z_j$ | | `signs` |
| $\sigma_i = \pm 1$, $x \preceq y \iff \sigma_i x_i \le \sigma_i y_i$; ${\downarrow} a$ | order signs of the states and the order they give (not the simulating map $\sigma$); all states at or below $a$ | Saoud and Arcak 2023, Sec. 2.2 (orders in general) | `state_signs`; {class}`~ddma.core.BoxUnion` |
| $\partial f / \partial x \in [\underline{A}, \overline{A}]$, $\partial f / \partial u \in [\underline{B}, \overline{B}]$ | Jacobian bounds (one name for all derivative bounds); for a linear $f$, $\underline{A} = \overline{A} = A$ | TAC 2024, Sec. III-C ($a_{ij}, b_{ij}$); IFAC 2026 embeddings | `A_lo`, `A_hi`, `B_lo`, `B_hi` in {class}`~ddma.BoundedDerivativeModel` and {func}`~ddma.embedding_envelope` |
| $d(x, w, \hat x, \hat w)$ | decomposition function of a mixed-monotone system: $d(x, w, x, w) = f(x, u, w)$, nondecreasing in $(x, w)$, nonincreasing in $(\hat x, \hat w)$ (per input $u$) | Coogan and Arcak 2015, Defs. 2-3 ($f(x, d, y, e)$) | {class}`~ddma.methods.mixed_monotone.DecompositionFunction` |
| $[f]$, $[\underline x, \overline x]$ | inclusion function ($f(z) \in [f]([\underline z, \overline z])$ for every $z$ in the box); a box as a pair of corners, the state of an embedding system | Harapanahalli et al. 2024, Def. 1; IFAC 2026 embeddings, eqs. (3)-(4) | {class}`~ddma.methods.embedding.InclusionFunction`, {class}`~ddma.methods.embedding.EmbeddingSystem`, {class}`~ddma.core.IntervalPairs` |
| $\partial f / \partial z \in [\underline{J}, \overline{J}]$, $J = [A \; B]$, row $\underline{J}_i$ | Jacobian bounds in $z$ (all inputs together) | TAC 2024, Sec. IV ($\underline{a}_i$) | `J_lo`, `J_hi` in {class}`~ddma.GrowthMap` and {func}`~ddma.core.estimated_bounds_assumptions`; returned by {func}`~ddma.estimate_derivative_bounds` |
| $L$ | Lipschitz constant, *planned* | | |
| $1 - \beta$ | confidence that a learned model holds (sampling guarantee) | | `beta` of `scenario_confidence`, `estimated_bounds_assumptions` |
| $\zeta$ | violation level of an estimated assumption: the probability mass on which it may still fail (a fresh sample violates it with probability at most $\zeta$) | Campi and Garatti 2008 (there $\varepsilon$, which ddma keeps for precision; $\eta$ is the cell size) | `violation` of {class}`~ddma.core.Assumption` |
| $\zeta$, $H$, $L$, $\operatorname{sat}$ of a finished controller | memory of the controller, what it reads ($y = H x$), how it holds its memory back while its command is cut off, and the cut-off at the limits | Åström and Murray 2021, Sec. 11.4 (there $1/T_{aw}$ for $L$) | {class}`~ddma.methods.given_controller.FinishedController`, [R-0352](../theory/R-0352.md) |
| $\bar x$, $\bar u$, $[\bar A\ \bar B]$; $\varphi \in \mathcal{Z}_\varphi$; $\mathcal{S}$; $\alpha$ | nominal state, input and model; what the nominal model misses in one step, noise included; tube around the nominal state; a plan ends where $\lVert \bar x - x_s \rVert_P^2 \le \alpha$ | Farjadnia et al. 2024, eqs. (5) to (12) | {class}`~ddma.methods.tube_predictive.TubeDesign`, [R-0398](../theory/R-0398.md) |

### Sets

| symbol | meaning | source | code today |
|---|---|---|---|
| $[\underline{x}, \overline{x}]$ | box | | {class}`~ddma.core.Box` (`lo`, `hi`) |
| $\{c + G a : a \in [-1, 1]^p\}$ | zonotope with centre $c$ and generator matrix $G$ | Althoff et al. 2021, Def. 3 | {class}`~ddma.core.Zonotope` (`center`, `generators`) |
| $\{c + G \xi : \|\xi\|_\infty \le 1,\ A \xi = b\}$ | constrained zonotope; $\xi$ its factors (Alanwar et al. 2023 write $\beta$) | Scott et al. 2016, Def. 3 | {class}`~ddma.core.ConstrainedZonotope` (`center`, `generators`, `A`, `b`) |
| $\langle c, G\, \mathrm{diag}(s) \rangle$, $s \ge 0$ | zonotope with a fixed template $G$ and identified scales $s$ (Lützow and Althoff 2026 write $\alpha$) | Lützow et al. 2026, eq. (6) | {class}`~ddma.methods.conformant_identification.ConformantModel` (`Gx`, `Gu`, `scales_x`, `scales_u`) |
| $\mathcal{M} = \{C + \sum_i \beta_i G_i : \lvert\beta_i\rvert \le 1\}$, $\mathcal{N}$ | matrix zonotope; constrained matrix zonotope (factors with $\mathsf{A}\beta = \mathsf{b}$, the source's $\sum_i \beta_i A_i = B$ vectorised) | Alanwar et al. 2023, Defs. 2, 5 | {class}`~ddma.core.MatrixZonotope`, {class}`~ddma.core.ConstrainedMatrixZonotope` |
| $\{x : \mathsf{H} x \le \mathsf{k},\ \mathsf{H}_{=} x = \mathsf{k}_{=}\}$ | polyhedron in H-representation (sans-serif: not the output map $H$ or the data count $K$) | Belta et al. 2017, App. A.1 ($H$, $K$) | {class}`~ddma.core.Polytope` (`H`, `k`, `H_eq`, `k_eq`) |
| $V(X)$, $\operatorname{hull}(\cdot)$ | vertices of a polytope, convex hull | Belta et al. 2017, Defs. A.3, A.5 | {meth}`Polytope.vertices <ddma.core.Polytope.vertices>`, {meth}`~ddma.core.Polytope.from_vertices` |
| $h_S(d) = \sup_{s \in S} d^\top s$ | support function | | `support` (capability {class}`~ddma.core.SupportFunction`) |
| $X \oplus Y$, $X \ominus W$ | Minkowski sum; Pontryagin difference $\{x : x + W \subseteq X\}$ | Minkowski sum: Belta et al. 2017, Def. A.7. Pontryagin difference: no definition there; its Def. A.8 calls $X \oplus (-Y)$ the "Minkowski difference" and likely writes it with the same symbol, which ddma does not |  {meth}`~ddma.core.Polytope.minkowski_sum`, {meth}`~ddma.core.Polytope.pontryagin_difference` |

### Partitions and abstractions

| symbol | meaning | source | code today |
|---|---|---|---|
| $q \in Q$, $X_q$ | state cell, the set it covers | thesis | {class}`~ddma.RectangularPartition` |
| $p \in P$, $U_p$ | input cell | thesis | |
| $q(x)$ | cell containing $x$ (quantizer) | | {meth}`RectangularPartition.locate <ddma.RectangularPartition.locate>` |
| $\eta_x$, $\eta_u$ | cell sizes (state, input) | Pola and Tabuada 2009 ($\eta$, $\mu$) | |
| $\eta_l = 2^{l-1}\underline{\eta}$ | cell size of layer $l = 1, \dots, L$ (layer 1 finest) | Hsu et al. 2018 (lazy), Sec. 2.3 | {meth}`PartitionHierarchy.dyadic <ddma.core.PartitionHierarchy.dyadic>` (layer index $k = l - 1$) |
| $\hat R_{ll'}$ | cells of layer $l$ that meet a cell of layer $l'$ | Hsu et al. 2018 (lazy), eq. (6) | {func}`~ddma.core.cell_overlaps`, {meth}`PartitionHierarchy.related <ddma.core.PartitionHierarchy.related>` |
| $\Gamma^{\downarrow}_{ll'}$, $\Gamma^{\uparrow}_{ll'}$ | a set of cells of layer $l'$ under- / over-approximated in layer $l$ | Hsu et al. 2018 (lazy), eqs. (13), (18) | {meth}`PartitionHierarchy.under <ddma.core.PartitionHierarchy.under>`, {meth}`~ddma.core.PartitionHierarchy.over` |
| $T = (X, X_0, U, \Delta, Y, H)$ | transition system | Tabuada 2009; thesis | {class}`~ddma.SymbolicAbstraction` (finite case) |
| $\Delta(x, u) \subseteq X$ | transition map (set of successors) | thesis | {meth}`SymbolicAbstraction.successors <ddma.SymbolicAbstraction.successors>` (finite case) |
| $\operatorname{enab}(x) = \{u : \Delta(x, u) \ne \emptyset\}$ | enabled inputs | thesis | disabled pair = box leaves the grid |
| $\mathrm{Pre}(Z)$ | controllable predecessor (ddma's name): states with an enabled input whose successors all lie in $Z$ | Tabuada 2009, Sec. 6.2 (inside $F_W$); Reissig et al. 2017, Sec. IX-A (same set) | {meth}`FiniteTransitions.pre <ddma.core.FiniteTransitions.pre>` |
| $(G, V)$, $X_G$, $U_V$ | progress fact: no concrete run stays for ever in $X_G = \bigcup_{q \in G} X_q$ with inputs in $U_V = \bigcup_{p \in V} U_p$ | Sun et al. 2014, Def. 1 (progress group $G \in \mathcal{G}(a)$ for one action, on executions of the abstraction; the concrete reading is ddma's, R-0061) | {class}`~ddma.core.ProgressFact` |
| $T_c$, $T_a$ | concrete system, abstraction | | |
| $\mathcal{F} = (T_a^{(1)}, \dots, T_a^{(K)})$ | family of abstractions of one concrete system, each with its own cells, relation and period; the first one applies where several do | Hsu et al. 2018 (layers); Saoud et al. 2026, Thm. 2 and the text after it (upper and lower pair) | {class}`~ddma.core.AbstractionFamily`, {class}`~ddma.core.FamilyMember` |
| $n_q(k)$, $r_{q,p}(k)$ | number of identical subsystems in state $q$ at step $k$, and of those that use input $p$ [$w_q(s)$, $r_q^\mu(s)$] | Nilsson and Ozay 2020, Sec. V-A | {class}`~ddma.methods.counting_control.CountingProblem` |
| $(M_l, b_l)$ | counting constraint: $\sum_{(q,p) \in M_l} r_{q,p}(k) \le b_l$ for every $k$ [$(X_l, R_l)$] | Nilsson and Ozay 2020, Sec. III | {class}`~ddma.methods.counting_control.CountingConstraint` |
| $\alpha(x_0) \in \{\text{yes}, \text{no}, \text{undecided}\}$ | answer at a start state: a controller is proven / proven impossible / neither; "no" only from a relation that transfers the negative answer (Anas, 2026-12-15) | Tabuada 2009, Prop. 6.5, Thms. 6.6, 6.10, Prop. 6.3, Prop. 8.7 (roles swapped); Grädel et al. 2002, Ch. 2 | {class}`~ddma.core.Answers` (`YES`, `NO`, `UNDECIDED`) |
| $\mathcal{C}$ | controller (state $\mapsto$ set of allowed inputs); $C$ is the output matrix of $(A, B, C, D)$ | | {class}`~ddma.Controller` (`domain`, `allowed`) |
| $X_{\text{safe}}$, $X_{\text{goal}}$, $X_{\text{avoid}}$, $X_{\text{inv}}$ | safe set, target, obstacles, controlled invariant set | | `safe`, `target`, `avoid`, `ctrl.domain` |
| $\varphi$ | specification | Saoud et al. 2026 | |
| $\mathsf{AP}$, $a \in \mathsf{AP}$, $A_a$ | atomic propositions; the named set of $a$ ($a$ holds at $x$ when $x \in A_a$) | Baier and Katoen 2008 ($AP$); [Specifications](../guides/specifications.md) | `propositions` of {class}`~ddma.core.TemporalSpecification` |
| $L^{\pm}(q)$ | conservative literal labels of cell $q$: $a$ if $\overline{X}_q \subseteq A_a$, $\neg a$ if $\overline{X}_q \cap A_a = \emptyset$ | Reissig et al. 2017, Sec. IX-A | {class}`~ddma.core.CellLabels`, `ddma.cell_labels` |
| $\mathcal{A}$ | automaton of a specification (HOA format; states numbered from 0) | Babiak et al. 2015 | {class}`~ddma.core.Automaton`, `ddma.hoa_read` |

### Relations between systems

Every relation is a set of **(concrete, abstract) pairs**, $R \subseteq X_c \times X_a$, also
where a source orders them differently; the relation symbol carries the direction. Note that
the literature writes simulation with the concrete system on the left and alternating
simulation with the abstraction on the left (thesis, Def. 10, 11).

| symbol | meaning | source |
|---|---|---|
| $R \subseteq X_c \times X_a$ | relation (any kind) | |
| $T_c \preceq_S T_a$, $T_c \cong_S T_a$ | simulation, bisimulation | Tabuada 2009, Def. 4.7, 4.8, 4.12; thesis, Def. 10 |
| $T_a \preceq_{AS} T_c$, $T_a \cong_{AS} T_c$ | alternating simulation, alternating bisimulation | Alur et al. 1998; Tabuada 2009, Def. 4.19, 4.20, 4.24; thesis, Def. 11 |
| $T_c \preccurlyeq_R T_a$ | feedback refinement relation (the source names the relation $Q$; ddma keeps $Q$ for the set of cells) | Reissig et al. 2017, Def. V.2 |
| $T_c \preceq_{MCR} T_a$ | memoryless concretization relation: every abstract state related to the next concrete state is a successor; the input may depend on the concrete state (relation kind `memoryless_concretization`) | Calbert et al. 2024, Def. 8; [R-0147](../theory/R-0147.md) |
| $(i, o, M)$, $NB_M$, $\hat M$ | module with input wires $i$, output wires $o$ and the predicate $M(i, o)$ of possible outputs; the inputs it accepts, $\exists o\, M(i, o)$; a hat marks the abstract side (not the output matrix or the set $\mathcal{M}$ of modes) | Kim and Arcak 2018 (`kim2018abstractions`), Defs. 1, 3, 4; [R-0160](../theory/R-0160.md) |
| $T' \preceq_{AS} T$ with output inclusion | alternating simulation whose output condition is $H(x) \in H'(x')$ (an embedding's output is a box) | IFAC 2026 embeddings, Def. 1 |
| $T_a \preceq^{\varepsilon}_{AS} T_c$ | $\varepsilon$-approximate alternating simulation | Tabuada 2009, Def. 9.6; two-sided: Def. 9.8; with disturbance labels: Pola and Tabuada 2009, Def. 3.5 |
| $T_a \preccurlyeq^{\varepsilon}_{u} T_c$ | $\varepsilon$-approximate strong upper alternating simulation (monotone systems) | Saoud et al. 2026, Def. 3 |
| $T_a \preceq^{\varepsilon, \zeta}_{PAC} T_c$ | $\varepsilon$-approximate alternating simulation whose move condition may fail with probability at most $\zeta$ in each cell (relation kind `pac_alternating_simulation`); not the stochastic relation $M_a \preceq^{\delta}_{\varepsilon} M_c$ below, although the literature calls both probabilistic | Devonport et al. 2021, Def. 4 ($\mu$ for $\zeta$, $\delta$ for $\beta$) |
| $T_a \preceq^{\zeta, H}_{\mu} T_c$ | alternating simulation for $H$ moves that fails for starts of probability at most $\zeta$ under one law $\mu$ of all first states (relation kind `sampled_run_alternating_simulation`); $\ell$: memory, number of past inputs a state holds | Coppola, Peruffo and Mazo 2026, Def. 12 ($\epsilon$ for $\zeta$) |
| $T_a \preceq^{\varepsilon}_{E^q} T_c$ | $\varepsilon$-approximate simulation of an abstraction without noise by a random system, in the average distance $(E\Vert y_c - y_a\Vert^q)^{1/q}$ at each instant; for inputs that do not react to the noise (relation kind `moment_simulation`) | Zamani et al. 2014, Def. 4.2, Sec. V; symbol ddma's; [R-0109](../theory/R-0109.md) |
| $\Sigma_c \preceq_{\gamma, \delta} \Sigma_a$ | $(\gamma, \delta)$-similarity: the energy of the output gap over a whole run is bounded by the energy of the inputs (relation kind `energy_similarity`) | Pirastehzad et al. 2024, Def. 1; [R-0164](../theory/R-0164.md) |
| $\Sigma_a \preceq_{\gamma, \delta, \rho} \Sigma_c$ | $(\gamma, \delta, \rho)$-abstraction: the same for control, through an interface, for abstract feedbacks $L$ with $L^\top L \preceq \rho I$ (relation kind `energy_abstraction`) | Pirastehzad et al. 2026, Def. 1 (says "$\Sigma_a$ is a $(\gamma, \delta, \rho)$-abstraction of $\Sigma_c$"; the symbol is ddma's); [R-0164](../theory/R-0164.md) |
| $\lVert v \rVert^2 = \int_0^T \lvert v(t) \rvert^2 dt$ | energy of a signal | Pirastehzad et al. 2024, Sec. I |
| $\gamma, \delta, \mu, \eta, \zeta, \rho$ in an energy bound | weights of the input gap, the inputs, the disturbances $d_c$ and $d_a$ and the added abstract input, and the limit on the abstract feedback (`EnergyBound`: `gap_weight`, `input_weight`, `disturbance_weight`, `answer_weight`, `virtual_weight`, `feedback_bound`). The letters are the source's and are used only with this bound: elsewhere $\delta$ is a probability error, $\eta$ a cell size, $\zeta$ a violation level, $\rho$ a metric | Pirastehzad et al. 2024, eq. (2); 2026, eq. (9) |
| $\varepsilon$ | precision: a vector $\varepsilon \in \mathbb{R}^{n_y}_{\ge 0}$ (componentwise) for ordered relations, a scalar $\varepsilon \ge 0$ with a metric otherwise; always read with its metric $\rho$ and the output maps it compares (`Distance(metric=...)`, `Precision`) | Saoud et al. 2026 (vector); Pola and Tabuada 2009 (scalar); R-0050, Prop. 5 (a precision is a metric, a value and an output map) |
| $\rho$ | metric on outputs, $\rho(y, y')$; any distance object (`ddma.core.Metric`: $p$-norms, weighted and quadratic norms $\|y - y'\|_M$, a metric read through a map $\rho(G y, G y')$, discrete, products) | Pola and Tabuada 2009 ($\mathbf{d}$); Tabuada 2009, Def. 9.1 (metric system) |
| $[e^-, e^+]$ | error range: $H_c(x_c) - H_a(x_a) \in [e^-, e^+]$ per output, not necessarily centred at 0, possibly one-sided (`ErrorRange`, output match `Deviation`) | R-0036, hypothesis (EB$_N$); one-sided case: Saoud et al. 2026, Def. 3 |
| $\varepsilon(k)$, $[e^-(k), e^+(k)]$ | step-indexed precision for $k = 0, \dots, N$, between systems that carry a step counter $T^N$ and stop at the horizon $N$ (`PerStep`, `AtStep`, `with_step_counter`) | R-0036, R-0038 |
| $V(x_c, x_a)$ | simulation function (the source writes $V(z, x)$, abstract state first) | Girard and Pappas 2009, Def. 1; Makdesi, Zamani and Jafarpour 2026, Def. 1 |
| $V(z)$ | certificate function of one system ($z = x$) or of two ($z = (x, \hat x)$): Lyapunov, barrier or simulation function, by what is asked of the numbers below | [R-0295](../theory/R-0295.md); {class}`~ddma.core.Certificate` |
| $V^+ \le \kappa V + c + g(\nu)$ | the inequality of a certificate function: $\kappa$ a factor per step (in continuous time $\dot V \le -\kappa V + c + g(\nu)$ with $\kappa$ a rate), $c$ an offset, $g$ the gain of the free input, $\nu$ the size of that input; $\ell$ a level of $V$ | Girard and Pappas 2009, Def. 1; Swikir and Zamani 2019, Def. 1.3 (form with a maximum); {class}`~ddma.core.Decrease` |
| $X_0, X_1, \dots, X_N$ (in a plan) | plan of $N$ steps: the sets that contain the state after $0, \dots, N$ steps, with one input rule per step; not to be confused with the set $X_0$ of initial states of a transition system | [R-0346](../theory/R-0346.md); {class}`~ddma.core.SetPlan` |
| $j$, $\pi(k)$ (in a plan) | the plan returns to its set $X_j$ after its last step; $\pi(k)$: number of the set in which the state is after $k$ steps | [R-0394](../theory/R-0394.md); `loop`, {meth}`~ddma.core.SetPlan.place` |
| $f_t$, $U_t$, $W_t$ | map, input set and disturbance set of step $t$, counted from the start of the run; a plan that starts at step $t_0$ uses those of step $t_0 + k$ in its step $k$; $E$ the safe end | [R-0382](../theory/R-0382.md); {class}`~ddma.core.SystemSchedule`, `first_step` |
| $a_{mm'}$, $h_m$; $W_m$, $D_m$, $K^k_m$, $C^l_{mm'}$ | announced changes: least notice (in steps) of the change from mode $m$ to $m'$, least stay in mode $m$; safe states when the mode was just entered, when it can change at any time, when it still lasts $k$ steps, and $l$ steps before the change to $m'$ (the source writes $T_{ij}$, $H_i$, $W_i$, $C_{ij}$) | [R-0409](../theory/R-0409.md); {class}`~ddma.core.PreviewAutomaton`, {class}`~ddma.methods.preview_control.PreviewSets` |
| $\theta_t \in \Omega$, $\theta_{t+1} - \theta_t \in \mathcal{P}$; $d_t = E \theta_t + w_t$; $v_k$, $M_{k,i}$ | unknown offset with its limits and the limits of its change per step; what a step measures of it, noise included; plan $u_k = v_k + \sum_{i<k} M_{k,i} d_i$ that answers to measured disturbances | Bujarbaruah et al. 2021, eqs. (1) to (3), (14); {class}`~ddma.methods.drifting_offset.OffsetPlanner`, [R-0406](../theory/R-0406.md) |
| $\hat x^\bullet = \hat A \hat x + \hat B \hat u$, $x_s + R \hat x$ | reduced model found from data and the concrete state it predicts; $R$ is a matrix here (the sources write $\Theta$ in 2025, $R$ later) | Samari et al. 2025, 2026 (`samari2025model`, `samari2026noisy`) |
| $\mathcal S = \{\hat S + G^{1/2} \Delta (F^{1/2})^\top : \|\Delta\| \le 1\}$ | linear systems $S = [A\ B; C\ D]$ that explain noisy data; the source writes $\Sigma$ for the set and $N$ for the matrix of its quadratic inequality | Burohman et al. 2023 (`burohman2023data`), eqs. (8), (9) |
| $\mathcal{K}(x_c, x_a, u_a)$ | interface: concrete input from the abstract one | Girard and Pappas 2009, Def. 1 ($u_V(v, z, x)$: abstract input, abstract state, concrete state) |
| $\mathcal{B}(T)$, $\mathcal{B}^\omega(T)$ | finite and infinite output behaviours of $T$ (output sequences $H(x_0) H(x_1) \dots$ of runs from $X_0$); where only infinite behaviours occur (specifications, Definitions below, after Saoud et al. 2026) $\mathcal{B}(T)$ also names the infinite ones | Tabuada 2009, Def. 1.3, 1.4 |
| $y = y_0 y_1 \dots y_K$, $t_0 < \dots < t_K$ | signal: outputs with time stamps (and optionally the inputs $u_k$ between them) (`Signal`) | Tabuada 2009, Def. 1.3 (finite external behaviour) |
| $d(y, y') = \sup_k \rho(y_k, y'_k)$ | distance between two signals: the largest output gap at the same instants (`signal_distance`); timing mismatches are not measured | Girard and Pappas 2007 (TAC), Sec. 4.1 ($d_E$) |
| $T_c \preceq_{\mathcal{B}} T_a$ | behaviour inclusion, $\mathcal{B}^\omega(T_c) \subseteq \mathcal{B}^\omega(T_a)$; approximate: every behaviour of $T_c$ within $\varepsilon$ in $d$ of one of $T_a$ (relation kind `behaviour_inclusion`) | Tabuada 2009, Def. 4.1; Girard and Pappas 2007 (TAC), Def. 4.4; R-0059 |
| $l$, $\mathcal{B}_l$ | memory length of a history abstraction (states are the last at most $l$ outputs) and the strongest $l$-complete approximation of a behaviour (`history_abstraction`) | Moor and Raisch 1999, Def. 9, Thm. 12 |

### Costs

| symbol | meaning | source | code today |
|---|---|---|---|
| $\ell(x, x^+, u) \ge 0$ | running cost of a transition, possibly $+\infty$ (an obstacle) | Reissig and Rungger 2019, Def. III.3 ($g$) | `CostProblem.running`, `FiniteCosts.running` |
| $\ell_f(x) \ge 0$ | terminal cost, paid where the controller stops, possibly $+\infty$ ($\ell_f = 0$ on a target, $+\infty$ elsewhere) | Reissig and Rungger 2019, Def. III.3 ($G$) | `CostProblem.terminal`, `FiniteCosts.terminal` |
| $J = \ell_f(x_T) + \sum_{k<T} \ell(x_k, x_{k+1}, u_k)$ | cost of a run stopped at step $T$ ($+\infty$ if it never stops) | Reissig and Rungger 2019, eq. (6) | `CostProblem.run_cost` |
| $J_C(x)$, $J^*(x)$ | worst-case cost of the closed loop with controller $C$ from $x$; value function, the best $J_C$ over controllers | Reissig and Rungger 2019, eqs. (8), (9) ($L$, $V$) | upper bound on $J_C$: `CostController.cost_bound`; $J^*$ of a finite system: `optimal_stopping(...).value` |

The source's $g$, $G$, $V$, $L$ are renamed ($L$ to $J_C$) because $G(s)$ is a transfer matrix and $V$ a
simulation function in this table.

### Stochastic systems

Random systems and landing probabilities ({doc}`../guides/random-systems`) and finite random
models ({doc}`../guides/stochastic`) are in ddma, and so are the relations between the two
({doc}`../guides/random-guarantees`).

| symbol | meaning | source |
|---|---|---|
| $\varsigma$ (`noise`) | random noise with a known law (or known from samples), drawn independently at every step; the disturbance $w \in W$ beside it stays worst case | ddma's name ($w$ in most sources); {class}`~ddma.core.StochasticSystem` |
| $x^+ = f_0(x, u, w) + s(x, u, w) \odot \varsigma$ | system without noise plus noise of size $s \ge 0$ (coordinate by coordinate) | ddma's form of Soudjani and Abate 2013, eq. (6.2); {class}`~ddma.core.AffineNoise` |
| $d_a$ | target point: the state to which abstract input $a$ steers the noise-free successor | Badings et al. 2023, eq. (8); {class}`~ddma.methods.target_point_abstraction.TargetPointInputs` |
| $\mathcal W_s(p, \hat p) \le \varepsilon$ | noise law within the Wasserstein distance $\varepsilon$ (order $s$) of a nominal law $\hat p$ | Gracia et al. 2025, Sec. 3 ({class}`~ddma.methods.wasserstein_abstraction.WassersteinBall`) |
| $\sum_{i \in c} \gamma_i \in [L_c, H_c]$, $\sum_{i \notin C} \gamma_i \le \varepsilon$ | bounds on the probability of a cluster $c$ of cells; mass $\varepsilon$ that may escape from the cells $C$ that the noise reaches | Gracia et al. 2025, Def. 4.5 ($q$, $\epsilon_c$ there); {class}`~ddma.methods.polytopic_abstraction.ClusteredTransitions` |
| $\theta$, $f(x, u)$ | unknown parameter matrix $(m, n)$ and known features in $x^+ = \theta^\top f(x, u) + \varsigma$ | Schön et al. 2024, eq. (2) ({class}`~ddma.numerics.bayesian_regression.BayesianLinearModel`) |
| $\Theta$, $1 - \alpha$ | credible set of $\theta$ and its posterior probability | Schön et al. 2024, Sec. III, with the corrected size (R-0145) |
| $\xi_q$, $\delta(q)$, $\varepsilon_q$ | point, next state and error bound of state $q$ of a finite model without inputs [$\hat x_i$, $g(i)$, $\hat\epsilon_i$] | Coppola et al. 2025, Sec. V ({class}`~ddma.methods.multiresolution_bisimulation.MultiresolutionBisimulation`) |
| $\theta_q$ | factors $\ge 1$ by which the sides of the cell of $q$ move outward | Coppola et al. 2025, (17) and Remark 3 |
| $M = (X, \pi, \kappa, U, H, Y)$ | Markov decision process | Haesaert et al. 2017, Def. 1–2 ($T$ for the kernel, $h$ for the output map) |
| $\kappa(\cdot \mid x, u)$ | stochastic kernel | Haesaert et al. 2017 ($T$) |
| $\pi$ | initial distribution | Haesaert et al. 2017 |
| $[\underline{\kappa}, \overline{\kappa}](q' \mid q, p)$ | interval MDP: bounds on transition probabilities between cells | Givan et al. 2000; Lahijanian et al. 2015, Def. 5 |
| $\Gamma(q, p)$ | finite stochastic model: the set of distributions on $Q$ from which an adversary picks the next one ({class}`~ddma.core.StochasticTransitions`) | Gracia and Lahijanian 2025, Def. 2 ($\Gamma_{s,a}$); Nilim and El Ghaoui 2005 |
| $\mathcal A$, $\check P(q, a, q') \le \gamma(q') \le \hat P(q, a, q')$ | continuous input set of a finite random model, and the bounds on the probability of each next state as functions of the input vector $a$ | Delimpaltadakis et al. 2023, Def. 2.1; {class}`~ddma.methods.continuous_inputs.InputBounds` |
| $A_q$, $\underline m_q(a; V)$, $\overline m_q(a; V)$ | inputs of any kind that are enabled in state $q$ of a finite random model; lowest and highest mean of $V$ over $\Gamma(q, a)$ | {doc}`R-0137 </theory/R-0137>`; {class}`~ddma.core.StochasticModel` |
| $V_k(q)$ | largest probability of success that a controller can guarantee with $k$ steps left, for a finite stochastic model | Nilim and El Ghaoui 2005 (their worst-case cost $v_t$ at step $t = N - k$, with the sign changed) |
| $y \in Y$, $O(p, q')$ | reading of a finite random model whose state is hidden, and the set of its distributions after input $p$ led to state $q'$ ({class}`~ddma.core.ReadingModel`); one distribution is a sensor known exactly. Here $y$ is a number of a reading, not an output of a system | Galesloot et al. 2025 ($z \in Z$, one reading per state) |
| $s$, $\pi(s)$, $\eta(s, y)$, $V_k(q, s)$ | line of a plan (its memory), input applied in it, next line after the reading $y$, and the guarantee from state $q$ in line $s$ with $k$ steps left ({class}`~ddma.core.Plan`; {doc}`R-0234 </theory/R-0234>`) | Galesloot et al. 2025, Def. 2 (memory node $n$, $\delta$, $\eta$; there the input may also depend on the reading and be random) |
| $y = h(x, u) + e + s(x, u) \odot v$, $Y_j$, $\underline o(j \mid p, q')$, $\overline o(j \mid p, q')$ | reading of a system with a real state: $x$ the state just entered, $u$ the input just used, $e$ an offset chosen by an adversary, $v$ noise ({class}`~ddma.core.NoisySensor`); the boxes of the readings, and the lowest and highest probability of $y \in Y_j$ over the cell $q'$ ({doc}`R-0233 </theory/R-0233>`). In the finite model the reading is the number $j$ | Lesser and Oishi 2017 ($y = h(x) + w$ there); Cleaveland et al. 2025 |
| $b(q)$ | probability of starting in state $q$ of a finite random model; it chooses a plan and weights its guarantees, and the plan does not use it | Galesloot et al. 2025 ($b_0$) |
| $\mu_k$, $\Sigma_k$, $D_k$ | estimate of a Kalman filter after the reading of step $k$, covariance of the state around it, and covariance of the jump of the estimate at step $k$ ({class}`~ddma.core.GaussianFilter`; {doc}`R-0235 </theory/R-0235>`) | Badings et al. 2023, Def. 7 and Lemma 1 (`badings2023correct`; $\tilde\Sigma_k$ for $D_k$) |
| $\overline J_k(q)$, $\underline J_k(q)$ | expected total cost with $k$ steps left, for a finite stochastic model: the smallest that a controller can guarantee, and a value that no controller can beat ({func}`~ddma.core.expected_cost`; $\ell$, $\ell_f$ as under Costs; with input vectors $\ell(q, a)$, {doc}`R-0289 </theory/R-0289>`) | Bertsekas 2017, Prop. 1.3.1 ($J_t$ at step $t = N - k$); Nilim and El Ghaoui 2005 ($v_t$) |
| $M_a \preceq^{\delta}_{\varepsilon} M_c$ | $(\varepsilon, \delta)$-approximate probabilistic simulation, abstraction on the left; the interface maps abstract inputs to distributions over concrete inputs, $U_a \times X_a \times X_c \to \mathcal{P}(U_c)$, so an abstract policy refines to a concrete one (Thm. 3) | Haesaert et al. 2017, Def. 9; Sec. 4.2 ($M_1$ abstract, $M_2$ concrete) |
| $M_a \preceq_{alt} M_c$ | probabilistic alternating simulation: the law of the next cell lies in $\Gamma(q, p)$ for every input that answers $p$ and every disturbance (relation kind `probabilistic_alternating_simulation`) | Badings and Abate 2025, Def. 7 ($M_2 \preceq_{alt} M_1$) |
| $\delta$ | probability error of a stochastic relation | Haesaert et al. 2017 |
| $\mathcal{W}(\cdot \mid x_c, x_a, u_a)$ | joint law of the two next states behind a stochastic relation ({class}`~ddma.core.CoupledWitness`) | Haesaert et al. 2017, Def. 9 ($\mathbb{W}_T$) |
| $x^+ = A x + B u + G w$, $w \sim N(0, I)$ | linear system with Gaussian noise that two systems share ({class}`~ddma.methods.linear_gaussian_reduction.LinearGaussianSystem`); here $w$ is random | Haesaert et al. 2017, Sec. 5.3 ($B_w$ for $G$) |
| $\gamma = F (x - P x_a)$ | compensator: wanted difference $w - w_a$ of the noises of two systems ({class}`~ddma.methods.coupling_compensator.CompensatedRelation`); not the failure probability over a horizon, also written $\gamma$ | van Huijgevoort and Haesaert 2022, Sec. 3 |
| $r_i$, $H_{ij}$ | network of random parts: how far part $i$ may be from its smaller model, $\lVert L_i (x_i - P_i \hat x_i) \rVert \le r_i$, and what it gets from the others, $w_i = \sum_j H_{ij} x_j$ ({class}`~ddma.methods.lifted_network.NetworkRelation`) | Lavaei, Soudjani and Zamani 2021, (5.4a) ($\epsilon_i$ for $r_i$), (4.4) |
| $N$ | horizon of a finite-horizon guarantee | Haesaert et al. 2017 |
| $dx = f\,dt + g\,dB + \sum_j r_j(x)\,dp_j$ | random system in continuous time: drift, Brownian noise, jumps $x \to x + r_j(x)$ at rate $\lambda_j(x)$ | Julius and Pappas 2009, Sec. II-A; {class}`~ddma.core.JumpDiffusionSystem` |
| $\mathcal L V$ | generator: average rate of change of $V$ along the runs | Julius and Pappas 2009, eq. (23) |
| $\mathcal L V \le -\kappa V + c$ | drift condition; the number $\kappa \ge 0$ is a decay rate, not the kernel $\kappa(\cdot \mid x, u)$ | Zamani et al. 2014, Def. 3.2 ($c = \rho(\lVert u - u' \rVert)$); {class}`~ddma.core.DriftCondition` |
| $\phi(x_c, x_a)$ | stochastic (bi)simulation function: at least the squared gap of the outputs, and it does not grow on average when both systems run on the same noise. Gives $\Pr[\sup_t \lVert y_c - y_a \rVert \ge \varepsilon] \le \phi_0 / \varepsilon^2$ (relation kind `stochastic_simulation_function`, with $\delta = \phi_0 / \varepsilon^2$ for the whole run, not per step) | Julius and Pappas 2009, Defs. 2, 5, Thm. 3 |
| $V(x, \hat x)$, $c$ | the same in discrete time with growth: $\mathbb{E}[V^+] \le \kappa V + c$, so $\delta$ grows with the number of steps (same relation kind; for $T$ steps) | Lavaei, Soudjani and Zamani 2019, Def. 3.3, Thm. 3.6 |
| $c(t)$, $\sigma(t)$, $\psi(t) = \int_0^t c$, $\Psi(t) = \int_0^t \sigma^2 e^{2(\psi(t) - \psi(s))} ds$ | contraction rate ($J^\top M + M J \preceq 2 c M$) and noise size in the norm of $M$; the gap to the noise-free copy is at most $\sqrt{\Psi(t)}\,q_n(\delta)$ with probability $1 - \delta$. Here $c$ is not the constant of the drift condition | Jafarpour, Liu and Chen 2025, Thm. 1 ($P$ for $M$); {class}`~ddma.methods.stochastic_deviation.DeviationBound` |
| $D$, $C$, $\mathcal W$ | distance between two random systems over $N$ steps: the average cost $C$ of a pair of output runs when abstract inputs and disturbances are the worst, and answers and the joint draw $\mathcal W$ of the two next states the best, using the past only. Always for the whole run, while $\delta$ in $\preceq^{\delta}_{\varepsilon}$ is per step ({func}`~ddma.core.random_distance`; {doc}`../guides/random-distance`) | new (R-0242); without inputs the bicausal transport cost: Backhoff-Veraguas et al. 2017, eq. (5.1); same order of choices with inputs: de Alfaro et al. 2008, eq. (3.8) |
| $\mu$ | a probability distribution | |

Two kinds of probability stay apart: $\delta$ (the **system** is stochastic) and $1 - \beta$
(a **model** holds with a confidence level because it was learned from samples). A learned
assumption also has a violation level $\zeta$: with confidence $1 - \beta$ over the data, a
fresh sample violates it with probability at most $\zeta$.

### Why these choices

- $y$ is reserved for outputs, because every relation is defined on outputs (Tabuada 2009).
  The data target, called $y$ in TAC 2024 and on earlier versions of this page, is now $r$.
- The disturbance is $w \in W$, as in the ddma papers (TAC 2024, IFAC 2026 embeddings,
  Makdesi, Zamani and Jafarpour 2026); the code's keywords are `w_lo`, `w_hi` (since M1.6). $D$ stays the
  feedthrough matrix of a realization $(A, B, C, D)$, so a linear system with disturbance is
  written $x^+ = Ax + Bu + Ew$; Makdesi, Zamani and Jafarpour 2026 write $D$ for that matrix.
- $\Delta$ is the transition map of a system and $F$ only a learned set-valued model, so the
  same symbol never names both the system and its model, as it did in L4DC and ADHS 2021.
- Derivative bounds are Jacobian bounds $[\underline{A}, \overline{A}]$,
  $[\underline{B}, \overline{B}]$ (or $[\underline{J}, \overline{J}]$ in $z$), which reduce to
  the matrices of a linear system when the bounds are tight; the code names them `A_lo`, `A_hi`,
  `B_lo`, `B_hi` and `J_lo`, `J_hi` (since M1.6).
- The stochastic kernel is $\kappa$, not $t$ or $P$, because $t$ is time and $P$ the set of
  input cells.

### From code names to symbols

Roadmap item M1.6 renamed the Python keywords and attributes below to the symbols of this
page. The old names still work for at least one minor release: they emit a
`DeprecationWarning` (positional calls are unaffected). MATLAB functions take positional
arguments; their struct fields follow the same names (table below, last column), and the
structs ddma builds also hold the old field names for at least one release. A struct that
has only an old name (for example one saved before), or whose old field was changed, still
works and warns `ddma:deprecated`; when both names are present the new one is used.

| old name (deprecated) | where | symbol | name since M1.6 |
|---|---|---|---|
| MATLAB `S.d_lo`, `S.d_hi`, `M.d_lo`, `M.d_hi` | struct fields of `ddma.fit`, `ddma.bd_fit` (and its components `S.raw{i}`), `ddma.growth_map`, `ddma.msm_dynamics`, `ddma.monitor` | $\underline{w}$, $\overline{w}$ | `w_lo`, `w_hi` |
| MATLAB `S.g_lo`, `S.g_hi` | struct fields of `ddma.bd_fit`, `ddma.growth_map` | $\underline{J}$, $\overline{J}$ | `J_lo`, `J_hi` |
| MATLAB `S.Y` | struct field of `ddma.msm_dynamics` | $r_i$ | `R` |
| `Y` (`y` for one output) | data targets: {class}`~ddma.MinimalSimulatingMap`, {class}`~ddma.PartitionedSimulatingMap` (`from_data`, `update`, `contains`), {class}`~ddma.GrowthMap`, {func}`~ddma.estimate_derivative_bounds`, {func}`~ddma.check_data`, {class}`~ddma.AssumptionMonitor` (`for_model`, `add`, `check`), {meth}`TransitionData.from_regression <ddma.core.TransitionData.from_regression>`; attribute `MinimalSimulatingMap.Y` | $r_i$ | `R` (`r`) |
| `d_lo`, `d_hi` | keywords and attributes of the models and the monitor | $\underline{w}$, $\overline{w}$ | `w_lo`, `w_hi` |
| `jx_lo`, `jx_hi`, `ju_lo`, `ju_hi` | {func}`~ddma.embedding_envelope` | $\underline{A}$, $\overline{A}$, $\underline{B}$, $\overline{B}$ | `A_lo`, `A_hi`, `B_lo`, `B_hi` |
| `g_lo`, `g_hi` | {class}`~ddma.GrowthMap` (keywords and attributes) | $\underline{J}_i$, $\overline{J}_i$ | `J_lo`, `J_hi` |
| `a_lo`, `a_hi` | {func}`~ddma.core.estimated_bounds_assumptions` (the values {func}`~ddma.estimate_derivative_bounds` returns) | $\underline{J}$, $\overline{J}$ | `J_lo`, `J_hi` |

Names that keep their meaning: `g_lo`, `g_hi` returned by `g_bounds` in
{class}`~ddma.SymbolicAbstraction` are bounds of the known part $g$ ($\underline{g}$,
$\overline{g}$); `a_lo`, `a_hi` inside the abstraction name its `assumption` box (internal);
`slope_lo`, `slope_hi` of {class}`~ddma.AssumptionMonitor` are Jacobian bounds kept under
their own name. Dimensions are still written `n`, `m`, `p` in many docstrings
($n_x$, $n_u$, $n_r$); that is text, not an interface.

### Python and MATLAB names

| on paper | in Python | in MATLAB |
|---|---|---|
| data $(z_i, r_i)$ | `Z` (K, n_z), `R` (K, n_r) | `Z`, `Y` (positional); field `R` of `ddma.msm_dynamics` (the monitor keeps `M.Y`) |
| disturbance $[\underline{w}, \overline{w}]$ | `w_lo`, `w_hi` | `d_lo`, `d_hi` (positional); fields `w_lo`, `w_hi` |
| monotonicity pattern $s$ | `signs` ($+1$, $-1$, $0$ per output and input) | `signs` |
| grid $Q$ | {class}`~ddma.RectangularPartition` | cell array of edge vectors (`ddma.uniform_partition`) |
| model on the grid, $\sigma$ | {class}`~ddma.PartitionedSimulatingMap` | struct from `ddma.fit` |
| abstraction $T_a$ | {class}`~ddma.SymbolicAbstraction` | struct from `ddma.methods.data_abstraction` |
| controller $\mathcal{C}$ | {class}`~ddma.Controller` (`domain`, `allowed`) | `[domain, allowed] = ddma.safety(...)` |

(definitions)=
## Definitions

This section states the system classes and relations that ddma's general core is built on,
in the symbols of the [Notation](#notation) tables. Each definition names its source with
the definition number and the key of its entry in `docs/references.bib`. Where a source
orders the pair of systems differently, this is said next to the definition. A statement
marked **[elementary]** follows from the definitions in a few lines and has no source; one
marked **[not verified]** was not re-read at the source for this page. Results (theorems and
ddma's own claims) have IDs in the {doc}`theory register <../theory/index>`. Definition numbers of
Tabuada 2009, Reissig et al. 2017 and Girard and Pappas 2009 were read in the published texts.
Girard and Pappas 2007 was read in its 2005 preprint and Pola and Tabuada 2009 in its arXiv
version (arXiv:0707.4205), whose definition numbers are given where they may differ from the
journal; Haesaert et al. 2017 was read in the journal version.

**Direction, once more.** Every relation below is stored as a set of (concrete, abstract)
pairs, $R \subseteq X_c \times X_a$, and $R(x_c) = \{x_a : (x_c, x_a) \in R\}$. The relation
symbol says which system is on which side:

- **simulation** is written with the concrete system on the left, $T_c \preceq_S T_a$: the
  abstraction can reproduce every concrete behaviour (it over-approximates);
- **alternating simulation**, the **ordered** and the **stochastic** relations are written with
  the abstraction on the left, $T_a \preceq_{AS} T_c$: every input the abstraction offers can be
  implemented on the concrete system;
- a **feedback refinement relation** is written with the concrete system on the left,
  $T_c \preccurlyeq_R T_a$, but it is a game relation like alternating simulation.

### Systems

**Transition system** (Saoud et al. 2026, Def. 1, `saoud2026complete`; thesis, Def. 9,
`makdesi2023thesis`, without initial states). A transition system is a tuple
$T = (X, X_0, U, \Delta, Y, H)$ with states $X$, initial states $X_0 \subseteq X$, inputs
$U$, a transition relation $\Delta \subseteq X \times U \times X$, written
$x' \in \Delta(x, u)$, outputs $Y$ and an output map $H : X \to Y$.

- The **enabled inputs** at $x$ are $\operatorname{enab}(x) = \{u \in U : \Delta(x, u) \ne \emptyset\}$.
- $T$ is **finite** (symbolic) if $X$ and $U$ are finite, **deterministic** if every
  $\Delta(x, u)$ has at most one element, and **non-blocking** if $\operatorname{enab}(x) \ne \emptyset$
  for every $x$ (thesis, Def. 9).
- A **trajectory** is a sequence $(x_0, u_0), (x_1, u_1), \dots$ with $x_0 \in X_0$ and
  $x_{k+1} \in \Delta(x_k, u_k)$; its output behaviour is $H(x_0), H(x_1), \dots$, and
  $\mathcal{B}(T) \subseteq Y^\omega$ is the set of all output behaviours (Saoud et al. 2026,
  Sec. II-A). $T$ satisfies a specification $\varphi \subseteq Y^\omega$ if
  $\mathcal{B}(T) \subseteq \varphi$ (Saoud et al. 2026, Sec. II-B).

The same tuple, with the same order of components, is the *system* of Tabuada 2009, Def. 1.1
(`tabuada2009verification`), which writes $U(x)$ for the enabled inputs and
$\mathrm{Post}_u(x)$ for $\Delta(x, u)$; its output behaviours are Def. 1.4.

**Finite transition systems in code.** Every finite abstraction in ddma is read by synthesis
through one contract, {class}`ddma.core.FiniteTransitions`: states $Q = \{0, \dots, |Q|-1\}$,
inputs $P = \{0, \dots, |P|-1\}$, $\operatorname{enab}(q)$ and $\Delta(q, p)$, with the
convention above that a pair is enabled iff it has a successor. It is pure numbering: what a
state stands for (a cell of any shape or size, a cell in another coordinate frame, a lattice
point, a state with a mode and a counter) is kept by the partition and labelling layers, not
here, so nothing in it assumes boxes or an order. Safety, reach-avoid, generalized Büchi
and finite-horizon safety are defined by its operator
$\{(q, p) : p \in \operatorname{enab}(q),\ \Delta(q, p) \subseteq W\}$ and its
projection, which ddma calls the controllable predecessor,
$\mathrm{Pre}(Z) = \{q : \exists p \in \operatorname{enab}(q),\ \Delta(q, p) \subseteq Z\}$
(the set inside $F_W$ and $G_W$ of Tabuada 2009, Sec. 6.2 and 6.3, where $W$ is the
specification set; the same set in Reissig et al. 2017, Sec. IX-A, p. 1794); that all of
them are built on it is ddma's design. Forms that never list their transitions are asked
only for the operator on chosen states; forms with a table may compute the same sets faster.
So the solvers run on every form of the contract: an explicit table, a deterministic
successor array, index boxes of a grid (a fast path), index boxes computed on demand, and
any successor function evaluated on demand ({class}`ddma.core.OnDemandTransitions`). On
demand, reach-avoid runs round by round and evaluates in each round only the pairs of the
states not yet decided. A form that stores decision diagrams would still answer with dense
masks today; {mod}`ddma.methods.modular_abstraction` has its own safety and reach-avoid solvers on decision diagrams, and solvers on
symbolic sets for every form are open. The product game with an
automaton still lists the transitions. {func}`ddma.core.as_finite` finds the form of
an abstraction. **Progress facts** $(G, V)$ ("no concrete run stays for ever in $X_G$ with
inputs in $U_V$") are fairness assumptions that reach-avoid and generalized Büchi may use;
see [Games](../guides/games.md#progress-facts).

**Discrete-time state-space system** (Saoud et al. 2026, Eq. 1–2). The system
$x^+ = f(x, u, w)$, $w \in W$, is the transition system
$T = (X, X_0, U, \Delta, X, \mathrm{id})$ with $\Delta(x, u) = \{f(x, u, w) : w \in W\}$
(Saoud et al. write $d \in D$ for the disturbance). It is **monotone** if
$x \le x'$, $u \le u'$, $w \le w'$ imply $f(x, u, w) \le f(x', u', w')$ (Saoud et al. 2026,
Def. 2).

ddma's current class, $x^+ \in f(x, u) + g(x, u) + W$, is the transition system $T_{\text{sys}}$
with (thesis, Eq. 4.6–4.7; TAC 2024, Eq. 20–21, `makdesi2024datadriven`)

$$
u \in \operatorname{enab}_{\text{sys}}(x) \iff f(x, u) + g(x, u) + W \subseteq X, \qquad
\Delta_{\text{sys}}(x, u) = f(x, u) + g(x, u) + W \text{ for } u \in \operatorname{enab}_{\text{sys}}(x),
$$

and $\Delta_{\text{sys}}(x, u) = \emptyset$ otherwise, so an input is enabled only if every
successor stays in $X$. The data-driven model
$T_{\text{data}}$ is the same with $f + W$ replaced by a simulating map $S$ (thesis,
Eq. 4.8–4.9), and the finite abstraction $T_{\text{symb}}$ has states $Q$, inputs $P$, outputs
$Q$ and (thesis, Eq. 4.12–4.13)

$$
p \in \operatorname{enab}_{\text{symb}}(q) \iff \sigma(q, p) + G(q, p) \subseteq X, \qquad
\Delta_{\text{symb}}(q, p) = \{q' \in Q : (\sigma(q, p) + G(q, p)) \cap X_{q'} \ne \emptyset\}
\text{ for } p \in \operatorname{enab}_{\text{symb}}(q),
$$

and $\Delta_{\text{symb}}(q, p) = \emptyset$ otherwise, where $G(q, p)$ contains $g(x, u)$ for all $x \in X_q$, $u \in U_p$ (thesis, Eq. 4.11).

**Continuous-time system** (Pola and Tabuada 2009, Def. 3.2, `pola2009symbolic`). Relations
are not defined on $\dot x = f(x, u, w)$ itself but on its **time-$\tau$ sampled transition
system** $T_\tau$: its states are $\mathbb{R}^{n_x}$, its labels are pairs of input and
disturbance signals on $[0, \tau]$, and $x \to x'$ under a label if a trajectory of the system
with these signals goes from $x$ to $x'$ in time $\tau$. Behaviour between sampling instants is
not covered by $T_\tau$.

**Feedback interface from data** (Samari, Zaker and Lavaei 2025, Sec. 2, `samari2025abstraction`). For
$x^+ = A \mathcal{M}(x) + B u$, with $\mathcal{M}(x)$ a known list of monomials and $A$, $B$ unknown, a
**simulation function** $S(x, \hat x) = (x - \hat x)^\top P (x - \hat x)$ measures the distance between the system's state
$x$ and the model's state $\hat x$, and the interface $u = \hat u + k(x) - k(\hat x)$ keeps it small. The input $u$ must lie in
$U$ as well, which the source leaves out (R-0154).

**Agents of an unknown network** (Samari, Nejati and Lavaei 2026, Defs. 1 to 5, `samari2026smallgain`). Agent $i$ is
$x_i^+ = f_i(x_i, u_i, w_i)$, where the **coupling signal** $w_i \in W_i$ stands for the influence of all other agents. An
**alternating sub-bisimulation function** $\mathcal V_i(x_i, \hat x_i)$ measures the distance of an agent to its own symbolic model, for
every $w_i$ in $W_i$. ddma keeps the relations agent by agent, so the precision of one agent does not depend on their number (R-0161).

**Linear system with a nonlinear part in the loop** (Besselink, van de Wouw and Nijmeijer 2012, `besselink2012model`).
$\dot x = A x + B_u u + B_v v$, $y = C_y x$, $w = C_w x$ with $v = \varphi(w)$ (Lur'e-type system) or $v$ the output of a small nonlinear system
driven by $w$. $\Gamma_{wv}$ is a bound of the largest $|w|$ per unit $|v|$ (peak gain), and the **loop gain** is $\Gamma_{wv}$ times the
slope bound of the nonlinear part (R-0171).

**System with time delays** (Pola, Pepe, Di Benedetto and Tabuada 2010, Sec. 2,
`pola2010symbolic`). For $\dot x(t) = f(x(t), x(t - d_1), \dots, x(t - d_p), u)$ with
$0 < d_i \le \Delta$ the state is not the point $x(t)$ but the **history**
$x_t : [-\Delta, 0] \to \mathbb{R}^{n_x}$, $x_t(s) = x(t + s)$. The sampled transition system
$T_\tau$ then has the histories as states. (In this paragraph $\Delta$ is a time, not a
transition map.)

**Lifted system** (Aspeel and Ozay 2024, Def. 5 in the form of Assumption 2, `aspeel2024simulation`). A system whose state $y$ extends
the output $x$ by functions of it: $y(0) = \psi(x(0))$ with the **lifting** $\psi(x) = (x, \bar\psi(x))$, $y^+ \in A y + B u \oplus W$, $x = y_x$ (the first
$n_x$ coordinates of $y$; the source writes $C y$). Later states need not lie on the graph of $\psi$. The relation $Y \preceq Z$ between lifted systems (Def. 9) implies an alternating
simulation from $Z$ to $Y$ with equal outputs and the same input. The converse fails: $\preceq$ also constrains moves that leave the output set (R-0156, item 3).

**Counting constraint** (Nilsson and Ozay 2020, Sec. III, `nilsson2020control`). For $N$ subsystems with the same finite model and no influence on each other: at every step
$k$ at most $b_l$ of them use a pair $(q, p)$ of the set $M_l$. Dynamics and constraints stay the same when two subsystems are exchanged (permutation symmetry), so the numbers $n_q(k)$ describe the joint state,
and $n(k + 1)$ is linear in $r(k)$ ([R-0163](../theory/R-0163.md)).

**Internal inputs and approximate composition** (Swikir and Zamani 2019, Def. 1.1, 2.1, `swikir2019compositional`; Saoud et al. 2021, Def. 3.1,
`saoud2021compositional`). A part $i$ of a network has, besides its input $u_i$, an **internal input** $w_i$: the outputs of its neighbours. ddma keeps the letter $w$, because for the part alone they act
like a disturbance (the sources write $\omega_i$ and $u_i^{int}$). In an $M$-approximate composition part $i$ moves with every $w_i$ within the tolerance $M_i$ of the neighbours' outputs. In ddma an input is enabled only when it
is enabled for all of them (R-0157, item 7).

**Overlapping subsystems** (Meyer, Girard and Witrant 2018, Sec. III, `meyer2018compositional`). Subsystem $\sigma$ **controls** the states with
indices $I^c_\sigma$ through the inputs $J_\sigma$ and **models** the states $I_\sigma \supseteq I^c_\sigma$. The $I^c_\sigma$ partition the states and the
$J_\sigma$ the inputs, while the $I_\sigma$ may overlap. $\pi_I$ keeps the coordinates in $I$. $S_\sigma$ is the finite system of subsystem $\sigma$ and $S_c$
their composition, on all cells of $X$ (R-0158).

**Contracts with weights** (Ghasemi, Sadraddini and Belta 2020, Sec. 5, `ghasemi2020compositional`). Part $i$ of a linear network guarantees $x_i \in \mathcal X_i(\alpha) = \langle c, C\,\mathrm{Diag}(\alpha) \rangle$ and
$u_i \in \mathcal U_i(\alpha)$, zonotopes with fixed directions and **weights** $\alpha \ge 0$, inside its constraints $X_i$, $U_i$. It assumes that all it receives lies in $W_i(\alpha)$, the set that the
guarantees of the others and $D_i$ produce. $\Omega_i = \langle \bar x_i, T_i \rangle$ is the set its controller keeps and $\Theta_i = \langle \bar u_i, M_i \rangle$ the inputs it uses. The
**potential** $V(\alpha)$ is zero when all $\Omega_i$, $\Theta_i$ fit into the guarantees (the source writes $Z(c, G)$ for $\langle c, G \rangle$ and $D^{aug}_i$ for what is received, a subset of $W_i$; here $\alpha$ is not a confidence and $V$ not a noise box, R-0167).

**Contracts in continuous time** (Saoud, Girard and Fribourg 2021, Def. 5 and 7, `saoud2021assume`). Part $i$ of a network receives $r_i = (u_i, w_i)$ and is read
through $z_i = H_i(x_i)$. Its contract assumes $r_i(t) \in A_i$ and guarantees $x_i(t) \in K_i$, $z_i(t) \in G_i$. It holds **weakly** if the guarantee lasts as long
as the assumption, **strongly** if the guarantee on $z_i$ holds at time 0 and always lasts a little longer than the assumption, for some $\delta > 0$ that may depend on the run and the time (here $\delta$ is a time,
not a probability error). The margin $\varepsilon$ enlarges $G_i$ (R-0159, item 4). The source writes $S_{W_1}, S_{W_2}$ for $A_i$, $S_X$, $S_Y$ for the guarantees.

**Contracts with a time limit** (Abadi and Lamport 1995, `abadi1995conjoining`; R-0239), in discrete time. $A_i$ and $G_i$ are then **promises**: sets of histories
$r_i(0..k)$ and $z_i(0..k)$ closed under prefixes (once broken, always broken), and part $i$ satisfies its contract if $r_i(0..K-1) \in A_i$ implies $z_i(0..K) \in G_i$ for every $K$. A promise is
stored as a **monitor** with states $s$ and boxes as guards. A box is the promise "always in this box". The source writes $E \stackrel{+}{\rightarrow} M$ (with a triangle) for such a contract.

**A goal about several parts** (R-0379). $M$ is a set of endless histories $z(0), z(1), \dots$ of the signals of all parts side by side, given by a deterministic automaton. It holds in the network when every part keeps its promise and $E$ and
$G_1, \dots, G_N$ together imply $M$ (Abadi and Lamport 1995, Thm. 3, use the same letter $M$).

**Contracts with a probability** (Lavaei et al. 2023, `lavaei2023compositional`; Kazemi et al. 2024, `kazemi2024assume`; R-0241). Part $i$ has noise $\varsigma_i(k)$ and keeps its contract up to step $N$ with probability at least $p_i$, for the
whole run and for every received signal that may react to the past. The **groups** $B$ sort the parts by shared noise: different groups have independent noise at each step, given the past. Lavaei et al. write $w_i$ for
what part $i$ receives from its neighbours; here that is $r_i$.

**Nonlinear dc gain** (Kawano, Besselink, Scherpen and Cao 2020, Def. 3.1, `kawano2020datadriven`). For a monotone system with $x, u \ge 0$ and $f(0, 0) = 0$, the **steady state** $w(a)$
is the limit of the run from 0 with the constant input $a \mathbf 1$, and $h(w(a)) / a$ is the gain. In clustered models $\Gamma$ sums the states of each cluster and $\Pi$ maps the sums back to states
(the source's letters; elsewhere $\Pi$ is not used for this).

**Smaller nonlinear system and invariance equation** (Niu, Girard and Scarciotti 2026, (12), (14), (15),
`niu2026approximate`). The abstract system $\dot{\hat x} = \bar\phi(\hat x) + \delta(\hat x) \hat u$, $\hat y = C p(\hat x)$ has fewer
states than $\dot x = f(x, u)$. The maps $p$ (abstract state to concrete state) and $l$ (abstract state to concrete input) solve
$Dp(\hat x)\, \bar\phi(\hat x) = f(p(\hat x), l(\hat x))$, so that $x = p(\hat x)$ stays true while $\hat u = 0$. The source writes $\xi, v, \psi$ for
$\hat x, \hat u, \hat y$. In R-0172 $\delta$ is this scaling and not a probability.

**Strings of sampling intervals** (Gleizer and Mazo 2021, (3), (4), Defs. 7 and 8, `gleizer2021computing`). In periodic event-triggered control a condition is checked every $h$ time units.
$\kappa(x) \in \{1, \dots, \bar k\}$ is the number of checks after the sample $x$ until the next one, $x^+ = M_{\kappa(x)} x$, and $N_k$ is the condition at check $k$, written in $x$. The next $l$ values of $\kappa$ form the **string** of $x$, the abstract state. The time between
two samples is $h \kappa(x)$, and its long-run average is what the method bounds. $V$ is a Lyapunov function in the models that use one; the smallest long-run average of a system $S$ is $\mu(S)$ (the source writes $V(S)$ for it).

**Waiting times on cones** (Sharifi Kolarijani and Mazo 2018, (3) to (11), `sharifikolarijani2018formal`). $x$ is the state measured last, $\xi$ the state now, $\Lambda(\sigma) x$ the state after the time $\sigma$, and the next measurement comes when $x^\top \Phi(\sigma) x \ge 0$. $\tau(x)$ is the **waiting time**, in $[\underline\tau_s, \bar\tau_s]$ on the cone
$R_s = \{x : E_s x \ge 0\}$. $q$ is here the number of cones and not a cell.

**Affine system on a simplex** (Girard and Martin 2012, Defs. 3.1 and 3.2, `girard2012synthesis`). On the simplex $S_p$ the system $\dot x = f(x) + g(x) u$ is replaced by $\dot x = A_p x + B_p u + a_p + w$, $w \in W_p$,
where $W_p$ holds the error for all $x \in S_p$, $u \in U$. $m_j$ is the outward unit normal of the facet opposite the vertex $v_j$, and $u_i$ is the input at $v_i$. A facet is **blocked** when no trajectory can cross it outward. $w$ is an error here, not a disturbance of the plant.

**Conformant controllers** (Habeeb et al. 2024, Def. 2, `habeeb2024approximate`). $K_1$ and $K_2$ are $(L, \varepsilon)$-conformant on $D$ when $\lVert K_1(x_1) - K_2(x_2)\rVert_1 \le L \lVert x_1 - x_2\rVert_1 + \varepsilon$ for all $x_1, x_2 \in D$. It compares two controllers of one plant; the conformance of a model with data is another notion ([R-0222](../theory/R-0222.md)).

**Hybridization on a mesh** (Asarin, Dang and Girard 2007, Defs. 5 to 7, `asarin2007hybridization`). On the cell $M_l$ of a mesh the system $\dot x = f(x)$ is replaced by $\dot x = f_l(x) + u$, $u \in U_l$, where $f_l$ interpolates $f$ at the corners and $U_l$ holds the error; $u$ is this error and not a control input. The **precision**
$\pi$ is the largest distance between a speed of the hybridization and $f$ at the same state, at most twice the largest error $\bar\varepsilon$.

**Timed automaton, clock regions** (Alur and Dill 1994, Defs. 3.6 to 3.10, 4.3 to 4.11, `alur1994theory`). A finite automaton with clocks that run at rate 1, guards that compare one clock with one number, and resets to 0. Two readings $\nu, \nu'$ of the clocks lie in the same **region** when no guard can tell them apart, now or later. A run of the finite
**region automaton** is **progressive** when every clock is 0 or above its largest constant again and again; only these runs have times that grow without bound.

**Zone, extrapolation** (Behrmann et al. 2006, Secs. 2 to 4, `behrmann2006lower`). A **zone** is a set of clock readings given by bounds on clocks and on differences of two clocks. **Extrapolation** makes it larger by dropping or loosening bounds, so that only finitely many zones are left and every added reading can do no more than one that was there.

**Discretised reaction-diffusion equation** (Le Coënt and Fribourg 2020, Sec. 2.1, `lecoent2020guaranteed`). $\partial_t y = \sigma \partial_{xx} y + f(y)$
with switched boundary values $u$, read at $M$ inner points of the interval: $\dot y = A y + B u + f(y)$, $y \in [a, b]^M$, an ordinary system with $n_x = M$ (written $y$ here because $x$ is the
place). Its **one-sided Lipschitz constant** $\lambda$ is the smallest number with $\langle F(y, u) - F(y', u), y - y' \rangle \le \lambda \|y - y'\|^2$; ddma uses the upper bound $\lambda_{\max}(A) + \sup f'$.

**Steps of different length** (Janssens, Banse, Calbert and Jungers 2025, eq. (6),
`janssens2025agile`). When the controller also chooses how long to hold each input, from a
finite set $\mathcal{T} \subset (0, \infty)$, the system is the transition system with inputs
$(u, \tau) \in U \times \mathcal{T}$ and $x \to x'$ under $(u, \tau)$ if a trajectory with the
input $u$ held goes from $x$ to $x'$ in time $\tau$: the union of the $T_\tau$, $\tau \in
\mathcal{T}$, each with its labels tagged by $\tau$ **[elementary]**. Step $k$ ends at
$t_{k+1} = t_k + \tau_k$; results hold at these chosen instants, and the time to a target is
$\sum_k \tau_k$ (running cost $\ell = \tau$).

**Markov decision process** (Haesaert, Soudjani and Abate 2017, Def. 1–2,
`haesaert2017verification`). A (general) Markov decision process is a tuple
$M = (X, \pi, \kappa, U, H, Y)$ with an initial distribution $\pi$ on $X$, a stochastic kernel
$\kappa(\cdot \mid x, u)$ that gives a probability measure on $X$ for each $x \in X$ and
$u \in U$, and a measurable output map $H : X \to Y$ into a metric space $(Y, \rho)$. The source
writes $T$ for the kernel and $h$ for the output map. A system
$x^+ = f(x, u, w)$ with $w$ drawn independently at each step from a fixed distribution has the
kernel $\kappa(A \mid x, u) = \Pr[f(x, u, w) \in A]$ **[elementary]**.

**Random system with a disturbance** (Badings and Abate 2025, Def. 5, `badings2025probabilistic`,
there a robust Markov decision process). In $x^+ = f(x, u, w, \varsigma)$ the noise $\varsigma$ is
drawn independently at every step from one law, and $w \in W$ is chosen by an adversary before
the noise is drawn. For fixed $w$ the kernel is $\kappa(A \mid x, u, w) = \Pr[f(x, u, w,
\varsigma) \in A]$, the **landing probability** of $A$. ddma writes $\varsigma$ for the noise
because $w$ is the worst-case disturbance everywhere else.

**Interval Markov decision process** (Lahijanian, Andersson and Belta 2015, Def. 5, there
called a bounded-parameter MDP, `lahijanian2015formal`; introduced by Givan, Leach and Dean 2000,
`givan2000bounded`). On finite sets of states $Q$ and actions $P$, an interval MDP gives lower
and upper bounds $\underline{\kappa}(q' \mid q, p) \le \overline{\kappa}(q' \mid q, p)$ on each
transition probability, with $\sum_{q'} \underline{\kappa}(q' \mid q, p) \le 1 \le
\sum_{q'} \overline{\kappa}(q' \mid q, p)$. Each time a state is visited, the controller picks
the action and an adversary picks a distribution within the bounds (Lahijanian et al. 2015,
Sec. II and III-A). As an abstraction of a stochastic system on a partition, the bounds are the
minimum and maximum over $x \in X_q$ of $\kappa(X_{q'} \mid x, p)$ (Lahijanian et al. 2015,
Eq. 11, where an action selects one of finitely many dynamics). How input cells $U_p$ enter
these bounds in ddma is open.

**Finite stochastic model** (an uncertain Markov decision process: Gracia and Lahijanian 2025,
Def. 2, `gracia2025beyond`; Nilim and El Ghaoui 2005, Sec. 2, `nilim2005robust`). For every
enabled pair a nonempty set $\Gamma(q, p)$ of distributions on $Q$; in each step the controller
picks an input, an adversary a distribution, and the next state is drawn from it. The sets of
different pairs and steps are independent. A Markov decision process has one distribution per
pair, an interval MDP the distributions within its bounds, and a model without probabilities
*all* distributions on $\Delta(q, p)$ **[elementary]**. See {doc}`../guides/stochastic`.

### Exact relations

In this subsection $T_c$ and $T_a$ share the output set $Y$.

**Simulation and bisimulation** (thesis, Def. 10, with $T_1 = T_c$, $T_2 = T_a$; same pair
order as here). $R \subseteq X_c \times X_a$ is a simulation relation from $T_c$ to $T_a$,
written $T_c \preceq_S T_a$, if

1. for every $x_c \in X_c$ there is $x_a \in X_a$ with $(x_c, x_a) \in R$;
2. $H_c(x_c) = H_a(x_a)$ for every $(x_c, x_a) \in R$;
3. for every $(x_c, x_a) \in R$, every $u_c \in \operatorname{enab}_c(x_c)$ and every
   $x_c' \in \Delta_c(x_c, u_c)$, there are $u_a \in \operatorname{enab}_a(x_a)$ and
   $x_a' \in \Delta_a(x_a, u_a)$ with $(x_c', x_a') \in R$.

$T_c$ and $T_a$ are **bisimilar**, $T_c \cong_S T_a$, if $R$ is a simulation relation from
$T_c$ to $T_a$ and $R^{-1}$ one from $T_a$ to $T_c$ (thesis, Def. 10).

Tabuada 2009, Def. 4.7, 4.8 and 4.12 (simulation from $S_a$ to $S_b$, written
$S_a \preceq_S S_b$, with $S_a = T_c$, $S_b = T_a$; same pair order as here) asks condition 1
only of initial states: every $x_c \in X_{c,0}$ is related to some $x_a \in X_{a,0}$. The
thesis systems have no initial states; its form above is the case $X_{c,0} = X_c$ and
$X_{a,0} = X_a$.

*What it transfers:* verification. With the initial-state condition,
$\mathcal{B}(T_c) \subseteq \mathcal{B}(T_a)$ (Tabuada 2009, Prop. 4.9), so every
specification that $T_a$ satisfies, $T_c$ satisfies; Saoud et al. 2026, Prop. 4, prove an
analogue for their ordered simulation (Def. 4) and lower-closed specifications. It does not transfer controllers: the abstraction may use an input that
the concrete system does not have (thesis, Sec. 4.2).

**Alternating simulation and alternating bisimulation** (thesis, Def. 11, and TAC 2024,
Def. 6, with $T_1 = T_a$, $T_2 = T_c$; Tabuada 2009, Def. 4.19, 4.20, with $S_a = T_a$,
$S_b = T_c$; the sources store pairs as (abstract, concrete), the transpose of $R$ here;
adapted by Tabuada from Alur, Henzinger, Kupferman and Vardi 1998, `alur1998alternating`). $R \subseteq X_c \times X_a$ is an alternating simulation relation
from $T_a$ to $T_c$, written $T_a \preceq_{AS} T_c$, if

1. for every $x_a \in X_a$ there is $x_c \in X_c$ with $(x_c, x_a) \in R$;
2. $H_c(x_c) = H_a(x_a)$ for every $(x_c, x_a) \in R$;
3. for every $(x_c, x_a) \in R$ and every $u_a \in \operatorname{enab}_a(x_a)$ there is
   $u_c \in \operatorname{enab}_c(x_c)$ such that for every $x_c' \in \Delta_c(x_c, u_c)$
   there is $x_a' \in \Delta_a(x_a, u_a)$ with $(x_c', x_a') \in R$.

Read condition 3 as a game: the abstraction proposes $u_a$, the concrete system answers
with $u_c$, the disturbance picks the concrete successor, and the abstraction must have a
matching successor. $T_a$ and $T_c$ are **alternatingly bisimilar**, $T_a \cong_{AS} T_c$, if
the same $R$ also satisfies the conditions in the other direction (thesis, Def. 11;
Tabuada 2009, Def. 4.24):
for every $x_c$ there is $x_a$ with $(x_c, x_a) \in R$, and for every $(x_c, x_a) \in R$ and
every $u_c \in \operatorname{enab}_c(x_c)$ there is $u_a \in \operatorname{enab}_a(x_a)$ such
that for every $x_a' \in \Delta_a(x_a, u_a)$ there is $x_c' \in \Delta_c(x_c, u_c)$ with
$(x_c', x_a') \in R$.

Tabuada 2009, Def. 4.19, asks condition 1 of initial states only (every $x_a \in X_{a,0}$ is
related to some $x_c \in X_{c,0}$); the thesis form is the case $X_{a,0} = X_a$ and
$X_{c,0} = X_c$. Alternating simulation relations compose: if $T_a \preceq_{AS} T_m$ with
$R_1 \subseteq X_m \times X_a$ and $T_m \preceq_{AS} T_c$ with $R_2 \subseteq X_c \times X_m$, all
with the same outputs, then $T_a \preceq_{AS} T_c$ with
$R = \{(x_c, x_a) : (x_c, x_m) \in R_2,\ (x_m, x_a) \in R_1 \text{ for some } x_m\}$ (Tabuada 2009,
Prop. 4.23, stated for pairs in the source's (abstract, concrete) order).

*What it transfers:* controllers. A controller synthesized on $T_a$ refines to one for $T_c$
(Tabuada 2009, Prop. 8.7 and Sec. 8.2; thesis, Sec. 4.2.1). The refined controller runs a copy
of $T_a$ and is fed the concrete state (feedback composition, Tabuada 2009, Def. 6.1). Alternating bisimulation also transfers the absence of a controller:
if none exists for $T_a$, none exists for $T_c$ (thesis, Sec. 4.2).

*For deterministic systems* (every $\Delta(x, u)$ has at most one element),
$T_a \preceq_{AS} T_c$ holds with $R$ if and only if $T_a \preceq_S T_c$ holds with the
transpose of $R$: the concrete system simulates the abstraction, the opposite of the
over-approximation direction $T_c \preceq_S T_a$ (Tabuada 2009, Sec. 4.3, remark after
Example 4.21: the two notions coincide for deterministic systems; the transpose comes from
ddma's (concrete, abstract) storage order). Alternating and plain
relations differ only when there is non-determinism, which in ddma is the disturbance and the
model uncertainty.

**Feedback refinement relation** (Reissig, Weber and Rungger 2017, Def. V.2,
`reissig2017feedback`, "from $S_1$ to $S_2$" with $S_1 = T_c$, $S_2 = T_a$; same pair order
as here; the source names the relation $Q$). Let $T_c$ and $T_a$ have no outputs (the source
takes $Y = X$, $H = \mathrm{id}$) and $U_a \subseteq U_c$. A relation $R \subseteq X_c \times X_a$
that relates every $x_c$ to at least one $x_a$ (a strict relation) is a feedback refinement
relation from $T_c$ to $T_a$, written $T_c \preccurlyeq_R T_a$, if for every
$(x_c, x_a) \in R$

1. $\operatorname{enab}_a(x_a) \subseteq \operatorname{enab}_c(x_c)$;
2. for every $u \in \operatorname{enab}_a(x_a)$: $R(\Delta_c(x_c, u)) \subseteq \Delta_a(x_a, u)$.

Two differences from alternating simulation: the concrete input is the abstract input itself,
and the abstraction must contain **every** abstract state related to **every** concrete
successor. *What it transfers:* controllers, in closed loop only. A controller $\mathcal{C}$ for
$T_a$ is used on $T_c$ as $\mathcal{C} \circ R$ (find a related abstract state, then apply
$\mathcal{C}$), with no copy of the abstraction inside the controller; the closed-loop
behaviours of $T_c$ are then matched by those of $T_a$ (Reissig et al. 2017, Thm. V.4).
Concrete inputs outside $U_a$ are not matched, so open-loop verification does not transfer
**[elementary]**.

*Relation to alternating simulation:* if $T_c \preccurlyeq_R T_a$, every $x_a$ is related to
some $x_c$, and outputs are chosen equal on related pairs (for example $R$ is the graph of a
quantizer $q : X_c \to X_a$, $H_c = q$, $H_a = \mathrm{id}$), then $T_a \preceq_{AS} T_c$
with the same $R$: take $u_c = u_a$ **[elementary]**. Reissig et al. 2017 (Sec. IV) state
their alternating simulation "from $S_1$ to $S_2$" with the concrete system $S_1$ first and
without an output condition, and give examples where an alternating simulation does not allow
a controller that sees only the abstract state (Example IV.1) or a static controller
(Example IV.2), so the converse fails.

**Time-abstract simulation** $T_c \preceq_{ta} T_a$ (kind `time_abstract_simulation`; Alur and Dill 1994, Defs. 4.8 and 4.10, `alur1994theory`, without a name; Tabuada 2009, Thm. 7.8, and Guha et al. 2013, Sec. 3, `guha2013unifying`, both with the delay as a move of its own). A move is a delay followed by an event. $R \subseteq X_c \times X_a$ relates states with equal
outputs, and every move of $T_c$ is answered by a move of $T_a$ with the same event into related states; the lengths of the delays are not compared. What holds for the order of events in every run of $T_a$ holds for $T_c$; nothing is said about times, and an endless run of $T_a$ may need infinitely many events in finite time (progress facts, [R-0184](../theory/R-0184.md)). Two-sided: also the other way round. The time scope is `event_order`.

### Ordered relations for monotone systems

**$\varepsilon$-approximate strong upper alternating simulation** (Saoud et al. 2026, Def. 3,
"from $S_2$ to $S_1$" with $S_1 = T_c$, $S_2 = T_a$; same pair order as here). Let $U_c, U_a$
be compact subsets of one partially ordered set and $Y_c, Y_a$ subsets of one partially
ordered set $Y \subseteq \mathbb{R}^{n_y}$ (Saoud et al. 2026, Assumption 2), and let
$\varepsilon \in \mathbb{R}^{n_y}_{\ge 0}$. $R \subseteq X_c \times X_a$ is an $\varepsilon$-ASUAS
from $T_a$ to $T_c$, written $T_a \preccurlyeq^{\varepsilon}_{u} T_c$, if

1. for every $x_{a,0} \in X_{a,0}$ there is $x_{c,0} \in X_{c,0}$ with $(x_{c,0}, x_{a,0}) \in R$;
2. $H_c(x_c) \le H_a(x_a) + \varepsilon$ for every $(x_c, x_a) \in R$;
3. $U_a \subseteq {\uparrow} U_c$, and for every $(x_c, x_a) \in R$ and every
   $u_a \in \operatorname{enab}_a(x_a)$: ${\downarrow} u_a \cap U_c \subseteq \operatorname{enab}_c(x_c)$;
4. for every $(x_c, x_a) \in R$, every $u_a \in \operatorname{enab}_a(x_a)$, every
   $u_c \in \operatorname{enab}_c(x_c)$ with $u_c \le u_a$ and every
   $x_c' \in \Delta_c(x_c, u_c)$, there is $x_a' \in \Delta_a(x_a, u_a)$ with
   $(x_c', x_a') \in R$.

Here ${\downarrow} u = \{v : v \le u\}$ and ${\uparrow} U_c = \{v : v \ge u \text{ for some } u \in U_c\}$.
Condition 4 asks for **every** concrete input below the abstract one, which makes the refined
controller permissive (Saoud et al. 2026, Remark 3). *What it transfers:* controllers for
lower-closed specifications $\varphi$: a controller for $T_a$ whose inputs lie in $U_c$ refines
to a controller for $T_c$ under the inflated specification $\Omega_\varepsilon(\varphi)$, which
allows each output to exceed a behaviour of $\varphi$ by at most $\varepsilon_j$ in coordinate
$j$ at every step (Saoud et al. 2026, Thm. 1). Saoud et al. assume every input is enabled at
every state (Sec. II-A); ddma's $T_{\text{sys}}$ and $T_{\text{symb}}$ disable inputs, which
must be handled before Thm. 1 or Prop. 1 is applied to them. *Lower abstraction:* with the
concrete system on the left, $T_c \preccurlyeq^{\varepsilon}_u T_a$, Thm. 1 with the roles
swapped gives the negative answer only in this form: if no controller for $T_a$ enforces
$\Omega_\varepsilon(\varphi)$, then no controller for $T_c$ **whose inputs lie in the input
set $U_a$ of $T_a$** enforces $\varphi$ (for the lower-sparse abstraction $L_\Sigma$, $U_a =
U_L$, a finite set); controllers are meant in Saoud et al.'s sense, under their Assumption 2
and with every input enabled.
The text after Saoud et al. 2026, Thm. 2 (where $\varepsilon = 0$) states the conclusion
without the input condition; whether monotonicity removes it is open, so ddma states both
conditions ([R-0009](../theory/R-0009.md)). *Composition:* $T_3 \preccurlyeq^{\varepsilon_2}_u T_2$ and
$T_2 \preccurlyeq^{\varepsilon_1}_u T_1$ imply $T_3 \preccurlyeq^{\varepsilon_1 + \varepsilon_2}_u T_1$,
provided $U_1 \subseteq U_2$ or $U_3 \subseteq U_2$ (Saoud et al. 2026, Prop. 1).

### Approximate relations

Let $Y$ carry a metric $\rho$ and let $\varepsilon \ge 0$ be a scalar.

**$\varepsilon$-approximate simulation and bisimulation** (Tabuada 2009, Def. 9.2 and 9.5,
with $S_a = T_c$, $S_b = T_a$; Girard and Pappas 2007, Def. 10 and 14,
`girard2007approximation`, "of $T_1$ by $T_2$" with $T_1 = T_c$; both store pairs as
(concrete, abstract), as here). These are simulation and bisimulation with condition 2
replaced by $\rho(H_c(x_c), H_a(x_a)) \le \varepsilon$, and condition 1 asked of initial
states; the concrete system is on the left, $T_c \preceq^{\varepsilon}_S T_a$. With
$\varepsilon = 0$ they are the exact relations (Tabuada 2009, after Def. 9.2). In Girard and
Pappas 2007 (read in the 2005 preprint, Def. 4.7, 4.8, 4.22 and 4.23; Def. 4.7 and 4.22 are the
10th and 14th definitions of the paper, the journal numbering was not re-read) two things
differ: a concrete transition must be matched by an abstract one with the **same label**, and
the initial-state condition is part of the relation between systems (Def. 4.8, 4.23), not of the
relation on states (Def. 4.7, 4.22). *Composition:* precisions add (Girard and Pappas 2007,
preprint Prop. 4.11 (3) for simulation and Prop. 4.25 (3) for bisimulation; Tabuada 2009,
Sec. 9.1, stated without proof).

**Alternating $\varepsilon$-approximate bisimulation** (Pola and Tabuada 2009, Def. 3.5,
between $T_1 = T_\tau$, the concrete sampled system, and $T_2$, the symbolic model; same pair
order as here; read in arXiv:0707.4205). The source separates control labels $a \in A$ from disturbance labels
$b \in B$. $R \subseteq X_c \times X_a$ is an A$\varepsilon$A bisimulation relation if for
every $(x_c, x_a) \in R$

1. $\rho(H_c(x_c), H_a(x_a)) \le \varepsilon$;
2. for every $a_c$ there is $a_a$ such that for every $b_a$ there is $b_c$ with
   $x_c \xrightarrow{a_c, b_c} x_c'$, $x_a \xrightarrow{a_a, b_a} x_a'$ and $(x_c', x_a') \in R$;
3. for every $a_a$ there is $a_c$ such that for every $b_c$ there is $b_a$ with
   $x_c \xrightarrow{a_c, b_c} x_c'$, $x_a \xrightarrow{a_a, b_a} x_a'$ and $(x_c', x_a') \in R$.

$T_c$ and $T_a$ are A$\varepsilon$A bisimilar if such an $R$ relates every state of each
system to some state of the other. Def. 3.5 defines only the bisimulation.

**$\varepsilon$-approximate alternating simulation** (Tabuada 2009, Def. 9.6, from $S_a = T_a$
to $S_b = T_c$; the source stores pairs as (abstract, concrete), the transpose of $R$ here).
$T_a \preceq^{\varepsilon}_{AS} T_c$ is the alternating simulation above with condition 2
replaced by $\rho(H_c(x_c), H_a(x_a)) \le \varepsilon$ and condition 1 asked of initial states;
disturbances are folded into $\Delta$. Its two-sided version is Tabuada 2009, Def. 9.8. With
$\varepsilon = 0$ it is the exact alternating simulation, as for Def. 9.2
**[elementary]**. It matches
conditions 1 and 3 of Pola and Tabuada's Def. 3.5 only for non-blocking systems in which every
label yields a transition, because Pola and Tabuada quantify over all labels while Tabuada 2009
quantifies over enabled inputs **[elementary]**. For a $\delta$-GAS system the source
also gives the existence condition $\beta(\varepsilon, \tau) + \mu + \eta/2 < \varepsilon$ for
its symbolic model (Pola and Tabuada 2009, Thm. 4.7, Eq. 4.12).

**Any distance, error ranges and step-indexed precision** (core change "general distance",
`ddma.core.relation.metrics`). The definitions above use the metric only through condition 2,
$\rho(H_c(x_c), H_a(x_a)) \le \varepsilon$, so ddma lets $\rho$ be any distance object and
records with it whether it is symmetric, separates points and satisfies the triangle
inequality: the definitions read unchanged for a pseudometric (a quadratic norm with a singular
$M$, a metric read through a non-injective map), while composition (precisions add: the proof
of Tabuada 2009, Prop. 4.23 with the triangle inequality, cf. Sec. 9.1) uses the triangle
inequality, and approximate feedback composition assumes a norm-induced metric (Tabuada 2009,
Sec. 11.3) **[elementary]**. ddma reads condition 2 concrete first, $\rho(H_c(x_c), H_a(x_a))$;
Def. 9.6 writes the abstraction first, which matters only for a distance that is not
symmetric. A precision is read with its distance and the output maps it compares;
comparing $G \circ H_c$ and $G \circ H_a$ in $\rho$ is comparing $H_c$ and $H_a$ in the
pulled-back distance $\rho(G y, G y')$ **[elementary]**, which is how a change of coordinates
acts on a precision (R-0050, Prop. 5; new, reviewed). Two more forms of condition 2:

- *error range*: $H_c(x_c) - H_a(x_a) \in [e^-, e^+]$ (output match `Deviation`); a symmetric
  range $[-\varepsilon, \varepsilon]$ is the vector precision above, a one-sided range
  $(-\infty, \varepsilon]$ the ordered condition of Saoud et al. 2026, Def. 3, and a range not
  centred at 0 is what a reduced model gives (R-0036, hypothesis (EB$_N$)) **[elementary]**;
- *step-indexed precision* up to a horizon $N$: both systems carry a step counter,
  $T^N$ with states $(k, x)$, $k \le N$, initial states $\{0\} \times X_0$, outputs
  $(k, H(x))$ and no transition from $k = N$; a relation pairs states with equal $k$ and
  condition 2 uses the value at step $k$ (output match `AtStep`). Because Def. 4.19 and 9.6
  quantify over enabled inputs, nothing is asked beyond the horizon. The construction is ddma's
  (new, 2026-12-11). Under R-0036's hypothesis (EB$_N$) the joint-run relation with the same
  input on both sides is such an alternating simulation **[elementary]**; the generic transfer
  then gives a controller that may measure the plant, from related initial pairs. The stronger
  guarantees of R-0036, Theorem 1 (no measurement, every $x_0$ with $\pi(x_0) \in D_0$) and
  R-0038's input constraint are not carried by the relation and stay with those results.

*What transfers.* For $\varepsilon > 0$ every output of the controlled concrete system is within
$\varepsilon$ of the output of a related state of the controlled abstraction (Def. 9.6,
condition 2, on the related pairs the feedback composition of Tabuada 2009, Sec. 11.3 visits;
**[elementary]**, no norm needed; the book's own statement after Prop. 11.10 is a precision
$\tfrac12\varepsilon$ for the averaged output of the composition), from concrete initial states
related to winning abstract initial states. So an abstract controller solves the concrete
problem only for the specification tightened by $\varepsilon$: for safety with safe outputs
$S$, the abstract outputs must lie in $\{y : \rho(y', y) \le \varepsilon \Rightarrow y' \in
S\}$; with an error range, in $\{y : y + [e^-, e^+] \subseteq S\}$, which for a box
$S = [s^-, s^+]$ and finite bounds is $[s^- - e^-, s^+ - e^+]$ (R-0036, Theorem 1; an infinite
$e^-_i$ leaves coordinate $i$ unconstrained below when $s^-_i = -\infty$ and empty otherwise);
with a step-indexed precision, step by step **[elementary]**. For verification through an approximate simulation (concrete on the left)
the reachable outputs of the concrete system lie in the $\varepsilon$-inflation of those of the
abstraction (Tabuada 2009, Prop. 9.4). The registry entries of `alternating_simulation` and
`simulation` state these conditions.

### Relations for most states

The system is deterministic; the probability is about where the state lies in its cell.

**PAC $\varepsilon$-approximate alternating simulation** (Devonport, Saoud and Arcak 2021, Def. 4,
`devonport2021symbolic`, from $S_2 = T_a$ to $S_1 = T_c$). Let $R$ relate each concrete state to
at most one abstract state, let $U_a \subseteq U_c$, and let $\lambda_q$ be a law on the states
related to $q$ (uniform on the cell). ddma uses the case where an abstract input is applied
as it is, $u_c = u_a$ (the source's condition 3 lets $u_c$ depend on the related pair; its
theorems use $u_c = u_a$). $T_a \preceq^{\varepsilon, \zeta}_{PAC} T_c$ if

1. every initial state of $T_a$ is related to an initial state of $T_c$;
2. $\rho(H_c(x_c), H_a(x_a)) \le \varepsilon$ for every $(x_c, x_a) \in R$;
3. for every $x_a$ and enabled $u_a$, a state $x_c \sim \lambda_{x_a}$ has its successor under
   $u_a$ related to some $x_a' \in \Delta_a(x_a, u_a)$ with probability at least $1 - \zeta$.

The source puts the confidence $1 - \beta$ over the samples into condition 3 (with $\beta$
split over the pairs); ddma keeps it on the guarantee of the relation. *What it transfers:* from
a state drawn in its cell, one move is matched with probability at least $1 - \zeta$. It gives
**no** guarantee for every state, and none for real runs of several moves unless something is
known about where the state lies in the later cells: a run can enter the uncovered part every
time ([R-0097](../theory/R-0097.md), with an example). With $\zeta = 0$ the uncovered part
has probability 0, which still is not "for every state".

### Stochastic relations

**$\delta$-lifting** (Haesaert et al. 2017, Def. 8). Probability measures $\mu_a$ on $X_a$ and
$\mu_c$ on $X_c$ are related, $\mu_a \bar R_\delta \mu_c$, if there is a probability measure
$\mathcal{W}$ on $X_a \times X_c$ with marginals $\mu_a$ and $\mu_c$ under which
$(x_c, x_a) \in R$ with probability at least $1 - \delta$. Here $R$ must be a measurable set.

**$(\varepsilon, \delta)$-approximate probabilistic simulation** (Haesaert et al. 2017, Def. 9, read in the
journal version,
"$M_1$ is $(\varepsilon, \delta)$-stochastically simulated by $M_2$" with $M_1 = M_a$ the
abstraction and $M_2 = M_c$ the concrete model, Sec. 4.2; the source stores pairs as
(abstract, concrete), the transpose of $R$ here, and writes $U_v$ for the interface).
$M_a \preceq^{\delta}_{\varepsilon} M_c$ if there are a measurable relation
$R \subseteq X_c \times X_a$ and a measurable interface
$\mathcal{K}(x_c, x_a, u_a) \in \mathcal{P}(U_c)$ (the source's argument order is
$U_a \times X_a \times X_c$) such that

1. $\rho(H_a(x_a), H_c(x_c)) \le \varepsilon$ for every $(x_c, x_a) \in R$;
2. $\kappa_a(\cdot \mid x_a, u_a) \, \bar R_\delta \, \kappa_c(\cdot \mid x_c, \mathcal{K}(x_c, x_a, u_a))$
   for every $(x_c, x_a) \in R$ and every $u_a \in U_a$, with a lifting that depends
   measurably on $(x_c, x_a, u_a)$;
3. $\pi_a \bar R_\delta \pi_c$.

The interface maps an **abstract** input to a distribution over **concrete** inputs, so an
abstract policy refines to a concrete one. *What it transfers* (Haesaert et al. 2017, Thm. 3):
for every policy on $M_a$ there is a policy on $M_c$ such that for every measurable event
$A$ on output traces of length $N + 1$,

$$
\Pr\nolimits_a(A_{-\varepsilon}) - \gamma \;\le\; \Pr\nolimits_c(A) \;\le\; \Pr\nolimits_a(A_{\varepsilon}) + \gamma,
\qquad \gamma = 1 - (1 - \delta)^{N + 1},
$$

where $A_{-\varepsilon}$ and $A_\varepsilon$ are the $\varepsilon$-contraction and
$\varepsilon$-expansion of $A$. The bound degrades with the horizon $N$. *Composition:*
$\varepsilon$ and $\delta$ add (Haesaert et al. 2017, Thm. 5). When a concrete state is related to
several abstract ones, the refined policy remembers the abstract state and draws the next one from
$\mathcal{W}(\mathrm{d} x_a^+ \mid x_c^+)$ (their Alg. 3; {class}`~ddma.core.RememberingPolicy`,
[R-0100](../theory/R-0100.md)). Exact probabilistic bisimulation
goes back to Larsen and Skou 1991 (`larsen1991bisimulation`).

**Approximate simulation on average** (Zamani et al. 2014, `zamani2014symbolic`, Def. 4.2 with the metric
system of Sec. V; relation kind `moment_simulation`). The states of $T_c$ are random variables, those of $T_a$
are points. $T_a \preceq^{\varepsilon}_{E^q} T_c$ if there is a relation $R$ of random variables and points such that

1. every initial $x_a$ has an initial $x_c$ with $(x_c, x_a) \in R$ (for the relation in both directions also
   the other way round);
2. $(E \|H_c(x_c) - H_a(x_a)\|^q)^{1/q} \le \varepsilon$ on $R$;
3. for $(x_c, x_a) \in R$ and every move $x_a \to x_a'$ under $u_a$ the random successor of $x_c$ under one input
   $\mathcal{K}(u_a)$, the same whatever the noise did, is related to $x_a'$.

*What it transfers:* a plan, that is, the inputs a controller makes on $T_a$. At one instant the gap reaches $\ell$
with probability at most $(\varepsilon / \ell)^q$. Nothing follows for a controller that reacts to the real
state, or for all instants together without adding up ([R-0109](../theory/R-0109.md)).

**Relations measured in energy** (Pirastehzad et al. 2024, `pirastehzad2024comparison`, Def. 1; 2026,
`pirastehzad2026hierarchical`, Def. 1; relation kinds `energy_similarity` and `energy_abstraction`). The systems are
linear, in continuous time, with a disturbance. For stable $\Sigma_c, \Sigma_a$,
$\Sigma_c \preceq_{\gamma, \delta} \Sigma_a$ if there are $\varepsilon, \mu, \eta > 0$ such that for all inputs
$u_c, u_a$ and every $d_c$ of finite energy some $d_a$ gives, from zero first states,

$$
\|y_c - y_a\|^2 \le \gamma \|u_c - u_a\|^2 + (\delta - \varepsilon)(\|u_c\|^2 + \|u_a\|^2)
+ (\mu - \varepsilon) \|d_c\|^2 - \eta \|d_a\|^2 .
$$

*What it transfers:* statements about a whole run, up to an error that grows with the input. Nothing at a single
instant, unless the bound carries a storage function. The numbers $\gamma, \delta$ do not count the effort of $d_a$,
so they can be small for a poor model; read them with $\eta$ ([R-0164](../theory/R-0164.md), item 5). The definition for control
also accepts an interface that leaves the concrete system alone (items 6 and 7).

**Probabilistic alternating simulation** (Badings and Abate 2025, Def. 7; with several inputs per
abstract input, Riccardi et al. 2026, `riccardi2026temporal`, Def. 5). The abstraction $M_a$ has a set
$\Gamma(q, p)$ of distributions per state and input, and $M_c$ may have a worst-case disturbance
$w \in W$. For a relation that sends each $x$ to one abstract state $q(x)$, $M_a \preceq_{alt} M_c$ if

1. $H_c(x) = H_a(q(x))$ for every $x$;
2. for every $x$ and every $p \in \operatorname{enab}(q(x))$ some input answers $p$ at $x$, and for
   every such input $u$ and every $w \in W$ the law of $q(x^+)$ lies in $\Gamma(q(x), p)$.

*What it transfers* (R-0096): the lowest abstract probability of staying in a set, or of reaching
one, within $N$ steps is a guarantee for the refined controller, and the highest one is a limit for
every controller that uses the answers. For every event of the past the source states the first
part with adversaries that see only the step and the state; that needs adversaries with memory
(R-0096, item 3).

**Interval MDP abstraction.** With the bounds built as minimum and maximum over each cell
(see *Interval Markov decision process* above), the probability that the concrete system moves
from any $x \in X_q$ into $X_{q'}$ lies in $[\underline{\kappa}, \overline{\kappa}](q' \mid q, p)$
**[elementary]**. Lahijanian et al. 2015 verify PCTL formulas on the interval model and obtain
lower and upper bounds on the satisfaction probability of the concrete system; ddma does the same,
also for nested formulas ([R-0108](../theory/R-0108.md), {mod}`ddma.synthesis.pctl`).
Adams et al. 2022 do it for neural networks with Gaussian noise and goals in LTLf, temporal logic on
finite runs ([R-0113](../theory/R-0113.md), {mod}`ddma.methods.stochastic_network`).

**Latent model of a controlled system.** A map $\phi : X \to Z$ onto finitely many *latent states* $z$, a
controller $\bar\pi(a \mid z)$ that sees only these, and a finite model $\bar P(z' \mid z, a)$ with rewards
$\bar R(z, a)$ (Delgrange et al. 2022, who write $s, \bar s, \bar a$ for $x, z, a$). There is no relation that holds for
every state. What is bounded is an average, over the long-run distribution $\xi$ of the controlled system or over the initial states:
the transition loss $L_P$ and the reward loss $L_R$ are the average one-step errors, and they bound the average difference of
the values with discount $\gamma$ ([R-0121](../theory/R-0121.md), {mod}`ddma.methods.latent_model`). Two ways to learn it:
{mod}`ddma.methods.latent_training` and {mod}`ddma.methods.latent_transport`.

### Summary of directions

| relation | written | game (controllers transfer) | order of the pair in the source | source |
|---|---|---|---|---|
| simulation, bisimulation | $T_c \preceq_S T_a$, $T_c \cong_S T_a$ | no | (concrete, abstract) | thesis, Def. 10; Tabuada 2009, Def. 4.7, 4.8, 4.12, 4.13 |
| time-abstract (bi)simulation | $T_c \preceq_{ta} T_a$ | no | (concrete, abstract) | Alur and Dill 1994, Def. 4.8, 4.10; Tabuada 2009, Def. 7.6, Thm. 7.8 |
| alternating (bi)simulation | $T_a \preceq_{AS} T_c$, $T_a \cong_{AS} T_c$ | yes | (abstract, concrete) | thesis, Def. 11; TAC 2024, Def. 6; Tabuada 2009, Def. 4.19, 4.24 |
| feedback refinement | $T_c \preccurlyeq_R T_a$ | yes, closed loop | (concrete, abstract) | Reissig et al. 2017, Def. V.2 |
| $\varepsilon$-ASUAS | $T_a \preccurlyeq^{\varepsilon}_u T_c$ | yes, lower-closed specs | (concrete, abstract) | Saoud et al. 2026, Def. 3 |
| $\varepsilon$-approximate (bi)simulation | $T_c \preceq^{\varepsilon}_S T_a$ | no | (concrete, abstract) | Tabuada 2009, Def. 9.2, 9.5; Girard and Pappas 2007, Def. 10, 14 (numbers counted in the preprint; journal numbering not checked) |
| $\varepsilon$-approximate alternating (bi)simulation | $T_a \preceq^{\varepsilon}_{AS} T_c$ | yes | (abstract, concrete) | Tabuada 2009, Def. 9.6, 9.8 |
| A$\varepsilon$A bisimulation | two-sided | yes | (concrete, abstract) | Pola and Tabuada 2009, Def. 3.5 |
| PAC $\varepsilon$-approximate alternating simulation | $T_a \preceq^{\varepsilon, \zeta}_{PAC} T_c$ | from most states of a cell, one move (R-0097) | (concrete, abstract) | Devonport et al. 2021, Def. 4 |
| probabilistic alternating simulation | $M_a \preceq_{alt} M_c$ | yes, with a probability | (concrete, abstract) | Badings and Abate 2025, Def. 7 |
| $(\varepsilon, \delta)$ stochastic simulation | $M_a \preceq^{\delta}_{\varepsilon} M_c$ | yes, through $\mathcal{K}$ | (abstract, concrete) | Haesaert et al. 2017, Def. 9 |
| $(\gamma, \delta)$-similarity | $\Sigma_c \preceq_{\gamma, \delta} \Sigma_a$ | no | relates runs, not states | Pirastehzad et al. 2024, Def. 1 |
| $(\gamma, \delta, \rho)$-abstraction | $\Sigma_a \preceq_{\gamma, \delta, \rho} \Sigma_c$ | yes, through an interface, up to an error of bounded energy | relates runs, not states | Pirastehzad et al. 2026, Def. 1 |

ddma always stores $R \subseteq X_c \times X_a$; where the source order is (abstract,
concrete), ddma's $R$ is the transpose of the source's relation.
What a chain of two steps with these relations guarantees, for each pair of kinds, is on
the page [Chaining relations](chaining.md).

### Which goals carry over

A goal that holds on an abstraction holds on the real system only if the relation keeps what the
goal speaks of. Take a level crossing whose model is the finite graph of its clock regions. "The
gate closes before the train arrives" speaks of an order of events, which the relation keeps.
"The gate closes within 5 minutes" speaks of a duration, which it does not. So the first goal
carries over and the second does not.

ddma decides this in two steps ({mod}`ddma.core.relation.goals`): a goal **needs** some features
({func}`~ddma.core.goal_needs`), and the table of relation kinds says which features each kind
**keeps**. {func}`~ddma.core.carry_over` compares the two and answers yes, with the conditions and
the margin, or no, with the reasons. "No" means that no result is known by which the goal
carries over; the real system may still meet it. A kind that says nothing about goals carries
none.

| feature | a goal that needs it | kept by |
|---|---|---|
| `order` | visit $A$ and $B$ again and again; close the gate before the train arrives | all kinds except those that compare energies |
| `steps` | reach $A$ within 3 moves; $X a$ | the same |
| `time` | reach $A$ within 5 minutes | simulation functions between systems in continuous time; any kind that keeps `steps`, when both systems take one move per sampling period $\tau$ of the same known length: "within $T$" is then "within $\lfloor T/\tau \rfloor$ moves" **[elementary]** |
| `between` | never leave the lane, also between two samples | simulation functions between systems in continuous time |
| `knowing` | reach $A$ and know it: drop the parcel at the right door | feedback refinement, whose controller is fed the abstract state ([R-0303](../theory/R-0303.md)) |
| `inputs` | never brake twice in a row | feedback refinement; alternating simulation, unless its interface ignores the abstract input; time-abstract simulation (the events) |
| `any_direction` | stay above 2 (not lower-closed) | all kinds except the order-based ones, and only when outputs are not compared by an order |
| `every_run` | for certain, not with a probability | the kinds that transfer control, verification or the negative answer |
| `probability` | $P_{\ge 0.9}$ inside a formula: reach a state from which $A$ is avoided with probability at least 0.9 | relations between random systems without an error per step |
| `all_branches` | on every run, a state is reached from which every run avoids $B$ | simulation |
| `some_run` | from everywhere, some run gets back to the start | exact bisimulation, related outputs equal, no state without a move |
| `margin` | (any goal, when outputs are only $\varepsilon$-close) | approximate relations: the abstraction has to meet the goal tightened by $\varepsilon$ |

The answer also names what it takes for granted: which first states are covered, what holds on
runs that stop, and that no name in the goal stands for an input unless `inputs=` says so.

*The negative answer* is another question: if no controller of the abstraction meets the goal,
does none of the real system? It has to be asked for (`transfer="negative"`). With an approximate
order-based relation the abstraction must then fail even the goal **relaxed** by $\varepsilon$
(Saoud et al. 2026, Thm. 1 with the roles swapped).

*Sources.* If every run of $T_c$ has a run of $T_a$ with the same outputs, every goal about single
runs goes from $T_a$ to $T_c$ (Baier and Katoen 2008, Thm. 3.15); a simulation gives such runs
(Tabuada 2009, Prop. 4.9). For a run on which $T_c$ stops, only what must never happen carries
over (Baier and Katoen 2008, Thm. 7.67), which the answer states as a condition.
Simulation keeps $\forall\mathrm{CTL}^*$ (Thm. 7.76), bisimulation $\mathrm{CTL}^*$ (Lemma 7.26, Thm. 7.20).
Controllers for a goal go through an alternating simulation (Tabuada 2009, Prop. 8.7, with
Prop. 4.9 for the closed loop) and, for every specification with an associated abstract one, also
on inputs, through a feedback refinement relation (Reissig et al. 2017, Def. VI.2, Thm. VI.3).
Order-based relations: Saoud et al. 2026, Thm. 1, Prop. 4. Clock regions: Alur and Dill 1994,
Def. 4.10, Lemma 4.13. The split into features is ddma's way to write these results in one table.

```python
from ddma.core import Goal, carry_over

model = crossing.region_automaton().as_abstraction()
order = "G (approach -> (!in U down))"  # the names are events
bool(carry_over(order, model, inputs=("approach", "in", "down")))  # True
minutes = Goal("G (approach -> F down)", within=5)
answer = carry_over(minutes, model, inputs=("approach", "down"))
bool(answer), answer.reasons  # False, and why
```

*Random systems.* Between random systems a goal does not carry over for certain. What carries over
is a bound on its probability: if a controller of the abstraction meets the goal with probability
at least $p$, the real system meets it with probability at least $p - e$. How large the error $e$
is depends on the relation (`CarryOver.error`, {data}`~ddma.core.relation.relations.PROBABILITY_ERRORS`):

| relation | error $e$ | source |
|---|---|---|
| interval models and other sets of distributions | 0, also without a time limit | Badings et al. 2025, Thm. 2; Badings et al. 2026, Thm. 1; [R-0096](../theory/R-0096.md) |
| $(\varepsilon, \delta)$ relation | $1 - (1 - \delta)^N$ for a goal decided within $N$ moves, with $\varepsilon$ as margin; no result without a limit when $\delta > 0$ | Haesaert et al. 2017, Thm. 3; Haesaert and Soudjani 2018, Prop. 6; [R-0096](../theory/R-0096.md) |
| stochastic simulation function | $\delta$ once for the whole run, as long as the bound on the gap holds, with $\varepsilon$ as margin | Julius and Pappas 2009, Thms. 3 and 7; Lavaei et al. 2019, Thm. 3.6; [R-0110](../theory/R-0110.md), [R-0115](../theory/R-0115.md) |
| bound on the average gap | depends on a distance that is chosen; the answer says how | Zamani et al. 2014, Def. 4.2; [R-0109](../theory/R-0109.md) |

For example, with $\delta = 0.01$ and a goal decided within 10 moves, $0.95$ on the abstraction
gives at least $0.95 - 0.096 = 0.854$ on the real system.

*Solvers ask first.* {func}`ddma.safety`, {func}`ddma.reach_avoid`, {func}`ddma.safety_horizon`,
{func}`ddma.optimal_control`, {func}`~ddma.synthesis.controllers.generalized_buchi`,
{func}`~ddma.synthesis.omega.synthesize_omega` (see [Games](../guides/games.md)) and the solvers
for random models put this question before they solve ({func}`~ddma.core.ask_carry_over`). If the
answer is no, they raise {class}`~ddma.core.GoalRefused` with the reasons. An example is an
abstraction built from drawn samples that is right for *most* states of a cell: its controller may
fail from the others, so no goal is known to carry over for certain. `model_only=True` makes the
first six solvers solve for the model alone. A model that states no relation
is solved without a claim about a real system. The answer is kept in `controller.carries`.

New features and new kinds can be registered
({func}`~ddma.core.register_goal_feature`, {func}`~ddma.core.register_relation_kind`).

### Reached, or reached and known

**Reached** means that the system *was* in the target, in every method of ddma. Whether the
controller noticed does not matter. The name of the goal is `reach_avoid`.

**Reached and known** means that, moreover, the controller names an instant at which the system was in
the target ({data}`ddma.core.REACHED_AND_KNOWN`, `reach_avoid_known`), from the readings taken up to that instant. This is a goal of its own, and it is harder.
A robot vacuum has cleaned the spot when it was there. A parcel may only be dropped when the robot
is sure to be at the right door.

A thermometer that may be wrong by 0.3 degrees shows 19.9. The room has 20.1. The target "at
least 20" is reached, and the controller cannot know it. When the state is read exactly and every reading
arrives, the two goals are the same; with late readings the instant is named later.

Which methods give which: controllers for inexact, late or lost readings
({class}`~ddma.core.MeasuredController`, {class}`~ddma.core.KnowledgeController`,
{func}`~ddma.methods.late_readings.late_reach_avoid_known`) guarantee "reached and known". Plans for noisy readings
({mod}`ddma.synthesis.noisy_readings`) guarantee "reached", and "reached and known" with `must_know=True`. All
others see the state. See [R-0303](../theory/R-0303.md).

### When the real system may be a little late or early

The model says that the gate is closed at 5.0 s; the real gate is closed at 5.1 s. Compared at the
same moment, say 5.05 s, one is closed and the other is not. Compared **move by move**, they do the
same thing and the real one is 0.1 s late. ddma can compare in this second way
({mod}`ddma.core.relation.delays`): both systems get a clock ({func}`~ddma.core.with_clock`), the time
becomes a part of the output, and two states may be related only if

$$
\rho(y_c, y_a) \le \varepsilon \qquad\text{and}\qquad -e \le t_c - t_a \le l,
$$

with $e$ the most the real system may be early and $l$ the most it may be late
({class}`~ddma.core.TimeTolerance`). This is the approximate (alternating) simulation of Tabuada
2009 (Def. 9.2, 9.6) for outputs with a clock, with a condition that is not a distance when
$e \ne l$, so the order of events and the number of moves carry
over unchanged. Deadlines do not: the model has to meet a **harder** goal. Take $e = 0$ and
$l = 0.3$ s.

| goal for the real system | goal for the model | example |
|---|---|---|
| within $T$ from the start | within $T - l$ | 5 s becomes 4.7 s |
| not before $a$ from the start | not before $a + e$ | 5 s stays 5 s |
| within $T$ after another event | within $T - e - l$ | 5 s becomes 4.7 s |
| safe from $a$ to $b$ on the clock | safe from $a - l$ to $b + e$ | 10 to 12 s becomes 9.7 to 12 s |

With moves of fixed length $P$ the model counts moves, rounded down: for $P = 2$ s, "within 5 s"
leaves 2 moves and "within 4 s" only 1. The rules are new in part (R-0236, R-0237, see the
[register](../theory/index.md)).

```python
from ddma.core import TimedFormula, TimeTolerance, always, eventually

alarm = TimedFormula.of("alarm")
goal = always(alarm.implies(eventually("closed", 0, 5)))
harder = goal.harder(TimeTolerance(late=0.3))  # closed within 4.7 s after the alarm
harder.in_moves(2.0)  # the same as a formula that counts moves of 2 s
```

{func}`~ddma.core.carry_over` does this by itself for a relation with a time tolerance and returns
the harder goal as `on_model`. Four things to keep in mind:

- The limits are against the clock, not per move. Ten moves of 1.0 s answered by moves of 1.1 s end
  1.0 s apart.
- All parts of the system share one clock. If car 1 leaves a crossing at 10.0 s, car 2 enters at
  10.1 s and only car 1 can be 0.2 s late, both can be inside. The model then needs a gap of 0.2 s
  ({meth}`~ddma.core.TimeTolerance.gap_before`, R-0238, new), and a little more if leaving and
  entering at the same instant counts as a conflict.
- Write times as limits of a timed formula. A set of the goal that reads the clock ("$t$ between 3.9
  and 4.1") is not shifted by the rules.
- Nothing is said about the times between two moves, and "no controller exists" does not carry over.

### Which relation ddma's abstraction satisfies today

With outputs $H(x) = q$ for $x \in X_q$ on $T_{\text{sys}}$ and $T_{\text{data}}$, and
$H_{\text{symb}} = \mathrm{id}$ on $Q$ (thesis, Thm. 3; TAC 2024, Thm. 3):

$$
T_{\text{symb}} \preceq_{AS} T_{\text{data}} \preceq_{AS} T_{\text{sys}},
\qquad\text{and}\qquad T_{\text{symb}} \cong_{AS} T_{\text{data}} \text{ if } g = 0 .
$$

The bisimulation needs more than $g = 0$: the model must be the simulating map of the
abstraction's own grid, $S = \sigma \circ \phi$, so that $S(x, u) = \sigma(q, p)$ for every
$x \in X_q$ and $u \in U_p$ (the hypothesis of thesis Thm. 3, used in the second part of its
proof), and no `assumption` box may be set. The bisimulation relates $T_{\text{symb}}$ and
$T_{\text{data}}$, not $T_{\text{sys}}$. A pointwise model or a {class}`~ddma.BoundedDerivativeModel`
gives only the alternating simulation.

The relations are the identity between $T_{\text{data}}$ and $T_{\text{sys}}$ (thesis, Prop. 15;
TAC 2024, Prop. 7) and $R = \{(x, q) : x \in X_q\}$ between $T_{\text{data}}$ and
$T_{\text{symb}}$ (thesis, proof of Thm. 3, which writes the pairs as $(q, x)$). The proof
shows more than condition 3 of alternating simulation asks: for an enabled input cell $p$,
**every** $u \in U_p$ is enabled and keeps every successor inside a cell of
$\Delta_{\text{symb}}(q, p)$. That is why a static controller, which applies any
$u \in U_p$ for an allowed $p$ in the cell of $x$, is correct; {class}`~ddma.Controller`
works this way.

In code (roadmap M1.1), {meth}`ddma.SymbolicAbstraction.as_abstraction` returns this chain as
a {class}`ddma.core.Abstraction`: the relation (kind `alternating_simulation`, `left` =
`"abstract"`, witness {class}`~ddma.core.CellMembership`, interface
{class}`~ddma.core.CellInputs`, outputs $Y = Q$), its two steps in `steps`, and the guarantees
with their assumptions and sources. The second step is marked two-sided only under the
conditions above (a partitioned simulating map, $g = 0$, no `assumption` box). With an
`assumption` box the guarantee is conditional and marked new and unproven: clipped successors
are no longer Eq. 4.13, so Thm. 3 does not apply as stated. A guarantee is never more proven
than the steps it rests on, so a controller built on an unproven step is unproven too. For a model with `successor_bounds` it is the
single step $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$, marked new and unproven
([R-0010](../theory/index.md)).

**The model contract (roadmap M1.2).** Any model reaches the abstraction if it gives, for a
box of states and a box of inputs, a box that contains every successor of every state in the
first box under every input in the second, disturbance and known part $g$ included (the box
form, {class}`ddma.core.BoxDynamics`, method `successor_box`; the set form
{class}`ddma.core.SetDynamics` returns any set). Eq. 4.12 and 4.13 use nothing else; ddma
claims that such a model gives $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$ (new and unproven,
[R-0010](../theory/index.md)), and the record marks it so, and for a model ddma does not know it also marks the
model's containment unproven. A {class}`~ddma.core.LinearSystem` is such a model: over boxes of
states and inputs and the box hull of $W$, its `successor_box` is $m \pm (|A| \rho_x + |B|
\rho_u + |E| \rho_w)$, with $m$ the successor of the centres, $\rho$ the radii and $|\cdot|$
taken entrywise, and this is the smallest box that contains every successor
**[elementary]**: the image of a box under an affine map is the convex hull of the images of
its vertices (Belta et al. 2017, App. A.3, Eq. (A.4), `belta2017formal`), and each coordinate
is extremal at the vertex that follows the signs of its coefficients. A learned map of $f + W$ that gives an interval over a box
({class}`ddma.core.IntervalMap`, method `box_bounds`) becomes such a model by adding $g$
({class}`ddma.core.MapDynamics`, thesis Eq. 4.9). The minimal simulating map is one: its lower
and upper bounds grow with $z$ (the sets $K^-(z)$ and $K^+(z)$ of TAC 2024, eq. (4), grow and
shrink with $z$; proof of TAC 2024, Prop. 2), so $[\underline{S}_m(\text{lower corner}),
\overline{S}_m(\text{upper corner})]$ contains its values over a box (its hull when the data
are consistent), and on a grid cell $D_q$ this is $\sigma(q)$ of TAC 2024,
Sec. II-C, eq. (11), the partitioned simulating map. A minimal simulating map therefore gives
exactly the abstraction of the partitioned simulating map of the same data on the same
partition (tested in both languages; not bit for bit when that map is stored with
`compact=True`, rounded outward); with sign patterns other than all $+1$ the corners are
taken in the order of each output (the change of variables of
[R-0019](../theory/R-0019.md), thesis Sec. 2.4; see `ddma.numerics._signs`). Grid maps keep their
compiled fast paths; contract models are evaluated in Python or MATLAB per cell pair.

**Finite input sets (roadmap M1.3).** The inputs of an abstraction may be a finite set
$U = \{u_1, \dots, u_k\}$ of points (the modes of a switched system, chosen input values)
instead of a grid of cells: {class}`ddma.FinitePointPartition` partitions $U$ into the
singletons $U_p = \{u_p\}$ ({class}`ddma.core.FiniteSet`; the protocol
{class}`ddma.core.Partition` has the grid and the point set as its two instances). Models are
evaluated on the degenerate box $[u_p, u_p]$, and a grid map $\sigma$ at the grid cell $c(p)$
that contains $u_p$ (half-open cells, as in thesis Sec. 2.2.1). ddma claims part 1 of
[R-0002](../theory/R-0002.md) for these singleton input cells, for a grid map and for a model of
the contract; this adaptation is ddma's own (**new and unproven**,
[R-0011](../theory/index.md)), and the record marks the cell step so and one-sided (the bisimulation of item 2 should carry over in the same way when
$g = 0$, but it is not claimed). When the whole successor box, the enclosure of $g$
included, is constant in $u$ on each input cell, the cell centres give the same abstraction
as the cells (tested in both languages). When it is an inclusion-monotone interval extension
(a grid map with $g = 0$ or affine $g$; the minimal simulating map, whose bounds are monotone
in $z$, with $g = 0$ or affine $g$) and the point's box is not empty, each point's successor
box lies in the box of its cell, so the centres enable at least the pairs the cells enable,
with fewer successors. With inconsistent data a point's box can be empty while its cell's is
not; then that pair is disabled for the point.

**Refining a controller and testing a relation in code (roadmap M1.1b).**
{func}`ddma.core.refine` turns a controller for the abstract system into one for the concrete
system through the relation of an {class}`~ddma.core.Abstraction`. It follows Tabuada 2009,
Sec. 8.2: with $T_a \preceq_{AS} T_c$ the refined controller is the abstract controller
composed with a copy of $T_a$ (feedback composition, Def. 6.1), and the concrete closed loop,
started from a related pair of initial states, is then simulated by the abstract closed loop
(Prop. 8.7 with Prop. 6.3). Its behaviours are therefore behaviours of the abstract closed
loop (Prop. 4.9); for specifications on maximal behaviours the abstract closed loop must also
be non-blocking. The abstract controller may only use enabled inputs, and the outputs must be
equal on related pairs; `refine` drops other inputs and refuses other output matches. A relation
whose kind and direction do not transfer controllers is refused: in particular a lower
abstraction, with the concrete system on the left, only transfers the negative answer
(Saoud et al. 2026, text after Thm. 2, with the conditions under *Ordered relations*). With a
functional witness $h$ the refined controller can be static, with no copy of $T_a$, when every
input the interface returns answers $u_a$ at $(x_c, h(x_c))$. A controller that sees $x_c$
only through $h(x_c)$ is not correct for every alternating simulation (Reissig et al. 2017,
Example IV.1). For ddma's own cells (witness $q(x)$, interface $U_p$) of the abstraction of
thesis Thm. 3 ({meth}`~ddma.SymbolicAbstraction.as_abstraction`) it is: the proofs of thesis
Thm. 3 and Prop. 15 show that every $u$ in the half-open cell $U_p$ answers $p$ at every
$x \in X_q$, so the copy of
$T_a$ is always in state $q(x_c)$ **[elementary]**, and the guarantee of `refine` is then as
proven as the abstraction's ([R-0004](../theory/R-0004.md)); this is also why
{class}`~ddma.Controller` is correct. For other functional witnesses the static case is
ddma's own result, **new and unproven** ([R-0013](../theory/index.md)), and its guarantee is
marked so. Approximate relations (Tabuada 2009, Sec. 11.3) are not refined yet.

{func}`ddma.core.check_relation` is a sampling falsifier: it draws related pairs, plays the
abstract inputs and the concrete inputs the interface returns against a simulator of the
concrete system, and reports every successor that has no related abstract successor. It can
refute a claimed relation (or the model it rests on), never prove one. For alternating
simulation it plays only the inputs the interface returns, so a counterexample refutes the
relation together with its interface, not necessarily the set $R$ alone.

### Estimated derivative bounds (TAC 2024, Prop. 9)

{func}`ddma.estimate_derivative_bounds` follows TAC 2024, Sec. IV (`makdesi2024datadriven`).
The $K$ data points $(z_k, r_k)$ are assumed independent and identically distributed. They
are split at random into two disjoint parts $D'$ and $D''$ ($K''$ points). The linear program
(32) on pairs of $D'$ gives $\underline{J}_i^\star, \overline{J}_i^\star$ for each output
$i$. On $D''$, the fixed disjoint matching $(z_1, z_2), (z_3, z_4), \dots$ gives
$N = \lfloor K''/2 \rfloor$ independent pairs $\delta_k = (z, r, z', r')$. With

$$
h_i(\delta) = \tfrac12 \big( r^i - r'^i - \overline{J}_i^\star [z - z']^+ - \underline{J}_i^\star [z - z']^- \big),
\qquad V_i(w) = \Pr[\, h_i(\delta) > w \,],
$$

eq. (33) on the matching, clipped at 0 as ddma does, is
$w_M = \max(0, \max_{k \le N} h_i(\delta_k))$: the solution of the scenario program (36)
with one decision variable and the fixed constraint $w \ge 0$ (ddma's addition).

**Prop. 9 (verified at the source).** The split and the matching are drawn without looking at
the data values. Given $D'$, the $\delta_k$ are then independent with the
law of a fresh pair, so Campi and Garatti 2008, Thm. 1 (`campi2008exact`) with $d = 1$
gives $\Pr^N[V_i(w_M) > \zeta] \le (1 - \zeta)^N$ (the source writes $\varepsilon$ for the
violation level $\zeta$). With
$\zeta = 1 - \beta^{1/N}$: with probability at least $1 - \beta$ over the data and
the random split, a
fresh pair satisfies the growth inequality (31) with probability at least $\beta^{1/N}$
({func}`ddma.scenario_confidence`). $N$ counts independent pairs: pairs drawn with
replacement from the same points, or step-1 points reused in step 2, are not covered, and
an earlier version of ddma that did both reported a confidence that simulation showed to be
false. The bound can be attained: in the toy of `tests/test_derivative_bound_confidence.py`
($V_i(0) > \zeta$ and a continuous $h_i$), $\Pr[V_i(w_M) > \zeta] = (1 - \zeta)^N$
exactly, by direct calculation, and the test observes a failure rate of about $\beta$.
The cost term `w_weight` of (32) does not matter: step 1 only has to be independent of
$D''$.

**Extra pairs [elementary].** ddma also adds random pairs of $D''$ that share points, and
takes the maximum over the matching and the extra pairs. The statement of Prop. 9 still holds
with the same $N$: the maximum over more pairs gives a disturbance bound $w \ge w_M$, and a
larger bound can only lower the violation level, so $V_i(w) > \zeta$ implies
$V_i(w_M) > \zeta$ ([R-0008](../theory/R-0008.md)).

For $m$ outputs, the union bound gives confidence $1 - m\beta$ and a joint violation level
at most $\min(1, m(1 - \beta^{1/N}))$, the value ddma stores as $\zeta$ ({func}`ddma.core.estimated_bounds_assumptions`). The statement is about
a fresh pair drawn from the data distribution, not about every pair of points, so results
built on estimated bounds stay conditional.

### Open questions

- **Is today's abstraction a feedback refinement relation?** Not literally, because its inputs
  are cells $p$ and a feedback refinement relation needs $U_a \subseteq U_c$. If each cell is
  replaced by one input point $u_p \in U_p$, then $R = \{(x, q) : x \in X_q\}$ should be a
  feedback refinement relation from $T_{\text{sys}}$ to $T_{\text{symb}}$ (**new and unproven**,
  [R-0012](../theory/index.md)); then [R-0007](../theory/R-0007.md) would apply. ddma does not
  claim it.
- Whether the $(0, 0)$-stochastic simulation of a system with Dirac kernels is the same as
  simulation. Plausible, **new and unproven** ([R-0021](../theory/index.md)).
- How the core composes guarantees of different kinds ($\varepsilon$ adds for ordered and
  stochastic relations, $\delta$ adds for stochastic ones, confidences $1 - \beta$ combine by
  a union bound). Each composition rule must cite its own source.
- Which inputs an interval MDP abstraction should use when the inputs are cells (see above).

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
hierarchical-control paper of Makdesi, Zamani and Jafarpour (CDC 2026) (simulation functions with
disturbances).
