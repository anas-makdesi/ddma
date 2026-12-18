# Compositional abstraction of networks (Zamani and Arcak 2018)

**Source:** `zamani2018compositional` (IEEE TCNS 5(3), 1003-1015, 2018; read in arXiv
1608.01590v2). Theory register [R-0046](../theory/R-0046.md) (published; ddma's explicit
constants are written out there).
**Code:** {mod}`ddma.methods.compositional` ({class}`~ddma.methods.compositional.LinearSubsystem`,
{func}`~ddma.methods.compositional.interconnect`, {func}`~ddma.methods.compositional.abstract_subsystem`,
{func}`~ddma.methods.compositional.storage_function`, {func}`~ddma.methods.compositional.abstract_coupling`,
{func}`~ddma.methods.compositional.compose`, {class}`~ddma.methods.compositional.NetworkSimulationFunction`,
{func}`~ddma.methods.compositional.simulate`); comparison method
`ddma.compositional.aggregation.reach` (task `reach_avoid`, entry
`consensus_network_zamani`); reproduction `reproductions/tcns2018_zamani.py`; tests
`tests/test_compositional.py`.

Catalogue entry #6 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
last method of wave 3 (simulation functions). Where [Girard and Pappas 2009](girard2009hierarchical.md)
relate one concrete system to one abstraction through a simulation function and an interface,
this method builds the simulation function of a **network** from one function per
subsystem, without ever handling the whole network: each subsystem and its abstraction get a
*storage function* that measures how their internal signals may disturb each other, and a
condition on the interconnection matrix (a dissipativity condition) decides whether these
pieces add up.

## Status

- MATLAB: planned (full parity, later stage); needs an SDP solver in MATLAB.
- Comparison: registered (`ddma.compositional.aggregation.reach`).

## Problem

$N$ continuous-time subsystems $\Sigma_i$: $\dot x_i = A_ix_i + B_iu_i + D_iw_i$,
$y_{1i} = C_{1i}x_i$, $y_{2i} = C_{2i}x_i$, coupled by $[w_1; \dots; w_N] =
M[y_{21}; \dots; y_{2N}]$ (source Def. 4.1; the source's class (5.1) also has a slope-
restricted nonlinearity $E\varphi(Fx)$, not implemented). The external inputs $u_i$ and
outputs $y_{1i}$ remain after the interconnection; $w_i, y_{2i}$ are internal. Abstractions
$\hat\Sigma_i$ have the same form, usually of lower dimension, and the abstract network uses
its own coupling $\widehat{\mathcal M}$.

## Relation

Relation kind `simulation_function`, abstract network on the left: for every abstract input
the interface $u_i = K_i(x_i - P_i\hat x_i) + Q_i\hat x_i + \tilde R_i\hat u_i$ (5.10)
chooses the concrete input, and the composed function $V = \sum_i\mu_iV_i$ satisfies
$\alpha(\|y - \hat y\|) \le V$ and $\dot V \le -\eta(V) + \rho(\|\hat u\|)$ (Def. 3.2).
Precision: the output bound below; witness: a level set of $V$.

## Linear subsystems (Thm. 5.5, Table 1)

Quadratic storage function $V_i = (x_i - P_i\hat x_i)^\top\widehat M_i(x_i - P_i\hat x_i)$.
The conditions (Assumption 1 and (5.8), with $E = 0$) are listed on [R-0046](../theory/R-0046.md),
item 4. {func}`~ddma.methods.compositional.abstract_subsystem` solves the geometric conditions
($\hat A, Q$ from $AP = P\hat A - BQ$, Lemma 5.10; $\hat C_1 = C_1P$ from (5.8b); $\hat C_2$
from $H\hat C_2 = C_2P$, which is sufficient for Lemma 5.11 but stronger than it; $\hat D$
from $P\hat D = Z\hat W$, Lemma 5.13; Lemma 5.12 is not needed with $E = 0$; $\hat B$ free,
default $I$; (5.15) needs $B$ with full column rank) and
{func}`~ddma.methods.compositional.storage_function` checks everything and returns the constants
$a_i$ ($\alpha_i(r) = a_ir^2$), $c_i$ ($\eta_i(s) = c_is$) and $r_i$ ($\rho_i(s) = r_is^2$),
with $\tilde R_i$ from (5.15). The search for $\widehat M, K, Z, X$ (Table 1 step 1, an LMI
for fixed $\hat\kappa$) is left to the caller.

## Composition (Thm. 4.2)

{func}`~ddma.methods.compositional.compose` solves $WMH = \hat W\widehat{\mathcal M}$ (4.2) for the
abstract coupling, checks (4.1) by eigenvalues with $\mu = \mathbf 1$ or, failing that,
weights $\mu \ge 1$ from an SDP, and returns the network simulation function with
$c = \min_ic_i$, $\rho = \max_i\mu_ir_i$, and the output bound (ddma's explicit form,
[elementary], R-0046)

$$\|y(t) - \hat y(t)\| \le \sqrt{\max_i\tfrac{1}{\mu_ia_i}\,\max\!\big(V(0),
\tfrac{\rho}{c}\nu^2\big)}, \qquad \|\hat u\|_\infty \le \nu .$$

For a graph Laplacian $L$ and aggregation $P_i = \mathbf 1$, (4.2) holds exactly when the
groups form an *equitable partition* (source (6.3)); (4.1) with the Section 6 storage
functions is $-L - L^\top \preceq 0$, true for every undirected graph of any size: the
condition does not deteriorate as the network grows, unlike the small-gain conditions of
`rungger2018compositional` (Remark 6.1).

## Guarantee

{meth}`~ddma.methods.compositional.NetworkSimulationFunction.as_abstraction` returns a published
relation guarantee (R-0046) with assumptions: storage-function conditions (checked),
(4.1)-(4.2) (checked), the abstract controller keeps $\|\hat u\| \le \nu$ (not certified),
rounding (not certified); and an error-bound guarantee on the external outputs.

## In the comparison (`consensus_network_zamani`, task `reach_avoid`)

The entry is the network of Section 6 (nine integrators, complete graph, three groups of
three, one measured state per group) with ddma's reach-avoid variant of the paper's LTL
specification: from $T_1$ reach $T_2$ avoiding $O_1, \dots, O_5$, sampled every
$\tau = 0.05$ (ddma's choice; the paper gives no period). `ddma.compositional.aggregation.reach`
aggregates each group into one state (the paper's storage functions, checked), composes them,
and solves the reach-avoid game on a 49-cell-per-axis grid of the three-dimensional abstract
network, refining through the interface. Because the harness runs the sampled system, the
method uses ddma's sampled projection step (abstract state $\Pi x$ runs the sampled
abstract network exactly, deviation $x - P\Pi x$ bounded by $\beta\|e_0\|_2$; module
{mod}`ddma.methods.compositional_recipe`; R-0053, new, reviewed). Its identities are checked
in floating point only, so the run's guarantee is new, unproven and conditional (since method
version 2, finding F-94). Quick preset: all four initial states
won, 0 violations, 16 steps on average, 1.7 s. No other method applies: the grid methods of
the nine-dimensional state run out of cells (e.g. $80^9$), and the data-driven estimators find
no near pairs of data in nine dimensions; this is the point the source makes ("it would not
have been possible to synthesize a controller using SCOTS for the original 9-dimensional
system").

### Record of the harness method

`ddma.compositional.aggregation.reach` gives a family of two records: (1) the sampled abstract
network (output $Pz$, the kept input points) related to the entry's sampled network by an
approximate alternating simulation under the aggregation interface: a new step, R-0053 (new,
reviewed; statement and proof are not public yet); (2) the grid's feedback refinement of the sampled
abstract network on the tightened box (`reissig2017feedback`, Def. V.2, Thm. VIII.4). Both
steps use one record of the middle system (the abstract network on the grid's box; restricting
it there keeps the relation, an elementary step), so `ddma.core.compose` chains them by the rule
"alternating simulation, then feedback refinement" (R-0054, Theorem B, new, reviewed): no single
relation, a `ChainTransfer` of controllers for specifications of the outputs $Pz$
tightened by $\delta$. The run's reach-avoid controller stops at the target; the rule covers
controllers that stop since R-0057 (Theorem B', new, reviewed), with the same conclusion as
the run's own argument, which the run's guarantee still cites. The run first checks that the declared subsystems and
coupling are the entry: their network (`ddma.methods.compositional.network`, a core `Network`;
`interconnect` is its closed linear form), sampled with the entry's period, must give the
entry's sampled matrices. `ddma.benchmarks.consensus_network.network()` gives the entry as a
core `Network`. The source's
continuous-time simulation function (Thm. 4.2) is not what the run uses and is not the record.
The step needs the plant to be exactly $x^+ = A_d x + B_d u$ (no disturbance, no offset): the
method is not applicable otherwise.

## Reproduction (`reproductions/tcns2018_zamani.py`)

1. The storage functions of Section 6 pass Assumption 1 and (5.8); $\tilde R_i = \mathbf 1$
   from (5.15), $\rho = 0$, $\eta(s) = 2\lambda s$, $\alpha_i(r) = r^2$ (as printed, up to the
   sign misprint below).
2. $\widehat{\mathcal M} = [[-6, 3, 3], [3, -6, 3], [3, 3, -6]]$ from (4.2); (4.1) holds for
   complete graphs of 9, 90 and 900 nodes, while the small-gain quantity of Remark 6.1 tends
   to 1 (0.889, 0.989, 0.999 for $\lambda = 1$).
3. From $x(0) = P\hat x(0)$ the output error is 0 (bound and simulation at rounding level),
   as the paper states; from a mismatched start the decaying bound holds along the run.
4. Fig. 3: the paper's SCOTS controller and period are not printed. ddma solves the games
   $T_1 \to T_2$ and $T_2 \to T_1$ on a grid of the abstraction (abstract inputs
   $\{-14, 0, 14\}^3$) and alternates them: two laps, no obstacle hit by the output at the sampling instants (a finer
   re-simulation by the math review found none between them either; not certified), output
   error at rounding level.

## Known issues

From literature-errata 83-85: Thm. 4.2 states $\mu_i \ge 0$ but needs $\mu_i > 0$ (ddma
requires it); Section 6 prints $\eta(r) = -2\lambda r$ for $2\lambda r$; the proof of
Thm. 4.2 swaps the arguments in $\|h_{1i}(\hat x_i) - \hat h_{1i}(x_i)\|$, and the text calls
the closed-loop figure "Figure 6" while it is Figure 3. None affects the method.

## Complexity

Per subsystem one eigenvalue problem of size $n_i + \dim W_i$ (the LMI check); the
composition one eigenvalue problem of size $\sum_iq_{2i}$ (4.1) and one least-squares solve
(4.2) [derived]. The source states no complexity.

## Open

- The slope-restricted nonlinearity $E\varphi(Fx)$ (Sec. 5) and Thm. 5.8 (preserving
  controllable behaviours).
- Table 1 step 1: an LMI search for $\widehat M, K, Z, X$ per subsystem, and the joint search
  with (4.1) (Remark 5.4, ADMM).
- The small-gain version (`rungger2018compositional`) for a head-to-head on the same network.
- Discrete time (the stochastic and discrete-time follow-ups of the same authors), and a
  sampled-data version of the storage-function bound itself.
- Anas's bounded-derivative methods applied to the three-dimensional abstract network (a
  chain of two abstractions), to compare with the growth-bound grid used here.
- MATLAB parity.
