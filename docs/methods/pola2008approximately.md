# Symbolic models of incrementally stable nonlinear systems (Pola, Girard and Tabuada 2008)

**Sources:** `pola2008approximately` (Automatica 44(10), 2008; read as arXiv:0706.0246
through a text reader, paraphrase risk) and its textbook form `tabuada2009verification`
Sec. 10.3, 11.4 and 11.6 (Def. 10.7, 11.11, 11.13, Thm. 10.8, 11.12, 11.14, 11.26; read in
full from the PDF). Theory register [R-0042](../theory/R-0042.md) (published; ddma's
[elementary] steps are written out there).
**Code:** {mod}`ddma.methods.incremental_stability`
({func}`~ddma.methods.incremental_stability.incremental_certificate`,
{class}`~ddma.methods.incremental_stability.IncrementalCertificate`,
{func}`~ddma.methods.incremental_stability.build_symbolic_model`,
{class}`~ddma.methods.incremental_stability.SymbolicModel`,
{func}`~ddma.methods.incremental_stability.safety_controller`); comparison method
`ddma.incremental_stability.safety` (task `invariant_set`, model track); reproduction
`reproductions/automatica2008_pola.py`; tests `tests/test_incremental_stability.py`.

Catalogue entry #19 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 3 (simulation functions and approximate bisimulation), the first nonlinear one.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.incremental_stability.reach`, `ddma.incremental_stability.safety`).

## Problem

A control system $\dot x = f(x, u)$ sampled with period $\tau$ and inputs held constant over
each period, or a discrete-time system $x^+ = F(x, u) + w$. Build a **finite** system on a
lattice of the state space that is approximately (bi)similar to it, synthesise a controller
on the finite system and refine it to the concrete one.

## Assumption: incremental stability

The system forgets differences of initial states: $\delta$-GAS / $\delta$-ISS
(`tabuada2009verification` Def. 11.22-11.24, after Angeli 2002). ddma uses a quadratic
incremental Lyapunov function $V(x, x') = \|x - x'\|_P$ with
$\underline\alpha\|e\| \le \|e\|_P \le \overline\alpha\|e\|$, $\gamma = \overline\alpha$.
The distance $\|\cdot\|$ on states and inputs is the **maximum norm** by default, as in
`pola2008approximately` (option `distance="inf"`): $\underline\alpha = \min_i (P^{-1})_{ii}^{-1/2}$,
$\overline\alpha$ the largest $\|v\|_P$ over the vertices of the unit cube, input gain the largest
$\|P^{1/2}J_{u,v}e\|_2$ over the cube's vertices $e$ [elementary, R-0042]. The book's Euclidean
form (`distance="2"`, `tabuada2009verification` Ch. 10-11) has
$\underline\alpha = \sqrt{\lambda_{\min}(P)}$, $\overline\alpha = \sqrt{\lambda_{\max}(P)}$. Certified from **Jacobian bounds** $J_x \in [\underline J_x, \overline J_x]$,
$J_u \in [\underline J_u, \overline J_u]$: the same knowledge as Anas Makdesi's
bounded-derivative methods (thesis Ch. 3), used differently. The bounded-derivative methods
bound the image of every cell; here the bounds must certify a **contraction** in one metric.

- discrete time: $c = \max_v \|P^{1/2} J_v P^{-1/2}\|_2 < 1$ over the vertices $J_v$,
  input gain $s = \max_v \|P^{1/2} J_{u,v}\|_2$;
- continuous time: $\lambda = -\max_v \lambda_{\max}\big(\tfrac12 P^{-1/2}(J_v^\top P + P J_v)P^{-1/2}\big) > 0$,
  input gain $\sigma = \max_v \|P^{1/2} J_{u,v}\|_2$.

$P$ is found by semidefinite programming (CVXPY, optional extra `ddma[sdp]`): bisection on the
rate, then the best condition number at a few rates; whatever produces $P$, the rate and the
gain are recomputed by eigenvalues at every vertex.

## Abstraction and relation

Lattice $[\mathbb R^n]_\eta$ (spacing $2\eta$ in the maximum norm, `pola2008approximately` (4.3);
$2\eta/\sqrt n$ in the Euclidean norm; every point within $\eta$ of it) inside
a box domain; a lattice point $q$ with input $u$ moves to the lattice point nearest to
$F(q, u)$ (plus the disturbance centre), or leaves the domain (`pola2008approximately`
(4.4); a sub-system of `tabuada2009verification` Def. 11.11/11.13). The relation is
$R_\varepsilon = \{(q, x) : \|x - q\|_P \le \underline\alpha\varepsilon\}$: an
$\varepsilon$-approximate alternating simulation from the symbolic model to the concrete
system (same input on both sides), and an approximate bisimulation when the inputs are an
$\omega$-lattice and there is no disturbance. In ddma: relation kind
`alternating_simulation`, abstract on the left, output match
{class}`~ddma.core.Distance` with `norm="inf"` (or `"2"`), precision $\varepsilon$. What transfers:
controllers from the symbolic model to the concrete system.

## Main results (R-0042)

- (Thm. 11.26, (11.30)/(11.32); Thm. 11.12, 11.14 for affine systems.) The relation holds
  when
  $\eta \le \min\{\gamma^{-1}(\underline\alpha\varepsilon(1 - e^{-\lambda\tau}) - \tfrac{\sigma}{\lambda}\omega),\ \overline\alpha^{-1}\underline\alpha\varepsilon\}$.
- Discrete-time analogue with disturbance [elementary]: $e^{-\lambda\tau} \to c$,
  $\frac{\sigma}{\lambda}\omega \to s\omega$, plus $d = \max_w \|w - w_c\|_P$.
- Safety: the maximal safety controller on the lattice points whose $\varepsilon$-ball lies in
  the safe set, refined statically through $R_\varepsilon$, keeps the concrete system safe
  from every state related to a winning point [elementary].

## Guarantee

`published` only in the source's setting: continuous time, Jacobian bounds on all of
$\mathbb R^n$ with one vertex (an affine system, Thm. 11.12/11.14 literally), no disturbance,
flow error certified (e.g. the exact matrix exponential), Euclidean norm, for the relation (the maximum-norm constants are ddma's elementary step). Otherwise `new_unproven` with the
[elementary] steps of R-0042 (vertex certificate, discrete-time analogue, disturbance term,
bounds on a box). In continuous time with bounds on a box only, that the related
trajectories stay in the box over each period is an **uncertified** assumption, and so is the
numerical flow error $\rho$ unless certified. The safety controller is always `new_unproven`
(static refinement, ddma's step; the book refines by feedback composition, Sec. 11.3).
Girard 2012 Thm. 3.6 and 4.4 give static safety and reach-avoid refinements, but only for
relations that match labels (the same input on both sides, its Def. 2.3); the relation here
(PGT08 Def. 3.2, Tabuada 2009 Thm. 11.12-11.26) lets the real input differ from the model's,
so they do not apply as stated (its Remark 2.4 claims an easy extension without proof). Reach-avoid
and temporal-logic goals get controllers with memory instead (next section;
[girard2012controller](girard2012controller.md)).

## Reach and temporal-logic goals: controllers that track the lattice point

Every goal that ddma solves on a finite model (safety, reach-avoid, generalized Büchi, any
deterministic automaton through the product game) has a concrete controller here, made by
{func}`ddma.core.tracking_controller`. It keeps a lattice point related to the measured
state as memory (with the abstract controller's own memory), applies the input that answers
the abstract controller's input there, and after each step moves the memory to a successor
of that point that is related to the new state; one exists while the relation holds
(the "feedback composition" of Tabuada 2009, Def. 11.9 and Prop. 11.10, which runs a copy of
the abstraction; for one step with maximal runs, Calbert, Girard and Jungers 2026, Cor. 3.20,
HTML numbering). The goal's sets are put on the lattice points through the relation's balls
({func}`ddma.core.label_balls`: a point is inside a set only if its whole ball is, outside
only if its ball misses it). The transfer with memory and stopping (reach-avoid stops at the
target) is register result R-0057, Theorem 1; for automaton goals, whose memory reads the
letter of the concrete state, R-0058 (new, unproven): status `new_unproven`, and the
guarantee depends on the relation's. A static refinement (re-choosing any related point at
each step, without memory) is not covered for these goals.

The relation's witness is the ball $\|x - q\|_P \le \underline\alpha\varepsilon$ and its interface answers model input $p$ by `inputs[p]` (both on `SymbolicModel.relation()`, F-67). Comparison method `ddma.incremental_stability.reach` (task `reach_avoid`; no shipped reach-avoid entry is incrementally stable with at most 4 states yet, so only a test entry runs it).

```python
import numpy as np
from ddma import reach_avoid
from ddma.core import Box, label_balls, tracking_controller

lab = label_balls(model.relation().witness, {"t": target, "x": X})
ctrl = reach_avoid(model, lab.mask("t"), ~lab.mask("x"))
tr = tracking_controller(model, ctrl)
states, inputs, memories = tr.closed_loop(x0, simulator, 100)
```

## Complexity

Certificate: about 38 SDPs with $2^k$ LMIs of size $2n$ ($k$ uncertain Jacobian entries;
ddma caps $2^k$ at 4096). Model: one step per lattice point and input. Synthesis: greatest
fixed point over the finite model. The lattice grows like $(\text{width} / 2\eta)^n$ (maximum
norm; $(\text{width}\sqrt n / 2\eta)^n$ Euclidean)
and $\eta$ shrinks like $(1 - c)\varepsilon / \kappa(P)$: slow contraction or a badly
conditioned metric make the model large.

## Comparison (harness)

`ddma.incremental_stability.safety` runs on every safety entry with Jacobian and disturbance
bounds, at most 4 states, where the bounds admit a contracting quadratic metric. Today only
`thermal_two_zone` qualifies (`bas7_control` is contracting but 7-dimensional; Lorenz,
Lotka-Volterra, the ACC and the scalar maps are not contracting). There (quick budget, 80
lattice points per axis, 25 inputs, maximum norm) it certifies 87.2 % of the safe set (metric chosen among the SDP candidates by coverage of a design grid) with no violations and
a disturbance margin of 3, against 100 % (margin 1.25) for `ddma.jacobian_image.safety` and
99.5 % (margin 1.5) for `ddma.symbolic.bounded_derivatives`. The certified set is shrunk by
$\varepsilon \ge d / (\underline\alpha(1 - c))$: the disturbance term caps how close to the
boundary the method can certify, while the box methods use the disturbance only once per
step.

## Known issues (literature errata 71, 72)

- `pola2008approximately` Sec. 6 (pendulum): $\beta(r, s) = 6.17 e^{-2.08 s} r$ uses
  $\alpha_1$ where the comparison lemma needs $\alpha_2$ ($2.08 = a / (4\alpha_1)$; with (6.2) as quoted the rate that follows is
  $a / (4\alpha_2) = 0.055$; in any case no valid rate exceeds 0.347). The linearisation at the origin has the eigenvalue
  $-0.35$, so no metric gives 2.08; a simulation gives $\|e(2)\| / \|e(0)\| = 0.56 > 0.096$.
  With a valid $\beta$ the stated parameters ($\varepsilon = 0.25$, $\tau = 2$, $\eta = 0.4$)
  do not satisfy (6.3); ddma's certificate on $X$ allows $\eta = 0.054$ for $\varepsilon = 0.25$.
  MAJOR for the example, the theorems are not affected.
- `tabuada2009verification` (11.30) prints $1 - e^{\lambda\tau}$; the proof and (11.6), (11.9)
  have $1 - e^{-\lambda\tau}$ (misprint, minor). The proof's first line also writes $=$ where
  the triangle inequality gives $\le$.

## Reproduction

`reproductions/automatica2008_pola.py`: book Ex. 10.9 ($\eta \le 0.08027$ reproduced; ddma's
rate for $P = I$ is 3.757 > 7/2, $\eta \le 0.0856$; a published symbolic model with the exact
flow), Ex. 11.15 ($\eta < 0.0165$, book "0.017"), the paper's pendulum constants
($\alpha_1 = 0.486$, $\alpha_2 = 18.51$, $a = 4.04$, $b = 8$, 6.17) and the erratum above.

## Open

- Other goals: done with controllers that track the lattice point (R-0058, new, reviewed; guarantee `new_unproven`); a static (memoryless) refinement for reach and temporal-logic goals
  remains open (F-83). A shared reach-avoid benchmark on which this method applies.
- Continuous-time entries in the harness (pendulum as a benchmark), $\delta$-ISS with
  disturbances in continuous time (Pola-Tabuada 2009, catalogue #20), switched systems (#21),
  without stability (Zamani et al. 2012, #22, close to the growth-bound methods).
- Non-quadratic or state-dependent metrics (contraction metrics, SOS); a cheaper certificate
  for many uncertain Jacobian entries (the vertex count limits the 10-state chain).
- A full core `Abstraction` record for the lattice model; MATLAB parity.

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): Sec. 6, the pendulum's 25-state symbolic model (Fig. 1) and the controller for $P_1P_1P_2P_1P_1$ (Fig. 2): the stated parameters do not satisfy (6.3) with a valid $\beta$ (erratum above), so only the constants are regenerated. Unblock: build the model and controller with the printed parameters, marked uncertified, and with parameters that satisfy (6.3).
