# Symbolic models of stable linear systems with disturbances (Pola and Tabuada 2009)

**Sources:** `pola2009symbolic` (SIAM J. Control Optim. 48(2), 2009; read in full as
arXiv:0707.4205), Def. 3.5, 5.1, Thm. 5.2, Sec. 6. Theory register
[R-0043](../theory/R-0043.md) (published; ddma's [elementary] steps are written out there).
**Code:** {mod}`ddma.methods.linear_symbolic`
({func}`~ddma.methods.linear_symbolic.build_linear_symbolic_model`,
{class}`~ddma.methods.linear_symbolic.LinearSymbolicModel`,
{func}`~ddma.methods.linear_symbolic.linear_safety_controller`,
{func}`~ddma.methods.linear_symbolic.one_step_controller`,
{func}`~ddma.methods.linear_symbolic.disturbance_box`); comparison method
`ddma.linear_symbolic.safety` (task `invariant_set`, model track); reproduction
`reproductions/sicon2009_pola.py`; tests `tests/test_linear_symbolic.py`.

Catalogue entry #20 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 3 (simulation functions and approximate bisimulation). It follows
[Pola, Girard and Tabuada 2008](pola2008approximately.md) (#19), which has no disturbances.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.linear_symbolic.reach`, `ddma.linear_symbolic.safety`, `ddma.linear_symbolic.safety.continuous`).

## Problem

A control system with a control input $u$ and a disturbance $w$. A controller must choose
$u$ before it knows $w$. Plain approximate bisimulation lets the symbolic model pick the
disturbance together with the control, so controllers designed on it need not work on the
real system (`pola2009symbolic` Example 3.4). Alternating approximate bisimulation
(Def. 3.5) keeps the two roles apart: the symbolic model has **control labels** and
**disturbance labels**.

## Assumption

Linear dynamics $\dot x = A x + B u + E w$ sampled with period $\tau$ (measurable $u$ and
$w$ on each period), or $x^+ = A x + B u + E w$, with $u \in U$, $w \in W$ boxes, and a
**contracting** one-period map: $c = \|S^{-1} M S\|_\infty < 1$ for $M = e^{A\tau}$ (or $A$)
and a positive scale $s$ (the source: $s = 1$, $A$ Hurwitz, $\tau$ large enough). The
source's nonlinear result (Thm. 4.7, $\delta$-GAS systems) uses labels that are sets of
reachable points and gives no construction; ddma implements the linear one, which needs only
the reachable sets of one period.

## Abstraction and relation

- states: the lattice $[\mathbb R^n]_{\eta_x}$ (in $z = S^{-1}x$) inside a box domain;
- control labels: lattice points ($\eta_u$) near the set $\mathcal R_A$ the control reaches
  from $0$ in one period, each with the concrete input sequence (``pieces`` constant pieces)
  that reaches it within $\eta_u / 2$;
- disturbance labels: lattice points ($\eta_w$) near an outer box of the set
  $\mathcal R_B$ the disturbance reaches from $0$;
- transitions: $q \xrightarrow{a, b} p$ for every lattice point $p$ within $\eta_x / 2$ of
  $M q + a + b$ (5.3) (superposition).

The relation $\{(q, x) : \|S^{-1}x - q\|_\infty \le \varepsilon\}$ holds when

$$c\,\varepsilon + \frac{\eta_u + \eta_w}{2} + \frac{\eta_x}{2} < \varepsilon \qquad \text{((5.5) with } \mu = \eta_u = \eta_w\text{)}$$

In ddma: relation kind `alternating_simulation`, symbolic model on the left (the
disturbance labels folded into the nondeterminism), output match
{class}`~ddma.core.Distance` with `norm="inf"` in $z$, precision $\varepsilon$, one-sided.
What transfers: controllers from the symbolic model to the concrete system. The disturbance
size does not enter (5.5): it only decides how many disturbance labels there are.

## Main results (R-0043)

- (Thm. 5.2.) With label sets within Hausdorff distance $\mu/2$ of the reachable sets and
  (5.5), the relation is an alternating $\varepsilon$-approximate bisimulation.
- ddma keeps condition (iii) of Def. 3.5 (the half that transfers controllers) for its
  sub-model: inner control labels, outer disturbance labels, two spacings, a bounded domain,
  a weighted norm and discrete time are [elementary] steps written out on the R-0043 page.
- Safety: the maximal safety controller on the lattice points whose relation ball lies in the
  safe set, refined statically, keeps the concrete system safe from every related state
  [elementary]. One-step targets (the source's Sec. 6 problem):
  {func}`~ddma.methods.linear_symbolic.one_step_controller`.

## Guarantee

`published` for the relation in continuous time with $s = 1$ (the source's setting).
Discrete time, a scale $s \ne 1$, and every controller: `new_unproven` (R-0043 page lists
the steps). The matrix exponential, the LPs and the rounding of the checks are not certified.
Static refinement of reach-avoid or temporal-logic controllers: no published theorem fits
this relation (labels not matched; see [girard2012controller](girard2012controller.md),
"Where it does not apply"); these goals get controllers with memory instead (next section).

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

The relation's witness is the box $\|S^{-1}x - q\|_\infty \le \varepsilon$ and its interface answers control label $a$ by the input that reaches its nearest point, `inputs[a, 0]` (ddma's choice, F-67; with several input pieces there is no interface). The successor that the memory moves to is chosen among the disturbance labels' candidates. Comparison method `ddma.linear_symbolic.reach` (task `reach_avoid`; no shipped reach-avoid entry is a stable discrete-time linear system with at most 4 states yet, so only a test entry runs it).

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

One LP per candidate control label; one successor box per state and control label (the
disturbance labels fold into one box when $\eta_w \le \eta_x$); the safety fixed point counts
boxes by prefix sums. The lattice grows like $(\text{width} / \eta_x)^n$ and
$\eta_x < (1 - c)\varepsilon$ (with $\eta_u = \eta_w = \eta_x/2$): slow contraction makes the model large.

## Comparison (harness)

`ddma.linear_symbolic.safety` runs on linear safety entries in discrete time with a
disturbance box, at most 4 states, where $|A|$ has spectral radius below 1 (the Perron
vector of $|A|$ gives the scale; $c = \rho(|A|)$). Today only `thermal_two_zone` qualifies
($c = 0.893$; the plain infinity norm gives 1.1, so the source's norm would not apply).
There (quick budget, about $80^2$ lattice points) it certifies **98.2 %** of the safe set
with no violations and a disturbance margin of 2, against 87.2 % (margin 3) for
[the incremental-stability lattice](pola2008approximately.md), 100 % (margin 1.25) for
`ddma.jacobian_image.safety` and 99.5 % (margin 1.5) for `ddma.symbolic.bounded_derivatives`.
The disturbance costs it only quantisation ($\eta_w$), where the method of #19 pays
$d / (\underline\alpha(1 - c))$ in precision.

**Continuous time (the source's setting; batch H3, 2026-12-18).**
`ddma.linear_symbolic.safety.continuous` reads the entry's continuous-time $A$, $B$, $E$
before the harness samples it and builds the model of Def. 5.1 with $M = e^{A\tau}$, the
plain infinity norm ($s = 1$) and control labels from the input held over the period, so
the relation's status is `published` (Thm. 5.2); the safety controller still rests on
ddma's [elementary] refinement step, so the run is `new_unproven`. It applies when
$\|e^{A\tau}\|_\infty < 1$. Its entry is the source's own DC motor (Sec. 6, eq. (6.1)),
new entry `dc_motor_pola`: $\tau = 5$, $X = [0, 0.6]^2$, $U = [0.3, 0.7]$, load torque in
$[-0.02, 0.02]$, sampled exactly (zero-order hold, matrix exponential). The source's problem
(6.2), $x_2(5) \ge 0.1$ after one period, has no solution (reproduction item 4), so the
entry asks to keep $x \in [0, 0.6] \times [0.05, 0.6]$ at every sampling instant
(threshold and horizon are ddma's choices). Quick budget:

| method | certified share of the safe set | status |
|---|---|---|
| `ddma.linear_symbolic.safety.continuous` ($\|e^{5A}\|_\infty = 0.132$, $\varepsilon = 0.0086$) | 96.6 % | relation published |
| `ddma.linear_symbolic.safety` (sampled, Perron scale $(0.006, 1)$) | 0 % | new_unproven |
| `ddma.multilayer.lazy_safety` (Hsu et al., 3 layers) | 100 % | published |
| `ddma.jacobian_image.safety`, `ddma.symbolic.bounded_derivatives` (Anas Makdesi's bounded-derivative abstractions), `ddma.embedding.*`, `ddma.mixed_monotone.sign_stable` | 98.2 % | published / new_unproven |
| `ddma.pwa_control.safety`, `ddma.incremental_stability.safety`, `ddma.symbolic.monotone` | 0 % | |

No violations. The sampled version loses because the Perron vector of $|e^{5A}|$ squeezes
the current axis to a scale of 0.006, so its lattice is coarse in the current. With the
threshold raised to 0.065 (near the largest $x_2(5)$ of 0.0657 against the worst load) every
20-cell grid method certifies 0 % while the continuous-time lattice keeps 96.5 % and the
multi-layered one 99.8 %.

## Known issues (literature errata 73-76)

The example of Sec. 6 (DC motor) does not follow from its printed data
(`reproductions/sicon2009_pola.py`):

- **The disturbance-rejection problem (6.2) has no solution** for the printed system: from
  $x = 0$ with $v = -0.02$ throughout, the largest $x_2(5)$ over all inputs is $0.0657 < 0.1$.
  The printed controller (6.5) therefore cannot work on (6.1) (MAJOR for the example).
- The reachable sets (6.3) are not those of (6.1): $\mathcal R_A$ of (6.1) has
  $x_2 \in [0.067, 0.156]$, (6.3) $[0.232, 0.568]$; the "outer approximation" of
  $\mathcal R_B$ ($|x_2| \le 0.0862$) is smaller than the set itself ($0.0901$). Table 1 agrees
  with (5.3) and the printed labels in 84 of 108 entries.
- $\eta$ and $\mu$ are swapped: the text says $\mu = 0.3$, $\eta = 0.15$, the lattice
  $q_3 = (0, 2\eta)$ of $X = [0, 0.6]^2$ and Fig. 3 use $\eta = 0.3$ (both satisfy (5.5)); the
  labels $a_2 = (0.075, 0.45)$ lie on neither lattice.
- "$X^* = \mathcal B_{0.5}(q_3) \cup \mathcal B_{0.5}(q_6) \cup \mathcal B_{0.5}(q_9)$" is
  false (the union is larger); only $x_2 \ge 0.1$ follows from being related to these states,
  not $x \in X^*$. Minor: the matrix-norm formula has its indices swapped.

The theorem is not affected. With ddma's construction from (6.1) and finer lattices
($\eta_x = 0.01$, $\eta_u = \eta_w = 0.002$, $\varepsilon = 0.0081$) the problem
$x_2(5) \ge 0.05$ is certified on all of $X$, and $x_2(5) \ge 0.1$ on 52 % of $X$ (exact
simulation with piecewise-constant disturbances: smallest $x_2(5)$ 0.079 and 0.133).

## Reproduction

`reproductions/sicon2009_pola.py` (quick tier): (5.5) for both readings
($\|e^{5A}\| = 0.1317$), the reachable sets of (6.1) against (6.3), Table 1 against (5.3), the
controller (6.5) from the printed Table 1 (reproduced), the infeasibility of (6.2), and ddma's
models above.

## Open

- Other goals: done with controllers that track the lattice point (R-0058, new, reviewed; guarantee `new_unproven`); a static refinement for them remains open (F-83). A shared reach-avoid
  benchmark on which this method applies.
- The nonlinear construction (Thm. 4.7, $\delta$-GAS with disturbances): labels need
  reachable-set approximations of nonlinear systems; a constructive route would combine
  #19's certificate with growth bounds or reach tools.
- Two-sided (bisimulation) use: exact Hausdorff label sets for the negative transfer.
- General (non-diagonal) or polyhedral norms; MATLAB
  parity.
