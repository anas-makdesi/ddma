# Symbolic models of incrementally stable switched systems (Girard, Pola and Tabuada 2010)

**Sources:** `girard2010approximately` (IEEE TAC 55(1), 2010; read in full as
arXiv:0807.5022), Def. 2.3, 2.6, 3.2, Thm. 2.7, 2.8, 4.1, 4.2, Sec. 5. Theory register
[R-0044](../theory/R-0044.md) (published; ddma's [elementary] steps are written out there).
**Code:** {mod}`ddma.methods.switched_symbolic`
({func}`~ddma.methods.switched_symbolic.switched_certificate`,
{func}`~ddma.methods.switched_symbolic.affine_flow`,
{func}`~ddma.methods.switched_symbolic.build_switched_model`,
{func}`~ddma.methods.switched_symbolic.switched_safety_controller`); comparison method
`ddma.switched_symbolic.safety` (task `invariant_set`, model track) and
`ddma.switched_symbolic.reach` (task `reach_avoid`); reproductions
`reproductions/tac2010_girard.py`, `reproductions/automatica2012_girard.py`
([Girard 2012](girard2012controller.md)); tests `tests/test_switched_symbolic.py`; benchmark
`dcdc_boost`.

Catalogue entry #21 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 3 (simulation functions and approximate bisimulation). It carries
[Pola, Girard and Tabuada 2008](pola2008approximately.md) (#19) from control inputs to
switching between modes.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.switched_symbolic.reach`, `ddma.switched_symbolic.safety`, `ddma.switched_symbolic.safety.continuous`).

## Problem

A switched system $\dot x = f_p(x)$ whose mode $p \in \{1, \dots, m\}$ a controller chooses
at the sampling instants (period $\tau$). A finite model with the modes as labels should be
close enough to the real system that controllers designed on it work on the real one.

## Assumption

Every mode is incrementally stable (two trajectories of the same mode approach each other),
shown by one of:

- a **common** incremental Lyapunov function $V$ for all modes (then every switching signal is
  allowed); or
- one function $V_p$ **per mode**, with $V_p \le \mu V_{p'}$, and a **dwell time**
  $\tau_d = N\tau > \log\mu / \kappa$ (switching only after $N$ periods in a mode).

ddma uses quadratic functions $V_p(x, y) = \|x - y\|_{P_p}$, found by SDP from each mode's
Jacobian (a matrix for an affine mode, interval bounds otherwise) or given.

## Abstraction and relation

- states: lattice points $q$ of a box (spacing $2\eta/\sqrt n$); with multiple functions, the
  state also holds the mode $p$ and the periods $i < N$ since the last switch;
- transitions: $q \xrightarrow{p} q'$ with $q'$ the lattice point nearest to the successor of
  $q$ under mode $p$ (dropped if it leaves the box).

Relation: $V(x, q) \le \underline\alpha\varepsilon$ (common), or
$V_p(x, q) \le \delta_i$ at counter $i$ (multiple; $\delta_i$ shrinks from
$\underline\alpha\varepsilon$ so that after $N$ periods the switch to another metric, which
can cost the factor $\mu$, fits). It holds when $\eta$ satisfies (4.1) or (4.3); for a
common function this is the same condition as #19's (11.30). In ddma: relation kind
`alternating_simulation`, symbolic model on the left, modes as shared labels, Euclidean
{class}`~ddma.core.Distance`, precision $\varepsilon$; two-sided (the source's
bisimulation) when no transition leaves the box.

## Main results (R-0044)

- (Thm. 4.1, 4.2.) Under the conditions above, the sampled system and the lattice model are
  $\varepsilon$-approximately bisimilar.
- Safety: the maximal safety controller on the lattice points whose $\varepsilon$-ball lies in
  the safe box (and misses the avoid boxes), refined statically, keeps the concrete system
  safe from every related state (`girard2012controller` Thm. 3.6, see
  [its page](girard2012controller.md)). With a dwell time, the controller tracks the mode and
  the counter and keeps the current mode when allowed (the source's lazy strategy).
- Reach-avoid: the time-optimal controller of the model for the contracted specification,
  refined through the related state with the fewest steps to the target, reaches the target
  within that many steps without leaving the safe set (`girard2012controller` Thm. 4.4;
  {func}`~ddma.methods.switched_symbolic.switched_reach_controller`).

## Guarantee

`published` for the relation in the source's setting (continuous time, affine modes, bounds
on all of $\mathbb R^n$, flow error declared certified, e.g. the exact affine flow of
{func}`~ddma.methods.switched_symbolic.affine_flow`), and then also for the safety and
reach-avoid controllers (`girard2012controller` Thm. 3.6, 4.4; until 2026-12-11 the
controllers were all `new_unproven`). Discrete time and interval Jacobian bounds:
`new_unproven` (R-0044 page lists the steps). The matrix exponential, the
SDP and the rounding of the checks are not certified.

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

The relation's witness is $V(x, q) \le \underline\alpha\varepsilon$ (common function) or $V_p(x, q) \le \delta_i$ for the state $(q, p, i)$ (dwell counter); the interface answers mode $p$ by `inputs[p]`, and with a dwell counter the state $(q, p, i)$ flows with its own mode $p$ whatever next mode the abstract input picks (`StateInputPoints`, F-67). So automaton goals with *input* propositions ("mode 1 is applied") are refused there: the applied mode is not named by the abstract input, and R-0058 needs exact input labels; state the mode as a property of the state instead (review of R-0058, 2026-12-13). With a common function, safety and reach-avoid also have the published static controllers of Girard 2012 above; the tracking controller adds generalized Büchi and automaton goals. With a dwell counter every controller stays `new_unproven` (next-mode labels, F-82). The norm is the source's: Euclidean (GPT10 Sec. 1, "its Euclidean norm"; checked 2026-12-13).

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

One flow evaluation per lattice point and mode; the safety fixed point is linear in the
number of symbolic states per round (points times modes times $N$ with a dwell time). The
lattice grows like $(\text{width}/\eta)^n$ and $\eta \approx (1 - e^{-\kappa\tau})\varepsilon$
for a well-conditioned metric: weakly stable modes make the model large (the boost converter
needs $\eta = \varepsilon/145$).

## Comparison (harness)

`ddma.switched_symbolic.safety` runs on switched safety entries with affine modes (tags
`switched` and `linear`, modes as a finite input set), at most 4 states. It reads each mode's
step map from the sampled entry, read as a core switched system (exact for affine maps,
checked on random points), finds a
common metric by SDP, and uses $\varepsilon$ = one fifth of the narrowest side of the safe
set. Today only `dcdc_boost` qualifies (sampled with period 0.5): contraction factor 0.9929,
$\varepsilon = 0.02$, about $10^6$ lattice points; it certifies **33.9 %** of the safe set
$[1.3, 1.7] \times [5.7, 5.8]$ with no violations. The entry has
Jacobian bounds derived from its affine modes, and the model-track box methods use the two
modes as their inputs: on the quick grid (20 x 20 cells) they win no cell (weak contraction,
factor 0.993 per period); `ddma.jacobian_image.safety` (Anas Makdesi's bounded-derivative
abstraction with the map known) certifies 32.1 % with 200 cells per axis (40000 cells),
against 33.9 % here with about $10^6$ lattice points.

**Continuous time with the exact flow (the source's setting; batch H3, 2026-12-18).**
`ddma.switched_symbolic.safety.continuous` reads $(A_p, b_p)$ of each mode from the entry's
continuous-time vector field before the harness samples it
({func}`~ddma.methods.switched_symbolic.affine_modes` now reads vector fields too), finds a
common metric by SDP for the continuous-time decay rate, and builds the lattice with the
exact affine flow ({func}`~ddma.methods.switched_symbolic.affine_flow`, declared exact as in
the reproduction). Relation and safety controller are then `published` (Thm. 4.1;
`girard2012controller` Thm. 3.6). On `dcdc_boost`: decay rate 0.014215 (factor 0.99292 per
period), $\varepsilon = 0.02$, about $1.06 \times 10^6$ lattice points, **33.9 %** of the
safe set (the discrete-time analogue: 33.9 %, `new_unproven`), no violations. The harness
checks the closed loop on its own sampled entry (Runge-Kutta, 10 steps per period), not on
the exact flow the model uses.

The entry becomes a switched system by `SwitchedSystem.from_inputs`: mode $m$ is the entry
with its $m$-th input value held. The library functions `mode_flows` and `affine_modes` take
any `SwitchedSystem` whose controller chooses the mode, and `as_abstraction` takes one as the
concrete side, with the mode numbers as inputs.

## Known issues (literature errata 77-78)

The theorems and the examples' results are not affected (`reproductions/tac2010_girard.py`):

- Sec. 5.1: $\lambda_{\min}(M) = 0.99996$, so $\underline\alpha(s) = 0.99998 s$, not $s$, and
  (4.1) gives $\eta \le \varepsilon/145.17$ (the printed constants alone give 145.18), slightly
  below the printed rule $\varepsilon/145$. The two pairs used ($\eta = 1/(40\sqrt 2)$,
  $\varepsilon = 2.6$; $\eta = 1/(4000\sqrt 2)$, $\varepsilon = 0.026$) satisfy (4.1). The decay
  rates of the printed $M$ are 0.014215 and 0.014001 (printed 0.014).
- Misprints: the proof of Thm. 4.2 (third case) cites (2.8) where it uses (2.5); Sec. 4 (end)
  writes $[\mathbb R^n]_\mu$ for $[\mathbb R^n]_\eta$.

Sec. 5.2 checks out: $\mu = \sqrt 2$, dwell bound $1.39 < 2$, and (4.3) gives
$\eta \le \varepsilon/47.08$, which the printed $\varepsilon/48$ respects. (An earlier reading
through a text extraction that drops square roots suggested misprints there; the PDF prints
the square roots.)

## Reproduction

`reproductions/tac2010_girard.py` (quick tier, about 5 s):

- Sec. 5.1: the constants above; the models have **85** and **642001** states (printed
  642001); the maximal controller that keeps the symbolic state in $I'$ (concrete state in
  $I' + \varepsilon$, as in the source) wins 26 of 85 and 260940 of 642001 points; a lazy
  closed loop of the exact flow stays in $I' + \varepsilon$ for 400 periods (Fig. 4 right).
  With the $\varepsilon$-ball inside $I'$ itself nothing wins at these precisions.
- Sec. 5.2: $\kappa_p = 0.25$, $\mu = \sqrt 2$, $N = 4$; the model has 962001 lattice points and
  **7696008** symbolic states (printed 7696008); the controller for $I'$ wins 4385754 states
  when lattice points must lie farther than $\varepsilon$ from $U' - \varepsilon$ (ddma's rule,
  safe for $U' - \varepsilon$; the source's rule $q \notin U'$ gives 4337594, independent review); a lazy closed loop with switching keeps the dwell time (shortest run 4
  periods) and stays in $I' + \varepsilon$ outside $U' - \varepsilon$ for 200 periods.

The figures' controller maps are not compared cell by cell (only shown as pictures).

## Open

- Temporal-logic goals: done with controllers that track the lattice point (R-0058, new, reviewed;
  guarantee `new_unproven`); no published static refinement of such controllers was found
  (safety and reach-avoid are refined statically, `girard2012controller`).
- Nonlinear modes in the harness (needs per-mode Jacobian knowledge); state-dependent or SOS
  metrics.
- The source's conclusion: the dwell time as part of the specification instead of the model
  state (smaller models), and controllers with simpler switching regions.
- MATLAB parity.
- Benchmarks: SCOTS and Dionysos use the boost converter with the safe set
  $[1.15, 1.55] \times [5.45, 5.85]$ (`dcdc_boost` notes).

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the controller maps of the Sec. 5 figures, cell by cell (model sizes and winning counts are reproduced).
