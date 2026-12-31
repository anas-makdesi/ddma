# Multi-layered and lazy abstraction-based controller synthesis (Hsu, Majumdar, Mallik and Schmuck 2018)

**Sources:** `hsu2018lazy` ("Lazy abstraction-based controller synthesis",
arXiv:1804.02722v2 (2019), read in full as its LaTeX source on 2026-12-09; its Thms. 1 and 3 cite the authors' CDC 2018 paper "Lazy abstraction-based control for safety specifications" for the proofs, not read), Secs. 2-4, Algs. 1-4,
eqs. (6)-(18), Thms. 1-4; `hsu2018multilayered` (HSCC 2018; the eager multi-layered
algorithm and its soundness, Cor. 1; cited, not read). Example parameters the paper does
not print come from the authors' tool MASCOT (`hsu2018mascot`). Each layer is a
growth-bound abstraction of [Reissig et al. 2017](reissig2017.md). Theory register
[R-0047](../theory/R-0047.md). **Code:** {mod}`ddma.methods.multilayer`
({class}`~ddma.methods.multilayer.MultiLayerAbstraction`,
{func}`~ddma.methods.multilayer.multilayer_safety`, {func}`~ddma.methods.multilayer.multilayer_reach_avoid`,
{class}`~ddma.methods.multilayer.MultiLayerController`), on the layer hierarchy
{class}`ddma.core.PartitionHierarchy`; comparison methods `ddma.multilayer.lazy_reach`
(task `reach_avoid`, model track) and `ddma.multilayer.lazy_safety` (task `invariant_set`); reproduction `reproductions/hscc2018_hsu.py`; tests
`tests/test_multilayer.py` and `tests/test_lazy_vs_finite_contract.py` (with one layer the
controllers equal the shared finite contract's fixed points, {mod}`ddma.core.finite_model.finite`; with
several layers the domain contains them, and LazyReach and EagerReach agree layer by layer).

Catalogue entry #26 of the abstraction-methods plan, wave 4 (partitions and resolution).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.multilayer.lazy_reach`, `ddma.multilayer.lazy_safety`).

## Problem

A uniform grid fine enough to win a control task near obstacles is far finer than needed
elsewhere, and the abstraction cost is paid everywhere. Use coarse cells and long sampling
times where they suffice and fine ones only where needed, without losing any state that
the finest grid alone would win.

## Layers

For $l = 1, \dots, L$: cell size $\eta_l = 2^{l-1}\underline\eta$, sampling time
$\tau_l = 2^{l-1}\underline\tau$; $\hat S_l$ is the growth-bound abstraction of the system
sampled with $\tau_l$ on the $\eta_l$-grid of the box $Y$ (whole number of coarsest cells),
related to the sampled system by the feedback refinement relation "x in the cell"
(`reissig2017feedback`, Thm. VIII.4). Between layers: $\hat R_{ll'}$ (cells that meet, eq. (6)),
$\Gamma_{ll'}$ (under-approximation, eq. (13)) and $\bar\Gamma_{ll'}$ (over-approximation,
eq. (18)); ddma's {meth}`~ddma.core.PartitionHierarchy.under` and
{meth}`~ddma.core.PartitionHierarchy.over`. The layers are not related to each other by
feedback refinement (different sampling times), so the result is a set of single-layer
controllers, not one controller of a common system.

In ddma, layer $k = l - 1$ is the base abstraction composed $2^k$ times: the cell centre's
successor is iterated and the growth bound applied $2^k$ times; for Thm. VIII.5's bound this
equals the bound for $2^k \underline\tau$, and every intermediate box must lie in the
domain, so one growth bound valid there serves every layer (R-0047, step 1). With an avoid
mask the intermediate boxes must also miss the avoid cells, so the specification holds at
every base sampling instant (step 2; the source checks it at the instants of the chosen
layers only and says so in a footnote).

## Algorithms

- **Safety** (Alg. 1, `EagerSafe` / `LazySafe`): each outer iteration runs one step of the
  safety fixed point $W = \mathrm{CPre}_l(\Gamma_{l1}(\Psi)) \cap \Gamma_{l1}(\Psi)$ on every
  layer from the coarsest down, saving $\Gamma_{1l}(W)$ into the layer-1 set $\Upsilon$;
  stops when $\Upsilon = \Psi$. Lazily, layer $l$ computes transitions only on the frontier
  $\Gamma_{l1}(\Psi) \setminus \Gamma_{l1}(\Upsilon)$.
- **Reach-avoid** (Alg. 2, `EagerReach_m` / `LazyReach_m`): the coarsest layer runs the reach
  fixed point to convergence, finer layers $m$ steps at a time; a layer at its fixed point
  passes to the next finer layer, otherwise to the next coarser one; stops at a fixed point
  of layer 1. Lazily (Algs. 3-4), layer $l < L$ computes transitions only under
  $\mathrm{Pre}^{\exists, m}_l(\bar\Gamma_{L1}(\Upsilon)) \setminus \Gamma_{L1}(\Upsilon)$,
  the $m$-step cooperative predecessors (eqs. (16)-(17)) on auxiliary abstractions
  $\hat A_l$ of the coarsest grid with sampling time $\tau_l$.
- **Controller:** at a state, a layer whose controller domain contains its cell is chosen
  and its input is held for $\tau_l$. The source picks the coarsest such layer (quantizer
  $\mathbf Q$, Sec. 2.3); ddma's reach-avoid default picks the cell won first (R-0047,
  step 3, which proves termination at the target); both are available, and
  {meth}`~ddma.methods.multilayer.MultiLayerController.verify` checks either on the abstraction.

## Main results

- (Thms. 1-4.) EagerSafe, LazySafe, EagerReach$_m$ and LazyReach$_m$ are sound and complete
  w.r.t. layer 1: the closed loop satisfies the specification from the whole domain, and
  the domain contains the domain of every controller of $\hat S_1$ alone.
- (Prop. 2, i.e. Cor. 1 of `hsu2018multilayered`.) Soundness of multi-layered controllers
  through the layers' feedback refinement relations.

## Guarantee

`SpecificationSatisfied("safety" | "reach_avoid")`, depending on the layers' feedback
refinement relations (a growth bound in the sense of Def. VIII.2, e.g. Thm. VIII.5's). Status: published for the
algorithms; the composed growth bound, the intermediate checks and the rank selection are
elementary steps written out on R-0047. Floating-point rounding is not certified (radii
widened by a relative $10^{-9}$). Lazy construction never makes a cell win without its
transitions (uncomputed cells are never in $\mathrm{CPre}$), so laziness can only cost
completeness, not soundness; the tests check that lazy and eager domains agree (for
reach-avoid also per layer: the domains, as the proof of Thm. 4 states, and the ranks and
inputs, by ddma's deterministic input choice), that
with one layer the domain, inputs and step counts are those of the shared contract's
`safety` and `reach_avoid` on layer 0 (soundness plus completeness w.r.t. layer 1), and that
with several layers the domain contains that fixed point (Thms. 1-4).

## Record

`MultiLayerAbstraction.as_abstraction(system)` gives a family of records, one per layer, finest
first: layer $k$ is related to the base system with its input held for $2^k$ steps
(`ddma.methods.multilayer.held_input_system`; one disturbance per base step) by the feedback refinement
relation "x in the cell of layer k" with the input points (`reissig2017feedback`, Def. V.2,
Thm. VIII.4; R-0047 step 1 for the composed growth bound). A lazily built layer holds the
transitions computed so far; cells not computed have no enabled input, which keeps a feedback
refinement (disabling pairs only removes inputs) [elementary]. The layers stay a family: they
have different sampling times, and the multi-layered controller uses them together
(`hsu2018multilayered`, Cor. 1).

## Complexity

Layer $k$ has $|Q_0| / 2^{kn}$ cells and $2^k$ base steps per transition. Eager: all
layers built on the safe cells. Lazy: the coarsest layer in full, finer layers on the
frontier only. Synthesis: box sums over the successor index boxes (summed-area tables),
$O(|Q_k| |P|)$ per fixed-point step and layer.

## Reproduction (`reproductions/hscc2018_hsu.py`)

Results of ddma's run (NumPy, 4 cores; the paper's times are from a C++/BDD tool and are not
comparable in seconds):

**DC-DC boost converter, safety** (Sec. 4.2; $800 \times 800$ finest cells, 2 modes;
$r_c = r_l/10$ as in MASCOT, see Known issues). $L = 7$ is not possible on this box with
ddma's dyadic layers ($0.4 / 0.032$ is not whole), so $L \le 6$.

| algorithm | $L$ | domain (finest cells) | finest-layer pairs computed | time | paper (Fig. 4) |
|---|---|---|---|---|---|
| EagerSafe | 1 | 596,875 | 1,280,000 | 39 s | 446 s (single layer: 385 s) |
| EagerSafe | 3 | 597,673 | 1,280,000 | 44 s | 80 s |
| LazySafe | 3 | 597,673 | 85,688 | 9 s | 37 s |
| LazySafe | 6 | 597,803 | 85,344 | 9 s | 19 s |

Lazy and eager domains agree; layered domains contain the single-layer one; with $L = 6$ the
two coarsest layers hold 95.4 % of the domain (Fig. 5: "mostly covered by cells in the two
coarsest layers").

**Unicycle, reach-avoid** (Sec. 4.1, $L = 3$, $m = 2$, MASCOT's obstacles, target, inputs and
grid; $554{,}496$ finest cells, 153 inputs). LazyReach$_2$ and EagerReach$_2$ give the same
domain, 437,665 finest cells, 79.1 % of it handled by the coarsest layer. The lazy run
computes 13.8 M of the 67.1 M finest-layer pairs (20.6 %; Fig. 3b: only around the
obstacles) and takes 146 s against 358 s eager (41 %; the paper: 609 s against 2701 s,
22.5 %, where abstraction dominates more). With the source's coarsest-layer choice the
abstract closed loop has cycles (Known issues); ddma's default passes the check.

## Comparison

`ddma.multilayer.lazy_reach` runs on the shared reach grid of `ddma.symbolic.flow_bound`
(layer 0 = that grid; the number of layers is lowered until every cell count is divisible
by $2^{L-1}$) with the same growth bound, and holds inputs over several sampling periods
(the harness's closed-loop check supports sample-and-hold results). On
`vehicle_reach_course` (full-preset options, cells changed to divisible counts):

| method | cells | winning share | start won | violations |
|---|---|---|---|---|
| `ddma.multilayer.lazy_reach` (3 layers) | 24 x 24 x 20 | 85.1 % | yes | 0 |
| `ddma.symbolic.flow_bound` (Reissig, single layer) | 24 x 24 x 20 | 84.7 % | yes | 0 |
| `ddma.symbolic.bounded_derivatives.reach` (Makdesi et al., known Jacobian) | 24 x 24 x 20 | 16.7 % | no | 0 |
| `ddma.jacobian_image.reach` (bounded derivatives, model) | 24 x 24 x 20 | 16.7 % | no | 0 |
| `ddma.multilayer.lazy_reach` (3 layers) | 48 x 48 x 40 | 96.8 % | yes | 0 |
| `ddma.symbolic.flow_bound` | 48 x 48 x 40 | 96.8 % | yes | 0 |

On the finer grid the lazy run computes 19 % of the finest-layer pairs and wins the same
share as the single-layer reference; in NumPy both take about 2 s. The bounded-derivative
methods lose here for the reason found earlier (Jacobian bounds global over the inputs);
they could serve as the per-layer abstraction too, which is not done yet.

**Safety (batch H3, 2026-12-18).** `ddma.multilayer.lazy_safety` runs LazySafe (Alg. 1) on a
uniform grid of the safe box (the budget's cells per axis, raised to a multiple of
$2^{L-1}$; 3 layers by default), with the entry's growth bound and the safe box as the
domain, so every intermediate successor box of a held input lies in the safe set (the state
is safe at every base sampling instant). The invariant-set task checks a sample-and-hold
result over its held steps: safe at every base step and back in the set at the end
(`ddma.comparison._tasks._held_steps`, a design of ddma; no disturbance margin for such
results). Two entries carry a growth bound for it: `dcdc_boost` (Reissig et al. 2017,
Thm. VIII.5 with $L(u) = A_p$, off-diagonal entries in absolute value, as the source's tool
MASCOT does for this converter) and the new `dc_motor_pola` (the same rule for the motor,
$\bar w = |E| \bar v$).

| entry, cells per axis | `ddma.multilayer.lazy_safety` | `ddma.jacobian_image.safety` (Anas Makdesi's bounded-derivative abstraction) |
|---|---|---|
| `dcdc_boost`, 20 | 0 % | 0 % |
| `dcdc_boost`, 200 | 33.2 % (layers 29.7 / 30.4 / 39.8 % of the domain) | 32.1 % |
| `dcdc_boost`, 400 | 37.7 % | 37.4 % |
| `dc_motor_pola`, 20 | 100 % (all on the coarsest layer, input held 20 s) | 98.2 % |

Status `published`, no violations. On the converter the coarse layers hold the input for 1 s
and 2 s, which the period of 0.5 s alone cannot use; at 400 cells per axis both methods take
about 2 s.

## On the families of abstractions (CR-8)

The layers are a family in the sense of {doc}`../guides/families`:
`MultiLayerAbstraction.family(system)` gives one member per layer (coarsest first, layer
$k$ holding its input for $2^k$ base steps, with its record), `MultiLayerController.answers()`
gives yes on the controller's domain (never no: the layers are feedback refinements), and
`MultiLayerController.family_controller()` is the same controller as a
{class}`~ddma.core.FamilyController`: for safety the first (coarsest) layer whose domain
holds the state, for reach-avoid the layer whose cell was won first (`switching="rank"`),
with this method's guarantee as the joint guarantee, since a single layer's controller is
not correct on its own (it keeps the state in the union of the layers' domains). Tests
check that it gives the same input and holding time as `MultiLayerController.hold` at every
state tried, including grid lines. The coarsest choice for reach-avoid is refused
(erratum 89). `refine_multilayer` is the refine step: the finest grid halved everywhere per
round, every round's yes answers kept. Solved one by one with the shared fixed point, each
layer answers yes on its own winning set; their union lies in the multi-layered domain, and
layer 0 alone gives the single-layer domain [elementary: a layer's own winning set, moved to layer 0, is a post-fixed point of the multi-layered iteration]. Answers count for the base system only when the specification is checked at every base step (an avoid mask containing every unsafe cell); otherwise they are about the base system observed at the end of each held input (`ENDS_ONLY`), which a yes on $x^+ = -x$ shows can differ. No computed result changed.

## Known issues in the source

Logged in `literature-errata.md` (entries 86-90):

- Assumption 1 (Sec. 2.3) compares layers with different sampling times and is false as
  stated (counterexample $\dot x = 1$ with $\tau = 1, 2$, $\eta = 0.1, 0.2$); the proofs only need it between $\hat S_l$ and the
  auxiliary $\hat A_l$, which share $\tau_l$ (minor).
- Sec. 4.2 prints $r_c = 0.5 r_l$; the authors' code uses $r_l/10$ (minor misprint).
- Sec. 3.2 says EagerSafe is always slower than single-layer safety and gives the same
  result; Fig. 4 shows it faster for $L \ge 2$, and ddma's run gives a strictly larger
  domain (minor).
- **Major (confirmed for the arXiv text; the HSCC proof not read):** with the source's rule "use the coarsest layer whose
  controller contains the state", the reach-avoid controller of the unicycle example has
  cycles in the abstract closed loop (a coarse controller won later can send the state back
  to a fine cell won earlier); the independent review built a 1-D, 2-layer instance of
  Alg. 2 with the same cycle that satisfies Assumption 1. So Thms. 2/4 with Prop. 2 do not
  hold as written in the arXiv text; commented-out drafts in its source mention a "ranked
  set of controllers". ddma uses the cell won first by default (R-0047, step 3), and a
  controller with the coarsest rule claims the specification only when its abstract check
  passes.
- The appendix (proof of Thm. 4) writes $\in$ for $\notin$ in one step, and Lemma 2 uses an
  undefined $B$ (minor misprints).

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the experiments of the HSCC 2018 multi-layered paper itself (not read; the examples reproduced here are those of arXiv:1804.02722).
