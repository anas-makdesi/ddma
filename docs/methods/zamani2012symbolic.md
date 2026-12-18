# Symbolic models without stability assumptions (Zamani, Pola, Mazo and Tabuada 2012)

**Sources:** `zamani2012symbolic` (IEEE Trans. Autom. Control 57(7), 2012; read in full as
the LaTeX source of arXiv:1002.0822v4, the journal version, 2026-12-09), Def. 2.2,
(4.1), Thm. 4.1, Remarks 4.2-4.3, Sec. 4 (finite model $S_{\mathsf qD}$), Sec. 5. Gronwall
bound for Lipschitz vector fields: `vidyasagar1993nonlinear` Sec. 2.4. Theory register
[R-0045](../theory/R-0045.md) (published; ddma's [elementary] steps are written out there).
**Code:** {mod}`ddma.methods.forward_complete`
({func}`~ddma.methods.forward_complete.build_symbolic_model`,
{class}`~ddma.methods.forward_complete.ForwardCompleteModel`,
{func}`~ddma.methods.forward_complete.lipschitz_beta`, {func}`~ddma.methods.forward_complete.linear_beta`,
{func}`~ddma.methods.forward_complete.linear_gamma`); comparison method
`ddma.forward_complete.reach` (task `reach_avoid`, model track); reproduction
`reproductions/tac2012_zamani.py`; tests `tests/test_forward_complete.py`.

Catalogue entry #22 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 3 (simulation functions and approximate bisimulation). It drops the stability
assumption of [#19](pola2008approximately.md), [#20](pola2009symbolic.md) and #21
(switched systems) and sits next to the growth bounds of [Reissig et al. 2017](reissig2017.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.forward_complete.reach`).

## Problem

Build a finite symbolic model of a nonlinear control system that need not be stable, such as
a vehicle, so that controllers designed on the symbolic model work on the sampled system.

## Assumption

Incremental forward completeness ($\delta$-FC, Def. 2.2): functions $\beta$, $\gamma$ with
$\beta(\cdot, s), \gamma(\cdot, s) \in \mathcal K_\infty$ and

$$\|\xi_{x\upsilon}(t) - \xi_{x'\upsilon'}(t)\| \le \beta(\|x - x'\|, t) + \gamma(\|\upsilon - \upsilon'\|_\infty, t) \qquad (2.1)$$

(infinity norm). Any vector field that is globally Lipschitz in $x$ has one:
$\beta(r, t) = e^{Lt} r$ for equal inputs (`vidyasagar1993nonlinear`, bound (67) in the proof
of Thm. (57)); linear systems: $\beta(r, t) = \|e^{At}\| r$,
$\gamma(r, t) = \int_0^t \|e^{As}B\| ds\, r$ (2.2). Inputs are held constant over the
sampling period $\tau$.

## Abstraction and relation

- states: the lattice $[D]_\eta$ (points $k\eta$ inside the box $D$);
- inputs: the points $[\mathsf U]_\mu$, or the finitely many input values (Remark 4.2, then
  no $\gamma$);
- transitions (4.1): $x_{\mathsf q} \xrightarrow{u} x'_{\mathsf q}$ for **every** lattice
  point with $\|\xi_{x_{\mathsf q} u}(\tau) - x'_{\mathsf q}\| \le \beta(\theta, \tau) + \gamma(\mu, \tau) + \eta$;
  a pair with a successor outside $D$ is removed (Sec. 4).

With $\mu \le \hat\mu$ and $\eta \le \varepsilon \le \theta$ (Thm. 4.1), the relation
$\{(x, x_{\mathsf q}) : \|x - x_{\mathsf q}\| \le \varepsilon\}$ makes the symbolic model
$\varepsilon$-alternatingly simulated by $S_\tau(\Sigma)$ (controllers transfer) and makes it
$\varepsilon$-approximately simulate $S_\tau(\Sigma)$ (on the infinite lattice). Any other
over-approximation of the post of the $\varepsilon$-ball may replace the ball of (4.1)
(Remark 4.3); ddma accepts one radius per coordinate.

In ddma: relation kind `alternating_simulation`, symbolic model on the left, output match
{class}`~ddma.core.Distance` with `norm="inf"`, precision $\varepsilon$, one-sided. The model
is a {class}`ddma.methods.symbolic.GridAbstraction` (cells of width $\eta$ around the lattice
points), so {func}`ddma.reach_avoid` and {func}`ddma.safety` solve games on it; for a static
controller (input of the cell of $x$), "x in the cell" is a feedback refinement relation
because $\eta/2 \le \theta$ [elementary, R-0045].

## Main results (R-0045)

- (Thm. 4.1.) $S_{\mathsf q}(\Sigma) \preceq^\varepsilon_{\mathcal{AS}} S_\tau(\Sigma)
  \preceq^\varepsilon_{\mathcal S} S_{\mathsf q}(\Sigma)$ for $\mu \le \hat\mu$,
  $\eta \le \varepsilon \le \theta$.
- (Sec. 4.) $S_{\mathsf qD}(\Sigma) \preceq^0_{\mathcal{AS}} S_{\mathsf q}(\Sigma)$, hence
  $S_{\mathsf qD}(\Sigma) \preceq^\varepsilon_{\mathcal{AS}} S_\tau(\Sigma)$.
- ddma's [elementary] steps (R-0045 page): per-axis quantisation and a translated lattice
  (weighted infinity norm), an additive disturbance as an extra radius, and the static cell
  controller.

## Guarantee

`published` for the relation when the flow is exact and $\beta$ certified (caller declares
both), on the source's lattice, without disturbance. Per-axis quantisation, a translated
lattice, a disturbance term, and the static controller: `new_unproven`. Floating-point
rounding is not certified (a relative margin of $10^{-9}$ widens the radii).

## Complexity

One flow evaluation and one index box per (lattice point, input); the reach-avoid fixed point
counts boxes. Each fan spans $2(\beta(\theta, \tau) + \eta)$ per axis, so at least 2 lattice
positions, and at least 4 when $\beta(\theta, \tau) \ge \theta$ (any system that is not
contracting in the infinity norm, such as the vehicle), against about 2-3 cells for a
feedback refinement abstraction on the same grid.

## Comparison (harness)

`ddma.forward_complete.reach` runs on the reach-avoid entries with flow bounds and box
avoid sets (the vehicle entries), on the task's shared grid (lattice = cell centres,
$\eta_i = \varepsilon_i = \theta_i$ = cell widths; on a centred grid the cells are cut to
$X$, `build_symbolic_model(..., clip_to=X)`: the cell relation then lives on $X$, and a pair
is also disabled unless the box of radius $\beta(\theta, \tau) + d$ around its centre
successor lies in $X$, so every successor of a state of a cell stays in $X$; removing pairs
keeps both relations [elementary]; final pass FP-5), with the entry's componentwise growth
bound as $\beta$ (Remark 4.3) and the disturbance as an extra radius. With a growth bound
that grows with the radius (as the vehicle's, Thm. VIII.5), its successors contain those of
the reference `ddma.symbolic.flow_bound` (feedback refinement, growth box of the half-width)
and it enables fewer pairs, so it never wins more (the test checks that the winning sets are
nested). On the small course `vehicle_reach_course`
(centred grid, course inputs): at $25 \times 25 \times 21$ cells it wins only the 189 target
cells against 10,296 for the reference; at $49 \times 49 \times 41$, 13,030 against 82,432
(16 %). That is the price of the approximate relation: the cell of a lattice point is
inflated from $\eta/2$ to $\theta \ge \eta$, and the covering adds $\eta$ more.

## Known issues (literature errata, this PR)

Read from the LaTeX source, so no square root or symbol is lost.

- **The example's specification cannot be enforced with the paper's own construction**
  (MAJOR for the example). With $\eta = \theta = \varepsilon = 0.2$, $\tau = 0.3$ and
  $\beta(r, t) = (1 + 1.267t) r$, the radius of (4.1) is $0.476$, so every transition reaches
  at least 4 lattice positions per axis; the target $W = [9, 9.5] \times [0, 0.5]$ holds only
  3 positions per axis. No state outside $W$ can be forced into $W$, and no state can stay in
  $W$: `reproductions/tac2012_zamani.py` finds 279 winning states (the lattice points of $W$
  themselves), none outside, and 0 for "stay in $W$", even without obstacles. At
  $\eta = 0.1$ (642,663 states) the start still does not win ($W$ lies on the lower edge of
$D$, so successors below it disable the pair). The paper computed its model
  with Pessoa and does not say which transition rule Pessoa used; Fig. 1 cannot come from
  $S_{\mathsf qD}(\Sigma)$ of (4.1). A feedback refinement abstraction of the same resolution
  wins the start (45,349 cells, SCOTS obstacles).
- The constant 1.267 of $\beta$ rounds $\max_{\mathsf U} 1/\cos\alpha = \sqrt{1 + (0.5\tan
  1)^2} = 1.26743$ **down**; for small $t$ and $|\delta| = 1$ the printed $\beta$ is not an upper
  bound (for $t$ below about 0.058). Harmless for the example: at $t = \tau = 0.3$ the exact
  largest ratio is 1.37678 < 1.3801 over $\mathsf U$ and 1.31759 over the inputs
  $[\mathsf U]_{0.3}$ (minor).
- The printed closed-form solution has the wrong sign in $y(t)$: its derivative is
  $-v_0 \sin(\alpha + \theta)/\cos\alpha$, where (5.1) has $+$ (minor misprint; $x(t)$ and
  $\theta(t)$ are right).
- Def. 3.4 (iii) writes $(x'_b, x'_a) \in R$ for $(x'_a, x'_b) \in R$, and the alternating half
  of the proof of Thm. 4.1 cites Definition 3.3 for 3.4 (minor misprints).
- The example prints no obstacle coordinates, no $\mu$ (the inputs are the points of
  $[\mathsf U]_{0.3}$) and no model size or run time.

The theorem is not affected.

## Reproduction

`reproductions/tac2012_zamani.py` (quick tier, a few seconds): the constant of $\beta$ (over
$\mathsf U$ and $[\mathsf U]_{0.3}$) and the exact largest ratio at $\tau$; the paper's closed-form
solution against ddma's vehicle flow ($x$, $\theta$ and $y$ with the sign flipped agree within
$10^{-12}$); $S_{\mathsf qD}$ with the paper's
parameters ($51 \times 51 \times 31 = 80{,}631$ states, 49 inputs, 320,042,225 transitions,
75.4 % of pairs enabled); the reach and stay problems; the feedback refinement abstraction of
the same resolution; `--full` adds $\eta = 0.1$.

## Open

- Tighter over-approximations of the post (Remark 4.3) from reach tools or growth bounds
  with the $\eta/2$ covering radius instead of $\eta$ (would close most of the gap to
  feedback refinement; a different construction, needs its own proof check).
- The approximate-simulation half (concrete to symbolic) on $D$, for verification.
- $\gamma$ for nonlinear systems with input mismatch; MATLAB parity.

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): Sec. 5, the reach-and-stay controller of Fig. 1: $S_{\mathsf qD}$ of (4.1) with the printed parameters wins no state outside the target, and the paper's Pessoa transition rule is not stated.
