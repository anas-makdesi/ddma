# Hierarchical control through approximate simulation (Girard and Pappas 2009)

**Source:** `girard2009hierarchical` (Automatica 45(2), 566-571, 2009). Theory register
[R-0041](../theory/R-0041.md) (published; ddma's design steps are written out there).
**Code:** {mod}`ddma.methods.hierarchical_control`
({func}`~ddma.methods.hierarchical_control.abstract_system`,
{func}`~ddma.methods.hierarchical_control.invariant_abstraction_map`,
{func}`~ddma.methods.hierarchical_control.simulation_function`,
{class}`~ddma.methods.hierarchical_control.HierarchicalDesign`,
{func}`~ddma.methods.hierarchical_control.simulate`,
{func}`~ddma.methods.hierarchical_control.invariant_reduction`); comparison methods
`ddma.hierarchical_control.invariant.k<r>.measured` (task `output_safety_control`);
reproduction `reproductions/automatica2009_girard.py`; tests
`tests/test_hierarchical_control.py`.

Catalogue entry #2 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
second method of wave 3 (simulation functions), after
[Girard and Pappas 2007](girard2007constrained.md). Where the 2007 method relates two systems
driven by *internal* inputs (approximate bisimulation), this one is about **control**: the
abstract system is steered by a designer, and an **interface** turns each abstract input into
a concrete one so that the concrete output follows the abstract one.

## Status

- MATLAB: planned (full parity, later stage); needs an SDP solver in MATLAB.
- Comparison: registered (`ddma.hierarchical_control.invariant.k2.measured`, `ddma.hierarchical_control.invariant.k3.measured`).

## Problem

A concrete and an abstract linear system in continuous time (source notation $z, v, w$ for
$\hat x, \hat u, \hat y$),

$$\Sigma:\ \dot x = Ax + Bu,\ y = Cx, \qquad
\hat\Sigma:\ \dot{\hat x} = F\hat x + G\hat u,\ \hat y = H\hat x,$$

with $x \in \mathbb R^n$, $\hat x \in \mathbb R^r$, $r \le n$, outputs in the same
$\mathbb R^k$. A controller is designed for the small system $\hat\Sigma$; find an interface
$u = u_V(\hat u, \hat x, x)$ and a bound on $\|\hat y(t) - y(t)\|$ along the joint runs.

## Relation

A **simulation function** $V(\hat x, x) \ge \|\hat y - y\|$ that decreases whenever
$\gamma(\|\hat u\|) < V$ under the interface (Def. 1). Then (Thm. 1)

$$\|\hat y(t) - y(t)\| \le \max\{V(\hat x(0), x(0)),\ \gamma(\|\hat u\|_\infty)\}
\quad\text{for all } t.$$

"$\Sigma$ approximately simulates $\hat\Sigma$" (Def. 2): every abstract run, joined to the
concrete system through the interface, is followed within that precision. ddma records it as
the relation kind `simulation_function` (abstract system on the left, interface
{class}`~ddma.methods.hierarchical_control.LinearInterface`, Euclidean output distance, witness the
level set $\{V \le \varepsilon\}$), which transfers **control**: an abstract controller that
keeps $\|\hat u\| \le \nu$ and meets a specification with margin
$\varepsilon = \max(V_0, \gamma(\nu))$ gives a concrete controller that meets it. The interface reads the
full concrete state, the refined controller runs the abstract system (and its controller) as
memory, and the initial pair must satisfy $V(\hat x(0), x(0)) \le v_0$; the kind's
`transfer_conditions` say so. It is a built-in kind (`relation_kinds.json`, shared with
MATLAB).

## Linear systems (Thm. 2, Prop. 1-2)

If $PF = AP + BQ$ (8), $H = CP$ (9), $M \succeq C^\top C$ (4) and
$(A + BK)^\top M + M(A + BK) \preceq -2\lambda M$ (5), then

$$V(\hat x, x) = \|x - P\hat x\|_M,\qquad u = R\hat u + Q\hat x + K(x - P\hat x),\qquad
\gamma(\nu) = \frac{\|\sqrt M (BR - PG)\|}{\lambda}\nu .$$

The error $e = x - P\hat x$ obeys $\dot e = (A + BK)e + (BR - PG)\hat u$: the matching
equation (8) removes $\hat x$ from it. $R = (B^\top MB)^{-1}B^\top MPG$ minimises $\gamma$
(Prop. 1); with $Q = 0$, $\|u\|_\infty \le \|R\|\nu + \|K\sqrt{M^{-1}}\|\max(V_0, \gamma(\nu))$
(Prop. 2).

**Design** (the source leaves the joint minimisation open, Remark 1). `method="lyapunov"`:
LQR gain (or a given $K$) and one Lyapunov equation at each of several rates, smallest
$\gamma$ kept. `method="sdp"` (CVXPY): the source's LMIs (6)-(7) in $\bar M = M^{-1}$,
$\bar K = K\bar M$, together with $R$ and a Schur-complement bound on
$\|\sqrt M(BR - PG)\|^2$, minimised at each rate; optionally a bound on Prop. 2's factor
$\|K\sqrt{M^{-1}}\|$ (without it the optimum drives $K$ to very high gains: by (4),
$\gamma \ge \|C(BR - PG)\|/\lambda$, which is $\|CPG\|/\lambda$ when $CB = 0$, so only
$\lambda$ limits it). Every result is re-checked by
eigenvalues after Prop. 1 sets $R$: the design never enters the guarantee (R-0041). When $K$ and
$R$ are given and `input_gain` is not, a matrix that misses the LMIs by a rounding-sized amount is
repaired first (R-0041).

## Choosing the abstraction (Sec. 4, Thm. 4)

{func}`~ddma.methods.hierarchical_control.abstract_system` builds $\hat\Sigma$ from an injective map
$P$ with $\operatorname{im}(AP) \subseteq \operatorname{im} P + \operatorname{im} B$ (Lemma 2)
and $\operatorname{im} P + \ker C = \mathbb R^n$ (Lemma 3): $D$ spanning a complement of
$\operatorname{im} P$ inside $\ker C$, $[\Pi; E] = [P\ D]^{-1}$, $AP = PF - BQ$, $H = CP$,
$G = [\Pi B,\ \Pi AD]$. Then $\hat\Sigma$ is also $\Pi$-related to $\Sigma$: every concrete
output trajectory is an abstract one (Thm. 3), so nothing the concrete system can do is lost.
{func}`~ddma.methods.hierarchical_control.invariant_abstraction_map` takes $\operatorname{im} P$
$A$-invariant (a span of modes, ranked "slowest" or "dominant"), which gives $Q = 0$ and
Prop. 2 (end of Sec. 4.3).

## Guarantee

`HierarchicalDesign.as_abstraction(nu, v0)`: relation `simulation_function`, precision
$\max(v_0, \gamma(\nu))$, and the output error bound; status **published** (Thm. 1-2).
Assumptions listed on the guarantee: (8)-(9) and (4)-(5) checked numerically (relative
tolerances), the abstract controller keeps $\|\hat u\| \le \nu$ (not checked by ddma), rounding
not certified. Only continuous time: the source has no discrete-time version, and ddma does
not add one here (the discrete-time measuring interface with disturbances is R-0038, below).

## In the comparison (discrete time, through R-0038)

The harness task `output_safety_control` (building, discrete time, unmeasured disturbances)
already runs the measuring interface of R-0038, which is the discrete-time form of Thm. 2's
interface with **exact** per-step error ranges and therefore needs no matching condition and
no simulation function. What the 2009 paper adds there is the **choice of the abstract
model**: `ddma.hierarchical_control.invariant.k<r>.measured` replaces balanced truncation by
the $A$-invariant abstraction map of Sec. 4.3
({func}`~ddma.methods.hierarchical_control.invariant_reduction`; the abstract model is the exact
restriction of the plant, $AP = PF$), with the same interface, ranges and grid synthesis
(box images from Anas Makdesi's bounded-derivative cones). Quick preset, 500 test points:

| entry | invariant k=2 | BT k=2 | invariant k=3 | BT k=3 | measured plan (no reduction) |
|---|---|---|---|---|---|
| `bas7_control` | 61.0 % | 54.6 % | 0 % | 25.0 % | 100 % |
| `bas7_control_2std` | 65.6 % | 52.6 % | 0 % | 17.6 % | 100 % |
| `bas7_control_12h_3std` | 0 % | 0 % | 0 % | 0 % | 100 % |

(certified fraction of $X_0$; all runs sound, no violations.) With two states the invariant
subspace of the two most dominant modes beats balanced truncation: the reduced model has no
error of its own on that subspace, and the output error comes only from the modes left out.
With three states "dominant" adds a fast mode with a large input share, the feedback margin
grows (input margin 4.5 against 0.08 for BT) and nothing is certified: the ranking, not the
abstraction, is the weak point. The CT simulation-function bound itself is not run in the
harness: no continuous-time control task exists yet.

## Reproduction (`reproductions/automatica2009_girard.py`)

- **Sec. 5 abstraction:** for $y''' = u$ in the plane and $P^\top = [I\ 0\ 0]$, Thm. 4 gives
  $F = 0$, $Q = 0$, $H = I$ and $G$ of image $\mathbb R^2$: the abstract system $\dot w = v$, as
  printed. For a chain with a real root $\lambda$ and $P^\top = [I, \lambda I, \lambda^2 I]$,
  $F = \lambda I$ (checked with roots $-1, -2, -3$).
- **The paper's interface (17)** ($K = -[52.0\ 52.3\ 13.3]$, $R = 26.0$, $\gamma(\nu) =
  2.128\nu$; $M$ and $\lambda$ not printed): ddma finds a checked $M$ for this $K$ and $R$ with
  $\gamma \le 2.128$ (gain 2.011 at rate 0.5), so the printed numbers agree with Thm. 2.
- **Fig. 2-3 and a misprint in (17).** The corridor is not printed; ddma drives the abstract
  robot along its own polyline at $\nu = 0.235$. On every straight leg (17) as printed settles
  at $\|y - w\| = |26.0 - 52.3|\,\nu / 52.0 = 0.119$, whatever the corridor, while Fig. 3
  shows legs at 0.41-0.465 and the text calls the bound 0.5 "quite tight". With the gains on
  $y - w$ and $y''$ **swapped** (52.0 and 13.3; found by the independent math review) the legs
  settle at $|26.0 - 52.3|\,\nu / 13.3 = 0.465$, the closed-loop poles $-0.51 \pm 0.02i$ give
  the slow recovery seen in Fig. 3, and an SDP with $R = 26$ gives $\gamma(\nu) = 0.491$:
  "quite tight" indeed. So (17) is most likely misprinted (literature erratum 70, minor;
  Thm. 1-2 and the bound are not affected).
- **Prop. 1 with the printed $K$:** gain 0.754 (Lyapunov) and 0.726 (SDP) instead of 2.128.
  This holds for the printed $K$ only: with the swapped $K$, $\gamma \ge 1/\lambda > 1.96$
  for every $M$ ($CB = 0$, $\lambda$ below the spectral margin 0.51), so Prop. 1 cannot
  improve on the paper's design.
- **Source typos** (no effect on ddma): Thm. 1 "$v: I \to \mathbb R^+$" (should be
  $\mathbb R^q$); proof of Thm. 4 "$\Pi B(u - BQ\Pi x)$" (should be $u - Q\Pi x$) and
  "$I_m - P\Pi$" (should be $I_n$).

## Known issues

- (17) is most likely misprinted: the gains 52.0 and 13.3 are transposed (see above;
  literature erratum 70, minor).

## Complexity

Abstraction map: one eigendecomposition and one $n \times n$ inverse, $O(n^3)$. Design: one
Lyapunov equation per rate ($O(n^3)$) or one SDP per rate with $O(n^2)$ variables.
Simulation and the bounds: linear algebra on $n$-vectors.

## Open

- Discrete-time simulation functions (with disturbances) and their relation to R-0038's exact
  ranges; a continuous-time control task in the harness.
- Better mode selection for the invariant abstraction (per-output weights, or the joint
  design of $P$ and $K$ of Remark 1); output-feedback interfaces (the source's future work).
- MATLAB parity.
