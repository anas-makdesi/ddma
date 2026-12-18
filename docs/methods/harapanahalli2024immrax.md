# Embedding systems from inclusion functions (immrax; Harapanahalli, Jafarpour and Coogan 2024)

**Sources:** `harapanahalli2024immrax` (IFAC-PapersOnLine 58(11), ADHS 2024, pp. 75-80;
arXiv:2401.11608), Secs. 2-4 (Def. 1, Props. 4, 5, 7, Def. 6, eqs. (2), (6), Prop. 9,
Rem. 10, App. B), read at the source (arXiv v3 PDF, and the immrax 0.3.8 code and notebooks)
on 2026-12-08; `jafarpour2024interaction` (IEEE TAC 69(12), 2024; arXiv:2307.14938), eq. (13)
and Prop. 5, for the continuous-time embedding and its containment property;
`makdesi2026embeddings` (IFAC World Congress 2026), Def. 1, Def. 3, eqs. (3)-(4), Props. 1-2,
for the discrete-time embedding and its relation to the concrete system. **Code:**
{mod}`ddma.numerics.interval` (interval arithmetic), {mod}`ddma.methods.embedding`; comparison methods
`ddma.embedding.natural` and `ddma.embedding.jacobian` (model track, invariant-set task);
reproduction `reproductions/adhs2024_immrax.py`.

This is the first method of wave 2 of the methods plan: a *continuous* abstraction. The
abstract system is again a dynamical system, whose states are boxes $[\underline x,
\overline x]$, related to the concrete system by an alternating simulation with output
inclusion. A finite abstraction is one route from it (one step of the embedding on each
cell of a grid, below), not its definition.

## Status

- MATLAB: ported (`ddma.inclusion_function`, `ddma.embedding_system`, `ddma.build_embedding_abstraction`; parity guide).
- Comparison: registered (`ddma.embedding.natural`, `ddma.embedding.jacobian`).

## Relation to other methods in ddma

- **Coogan and Arcak 2015** ([page](coogan2015.md)). A decomposition function gives an
  inclusion function, $[f]([\underline x, \overline x], u, [\underline w, \overline w]) =
  [d(\underline x, \underline w, \overline x, \overline w), d(\overline x, \overline w,
  \underline x, \underline w)]$ (Thm. 1 there). This inclusion function is monotone and thin,
  In continuous time its embedding is the decomposition approach
  (`harapanahalli2024immrax`, Rem. 10); in discrete time the next box is Thm. 1's box.
  {func}`ddma.methods.embedding.decomposition_inclusion` builds it, and the test suite checks that the
  embedding's next box equals {meth}`ddma.methods.mixed_monotone.DecompositionFunction.box_image`.
- **Anas Makdesi's thesis, Ch. 3** ([page](makdesi2023bounded.md)). The box image from a known
  map and Jacobian bounds of any sign (thesis Sec. 3.1.2, Props. 7, 10) is an inclusion
  function; {func}`ddma.methods.embedding.jacobian_bound_inclusion` wraps
  {class}`ddma.methods.jacobian_image.JacobianBoundImage`, so the thesis bound can drive an embedding
  system too.
- **Monotone embeddings, IFAC 2026** (`makdesi2026embeddings`). This paper defines the
  discrete-time embedding system and proves that it is alternatingly simulated by the
  concrete system (Prop. 1), and that controlled invariant sets of the embedding give
  controlled invariant sets of the concrete system (Prop. 2). ddma's data-driven {func}`ddma.embedding_envelope` certifies such boxes
  from data with Jacobian bounds. The present module is its model-based parent: same
  embedding, inclusion function computed from a known $f$.

## System class

$$x^+ = f(x, u, w) \quad \text{(discrete time)}, \qquad \dot x = f(x, u, w) \quad
\text{(continuous time)},$$

$x \in X \subseteq \mathbb R^{n_x}$, $u \in U \subseteq \mathbb R^{n_u}$, $w \in W =
[\underline w, \overline w] \subseteq \mathbb R^{n_w}$, with $f$ known (ddma's model track).
$X$, $U$, $W$ are boxes. In continuous time the inputs and disturbances are held constant over
each sampling period $\tau$ (ddma's sampled systems; the sources allow measurable signals).

**Inclusion function** (`harapanahalli2024immrax`, Def. 1). With $z = (x, u, w)$, a map
$[f]$ from boxes of $z$ to boxes of $\mathbb R^{n_x}$ such that $f(z) \in
[f]([\underline z, \overline z])$ for every $z \in [\underline z, \overline z]$. ddma
implements:

- *natural* (Prop. 4): evaluate $f$ in interval arithmetic
  ({func}`ddma.methods.embedding.natural_inclusion`, operations of {class}`ddma.numerics.interval.Interval`:
  $+, -, \times, /$, powers, $\sin, \cos, \tan, \arctan, \tanh, \exp, \log, \sqrt{\cdot},
  |\cdot|$, min, max, matrix product);
- *Jacobian-based* (Prop. 5): $[f](\underline z, \overline z) = [J]([\underline z,
  \overline z])([\underline z, \overline z] - \mathring z) + f(\mathring z)$ for a centre
  $\mathring z$ in the box and an inclusion function $[J]$ of the Jacobian (here: natural, or
  constant bounds $[\underline J, \overline J]$) ({func}`ddma.methods.embedding.jacobian_inclusion`);
- *mixed Jacobian-based* (Def. 6, Prop. 7): the same with the mixed Jacobian matrix
  $[\mathsf M]$, whose column $j$ (in the order of a permutation of the coordinates) is the
  Jacobian column evaluated on the box in which coordinates already visited are kept free and
  the others are fixed at the centre; tighter than the Jacobian-based form
  ({func}`ddma.methods.embedding.mixed_jacobian_inclusion`, {func}`ddma.methods.embedding.mixed_jacobian_matrices`);
- *decomposition* and *Jacobian bounds* (above).

No outward rounding is used: the floating-point bounds are widened by a relative $10^{-12}$
({data}`ddma.methods.embedding.MARGIN`), as in the other box methods of ddma. This margin is a
heuristic: cancellation in the evaluation of $f$ (e.g. $(x + 10^8) - 10^8$) can lose more
than it covers, so the guarantees hold up to floating-point rounding, not rigorously.

## Abstraction: the embedding system

**Discrete time** (`makdesi2026embeddings`, eqs. (3)-(4)). The state is a pair
$(\underline x, \overline x)$ with $\underline x \le \overline x$; the input is an input box
$[\underline u, \overline u] \subseteq U$; the next state is

$$[\underline x^+, \overline x^+] = [f]([\underline x, \overline x], [\underline u,
\overline u], W).$$

**Continuous time** (`harapanahalli2024immrax`, eq. (2) = `jafarpour2024interaction`,
eq. (13)). For each $i$, the lower bound moves with the lower end of $[f]$ on the *lower face*
$[\underline x, \overline x]_{i}^{\text{lo}}$ (the box with $\overline x_i$ replaced by
$\underline x_i$), and the upper bound with the upper end of $[f]$ on the upper face:

$$\dot{\underline x}_i = \underline{[f]}_i\big([\underline x, \overline
x_{i:\underline x}], [\underline u, \overline u], W\big), \qquad
\dot{\overline x}_i = \overline{[f]}_i\big([\underline x_{i:\overline x}, \overline x],
[\underline u, \overline u], W\big).$$

ddma integrates this system with RK4 (or Euler) and a fixed number of steps per $\tau$
({class}`ddma.methods.embedding.EmbeddingSystem`, `time="continuous"`). This integration is numerical,
not verified; the guarantee records it as an uncertified assumption.

**Containment.** In discrete time it is Def. 1 itself. In continuous time,
`jafarpour2024interaction` Prop. 5 (cited by `harapanahalli2024immrax` as Prop. 9): if
$x(0) \in [\underline x(0), \overline x(0)]$, every trajectory of the system with inputs in
$[\underline u, \overline u]$ and disturbances in $W$ stays in $[\underline x(t), \overline
x(t)]$ for all $t \ge 0$.

**As a system record.** {class}`ddma.methods.embedding.EmbeddingSystem` has state space
{class}`ddma.core.IntervalPairs` (points $(\underline x, \overline x)$ with $\underline x \le
\overline x$, inside $X$), inputs the input boxes, outputs {class}`ddma.core.BoxSubsets` of $X$
and output map $H'(\underline x, \overline x) = [\underline x, \overline x]$. An input box whose
next box leaves $X$ is not enabled.

## Relation

`makdesi2026embeddings`, Def. 1 and Prop. 1: the embedding system $T'$ is alternatingly
simulated by the concrete system $T$,

$$T' \preceq_{AS} T, \qquad R = \{(x, (\underline x, \overline x)) : x \in [\underline x,
\overline x]\},$$

with output condition inclusion, $H(x) = x \in H'(\underline x, \overline x)$, and inputs
refined by any $u \in [\underline u, \overline u]$ (ddma: {class}`ddma.core.OutputInclusion`,
{class}`ddma.core.BoxMembership`, {class}`ddma.core.InputBox`). The proof: for related
$(x, (\underline x, \overline x))$ and any abstract input box, any $u$ in the box and any $w$
give $f(x, u, w) \in [f](\cdot)$, the next abstract state (Def. 3, inclusion property).
{meth}`ddma.methods.embedding.EmbeddingSystem.as_abstraction` returns this relation.

The source states Prop. 1 in discrete time without disturbance. With a disturbance set
(the alternating simulation then quantifies over $w$ on the concrete side), or for the
continuous-time embedding sampled at $\tau$ with inputs held constant, the relation is
ddma's own result **R-0034** (new, reviewed 2026-12-08; proof in ddma's private theory notes).
In continuous time it assumes $f$ locally Lipschitz: Jafarpour et al.'s Prop. 5 states no
well-posedness hypothesis, and without one the containment can fail (for
$f(x) = \sqrt{|x|}$ the embedding solution $(0, 0)$ misses the trajectory $x(t) = t^2/4$;
literature errata 56).

**Invariant boxes** [elementary, from Def. 3 of `makdesi2026embeddings`]: if
$[f]([\underline x, \overline x], [\underline u, \overline u], W) \subseteq [\underline x,
\overline x]$, the box is robustly controlled invariant with any input in
$[\underline u, \overline u]$ (every successor lies in the image, hence in the box). The
source's Prop. 2 is the general transfer of controlled invariant sets of the embedding.

**Route to a finite abstraction** ({func}`ddma.methods.embedding.build_embedding_abstraction`). One
step of the embedding on every cell of a grid of $X$ and every input point gives the successor
box of the cell; the cells meeting it are the successors, and pairs whose box leaves $X$ are
disabled. "x lies in the cell" is then a feedback refinement relation (`reissig2017feedback`,
Def. V.2), exactly as for the [Coogan-Arcak](coogan2015.md) and
[Ch. 3](makdesi2023bounded.md) grid abstractions [elementary]. The grid builder is shared
({func}`ddma.methods.symbolic.build_box_abstraction`); {func}`ddma.methods.embedding.safety_controller` is the
maximal safety controller (Tabuada 2009, Thm. 6.6).

## Closed-loop inclusion function and its correction

For a linear feedback around a nominal trajectory, $u = \pi(x) = K(x - \mathring x) +
\mathring u$, the source's eq. (6) (proof in App. B) gives the closed-loop inclusion function

$$[f_\pi]([x], [w]) = \big([\mathsf M_x] + [\mathsf M_u] K\big)([x] - \mathring x) +
[\mathsf M_w]([w] - \mathring w) + f(\mathring x, \mathring u, \mathring w),$$

with $[\mathsf M] = [\mathsf M_x\ \mathsf M_u\ \mathsf M_w]$ the mixed Jacobian matrices taken
over $[x] \times \{\mathring u\} \times [w]$.

**This is not an inclusion function in general (MAJOR, literature errata).** App. B applies
Prop. 7(i) at $u = \pi(x) \ne \mathring u$, which lies outside the degenerate input box
$\{\mathring u\}$ over which $[\mathsf M]$ was computed. Counterexample
(`reproductions/adhs2024_immrax.py`, found by random search): for the pendulum of Sec. 4.2
with the paper's $K$, a box that contains $\mathring x$ and $\mathring w \in W$ (App. B's own
hypotheses), the true $\dot\omega$ lies $0.104$ outside the box that (6) gives (details in
the script output). Separately, App. B says its hypothesis holds inside the embedding (2),
but the embedding evaluates $[f_\pi]$ on faces of the box, which need not contain
$\mathring x$; the counterexample does not use this second gap.

**Corrected variant** (default; *new, reviewed* (2026-12-08), **R-0035**). Take $[\mathsf M]$ over
$[\hat x] \times (K([\hat x] - \mathring x) + \mathring u) \times [\hat w]$, where $[\hat x]$,
$[\hat w]$ are the smallest boxes that contain the argument boxes and the nominal point. Every
$(x, \pi(x), w)$ with $x \in [x]$, $w \in [w]$ then lies in that box together with the centre,
so Prop. 7(i) applies, on any argument box and on any face. On the counterexample it has zero
excess. The proof (reviewed 2026-12-08) needs differentiability and the Jacobian enclosure on the enlarged box, which the code does not check, and covers a fixed nominal point (not a time-varying nominal trajectory inside the continuous-time embedding). A one-line counterexample to (6): $f = u w$, $K = 1$, nominal point 0, boxes $[-1, 1]$; (6) gives $\{0\}$ while $x w$ ranges over $[-1, 1]$. {class}`ddma.methods.embedding.LinearFeedbackInclusion` has `variant="corrected"` (default) and
`variant="published"` (the source's construction, kept to reproduce its numbers; its
assumption is marked uncertified).

## Guarantee type

Deterministic (confidence 1). The claims:

- {class}`~ddma.core.ModelContainment` for one step of the embedding
  ({meth}`ddma.methods.embedding.EmbeddingSystem.containment_guarantee`);
- {class}`~ddma.core.RelationHolds` for the alternating simulation of `as_abstraction`
  (published in discrete time without disturbance, otherwise new, reviewed R-0034);
- for the grid route, a feedback refinement relation and a safety controller
  ({class}`~ddma.core.SpecificationSatisfied`).

Each claim is conditional on the assumption `inclusion_function` (that $[f]$ is an inclusion
function on $X \times U \times W$: certified for natural, Jacobian and mixed Jacobian
inclusions of a known $f$ when the Jacobian is exact; uncertified for given constant Jacobian
bounds that are not known to hold). In continuous time a second, uncertified assumption
`embedding_integration` records that the numerical integration stands in for the exact flow,
and that times between integration nodes are not checked against $X$. With the corrected
closed-loop inclusion the assumption cites R-0035, which makes every guarantee built on it
new, unproven.

## Complexity

One evaluation of the natural inclusion function costs a constant times one evaluation of
$f$ (vectorised over boxes). The Jacobian-based forms need one point evaluation of $f$ and one
interval evaluation of $J$; the mixed form needs $n_z$ interval evaluations of $J$ (one per
column). The continuous-time field needs $2 n_x$ face evaluations per step. A grid abstraction
needs one embedding step per (cell, input point).

## Reproduction (`reproductions/adhs2024_immrax.py`)

- **Example 8, Table 1** (inclusion functions on $[-0.1, 0.1]^2$): all three rows reproduced
  to the printed two decimals, but only for the function in the source's code: its listing
  computes `x[0] + x[1] + 2*x[1]*x[2]`, and JAX clamps the out-of-range index 2 to 1, so the
  second output is $x_1 + x_2 + 2 x_2^2$ instead of the printed $x_1 + x_2 + 2 x_1 x_2$. With the
  printed $f$, the mixed row's second interval is $[-0.22, 0.22]$, not $[-0.24, 0.24]$.
- **Pendulum swing-up, Sec. 4.2.** The feedforward $\mathring u$ and gain $K$ are taken from
  the output stored in the source's notebook (immrax 0.3.8). The tube of the published
  construction gives the smallest constraint value $-1.3962 \cdot 10^{-4}$ (reported: a
  tolerance of $-1.40 \cdot 10^{-4}$), equal to immrax 0.3.8 rerun on the same 8-digit inputs to $8 \cdot 10^{-15}$ (the
  notebook's stored value, from the unrounded solution, differs by $1.9 \cdot 10^{-8}$).
  The corrected construction gives $-1.5064 \cdot 10^{-3}$ (constraints not met).
- **Vehicle with a neural-network controller, Sec. 4.1, Table 2, Fig. 2:** not reproduced
  (network weights not distributed; Table 2 reports runtimes on the authors' hardware).

## Comparison harness (quick preset)

Both methods run on the five bounded safety entries with a known model; fraction of the safe
set certified, 0 invariance violations in every run:

| entry | `ddma.embedding.natural` | `ddma.embedding.jacobian` | `ddma.jacobian_image.safety` | `ddma.mixed_monotone.sign_stable` |
|---|---|---|---|---|
| acc2d_l4dc | 0.905 | 0.905 | 0.905 | 0.905 |
| lorenz_tac | 0.521 | 0.550 | 0.560 | not sign-stable |
| lotka_volterra_2d | 0.515 | 0.504 | 0.504 | not sign-stable |
| lotka_volterra_2d_euler | 1.0 | 1.0 | 1.0 | 1.0 |
| thermal_two_zone | 1.0 | 1.0 | 1.0 | 1.0 |

`ddma.embedding.jacobian` uses the entry's constant Jacobian bounds; it is the
Jacobian-based form with constant $[\underline J, \overline J]$, and can be looser than the
thesis bound (which evaluates $f$ at $3^{n}$ points per cell). The natural inclusion function
wins on Lotka-Volterra, where interval arithmetic on the products is tighter than the global
Jacobian bounds.

## Known issues

Logged in `/mnt/project-files/literature-errata.md` (project folder).

1. **Eq. (6) / App. B is not an inclusion function (MAJOR).** See above; counterexample with
   excess $0.104$; ddma runs the corrected variant by default (R-0035, new, reviewed).
2. **The pendulum certificate holds neither for the pendulum nor for its Euler
   discretisation (MAJOR).** The source says it uses Euler steps of the embedding with
   $\Delta t = 0.05$, but these bound neither system. The
   continuous-time pendulum (4) under the same feedforward does not swing up ($\theta = 0.829$
   at $t = 3.25$ s versus $3.111$ for the Euler nominal). All 200 sampled continuous-time
   closed-loop runs leave both tubes (largest excess $4.79$).
3. **Even the Euler-discretised pendulum escapes the tubes.** 73 of 200 sampled runs leave the
   published tube, 64 of 200 leave the corrected continuous-time tube (largest excess
   $3.8 \cdot 10^{-3}$). The cause: the Euler step of the embedding is not the embedding of
   the Euler map when $1 + \Delta t\, \partial f_i / \partial x_i < 0$, which happens in the
   closed loop. The discrete-time corrected embedding of the Euler map contains all runs, but
   its smallest constraint value is $-5.36 \cdot 10^{-2}$ (no certificate).
4. **The optimisation result is not shown to be a local optimum.** IPOPT stopped at its iteration limit
   (constraint violation $1.4 \cdot 10^{-4}$, dual infeasibility $4.3$), as the source's
   notebook output shows; the reported "tolerance" is the residual violation.
5. **Table 1 typo (minor).** The table matches the code's function, not the printed $f$.
6. **Prop. 9 typo (minor).** The disturbance signal should take values in $\mathcal T^{2q}$,
   not $\mathcal T^{2n}$.
7. (Withdrawn after review: the vehicle notebook's initial set matches the caption of
   Fig. 2.)
8. **immrax 0.3.8 code (not the paper).** Its mixed Jacobian (`mjacM`) gives unsound bounds
   for permutations other than the identity (independent review, 2026-12-08, by running
   immrax). The pendulum uses the identity order and is unaffected; ddma's implementation is
   independent.

## Gaps and next steps

- Verified (outward-rounded) interval arithmetic and verified integration of the
  continuous-time embedding.
- A search for invariant boxes of the continuous embedding (e.g. Abate and Coogan 2020) and
  forward-invariance tests (`jafarpour2024interaction`, Sec. V).
- Neural-network controllers (the source's vehicle example, via CROWN bounds).
- R-0034 and R-0035 are proved and reviewed (ddma's private theory notes). Not covered: the hypotheses of R-0035 (differentiability, Jacobian enclosure) are not checked on the enlarged box, and a time-varying nominal trajectory inside the continuous-time embedding (as in the pendulum) is outside R-0035.
- The sampling falsifier ({func}`ddma.core.check_relation`) plays only finite abstract
  systems; the relation is tested by Monte Carlo containment instead.
