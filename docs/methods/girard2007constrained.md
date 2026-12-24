# Approximate bisimulation of constrained linear systems (Girard and Pappas 2007)

**Sources:** `girard2007constrained` (Automatica 43(8), 2007; read as the preprint, whose
numbering is used here) for the method; `girard2007approximation` (IEEE TAC 52(5), 2007) for
approximate (bi)simulation of metric transition systems and its Example 8.1. Theory register
[R-0040](../theory/R-0040.md) (published; ddma's [elementary] steps are written out there).
**Code:** {mod}`ddma.methods.approximate_bisimulation`
({func}`~ddma.methods.approximate_bisimulation.approximate_bisimulation`,
{func}`~ddma.methods.approximate_bisimulation.bisimulation_function`,
{func}`~ddma.methods.approximate_bisimulation.initial_precision`,
{func}`~ddma.methods.approximate_bisimulation.projection`,
{func}`~ddma.methods.approximate_bisimulation.projection_bisimulation`,
{class}`~ddma.methods.approximate_bisimulation.ApproximateBisimulation`); certificate machinery
{mod}`ddma.numerics.certificates`; comparison methods `ddma.approximate_bisimulation.k<r>`
(task `output_verification`); reproduction `reproductions/automatica2007_girard.py`; tests
`tests/test_approximate_bisimulation.py`, `tests/test_certificates.py`.

Catalogue entry #1 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s)
and the first method of wave 3 (simulation functions). It is the first method in ddma whose
relation is proved by a **certificate** (a Lyapunov-like function found by solving linear
matrix inequalities), and the first whose abstraction may ignore inputs.

## Status

- MATLAB: planned (full parity, later stage); needs an SDP solver in MATLAB, or the Lyapunov variant only.
- Comparison: registered (`ddma.approximate_bisimulation.k10`, `ddma.approximate_bisimulation.k20`, `ddma.approximate_bisimulation.k30`, `ddma.approximate_bisimulation.k40`).

## Problem

Two linear systems with constrained inputs and initial states, in continuous time,

$$\dot x_i = A_i x_i + B_i u_i,\quad y_i = C_i x_i \in \mathbb R^p,\quad u_i(t) \in U_i,\quad
x_i(0) \in X_{0,i},\qquad i = 1, 2.$$

The inputs are **internal** (disturbances): each system's input is part of its
non-determinism, nobody chooses it. Each system is read as a metric transition system whose
transitions are labelled by the elapsed time $t$ (preprint Sec. 3). Find the smallest
$\delta$ for which the two are approximately bisimilar: every output trajectory of one stays
within $\delta$ (Euclidean norm) of some output trajectory of the other at every time of the
matched transitions (Thm. 2.5; with a shared input, at all times).
In particular $\mathrm{Reach}(\Delta_1) \subseteq \mathrm{Reach}(\Delta_2) \oplus \delta\mathbb B$,
so a safety check on a small system decides one on a large system with the unsafe set grown
by $\delta$.

## Relation

A $\delta$-approximate bisimulation relation (preprint Def. 2.3; `girard2007approximation`
preprint Def. 4.22): related states have outputs within $\delta$, and every transition of either side
is matched by a transition of the other with the **same time label** to a related pair. In ddma:
relation kind `simulation`, two-sided, output match {class}`~ddma.core.Distance` with
`norm="2"`, witness the level set $\{V \le \delta\}$
({class}`~ddma.methods.approximate_bisimulation.LevelSetWitness`), no interface (inputs internal; with
`matching="same_input"` the interface {class}`~ddma.core.SameInput` records that both systems
receive the same input, which the projection uses). What transfers: verification of
properties robust to $\delta$, both ways.

## Main results (R-0040)

Joint state $z = (x_1, x_2)$, $A = \operatorname{diag}(A_1, A_2)$, $C = [C_1, -C_2]$,
$\bar B_1 = [B_1; 0]$, $\bar B_2 = [0; B_2]$, $\|z\|_M = \sqrt{z^\top M z}$.

- **Truncated quadratic bisimulation function** (Thm. 4.6). If

  $$M \succeq C^\top C, \qquad A^\top M + M A + 2\lambda M \preceq 0 \ (\lambda > 0),$$

  and $\alpha$ bounds the input terms (4.17)-(4.18), then $V(z) = \max(\|z\|_M, \alpha)$ is a
  bisimulation function. ddma's input term is
  $\alpha = \frac{1}{\lambda}\max\big(\sup_{u_1}\inf_{u_2}\|\bar B_1 u_1 + \bar B_2 u_2\|_M,\ \sup_{u_2}\inf_{u_1}\|\cdot\|_M\big)$,
  an upper bound of the source's that a vertex enumeration and bounded least squares compute
  [elementary, R-0040]. With the same input on both sides it is the source's
  $\alpha_s = \frac1\lambda\sup_u \|(\bar B_1 + \bar B_2)u\|_M$ (5.4).
- **Precision** (Thm. 2.9). $\delta = \max(\alpha, \beta)$ with $\beta$ the value of the game
  $\max(\sup_{x_1}\inf_{x_2}, \sup_{x_2}\inf_{x_1})\|z\|_M$ over the initial boxes, or for a
  projection with paired initial states $x_2(0) = H x_1(0)$ the source's
  $\beta_s = \sup_{x_1 \in X_{0,1}}\|(x_1, H x_1)\|_M$ (5.5, Thm. 5.3).
- **Projection** (5.1, Alg. 5.4, stable case): $A_2 = H A_1 H^+$, $B_2 = H B_1$, $C_2 = C_1 H^+$,
  $U_2 = U_1$, $X_{0,2} = H X_{0,1}$.

**Existence** (Prop. 4.8, Cor. 4.9): for asymptotically stable $A_1$, $A_2$ and every small
enough $\lambda$, such an $M$ exists (Lyapunov equation), so stable constrained linear systems
are always approximately bisimilar.

## Algorithm in ddma

1. **Certificate** ({func}`ddma.numerics.certificates.quadratic_decay_certificate`): choose $\lambda$
   below the stability margin $-\max\operatorname{Re}\operatorname{eig}A$. Either
   `method="lyapunov"`: $M = C^\top C + N$ with $(A + \lambda I)^\top N + N(A + \lambda I) = -Q_+$,
   $Q_+$ the positive part of $(A + \lambda I)^\top C^\top C + C^\top C(A + \lambda I)$ (proof of
   Prop. 4.3 / 4.8; the paper's fast variant), or `method="sdp"`: minimise a linear objective
   over the LMIs with CVXPY (default for a projection the trace of
   $Q_s = [I\ H^\top] M [I; H]$, as Sec. 5 suggests, which does not depend on the basis of the
   reduced state; else the trace of $M$; `objective="precision"`
   minimises $\delta^2$ itself when the inputs are shared and the initial box has at most 4,096
   vertices: one linear constraint per vertex, ddma's choice). Every $M$ is then **checked
   independently** by eigenvalues (relative tolerance $10^{-9}$), whatever produced it.
   For a projection with $H A_1 = A_2 H$ (every spectral projection) and one of these two
   objectives the program is solved **on the pairs** $(x, H x)$ only, which a shared input never
   leaves, and the matrix found is extended to all pairs (R-0040). On all pairs the best value
   need not be attained, and the solver can stop early, at a value that depends on the processor
   (0.053 to 0.089 in Sec. 6.1 with $k = 7$, against 0.034 on the pairs). When $C_1 - C_2 H$ is so
   small that rounding in $M$ would change $\delta^2$ by more than 1 %, all pairs are used.
2. **Rate.** The paper leaves $\lambda$ to the user ("the larger $\lambda_s$, the better",
   Sec. 5); ddma tries 12 rates over the admissible interval (denser near its end) and keeps
   the smallest $\delta$.
3. **Input term, then the initial-state game** as above.
4. **Projection basis** ({func}`~ddma.methods.approximate_bisimulation.projection`): `"modal"` (the
   modes with the largest input-output weight $\|C v_i\|\,\|w_i^\top B\| / |\operatorname{Re}\lambda_i|$,
   ddma's reading of the Sec. 5 heuristic "the invariant subspace ... most likely to minimize
   (5.4) and (5.5)"), `"dominant"` (largest real part, `girard2007approximation` Sec. 8.2),
   `"balanced"` (balanced truncation, which the paper says does worse) or a given $H$. The
   spectral projection is taken along the invariant complement, so $H A_1 = A_2 H$ exactly.

**Discrete time** (ddma's analogue, [elementary], R-0040): $A^\top M A \preceq \rho^2 M$ with
$\rho < 1$ and $\alpha$ divided by $1 - \rho$ instead of $\lambda$; the guarantee is then marked
`new_unproven` (no published source), as is the minimax input term for two different input sets.

## Guarantee

{meth}`~ddma.methods.approximate_bisimulation.ApproximateBisimulation.as_abstraction` returns a
{class}`ddma.core.Abstraction` with the relation guarantee, *published*
(`girard2007constrained` Thm. 4.6, 2.8, 2.9, 5.3, R-0040) only in the paper's setting
(continuous time, a projection, same input, paired initial states, rate above 0); every other
use rests on an [elementary] step of R-0040 and is marked new and an
{class}`~ddma.core.ErrorBound` ($\|y_1(t) - y_2(t)\|_2 \le \delta$ for matched runs, Thm. 2.5).
Assumptions: stability (checked), the certificate (checked, margins recorded) and
floating-point rounding (**not certified**, as everywhere in ddma's linear algebra).

## Reproduction (`reproductions/automatica2007_girard.py`)

| item | source | ddma |
|---|---|---|
| Ex. 3.4, game sides | $1/\sqrt2$, $1/2$ | 0.7071, 0.5000 |
| Ex. 3.4, precision | $\delta = 1/2$ | **0.7071** (Thm. 2.9 takes the maximum; literature erratum) |
| Ex. 4.7, $\alpha$ with the printed $M$, $\lambda = 1$ | 1 | 1.0000 (ddma's search over rates: 1.005) |
| TAC Ex. 8.1 | 1 (non-quadratic $V$) | 1.023 (Lyapunov), 1.034 (SDP, trace); reach set in $[-2.02, 6.02]$ vs $[-2, 6]$ |
| Sec. 6.2 heat rod, $k = 10$ | 1.27 | 1.279 |
| Sec. 6.2 heat rod, $k = 20$ | 0.32 | 0.322 |
| Sec. 6.1, $k = 5$ | 2.016 (SDP) / 4.636 (Lyap.) | best invariant subspace: 17.9 (Lyap.), 11.5 (SDP, trace), 8.6 (SDP, precision objective) |
| Sec. 6.1, $k = 7$ | 0.359 (SDP) / 4.072 (Lyap.) | best invariant subspace: 0.413 (Lyap.), 0.035 (SDP, trace), 0.034 (SDP, precision objective); largest simulated error 0.032 |

The heat rod's diffusivity is not printed: $0.01$ is inferred from the level of the
paper's Fig. 2 (steady output $u/(9 \cdot 0.01) = 11.1$-$12.2$); with 101 interior nodes
($h = 1/102$) the source and the sensor sit exactly on nodes 34 and 68, and the reported
precisions are then matched to 1 %. Sec. 6.1's projections (ASILIS heuristic) are not printed,
so its numbers cannot be checked; ddma's spectral projections do worse at dimension 5 and
better at dimension 7. (An orthogonal projection on the same invariant subspaces, tried while
reading, gives 5.47 at dimension 5 with the Lyapunov variant, closer to the reported 4.636; the
paper does not say which projection it uses.)

## Comparison (task `output_verification`, model-reduction track)

`ddma.approximate_bisimulation.k<r>` ($r$ = 10, 20, 30, 40) projects the sampled entry on its
$r$ modes of largest input-output weight, computes one certificate per output (discrete-time
analogue; the per-output bounds hold along one joint run, [elementary]) and widens the exact
range of the projection by the precisions. Quick preset, compared with balanced truncation's
exact-sum peak bound (both hold at all times):

| entry | method | precision (per output) | looseness | decided |
|---|---|---|---|---|
| `building_bds01` | GP07 k10 / k20 / k30 / k40 | 0.058 / 0.017 / 0.010 / 0.0027 | 81 / 25 / 15 / 4.8 | no |
| `building_bds01` | balanced truncation k10 / k40 | 0.0054 / 0.00011 | 8.5 / 1.16 | no / yes |
| `iss_isu01` | GP07 k10 / k40 | (2.1, 4.4, 6.6) / (0.038, 0.079, 0.042) | 7,860 / 97 | no |
| `iss_isu01` | balanced truncation k10 | (0.85, 0.011, 0.023) | 531 | no |

No run is refuted. The Lyapunov certificate of the whole joint system is far looser than
balanced truncation's exact impulse-response sums: a quadratic function decays at one rate
for all modes, so the slowest mode (ISS: $|\lambda| = 0.99997$ per 0.01 s) sets $1/(1-\rho)$ for
every input direction. The method's strengths are elsewhere: it handles **different input sets**
and an abstraction that **ignores inputs** (Ex. 4.7), a **certificate** that is checkable by
anyone, and it is the base of the simulation-function methods of wave 3 (interfaces for
control, Girard and Pappas 2009; incremental stability, Pola, Girard and Tabuada 2008). Anas's
bounded-derivative methods do not apply to this task (grid methods in 48 to 270 dimensions).

## Complexity

Joint dimension $n = n_1 + n_2$. Lyapunov variant: one $n \times n$ Lyapunov (Stein) equation
per rate, $O(n^3)$ (one real Schur form of the joint $A$ is computed once and shared by all
rates and outputs, so each further rate costs a quasi-triangular Sylvester solve and a few
matrix products; the right-hand side's positive part comes from a thin QR of rank $2p$); SDP: an $n \times n$ matrix variable, interior-point cost about
$O(n^6)$ per iteration (the 111-dimensional heat pair takes minutes, the 10-dimensional
examples seconds). Input term: $2^{m}$ input vertices times a bounded least-squares problem.
Initial game: $2^k$ vertices of the non-degenerate initial coordinates, exact up to $2^{14}$,
else the sound bound of R-0040.

## Known issues (literature)

- **Ex. 3.4** (Automatica preprint): the stated precision $\delta = 1/2$ does not follow from
  Thm. 2.9: the two sides of the game are $1/\sqrt2$ and $1/2$ (both computed in the paper), and
  the theorem needs their maximum, $1/\sqrt2$. The reach-set conclusion
  $(-0.5, 8] \subseteq \mathrm{Reach} \subseteq (-1.5, 9]$ must use $1/\sqrt2$. The initial set is
  printed as $-2 \le z_2 \le -3$ (empty); read as $-3 \le z_2 \le -2$. Minor (the method is
  unaffected; the inner inclusion also silently needs the reach set to be connected). Checked against the preprint only; the journal version may differ.
- **Sec. 6.1 / 6.2:** the projections and the heat rod's diffusivity are not printed (results
  only partly checkable).

## Gaps and next steps

- **Unstable systems** (Sec. 4.3: unstable parts related by an exact bisimulation, Lemma 4.10,
  Thm. 4.13): not implemented; refused with a message.
- **Non-quadratic functions** (TAC Ex. 8.1's 1-norm function, sum-of-squares certificates):
  the certificate record is ready for other kinds.
- **Simulation functions with an interface** (Girard and Pappas 2009, catalogue #2), which
  transfer controllers, not only verification: next in wave 3; reuses this module's
  certificates and gives the measured reduced-model controller (R-0038) a certificate-based
  sibling.
- **MATLAB parity**: not done (needs an SDP solver in MATLAB or the Lyapunov variant only).

## Reproduced with our own data

`reproductions/girard2007_own_data.py` (tests `tests/test_girard2007_own_data.py`) reruns the two
safety examples whose data are not printed, with data generated here, and checks the papers'
qualitative claims (details and numbers in the "Reproduced with our own data" table of the
[reproduction report](../guides/reproduction.md)):

- **Automatica Sec. 6.1** (ddma's projections, 16 generated unsafe disks): all claims hold. The
  SDP precision is about half (dimension 5) and a twelfth (dimension 7) of the Lyapunov one;
  dimension 7 is 250 times tighter than dimension 5; at every disk centre some radii are
  proved safe by dimension 7 and not by dimension 5, and smaller radii by both
  ("robustness simplifies verification").
- **TAC Sec. 8.2** (100-dimensional systems generated in a normal and a non-normal random
  family, seeds 0-4, with the stable part of the initial centre scaled by 1, 0.1 or 0): the
  precision bounds the output error on all 30 systems. The paper's Fig. 1 (the 10-dimensional
  approximation proves safety for an unsafe disk smaller than the reach set, the 6-dimensional
  one cannot) appears only when the initial set lies close to the unstable subspace and the
  stable part is normal (4 of 5 systems at scale 0.1, 5 of 5 at scale 0). With the stable
  part of the initial centre of size 1 the deciding disks are 1.5-10.5 times wider than the
  reach set, and for the non-normal family the 10-dimensional precision is often no tighter
  than the 6-dimensional one. With paired initial states the error at time 0 comes from all
  stable modes, so four more modes help only if the initial set has little weight on the
  others. The precision here is the Lyapunov-equation function of the stable complement (the
  unstable parts are identical, hence exactly bisimilar, `girard2007constrained` Sec. 4.3),
  computed in the script with the output map $C_2 = C P$ ($P$ the spectral projector; (5.1)
  takes $C H^+$, which is the same for a normal system) and paired initial states
  $x_2(0) = H x_1(0)$, an upper bound of the paper's game (TAC Thm. 7.9), since ddma's
  `approximate_bisimulation` refuses unstable systems.

The reach sets in that script are numerical (support functions on a time grid, trapezoid
rule), not certified enclosures; the precisions are sound bounds up to floating-point
rounding (not certified, as everywhere in ddma's linear algebra).
