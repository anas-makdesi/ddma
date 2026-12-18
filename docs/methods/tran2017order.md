# Balanced truncation as an abstraction (Tran, Nguyen, Xiang and Johnson 2017)

**Source:** `tran2017order` (Discrete Event Dyn. Syst. 27(2):443-461, 2017), read in full as
arXiv:1602.06417 (HTML version, including the appendix of proofs) on 2026-12-08: Defs. 1-7,
Secs. 3.1-3.4, Thms. 1-3, Lemma 1, Prop. 1-2, Lemmas 2-4, Sec. 6, Tables 2-4. The journal
version was not compared with the preprint. Benchmark data: `chahlaoui2002collection`.
**Code:** {mod}`ddma.methods.reduction` ({func}`~ddma.methods.reduction.balanced_truncation`,
{func}`~ddma.methods.reduction.peak_error_bound`, {func}`~ddma.methods.reduction.tran2017_bound`,
{meth}`~ddma.methods.reduction.BalancedTruncation.as_abstraction`); output match
{class}`ddma.core.Distance`; MATLAB `ddma.balanced_truncation`, `ddma.hankel_singular_values`,
`ddma.peak_error_bound`, `ddma.tran2017_bound`, `ddma.as_abstraction(bt, ...)`, `ddma.box_image`
(parity test `matlab/tests/run_reduction_tests.m`); reproduction `reproductions/deds2017_tran.py`; tests
`tests/test_reduction.py`.

This is the first *continuous* abstract system in ddma that is not a set-valued model: a
reduced linear system with fewer states, related to the full system by an approximate
bisimulation whose precision is a bound on the output error at all times. It is the catalogue's
method #3 (wave 2 of the abstraction-methods plan).

## Status

- MATLAB: ported (`ddma.balanced_truncation`, `ddma.peak_error_bound`, `ddma.tran2017_bound`; the comparison entries stay Python only).
- Comparison: registered (`ddma.reachability.exact_linear_range`, `ddma.reduction.balanced_truncation.k10`, `ddma.reduction.balanced_truncation.k10.horizon`, `ddma.reduction.balanced_truncation.k20`, `ddma.reduction.balanced_truncation.k20.horizon`, `ddma.reduction.balanced_truncation.k30`, `ddma.reduction.balanced_truncation.k30.horizon`, `ddma.reduction.balanced_truncation.k40`, `ddma.reduction.balanced_truncation.k40.horizon`).

## System class

A linear time-invariant system, continuous time ([tran2017order] Def. 1) or discrete time
(ddma's extension):

$$\dot x = A x + B u \quad (\text{or } x^+ = A x + B u), \qquad y = C x + D u,$$

$x \in \mathbb R^{n_x}$, $u \in U$ a box, $y \in \mathbb R^{n_y}$, initial states in a box
$X_0$; $A$ asymptotically stable (Hurwitz, or spectral radius below 1). The source has
$D = 0$; a feedthrough $D$ is kept unchanged in the reduced model, so it cancels in the error.
A disturbance input or an affine term is refused for now.

## Reduced model (balanced truncation)

[tran2017order] Sec. 3.1 (after Moore 1981, not re-read): the Gramians $W_c$, $W_o$ solve
$A W_c + W_c A^\top + B B^\top = 0$ and $A^\top W_o + W_o A + C^\top C = 0$, the Hankel
singular values are $\sigma_i = \lambda_i(W_c W_o)^{1/2}$, ordered decreasingly, and a balancing
transformation $\tilde x = H x$ makes both Gramians $\Sigma = \operatorname{diag}(\sigma_i)$.
The reduced model of order $k$ keeps the first $k$ balanced states (eq. (2)):
$A_r = \tilde A_{11}$, $B_r = \tilde B_1$, $C_r = \tilde C_1$, and pairs initial states by
$x_r(0) = S H x(0)$, $S = (I_k\ 0)$.

ddma computes it in the square-root form: with $W_c = L_c L_c^\top$, $W_o = L_o L_o^\top$ and
the singular value decomposition $L_o^\top L_c = U \Sigma Z^\top$,

$$W = L_o U_k \Sigma_k^{-1/2}, \quad V = L_c Z_k \Sigma_k^{-1/2}, \quad
A_r = W^\top A V,\ B_r = W^\top B,\ C_r = C V,\ x_r(0) = W^\top x(0).$$

$W^\top V = I$, and when the Gramians are nonsingular $W^\top$ and $V$ are the first $k$ rows of
a balancing transformation and the first $k$ columns of its inverse, so this is eq. (2) up to
the signs of the states (when $\sigma_1, \dots, \sigma_k$ are distinct; otherwise up to an
orthogonal change of the states of each repeated value) **[elementary]**. The formulas need no
full-rank Gramians, but with singular Gramians there is no full balancing transformation to
compare with. In continuous time the reduced Gramians are both
$\Sigma_k$ (leading blocks of the balanced Lyapunov equations) [elementary; tested]. In discrete
time ddma uses the discrete Lyapunov equations $A W_c A^\top - W_c + B B^\top = 0$, and so on;
no a priori property of discrete-time balanced truncation is used: stability of the reduced
model is checked, and the error bound below is computed afterwards for whatever reduced model
results. ddma refuses an order with $\sigma_k$ numerically zero or $\sigma_k = \sigma_{k+1}$
(non-unique truncation).

## Abstraction and relation

**Output abstraction** ([tran2017order] Def. 3): the reduced model is a $k$-dimensional
output abstraction with error bound $\varepsilon \in \mathbb R^{n_y}_{\ge 0}$ (the source writes
$\delta$; ddma keeps $\delta$ for stochastic relations) if for every $x(0) \in X_0$ and every
input there is $x_r(0)$ with $|y_i(t) - y_{r,i}(t)| \le \varepsilon_i$ for all $t \ge 0$ and every
output $i$. The bound is componentwise, as Tran et al. use it (Remark 3, Lemmas 2-3).

**Relation.** [tran2017order] Prop. 1 states that the full and reduced systems are approximately
bisimilar with precision $\|\varepsilon\|$ (Def. 7, after Girard and Pappas), without stating
the relation and with a proof that only bounds the output distance. ddma uses **R-0030**
(new, reviewed): when both systems receive the *same* input and start from paired initial
states $x_r(0) = \pi(x(0))$, a bound that holds at the end of every joint run makes the set of
jointly reachable pairs

$$R_\pi = \{(x(t), x_r(t)) : x(0) \in X_0,\ x_r(0) = W^\top x(0),\ \text{same inputs up to } t\}$$

an $\varepsilon$-approximate simulation from $T_c$ to $T_a$ with the same input on both sides,
its inverse an $\varepsilon$-approximate simulation back (so the systems are approximately
bisimilar; abstract initial set $W^\top X_0$, onto by definition), and an $\varepsilon$-approximate
alternating simulation from $T_a$ to $T_c$ (the concrete input chosen equal to the abstract
one). R-0030 is stated with a metric; the componentwise bound is the metric
$\max_i |y_i - y'_i| / \varepsilon_i$ with precision 1 (the precision function of R-0030 allows
it) [elementary]. Its hypotheses are enforced on the records the abstraction holds: the concrete
state space must be all of $\mathbb R^n$ (every input enabled everywhere), both systems get the
input set $U$, and the initial sets $X_0$ and $W^\top X_0$ ({class}`~ddma.methods.reduction.BoxImage`).
$X_0$ defaults to the system's declared initial box ($\{0\}$ when none is declared); a bound
computed for another truncation, a user output map and measurement noise are refused.
The relation is not computable as a set: the record has `witness=None`. With a feedthrough
$D \ne 0$ the output depends on the input, so the outputs compared are $y = Cx + Du$ and
$y_r = C_r x_r + D u$ under the shared input. In ddma:
`Relation("simulation", left="concrete", output_match=Distance(), precision=Precision(eps),
interface=SameInput(), two_sided=True)`, with guarantees citing [tran2017order] and R-0030
(status `new_unproven` in code until R-0030 is published).

*Continuous time.* R-0030 is stated for transition systems (discrete steps). A bound that holds
at every time holds at every sampling time, so for any period $\tau$ it applies to the
time-$\tau$ sampled systems whose inputs are the input curves on one sampling interval; that is
how ddma reads the continuous-time relation (an assumption `continuous_time` on the guarantee).

*What transfers.* Safety and other properties of outputs transfer with the bloating of
[tran2017order] Lemmas 2-3 (polytopes, ellipsoids): verified on the reduced model with the
specification shrunk by $\varepsilon$, they hold for the full system; violated with it grown by
$\varepsilon$, they are violated. Controllers: R-0030 gives an alternating simulation with the
reduced model run *as controller memory* (fed with the applied inputs), not a feedback
refinement relation in general.

The energy bound of balanced truncation ($\|G - G_r\|_{H_\infty} \le 2 \sum_{j > k} \sigma_j$)
bounds the output error per unit input energy; it gives a different relation (a summed
simulation function, not a pointwise relation) and is not implemented yet. Nothing here
precludes it: it would be another `PeakErrorBound`-like record and another relation kind.

## Error bounds

Write $(\bar A, \bar B, \bar C)$ for the error system with state $(x, x_r)$:
$\bar A = \operatorname{diag}(A, A_r)$, $\bar B = (B; B_r)$, $\bar C = (C, -C_r)$; its output is
$y - y_r$ ([tran2017order] Sec. 3.2, the augmented system).

### Tran et al., continuous time (`method="tran2017"`)

$\varepsilon_i = e_{1,i} + e_2$ (eq. (4)):

- **Thm. 3** (input part): $|e_{2,i}(t)| \le \|g - g_r\|_1 \, \|u\|_\infty$ with the
  impulse-response ($L_1$) error $\|g - g_r\|_1 = \int_0^\infty \bar\sigma(g(t) - g_r(t))\,dt$.
  Tran et al. print $\|g - g_r\|_1 \le 2 \sum_{j=k+1}^{n} (2j - 1) \sigma_j$, quoted from
  Obinata and Anderson (a book ddma has not read). The published bound of Lam and Anderson
  [lam1992l1] (Cor. 3.1; Rem. 3.2 for Hankel singular values with multiplicity, counted
  repeatedly) is $2 \sum_{j=k+1}^{n} (4j - 3) \sigma_j$, about twice as large; **ddma uses
  it by default**, and Tran's constant only on request (`constant="tran2017"`, recorded as the
  uncertified assumption `l1_impulse_bound`) and to reproduce Table 4. Since the $L_1$ norm is
  of the largest singular value of the impulse response, the bound holds for the Euclidean
  norm of the output error when $\|u\|_\infty = \sup_t \|u(t)\|_2$; ddma takes the largest
  Euclidean norm of a point of $U$ (Table 4 used 1 for all benchmarks). Zero Hankel singular
  values (a non-minimal realization, excluded by Lam and Anderson's $\sigma_n > 0$) add
  nothing, since the truncation equals that of a minimal realization [elementary].
- **Thm. 1, corrected** (initial-state part): $|e_{1,i}(t)| \le \|\bar C_i\| \sup_{x_0 \in X_0}
  \|\bar x_0\|$ with $\bar x_0 = (H x_0, S H x_0)$ and $\bar C = (C H^{-1}, -C_r)$. The printed
  statement has $\lambda_{max}(\bar C_i^\top \bar C_i) = \|\bar C_i\|^2$ in place of
  $\|\bar C_i\|$. Proof (the source's, with the root): adding the two balanced Lyapunov
  equations gives $(\tilde A + \tilde A^\top) \Sigma + \Sigma (\tilde A + \tilde A^\top) = -B
  B^\top - C^\top C \preceq 0$, so $\tilde A + \tilde A^\top \preceq 0$ (a Lyapunov equation with
  the stable matrix $-\Sigma$); the same holds for $A_r$ (leading block), hence
  $\|\bar x(t)\| \le \|\bar x_0\|$ for the free motion, and $|e_{1,i}| = |\bar C_i \bar x| \le
  \|\bar C_i\| \|\bar x_0\|$. The source's Lemma 5 asks $A + A^\top \prec 0$ strictly but only
  $\preceq$ is shown; non-strict is enough for $\|\bar x(t)\| \le \|\bar x_0\|$. The supremum is
  bounded componentwise (Sec. 3.4). This needs the full balancing $H$, so nonsingular Gramians;
  ddma refuses otherwise and checks $\tilde A + \tilde A^\top \preceq 0$ numerically.

### ddma's exact-sum bound, discrete time (`method="exact_sum"`) [elementary]

Let $\phi_i(t) = \bar C_i \bar A^t$, $M = (I; W^\top)$ so that $\bar x_0 = M x_0$, the centres
and radii $x_0 = c_x + \xi$, $|\xi_l| \le r_{x,l}$, $u_s = c_u + v_s$, $|v_{s,j}| \le r_{u,j}$, and
$z_{in} = (I - \bar A)^{-1} \bar B c_u$. Since $\sum_{s<t} \bar A^{s} = (I - \bar A)^{-1}(I -
\bar A^t)$, linearity gives

$$y_i(t) - y_{r,i}(t) = \phi_i(t)(M x_0 - z_{in}) + \bar C_i z_{in}
+ \sum_{s<t} \phi_i(t-1-s) \bar B v_s .$$

By the triangle inequality, with $z_c = M c_x - z_{in}$ and $d_i = \bar C_i z_{in}$,

$$|y_i(t) - y_{r,i}(t)| \le \underbrace{|\phi_i(t) z_c + d_i| + |\phi_i(t) M| r_x}_{\text{states,
constant input}} + \sum_j r_{u,j} \sum_{s \ge 0} |\phi_i(s) \bar B_j|,$$

and $\varepsilon_i$ is the supremum over $t$ of the first term plus the second. For each fixed $t$
the first term plus the partial sum $\sum_{s<t}$ is *attained* (choose the corner of $X_0$ and
the inputs $c_u \pm r_u$ by the signs), so the bound is tight up to the gap between the
supremum of a sum and a sum of suprema; in the reproduction the worst error actually reached is
88 % to 99.7 % of the bound (the bound is at most 14 % above it). The sums run exactly up to a step $K$. For the rest, $P_1$, $P_2$ solve
$A^\top P_1 A - P_1 = -I$, $A_r^\top P_2 A_r - P_2 = -I$, $P = \operatorname{diag}(P_1, P_2)$,
and $\rho$ is the largest generalized eigenvalue of $(\bar A^\top P \bar A, P)$, so
$\|\bar A z\|_P \le \rho \|z\|_P$ with $\rho < 1$. With the dual norm
$\|\phi\|_* = \sup_{\|z\|_P \le 1} |\phi z|$, for $t \ge K$:
$|\phi_i(t) z| \le \|\phi_i(K)\|_* \rho^{t-K} \|z\|_P$, so the first term is at most
$|d_i| + \|\phi_i(K)\|_* (\|z_c\|_P + \sum_l r_{x,l} \|M e_l\|_P)$ and
$\sum_{s \ge K} |\phi_i(s) \bar B_j| \le \|\phi_i(K)\|_* \|\bar B_j\|_P / (1 - \rho)$. These tails
are always added; $K$ grows until they are below `rtol` times the bound. The bound holds for
*any* stable reduced model with $C_r$, $D_r = D$, not only balanced truncation.

Floating-point rounding is not bounded (Lyapunov solutions, eigenvalues, sums): every guarantee
lists the uncertified assumption `floating_point`.

## Guarantee

{meth}`~ddma.methods.reduction.BalancedTruncation.as_abstraction` returns an
{class}`~ddma.core.Abstraction` with two guarantees: `RelationHolds` of the relation above
(sources [tran2017order] Def. 3, 7, Prop. 1 plus the bound's sources; results R-0030) and
`ErrorBound` with the vector $\varepsilon$. Assumptions: stability (checked), the initial pairing
and abstract initial set $W^\top X_0$, shared inputs in $U$, floating point (uncertified), and in
continuous time the sampled reading of the relation.

## Complexity

Gramians and the SVD: $O(n^3)$. Tran's bound: $O(n^3)$ more for the full balancing when
$X_0 \ne \{0\}$. Exact sum: $K$ steps of $O(n_y (n^2 + k^2 + k n))$ (rows propagated through the
two diagonal blocks), $K$ about $\log(\text{rtol}) / \log \rho$; e.g. 1,100-1,200 steps for the
sampled building model. The steps are evaluated in blocks (up to 512 at once; rows still
propagated one step at a time), so the Python overhead per step is gone; the stopping step and
the bound are those of a step-by-step loop (checked by the tests).

## Reproduction (`reproductions/deds2017_tran.py`)

| what (Table 4) | reported | ddma | |
|---|---|---|---|
| Thm. 3, building $k = 25, 15, 6$ | 0.0072, 0.084, 0.21 | 0.00719, 0.0841, 0.211 | reproduced |
| Thm. 3, ISS $k = 25, 10$ | 0.47, 1.7 | 0.472, 1.66 | reproduced |
| Thm. 3, PDE $k = 10, 6$ | 2.7e-11, 5.5e-6 | 2.72e-11, 5.49e-6 | reproduced for $k = 6$; for $k = 10$ the value is at rounding level (another computation of the same singular values gives 2.2e-11); $k = 20, 30$: $\sigma_k$ numerically zero, refused |
| Thm. 3, FOM $k = 20, 15, 10$ | 1.1e-5, 0.0065, 2.2 | 1.1e-5, 0.0065, 2.2 | reproduced |
| Thm. 1, building $k = 25, 15, 6$ | 0.083, 0.078, 0.073 | 0.083, 0.078, 0.073 with the square root; 0.015, 0.013, 0.012 as printed | reproduced with the correction |
| Thm. 1, ISS, PDE, FOM | | Gramians numerically singular (smallest computed $\sigma_i$ zero) | not applicable |
| Thm. 3, helicopter $k = 20, 16, 10$ | 0.0017, 0.029, 1 | 0.0018, 0.029, 1.0 | reproduced (outputs inferred, below) |
| Thm. 1, helicopter $k = 20, 16, 10$ | (0.28, 0.95), (0.28, 0.95), (0.27, 0.93) | (0.28, 0.95), (0.27, 0.94), (0.27, 0.93) | reproduced (outputs inferred) |
| simulation $e_2$ ("mixed bound") | e.g. ISS $k = 10$: 2.4e-5, 5.6e-5, 9e-5 | worst error reached by $t = 20$ s: 1.7e-4, 4.4e-4, 4.0e-4 | **not an upper bound** (see Known issues) |

**Helicopter (reproduced with our own data).** The 28-dimensional helicopter is the SpaceEx
example of Frehse et al. (2011), `frehse2011spaceex`; its matrices $A$, $B$ are taken from ReachabilityModels.jl (MIT
licence; `ddma/benchmarks/data/helicopter.npz`). The paper does not print the output map. Among
all pairs of state coordinates only $y = (x_2, x_3)$ gives Table 4's $e_2$ and $e_1$ (inferred; $x_2$
and $x_3$ are also the coordinates that vary in Table 3's initial box), and with it both columns
match to two digits ($\sigma_{28}/\sigma_1 \approx 5\cdot10^{-9}$, close to ddma's singularity test for Thm. 1, so
some LAPACK builds refuse $e_1$ here). The worst-case input exceeds the simulation-based $e_2$ by 2.2-5 times
(known issue 3); the Thm. 3 bound holds.

The motor-control system of Table 4 is not reproduced: the paper prints no description or
matrices, and its model files (verivital.com/hyst/pass-orderreduction) could not be reached.
Nor are the SpaceEx reachability runs (Table 5) or the switched system (Sec. 5).

## Known issues in the source (literature errata)

1. **Thm. 1 statement lacks a square root** (minor; unsound as printed when
   $\|\bar C_i\| < 1$). The proof and Table 4 use the root. ddma implements the corrected form.
2. **Thm. 1 needs nonsingular Gramians** (minor; a hypothesis the benchmarks violate
   numerically, not an error of the proof): for ISS, PDE and FOM the smallest Hankel singular
   values are zero in double precision, so the full balancing $H$ does not exist numerically;
   Table 4's values there cannot be recomputed.
3. **The simulation-based $e_2$ is not an upper bound (MAJOR).** For $x(0) = 0$ and the input box
   of Table 3, inputs held constant on short steps, switching between the two ends of $U$ by
   the sign of the sampled error impulse response, reach by $t = 20$ s (the paper's
   verification horizon) output errors larger than the reported $e_2$: building 1.2-1.9
   times, ISS $k = 10$ 4.4-7.8 times, FOM 3.7-6.9 times, helicopter 2.2-5 times (outputs inferred); ISS $k = 25$ only on output 1 (2.2
   times). One input was replayed on the two systems separately. $e_2$ bounds the zero-state
   error, so $x(0) = 0$ is the right test. For the ISS the error at $x(0) = 0$ also exceeds the
   bound $\varepsilon = 10^{-3}(0.44, 0.28, 0.30)$ used in the ISS safety verification on
   outputs 2 and 3 (from about $t = 15$ s), so that verification is not established by the
   paper's argument. Covering these factors with the source's bloating $(1 + \gamma)$ would
   need $\gamma \ge 13$ on the ISS. This assumes the reduced model of eq. (2) (truncation); if
   the computation used another reduction (for example MATLAB `balred` with DC matching, which
   is a hypothesis, not stated in the paper), the reported values belong to a different
   reduced model than the one the paper describes. The cause was not found.
4. **Prop. 1 states no relation** (minor): fixed by R-0030 (and the relation is on jointly
   reachable pairs with shared inputs).
5. **Thm. 2** writes $\bar A^\top P + P A$ for $\bar A^\top P + P \bar A$ (typo); Lemma 5 asks a
   strict inequality the proof of Thm. 1 does not show (non-strict suffices) (minor).
6. **Thm. 3:** the vector norm in $\|u\|_\infty$ is not stated (minor; the Euclidean norm
   is the one under the $L_1$ bound of [lam1992l1]). The constant $2j - 1$ is credited to
   Obinata and Anderson and was not verified; the published bound of Lam and Anderson has
   $4j - 3$ (ddma's default). Status: unverified, not shown false.
7. **ISS verdict** (MAJOR for the case study): Sec. 6 calls the full-order ISS safe for
   $|y_3| \le 5 \cdot 10^{-4}$ with Table 3's sets. With inputs varying in time an explicit
   piecewise-constant input (steps of 0.01 s) reaches $y_3 = 5.98 \cdot 10^{-4}$ at 19.2 s, about 20 % over the bound, and the bound is broken from 13.7 s on (harness entry
   `iss_isu01`, test `test_iss_isu01_witness`); the ARCH-COMP 2018 report
   [althoff2018archcomp] lists this instance as unsafe (ISU01) and as safe only for constant
   inputs. The paper does not say its inputs are constant.

## Gaps and next steps

- A sound **continuous-time** bound tighter than Thm. 3 (the exact-sum idea needs a certified
  bound between samples); for now: discretise exactly and use `exact_sum` at the sampling times,
  or use Tran's a priori bound.
- The energy ($H_\infty$) bound and its relation (summed simulation function).
- Disturbance inputs not shared with the reduced model; affine terms.
- Comparison harness, verification: registered on the `output_verification` task (below).
  Control through the reduced model (reduce, abstract the small model with a grid method,
  control the true plant with the reduced model as memory) is the next step of the
  model-reduction track.

## In the comparison harness

Task `output_verification` on the ARCH-COMP 2018 instances (`building_bds01`, `building_bdu01`,
`iss_iss01`, `iss_isu01`; [althoff2018archcomp], models of [tran2016largescale]), sampled exactly
at 0.01 s, horizon 20 s (2,000 steps). Each method returns outer output bounds per step and values
known to be attained; the harness decides safe / unsafe / undecided and checks the result against
the exact range it computes itself ([leguernic2010reachability], Props. 1-2, elementary step).

- `ddma.reachability.exact_linear_range`: the exact range of the full model (reference).
- `ddma.reduction.balanced_truncation.k<r>` ($r = 10, 20, 30, 40$): exact range of the reduced
  model over $W^\top X_0$, widened by the exact-sum peak bound (all times, R-0030).
- `ddma.reduction.balanced_truncation.k<r>.horizon`: the same plus the exact per-step range of the
  output error up to the horizon (`error_range`), no tail.

Attained values: the reduced extreme plus the error bound on the other side (the run that attains
the reduced extreme drives the full system too) [elementary]. Quick preset results (looseness =
summed widths over the exact widths; "-" = undecided):

| entry (expected) | peak k=10 | k=20 | k=30 | k=40 | horizon k=10 | k=20 | k=30 | k=40 |
|---|---|---|---|---|---|---|---|---|
| building BDS01 (safe) | - 8.45 | - 6.56 | safe 2.69 | safe 1.16 | safe 1.22 | safe 1.07 | safe 1.01 | safe 1.00 |
| building BDU01 (unsafe) | - | - | - | unsafe | - | - | unsafe | unsafe |
| ISS ISS01 (safe) | - 531 | - 539 | - 577 | - 578 | - 1.27 | safe 1.13 | safe 1.02 | safe 1.01 |
| ISS ISU01 (unsafe) | - | - | - | - | - | unsafe | unsafe | unsafe |

No run is refuted. Two lessons. (1) On the ISS the all-time peak bound is useless at this step:
the slowest mode has $|\lambda| = 0.99997$, the exact part stops at 20,000 steps and the
Lyapunov tail dominates. A bound on the horizon only is what verification over $[0, 20]$ s needs.
(2) For linear verification a certified error bound costs at least as much as the exact full-order range
(the error system has $n_x + r$ states), so reduction does not save time here; its value is in
control, where full-order grid abstractions are out of reach.
