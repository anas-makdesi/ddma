# CORA and JuliaReach as grid-free verifiers

**Sources:** `wetzlinger2023fully` (CORA's automated tuning for linear systems, IEEE TAC
68(12), 2023; read as arXiv:2209.09321v2 through a text reader: problem statement Eqs.
(13)-(14), Def. 7, Alg. 2 in Sec. IV-B, Prop. 5), `leguernic2010reachability` (support
functions, the `LGG09` algorithm of ReachabilityAnalysis.jl), `althoff2015introduction` and
`bogomolov2019juliareach` (the toolboxes; cited for the tools, not for statements),
`althoff2018archcomp` (the instances and their expected verdicts), the tools' code (CORA
v2026.1.0: `linearSys/reach`, `priv_reach_adaptive`, `outputSet`; ReachabilityAnalysis.jl
0.33) and the ReachabilityAnalysis.jl examples "Building" and "International Space Station"
(settings and the printed BLDF01 value). **Code:** {mod}`ddma.tools.reach.tubes`
({func}`~ddma.tools.reach.cora_linear_tube`, {func}`~ddma.tools.reach.juliareach_linear_tube`,
{class}`~ddma.tools.reach.OutputTube`); comparison methods `ddma.reach_tools.cora.tube` and
`ddma.reach_tools.juliareach.tube` (model track, task `output_verification`); reproduction
`reproductions/archcomp_linear_tubes.py`; tests `tests/test_verification_tools.py`; the real
tools run only in `.github/workflows/outside-tools.yml` (CORA through
`.github/scripts/cora_tube_roundtrip.py`).

The [successor oracles](outside-reachability-tools.md) ask the tools one small question per
grid cell and keep only a box, which wastes what the tools are good at. Here they do what
they are built for: **one reach tube of the whole system over the whole horizon, with no
grid**, in their own set representations (zonotopes in CORA, support functions in
JuliaReach). They join the model-reduction verification track next to ddma's exact linear
range and balanced truncation ([Tran et al. 2017](tran2017order.md)), so ddma's own
methods are compared with two established tools on the same instances.

## Status

- MATLAB: Python only because the tools are driven from Python; MATLAB users can call CORA directly.
- Comparison: registered (`ddma.reach_tools.cora.tube`, `ddma.reach_tools.juliareach.tube`).

## Problem

A continuous-time linear system

$$\dot x(t) = A x(t) + B u(t), \qquad y(t) = C x(t) + D u(t),$$

with $x(0) \in X_0$ and $u(t) \in U$ for all $t$ (boxes; the input may vary arbitrarily in
time, the "F" instances of [althoff2018archcomp]), and a safe output box $Y_{\text{safe}}$
over the horizon $[0, T]$ (the specification's horizon; the tube is asked for all of it). The **tube** of a tool is a sequence of sets
$\hat Y_k \supseteq \{ y(t) : t \in [t_k, t_{k+1}] \}$ (every run, every input signal) whose
time intervals cover $[0, T]$. ddma keeps for each set the interval of each output, i.e. the
support function of the set in the directions $\pm e_i$ of the output space.

- **CORA** ({func}`~ddma.tools.reach.cora_linear_tube`): `linearSys` `reach` with
  `linAlg = "adaptive"`, the automated tuning of [wetzlinger2023fully] (Alg. 2, Sec.
  IV-B): time step, truncation order and zonotope order are chosen so that the Hausdorff
  distance between the computed outer approximation and the exact reachable set stays below
  a bound (Defs. 6-7, Sec. III); for outputs the state bound $\varepsilon_x$ gives at most
  $\varepsilon_x \|C\|_2$ (Prop. 5). CORA reads its option `error` as the bound in the
  **output** space and divides it by $\|C\|_2$ itself (CORA v2026.1.0,
  `priv_reach_adaptive`). The source treats the uncertain input as time-varying around a
  constant offset; CORA moves the centre
  of `params.U` into that offset (as in its own ARCH scripts for the F instances).
  ddma sets `error` to 1 % of the smallest of the finite bounds of $Y_{\text{safe}}$ in
  absolute value and the half-widths of its bounded intervals (option `cora_error`), except
  on the 270-state space station: there $7 \cdot 10^{-6}$ and $5 \cdot 10^{-5}$ exhausted the
  GitHub runner (stopped after 8 and 11 minutes), so ddma uses $2 \cdot 10^{-3}$.
- **JuliaReach** ({func}`~ddma.tools.reach.juliareach_linear_tube`): `LGG09`, the
  support-function algorithm of [leguernic2010reachability], with template directions
  $\pm C_i$ (the rows of $C$) and the tool's default discretisation for dense time
  (`Forward`). Step $\delta$: the tool's documented ARCH settings, $0.004$ for the building
  and $6 \cdot 10^{-4}$ with a sparse matrix exponential for the space station, else
  $\tau/10$ (option `juliareach_delta`).

Both methods are **sound** over-approximations by their published results: CORA's by
[wetzlinger2023fully], Secs. III-IV (the outer approximation contains the exact reachable
set, Def. 7; error terms of Sec. IV-A; Alg. 2), JuliaReach's by [leguernic2010reachability],
Thm. 1 (the sets $\Omega_i$ contain the reachable set on $[i\delta, (i+1)\delta]$ for every
input signal in $U$) and Prop. 4 / Alg. 1 (their support functions). The assumption
`outside_tool_reachability` is therefore certified, with the remaining trust stated: the
matrices given to the tool are the model's, the tool's implementation and floating-point
rounding, and its output, which ddma uses as returned. One step has no published statement
that ddma found: that ReachabilityAnalysis.jl's default discretisation (`Forward`) builds
exactly the $\Omega_i$ of Thm. 1 (the tool documents it as its dense-time model). A result
that misses the exact sampled range therefore *refutes* the run.

## From a tube to the comparison's question

The `output_verification` task checks the **sampled** system (inputs held over a period
$\tau$, the instants $t_j = j\tau$, $j = 0, \dots, N$). ddma takes, at each instant, the hull
of the tube's sets whose time interval contains $t_j$
({meth}`~ddma.tools.reach.OutputTube.at_instants`). These bounds contain the sampled system's
exact range [elementary: a zero-order-hold input is one of the time-varying signals, and
$t_j$ lies in some interval; ddma matches instants to intervals with a relative tolerance of
$10^{-9}$, which only adds sets], so the harness's soundness check against the exact range
applies unchanged. Two extra metrics read the whole tube:

- `proved_safe_dense_time` is 1 when every set of the tube lies in $Y_{\text{safe}}$: a
  proof of the source's continuous-time instance, stronger than the task's verdict;
- `dense_time_margin` is the smallest distance from the tube's overall bounds to a finite
  bound of $Y_{\text{safe}}$ (negative when the tube leaves it).

`looseness` (summed widths over the exact sampled ones) therefore also counts what the
stronger question costs: the tube covers the times between the instants and every input
signal, not only held inputs.

**Outer bounds only.** A tube cannot prove a violation, so the violated instances (BDU01,
ISU01) stay *undecided*. CORA's `verify` (outer and inner approximations,
[wetzlinger2023fully], which also returns a falsifying run) and inner approximations are the
natural next step; they need the task to accept a verdict or a counterexample in continuous
time.

## Results

GitHub Actions, workflow `outside-tools.yml` on PR 89 (2026-12-08; CORA v2026.1.0 in MATLAB
R2024b, ReachabilityAnalysis.jl 0.33), all four ARCH entries, horizon 20 s, checked at the
2,001 instants of the 0.01 s sampling. "Peak" is the largest bound of the checked output over
the whole tube (all times); the exact sampled peaks are $4.412 \cdot 10^{-3}$ (building $y_1$)
and $5.98 \cdot 10^{-4}$ (space station $|y_3|$). Looseness: summed widths at the instants
over the exact sampled widths. Tool time: the tool's own run, without MATLAB or Julia start.

| entry (limit, expected) | tool | sets | peak (all times) | verdict | looseness | tool time |
|---|---|---|---|---|---|---|
| building BDS01 ($5.1 \cdot 10^{-3}$, safe) | CORA | 19,923 | $4.457 \cdot 10^{-3}$ | safe (all times) | 1.006 | 58 s |
| | JuliaReach | 5,000 | $4.860 \cdot 10^{-3}$ | safe (all times) | 1.359 | 3.4 s |
| building BDU01 ($4 \cdot 10^{-3}$, violated) | CORA | 24,150 | $4.457 \cdot 10^{-3}$ | undecided | 1.006 | 76 s |
| | JuliaReach | 5,000 | $4.860 \cdot 10^{-3}$ | undecided | 1.359 | 3.6 s |
| space station ISS01 ($7 \cdot 10^{-4}$, safe) | CORA | 1,230 | $9.32 \cdot 10^{-4}$ | undecided | 1.344 | 29 s |
| | JuliaReach | 33,334 | $6.906 \cdot 10^{-4}$ | safe (all times) | 1.102 | 5.9 s |
| space station ISU01 ($5 \cdot 10^{-4}$, violated) | CORA | 1,230 | $9.32 \cdot 10^{-4}$ | undecided | 1.344 | 29 s |
| | JuliaReach | 33,334 | $6.906 \cdot 10^{-4}$ | undecided | 1.102 | 5.9 s |

No run misses the exact sampled range (JuliaReach's space-station bounds touch it within
$2 \cdot 10^{-19}$ relative, rounding, below the harness tolerance $10^{-9}$).

- **JuliaReach reproduces its documented BLDF01 result**: peak $0.0048602388967852\ldots$ in
  dense time, the value printed in the ReachabilityAnalysis.jl example "Building"
  ($0.004860238896785211$; same algorithm, step and direction), checked to $10^{-6}$.
- **Both safe instances are proved for all times and every input signal** by JuliaReach;
  CORA proves BDS01 with the tightest tube (0.6 % above the exact sampled range at the
  instants, although it covers every time and every input signal).
- **CORA's tube on the space station** is limited by the CI runner: the accuracy that ISS01
  needs (its margin is about $10^{-5}$) was not reachable there (see the settings above), so
  ISS01 stays undecided for CORA's tube. CORA's own ARCH route for this instance is its
  verification algorithm (`verify`, support functions in the specification directions,
  [wetzlinger2023fully]), not a full tube; wiring it in is listed below.
- **Against ddma's own methods** (table on the [balanced truncation](tran2017order.md) page):
  the exact sampled range decides all four instances at the instants in about 0.02 s
  (building) and 0.09 s (space station), but only at the instants and for held inputs; the
  tools' tubes answer the source's continuous-time question, at the cost above. Balanced
  truncation with the horizon error range decides ISS01 from order 20 at the instants.

## Complexity

One tool run over the horizon (CORA: $K$ adaptive steps of zonotopes in $n_x$ dimensions;
JuliaReach: $T/\delta$ steps, $2 n_y$ support functions each), plus $O((K + N) n_y)$ for the
instants. No grid, so the cost does not grow exponentially with $n_x$; the 270-state space
station is a single run.

## Known gaps

- Disturbances and nonlinear systems are not passed to the tools yet (the nonlinear ARCH
  entries, e.g. Laub-Loomis, need an `output_safety` entry with a simulation-based check).
- No falsification, so no tool decides a violated instance (see above); CORA's `verify`
  (verdict plus falsifying run) would also decide ISS01 at low cost.
- No MATLAB parity: the MATLAB side could call CORA directly.

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the results of `wetzlinger2023fully` on the ARCH linear instances (CORA's `verify` is not wired in).
