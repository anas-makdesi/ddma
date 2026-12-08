# Outside reachability tools as successor oracles (CORA, JuliaReach)

**Sources:** `althoff2015introduction` (CORA toolbox), `althoff2008reachability` (conservative
linearization, CDC 2008; read through a text reader: Secs. II-IV, Prop. 1),
`wetzlinger2021adaptive` (adaptive tuning, CORA's `lin-adaptive` / `poly-adaptive`; not
re-read), `bogomolov2019juliareach` (JuliaReach toolbox), `benet2019taylormodels`
(TaylorModels.jl, validated solutions of ODEs with Taylor models), `geretti2023archcomp`
(ARCH-COMP23 nonlinear report, Sec. 3.4 and Table 4, read through a text reader) and the
tools' own code (CORA v2026.1.0, ReachabilityAnalysis.jl 0.33, JuliaReach's ARCH2023
package `juliareach2023archre`). The two toolbox papers were not re-read for ddma; they are
cited for the toolboxes, not for statements. **Code:** {mod}`ddma.reach_tools`; comparison
methods `ddma.reach_tools.cora.reach` and `ddma.reach_tools.juliareach.reach` (model track,
reach-avoid); reproduction `reproductions/archcomp2023_laub_loomis.py`; workflow
`.github/workflows/outside-tools.yml` (the only place the real tools run in CI; CORA there
through ddma's file protocol inside MATLAB's licensed `run-command`, script
`.github/scripts/cora_roundtrip.py`).

CORA and JuliaReach compute sets that contain the reachable set of a continuous-time system
from a set of initial states. ddma uses them as **successor oracles** (the protocol of
{mod}`ddma.oracles`, introduced with [interval reachability](meyer2021interval.md)): for a
cell $[\underline x, \overline x]$ and an input point $u$ held over one period $\tau$, the
tool's set at the time point $\tau$ is replaced by its box hull. CORA's default in ddma is
conservative linearization (`alg = "lin"`) with time step $\tau/10$, 4 Taylor terms,
zonotope order 50 and tensor order 2. The adaptive `lin-adaptive` stopped with an error in
CORA v2026.1.0 on ddma's linear test system and on the bicycle (after CORA's warning "Check
computation for order of abstraction error"; probably components whose linearization error
is zero, such as $\dot x_3$ of the bicycle, which does not depend on the state), so ddma uses
it only where the ARCH scripts do. The oracle then gives a grid
abstraction like every other box-image method.

## System class

Continuous time, $\dot x = f(x, u, w)$, $x \in \mathbb R^{n_x}$, the input $u$ a point held
constant over $[0, \tau]$, the disturbance $w$ in a box $W$. $f$ is given as expressions
({class}`~ddma.reach_tools.VectorFieldExpression`: $+, -, \times, /$, powers, $\sin, \cos,
\tan, \exp, \log, \sqrt{\cdot}, \arctan, \tanh, \sinh, \cosh$), because the tools need it in
their own language; ddma checks the expressions against the system's Python vector field at
random points before a run ({func}`~ddma.reach_tools.oracle_from_system`). The tools need $f$
smooth enough for their method (CORA's linearization: twice differentiable for the Lagrange
remainder of `tensorOrder = 2`, three times when `lin-adaptive` switches to `tensorOrder = 3`;
TMJets: analytic functions of the listed kinds).

Which disturbance signals a box covers depends on the tool:

- **CORA**: $w$ enters as CORA's time-varying uncertain input. The method's source assumes
  input signals that are Lipschitz continuous in time with values in the input set
  (`althoff2008reachability`, Sec. II); constant signals are included.
- **JuliaReach (TMJets)**: TMJets has no time-varying inputs for nonlinear systems. ddma
  appends $u$ and $w$ to the state with derivative zero (constant parameters as states
  [elementary]), so the box covers every **constant** $w \in W$ on $[0, \tau]$ only; the
  assumption says so. `constant_disturbance=True` records that the caller's model holds $w$
  constant over each period: ddma's sampled systems
  ({meth}`~ddma.core.ContinuousTimeSystem.discretize`, the harness's sampled entries) do,
  so the harness and {func}`~ddma.reach_tools.abstraction_from_system` set it.

## Abstraction and relation

As for every oracle ({func}`ddma.oracles.build_oracle_abstraction`): on a grid of closed
cells $q$ and input points $p$, the successors of $(q, p)$ are the cells that meet the
oracle's box; a pair whose box leaves $X$ is disabled. If the box contains $x(\tau)$ for all
$x(0) \in q$ and the covered disturbances, "$x$ lies in $q$" is a feedback refinement
relation from the time-$\tau$ sampled system to the abstraction (`reissig2017feedback`,
Def. V.2; for any box over-approximation the argument of Thm. VIII.4 holds [elementary];
`meyer2021interval`, Sec. 10.1, eq. (10.2)). A pair the tool cannot finish (an error, a step
limit, a flowpipe that does not reach $\tau$) gets the box $\mathbb R^{n_x}$, so it is
disabled and nothing is claimed for it; the run counts such pairs (`tool_failures`). For
JuliaReach, any warning logged during the integration rejects the pair: TaylorModels.jl only
warns, and still keeps the step, when it cannot validate a step (its validation follows
`bunger2020taylor`). For CORA, the box is the hull over every branch of a split reachable set
that reaches $\tau$.
{func}`~ddma.reach_tools.abstraction_from_system` takes the core continuous-time record and
returns the {class}`~ddma.symbolic.GridAbstraction` related to `system.discretize(tau)`;
its `as_abstraction()` is the core {class}`~ddma.core.Abstraction` record (relation
`feedback_refinement`).

## Guarantee type

Deterministic (model containment of each box, then the feedback refinement relation),
**conditional on the tool**: ddma does not check the tools' sets. The assumption
`outside_tool_reachability` records the tool, its settings and the disturbance class covered.
Both tools are meant to be sound over-approximations: CORA encloses the linearization error
by a Lagrange remainder (`althoff2008reachability`, Sec. IV-A and Prop. 1 in Sec. V); TMJets
integrates with Taylor models and interval remainders (`benet2019taylormodels`). Floating
point is whatever the tool does (ddma does not check whether a tool rounds outward). The
assumption is therefore never *certified* (in the sense of {class}`ddma.core.Assumption`):
guarantees from these oracles are conditional on the tool.

## Complexity

One reachability problem of the tool per (cell, input point): $O(|Q|\,|P|)$ tool calls,
each with the tool's own cost (time steps, Taylor and zonotope orders, $n_x + n_u + n_w$
variables for TMJets), plus a one-off start (Julia compiles the vector field; CORA derives
it symbolically). The harness therefore limits the pairs (`max_pairs`, default 2,000).
With `matlab -batch` (no MATLAB Engine) MATLAB starts once per input point.

## Reproduction of the reported results

`reproductions/archcomp2023_laub_loomis.py`: the Laub-Loomis benchmark LALO20 of the
ARCH-COMP23 nonlinear category (`geretti2023archcomp`, Sec. 3.4): 7 states, initial box of
half-width $W \in \{0.01, 0.05, 0.1\}$, horizon 20. Table 4 reports the width of $x_4$ in the
final enclosure: CORA 0.004, 0.047, 0.060; JuliaReach 0.0042, 0.017, 0.033. ddma calls each
oracle once (the initial box, $\tau = 20$) with the tools' settings of the report and of their
own ARCH23 scripts and compares within a factor 2 (tool versions changed since 2023).
CORA's script measures the time-point set at 20, as ddma does. JuliaReach's script measures
the extent of $x_4$ of the zonotope of the last reach set, a short time *interval* ending at
20; ddma's time-point box is never larger, so for JuliaReach the factor-2 test is in effect
one-sided. That Table 4's JuliaReach numbers used the package's coefficient 1.6 (Known issues)
is an inference: the report does not say.

Results in CI (outside-tools workflow, 2026-12-08; CORA v2026.1.0 on MATLAB R2024b,
ReachabilityAnalysis.jl 0.33 on Julia 1.11). Width of $x_4$ at $t = 20$:

| W | Table 4 CORA | ddma CORA | Table 4 JuliaReach | ddma JuliaReach (package model, 1.6) | ddma JuliaReach (report model, 1.5) |
|---|---|---|---|---|---|
| 0.01 | 0.004 | 0.00402 | 0.0042 | 0.00290 | 0.00252 |
| 0.05 | 0.047 | 0.0425 | 0.017 | 0.0145 | 0.0126 |
| 0.1 | 0.060 | 0.0600 | 0.033 | 0.0290 | 0.0252 |

CORA matches Table 4 within 10 %. JuliaReach's time-point boxes are 12 % to 40 % narrower
than Table 4's interval measure, as expected from the one-sided comparison above. One
JuliaReach call takes about 1 s after compilation.

## Comparison (harness)

`ddma.reach_tools.cora.reach` and `ddma.reach_tools.juliareach.reach` run on the bicycle
entries (the vector field of `ddma.benchmarks.vehicle_maze` is known as expressions), on the
grid and input points of `ddma.symbolic.flow_bound` and the continuous-time TIRA methods,
then the reach-avoid fixed point. The quick preset's grids exceed the pair limit, so in CI
the methods are reported as not applicable; the workflow runs the JuliaReach method on a
5 x 5 x 4 grid of the small course (the CORA method needs a licensed MATLAB called from
Python, which CI does not have; CI checks CORA's boxes through the file protocol). Larger runs belong to the comparison phase (long runs on Anas's Mac).

## Known issues

- JuliaReach's ARCH-COMP packages (2020-2024) use $\dot x_7 = 1.8 x_6 - 1.6 x_2 x_7$; the
  benchmark (report Sec. 3.4.1) and CORA have $1.5\,x_2 x_7$. The reproduction runs both
  (literature errata 68).
- TMJets covers constant disturbances only (above).
- ReachabilityAnalysis.jl 0.33 does not parse the equations with `@taylorize` by default
  (`parse_eqs=false`), so the server's `taylorize` option only defines a faster method that
  TMJets may not use (speed only).
- The source of CORA's nonlinear method assumes Lipschitz-continuous input signals; a
  measurable disturbance signal is not covered by the cited statement.

## Not implemented yet

- CORA's and JuliaReach's linear-system methods (zonotope propagation, support functions),
  discrete-time systems, hybrid systems; other set representations than the box hull (the
  oracle protocol allows unions of boxes).
- Expressions for the other continuous-time entries (only the bicycle so far).
- MATLAB parity: a MATLAB-side `ddma` oracle that calls CORA directly.
