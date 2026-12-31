# Outside reachability tools as successor oracles (CORA, JuliaReach)

**Sources:** `althoff2015introduction` (CORA toolbox), `althoff2008reachability` (conservative
linearization, CDC 2008; read through a text reader: Secs. II-IV, Prop. 1),
`wetzlinger2021adaptive` (adaptive tuning, CORA's `lin-adaptive` / `poly-adaptive`; not
re-read), `bogomolov2019juliareach` (JuliaReach toolbox), `benet2019taylormodels`
(TaylorModels.jl, validated solutions of ODEs with Taylor models), `geretti2023archcomp`
(ARCH-COMP23 nonlinear report, Sec. 3.4 and Table 4, read through a text reader) and the
tools' own code (CORA v2026.1.0, ReachabilityAnalysis.jl 0.33, JuliaReach's ARCH2023
package `juliareach2023archre`). The two toolbox papers were not re-read for ddma; they are
cited for the toolboxes, not for statements. **Code:** {mod}`ddma.tools.reach`; comparison
methods `ddma.reach_tools.cora.reach` and `ddma.reach_tools.juliareach.reach` (model track,
reach-avoid); reproduction `reproductions/archcomp2023_laub_loomis.py`; workflow
`.github/workflows/outside-tools.yml` (the only place the real tools run in CI; CORA there
through ddma's file protocol inside MATLAB's licensed `run-command`, script
`.github/scripts/cora_roundtrip.py`).

CORA and JuliaReach compute sets that contain the reachable set of a continuous-time system
from a set of initial states. ddma uses them as **successor oracles** (the protocol of
{mod}`ddma.core.bound.oracles`, introduced with [interval reachability](meyer2021interval.md)): for a
cell $[\underline x, \overline x]$ and an input point $u$ held over one period $\tau$, the
tool's set at the time point $\tau$ is replaced by its box hull. CORA's default in ddma is
conservative linearization (`alg = "lin"`) with time step $\tau/10$, 4 Taylor terms,
zonotope order 50 and tensor order 2. The adaptive `lin-adaptive` stopped with an error in
CORA v2026.1.0 on ddma's linear test system and on the bicycle (after CORA's warning "Check
computation for order of abstraction error"; probably components whose linearization error
is zero, such as $\dot x_3$ of the bicycle, which does not depend on the state), so ddma uses
it only where the ARCH scripts do. The oracle then gives a grid
abstraction like every other box-image method.

## Status

- MATLAB: Python only because the tools are driven from Python; MATLAB users can call CORA directly.
- Comparison: registered (`ddma.reach_tools.cora.reach`, `ddma.reach_tools.cora.zonotope.reach`, `ddma.reach_tools.juliareach.reach`, `ddma.reach_tools.juliareach.zonotope.reach`).

## System class

Continuous time, $\dot x = f(x, u, w)$, $x \in \mathbb R^{n_x}$, the input $u$ a point held
constant over $[0, \tau]$, the disturbance $w$ in a box $W$. $f$ is given as expressions
({class}`~ddma.tools.reach.VectorFieldExpression`: $+, -, \times, /$, powers, $\sin, \cos,
\tan, \exp, \log, \sqrt{\cdot}, \arctan, \tanh, \sinh, \cosh$), because the tools need it in
their own language; ddma checks the expressions against the system's Python vector field at
random points before a run ({func}`~ddma.tools.reach.oracle_from_system`). The tools need $f$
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
  so the harness and {func}`~ddma.tools.reach.abstraction_from_system` set it.

## Abstraction and relation

As for every oracle ({func}`ddma.core.bound.oracles.build_oracle_abstraction`): on a grid of closed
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
### Keeping the tool's zonotope

Both tools compute a set that is not a box: CORA's reachable set at $\tau$ is a zonotope
$Z = \{c + G a : a \in [-1, 1]^p\}$ (`althoff2021set`, Def. 3), and JuliaReach's Taylor
model has a zonotope enclosure. Its box hull covers cells the set never reaches (for a
vehicle that turns, the set is a thin slanted shape). With `set_image` (instead of
`box_image`) the oracles also return these zonotopes, order-reduced by the tool itself
(`set_order` generators per dimension, default 10: CORA's `reduce(Z, 'girard', order)`,
LazySets' `reduce_order` for JuliaReach; one zonotope per branch when CORA splits the set);
the box stays the tool's box of its unreduced set. `build_oracle_abstraction(...,
use_sets=True)` then keeps a cell of the box's index box only if it also meets one of the
zonotopes. Both the box and the zonotopes contain every successor (as computed by the tool),
so every successor lies in a kept cell and the relation is still a feedback refinement
[elementary]. The test "does $Z$ meet the closed cell $[l, h]$" is
{meth}`ddma.core.Zonotope.meets_boxes`: the cell is dropped only if some direction $d$
separates them, $|d^\top(b - c)| > \sum_i |d^\top g_i| + \sum_j |d_j| r_j$ with $b$, $r$
the cell's centre and half widths (a separating hyperplane proves the sets disjoint, for any
choice of directions [elementary]). The directions are the axes and the normals of the
hyperplanes spanned by every $n - 1$ of the generators and the axes (the candidate facet
normals of $Z$ plus the cell, both zonotopes); with all of them the test agreed with linear
programming on every case in ddma's tests (1 to 4 dimensions, up to 5 generators); only its
soundness is relied on. The abstraction stores the exact successor rows (`succ_ptr`,
`succ_idx` of {class}`~ddma.methods.symbolic.GridAbstraction`; the index boxes stay as a superset),
and {func}`ddma.safety`, {func}`ddma.reach_avoid` and {func}`ddma.safety_horizon` use them.

{func}`~ddma.tools.reach.abstraction_from_system` takes the core continuous-time record and
returns the {class}`~ddma.methods.symbolic.GridAbstraction` related to `system.discretize(tau)`;
its `as_abstraction()` is the core {class}`~ddma.core.Abstraction` record (relation
`feedback_refinement`).

## Guarantee type

Deterministic: model containment of each box (and of each zonotope), then the feedback
refinement relation. Both tools run methods that are sound over-approximations by their
published results, and ddma counts them as such (the assumption `outside_tool_reachability`
is *certified* in the sense of {class}`ddma.core.Assumption`, as for ddma's own model-based
methods):

- **CORA** (conservative linearization): the Lagrange remainder encloses every linearization
  error, so the computed set over-approximates the reachable set for Lipschitz-continuous
  inputs in $U$ (`althoff2008reachability`, Sec. II for the input class, Sec. IV-A and
  Prop. 1 in Sec. V; $f$ twice continuously differentiable). Order reduction of a zonotope
  over-approximates (`althoff2021set`, Sec. 3.1, after eq. (14)).
- **JuliaReach** (TMJets): validated integration with Taylor models
  (`benet2019taylormodels`), each step's remainder validated by epsilon inflation
  (`bunger2020taylor`); ddma rejects every pair in which the tool logged a warning (a step it
  could not validate). Covered are constant disturbances only, so the assumption is
  certified only when the model's disturbance is constant over each period
  (`constant_disturbance=True`, as for ddma's sampled systems) or $W$ is a single point.

What is trusted, and stated in the assumption: the expression given to the tool is the
model's vector field (ddma checks it against the Python vector field at random points); the
tool's implementation and its floating-point rounding (ddma's own methods are not
outward-rounded either); and the tool's output, which ddma uses as returned without
recomputing it. Where ddma found no published soundness statement, the assumption names
the step: for CORA, its present implementation of the fixed-step algorithm `lin` (the
source is the 2008 method; the toolbox paper `althoff2015introduction` describes CORA);
for JuliaReach, a theorem that TMJets' flowpipe encloses the solution
(`benet2019taylormodels` is an extended abstract that states rigour without a theorem, and
the validation theorem of `bunger2020taylor` has not been read by ddma).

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

`ddma.reach_tools.cora.zonotope.reach` and `ddma.reach_tools.juliareach.zonotope.reach`
are the same runs with the zonotopes kept (above); their metric `box_transitions` is the
transition count of the box alone. They too are not applicable in the quick preset.

### How much the box costs

`.github/scripts/zonotope_vs_box.py` (workflow `outside-tools-zonotopes.yml`, small settings
only) measures it with the real tools: the whole abstraction of the small course on a coarse
grid (both ways, then reach-avoid), and random (cell, input) pairs of the head-to-head grids
of the course and the maze (successor cells per pair with the box and with the zonotope, and
a check that sampled exact successors lie in the kept cells). Results of the first run
(2026-12-08, CORA v2026.1.0 on MATLAB R2024b, ReachabilityAnalysis.jl 0.33; set order 10):

| | CORA, box | CORA, zonotope | JuliaReach, box | JuliaReach, zonotope |
|---|---|---|---|---|
| course 15 x 15 x 11, 9 inputs: transitions | 240,813 | 216,685 (-10 %) | 243,093 | 218,809 (-10 %) |
| course: winning cells (start won) | 70 (no) | 70 (no) | 70 (no) | 70 (no) |
| course grid 25 x 25 x 21, 400 pairs: mean successor cells | 15.15 | 13.95 (-8 %) | 15.07 | 13.90 (-8 %) |
| maze grid 76 x 76 x 41, 400 pairs: mean successor cells | 13.08 | 12.37 (-5 %) | 13.04 | 12.32 (-6 %) |

On these grids the box costs little: the median pair keeps all its cells (cells are small
against the period's motion, so the slanted set still meets most cells of its box), and the
winning set of the coarse course does not change. No sampled exact successor fell outside
the kept cells (0 of 291 x 64 and 366 x 64 samples per tool). Cost: about 0.35 s per pair for
CORA (through `matlab -batch`-style files in CI) and 0.16 s for JuliaReach, so the full
head-to-head grids (330,000 and 4.2 million pairs) are long runs for the comparison phase.
The workflow runs on demand only (Actions tab).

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
  discrete-time systems, hybrid systems; sets other than zonotopes from the tools
  (polynomial zonotopes and Taylor models are enclosed by zonotopes); the time-interval
  sets for safety between sampling times.
- Expressions for the other continuous-time entries (only the bicycle so far).
- MATLAB parity: a MATLAB-side `ddma` oracle that calls CORA directly.

## Not yet reproduced

Listed with the reason and what would unblock it in the "Not yet reproduced" table of the
[reproduction report](../guides/reproduction.md): the other benchmarks and the tools' times in Table 4 of the ARCH-COMP23 report (only the LALO20 widths are checked).
