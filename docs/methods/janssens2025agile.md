# Steps of different length chosen by the controller (Janssens, Banse, Calbert, Jungers 2025)

Source: Janssens, Banse, Calbert and Jungers, *Agile temporal discretization for symbolic
optimal control*, IEEE CDC 2025, pp. 6649-6654 (`janssens2025agile`, arXiv:2504.03741).
Core change CR-7 (requirement 3, durations and timing). Theory register:
[R-0073](../theory/R-0073.md) (published), R-0074 (new, reviewed).

Decided with Anas (2026-12-15): in this round the **controller** chooses each step's duration
from a finite set $\mathcal{T}$; durations chosen by the system (event-triggered sampling,
Sharifi Kolarijani and Mazo 2018) and distances that allow timing mismatches (Skorokhod,
Deshmukh et al. 2017) get room in the core but are not built.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (batch H3, own thread: needs the pendulum benchmark of the source, Table I, whose rod length, speed range, grid and input points are not printed).

## System class and problem

A continuous-time system $\dot x = f(x, u, w)$ whose input is held over a step. At step $k$
the controller picks $u_k \in U$ and a duration $\tau_k \in \mathcal{T}$ (finite, positive);
$t_{k+1} = t_k + \tau_k$. As a discrete-time system this is eq. (6)-(8) of the source:
inputs $(u, \tau) \in U \times \mathcal{T}$ (eq. (7)) and $x^+ \in F(x, (u, \tau))$, the
states reached after time $\tau$ (eq. (8)). In ddma:
{func}`ddma.core.with_durations` (the time domain records $\mathcal{T}$ and the time scope
is "at the chosen instants $t_k$").

Problem of the source's Sec. IV: least worst-case time to a target with obstacles, i.e. the
optimal control problem of Reissig and Rungger 2019 with running cost $\ell = \tau$ per step
({doc}`reissig2019optimal`; in ddma `cell_costs(..., step=input_durations(abst))`).

## Abstraction and relation

One grid abstraction per duration, all on the same cells; the joined abstraction has abstract
inputs $(p, \tau)$ and the successors of the part of duration $\tau$
({func}`ddma.methods.durations.build_duration_abstraction`,
{class}`ddma.core.StackedTransitions`). If the relation $R = \{(x, q) : x \in X_q\}$ is a
(strict) feedback refinement relation from each time-$\tau$ system to its part, it is one from
the system with durations to the joined abstraction (Thm. 1 of the source; R-0073, published
page with the citation and why it holds for ddma's grids).

## Main results

- Thm. 1: the union over durations is a feedback refinement relation (R-0073).
- Thm. 2 (from Egidio, Lima and Jungers 2022, Thm. 1): the abstract optimal cost is an upper
  bound on the closed-loop cost of the refined controller. ddma uses its own proven bound
  R-0067/R-0068 of the cost core, which covers this case.
- **R-0074 (new, reviewed, ddma's own):** guarantees *between* the chosen instants. Each step
  keeps the speed margin $m^\tau = v^\tau \tau / 2$ of *its own* duration at both ends: its
  start cell and every successor cell stay clear of the unsafe set grown by $m^\tau$. With
  those pairs disabled ({func}`ddma.methods.durations.clear_between_instants`), the relation
  is still a feedback refinement and the trajectory misses the unsafe set at every time, not
  only at the chosen instants (extends R-0065, the one-period version after Liu 2021).

## Guarantee type

Feedback refinement from the system with durations, time scope "at chosen instants
($\tau_k \in \mathcal{T}$)"; with {func}`~ddma.methods.durations.clear_between_instants` "and
between them" with the assumption `speed_bound` (R-0065, R-0074). The time-to-target bound is
a worst case over disturbances.

## Complexity

The joined abstraction has the sum of the parts' transitions; building it costs one grid
abstraction per duration. The solver (Reissig and Rungger's Algorithm 1) runs once on the
joined abstraction.

## Reproduction of the reported results

`reproductions/cdc2025_janssens.py` (in `check_numbers.py`, full tier, about 4 min), Sec. IV-B,
Table II: the vehicle in the maze, worst-case time to the target from one initial point. The
source gives neither the grid nor the input points, and the target, initial point and obstacles
only graphically (Fig. 3). ddma's choice (stated in the script): the path-planning example of
Dionysos.jl as documented (cells of width 0.2, inputs $\{0, \pm 0.3, \pm 0.6, \pm 0.9\}^2$,
initial point $(0.4, 0.4, 0)$), the SCOTS maze obstacles and target, the growth bound of
Reissig et al. 2017.

| durations | reported | ddma, angle not periodic | ddma, angle periodic |
|---|---|---|---|
| {0.2} | infeasible | infeasible | infeasible |
| {0.3} | 138.6 s | 138.9 s | 140.7 s |
| {0.4} | infeasible | infeasible | infeasible |
| {0.5} | infeasible | infeasible | 114.0 s |
| {0.2, 0.3, 0.4, 0.5} | 97.2 s | 103.6 s | 96.2 s |

Every bound is checked by a closed-loop run of the vehicle (74.1 s and 68.8 s for the two
finite rows of the first grid; no obstacle hit). The single durations match on the first grid
and 0.3 s is within 0.2 %. The mixed row is 7 % above the source on that grid and 1 % below
it on the periodic grid, so the source's grid lies between ddma's two guesses. Mixing
durations helps on both grids (by 25 % and 32 %), as the source reports.

Last row of the script: with the per-step margin of R-0074 (margins 0.106 to 0.266 in $x$ and
$y$) the maze has no solution even with all four durations: the margins close its corridors
of width 0.5 or less. In `tests/test_durations.py` a wall that the plain abstraction jumps
over is respected with the margin (bound 17.0 instead of 15.5).

## Not implemented yet

- Durations chosen by the system (event-triggered sampling, Sharifi Kolarijani and Mazo 2018)
  and timing-mismatch distances (Deshmukh et al. 2017): room in the core only
  ({func}`ddma.core.duration_choosers`).
- The data-driven variant (Table III; the source itself does not claim soundness), the
  pendulum example (Table I), a comparison harness entry, MATLAB.

## Not yet reproduced

Listed in {doc}`/guides/reproduction` ("Not yet reproduced"): Table II's mixed row exactly
(97.2 s; ddma 103.6 s or 96.2 s depending on the guessed grid), Table I (pendulum, the length
and grid are not given) and Table III (data-driven, 94.1 s, not sound per the source).
