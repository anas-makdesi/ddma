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
- Comparison: registered (`ddma.durations.reach`, task reach_avoid, on the entry pendulum_janssens, the source's pendulum sampled every 0.05 s, and the vehicle reach entries).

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

### Table I, the pendulum (`--pendulum`, quick tier, about 20 s)

The source prints neither the rod length, the speed range, the grid, the input points nor
$\epsilon$. They are in the authors' own Dionysos.jl script (`calbert2024dionysos`; branch
`aj/memoire_update`, commit 5790e93, `utils/Single pendulum nowrapper.jl`): $l = 1$, cells of
width 0.1 centred on $0.1\mathbb{Z}^2$, input points on $(0.3m)\mathbb{Z}$ with $m$ the number
of durations (41 inputs for one duration, 9 for five: about the same number of pairs
$(u, \tau)$, as Sec. IV of the source says), cost $u^2\tau$ ($\epsilon = 0$). The speed range
$|\omega| \le 6$ and the 93 x 119 cells are read off the drawing commands of the source's
Fig. 2. The script's own pendulum problem is not Table I's (its defaults: $U = [-3, 3]$,
$|\omega| \le 10$, target $\pi \pm 30°$, durations 0.1 to 0.5), so it supplies only $l$, the
lattice, the input spacing, $\epsilon$ and the growth-bound matrix; $X$, $U$, $F_1$ and the
durations are the paper's, and $|\omega| \le 6$ rests on the figure alone (119 rows of cells
fit any bound in $[5.95, 6.05)$). With $\epsilon = 0$ the source's Proposition on controllers
from value functions (costs bounded below by a positive number) does not apply; ddma's bounds
hold through the settling order of Algorithm 1 (R-0068). The printed target $[\pi - 17.5/180, \pi + 17.5\pi/180]$ misses a $\pi$; the
figure's 5 x 19 target cells need $\pi - 17.5\pi/180$.

| durations | inputs | reported | ddma, the script's matrix | ddma, sound matrix |
|---|---|---|---|---|
| {0.1} | 41 | infeasible | infeasible | 55.58 |
| {0.15} | 41 | 81.47 | 81.47 | 45.58 |
| {0.2} | 41 | infeasible | infeasible | 43.02 |
| {0.25} | 41 | infeasible | infeasible | 42.30 |
| {0.3} | 41 | infeasible | infeasible | 44.63 |
| all five | 9 | 65.70 | 65.70 | 41.74 |

The script's growth-bound matrix is `SMatrix{2, 2}(0, 1, g/l, 0)`. Julia fills it column by
column, so it is $((0, g/l), (1, 0))$, the transpose of the Lipschitz matrix
$((0, 1), (g/l, 0))$ of Reissig et al. 2017, Thm. VIII.5. Dionysos.jl corrected exactly this
in its pendulum problem on 2026-08-10 (PR 601: "transposing them here silently under-bounds the
velocity radius"). With the script's matrix ddma gets Table I to the last digit; 9 to 16 % of
sampled successors (20,000 random states and inputs per duration) leave its boxes, so that
bound is not a growth bound. With the sound matrix every single duration is feasible and the
mixed set gains only 1 % over the best single duration (0.25 s). The source's conclusion
"single durations infeasible, mixing feasible" rests on the transposed matrix. Closed loops of
the sound mixed controller from the centre and corners of $I_1$ use an effort of 17-22 against
bounds of 38-42.

### In the comparison

`ddma.durations.reach` builds one growth-bound abstraction per duration on the shared reach
grid (durations in base periods of the entry: `setup["duration_steps"]`, else the option
`duration_steps`, else 1, 2, 4), keeps a pair only if the growth-bound boxes at the
intermediate base periods also stay in the grid's domain and miss the avoid cells (ddma's rule,
so the specification holds at every base period, which the harness checks), and solves the least
worst-case time to the target. Its result holds each input for several base periods
(`hold_input`) and states its time bound in base periods (`steps_bound_counts_held`). On
`pendulum_janssens` (full preset: base period 0.05 s, durations 0.1 to 0.3 s, the harness's
aligned 93 x 119 grid on $[-\pi, 2\pi] \times [-6, 6]$, 41 inputs): durations win 67.9 % of the
states with a worst-case time of 2.4 s from the five initial states; one step of 0.05 s
(`ddma.symbolic.flow_bound`, stuttering) wins 1.53 % and none of the initial states; the
optimised cell shapes of Weber et al. (`ddma.cell_shape.flow_bound`) 58.7 % and 5.7 s; no run
violates the specification or its time bound.

## Known issues

- **Table I rests on a transposed growth-bound matrix (MAJOR for the example).** The authors'
  script builds the matrix as `SMatrix{2, 2}(0, 1, g/l, 0)`, which Julia reads column by
  column as $((0, g/l), (1, 0))$, not the Lipschitz matrix $((0, 1), (g/l, 0))$. ddma
  regenerates Table I exactly with the script's matrix, and 9-16 % of sampled successors leave
  its boxes. So 81.47 and 65.70 are not proven bounds. With the sound matrix, in ddma's reconstruction
  of the set-up (the paper's $X$, $U$, $F_1$; $|\omega| \le 6$ from the figure; the exact
  $e^{L\tau}$ where Dionysos integrates $r' = Lr$), every single duration is feasible, so the
  table's "infeasible" rows and the gain from mixing do not carry over. Thm. 1 and the method
  are not affected. Logged in the project's literature errata (entry 120).
- Sec. IV-A prints $F_1 = [\pi - 17.5/180, \pi + 17.5\pi/180] \times [-1, 1]$ (a $\pi$
  missing in the lower end; the figure has the symmetric target) and Table I prints "25" for
  0.25; the speed range, $l$, the grid, the inputs and $\epsilon$ are not printed (entry 121).

## Not implemented yet

- Durations chosen by the system (event-triggered sampling, Sharifi Kolarijani and Mazo 2018)
  and timing-mismatch distances (Deshmukh et al. 2017): room in the core only
  ({func}`ddma.core.duration_choosers`).
- The data-driven variant (Table III; the source itself does not claim soundness), MATLAB.

## Not yet reproduced

Listed in {doc}`/guides/reproduction` ("Not yet reproduced"): Table II's mixed row exactly
(97.2 s; ddma 103.6 s or 96.2 s depending on the guessed grid) and Table III (data-driven,
94.1 s, not sound per the source).
