# SCOTS as an outside abstraction tool

**Sources:** `rungger2016scots` (SCOTS tool paper, HSCC 2016; read: Secs. 2-4 and Table 1), `rungger2017scotsv02` (SCOTS v0.2 source code: `Abstraction.hh`, `GameSolver.hh`,
`FileHandler.hh`, `InputOutput.hh`, `UniformGrid.hh`), `reissig2017feedback` (feedback
refinement relations, Thm. VIII.4; the vehicle of Sec. IX-A). **Code:**
{mod}`ddma.tools.abstraction.scots`; drivers `ddma_scots_solve` and `ddma_scots_vehicle`
(C++ sources in `src/ddma/tools/abstraction/scots_cpp/`, compiled against SCOTS by
`build_drivers`); reproduction `reproductions/hscc2016_rungger.py`; workflow
`.github/workflows/outside-tools-scots.yml` (the only place SCOTS runs in CI).

SCOTS computes grid abstractions of sampled nonlinear systems from a growth bound and solves
reachability and invariance games on them. ddma uses it in the "abstraction import" shape of
the synthesis design: SCOTS runs as its own program, files are the interface, and ddma
neither links nor ships SCOTS's code. Three uses:

1. **Import.** A SCOTS transition function becomes a ddma grid abstraction
   (`import_abstraction`), with SCOTS's exact successor cells stored, so every ddma solver,
   refinement and comparison runs on SCOTS's abstraction.
2. **SCOTS as a solver.** Any ddma grid abstraction on a uniform grid is written in SCOTS's
   format (`export_abstraction`) and solved by SCOTS's own reachability or invariance game
   (`solve_with_scots`). Papers that "used SCOTS for the synthesis" (Ajeleye et al. 2023,
   Kazemi et al. 2024) can be reproduced with the same solver.
3. **SCOTS's own abstraction.** `run_vehicle` runs SCOTS's growth-bound abstraction and
   reach-avoid synthesis of the vehicle (the example of the tool paper), for a cross-check
   of ddma's own abstraction of the same system.

## Status

- MATLAB: Python only because SCOTS is an outside C++ tool driven through files; not counted as a MATLAB gap.
- Comparison: planned (batch H4: SCOTS must build its own abstraction of each benchmark).

## What SCOTS computes

The concrete system is the sampled system with period $\tau$ of
$\dot x \in f(x, u) + W$ with inputs held over the period. Cells are
$c + [-\eta/2, \eta/2]$ around the points $c$ of a uniform grid. For each cell centre $c$
and input $u$, SCOTS (`rungger2016scots`, Sec. 2.1, Alg. 1; `Abstraction::compute_gb` of
`rungger2017scotsv02`) computes the radius $r' = \beta(\eta/2 + z, u)$ with the user's growth
bound $\beta$, the centre successor $c' = \varphi(\tau, c, u)$ with the user's integrator,
and takes as successors all cells that meet the box $c' + [-(r' + z), r' + z]$; if the box
is not strictly inside the grid box, the pair gets no successors (it is not used by the
solvers). $z$ is the measurement-error bound (0 by default in the paper's v0.1; $\eta/10^{10}$
by default in v0.2, a guard against rounding). The relation "$x$ lies in the cell" is then a
feedback refinement relation from the sampled system to the abstraction
(`rungger2016scots`, Sec. 2.1, by "a similar line of reasoning as" `reissig2017feedback`
Thm. VIII.4), provided $\beta$ is a growth bound (`reissig2017feedback` Def. VIII.2) on the
cells enlarged by $z$ for the inputs used, solutions exist on $[0, \tau]$, and $\varphi$ is
the exact solution.

The games (`rungger2016scots` Sec. 2.3; `GameSolver.hh`): `solve_reachability_game` is the
least fixed point of "some input has all its successors in the current set", with a
memoryless strategy (one input per state: an input with the smallest worst-case number of
steps to the target found so far);
`solve_invariance_game` is the greatest fixed point, with all valid inputs per state. Both
compute the same sets as ddma's `reach_avoid` and `safety` on the same abstraction.

## Conventions that differ from ddma

| | SCOTS v0.2 | ddma |
| --- | --- | --- |
| Index of a grid point | first coordinate fastest | C order (last fastest); the adapter converts |
| Grid points | integer multiples of $\eta$ in $[lb, ub]$ (`UniformGrid` constructor) | any uniform grid; `UniformGrid.scots` reproduces SCOTS's rule |
| Cell that only touches the reach box | with $z = 0$: omitted at the box's lower end, counted at its upper end (`lb = trunc((left - ll + eta/2)/eta)`, `ub` likewise); with v0.2's default $z > 0$ the box is slightly enlarged, so every cell meeting the closed box counts | counted on both ends (closed cells, `reissig2017feedback` eq. (24)) |
| Pair enabled | reach box strictly inside the grid box | reach box inside the box given to `build_abstraction` (for a centred grid, the box of the cell centres, half a cell inside the grid box) |
| Reachability winning domain in the file | target cells left out (their entry is the "losing" marker) | target cells included; `solve_with_scots` adds them back |

## Guarantee

An imported abstraction rests on the assumption `outside_tool_abstraction`, **not
certified**: SCOTS's centre successors come from the user's integrator (the examples use a
fixed-step Runge-Kutta scheme whose error is not bounded) and the growth bound is the user's;
the tool paper says only "In our case studies, we use a Runge-Kutta scheme" (Sec. 3.2) and
does not discuss integration error (checked, Secs. 2-4), while Thm. VIII.4 of
`reissig2017feedback` needs the exact solution. This differs from
CORA and JuliaReach, whose sets come from methods with published soundness results (see
[outside reachability tools](outside-reachability-tools.md)). The relation is the feedback
refinement of `reissig2017feedback` Thm. VIII.4; disabling the pairs SCOTS gave no
successors keeps it a feedback refinement (Def. V.2, Prop. VII.1) [elementary].

## Reproduction: tool paper, Table 1 (vehicle)

`reproductions/hscc2016_rungger.py` runs the vehicle of `rungger2016scots` Sec. 4.1 with
SCOTS v0.2 (the paper used v0.1 with BDDs). From the paper: $\tau = 0.3$ (5 steps of 0.06,
classical Runge-Kutta assumed: the paper does not state the order) and $\eta = 0.2$ on
$[0, 10]^2 \times [-\pi - 0.4, \pi + 0.4]$ (51 x 51 x 35 grid points by v0.2's rule). Not in
the paper, taken from the SCOTS v0.2 example code: the growth bound (that of
`reissig2017feedback` Sec. IX-A), inputs $\eta = 0.3$ on $[-1, 1]^2$ (49 points), the 15
obstacles and the target; the v0.1 example the paper ran may differ in these. "SCOTS #2"
(obstacles as overflow symbols) empties every pair that starts in an obstacle cell or whose
box meets one (Alg. 1); the script derives it from SCOTS's abstraction on all cells, since
v0.2's `compute_gb` with obstacles removes only the transitions out of obstacle cells (that
count is printed too).

Results (GitHub Actions run of 2026-12-09, SCOTS v0.2 copy at commit 549eda0):

| Run | Transitions (SCOTS v0.2) | Source (Table 1) | Difference | Winning cells |
| --- | ---: | ---: | ---: | ---: |
| SCOTS #1 (obstacles in the synthesis) | 50,509,237 | 37,316,812 | +35.4 % | 48,158 |
| SCOTS #2 (obstacles as overflow symbols) | 23,881,121 | 18,991,758 | +25.7 % | 48,158 |
| v0.2 `compute_gb` with obstacles as avoid (no pairs out of obstacles) | 35,772,302 | - | - | 48,158 |

- **Table 1 is not reproduced** (listed under "Not yet reproduced" in
  {doc}`the reproduction page </guides/reproduction>`): SCOTS v0.2 with the v0.2 example's settings
  gives 35 % more transitions than the paper's v0.1 run. The paper prints neither the input
  grid nor the growth bound, obstacles or integrator, so the v0.1 example's settings
  probably differ; the v0.1 example code was not read. Run times are not comparable
  (2.6 s abstraction and 0.4 s synthesis here against 100 s and 413 s with BDDs).
- **ddma and SCOTS agree exactly.** ddma's own abstraction of the same system on the same
  cells (exact flow instead of Runge-Kutta, closed cells, pairs enabled when the reach box
  lies in the grid box) has exactly 50,509,237 transitions, and 35,772,302 with no pairs out
  of obstacle cells, the same counts as SCOTS, and the same winning set (48,158 cells).
  ddma's reach-avoid solver on SCOTS's imported abstraction gives SCOTS's winning domain in
  all three runs, and SCOTS's solver on ddma's abstraction gives ddma's winning sets
  (`tests/test_scots.py`, tools tests).
- Reissig et al. report 37,266,181 transitions for the same vehicle with a periodic angle
  (their Sec. IX-A; ddma's `reproductions/tac2017_reissig.py`), within 0.14 % of the
  paper's SCOTS #1 count; whether the v0.1 run used a similar grid is not stated.

## Licence and source

SCOTS v0.1 is BSD-3-Clause (Hybrid Control Systems Group, TU Munich; `license.txt` of
`gitlab.lrz.de/hcs/SCOTS`, read 2026-12-09). The authors' v0.2 repository
(`gitlab.lrz.de/matthias/SCOTSv0.2`) is no longer public (sign-in page, API "404 Project Not
Found", 2026-12-09); CI builds a public copy pinned to one commit, which carries no licence
file. The copy has a few comments by its owner in `Abstraction.hh` (marked "mst"); the
algorithm read there is the one of `rungger2016scots` Alg. 1. ddma ships none of SCOTS's
code: its drivers are ddma's own (MIT), written from the papers' equations, and include
SCOTS's headers only when compiled.

## Gaps

- SCOTS v0.1 (BDD version, CUDD) is not wired in; v0.2 sparse covers the same algorithm.
- Only the vehicle has a SCOTS driver for SCOTS's own abstraction; other systems need a
  driver each (their vector field and growth bound in C++). Solving and importing work for
  any system.
- A user-set measurement error $z$ is not stored in SCOTS's files, so the importer cannot
  know it (the relation is then "x lies in the cell", not Reissig's Sec. VI-B relation with
  measurement errors); SCOTS's BDD file format is not read.
- The comparison harness has no SCOTS method: SCOTS's abstraction of a harness entry needs a
  compiled driver per entry, and as a solver SCOTS gives the same sets as ddma's.
