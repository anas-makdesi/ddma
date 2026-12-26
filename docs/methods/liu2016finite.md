# Controllers that read the state with an error (Liu and Ozay; Reissig, Weber and Rungger)

**Sources:** `liu2016finite` (Nonlinear Analysis: Hybrid Systems 22, 2016), read in a copy
of the accepted manuscript on 2026-12-15: Def. 3.1, Thm. 4.1, Thm. 4.2, Sec. 6.
`reissig2017feedback` (IEEE TAC 62(4), 2017), Sec. VI-B: Thm. VI.4, Cor. VI.5, Example VI.6.
**Code:** {mod}`ddma.core.measurement`, with {func}`~ddma.core.build_measured_abstraction`,
{class}`~ddma.core.BoxMeasurement` and {class}`~ddma.core.MeasuredController`. Theory
register: [R-0075](../theory/R-0075.md). Reproduction: `reproductions/nahs2016_liu.py`.
Example: `examples/measured_cruise.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.measured.reading_cells.horizon`).

## System class

The system is $x^+ \in F(x, u)$, or $\dot x = f(x, u)$ sampled with period $\tau$, with the
disturbance inside $F$. The controller does not read $x$. It reads
$\hat y = x_I + v$, where $I$ are the measured coordinates and $v$ lies in a box $V$ of
errors. Coordinates outside $I$ are not measured. Liu and Ozay read the whole state with
$|e| \le \varepsilon$ componentwise, and they also allow a round-trip delay $r$. Reissig et
al. allow any measurement map $P_2$, which may land in a different space.

## Assumptions

The successor oracle must contain every successor of every state of the boxes it is asked
about (as for every grid in ddma). The error box $V$ must contain every error the sensor
makes: this is an assumption on the sensor, which ddma cannot check.

## Abstraction and relation

The abstract state is the cell the controller reads.
- **Start of a step.** The states that may be read in a cell $\Omega$ are the cell widened
  by the error. On an unmeasured coordinate they are the whole range of $X$.
- **End of a step.** Their successors are widened by the error again. Every reading cell
  that meets the widened box is a successor of $\Omega$.
- **Disabled pairs.** A pair whose successors may leave $X$ is disabled.
- **Relation.** "$x$ may be read in $\Omega$", the composition $\hat Q = Q \circ P_2$, is a
  feedback refinement relation (R-0075, item 3).

For a symmetric error box this is the discrete-time counterpart of Liu and Ozay's Def. 3.1
with $\gamma_1 = \gamma_2 = \varepsilon + \eta$, without delay. Their transitions use exact
trajectories between lattice points; ddma uses over-approximating boxes on a grid of
readings (R-0075, item 4).

**Pitfall** (Reissig et al., Example VI.6). Widening only the successors, while the
controller keeps using the cells of the state, is not sound. The start of the step must be
widened too.

## Main results

- Reissig et al. 2017, Thm. VI.4 and Cor. VI.5: a controller of the abstraction for
  $\hat Q$, fed a cell that contains the reading, solves the concrete problem with
  measurement errors.
- Liu and Ozay 2016, Thm. 4.2: the same for LTL without the next operator, in continuous
  time with a delay, under
  $\gamma_1 \ge rM + \varepsilon + \eta$, $\gamma_2 \ge \varepsilon + \eta$ and
  $\delta \ge (r + \Delta) M / 2 + \varepsilon + \eta$.
- The labels: a reading cell is safe, or in the target, only if every state that may be
  read there is. This is done by {func}`~ddma.core.cells_inside` and
  {func}`~ddma.core.label_readings`.

## Guarantee

{attr}`MeasuredController.guarantee <ddma.core.MeasuredController.guarantee>` gives the
claim `SpecificationSatisfied`. From every state whose first reading falls in a winning
cell, the loop that reads with errors keeps the specification. The claim holds at
the sampling instants and is published (R-0075). Between samples, see
{mod}`ddma.core.intersample`.

## Complexity

The cost is the same as a grid on the reading space $X_I + V$, which is smaller than the
state grid when coordinates are left unmeasured. There is one oracle call per reading cell
and input.

## What ddma found

- **Liu and Ozay's threshold is reproduced** (`reproductions/nahs2016_liu.py`). On their
  cruise example a controller exists up to an error of 0.22 and none from 0.23 on. The
  source reports realizable for $\le 0.2$ and unrealizable for $\ge 0.25$. The input grid
  and the reachability method are ddma's own, since the source does not state them.
- **An unmeasured coordinate can make the controller useless** (`examples/measured_cruise.py`,
  case (d)). On the TAC 2024 cruise example, leaving the leader's speed unmeasured lets it
  be anything in [5, 25] m/s at every step for a controller without memory, so the gap may
  change by 14 m per step. No controller exists, while reading the gap with 0.1 m error and
  both speeds keeps 25.3 % of the states (26.8 % with exact readings). Memory of past
  readings recovers part of it ({doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`).
- **The error costs about two cells of margin per step.** An error the size of one gap cell
  (0.5 m on a 0.5 m grid) already leaves no controller on that example.
- **In the comparison** (batch H2, task `output_safety_control`, entries with a reading error
  `sets["V"]`; table on {doc}`reduced-control </methods/reduced-control>`): the reading-cell
  grid with a finite horizon (`ddma.measured.reading_cells.horizon`, robust safe labels,
  {func}`ddma.safety_horizon`) certifies every test state of the two-zone thermal cell read
  with an error of 0.1, and none of the 7-state building (6·4⁶ reading cells are too coarse
  for a 1 °C band, as for the full-state grid with exact readings), where the reduced-model
  controllers of R-0038 / R-0083 certify up to 38 %. On the thermal cell an error of 0.8
  leaves no controller: one input must then suit states at opposite corners of the band.

## Gaps

- Delays shorter than a sampling period: Thm. 4.2 with $r > 0$. Delays of whole periods and lost readings, together
  with measurement errors: [Yang and Ozay 2021](yang2021missing.md).
- Linear or nonlinear output maps, and error sets that are not boxes: the
  {class}`~ddma.core.Measurement` protocol leaves room for them.
- Readings with memory: done in CR-6 step 2, {doc}`majumdar2020abstraction </methods/majumdar2020abstraction>`.
- The "Not yet reproduced" rows in `docs/REPRODUCTION.md` (delays, Fig. 4 map, timings).
