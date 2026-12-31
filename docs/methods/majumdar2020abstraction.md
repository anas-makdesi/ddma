# Controllers that remember their readings (Majumdar, Ozay and Schmuck)

**Source:** `majumdar2020abstraction` (HSCC 2020), read in arXiv:2002.02687 on 2026-12-15:
Def. 3.1, Thm. 3.2, Def. 3.3, Cor. 3.4, Alg. 1, Prop. 4.1, Alg. 2, Thm. 4.6, Ex. 5.1.
**Code:** {mod}`ddma.core.controller.knowledge`, with {func}`~ddma.core.build_knowledge_abstraction`,
{class}`~ddma.core.KnowledgeAbstraction` and {class}`~ddma.core.KnowledgeController`.
Theory register: [R-0076](../theory/R-0076.md). Reproduction:
`reproductions/hscc2020_majumdar.py`. Example: `examples/knowledge_cruise.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.knowledge.horizon`).

## System class

The system is $x^+ \in F(x, u)$ on a box $X$, with the disturbance inside $F$. The controller
reads $\hat y = x_I + v$ with $v$ in an error box $V$, as in
{doc}`Liu and Ozay </methods/liu2016finite>` and [R-0075](../theory/R-0075.md); coordinates
outside $I$ are not read at all. The source has a finite output set and an output map
$H : X \to Y$; ddma's outputs are the reading cells.

## Assumptions

The successor oracle must contain every successor of every state of the boxes it is asked
about, and $V$ must contain every error of the sensor. Nothing else: no observability or
detectability is assumed (the observer and detector methods of Khaled, Zhang and Zamani need
it; this one does not).

## Abstraction and relation

The source's knowledge-based abstraction (KA, Alg. 1) has as states the sets of states
consistent with an observed history. They are finitely many only in special cases (the
source's Ex. 4.2 shows KA need not terminate). ddma keeps them as **boxes of a knowledge
grid**, rounded outward [elementary, R-0076]:

- **Start.** The first reading's cell $\Omega_0$ gives the box of states that may be read
  there.
- **Step.** The box is split into its knowledge cells along the unmeasured axes (or any
  chosen axes). Each piece's successors are boxed by the oracle. The pieces whose successors
  could produce the next reading cell are kept, and the new box is their hull intersected
  with the states that may be read in that cell. A leader speed that cannot explain the new
  gap reading is dropped this way.
- **Disabled pairs.** A pair whose successors may leave $X$ is disabled.
- **Relation.** The map from a history to the controller's box is a sound abstraction of the
  system of histories in the sense of the source's Def. 3.1 (A1, A2). ddma proves the
  controller's guarantee directly by an invariant: the true state is always in the box
  (R-0076).

Only the boxes reached from the start boxes are built, as KA builds only reached sets.

## Main results

- Majumdar, Ozay and Schmuck 2020, Cor. 3.4: a winning state-feedback controller of a sound
  abstraction of the system of histories $S^*$, applied to the abstract state of the
  history, is a winning output-feedback controller.
- Prop. 4.1: KA is a sound realization of $S^*$ (equal winning sets). Thm. 4.6: the
  partition-refinement form KAM gives sound abstractions at every iteration.
- R-0076 [elementary]: knowledge boxes keep the true state (invariant), so safety,
  reach-avoid and generalized Büchi controllers of the box abstraction, with labels "every
  state of the box is in the set", work on the true system. A blind first input is allowed.

## Guarantee

{attr}`KnowledgeController.guarantee <ddma.core.KnowledgeController.guarantee>` gives
`SpecificationSatisfied`, published (R-0076: the idea is the source's, the box form is an
elementary proof on the register page). It holds at the sampling instants, from every state
that {meth}`~ddma.core.KnowledgeController.guaranteed` accepts.

## Complexity

One oracle call per knowledge cell and input, made once. The number of knowledge boxes is the
cost: every reachable combination of a reading cell and an interval of the unmeasured
coordinates. On the cruise example (gap read on 113 cells, knowledge grid 450 x 90 x 40 lined
up with the reading cells) it is 1 679 020 boxes, 317 766 of them winning: about 11 minutes and
8 GB in Python. A knowledge grid that is not lined up with the readings rounds every reading's
set outward by up to a cell on each side; with 90 x 90 x 30 cells that left no winning box.

## What ddma found

- **The source's Ex. 5.1 is partly reproduced** (`reproductions/hscc2020_majumdar.py`).
  With knowledge cells of 1 (no memory) or 0.03 there is no controller for "visit $y_{00}$
  and $y_{22}$ infinitely often", as in the source. With 0.0667 there is one. With 0.2 and
  0.1 there is none, while the source's KA (sets of size 0.2) has one. The cause is
  ddma's closed boxes. The source's blocks are half-open, so its knowledge sets are too. A
  closed box adds its upper faces, which no true state occupies. A shift moves them onto
  the next block and creates branches the source does not have (finding F-138). Other
  deviations: no wrap-around (stepping out of $[0, 3]^2$ is disabled). The source's grids
  are SCOTS state grids, while ddma's are knowledge grids.
- **Memory recovers a controller on the TAC 2024 cruise example**
  (`examples/knowledge_cruise.py`). With the leader's speed unmeasured, a controller without
  memory exists for no state. With knowledge boxes and one blind first step, the loop is
  guaranteed from 14.9 % of the test states (25.3 % when the leader's speed is read, 26.8 %
  with the exact state). From the first reading alone no state is guaranteed: a leader up to
  20 m/s faster may open the gap past 50 m before the controller can tell. The knowledge grid
  must line up with the reading cells (see Complexity).
- **In the comparison** (batch H2, `ddma.knowledge.horizon`, task `output_safety_control`,
  finite horizon; table on {doc}`reduced-control </methods/reduced-control>`): on the two-zone
  thermal cell read with an error of 0.1, knowledge boxes certify every test state, the same as
  reading cells without memory: when every coordinate is read the memory has little to add.
  The method is not run above 3 state dimensions (knowledge boxes grow like
  $(K^2/2)^{n_x}$), so not on the 7-state building.
- **Estimating and then treating the estimate as a noisy reading fails.** Take the
  leader's speed from two gap readings, with a proven error of 1.69 m/s, and feed it to the
  memoryless construction of [R-0075](../theory/R-0075.md). This gives 0 % even with an
  error of only 0.7 m/s, because that construction pays the error at both ends of each
  step. The knowledge box does not.

## Gaps

- The source's KAM (Alg. 2, partition refinement driven by the game) is not built. Its
  Ex. 5.2 (triangular outputs) and the unbounded system $\Sigma_3$ are not reproduced; see
  `docs/REPRODUCTION.md`.
- Other knowledge families: unions of boxes, zonotopes, and the window of the last $l$
  readings ({mod}`ddma.core.relation.behaviours`).
- Belief distributions (wave 6). Late and lost readings are built: [Yang and Ozay 2021](yang2021missing.md).
- Half-open knowledge boxes (the faces of Ex. 5.1).
- MATLAB parity: not yet.
