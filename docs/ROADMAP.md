# Roadmap

ddma is growing from a toolbox for data-driven abstractions of monotone systems into a
general framework for **systems and the relations between them**: state-space models in
discrete and continuous time, transfer functions, stochastic systems and finite
abstractions, related by (alternating, approximate, stochastic) simulation, bisimulation
and feedback refinement. Today's box-partition methods become one instance of that core,
next to methods from other authors.

This page orders the work into milestones. Each item is sized as **one pull request with one
goal**; its identifier (for example `M1.2`) goes in the pull request title and any
discussion about it (branch names are set by the tooling). The order is a plan, not a promise: items move when a result shows a
better order, and this page is updated in the same pull request that changes the plan.

The **Status** column says where each item stands: *planned* (not started), *in progress*
(a pull request is open; it is linked) or *done* (merged; the pull requests that delivered
the item are linked). Each pull request for a roadmap item updates its own status row: it
sets *in progress* with its link when it opens and *done* in the same pull request before it
merges. Pull requests that only reword the plan (such as
[#14](https://github.com/anas-makdesi/ddma/pull/14) for M1) do not change a status.

## Principles

- **Build concrete, test, then generalize.** A concept enters the core only together with
  two working instances of it (for example a set protocol with boxes *and* zonotopes).
- **Leave room to grow.** When two designs both work, pick the one that closes fewer doors.
  The long-term targets at the end of this page are constraints on every earlier milestone.
- **No silent change of results.** Milestones M0 and M1 change no number that ddma
  computes; the reproduction numbers, the tests and the MATLAB reference files stay valid.
  Any pull request that changes a computed result or a mathematical behaviour says so and
  waits for the maintainer's go-ahead. One M1 exception, approved:
  [#34](https://github.com/anas-makdesi/ddma/pull/34) changed the confidence of estimated
  derivative bounds (and the numbers that depend on it), because the old one did not hold.
- **Python and MATLAB together.** Every feature ships in both languages with the same
  results, checked in CI ([parity](PARITY.md)). Shared numerical work goes into the C++
  core.

## What every pull request brings

Every item below is done only when its pull request has:

1. tests for what it adds, passing CI, and docstrings (Python) or help blocks (MATLAB) on
   every public name;
2. a citation for every mathematical claim, down to the theorem or section, with the full
   reference in `docs/references.bib`; anything without a published source is marked
   **new and unproven**;
3. the notation of the "Notation" section of the Concepts page, extended there when a
   new symbol is needed;
4. for a method taken from a paper, additionally:
   - a **reproduction test** that recomputes the results the paper reports (numbers,
     tables or figures) within a stated tolerance, recorded like the existing ones in
     `reproductions/`;
   - a **comparison** with the methods already in ddma on the shared benchmarks wherever the
     comparison is meaningful, run by the comparison harness (`M0.6`), with the result
     added to the comparison page;
   - a record of the **guarantee** the method gives and the **relation** it establishes,
     once those records exist (`M1.1`).

## M0: Foundations

Goal: references, notation, definitions and benchmarks in place before the core changes.
Docs and additive code only; no computed result changes.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M0.1 | **References.** Add the verified references of the landscape survey, the theory note, the method notes and the benchmark catalogue to `docs/references.bib` (systems and relations, the shortlisted data-driven methods, the tools ddma interoperates with, the benchmark sources). | Every entry checked at the source (DOI, arXiv or publisher page); the bibliography test passes. | done [#7](https://github.com/anas-makdesi/ddma/pull/7) |
| M0.2 | **Notation.** Settle the symbols for the general core and write them into the notation table: `y` is reserved for outputs and the data target $x^+ - g$ gets its own name; $\Delta$ is a transition map and $F$ only a learned set-valued model; relations are sets of (concrete, abstract) pairs; one name each for derivative bounds and for the disturbance. Docs only; the code keywords follow in `M1.6`. | The table covers every symbol used by M1 and by the five shortlisted methods; the docs build. | done [#8](https://github.com/anas-makdesi/ddma/pull/8), [#11](https://github.com/anas-makdesi/ddma/pull/11), [#12](https://github.com/anas-makdesi/ddma/pull/12) |
| M0.3 | **Benchmark suite skeleton.** A `ddma.benchmarks` package: a `Benchmark` record (dynamics, sets, noise, specification, tags, source, reported numbers) and the first entries taken from the existing reproductions (cruise control in its three paper variants, the controlled Lorenz system, the scalar maps). Concrete types for now (callables and boxes); they become core objects in M1. | Each entry cites its source down to the equation, simulates, and agrees with the reproduction scripts; MATLAB has the same entries. | done [#9](https://github.com/anas-makdesi/ddma/pull/9), [#10](https://github.com/anas-makdesi/ddma/pull/10) |
| M0.4 | **Concepts page: definitions.** System, simulation, alternating simulation, feedback refinement and their approximate versions, copied from the sources with definition numbers, and the statement of which relation today's abstraction satisfies (thesis, Theorem 3). | Every definition cites its source and number; open questions (is today's abstraction a feedback refinement relation?) are listed as open. | done [#13](https://github.com/anas-makdesi/ddma/pull/13), [#15](https://github.com/anas-makdesi/ddma/pull/15) |
| M0.5 | **Benchmark entries, deterministic.** Add the remaining deterministic entries of the catalogue (vehicle following, Lotka–Volterra, nonlinear chain, thermal cell, DC-DC boost converter, path planning) and record the open gaps of the others. | As M0.3; a value not stated in the source may be entered only as an inferred value, flagged as inferred in the entry's notes, and gaps that cannot be filled are recorded. | done [#18](https://github.com/anas-makdesi/ddma/pull/18) |
| M0.6 | **Comparison harness.** A script and a docs page that run several methods on the same benchmark and report the same metrics: samples used, model and abstraction size, size of the safe or reach set, run time, and the guarantee. First comparison: the models already in ddma (simulating maps, bounded-derivative models, growth maps, envelopes) on the M0.3 entries. | The page is generated in CI from the harness output; adding a method is one registration call. | done [#19](https://github.com/anas-makdesi/ddma/pull/19) |

Follow-ups from M0, each a small pull request of its own:

- **MATLAB entry point for the comparison harness.** `ddma.comparison` runs in Python only
  so far; MATLAB gets a way to run it and read its results, as the parity rule asks.
- **Assume-guarantee entries in the comparison.** The `acc3d_*` benchmark entries are not
  compared yet; they need a task for assume-guarantee (contract) results.
- **Method prior knowledge into benchmark records.** The prior knowledge the compared
  methods use (monotonicity signs, Jacobian bounds, the disturbance set) lives in
  `ddma.comparison` for now. It moves into the benchmark records once those carry
  assumptions with their origin (M1.1, M1.5), not earlier.
- **Embedding envelope on Lotka–Volterra.** Resolved: the paper's code ran an Euler step
  0.1 (`lotka_volterra_2d_euler`), on which `embedding_envelope` certifies boxes; on the
  printed model (`lotka_volterra_2d`) it certifies none, as the reproduction shows.

Follow-ups from M1:

- **MATLAB names (rest of M1.6).** Done for the struct fields (`w_lo`, `w_hi`, `J_lo`,
  `J_hi`, `R`, old names kept for one release). Left: the positional argument names in the
  MATLAB help text (`Y`, `d_lo`, `d_hi`, `g_lo`, `g_hi`). Smaller leftovers on the Python side: the
  dictionary that `AssumptionMonitor.quarantine()` returns keeps its key `"Y"`, and tutorial
  code still uses local variables named `Y`, `d_lo`, `d_hi` (positional, so it runs unchanged).
- **Relation falsifier in the comparison harness.** `check_relation` (M1.1b) does not run in
  `ddma.comparison` yet. It needs a benchmark simulator with sampled disturbances, an
  `Abstraction` record from each method that states a relation, and a metric for counts of
  refuted moves; too large for the model-contract pull request (M1.2), so a pull request of
  its own.
- **Proven status for the minimal simulating map's abstraction.** Its abstraction equals the
  one of the partitioned simulating map on the same grid (TAC 2024, Sec. II-C, eq. (11)), so
  the published chain of thesis Thm. 3 should carry over with $T_{\text{data}}$ built from the
  partitioned map $\sigma \circ \phi$ (not from $S_m$, for which item 2, the bisimulation,
  does not hold); today the record reports the single
  step $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$, new and unproven, until that argument is
  written out and reviewed.
- **Finite inputs: a source or a proof, and the switched benchmark.** The record of an
  abstraction with a finite input set (M1.3) is new and unproven: it applies the proof of
  thesis Thm. 3 to singleton input cells. A published statement for finite inputs, or a
  reviewed write-up of that argument, would make it published. The boost DC-DC converter
  (`dcdc_boost`, two modes) can then be abstracted with `FinitePointPartition` and enter the
  comparison harness; `ddma.benchmarks.FiniteSet` becomes an alias of `ddma.core.FiniteSet`
  in M1.5. The bisimulation of Thm. 3, item 2 should carry over to finite inputs when g = 0;
  it is not claimed yet.
- **Closed input cells in `CellInputs`.** For grid inputs the interface returns the closed
  cell, but an input on a shared upper face belongs to the neighbouring half-open cell in
  $T_{\text{data}}$, so the step $T_{\text{symb}} \preceq_{AS} T_{\text{data}}$ needs the
  half-open cell (sound towards $T_{\text{sys}}$). Found by the M1.3 math review; finite
  inputs are not affected.

Follow-ups from the M1 milestone review (2026-12-06; small fixes landed in
[#38](https://github.com/anas-makdesi/ddma/pull/38) and
[#39](https://github.com/anas-makdesi/ddma/pull/39)):

- **Harness soundness.** The one-step invariance check draws test states uniformly, so a
  method that ignores the disturbance can pass (the failures sit near the set's boundary): add
  a boundary-focused check. Also: an empty or vacuous result (infinite bounds, empty set)
  still shows a full guarantee; `mu` can be lowered by bounding fewer points; tables use one
  seed; there is no task-level applicability check; `monotone_envelope` runs on no entry and
  no test pins the number of runs per method; the harness writes its guarantee summaries by
  hand instead of deriving them from the core records, and they disagree in places.
  **Done** in [#40](https://github.com/anas-makdesi/ddma/pull/40) (boundary check and
  disturbance-margin search; vacuous/refuted labels; task-level applicability; capability
  checks) and [#42](https://github.com/anas-makdesi/ddma/pull/42) (summaries from the core
  records; `seeds=`; linear entries get exact knowledge, `acc_force_ifac` excluded with its
  erratum as reason; pinned run counts). Decided by the maintainer (2026-12-07) and done
  in [#44](https://github.com/anas-makdesi/ddma/pull/44): the safe set of a well-posed
  safety specification lies inside X (successors are tested against it as specified; the
  task refuses an ill-posed entry: `acc_force_ifac`, and the two `vehicle_*` entries have
  the same shape), and every safety result has the one claim key `specification_satisfied`.
  Done in [#45](https://github.com/anas-makdesi/ddma/pull/45) (maintainer's decision):
  a lower-closed safe set inside a lower-closed X is accepted and measured on the entry's
  evaluation box, so `monotone_envelope` can run (no shipped entry has such a safe set
  yet). Done in the next PR: methods get a view without the true system or the test seed
  (data track), model-based methods register on a model track that sees the true system
  and is marked in the results (maintainer: tests may serve only one track), and the
  three entries whose safe set is invariant under a constant input are flagged in their
  runs. Still open: a common-region `mu` (criteria decision doc, own thread); why
  `embedding_envelope` is empty on four entries; a shipped entry for `monotone_envelope`.
- **Core extensibility.** Capability checks by `isinstance` answer wrongly for
  `LinearSystem` and for continuous-time `sample(tau)`, which shares its name with set
  sampling; benchmark records accept a closed list of system classes and specification
  kinds; per-kind behaviour (δ > 0, refinement, falsifier) sits in module tables outside the
  relation registry; the cell-membership witness does not use the partition protocol (see
  M3.2). **Done** in [#41](https://github.com/anas-makdesi/ddma/pull/41) (`has()` and
  `capabilities()`, `discretize(tau)`, relation-kind hooks for δ, refinement and the
  falsifier, the partition protocol in the cell witness, open benchmark records).
- **Theory labels** (maintainer's answers, 2026-12-07). **Done** in
  [#48](https://github.com/anas-makdesi/ddma/pull/48): reach-avoid on
  ddma's cells and static refinement through ddma's cells rest on published results (thesis
  Thm. 3 and Prop. 15, Tabuada 2009 Thm. 6.10) with elementary steps; R-0013 and R-0014
  stay new only for other witnesses; R-0015 and R-0016 are retired as known or elementary
  facts; the lower abstraction of Saoud et al. 2026 states its conditions (inputs in the
  abstraction's input set, $\Omega_\varepsilon(\varphi)$).
- **Results that change behaviour:** done (approved by the maintainer): `n_w_pairs` is
  refused with an explanation, and `LinearSystem.successor_box` handles infinite bounds.

## M1: Core records and contracts

Goal: lay the general core under the existing code. Each concept arrives with two working
instances. No computed result changes; every existing call keeps working.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M1.1 | **Guarantee, relation and abstraction records.** A `Guarantee` record (one claim, its assumptions with their origin, a confidence level, citations; it attaches to any result). A `Relation` record (kind from an open registry, the system written on the left, an output-matching rule, a precision record with $\varepsilon$ and $\delta$, a witness for $R$, an optional interface from abstract to concrete inputs). An `Abstraction` (concrete system, abstract system, an **optional** relation, guarantees, method), so that results that state no system relation fit the same record. The minimal system signature these need (state, input and output spaces, initial set, output map, time-domain object) and the set protocol with `Box` come with this item. Today's `SymbolicAbstraction` becomes the first abstraction: the chain $T_{\text{symb}} \preceq_{AS} T_{\text{data}} \preceq_{AS} T_{\text{sys}}$ of the thesis (Prop. 15, Thm. 3) gives the two relation instances. | The four existing models report their guarantee; the chain of an existing example reports its kind, direction, witness and assumptions; confidence levels combine by the union bound, with the source cited, and a chain with an uncertified estimated assumption reports that it is conditional (precisions such as ε and δ follow the composition rule of their own relation). | done [#23](https://github.com/anas-makdesi/ddma/pull/23) (refine and the relation falsifier follow in M1.1b) |
| M1.1b | **Controller refinement and the relation falsifier.** `refine(controller, abstraction)`, sound per the kind and direction of the relation (refuses kinds and sides that do not transfer controllers, such as a lower abstraction); a static controller through a functional witness, a dynamic one (carrying the abstract state) otherwise. `check_relation(abstraction, simulator, ...)`: a sampling falsifier that plays the conditions of a relation against a simulator and reports counterexamples. Python and MATLAB. | The refined controller of today's abstraction equals `Controller`; a lower abstraction is refused; the falsifier finds no counterexample for the true system of an example and refutes a wrong one; MATLAB gives the same inputs and counts. | done [#24](https://github.com/anas-makdesi/ddma/pull/24) |
| M1.2 | **Model contract.** A written protocol for set-valued models (one successor set per state and input set, with a box form), so that any model reaches `SymbolicAbstraction` through the generic kernel path; grid models keep their fast paths. | An abstraction built from a minimal simulating map equals the one from a partitioned simulating map on the same partition. | done [#25](https://github.com/anas-makdesi/ddma/pull/25) |
| M1.3 | **Finite input sets.** A minimal partition protocol with two instances, the rectangular grid and a finite set of points, and a `FiniteSet`; abstractions accept either for the inputs. (A point is not a degenerate grid cell in today's code, so this is a new type, not a special case.) | For a model constant in the input inside each cell, the cell centres give the same abstraction as the cells. | done [#26](https://github.com/anas-makdesi/ddma/pull/26) |
| M1.4 | **Data container.** A `TransitionData` record (states, inputs, successors, optional measured outputs) from which today's arrays are derived. Every function still accepts plain arrays. | Round trip with the existing array formats; MATLAB struct counterpart. | done [#27](https://github.com/anas-makdesi/ddma/pull/27) |
| M1.5 | **System classes.** Discrete-time and continuous-time state-space systems (with sampling), linear systems, and conversion from python-control (transfer functions through a realization), on the system signature of M1.1: outputs and an output map, an initial set, a time-domain object, and the disturbance and the measurement noise each as a set, a distribution or both. Dynamics are capabilities (point evaluation, set-valued successors, finite transitions), and sets need no box hull. A known system can produce data and can be abstracted from its model. The `Benchmark` record of M0.3 switches to these classes; its `System` and `Box` are provisional until then. | Two instances of a system: one known from a model, one known only from data, abstracted by the same code. | done: system classes [#28](https://github.com/anas-makdesi/ddma/pull/28) (done-when test passes); benchmark records on the core classes [#29](https://github.com/anas-makdesi/ddma/pull/29) |
| M1.6 | **Names in code.** The keywords for derivative bounds, the disturbance and the data target follow the M0.2 notation, with the old names kept as deprecated aliases for at least one minor release. | No test or example changes its output; deprecation warnings are tested. | done for Python [#30](https://github.com/anas-makdesi/ddma/pull/30); MATLAB struct fields done [#37](https://github.com/anas-makdesi/ddma/pull/37); MATLAB help-text argument names are a follow-up (below) |

## M2: First external methods (deterministic)

Goal: the first methods of other authors, each reproduced from its paper and compared with
ddma's own. Order, chosen so that each method brings at most one new kind of machinery:

| Item | Pull request | Why here | Status |
|---|---|---|---|
| M2.1 | **Ajeleye, Lavaei, Zamani (L-CSS 2023)**: growth bounds from samples with Lipschitz bounds, deterministic guarantee. | Closest relative of `GrowthMap`; uses M1.2 and M1.3, and its experiments sample per cell, so the sampling interface (M2.2) lands before or with it. The cleanest first test of the method template, the reproduction rule and the comparison harness. | Python part done [#50](https://github.com/anas-makdesi/ddma/pull/50); registered in the harness (simulator track, sampled continuous-time entries) in the follow-up PR; open: MATLAB, grid optimisation (16), a shipped benchmark it runs on (follow-ups below) |
| M2.2 | **Sampling interface.** Methods that choose their own samples (per cell and input) take a system instead of a fixed data set. | Needed by M2.3 and already used by M2.1's experiments. | harness part done with M2.1's registration (`access="simulator"`, `view.simulate(x, u)`); a core-level query interface (budget of queries, MATLAB) open |
| M2.3 | **Kazemi, Majumdar, Salamati, Soudjani, Wooding (NAHS 2024)**: scenario growth bounds with confidence $1-\beta$. | The first guarantee with a confidence level and an estimated quantity, which M1.1 must represent. Needs a linear-programming solver in both languages (decision in the thread). | planned |
| M2.4 | **Gaussian-process regression** in ddma (posterior mean and a deterministic error bound), with MATLAB parity, without a heavy dependency. | Shared by M2.5 and M4.4. | planned |
| M2.5 | **Hashimoto, Saoud, Kishida, Ushio, Dimarogonas (Automatica 2022)**: Gaussian-process symbolic abstraction with deterministic bounds. | Fits ddma's data model with a known part $g$; adds a learned model class that is not on a grid. | planned |

Before each method's pull request, a short reading thread checks the suspected errors noted in
the method notes against the published version.

Follow-ups of M2.1's harness registration:

- **A shipped benchmark for the growth-bound method.** Its own case study (the vehicle of
  Reissig et al. 2017, Sec. IX-A, with the target and obstacles of Ajeleye et al. 2023,
  Fig. 2) needs a benchmark entry (obstacle coordinates are only drawn in both papers) and
  a reach-avoid task in the harness. The vehicle-following entry `vehicle_ct_saoud` has flow
  bounds, but its safe set is unbounded in the distance; how to bound it is a modelling
  question for the maintainer (with $h \le 70$ as a hard bound even a fine model-based
  abstraction certifies nothing, since a leader at full speed pushes the distance up).
- **Conservatism of the growth bound with large disturbances.** The pairs $l = \bar l$ of
  program (13) force $\Theta \bar w \tau \ge \varrho$, so the reach radius is at least
  $\varrho \ge 4 L_w \|\bar w\|$ (both biases) in every coordinate; on
  `vehicle_ct_saoud`, $\varrho > 15$ makes the reach box wider than the velocity range,
  so the method certifies nothing there whatever the grid.

## MS: Specifications and controller synthesis

Goal: synthesise controllers for specifications beyond safety and reach-avoid (co-safe,
safety and full LTL, specifications given by automata) on every finite abstraction whose
relation transfers controllers, and compare methods on them. Route: the specification
becomes a deterministic automaton, the product with the abstraction is solved as a game
(Belta, Yordanov, Aydin Gol 2017, Ch. 5); today's safety and reach-avoid solvers (Tabuada
2009, Thm. 6.6 and 6.10) are its first two instances. Which specifications a relation
transfers is recorded per relation kind and side (Reissig, Weber, Rungger 2017, Thm. VI.3
for feedback refinement; Tabuada 2009, Prop. 8.7 for alternating simulation). Outside tools
(Spot for formulas, PRISM and Storm as cross-checks) are optional and exchange files only;
games run in the C++ core for Python and MATLAB alike. Design and the maintainer's
decisions (7 Dec 2026): regions are labelled on cells conservatively (a cell is in a region
only if it lies inside it, outside only if it lies outside), and results can also show the
cells only partly inside a region, as information that never enters a guarantee. Runs in
parallel with the remaining M2 methods.

| Item | Pull request | Done when | Status |
|---|---|---|---|
| MS.1 | **Specification records.** Propositions as named sets, LTL formulas, automaton records (finite, Büchi, parity) with a reader for the HOA automaton format in both languages, the conservative cell labelling and the partly-inside region, and a docs math page with the specification classes and their sources. | Safety and reach-avoid written as specifications give exactly today's results on every test and reproduction; the labelling argument is on the math page. | done [#65](https://github.com/anas-makdesi/ddma/pull/65) |
| MS.2 | **Product and finite-automaton games.** Safety and co-safe games on the product of an abstraction and an automaton, in the C++ core (the box kernel run once per automaton state); controllers that remember the automaton state; guarantees with their sources. Needs MS.1. | Belta et al. 2017, Example 5.11 reproduced as a test; MATLAB gives the same winning sets. | planned |
| MS.3 | **Transfer by relation kind.** Each relation kind states, per side, which specification classes its controllers transfer; synthesis refuses or reports "not applicable" with the reason; controllers with memory refine through ddma's cells and through feedback refinement relations. Needs MS.2; ddma's own cells beyond reach-avoid rest on R-0029 (new, unproven until its proof is written and reviewed). | Each refusal tested; a co-safe controller on a growth-bound abstraction refines and passes a closed-loop check. | planned |
| MS.4 | **Spot adapter and stored automata.** Formulas to deterministic automata through Spot as an optional outside program; benchmark automata stored as HOA files with their formula and Spot version. Needs MS.1. | The unicycle task's automaton is generated, stored and read in both languages; ddma runs without Spot installed. | planned |
| MS.5 | **Synthesis task in the comparison.** Winning share on the common region, specification enforced, closed-loop check as the soundness gate, synthesis time as a soft criterion; builds on the reach-avoid task. Needs MS.3 and MS.4; changes outputs, so a sample table goes to the maintainer first. | ddma's abstraction and a growth-bound abstraction compared on at least two specification benchmarks; the table is generated in CI. | planned |
| MS.6 | **Büchi, then parity games** for full LTL, cross-checked against Spot in tests. Needs MS.2 (and MS.4 for the cross-check). | Reissig et al. 2017, Sec. IX-A (patrolling the maze, entry `vehicle_patrol_reissig`) reproduced within a stated tolerance. | planned |

Later, outside MS: M4.3 extends the product to interval MDPs. Adapters for abstraction
toolboxes (SCOTS, IMPaCT, or CORA as a one-step successor computation) arrive one at a
time, when a reproduction needs them.

## M3: Sets beyond boxes

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M3.1 | **Set protocol** with two instances, boxes and zonotopes, on the core set protocol of M1.1 (`contains` only, with optional capabilities); a box hull is one such capability, used by the existing kernels where a set has it, not a requirement on every set. | Box results unchanged; zonotope operations tested against exact cases. | planned |
| M3.2 | **Second partition**: a non-uniform or adaptive partition on the partition protocol of M1.3 (`ddma.core.Partition`); the cell-membership witness, `FiniteSystem` and `SymbolicAbstraction` then use the protocol instead of `RectangularPartition`. | The partition-optimization results (Makdesi and Zamani, CCTA 2026) reproduced through it. | in progress: core part [#97](https://github.com/anas-makdesi/ddma/pull/97) (`AdaptiveBoxPartition`, `PartitionHierarchy` for the layers of Hsu et al.); left: grid abstractions over any box-cell partition, the CCTA reproduction |
| M3.3 | **Alanwar, Koch, Allgöwer, Johansson (TAC 2023)**: matrix-zonotope sets of consistent models and data-driven reachability, linear part first, then the Lipschitz and polynomial parts. | Paper results reproduced; one-step version compared with ddma's abstractions on the linear benchmarks. | planned |

## M4: Stochastic systems and interval MDPs

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M4.1 | **Measurement noise** in systems and data: an output map with noise, and data with measured outputs. Today's models are the case of exact state measurement. | Existing results unchanged; a test where noisy data still give a sound model. | planned |
| M4.2 | **Markov systems.** A discrete-time stochastic system with a transition kernel, sampled from the stochastic benchmarks of the catalogue (ARCH-COMP entries). | Two instances: a linear Gaussian system and a nonlinear one. | planned |
| M4.3 | **Interval MDP** as a second kind of abstract system: robust value iteration for safety and reach-avoid in the C++ core (Givan, Leach, Dean 2000), and export to the PRISM format for richer specifications; the product with the automata of MS extends to interval MDPs here. | Values checked against a published example and against an external solver on the same file. | planned |
| M4.4 | **Skovbekk, Laurenti, Frew, Lahijanian (TAC 2025)**: Gaussian-process interval-MDP abstraction. | Paper results reproduced; compared with M2.5 and ddma's models on shared benchmarks. | planned |
| M4.5 | **Stochastic relations**: the $(\varepsilon, \delta)$ approximate simulation relations of Haesaert, Soudjani and Abate (2017) as a relation kind with its guarantee. | One abstraction with a stated $(\varepsilon, \delta)$ and a test of the transferred bound. | planned |

## M5: Relations without a partition, and ddma's own unpackaged results

| Item | Pull request | Done when | Status |
|---|---|---|---|
| M5.1 | **Simulation functions**: one linear system abstracting another, with an interface (Girard and Pappas 2009). The second instance of a relation, with no cells anywhere. | Error bound of the source reproduced on its example. | planned |
| M5.2 | **Hierarchical control with monotone embeddings** (Makdesi, Zamani, Jafarpour, manuscript) on top of M5.1. | Manuscript results reproduced. | planned |
| M5.3 | **Complete abstractions** (Saoud et al. 2026): a pair of upper and lower abstractions that can also prove that no controller exists. | Paper results reproduced; the pair is one `Abstraction` with a completeness guarantee. | planned |
| M5.4 | **Composition of relations**: chains such as true system, data model, finite abstraction, with the guarantee of the chain computed from its links, each rule cited. | The existing pipeline reports its chain; one chain mixes an approximate and an exact link. | planned |
| M5.5 | **Layout.** External methods live in `ddma.methods` (one module per paper), and the remaining core classes at the top level (models, `SymbolicAbstraction`, `Controller`) move into `ddma.core` (which exists since M1.1), with deprecated aliases for every moved name. | No user-visible break within one minor release. | planned |

## M6: Breadth

Added when a method or a user needs them, each fitting the M1 to M5 core: switched and
piecewise-affine systems, time-delay systems (augmented state), stochastic differential
equations (sampled into Markov systems), neural-network models abstracted to interval MDPs,
behavioural (Willems) data models of linear systems, and compositional abstraction of
interconnected systems (small-gain and dissipativity conditions, assume-guarantee
contracts).

## Long-term targets

These are not scheduled, but every design choice above must keep them possible. Each one
names what the core must not rule out.

- **Partial differential equations.** Route: a model reduction to a finite-dimensional
  system with a proven error bound, then the usual abstraction. The core must allow a
  concrete system that is known only through a reduced model and an error bound, and
  relations that compose along such chains (M5.4). State spaces must not be assumed to be
  boxes in $\mathbb{R}^n$ at the level of the `System` protocol.
- **Hybrid automata.** A state is a discrete mode together with a continuous state; guards
  restrict transitions and resets map states between modes. The core must allow product
  state spaces with a mode index, mode-dependent dynamics, and transitions that are enabled
  only on a set.
- **Timed automata.** Clocks as continuous states with rate one, clock constraints as guards,
  zone abstractions as a further abstract system type. The core must not assume a single
  sampling period for every system, and the abstract-system type must stay open beyond
  finite transition systems and interval MDPs.

## Ongoing tracks

Work that runs next to the milestones, in its own small pull requests:

- **Applications.** Safe learning-based MPC with the compatible-models approach, developed in
  a separate package that uses `GrowthMap`; the gridless envelopes as the safe set of the RL
  safety filter and of the safe MPC.
- **Specifications.** Moved into milestone MS (above).
- **Performance.** Streaming fit with constant memory for any number of samples; adaptive
  partitions that refine where the specification is decided (with M3.2).
- **Distribution.** Wheels for macOS 14 on Apple silicon, for musl-based Linux and for
  free-threaded Python.
