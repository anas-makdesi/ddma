# Changelog

## Unreleased

- Finite input sets (roadmap M1.3): `ddma.core.FiniteSet` (distinct points; `contains`, `index`, `elements`, `sample`, `box_hull`), the partition protocol `ddma.core.Partition` (`n_cells`, `index_of`, `cell`, `cells_meeting`) with the box capability `ddma.core.BoxCells` (`cell_boxes`), and its two instances: `RectangularPartition` (new methods `index_of`, `cell`, `cell_boxes`, `cells_meeting`) and `ddma.FinitePointPartition` (one point per cell). `SymbolicAbstraction` accepts a `FinitePointPartition` for the inputs: models are evaluated on the box `[u_p, u_p]`, grid maps (and `BoundedDerivativeModel`) at the grid cell that contains `u_p`, on both backends, eager and lazy. When the whole successor box (the enclosure of g included) is constant in the input on each cell, the cell centres give exactly the abstraction of the cells (tested in both languages). `Controller`, `refine` and `check_relation` return the points; the record view has the finite set as input set of `T_sys` and `T_data` and marks the cell step new and unproven (an [elementary] adaptation of the proof of thesis Thm. 3, cited as "proof adapted", see Concepts) and one-sided. Other partitions are refused for the inputs until a second box-cell partition exists (M3.2). The spec's `Partition.locate` is named `index_of` because `RectangularPartition.locate` already returns subscripts. MATLAB: `ddma.finite_set`, `ddma.point_partition`; `ddma.abstraction`, `ddma.controller_input`, `ddma.simulate`, `ddma.as_abstraction`, `ddma.interface('cell_inputs', P)`, `ddma.refine` and `ddma.check_relation` accept it (`run_finite_inputs_tests.m`). No computed result changes.
- Model contract (roadmap M1.2), `ddma.core.dynamics`: protocols `SetDynamics` (`successors(x_set, u_set)`) and `BoxDynamics` (`successor_box(x_lo, x_hi, u_lo, u_hi)`) for set-valued models, `IntervalMap` (`box_bounds(z_lo, z_hi)`) for learned maps of f + W, and `MapDynamics` that adds the known part g (thesis Eq. 4.9). `SymbolicAbstraction` accepts any of them through its generic path (boxes per cell pair, clipped by the compiled kernel); grid maps keep their fast paths. New `MinimalSimulatingMap.box_bounds`: the hull over a box, which on a grid cell is sigma(q) of TAC 2024, Sec. II-C, eq. (11), so a minimal simulating map gives exactly the abstraction of the partitioned simulating map of the same data (tested with sign patterns, g, features, lazy and both backends). `DataDrivenSystem` gains `successor_box` and `successors` (and a `features` field). The record of such an abstraction is the single step T_symb ⪯_AS T_sys, new and unproven ([elementary]); a model ddma does not know gets an unproven containment guarantee. MATLAB: `ddma.msm_box_bounds`, `ddma.msm_dynamics`, `ddma.box_dynamics`; `ddma.abstraction`, `ddma.as_abstraction` and `ddma.model_guarantee` accept a model with a `successor_box` handle (`run_model_contract_tests.m`). The spec's name `successor_bounds` is not used for the box form because `BoundedDerivativeModel.successor_bounds` takes cell indices first. No computed result changes.
- `ddma.core` (roadmap M1.1b): `refine(controller, abstraction)` refines an abstract controller to the concrete system through the abstraction's relation (Tabuada 2009, Sec. 8.2, Prop. 8.7): static through a functional witness (equal to `Controller.__call__` today), dynamic otherwise (it carries the abstract state). Relations that do not transfer controllers are refused, including lower abstractions (concrete system on the left); approximate relations and kinds other than alternating simulation raise `NotImplementedError`. New claim `ClosedLoopSimulated`; the guarantee of a static refinement is new and unproven (elementary specialisation). `check_relation(abstraction, simulator, ...)` is a sampling falsifier that plays the output and move conditions of alternating simulation (abstraction on the left) and simulation (concrete on the left, with the initial-state start condition) and reports counterexamples; it can refute a relation, never prove one. `Controller.allowed_inputs(q)` is new. MATLAB: `ddma.refine`, `ddma.check_relation`; `ddma.as_abstraction` gives `T_symb` the handles `enabled` and `successors`, witnesses have `contains` and interfaces `concrete_inputs`; tested against Python. No computed result changes.
- New `ddma.core` (roadmap M1.1): the core records of the interface spec. Sets with a membership test and optional capabilities (`Box`, `IndexSet`), time-domain objects (`DiscreteTime`, `ContinuousTime`) and `Uncertainty`; the `System` signature (`UnknownSystem`, `DataDrivenSystem`, `FiniteSystem`, `with_output`); `Guarantee` with `Assumption` (origin, certified, confidence, violation level), claim records and the union-bound rule (`overall_confidence` returns no number when an uncertified assumption is in the chain); `Relation` with `Precision` (ε, δ), output match, witness, interface, `left` and `two_sided`, and an open registry of seven cited relation kinds read from `relation_kinds.json` (the same file in MATLAB); `Abstraction` with an optional relation and `compose` (alternating simulations by Tabuada 2009, Prop. 4.23; mixed kinds give no relation). Existing classes gain record views: `SymbolicAbstraction.as_abstraction()` gives the chain T_symb ⪯_AS T_data ⪯_AS T_sys of thesis Thm. 3 (two-sided second step when Thm. 3, item 2 applies; conditional and new, unproven with an `assumption` box; a guarantee is never more proven than the steps it rests on), and the four models, `Controller`, `MonotoneEnvelope` and `BoxEnvelope` have a `guarantee` (`BoxEnvelope.disturbed` is new). MATLAB: the same records as structs (`ddma.guarantee`, `ddma.relation`, `ddma.as_abstraction`, ...), tested field by field against Python (`run_core_tests.m`). The provisional decisions of the spec (one record for all results, start condition, mixed chains, violation-level symbol, names) await Anas's review. `ddma.comparison`: applicability uses `ddma.core.is_discrete_time` / `is_static_map` instead of string comparisons; `GuaranteeSummary` gains `relation_left`, `epsilon`, `delta`, `two_sided` and `from_guarantee`; the result capabilities are optional protocols (`BoxBounds`, `Membership`, `StaticController`, with `ValueSet` and `ControllerProvider` reserved); the safe box no longer uses the provisional `benchmarks.Box`; `GuaranteeSummary.unproven` keeps a cited but unproven claim marked as such, and the two symbolic bounded-derivative methods are now reported new and unproven (a model with `successor_bounds` gives the relation only by the [elementary] argument on the Concepts page). No computed result changes: the reported numbers and every quick-comparison metric are identical.

- M0 review fixes. `ddma.comparison`: the one-step invariance check now also counts successors that leave the safe set, so a certified set that is not inside the safe set is caught (before, only membership in the method's own set was checked); every built-in run gives the same numbers as before. `GuaranteeSummary.confidence` is documented as 1 - beta over the data draw, not the violation level delta of a stochastic relation. Concepts page: the alternating bisimulation of thesis Thm. 3 needs the model to be the simulating map of the abstraction's own grid (not only g = 0); an `assumption` box makes the guarantee conditional; deterministic alternating simulation = simulation now cites Tabuada 2009, Sec. 4.3; Tabuada and Girard-Pappas definition numbers clarified. Benchmark note on the sample bound of `vehicle_ct_saoud` corrected (arithmetic only; the copied value is unchanged). `Benchmark.sample_data` now raises for an entry with measurement noise (none has one yet) instead of returning exact states. Concepts: estimated derivative bounds give conditional results, not a probabilistic guarantee of the model. Benchmarks guide: only `contains` is required of a set; entries without a reproduction are tested against the source's printed numbers.
- New `ddma.comparison` (roadmap M0.6): a comparison harness that runs every registered method on every benchmark entry it applies to, with a shared data draw and shared metrics per task (`model`: conservatism mu, bounded fraction, empirical soundness; `invariant_set`: volume fraction of the safe set, one-step invariance check), plus each method's own sizes, run time and a guarantee summary (claim, relation, confidence, assumptions, sources). Registered: the minimal and partitioned simulating maps, the five bounded-derivative approaches, `GrowthMap`, the symbolic abstraction with safety synthesis (monotone, bounded derivatives with given or estimated bounds) and the two gridless envelopes. Methods only need capabilities (`bounds`; `contains` and `safe_input`), so other sets, no partition, no relation and probabilistic guarantees fit. New docs page "Comparing methods" (computed at build time), command line `python -m ddma.comparison`, and a `slow` pytest marker for the full run (`pytest -m slow`). No computed result of existing code changes.
- `ddma.benchmarks` (roadmap M0.5): nine more deterministic entries, Python and MATLAB. From Anas's papers: continuous-time vehicle following in 2D and 3D (`vehicle_ct_saoud`, `vehicle3d_ct_saoud`, A4), cruise control with force inputs (`acc_force_ifac`, A5), competitive Lotka-Volterra (`lotka_volterra_2d`, A8), a ten-unit nonlinear ring (`nonlinear_chain_10d`, A9), a linear two-zone thermal cell (`thermal_two_zone`, A10) and the unicycle of the two safe-MPC papers (`unicycle_mpc_safe`, `unicycle_mpc_online`, A11). From the community: the boost DC-DC converter (`dcdc_boost`, C1, Girard, Pola, Tabuada 2010). Continuous-time entries give the vector field and the sampling period of the source (`sample_data` raises for them). New set type `FiniteSet` for switched-system modes. Seven entries are *partial*; the guide lists what is missing. No computed result changes.

- Roadmap: every milestone table has a Status column (planned, in progress, done, with links to the pull requests); M0.1 to M0.4 are marked done. CONTRIBUTING rule 8: each roadmap-item pull request updates its own status row. Docs only.
- Concepts page, Step 2: the abstraction is no longer said to match every real trajectory. Thesis Thm. 3 gives an alternating simulation, which transfers closed-loop properties under controllers that use enabled pairs; it does not transfer verification of all behaviours. Docs only.
- `ddma.benchmarks.System` and `ddma.benchmarks.Box` are now documented as provisional: they may change without a deprecation period until roadmap item M1.5, when the benchmark records switch to the core system and set classes. Roadmap items M1.1, M1.3 and M1.5 reworded after the core interface design (optional relation, precision with ε and δ, outputs, initial sets, time-domain objects, partition protocol). Docs only; no computed result changes.
- `ddma.benchmarks` records are now read-only all the way down: nested `setup` and `reported` values (dicts, lists, arrays) are frozen copies, so changing one record can no longer change later `get()` results. Nested lists are now tuples. No computed result changes.
- Bibliography: Allgöwer's name corrected in `alanwar2023datadriven`; `megawati2015bisimulation` replaced by the confirmed journal version `megawati2018bisimulation` (Int. J. Control 91(1), 2018).
- New `ddma.benchmarks` (roadmap M0.3): a `Benchmark` record (system, sets, noise, specification, tags, source with equation, setup and reported numbers) and six entries taken from the paper reproductions: the three cruise-control variants (L4DC 2021, ADHS 2021, TAC 2024), the controlled Lorenz system (TAC 2024, read with sigma (y - x); eq. (40) prints a sign typo) and the two scalar maps (TAC 2024, thesis). MATLAB has the same entries in `+ddma/+benchmarks` (`ddma.benchmarks.entry(id)`), tested against Python. No computed result changes.
- Roadmap rewritten as ordered milestones toward a general framework for systems and abstraction relations (M0 foundations to M6 breadth, plus long-term targets: PDEs, hybrid and timed automata); each item is one pull request.

## 0.12.3 (20 November 2026)

The Python code is the same as 0.12.2. In MATLAB, partition edges and random integers no longer depend on the Octave or MATLAB version, so results can differ slightly from 0.12.2 where data points lie exactly on cell edges.

- New `reproductions/check_numbers.py`: runs the examples and paper reproductions (and the MATLAB examples with fixed data under Octave) and compares everything they print, apart from timings and file paths, with references in `reproductions/expected/`. CI runs the quick set on every push, the MATLAB examples in the Octave job, and all reproductions on manual runs. Checked when it was added: v0.10.0 and v0.12.2 print the same numbers.
- MATLAB: random integers are drawn with `ddma.internal.rand_int` (from `rand`) instead of `randi`, whose algorithm differs between Octave versions; seeded examples such as `rl_safety_filter.m` now give the same numbers in every Octave version (`controller_input(..., 'random')`, `estimate_derivative_bounds`, the examples).
- MATLAB: `ddma.uniform_partition` and `ddma.margin_partition` compute their edges exactly as NumPy's `linspace` (new `ddma.internal.linspace_np`); Octave's `linspace` rounds the last bit differently from NumPy and between Octave versions (8.4 vs 11), so a data point on an edge could fall in another cell. `online_refinement.m` now gives the same numbers on every Octave version and is part of the check.
- The saved results in `reproductions/results/` were regenerated with the scripts' defaults (some dated from before v0.3.0 or used fewer repetitions); the reported numbers are unchanged.

## 0.12.2 (19 November 2026)

The toolbox code is the same as 0.12.1; this release updates the package description shown on PyPI.

- README rewritten for first-time visitors (GitHub and PyPI): install first, one short example in Python and MATLAB, the tutorials listed instead of repeated; all links and figures absolute, so they also work on the PyPI page.
- Corrected: the Apple-silicon wheels of 0.12.1 need macOS 15 or newer (not 14); on macOS 14 with Apple silicon pip builds from source.
- Roadmap: wheels and the MATLAB toolbox moved from planned to done; the remaining packaging items listed.
- Documentation: new guide "How it's tested"; the home page's install section shows `pip install ddma` and the MATLAB toolbox.

## 0.12.1 (19 November 2026)

The toolbox code is the same as 0.12.0; this release adds ready-made packages and the documentation site.

**Pre-built packages**
- Python wheels for CPython 3.10–3.15 on Linux (x86_64, ARM), macOS (Apple silicon: macOS 15 or newer; Intel: macOS 14 or newer) and Windows (x86_64): `pip install ddma`. Each contains the compiled kernels with threads and the OpenMP runtime, so no compiler and no Homebrew `libomp` is needed. Every wheel passes the whole test suite in CI and is checked again on a clean machine.
- MATLAB toolbox `ddma-<version>.mltbx` (R2023b or newer) with pre-built MEX files for Linux, Windows and macOS (Apple silicon), attached to each GitHub release. The MEX files are built and tested in MATLAB R2023b on all three systems.
- `build_mex`: the environment variable `DDMA_MEX_CXX` chooses the C++ compiler (Linux, macOS); MEX files built with an older GCC also load in older MATLAB releases.
- Workflow `.github/workflows/packages.yml`: builds and tests all packages; on a version tag it publishes the wheels to PyPI (Trusted Publishing, after approval) and attaches the toolbox to a GitHub release. `pyproject.toml`: SPDX license, project links, supported Python versions.

**Documentation site** (`docs/`, Sphinx + MyST-NB)
- Seven tutorials, executed on every build: the minimal simulating map of a scalar function; from data to a certified safe controller (cruise control, safety filter, reach-avoid); bounded-derivative models (the five methods on the pendulum, estimating derivative bounds); online learning (local and batch updates, `refresh`, `known_winning`, lazy abstractions); a learning agent inside a safety filter; safe envelopes without a grid; the assumption monitor. Each ends with the MATLAB version of its main calls, run under Octave in CI (`docs/check_matlab_snippets.py`).
- API reference for Python (from the docstrings) and MATLAB (from the help text of every `+ddma` function; the build fails if a function is missing from the reference).
- Getting started (installation, core ideas and notation) and the existing guides (PARITY, INVARIANCE, MONITOR, PERFORMANCE, REPRODUCTION).
- CI job `docs` (`sphinx-build -W`, HTML kept as an artifact) on every branch; workflow `docs-pages` publishes the site on GitHub Pages from `main`; `pip install -e ".[docs]"`.
- `matlab/examples/online_refinement.m`: local updates now use a window of 3 cells (setting `window`); with 1 they barely grew the safe set between the batch updates.
- Docstrings for the remaining public methods and properties; `tests/test_docs.py` checks that every public name has one.

## 0.12.0 (18 November 2026)

**Assumption monitor** (`ddma.monitor`)
- `check_data` checks every pair of the learning data against the assumptions before learning (no model needed): conflicting pairs per output, worst pair, conflicts per point (`suspects()` finds corrupted readings) and the same diagnosis as the monitor. Exact, in the C++ core on all cores (200,000 points in about 1–2 s on two cores).
- `AssumptionMonitor` checks new transitions online against the assumptions of a model: sign patterns, derivative bounds and disturbance bounds, all written as slope intervals plus a disturbance width (the growth-cone consistency condition, so every alarm is a proof). Works with `MinimalSimulatingMap`, `PartitionedSimulatingMap`, `GrowthMap` and `BoundedDerivativeModel` (all five methods).
- Three levels, each `Violation` recording which one found it and when: the model's cell bounds; a fresh random sample of stored points (`sample=`, with `full="later"`); the full check against every earlier point, in the same step (`full="step"`, default) or for all pending points at once with `flush()` (`full="later"`, e.g. back at base; same result).
- Pair checks in the C++ core with OpenMP (`cpp/ddma_monitor.hpp`), bit-identical for any number of threads and to the NumPy and `.m` code; exact pruning with a grid of cells (`prune=True`): with 2 million stored points a step takes under a millisecond.
- Quarantine: a point that fails a check is kept for the diagnosis but no longer used as reference, so it causes no follow-up alarms (`data()`: clean points; `quarantine()`).
- `needed()`: for each assumption, the exact smallest change that alone makes all stored data consistent, or `nan` if that assumption cannot explain the violations. `report()` explains it in plain words.
- Responses: `on_violation="alarm"` (callback), `"fallback"` (latched flag), `"widen"` (smallest widening × (1 + `margin`), then refit from `data()`), `"widen_then_fallback"` (widen up to `widen_limit` × the original width, default 2×, then fall back, with the reason). Slope bounds are widened only on request, only if finite, and only up to `slope_limit`.
- MATLAB: `ddma.check_data`, `ddma.monitor`, `monitor_monotone`, `monitor_for_model`, `monitor_add`, `monitor_check`, `monitor_flush`, `monitor_status`, `monitor_data`, `monitor_quarantine`, `monitor_needed`, `monitor_widen`, `monitor_consistent`, `monitor_reset`, `monitor_report`, `monitor_rebuild_index`; MEX `ddma_monitor_mex`; tested against Python (same random samples).
- Example `examples/assumption_monitor.py` (and `.m`): cruise control; the learning data are checked first, then a leader slower than assumed (widened within the limit: 54 → 3 steps outside the specification) and a trailer (beyond the limit, fallback: 6 → 0). `benchmarks/monitor.py`, `docs/MONITOR.md` with the timings.

**Requirements**
- Python 3.10 or newer (3.9 reached end of life in October 2025). CI tests 3.10, 3.12 and 3.13 on the current Ubuntu runner.

## 0.11.0 (16 November 2026)

**Abstractions built in C++, on all cores**
- `SymbolicAbstraction` computes its transitions in the C++ core (`cpp/ddma_abstraction.hpp`), on several threads, with the same result as before for any number of threads: 7–12× faster than NumPy on one thread (e.g. 27 million state-input pairs in about 0.5 s instead of 7 s), more with threads. Eager and lazy abstractions and `refresh` all use it; `backend="numpy"` keeps the NumPy code.
- Monotone maps (also with `features`), the two-matrix bounded-derivative model (with per-output features) and `g_bounds` from `affine_bounds` are evaluated entirely in the kernel; other models and other `g_bounds` functions are evaluated in NumPy per block of pairs and the kernel does the rest (clipping, checks, cell ranges).
- `affine_bounds` now returns an `AffineBounds` object (callable as before) whose `parts` gives the state and input parts separately.
- Cell ranges from a bucket table with an exact final scan: constant time per value, also on uneven partitions.
- MATLAB: MEX `ddma_abs_mex` (built by `build_mex`), used by `ddma.abstraction`, `ddma.abstraction_refresh` and lazy abstractions; `ddma.abstraction(..., lazy, backend)` with `'auto'`, `'mex'`, `'matlab'`. About 4.5× faster than the `.m` code on one thread.
- MATLAB: a NaN bound clipped to an assumption box now stays NaN (the pair is not enabled), as in Python; before, `max`/`min` replaced it by the box bound.
- Tests `tests/test_abstraction_backends.py`, `matlab/tests/run_abstraction_tests.m`; benchmark `benchmarks/abstraction.py`; `docs/PERFORMANCE.md`.

## 0.10.0 (15 November 2026)

**Multithreaded learning** (OpenMP)
- The learning kernels (`fit_sigma` for the monotone maps and the `two_matrix`, `all_matrix`, `lin_mono` models; `growth_vertices` and `growth_local` for `GrowthMap` and the growth models) run on all cores by default. Results are bit-identical for any number of threads, and identical to v0.9.
- `ddma.set_num_threads(n)`, `ddma.get_num_threads()`, `ddma.openmp_available()`; MATLAB `ddma.set_num_threads(n)`, `ddma.get_num_threads()`.
- Faster on one thread too: monotone maps sort their writes by block of the grid so they stay in the cache, and the sweeps read memory in order.
- Builds: GCC/Clang (`-fopenmp`), Microsoft's compiler (`/openmp`), Apple's compiler with Homebrew's `libomp`; without OpenMP the kernels run on one thread with the same results (`DDMA_NO_OPENMP=1`, `build_mex(false)`). Errors inside the threads (e.g. out of memory) are raised normally.
- Tests `tests/test_threads.py`, `matlab/tests/run_threads_tests.m`; `docs/PERFORMANCE.md`; `benchmarks/kernels.py`.

## 0.9.0 (14 November 2026)

**Safe envelopes from data, without a grid** (`ddma.invariance`; methods of Makdesi & Zamani and Makdesi, Zamani & Jafarpour, IFAC World Congress 2026)
- `monotone_envelope`: controlled invariant set of a monotone system with an additive bounded disturbance and a lower-closed specification, as maximal corners of lower sets, each with its largest certified input. Layered search with dominance pruning and a sort-filter skyline; returns exactly the corners of exhaustive enumeration. `state_signs` / `input_signs` for systems that are monotone after flipping coordinates.
- `embedding_envelope`: invariant boxes spanned by pairs of data points, for any system with interval bounds on its Jacobian (states and inputs) and an additive bounded disturbance. The pair LP (maximum over the box of the minimum of two growth cones) is solved exactly in closed form (`max_min_cones`), all pairs in vectorized blocks.
- Envelopes answer `contains(x)` and `safe_input(x, u_desired)` (the certified input closest to the desired one).
- Examples: `envelope_room_cooling.py` (1,000 transitions certify about 98 % of the safe temperature range; the grid abstraction certifies about 74 % from 200,000) and `envelope_nonlinear.py` (two-species competition model, ring of ten coupled units). Figures in `docs/figures/`, notes in `docs/INVARIANCE.md`.
- MATLAB: `ddma.monotone_envelope`, `ddma.embedding_envelope`, `ddma.envelope_contains`, `ddma.envelope_input`, `ddma.maximal_points`, `ddma.max_min_cones`, examples of the same names; tested against Python (`matlab/tests/run_invariance_tests.m`).
- Authors: Majid Zamani and Saber Jafarpour added as co-authors of these methods (README, `CITATION.cff`, `pyproject.toml`).

## 0.8.0 (14 November 2026)

**Safety filter for reinforcement learning**
- `ddma.rl.SafetyFilterWrapper` (Gymnasium): every action goes through `Controller.filter` (unchanged if safe, nearest safe action otherwise); initial states redrawn into the controller's domain (`reset_in_domain=True`); optional reward `penalty` per unit of correction; `info` reports the safe action, whether it was corrected, and by how much.
- `ddma.rl.CruiseControlEnv`: the adaptive cruise control problem of the TAC paper as an RL task.
- `examples/rl_safety_filter.py`: PPO (Stable-Baselines3), 3 seeds × 100,000 steps: 266–319 violations in training without the filter, 0 with it (and 0 in evaluation), slightly higher return. Figure `docs/figures/rl_safety_filter.png`.
- MATLAB: `ddma.safe_step`, `ddma.safe_reset` (step/reset functions in the form of the Reinforcement Learning Toolbox's `rlFunctionEnv`; no toolbox needed), `examples/cruise_control_env.m`, `examples/rl_safety_filter.m`; filter tested against Python on 300 random states.
- Extras: `pip install "ddma[rl]"` (gymnasium), `"ddma[rl-demo]"` (+ stable-baselines3, matplotlib).

## 0.7.0 (14 November 2026)

**Python and MATLAB at parity.** Every feature is now in both interfaces, tested against each other; `docs/PARITY.md` maps each Python name to its MATLAB counterpart.

New in MATLAB / Octave:
- Lazy abstractions: `ddma.abstraction(..., lazy)`; `ddma.safety` runs the same on-demand pointer scan as Python (transitions evaluated only when needed; `allowed` is then a struct and `ddma.controller_input` computes the allowed inputs of a state on demand). Example `lazy_synthesis.m`.
- `ddma.estimate_derivative_bounds`, `ddma.scenario_confidence` (TAC Sec. IV; LP with linprog or glpk).
- Per-output `features` in `ddma.bd_fit` (each output learned on its own sub-grid; handled by `bd_update`, `bd_update_local`, `abstraction`, `abstraction_refresh`, `bounds`).
- `ddma.growth_map`, `ddma.f_bounds`; `ddma.fit_update`, `ddma.intersect`, `ddma.compact` and `ddma.fit(..., compact)` (single, rounded outward), `ddma.contains`, `ddma.widths`, `ddma.bounded_fraction`, `ddma.is_empty`.
- `ddma.msm_f_bounds`, `ddma.msm_estimate`, `ddma.msm_is_consistent`; `ddma.simulate`, `ddma.cells_meeting`, `ddma.transitions_to_data`, `ddma.data_partition`.
- Examples `scalar_map.m`, `bounded_derivative_map.m`, `lazy_synthesis.m` (all Python examples now have a MATLAB version).
- Internal helpers moved to `+ddma/+internal`.

Python:
- `BoundedDerivativeModel(method="two_matrix")`: a coordinate whose derivative bounds are both zero is treated as one the output does not depend on (sign 0) instead of as increasing. Tighter (cells beyond the data are now bounded too), still sound, and equal to the two-pattern construction and to MATLAB in that case. No change in the reproductions or the pendulum example; in `examples/bounded_derivative_map.py` approach 1 now bounds the whole interval.

## 0.6.0 (14 November 2026)

- Growth-cone fits in the shared C++ core: the vertex values (scatter + one forward and one backward running min/max per axis) and the `local="cell"` / `"slab"` maps. The slab map is computed per "pattern" (left of / in / right of the point's cell on each axis) with one scatter and exclusive running min/max sweeps, so its cost no longer depends on the slab size. Same model as NumPy (within ~1e-15); 10 million points on a 50 x 50 grid: about 0.3 s, 0.6 s with `local="slab"` (NumPy: about 5 s, and the slab map did not fit in memory). `GrowthMap`, `GrowthComponent` and the growth methods of `BoundedDerivativeModel` take `backend="auto" | "cpp" | "numpy"`.
- MATLAB / Octave: `ddma.bd_fit` with the five bounded-derivative models (`'two_matrix'`, `'all_matrix'`, `'lin_mono'`, `'growth'`, `'lin_growth'`, and `local` `'cell'` / `'slab'`), in plain MATLAB and through the new MEX `ddma_growth_mex` (same C++ kernels as Python). It returns the same struct as `ddma.fit`, so `ddma.abstraction`, `ddma.safety` and `ddma.reach_avoid` take it unchanged. LP final steps use `linprog` (MATLAB) or `glpk` (Octave), with the bounds certified by weak duality as in Python (`ddma.max_min_affine`). Tested against Python on 54 random cases (all methods, 1-D to 3-D) and on a pendulum safety problem (same invariant sets). New example `matlab/examples/pendulum_bounded_derivatives.m`.
- MATLAB / Octave online refinement, as in Python: `ddma.bd_update` (exact: same model as a refit), `ddma.bd_update_local` (growth methods: a window of cells around each point; changed boxes recorded in `S.changed`), `ddma.abstraction_refresh` (recomputes the changed states only; the abstraction keeps its options in `A.opts`), and `ddma.safety(A, safe, backend, known_winning, check)` (incremental update, also in the MEX). Tested against Python on an online sequence (fit, exact update, windowed update, refresh, incremental safety: same bounds, transitions and sets) and for update = refit on all five methods. New example `matlab/examples/online_refinement.m`: the safe region grows from about 50 % to 80 % of the specification in 1000 steps, 0 violations.

## 0.5.0 (14 November 2026)

- `GrowthMap`: the growth-cone model of one scalar function with bounded derivatives, usable on its own (`from_data`, `update`, `update_local`, `bounds`, `f_bounds`, `copy`). Same bounds as `BoundedDerivativeModel(method="growth")` for one output; `local="slab"` by default.
- Growth-cone models: small batches (online use) are added point by point, each cone evaluated directly at all vertices and on its slabs, and the all-cell final step reuses per-corner offsets. Same model as before (tested against the batch refit); a single point on a 40 x 40 grid now takes about 0.1 ms instead of 0.6 ms.

## 0.4.0 (14 November 2026)

**Models of systems with bounded derivatives** (thesis, Chapter 3)
- `BoundedDerivativeModel(method=...)` offers the five approaches of the thesis: `"two_matrix"` (default, unchanged), `"all_matrix"`, `"lin_mono"`, `"growth"`, `"lin_growth"`. All plug into `SymbolicAbstraction`, `safety` and `reach_avoid` unchanged.
- Growth cones: exact bounds at the grid vertices with one forward and one backward running min/max per axis.
- Linear-programming final steps: bounds certified by weak duality, sound whatever the solver tolerance.
- `local="cell"` / `"slab"` (growth methods): intersection with the cones of the data points in each cell / in its slabs.
- `update()` refits exactly; `update_local()` (growth methods) updates a window of cells around each new point.

**Online refinement**
- `SymbolicAbstraction.refresh()`: recomputes only the transitions of the states changed by `update_local`.
- `safety(..., known_winning=previous_set)`: exact update of the maximal controlled invariant set when the model was refined (C++, NumPy and lazy backends).

**Examples and reproductions**
- `examples/pendulum_bounded_derivatives.py`: safety for a non-monotone system with the five models.
- `reproductions/thesis_ch3.py`: thesis Section 3.4 (Figs. 3.5-3.9); see `docs/REPRODUCTION.md`, note 6.

Python only for now; the MATLAB interface is unchanged.

## 0.3.0

Exact safety and reach-avoid fixed points in the shared C++ core (Python and MATLAB); lazy abstractions.
