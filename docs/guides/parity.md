# Python ↔ MATLAB

ddma has two interfaces on one C++ core. The data-driven models, the grid abstraction with safety and reach-avoid, the safe envelopes and the assumption monitor exist in both. Most methods and core parts added since 11 December 2026 are Python only so far; the tables below and each [method page](../methods/index.md) say what exists. The MATLAB results are tested against Python reference results in CI (`matlab/tests/run_tests.m`, reference data written by `matlab/tests/make_reference.py`; run under Octave on every push).

Python uses classes; MATLAB uses functions on structs (`S = ddma.bd_update(S, ...)`). The table maps one to the other.

Since roadmap item M1.6 the Python keywords follow the notation table of the Concepts page (data targets `R`, disturbance `w_lo`, `w_hi`, Jacobian bounds `A_lo`, `B_lo`, `J_lo`, ...; the old names are deprecated aliases). MATLAB arguments are positional (their help text still writes `Y`, `d_lo`, `d_hi`, `g_lo`, `g_hi`); the struct fields follow the notation (`w_lo`, `w_hi`, `J_lo`, `J_hi`, `R`), and the structs ddma builds also hold the old field names for at least one release (a struct with only the old names warns `ddma:deprecated`; `run_names_tests.m`).

## Models

| Python | MATLAB | Tested against Python |
|---|---|---|
| `PartitionedSimulatingMap.from_data(Z, R, partition, w_lo, w_hi, signs=)` | `S = ddma.fit(Z, Y, edges, d_lo, d_hi, signs)` | exact |
| `..., compact=True` / `.compact()` | `ddma.fit(..., [], [], true)` / `ddma.compact(S)` | exact (single, rounded outward) |
| `.update(Z, R)`, `.intersect(other)` | `ddma.fit_update(S, Z, Y)`, `ddma.intersect(S, T)` | exact |
| `.bounds(z)`, `.f_bounds(z)`, `.contains(z, y)` | `ddma.bounds(S, z)`, `ddma.f_bounds(S, z)`, `ddma.contains(S, z, y)` | exact |
| `.widths()`, `.bounded_fraction()`, `.is_empty()` | `ddma.widths(S)`, `ddma.bounded_fraction(S)`, `ddma.is_empty(S)` | exact |
| `MinimalSimulatingMap(Z, R, w_lo, w_hi, signs).bounds(z)` | `ddma.msm_bounds(Z, Y, d_lo, d_hi, z, signs)` | exact |
| `.f_bounds(z)`, `.estimate(z)`, `.is_consistent()` | `ddma.msm_f_bounds`, `ddma.msm_estimate`, `ddma.msm_is_consistent` | exact |
| `.merge(other)` | concatenate the data: `[Z1; Z2]`, `[Y1; Y2]` | — |
| `BoundedDerivativeModel.from_data(..., method=, local=, features=)` | `S = ddma.bd_fit(Z, Y, edges, g_lo, g_hi, d_lo, d_hi, method, local, backend, features)` | ≤ 1e-15 (all five methods, `local`, features) |
| `.update(X, U, Xn)` | `S = ddma.bd_update(S, Z, Y)` | ≤ 1e-9 |
| `.update_local(X, U, Xn, window)` | `S = ddma.bd_update_local(S, Z, Y, window)` | ≤ 1e-9 |
| `GrowthMap(...)`, `.bounds`, `.f_bounds` | `ddma.growth_map(Z, y, edges, g_lo, g_hi, d_lo, d_hi, local, final)`, `ddma.bounds`, `ddma.f_bounds` | ≤ 1e-9 |
| `estimate_derivative_bounds(Z, R, n_lp_pairs, n_w_pairs, w_weight=, n_lp_points=, full_output=)` | `[a_lo, a_hi, w, info] = ddma.estimate_derivative_bounds(Z, Y, n_lp_pairs, n_w_pairs, w_weight, pairs, n_lp_points)` (`info.n_scenarios`, `info.lp_pairs`, `info.w_pairs`; `pairs.n_scenarios` marks the matching) | same LP optimum on the same pairs (split and draws differ: different random generators) |
| `scenario_confidence(n_scenarios, beta)` | `ddma.scenario_confidence(n_scenarios, beta)` | exact |

The data of `bd_fit` are `Z = [X U]` and `Y = X' - g(X, U)`, as for `ddma.fit` (`ddma.transitions_to_data`); the known part g goes to `ddma.methods.data_abstraction` as `g_bounds`.

## Abstractions and synthesis

| Python | MATLAB | Tested against Python |
|---|---|---|
| `SymbolicAbstraction(X, U, model, g_bounds=, features=, assumption=, backend=)` | `A = ddma.abstraction(Xedges, Uedges, S, g_bounds, features, assumption, lazy, backend)` | exact transitions (C++ kernel on all threads by default; `backend` `"numpy"` / `'matlab'` for the plain code) |
| `..., lazy=True` | `ddma.abstraction(..., true)` (7th argument) | same winning set and inputs |
| `.refresh(states=None)` | `[A, S, mask] = ddma.abstraction_refresh(A, S, states)` | exact (mask, transitions) |
| `.cells_inside`, `.cells_meeting` | `ddma.cells_inside(edges, lo, hi)`, `ddma.cells_meeting(edges, lo, hi)` | exact |
| `safety(A, safe, known_winning=, check=)` | `[domain, allowed] = ddma.safety(A, safe, backend, known_winning, check)` | exact |
| `reach_avoid(A, target, avoid)`; Python only: `progress=` (progress facts, `ddma.core.goal.progress`), reach-avoid and generalized Büchi on lazy abstractions, `ddma.core.OnDemandTransitions` | `[domain, allowed, value] = ddma.reach_avoid(A, target, avoid)` | exact (without progress facts) |
| `Controller(x, pick=)`, `.filter(x, u)` | `ddma.controller_input(A, allowed, x, pick)` (pick = desired input for the filter) | same inputs |
| `simulate(step, ctrl, x0, n, pick=, stop_in=, nominal=)` | `[xs, us] = ddma.simulate(step, A, allowed, x0, n, pick, stop_in, nominal)` | same trajectory |
| `affine_bounds(A, B, c)` | `ddma.affine_bounds(A, B, c)` | exact |
| `symbolic.lipschitz_matrix(A_lo, A_hi)` | `ddma.lipschitz_matrix(A_lo, A_hi)` | exact |
| `symbolic.LipschitzGrowthBound(L, tau, w_bar)(r, u)` (Reissig et al. 2017, Thm. VIII.5) | `ddma.lipschitz_growth_bound(L, tau, w_bar, r, u)` | ≤ 1e-12 relative (different matrix exponentials) |
| `symbolic.build_abstraction(step, X, inputs, cells, growth_bound, w_center=)` | `ddma.build_symbolic_abstraction(step, Xedges, inputs, growth, w_center, assumption)` | exact transitions |
| `mixed_monotone.sign_stable_decomposition(F, x_signs, w_signs, W=)` (Coogan and Arcak 2015, Prop. 1) | `ddma.sign_stable_decomposition(F, x_signs, w_signs)` (a handle; W goes to the next two) | same function |
| `mixed_monotone.DecompositionFunction(d, n_w, W).box_image(lo, hi, u)` (Thm. 1) | `ddma.mixed_monotone_box(d, xlo, xhi, W, u)` (k x n x L; Python (k, n) or (L, k, n)) | ≤ 1e-12 |
| `mixed_monotone.build_mixed_monotone_abstraction(D, X, inputs, cells or RectangularPartition, assume_invariant=)` (Thm. 2); Python only: `symbolic.build_box_abstraction`, `stuttering_cells`, `is_stuttering`, `safety_controller` | `ddma.build_mixed_monotone_abstraction(d, Xedges, inputs, W, 'assume_invariant', false)`; fields of `ddma.methods.data_abstraction` plus `parts_first`, `parts_last` (nQ x nP x n x L), `n_transitions`, `guarantee` | exact transitions (`reference_mixed_monotone.json`). **Gap (FP-3, 2026-12-12):** with several disturbance boxes Python synthesis reads the exact union of the parts by default (`successor_sets="union"`, decision F-60; `"hull"` on request), MATLAB `ddma.safety` / `ddma.reach_avoid` still read the hull `first`/`last`, so their winning sets can be smaller than Python's (equal on the reference case) |
| `jacobian_image.JacobianBoundImage(f, A_lo, A_hi, B_lo, B_hi, w_lo, w_hi, points_per_axis=).box_image(lo, hi, u, u_hi=)` (thesis Sec. 3.1.2 with exact values); Python only: `final="lp"` (eqs. (3.24)-(3.25)), `guarantee` | `ddma.jacobian_box(f, A_lo, A_hi, xlo, xhi, u, 'B_lo', .., 'B_hi', .., 'u_hi', .., 'w_lo', .., 'w_hi', .., 'points_per_axis', 3)` | ≤ 1e-12 |
| `jacobian_image.build_jacobian_bound_abstraction(image, X, inputs, cells or RectangularPartition, cells_may_leave_X=)`; Python only: `assume_invariant`, `safety_controller` | `ddma.build_jacobian_bound_abstraction(f, A_lo, A_hi, Xedges, inputs, 'w_lo', .., 'w_hi', .., 'points_per_axis', 3, 'X', {lo, hi})` (the grid may stick out of X when 'X' is given) | exact transitions (`reference_jacobian_image.json`) |
| `reduced_control.steady_state(plant, u, w)`, `balanced_reduction(plant, order, u_ref, w_ref)`; Python only: `projected_reduction(plant, M, V, u_ref, w_ref)` (`ReducedModel`: `pair`, `output`, `step`, `M`, `m`, `y_offset`) | `ddma.steady_state(T, u, w)`, `model = ddma.balanced_reduction(T, order, u_ref, w_ref)` (struct with the same fields and handles) | ≤ 1e-8 relative on everything that does not depend on the reduced basis (Hankel singular values, Markov parameters, pairing seen through the output); the reduced states' signs can differ (SVD) |
| `reduced_control.error_range(model, X0, U, W, steps=)` (R-0036, Prop. 4), `state_range(A, B, c, X0, U, steps=, M=, m=, E=, W=)`, `output_masks(abstraction, C, y_offset, safe, elo, ehi, steps)`, `build_reduced_abstraction(model, X_r, cells, inputs)` | `ddma.reduced_error_range(model, X0, U, W, steps)` (renamed: `ddma.error_range` is kept free for `reduction.error_range`), `ddma.state_range(A, B, c, X0, U, steps, 'M', .., 'm', .., 'E', .., 'W', ..)`, `ddma.output_masks(A, C, y_offset, safe, elo, ehi, steps)` (cells column-major), `ddma.build_reduced_abstraction(model, Xr, cells, inputs)` | ≤ 1e-8 relative (ranges); exact grid, masks and domains with Python's reduced model (`reference_reduced_control.json`) |
| `safety_horizon(abs, safe)`, `HorizonController` (`domains`, `horizon`, `allowed_row`, `allowed_inputs`, `winning_fraction`) | `H = ddma.safety_horizon(A, safe)` (`H.domains`, `H.horizon`, `H.allowed_row(q, k)`, `H.allowed_inputs(q, k)` 1-based, `H.winning_fraction(k)`) | exact domains |
| `reduced_control.control_through_reduction(plant, X0, U, W, safe, steps, order=, cells=, inputs=, u_ref=, w_ref=, grid_margin=)` (Python only: `model=`), `full_state_horizon(...)`, `ReducedModelController`, `StateFeedbackHorizonController` (`certified`, `start`, `choose`, `update`); Python only: the comparison task `output_safety_control`, entries `bas7_control*`, `open_loop_exact` | `res = ddma.control_through_reduction(T, X0, U, W, safe, steps, 'order', .., 'cells', .., 'inputs', ..)`, `ddma.full_state_horizon(...)`; `res.controller.certified`, `.start`, `.choose(x, m, pick)` (input index 1-based), `.update(m, p, x)` | same domain sizes, certified initial states and closed loops (orders 2 and 3 on CS2BAS; 7-D full grid) |
| `interval.Interval(lo, hi)`, `interval.natural_bounds(f, *boxes)` (natural inclusion functions, Harapanahalli et al. 2024, Prop. 4) | `ddma.Interval(lo, hi)` (a class: `+ - .* ./ .^`, `*` matrix product or scaling, indexing, `[ , ]`, `cat`, `reshape`, `sin`, `cos`, `tan`, `atan`, `tanh`, `exp`, `log`, `sqrt`, `abs`, two-argument `min`/`max`, `sum`); build results by concatenation (assigning into an interval is refused); no `natural_bounds` (call `f` with `ddma.Interval` arguments) | ≤ 1e-12 (`reference_embedding.json`) |
| `embedding.InclusionFunction(fn, n_x, n_u, n_w, ...)`, `F(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)`, `.assumption()`, `.guarantee`; `natural_inclusion`, `jacobian_inclusion`, `mixed_jacobian_inclusion`, `mixed_jacobian_matrices` (Props. 4, 5, 7; permutation 0-based), `LinearFeedbackInclusion(f, J, n_x, n_u, n_w, K, permutation=, variant=).at(x_nom, u_ff, w_nom)` (eq. (6); corrected default, R-0035), `decomposition_inclusion(D, n_x, n_u)`, `jacobian_bound_inclusion(image, n_u)` | `F = ddma.inclusion_function(fn, n_x, n_u, n_w, ...)`, `F.image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)`, `F.assumption()`, `F.guarantee`; `ddma.natural_inclusion`, `ddma.jacobian_inclusion`, `ddma.mixed_jacobian_inclusion`, `ddma.mixed_jacobian_matrices` (Jacobian handle returns k x n_x x n_z, or constant bounds `{J_lo, J_hi}`; permutation 1-based), `ddma.linear_feedback_inclusion(f, J, n_x, n_u, n_w, K, x_nom, u_ff, 'w_nom', .., 'variant', ..)`, `ddma.decomposition_inclusion(d, n_x, n_u, n_w)` (a handle of `ddma.sign_stable_decomposition`), `ddma.jacobian_bound_inclusion(f, A_lo, A_hi, n_u, 'B_lo', .., 'w_lo', ..)` | ≤ 1e-12 (Table 1, every inclusion on a toy system, the counterexample box of eq. (6)) |
| `embedding.EmbeddingSystem(F, time=, tau=, W=, X=, U=, method=, substeps=)`: `successor`, `step`, `field`, `vector_field`, `trajectory`, `box_dynamics().box_image`, `containment_guarantee()`, `as_abstraction(concrete)`; `build_embedding_abstraction(emb, X, inputs, cells or RectangularPartition)`; core `IntervalPairs`, `BoxSubsets`, `OutputInclusion`, `BoxMembership`, `InputBox`; Python only: `safety_controller` (use `ddma.safety`), `capabilities`, `to_dict`, `n_evaluations` of the bounded-derivative inclusion | `E = ddma.embedding_system(F, 'time', .., 'tau', .., 'W', .., 'X', .., 'U', .., 'method', .., 'substeps', ..)`: `E.successor`, `E.step`, `E.field`, `E.vector_field`, `E.trajectory`, `E.box_image`, `E.containment_guarantee`; `ddma.as_abstraction(E, concrete)`; `ddma.build_embedding_abstraction(E, Xedges, inputs)`; `ddma.interval_pairs`, `ddma.box_subsets`, `ddma.output_match('inclusion')`, `ddma.witness('box_membership', n)`, `ddma.interface('input_box', m)` | ≤ 1e-12 discrete time, ≤ 1e-11 continuous time (RK4 and Euler), the source's pendulum tubes (both closed-loop variants, constraint -1.3962e-4) ≤ 1e-10; relation, statuses (R-0034) and exact grid transitions (`run_embedding_tests.m`) |
| `reduction.balanced_truncation(system, order)` (Tran et al. 2017, Sec. 3.1; square-root form), `reduction.hankel_singular_values(system)` | `bt = ddma.balanced_truncation(T, k)` (struct: `reduced`, `hsv`, `W`, `V`, `pairing`), `ddma.hankel_singular_values(T)` (Lyapunov equations by Bartels-Stewart, no toolbox) | Hankel singular values ≤ 1e-9 relative; reduced model equal up to the signs of the states (Markov parameters, absolute values ≤ 1e-8) |
| `reduction.peak_error_bound(bt, X0, U, method=, rtol=, max_steps=)` (`"exact_sum"`, `"tran2017"`), `reduction.tran2017_bound(bt, X0, U)` (Thm. 3, Thm. 1 corrected) | `ddma.peak_error_bound(bt, 'X0', .., 'U', .., 'method', 'auto', 'rtol', 1e-9, 'max_steps', 1e6)`, `ddma.tran2017_bound(bt, X0, U)` | ≤ 1e-8 relative, same number of exact steps (`reference_reduction.json`, including the building model of Table 4 and its sampled version) |
| `BalancedTruncation.as_abstraction(X0, U, bound=)`, `reduction.BoxImage(G, box)`, `core.Distance(norm)` | `ddma.as_abstraction(bt, 'X0', .., 'U', ..)` or `ddma.as_abstraction(bt, 'bound', b)`, `ddma.box_image(G, B)`, `ddma.output_match('distance', norm)` | same precision (≤ 1e-8 relative), relation and guarantees |
| `core.NormMetric(p)`, `WeightedNorm(w, p)`, `QuadraticNorm(M)`, `PullbackMetric(base, G)` (matrix G), `DiscreteMetric()`; `core.Distance(norm=, metric=)`, `Deviation()`, `AtStep(inner)`, `ErrorRange(lo, hi)`, `PerStep(values)`, `Precision(eps)` with those values, approximate composition (precisions add, Tabuada 2009, Prop. 11.10); Python only: `ProductMetric`, `FunctionMetric`, `PullbackMetric` through a function, `metric_from_dict`, systems with a step counter (`with_step_counter`, `StepCounted`), so MATLAB refuses relations with `at_step` | `ddma.metric('norm', p)`, `ddma.metric('weighted_norm', w, p)`, `ddma.metric('quadratic_norm', M)`, `ddma.metric('pullback', base, G)`, `ddma.metric('discrete')`; `ddma.output_match('distance', d)` (d a metric or the short norm), `ddma.output_match('deviation')`, `ddma.output_match('at_step', inner)`, `ddma.deviation_range(lo, hi)` (renamed: `ddma.error_range` is kept free), `ddma.per_step({...})`, `ddma.precision(eps)` (field `exact`), `ddma.compose` | same distances, matches and side conditions (`run_metric_tests.m`) |
| `core.StochasticSystem`, `AffineNoise`, `GaussianNoise`, `UniformNoise`, `IndependentNoise`, `SampledNoise`, `clopper_pearson` (random systems, wave 6): **Python only** | none yet |
| `core.Signal`, `signal_distance`, `behaviour_inclusion`, `admits`, `live_states`, `history_abstraction`, `as_behaviour_inclusion` (core change CR-1): **Python only** | none yet; the relation kind `behaviour_inclusion` is in the shared table, and MATLAB `ddma.compose` refuses to chain two such steps | not applicable |
| `core.HybridSystem`, `ModeJump`, `StepRule`, `HybridStep`, `RateFlow`, `OracleFlow`, `build_hybrid_abstraction`, `UnboundedGrid` (hybrid systems): **Python only** | none yet |

## Reinforcement learning

| Python | MATLAB | Tested against Python |
|---|---|---|
| `ddma.tools.rl.SafetyFilterWrapper(env, controller, state_fn=, penalty=, reset_in_domain=)` (Gymnasium) | `ddma.safe_step(step, A, allowed, state_fcn, penalty)`, `ddma.safe_reset(reset, A, allowed, state_fcn)` (step/reset functions in the form of the RL Toolbox's `rlFunctionEnv`) | same safe actions (300 random states) |
| `ddma.tools.rl.CruiseControlEnv` | `matlab/examples/cruise_control_env.m` | same dynamics and reward |

## Assumption monitor

| Python | MATLAB | Tested against Python |
|---|---|---|
| `check_data(Z, R, slope_lo, slope_hi, w_lo, w_hi, signs=, tol=, prune=, backend=)` → `DataCheck` (`ok`, `violating`, `worst`, `worst_pair`, `conflicts`, `needed`, `suspects()`, `report()`) | `R = ddma.check_data(Z, Y, slope_lo, slope_hi, d_lo, d_hi, opts)` (struct with the same fields; `suspects`, `report` as fields; indices 1-based) | same counts, worst pair, conflicts, needed changes |
| `AssumptionMonitor(slope_lo, slope_hi, w_lo, w_hi, on_violation=, widen=, widen_limit=, slope_limit=, margin=, full=, sample=, prune=, callback=, tol=, seed=, backend=)` | `M = ddma.monitor(slope_lo, slope_hi, d_lo, d_hi, opts)` (same option names in a struct; `widen` = `{'slope_lo', i, j}`, 1-based; unknown options are an error) | — |
| `AssumptionMonitor.monotone(signs, w_lo, w_hi, m=, n=)` | `ddma.monitor_monotone(signs, d_lo, d_hi, opts)` | — |
| `AssumptionMonitor.for_model(model, Z, R)` | `ddma.monitor_for_model(S, Z, Y, opts)` (S from `ddma.fit`, `ddma.bd_fit`, `ddma.growth_map`) | same slope intervals |
| `.add(Z, R)`, `.check(Z, R)` → list of `Violation` (`index`, `output`, `level`, `gap`, `witness`, `found_at`) | `ddma.monitor_add(M, Z, Y)`, `[M, viol] = ddma.monitor_check(M, Z, Y)` (struct array, indices 1-based, no witness = `nan`) | same violations, levels, gaps (≤ 1e-12), witnesses and `found_at`, also for level 2 (same random samples) |
| `.flush()`, `.status()`, `.pending` | `[M, viol] = ddma.monitor_flush(M)`, `ddma.monitor_status(M)` | same violations |
| `.observe(X, U, Xn)` (with `g=`, `features=`) | `ddma.monitor_check(M, Z, X' - g)` | — |
| `.needed()` | `ddma.monitor_needed(M)` | ≤ 1e-12 |
| `.widen(target)` | `ddma.monitor_widen(M, target)` | same widened bounds |
| `.data(quarantined=False)`, `.quarantine()` | `[Z, Y] = ddma.monitor_data(M, quarantined)`, `ddma.monitor_quarantine(M)` | same quarantine flags |
| `.consistent()`, `.reset()`, `.report()` | `ddma.monitor_consistent(M)`, `ddma.monitor_reset(M)`, `ddma.monitor_report(M)` | same verdict |
| `.rebuild_index()` | `ddma.monitor_rebuild_index(M)` | — |
| `.ok`, `.fallback_active`, `.fallback_reason`, `.needs_refit`, `.set_model(...)` | `isempty(M.violating)`, `M.fallback_active`, `M.fallback_reason`, `M.needs_refit`, `M.model = S` | same fallback |
| pair checks in C++ (`backend="cpp"` / `"numpy"`) | MEX `ddma_monitor_mex` (`backend` `'mex'` / `'matlab'`) | MEX = `.m` code bit for bit, 1–3 threads, with and without pruning |

Tests: `matlab/tests/run_monitor_tests.m` (reference written by `matlab/tests/make_reference_monitor.py`).

## Safe envelopes (no grid)

| Python | MATLAB | Tested against Python |
|---|---|---|
| `monotone_envelope(X, Xn, U, w_lo=, w_hi=, x_lo=, x_hi=, state_signs=, input_signs=, u_lo=, u_hi=)` | `ddma.monotone_envelope(X, Xn, U, opts)` (same option names in a struct) | same corners and (corner, input) pairs |
| `embedding_envelope(X, Xn, U, A_lo, A_hi, B_lo, B_hi, w_lo=, w_hi=, x_lo=, x_hi=, pairs=)` | `ddma.embedding_envelope(X, Xn, U, jx_lo, jx_hi, ju_lo, ju_hi, opts)` (pairs 1-based) | same boxes, input boxes and pairs |
| returned objects `MonotoneEnvelope`, `BoxEnvelope` | structs with the same fields | — |
| `env.contains(x)` | `ddma.envelope_contains(E, x)` | same on 2,000 states |
| `env.safe_input(x, u_desired)` | `ddma.envelope_input(E, x, u_desired)` | same inputs |
| `ddma.methods.invariance.maximal_points`, `max_min_cones` | `ddma.maximal_points`, `ddma.max_min_cones` | equal |

Tests: `matlab/tests/run_invariance_tests.m` (reference written by `matlab/tests/make_reference_invariance.py`).

## Threads

| Python | MATLAB | Tested |
|---|---|---|
| `ddma.set_num_threads(n)` (`None` or 0: default, all cores or `OMP_NUM_THREADS`) | `ddma.set_num_threads(n)` (`[]` or 0: default) | same bits for 1, 2 and all threads (`tests/test_threads.py`, `matlab/tests/run_threads_tests.m`) |
| `ddma.get_num_threads()`, `ddma.openmp_available()` | `[n, openmp] = ddma.get_num_threads()` | — |
| `ddma.compiled_backend_available()` | `exist('ddma_fit_mex', 'file') == 3` | — |

See [the speed guide](performance.md).

## Partitions and plots

| Python | MATLAB |
|---|---|
| `RectangularPartition.uniform(lo, hi, n)` | `ddma.uniform_partition(lo, hi, n)` |
| `RectangularPartition.with_margins(...)` | `ddma.margin_partition(...)` |
| `RectangularPartition.from_data(Z, lo, hi)` | `ddma.data_partition(Z, lo, hi)` (tested) |
| `ClippedGrid(lattice_edges, lo, hi)`, `ClippedGrid.centred(X, cells)`, `RectangularPartition.lattice()` (final pass FP-5); `symbolic.grid_partition(..., clip=True)`, `build_abstraction(..., clip=True)`, `forward_complete.build_symbolic_model(..., clip_to=)` | none yet. The box-image builders that take edges (`ddma.build_jacobian_bound_abstraction`, `ddma.build_mixed_monotone_abstraction`) accept the cut edges as `Xedges` (non-uniform edges) |
| `RectangularPartition.product(P1, P2)`, `.project(dims)` | `[E1(:); E2(:)]`, `E(dims)` |
| `.locate(Z)`, `.cell_bounds(idx)` | `ddma.locate(edges, Z)`, `ddma.cell_bounds(edges, sub)` |
| `ddma.plotting.plot_staircase_bounds`, `plot_set_3d`, `plot_set_2d` | `ddma.plot_bounds`, `ddma.plot_set` |

## Helpers

MATLAB needs a few small functions that Python gets from NumPy or keeps internal:

| Python | MATLAB |
|---|---|
| `partition.shape` | `ddma.grid_shape(edges)` |
| `partition.search(i, z, side)` (= `numpy.searchsorted`) | `ddma.searchsorted(e, z, side)` |
| `numpy.ravel_multi_index` / `numpy.unravel_index` | `ddma.flat_index(shape, sub)` / `ddma.all_subs_of(shape, f)`, `ddma.all_subs(shape)` (MATLAB order, 1-based indices) |
| `numpy.random.default_rng(n)` | `ddma.seed(n)` (MATLAB and Octave) |
| internal: successor-box test of the synthesis | `ddma.box_all_in(A, W, backend)` |
| internal: certified LP bound of the `lin_*` methods (`ddma.numerics._box_lp.max_min_affine`) | `ddma.max_min_affine(...)` |

## Examples

| Python (`examples/`) | MATLAB (`matlab/examples/`) |
|---|---|
| `scalar_map.py` | `scalar_map.m` |
| `bounded_derivative_map.py` | `bounded_derivative_map.m` |
| `adaptive_cruise_control.py` | `acc_safety_filter.m` |
| `pendulum_bounded_derivatives.py` | `pendulum_bounded_derivatives.m` (coarser grid) |
| `lazy_synthesis.py` | `lazy_synthesis.m` |
| `rl_safety_filter.py` (PPO with Stable-Baselines3) | `rl_safety_filter.m` (exploring agents; with the RL Toolbox, train any agent on `rlFunctionEnv(..., safeStep, safeReset)`) |
| `envelope_room_cooling.py` | `envelope_room_cooling.m` |
| `envelope_nonlinear.py` | `envelope_nonlinear.m` |
| tutorial 4 of the docs (`docs/tutorials/04-online-learning.md`) | `online_refinement.m` |

The examples use random data, so the two languages draw different samples and print slightly different numbers; on the same data the results are equal (tested).

## Differences that remain

- **Paper reproductions** (`reproductions/`) are Python scripts; `matlab/examples/paper_figures.m` redraws the paper figures in MATLAB.
- **LP final steps** (`'lin_mono'`, `'lin_growth'`) and `estimate_derivative_bounds` need `linprog` (Optimization Toolbox) in MATLAB; Octave has `glpk` built in. The LP bounds are certified by weak duality in both languages, so they are sound whatever the solver.
- **RL training** in MATLAB needs the Reinforcement Learning Toolbox; ddma's filter functions do not, and the MATLAB example runs without it.
- **Compiled kernels**: Python builds them on install; MATLAB with `build_mex` (plain MATLAB code is used otherwise, with the same results). Both use threads (OpenMP) when the compiler supports it; the plain MATLAB code runs on one thread.

## Benchmark suite

| Python | MATLAB | Tested against Python |
|---|---|---|
| `ddma.benchmarks.ids(tag=)` | `ddma.benchmarks.ids(tag)` | same list |
| `b = ddma.benchmarks.get(id)` (a `Benchmark` record) | `b = ddma.benchmarks.entry(id)` (a struct with the same fields) | dynamics ≤ 1e-12 relative, sets, tags and source exact (`matlab/tests/run_benchmark_tests.m`) |
| `b.system.step(x, u, w)` (`rhs` in continuous time), `b.system.simulate(x0, U, W)` | `b.system.step(X, U, W)` (`rhs`), `ddma.benchmarks.simulate(b, x0, U, W)` | as above |
| `ddma.core.SetValuedMap(function, domain, n_r, disturbance=)`, `.evaluate(z, w)`, `.sample_pairs(rng, n)` | `ddma.set_valued_map(fun, Z, n_r, 'disturbance', W)`, `.evaluate(Z, W)` (field `fun`, as `function` is a keyword; no `sample_pairs`) | values in `run_benchmark_tests.m` |
| `b.noise` (view of `b.system`) | `b.noise = ddma.benchmarks.noise_view(b.system, data_law)` | kind compared |
| `Box(lo, hi)` (= `ddma.core.Box`) | `ddma.benchmarks.box(lo, hi)` (= `ddma.box`) | exact |
| `FiniteSet(points)` (= `ddma.core.FiniteSet`) | `ddma.benchmarks.finite_set(points)` (`ddma.finite_set`; a row vector is read as scalars) | exact |
| `ddma.benchmarks.System(...)` (deprecated factory) | `ddma.benchmarks.make_system(...)` (deprecated, warns) | returns the core record |
| `state_names`, `input_names`, `disturbance_names` on the state-space records | the same name-value options and fields | not in `to_dict` |

## Core records (roadmap M1.1)

Python records of `ddma.core` are MATLAB structs with a `type` field; lists are cell arrays.
`matlab/tests/run_core_tests.m` compares them with the Python records of the same examples
(`matlab/tests/reference_core.json`, written by `make_reference_core.py`): kinds,
directions, witnesses, interfaces, sources, statuses, assumptions and confidences.

| Python | MATLAB | Tested against Python |
|---|---|---|
| `core.Box(lo, hi)`, `core.IndexSet(n)` | `ddma.box(lo, hi)`, `ddma.index_set(n)` | fields |
| `core.DiscreteTime(tau)`, `core.ContinuousTime()`, `core.Uncertainty(support, distribution)` | `ddma.discrete_time(tau)`, `ddma.continuous_time()`, `ddma.uncertainty('support', S, 'distribution', d)` | fields |
| `core.UnknownSystem(X, U, ...)` and the other system records | `ddma.system_record('state_space', X, 'input_space', U, ...)` | class, name, outputs |
| `core.Citation`, `core.Assumption`, claims, `core.Guarantee` | `ddma.citation`, `ddma.assumption`, `ddma.claim(kind, ...)`, `ddma.guarantee(claim, ...)` | yes |
| `g.overall_confidence()`, `g.conditional()` | `ddma.overall_confidence(g)`, `ddma.is_conditional(g)` | yes |
| `core.Precision`, `core.Equal()`, `core.Identity()`, `core.CellMembership(P)`, `core.SameInput()`, `core.CellInputs(P)`, `core.Relation(kind, left, ...)` | `ddma.precision`, `ddma.output_match('equal')`, `ddma.witness('identity' / 'cell_membership', edges)`, `ddma.interface('same_input' / 'cell_inputs', edges)`, `ddma.relation(kind, left, ...)` | yes |
| `core.relation_kind(key)`, `core.register_relation_kind(k)`; `RelationKind.stochastic`, `.refine`, `.play`; `core.register_transfer(name, meaning)` (M1 review D5) | `ddma.relation_kind(key)`, `ddma.register_relation_kind(s)`; fields `stochastic` (from the table), `refine` (handle `rc = refine(ctrl, a)`) and `play.(left)` (handle `rep = play(a, sim, opts)`: the whole falsifier, where Python's `Player` plays per pair); `ddma.register_transfer(name, meaning)` | same table file |
| `core.has(obj, Capability)`, `obj.capabilities()` (M1 review D2) | none: MATLAB structs carry a handle field for each capability they have (`step`, `rhs`, `successor_box`, `enabled`, `successors`), so `isfield` is the check | n/a |
| `core.Abstraction(...)`, `core.Method(...)`, `core.compose(inner, outer, strict=)` | `ddma.abstraction_record(...)`, `ddma.method_record(...)`, `ddma.compose(inner, outer, 'strict', s)` | partly: both refuse chains without a rule and two different middle systems (MATLAB cannot tell two unknown systems without a name apart); MATLAB composes alternating simulations only (no simulation or feedback-refinement composition, no chain rules, `ChainTransfer`) |
| `SymbolicAbstraction.as_abstraction()` | `ddma.as_abstraction(A, S)` | yes |
| `GridAbstraction.as_abstraction(system=None)` for every grid method (PRs 77, 80): `symbolic.build_abstraction`, `growth_bound.build_growth_bound_abstraction`, `mixed_monotone.build_mixed_monotone_abstraction`, `jacobian_image.build_jacobian_bound_abstraction`; Python only: Kazemi (`scenario_growth`), oracles, `system=` on the builders (the embedding grid is in MATLAB since the embedding port) | `ddma.as_abstraction(G)` or `ddma.as_abstraction(G, sys)` for the structs of `ddma.build_symbolic_abstraction`, `ddma.build_growth_bound_abstraction`, `ddma.build_mixed_monotone_abstraction` (option `'source'` for where `d` comes from) and `ddma.build_jacobian_bound_abstraction` (new fields `domain`, `time`, `method_name`, `method_parameters`) | systems, relation, guarantee, method name and grid (`reference_grid_records.json`, `run_grid_record_tests.m`); MATLAB `method_parameters.how` of `ddma.build_symbolic_abstraction` is always "growth bound given by the caller" (a handle carries no type) |
| side conditions of `feedback_refinement` (Reissig et al. 2017, Def. V.2: concrete on the left, $U_a \subseteq U_c$ through the interface, strict cell relation) and "no output condition, no output match" in `core.Abstraction` | the same checks in `ddma.abstraction_record` (`ddma.internal.check_relation`) | same refusals |
| `interval_reachability.MonotoneReachability`, `MixedMonotoneReachability` (discrete and continuous time, `X`, `n_checks`), `SampledDataMixedMonotone`, `GrowthBoundReachability`, `JacobianBounds`, `decomposition_points`, `orthant_signs`, `ode_flow`, `sensitivity_bounds_interval`, `sensitivity_bounds_sampled`, `select_method`; `oracles.build_oracle_abstraction` (PR 78, TIRA) | `ddma.monotone_reachability`, `ddma.mixed_monotone_reachability`, `ddma.sampled_data_mixed_monotone`, `ddma.growth_bound_reachability` (structs with `box_image`, `successor_box`, `assumption`, `guarantee`), `ddma.jacobian_bounds` (local bounds n x n x k), `ddma.decomposition_points`, `ddma.orthant_signs` (`ok` flag instead of None), `ddma.ode_flow` (struct with handle `map`; ode45), `ddma.sensitivity_bounds_interval`, `ddma.sensitivity_bounds_sampled` (MATLAB's own random points), `ddma.select_reachability_method`, `ddma.build_oracle_abstraction(oracle, Xedges, inputs, 'X', ...)` | boxes, assumptions, sources, transitions (`reference_interval_reachability.json`): discrete time 1e-12, continuous time 1e-7 (ode45 vs SciPy RK45); sampled sensitivities equal at the corners |
| `model.guarantee` (four models) | `ddma.model_guarantee(S)`, `ddma.model_guarantee('msm', d_lo, d_hi, signs)` | yes (`fit`, `bd_fit`) |
| `Controller.guarantee` | `ddma.controller_guarantee(A, S, 'safety' / 'reach_avoid')` | yes |
| `MonotoneEnvelope.guarantee`, `BoxEnvelope.guarantee` | `ddma.envelope_guarantee(E)` | yes |
| `core.estimated_bounds_assumptions(...)`, `model.assumption_records = ...` | `ddma.estimated_bounds_assumptions(...)`, `S.assumption_records = ...` | yes |
| `core.carry_over(goal, a)`, `core.Goal`, `core.refine` for feedback refinement and for controllers with memory (MS.3) | the fields `goals`, `goal_conditions`, `goal_sources`, `goal_results`, `probability_error` of `ddma.relation_kind(key)` | partly: same table file; the check itself, also in the solvers (`core.ask_carry_over`), is planned |
| `core.Promise`, contracts with a time limit in `core.check_contracts` (14b) | none | planned; `Promise.to_dict` gives the monitor as plain data |
| `methods.promise_search`, promises found by a search (14a); `sees` in `methods.promise_control.control_part` | none | planned |
| `core.Observation` (what a controller sees: sensor, losses, delay) | none | planned |
| `core.ReadingModel`, `core.Plan`, `synthesis.noisy_readings` (controllers that see only noisy readings) | none | planned |
| `core.NoisySensor`, `core.sensed_abstraction`, `synthesis.noisy_systems` (the same for real systems) | none | planned |
| `core.GaussianFilter`, `methods.kalman_abstraction` (controllers that act on a Kalman filter) | none | planned |
| `core.split_system`, `core.finest_parts`, `Network.state_index`, `Network.input_index` (one system taken apart into a network) | none | planned, with the networks |
| `core.DirectOutput`, `core.Coupling`, `Network.linear_system`, networks with controllers that react at once or act at fixed times (R-0376) | none | planned, with the networks |
| contracts with a probability: `core.joint_probability`, `core.share_probability`, `core.estimate_contracts`, `interconnect(noise=...)` (14c) | none | planned, after the networks |
| `core.refine(ctrl, a)`; `rc(x)`, `rc.start`, `rc.choose`, `rc.update` (M1.1b) | `rc = ddma.refine(allowed, a)`; `rc.choose(x, m, pick)`, `rc.start(x)`, `rc.update(m, ua, xn)` | yes (inputs on a grid of states, guarantee) |
| `core.check_relation(a, sim, rng, n, states=...)` (M1.1b) | `ddma.check_relation(a, sim, 'states', X, ...)`, `sim(x, u)` without an rng | yes (counts with given states and a deterministic simulator) |
| `MinimalSimulatingMap.box_bounds(z_lo, z_hi)` (M1.2) | `ddma.msm_box_bounds(Z, Y, d_lo, d_hi, zlo, zhi, signs)` | equal to `fit` on cells, in both languages |
| `SymbolicAbstraction(X, U, msm, g_bounds, features)` (M1.2) | `ddma.abstraction(Xe, Ue, ddma.msm_dynamics(Z, Y, d_lo, d_hi, signs, g_bounds, features))` | equal to the `fit` abstraction, in both languages |
| any object with `successor_box(x_lo, x_hi, u_lo, u_hi)` (`core.BoxDynamics`, M1.2) | `ddma.box_dynamics(@(xlo, xhi, ulo, uhi) ...)` | same transitions; record and guarantee as Python |
| `core.FiniteSet(points)` (M1.3) | `ddma.finite_set(points)` (handles `contains`, `index` 1-based, `sample`, `box_hull`). Rows are points in both; a Python 1-D array of k scalars is a MATLAB column, and a MATLAB row vector is one point | fields |
| `FinitePointPartition(points)`; `index_of`, `cell`, `cells_meeting` (M1.3) | `ddma.point_partition(points)`; the same handles, 1-based | yes |
| `TransitionData(X, U, Xnext, outputs=..., successor_outputs=...)` (M1.4); `.arrays()`, `.regression(g)`, `transitions_to_data(data, g=g)` | `ddma.transition_data(X, U, Xnext, 'outputs', ..., 'successor_outputs', ...)`; `ddma.transition_arrays(D)`, `ddma.transitions_to_data(D, [], [], g)`. Absent fields are `None` in Python and `[]` in MATLAB; a Python 1-D array of N scalars is a MATLAB column | fields (`reference_transition_data.json`) |
| `core.DiscreteTimeSystem(f, X, U, ...)`, `core.ContinuousTimeSystem(f, X, U, ...)` (M1.5); `.step`, `.rhs`, `.discretize(tau, substeps)` (old name `.sample`) | `ddma.discrete_time_system(f, X, U, ...)`, `ddma.continuous_time_system(f, X, U, ...)`; handles `step`, `rhs`; `ddma.discretize(T, tau, substeps)` (old name `ddma.sample_system`; the same Runge-Kutta steps) | records, steps and sampled steps to 1e-12 (`reference_statespace.json`) |
| `core.LinearSystem(A, B, X, U, E=..., c=..., C=..., D=..., disturbance=...)` (M1.5); `.successor_box`; `LinearSystem.from_control(sys, X, U)` | `ddma.linear_system(A, B, X, U, 'E', ..., 'c', ..., 'C', ..., 'D', ..., 'disturbance', ...)`; handle `successor_box`, so `ddma.abstraction(Xe, Ue, L)` works. No python-control conversion in MATLAB | record, step and successor box to 1e-12 |
| `T.sample_transitions(rng, n, states=..., inputs=...)` (M1.5) | `ddma.sample_transitions(T, n, 'states', ..., 'inputs', ...)` | contents differ (each language's generator); both checked against the model |
| `SymbolicAbstraction(X, FinitePointPartition(points), model, ...)` (M1.3) | `ddma.abstraction(Xe, ddma.point_partition(points), S, ...)` | counts on shared deterministic data (`test_matlab_parity_counts`) |
| `growth_bound.LipschitzBounds`, `subcell_points`, `bias_term`, `fit_growth_matrix`, `growth_bound`, `build_growth_bound_abstraction(simulate, X, inputs, w_bar, tau, lipschitz, k, bias=..., rng=...)` (M2.1, Ajeleye et al. 2023; Python only: `domain=`, `workers=`, `growth_bound_samples`); `.finite_system()`, `.guarantee`, `.n_transitions()` | `ddma.lipschitz_bounds`, `ddma.subcell_points`, `ddma.bias_term`, `ddma.fit_growth_matrix`, `ddma.methods.growth_bound`, `ddma.build_growth_bound_abstraction(simulate, Xedges, inputs, w_bar, tau, lipschitz, k, 'bias', ..., 'random', true)`; fields `finite_system` (handles `enabled`, `successors`, 1-based), `guarantee`, `n_transitions`; cells in column-major order, usable by `ddma.safety` | points, biases, reach boxes and transitions exactly or to 1e-7; fitted matrices by their optimal values (the minimiser of program (13) need not be unique, `reference_growth_bound.json`) |
| `core.parse_ltl(text)`, `Formula.to_spot()`, `.to_dict()` (MS.1) | `ddma.ltl_parse(text)` (struct tree: `op`, `name`, `args`), `ddma.ltl_string(f)` | text and trees (`reference_specifications.json`) |
| `Formula.nnf()`, `.atoms()`, `.literals()`, `.evaluate(valuation)`, `.nnf().holds(literals)` (MS.1) | `ddma.ltl_nnf(f)`, `ddma.ltl_atoms(f)`, `ddma.ltl_literals(g)`, `ddma.ltl_evaluate(f, valuation)`, `ddma.ltl_holds(f, literals)` | yes |
| `core.read_hoa(text or path)`, `Automaton.to_hoa()`, `.step`, `.step_conservative`, `.is_deterministic()`, `.is_complete()`, `.is_alternating` (MS.1) | `ddma.hoa_read(text or file)`, `ddma.hoa_write(A, file)`, `ddma.automaton_step(A, s, letters, 'exact' / 'conservative')`, `ddma.automaton_properties(A)`. States are 1-based in MATLAB, 0-based in Python and in the file; acceptance sets keep the file's numbers in both | automata, written text and steps |
| `core.label_cells(partition, propositions, names)` → `CellLabels` (`.mask(literal)`, `.holds(guard)`, `.partly(name)`) (MS.1) | `ddma.cell_labels(edges, props, names)` (fields `inside`, `outside`, `partly`), `ddma.label_mask(L, literal or guard)`. Cells in column-major order | masks |
| `core.TemporalSpecification(propositions, formula, automaton)`, `.safety(S)`, `.reach_avoid(T, O)` (MS.1) | `ddma.temporal_specification(props, 'formula', f, 'automaton', A)`, `ddma.temporal_specification('safety', S)`, `('reach_avoid', T, O)` | the masks ddma.safety and ddma.reach_avoid get today |

In MATLAB, `ddma.as_abstraction` gives `T_symb` the handles `enabled(q)` and
`successors(q, p)` (1-based indices), witnesses have `contains(x_c, x_a)` and interfaces
`concrete_inputs(x_c, x_a, u_a)`; these are what `ddma.refine` and `ddma.check_relation`
use. Random draws (sampled states, `'random'` picks) use each language's own generator, so
they are compared only through deterministic settings.

MATLAB has no model with `successor_bounds` (its `bd_fit` is a map, used with `g_bounds`),
so `ddma.as_abstraction` always gives the two-step chain (marked new and unproven for a
`bd_fit` map). Repeated records in a guarantee chain are found in MATLAB by record id and
content (an edited copy is a new record) and in Python by identity; for records built by
ddma the two agree.
