# Theory register

Every mathematical result that ddma's code relies on has an ID here, of the form `R-` and four
digits (for example `R-0002`). One result per page: its statement, its proof or the source
that proves it, its status, and the code that uses it. Definitions and notation stay on the
[Concepts](../getting-started/concepts.md) page; a result page uses its symbols.

## Status

| status | meaning |
|---|---|
| **published** | proven in a published source, cited down to the theorem and checked at the source |
| **new, reviewed** | ddma's own result; a written proof was checked by an independent review; not published |
| **new, unproven** | ddma's own result without a reviewed proof |

A result is only as proven as its weakest step: a code guarantee that rests on a *new* result
is marked `new_unproven` in code (see {class}`ddma.core.Guarantee`), even after review, until
the result is published.

## What is public

- **Published results** have a full page here.
- **New results** are possible papers. Their statement and proof are kept in private notes
  until they are published; this register lists only the ID, a short title, the status and
  the code that uses it. Code and documentation cite a new result as
  "new, unproven (`R-00xx`)", or "new, reviewed (`R-00xx`)" once its proof has been reviewed.
- A one-line consequence of a definition that would not be a contribution in a paper (for
  example "with $\varepsilon = 0$ the approximate relation is the exact one") needs no ID; it
  stays inline on the Concepts page, marked **[elementary]**. When in doubt, it gets an ID and
  stays private.
- When a new result is published, its page moves here under the same ID with status
  *published*, and the code's label is updated. IDs are never reused.

## Adding a result

Add a result when code first needs it, not ahead of time. Take the next free ID in the tables
below, copy the [page template](template.md), and add a row. Code that relies on the result
cites its ID in the docstring or in the guarantee's note.

## Published results

| ID | result | source | used by |
|---|---|---|---|
| [R-0001](R-0001.md) | the data-driven system is an alternating simulation of the real one | thesis Prop. 15; TAC 2024 Prop. 7 | {meth}`ddma.SymbolicAbstraction.as_abstraction` |
| [R-0002](R-0002.md) | the abstraction chain $T_{\text{symb}} \preceq_{AS} T_{\text{data}} \preceq_{AS} T_{\text{sys}}$ | thesis Thm. 3; TAC 2024 Thm. 3 | {meth}`ddma.SymbolicAbstraction.as_abstraction`, {class}`ddma.Controller` |
| [R-0003](R-0003.md) | alternating simulation relations compose | Tabuada 2009, Prop. 4.23 | {class}`ddma.core.Abstraction` (steps) |
| [R-0004](R-0004.md) | controller refinement through an alternating simulation | Tabuada 2009, Prop. 8.7, 6.3, 4.9 | {func}`ddma.core.refine` |
| [R-0005](R-0005.md) | the safety fixed point and its controller | Tabuada 2009, Thm. 6.6; thesis Alg. 2 | {func}`ddma.safety` |
| [R-0006](R-0006.md) | the reachability fixed point and its controller | Tabuada 2009, Thm. 6.10; thesis Alg. 3 | {func}`ddma.reach_avoid` |
| [R-0007](R-0007.md) | controllers transfer through a feedback refinement relation | Reissig et al. 2017, Thm. V.4, VI.3 | not used yet (see R-0012) |
| [R-0008](R-0008.md) | confidence of estimated derivative bounds | TAC 2024, Prop. 9 | {func}`ddma.estimate_derivative_bounds`, {func}`ddma.methods.bound_estimators.validate_on_holdout` |
| [R-0009](R-0009.md) | controller refinement through an $\varepsilon$-ASUAS, and its composition | Saoud et al. 2026, Thm. 1, Prop. 1 | relation kind `upper_alternating_simulation` in `ddma/core/relation_kinds.json` |
| [R-0019](R-0019.md) | sign patterns other than $+1$ by a change of variables | thesis Sec. 2.4 (linear $f$); TAC 2024, Sec. V-B | monotone models with `signs` ({class}`~ddma.MinimalSimulatingMap`, {class}`~ddma.PartitionedSimulatingMap`) |
| [R-0023](R-0023.md) | the minimal simulating map of monotone data | TAC 2024, Thm. 1 | {class}`ddma.MinimalSimulatingMap` |
| [R-0024](R-0024.md) | the minimal simulating map on a rectangular partition, $\sigma \circ \phi$ | TAC 2024, Thm. 2 | {class}`ddma.PartitionedSimulatingMap`, MATLAB `ddma.fit` |
| [R-0039](R-0039.md) | confidence of the largest-slope Lipschitz estimate (fresh pair) | Campi and Garatti 2008, Thm. 1 ($d = 1$) | {func}`ddma.methods.bound_estimators.max_slope_lipschitz` |
| [R-0040](R-0040.md) | truncated quadratic bisimulation functions of stable constrained linear systems, the precision game and the projection algorithm | Girard and Pappas 2007 (Automatica), Thm. 4.6, 2.8, 2.9, 5.3, Alg. 5.4 | {func}`ddma.methods.approximate_bisimulation.approximate_bisimulation`, {func}`ddma.methods.approximate_bisimulation.projection_bisimulation` |
| [R-0041](R-0041.md) | simulation functions and linear interfaces for hierarchical control of linear systems; abstraction maps and $\Pi$-related abstract systems | Girard and Pappas 2009 (Automatica), Thm. 1, 2, 4, Prop. 1, 2, Lemmas 2-3 | {func}`ddma.methods.hierarchical_control.simulation_function`, {func}`ddma.methods.hierarchical_control.abstract_system`, relation kind `simulation_function` |
| [R-0042](R-0042.md) | approximately bisimilar symbolic models of incrementally stable control systems (lattice, nearest-point transitions, precision-quantisation condition) | Tabuada 2009, Thm. 10.8, 11.12, 11.14, 11.26; Pola, Girard and Tabuada 2008 (Automatica), Thm. 4.1, 5.1 | {func}`ddma.methods.incremental_stability.build_symbolic_model`, {func}`ddma.methods.incremental_stability.safety_controller` |
| [R-0043](R-0043.md) | alternating approximate bisimulation of stable linear systems with control and disturbance labels (reachable-set labels, lattice, precision-quantisation condition (5.5)) | Pola and Tabuada 2009 (SICON), Def. 3.5, 5.1, Thm. 5.2 | {func}`ddma.methods.linear_symbolic.build_linear_symbolic_model`, {func}`ddma.methods.linear_symbolic.linear_safety_controller`, {func}`ddma.methods.linear_symbolic.one_step_controller` |
| [R-0044](R-0044.md) | approximately bisimilar symbolic models of incrementally stable switched systems (common Lyapunov function; multiple Lyapunov functions with dwell time; lattice, conditions (4.1), (4.3)) | Girard, Pola and Tabuada 2010 (TAC), Thm. 2.7, 2.8, 4.1, 4.2 | {func}`ddma.methods.switched_symbolic.build_switched_model`, {func}`ddma.methods.switched_symbolic.switched_safety_controller` |
| [R-0045](R-0045.md) | symbolic models of incrementally forward complete control systems, no stability needed (lattice, transitions to every point within $\beta(\theta, \tau) + \gamma(\mu, \tau) + \eta$, finite model on a box) | Zamani, Pola, Mazo and Tabuada 2012 (TAC), Def. 2.2, Thm. 4.1, Remarks 4.2-4.3, Sec. 4; Vidyasagar 1993, Sec. 2.4 | {func}`ddma.methods.forward_complete.build_symbolic_model`, comparison method `ddma.forward_complete.reach` |
| [R-0046](R-0046.md) | compositional abstraction of networks: storage functions of subsystem pairs composed by a dissipativity condition into a network simulation function; quadratic storage functions of linear subsystems; explicit constants | Zamani and Arcak 2018 (TCNS), Def. 3.1, 3.2, Thm. 3.3, 4.2, 5.5, (5.15) | {func}`ddma.methods.compositional.storage_function`, {func}`ddma.methods.compositional.compose`, {class}`ddma.methods.compositional.NetworkSimulationFunction` |
| [R-0047](R-0047.md) | multi-layered abstraction-based controller synthesis (dyadic layers with sampling times $2^{l-1}\underline\tau$, eager and lazy safety and reach-avoid, complete w.r.t. layer 1); composed growth bounds, intermediate checks, rank selection [elementary] | Hsu, Majumdar, Mallik and Schmuck 2018 (arXiv:1804.02722, HSCC 2018), Algs. 1-4, Thms. 1-4 | {mod}`ddma.methods.multilayer`, comparison method `ddma.multilayer.lazy_reach` |
| [R-0048](R-0048.md) | temporal-logic control of piecewise-affine systems through a control transition system (input regions of Props. 9.1-9.3, robust Chebyshev inputs, stuttering inputs, Prop. 9.4); closed sets, additive disturbance, stuttering margin, game encoding of stuttering [elementary] | Yordanov, Tůmová, Černá, Barnat and Belta 2012 (TAC), as presented in Belta, Yordanov and Aydin Gol 2017, Ch. 6 and 9 | {mod}`ddma.methods.pwa_control`, comparison method `ddma.pwa_control.safety` |
| [R-0055](R-0055.md) | two relations of one kind compose: approximate (bi)simulations (precisions add), feedback refinement relations, stochastic simulations | Tabuada 2009, Sec. 9.1; Reissig et al. 2017, Prop. V.3(b); Haesaert et al. 2017, Thm. 5 | {func}`ddma.core.compose` |
| [R-0059](R-0059.md) | behaviour inclusion and its approximate form (largest output gap at the same instants), decided on finite systems through finite behaviours; a simulation implies it; it composes; the strongest $l$-complete approximation (states = last $l$ outputs) contains the behaviour | Tabuada 2009, Def. 1.3, 1.4, 4.1, Prop. 4.4, 4.9; Baier and Katoen 2008, Thm. 3.30; Girard and Pappas 2007 (TAC), Sec. 4.1, Prop. 4.3, Def. 4.4; Moor and Raisch 1999, Def. 8-9, Prop. 10, Cor. 11, Thm. 12 | {func}`ddma.core.behaviour_inclusion`, {func}`ddma.core.admits`, {func}`ddma.core.history_abstraction`, {func}`ddma.core.as_behaviour_inclusion`, relation kind `behaviour_inclusion` |
| [R-0067](R-0067.md) | symbolic optimal control: the value function as maximal fixed point, an upper bound on the closed-loop cost through a valuated feedback refinement (abstract costs above the concrete ones on the cells), the Dijkstra-like Algorithm 1 and its optimal controller | Reissig and Rungger 2019, Def. III.3, V.3, Thm. IV.1, V.6, Prop. VI.2, Thm. VI.4, Alg. 1, Thm. VII.3 | {func}`ddma.core.optimal_stopping`, {func}`ddma.optimal_control`, {class}`ddma.CostController`, {func}`ddma.cell_costs` |
| [R-0071](R-0071.md) | symmetries transport successor sets: solutions map to solutions, a cell covered by images of a representative has its successors in the images of the representative's successor box (disturbance set enlarged when the symmetry turns it); shift, turn and linear enclosures [elementary] | Sibai, Huriot, Martin and Arcak 2024 (NFM), Sec. 2.2, Thm. 1, 2, Cor. 1 | {class}`ddma.core.SymmetricOracle`, {class}`ddma.core.TranslationSymmetry`, {class}`ddma.core.PlanarRigidSymmetry`, {class}`ddma.core.LinearSymmetry` |
| [R-0073](R-0073.md) | steps of different length chosen by the controller: the union over durations of feedback refinements (one per duration, same relation) is a feedback refinement of the system with inputs $(u, \tau)$; time to target as the cost $\tau$ per step [elementary] | Janssens, Banse, Calbert and Jungers 2025 (CDC), eqs. (6)-(8), Thm. 1; Reissig et al. 2017, Def. V.2, Prop. VII.1 | {func}`ddma.methods.durations.stack_durations`, {class}`ddma.core.StackedTransitions`, {func}`ddma.core.input_durations` |
| [R-0075](R-0075.md) | controllers that read the state with an error: the relation "x may be read in the cell" (measurement map then quantizer) is a feedback refinement when each cell's successors are taken from every state that may be read there and widened by the error again; widening only the successors is not sound; grid form with unmeasured coordinates [elementary]; continuous time with delay | Reissig, Weber and Rungger 2017 (TAC), Sec. VI-B, Thm. VI.4, Cor. VI.5, Ex. VI.6, Prop. VII.1; Liu and Ozay 2016 (NAHS), Def. 3.1, Thm. 4.2 | {func}`ddma.core.build_measured_abstraction`, {class}`ddma.core.MeasuredController`, {func}`ddma.core.cells_inside` |
| [R-0076](R-0076.md) | controllers that remember their readings: knowledge sets (states consistent with the history) abstract the system of histories, and a controller of that abstraction is an output-feedback controller; knowledge sets kept as boxes of a knowledge grid, split per cell before the step, rounded outward; blind first input [elementary] | Majumdar, Ozay and Schmuck 2020 (HSCC), Def. 3.1, 3.3, Thm. 3.2, Cor. 3.4, Alg. 1, Prop. 4.1; Reissig, Weber and Rungger 2017 (TAC), Sec. VI-B | {func}`ddma.core.build_knowledge_abstraction`, {class}`ddma.core.KnowledgeController` |
| [R-0079](R-0079.md) | discrete-time assume-guarantee contracts for invariance compose: if every Moore component satisfies its contract step by step and the guarantees imply the assumptions through the couplings, the network keeps every guarantee; nesting, certificate by an invariant set, non-blocking [elementary] | Saoud, Girard and Fribourg 2018 (ECC), Def. 5, Thm. 1, Thm. 2 | {func}`ddma.core.check_contracts`, {meth}`ddma.core.Network.check_contracts`, {func}`ddma.core.check_component`, {func}`ddma.core.check_compatibility` |
| [R-0084](R-0084.md) | temporal-logic control of affine systems on a polytope by control to facets (generator transition system of cells, Cors. 1-2, Thm. 3); self-loops only at the end of a run and no reversals through the facet just crossed [elementary; the second corrects a gap in Thm. 3] | Kloetzer and Belta 2008 (TAC), Thm. 3; Habets and van Schuppen 2004, Thm. 4.7 | {func}`ddma.methods.facet_control.find_runs`, {class}`ddma.methods.facet_control.FacetController` |
| [R-0085](R-0085.md) | finite bisimulation quotients of controllable discrete-time linear systems on sets adapted to the system (the grid of all cut points, exact shift transitions, Alg. 2.10 refinement to the coarsest quotient) and LTL control through them; coarsest quotient and the alternating bisimulation with the target-block interface [elementary] | Tabuada and Pappas 2006 (TAC), Thm. 2.8, Alg. 2.10, Prop. 4.3, Thm. 5.3; Tabuada 2009, Thm. 8.10 | {func}`ddma.methods.linear_bisimulation.bisimulation_quotient`, {class}`ddma.methods.linear_bisimulation.QuotientController` |
| [R-0086](R-0086.md) | largest bisimulation and simulation relations between continuous-time linear systems with disturbances (linear subspaces; conditions (a)-(d), subspace recursion), abstraction on $z = Hx$, reduction by bisimulation; condition (a) checked once on the limit [elementary] | van der Schaft 2004 (TAC), Thm. 2.10, Alg. 3.3, Thm. 3.4, Prop. 5.2, eqs. (44)-(49), Sec. 4; Megawati and van der Schaft 2018 (IJC), Thm. 2 with Remark 5, Alg. 1-2, Props. 3, 5 | {func}`ddma.methods.subspace_bisimulation.maximal_bisimulation`, {func}`ddma.methods.subspace_bisimulation.maximal_simulation`, {func}`ddma.methods.subspace_bisimulation.projected_abstraction`, {func}`ddma.methods.subspace_bisimulation.bisimulation_reduction` |
| [R-0087](R-0087.md) | bisimulation and simulation relations of linear differential-algebraic (descriptor) systems (consistent subspaces in conditions (a)-(d), subspace recursion, no relation when a consistent subspace is empty); abstraction on $z = Hx$ with the graph restricted to the consistent subspace (corrects Sec. 5), eq. (55) typo [elementary] | Megawati and van der Schaft 2018 (IJC), eq. (2), Thm. 2, Alg. 1-2, Props. 3, 5, Thm. 5, Sec. 5 | {func}`ddma.methods.subspace_bisimulation.maximal_bisimulation`, {func}`ddma.methods.subspace_bisimulation.maximal_simulation`, {func}`ddma.methods.subspace_bisimulation.projected_abstraction` |
| [R-0088](R-0088.md) | data-driven reachable sets of an unknown linear system with process noise in a zonotope: the matrix zonotope of models consistent with the data (Lemma 1), its constrained form (Alg. 2), side information (Alg. 3), reachable sets with the product enclosure of Prop. 2 (Thms. 1-3); compressed constraints, zero side-information entries, order reduction, closed-form one-step box [elementary] | Alanwar, Koch, Allgöwer and Johansson 2023 (TAC), Lemma 1, Thms. 1-3, Prop. 2, Algs. 1-3 | {func}`ddma.methods.matrix_zonotope_reachability.consistent_models`, {func}`ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`, {func}`ddma.methods.matrix_zonotope_reachability.with_side_information`, {func}`ddma.methods.matrix_zonotope_reachability.reachable_sets`, {class}`ddma.methods.matrix_zonotope_reachability.MatrixZonotopeOracle` |
| [R-0089](R-0089.md) | probability of staying safe or of reaching a target while avoiding a set within $N$ steps, on a finite model with a set of distributions per state and input: robust dynamic programming; lowest and highest mean for the three forms; reduction to today's winning sets without probabilities, loss when widening to intervals [elementary] | Nilim and El Ghaoui 2005, Thm. 1; Givan, Leach and Dean 2000; Gracia and Lahijanian 2025, Def. 6, Lemma 1, Thms. 2, 5; Gracia and Lahijanian 2026, Prop. 1; Trevizan et al. 2007, Thm. 2; Abate et al. 2008, Thm. 1 | {meth}`ddma.core.StochasticTransitions.safety_probability`, {meth}`ddma.core.StochasticTransitions.reach_avoid_probability`, {class}`ddma.core.SetValuedTransitions` |
| [R-0090](R-0090.md) | smallest and largest probability of landing in a box when the shift and the size of log-concave noise range over a box (corners; closed form) [elementary; special cases published] | Dutreix and Coogan 2021 (TAC), Prop. 2, Thm. 1; Blaas et al. 2020, Prop. 2; Prékopa 1973 | {meth}`ddma.core.IndependentNoise.box_range`, {meth}`ddma.core.StochasticSystem.landing_range` |
| [R-0091](R-0091.md) | symbolic models with an alternating bisimulation function fitted on samples: from the samples to every state by a Lipschitz margin (grid samples: certain; random samples: with confidence), a relation that is never empty, safety through it; quadratic form, constants and choice among several programs, lower bound on the slack of the source's program [elementary] | Lavaei and Frazzoli 2023 (L-CSS), Def. 3.1, Thms. 3.3, 5.1; Samari et al. 2026, Thm. 2; Mohajerin Esfahani, Sutter and Lygeros 2015, Thm. 4.1, Prop. 3.8; Lavaei 2023 (CDC), Lemma 5.2 | {func}`ddma.methods.sampled_bisimulation.build_sampled_model`, {func}`ddma.methods.sampled_bisimulation.safety_controller` |
| [R-0092](R-0092.md) | data-driven reachable sets of an unknown polynomial system with process noise in a zonotope: the matrix zonotope of coefficients consistent with the data (Lemma 2), its constrained form and side information (Remark 8), reachable sets with interval arithmetic for the monomials (Thm. 4); exact monomial ranges, repeated monomials, closed-form one-step box and its mean value form [elementary] | Alanwar, Koch, Allgöwer and Johansson 2023 (TAC), Lemma 2, Thm. 4, Remark 8, Alg. 5 | {func}`ddma.methods.matrix_zonotope_nonlinear.consistent_coefficients`, {func}`ddma.methods.matrix_zonotope_nonlinear.consistent_coefficients_constrained`, {func}`ddma.methods.matrix_zonotope_nonlinear.polynomial_reachable_sets`, {class}`ddma.methods.matrix_zonotope_nonlinear.PolynomialOracle` |
| [R-0093](R-0093.md) | data-driven reachable sets of an unknown linear system from noisy state measurements: models under a bound on the measurement term (Prop. 3), with kernel constraints (Prop. 4), the practical approach without a guarantee (Alg. 4); a bound on the measurement term from a set of matrices and a one-step box for constrained models (elementary) | Alanwar et al. 2023 (TAC), Sec. IV-C | {mod}`ddma.methods.matrix_zonotope_measurement_noise`, {class}`~ddma.methods.matrix_zonotope_reachability.ConstrainedMatrixZonotopeOracle` |
| [R-0094](R-0094.md) | expected total cost within $N$ steps, with or without stopping, on a finite model with a set of distributions per state and input: dynamic programming for the best guaranteed cost and for a cost that no controller can beat; infinite costs, reduction to the worst-case cost of R-0067 without probabilities, reach-avoid probability as a cost [elementary] | Bertsekas 2017, Prop. 1.3.1; Nilim and El Ghaoui 2005, Thm. 1 | {func}`ddma.core.expected_cost` |
| [R-0095](R-0095.md) | reaching a target while avoiding a set, and staying safe, without a time limit, on a finite model with a set of distributions per state and input: checked upper and lower bounds (one application of the one-step operator), states reached with certainty; bounds for one controller and for one adversary enclose the best guarantee; checks for sets of distributions, with a strict increase in place of a ranking function [elementary] | Chatterjee, Quatmann, Schäffeler, Weininger, Winkler and Zilken 2025, Props. 3-5; Haddad and Monmege 2018; Bahmani et al. 2026, Example 1 | {meth}`ddma.core.StochasticTransitions.safety_probability`, {meth}`ddma.core.StochasticTransitions.reach_avoid_probability` |
| [R-0096](R-0096.md) | what a finite random model proves about a system with random noise and a worst-case disturbance: bounds on the probability of safety and reach-avoid within $N$ steps (lower for the refined controller, upper for all controllers that use the abstract inputs), why the published transfer for every event needs adversaries with memory, $p^N$ for noise cut off at a box, $1 - (1 - \delta)^N$ for an $(\varepsilon, \delta)$ relation, bound of $\delta$ from landing ranges [elementary] | Badings and Abate 2025, Def. 7, Thm. 2; Haesaert, Soudjani and Abate 2017, Defs. 8, 9, Thms. 3, 5, 7; Soudjani and Abate 2013, Thms. 3.2, 3.6 | {func}`ddma.core.probability_bounds`, {func}`ddma.core.interval_abstraction`, {func}`ddma.core.markov_abstraction`, {func}`ddma.core.smallest_delta`, {func}`ddma.core.bounded_noise_guarantee`, {func}`ddma.core.lipschitz_error` |
| [R-0097](R-0097.md) | a relation that holds for most states of a cell: probability $1 - \zeta$ for one move from a drawn state, $(1 - \zeta)^m$ only if the state is drawn again before every move, nothing for real runs of two moves or more without a further assumption; bound under a density assumption and a sample size that does not grow with the grid [elementary] | Devonport, Saoud and Arcak 2021 (CDC), Def. 4, Thm. 1; Coppola, Peruffo and Mazo 2022 (arXiv:2211.01793), Sec. 3.3 | {func}`ddma.core.success_probability`, {func}`ddma.core.most_states_guarantee`, relation kind `pac_alternating_simulation` |
| [R-0098](R-0098.md) | a neural network with a proven error bound $\varepsilon$ on $X \times U$, with the disturbance $[-\varepsilon, \varepsilon]$ added, contains every run of the original system that stays in $X$; the proof of the bound by affine bounds on boxes; the alternating simulation (identity relation) [elementary] | Mathiesen, Vertovec, Fabiano, Laurenti and Abate 2025 (arXiv:2505.15497), Def. 1, Prop. 1, Thm. 1; Zhang et al. 2018 (NeurIPS), Thm. 3.2 | {func}`ddma.methods.neural_abstraction.certify_error`, {class}`ddma.methods.neural_abstraction.NeuralAbstraction` |
| [R-0099](R-0099.md) | data-driven reachable sets of an unknown Lipschitz system from a local affine model: Theorem 5 is false with the printed margin $L\delta/2$ (counterexamples); corrected margin from Lipschitz constants or from bounds on the partial derivatives, computed bound of the covering radius [correction, elementary] | corrects Alanwar, Koch, Allgöwer and Johansson 2023 (TAC), Alg. 6, Thm. 5; Milanese and Novara 2004 (Lipschitz constant of the difference to a model) | {func}`ddma.methods.matrix_zonotope_lipschitz.lipschitz_reachable_sets`, {func}`ddma.methods.matrix_zonotope_lipschitz.covering_radius` |
| [R-0101](R-0101.md) | abstraction of a linear system with target points and probabilities counted from noise samples: relation, interval of Clopper and Pearson, confidence of the whole model, one common bound for the cells a first batch of samples did not reach; why such cells must not get the probability 0 (corrects Thm. 2) | Badings et al. 2023 (JAIR), Secs. 3-5, Thms. 1, 2, Cor. 3; Meggendorfer et al. 2024 (`meggendorfer2024odds`), App. A.3; Badings et al. 2026 (`badings2026darsy`), Remark 3; rest elementary, written out | {func}`ddma.methods.target_point_abstraction.target_point_abstraction` |
| [R-0102](R-0102.md) | error of a Markov chain with one state per cell, for the probability of staying in a box for $N$ steps, from the change of the density inside a cell; closed-form maxima for Gaussian noise, half of the integral form (3.14), dropped probabilities, smallest possible number of cells [elementary] | Soudjani and Abate 2013 (SIADS), Thms. 3.3-3.8, eqs. (3.9)-(3.14), Algs. 1-4 | {class}`ddma.methods.density_gridding.GaussianSlopes`, {func}`ddma.methods.density_gridding.cell_errors`, {func}`ddma.methods.density_gridding.density_abstraction` |
| [R-0107](R-0107.md) | random systems in continuous time with Brownian noise and jumps: means and covariances of linear systems, bounds on the average at each time and on the largest value along a run from $\mathcal L V \le -\kappa V + c$, best constants for quadratic functions [elementary]; the constant $c/(e\kappa)$ and the bound $h(\sigma, t)$ of Zamani et al. 2014 are too small (counterexamples) | Jimenez 2015; Jagtap and Zamani 2018, eq. (2.3); Kushner 1967, Ch. III, Thm. 1, as stated in Zamani, Rungger and Mohajerin Esfahani 2017, Prop. 3.7; Julius and Pappas 2009, Thm. 3; corrects Zamani et al. 2014, eq. (IX.1), Lemmas 3.8, 3.10, Cor. 3.11 | {class}`ddma.core.LinearJumpDiffusion`, {func}`ddma.core.mean_bound`, {func}`ddma.core.exceedance_bound`, {class}`ddma.core.DriftCondition`, {func}`ddma.core.quadratic_condition` |

## New results (statements kept private until published)

| ID | result | status | used by |
|---|---|---|---|
| R-0010 | a model of the successor-box contract gives $T_{\text{symb}} \preceq_{AS} T_{\text{sys}}$ | new, unproven | {meth}`ddma.SymbolicAbstraction.as_abstraction` (models with `successor_bounds`, contract models) |
| R-0011 | abstraction with a finite set of input points | new, unproven | {class}`ddma.FinitePointPartition` |
| R-0012 | with input points, the cell relation is a feedback refinement relation | new, unproven | not claimed in code |
| R-0013 | static refinement with a functional witness other than ddma's cells | new, unproven | {func}`ddma.core.refine` (functional witnesses other than ddma's cell membership with cell inputs) |
| R-0014 | reach-avoid controllers transfer through a witness other than ddma's cells | new, unproven | not claimed in code ({func}`ddma.reach_avoid` works on ddma's cells, see [R-0006](R-0006.md)) |
| R-0017 | guarantee with an `assumption` box (clipped successors) | new, unproven | {class}`ddma.SymbolicAbstraction` |
| R-0018 | gridless envelopes with disturbances | new, unproven | {class}`ddma.BoxEnvelope` (`disturbed`) |
| R-0020 | the ACC benchmark has no certificate with a moving car under hard braking | new, unproven | `ddma.benchmarks.acc_force_ifac` |
| R-0021 | $(0, 0)$-stochastic simulation of Dirac kernels is simulation | open question | not claimed in code |
| R-0022 | a system monotone with respect to an orthant, by a diagonal change of coordinates (safe envelope) | new, unproven | {func}`ddma.monotone_envelope` (`state_signs`, `input_signs` other than $+1$) |
| R-0025 | lower closure of a set that is controlled invariant for a projected monotone system (leaving a grid through an open side of a lower-closed specification counts as safe) | new, unproven | comparison harness grid methods on lower-closed entries (`ddma.comparison`, `LowerClosure`); {class}`ddma.SymbolicAbstraction` (`projection`) |
| R-0027 | data-driven growth bound with a corrected bias gives a feedback refinement relation, for any feasible matrix (correction of Ajeleye et al. 2023, Thm. 2, without its Lemma 1) | new, reviewed (independent review, 2026-12-07) | {func}`ddma.methods.growth_bound.build_growth_bound_abstraction` (`bias="corrected"`), MATLAB `ddma.build_growth_bound_abstraction` |
| R-0028 | the corrected scenario growth-bound abstraction (after Kazemi et al. 2024) is a feedback refinement with confidence $1 - \beta$, given the Lipschitz constant | new, reviewed (7 Dec 2026) | {func}`ddma.methods.scenario_growth.build_scenario_abstraction` (`kind="corrected"`) |
| R-0030 | a peak (all-time) output error bound between two systems that receive the same inputs, from paired initial states, makes the jointly reachable pairs an approximate bisimulation and an approximate alternating simulation (the relation behind Tran et al. 2017, Prop. 1, which states no relation) | new, reviewed (2026-12-07) | {meth}`ddma.methods.reduction.BalancedTruncation.as_abstraction` |
| R-0034 | an embedding system with a disturbance set, or a continuous-time embedding sampled with inputs held constant, is alternatingly simulated by the concrete system with output inclusion (extends IFAC 2026 Prop. 1, stated in discrete time without disturbance; continuous time needs $f$ locally Lipschitz) | new, reviewed (2026-12-08) | {meth}`ddma.methods.embedding.EmbeddingSystem.as_abstraction` (disturbances or `time="continuous"`) |
| R-0035 | the corrected closed-loop inclusion function of $f(x, K(x - \mathring x) + \mathring u, w)$ (mixed Jacobian matrices over the hull of the box and the nominal point, input interval opened to $K([x] - \mathring x) + \mathring u$); correction of Harapanahalli et al. 2024, eq. (6) | new, reviewed (2026-12-08); hypotheses must hold on the enlarged box; a time-varying nominal trajectory in continuous time is not covered | {class}`ddma.methods.embedding.LinearFeedbackInclusion` (`variant="corrected"`) |
| R-0036 | control through a reduced model: the reduced model runs inside the controller (plant read once, never measured again), the output specification is shrunk by the exact per-step error range including unmeasured disturbances, finite-horizon safety on a grid of the reduced model (elementary: the no-measurement, discrete-time case of Girard and Pappas 2009) | new, reviewed (2026-12-08) | {func}`ddma.methods.reduced_control.control_through_reduction`, {func}`ddma.methods.reduced_control.error_range` |
| R-0037 | continuous-time mixed-monotone reachability with Jacobian bounds that hold only on the hull of the embedding's box during the period ($f$ continuous and locally Lipschitz in $x$): the box stays ordered and contains every trajectory under any measurable disturbance in $W$ (correction of Meyer et al. 2021, Prop. 4.1, and TIRA, Prop. 6, which ask for the bounds only on an invariant $X$) | new, reviewed (2026-12-08); numerical integration error not covered | {class}`ddma.methods.interval_reachability.MixedMonotoneReachability` (`continuous=True` with local bounds or `X`); comparison method `ddma.interval_reachability.ct_mixed_monotone.local.reach` |
| R-0038 | control through a reduced model with a measuring interface: the reduced model runs inside the controller, the plant state is measured every step and fed back through $u = \hat u + K(x - P\hat x - p_0)$ (discrete-time form of the interface of Girard and Pappas 2009, without their matching condition), exact per-step ranges of the output error and of the feedback part of the input with unmeasured disturbances, input constraints kept; generalises R-0036 ($K = 0$); measured reference without reduction | new, reviewed (2026-12-08); elementary | {func}`ddma.methods.reduced_control.control_through_reduction_measured`, {func}`ddma.methods.reduced_control.interface_ranges`, {class}`ddma.methods.reduced_control.MeasuredPlan` |
| R-0049 | stuttering inputs of a piecewise-affine control abstraction with a margin (correction of Belta, Yordanov and Aydin Gol 2017, Prop. 9.6, which is false as printed) and the closed-loop guarantee of the stuttering game with input perturbations and additive disturbances | new, reviewed (2026-12-10) | {func}`ddma.methods.pwa_control.control_abstraction` (stuttering marks and subsets), {func}`ddma.methods.pwa_control.synthesize`, {class}`ddma.methods.pwa_control.PWAController` |
| R-0050 | abstraction relations and guarantees under a change of coordinates: exact relations carry over along a bijection (cells are preimages of boxes), in one direction only along a lifting or a projection; precision belongs to a metric | new, reviewed (2026-12-10) | `ddma.core.Frame` (transfer table, `Frame.results`), `FramePartition`, `Frame.pullback`, `precision_factor`, `jacobian_bounds`; no method uses a frame yet |
| R-0051 | abstraction with respect to a general order cone (simplicial and polyhedral cones) | new, reviewed (2026-12-10) | `ddma.core.OrderCone` (lattice only for simplicial cones, frame of a cone), `maps_cone`; no method uses a cone order yet |
| R-0052 | successor boxes from Jacobian cones of the data inside one cell only (thesis Ch. 3, eqs. (3.10)-(3.11) restricted to the cell, disturbance counted twice) | new, reviewed (2026-12-11) | comparison methods `ddma.symbolic.bounded_derivatives.estimated.cells.reach` and `ddma.symbolic.bounded_derivatives.estimated.local_w.cells.reach` (`CellConeModel`) |
| R-0053 | sampled projection onto an aggregated network (discrete-time step used with the Zamani-Arcak 2018 aggregation) | new, reviewed (2026-12-11) | comparison method `ddma.compositional.aggregation.reach` |
| R-0054 | controllers refine along a chain of two different relation kinds: a feedback refinement relation with an alternating simulation (either order; the middle specification must be about outputs), a simulation function followed by a finite abstraction of the sampled abstract system (at sampling instants only), and a bisimulation of a deterministic plant followed by either | new, reviewed (2026-12-11) | {func}`ddma.core.compose` (chain rules in `ddma/core/relation_kinds.json`, {class}`ddma.core.ChainTransfer`) |
| R-0056 | which monotone results of the register hold in a linear frame (simplicial order cone), hypothesis by hypothesis | new, reviewed (2026-12-12) | none yet (precondition for monotone methods in a frame) |
| R-0057 | controllers that may stop refine along a chain: one step through an alternating simulation with maximal runs kept (published for systems without outputs: Calbert et al. 2026), chains of feedback refinement and alternating simulation steps of any length, any output relation (precision or per-step error range), a middle system cut to a set or carrying a step counter (finite horizon), a simulation function followed by a sampled finite step | new, reviewed (2026-12-12) | {func}`ddma.core.compose` (conditions of the chain rules in `ddma/core/relation_kinds.json`) |
| R-0058 | temporal-logic goals (automaton, generalized Büchi, reach-avoid) through an alternating simulation, by a controller that tracks a related abstract state; labels conservative for the related sets | new, reviewed (independent review, 2026-12-13) | {func}`ddma.core.tracking_controller` ({class}`ddma.core.TrackingController`), {func}`ddma.core.label_balls`; lattice models of Pola-Girard-Tabuada 2008, Pola-Tabuada 2009, Girard-Pola-Tabuada 2010 |
| R-0060 | approximate and input-labelled behaviour inclusion decided through finite behaviours (finite abstract system, concrete system cut to its live states); an approximate simulation implies approximate behaviour inclusion of output behaviours; history abstraction of a system whose initial set is not all states (windows at any time, start-up strings from initial states), where a longer memory still gives no more behaviours; a finite abstract system with dead states | new, unproven | {func}`ddma.core.behaviour_inclusion` (with a distance or `match_inputs`), {func}`ddma.core.as_behaviour_inclusion` (approximate), {func}`ddma.core.history_abstraction` ($X_0 \ne X$) |
| R-0061 | reach-avoid and generalized Büchi on a finite abstraction under progress facts (no concrete run stays for ever in the cells of a set while using only inputs of a set), facts for sets of inputs, transfer through the static quantizer; facts the abstraction contradicts are refused; with facts that pass that check the solvers find every winning state | new, reviewed (2026-12-14); complete for the game under the facts (reviewed 2026-12-14) | {meth}`ddma.core.FiniteTransitions.reach_avoid_progress`, `progress=` of {func}`ddma.reach_avoid` and {func}`ddma.generalized_buchi`, {mod}`ddma.core.progress` |
| R-0062 | temporal-logic goals (any deterministic automaton) on a finite abstraction under progress facts: the product game for "automaton condition or some fact broken", the facts as Fin conditions on new colours of the controller edges (after Sun et al. 2014, Sec. III-C), transfer through cells that partition the domain | new, reviewed (2026-12-14) | `progress=` of {func}`ddma.synthesis.omega.synthesize_omega` and {func}`ddma.synthesis.omega.product_game` |
| R-0065 | guarantees between sampling instants by a per-coordinate speed margin (after Liu 2021, Prop. 3) | new, reviewed (2026-12-14) | {func}`ddma.core.intersample.speed_margin`; comparison option `between_samples="speed_margin"` (runs under `<id>.all_times`) |
| R-0068 | the upper bound of R-0067 when abstract inputs are input cells and the controller applies any point of the chosen cell (running cost bounded over the input cell), through ddma's cells and through the data-driven chain (an alternating simulation, not a feedback refinement); also needed for grids, whose cells cover a domain only and disable pairs that leave it | new, reviewed (2026-12-15) | {class}`ddma.CostController` (input cells), {func}`ddma.cell_costs` (`input_cost`) |
| R-0074 | guarantees between the chosen instants when steps have different lengths: each step keeps the speed margin of its own duration at both of its ends (start cell and every successor cell), so the state stays clear of the unsafe sets during the step (extends R-0065) | new, reviewed (2026-12-15) | {func}`ddma.methods.durations.clear_between_instants`, {func}`ddma.core.keep_clear` |
| R-0077 | a lower-sparse abstraction (Saoud et al. 2026, eq. (7)) that loses from a cell rules out every concrete controller (any input in U, any memory) from every state above the cell's lower corner, also with ddma's winning extra state below the grid | new, reviewed (two independent reviews, 2026-12-15) | {meth}`ddma.methods.sparse_monotone.SparsePair.answers` (no pieces) |
| R-0080 | the "for ever => for ever" reading of a contract (as printed in TAC 2024, spec (39)) follows from the step-by-step one and equals it when every run can be continued inside the assumption, but does not compose when parts can block (counterexample); loops of parts whose output depends on the current input fail (counterexample) | new, reviewed (2026-12-16) | none (explains the reading used by {mod}`ddma.core.contracts`) |
| R-0083 | control through a reduced model with a measuring interface (R-0038) when the plant state is read with an error in a box, also at the start: the reading error as one more unmeasured input of the joint run, exact per-step ranges, certificate for true initial states | new, reviewed (2026-12-18); elementary | {func}`ddma.methods.reduced_control.interface_ranges` (`V`), {func}`ddma.methods.reduced_control.control_through_reduction_measured` (`reading_error`), {class}`ddma.methods.reduced_control.MeasuredReducedModelController` |

## Retired IDs

These IDs were given to statements that turned out to be known or elementary facts. They are
never reused; code must not cite them.

| ID | was | now |
|---|---|---|
| R-0015 | extra pairs keep the confidence of estimated derivative bounds | elementary step on [R-0008](R-0008.md): adding pairs can only raise the disturbance bound |
| R-0016 | exact successor box of a linear system over a box | elementary interval arithmetic, argument on the [Concepts](../getting-started/concepts.md) page |

```{toctree}
:hidden:

template
R-0001
R-0002
R-0003
R-0004
R-0005
R-0006
R-0007
R-0008
R-0009
R-0019
R-0023
R-0024
R-0039
R-0040
R-0041
R-0042
R-0043
R-0044
R-0045
R-0046
R-0047
R-0048
R-0055
R-0059
R-0067
R-0071
R-0073
R-0075
R-0076
R-0079
R-0084
R-0085
R-0086
R-0087
R-0088
R-0089
R-0090
R-0091
R-0092
R-0093
R-0094
R-0095
R-0096
R-0097
R-0098
R-0099
R-0101
R-0102
R-0107
```
