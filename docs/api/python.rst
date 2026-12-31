Python
======

Everything below is importable from ``ddma`` unless the section names a submodule.

.. currentmodule:: ddma

Data and partitions
-------------------

.. autoclass:: RectangularPartition
.. autoclass:: UnboundedGrid

``ddma.FinitePointPartition`` is :class:`ddma.core.FinitePointPartition`, the partition of a
finite input set into its points (roadmap M1.3; see the core records below).

.. autofunction:: transitions_to_data

``ddma.TransitionData`` is :class:`ddma.core.TransitionData`, the record of transitions with
optional measured outputs from which these arrays are derived (roadmap M1.4).

Models of monotone systems
--------------------------

.. autoclass:: PartitionedSimulatingMap

.. autoclass:: MinimalSimulatingMap

Models of systems with bounded derivatives
------------------------------------------

.. autoclass:: BoundedDerivativeModel

.. autoclass:: ddma.methods.bounded_derivatives.DerivativeBoxes
   :members: successor_box, guarantee

.. autoclass:: GrowthMap
   :inherited-members:

.. autofunction:: estimate_derivative_bounds

.. autofunction:: scenario_confidence

Abstraction
-----------

.. autoclass:: SymbolicAbstraction

.. autofunction:: affine_bounds

.. autoclass:: AffineBounds
   :special-members: __call__

Model-based growth-bound abstractions (``ddma.methods.symbolic``)
-----------------------------------------------------------------

Method of Reissig, Weber and Rungger 2017 (feedback refinement relations, growth bound of
Thm. VIII.5); see :doc:`../methods/reissig2017`.

.. automodule:: ddma.methods.symbolic
   :no-members:

.. autofunction:: ddma.methods.symbolic.lipschitz_matrix
.. autoclass:: ddma.methods.symbolic.LipschitzGrowthBound
   :members: matrix, matrices, assumption
   :special-members: __call__
.. autofunction:: ddma.methods.symbolic.flow_bound_growth
.. autofunction:: ddma.methods.symbolic.grid_partition
.. autofunction:: ddma.methods.symbolic.build_abstraction
.. autofunction:: ddma.methods.symbolic.build_box_abstraction

.. automodule:: ddma.methods.product_grid
   :no-members:
.. autofunction:: ddma.methods.product_grid.product_grid

.. autoclass:: ddma.methods.symbolic.GridAbstraction
   :members: n_transitions, successor_cells, pair_boxes, guarantee, n_states, n_inputs

Grid abstractions for reach-avoid (``ddma.methods.grid_reach``)
---------------------------------------------------------------

The grid abstractions and refined reach-avoid controllers that several methods share on the
``reach_avoid`` task: the flow-bound reference of Reissig, Weber and Rungger 2017 and a grid
whose successor boxes come from a data-driven model (see :doc:`../methods/reissig2017`).

.. automodule:: ddma.methods.grid_reach
   :no-members:

.. autofunction:: ddma.methods.grid_reach.build_flow_bound_abstraction
.. autoclass:: ddma.methods.grid_reach.FlowBoundController
   :members: guarantee, inputs_at
.. autoclass:: ddma.methods.grid_reach.ModelGridAbstraction
   :members: guarantee, state_set, method_parameters
.. autoclass:: ddma.methods.grid_reach.GridReachController
   :members: guarantee, inputs_at
.. autofunction:: ddma.methods.grid_reach.bounded_derivative_abstraction
.. autofunction:: ddma.methods.grid_reach.thin_input_partition

Mixed-monotone abstractions (``ddma.methods.mixed_monotone``)
-------------------------------------------------------------

Method of Coogan and Arcak 2015 (decomposition functions, two-point box images, interval
finite state abstractions); see :doc:`../methods/coogan2015`.

.. automodule:: ddma.methods.mixed_monotone
   :no-members:

.. autoclass:: ddma.methods.mixed_monotone.DecompositionFunction
   :members: box_image, assumption, n_boxes
   :special-members: __call__
.. autofunction:: ddma.methods.mixed_monotone.sign_stable_decomposition
.. autofunction:: ddma.methods.mixed_monotone.signs_from_jacobian_bounds
.. autofunction:: ddma.methods.mixed_monotone.build_mixed_monotone_abstraction
.. autofunction:: ddma.methods.mixed_monotone.safety_controller
.. autoclass:: ddma.methods.mixed_monotone.MixedMonotoneSafetyController
   :members: guarantee
.. autofunction:: ddma.methods.mixed_monotone.is_stuttering
.. autofunction:: ddma.methods.mixed_monotone.stuttering_cells

Bounded-derivative abstraction of a known map (``ddma.methods.jacobian_image``)
-------------------------------------------------------------------------------

The bounded-derivative over-approximation of the thesis (Ch. 3, Sec. 3.1.2) with the map
known: box images from Jacobian bounds of any sign, grid abstractions; see
:doc:`../methods/makdesi2023bounded`.

.. automodule:: ddma.methods.jacobian_image
   :no-members:

.. autoclass:: ddma.methods.jacobian_image.JacobianBoundImage
   :members: box_image, guarantee, assumption
.. autofunction:: ddma.methods.jacobian_image.build_jacobian_bound_abstraction
.. autofunction:: ddma.methods.jacobian_image.safety_controller

Extra disturbance a grid controller tolerates (``ddma.methods.robustness_margins``)
-----------------------------------------------------------------------------------

Margins per cell and input below which a finished controller still meets its goal (Ait Si et al.
2026; R-0148); see :doc:`../methods/aitsi2026specification`.

.. automodule:: ddma.methods.robustness_margins
   :no-members:

.. autofunction:: ddma.methods.robustness_margins.robustness_margins
.. autoclass:: ddma.methods.robustness_margins.RobustnessMargins
   :members: per_state, best_input, uniform, at, guarantee
.. autofunction:: ddma.methods.robustness_margins.layered_controller
.. autoclass:: ddma.methods.robustness_margins.LayeredController
   :members: allowed_inputs
.. autoclass:: ddma.methods.robustness_margins.ReachBoxes
   :members: from_box_image, from_abstraction, on_cells, cell_of, distance
.. autofunction:: ddma.methods.robustness_margins.abstraction_margins
.. autofunction:: ddma.methods.robustness_margins.end_date
.. autoclass:: ddma.methods.robustness_margins.EndDate
   :members: dates

Outside reachability tools (``ddma.tools.reach``)
-------------------------------------------------

CORA (MATLAB) and JuliaReach (Julia) as successor oracles; see
:doc:`../methods/outside-reachability-tools`.

.. automodule:: ddma.tools.reach
   :no-members:

.. autoclass:: ddma.tools.reach.VectorFieldExpression
   :members: n_x, key, julia_function, matlab_handle, check
.. autoclass:: ddma.tools.reach.CORAOracle
   :members: box_image, assumption, parameters
.. autoclass:: ddma.tools.reach.JuliaReachOracle
   :members: box_image, assumption, parameters
.. autofunction:: ddma.tools.reach.oracle_from_system
.. autofunction:: ddma.tools.reach.abstraction_from_system
.. autofunction:: ddma.tools.reach.known_expression
.. autofunction:: ddma.tools.reach.cora_available
.. autofunction:: ddma.tools.reach.juliareach_available
.. autofunction:: ddma.tools.reach.setup_juliareach

Grid-free reach tubes of linear systems (the tools as verifiers); see
:doc:`../methods/grid-free-verification`.

.. automodule:: ddma.tools.reach.tubes
   :no-members:

.. autofunction:: ddma.tools.reach.cora_linear_tube
.. autofunction:: ddma.tools.reach.juliareach_linear_tube
.. autoclass:: ddma.tools.reach.OutputTube
   :members: n_sets, covers, at_instants, overall, plus_box
.. autofunction:: ddma.tools.reach.tubes.tube_session

Outside model checker for probabilistic models (``ddma.tools.probabilistic.prism``)
-----------------------------------------------------------------------------------

PRISM through its own model files; see :doc:`../methods/prism`.

.. automodule:: ddma.tools.probabilistic.prism
   :no-members:

.. autofunction:: ddma.tools.probabilistic.prism.check
.. autoclass:: ddma.tools.probabilistic.prism.PrismResult
.. autoclass:: ddma.tools.probabilistic.prism.PrismStrategy
.. autofunction:: ddma.tools.probabilistic.prism.write_model
.. autofunction:: ddma.tools.probabilistic.prism.read_model
.. autofunction:: ddma.tools.probabilistic.prism.read_strategy
.. autofunction:: ddma.tools.probabilistic.prism.prism_binary
.. autofunction:: ddma.tools.probabilistic.prism.prism_version

Outside abstraction tools (``ddma.tools.abstraction``)
------------------------------------------------------

SCOTS v0.2 through its own files: abstractions and controllers in and out of ddma, SCOTS as
an outside game solver; see :doc:`../methods/scots`.

.. automodule:: ddma.tools.abstraction.scots
   :no-members:

.. automodule:: ddma.tools.abstraction.scots_recipe
   :no-members:

.. autofunction:: ddma.tools.abstraction.scots_recipe.scots_system
.. autofunction:: ddma.tools.abstraction.scots_recipe.rk4_steps

.. autoclass:: ddma.tools.abstraction.scots.UniformGrid
   :members: scots, from_partition, shape, size, partition, points, to_ddma, to_scots
.. autoclass:: ddma.tools.abstraction.scots.TransitionFunction
   :members: n_transitions, check, triples, from_triples
.. autoclass:: ddma.tools.abstraction.scots.WinningDomain
   :members: mask, allowed
.. autofunction:: ddma.tools.abstraction.scots.import_abstraction
.. autofunction:: ddma.tools.abstraction.scots.export_abstraction
.. autofunction:: ddma.tools.abstraction.scots.solve_with_scots
.. autofunction:: ddma.tools.abstraction.scots.run_vehicle
.. autoclass:: ddma.tools.abstraction.scots.ScotsSystem
.. autoclass:: ddma.tools.abstraction.scots.ScotsAbstraction
.. autofunction:: ddma.tools.abstraction.scots.abstract_with_scots
.. autofunction:: ddma.tools.abstraction.scots.scots_post
.. autofunction:: ddma.tools.abstraction.scots.axis_grid
.. autofunction:: ddma.tools.abstraction.scots.rk4_period
.. autofunction:: ddma.tools.abstraction.scots.build_drivers
.. autofunction:: ddma.tools.abstraction.scots.driver_path
.. autofunction:: ddma.tools.abstraction.scots.read_scs
.. autofunction:: ddma.tools.abstraction.scots.write_scs
.. autofunction:: ddma.tools.abstraction.scots.read_transition_function
.. autofunction:: ddma.tools.abstraction.scots.write_transition_function
.. autofunction:: ddma.tools.abstraction.scots.read_uniform_grid
.. autofunction:: ddma.tools.abstraction.scots.write_uniform_grid
.. autofunction:: ddma.tools.abstraction.scots.read_winning_domain
.. autofunction:: ddma.tools.abstraction.scots.read_controller

Outside solvers for interval MDPs (``ddma.tools.probabilistic``)
----------------------------------------------------------------

IntervalMDP.jl (Julia) as an outside solver; see :doc:`../methods/intervalmdp`.

.. automodule:: ddma.tools.probabilistic.models
   :no-members:

.. automodule:: ddma.tools.probabilistic.intervalmdp
   :no-members:

.. autoclass:: ddma.tools.probabilistic.IntervalMDPModel
   :members: n_states, n_pairs, n_transitions, pair_states, sums, from_dense
.. autofunction:: ddma.tools.probabilistic.solve_with_intervalmdp
.. autoclass:: ddma.tools.probabilistic.IntervalMDPSolution
.. autofunction:: ddma.tools.probabilistic.setup_intervalmdp
.. autofunction:: ddma.tools.probabilistic.intervalmdp_available
.. autofunction:: ddma.tools.probabilistic.read_bmdp_tool
.. autofunction:: ddma.tools.probabilistic.write_bmdp_tool
.. autoexception:: ddma.tools.probabilistic.IntervalMDPError
.. automodule:: ddma.tools.probabilistic.convert
   :no-members:
.. autofunction:: ddma.tools.probabilistic.to_interval_model
.. autoclass:: ddma.tools.probabilistic.ExportedModel
   :members: mask
.. autofunction:: ddma.tools.probabilistic.from_interval_model

Interval reachability and successor oracles (``ddma.methods.interval_reachability``, ``ddma.core.bound.oracles``)
-----------------------------------------------------------------------------------------------------------------

Methods of Meyer, Devonport and Arcak (TIRA, HSCC 2019; book 2021) as successor oracles, and
the grid abstraction built from any oracle; see :doc:`../methods/meyer2021interval`.

.. automodule:: ddma.core.bound.oracles
   :no-members:

.. autoclass:: ddma.core.bound.oracles.SuccessorOracle
.. autofunction:: ddma.core.bound.oracles.oracle_guarantee
.. autofunction:: ddma.core.bound.oracles.build_oracle_abstraction
.. autoclass:: ddma.core.bound.oracles.SetOracle
.. autofunction:: ddma.core.bound.oracles.refine_with_sets

.. automodule:: ddma.methods.interval_reachability
   :no-members:

.. autoclass:: ddma.methods.interval_reachability.JacobianBounds
.. autofunction:: ddma.methods.interval_reachability.decomposition_points
.. autoclass:: ddma.methods.interval_reachability.MonotoneReachability
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.methods.interval_reachability.orthant_signs
.. autoclass:: ddma.methods.interval_reachability.MixedMonotoneReachability
   :members: box_image, decomposition, assumption, guarantee
.. autoclass:: ddma.methods.interval_reachability.SampledDataMixedMonotone
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.methods.interval_reachability.sensitivity_bounds_interval
.. autofunction:: ddma.methods.interval_reachability.sensitivity_bounds_sampled
.. autoclass:: ddma.methods.interval_reachability.GrowthBoundReachability
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.methods.interval_reachability.ode_flow
.. autofunction:: ddma.methods.interval_reachability.select_method

Data-driven growth bounds (``ddma.methods.growth_bound``)
---------------------------------------------------------

Method of Ajeleye, Lavaei and Zamani 2023 (roadmap M2.1); see
:doc:`../methods/ajeleye2023`.

.. automodule:: ddma.methods.growth_bound
   :no-members:

.. autoclass:: ddma.methods.growth_bound.LipschitzBounds
   :members: assumption
.. autofunction:: ddma.methods.growth_bound.subcell_points
.. autofunction:: ddma.methods.growth_bound.bias_term
.. autofunction:: ddma.methods.growth_bound.fit_growth_matrix
.. autofunction:: ddma.methods.growth_bound.growth_bound
.. autofunction:: ddma.methods.growth_bound.growth_bound_samples
.. autofunction:: ddma.methods.growth_bound.growth_bound_sampling
.. autofunction:: ddma.methods.growth_bound.build_growth_bound_abstraction
.. autoclass:: ddma.methods.growth_bound.GrowthBoundAbstraction
   :members: n_transitions, finite_system, guarantee, relation, n_states, n_inputs, cells_inside
.. autofunction:: ddma.methods.growth_bound.safety_controller
.. autoclass:: ddma.methods.growth_bound.GrowthBoundController
   :members: guarantee
.. autofunction:: ddma.methods.growth_bound.grid_coefficients
.. autofunction:: ddma.methods.growth_bound.optimal_grid
.. autofunction:: ddma.methods.growth_bound.optimise_grid
.. autoclass:: ddma.methods.growth_bound.GridChoice
   :members: widths, predicted, sources

Scenario growth bounds (``ddma.methods.scenario_growth``)
---------------------------------------------------------

Method of Kazemi, Majumdar, Salamati, Soudjani and Wooding 2024 (roadmap M2.3); see
:doc:`../methods/kazemi2024`.

.. automodule:: ddma.methods.scenario_growth
   :no-members:

.. autoclass:: ddma.methods.scenario_growth.FlowLipschitz
   :members: assumption
.. autofunction:: ddma.methods.scenario_growth.binomial_tail
.. autofunction:: ddma.methods.scenario_growth.scenario_sample_size
.. autofunction:: ddma.methods.scenario_growth.scenario_violation_confidence
.. autofunction:: ddma.methods.scenario_growth.pair_failure_bound
.. autofunction:: ddma.methods.scenario_growth.pair_sample_size
.. autofunction:: ddma.methods.scenario_growth.pair_violation_level
.. autofunction:: ddma.methods.scenario_growth.sample_dimension
.. autofunction:: ddma.methods.scenario_growth.ball_radius_for_probability
.. autofunction:: ddma.methods.scenario_growth.scenario_margin
.. autofunction:: ddma.methods.scenario_growth.sample_cell
.. autofunction:: ddma.methods.scenario_growth.fit_scenario_growth
.. autofunction:: ddma.methods.scenario_growth.estimate_flow_lipschitz
.. autofunction:: ddma.methods.scenario_growth.build_scenario_abstraction
.. autofunction:: ddma.methods.scenario_growth.scenario_sampling
.. autoclass:: ddma.methods.scenario_growth.ScenarioGrowthAbstraction
   :members: n_transitions, finite_system, guarantee, relation, n_states, n_inputs

Abstraction from randomly explored runs (``ddma.methods.random_exploration``)
-----------------------------------------------------------------------------

Method of Coppola, Peruffo and Mazo 2026 (roadmap M2.20); see
:doc:`../methods/coppola2026datadriven`.

.. automodule:: ddma.methods.random_exploration
   :no-members:

.. autofunction:: ddma.methods.random_exploration.unseen_run_bound
.. autofunction:: ddma.methods.random_exploration.minimum_unseen_run_bound
.. autofunction:: ddma.methods.random_exploration.longer_run_factor
.. autofunction:: ddma.methods.random_exploration.settling_steps
.. autofunction:: ddma.methods.random_exploration.explore_runs
.. autofunction:: ddma.methods.random_exploration.build_exploration_abstraction
.. autoclass:: ddma.methods.random_exploration.ExplorationAbstraction
   :members: failure_bound, with_settled_output, coverage, follows, advance, as_abstraction
.. autoclass:: ddma.methods.random_exploration.ExplorationReachController
   :members: guarantee, failure, success, contains, start, choose, update

Sampled abstraction, right for most states (``ddma.methods.pac_abstraction``)
-----------------------------------------------------------------------------

Method of Devonport, Saoud and Arcak 2021 (roadmap M2.18); see
:doc:`../methods/devonport2021symbolic`.

.. automodule:: ddma.methods.pac_abstraction
   :no-members:

.. autofunction:: ddma.methods.pac_abstraction.pac_sample_size
.. autofunction:: ddma.methods.pac_abstraction.pac_violation_level
.. autofunction:: ddma.methods.pac_abstraction.visited_failure_bound
.. autofunction:: ddma.methods.pac_abstraction.build_pac_abstraction
.. autoclass:: ddma.methods.pac_abstraction.PacAbstraction
   :members: precision, coverage, relation, guarantee, finite_system, as_abstraction
.. autoclass:: ddma.methods.pac_abstraction.PacReachController
   :members: guarantee, proves_steps, steps_bound

Other bound estimators (``ddma.methods.bound_estimators``)
----------------------------------------------------------

Estimators of Jacobian, Lipschitz and disturbance bounds from data used or cited by other
data-driven methods; see :doc:`../methods/bound-estimators`.

.. automodule:: ddma.methods.bound_estimators
   :no-members:

.. autoclass:: ddma.methods.bound_estimators.BoundEstimate
   :members: violation
.. autofunction:: ddma.methods.bound_estimators.estimate_jacobian_box
.. autofunction:: ddma.methods.bound_estimators.max_slope_lipschitz
.. autofunction:: ddma.methods.bound_estimators.evt_lipschitz
.. autofunction:: ddma.methods.bound_estimators.local_disturbance
.. autofunction:: ddma.methods.bound_estimators.lipschitz_jacobian_box
.. autofunction:: ddma.methods.bound_estimators.scenario_violation
.. autofunction:: ddma.methods.bound_estimators.matching_pairs
.. autofunction:: ddma.methods.bound_estimators.near_pairs

Output ranges of linear systems (``ddma.methods.reachability``)
---------------------------------------------------------------

.. automodule:: ddma.methods.reachability
   :no-members:

.. autofunction:: ddma.methods.reachability.linear_output_range
.. autoclass:: ddma.methods.reachability.OutputRange
   :members:

Reduced-order models (``ddma.methods.reduction``)
-------------------------------------------------

Balanced truncation with a peak error bound, related by an approximate bisimulation (Tran
et al. 2017; R-0030); see :doc:`../methods/tran2017order`.

.. automodule:: ddma.methods.reduction
   :no-members:

.. autofunction:: ddma.methods.reduction.balanced_truncation
.. autoclass:: ddma.methods.reduction.BalancedTruncation
   :members: pairing, error_system, peak_error_bound, as_abstraction, continuous
.. autofunction:: ddma.methods.reduction.peak_error_bound
.. autofunction:: ddma.methods.reduction.error_range
.. autofunction:: ddma.methods.reduction.tran2017_bound
.. autoclass:: ddma.methods.reduction.PeakErrorBound
.. autofunction:: ddma.methods.reduction.hankel_singular_values

Reduction of positive systems (``ddma.methods.positive_reduction``)
-------------------------------------------------------------------

Reduced models that keep states, inputs and outputs non-negative, also for descriptor systems
(Reis and Virnik 2009; R-0168); see :doc:`../methods/reis2009positivity`.

.. automodule:: ddma.methods.positive_reduction
   :no-members:

.. autofunction:: ddma.methods.positive_reduction.positive_balanced_truncation
.. autoclass:: ddma.methods.positive_reduction.PositiveReduction
   :members:
.. autofunction:: ddma.methods.positive_reduction.positive_form
.. autoclass:: ddma.methods.positive_reduction.PositiveForm
   :members: degree, transfer
.. autofunction:: ddma.methods.positive_reduction.diagonal_gramian
.. autofunction:: ddma.methods.positive_reduction.is_positive_system

Approximate bisimulation by bisimulation functions (``ddma.methods.approximate_bisimulation``)
----------------------------------------------------------------------------------------------

Truncated quadratic bisimulation functions of constrained linear systems, the precision game
and projections (Girard and Pappas 2007; R-0040); see :doc:`../methods/girard2007constrained`.

.. automodule:: ddma.methods.approximate_bisimulation
   :no-members:

.. autofunction:: ddma.methods.approximate_bisimulation.approximate_bisimulation
.. autofunction:: ddma.methods.approximate_bisimulation.bisimulation_function
.. autofunction:: ddma.methods.approximate_bisimulation.initial_precision
.. autofunction:: ddma.methods.approximate_bisimulation.projection
.. autofunction:: ddma.methods.approximate_bisimulation.projection_bisimulation
.. autofunction:: ddma.methods.approximate_bisimulation.spectral_projection
.. autofunction:: ddma.methods.approximate_bisimulation.max_quadratic_on_box
.. autoclass:: ddma.methods.approximate_bisimulation.ApproximateBisimulation
   :members: delta, time, as_abstraction
.. autoclass:: ddma.methods.approximate_bisimulation.BisimulationFunction
   :members: M, value
.. autoclass:: ddma.methods.approximate_bisimulation.Projection
   :members: order
.. autoclass:: ddma.methods.approximate_bisimulation.LevelSetWitness
   :members: contains

Hierarchical control through approximate simulation (``ddma.methods.hierarchical_control``)
-------------------------------------------------------------------------------------------

Simulation functions, linear interfaces and abstraction maps for continuous-time linear
systems (Girard and Pappas 2009; R-0041); see :doc:`../methods/girard2009hierarchical`.

.. automodule:: ddma.methods.hierarchical_control
   :no-members:

.. autofunction:: ddma.methods.hierarchical_control.abstract_system
.. autofunction:: ddma.methods.hierarchical_control.abstraction_map_conditions
.. autofunction:: ddma.methods.hierarchical_control.invariant_abstraction_map
.. autofunction:: ddma.methods.hierarchical_control.matching_residuals
.. autofunction:: ddma.methods.hierarchical_control.simulation_function
.. autofunction:: ddma.methods.hierarchical_control.simulate
.. autofunction:: ddma.methods.hierarchical_control.invariant_reduction
.. autoclass:: ddma.methods.hierarchical_control.HierarchicalDesign
   :members: as_abstraction
.. autoclass:: ddma.methods.hierarchical_control.SimulationFunction
   :members: M, rate, value, gamma, output_bound, input_bound
.. autoclass:: ddma.methods.hierarchical_control.AbstractionMap
   :members: invariant, relate, abstract_input
.. autoclass:: ddma.methods.hierarchical_control.LinearInterface
   :members: concrete_inputs

Compositional abstraction of networks (``ddma.methods.compositional``)
----------------------------------------------------------------------

Storage functions of subsystem pairs composed by a dissipativity condition into a simulation
function of the network (Zamani and Arcak 2018; R-0046); see
:doc:`../methods/zamani2018compositional`.

.. automodule:: ddma.methods.compositional
   :no-members:

.. autoclass:: ddma.methods.compositional.LinearSubsystem
.. autofunction:: ddma.methods.compositional.interconnect
.. autofunction:: ddma.methods.compositional.abstract_subsystem
.. autofunction:: ddma.methods.compositional.storage_function
.. autofunction:: ddma.methods.compositional.abstract_coupling
.. autofunction:: ddma.methods.compositional.compose
.. autofunction:: ddma.methods.compositional.simulate
.. autoclass:: ddma.methods.compositional.StorageFunction
   :members: P, value
.. autoclass:: ddma.methods.compositional.NetworkSimulationFunction
   :members: value, level, output_bound, as_abstraction

Optimized rectangular partitions (``ddma.methods.partition_optimization``)
--------------------------------------------------------------------------

Grid lines placed where they make the model of a monotone map tightest, for a given number of
cells (Makdesi and Zamani 2026; R-0210); see :doc:`../methods/makdesi2026rectangular`.

.. automodule:: ddma.methods.partition_optimization
   :no-members:

.. autofunction:: ddma.methods.partition_optimization.optimize_partition
.. autoclass:: ddma.methods.partition_optimization.OptimizedPartition
.. autofunction:: ddma.methods.partition_optimization.partition_volume
.. autofunction:: ddma.methods.partition_optimization.optimal_cuts

Optimized cell shapes (``ddma.methods.cell_shape``)
---------------------------------------------------

Predicted number of transitions of a growth-bound grid abstraction and the cell aspect ratio
that minimises it at a fixed cell volume (Weber, Rungger and Reissig 2017); see
:doc:`../methods/weber2017optimized`.

.. automodule:: ddma.methods.cell_shape
   :no-members:

.. autofunction:: ddma.methods.cell_shape.size_coefficients
.. autofunction:: ddma.methods.cell_shape.growth_bound_coefficients
.. autofunction:: ddma.methods.cell_shape.predicted_successors
.. autofunction:: ddma.methods.cell_shape.predicted_transitions
.. autofunction:: ddma.methods.cell_shape.optimal_cell_widths
.. autoclass:: ddma.methods.cell_shape.CellShape
.. autofunction:: ddma.methods.cell_shape.cells_for_widths
.. autofunction:: ddma.methods.cell_shape.is_irreducible
.. autofunction:: ddma.methods.cell_shape.bordered_matrix
.. autofunction:: ddma.methods.cell_shape.has_unique_optimum
.. autofunction:: ddma.methods.cell_shape.unique_optimum_from_growth
.. autofunction:: ddma.methods.cell_shape.unclipped_successor_counts

Control of a random linear system through a smaller one (``ddma.methods.linear_gaussian_reduction``)
----------------------------------------------------------------------------------------------------

Approximate probabilistic simulation between linear systems with Gaussian noise (Haesaert,
Soudjani and Abate 2017); see :doc:`../methods/haesaert2017verification`.

.. automodule:: ddma.methods.linear_gaussian_reduction
   :no-members:

.. autoclass:: ddma.methods.linear_gaussian_reduction.LinearGaussianSystem
   :members: matrices
.. autofunction:: ddma.methods.linear_gaussian_reduction.matching_maps
.. autofunction:: ddma.methods.linear_gaussian_reduction.reduced_relation
.. autoclass:: ddma.methods.linear_gaussian_reduction.ReducedRelation
   :members: as_abstraction
.. autoclass:: ddma.methods.linear_gaussian_reduction.SharedNoiseWitness
   :members: distance, contains, first_abstract_state, next_abstract_state, sample_related
.. autofunction:: ddma.methods.linear_gaussian_reduction.decoupled
.. autofunction:: ddma.methods.linear_gaussian_reduction.gaussian_norm_tail

Output error against probability (``ddma.methods.coupling_compensator``)
------------------------------------------------------------------------

Grids and smaller models of linear systems with Gaussian noise, with a compensator between the two
noises (van Huijgevoort and Haesaert 2022); see
:doc:`../methods/vanhuijgevoort2020similarity`.

.. automodule:: ddma.methods.coupling_compensator
   :no-members:

.. autofunction:: ddma.methods.coupling_compensator.compensated_relation
.. autoclass:: ddma.methods.coupling_compensator.CompensatedRelation
   :members: delta, as_abstraction
.. autofunction:: ddma.methods.coupling_compensator.robust_bounds
.. autoclass:: ddma.methods.coupling_compensator.RobustBounds
   :members: at
.. autoclass:: ddma.methods.coupling_compensator.CompensatedWitness
   :members: outside, point, distance, contains, first_abstract_state, abstract_noise, next_abstract_state, sample_related
.. autoclass:: ddma.methods.coupling_compensator.GridInterface
   :members: concrete_inputs
.. autofunction:: ddma.methods.coupling_compensator.compensator_delta
.. autofunction:: ddma.methods.coupling_compensator.compensator_radius

Networks of random systems, part by part (``ddma.methods.lifted_network``)
--------------------------------------------------------------------------

Smaller and finite models of the parts of a network, the errors they pass on to each other, and
the relation of the whole network (Lavaei, Soudjani and Zamani 2021); see
:doc:`../methods/lavaei2021compositional`.

.. automodule:: ddma.methods.lifted_network
   :no-members:

.. autoclass:: ddma.methods.lifted_network.SlopeSystem
   :members: n_x, n_u, n_w, mean, bend
.. autofunction:: ddma.methods.lifted_network.network_system
.. autofunction:: ddma.methods.lifted_network.reduce_part
.. autoclass:: ddma.methods.lifted_network.PartReduction
   :members: answer, distance
.. autofunction:: ddma.methods.lifted_network.relate_network
.. autoclass:: ddma.methods.lifted_network.NetworkRelation
   :members: delta, epsilon, as_abstraction
.. autoclass:: ddma.methods.lifted_network.NetworkWitness
   :members: outside, split, points, input_points, contains, first_abstract_state, next_abstract_state, sample_related
.. autoclass:: ddma.methods.lifted_network.NetworkInterface
   :members: concrete_inputs
.. autofunction:: ddma.methods.lifted_network.failure_probability

Simpler random systems in continuous time (``ddma.methods.stochastic_bisimulation``)
------------------------------------------------------------------------------------

Stochastic bisimulation functions for linear systems with Brownian noise and jumps, and for linear
hybrid automata with random transitions (Julius and Pappas 2009, roadmap M4.10); see
:doc:`../methods/julius2009approximations`.

.. automodule:: ddma.methods.stochastic_bisimulation
   :no-members:

.. autofunction:: ddma.methods.stochastic_bisimulation.stochastic_bisimulation
.. autoclass:: ddma.methods.stochastic_bisimulation.StochasticBisimulation
   :members: M, value, probability, level, risk_bound, as_abstraction
.. autofunction:: ddma.methods.stochastic_bisimulation.keep_states
.. autofunction:: ddma.methods.stochastic_bisimulation.without_noise
.. autofunction:: ddma.methods.stochastic_bisimulation.without_jumps
.. autoclass:: ddma.methods.stochastic_bisimulation.LinearHybridAutomaton
   :members: to_system, state, block, location_of
.. autoclass:: ddma.methods.stochastic_bisimulation.Location
.. autoclass:: ddma.methods.stochastic_bisimulation.Transition

Merged symmetric cells and guided synthesis (``ddma.methods.merged_symmetry``)
------------------------------------------------------------------------------

Cells merged by their best input in the vehicle's frame, used to order the inputs in
reach-avoid synthesis on the grid (Sibai, Huriot, Martin and Arcak 2024, Algs. 3-5); see
:doc:`../methods/sibai2024symmetry`.

.. automodule:: ddma.methods.merged_symmetry
   :no-members:

.. autofunction:: ddma.methods.merged_symmetry.merge_symmetric_cells
.. autofunction:: ddma.methods.merged_symmetry.guided_reach_avoid
.. autoclass:: ddma.methods.merged_symmetry.GuidedSynthesis
   :members: score_lengths
.. autofunction:: ddma.methods.merged_symmetry.merge_cells
.. autoclass:: ddma.methods.merged_symmetry.MergedCells
   :members: n_merged, cells_per_state
.. autofunction:: ddma.methods.merged_symmetry.relative_target_points
.. autofunction:: ddma.methods.merged_symmetry.representative_images
.. autofunction:: ddma.methods.merged_symmetry.rank_inputs
.. autoclass:: ddma.methods.merged_symmetry.OffsetBoxTransitions

Multi-layered abstraction-based controller synthesis (``ddma.methods.multilayer``)
----------------------------------------------------------------------------------

Dyadic layers of growth-bound abstractions with sampling times :math:`2^{l-1}\underline\tau`,
eager and lazy safety and reach-avoid synthesis (Hsu, Majumdar, Mallik and Schmuck 2018;
R-0047); see :doc:`../methods/hsu2018multilayered`.

.. automodule:: ddma.methods.multilayer
   :no-members:

.. autoclass:: ddma.methods.multilayer.MultiLayerAbstraction
   :members: compute, compute_all, cpre, cooperative_pre, down, up, duration, family, guarantee
.. autofunction:: ddma.methods.multilayer.multilayer_safety
.. autofunction:: ddma.methods.multilayer.multilayer_reach_avoid
.. autoclass:: ddma.methods.multilayer.MultiLayerController
   :members: hold, verify, cell_entry, answers, family_controller, winning_fraction, layer_shares, guarantee
.. autofunction:: ddma.methods.multilayer.refine_multilayer

Lazy safety synthesis for monotone systems (``ddma.methods.lazy_monotone``)
---------------------------------------------------------------------------

Lazy predecessors on the basis of lower-closed sets, domain with the minimal inputs and
maximal controller input by input, for a monotone system and a lower-closed safe set
(Ivanova, Saoud and Girard 2022); see :doc:`../methods/ivanova2022lazy`.

.. automodule:: ddma.methods.lazy_monotone
   :no-members:

.. autoclass:: ddma.methods.lazy_monotone.MonotoneCornerModel
   :members: upper_image, successor_box, assumption, guarantee
.. autoclass:: ddma.methods.lazy_monotone.LazyMonotoneSafety
   :members: cells, member, safe_cells, successor_cell, cell_of, maximal, pre, domain, maximal_controller, compact, classical, solve
.. autoclass:: ddma.methods.lazy_monotone.MonotoneSafetyResult
   :members: winning_fraction, contains, allowed_inputs, safe_input, guarantee, answers
.. autoclass:: ddma.methods.lazy_monotone.UpperFaceCells
   :members: covers, index_of, same_as, parent_cells, split
.. autofunction:: ddma.methods.lazy_monotone.lazy_monotone_safety
.. autofunction:: ddma.methods.lazy_monotone.refine_lazy_monotone

Compatible models for safe learning-based MPC (``ddma.methods.compatible_mpc``)
--------------------------------------------------------------------------------

Over-approximation and compatible piecewise multi-affine estimate learnt online, safety
controller for increment dynamics, and the MPC of Theorem 1 (Makdesi, Girard and Fribourg
2023, 2024); see :doc:`../methods/makdesi2024online`.

.. automodule:: ddma.methods.compatible_mpc
   :no-members:

.. autofunction:: ddma.methods.compatible_mpc.multiaffine_weights
.. autoclass:: ddma.methods.compatible_mpc.CompatibleEstimate
   :members: refresh, update, is_compatible
.. autoclass:: ddma.methods.compatible_mpc.CompatibleModel
   :members: fit, learn, estimate, predict, is_compatible
.. autoclass:: ddma.methods.compatible_mpc.IncrementSafety
   :members: from_model, allowed, allowed_at, contains, index, check, changed_pairs, grow, recompute
.. autoclass:: ddma.methods.compatible_mpc.CompatibleMPC
   :members: solve, rollout, fallback
.. autoclass:: ddma.methods.compatible_mpc.MPCStep

Complete abstraction pairs for monotone systems (``ddma.methods.sparse_monotone``)
-------------------------------------------------------------------------------------

Upper- and lower-sparse abstractions on one grid: yes from the upper one, no from the lower
one (Saoud, Makdesi, Maghenem, Girard and Arcak 2026); see :doc:`../methods/saoud2026complete`.

.. automodule:: ddma.methods.sparse_monotone
   :no-members:

.. autoclass:: ddma.methods.sparse_monotone.MonotoneMap
   :members: from_intervals, image
.. autoclass:: ddma.methods.sparse_monotone.SparsePair
   :members: upper, lower, answers, lazy_answers, grid_answers, cell_answers, family
.. autoclass:: ddma.methods.sparse_monotone.SparseAbstraction
   :members: safe_mask, safety, answers, member
.. autoclass:: ddma.methods.sparse_monotone.OpenBelowGrid
   :members: covers, clip, index_of, corner
.. autoclass:: ddma.methods.sparse_monotone.GridAndBelow
   :members: covers, index_of, corner, parent_cells
.. autofunction:: ddma.methods.sparse_monotone.sparse_pair
.. autofunction:: ddma.methods.sparse_monotone.precision_from_cells

Piecewise-affine control abstractions (``ddma.methods.pwa_control``)
--------------------------------------------------------------------

Control transition systems of piecewise-affine systems with polytope regions, robust and
stuttering inputs, and LTL control through a deterministic automaton (Yordanov et al. 2012,
as presented in Belta, Yordanov and Aydin Gol 2017, Ch. 9; R-0048); see
:doc:`../methods/yordanov2012temporal`.

.. automodule:: ddma.methods.pwa_control
   :no-members:

.. autoclass:: ddma.methods.pwa_control.PWASystem
   :members: from_grid, n_regions, n_x, n_u, region_of, step, post_set
.. autoclass:: ddma.methods.pwa_control.ControlInput
.. autoclass:: ddma.methods.pwa_control.PWAControlAbstraction
   :members: inputs_at, guarantee
.. autofunction:: ddma.methods.pwa_control.control_abstraction
.. autoclass:: ddma.methods.pwa_control.PWAController
   :members: letter, start, input, simulate, guarantee
.. autofunction:: ddma.methods.pwa_control.synthesize

Control to facets of affine systems on polytopes (``ddma.methods.facet_control``)
---------------------------------------------------------------------------------

Generator transition system of the cells of a polytope cut by proposition hyperplanes,
shortest accepting runs for a Büchi automaton, and the control strategy of affine feedbacks
on the cells (Kloetzer and Belta 2008; R-0084); see :doc:`../methods/kloetzer2008fully`.

.. automodule:: ddma.methods.facet_control
   :no-members:

.. autoclass:: ddma.methods.facet_control.AffinePolytopeSystem
   :members: from_system, to_system, n_x, n_u, rhs
.. autoclass:: ddma.methods.facet_control.CellFeedback
.. autoclass:: ddma.methods.facet_control.GeneratorTransitionSystem
   :members: n_cells, n_edges, label, cell_of, cells_with
.. autoclass:: ddma.methods.facet_control.Run
   :members: length, cells
.. autofunction:: ddma.methods.facet_control.generator_transition_system
.. autofunction:: ddma.methods.facet_control.find_runs
.. autoclass:: ddma.methods.facet_control.FacetController
   :members: initial_cells, contains, simulate, guarantee
.. autofunction:: ddma.methods.facet_control.control_strategy

Target points and probabilities from noise samples (``ddma.methods.target_point_abstraction``)
----------------------------------------------------------------------------------------------

Finite models of a linear system whose noise is known only from samples (Badings et al. 2023;
R-0101); see :doc:`../methods/badings2023robust`.

.. automodule:: ddma.methods.target_point_abstraction
   :no-members:

.. autofunction:: ddma.methods.target_point_abstraction.target_point_abstraction
.. autofunction:: ddma.methods.target_point_abstraction.group_steps
.. autofunction:: ddma.methods.target_point_abstraction.landing_interval
.. autoclass:: ddma.methods.target_point_abstraction.TargetPointInputs
   :members: target, concrete_inputs, to_dict
.. autoclass:: ddma.methods.target_point_abstraction.SharedRowTransitions
   :members: n_rows, input_rows, table, rows_of, row_bounds, mean, extreme, confined, support, to_intervals, n_transitions

Inputs that aim at several target points (``ddma.methods.target_bundle_abstraction``)
-------------------------------------------------------------------------------------

The same systems, with abstract inputs that stand for a set of target points (Coppola et al. 2024;
R-0134); see :doc:`../methods/coppola2024bundled`.

.. automodule:: ddma.methods.target_bundle_abstraction
   :no-members:

.. autofunction:: ddma.methods.target_bundle_abstraction.target_bundle_abstraction
.. autofunction:: ddma.methods.target_bundle_abstraction.cell_blocks
.. autoclass:: ddma.methods.target_bundle_abstraction.TargetBundleInputs
   :members: points, concrete_inputs, to_dict
.. autoclass:: ddma.methods.target_bundle_abstraction.BundledRowTransitions
   :members: rows_of, mean, support, hull, to_intervals

Uncertain matrices and noise samples (``ddma.methods.target_set_abstraction``)
------------------------------------------------------------------------------

Finite models of a linear system with uncertain matrices whose noise is known only from samples (Badings et
al. 2023, AAAI; R-0126); see :doc:`../methods/badings2023probabilities`.

.. automodule:: ddma.methods.target_set_abstraction
   :no-members:

.. autofunction:: ddma.methods.target_set_abstraction.uncertain_linear_system
.. autofunction:: ddma.methods.target_set_abstraction.target_set_abstraction
.. autofunction:: ddma.methods.target_set_abstraction.transition_interval
.. autofunction:: ddma.methods.target_set_abstraction.merge_samples
.. autoclass:: ddma.methods.target_set_abstraction.UncertainLinearDynamics
   :members: w_range, successor_box
.. autoclass:: ddma.methods.target_set_abstraction.TargetSetInputs
   :members: target, concrete_inputs, steer, to_dict

Target cells reached by sampled inputs (``ddma.methods.sampled_target_abstraction``)
------------------------------------------------------------------------------------

Finite models of a nonlinear system from samples of its dynamics and of its noise (Nazeri et al. 2025;
R-0132); see :doc:`../methods/nazeri2025formal`.

.. automodule:: ddma.methods.sampled_target_abstraction
   :no-members:

.. autofunction:: ddma.methods.sampled_target_abstraction.sampled_target_abstraction
.. autofunction:: ddma.methods.sampled_target_abstraction.reachable_targets
.. autofunction:: ddma.methods.sampled_target_abstraction.smallest_scales
.. autoclass:: ddma.methods.sampled_target_abstraction.ReachableTargets
   :members: cell_of, boxes, piece_of
.. autoclass:: ddma.methods.sampled_target_abstraction.SampledTargetInputs
   :members: number, target, concrete_inputs, to_dict

Noise laws near a nominal law (``ddma.methods.wasserstein_abstraction``)
------------------------------------------------------------------------

Finite models of a system whose noise law is only known to lie within a Wasserstein distance of a
nominal one (Gracia et al. 2023, 2025; R-0128); see :doc:`../methods/gracia2025efficient`.

.. automodule:: ddma.methods.wasserstein_abstraction
   :no-members:

.. autofunction:: ddma.methods.wasserstein_abstraction.wasserstein_abstraction
.. autoclass:: ddma.methods.wasserstein_abstraction.WassersteinBall
   :members: dim, budget, sample, to_dict
.. autoclass:: ddma.methods.wasserstein_abstraction.EmpiricalNoise
   :members: box_probability, box_range, to_dict
.. autoclass:: ddma.methods.wasserstein_abstraction.TransportTransitions
   :members: mean, extreme, confined, support, embedded, to_intervals

Bayesian linear regression (``ddma.numerics.bayesian_regression``)
------------------------------------------------------------------

.. automodule:: ddma.numerics.bayesian_regression
   :no-members:

.. autoclass:: ddma.numerics.bayesian_regression.BayesianLinearModel
   :members:

One model for all parameters of a credible set (``ddma.methods.credible_set_abstraction``)
------------------------------------------------------------------------------------------

Finite models of a system learned by Bayesian linear regression (Schön et al. 2024; R-0145); see
:doc:`../methods/schoen2024bayesian`.

.. automodule:: ddma.methods.credible_set_abstraction
   :no-members:

.. autofunction:: ddma.methods.credible_set_abstraction.credible_set_abstraction
.. autofunction:: ddma.methods.credible_set_abstraction.credible_set_system
.. autofunction:: ddma.methods.credible_set_abstraction.credible_assumption
.. autofunction:: ddma.methods.credible_set_abstraction.overlap_error
.. autoclass:: ddma.methods.credible_set_abstraction.OverlapTransitions
   :members: mean, extreme, confined, support, embedded, to_intervals

Abstractions built from modules (``ddma.methods.modular_abstraction``)
----------------------------------------------------------------------

Pieces of a system abstracted one by one and connected in series and in parallel (Kim, Arcak and
Zamani 2018; Kim and Arcak 2018; R-0160); see :doc:`../methods/kim2018abstractions`.

.. automodule:: ddma.methods.modular_abstraction
   :no-members:

.. autofunction:: ddma.methods.modular_abstraction.modular_abstraction
.. autoclass:: ddma.methods.modular_abstraction.Wire
   :members: grid, n, cells, hit, index
.. autoclass:: ddma.methods.modular_abstraction.Module
   :members: monotone, lipschitz
.. autoclass:: ddma.methods.modular_abstraction.ModularAbstraction
   :members:
.. autoclass:: ddma.methods.modular_abstraction.ModularController
   :members:
.. autoclass:: ddma.methods.modular_abstraction.FiniteModule
   :members: nonblocking, hide, renamed, count
.. autofunction:: ddma.methods.modular_abstraction.compose
.. autofunction:: ddma.methods.modular_abstraction.compose_all
.. autofunction:: ddma.methods.modular_abstraction.abstract_module
.. autofunction:: ddma.methods.modular_abstraction.is_approximation

Decision diagrams (``ddma.numerics.decision_diagrams``)
-------------------------------------------------------

.. automodule:: ddma.numerics.decision_diagrams
   :no-members:

.. autoclass:: ddma.numerics.decision_diagrams.DecisionDiagrams
   :members:
.. autoclass:: ddma.numerics.decision_diagrams.Diagram
   :members:

Control without memory of the abstract state (``ddma.methods.memoryless_concretization``)
-----------------------------------------------------------------------------------------

Memoryless concretization relations and grids whose inputs are local feedbacks (Calbert et al. 2024;
R-0147); see :doc:`../methods/calbert2024memoryless`.

.. automodule:: ddma.methods.memoryless_concretization
   :no-members:

.. autofunction:: ddma.methods.memoryless_concretization.feedback_abstraction
.. autoclass:: ddma.methods.memoryless_concretization.FeedbackAbstraction
   :members: guarantee, as_abstraction, safety, reach_avoid
.. autoclass:: ddma.methods.memoryless_concretization.MemorylessController
   :members: contains, safe_input, safe_inputs, steps_bound, guarantee
.. autoclass:: ddma.methods.memoryless_concretization.BoxCover
   :members: related, related_ranges, index_boxes, cell_boxes
.. autoclass:: ddma.methods.memoryless_concretization.CellFeedbacks
   :members: evaluate
.. autofunction:: ddma.methods.memoryless_concretization.cancelling_gains
.. autofunction:: ddma.methods.memoryless_concretization.extended_relation
.. autofunction:: ddma.methods.memoryless_concretization.relation_counterexample
.. autofunction:: ddma.methods.memoryless_concretization.memoryless_inputs
.. autofunction:: ddma.methods.memoryless_concretization.quantization_counterexample
.. autofunction:: ddma.methods.memoryless_concretization.memoryless_extension
.. autofunction:: ddma.methods.memoryless_concretization.finite_abstraction
.. autofunction:: ddma.methods.memoryless_concretization.from_feedback_refinement

Control over a network with delays and lost packets (``ddma.methods.networked_control``)
----------------------------------------------------------------------------------------

Finite models of a plant whose states and inputs travel over a network, and controllers that run
behind it (Zamani, Mazo, Khaled and Abate 2018; R-0149); see :doc:`../methods/zamani2018symbolic`.

.. automodule:: ddma.methods.networked_control
   :no-members:

.. autoclass:: ddma.methods.networked_control.NetworkDelays
   :members: sensor_steps, actuator_steps
.. autofunction:: ddma.methods.networked_control.network_reach_avoid
.. autofunction:: ddma.methods.networked_control.network_safety
.. autofunction:: ddma.methods.networked_control.network_recurrence
.. autoclass:: ddma.methods.networked_control.NetworkController
   :members: start_cells, guarantee, contains, steps_bound, predict, decide
.. autofunction:: ddma.methods.networked_control.simulate_network
.. autofunction:: ddma.methods.networked_control.network_model
.. autoclass:: ddma.methods.networked_control.NetworkModel
.. autoclass:: ddma.methods.networked_control.DelayedInputTransitions
   :members: number, lift, successors, all_in, n_transitions
.. autofunction:: ddma.methods.networked_control.network_transition_count
.. autofunction:: ddma.methods.networked_control.newest_arrived

Plans for a system with an unknown push that changes slowly (``ddma.methods.drifting_offset``)
----------------------------------------------------------------------------------------------

Bujarbaruah et al. 2021 (R-0406); see :doc:`../methods/bujarbaruah2019adaptive`.

.. automodule:: ddma.methods.drifting_offset
   :no-members:

.. autoclass:: ddma.methods.drifting_offset.OffsetModel
   :members: noise, start, with_offsets
.. autoclass:: ddma.methods.drifting_offset.OffsetKnowledge
   :members: ahead, offsets, after, schedule
.. autoclass:: ddma.methods.drifting_offset.OffsetPlanner
   :members: plan, cost, guarantee
.. autoclass:: ddma.methods.drifting_offset.HistoryPlan
   :members: steps, rest
.. autoclass:: ddma.methods.drifting_offset.OffsetController
   :members: step, act, reset, guarantee
.. autoclass:: ddma.methods.drifting_offset.OffsetStep
.. autoexception:: ddma.methods.drifting_offset.OffsetAlarm

Finished controllers: PID, H-infinity (``ddma.methods.given_controller``)
--------------------------------------------------------------------------

From which starts a controller designed elsewhere is safe on a known system (R-0352); see
:doc:`../methods/given-controller`.

.. automodule:: ddma.methods.given_controller
   :no-members:

.. autofunction:: ddma.methods.given_controller.check_controller
.. autofunction:: ddma.methods.given_controller.pid_controller
.. autofunction:: ddma.methods.given_controller.controller_from_control
.. autoclass:: ddma.methods.given_controller.FinishedController
   :members: n_u, n_y, n_memory, first_memory, answer, memory_box, to_dict
.. autoclass:: ddma.methods.given_controller.ControlledLoop
   :members: certified, step, slope_limits, leaves
.. autoclass:: ddma.methods.given_controller.ControllerCheck
   :members: share, best_share, contains, best_contains, guarantee

The same from measurements (``ddma.methods.measured_controller``)
------------------------------------------------------------------

What :func:`~ddma.methods.given_controller.check_controller` does with a model learned from
transitions instead of a system (R-0260).

.. automodule:: ddma.methods.measured_controller
   :no-members:

.. autoclass:: ddma.methods.measured_controller.MeasuredLoop
   :members: certified, sources, results, grid, record, guarantee, joined, from_corner, image

Predictive control with tubes from measurements (``ddma.methods.tube_predictive``)
----------------------------------------------------------------------------------

Farjadnia et al. 2024 with a proven error set (R-0397, R-0398); see
:doc:`../methods/farjadnia2024robust`.

.. automodule:: ddma.methods.tube_predictive
   :no-members:

.. autofunction:: ddma.methods.tube_predictive.design_tube
.. autofunction:: ddma.methods.tube_predictive.model_error
.. autofunction:: ddma.methods.tube_predictive.error_tube
.. autoclass:: ddma.methods.tube_predictive.ErrorModel
   :members: errors
.. autoclass:: ddma.methods.tube_predictive.TubeDesign
   :members: safe, half_widths, nominal_limits, plan, set_plan, cost, distance, starts
.. autoclass:: ddma.methods.tube_predictive.TubeController
   :members: step, act, reset, guarantee, settles
.. autoclass:: ddma.methods.tube_predictive.TubeStep
.. autoclass:: ddma.methods.tube_predictive.SafeStarts
   :members: of, contains, answer
.. autoexception:: ddma.methods.tube_predictive.TubeNotFound

Readings that are inexact, late or lost (``ddma.methods.late_readings``)
------------------------------------------------------------------------

Controllers for a plant with a disturbance whose readings have an error and arrive late or not at
all (Yang and Ozay 2021; R-0266); see :doc:`../methods/yang2021missing`.

.. automodule:: ddma.methods.late_readings
   :no-members:

.. autofunction:: ddma.methods.late_readings.late_safety
.. autofunction:: ddma.methods.late_readings.late_reach_avoid_known
.. autoclass:: ddma.methods.late_readings.LateReadingController
   :members: losses, guarantee, guaranteed, steps_bound, reset, step
.. autoclass:: ddma.methods.late_readings.LostReadings
   :members: lift, after
.. autofunction:: ddma.methods.late_readings.simulate_late
.. autofunction:: ddma.methods.late_readings.late_horizon
.. autoclass:: ddma.methods.late_readings.LateHorizonController
   :members: horizon, certified, start, choose, update

Inputs and readings that are late by less than a period (``ddma.methods.short_delays``)
----------------------------------------------------------------------------------------

The old input acts until an unknown moment within the period, then the new one (Liu and Ozay 2016;
R-0267); see :doc:`../methods/liu2016finite`.

.. automodule:: ddma.methods.short_delays
   :no-members:

.. autoclass:: ddma.methods.short_delays.SwitchedInputOracle
   :members: box_image, assumption
.. autoclass:: ddma.methods.short_delays.ShortDelay
   :members: pair, number, lift, successors, all_in, n_transitions
.. autofunction:: ddma.methods.short_delays.input_pairs
.. autoclass:: ddma.methods.short_delays.WidenedStartOracle
   :members: box_image, assumption
.. autoclass:: ddma.methods.short_delays.InputRangeFlow
   :members: image, assumption
.. autoclass:: ddma.methods.short_delays.MonotoneFlow
   :members: image, assumption
.. autoclass:: ddma.methods.short_delays.MixedMonotoneFlow
   :members: image, assumption

Systems whose mode jumps at random (``ddma.methods.jump_abstraction``)
----------------------------------------------------------------------

One finite model from an abstraction of each mode (Rickard et al. 2023; R-0135); see
:doc:`../methods/rickard2023formal`.

.. automodule:: ddma.methods.jump_abstraction
   :no-members:

.. autofunction:: ddma.methods.jump_abstraction.jump_abstraction
.. autofunction:: ddma.methods.jump_abstraction.jump_target_abstraction
.. autofunction:: ddma.methods.jump_abstraction.mode_blind_abstraction
.. autoclass:: ddma.methods.jump_abstraction.JumpTransitions
   :members: mean, to_intervals, n_transitions, support

The system record and the general part are in :mod:`ddma.core.finite_model.random_modes`.

One probability interval per coordinate (``ddma.methods.product_form``)
-----------------------------------------------------------------------

Finite models of systems whose noise coordinates are independent (Mathiesen et al. 2025; R-0144); see
:doc:`../methods/mathiesen2025scalable`.

.. automodule:: ddma.methods.product_form
   :no-members:

.. autofunction:: ddma.methods.product_form.product_abstraction
.. autofunction:: ddma.methods.product_form.mixture_abstraction
.. autoclass:: ddma.methods.product_form.MarginalRows
   :members: n_rows, exact_free, from_dense, dense, boxes
.. autoclass:: ddma.methods.product_form.ProductTransitions
   :members: n_dims, n_numbers, mean, extreme, confined, support, embedded, to_intervals
.. autoclass:: ddma.methods.product_form.MixtureTransitions
   :members: mean, extreme, confined, support, embedded, to_intervals
.. autoclass:: ddma.methods.product_form.MixtureSystem
   :members: n_x, n_u, sample_step, landing_probability

The same from recorded transitions (``ddma.methods.sampled_product``)
---------------------------------------------------------------------

Nazeri et al. 2026; R-0144; see :doc:`../methods/nazeri2026factored`.

.. automodule:: ddma.methods.sampled_product
   :no-members:

.. autoclass:: ddma.methods.sampled_product.TransitionCounts
   :members: add, n_bounds, model, abstraction

Dynamic Bayesian networks (``ddma.methods.bayesian_network``)
-------------------------------------------------------------

Esmaeil Zadeh Soudjani et al. 2015; R-0144; see :doc:`../methods/soudjani2015dynamic`.

.. automodule:: ddma.methods.bayesian_network
   :no-members:

.. autofunction:: ddma.methods.bayesian_network.network_safety
.. autofunction:: ddma.methods.bayesian_network.slices_needed
.. autofunction:: ddma.methods.bayesian_network.out_weights
.. autoclass:: ddma.methods.bayesian_network.NetworkSafety
   :members: lower, upper

Conformant identification (``ddma.methods.conformant_identification``)
----------------------------------------------------------------------

The smallest uncertainty sets with which a model explains all recorded runs (Lützow et al. 2026;
R-0153); see :doc:`../methods/luetzow2026datadriven`.

.. automodule:: ddma.methods.conformant_identification
   :no-members:

.. autofunction:: ddma.methods.conformant_identification.identify
.. autoclass:: ddma.methods.conformant_identification.ConformantModel
   :members: scales, centre, initial_set, input_set, conforms, output_sets, expected_coverage, violation, guarantee, scaled
.. autoclass:: ddma.methods.conformant_identification.ConformsToNewRuns
.. autoclass:: ddma.methods.conformant_identification.Runs
.. autoclass:: ddma.methods.conformant_identification.LinearModel
.. autoclass:: ddma.methods.conformant_identification.SmoothModel
.. autoclass:: ddma.methods.conformant_identification.InputOutputModel
   :members: arx
.. autofunction:: ddma.methods.conformant_identification.fit_parameters
.. autofunction:: ddma.methods.conformant_identification.identify_step
.. autoclass:: ddma.methods.conformant_identification.StepOracle
   :members: W, box_image, assumption
.. autofunction:: ddma.methods.conformant_identification.error_bounds
.. autoclass:: ddma.methods.conformant_identification.ErrorBounds
.. autofunction:: ddma.methods.conformant_identification.witness
.. autofunction:: ddma.methods.conformant_identification.linearise
.. autoclass:: ddma.methods.conformant_identification.LinearisedRuns
.. autofunction:: ddma.methods.conformant_identification.conditions
.. autoclass:: ddma.methods.conformant_identification.Conditions
.. autofunction:: ddma.methods.conformant_identification.smallest_scales
.. autofunction:: ddma.methods.conformant_identification.gauges
.. autofunction:: ddma.methods.conformant_identification.width_cost
.. autofunction:: ddma.methods.conformant_identification.random_rotations
.. autofunction:: ddma.methods.conformant_identification.calibration_size

.. automodule:: ddma.methods.conformant_identification_recipe

Control from one short recording (``ddma.methods.data_interface``)
------------------------------------------------------------------

A feedback, a simulation function and a finite model from a few transitions without noise (Samari et
al. 2025; R-0154); see :doc:`../methods/samari2025abstraction`.

.. automodule:: ddma.methods.data_interface
   :no-members:

.. autofunction:: ddma.methods.data_interface.record
.. autoclass:: ddma.methods.data_interface.Recording
   :members: complete, monomials, step
.. autofunction:: ddma.methods.data_interface.design_interface
.. autofunction:: ddma.methods.data_interface.given_interface
.. autoclass:: ddma.methods.data_interface.InterfaceDesign
   :members: nonlinear, feedback, correction_bound, step_error
   :exclude-members: P
.. autoexception:: ddma.methods.data_interface.MatchingError
.. autofunction:: ddma.methods.data_interface.build_interface_model
.. autoclass:: ddma.methods.data_interface.InterfaceModel
   :members: relation, guarantee, as_abstraction
.. autoclass:: ddma.methods.data_interface.FeedbackInterface
   :members: concrete_inputs
.. autofunction:: ddma.methods.data_interface.interface_safety_controller
.. autoclass:: ddma.methods.data_interface.InterfaceSafetyController
   :members: safe_input, safe_inputs, guarantee
.. autofunction:: ddma.methods.data_interface.source_conditions
.. autofunction:: ddma.methods.data_interface.source_precision

Models without a grid, states are the last inputs (``ddma.methods.input_sequences``)
------------------------------------------------------------------------------------

Sequences of one length (Zamani, Tkachev and Abate 2017; R-0150); see
:doc:`../methods/girard2020safety`.

.. automodule:: ddma.methods.input_sequences
   :no-members:

.. autofunction:: ddma.methods.input_sequences.build_sequence_model
.. autofunction:: ddma.methods.input_sequences.source_state
.. autoclass:: ddma.methods.input_sequences.SequenceModel
   :members: n_modes, n_states, inputs, successor, finite_transitions, sequence, without_runs, gap_bound, is_published, relation, guarantee, as_abstraction
.. autofunction:: ddma.methods.input_sequences.sequence_safety_controller
.. autofunction:: ddma.methods.input_sequences.sequence_reach_controller
.. autoclass:: ddma.methods.input_sequences.SequenceSafetyController
   :members: plan, guarantee
.. autoclass:: ddma.methods.input_sequences.SequenceReachController
   :members: plan, guarantee

Models without a grid, as short as possible (``ddma.methods.adaptive_sequences``)
---------------------------------------------------------------------------------

Sequences of different lengths, built during the search (Girard and Gössler 2020; R-0150); see
:doc:`../methods/girard2020safety`.

.. automodule:: ddma.methods.adaptive_sequences
   :no-members:

.. autofunction:: ddma.methods.adaptive_sequences.adaptive_sequences
.. autoclass:: ddma.methods.adaptive_sequences.AdaptiveSequences
   :members: n_modes, n_states, radius, halfwidths, point, sequence, successor, related, is_published
.. autoclass:: ddma.methods.adaptive_sequences.SwitchingRule
   :members: allowed_pairs, without_modes
.. autofunction:: ddma.methods.adaptive_sequences.adaptive_safety_controller
.. autoclass:: ddma.methods.adaptive_sequences.AdaptiveSafetyController
   :members: n_states, lengths, witness, start_state, contains, plan, safe_input, controlled_part, guarantee
.. autoclass:: ddma.methods.adaptive_sequences.ControlledPart
   :members: n_states, inputs, finite_transitions, relation, guarantee, as_abstraction
.. autoclass:: ddma.methods.adaptive_sequences.SequenceBalls
   :members: contains, related, halfwidths

Networks of agents with unknown couplings (``ddma.methods.sampled_network``)
----------------------------------------------------------------------------

A symbolic model per agent from runs of the agent alone, and local safety controllers for the
network (Samari, Nejati and Lavaei 2026; R-0161); see :doc:`../methods/samari2026smallgain`.

.. automodule:: ddma.methods.sampled_network
   :no-members:

.. autofunction:: ddma.methods.sampled_network.build_agent_model
.. autofunction:: ddma.methods.sampled_network.build_network_model
.. autoclass:: ddma.methods.sampled_network.AgentModel
   :members: rho, eps, halfwidths, informative, n_simulations, relation, guarantee, as_abstraction
.. autoclass:: ddma.methods.sampled_network.NetworkModel
   :members: n_agents, eps_agent, eps, domain, relation, guarantee, as_abstraction, safety
.. autoclass:: ddma.methods.sampled_network.NetworkSafetyController
   :members: safe_inputs, safe_input, contains, n_winning, guarantee
.. autofunction:: ddma.methods.sampled_network.coupling_floor
.. autofunction:: ddma.methods.sampled_network.constant_certificate
.. autofunction:: ddma.methods.sampled_network.least_source_precision
.. autofunction:: ddma.methods.sampled_network.source_precision
.. autofunction:: ddma.methods.sampled_network.source_program

Large linear systems with a small nonlinear part (``ddma.methods.lure_reduction``)
----------------------------------------------------------------------------------

Reduced models with an output error bound (Besselink et al. 2012; R-0171); see
:doc:`../methods/besselink2012model`.

.. automodule:: ddma.methods.lure_reduction
   :no-members:

.. autofunction:: ddma.methods.lure_reduction.lure_system
.. autoclass:: ddma.methods.lure_reduction.LureSystem
   :members: system, shifted, centred
.. autofunction:: ddma.methods.lure_reduction.slope_restricted
.. autofunction:: ddma.methods.lure_reduction.dynamic_block
.. autoclass:: ddma.methods.lure_reduction.LocalNonlinearity
   :members: gain
.. autofunction:: ddma.methods.lure_reduction.reduce_lure
.. autoclass:: ddma.methods.lure_reduction.LureReduction
   :members: order, peak_error_bound, energy_error_bound, guarantee, as_abstraction
.. autoclass:: ddma.methods.lure_reduction.LureErrorBound
.. autoexception:: ddma.methods.lure_reduction.SmallGainError
.. autofunction:: ddma.methods.lure_reduction.peak_gains
.. autoclass:: ddma.methods.lure_reduction.PeakGains
.. autofunction:: ddma.methods.lure_reduction.energy_gain
.. autofunction:: ddma.methods.lure_reduction.peak_error_from_gains
.. autofunction:: ddma.methods.lure_reduction.energy_error_from_gains

.. automodule:: ddma.benchmarks.flexible_beam
   :members: beam_modes, supported_beam, damped_beam

Systems with time delays (``ddma.methods.time_delay``)
------------------------------------------------------

Finite models whose states are pieces of trajectory (Pola et al. 2010; R-0151); see
:doc:`../methods/pola2010symbolic`.

.. automodule:: ddma.methods.time_delay
   :no-members:

.. autoclass:: ddma.methods.time_delay.DelaySystem
   :members: horizon, delay_error, flow
.. autofunction:: ddma.methods.time_delay.halanay_certificate
.. autoclass:: ddma.methods.time_delay.HalanayCertificate
   :members: beta, gain, gamma
.. autofunction:: ddma.methods.time_delay.halanay_rate
.. autofunction:: ddma.methods.time_delay.build_delay_symbolic_model
.. autoclass:: ddma.methods.time_delay.DelaySymbolicModel
   :members: n_states, n_inputs, points, least_eps, finite_transitions, history, history_box, step, sampled_system, relation, guarantee, as_abstraction
.. autoclass:: ddma.methods.time_delay.Splines
   :members: h, mesh_size, times, round, values
.. autofunction:: ddma.methods.time_delay.spline_error
.. autofunction:: ddma.methods.time_delay.cover_inputs
.. autofunction:: ddma.methods.time_delay.source_input_lattice

Networks by small gains (``ddma.methods.small_gain``)
------------------------------------------------------

One finite abstraction and one controller per part of a network (Swikir and Zamani 2019; R-0157);
see :doc:`../methods/swikir2019compositional`.

.. automodule:: ddma.methods.small_gain
   :no-members:

.. autofunction:: ddma.methods.small_gain.network_safety
.. autoclass:: ddma.methods.small_gain.NetworkSafetyController
   :members: contains, control, safe_input, safe_inputs, empty, n_grid_points, network_points, guarantee, as_abstraction
.. autoclass:: ddma.methods.small_gain.Part
.. autoclass:: ddma.methods.small_gain.PointFeedback
   :members: concrete_inputs
.. autofunction:: ddma.methods.small_gain.network_error
.. autofunction:: ddma.methods.small_gain.sum_form_error
.. autofunction:: ddma.methods.small_gain.network_parts
.. autoclass:: ddma.methods.small_gain.PowerGain
   :members: after, inverse
.. autoclass:: ddma.methods.small_gain.AlternatingFunction
.. autofunction:: ddma.methods.small_gain.max_form
.. autofunction:: ddma.methods.small_gain.linear_function
.. autofunction:: ddma.methods.small_gain.stabilizing_feedback
.. autofunction:: ddma.methods.small_gain.small_gain
.. autoclass:: ddma.methods.small_gain.SmallGain
.. autofunction:: ddma.methods.small_gain.worst_cycle
.. autofunction:: ddma.methods.small_gain.compose
.. autoclass:: ddma.methods.small_gain.NetworkFunction
   :members: level, part_errors, precision

Networks of different abstractions (``ddma.methods.approximate_composition``)
-----------------------------------------------------------------------------

Finite parts composed with a tolerance, and safety from the bottom up (Saoud, Jagtap, Zamani and
Girard 2021; R-0157); see :doc:`../methods/saoud2021compositional`.

.. automodule:: ddma.methods.approximate_composition
   :no-members:

.. autoclass:: ddma.methods.approximate_composition.Composition
   :members: shape, tables, filters, transitions, safety, as_abstraction, assumptions
.. autoclass:: ddma.methods.approximate_composition.NetworkGame
   :members: shape, n_played, full, contains, safe_input, safe_inputs, control, guarantee
.. autoclass:: ddma.methods.approximate_composition.TableComponent
   :members: n_states, n_inputs, near, rows, restrict, largest_controller
.. autoclass:: ddma.methods.approximate_composition.CellComponent
   :members: n_states, n_inputs, edges, outputs, error, relates, rows
.. autoclass:: ddma.methods.approximate_composition.ProductWitness
   :members: related, contains
.. autofunction:: ddma.methods.approximate_composition.cell_component
.. autofunction:: ddma.methods.approximate_composition.sequence_component
.. autofunction:: ddma.methods.approximate_composition.from_bounds
.. autofunction:: ddma.methods.approximate_composition.local_counterexample
.. autofunction:: ddma.methods.approximate_composition.network_counterexample

Controllers of single parts that keep promises (``ddma.methods.promise_control``)
---------------------------------------------------------------------------------

Contracts with a time limit (core part 14b, R-0239); see :doc:`../guides/composition`.

.. automodule:: ddma.methods.promise_control
   :no-members:

.. autofunction:: ddma.methods.promise_control.control_part
.. autoclass:: ddma.methods.promise_control.PartController
   :members: found, winning_fraction, covers, allowed, slab_of, act, after, certificate, closed_loop
.. autoclass:: ddma.methods.promise_control.ControlledPart
   :members: make, certify_contract

Controllers of single random parts that keep promises with a probability (``ddma.methods.random_promise_control``)
------------------------------------------------------------------------------------------------------------------

Contracts with a probability (core part 14c, R-0241); see :doc:`../methods/lavaei2023compositional`
and :doc:`../guides/composition`.

.. automodule:: ddma.methods.random_promise_control
   :no-members:

.. autofunction:: ddma.methods.random_promise_control.control_random_part
.. autoclass:: ddma.methods.random_promise_control.RandomPartController
   :members: horizon, probability, act, after, closed_loop
.. autoclass:: ddma.methods.random_promise_control.ControlledRandomPart
   :members: make, certify_contract
.. autoclass:: ddma.methods.random_promise_control.FiniteRandomPart
   :members: at, index, meeting, shown, step, component

Timetables that bring every part into its target (``ddma.methods.attractivity_contracts``)
------------------------------------------------------------------------------------------

Apaza-Perez and Girard 2021; see :doc:`../methods/apazaperez2021compositional`.

.. automodule:: ddma.methods.attractivity_contracts
   :no-members:

.. autofunction:: ddma.methods.attractivity_contracts.attractivity_contracts
.. autoclass:: ddma.methods.attractivity_contracts.AttractivityResult
   :members: rounds, attractor_box, closed_loops
.. autoclass:: ddma.methods.attractivity_contracts.CellController
   :members: act, certificate, follow, closed_loop

Promises that fit together, found by search (``ddma.methods.promise_search``)
-----------------------------------------------------------------------------

Core part 14a, R-0240: Eqtami and Girard 2019, Saoud, Girard and Fribourg 2021; see
:doc:`../methods/eqtami2019quantitative` and :doc:`../methods/saoud2021contract`.

.. automodule:: ddma.methods.promise_search
   :no-members:

.. autofunction:: ddma.methods.promise_search.find_promises
.. autofunction:: ddma.methods.promise_search.one_pass
.. autoclass:: ddma.methods.promise_search.PromiseFamily
   :members: scaled, layers, grid_box
.. autoclass:: ddma.methods.promise_search.PromiseSearch
   :members: promises, closed_network

Search for contracts of linear networks (``ddma.methods.contract_search``)
--------------------------------------------------------------------------

Sets that the parts of a linear network promise each other, with one controller per part (Ghasemi,
Sadraddini and Belta 2020; R-0167); see :doc:`../methods/ghasemi2020compositional`.

.. automodule:: ddma.methods.contract_search
   :no-members:

.. autoclass:: ddma.methods.contract_search.LinearNetwork
   :members: get, couplings, merged
.. autofunction:: ddma.methods.contract_search.find_contracts
.. autoclass:: ddma.methods.contract_search.ContractSearchResult
   :members: iterations, factors, local_input, safe_input, safe_inputs, contains
.. autoclass:: ddma.methods.contract_search.PartContract
   :members: to_dict
.. autofunction:: ddma.methods.contract_search.verify_contracts
.. autofunction:: ddma.methods.contract_search.evaluate_potential

Invariant sets of monotone systems (``ddma.methods.monotone_invariants``)
-------------------------------------------------------------------------

Check, grow and find sets that a monotone system can keep, from their corners (Saoud and Arcak
2023; R-0309); see :doc:`../methods/saoud2023characterization`.

.. automodule:: ddma.methods.monotone_invariants
   :no-members:

.. autoclass:: ddma.methods.monotone_invariants.MonotoneStep
   :members: of, highest, successor_box, violation, system, guarantee
.. autofunction:: ddma.methods.monotone_invariants.check_lower_set
.. autofunction:: ddma.methods.monotone_invariants.feasible_run
.. autoclass:: ddma.methods.monotone_invariants.Run
.. autofunction:: ddma.methods.monotone_invariants.corner_above
.. autofunction:: ddma.methods.monotone_invariants.largest_invariant
.. autoclass:: ddma.methods.monotone_invariants.InvariantFront
   :members: guarantee, contains, answer_at, safe_input
.. autofunction:: ddma.methods.monotone_invariants.envelope_certificate
.. autofunction:: ddma.methods.monotone_invariants.box_envelope_certificate
.. autoclass:: ddma.methods.monotone_invariants.PairConeModel
   :members: guarantee, successor_box

Hierarchical control through a monotone model (``ddma.methods.monotone_hierarchy``)
-----------------------------------------------------------------------------------

The monotone embedding of a linear system, the bound on how far the system is from it, and a
learned monotone barrier with a finite check (Makdesi, Zamani and Jafarpour, CDC 2026); see
:doc:`../methods/makdesi_hierarchical`.

.. automodule:: ddma.methods.monotone_hierarchy
   :no-members:

.. autofunction:: ddma.methods.monotone_hierarchy.lift
.. autofunction:: ddma.methods.monotone_hierarchy.embed
.. autofunction:: ddma.methods.monotone_hierarchy.track
.. autoclass:: ddma.methods.monotone_hierarchy.Tracking
   :members: distance, value, size, decrease, to_dict
.. autoclass:: ddma.methods.monotone_hierarchy.HierarchicalModel
   :members: tight_safe, tight_inputs, corner, interface, step, as_abstraction

.. automodule:: ddma.methods.monotone_barrier
   :no-members:

.. autoclass:: ddma.methods.monotone_barrier.MonotoneNetwork
.. autofunction:: ddma.methods.monotone_barrier.fit_monotone_network
.. autoclass:: ddma.methods.monotone_barrier.MonotoneBarrier
   :members: contains_state
.. autofunction:: ddma.methods.monotone_barrier.input_cells
.. autofunction:: ddma.methods.monotone_barrier.certify
.. autoclass:: ddma.methods.monotone_barrier.Check
.. autofunction:: ddma.methods.monotone_barrier.safety_values
.. autofunction:: ddma.methods.monotone_barrier.refine
.. autofunction:: ddma.methods.monotone_barrier.learn_barrier
.. autoclass:: ddma.methods.monotone_barrier.CertifiedBarrier
   :members: guarantee, contains, safe_input, safe_inputs, safe_cells, area
.. autoclass:: ddma.methods.monotone_barrier.HierarchicalController
   :members: start, act

Contracts in continuous time (``ddma.methods.continuous_contracts``)
--------------------------------------------------------------------

Invariance contracts between the parts of a network and the theorems that compose them (Saoud,
Girard and Fribourg 2021; R-0159); see :doc:`../methods/saoud2021assume`.

.. automodule:: ddma.methods.continuous_contracts
   :no-members:

.. autoclass:: ddma.methods.continuous_contracts.InvarianceContract
.. autofunction:: ddma.methods.continuous_contracts.check_network_contracts
.. autoclass:: ddma.methods.continuous_contracts.NetworkContractReport
   :members: proven
.. autofunction:: ddma.methods.continuous_contracts.check_invariant_box
.. autoclass:: ddma.methods.continuous_contracts.FaceCheck
.. autofunction:: ddma.methods.continuous_contracts.composition_rule
.. autoclass:: ddma.methods.continuous_contracts.CompositionRule
.. autoclass:: ddma.methods.continuous_contracts.ContinuousContractsKept
   :members: to_dict
.. autofunction:: ddma.methods.continuous_contracts.falsify_network_contracts

Comparison by energy (``ddma.methods.energy_similarity``)
---------------------------------------------------------

Whether one stable linear system can replace another, with an error measured against the energy of
the inputs (Pirastehzad et al. 2024; R-0164); see :doc:`../methods/pirastehzad2024comparison`.

.. automodule:: ddma.methods.energy_similarity
   :no-members:

.. autofunction:: ddma.methods.energy_similarity.energy_similarity
.. autofunction:: ddma.methods.energy_similarity.check_energy_similarity
.. autoclass:: ddma.methods.energy_similarity.EnergySimilarity
   :members: simulate, as_abstraction

Control through a small system by energy (``ddma.methods.energy_abstraction``)
------------------------------------------------------------------------------

A small system on which a controller for a large linear one is designed, with an error measured
against the energy of the signals (Pirastehzad et al. 2026; R-0164); see
:doc:`../methods/pirastehzad2026hierarchical`.

.. automodule:: ddma.methods.energy_abstraction
   :no-members:

.. autofunction:: ddma.methods.energy_abstraction.energy_abstraction
.. autofunction:: ddma.methods.energy_abstraction.energy_interface
.. autofunction:: ddma.methods.energy_abstraction.check_energy_abstraction
.. autoclass:: ddma.methods.energy_abstraction.EnergyAbstraction
   :members: simulate, as_abstraction
.. autoclass:: ddma.methods.energy_abstraction.EnergyInterface
   :members: signals, concrete_inputs

Lifted affine models (``ddma.methods.lifted_systems``)
------------------------------------------------------

Affine models whose states are extended by functions of the state, and a proven comparison between
them (Aspeel and Ozay 2024; R-0156); see :doc:`../methods/aspeel2024simulation`.

.. automodule:: ddma.methods.lifted_systems
   :no-members:

.. autoclass:: ddma.methods.lifted_systems.PolynomialSystem
   :members: step, as_system
.. autoclass:: ddma.methods.lifted_systems.AffineLiftedSystem
   :members: n, n_x, lift, inflate, relevant, lifted_states, as_system
.. autoclass:: ddma.methods.lifted_systems.LiftedStates
   :members: dim, lift, contains, sample
.. autofunction:: ddma.methods.lifted_systems.fit_lifted_system
.. autoclass:: ddma.methods.lifted_systems.FitReport
.. autofunction:: ddma.methods.lifted_systems.check_lifted_system
.. autofunction:: ddma.methods.lifted_systems.compare_lifted_systems
.. autoclass:: ddma.methods.lifted_systems.Comparison
.. autofunction:: ddma.methods.lifted_systems.find_refinement
.. autoclass:: ddma.methods.lifted_systems.Refinement
   :members: contains, check
.. autofunction:: ddma.methods.lifted_systems.find_counterexample
.. autoclass:: ddma.methods.lifted_systems.Counterexample
   :members: check
.. autofunction:: ddma.methods.lifted_systems.lifted_abstraction
.. autofunction:: ddma.methods.lifted_systems.refinement_abstraction
.. autoclass:: ddma.methods.lifted_systems.LiftingWitness
   :members: abstract_state, contains, to_dict
.. autoclass:: ddma.methods.lifted_systems.RefinementWitness
   :members: contains, to_dict

Control through a smaller nonlinear model (``ddma.methods.nonlinear_hierarchical_control``)
--------------------------------------------------------------------------------------------

A controller for a system with few states runs one with many, with a proven output error (Niu,
Girard and Scarciotti 2026; R-0172); see :doc:`../methods/niu2026approximate`.

.. automodule:: ddma.methods.nonlinear_hierarchical_control
   :no-members:

.. autoclass:: ddma.methods.nonlinear_hierarchical_control.BilinearSystem
   :members: n, m, state_matrix, rhs, input_matrix, steady_state, steady_state_slope, vertices, as_system
.. autoclass:: ddma.methods.nonlinear_hierarchical_control.SmoothAbstraction
   :members: r, residual
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.equilibrium_abstraction
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.linear_abstraction
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.jacobian_vertices
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.vertex_certificate
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.design_interface
.. autoclass:: ddma.methods.nonlinear_hierarchical_control.NonlinearDesign
   :members: rate, function, gain, output_bound, input_bound, travel_time, plan_error, abstract_system, simulate, as_abstraction, follow_output
.. autoclass:: ddma.methods.nonlinear_hierarchical_control.PlanError
   :members: largest
.. autoclass:: ddma.methods.nonlinear_hierarchical_control.NonlinearInterface
   :members: concrete_inputs, to_dict
.. autoclass:: ddma.methods.nonlinear_hierarchical_control.NonlinearSimulationFunction
   :members: value, to_dict
.. autofunction:: ddma.methods.nonlinear_hierarchical_control.moment

Sampling times of event-triggered control (``ddma.methods.event_triggered_traffic``)
------------------------------------------------------------------------------------

When will an event-triggered controller sample next, and how often on average (Gleizer and Mazo 2021;
R-0182); see :doc:`../methods/gleizer2021computing`.

.. automodule:: ddma.methods.event_triggered_traffic
   :no-members:

.. autoclass:: ddma.methods.event_triggered_traffic.PeriodicEventTriggering
   :members: from_plant, n, max_checks, checks, step, trace, product, as_system
.. autofunction:: ddma.methods.event_triggered_traffic.relative_error_trigger
.. autofunction:: ddma.methods.event_triggered_traffic.decrease_rate_trigger
.. autofunction:: ddma.methods.event_triggered_traffic.sampling_performance
.. autoclass:: ddma.methods.event_triggered_traffic.SamplingPerformance
   :members: exact, describe
.. autofunction:: ddma.methods.event_triggered_traffic.periodic_pattern
.. autoclass:: ddma.methods.event_triggered_traffic.PeriodicPattern
.. autofunction:: ddma.methods.event_triggered_traffic.traffic_model
.. autoclass:: ddma.methods.event_triggered_traffic.TrafficModel
   :members: n_states, exact, index_of, successors, state_of, finite_transitions, smallest_average_cycle, smallest_average_cycles, largest_average_cycle, as_abstraction
   :inherited-members:
.. autoclass:: ddma.methods.event_triggered_traffic.AverageCycle
.. autofunction:: ddma.methods.event_triggered_traffic.contraction_factor
.. autofunction:: ddma.methods.event_triggered_traffic.decay_model
.. autoclass:: ddma.methods.event_triggered_traffic.DecayModel
   :members: state_of, longest_time, decay_rate, frequency_bound, as_abstraction
.. autofunction:: ddma.methods.event_triggered_traffic.mixed_traffic_model
.. autoclass:: ddma.methods.event_triggered_traffic.MixedTrafficModel
   :members: state_of, successors, longest_time, as_system, as_abstraction
.. autoclass:: ddma.methods.event_triggered_traffic.StringMembership
   :members: abstract_state, contains, to_dict
.. autoclass:: ddma.methods.event_triggered_traffic.NonzeroStates
   :members: contains, to_dict
.. autoclass:: ddma.methods.event_triggered_traffic.SublevelSet
   :members: dim, contains, to_dict

Waiting times of event-triggered control on cones (``ddma.methods.event_cones``)
--------------------------------------------------------------------------------

How long until an event-triggered controller measures again, and a timed automaton (Sharifi Kolarijani
and Mazo 2018; R-0277); see :doc:`../methods/sharifikolarijani2018formal`.

.. automodule:: ddma.methods.event_cones
   :no-members:

.. autoclass:: ddma.methods.event_cones.HeldLinearLoop
   :members: relative_error, n, flow, form, waiting_time, step, describe
.. autoclass:: ddma.methods.event_cones.ConeCover
   :members: dim, depth, locate
.. autofunction:: ddma.methods.event_cones.planar_cover
.. autofunction:: ddma.methods.event_cones.faces_cover
.. autofunction:: ddma.methods.event_cones.cone_model
.. autoclass:: ddma.methods.event_cones.ConeModel
   :members: n_states, precision, interval_of, average_waiting_time, finite_transitions, as_system, as_abstraction, timed_automaton
.. autoclass:: ddma.methods.event_cones.ConeMembership
   :members: abstract_state, contains, to_dict

Control from simplex to simplex (``ddma.methods.simplex_control``)
------------------------------------------------------------------

Reach a target and stay in it, with a controller that changes at cell borders (Girard and Martin 2012;
R-0183); see :doc:`../methods/girard2012synthesis`.

.. automodule:: ddma.methods.simplex_control
   :no-members:

.. autofunction:: ddma.methods.simplex_control.synthesize
.. autoclass:: ddma.methods.simplex_control.SimplexController
   :members: triangulation, locate, contains, input, simulate, closed_loop, guarantee
.. autoclass:: ddma.methods.simplex_control.Triangulation
   :members: n, n_simplices, vertices, compatible, neighbours, barycentric, inside
.. autofunction:: ddma.methods.simplex_control.grid_triangulation
.. autoclass:: ddma.methods.simplex_control.Hybridization
   :members: cell, violation
.. autoclass:: ddma.methods.simplex_control.AffineCell
.. autoclass:: ddma.methods.simplex_control.DerivativeBounds
.. autofunction:: ddma.methods.simplex_control.simplex_feedback
.. autofunction:: ddma.methods.simplex_control.invariance_feedback

Two controllers of one plant (``ddma.methods.controller_conformance``)
----------------------------------------------------------------------

How different are two neural controllers, and how far apart do they drive the plant? (Habeeb, Gupta
and Prabhakar 2024; R-0222, R-0223); see :doc:`../methods/habeeb2024approximate`.

.. automodule:: ddma.methods.controller_conformance
   :no-members:

.. autofunction:: ddma.methods.controller_conformance.compare_closed_loops
.. autoclass:: ddma.methods.controller_conformance.LoopComparison
   :members: steps, second_loop, simulate, as_abstraction
.. autofunction:: ddma.methods.controller_conformance.conformance_gap
.. autofunction:: ddma.methods.controller_conformance.conformance_gaps
.. autoclass:: ddma.methods.controller_conformance.ConformanceGap
   :members: conformant
.. autofunction:: ddma.methods.controller_conformance.deviation_bound
.. autofunction:: ddma.methods.controller_conformance.best_bound
.. autoclass:: ddma.methods.controller_conformance.BestBound
   :members: L
.. autofunction:: ddma.methods.controller_conformance.merge_networks
.. autofunction:: ddma.methods.controller_conformance.append_layers
.. autofunction:: ddma.methods.controller_conformance.as_abstraction

Hybridization on a mesh (``ddma.methods.hybridization``)
--------------------------------------------------------

A nonlinear system replaced by affine or multi-affine ones on the cells of a mesh, and its reachable
set for all times (Asarin, Dang and Girard 2007; R-0218); see
:doc:`../methods/asarin2007hybridization`.

.. automodule:: ddma.methods.hybridization
   :no-members:

.. autoclass:: ddma.methods.hybridization.MeshHybridization
   :members: error, precision, linear_bounds, violation, hybrid_system, guarantee
.. autofunction:: ddma.methods.hybridization.reachable_cells
.. autoclass:: ddma.methods.hybridization.ReachableCells
   :members: contains, hull
.. autofunction:: ddma.methods.hybridization.affine_pieces
.. autofunction:: ddma.methods.hybridization.lipschitz_error
.. autofunction:: ddma.methods.hybridization.curvature_error
.. autofunction:: ddma.methods.hybridization.multiaffine_error
.. autofunction:: ddma.methods.hybridization.trace_distance
.. autofunction:: ddma.methods.hybridization.attractor_precision

Timed automata (``ddma.methods.timed_automata``)
------------------------------------------------

Finite automata with clocks, checked on the finite automaton of clock regions (Alur and Dill 1994;
R-0184); see :doc:`../methods/alur1994theory`.

.. automodule:: ddma.methods.timed_automata
   :no-members:

.. autofunction:: ddma.methods.timed_automata.check
.. autoclass:: ddma.methods.timed_automata.TimedCheck
.. autofunction:: ddma.methods.timed_automata.parallel
.. autoclass:: ddma.methods.timed_automata.TimedAutomaton
   :members: scale, largest, is_deterministic, explicit, run, possible, region_automaton, is_empty, hybrid
.. autoclass:: ddma.methods.timed_automata.TimedEdge
   :members: names, reads
.. autoclass:: ddma.methods.timed_automata.ClockConstraint
   :members: parse, evaluate, constants, rename, satisfiable
.. autoclass:: ddma.methods.timed_automata.RegionAutomaton
   :members: n_states, n_edges, time_successors, locate, lasso, is_empty, live, timed_run, letters, finite_transitions, progress_facts, untimed, as_abstraction
.. autoclass:: ddma.methods.timed_automata.TimedRun
.. autoclass:: ddma.methods.timed_automata.Region
   :members: is_open, point, describe
.. autofunction:: ddma.methods.timed_automata.region_of
.. autofunction:: ddma.methods.timed_automata.next_region
.. autofunction:: ddma.methods.timed_automata.clock_regions
.. autofunction:: ddma.methods.timed_automata.region_bound

Timed automata with zones (``ddma.methods.clock_zones``)
--------------------------------------------------------

Which locations of a timed automaton can be reached, with sets of clock readings (Behrmann, Bouyer,
Larsen and Pelánek 2006; R-0220); see :doc:`../methods/behrmann2006lower`.

.. automodule:: ddma.methods.clock_zones
   :no-members:

.. autofunction:: ddma.methods.clock_zones.reach
.. autoclass:: ddma.methods.clock_zones.ZoneReach
.. autoclass:: ddma.methods.clock_zones.ZoneGraph
   :members: n_states, n_edges, zone, reachable, find, run, letters, finite_transitions, as_abstraction
.. autoclass:: ddma.methods.clock_zones.ZoneRun
.. autoclass:: ddma.methods.clock_zones.ZoneMembership
   :members: contains
.. autofunction:: ddma.methods.clock_zones.with_invariants
.. autoclass:: ddma.methods.clock_zones.Zone
   :members: where, is_empty, contains, includes, describe
.. autofunction:: ddma.methods.clock_zones.extrapolate
.. autodata:: ddma.methods.clock_zones.EXTRAPOLATIONS
   :no-value:
.. autofunction:: ddma.methods.clock_zones.simulated
.. autofunction:: ddma.methods.clock_zones.clock_bounds
.. autoclass:: ddma.methods.clock_zones.ClockBounds
   :members: at

My goal, given the promises of others (``ddma.synthesis.players``)
------------------------------------------------------------------

.. automodule:: ddma.synthesis.players
   :no-members:

.. autofunction:: ddma.synthesis.players.win_with_promises
.. autoclass:: ddma.synthesis.players.PromisesAnswer
   :members: contains, goal_if_promised, can_keep, proven_cells, keepable_cells, blocked_cells, hollow_cells, can_always_keep, in_words

My goal, without ever blocking the others (``ddma.synthesis.without_blocking``)
-------------------------------------------------------------------------------

See :doc:`../methods/majumdar2019environmentally`.

.. automodule:: ddma.synthesis.without_blocking
   :no-members:

.. autofunction:: ddma.synthesis.without_blocking.win_without_blocking
.. autoclass:: ddma.synthesis.without_blocking.FriendlyController
   :members: start, contains, winning_cells, decide

The same for finite games:

.. automodule:: ddma.synthesis.friendly_games
   :no-members:

.. autofunction:: ddma.synthesis.friendly_games.solve_gr1
.. autoclass:: ddma.synthesis.friendly_games.GR1Solution
   :members: avoided, choose
.. autofunction:: ddma.synthesis.friendly_games.turn_based_game
.. autoclass:: ddma.synthesis.friendly_games.WitnessGame
   :members: witness_node, back, moves_into, witnesses_into

One goal about several parts, proven from their promises (``ddma.synthesis.joint_goals``)
-----------------------------------------------------------------------------------------

See :doc:`../guides/joint-goals` and R-0379.

.. automodule:: ddma.synthesis.joint_goals
   :no-members:

.. autofunction:: ddma.synthesis.joint_goals.check_joint_goal
.. autofunction:: ddma.synthesis.joint_goals.prove_joint_goal
.. autoclass:: ddma.synthesis.joint_goals.JointGoalAnswer
   :members: proven, in_words

Is there an accepting run? (``ddma.synthesis.emptiness``)
---------------------------------------------------------

.. automodule:: ddma.synthesis.emptiness
   :no-members:

.. autofunction:: ddma.synthesis.emptiness.accepting_lasso
.. autofunction:: ddma.synthesis.emptiness.accepting_states
.. autoclass:: ddma.synthesis.emptiness.Lasso
   :members: edges

Predictive control with slow and fast patterns (``ddma.methods.slow_fast_planning``)
------------------------------------------------------------------------------------

A rod with a reaction, limits on its temperature, and plans with a proof (Dubljevic et al. 2004;
R-0403); see :doc:`../methods/dubljevic2004predictive`.

.. automodule:: ddma.methods.slow_fast_planning
   :no-members:

.. autoclass:: ddma.methods.slow_fast_planning.ReactionRod
   :members: rates, shapes, growing, gain, fast_patterns, step, pattern_sizes, pattern_state, output_map, outputs, between
.. autoclass:: ddma.methods.slow_fast_planning.ReactionState
.. autoclass:: ddma.methods.slow_fast_planning.KeptPatterns
   :members: reduce
.. autofunction:: ddma.methods.slow_fast_planning.narrowed_limits
.. autofunction:: ddma.methods.slow_fast_planning.propose_inputs
.. autofunction:: ddma.methods.slow_fast_planning.settling_end
.. autoclass:: ddma.methods.slow_fast_planning.LimitPlanner

Reaction-diffusion equations (``ddma.methods.reaction_diffusion``)
------------------------------------------------------------------

Plans for equations such as heat along a rod, on a space grid (Le Coënt and Fribourg 2020; R-0165); see
:doc:`../methods/lecoent2020guaranteed`.

.. automodule:: ddma.methods.reaction_diffusion
   :no-members:

.. autofunction:: ddma.methods.reaction_diffusion.reaction_diffusion
.. autoclass:: ddma.methods.reaction_diffusion.DiffusionSystem
   :members: size, n_modes, domain, one_sided_lipschitz, lipschitz, speed, vector_field, system, max_step, euler, euler_error
.. autoclass:: ddma.methods.reaction_diffusion.Reaction
.. autofunction:: ddma.methods.reaction_diffusion.bistable_reaction
.. autoclass:: ddma.methods.reaction_diffusion.HorizonPlanner
   :members: spacing, rounding, euler_error, precision, points, nearest, successors, plan, symbolic_model
.. autoclass:: ddma.methods.reaction_diffusion.HorizonPlan
   :members: upper
.. autofunction:: ddma.methods.reaction_diffusion.certify_plan
.. autoclass:: ddma.methods.reaction_diffusion.PlanCertificate
   :members: upper, guarantee
.. autoclass:: ddma.methods.reaction_diffusion.SpaceReduction
   :members: residual, residual_bound, error_bound, vacuous, as_abstraction
.. autoclass:: ddma.methods.reaction_diffusion.ProjectionBall
   :members: contains, abstract_state, to_dict
.. autofunction:: ddma.methods.reaction_diffusion.pair_average
.. autofunction:: ddma.methods.reaction_diffusion.interpolation
.. autofunction:: ddma.methods.reaction_diffusion.source_euler_error
.. autofunction:: ddma.methods.reaction_diffusion.source_substep_limit

Polynomials with exact coefficients (``ddma.numerics.polynomials``)
-------------------------------------------------------------------

Ranges over boxes that hold for sure.

.. automodule:: ddma.numerics.polynomials
   :no-members:

.. autoclass:: ddma.numerics.polynomials.Polynomial
   :members: exact, degree, compose
.. autofunction:: ddma.numerics.polynomials.polynomial_variables
.. autofunction:: ddma.numerics.polynomials.as_polynomial
.. autofunction:: ddma.numerics.polynomials.polynomial_range
.. autofunction:: ddma.numerics.polynomials.round_down
.. autofunction:: ddma.numerics.polynomials.round_up

Many identical systems under counting constraints (``ddma.methods.counting_control``)
-------------------------------------------------------------------------------------

Plans for thousands of systems with a joint count, and proofs that none exists (Nilsson and Ozay
2020; R-0163); see :doc:`../methods/nilsson2020control`.

.. automodule:: ddma.methods.counting_control
   :no-members:

.. autofunction:: ddma.methods.counting_control.build_population_model
.. autofunction:: ddma.methods.counting_control.deviation_bound
.. autoclass:: ddma.methods.counting_control.PopulationModel
   :members: n_states, n_inputs, finite_transitions, index_of, counts, counting_set, relation, guarantee, as_abstraction
.. autoclass:: ddma.methods.counting_control.CountingConstraint
   :members: at_least
.. autoclass:: ddma.methods.counting_control.CountingProblem
   :members: n_classes, sizes, total, lost
.. autoclass:: ddma.methods.counting_control.Cycle
   :members: on, canonical
.. autofunction:: ddma.methods.counting_control.sample_cycles
.. autofunction:: ddma.methods.counting_control.simple_cycles
.. autofunction:: ddma.methods.counting_control.count_on_cycle
.. autofunction:: ddma.methods.counting_control.solve_counting
.. autoclass:: ddma.methods.counting_control.CountingResult
.. autoclass:: ddma.methods.counting_control.CountingPlan
   :members: horizon, pair_counts, counts, largest_suffix_counts, violations, inputs_at, schedules, input_at, guarantee
.. autofunction:: ddma.methods.counting_control.round_totals
.. autofunction:: ddma.methods.counting_control.round_assignment
.. autofunction:: ddma.methods.counting_control.rounding_excess
.. autofunction:: ddma.methods.counting_control.prove_no_plan
.. autoclass:: ddma.methods.counting_control.NoPlanProof
   :members: average, bound_for, check, reason
.. autofunction:: ddma.methods.counting_control.least_bound

Random systems that must stay safe at all times (``ddma.methods.switched_diffusion``)
--------------------------------------------------------------------------------------

Finite models that also count exits between the sampling instants (Laurenti et al. 2021; R-0143);
see :doc:`../methods/laurenti2021formal`.

.. automodule:: ddma.methods.switched_diffusion
   :no-members:

.. autoclass:: ddma.methods.switched_diffusion.SampledSwitchedDiffusion
   :members: n_modes, n_x, n_u, state, sample_step
.. autofunction:: ddma.methods.switched_diffusion.whitened_grids
.. autofunction:: ddma.methods.switched_diffusion.diffusion_abstraction
.. autofunction:: ddma.methods.switched_diffusion.all_time_safety
.. autoclass:: ddma.methods.switched_diffusion.AllTimeBounds
   :members: start, at
.. autoclass:: ddma.methods.switched_diffusion.DiffusionCells
   :members: abstract_state, unsafe, offsets, n_states

Random models with inputs from a continuous set (``ddma.methods.continuous_inputs``)
------------------------------------------------------------------------------------

Finite models whose bounds on the transition probabilities are functions of an input vector
(Delimpaltadakis et al. 2023; R-0136); see :doc:`../methods/delimpaltadakis2023interval`.

.. automodule:: ddma.methods.continuous_inputs
   :no-members:

.. autofunction:: ddma.methods.continuous_inputs.expected_reward
.. autofunction:: ddma.methods.continuous_inputs.safety_probability
.. autofunction:: ddma.methods.continuous_inputs.reach_avoid_probability
.. autoclass:: ddma.methods.continuous_inputs.ContinuousInputTransitions
   :members: n_states, input_set, best_input, highest_mean, input_mean
.. autoclass:: ddma.methods.continuous_inputs.ContinuousInputResult
.. autoclass:: ddma.methods.continuous_inputs.InputBounds
   :members: bounds, slopes
.. autoclass:: ddma.methods.continuous_inputs.QuadraticBounds
   :members: n_states, bounds, slopes, weighted
.. autofunction:: ddma.methods.continuous_inputs.vertex_model
.. autofunction:: ddma.methods.continuous_inputs.frozen_model
.. autoclass:: ddma.methods.continuous_inputs.MixedInputs
   :members: from_polytope, mean, support, extreme, confined
.. autofunction:: ddma.methods.continuous_inputs.mixture_bounds

Finite models around a learned controller (``ddma.methods.guided_abstraction``)
------------------------------------------------------------------------------------------------

Set-valued models of a random system on the cells and inputs near a trained controller, and the controller with the
largest guaranteed probability (Nazeri et al. 2026; R-0139); see :doc:`../methods/nazeri2026learning`.

.. automodule:: ddma.methods.guided_abstraction
   :no-members:

.. autofunction:: ddma.methods.guided_abstraction.guided_tube
.. autofunction:: ddma.methods.guided_abstraction.full_tube
.. autofunction:: ddma.methods.guided_abstraction.guided_abstraction
.. autofunction:: ddma.methods.guided_abstraction.guided_reach_avoid
.. autofunction:: ddma.methods.guided_abstraction.tube_masks
.. autofunction:: ddma.methods.guided_abstraction.visited_cells
.. autofunction:: ddma.methods.guided_abstraction.inflate_cells
.. autofunction:: ddma.methods.guided_abstraction.nearest_inputs
.. autoclass:: ddma.methods.guided_abstraction.Tube
   :members: n_cells, n_pairs, state_of, cell_boxes
.. autoclass:: ddma.methods.guided_abstraction.GuidedBounds
   :members: at
.. autoclass:: ddma.methods.guided_abstraction.BoxNoiseTransitions
   :members: remainder, mean, explicit
.. autoclass:: ddma.methods.guided_abstraction.TubeState
.. autoclass:: ddma.methods.guided_abstraction.TubeInputs

Training a controller by trial and error (``ddma.methods.policy_training``)
------------------------------------------------------------------------------------------------

Proximal policy optimisation in NumPy (Schulman et al. 2017), without any guarantee, as a guide for the module above.

.. automodule:: ddma.methods.policy_training
   :no-members:

.. autofunction:: ddma.methods.policy_training.train_policy
.. autoclass:: ddma.methods.policy_training.PolicyOptions
.. autoclass:: ddma.methods.policy_training.TrainedPolicy

Clusters of cells and pieces of the noise (``ddma.methods.polytopic_abstraction``)
----------------------------------------------------------------------------------

Finite models of nonlinear random systems with probability bounds for clusters of cells, from a known
noise law or from samples, and set-valued models (Gracia et al. 2025, 2026; R-0138); see
:doc:`../methods/gracia2025temporal`.

.. automodule:: ddma.methods.polytopic_abstraction
   :no-members:

.. autofunction:: ddma.methods.polytopic_abstraction.polytopic_abstraction
.. autofunction:: ddma.methods.polytopic_abstraction.set_valued_abstraction
.. autoclass:: ddma.methods.polytopic_abstraction.NoisePieces
   :members: from_law, from_samples
.. autoclass:: ddma.methods.polytopic_abstraction.ClusteredTransitions
   :members: table, mean, extreme, confined, support, embedded, listed, to_intervals,
             safety_probability, reach_avoid_probability

Data-driven reachability with matrix zonotopes (``ddma.methods.matrix_zonotope_reachability``)
-----------------------------------------------------------------------------------------------

Sets of models consistent with noisy data (matrix zonotopes, with kernel constraints and side
information) and reachable sets of linear systems from them (Alanwar et al. 2023; R-0088);
see :doc:`../methods/alanwar2023datadriven`.

.. automodule:: ddma.methods.matrix_zonotope_reachability
   :no-members:

.. autofunction:: ddma.methods.matrix_zonotope_reachability.data_columns
.. autofunction:: ddma.methods.matrix_zonotope_reachability.noise_zonotope
.. autofunction:: ddma.methods.matrix_zonotope_reachability.consistent_models
.. autofunction:: ddma.methods.matrix_zonotope_reachability.consistent_models_constrained
.. autofunction:: ddma.methods.matrix_zonotope_reachability.with_side_information
.. autofunction:: ddma.methods.matrix_zonotope_reachability.models_from_regressor
.. autofunction:: ddma.methods.matrix_zonotope_reachability.constrained_models_from_regressor
.. autofunction:: ddma.methods.matrix_zonotope_reachability.right_inverse
.. autofunction:: ddma.methods.matrix_zonotope_reachability.reach_step
.. autofunction:: ddma.methods.matrix_zonotope_reachability.reach_guarantee
.. autofunction:: ddma.methods.matrix_zonotope_reachability.reachable_sets
.. autoclass:: ddma.methods.matrix_zonotope_reachability.DataDrivenReach
   :members: steps, interval_hulls, output_bounds
.. autoclass:: ddma.methods.matrix_zonotope_reachability.MatrixZonotopeOracle
   :members:
.. autoclass:: ddma.methods.matrix_zonotope_reachability.ConstrainedMatrixZonotopeOracle
   :members:
.. automodule:: ddma.methods.matrix_zonotope_reachability_recipe
   :no-members:

Bisimulation functions from sampled data (``ddma.methods.sampled_bisimulation``)
--------------------------------------------------------------------------------

Symbolic models of deterministic systems with an alternating bisimulation function fitted on
samples of the step map (Lavaei and Frazzoli 2023; R-0091); see
:doc:`../methods/lavaei2023datadriven`.

.. automodule:: ddma.methods.sampled_bisimulation
   :no-members:

.. autofunction:: ddma.methods.sampled_bisimulation.build_sampled_model
.. autoclass:: ddma.methods.sampled_bisimulation.SampledSymbolicModel
   :members: rho, eps, n_states, n_inputs, n_simulations, value, finite_transitions, relation,
             as_abstraction, guarantee
.. autofunction:: ddma.methods.sampled_bisimulation.safety_controller
.. autoclass:: ddma.methods.sampled_bisimulation.SampledSafetyController
   :members: contains, safe_inputs, safe_input, n_winning, guarantee
.. autofunction:: ddma.methods.sampled_bisimulation.violation_level
.. autofunction:: ddma.methods.sampled_bisimulation.corner_ball_probability
.. autofunction:: ddma.methods.sampled_bisimulation.iid_radius
.. autofunction:: ddma.methods.sampled_bisimulation.covering_radius
.. autofunction:: ddma.methods.sampled_bisimulation.source_sample_size
.. autofunction:: ddma.methods.sampled_bisimulation.source_lipschitz_linear
.. autofunction:: ddma.methods.sampled_bisimulation.source_lipschitz_nonlinear
.. autofunction:: ddma.methods.sampled_bisimulation.source_program
.. autoclass:: ddma.methods.sampled_bisimulation.SourceProgram
.. autofunction:: ddma.methods.sampled_bisimulation.check_source_certificate
.. automodule:: ddma.methods.sampled_bisimulation_recipe
   :no-members:

Markov chains with memory from output signals (``ddma.methods.memory_markov``)
------------------------------------------------------------------------------

Markov chains on the last outputs, counted from observed signals (Banse, Romao, Abate and
Jungers 2023; R-0106); see :doc:`../methods/banse2023datadriven`.

.. automodule:: ddma.methods.memory_markov
   :no-members:

.. autofunction:: ddma.methods.memory_markov.memory_markov_model
.. autoclass:: ddma.methods.memory_markov.MemoryMarkovModel
   :members: from_words, length, n_states, dead_ends, edges, edge_words, state_of,
             word_probability, always_probability, system
.. autofunction:: ddma.methods.memory_markov.behaviour_distance
.. autoclass:: ddma.methods.memory_markov.BehaviourDistance
   :members: value
.. autofunction:: ddma.methods.memory_markov.choose_memory
.. autoclass:: ddma.methods.memory_markov.MemorySearch
   :members: horizon

Certified neural approximations (``ddma.methods.neural_abstraction``)
----------------------------------------------------------------------

A ReLU network in place of a known map or vector field, with its largest error proven by box
splitting (Mathiesen et al. 2025; R-0098); see :doc:`../methods/mathiesen2025certified`.

.. automodule:: ddma.methods.neural_abstraction
   :no-members:

.. autofunction:: ddma.methods.neural_abstraction.certify_error
.. autoclass:: ddma.methods.neural_abstraction.ErrorCertificate
   :members: holds, fraction, guarantee
.. autoclass:: ddma.methods.neural_abstraction.NeuralAbstraction
   :members:
.. autoclass:: ddma.methods.neural_abstraction.TaylorBounds
   :members:
.. autoclass:: ddma.methods.neural_abstraction.JacobianMeanValueBounds
   :members:
.. automodule:: ddma.methods.neural_abstraction_recipe
   :no-members:

Integer programs (``ddma.methods.integer_program``)
---------------------------------------------------

Programs on integers that a solver can reason about, and that also run on numbers.

.. automodule:: ddma.methods.integer_program
   :no-members:

.. autoclass:: ddma.methods.integer_program.IntegerProgram
   :members: dim, deterministic, successors, step, run, observation, in_domain, is_initial, terms, check_domain, compare_readings
.. autofunction:: ddma.methods.integer_program.ite
.. autofunction:: ddma.methods.integer_program.both
.. autofunction:: ddma.methods.integer_program.either
.. autofunction:: ddma.methods.integer_program.negate
.. autoexception:: ddma.methods.integer_program.SolverUndecided

Finite bisimulations learned from states (``ddma.methods.bisimulation_learning``)
---------------------------------------------------------------------------------

Finite bisimulations of integer programs, found from sampled states and proven by the solver Z3
(Abate et al. 2024; R-0117); see :doc:`../methods/abate2024bisimulation`.

.. automodule:: ddma.methods.bisimulation_learning
   :no-members:

.. autofunction:: ddma.methods.bisimulation_learning.learn_bisimulation
.. autoclass:: ddma.methods.bisimulation_learning.LearnedBisimulation
   :members: n_classes, class_of, rank, region, check, verify, guarantee, finite_transitions, describe
.. autoclass:: ddma.methods.bisimulation_learning.ObservationTree
   :members: leaf
.. autoclass:: ddma.methods.bisimulation_learning.LTLVerdict
.. autoclass:: ddma.methods.bisimulation_learning.StutterBisimulation
   :members: to_dict
.. autoexception:: ddma.methods.bisimulation_learning.LearningFailed

Bisimulations of programs with choices (``ddma.methods.branching_bisimulation``)
--------------------------------------------------------------------------------

The same for programs with several possible next states, with CTL* formulas (Abate et al. 2025;
R-0122); see :doc:`../methods/abate2025branching`.

.. automodule:: ddma.methods.branching_bisimulation
   :no-members:

.. autofunction:: ddma.methods.branching_bisimulation.learn_branching_bisimulation
.. autoclass:: ddma.methods.branching_bisimulation.BranchingBisimulation
   :members: n_classes, class_of, rank, region, check, verify, check_pairs, guarantee, finite_transitions, describe
.. autoclass:: ddma.methods.branching_bisimulation.CTLStarVerdict

Finite models with an error bound per state (``ddma.methods.multiresolution_bisimulation``)
-------------------------------------------------------------------------------------------

Multi-resolution bisimulations of systems without inputs (Coppola et al. 2025; R-0152); see
:doc:`../methods/coppola2025existence`.

.. automodule:: ddma.methods.multiresolution_bisimulation
   :no-members:

.. autofunction:: ddma.methods.multiresolution_bisimulation.multiresolution_bisimulation
.. autoclass:: ddma.methods.multiresolution_bisimulation.MultiresolutionBisimulation
   :members: n_states, points, two_sided, run, verify, avoids, finite_transitions, relation, guarantee, as_abstraction, describe
.. autoclass:: ddma.methods.multiresolution_bisimulation.Mesh
   :members: voronoi, n_cells, halfspaces, vertices, index_of, first, split
.. autoclass:: ddma.methods.multiresolution_bisimulation.ScaledCells
   :members: related, contains
.. autoclass:: ddma.methods.multiresolution_bisimulation.LocalDistance
   :members: matches
.. autoclass:: ddma.methods.multiresolution_bisimulation.LeastScales
   :members: ok
.. autofunction:: ddma.methods.multiresolution_bisimulation.cluster_points
.. autofunction:: ddma.methods.multiresolution_bisimulation.least_scales
.. autofunction:: ddma.methods.multiresolution_bisimulation.piecewise
.. autoexception:: ddma.methods.multiresolution_bisimulation.MeshTooCoarse

Linear pieces of a network (``ddma.methods.neural_regions``)
------------------------------------------------------------

ReLU networks as piecewise affine systems with an error per piece (Abate et al. 2022; R-0112); see
:doc:`../methods/abate2022neural`. Networks with a step as last hidden layer have constant pieces; see
:doc:`../methods/edwards2023tradeoff`.

.. automodule:: ddma.methods.neural_regions
   :no-members:

.. autofunction:: ddma.methods.neural_regions.linear_regions
.. autofunction:: ddma.methods.neural_regions.mesh_regions
.. autofunction:: ddma.methods.neural_regions.grid_regions
.. autofunction:: ddma.methods.neural_regions.certify_region_errors
.. autoclass:: ddma.methods.neural_regions.LinearRegion
.. autoclass:: ddma.methods.neural_regions.RegionErrors
   :members: holds, largest
.. autoclass:: ddma.methods.neural_regions.PiecewiseAffineAbstraction
   :members:
.. autofunction:: ddma.methods.neural_regions.write_spaceex
.. autofunction:: ddma.methods.neural_regions.read_spaceex
.. automodule:: ddma.methods.neural_regions_recipe
   :no-members:

Neural simulation relations (``ddma.methods.neural_simulation``)
----------------------------------------------------------------

Two networks that relate two given systems, with a proof (Nadali et al. 2024; R-0114); see
:doc:`../methods/nadali2024transfer`.

.. automodule:: ddma.methods.neural_simulation
   :no-members:

.. autoclass:: ddma.methods.neural_simulation.SystemPair
   :members:
.. autoclass:: ddma.methods.neural_simulation.InterfaceNetwork
   :members:
.. autoclass:: ddma.methods.neural_simulation.NeuralRelation
   :members:
.. autofunction:: ddma.methods.neural_simulation.learn_relation
.. autofunction:: ddma.methods.neural_simulation.fit_relation
.. autofunction:: ddma.methods.neural_simulation.certify_relation
.. autoclass:: ddma.methods.neural_simulation.RelationCertificate
   :members: holds, assumptions
.. autofunction:: ddma.methods.neural_simulation.certify_starts
.. autofunction:: ddma.methods.neural_simulation.check_on_samples
.. autoclass:: ddma.methods.neural_simulation.SampleCheck
   :members: holds, assumptions
.. autoclass:: ddma.methods.neural_simulation.TransferLipschitz
   :members:
.. autofunction:: ddma.methods.neural_simulation.validity_conditions
.. autofunction:: ddma.methods.neural_simulation.box_cover
.. autofunction:: ddma.methods.neural_simulation.cover_size
.. autofunction:: ddma.methods.neural_simulation.transfer
.. autofunction:: ddma.methods.neural_simulation.as_abstraction

Training small networks (``ddma.methods.network_training``)
-----------------------------------------------------------

.. automodule:: ddma.methods.network_training
   :no-members:

.. autofunction:: ddma.methods.network_training.random_network
.. autofunction:: ddma.methods.network_training.forward
.. autofunction:: ddma.methods.network_training.backward
.. autofunction:: ddma.methods.network_training.difference_gradient
.. autoclass:: ddma.methods.network_training.Adam
   :members:
.. autofunction:: ddma.methods.network_training.train_networks

Transition systems of networks (``ddma.methods.network_transitions``)
---------------------------------------------------------------------

Cells where the data are, proven edges between them and proofs that a set of cells is left (Yang et
al. 2024; R-0118); see :doc:`../methods/yang2024transition`.

.. automodule:: ddma.methods.network_transitions
   :no-members:

.. autofunction:: ddma.methods.network_transitions.entropy_partition
.. autoclass:: ddma.methods.network_transitions.EntropyPartition
   :members:
.. autofunction:: ddma.methods.network_transitions.cell_transitions
.. autoclass:: ddma.methods.network_transitions.CellTransitions
   :members:
.. autofunction:: ddma.methods.network_transitions.leaving_proof
.. autofunction:: ddma.methods.network_transitions.leaving_sets
.. autoclass:: ddma.methods.network_transitions.LeavingProof
   :members:
.. autoclass:: ddma.methods.network_transitions.SafeCells
   :members:
.. automodule:: ddma.methods.network_transitions_recipe
   :no-members:

Abstractions on a latent space (``ddma.methods.latent_abstraction``)
--------------------------------------------------------------------

Cells of the latent space of an encoder, sound through a cover of the state set (Reed et al. 2025;
R-0120); see :doc:`../methods/reed2025verification`.

.. automodule:: ddma.methods.latent_abstraction
   :no-members:

.. autofunction:: ddma.methods.latent_abstraction.latent_abstraction
.. autofunction:: ddma.methods.latent_abstraction.inclusion_transitions
.. autofunction:: ddma.methods.latent_abstraction.encoder_image
.. autofunction:: ddma.methods.latent_abstraction.cover_grid
.. autoclass:: ddma.methods.latent_abstraction.LatentAbstraction
   :members:
.. autoclass:: ddma.methods.latent_abstraction.LatentController
   :members:
.. autoclass:: ddma.methods.latent_abstraction.LatentCells
   :members:
.. automodule:: ddma.methods.latent_abstraction_recipe
   :no-members:

Convex encoders (``ddma.methods.latent_encoder``)
-------------------------------------------------

.. automodule:: ddma.methods.latent_encoder
   :no-members:

.. autofunction:: ddma.methods.latent_encoder.fit_encoder
.. autofunction:: ddma.methods.latent_encoder.random_skip_network
.. autoclass:: ddma.methods.latent_encoder.SkipNetwork
   :members:
.. autoclass:: ddma.methods.latent_encoder.EncoderFit

Examples with a latent space (``ddma.benchmarks.latent_examples``)
------------------------------------------------------------------

.. automodule:: ddma.benchmarks.latent_examples
   :members:

Sets over a time horizon from affine bounds (``ddma.methods.inclusion_tube``)
-----------------------------------------------------------------------------

.. automodule:: ddma.methods.inclusion_tube
   :no-members:

.. autofunction:: ddma.methods.inclusion_tube.inclusion_tube
.. autoclass:: ddma.methods.inclusion_tube.InclusionTube
   :members: hull, misses
.. autoexception:: ddma.methods.inclusion_tube.TubeFailure

Regression with bounds that hold for sure (``ddma.numerics.rkhs_regression``)
-----------------------------------------------------------------------------

.. automodule:: ddma.numerics.rkhs_regression
   :no-members:

.. autoclass:: ddma.numerics.rkhs_regression.NoisyGaussianProcess
   :members:
.. autoclass:: ddma.numerics.rkhs_regression.RadialKernel
   :members:
.. autofunction:: ddma.numerics.rkhs_regression.rkhs_norm_lower_bound
.. autofunction:: ddma.numerics.rkhs_regression.polynomial_rkhs_norm

Abstractions from Gaussian processes (``ddma.methods.gp_abstraction``)
----------------------------------------------------------------------

.. automodule:: ddma.methods.gp_abstraction
   :no-members:

.. autoclass:: ddma.methods.gp_abstraction.GPOracle
   :members:
.. autoclass:: ddma.methods.gp_abstraction.Residual
.. autoclass:: ddma.methods.gp_abstraction.AffineImage
.. autofunction:: ddma.methods.gp_abstraction.gp_safety
.. autofunction:: ddma.methods.gp_abstraction.safe_exploration
.. autoclass:: ddma.methods.gp_abstraction.Exploration
   :members:
.. autoclass:: ddma.methods.gp_abstraction.ExplorationRound
   :members:
.. autofunction:: ddma.methods.gp_abstraction.definition5_box
.. autofunction:: ddma.methods.gp_abstraction.definition5_margin

.. automodule:: ddma.methods.gp_abstraction_recipe
   :no-members:

Regression with a confidence (``ddma.numerics.gp_confidence``)
--------------------------------------------------------------

.. automodule:: ddma.numerics.gp_confidence
   :no-members:

.. autoclass:: ddma.numerics.gp_confidence.ConfidentGaussianProcess
   :members:
.. autofunction:: ddma.numerics.gp_confidence.rkhs_approximation

Verification of learned systems (``ddma.methods.gp_verification``)
------------------------------------------------------------------

.. automodule:: ddma.methods.gp_verification
   :no-members:

.. autoclass:: ddma.methods.gp_verification.LearnedMap
   :members:
.. autofunction:: ddma.methods.gp_verification.learned_transitions
.. autoclass:: ddma.methods.gp_verification.LearnedTransitions
   :members: outside, model, mask, check
.. autofunction:: ddma.methods.gp_verification.confidence_levels
.. autofunction:: ddma.methods.gp_verification.printed_model

.. automodule:: ddma.methods.gp_verification_recipe
   :no-members:

Networks with certified bounds (``ddma.methods.neural_network``)
----------------------------------------------------------------------

.. automodule:: ddma.methods.neural_network
   :no-members:

.. autoclass:: ddma.methods.neural_network.NeuralNetwork
   :members:
.. autoclass:: ddma.methods.neural_network.LinearBounds
   :members:
.. autofunction:: ddma.methods.neural_network.fit_network
.. autofunction:: ddma.methods.neural_network.fit_step_network

Data-driven reachability from noisy measurements (``ddma.methods.matrix_zonotope_measurement_noise``)
-----------------------------------------------------------------------------------------------------

The same with states measured through noise (Alanwar et al. 2023, Props. 3-4, Alg. 4; R-0093);
see :doc:`../methods/alanwar2023datadriven`.

.. automodule:: ddma.methods.matrix_zonotope_measurement_noise
   :no-members:

.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.measured_columns
.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.measurement_error_zonotope
.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.consistent_models_measured
.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.consistent_models_measured_constrained
.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.practical_model
.. autofunction:: ddma.methods.matrix_zonotope_measurement_noise.practical_reachable_sets
.. autoclass:: ddma.methods.matrix_zonotope_measurement_noise.PracticalModel
   :members: step

Polynomial systems with matrix zonotopes (``ddma.methods.matrix_zonotope_nonlinear``)
----------------------------------------------------------------------------------------

Sets of polynomial coefficients consistent with noisy data and reachable sets from them
(Alanwar et al. 2023, Sec. V-A; R-0092); see :doc:`../methods/alanwar2023datadriven`.

.. automodule:: ddma.methods.matrix_zonotope_nonlinear
   :no-members:

.. autoclass:: ddma.methods.matrix_zonotope_nonlinear.MonomialBasis
   :members: up_to_degree, n_z, n_u, degree, names, evaluate, interval, derivative_interval
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.consistent_coefficients
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.consistent_coefficients_constrained
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.contains_coefficients
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.polynomial_reach_step
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.polynomial_guarantee
.. autofunction:: ddma.methods.matrix_zonotope_nonlinear.polynomial_reachable_sets
.. autoclass:: ddma.methods.matrix_zonotope_nonlinear.PolynomialOracle
   :members:
.. automodule:: ddma.methods.matrix_zonotope_nonlinear_recipe
   :no-members:

Lipschitz systems with a local affine model (``ddma.methods.matrix_zonotope_lipschitz``)
----------------------------------------------------------------------------------------

Reachable sets of unknown Lipschitz systems from noisy data (Alanwar et al. 2023, Sec. V-B, with
the margin of Alg. 6 corrected; R-0099); see :doc:`../methods/alanwar2023datadriven`.

.. automodule:: ddma.methods.matrix_zonotope_lipschitz
   :no-members:

.. autofunction:: ddma.methods.matrix_zonotope_lipschitz.lipschitz_reachable_sets
.. autofunction:: ddma.methods.matrix_zonotope_lipschitz.covering_radius
.. autofunction:: ddma.methods.matrix_zonotope_lipschitz.nearest_neighbour_radius
.. autofunction:: ddma.methods.matrix_zonotope_lipschitz.local_affine_model
.. autofunction:: ddma.methods.matrix_zonotope_lipschitz.residual_zonotope

Finite bisimulations of controllable linear systems (``ddma.methods.linear_bisimulation``)
------------------------------------------------------------------------------------------

Finite bisimulation quotients of controllable discrete-time linear systems on sets adapted to
the system, and LTL control through them (Tabuada and Pappas 2006; Tabuada 2009, Sec. 8.3;
R-0085); see :doc:`../methods/tabuada2006linear`.

.. automodule:: ddma.methods.linear_bisimulation
   :no-members:

.. autoclass:: ddma.methods.linear_bisimulation.Interval
   :members: gt, ge, lt, le, eq, open, closed, endpoints, contains
.. autoclass:: ddma.methods.linear_bisimulation.AdaptedBox
.. autoclass:: ddma.methods.linear_bisimulation.AdaptedSet
   :members: box, coordinates, contains_flat
.. autodata:: ddma.methods.linear_bisimulation.REST
.. autofunction:: ddma.methods.linear_bisimulation.adapted_vectors
.. autoclass:: ddma.methods.linear_bisimulation.FlatCoordinates
   :members: n_x, n_u, chi
.. autofunction:: ddma.methods.linear_bisimulation.bisimulation_quotient
.. autoclass:: ddma.methods.linear_bisimulation.BisimulationQuotient
   :members: n_classes, n_grid_cells, n_transitions, grid_cell, class_of, observation_of,
             representatives, describe_class, classes_in, pre_cells, finite_transitions,
             labels, region, input_boxes, pick_input, step, guarantee, relation,
             as_abstraction
.. autoclass:: ddma.methods.linear_bisimulation.ClassMembership
   :members: abstract_state, contains, to_dict
.. autoclass:: ddma.methods.linear_bisimulation.ClassInputs
   :members: concrete_inputs, to_dict
.. autofunction:: ddma.methods.linear_bisimulation.synthesize
.. autoclass:: ddma.methods.linear_bisimulation.QuotientController
   :members: winning, contains, start, input, simulate, guarantee

Bisimulation of continuous-time linear systems (``ddma.methods.subspace_bisimulation``)
------------------------------------------------------------------------------------------

Bisimulation and simulation relations between continuous-time linear systems with
disturbances, given as linear subspaces: check, largest relation, bisimilarity, abstraction
on :math:`z = Hx`, reduction by bisimulation (van der Schaft 2004; R-0086); see
:doc:`../methods/vanderschaft2004equivalence`. The same functions take
descriptor (DAE) systems, :class:`ddma.core.LinearDescriptorSystem` (Megawati and van der
Schaft 2018; R-0087); see :doc:`../methods/megawati2018bisimulation`.

.. automodule:: ddma.methods.subspace_bisimulation
   :no-members:

.. autofunction:: ddma.methods.subspace_bisimulation.unconstrained_system
.. autofunction:: ddma.methods.subspace_bisimulation.unconstrained_descriptor_system
.. autoclass:: ddma.methods.subspace_bisimulation.SubspaceRelation
   :members: from_spanning, graph, dim, left_dim, right_dim, total_left, total_right, contains, includes, inverse, to_dict
.. autoclass:: ddma.methods.subspace_bisimulation.RelationCheck
   :members: holds, failed
.. autoclass:: ddma.methods.subspace_bisimulation.LinearRelationHolds
.. autofunction:: ddma.methods.subspace_bisimulation.check_relation
.. autofunction:: ddma.methods.subspace_bisimulation.maximal_bisimulation
.. autofunction:: ddma.methods.subspace_bisimulation.maximal_simulation
.. autofunction:: ddma.methods.subspace_bisimulation.bisimilar
.. autofunction:: ddma.methods.subspace_bisimulation.simulated_by
.. autofunction:: ddma.methods.subspace_bisimulation.relation_guarantee
.. autoclass:: ddma.methods.subspace_bisimulation.ProjectedAbstraction
.. autofunction:: ddma.methods.subspace_bisimulation.projected_abstraction
.. autoclass:: ddma.methods.subspace_bisimulation.BisimulationReduction
.. autofunction:: ddma.methods.subspace_bisimulation.bisimulation_reduction

Symbolic models of incrementally stable systems (``ddma.methods.incremental_stability``)
----------------------------------------------------------------------------------------

Lattice symbolic models approximately (bi)similar to incrementally stable nonlinear systems,
with quadratic incremental Lyapunov functions from Jacobian bounds (Pola, Girard and Tabuada
2008; Tabuada 2009 Thm. 11.26; R-0042); see :doc:`../methods/pola2008approximately`.

.. automodule:: ddma.methods.incremental_stability
   :no-members:

.. autofunction:: ddma.methods.incremental_stability.incremental_certificate
.. autofunction:: ddma.methods.incremental_stability.interval_vertices
.. autofunction:: ddma.methods.incremental_stability.build_symbolic_model
.. autofunction:: ddma.methods.incremental_stability.safety_controller
.. autoclass:: ddma.methods.incremental_stability.IncrementalCertificate
   :members: alpha_lo, alpha_hi, gamma, norm, step_factor, input_term, max_eta, min_epsilon
.. autoclass:: ddma.methods.incremental_stability.SymbolicModel
   :members: n_states, n_inputs, index_of, relation, guarantee, is_published
.. autoclass:: ddma.methods.incremental_stability.SafetyController
   :members: contains, safe_input, n_winning, guarantee

Symbolic models of stable linear systems with disturbances (``ddma.methods.linear_symbolic``)
---------------------------------------------------------------------------------------------

Lattice symbolic models with control and disturbance labels, alternatingly approximately
bisimilar to stable linear systems (Pola and Tabuada 2009 Thm. 5.2; R-0043); see
:doc:`../methods/pola2009symbolic`.

.. automodule:: ddma.methods.linear_symbolic
   :no-members:

.. autofunction:: ddma.methods.linear_symbolic.build_linear_symbolic_model
.. autofunction:: ddma.methods.linear_symbolic.linear_safety_controller
.. autofunction:: ddma.methods.linear_symbolic.one_step_controller
.. autofunction:: ddma.methods.linear_symbolic.disturbance_box
.. autofunction:: ddma.methods.linear_symbolic.contraction_factor
.. autofunction:: ddma.methods.linear_symbolic.perron_scale
.. autoclass:: ddma.methods.linear_symbolic.LinearSymbolicModel
   :members: n_states, n_controls, n_disturbances, to_z, flat, successors, relation, guarantee, is_published
.. autoclass:: ddma.methods.linear_symbolic.LinearSafetyController
   :members: contains, input_sequence, safe_input, n_winning, guarantee

Ellipsoids that are never left (``ddma.methods.invariant_ellipsoids``)
----------------------------------------------------------------------

Quadratic certificates and linear feedbacks for linear systems, found with Riccati equations or
matrix inequalities and proven in exact arithmetic (Dogadin et al. 2024; R-0307, R-0308); see
:doc:`../methods/dogadin2024optimal`.

.. automodule:: ddma.methods.invariant_ellipsoids
   :no-members:

.. autofunction:: ddma.methods.invariant_ellipsoids.settling_certificate
.. autofunction:: ddma.methods.invariant_ellipsoids.smallest_ellipsoid
.. autofunction:: ddma.methods.invariant_ellipsoids.largest_ellipsoid
.. autofunction:: ddma.methods.invariant_ellipsoids.tracking_certificate
.. autofunction:: ddma.methods.invariant_ellipsoids.output_feedback
.. autoclass:: ddma.methods.invariant_ellipsoids.EllipsoidCertificate
   :members: ellipsoid, level, contains, safe_input, to_dict
.. autoclass:: ddma.methods.invariant_ellipsoids.OutputFeedback

One certificate per part of a network (``ddma.methods.network_certificates``)
------------------------------------------------------------------------------

Each part is proven alone against what its neighbours promise (R-0331); see
:doc:`../methods/jagtap2020compositional`.

.. automodule:: ddma.methods.network_certificates
   :no-members:

.. autofunction:: ddma.methods.network_certificates.certify_network
.. autofunction:: ddma.methods.network_certificates.find_certificates
.. autoclass:: ddma.methods.network_certificates.PartFunction
.. autoclass:: ddma.methods.network_certificates.NetworkCertificate
   :members: contains, control, safe_input, log_volume, to_dict
.. autoclass:: ddma.methods.network_certificates.LevelSet
   :members: contains, box_hull, sample, to_dict
.. autoclass:: ddma.methods.network_certificates.CertifiedPart
   :members: make, certify_contract

Barrier functions with one value per cell (``ddma.methods.piecewise_barriers``)
--------------------------------------------------------------------------------

Random systems: a function with one value per cell of a grid bounds the chance of becoming unsafe
(Mazouz et al. 2026; R-0334); see :doc:`../methods/mazouz2026piecewise`.

.. automodule:: ddma.methods.piecewise_barriers
   :no-members:

.. autofunction:: ddma.methods.piecewise_barriers.find_barrier
.. autofunction:: ddma.methods.piecewise_barriers.check_barrier
.. autoclass:: ddma.methods.piecewise_barriers.PiecewiseBarrier
   :members: probability, safety, to_dict

Neural networks as certificate functions (``ddma.methods.neural_certificates``)
--------------------------------------------------------------------------------

A search by training and a proof that does not trust it (R-0337); see
:doc:`../methods/wooding2026kinductive`.

.. automodule:: ddma.methods.neural_certificates
   :no-members:

.. autofunction:: ddma.methods.neural_certificates.find_barrier
.. autofunction:: ddma.methods.neural_certificates.find_safe_set
.. autofunction:: ddma.methods.neural_certificates.check_k_inductive
.. autoclass:: ddma.methods.neural_certificates.KInductiveCertificate
   :members: level, safety, to_dict
.. autoclass:: ddma.methods.neural_certificates.CertificateNetwork
   :members: n_parameters, shifted, to_dict, from_dict
.. autoclass:: ddma.methods.neural_certificates.ClippedFeedback
   :members: to_dict
.. autofunction:: ddma.methods.neural_certificates.linear_feedback
.. autofunction:: ddma.methods.neural_certificates.best_feedback
.. autofunction:: ddma.methods.neural_certificates.system_from_run
.. autoclass:: ddma.methods.neural_certificates.SystemFromRun
   :members: guarantee

Predictive control with boxes (``ddma.methods.monotone_mpc``)
----------------------------------------------------------------

Plans for monotone and mixed-monotone systems without a grid (Heinlein, Subramanian and Lucia 2025;
R-0394); see :doc:`../methods/heinlein2025robust`. Needs CasADi (``pip install "ddma[mpc]"``).

.. automodule:: ddma.methods.monotone_mpc
   :no-members:

.. autoclass:: ddma.methods.monotone_mpc.BoxPlanner
   :members: kept_box, bounds, reset
.. autoclass:: ddma.methods.monotone_mpc.BoxCuts
   :members: pieces, size, axes, even
.. autofunction:: ddma.methods.monotone_mpc.decomposition_from_slopes

Polynomial certificates (``ddma.methods.polynomial_certificates``)
-------------------------------------------------------------------

Polynomial systems from noisy data, barrier functions and controllers, proven by sums of squares in
exact arithmetic (Samari et al. 2024, Oumer et al. 2025; R-0314 to R-0316); see
:doc:`../methods/samari2024trajectory`.

.. automodule:: ddma.methods.polynomial_certificates
   :no-members:

.. autofunction:: ddma.methods.polynomial_certificates.model_from_data
.. autofunction:: ddma.methods.polynomial_certificates.model_from_intervals
.. autofunction:: ddma.methods.polynomial_certificates.find_barrier
.. autofunction:: ddma.methods.polynomial_certificates.find_controller
.. autoclass:: ddma.methods.polynomial_certificates.PolynomialModel
   :members: guarantee

Certificates from sampled steps (``ddma.methods.sampled_certificates``)
-----------------------------------------------------------------------

Barrier functions, levels and controllers for a system known only from single steps and slope limits
(Bobiti and Lazar 2016, Aminzadeh et al. 2024; R-0319); see :doc:`../methods/bobiti2016sampling`.

.. automodule:: ddma.methods.sampled_certificates
   :no-members:

.. autofunction:: ddma.methods.sampled_certificates.find_barrier
.. autofunction:: ddma.methods.sampled_certificates.largest_level
.. autofunction:: ddma.methods.sampled_certificates.find_controller
.. autofunction:: ddma.methods.sampled_certificates.recording

Certificates from whole recorded runs (``ddma.methods.run_certificates``)
-------------------------------------------------------------------------

A function that explains why recorded runs are good, and the chance that it explains one new run
(Rickard, Abate and Margellos 2026; R-0322), always beside the plain count of good runs; see
:doc:`../methods/rickard2026datadriven`.

.. automodule:: ddma.methods.run_certificates
   :no-members:

.. autofunction:: ddma.methods.run_certificates.find_run_certificate
.. autofunction:: ddma.methods.run_certificates.train_run_certificate
.. autofunction:: ddma.methods.run_certificates.check_run_certificate
.. autofunction:: ddma.methods.run_certificates.least_value
.. autoclass:: ddma.methods.run_certificates.RunCertificate
   :members: of, excess, explains
.. autoclass:: ddma.methods.run_certificates.FoundRunCertificate
   :members: guarantee

Sets that random steps seldom leave (``ddma.methods.noise_certificates``)
-------------------------------------------------------------------------

A set that is safe for k steps with a stated probability, when the equation is known and the noise
only from samples (Wu et al. 2026; R-0325); see :doc:`../methods/wu2026pac`.

.. automodule:: ddma.methods.noise_certificates
   :no-members:

.. autofunction:: ddma.methods.noise_certificates.find_safe_set
.. autofunction:: ddma.methods.noise_certificates.find_barrier
.. autoclass:: ddma.methods.noise_certificates.NoiseBarrier
.. autofunction:: ddma.methods.noise_certificates.scenario_steps_bound

Lyapunov functions: from where do runs settle? (``ddma.methods.lyapunov_functions``)
------------------------------------------------------------------------------------

Quadratic functions near an equilibrium and functions on a mesh farther away (Giesl and Hafstein
2014, Li, Hafstein and Kellett 2015, Serry et al. 2025; R-0328); see
:doc:`../methods/giesl2014computation`.

.. automodule:: ddma.methods.lyapunov_functions
   :no-members:

.. autofunction:: ddma.methods.lyapunov_functions.find_lyapunov
.. autofunction:: ddma.methods.lyapunov_functions.settling_region
.. autoclass:: ddma.methods.lyapunov_functions.SettlingRegion
   :members: contains
.. autoclass:: ddma.methods.lyapunov_functions.MeshFunction
   :members: over, with_values, box, points, weights, bounds
.. autofunction:: ddma.methods.lyapunov_functions.run_values
.. autofunction:: ddma.methods.lyapunov_functions.linear_program_function

Symbolic models of incrementally stable switched systems (``ddma.methods.switched_symbolic``)
---------------------------------------------------------------------------------------------

Lattice symbolic models approximately bisimilar to incrementally stable switched systems,
with a common incremental Lyapunov function or one per mode with a dwell time (Girard, Pola
and Tabuada 2010 Thm. 4.1, 4.2; R-0044); see :doc:`../methods/girard2010approximately`.

.. automodule:: ddma.methods.switched_symbolic
   :no-members:

.. autofunction:: ddma.methods.switched_symbolic.switched_certificate
.. autofunction:: ddma.methods.switched_symbolic.affine_flow
.. autofunction:: ddma.methods.switched_symbolic.build_switched_model
.. autofunction:: ddma.methods.switched_symbolic.switched_safety_controller
.. autofunction:: ddma.methods.switched_symbolic.switched_reach_controller
.. autoclass:: ddma.methods.switched_symbolic.CommonReachController
   :members:
.. autoclass:: ddma.methods.switched_symbolic.DwellReachController
   :members:
.. autoclass:: ddma.methods.switched_symbolic.SwitchedCertificate
   :members: n_modes, common, rate, alpha_lo, alpha_hi, gamma, mu, norm, step_factor, min_dwell, max_eta, min_epsilon, levels, incremental
.. autoclass:: ddma.methods.switched_symbolic.SwitchedSymbolicModel
   :members: n_states, n_points, n_modes, records_mode, index_of, levels, relation, guarantee, is_published
.. autoclass:: ddma.methods.switched_symbolic.CommonSafetyController
   :members: contains, witness, safe_input, lazy_mode, n_winning, guarantee
.. autoclass:: ddma.methods.switched_symbolic.DwellSafetyController
   :members: contains, witness, next_mode, n_winning, guarantee

Switches that come late (``ddma.methods.late_switches``)
--------------------------------------------------------

Error bounds and lattice models for switched systems whose switches come up to a known time late
(Kido, Sedwards and Hasuo 2018; Kader, Girard and Saoud 2018, Thm. 2; R-0292); see
:doc:`../methods/kido2018bounding`.

.. automodule:: ddma.methods.late_switches
   :no-members:

.. autofunction:: ddma.methods.late_switches.late_switch_error
.. autofunction:: ddma.methods.late_switches.mode_gap
.. autofunction:: ddma.methods.late_switches.build_late_switch_model
.. autoclass:: ddma.methods.late_switches.LateSwitchModel
   :members: eps_delay, eps_grid, late_system, relation, as_abstraction, guarantee

Staying safe when changes are announced (``ddma.methods.preview_control``)
--------------------------------------------------------------------------

Safe sets and a controller for systems whose changes are announced some steps ahead (Liu and Ozay
2019; R-0409); see :doc:`../methods/liu2019safety`.

.. automodule:: ddma.methods.preview_control
   :no-members:

.. autofunction:: ddma.methods.preview_control.preview_safe_sets
.. autoclass:: ddma.methods.preview_control.PreviewSets
   :members: contains, safe_input, controller, to_dict
.. autoclass:: ddma.methods.preview_control.PreviewController
   :members: step
.. autoexception:: ddma.methods.preview_control.NoSafeInput

Networks that store a grid abstraction (``ddma.methods.network_compression``)
------------------------------------------------------------------------------

A small network in place of the transition table of a grid abstraction, compared with it at every
pair of cell and input, and a network for its controller (Majumdar et al. 2023; R-0111); see
:doc:`../methods/majumdar2023neural`.

.. automodule:: ddma.methods.network_compression
   :no-members:

.. autoclass:: ddma.methods.network_compression.OracleBoxes
   :members: boxes
.. autoclass:: ddma.methods.network_compression.AbstractionBoxes
   :members: boxes
.. autoclass:: ddma.methods.network_compression.PredecessorBoxes
   :members: boxes
.. autofunction:: ddma.methods.network_compression.compress_corners
.. autoclass:: ddma.methods.network_compression.CornerStore
   :members: boxes, pair_boxes, n_bytes
.. autofunction:: ddma.methods.network_compression.compress_indices
.. autoclass:: ddma.methods.network_compression.IndexStore
   :members: pair_boxes, error_rate, n_bytes
.. autofunction:: ddma.methods.network_compression.mismatch_rate
.. autoclass:: ddma.methods.network_compression.CompressedAbstraction
   :members: pair_boxes, successor_cells, n_transitions, expand
.. autofunction:: ddma.methods.network_compression.candidate_reach_avoid
.. autofunction:: ddma.methods.network_compression.compress_controller
.. autoclass:: ddma.methods.network_compression.CompressedController
   :members: inputs, error_rate, n_bytes
.. automodule:: ddma.methods.network_compression_recipe
   :no-members:

Gaussian processes with proven errors (``ddma.numerics.gaussian_process``)
--------------------------------------------------------------------------

.. automodule:: ddma.numerics.gaussian_process
   :no-members:

.. autoclass:: ddma.numerics.gaussian_process.GaussianProcess
   :members:

Taylor models (``ddma.numerics.taylor``)
----------------------------------------

.. automodule:: ddma.numerics.taylor
   :no-members:

.. autofunction:: ddma.numerics.taylor.taylor_variables
.. autoexception:: ddma.numerics.taylor.EnclosureError
.. autoclass:: ddma.numerics.taylor.TaylorModel
   :members: range, sum, reshape

Inequalities on boxes (``ddma.numerics.inequalities``)
------------------------------------------------------

.. automodule:: ddma.numerics.inequalities
   :no-members:

.. autofunction:: ddma.numerics.inequalities.prove_nonpositive
.. autofunction:: ddma.numerics.inequalities.largest_value
.. autoclass:: ddma.numerics.inequalities.Proof

Certificates (``ddma.numerics.certificates``)
---------------------------------------------

Quadratic certificates from linear matrix inequalities (Lyapunov equation or SDP), always
checked independently.

.. automodule:: ddma.numerics.certificates
   :no-members:

.. autofunction:: ddma.numerics.certificates.quadratic_decay_certificate
.. autofunction:: ddma.numerics.certificates.check_quadratic_decay
.. autofunction:: ddma.numerics.certificates.sdp_available
.. autofunction:: ddma.numerics.certificates.positive_part
.. autoclass:: ddma.numerics.certificates.QuadraticCertificate
   :members: norm, factor
.. autoexception:: ddma.numerics.certificates.CertificateError

Smaller models of monotone systems (``ddma.methods.dc_gain_reduction``)
-----------------------------------------------------------------------

States deleted or joined by the size of their steady states (Kawano et al. 2020; R-0169); see
:doc:`../methods/kawano2020datadriven`.

.. automodule:: ddma.methods.dc_gain_reduction
   :no-members:

.. autoclass:: ddma.methods.dc_gain_reduction.SteadyStates
   :members: gains, average
.. autofunction:: ddma.methods.dc_gain_reduction.nonlinear_dc_gain
.. autofunction:: ddma.methods.dc_gain_reduction.steady_upper_bounds
.. autofunction:: ddma.methods.dc_gain_reduction.select_states
.. autofunction:: ddma.methods.dc_gain_reduction.output_weighted_gain
.. autofunction:: ddma.methods.dc_gain_reduction.truncate
.. autofunction:: ddma.methods.dc_gain_reduction.truncation_error
.. autoclass:: ddma.methods.dc_gain_reduction.TruncatedModel
   :members: pair, lift, as_abstraction
.. autofunction:: ddma.methods.dc_gain_reduction.cluster_states
.. autofunction:: ddma.methods.dc_gain_reduction.cluster_model
.. autoclass:: ddma.methods.dc_gain_reduction.ClusteredModel
   :members: pair, lift, bounded_by
.. autoclass:: ddma.methods.dc_gain_reduction.SteadyStateInterpolation
   :members: matrix

Reduced models from data (``ddma.methods.data_reduced_models``)
---------------------------------------------------------------

Reduced model, interface and simulation function from recorded trajectories (Samari et al. 2025,
2026; R-0155); see :doc:`../methods/samari2025model`.

.. automodule:: ddma.methods.data_reduced_models
   :no-members:

.. autofunction:: ddma.methods.data_reduced_models.certified_reduced_model
.. autoclass:: ddma.methods.data_reduced_models.DataReducedModel
   :members: predicted_state, nearest_start, output_bound, coordinate_bounds, input_box, state_box, stays_inside, rho_eta, as_abstraction
   :exclude-members: P, R, value
.. autoclass:: ddma.methods.data_reduced_models.DataInterface
   :members: concrete_inputs
.. autoclass:: ddma.methods.data_reduced_models.FreeRunController
   :members: certified, start, choose, update
.. autofunction:: ddma.methods.data_reduced_models.consistent_systems
.. autoclass:: ddma.methods.data_reduced_models.ConsistentSystems
   :members: decay_budget, contraction

Balanced truncation from data (``ddma.methods.data_balanced_truncation``)
--------------------------------------------------------------------------

Reduced model of an unknown linear system from noisy data, with error bounds that hold for every
consistent system (Burohman et al. 2023; R-0170); see :doc:`../methods/burohman2023data`.

.. automodule:: ddma.methods.data_balanced_truncation
   :no-members:

.. autofunction:: ddma.methods.data_balanced_truncation.consistent_linear_systems
.. autoclass:: ddma.methods.data_balanced_truncation.ConsistentLinearSystems
   :members: center, G, F, split, contains, member, sample, project
.. autofunction:: ddma.methods.data_balanced_truncation.common_gramians
.. autofunction:: ddma.methods.data_balanced_truncation.data_balanced_truncation
.. autoclass:: ddma.methods.data_balanced_truncation.DataBalancedTruncation
   :members: pair_bound, error_bound, uniform_error_bound, output_error_range, peak_error_bound, as_abstraction
.. autoclass:: ddma.methods.data_balanced_truncation.OutputErrorBound
.. autoclass:: ddma.methods.data_balanced_truncation.ReducedPlanController
   :members: plan, certified, start, choose, update

Control through a reduced model (``ddma.methods.reduced_control``)
------------------------------------------------------------------

Reduced model as controller memory, specification shrunk by the per-step error range,
finite-horizon synthesis on a grid (R-0036); see :doc:`../methods/reduced-control`.

.. automodule:: ddma.methods.reduced_control
   :no-members:

.. autofunction:: ddma.methods.reduced_control.control_through_reduction
.. autofunction:: ddma.methods.reduced_control.full_state_horizon
.. autofunction:: ddma.methods.reduced_control.balanced_reduction
.. autofunction:: ddma.methods.reduced_control.projected_reduction
.. autofunction:: ddma.methods.reduced_control.error_range
.. autofunction:: ddma.methods.reduced_control.state_range
.. autofunction:: ddma.methods.reduced_control.steady_state
.. autofunction:: ddma.methods.reduced_control.build_reduced_abstraction
.. autofunction:: ddma.methods.reduced_control.output_masks
.. autoclass:: ddma.methods.reduced_control.ReducedModel
   :members:
.. autoclass:: ddma.methods.reduced_control.ReducedModelController
   :members:
.. autoclass:: ddma.methods.reduced_control.StateFeedbackHorizonController
   :members:
.. autoclass:: ddma.methods.reduced_control.ReducedControlResult
   :members:

.. currentmodule:: ddma

Synthesis and closed loop
-------------------------

.. autofunction:: safety

.. autofunction:: safety_horizon

.. autoclass:: HorizonController
   :members:

.. autofunction:: reach_avoid

.. autofunction:: generalized_buchi

.. autoclass:: GeneralizedBuchiController
   :members:

.. autoclass:: Controller
   :special-members: __call__

.. autofunction:: simulate

Core records (``ddma.core``)
----------------------------

.. automodule:: ddma.core
   :no-members:

Capabilities (M1 review D2): ask an object what it offers with ``has``, never a bare
``isinstance``.

.. autofunction:: ddma.core.has
.. autofunction:: ddma.core.capabilities
.. autofunction:: ddma.core.register_capability
.. autofunction:: ddma.core.registered_capabilities

Sets, time and uncertainty:

.. autoclass:: ddma.core.SetLike
.. autoclass:: ddma.core.Euclidean
.. autoclass:: ddma.core.BoxBounded
.. autoclass:: ddma.core.Sampleable
.. autoclass:: ddma.core.Enumerable
.. autoclass:: ddma.core.MeetsBoxes
.. autoclass:: ddma.core.SupportFunction
.. autoclass:: ddma.core.Zonotope
   :members:
.. autoclass:: ddma.core.Polytope
   :members:
.. autofunction:: ddma.core.as_polytope
.. autofunction:: ddma.core.geometry.polytope.arrangement_cells
.. autoclass:: ddma.core.ConstrainedZonotope
   :members:
.. autofunction:: ddma.core.as_constrained_zonotope
.. autofunction:: ddma.core.geometry.constrained_zonotope.factor_bounds
.. automodule:: ddma.core.geometry.zonotope_reduction
   :no-members:
.. autodata:: ddma.core.geometry.zonotope_reduction.ZONOTOPE_REDUCTION_METHODS
   :no-value:
.. autofunction:: ddma.core.register_zonotope_reduction
.. autofunction:: ddma.core.reduce_zonotope
.. autofunction:: ddma.core.reduce_constrained_zonotope
.. autofunction:: ddma.core.eliminate_constraints
.. autofunction:: ddma.core.geometry.zonotope_reduction.rescale_constrained_zonotope
.. autofunction:: ddma.core.geometry.zonotope_reduction.factor_intervals
.. autofunction:: ddma.core.geometry.zonotope_reduction.reduce_generators
.. autofunction:: ddma.core.zonotope_volume
.. autoclass:: ddma.core.ConstrainedMatrixZonotope
   :members:
.. autoclass:: ddma.core.MatrixZonotope
   :members:
.. autoclass:: ddma.core.Box
   :members: dim, contains, sample, box_hull, support
.. autoclass:: ddma.core.IndexSet
   :members: contains, elements, sample
.. autoclass:: ddma.core.FiniteSet
   :members: dim, contains, index, elements, sample, box_hull
.. autoclass:: ddma.core.EmptySet
   :members: dim, is_empty, contains
.. autoclass:: ddma.core.ProductSet
   :members:
.. autofunction:: ddma.core.product
.. autoclass:: ddma.core.TransitionData
   :members: arrays, regression, from_regression, select, with_sampling, concatenate,
      from_trajectories, runs, extend, since, transform, to_dict, from_dict
.. autofunction:: ddma.core.as_transition_arrays

Measurements of a system that changes while it runs (see :doc:`../guides/changing-systems`):

.. automodule:: ddma.core.bound.change
   :no-members:
.. autoclass:: ddma.core.ChangeLimit
   :members:
.. autoclass:: ddma.core.ValidDates
   :members:

.. automodule:: ddma.core.guarantee.end_dates
   :no-members:
.. autofunction:: ddma.core.with_end_date

How the data were drawn (core change 9; see :doc:`../guides/data`):

.. automodule:: ddma.core.bound.sampling
.. autoclass:: ddma.core.Sampling
   :members:
.. autoclass:: ddma.core.SamplingScheme
.. autofunction:: ddma.core.register_sampling_scheme
.. autofunction:: ddma.core.sampling_schemes
.. autoclass:: ddma.core.SetLaw
   :members:
.. autoclass:: ddma.core.ProductLaw
   :members:
.. autoclass:: ddma.core.ImageLaw
   :members:
.. autoclass:: ddma.core.PerCellLaw
   :members:
.. autoclass:: ddma.core.UnknownConstants
.. autoclass:: ddma.core.DataNeeds
   :members:
.. autodata:: ddma.core.ANY_TRUE_TRANSITIONS
   :no-value:
.. autodata:: ddma.core.INDEPENDENT_DRAWS
   :no-value:
.. autoclass:: ddma.core.SampleMeter
   :members:
.. autoexception:: ddma.core.SampleLimitExceeded
.. autoexception:: ddma.core.TooFewSamples
.. autofunction:: ddma.core.require
.. autoclass:: ddma.core.DiscreteTime
.. autoclass:: ddma.core.EventTime
.. autoclass:: ddma.core.ContinuousTime
.. autoclass:: ddma.core.StaticMap
.. autoclass:: ddma.core.Uncertainty
.. autofunction:: ddma.core.as_time_domain
.. autofunction:: ddma.core.is_discrete_time
.. autofunction:: ddma.core.is_continuous_time
.. autofunction:: ddma.core.is_static_map
.. autoclass:: ddma.core.SampledFrom
   :members:
.. autoclass:: ddma.core.TimeScope
   :members:
.. autofunction:: ddma.core.time_scope
.. autofunction:: ddma.core.register_link_scheme
.. autofunction:: ddma.core.register_time_scope
.. autofunction:: ddma.core.link_schemes
.. autofunction:: ddma.core.time_scopes

Guarantees between sampling instants by the speed margin (R-0065; see :doc:`../guides/time`):

.. automodule:: ddma.core.guarantee.intersample
   :no-members:
.. autoclass:: ddma.core.guarantee.intersample.SpeedMargin
   :members:
.. autofunction:: ddma.core.guarantee.intersample.speed_margin
.. autofunction:: ddma.core.guarantee.intersample.speed_bound
.. autofunction:: ddma.core.guarantee.intersample.register_speed_bound
.. autofunction:: ddma.core.guarantee.intersample.speed_bound_rules
.. autofunction:: ddma.core.guarantee.intersample.grow
.. autofunction:: ddma.core.guarantee.intersample.erode
.. autofunction:: ddma.core.guarantee.intersample.walls

Specifications (roadmap MS.1; see :doc:`../guides/specifications`):

.. automodule:: ddma.core.goal.ltl
   :no-members:

.. autoclass:: ddma.core.Formula
   :members:
.. autofunction:: ddma.core.parse_ltl

.. automodule:: ddma.core.goal.automata
   :no-members:

.. autoclass:: ddma.core.Automaton
   :members:
.. autoclass:: ddma.core.Edge
.. autoclass:: ddma.core.Acceptance
   :members:
.. autofunction:: ddma.core.read_hoa

.. automodule:: ddma.core.goal.labels
   :no-members:

.. autofunction:: ddma.core.label_cells
.. autofunction:: ddma.core.label_balls
.. autoclass:: ddma.core.CellLabels
   :members:
.. autoclass:: ddma.core.BoxTests
.. autofunction:: ddma.core.box_tests

.. automodule:: ddma.core.goal.specifications
   :no-members:

.. autoclass:: ddma.core.TemporalSpecification
   :members:

Which goals carry over to the real system (roadmap MS.3; see :doc:`../getting-started/concepts`):

.. automodule:: ddma.core.relation.goals
   :no-members:

.. autofunction:: ddma.core.carry_over
.. autofunction:: ddma.core.require_carry_over
.. autofunction:: ddma.core.ask_carry_over
.. autodata:: ddma.core.relation.relations.PROBABILITY_ERRORS
   :no-value:
.. autoclass:: ddma.core.Goal
   :members:
.. autoclass:: ddma.core.CarryOver
   :members:
.. autoexception:: ddma.core.GoalRefused
.. autofunction:: ddma.core.goal_needs
.. autofunction:: ddma.core.tree_goal_needs
.. autofunction:: ddma.core.goal_features
.. autoclass:: ddma.core.GoalFeature
.. autofunction:: ddma.core.register_goal_feature
.. autofunction:: ddma.core.cell_controller_guarantee

Goals with deadlines, and the harder goal for the model when the real system may be late:

.. automodule:: ddma.core.goal.timed_goals
   :no-members:

.. autoclass:: ddma.core.TimedFormula
   :members: of, implies, atoms, has_deadlines, goal_needs, holds, harder, in_moves
.. autofunction:: ddma.core.eventually
.. autofunction:: ddma.core.always
.. autofunction:: ddma.core.until
.. autofunction:: ddma.core.release
.. autoexception:: ddma.core.DeadlineTooShort

Games and omega-regular synthesis (roadmap MS; see :doc:`../guides/games`):

.. automodule:: ddma.synthesis.games
   :no-members:

.. autoclass:: ddma.synthesis.games.Arena
   :members:
.. autofunction:: ddma.synthesis.games.attractor
.. autofunction:: ddma.synthesis.games.zielonka_tree
.. autoclass:: ddma.synthesis.games.ZielonkaNode
.. autofunction:: ddma.synthesis.games.solve_emerson_lei
.. autoclass:: ddma.synthesis.games.GameSolution

.. automodule:: ddma.synthesis.mean_cycle
   :no-members:

.. autoclass:: ddma.synthesis.mean_cycle.MeanCycle
.. autofunction:: ddma.synthesis.mean_cycle.smallest_mean_cycle
.. autofunction:: ddma.synthesis.mean_cycle.smallest_mean_cycles
.. autofunction:: ddma.synthesis.mean_cycle.largest_mean_cycle

.. automodule:: ddma.synthesis.ctl_star
   :no-members:

.. autofunction:: ddma.synthesis.ctl_star.parse_ctl_star
.. autofunction:: ddma.synthesis.ctl_star.check_ctl_star
.. autoclass:: ddma.synthesis.ctl_star.CTLStarFormula
   :members: atoms, is_state_formula, uses_next

.. automodule:: ddma.synthesis.omega
   :no-members:

.. autofunction:: ddma.synthesis.omega.product_game
.. autoclass:: ddma.synthesis.omega.ProductGame
   :members:
.. autofunction:: ddma.synthesis.omega.synthesize_omega
.. autoclass:: ddma.synthesis.omega.OmegaController
   :members:
.. autofunction:: ddma.synthesis.omega.letter_moves

Temporal logic on finite stochastic models (roadmap M4.3; see :doc:`../guides/stochastic`):

.. automodule:: ddma.synthesis.stochastic
   :no-members:

.. autofunction:: ddma.synthesis.stochastic.automaton_probability
.. autoclass:: ddma.synthesis.stochastic.AutomatonProbability
   :members: next_memory
.. autofunction:: ddma.synthesis.stochastic.parity_automaton
.. autofunction:: ddma.synthesis.stochastic.extreme_runs
.. autoclass:: ddma.synthesis.stochastic.ExtremeRuns
.. autoclass:: ddma.synthesis.stochastic.CirclingSet

.. automodule:: ddma.synthesis.vector_inputs
   :no-members:

.. autofunction:: ddma.synthesis.vector_inputs.solve_vector_inputs

.. automodule:: ddma.synthesis.random_goals
   :no-members:

.. autofunction:: ddma.synthesis.random_goals.automaton_bounds
.. autoclass:: ddma.synthesis.random_goals.AutomatonBounds
   :members: at
.. autoclass:: ddma.synthesis.random_goals.AutomatonPolicy
   :members: propositions, choose, closed_loop

Partitions (roadmap M1.3):

.. automodule:: ddma.core.finite_model.partitions
   :no-members:
.. autoclass:: ddma.core.Partition
   :members: n_cells, index_of, cell, cells_meeting
.. autoclass:: ddma.core.BoxCells
   :members: ndim, cell_boxes
.. autoclass:: ddma.core.FinitePointPartition
   :members: points, n_cells, ndim, covers, index_of, cell, cells_meeting, cell_boxes
.. autoclass:: ddma.core.ProductPartition
   :members: shape, n_cells, ndim, covers, covers_set, index_of, cell, cells_meeting, cell_boxes, to_dict

Partitions at several resolutions (roadmap M3.2):

.. automodule:: ddma.core.finite_model.multiresolution
   :no-members:
.. autoclass:: ddma.core.AdaptiveBoxPartition
   :members: from_box, split, n_cells, ndim, depth, root_of, covers, contains, index_of, cell, cell_boxes, cells_meeting, same_as, to_dict
.. autoclass:: ddma.core.BoxPartition
   :members: split, n_cells, ndim, covers, contains, index_of, cell, cell_boxes, cells_meeting, same_as, to_dict
.. autofunction:: ddma.core.boxes_to_cells
.. autofunction:: ddma.core.adjacent_cells
.. autofunction:: ddma.core.cell_overlaps
.. autofunction:: ddma.core.refinement_map
.. autoclass:: ddma.core.PartitionHierarchy
   :members: dyadic, n_layers, nested, relation, related, under, over, parent, children

Systems:

.. autoclass:: ddma.core.System
.. autoclass:: ddma.core.UnknownSystem
.. autoclass:: ddma.core.DataDrivenSystem
   :members: successor_box, successors
.. autoclass:: ddma.core.GridFiniteSystem
   :members: enabled, successors, capabilities, finite_transitions
.. autofunction:: ddma.core.with_output

Finite transition systems (the one contract all synthesis reads, core change 1):

.. automodule:: ddma.core.finite_model.finite
   :no-members:
.. autoclass:: ddma.core.FiniteTransitions
   :members: n_states, n_inputs, enabled_mask, enabled, successors, rows, n_transitions, all_in, all_in_row, all_in_rows, all_in_among, pre, reverse_rows, validate, safety, reach_avoid, reach_avoid_rounds, reach_avoid_progress, progress_set, check_progress, capabilities
.. autoclass:: ddma.core.ExplicitTransitions
.. autoclass:: ddma.core.DeterministicTransitions
.. autoclass:: ddma.core.IndexBoxTransitions
.. autoclass:: ddma.core.LazyIndexBoxTransitions
.. autoclass:: ddma.core.OnDemandTransitions
.. autoclass:: ddma.core.SafetyResult
.. autoclass:: ddma.core.ReachResult
.. autofunction:: ddma.core.as_finite

Finite stochastic models (wave 6; see :doc:`../guides/stochastic`):

.. automodule:: ddma.core.finite_model.finite_stochastic
   :no-members:
.. autoclass:: ddma.core.StochasticModel
   :members: n_states, input_set, can_act, best_input, highest_mean, input_mean, safety_probability, reach_avoid_probability
.. autoclass:: ddma.core.BestInput
.. autoclass:: ddma.core.StochasticTransitions
   :members: n_states, n_inputs, enabled_mask, support, mean, contains, to_intervals, safety_probability, reach_avoid_probability, extreme, confined, embedded
.. autoclass:: ddma.core.MarkovTransitions
   :members: from_dense, table, row, support, mean, to_intervals
.. autoclass:: ddma.core.FactoredTransitions
   :members: n_parts, n_numbers, best_input, highest_mean, mean, row, probability, to_markov
.. autoclass:: ddma.core.IntervalTransitions
   :members: from_dense, table, support, mean, to_intervals
.. autoclass:: ddma.core.SetValuedTransitions
   :members: from_clusters, from_transitions, table, support, mean, to_intervals
.. autoclass:: ddma.core.ProbabilityResult

Finite random models seen through noisy readings (see :doc:`../guides/noisy-readings`):

.. automodule:: ddma.core.controller.readings
   :no-members:
.. autoclass:: ddma.core.ReadingModel
   :members: n_states, n_inputs, n_readings, one_law
.. autoclass:: ddma.core.Readings
   :members: n_states, n_readings, n_inputs, mean, bounds, extreme, excess, confined
.. autoclass:: ddma.core.IntervalReadings
.. autoclass:: ddma.core.Plan
   :members: n_lines, first_line, next_line, tidied
.. autoclass:: ddma.core.PlanTransitions
   :members: mean, row, support, extreme, excess, confined, to_markov, embedded

.. automodule:: ddma.synthesis.noisy_readings
   :no-members:
.. autofunction:: ddma.synthesis.noisy_readings.reach_avoid_plan
.. autofunction:: ddma.synthesis.noisy_readings.safety_plan
.. autoclass:: ddma.synthesis.noisy_readings.PlanResult
   :members: average, worst, average_between

Real systems seen through noisy readings:

.. automodule:: ddma.core.controller.sensors
   :no-members:
.. autoclass:: ddma.core.NoisySensor
   :members: linear, n_y, law, read, box_probability, box_range, reading_box, consistent_box, unmeasured, describe, to_dict
.. autofunction:: ddma.core.reading_ranges
.. autoclass:: ddma.core.SensedAbstraction
   :members: system, cell, reading, seen
   :exclude-members: cells
.. autofunction:: ddma.core.sensed_abstraction

.. automodule:: ddma.synthesis.noisy_systems
   :no-members:
.. autofunction:: ddma.synthesis.noisy_systems.plan_bounds
.. autoclass:: ddma.synthesis.noisy_systems.PlanBounds
   :members: average, average_ceiling, worst, average_for, at
.. autoclass:: ddma.synthesis.noisy_systems.PlanController
   :members: start, choose, update, simulate
.. autofunction:: ddma.synthesis.noisy_systems.start_probability

Controllers that act on the estimate of a Kalman filter (:doc:`../methods/badings2023correct`):

.. automodule:: ddma.core.controller.gaussian_filter
   :no-members:
.. autoclass:: ddma.core.GaussianFilter
   :members: n_x, step, late_steps, predict, update, mean_system, read, to_dict
.. autoclass:: ddma.core.FilterStep
   :members: spread
.. autoclass:: ddma.core.LateSteps

.. automodule:: ddma.core.system.gaussian_boxes
   :no-members:
.. autofunction:: ddma.core.pair_below
.. autoclass:: ddma.core.GridLanding
   :members: mean
.. autofunction:: ddma.core.set_probability_bounds

.. automodule:: ddma.methods.kalman_abstraction
   :no-members:
.. autofunction:: ddma.methods.kalman_abstraction.kalman_bounds
.. autofunction:: ddma.methods.kalman_abstraction.error_margin
.. autoclass:: ddma.methods.kalman_abstraction.KalmanBounds
   :members: at
.. autoclass:: ddma.methods.kalman_abstraction.KalmanController
   :members: start, decide, inputs, update, simulate, endless

.. automodule:: ddma.core.goal.unlimited
   :no-members:
.. autofunction:: ddma.core.goal.unlimited.lowest_reach
.. autofunction:: ddma.core.goal.unlimited.highest_reach

.. automodule:: ddma.core.goal.unlimited_inputs
   :no-members:

What a finite random model proves about a random system (wave 6; see
:doc:`../guides/random-guarantees`):

.. automodule:: ddma.core.finite_model.random_abstraction
   :no-members:
.. autoclass:: ddma.core.FiniteStochasticSystem
   :members: stochastic_model, stochastic_transitions, enabled, capabilities, to_dict
.. autoclass:: ddma.core.FiniteStochasticModel
.. autoclass:: ddma.core.FiniteStochasticDynamics
.. autoclass:: ddma.core.CellOrOutside
   :members: outside, abstract_state, contains
.. autofunction:: ddma.core.interval_abstraction
.. autofunction:: ddma.core.probability_bounds
.. autoclass:: ddma.core.ProbabilityBounds
   :members: at
.. autoclass:: ddma.core.RefinedPolicy
   :members: choose, closed_loop, model_state
.. autoclass:: ddma.core.CoupledWitness
   :members: contains, first_abstract_state, next_abstract_state
.. autoclass:: ddma.core.RememberingPolicy
   :members: start, choose, update, closed_loop, model_state
.. automodule:: ddma.core.finite_model.input_vectors
   :no-members:
.. autofunction:: ddma.core.vector_input_abstraction
.. autoclass:: ddma.core.finite_model.input_vectors.InputPieces
   :members: start, halves, size, can_split, point, hull, common
.. autoclass:: ddma.core.VectorInputTransitions
   :members: bounds, best_input, highest_mean, input_mean, numbered, input_pieces, looked, input_set
.. automodule:: ddma.core.finite_model.random_modes
   :no-members:
.. autofunction:: ddma.core.random_mode_abstraction
.. autoclass:: ddma.core.JumpSystem
   :members: n_modes, n_x, n_u, n_w, state, chances, landing_system, sample_step
.. autoclass:: ddma.core.ModeChances
   :members: at, over, has_bounds
.. autoclass:: ddma.core.ModeTransitions
   :members: mean, row, chances, landing, split, to_intervals, support
.. autoclass:: ddma.core.ModeVectorTransitions
   :members: input_set, inputs_at, landing, best_input, highest_mean, input_mean, numbered
.. autoclass:: ddma.core.ModeAndCell
   :members: abstract_state, lift, set_masks, next_law
.. autoclass:: ddma.core.JumpInputs
   :members: concrete_inputs
.. automodule:: ddma.core.relation.run_distance
   :no-members:
.. autofunction:: ddma.core.random_distance
.. autofunction:: ddma.core.gap_chances
.. autofunction:: ddma.core.relation_distance
.. autofunction:: ddma.core.register_distance_reader
.. autofunction:: ddma.core.output_gaps
.. autoclass:: ddma.core.RandomDistance
.. autoclass:: ddma.core.ComparedSystems
.. autoclass:: ddma.core.GapChances
   :members: at, average_bound
.. autoclass:: ddma.core.FiniteDistance
   :members: guarantee
.. autoclass:: ddma.core.RunCost
   :members: tracker
.. autoclass:: ddma.core.CostTracker
.. autoclass:: ddma.core.GapAbove
.. autoclass:: ddma.core.Mismatch
.. autoclass:: ddma.core.LargestGap
.. autoclass:: ddma.core.SumOfGaps
.. automodule:: ddma.core.relation.gaussian_distance
   :no-members:
.. autoclass:: ddma.core.GaussianPair
   :members: chance, average_largest, average_sum, average_squares, distance, chances, input_exit, until, noise_covariance, controller
.. autoclass:: ddma.core.CoupledRun
   :members: input, observe
.. autofunction:: ddma.core.certificate_chance
.. automodule:: ddma.core.relation.distance_chains
   :no-members:
.. autofunction:: ddma.core.chain_distances
.. autofunction:: ddma.core.convert_distance
.. autoclass:: ddma.core.ChainedRun
   :members: input, observe, left_inputs, model_state
.. automodule:: ddma.core.relation.goal_transfer
   :no-members:
.. autofunction:: ddma.core.carry_probability
.. autofunction:: ddma.core.carry_cost
.. autoclass:: ddma.core.AverageCostBound
.. automodule:: ddma.core.relation.probability_errors
   :no-members:
.. autofunction:: ddma.core.markov_abstraction
.. autofunction:: ddma.core.smallest_delta
.. autofunction:: ddma.core.total_variation_bound
.. autofunction:: ddma.core.largest_coupling
.. autofunction:: ddma.core.lipschitz_error
.. autofunction:: ddma.core.density_slope
.. autofunction:: ddma.core.with_bounded_noise
.. autofunction:: ddma.core.bounded_noise_guarantee

Markov chains on adaptive grids with an error from the slope of the density (wave 6; see
:doc:`../methods/soudjani2013adaptive`):

.. automodule:: ddma.methods.density_gridding
   :no-members:
.. autoclass:: ddma.methods.density_gridding.GaussianSlopes
   :members: change, variation
.. autofunction:: ddma.methods.density_gridding.cell_errors
.. autofunction:: ddma.methods.density_gridding.uniform_grid
.. autofunction:: ddma.methods.density_gridding.adaptive_grid
.. autofunction:: ddma.methods.density_gridding.density_abstraction
.. autoclass:: ddma.methods.density_gridding.DensityAbstraction
   :members: error, safety, index_of
.. autoclass:: ddma.methods.density_gridding.SafetyEstimate
.. autofunction:: ddma.methods.density_gridding.mode_density_abstraction
.. autoclass:: ddma.methods.density_gridding.ModeDensityAbstraction
   :members: error, safety, index_of

Cells split where a temporal goal is undecided (:doc:`../methods/dutreix2021specification`):

.. automodule:: ddma.methods.goal_refinement
   :no-members:
.. autofunction:: ddma.methods.goal_refinement.answer_goal
.. autoclass:: ddma.methods.goal_refinement.GoalAnswer
   :members: undecided, at
.. autoclass:: ddma.methods.goal_refinement.Round
.. autofunction:: ddma.methods.goal_refinement.split_scores

Temporal goals met with probability 1, from the set of values of the noise
(:doc:`../methods/majumdar2024symbolic`):

.. automodule:: ddma.methods.support_games
   :no-members:
.. autofunction:: ddma.methods.support_games.almost_sure_control
.. autoclass:: ddma.methods.support_games.AlmostSureControl
   :members: error, volumes, propositions, choose, closed_loop
.. autofunction:: ddma.methods.support_games.support_boxes
.. automodule:: ddma.synthesis.almost_sure
   :no-members:
.. autofunction:: ddma.synthesis.almost_sure.almost_sure
.. autoclass:: ddma.synthesis.almost_sure.AlmostSure
   :members: states, next_memory
.. autoclass:: ddma.synthesis.almost_sure.BoxSupport
   :members: meets
.. autoclass:: ddma.synthesis.almost_sure.ListedSupport
   :members: of, meets

Random differential equations as grids without noise (wave 6; see
:doc:`../methods/zamani2014symbolic`):

.. automodule:: ddma.methods.moment_symbolic
   :no-members:
.. autofunction:: ddma.methods.moment_symbolic.moment_certificate
.. autoclass:: ddma.methods.moment_symbolic.MomentCertificate
   :members: norm, alpha_lo, rounding, radius, max_spacing, noise_power
.. autofunction:: ddma.methods.moment_symbolic.build_moment_model
.. autoclass:: ddma.methods.moment_symbolic.MomentModel
   :members: epsilon, index_of, cells_in, relation, guarantee, as_abstraction, plan, plan_visits
.. autoclass:: ddma.methods.moment_symbolic.MomentPlan
   :members: signal, average_gap, flow_gap, probability_at, probability_all, average_guarantee, run_guarantee

Gap between a random system and its noise-free copy, with high probability (wave 9; see
:doc:`../methods/jafarpour2025probabilistic`):

.. automodule:: ddma.methods.stochastic_deviation
   :no-members:
.. autofunction:: ddma.methods.stochastic_deviation.contraction_bound
.. autoclass:: ddma.methods.stochastic_deviation.DeviationBound
   :members: n, half_widths, norm, log_growth, spread, flow_gap, radius, moment_radius, probability_at, tube, run_probability, room, at_time, whole_run, to_dict
.. autoclass:: ddma.methods.stochastic_deviation.DeviationTube
   :members: radius
.. autoclass:: ddma.methods.stochastic_deviation.EnlargedBox
   :members: distance, contains, box_hull
.. autoclass:: ddma.methods.stochastic_deviation.OutputAtTime
.. autofunction:: ddma.methods.stochastic_deviation.deviation_factor
.. autofunction:: ddma.methods.stochastic_deviation.deviation_tail
.. autofunction:: ddma.methods.stochastic_deviation.bound_along
.. autofunction:: ddma.methods.stochastic_deviation.plan_probability

Formulas of computation tree logic (CTL) on graphs and on abstractions (wave 8; see
:doc:`../methods/yang2024transition`):

.. automodule:: ddma.synthesis.ctl
   :no-members:
.. autofunction:: ddma.synthesis.ctl.parse_ctl
.. autoclass:: ddma.synthesis.ctl.CTLFormula
   :members: propositions
.. autofunction:: ddma.synthesis.ctl.check_ctl
.. autoclass:: ddma.synthesis.ctl.CTLCheck
   :members: undecided, with_guarantee

Probabilistic temporal formulas (PCTL) on random systems, and splitting cells for them (wave 6; see
:doc:`../methods/lahijanian2015formal`):

.. automodule:: ddma.synthesis.pctl
   :no-members:
.. autofunction:: ddma.synthesis.pctl.parse_pctl
.. autoclass:: ddma.synthesis.pctl.PCTLFormula
   :members: propositions, is_path
.. autofunction:: ddma.synthesis.pctl.check_formula
.. autofunction:: ddma.synthesis.pctl.formula_bounds
.. autoclass:: ddma.synthesis.pctl.FormulaCheck
   :members: undecided
.. autofunction:: ddma.synthesis.pctl.synthesize_formula
.. autoclass:: ddma.synthesis.pctl.FormulaSynthesis
.. automodule:: ddma.methods.formula_refinement
   :no-members:
.. autofunction:: ddma.methods.formula_refinement.refine_for_formula
.. autoclass:: ddma.methods.formula_refinement.FormulaRefinement
   :members: volume
.. autofunction:: ddma.methods.formula_refinement.aligned_masks

Networks with random noise as dynamics, for goals on finite runs (wave 8; see
:doc:`../methods/adams2022formal`):

.. automodule:: ddma.methods.stochastic_network
   :no-members:
.. autofunction:: ddma.methods.stochastic_network.network_system
.. autoclass:: ddma.methods.stochastic_network.AffineBoundSystem
   :members: landing_range
.. autofunction:: ddma.methods.stochastic_network.whiten
.. autofunction:: ddma.methods.stochastic_network.trace_bounds
.. autoclass:: ddma.methods.stochastic_network.TraceBounds
   :members: controller, guarantee, classify
.. autofunction:: ddma.methods.stochastic_network.refine_for_trace
.. autoclass:: ddma.methods.stochastic_network.TraceRefinement
   :members: volume

Systems learned with Gaussian processes on the features of a network, and goals on finite runs for
sparse models with many cells (wave 9; see :doc:`../methods/reed2023promises`):

.. automodule:: ddma.methods.deep_kernel
   :no-members:
.. autoclass:: ddma.methods.deep_kernel.DeepKernelModel
   :members:
.. autofunction:: ddma.methods.deep_kernel.fit_deep_kernel
.. autofunction:: ddma.methods.deep_kernel.fit_hyperparameters
.. autofunction:: ddma.methods.deep_kernel.fixed_error_system
.. autofunction:: ddma.methods.deep_kernel.redrawn_error_system
.. autofunction:: ddma.methods.deep_kernel.model_assumption
.. autofunction:: ddma.methods.deep_kernel.split_axis
.. automodule:: ddma.methods.sparse_traces
   :no-members:
.. autofunction:: ddma.methods.sparse_traces.sparse_trace_bounds
.. autoclass:: ddma.methods.sparse_traces.SparseTraceBounds
   :members:

.. automodule:: ddma.synthesis.finite_traces
   :no-members:
.. autofunction:: ddma.synthesis.finite_traces.prefix_automaton
.. autofunction:: ddma.synthesis.finite_traces.holds_on_word
.. autofunction:: ddma.synthesis.finite_traces.prefix_probability

Controllers moved between random systems with networks (wave 8; see
:doc:`../methods/nadali2025stochastic`):

.. automodule:: ddma.methods.stochastic_neural_simulation
   :no-members:
.. autoclass:: ddma.methods.stochastic_neural_simulation.GapModel
   :members: mean, box
.. autoclass:: ddma.methods.stochastic_neural_simulation.ExponentialSum
   :members: after
.. autofunction:: ddma.methods.stochastic_neural_simulation.fit_transfer
.. autofunction:: ddma.methods.stochastic_neural_simulation.certify_transfer
.. autoclass:: ddma.methods.stochastic_neural_simulation.TransferCertificate
   :members: failure, as_abstraction
.. autofunction:: ddma.methods.stochastic_neural_simulation.check_model
.. autofunction:: ddma.methods.stochastic_neural_simulation.run_bound
.. autofunction:: ddma.methods.stochastic_neural_simulation.grid_slack
.. autofunction:: ddma.methods.stochastic_neural_simulation.samples_needed
.. autoclass:: ddma.methods.stochastic_neural_simulation.PrintedConditions
   :members: slacks, possible, best_probability

Finite models of random systems from data (wave 9; see
:doc:`../methods/lavaei2023constructing`):

.. automodule:: ddma.methods.sampled_random_bisimulation
   :no-members:
.. autofunction:: ddma.methods.sampled_random_bisimulation.fit_random_model
.. autoclass:: ddma.methods.sampled_random_bisimulation.SampledRandomModel
   :members: cell, value, gap, worst_start, control, rounded_system, as_abstraction
.. autoclass:: ddma.methods.sampled_random_bisimulation.GapController
   :members: probability, next_cell, run, guarantee
.. autofunction:: ddma.methods.sampled_random_bisimulation.repeatable_step
.. autofunction:: ddma.methods.sampled_random_bisimulation.centred_jacobian
.. autofunction:: ddma.methods.sampled_random_bisimulation.gap_probability
.. autofunction:: ddma.methods.sampled_random_bisimulation.gaussian_markov_model
.. autofunction:: ddma.methods.sampled_random_bisimulation.source_noise_samples
.. autofunction:: ddma.methods.sampled_random_bisimulation.source_transition_samples
.. autofunction:: ddma.methods.sampled_random_bisimulation.source_gap_bound

Small random models learned from a controller, and checks of their error (wave 8; see
:doc:`../methods/delgrange2022distillation`):

.. automodule:: ddma.methods.latent_model
   :no-members:
.. autoclass:: ddma.methods.latent_model.LatentModel
   :members:
.. autofunction:: ddma.methods.latent_model.estimate_transitions
.. autofunction:: ddma.methods.latent_model.samples_needed
.. autofunction:: ddma.methods.latent_model.loss_from_draws
.. autofunction:: ddma.methods.latent_model.loss_from_cycles
.. autofunction:: ddma.methods.latent_model.reach_gap
.. autofunction:: ddma.methods.latent_model.return_gap
.. autofunction:: ddma.methods.latent_model.bisimulation_gap
.. autofunction:: ddma.methods.latent_model.path_gap
.. autoclass:: ddma.methods.latent_model.LossBound
.. autoclass:: ddma.methods.latent_model.GapBound
   :members: share
.. autoclass:: ddma.methods.latent_model.AverageGap
.. automodule:: ddma.methods.latent_training
   :no-members:
.. autofunction:: ddma.methods.latent_training.train_latent_model
.. autoclass:: ddma.methods.latent_training.TrainingOptions
.. autoclass:: ddma.methods.latent_training.TrainingRecord
.. autoclass:: ddma.methods.latent_training.LatentController
   :members: encode, draw, input
.. autofunction:: ddma.methods.latent_training.run_cycles
.. autoclass:: ddma.methods.latent_training.Cycles
   :members: inner
.. autoclass:: ddma.methods.latent_training.Environment
.. automodule:: ddma.methods.latent_transport
   :no-members:
.. autofunction:: ddma.methods.latent_transport.train_latent_transport
.. autoclass:: ddma.methods.latent_transport.TransportOptions
.. autoclass:: ddma.methods.latent_transport.TransportRecord
.. autoclass:: ddma.methods.latent_transport.LearnedTransitions
   :members: restart, n_actions, probability, table
.. autoclass:: ddma.methods.latent_transport.BitModel
   :members: params, log_odds, draw, probability, words

.. automodule:: ddma.methods.noise_partitioning
   :no-members:
.. autofunction:: ddma.methods.noise_partitioning.component_noise_system
.. autoclass:: ddma.methods.noise_partitioning.ComponentNoiseSystem
   :members: landing_probability, landing_range
.. autoclass:: ddma.methods.noise_partitioning.Mixture1D
   :members:
.. autofunction:: ddma.methods.noise_partitioning.sure_noise
.. autofunction:: ddma.methods.noise_partitioning.possible_noise
.. autofunction:: ddma.methods.noise_partitioning.piecewise_landing_range
.. autofunction:: ddma.methods.noise_partitioning.cluster_bounds
.. autoclass:: ddma.methods.noise_partitioning.ClusterBounds
   :members: improved

.. automodule:: ddma.methods.verified_input_sets
   :no-members:
.. autoclass:: ddma.methods.verified_input_sets.InputBoxes
   :members:
.. autofunction:: ddma.methods.verified_input_sets.reach_avoid_sets
.. autoclass:: ddma.methods.verified_input_sets.VerifiedInputSets
   :members: wrap, cell_of, at, input_set
.. autofunction:: ddma.methods.verified_input_sets.largest_radius
.. autoclass:: ddma.methods.verified_input_sets.PredictiveSelector
   :members: predict, choose, run
.. autoclass:: ddma.methods.verified_input_sets.Run
   :members: cost
.. autofunction:: ddma.methods.verified_input_sets.quadratic_cost
.. autofunction:: ddma.methods.verified_input_sets.nearest_target_center

Progress facts (core change CR-2):

.. autoclass:: ddma.core.ProgressFact
.. autofunction:: ddma.core.progress_from_increment_bound
.. autofunction:: ddma.core.affine_increment_bound
.. autofunction:: ddma.core.declare_progress
.. autofunction:: ddma.core.progress_assumptions

Costs and proven cost bounds (core change CR-5; :doc:`../methods/reissig2019optimal`):

.. automodule:: ddma.core.goal.costs
   :no-members:
.. autoclass:: ddma.core.CostProblem
   :members: reach_avoid, minimum_time, run_cost
.. autoclass:: ddma.core.FiniteCosts
   :members: n_states, step_costs
.. autoclass:: ddma.core.CostResult
   :members: finite, allowed
.. autofunction:: ddma.core.optimal_stopping
.. autofunction:: ddma.core.value_iteration
.. autofunction:: ddma.core.expected_cost
.. autoclass:: ddma.core.ExpectedCostResult

Expected cost with input vectors, and for the real system (:doc:`../theory/R-0289`):

.. automodule:: ddma.core.goal.input_costs
   :no-members:
.. autoclass:: ddma.core.InputCosts
   :members: quadratic
.. autofunction:: ddma.core.goal.input_costs.solve_input_costs
.. autoclass:: ddma.core.QuadraticCost
   :members: state_range
.. autofunction:: ddma.core.expected_cost_bounds
.. autoclass:: ddma.core.CostBounds
   :members: at

.. automodule:: ddma.synthesis.optimal
   :no-members:
.. autofunction:: ddma.cell_costs
.. autofunction:: ddma.quadratic_input_cost
.. autofunction:: ddma.optimal_control
.. autoclass:: ddma.CostController
   :members: cost_bound, stops_at, guarantee

System in, record out (the contract of every method builder, core change 2):

.. automodule:: ddma.core.guarantee.builders
   :no-members:
.. autofunction:: ddma.core.as_system
.. autoclass:: ddma.core.Scope
   :members: check, require
.. autoclass:: ddma.core.NoRecord
   :members: describe
.. autofunction:: ddma.core.record_of
.. autoclass:: ddma.core.RecordSummary
   :members: describe
.. autofunction:: ddma.core.summarize_record
.. autofunction:: ddma.core.register_no_record_kind
.. autofunction:: ddma.core.no_record_kinds
.. autofunction:: ddma.core.is_system
.. autofunction:: ddma.core.restrict

State-space systems (roadmap M1.5):

.. automodule:: ddma.core.system.statespace
   :no-members:
.. autoclass:: ddma.core.DiscreteTimeSystem
   :members: step, simulate, sample_transitions
.. autoclass:: ddma.core.ContinuousTimeSystem
   :members: rhs, discretize, capabilities
.. autoclass:: ddma.core.LinearSystem
   :members: step, rhs, output, successor_box, successors, simulate, sample_transitions, discretize, capabilities, as_discrete_time_system, as_continuous_time_system, from_control
.. autofunction:: ddma.core.rk4_step

Random systems (wave 6; see :doc:`../guides/random-systems`):

.. automodule:: ddma.core.system.stochastic
   :no-members:
.. autoclass:: ddma.core.StochasticSystem
   :members: from_nominal, with_disturbance, step, sample_step, simulate, sample_transitions, landing_probability, landing_range, estimate_landing, capabilities, to_dict
.. autoclass:: ddma.core.AffineNoise
   :members: scale_at, scale_bounds, pull_back
.. autoclass:: ddma.core.LandingRange
.. autoclass:: ddma.core.LandingEstimate
.. autoclass:: ddma.core.StochasticDynamics
.. autoclass:: ddma.core.LandingProbability
.. autoclass:: ddma.core.LandingRanges
.. automodule:: ddma.core.system.noise
   :no-members:
.. autoclass:: ddma.core.IndependentNoise
   :members: support, sample, box_probability, box_range
.. autoclass:: ddma.core.GaussianNoise
   :members: support, sample, box_probability, box_range, image
.. autoclass:: ddma.core.UniformNoise
.. autoclass:: ddma.core.SampledNoise
   :members: sample, counts, box_range
.. autoclass:: ddma.core.Normal1D
   :members: mass, best_start, best_rate
.. autoclass:: ddma.core.Uniform1D
   :members: mass
.. autoclass:: ddma.core.NoiseLaw
.. autoclass:: ddma.core.BoxProbability
.. autoclass:: ddma.core.BoxProbabilityRange
.. autofunction:: ddma.core.clopper_pearson

Matrix exponentials (every one in ddma is computed here):

.. automodule:: ddma.core.system.exponential
   :no-members:
.. autofunction:: ddma.core.linear_flow
.. autofunction:: ddma.core.matrix_exponential
.. autofunction:: ddma.core.system.exponential.rounding_margin
.. autoclass:: ddma.core.ExponentialOutOfRange

Random systems in continuous time (wave 6; see :doc:`../guides/random-continuous-time`):

.. automodule:: ddma.core.system.stochastic_ct
   :no-members:
.. autoclass:: ddma.core.JumpDiffusionSystem
   :members: drift_at, diffusion_at, generator, simulate, discretize, capabilities, to_dict
.. autoclass:: ddma.core.LinearJumpDiffusion
   :members: moments, discretize, to_dict
.. autoclass:: ddma.core.Jump
   :members: rate_at
.. autoclass:: ddma.core.LinearJump
   :members: displacement, rate_at
.. autoclass:: ddma.core.Quadratic
   :members: gradient, hessian, bounds
.. autoclass:: ddma.core.Generator
.. autofunction:: ddma.core.joint_system
.. automodule:: ddma.core.certificate.supermartingale
   :no-members:
.. autoclass:: ddma.core.DriftCondition
   :members: start, decrease, mean, exceedance, output_moment, output_exceedance, largest_output, average_output
.. autoclass:: ddma.core.LargestOutput
.. autoclass:: ddma.core.OutputMoment
.. autofunction:: ddma.core.mean_bound
.. autofunction:: ddma.core.exceedance_bound
.. autofunction:: ddma.core.quadratic_condition
.. autofunction:: ddma.core.output_gain
.. autofunction:: ddma.core.check_drift
.. autoclass:: ddma.core.DriftCheck
   :members: refuted
.. automodule:: ddma.core.relation.moments
   :no-members:
.. autoclass:: ddma.core.MomentDistance
   :members: distance, matches
.. autoclass:: ddma.core.MomentBall
   :members: distance, contains
.. autofunction:: ddma.core.moment_tail
.. automodule:: ddma.core.relation.energy
   :no-members:
.. autoclass:: ddma.core.EnergyBound
   :members: input_matrix, same_input_gain, start_cost, total, peak, then
.. autoclass:: ddma.core.EnergyDistance
   :members: distance, matches
.. autofunction:: ddma.core.signal_energy

Modes, switched systems and networks (core change 3; see :doc:`../guides/composition`):

.. automodule:: ddma.core.system.modes
   :no-members:
.. autoclass:: ddma.core.Modes
   :members: index, name, to_dict
.. autoclass:: ddma.core.SwitchedSystem
   :members: from_inputs, step, rhs, discretize, mode_system, capabilities, to_dict
.. autoclass:: ddma.core.HeldInput
.. autoclass:: ddma.core.PiecewiseSystem
   :members: region_of, step, rhs, mode_system, capabilities, to_dict
.. automodule:: ddma.core.network.interconnection
   :no-members:
.. autofunction:: ddma.core.interconnect
.. autofunction:: ddma.core.split_system
.. autofunction:: ddma.core.finest_parts
.. autoclass:: ddma.core.Network
   :members: split, join, part, neighbours, own_inputs, component_inputs, linear_system, require_plain, check_contracts, to_dict
.. autoclass:: ddma.core.LinearCoupling
   :members: bind, to_dict
.. autoclass:: ddma.core.Coupling
   :members: bind, to_dict
.. autoclass:: ddma.core.DirectOutput
.. automodule:: ddma.core.network.instants
   :members: evaluation_order

Certificate functions of one system or of two (see :doc:`../guides/certificates`):

.. automodule:: ddma.core.certificate.decrease
   :no-members:
.. autoclass:: ddma.core.Decrease
   :members: steps, decreases, offset, at_input, next, keeps, limit, bound, largest, settling_time, chance, to_dict
.. autofunction:: ddma.core.barrier_decrease
.. autofunction:: ddma.core.run_bound
.. automodule:: ddma.core.certificate.certificates
   :no-members:
.. autofunction:: ddma.core.check_certificate
.. autoclass:: ddma.core.Certificate
   :members: value, contains, largest_value, inside, safety, settles, safe_inputs, correct, new_run, precision, as_abstraction, to_dict
.. autoexception:: ddma.core.CertificateNotProven
.. autoclass:: ddma.core.Evidence
   :members: to_dict
.. autoclass:: ddma.core.MaxAffine
   :members: distance, gap, bounds, sublevel, to_dict
.. autoclass:: ddma.core.AffineFeedback
   :members: answer, bounds, to_dict
.. autoclass:: ddma.core.SystemPair
   :members: to_dict
.. autoclass:: ddma.core.CertificateProblem
   :members: is_pair, systems, free_set, answer_set, domain, numbers, successor
.. autoclass:: ddma.core.SomeInput
   :members: answer
.. autoclass:: ddma.core.RuleResult
.. automodule:: ddma.core.certificate.matrix_check
   :no-members:
.. autofunction:: ddma.core.certificate.matrix_check.largest_on_ellipsoid
.. autofunction:: ddma.core.certificate.matrix_check.largest_quadratic
.. automodule:: ddma.core.geometry.ellipsoid
   :no-members:
.. autoclass:: ddma.core.PolynomialSystem
   :members: of, from_linear, possible, successor_box
.. autoclass:: ddma.core.PolynomialFunction
   :members: of, bounds, at_most
.. autoclass:: ddma.core.RunGoal
   :members: met
.. autofunction:: ddma.core.count_runs
.. autoclass:: ddma.core.RunCount
   :members: risk, guarantee
.. autofunction:: ddma.core.count_bound
.. autofunction:: ddma.core.compression_bound
.. autofunction:: ddma.core.as_runs
.. autoclass:: ddma.core.SatisfiedOnNewRun
.. autofunction:: ddma.core.check_with_noise_samples
.. autoclass:: ddma.core.SeldomLeft
   :members: chance, steps, contains, inside, safety, to_dict
.. autofunction:: ddma.core.failure_bound
.. autofunction:: ddma.core.noise_samples_needed
.. autoclass:: ddma.core.ExpressionFunction
   :members: bounds, largest_in, to_dict
.. autoclass:: ddma.core.ExpressionFeedback
   :members: answer, bounds, to_dict
.. autoclass:: ddma.core.SystemWithSlopes
   :members: slope_box, successor_box, rests_at_zero, guarantee
.. autoclass:: ddma.core.SystemFromSamples
   :members: disturbance_box, guarantee, to_dict
.. autoclass:: ddma.core.PolynomialFeedback
   :members: answer, bounds
.. autofunction:: ddma.core.certificate.sum_of_squares.lower_bound
.. autoclass:: ddma.core.certificate.sum_of_squares.SumOfSquares
   :members: verify
.. autoclass:: ddma.core.Ellipsoid
   :members: ball, dim, contains, support, box_hull, sample, to_dict
.. autoclass:: ddma.core.SublevelWitness
   :members: contains
.. autoclass:: ddma.core.SublevelCells
   :members: abstract_state, contains
.. autofunction:: ddma.core.register_certificate_rule
.. autofunction:: ddma.core.certificate_rules

Sets made of boxes, and controllers given box by box:

.. automodule:: ddma.core.certificate.box_union
   :no-members:

.. autoclass:: ddma.core.BoxUnion
   :members: lower_set, dim, n_pieces, bounds, pieces, largest_on, to_dict
.. autoclass:: ddma.core.PieceInputs
   :members: pieces_at, answer, nearest, to_dict
.. automodule:: ddma.core.certificate.invariant_sets
   :no-members:
.. autofunction:: ddma.core.invariant_set
.. autoclass:: ddma.core.InvariantSet
   :members: contains, value, in_words, to_dict
.. autoclass:: ddma.core.CellSet
   :members: contains

Plans with a proof, and planning again at every step (see :doc:`../guides/planning`):

.. automodule:: ddma.core.controller.plans
   :no-members:
.. autoclass:: ddma.core.SetPlan
   :members: forward, steps, rest, to_dict
.. autofunction:: ddma.core.check_plan
.. autoclass:: ddma.core.ProvenPlan
   :members: steps, contains, answer, to_dict
.. autoexception:: ddma.core.PlanNotProven
.. autoclass:: ddma.core.PlanEnd
   :members: enter, contains, answer
.. autoclass:: ddma.core.SafeEnd
   :members: enter, on, contains, answer
.. autoclass:: ddma.core.PlanningController
   :members: propose, step, act, reset, update, starts, guarantee
.. autoclass:: ddma.core.PlanningStep
.. autoexception:: ddma.core.NoSafePlan
.. autoclass:: ddma.core.PlanExists
   :members: contains, plan_from, guarantee, dim
.. autoclass:: ddma.core.PlanStep
.. autofunction:: ddma.core.register_plan_rule
.. autofunction:: ddma.core.plan_rules
.. autoclass:: ddma.core.SatisfiedForSteps

Another system at each step (see :doc:`../guides/planning`):

.. automodule:: ddma.core.system.schedule
   :no-members:
.. autoclass:: ddma.core.SystemSchedule
   :members: at, date, end, from_step, last_date, systems, to_dict

Changes that are announced (see :doc:`../methods/liu2019safety`):

.. automodule:: ddma.core.system.preview
   :no-members:
.. autoclass:: ddma.core.PreviewAutomaton
   :members: targets, least_notice, least_stay, without_notice, watch, sample, to_dict
.. autoclass:: ddma.core.PreviewWatch
   :members: see, reset
.. autoclass:: ddma.core.PreviewPhase
.. autoexception:: ddma.core.PreviewBroken

Several players, each deciding some of the inputs (see :doc:`../guides/players`):

.. automodule:: ddma.core.system.players
   :no-members:
.. autoclass:: ddma.core.Players
   :members: names, view, box_image, to_dict
.. automodule:: ddma.core.goal.promised_goals
   :no-members:
.. autofunction:: ddma.core.goal_given_promises
.. autoclass:: ddma.core.PromisedGoal
.. autoclass:: ddma.core.SatisfiedWithPromises
.. autoclass:: ddma.core.JointGoalKept
.. autoclass:: ddma.core.NeverBlocked

Contracts between the parts of a network (see :doc:`../guides/composition`):

.. automodule:: ddma.core.network.contracts
   :no-members:
.. autoclass:: ddma.core.Contract
   :members: to_dict
.. autofunction:: ddma.core.check_contracts
.. autofunction:: ddma.core.check_compatibility
.. autofunction:: ddma.core.check_component
.. autofunction:: ddma.core.falsify_contracts
.. autofunction:: ddma.core.estimate_contracts
.. autoclass:: ddma.core.KeptEstimate
   :members: contradicts
.. automodule:: ddma.core.joint_probability
   :no-members:
.. autofunction:: ddma.core.network.joint_probability.joint_probability
.. autofunction:: ddma.core.network.joint_probability.share_probability

Equations with infinitely many states, and small systems for them (see
:doc:`../guides/heated-rod` and :doc:`../guides/pipe`):

.. automodule:: ddma.core.system.heat
   :no-members:
.. autoclass:: ddma.core.HeatedRod
   :members: middle, half_range, degrees, from_middle, profile, at_rest, capabilities, step, output_map, profile_at, pattern_sizes, patterns, seen_at, warmed_up, pattern_state, to_dict
.. autoclass:: ddma.core.RodState
   :members: steps, heater
.. autoclass:: ddma.core.RodProfiles
   :members: contains, to_dict
.. autoclass:: ddma.core.PatternExpansion
   :members: n_patterns
.. automodule:: ddma.core.system.pipe
   :no-members:
.. autoclass:: ddma.core.PipeFlow
   :members: delays, travel_periods, profile, capabilities, step, output_map, profile_at, seen_at, warmed_up, pattern_state, to_dict
.. autoclass:: ddma.core.PipeProfiles
   :members: contains, to_dict
.. automodule:: ddma.core.guarantee.small_systems
   :no-members:
.. autofunction:: ddma.core.small_system
.. autoclass:: ddma.core.SmallSystem
   :members: error, state, outputs_at, as_abstraction
.. autoclass:: ddma.core.SmallSystemRule
   :members: reduce
.. autoclass:: ddma.core.SlowPatterns
   :members: reduce, outputs
.. autoclass:: ddma.core.LastInputs
   :members: reduce, outputs
.. autoclass:: ddma.core.SmallStarts
   :members: dim, contains, sample, to_dict
.. autofunction:: ddma.core.register_small_system_rule
.. autofunction:: ddma.core.small_system_rules
.. automodule:: ddma.core.controller.small_estimates
   :no-members:
.. autofunction:: ddma.core.see_small_system
.. autoclass:: ddma.core.SeenSmallSystem
   :members: slow_error, error, read, update, start, as_abstraction
.. autoclass:: ddma.core.RunningEstimate
   :members: ready, observe
.. autoclass:: ddma.core.EstimatedEquation
   :members: capabilities, step, output_map, to_dict
.. autoclass:: ddma.core.EstimatedStates
   :members: contains, to_dict

Hybrid systems: modes in the state, guards, resets, steps of fixed length (see
:doc:`../guides/hybrid`):

.. automodule:: ddma.core.system.hybrid
   :no-members:
.. autoclass:: ddma.core.AffineReset
   :members: assign, box_image, open_image, to_dict
.. autoclass:: ddma.core.HybridInputs
   :members: contains, to_dict
.. autoclass:: ddma.core.HybridStep
   :members: instants_only, once_per_instant, capabilities, step, to_dict
.. autoclass:: ddma.core.HybridSystem
   :members: can_jump, jump, flow, capabilities, from_switched, from_piecewise, to_dict
.. autoclass:: ddma.core.HybridTime
   :members: to_dict
.. autoclass:: ddma.core.ModeJump
   :members: in_guard, apply, to_dict
.. autoclass:: ddma.core.ModeRegions
   :members: contains, to_dict
.. autoclass:: ddma.core.StepRule
   :members: assumptions, to_dict
.. autofunction:: ddma.core.jump_choosers
.. autofunction:: ddma.core.register_jump_chooser
.. autofunction:: ddma.core.register_step_rule
.. autofunction:: ddma.core.step_rules
.. automodule:: ddma.core.finite_model.hybrid_finite
   :no-members:
.. autoclass:: ddma.core.ModeFlowBounds
   :members: flow_box, assumptions
.. autoclass:: ddma.core.ModeFlowBox
.. autoclass:: ddma.core.HybridAbstraction
   :members: relation, offsets, n_states, n_inputs, finite_transitions, state_of, cell_of, states_inside, restrict, as_abstraction
.. autoclass:: ddma.core.JumpInputPoints
   :members: concrete_inputs, to_dict
.. autoclass:: ddma.core.ModeCellMembership
   :members: abstract_state, contains, to_dict
.. autoclass:: ddma.core.OracleFlow
   :members: flow_box, period, assumptions
.. autoclass:: ddma.core.RateFlow
   :members: flow_box, tube_between, times_in, system, flow, assumptions
.. autofunction:: ddma.core.build_hybrid_abstraction

Static set-valued maps (roadmap M1.5):

.. automodule:: ddma.core.system.maps
   :no-members:
.. autoclass:: ddma.core.SetValuedMap
   :members: evaluate, sample_pairs, to_dict
.. autoclass:: ddma.core.UnknownMap
   :members: to_dict
.. autoclass:: ddma.core.ModelMap
   :members: bounds, to_dict

Model contract (roadmap M1.2):

.. automodule:: ddma.core.bound.dynamics
   :no-members:
.. autoclass:: ddma.core.PointDynamics
   :members: step
.. autoclass:: ddma.core.VectorField
   :members: rhs
.. autoclass:: ddma.core.SetDynamics
   :members: successors
.. autoclass:: ddma.core.BoxDynamics
   :members: successor_box
.. autoclass:: ddma.core.IntervalMap
   :members: box_bounds
.. autoclass:: ddma.core.FiniteDynamics
   :members: enabled, successors
.. autoclass:: ddma.core.MapDynamics
   :members: successor_box, successors, guarantee
.. autofunction:: ddma.core.as_box_dynamics
.. autofunction:: ddma.core.box_successors

Guarantees:

.. autoclass:: ddma.core.Guarantee
   :members: chain, all_assumptions, conditional, overall_confidence, describe
.. autoclass:: ddma.core.Assumption
.. autoclass:: ddma.core.Citation
.. autoclass:: ddma.core.ModelContainment
.. autoclass:: ddma.core.RelationHolds
.. autoclass:: ddma.core.SettlesAt
.. autoclass:: ddma.core.SpecificationSatisfied
.. autoclass:: ddma.core.SatisfiedForMostStates
.. autoclass:: ddma.core.ControlledInvariance
.. autoclass:: ddma.core.ClosedLoopSimulated
.. autoclass:: ddma.core.ReachSetInclusion
.. autoclass:: ddma.core.ValueBounds
.. autoclass:: ddma.core.SatisfiedWithProbability
.. autoclass:: ddma.core.ProbabilityError
.. autoclass:: ddma.core.ExpectedCost
.. autoclass:: ddma.core.CostBound
.. autoclass:: ddma.core.ErrorBound
.. autofunction:: ddma.core.estimated_bounds_assumptions

Relations:

.. autoclass:: ddma.core.Relation
   :members: kind_record, transfers
.. autoclass:: ddma.core.Precision
   :members: exact, per_step, at
.. autoclass:: ddma.core.Equal
.. autoclass:: ddma.core.Distance
.. autoclass:: ddma.core.OrderedOutputs
   :members: matches
.. autoclass:: ddma.core.Deviation
.. autoclass:: ddma.core.AtStep

Distances and precision values (core change "general distance"):

.. automodule:: ddma.core.relation.metrics
.. autoclass:: ddma.core.Metric
.. autoclass:: ddma.core.NormMetric
.. autoclass:: ddma.core.WeightedNorm
.. autoclass:: ddma.core.QuadraticNorm
.. autoclass:: ddma.core.PullbackMetric
.. autoclass:: ddma.core.DiscreteMetric
.. autoclass:: ddma.core.ProductMetric
.. autoclass:: ddma.core.FunctionMetric
.. autofunction:: ddma.core.metric
.. autofunction:: ddma.core.metric_from_dict
.. autoclass:: ddma.core.ErrorRange
   :members: contains, radius, exact
.. autoclass:: ddma.core.PerStep
   :members: at, horizon, exact

Coordinate frames and order cones (core change "frames and order cones"):

.. automodule:: ddma.core.geometry.frames
.. autoclass:: ddma.core.Frame
   :members: identity, linear, signs, from_maps, forward, inverse, jacobian, inverse_enclosure, compose, transfers, results, box_image, jacobian_bounds, pullback, precision_factor, transform_data, is_affine, bijective, has_inverse
.. autoclass:: ddma.core.FrameCell
   :members: contains, as_polytope, support, box_hull, sample
.. autoclass:: ddma.core.FramePartition
   :members: n_cells, covers, index_of, cell, frame_boxes, hull_boxes, cells_meeting, nonempty, cell_tests
.. autofunction:: ddma.core.cell_set_tests
.. autofunction:: ddma.core.induced_norm
.. automodule:: ddma.core.geometry.cones
.. autoclass:: ddma.core.OrderCone
   :members: standard, orthant, simplicial, from_generators, polyhedral, general, is_lattice, contains, leq, inf, sup, interval, frame
.. autofunction:: ddma.core.maps_cone

Controllers that read the state with an error (core requirement 1, CR-6):

.. automodule:: ddma.core.controller.observation
   :no-members:
.. autoclass:: ddma.core.Observation
   :members: of, exact, lossy, without, sensor_for, possible_states, possible_readings, chances, read, caveat, describe, to_dict
.. autofunction:: ddma.core.seen_by
.. autodata:: ddma.core.REACHED_AND_KNOWN

.. automodule:: ddma.core.controller.measurement
.. autoclass:: ddma.core.Measurement
.. autoclass:: ddma.core.BoxMeasurement
   :members: n_y, error_lo, error_hi, unmeasured, consistent_box, reading_box, box_range, reading_space, read, describe
.. autoclass:: ddma.core.MeasuredOracle
   :members: box_image, assumption
.. autofunction:: ddma.core.build_measured_abstraction
.. autoclass:: ddma.core.ReadingConsistency
   :members: abstract_states, contains, reading_cell
.. autofunction:: ddma.core.cells_inside
.. autofunction:: ddma.core.cells_meeting
.. autofunction:: ddma.core.label_readings
.. autoclass:: ddma.core.MeasuredController
   :members: guarantee, seen, cell, in_domain, knows_reached, allowed_inputs, closed_loop

Controllers that remember their readings (core requirement 1, CR-6, step 2):

.. automodule:: ddma.core.controller.losses
.. autoclass:: ddma.core.ReadingLosses
   :members: n_states, most_in_a_row, none, in_a_row, in_window, draw, allows, to_dict

.. automodule:: ddma.core.controller.knowledge
.. autofunction:: ddma.core.build_knowledge_abstraction
.. autoclass:: ddma.core.KnowledgeAbstraction
   :members: n_states, n_inputs, enabled, finite_transitions, boxes, inside, meeting, reading_cell, update, update_lost, relation, guarantee, method_parameters
.. autoclass:: ddma.core.KnowledgeController
   :members: guarantee, seen, start, observe, in_domain, knows_reached, choose, closed_loop, guaranteed

Controllers that act on an estimate of the state:

.. automodule:: ddma.core.controller.estimators
   :no-members:
.. autoclass:: ddma.core.Estimator
   :members: start, update, fitting, describe, to_dict
.. autoclass:: ddma.core.EstimateSensor
   :members: reading_box, read, to_dict
.. autoclass:: ddma.core.LastReading
   :members: start, update, fitting
.. autoclass:: ddma.core.BoundedErrorEstimator
   :members: start, update, fitting, assumption
.. autoclass:: ddma.core.LinearEstimator
   :members: design, start, update, fitting, next_estimates, error_after, settling_steps, assumption
.. autoclass:: ddma.core.KnowledgeEstimator
   :members: start, update, fitting
.. autofunction:: ddma.core.build_estimate_abstraction
.. autoclass:: ddma.core.EstimatingController
   :members: guarantee, start, observe, fitting, in_domain, knows_reached, choose, closed_loop

Symmetries (core requirement 11, CR-10):

.. automodule:: ddma.core.system.symmetry
.. autoclass:: ddma.core.Symmetry
   :members: act_state, act_input, act_disturbance, state_jacobian, image_box, representative, aligned, disturbance_cover, check_on_samples, assumption
.. autoclass:: ddma.core.TranslationSymmetry
.. autoclass:: ddma.core.PlanarRigidSymmetry
.. autoclass:: ddma.core.LinearSymmetry
   :members: check_linear
.. autoclass:: ddma.core.SymmetricOracle
   :members: box_image, assumption, enlarged, n_cached

Steps of different length (core requirement 3, CR-7; :doc:`../methods/janssens2025agile`):

.. automodule:: ddma.core.system.durations
   :no-members:
.. autoclass:: ddma.core.Durations
   :members: require_built, describe, to_dict
.. autofunction:: ddma.core.duration_choosers
.. autofunction:: ddma.core.register_duration_chooser
.. autofunction:: ddma.core.with_durations
.. autoclass:: ddma.core.StackedTransitions
   :members: part_of, input_durations
.. autofunction:: ddma.core.input_durations
.. autofunction:: ddma.core.step_durations
.. autofunction:: ddma.core.keep_clear

.. automodule:: ddma.methods.durations
   :no-members:
.. autoclass:: ddma.methods.durations.DurationGridAbstraction
.. autofunction:: ddma.methods.durations.stack_durations
.. autofunction:: ddma.methods.durations.build_duration_abstraction
.. autofunction:: ddma.methods.durations.clear_between_instants

Steps whose length the system decides (core part 11a; :doc:`../guides/time`):

.. automodule:: ddma.core.system.events
   :no-members:
.. autoclass:: ddma.core.EventRule
   :members: time, checks, describe, assumption
.. autoclass:: ddma.core.StepTrigger
   :members: holds, where, always, describe
.. autoclass:: ddma.core.StepView
.. autoclass:: ddma.core.ChangeTrigger
   :members: holds, where, before, always, describe
.. autoclass:: ddma.core.SetTrigger
   :members: holds, where, before, always, describe
.. autoclass:: ddma.core.RelativeErrorTrigger
   :members: holds, where, always, describe
.. autoclass:: ddma.core.AnyMoment
   :members: holds, where, always, describe
.. autofunction:: ddma.core.event_system
.. autoclass:: ddma.core.OracleTubes
   :members: tube_between, moved_between, assumptions, margin
.. autofunction:: ddma.core.event_steps
.. autoclass:: ddma.core.EventSteps

.. automodule:: ddma.methods.event_steps
   :no-members:
.. autoclass:: ddma.methods.event_steps.EventGridAbstraction
.. autofunction:: ddma.methods.event_steps.build_event_abstraction

Steps that end on the lines of a grid (:doc:`../methods/ding2023synthesis`):

.. automodule:: ddma.methods.event_lines
   :no-members:
.. autofunction:: ddma.methods.event_lines.build_line_abstraction
.. autoclass:: ddma.methods.event_lines.LineAbstraction
   :members: n_points, n_states, n_inputs, enabled, points, guarantee, cell_boxes, states_inside, state_of, restrict
.. autofunction:: ddma.methods.event_lines.reach_and_stay
.. autoclass:: ddma.methods.event_lines.LineController
   :members: guarantee, time_guarantee, inputs, fastest
.. autoclass:: ddma.methods.event_lines.LineTrigger
   :members: lines, holds, where, before, always, describe
.. autofunction:: ddma.methods.event_lines.line_system

Families of abstractions, answers yes / no / undecided, refine step (core requirement 9, CR-8):

.. automodule:: ddma.core.goal.answers
.. autoclass:: ddma.core.Answers
   :members: at, on, counts, undecided, counted, combine, guarantees, to_dict, describe
.. autoclass:: ddma.core.AnswerPiece
   :members: at, on, specification
.. autoclass:: ddma.core.AnswerConflict
.. autofunction:: ddma.core.answer_finite
.. autofunction:: ddma.core.held_system
.. autoclass:: ddma.core.NoController
.. automodule:: ddma.core.finite_model.families
.. autoclass:: ddma.core.FamilyMember
   :members: gives, answers
.. autoclass:: ddma.core.AbstractionFamily
   :members: member, add, answers
.. autoclass:: ddma.core.FamilyController
   :members: candidates, domain_at, reset, step, guarantee
.. autofunction:: ddma.core.refine_until_decided
.. autofunction:: ddma.core.split_cells
.. autofunction:: ddma.core.split_near_decided
.. autofunction:: ddma.core.split_grid
.. autoclass:: ddma.core.RefinementRun
   :members: counts
.. autoclass:: ddma.core.RefinementRound

Systems with a step counter:

.. automodule:: ddma.core.system.stepcount
.. autoclass:: ddma.core.StepCounted
   :members: output, step
.. autofunction:: ddma.core.with_step_counter

Systems with a clock, and distances that forgive small delays:

.. automodule:: ddma.core.relation.delays
   :no-members:

.. autoclass:: ddma.core.Clocked
   :members: output, step, period
.. autofunction:: ddma.core.with_clock
.. autoclass:: ddma.core.TimeTolerance
   :members:
.. autoclass:: ddma.core.TimedError
   :members: exact
.. autoclass:: ddma.core.TimedOutputs
   :members: matches

Witnesses:

.. autoclass:: ddma.core.Identity
.. autoclass:: ddma.core.CellMembership
.. autoclass:: ddma.core.CornerOrder
   :members: contains
.. autoclass:: ddma.core.BallWitness
   :members: related, distance, halfwidths, contains
.. autoclass:: ddma.core.ComposedWitness
.. autoclass:: ddma.core.SameInput
.. autoclass:: ddma.core.CellInputs
.. autoclass:: ddma.core.OrderedInputPoints
.. autoclass:: ddma.core.StateInputPoints
.. autoclass:: ddma.core.ComposedInterface
.. autoclass:: ddma.core.RelationKind
.. autofunction:: ddma.core.relation_kind
.. autofunction:: ddma.core.relation_kinds
.. autofunction:: ddma.core.register_relation_kind
.. autoclass:: ddma.core.Player
.. autofunction:: ddma.core.register_transfer
.. autofunction:: ddma.core.registered_transfers
.. autoclass:: ddma.core.RelationError

Abstractions:

.. autoclass:: ddma.core.Abstraction
   :members: guarantee, conditional, overall_confidence, all_assumptions, describe
.. autoclass:: ddma.core.Method
.. autofunction:: ddma.core.compose

.. autoclass:: ddma.core.ChainError

.. autoclass:: ddma.core.ChainTransfer

.. autoclass:: ddma.core.ChainRule
   :members: unmet

.. autofunction:: ddma.core.chain_rule

.. autofunction:: ddma.core.chain_rules

.. autofunction:: ddma.core.register_chain_rule

.. autofunction:: ddma.core.refused_chain_reason

.. py:data:: ddma.core.CHAIN_REQUIREMENTS

   Named side conditions of chain rules: ``name -> (test(inner, outer), reason)``
   (``inner_two_sided``, ``deterministic_concrete``, ``one_output_metric``,
   ``continuous_time_middle``); a rule lists the names it needs in ``requires``.

Controller refinement and the relation falsifier (M1.1b):

.. autofunction:: ddma.core.refine
.. automodule:: ddma.core.relation.coverage
.. autoclass:: ddma.core.MostStates
.. autofunction:: ddma.core.success_probability
.. autofunction:: ddma.core.most_states_guarantee
.. autofunction:: ddma.core.refinable_kinds
.. autoclass:: ddma.core.AbstractController
.. autoclass:: ddma.core.RefinedController
   :members: relation, abstract_state, start, answers, choose, update, closed_loop
.. autofunction:: ddma.core.tracking_controller
.. autoclass:: ddma.core.TrackingController
   :members: start, contains, choose, update, closed_loop
.. autofunction:: ddma.core.check_relation
.. autoclass:: ddma.core.relation.falsify.Game
   :members: relation, functional, related, related_next, violate
.. autoclass:: ddma.core.FalsificationReport
   :members: refuted, describe
.. autoclass:: ddma.core.Counterexample

Benchmark suite (``ddma.benchmarks``)
-------------------------------------

.. automodule:: ddma.benchmarks
   :no-members:

.. autofunction:: ddma.benchmarks.get

.. autofunction:: ddma.benchmarks.ids

.. autofunction:: ddma.benchmarks.all_benchmarks

.. autoclass:: ddma.benchmarks.Benchmark
   :members: sample_data, sample_transitions

.. autofunction:: ddma.benchmarks.System

``ddma.benchmarks.Box`` and ``ddma.benchmarks.FiniteSet`` are the core sets
:class:`ddma.core.Box` and :class:`ddma.core.FiniteSet` (roadmap M1.5).

.. autoclass:: ddma.benchmarks.Noise
   :members: kind, sample

.. autoclass:: ddma.benchmarks.Specification

.. autofunction:: ddma.benchmarks.register_spec_kind

.. autofunction:: ddma.benchmarks.spec_kinds

.. autoclass:: ddma.benchmarks.Source

Safe envelopes without a grid (``ddma.methods.invariance``)
-----------------------------------------------------------

.. automodule:: ddma.methods.invariance
   :no-members:

.. currentmodule:: ddma

.. autofunction:: monotone_envelope

.. autofunction:: embedding_envelope

.. autoclass:: MonotoneEnvelope

.. autoclass:: BoxEnvelope

.. autofunction:: ddma.methods.invariance.maximal_points

.. autofunction:: ddma.methods.invariance.max_min_cones

Assumption monitor
------------------

.. automodule:: ddma.monitor
   :no-members:

.. currentmodule:: ddma

.. autofunction:: check_data

.. autoclass:: ddma.monitor.DataCheck

.. autoclass:: AssumptionMonitor

.. autoclass:: Violation

.. autofunction:: ddma.monitor.slopes_from_signs

Reinforcement learning (``ddma.tools.rl``)
------------------------------------------

Needs ``gymnasium`` (``pip install "ddma[rl]"``).

.. automodule:: ddma.tools.rl
   :no-members:

.. currentmodule:: ddma

.. autoclass:: ddma.tools.rl.SafetyFilterWrapper

.. autoclass:: ddma.tools.rl.CruiseControlEnv

Threads and backends
--------------------

.. autofunction:: set_num_threads

.. autofunction:: get_num_threads

.. autofunction:: openmp_available

.. autofunction:: compiled_backend_available

Plotting (``ddma.plotting``)
----------------------------

Needs ``matplotlib``.

.. automodule:: ddma.plotting
   :members:

Method catalogue (``ddma.catalogue``)
-------------------------------------

.. automodule:: ddma.catalogue
   :no-members:

.. autofunction:: ddma.catalogue.register
.. autofunction:: ddma.catalogue.methods
.. autofunction:: ddma.catalogue.get_method
.. autofunction:: ddma.catalogue.unregister

.. autoclass:: ddma.catalogue.MethodEntry

.. autoclass:: ddma.catalogue.Outcome

.. autoclass:: ddma.catalogue.GuaranteeSummary
   :members: kind, status, describe, from_guarantee

.. autoclass:: ddma.catalogue.Complexity
.. autoclass:: ddma.catalogue.ComplexityStep

Capabilities of a result (optional protocols):

.. autoclass:: ddma.catalogue.BoxBounds
.. autoclass:: ddma.catalogue.Membership
.. autoclass:: ddma.catalogue.StaticController
.. autoclass:: ddma.catalogue.Answering
.. autoclass:: ddma.catalogue.BatchController
.. autoclass:: ddma.catalogue.MemoryController
.. autoclass:: ddma.catalogue.AnyOf
.. autoclass:: ddma.catalogue.ValueSet
.. autoclass:: ddma.catalogue.ControllerProvider

Comparison harness (``ddma.comparison``)
----------------------------------------

.. automodule:: ddma.comparison
   :no-members:

.. autofunction:: ddma.comparison.compare

.. autofunction:: ddma.comparison.run_method

.. autofunction:: ddma.comparison.register

``Outcome``, ``GuaranteeSummary``, ``Complexity``, ``MethodEntry`` and the capability
protocols of a result are the catalogue's (:mod:`ddma.catalogue`, below), re-exported here.
:func:`ddma.comparison.register` is :func:`ddma.catalogue.register` that also refuses a task
the harness does not know.

``ddma.comparison.Citation`` is :class:`ddma.core.Citation`.

.. autoclass:: ddma.comparison.Budget

.. autofunction:: ddma.comparison.with_sample_limit

.. autoclass:: ddma.comparison.Context
   :members: data, rng

.. autoclass:: ddma.comparison.Results
   :members:

.. autofunction:: ddma.comparison.answer_metrics

.. autoclass:: ddma.comparison.Run
   :members: as_dict

Stored results:

.. autoclass:: ddma.comparison.ResultStore
   :members:

.. autoclass:: ddma.comparison.StoredRun
   :members:

.. autoclass:: ddma.comparison.Codec
.. autofunction:: ddma.comparison.register_codec
.. autofunction:: ddma.comparison.codecs
.. autoclass:: ddma.comparison.GridWinningSet
   :members:
.. autofunction:: ddma.comparison.run_key
.. autofunction:: ddma.comparison.key_components
.. autofunction:: ddma.comparison.register_execution_option
.. autofunction:: ddma.comparison.provenance

Figures (``ddma.comparison.figures``):

.. automodule:: ddma.comparison.figures
   :members: plot_sets, plot_scores, projected_fraction, style, method_color, method_label

.. autoclass:: ddma.comparison.Task

.. autoclass:: ddma.comparison.Metric

.. autoclass:: ddma.comparison.Knowledge
.. autoclass:: ddma.comparison.FlowBounds
.. autofunction:: ddma.comparison.sampled_entry
.. autofunction:: ddma.comparison.register_sampler

Checks between sampling instants (option ``between_samples``; see :doc:`../guides/time`):

.. autofunction:: ddma.comparison.register_between_samples
.. autofunction:: ddma.comparison.between_samples_checks
.. autofunction:: ddma.comparison.register_stay_in
.. autofunction:: ddma.comparison.stay_in

.. autofunction:: ddma.comparison.knowledge

.. autofunction:: ddma.comparison.register_knowledge

.. autofunction:: ddma.comparison.unregister_knowledge

.. autofunction:: ddma.comparison.flips

.. autofunction:: ddma.comparison.methods

.. autofunction:: ddma.comparison.get_method

.. autofunction:: ddma.comparison.unregister

.. autofunction:: ddma.comparison.tasks

.. autofunction:: ddma.comparison.metrics

.. autofunction:: ddma.comparison.register_task

.. autofunction:: ddma.comparison.register_metric

.. autofunction:: ddma.comparison.default_budget

Overlapping subsystems (``ddma.methods.overlapping``)
-----------------------------------------------------

Safety control of a large system by small abstractions that may model the same states (Meyer et al.
2018; R-0158); see :doc:`../methods/meyer2018compositional`.

.. automodule:: ddma.methods.overlapping
   :no-members:

.. autoclass:: ddma.methods.overlapping.Subsystem
.. autoclass:: ddma.methods.overlapping.Decomposition
   :members: centralized, overlaps, without_overlap, coarsening
.. autofunction:: ddma.methods.overlapping.decompose_by_influence
.. autoclass:: ddma.methods.overlapping.MixedMonotoneImage
   :members: box_image, assumption
.. autofunction:: ddma.methods.overlapping.overlapping_abstraction
.. autoclass:: ddma.methods.overlapping.OverlappingAbstraction
   :members: n_pairs, n_transitions, safety, compose, guarantee
.. autoclass:: ddma.methods.overlapping.SubsystemAbstraction
   :members: leaves, transitions, n_states, safety
.. autoclass:: ddma.methods.overlapping.OverlappingController
   :members: contains, safe_input, safe_inputs, allowed_values, n_winning, winning_fraction, domain, guarantee
