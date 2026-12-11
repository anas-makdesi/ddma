Python
======

Everything below is importable from ``ddma`` unless the section names a submodule.

.. currentmodule:: ddma

Data and partitions
-------------------

.. autoclass:: RectangularPartition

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

Model-based growth-bound abstractions (``ddma.symbolic``)
---------------------------------------------------------

Method of Reissig, Weber and Rungger 2017 (feedback refinement relations, growth bound of
Thm. VIII.5); see :doc:`../methods/reissig2017`.

.. automodule:: ddma.symbolic
   :no-members:

.. autofunction:: ddma.symbolic.lipschitz_matrix
.. autoclass:: ddma.symbolic.LipschitzGrowthBound
   :members: matrix, matrices, assumption
   :special-members: __call__
.. autofunction:: ddma.symbolic.flow_bound_growth
.. autofunction:: ddma.symbolic.grid_partition
.. autofunction:: ddma.symbolic.build_abstraction
.. autofunction:: ddma.symbolic.build_box_abstraction
.. autoclass:: ddma.symbolic.GridAbstraction
   :members: n_transitions, successor_cells, pair_boxes, guarantee, n_states, n_inputs

Mixed-monotone abstractions (``ddma.mixed_monotone``)
------------------------------------------------------

Method of Coogan and Arcak 2015 (decomposition functions, two-point box images, interval
finite state abstractions); see :doc:`../methods/coogan2015`.

.. automodule:: ddma.mixed_monotone
   :no-members:

.. autoclass:: ddma.mixed_monotone.DecompositionFunction
   :members: box_image, assumption, n_boxes
   :special-members: __call__
.. autofunction:: ddma.mixed_monotone.sign_stable_decomposition
.. autofunction:: ddma.mixed_monotone.signs_from_jacobian_bounds
.. autofunction:: ddma.mixed_monotone.build_mixed_monotone_abstraction
.. autofunction:: ddma.mixed_monotone.safety_controller
.. autoclass:: ddma.mixed_monotone.MixedMonotoneSafetyController
   :members: guarantee
.. autofunction:: ddma.mixed_monotone.is_stuttering
.. autofunction:: ddma.mixed_monotone.stuttering_cells

Bounded-derivative abstraction of a known map (``ddma.jacobian_image``)
-----------------------------------------------------------------------

The bounded-derivative over-approximation of the thesis (Ch. 3, Sec. 3.1.2) with the map
known: box images from Jacobian bounds of any sign, grid abstractions; see
:doc:`../methods/makdesi2023bounded`.

.. automodule:: ddma.jacobian_image
   :no-members:

.. autoclass:: ddma.jacobian_image.JacobianBoundImage
   :members: box_image, guarantee, assumption
.. autofunction:: ddma.jacobian_image.build_jacobian_bound_abstraction
.. autofunction:: ddma.jacobian_image.safety_controller

Outside reachability tools (``ddma.reach_tools``)
-------------------------------------------------

CORA (MATLAB) and JuliaReach (Julia) as successor oracles; see
:doc:`../methods/outside-reachability-tools`.

.. automodule:: ddma.reach_tools
   :no-members:

.. autoclass:: ddma.reach_tools.VectorFieldExpression
   :members: n_x, key, julia_function, matlab_handle, check
.. autoclass:: ddma.reach_tools.CORAOracle
   :members: box_image, assumption, parameters
.. autoclass:: ddma.reach_tools.JuliaReachOracle
   :members: box_image, assumption, parameters
.. autofunction:: ddma.reach_tools.oracle_from_system
.. autofunction:: ddma.reach_tools.abstraction_from_system
.. autofunction:: ddma.reach_tools.known_expression
.. autofunction:: ddma.reach_tools.cora_available
.. autofunction:: ddma.reach_tools.juliareach_available
.. autofunction:: ddma.reach_tools.setup_juliareach

Grid-free reach tubes of linear systems (the tools as verifiers); see
:doc:`../methods/grid-free-verification`.

.. automodule:: ddma.reach_tools.tubes
   :no-members:

.. autofunction:: ddma.reach_tools.cora_linear_tube
.. autofunction:: ddma.reach_tools.juliareach_linear_tube
.. autoclass:: ddma.reach_tools.OutputTube
   :members: n_sets, covers, at_instants, overall, plus_box
.. autofunction:: ddma.reach_tools.tubes.tube_session

Outside abstraction tools (``ddma.abstraction_tools``)
------------------------------------------------------

SCOTS v0.2 through its own files: abstractions and controllers in and out of ddma, SCOTS as
an outside game solver; see :doc:`../methods/scots`.

.. automodule:: ddma.abstraction_tools.scots
   :no-members:

.. autoclass:: ddma.abstraction_tools.scots.UniformGrid
   :members: scots, from_partition, shape, size, partition, points, to_ddma, to_scots
.. autoclass:: ddma.abstraction_tools.scots.TransitionFunction
   :members: n_transitions, check, triples, from_triples
.. autoclass:: ddma.abstraction_tools.scots.WinningDomain
   :members: mask, allowed
.. autofunction:: ddma.abstraction_tools.scots.import_abstraction
.. autofunction:: ddma.abstraction_tools.scots.export_abstraction
.. autofunction:: ddma.abstraction_tools.scots.solve_with_scots
.. autofunction:: ddma.abstraction_tools.scots.run_vehicle
.. autofunction:: ddma.abstraction_tools.scots.build_drivers
.. autofunction:: ddma.abstraction_tools.scots.driver_path
.. autofunction:: ddma.abstraction_tools.scots.read_scs
.. autofunction:: ddma.abstraction_tools.scots.write_scs
.. autofunction:: ddma.abstraction_tools.scots.read_transition_function
.. autofunction:: ddma.abstraction_tools.scots.write_transition_function
.. autofunction:: ddma.abstraction_tools.scots.read_uniform_grid
.. autofunction:: ddma.abstraction_tools.scots.write_uniform_grid
.. autofunction:: ddma.abstraction_tools.scots.read_winning_domain
.. autofunction:: ddma.abstraction_tools.scots.read_controller

Interval reachability and successor oracles (``ddma.interval_reachability``, ``ddma.oracles``)
------------------------------------------------------------------------------------------------

Methods of Meyer, Devonport and Arcak (TIRA, HSCC 2019; book 2021) as successor oracles, and
the grid abstraction built from any oracle; see :doc:`../methods/meyer2021interval`.

.. automodule:: ddma.oracles
   :no-members:

.. autoclass:: ddma.oracles.SuccessorOracle
.. autofunction:: ddma.oracles.oracle_guarantee
.. autofunction:: ddma.oracles.build_oracle_abstraction
.. autoclass:: ddma.oracles.SetOracle
.. autofunction:: ddma.oracles.refine_with_sets

.. automodule:: ddma.interval_reachability
   :no-members:

.. autoclass:: ddma.interval_reachability.JacobianBounds
.. autofunction:: ddma.interval_reachability.decomposition_points
.. autoclass:: ddma.interval_reachability.MonotoneReachability
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.interval_reachability.orthant_signs
.. autoclass:: ddma.interval_reachability.MixedMonotoneReachability
   :members: box_image, decomposition, assumption, guarantee
.. autoclass:: ddma.interval_reachability.SampledDataMixedMonotone
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.interval_reachability.sensitivity_bounds_interval
.. autofunction:: ddma.interval_reachability.sensitivity_bounds_sampled
.. autoclass:: ddma.interval_reachability.GrowthBoundReachability
   :members: box_image, assumption, guarantee
.. autofunction:: ddma.interval_reachability.ode_flow
.. autofunction:: ddma.interval_reachability.select_method

Data-driven growth bounds (``ddma.growth_bound``)
-------------------------------------------------

Method of Ajeleye, Lavaei and Zamani 2023 (roadmap M2.1); see
:doc:`../methods/ajeleye2023`.

.. automodule:: ddma.growth_bound
   :no-members:

.. autoclass:: ddma.growth_bound.LipschitzBounds
   :members: assumption
.. autofunction:: ddma.growth_bound.subcell_points
.. autofunction:: ddma.growth_bound.bias_term
.. autofunction:: ddma.growth_bound.fit_growth_matrix
.. autofunction:: ddma.growth_bound.growth_bound
.. autofunction:: ddma.growth_bound.growth_bound_samples
.. autofunction:: ddma.growth_bound.build_growth_bound_abstraction
.. autoclass:: ddma.growth_bound.GrowthBoundAbstraction
   :members: n_transitions, finite_system, guarantee, relation, n_states, n_inputs, cells_inside
.. autofunction:: ddma.growth_bound.safety_controller
.. autoclass:: ddma.growth_bound.GrowthBoundController
   :members: guarantee
.. autofunction:: ddma.growth_bound.grid_coefficients
.. autofunction:: ddma.growth_bound.optimal_grid
.. autofunction:: ddma.growth_bound.optimise_grid
.. autoclass:: ddma.growth_bound.GridChoice
   :members: widths, predicted, sources

Scenario growth bounds (``ddma.scenario_growth``)
-------------------------------------------------

Method of Kazemi, Majumdar, Salamati, Soudjani and Wooding 2024 (roadmap M2.3); see
:doc:`../methods/kazemi2024`.

.. automodule:: ddma.scenario_growth
   :no-members:

.. autoclass:: ddma.scenario_growth.FlowLipschitz
   :members: assumption
.. autofunction:: ddma.scenario_growth.binomial_tail
.. autofunction:: ddma.scenario_growth.scenario_sample_size
.. autofunction:: ddma.scenario_growth.scenario_violation_confidence
.. autofunction:: ddma.scenario_growth.pair_failure_bound
.. autofunction:: ddma.scenario_growth.pair_sample_size
.. autofunction:: ddma.scenario_growth.sample_dimension
.. autofunction:: ddma.scenario_growth.ball_radius_for_probability
.. autofunction:: ddma.scenario_growth.scenario_margin
.. autofunction:: ddma.scenario_growth.sample_cell
.. autofunction:: ddma.scenario_growth.fit_scenario_growth
.. autofunction:: ddma.scenario_growth.estimate_flow_lipschitz
.. autofunction:: ddma.scenario_growth.build_scenario_abstraction
.. autoclass:: ddma.scenario_growth.ScenarioGrowthAbstraction
   :members: n_transitions, finite_system, guarantee, relation, n_states, n_inputs

Other bound estimators (``ddma.bound_estimators``)
--------------------------------------------------

Estimators of Jacobian, Lipschitz and disturbance bounds from data used or cited by other
data-driven methods; see :doc:`../methods/bound-estimators`.

.. automodule:: ddma.bound_estimators
   :no-members:

.. autoclass:: ddma.bound_estimators.BoundEstimate
   :members: violation
.. autofunction:: ddma.bound_estimators.estimate_jacobian_box
.. autofunction:: ddma.bound_estimators.max_slope_lipschitz
.. autofunction:: ddma.bound_estimators.evt_lipschitz
.. autofunction:: ddma.bound_estimators.local_disturbance
.. autofunction:: ddma.bound_estimators.lipschitz_jacobian_box
.. autofunction:: ddma.bound_estimators.scenario_violation
.. autofunction:: ddma.bound_estimators.matching_pairs
.. autofunction:: ddma.bound_estimators.near_pairs

Output ranges of linear systems (``ddma.reachability``)
--------------------------------------------------------

.. automodule:: ddma.reachability
   :no-members:

.. autofunction:: ddma.reachability.linear_output_range
.. autoclass:: ddma.reachability.OutputRange
   :members:

Reduced-order models (``ddma.reduction``)
-----------------------------------------

Balanced truncation with a peak error bound, related by an approximate bisimulation (Tran
et al. 2017; R-0030); see :doc:`../methods/tran2017order`.

.. automodule:: ddma.reduction
   :no-members:

.. autofunction:: ddma.reduction.balanced_truncation
.. autoclass:: ddma.reduction.BalancedTruncation
   :members: pairing, error_system, peak_error_bound, as_abstraction, continuous
.. autofunction:: ddma.reduction.peak_error_bound
.. autofunction:: ddma.reduction.error_range
.. autofunction:: ddma.reduction.tran2017_bound
.. autoclass:: ddma.reduction.PeakErrorBound
.. autofunction:: ddma.reduction.hankel_singular_values

Approximate bisimulation by bisimulation functions (``ddma.approximate_bisimulation``)
--------------------------------------------------------------------------------------

Truncated quadratic bisimulation functions of constrained linear systems, the precision game
and projections (Girard and Pappas 2007; R-0040); see :doc:`../methods/girard2007constrained`.

.. automodule:: ddma.approximate_bisimulation
   :no-members:

.. autofunction:: ddma.approximate_bisimulation.approximate_bisimulation
.. autofunction:: ddma.approximate_bisimulation.bisimulation_function
.. autofunction:: ddma.approximate_bisimulation.initial_precision
.. autofunction:: ddma.approximate_bisimulation.projection
.. autofunction:: ddma.approximate_bisimulation.projection_bisimulation
.. autofunction:: ddma.approximate_bisimulation.spectral_projection
.. autofunction:: ddma.approximate_bisimulation.max_quadratic_on_box
.. autoclass:: ddma.approximate_bisimulation.ApproximateBisimulation
   :members: delta, time, as_abstraction
.. autoclass:: ddma.approximate_bisimulation.BisimulationFunction
   :members: M, value
.. autoclass:: ddma.approximate_bisimulation.Projection
   :members: order
.. autoclass:: ddma.approximate_bisimulation.LevelSetWitness
   :members: contains

Hierarchical control through approximate simulation (``ddma.hierarchical_control``)
------------------------------------------------------------------------------------

Simulation functions, linear interfaces and abstraction maps for continuous-time linear
systems (Girard and Pappas 2009; R-0041); see :doc:`../methods/girard2009hierarchical`.

.. automodule:: ddma.hierarchical_control
   :no-members:

.. autofunction:: ddma.hierarchical_control.abstract_system
.. autofunction:: ddma.hierarchical_control.abstraction_map_conditions
.. autofunction:: ddma.hierarchical_control.invariant_abstraction_map
.. autofunction:: ddma.hierarchical_control.matching_residuals
.. autofunction:: ddma.hierarchical_control.simulation_function
.. autofunction:: ddma.hierarchical_control.simulate
.. autofunction:: ddma.hierarchical_control.invariant_reduction
.. autoclass:: ddma.hierarchical_control.HierarchicalDesign
   :members: as_abstraction
.. autoclass:: ddma.hierarchical_control.SimulationFunction
   :members: M, rate, value, gamma, output_bound, input_bound
.. autoclass:: ddma.hierarchical_control.AbstractionMap
   :members: invariant, relate, abstract_input
.. autoclass:: ddma.hierarchical_control.LinearInterface
   :members: concrete_inputs

Compositional abstraction of networks (``ddma.compositional``)
---------------------------------------------------------------

Storage functions of subsystem pairs composed by a dissipativity condition into a simulation
function of the network (Zamani and Arcak 2018; R-0046); see
:doc:`../methods/zamani2018compositional`.

.. automodule:: ddma.compositional
   :no-members:

.. autoclass:: ddma.compositional.LinearSubsystem
.. autofunction:: ddma.compositional.interconnect
.. autofunction:: ddma.compositional.abstract_subsystem
.. autofunction:: ddma.compositional.storage_function
.. autofunction:: ddma.compositional.abstract_coupling
.. autofunction:: ddma.compositional.compose
.. autofunction:: ddma.compositional.simulate
.. autoclass:: ddma.compositional.StorageFunction
   :members: P, value
.. autoclass:: ddma.compositional.NetworkSimulationFunction
   :members: value, level, output_bound, as_abstraction

Optimized cell shapes (``ddma.cell_shape``)
-------------------------------------------

Predicted number of transitions of a growth-bound grid abstraction and the cell aspect ratio
that minimises it at a fixed cell volume (Weber, Rungger and Reissig 2017); see
:doc:`../methods/weber2017optimized`.

.. automodule:: ddma.cell_shape
   :no-members:

.. autofunction:: ddma.cell_shape.size_coefficients
.. autofunction:: ddma.cell_shape.growth_bound_coefficients
.. autofunction:: ddma.cell_shape.predicted_successors
.. autofunction:: ddma.cell_shape.predicted_transitions
.. autofunction:: ddma.cell_shape.optimal_cell_widths
.. autoclass:: ddma.cell_shape.CellShape
.. autofunction:: ddma.cell_shape.cells_for_widths
.. autofunction:: ddma.cell_shape.is_irreducible
.. autofunction:: ddma.cell_shape.bordered_matrix
.. autofunction:: ddma.cell_shape.has_unique_optimum
.. autofunction:: ddma.cell_shape.unique_optimum_from_growth
.. autofunction:: ddma.cell_shape.unclipped_successor_counts

Multi-layered abstraction-based controller synthesis (``ddma.multilayer``)
--------------------------------------------------------------------------

Dyadic layers of growth-bound abstractions with sampling times :math:`2^{l-1}\underline\tau`,
eager and lazy safety and reach-avoid synthesis (Hsu, Majumdar, Mallik and Schmuck 2018;
R-0047); see :doc:`../methods/hsu2018multilayered`.

.. automodule:: ddma.multilayer
   :no-members:

.. autoclass:: ddma.multilayer.MultiLayerAbstraction
   :members: compute, compute_all, cpre, cooperative_pre, down, up, duration, guarantee
.. autofunction:: ddma.multilayer.multilayer_safety
.. autofunction:: ddma.multilayer.multilayer_reach_avoid
.. autoclass:: ddma.multilayer.MultiLayerController
   :members: hold, verify, cell_entry, winning_fraction, layer_shares, guarantee

Lazy safety synthesis for monotone systems (``ddma.lazy_monotone``)
-------------------------------------------------------------------

Lazy predecessors on the basis of lower-closed sets, domain with the minimal inputs and
maximal controller input by input, for a monotone system and a lower-closed safe set
(Ivanova, Saoud and Girard 2022); see :doc:`../methods/ivanova2022lazy`.

.. automodule:: ddma.lazy_monotone
   :no-members:

.. autoclass:: ddma.lazy_monotone.MonotoneCornerModel
   :members: upper_image, successor_box, assumption, guarantee
.. autoclass:: ddma.lazy_monotone.LazyMonotoneSafety
   :members: safe_cells, successor_cell, cell_of, maximal, pre, domain, maximal_controller, compact, classical, solve
.. autoclass:: ddma.lazy_monotone.MonotoneSafetyResult
   :members: winning_fraction, contains, allowed_inputs, safe_input, guarantee
.. autofunction:: ddma.lazy_monotone.lazy_monotone_safety

Piecewise-affine control abstractions (``ddma.pwa_control``)
------------------------------------------------------------

Control transition systems of piecewise-affine systems with polytope regions, robust and
stuttering inputs, and LTL control through a deterministic automaton (Yordanov et al. 2012,
as presented in Belta, Yordanov and Aydin Gol 2017, Ch. 9; R-0048); see
:doc:`../methods/yordanov2012temporal`.

.. automodule:: ddma.pwa_control
   :no-members:

.. autoclass:: ddma.pwa_control.PWASystem
   :members: from_grid, n_regions, n_x, n_u, region_of, step, post_set
.. autoclass:: ddma.pwa_control.ControlInput
.. autoclass:: ddma.pwa_control.PWAControlAbstraction
   :members: inputs_at, guarantee
.. autofunction:: ddma.pwa_control.control_abstraction
.. autoclass:: ddma.pwa_control.PWAController
   :members: letter, start, input, simulate, guarantee
.. autofunction:: ddma.pwa_control.synthesize

Symbolic models of incrementally stable systems (``ddma.incremental_stability``)
---------------------------------------------------------------------------------

Lattice symbolic models approximately (bi)similar to incrementally stable nonlinear systems,
with quadratic incremental Lyapunov functions from Jacobian bounds (Pola, Girard and Tabuada
2008; Tabuada 2009 Thm. 11.26; R-0042); see :doc:`../methods/pola2008approximately`.

.. automodule:: ddma.incremental_stability
   :no-members:

.. autofunction:: ddma.incremental_stability.incremental_certificate
.. autofunction:: ddma.incremental_stability.interval_vertices
.. autofunction:: ddma.incremental_stability.build_symbolic_model
.. autofunction:: ddma.incremental_stability.safety_controller
.. autoclass:: ddma.incremental_stability.IncrementalCertificate
   :members: alpha_lo, alpha_hi, gamma, norm, step_factor, input_term, max_eta, min_epsilon
.. autoclass:: ddma.incremental_stability.SymbolicModel
   :members: n_states, n_inputs, index_of, relation, guarantee, is_published
.. autoclass:: ddma.incremental_stability.SafetyController
   :members: contains, safe_input, n_winning, guarantee

Symbolic models of stable linear systems with disturbances (``ddma.linear_symbolic``)
--------------------------------------------------------------------------------------

Lattice symbolic models with control and disturbance labels, alternatingly approximately
bisimilar to stable linear systems (Pola and Tabuada 2009 Thm. 5.2; R-0043); see
:doc:`../methods/pola2009symbolic`.

.. automodule:: ddma.linear_symbolic
   :no-members:

.. autofunction:: ddma.linear_symbolic.build_linear_symbolic_model
.. autofunction:: ddma.linear_symbolic.linear_safety_controller
.. autofunction:: ddma.linear_symbolic.one_step_controller
.. autofunction:: ddma.linear_symbolic.disturbance_box
.. autofunction:: ddma.linear_symbolic.contraction_factor
.. autofunction:: ddma.linear_symbolic.perron_scale
.. autoclass:: ddma.linear_symbolic.LinearSymbolicModel
   :members: n_states, n_controls, n_disturbances, to_z, flat, successors, relation, guarantee, is_published
.. autoclass:: ddma.linear_symbolic.LinearSafetyController
   :members: contains, input_sequence, safe_input, n_winning, guarantee

Symbolic models of incrementally stable switched systems (``ddma.switched_symbolic``)
---------------------------------------------------------------------------------------

Lattice symbolic models approximately bisimilar to incrementally stable switched systems,
with a common incremental Lyapunov function or one per mode with a dwell time (Girard, Pola
and Tabuada 2010 Thm. 4.1, 4.2; R-0044); see :doc:`../methods/girard2010approximately`.

.. automodule:: ddma.switched_symbolic
   :no-members:

.. autofunction:: ddma.switched_symbolic.switched_certificate
.. autofunction:: ddma.switched_symbolic.affine_flow
.. autofunction:: ddma.switched_symbolic.build_switched_model
.. autofunction:: ddma.switched_symbolic.switched_safety_controller
.. autoclass:: ddma.switched_symbolic.SwitchedCertificate
   :members: n_modes, common, rate, alpha_lo, alpha_hi, gamma, mu, norm, step_factor, min_dwell, max_eta, min_epsilon, levels, incremental
.. autoclass:: ddma.switched_symbolic.SwitchedSymbolicModel
   :members: n_states, n_points, n_modes, records_mode, index_of, levels, relation, guarantee, is_published
.. autoclass:: ddma.switched_symbolic.CommonSafetyController
   :members: contains, witness, safe_input, lazy_mode, n_winning, guarantee
.. autoclass:: ddma.switched_symbolic.DwellSafetyController
   :members: contains, witness, next_mode, n_winning, guarantee

Certificates (``ddma.certificates``)
------------------------------------

Quadratic certificates from linear matrix inequalities (Lyapunov equation or SDP), always
checked independently.

.. automodule:: ddma.certificates
   :no-members:

.. autofunction:: ddma.certificates.quadratic_decay_certificate
.. autofunction:: ddma.certificates.check_quadratic_decay
.. autofunction:: ddma.certificates.sdp_available
.. autofunction:: ddma.certificates.positive_part
.. autoclass:: ddma.certificates.QuadraticCertificate
   :members: norm, factor
.. autoexception:: ddma.certificates.CertificateError

Control through a reduced model (``ddma.reduced_control``)
----------------------------------------------------------

Reduced model as controller memory, specification shrunk by the per-step error range,
finite-horizon synthesis on a grid (R-0036); see :doc:`../methods/reduced-control`.

.. automodule:: ddma.reduced_control
   :no-members:

.. autofunction:: ddma.reduced_control.control_through_reduction
.. autofunction:: ddma.reduced_control.full_state_horizon
.. autofunction:: ddma.reduced_control.balanced_reduction
.. autofunction:: ddma.reduced_control.error_range
.. autofunction:: ddma.reduced_control.state_range
.. autofunction:: ddma.reduced_control.steady_state
.. autofunction:: ddma.reduced_control.build_reduced_abstraction
.. autofunction:: ddma.reduced_control.output_masks
.. autoclass:: ddma.reduced_control.ReducedModel
   :members:
.. autoclass:: ddma.reduced_control.ReducedModelController
   :members:
.. autoclass:: ddma.reduced_control.StateFeedbackHorizonController
   :members:
.. autoclass:: ddma.reduced_control.ReducedControlResult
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

How the data were drawn (core change 9; see :doc:`../guides/data`):

.. automodule:: ddma.core.sampling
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
.. autoclass:: ddma.core.UnknownConstants
.. autoclass:: ddma.core.DataNeeds
   :members:
.. autodata:: ddma.core.ANY_TRUE_TRANSITIONS
   :no-value:
.. autodata:: ddma.core.INDEPENDENT_DRAWS
   :no-value:
.. autofunction:: ddma.core.require
.. autoclass:: ddma.core.DiscreteTime
.. autoclass:: ddma.core.ContinuousTime
.. autoclass:: ddma.core.StaticMap
.. autoclass:: ddma.core.Uncertainty
.. autofunction:: ddma.core.as_time_domain
.. autofunction:: ddma.core.is_discrete_time
.. autofunction:: ddma.core.is_continuous_time
.. autofunction:: ddma.core.is_static_map

Specifications (roadmap MS.1; see :doc:`../guides/specifications`):

.. automodule:: ddma.core.ltl
   :no-members:

.. autoclass:: ddma.core.Formula
   :members:
.. autofunction:: ddma.core.parse_ltl

.. automodule:: ddma.core.automata
   :no-members:

.. autoclass:: ddma.core.Automaton
   :members:
.. autoclass:: ddma.core.Edge
.. autoclass:: ddma.core.Acceptance
   :members:
.. autofunction:: ddma.core.read_hoa

.. automodule:: ddma.core.labels
   :no-members:

.. autofunction:: ddma.core.label_cells
.. autoclass:: ddma.core.CellLabels
   :members:
.. autoclass:: ddma.core.BoxTests
.. autofunction:: ddma.core.box_tests

.. automodule:: ddma.core.specifications
   :no-members:

.. autoclass:: ddma.core.TemporalSpecification
   :members:

Games and omega-regular synthesis (roadmap MS; see :doc:`../guides/games`):

.. automodule:: ddma.games
   :no-members:

.. autoclass:: ddma.games.Arena
   :members:
.. autofunction:: ddma.games.attractor
.. autofunction:: ddma.games.zielonka_tree
.. autoclass:: ddma.games.ZielonkaNode
.. autofunction:: ddma.games.solve_emerson_lei
.. autoclass:: ddma.games.GameSolution

.. automodule:: ddma.omega_synthesis
   :no-members:

.. autofunction:: ddma.omega_synthesis.product_game
.. autoclass:: ddma.omega_synthesis.ProductGame
   :members:
.. autofunction:: ddma.omega_synthesis.synthesize_omega
.. autoclass:: ddma.omega_synthesis.OmegaController
   :members:

Partitions (roadmap M1.3):

.. automodule:: ddma.core.partitions
   :no-members:
.. autoclass:: ddma.core.Partition
   :members: n_cells, index_of, cell, cells_meeting
.. autoclass:: ddma.core.BoxCells
   :members: ndim, cell_boxes
.. autoclass:: ddma.core.FinitePointPartition
   :members: points, n_cells, ndim, covers, index_of, cell, cells_meeting, cell_boxes

Partitions at several resolutions (roadmap M3.2):

.. automodule:: ddma.core.multiresolution
   :no-members:
.. autoclass:: ddma.core.AdaptiveBoxPartition
   :members: from_box, split, n_cells, ndim, depth, root_of, covers, index_of, cell, cell_boxes, cells_meeting, same_as, to_dict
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

.. automodule:: ddma.core.finite
   :no-members:
.. autoclass:: ddma.core.FiniteTransitions
   :members: n_states, n_inputs, enabled_mask, enabled, successors, rows, n_transitions, all_in, all_in_row, reverse_rows, validate, safety, reach_avoid, capabilities
.. autoclass:: ddma.core.ExplicitTransitions
.. autoclass:: ddma.core.DeterministicTransitions
.. autoclass:: ddma.core.IndexBoxTransitions
.. autoclass:: ddma.core.LazyIndexBoxTransitions
.. autoclass:: ddma.core.SafetyResult
.. autoclass:: ddma.core.ReachResult
.. autofunction:: ddma.core.as_finite

System in, record out (the contract of every method builder, core change 2):

.. automodule:: ddma.core.builders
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

.. automodule:: ddma.core.statespace
   :no-members:
.. autoclass:: ddma.core.DiscreteTimeSystem
   :members: step, simulate, sample_transitions
.. autoclass:: ddma.core.ContinuousTimeSystem
   :members: rhs, discretize, capabilities
.. autoclass:: ddma.core.LinearSystem
   :members: step, rhs, output, successor_box, successors, simulate, sample_transitions, discretize, capabilities, as_discrete_time_system, as_continuous_time_system, from_control
.. autofunction:: ddma.core.rk4_step

Modes, switched systems and networks (core change 3; see :doc:`../guides/composition`):

.. automodule:: ddma.core.modes
   :no-members:
.. autoclass:: ddma.core.Modes
   :members: index, name, to_dict
.. autoclass:: ddma.core.SwitchedSystem
   :members: step, rhs, discretize, mode_system, capabilities, to_dict
.. automodule:: ddma.core.interconnection
   :no-members:
.. autofunction:: ddma.core.interconnect
.. autoclass:: ddma.core.Network
   :members: part, component_inputs, to_dict
.. autoclass:: ddma.core.LinearCoupling
   :members: bind, to_dict

Static set-valued maps (roadmap M1.5):

.. automodule:: ddma.core.maps
   :no-members:
.. autoclass:: ddma.core.SetValuedMap
   :members: evaluate, sample_pairs, to_dict
.. autoclass:: ddma.core.UnknownMap
   :members: to_dict
.. autoclass:: ddma.core.ModelMap
   :members: bounds, to_dict

Model contract (roadmap M1.2):

.. automodule:: ddma.core.dynamics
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
.. autoclass:: ddma.core.SpecificationSatisfied
.. autoclass:: ddma.core.ControlledInvariance
.. autoclass:: ddma.core.ClosedLoopSimulated
.. autoclass:: ddma.core.ReachSetInclusion
.. autoclass:: ddma.core.ValueBounds
.. autoclass:: ddma.core.ErrorBound
.. autofunction:: ddma.core.estimated_bounds_assumptions

Relations:

.. autoclass:: ddma.core.Relation
   :members: kind_record, transfers
.. autoclass:: ddma.core.Precision
   :members: exact, per_step, at
.. autoclass:: ddma.core.Equal
.. autoclass:: ddma.core.Distance
.. autoclass:: ddma.core.Deviation
.. autoclass:: ddma.core.AtStep

Distances and precision values (core change "general distance"):

.. automodule:: ddma.core.metrics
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

.. automodule:: ddma.core.frames
.. autoclass:: ddma.core.Frame
   :members: identity, linear, signs, from_maps, forward, inverse, jacobian, inverse_enclosure, compose, transfers, results, box_image, jacobian_bounds, pullback, precision_factor, transform_data, is_affine, bijective, has_inverse
.. autoclass:: ddma.core.FrameCell
   :members: contains, as_polytope, support, box_hull, sample
.. autoclass:: ddma.core.FramePartition
   :members: n_cells, covers, index_of, cell, frame_boxes, hull_boxes, cells_meeting, nonempty, cell_tests
.. autofunction:: ddma.core.cell_set_tests
.. autofunction:: ddma.core.induced_norm
.. automodule:: ddma.core.cones
.. autoclass:: ddma.core.OrderCone
   :members: standard, orthant, simplicial, from_generators, polyhedral, general, is_lattice, contains, leq, inf, sup, interval, frame
.. autofunction:: ddma.core.maps_cone

Systems with a step counter:

.. automodule:: ddma.core.stepcount
.. autoclass:: ddma.core.StepCounted
   :members: output, step
.. autofunction:: ddma.core.with_step_counter
.. autoclass:: ddma.core.Identity
.. autoclass:: ddma.core.CellMembership
.. autoclass:: ddma.core.ComposedWitness
.. autoclass:: ddma.core.SameInput
.. autoclass:: ddma.core.CellInputs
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

Controller refinement and the relation falsifier (M1.1b):

.. autofunction:: ddma.core.refine
.. autofunction:: ddma.core.refinable_kinds
.. autoclass:: ddma.core.AbstractController
.. autoclass:: ddma.core.RefinedController
   :members: relation, abstract_state, start, answers, choose, update, closed_loop
.. autofunction:: ddma.core.check_relation
.. autoclass:: ddma.core.falsify.Game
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

Safe envelopes without a grid (``ddma.invariance``)
---------------------------------------------------

.. automodule:: ddma.invariance
   :no-members:

.. currentmodule:: ddma

.. autofunction:: monotone_envelope

.. autofunction:: embedding_envelope

.. autoclass:: MonotoneEnvelope

.. autoclass:: BoxEnvelope

.. autofunction:: ddma.invariance.maximal_points

.. autofunction:: ddma.invariance.max_min_cones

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

Reinforcement learning (``ddma.rl``)
------------------------------------

Needs ``gymnasium`` (``pip install "ddma[rl]"``).

.. automodule:: ddma.rl
   :no-members:

.. currentmodule:: ddma

.. autoclass:: ddma.rl.SafetyFilterWrapper

.. autoclass:: ddma.rl.CruiseControlEnv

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
.. autoclass:: ddma.catalogue.BatchController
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

.. autoclass:: ddma.comparison.Context
   :members: data, rng

.. autoclass:: ddma.comparison.Results
   :members:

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
