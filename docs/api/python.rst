Python
======

Everything below is importable from ``ddma`` unless the section names a submodule.

.. currentmodule:: ddma

Data and partitions
-------------------

.. autoclass:: RectangularPartition

.. autofunction:: transitions_to_data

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

Synthesis and closed loop
-------------------------

.. autofunction:: safety

.. autofunction:: reach_avoid

.. autoclass:: Controller
   :special-members: __call__

.. autofunction:: simulate

Benchmark suite (``ddma.benchmarks``)
-------------------------------------

.. automodule:: ddma.benchmarks
   :no-members:

.. autofunction:: ddma.benchmarks.get

.. autofunction:: ddma.benchmarks.ids

.. autofunction:: ddma.benchmarks.all_benchmarks

.. autoclass:: ddma.benchmarks.Benchmark
   :members: sample_data

.. autoclass:: ddma.benchmarks.System
   :members: simulate
   :special-members: __call__

.. autoclass:: ddma.benchmarks.Box
   :members: dim, contains, sample

.. autoclass:: ddma.benchmarks.FiniteSet
   :members: dim, contains, sample

.. autoclass:: ddma.benchmarks.Noise
   :members: kind, sample

.. autoclass:: ddma.benchmarks.Specification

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

Comparison harness (``ddma.comparison``)
----------------------------------------

.. automodule:: ddma.comparison
   :no-members:

.. autofunction:: ddma.comparison.compare

.. autofunction:: ddma.comparison.run_method

.. autofunction:: ddma.comparison.register

.. autoclass:: ddma.comparison.Outcome

.. autoclass:: ddma.comparison.GuaranteeSummary
   :members: kind, status, describe

.. autoclass:: ddma.comparison.Citation

.. autoclass:: ddma.comparison.Budget

.. autoclass:: ddma.comparison.Context
   :members: data, rng

.. autoclass:: ddma.comparison.Results
   :members:

.. autoclass:: ddma.comparison.Run
   :members: as_dict

.. autoclass:: ddma.comparison.Method

.. autoclass:: ddma.comparison.Task

.. autoclass:: ddma.comparison.Metric

.. autoclass:: ddma.comparison.Knowledge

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
