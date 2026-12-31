"""ddma: data-driven models and abstractions.

Implements the minimal simulating maps of

    A. Makdesi, A. Girard, L. Fribourg, "Data-driven models of monotone systems",
    IEEE Transactions on Automatic Control,

models of systems with bounded derivatives (TAC Sec. III-C and the five approaches of
A. Makdesi, "Data-driven abstractions for the safe learning of nonlinear systems",
PhD thesis, Universite Paris-Saclay, 2023, Chapter 3), and the finite abstractions and
controller synthesis built on them, safe envelopes (controlled invariant sets)
computed from data without a grid (A. Makdesi, M. Zamani, S. Jafarpour, IFAC World
Congress 2026), and an online monitor of the models' assumptions (:mod:`ddma.monitor`).

Package layout: :mod:`ddma.core` (general records), :mod:`ddma.methods` (one module per
method), :mod:`ddma.synthesis` (controllers, games, omega-regular specifications),
:mod:`ddma.catalogue` (the method catalogue), :mod:`ddma.comparison` (the comparison
harness), :mod:`ddma.benchmarks`, :mod:`ddma.numerics` (shared numerics), :mod:`ddma.tools`
(outside tools). The names below are the most used ones, importable from ``ddma``.
"""

from .core.bound.data import TransitionData
from .core.finite_model.multiresolution import (
    AdaptiveBoxPartition,
    BoxPartition,
    PartitionHierarchy,
)
from .core.finite_model.partitions import FinitePointPartition
from .core.finite_model.rectangular import ClippedGrid, RectangularPartition, UnboundedGrid
from .methods.bounded_derivatives import (
    BoundedDerivativeModel,
    estimate_derivative_bounds,
    scenario_confidence,
)
from .methods.data_abstraction import (
    AffineBounds,
    SymbolicAbstraction,
    affine_bounds,
    transitions_to_data,
)
from .methods.growth import GrowthMap
from .methods.invariance import BoxEnvelope, MonotoneEnvelope, embedding_envelope, monotone_envelope
from .methods.msm import MinimalSimulatingMap
from .methods.partitioned import PartitionedSimulatingMap, compiled_backend_available
from .monitor import AssumptionMonitor, DataCheck, Violation, check_data
from .synthesis.controllers import (
    Controller,
    GeneralizedBuchiController,
    HorizonController,
    generalized_buchi,
    reach_avoid,
    safety,
    safety_horizon,
    simulate,
)
from .synthesis.optimal import CostController, cell_costs, optimal_control, quadratic_input_cost
from .threads import blas_threads, get_num_threads, openmp_available, set_num_threads

__version__ = "0.12.3"

__all__ = [
    "AssumptionMonitor",
    "Violation",
    "DataCheck",
    "check_data",
    "BoundedDerivativeModel",
    "GrowthMap",
    "MonotoneEnvelope",
    "BoxEnvelope",
    "monotone_envelope",
    "embedding_envelope",
    "estimate_derivative_bounds",
    "scenario_confidence",
    "Controller",
    "HorizonController",
    "MinimalSimulatingMap",
    "PartitionedSimulatingMap",
    "compiled_backend_available",
    "blas_threads",
    "get_num_threads",
    "openmp_available",
    "set_num_threads",
    "FinitePointPartition",
    "AdaptiveBoxPartition",
    "BoxPartition",
    "PartitionHierarchy",
    "ClippedGrid",
    "RectangularPartition",
    "UnboundedGrid",
    "SymbolicAbstraction",
    "AffineBounds",
    "affine_bounds",
    "reach_avoid",
    "generalized_buchi",
    "GeneralizedBuchiController",
    "safety",
    "safety_horizon",
    "simulate",
    "CostController",
    "cell_costs",
    "optimal_control",
    "quadratic_input_cost",
    "TransitionData",
    "transitions_to_data",
]
