"""ddma.core: the general records of ddma (roadmap M1.1).

Systems, relations between two systems, guarantees and abstractions, as specified in the core
interface spec of 6 Dec 2026. The definitions these records carry are on the Concepts page
(Definitions), each with its source; the record design itself is new. :func:`refine` turns an
abstract controller into a concrete one through the relation, and :func:`check_relation` tries
to refute a claimed relation by sampling (M1.1b). The model contract (M1.2,
:mod:`ddma.core.dynamics`) lets any set-valued model reach the symbolic abstraction, and the
partition protocol (M1.3, :mod:`ddma.core.partitions`) lets it take a finite input set, and
:class:`TransitionData` (M1.4, :mod:`ddma.core.data`) holds the transitions methods learn
from, and :class:`Sampling` (core change 9, :mod:`ddma.core.sampling`) how they were drawn.
The state-space classes (M1.5, :mod:`ddma.core.statespace`) are systems known from a
model: they produce data and are abstracted by the same code. Today's grid pipeline is the
first instance:
:meth:`ddma.SymbolicAbstraction.as_abstraction` gives the chain :math:`T_{symb} \\preceq_{AS}
T_{data} \\preceq_{AS} T_{sys}` of thesis Thm. 3, and every model, controller and envelope has a
``guarantee``.

Provisional (awaiting Anas): one record for all results (relation optional), the initial-state
form of the start condition, mixed chains report no relation, and the class names. Each is
one place in this package.
"""

from ._views import estimated_bounds_assumptions
from .abstractions import Abstraction, Method, compose
from .automata import Acceptance, Automaton, Edge, read_hoa
from .builders import (
    NoRecord,
    RecordSummary,
    Scope,
    as_system,
    is_system,
    no_record_kinds,
    record_of,
    register_no_record_kind,
    restrict,
    summarize_record,
)
from .capability import capabilities, has, register_capability, registered_capabilities
from .data import TransitionData, as_transition_arrays
from .dynamics import (
    BoxDynamics,
    FiniteDynamics,
    IntervalMap,
    MapDynamics,
    PointDynamics,
    SetDynamics,
    VectorField,
    as_box_dynamics,
    box_successors,
)
from .falsify import Counterexample, FalsificationReport, check_relation
from .finite import (
    DeterministicTransitions,
    ExplicitTransitions,
    FiniteTransitions,
    IndexBoxTransitions,
    LazyIndexBoxTransitions,
    ReachResult,
    SafetyResult,
    as_finite,
)
from .guarantees import (
    Assumption,
    Citation,
    Claim,
    ClosedLoopSimulated,
    ControlledInvariance,
    ErrorBound,
    Guarantee,
    ModelContainment,
    PairInequality,
    ReachSetInclusion,
    RelationHolds,
    SpecificationSatisfied,
    ValueBounds,
)
from .interconnection import LinearCoupling, Network, interconnect
from .labels import BoxTests, CellLabels, box_tests, label_cells
from .ltl import Formula, parse_ltl
from .maps import ModelMap, SetValuedMap, UnknownMap
from .modes import Modes, SwitchedSystem
from .multiresolution import (
    AdaptiveBoxPartition,
    PartitionHierarchy,
    cell_overlaps,
    refinement_map,
)
from .partitions import BoxCells, FinitePointPartition, Partition
from .polytope import Polytope, as_polytope
from .products import ProductSet, product
from .refinement import AbstractController, RefinedController, refinable_kinds, refine
from .relations import (
    BoxMembership,
    CellInputs,
    CellMembership,
    ComposedInterface,
    ComposedWitness,
    Distance,
    Equal,
    FunctionalWitness,
    Identity,
    InputBox,
    InputPoints,
    Interface,
    OutputInclusion,
    OutputMatch,
    PeriodicCellMembership,
    Player,
    Precision,
    Relation,
    RelationError,
    RelationKind,
    SameInput,
    Witness,
    register_relation_kind,
    register_transfer,
    registered_transfers,
    relation_kind,
    relation_kinds,
)
from .sampling import (
    ANY_TRUE_TRANSITIONS,
    INDEPENDENT_DRAWS,
    DataNeeds,
    ImageLaw,
    ProductLaw,
    Sampling,
    SamplingScheme,
    SetLaw,
    UnknownConstants,
    register_sampling_scheme,
    require,
    sampling_schemes,
)
from .sets import (
    Box,
    BoxBounded,
    BoxSubsets,
    EmptySet,
    Enumerable,
    Euclidean,
    FiniteSet,
    IndexSet,
    IntervalPairs,
    Sampleable,
    SetLike,
    SupportFunction,
    UnionSet,
)
from .specifications import TemporalSpecification
from .statespace import ContinuousTimeSystem, DiscreteTimeSystem, LinearSystem, rk4_step
from .systems import (
    DataDrivenSystem,
    FiniteTransitionSystem,
    GridFiniteSystem,
    PointOutput,
    ScaledOutput,
    System,
    UnknownSystem,
    with_output,
)
from .timedomain import (
    ContinuousTime,
    DiscreteTime,
    StaticMap,
    TimeDomain,
    Uncertainty,
    as_time_domain,
    is_continuous_time,
    is_discrete_time,
    is_static_map,
)
from .zonotope import MeetsBoxes, Zonotope

__all__ = [
    "LinearCoupling",
    "Modes",
    "Network",
    "ProductSet",
    "SwitchedSystem",
    "interconnect",
    "product",
    "NoRecord",
    "RecordSummary",
    "Scope",
    "as_system",
    "is_system",
    "no_record_kinds",
    "record_of",
    "register_no_record_kind",
    "restrict",
    "summarize_record",
    "AbstractController",
    "Acceptance",
    "Automaton",
    "BoxTests",
    "CellLabels",
    "Edge",
    "Formula",
    "TemporalSpecification",
    "box_tests",
    "label_cells",
    "parse_ltl",
    "read_hoa",
    "Abstraction",
    "Assumption",
    "Box",
    "BoxBounded",
    "BoxCells",
    "BoxDynamics",
    "BoxMembership",
    "BoxSubsets",
    "CellInputs",
    "InputBox",
    "IntervalPairs",
    "OutputInclusion",
    "Distance",
    "CellMembership",
    "PeriodicCellMembership",
    "Citation",
    "Claim",
    "ClosedLoopSimulated",
    "ComposedInterface",
    "ComposedWitness",
    "ContinuousTime",
    "ContinuousTimeSystem",
    "ControlledInvariance",
    "Counterexample",
    "DataDrivenSystem",
    "DiscreteTime",
    "TimeDomain",
    "DiscreteTimeSystem",
    "EmptySet",
    "Enumerable",
    "Equal",
    "ErrorBound",
    "PairInequality",
    "Euclidean",
    "FalsificationReport",
    "FiniteSet",
    "FinitePointPartition",
    "AdaptiveBoxPartition",
    "PartitionHierarchy",
    "cell_overlaps",
    "refinement_map",
    "FiniteDynamics",
    "FiniteTransitions",
    "DeterministicTransitions",
    "ExplicitTransitions",
    "IndexBoxTransitions",
    "LazyIndexBoxTransitions",
    "ReachResult",
    "SafetyResult",
    "as_finite",
    "GridFiniteSystem",
    "FiniteTransitionSystem",
    "PointOutput",
    "ScaledOutput",
    "FunctionalWitness",
    "Guarantee",
    "Identity",
    "IndexSet",
    "IntervalMap",
    "LinearSystem",
    "Interface",
    "MapDynamics",
    "Method",
    "ModelContainment",
    "OutputMatch",
    "Player",
    "Partition",
    "PointDynamics",
    "Precision",
    "ReachSetInclusion",
    "RefinedController",
    "Relation",
    "RelationError",
    "RelationHolds",
    "RelationKind",
    "SameInput",
    "InputPoints",
    "Sampleable",
    "SetValuedMap",
    "UnknownMap",
    "ModelMap",
    "SetDynamics",
    "SetLike",
    "SupportFunction",
    "SpecificationSatisfied",
    "StaticMap",
    "System",
    "TransitionData",
    "Sampling",
    "SamplingScheme",
    "register_sampling_scheme",
    "sampling_schemes",
    "SetLaw",
    "ProductLaw",
    "ImageLaw",
    "UnknownConstants",
    "DataNeeds",
    "ANY_TRUE_TRANSITIONS",
    "INDEPENDENT_DRAWS",
    "require",
    "Uncertainty",
    "UnionSet",
    "MeetsBoxes",
    "Polytope",
    "as_polytope",
    "Zonotope",
    "UnknownSystem",
    "ValueBounds",
    "VectorField",
    "Witness",
    "as_box_dynamics",
    "as_transition_arrays",
    "as_time_domain",
    "box_successors",
    "capabilities",
    "has",
    "register_capability",
    "registered_capabilities",
    "check_relation",
    "compose",
    "estimated_bounds_assumptions",
    "is_continuous_time",
    "is_discrete_time",
    "is_static_map",
    "refinable_kinds",
    "refine",
    "rk4_step",
    "register_relation_kind",
    "register_transfer",
    "registered_transfers",
    "relation_kind",
    "relation_kinds",
    "with_output",
]


def __getattr__(name):
    if name == "FiniteSystem":  # deprecated alias (M1 review D6)
        from .systems import GridFiniteSystem, _warn_finite_system

        _warn_finite_system(3)
        return GridFiniteSystem
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
