"""Where the modules moved in the package layout of core change 7 (2026-12-11).

Old module path -> new module path (:data:`MOVED`; part 3 moved the method recipes out of
the comparison harness, :data:`MOVED_RECIPES`), and for modules that were split, old
qualified name -> new qualified name (:data:`MOVED_NAMES`). Used by the result store: stored
runs pickled before a move are read with the new paths (:func:`new_location`), and run keys
write module paths as they were before the move (:func:`old_paths`), so keys of stored runs
stay valid.
"""

from __future__ import annotations

import re

#: old module -> new module
MOVED: dict[str, str] = {
    "ddma._bd_components": "ddma.methods._bd_components",
    "ddma._box_lp": "ddma.numerics._box_lp",
    "ddma._signs": "ddma.numerics._signs",
    "ddma._small_lp": "ddma.numerics._small_lp",
    "ddma.abstraction": "ddma.methods.data_abstraction",
    "ddma.abstraction_tools": "ddma.tools.abstraction",
    "ddma.approximate_bisimulation": "ddma.methods.approximate_bisimulation",
    "ddma.bound_estimators": "ddma.methods.bound_estimators",
    "ddma.bounded_derivatives": "ddma.methods.bounded_derivatives",
    "ddma.cell_shape": "ddma.methods.cell_shape",
    "ddma.certificates": "ddma.numerics.certificates",
    "ddma.compositional": "ddma.methods.compositional",
    "ddma.embedding": "ddma.methods.embedding",
    "ddma.forward_complete": "ddma.methods.forward_complete",
    "ddma.game_tools": "ddma.tools.games",
    "ddma.games": "ddma.synthesis.games",
    "ddma.growth": "ddma.methods.growth",
    "ddma.growth_bound": "ddma.methods.growth_bound",
    "ddma.hierarchical_control": "ddma.methods.hierarchical_control",
    "ddma.incremental_stability": "ddma.methods.incremental_stability",
    "ddma.interval": "ddma.numerics.interval",
    "ddma.interval_reachability": "ddma.methods.interval_reachability",
    "ddma.invariance": "ddma.methods.invariance",
    "ddma.jacobian_image": "ddma.methods.jacobian_image",
    "ddma.lazy_monotone": "ddma.methods.lazy_monotone",
    "ddma.linear_symbolic": "ddma.methods.linear_symbolic",
    "ddma.mixed_monotone": "ddma.methods.mixed_monotone",
    "ddma.msm": "ddma.methods.msm",
    "ddma.multilayer": "ddma.methods.multilayer",
    "ddma.omega_synthesis": "ddma.synthesis.omega",
    "ddma.oracles": "ddma.core.bound.oracles",
    "ddma.partition": "ddma.core.finite_model.rectangular",
    "ddma.partitioned": "ddma.methods.partitioned",
    "ddma.pwa_control": "ddma.methods.pwa_control",
    "ddma.reach_tools": "ddma.tools.reach",
    "ddma.reachability": "ddma.methods.reachability",
    "ddma.reduced_control": "ddma.methods.reduced_control",
    "ddma.reduction": "ddma.methods.reduction",
    "ddma.rl": "ddma.tools.rl",
    "ddma.scenario_growth": "ddma.methods.scenario_growth",
    "ddma.switched_symbolic": "ddma.methods.switched_symbolic",
    "ddma.symbolic": "ddma.methods.symbolic",
    "ddma.synthesis": "ddma.synthesis.controllers",
}

#: part 3 (recipes next to their methods): old module -> new module, whole modules
MOVED_RECIPES: dict[str, str] = {
    "ddma.comparison._approx_bisim": "ddma.methods.approximate_bisimulation_recipe",
    "ddma.comparison._bound_estimators": "ddma.methods.bound_estimators_recipe",
    "ddma.comparison._cell_shape": "ddma.methods.cell_shape_recipe",
    "ddma.comparison._compositional": "ddma.methods.compositional_recipe",
    "ddma.comparison._embedding": "ddma.methods.embedding_recipe",
    "ddma.comparison._forward_complete": "ddma.methods.forward_complete_recipe",
    "ddma.comparison._incremental": "ddma.methods.incremental_stability_recipe",
    "ddma.comparison._interval_reachability": "ddma.methods.interval_reachability_recipe",
    "ddma.comparison._jacobian_image": "ddma.methods.jacobian_image_recipe",
    "ddma.comparison._lazy_monotone": "ddma.methods.lazy_monotone_recipe",
    "ddma.comparison._linear_symbolic": "ddma.methods.linear_symbolic_recipe",
    "ddma.comparison._mixed_monotone": "ddma.methods.mixed_monotone_recipe",
    "ddma.comparison._multilayer": "ddma.methods.multilayer_recipe",
    "ddma.comparison._pwa_control": "ddma.methods.pwa_control_recipe",
    "ddma.comparison._reach_tools": "ddma.tools.reach.oracle_recipe",
    "ddma.comparison._records": "ddma.catalogue._records",
    "ddma.comparison._switched_symbolic": "ddma.methods.switched_symbolic_recipe",
    "ddma.comparison._verification_tools": "ddma.tools.reach.tube_recipe",
}
MOVED.update(MOVED_RECIPES)

#: the core sorted into folders (2026-12-31): folder -> the modules that moved into it
_CORE: dict[str, tuple[str, ...]] = {
    "geometry": (
        "_exact_matrices",
        "_lp_bounds",
        "_outward",
        "cones",
        "constrained_zonotope",
        "ellipsoid",
        "frames",
        "matrix_zonotope",
        "polytope",
        "products",
        "sets",
        "zonotope",
        "zonotope_reduction",
    ),
    "system": (
        "constants",
        "descriptor",
        "durations",
        "events",
        "exponential",
        "gaussian_boxes",
        "hybrid",
        "maps",
        "modes",
        "noise",
        "polynomial_system",
        "semiexplicit",
        "statespace",
        "stepcount",
        "stochastic",
        "stochastic_ct",
        "symmetry",
        "systems",
        "timedomain",
    ),
    "bound": (
        "data",
        "dynamics",
        "oracles",
        "sampling",
        "updates",
    ),
    "finite_model": (
        "factored",
        "families",
        "finite",
        "finite_stochastic",
        "hybrid_finite",
        "input_vectors",
        "multiresolution",
        "partitions",
        "random_abstraction",
        "random_modes",
        "rectangular",
    ),
    "relation": (
        "behaviours",
        "coverage",
        "delays",
        "distance_chains",
        "energy",
        "falsify",
        "gaussian_distance",
        "goal_transfer",
        "goals",
        "metrics",
        "moments",
        "probability_errors",
        "relations",
        "run_distance",
    ),
    "certificate": (
        "box_union",
        "certificates",
        "decrease",
        "expression_check",
        "invariant_sets",
        "matrix_check",
        "noise_check",
        "polynomial_check",
        "sample_check",
        "slope_check",
        "sum_of_squares",
        "supermartingale",
        "whole_runs",
    ),
    "goal": (
        "answers",
        "automata",
        "costs",
        "input_costs",
        "labels",
        "ltl",
        "progress",
        "specifications",
        "timed_goals",
        "unlimited",
        "unlimited_inputs",
    ),
    "controller": (
        "estimators",
        "gaussian_filter",
        "knowledge",
        "losses",
        "measurement",
        "observation",
        "plans",
        "readings",
        "refinement",
        "sensors",
    ),
    "guarantee": (
        "_views",
        "abstractions",
        "builders",
        "guarantees",
        "intersample",
    ),
    "network": (
        "_timed_contracts",
        "contracts",
        "interconnection",
        "joint_probability",
        "promises",
    ),
}
#: old module -> new module, for the modules of ddma.core
MOVED_CORE: dict[str, str] = {
    f"ddma.core.{m}": f"ddma.core.{folder}.{m}" for folder, ms in _CORE.items() for m in ms
}

#: part 3, modules that were split: old module -> {new module: names moved there} (the
#: classes and functions; constants are not pickled by reference)
_SPLIT: dict[str, dict[str, tuple[str, ...]]] = {
    "ddma.comparison._builtin": {
        "ddma.catalogue._helpers": (
            "CellSet",
            "LowerClosure",
            "_abstraction_metrics",
            "_derived",
            "_grid",
            "_lower_closure",
            "_n_x",
            "_needs",
            "_sign_components",
            "_summary",
            "_symbolic",
            "_z_data",
            "ctx_cells",
            "grid_domain",
            "input_points",
            "inputs_one_by_one",
            "lower_closed_order",
            "projection_box",
        ),
        "ddma.methods.bounded_derivatives_recipe": (
            "_MapBounds",
            "_needs_scipy",
            "_register_bdm",
            "_sym_bdm",
            "_sym_bdm_est",
        ),
        "ddma.methods.growth_bound_recipe": (
            "_growth_bound_run",
            "_needs_flow",
        ),
        "ddma.methods.growth_recipe": (
            "_Scalar",
            "_growth",
        ),
        "ddma.methods.invariance_recipe": (
            "_emb_env",
            "_envelope_applies",
            "_mono_env",
        ),
        "ddma.methods.msm_recipe": ("_msm",),
        "ddma.methods.partitioned_recipe": ("_psm",),
        "ddma.methods.symbolic_recipe": ("_sym_monotone",),
    },
    "ddma.comparison._knowledge": {
        "ddma.catalogue._knowledge": (
            "FlowBounds",
            "Knowledge",
            "_acc2d_l4dc",
            "_acc_force_ifac",
            "_chain",
            "_dcdc_boost",
            "_linear",
            "_lorenz_tac",
            "_lotka_volterra_2d",
            "_network",
            "_scalar_map_tac",
            "_scalar_map_thesis",
            "_vehicle_ct_saoud",
            "_vehicle_maze",
            "flips",
            "knowledge",
            "register_knowledge",
            "unregister_knowledge",
            "vehicle_jacobian_bounds",
        ),
        "ddma.comparison._samplers": ("_register_samplers",),
    },
    "ddma.comparison._reach_growth": {
        "ddma.catalogue._reach": (
            "_check_pairs",
            "_lipschitz",
            "_metrics",
            "_needs_reach",
            "_radius_note",
            "_samples_rng",
            "_setup",
            "_solve",
            "_workers",
        ),
        "ddma.methods.bounded_derivatives_recipe": (
            "_bd_est_reach",
            "_bd_reach",
            "_bd_run",
        ),
        "ddma.methods.grid_reach": (
            "GridReachController",
            "ModelGridAbstraction",
            "_input_axes",
            "bounded_derivative_abstraction",
            "thin_input_partition",
        ),
        "ddma.methods.growth_bound_recipe": (
            "_ajeleye_grid_reach",
            "_ajeleye_reach",
        ),
        "ddma.methods.scenario_growth_recipe": ("_kazemi_reach",),
    },
    "ddma.comparison._reach_methods": {
        "ddma.catalogue._reach": (
            "_avoid_boxes",
            "_cells_inside",
            "_cells_meeting",
            "_needs_flow_and_boxes",
            "reach_grid",
            "reach_partition",
        ),
        "ddma.methods.grid_reach": (
            "FlowBoundController",
            "build_flow_bound_abstraction",
        ),
        "ddma.methods.symbolic_recipe": ("_flow_bound_reach",),
    },
    "ddma.comparison._reduced_control": {
        "ddma.methods.reduced_control_recipe": (
            "_full_state",
            "_inputs",
            "_measured_plan",
            "_open_loop",
            "_register_invariant",
            "_register_measured",
            "_register_reduced",
            "_single_input",
        ),
    },
    "ddma.comparison._verification": {
        "ddma.methods.reachability_recipe": ("_exact",),
        "ddma.methods.reduction_recipe": (
            "_bt_applies",
            "_register_bt",
        ),
    },
}

#: old qualified name -> new qualified name, from :data:`_SPLIT`
MOVED_NAMES: dict[str, str] = {
    f"{old}.{name}": f"{new}.{name}"
    for old, targets in _SPLIT.items()
    for new, names in targets.items()
    for name in names
}

# a module that moved twice is written with its oldest path, as in the keys of stored runs
_OLD_OF_NEW = {new: old for table in (MOVED_CORE, MOVED) for old, new in table.items()}
_NEW = re.compile(
    r"(?<![\w.])("
    + "|".join(re.escape(n) for n in sorted(_OLD_OF_NEW, key=len, reverse=True))
    + r")(?![\w])"
)


#: old paths that were packages (their submodules moved with them); the others were modules
_PACKAGES = ("ddma.abstraction_tools", "ddma.game_tools", "ddma.reach_tools")
_BY_LENGTH = sorted(MOVED, key=len, reverse=True)


def new_module(module: str) -> str:
    """The current path of ``module``: an old module path maps to its new one, a submodule of
    an old package to the same submodule of the new package; anything else, including the
    current paths, is returned unchanged."""
    if module in MOVED:
        return MOVED[module]
    if module in MOVED_CORE:
        return MOVED_CORE[module]
    for old in _PACKAGES:
        if module.startswith(old + "."):
            return MOVED[old] + module[len(old) :]
    return module


def new_location(module: str, name: str) -> tuple[str, str]:
    """Current ``(module, name)`` of the object pickled as ``module.name``: a name of a module
    that was split (:data:`MOVED_NAMES`) maps to its new module, otherwise the module maps as
    in :func:`new_module`."""
    moved = MOVED_NAMES.get(f"{module}.{name}")
    if moved is not None:
        new, _, new_name = moved.rpartition(".")
        return new, new_name
    return new_module(module), name


_OLD_NAME_OF_NEW = {new: old for old, new in MOVED_NAMES.items()}
_NEW_NAME = re.compile(
    r"(?<![\w.])("
    + "|".join(re.escape(n) for n in sorted(_OLD_NAME_OF_NEW, key=len, reverse=True))
    + r")(?![\w])"
)


def old_paths(text: str) -> str:
    """``text`` with every moved module path (and every moved name of a split module) written
    as before the move."""
    text = _NEW_NAME.sub(lambda m: _OLD_NAME_OF_NEW[m.group(1)], text)
    return _NEW.sub(lambda m: _OLD_OF_NEW[m.group(1)], text)
