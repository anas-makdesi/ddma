"""Where the modules moved in the package layout of core change 7 (2026-12-11).

Old module path -> new module path. Used by the result store: stored runs pickled before
the move are read with the new paths (:func:`new_module`), and run keys write module paths
as they were before the move (:func:`old_paths`), so keys of stored runs stay valid.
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
    "ddma.oracles": "ddma.core.oracles",
    "ddma.partition": "ddma.core.rectangular",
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

_OLD_OF_NEW = {new: old for old, new in MOVED.items()}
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
    for old in _PACKAGES:
        if module.startswith(old + "."):
            return MOVED[old] + module[len(old) :]
    return module


def old_paths(text: str) -> str:
    """``text`` with every moved module path written as before the move."""
    return _NEW.sub(lambda m: _OLD_OF_NEW[m.group(1)], text)
