"""The method catalogue's registry: one entry per method, filled by the recipes.

Built-in entries are registered by the modules in :data:`BUILTIN_RECIPES` the first time
the catalogue is read (:func:`methods`, :func:`get_method`), so importing ddma stays cheap.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ._entry import ACCESS, Citation, Complexity, MethodEntry

__all__ = ["BUILTIN_RECIPES", "register", "unregister", "methods", "get_method"]

#: Modules whose import registers the built-in entries: each method's recipe, next to the
#: method's code (``ddma.methods.<module>_recipe``; outside tools under ``ddma.tools``).
BUILTIN_RECIPES: tuple[str, ...] = (
    "ddma.methods.adaptive_sequences_recipe",
    "ddma.methods.approximate_bisimulation_recipe",
    "ddma.methods.approximate_composition_recipe",
    "ddma.methods.bound_estimators_recipe",
    "ddma.methods.bounded_derivatives_recipe",
    "ddma.methods.cell_shape_recipe",
    "ddma.methods.compatible_mpc_recipe",
    "ddma.methods.compositional_recipe",
    "ddma.methods.conformant_identification_recipe",
    "ddma.methods.contract_search_recipe",
    "ddma.methods.data_interface_recipe",
    "ddma.methods.dc_gain_reduction_recipe",
    "ddma.methods.durations_recipe",
    "ddma.methods.embedding_recipe",
    "ddma.methods.event_steps_recipe",
    "ddma.methods.forward_complete_recipe",
    "ddma.methods.frame_abstraction_recipe",
    "ddma.methods.given_controller_recipe",
    "ddma.methods.gp_abstraction_recipe",
    "ddma.methods.gp_verification_recipe",
    "ddma.methods.growth_bound_recipe",
    "ddma.methods.growth_recipe",
    "ddma.methods.hybridization_recipe",
    "ddma.methods.incremental_stability_recipe",
    "ddma.methods.interval_reachability_recipe",
    "ddma.methods.invariance_recipe",
    "ddma.methods.invariant_ellipsoids_recipe",
    "ddma.methods.network_certificates_recipe",
    "ddma.methods.jacobian_image_recipe",
    "ddma.methods.latent_abstraction_recipe",
    "ddma.methods.late_readings_recipe",
    "ddma.methods.late_switches_recipe",
    "ddma.methods.lazy_monotone_recipe",
    "ddma.methods.matrix_zonotope_reachability_recipe",
    "ddma.methods.matrix_zonotope_nonlinear_recipe",
    "ddma.methods.measured_control_recipe",
    "ddma.methods.memoryless_concretization_recipe",
    "ddma.methods.linear_symbolic_recipe",
    "ddma.methods.merged_symmetry_recipe",
    "ddma.methods.mixed_monotone_recipe",
    "ddma.methods.modular_abstraction_recipe",
    "ddma.methods.monotone_hierarchy_recipe",
    "ddma.methods.monotone_invariants_recipe",
    "ddma.methods.monotone_mpc_recipe",
    "ddma.methods.msm_recipe",
    "ddma.methods.multilayer_recipe",
    "ddma.methods.neural_abstraction_recipe",
    "ddma.methods.neural_certificates_recipe",
    "ddma.methods.network_compression_recipe",
    "ddma.methods.neural_regions_recipe",
    "ddma.methods.network_transitions_recipe",
    "ddma.methods.networked_control_recipe",
    "ddma.methods.overlapping_recipe",
    "ddma.methods.partition_optimization_recipe",
    "ddma.methods.partitioned_recipe",
    "ddma.methods.polynomial_certificates_recipe",
    "ddma.methods.sampled_certificates_recipe",
    "ddma.methods.pwa_control_recipe",
    "ddma.methods.reachability_recipe",
    "ddma.methods.reduced_control_recipe",
    "ddma.methods.data_reduced_models_recipe",
    "ddma.methods.data_balanced_truncation_recipe",
    "ddma.methods.reduction_recipe",
    "ddma.methods.sampled_bisimulation_recipe",
    "ddma.methods.sampled_network_recipe",
    "ddma.methods.scenario_growth_recipe",
    "ddma.methods.pac_abstraction_recipe",
    "ddma.methods.random_exploration_recipe",
    "ddma.methods.small_gain_recipe",
    "ddma.methods.sparse_monotone_recipe",
    "ddma.methods.switched_symbolic_recipe",
    "ddma.methods.symbolic_recipe",
    "ddma.methods.tube_predictive_recipe",
    "ddma.tools.abstraction.scots_recipe",
    "ddma.tools.reach.oracle_recipe",
    "ddma.tools.reach.tube_recipe",
)

_METHODS: dict[str, MethodEntry] = {}
_state = "unloaded"  # "unloaded", "loading" or "loaded"


def _load_builtin() -> None:
    """Import the built-in recipe modules once (they register their entries). A failed
    import leaves the catalogue unloaded, so the next read raises the error again."""
    global _state
    if _state != "unloaded":
        return
    _state = "loading"  # the recipe modules call register while they load
    try:
        for name in BUILTIN_RECIPES:
            importlib.import_module(name)
    except BaseException:
        _state = "unloaded"
        raise
    _state = "loaded"


def register(
    name: str,
    task: str,
    *,
    applies: Callable[[Any], str | None] | None = None,
    sources: Sequence[Citation] = (),
    parameters: Mapping[str, Any] | None = None,
    description: str = "",
    replace_existing: bool = False,
    access: str = "data",
    complexity: Complexity | None = None,
    version: str = "1",
    data_needs: Any = None,
    scope: Any = None,
):
    """Decorator that registers ``run(view, context) -> Outcome`` as a method.

    ``run`` and ``applies`` get a :class:`~ddma.comparison.MethodView` of the problem
    (sets, specification, declared knowledge; no simulator) and a
    :class:`~ddma.comparison.MethodContext` (the shared data, the budget without its seed),
    not the benchmark record. ``task`` names what the method computes; the catalogue keeps
    the set of tasks open, and the comparison harness refuses a method whose task it does
    not know (:func:`ddma.comparison.tasks`) when it is compared. ``access="model"`` puts the method
    on the model track: its view also has ``system``, the true system, and its runs are
    marked (``Run.access``, ``(model)`` after the name in tables). ``access="simulator"``
    puts it on the simulator track: its view has ``simulate(x, u)`` (successors at states
    and inputs it chooses, with disturbances drawn by the harness), marked ``(simulator)``.
    Data-driven methods
    stay on the default ``"data"`` track; a benchmark or comparison may then use only one
    track when that compares its methods better. ``complexity``: the method's
    :class:`Complexity`, each step cited (or marked derived), shown with the scores.
    ``version``: raise it whenever a change can change the method's results; stored runs
    (:class:`~ddma.comparison.ResultStore`) of another version are not reused.
    ``data_needs``: what the method needs of the shared data (:attr:`MethodEntry.data_needs`).
    ``scope``: which systems the method covers (a :class:`ddma.core.Scope`,
    :attr:`MethodEntry.scope`); checked by the harness against the entry's system before
    ``applies``. Built-in methods must declare one.

    One call per method (roadmap M0.6: "adding a method is one registration call")::

        @register("mylab.my_method", task="invariant_set",
                  applies=lambda b: None if "monotone" in b.tags else "needs monotone",
                  sources=[Citation("mykey2025", "Thm. 2")])
        def _(view, ctx):
            X, U, Xn = ctx.data()
            ...
            return Outcome(GuaranteeSummary("specification_satisfied", ...), result=my_set)

    The task's own ``applies`` (:attr:`ddma.comparison.Task.applies`: e.g. a discrete-time
    system with a safety specification and a box safe set for ``"invariant_set"``) is checked
    first, so ``applies`` only states what the method needs beyond the task; it defaults to
    "applies to every entry the task applies to". If ``applies`` raises, the run is reported as
    an error. The decorated function is returned unchanged.
    """

    if not isinstance(task, str) or not task:
        raise ValueError(f"task must be a non-empty name, got {task!r}")
    if access not in ACCESS:
        raise ValueError(f"unknown access {access!r}; known: {ACCESS}")
    if scope is not None and not (
        callable(getattr(scope, "check", None)) and callable(getattr(scope, "describe", None))
    ):
        raise TypeError(
            f"scope must be a ddma.core.Scope (with check(system) and describe()), got {scope!r}"
        )

    def deco(run):
        # built-ins first, so an entry given later can replace one; a built-in recipe module
        # registering its own entries does not load the others (it may be imported on its
        # own, e.g. by unpickling, before the catalogue is read)
        if getattr(run, "__module__", None) not in BUILTIN_RECIPES:
            _load_builtin()
        if name in _METHODS and not replace_existing:
            raise ValueError(f"method {name!r} is already registered")
        _METHODS[name] = MethodEntry(
            name=name,
            task=task,
            run=run,
            applies=applies or (lambda b: None),
            sources=tuple(sources),
            parameters=MappingProxyType(dict(parameters or {})),
            description=description or (run.__doc__ or "").strip().split("\n")[0],
            access=access,
            complexity=complexity,
            version=str(version),
            data_needs=data_needs,
            scope=scope,
        )
        return run

    return deco


def unregister(name: str) -> None:
    """Remove a method (mainly for tests)."""
    _load_builtin()
    if name not in _METHODS:
        raise KeyError(f"unknown method {name!r}; known: {sorted(_METHODS)}")
    del _METHODS[name]


def methods(task: str | None = None) -> list[MethodEntry]:
    """Registered methods (of one task), sorted by name. Loads the built-in entries first."""
    _load_builtin()
    return [_METHODS[k] for k in sorted(_METHODS) if task is None or _METHODS[k].task == task]


def get_method(name: str) -> MethodEntry:
    """The registered method ``name``. Loads the built-in entries first."""
    _load_builtin()
    try:
        return _METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; known: {sorted(_METHODS)}") from None
