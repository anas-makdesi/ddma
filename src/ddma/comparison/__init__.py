"""Comparison harness: run every registered method on the benchmark suite (roadmap M0.6).

A method is registered once and is then compared with every other method of the same task
on every benchmark entry it applies to, on the same data, with the same metrics::

    from ddma import comparison as cmp

    res = cmp.compare(["scalar_map_thesis"])      # all registered methods, quick budget
    print(res.to_markdown())

    @cmp.register("mylab.my_model", task="model", sources=[cmp.Citation("key2025", "Thm. 1")])
    def _(view, ctx):                             # MethodView, MethodContext
        X, U, Y = ctx.data()                      # the shared data draw
        ...
        return cmp.Outcome(cmp.GuaranteeSummary("model_containment"), my_model,
                           {"n_samples": len(Y)})

Tasks (``tasks()``): ``"model"`` compares set-valued models of static maps
(conservatism ``mu``, bounded fraction, empirical soundness); ``"invariant_set"`` compares
certified controlled invariant sets for safety specifications (volume fraction of the safe
set, one-step invariance check). Both only use capabilities of the result (``bounds``;
``contains`` and ``safe_input``), so a method with other sets, no partition or no relation
fits; these capabilities are optional protocols (``BoxBounds``, ``Membership``,
``StaticController``, with ``ValueSet`` and ``ControllerProvider`` reserved for general
models and stateful controllers). Command line: ``python -m ddma.comparison --help``.
"""

from . import _builtin, _tasks  # noqa: F401  (registers the built-in tasks and methods)
from ._core import (
    ACCESS,
    EVALUATION_PURPOSES,
    PRESETS,
    BoxBounds,
    Budget,
    Citation,
    Context,
    ControllerProvider,
    GuaranteeSummary,
    Membership,
    Method,
    MethodContext,
    MethodView,
    Metric,
    Outcome,
    Results,
    Run,
    Spread,
    StaticController,
    Task,
    ValueSet,
    compare,
    default_budget,
    get_method,
    methods,
    metrics,
    register,
    register_metric,
    register_task,
    run_method,
    tasks,
    unregister,
)
from ._knowledge import Knowledge, flips, knowledge, register_knowledge, unregister_knowledge

__all__ = [
    "ACCESS",
    "EVALUATION_PURPOSES",
    "MethodContext",
    "MethodView",
    "BoxBounds",
    "Budget",
    "ControllerProvider",
    "Membership",
    "StaticController",
    "ValueSet",
    "Citation",
    "Context",
    "GuaranteeSummary",
    "Knowledge",
    "Method",
    "Metric",
    "Outcome",
    "PRESETS",
    "Results",
    "Run",
    "Spread",
    "Task",
    "compare",
    "default_budget",
    "get_method",
    "flips",
    "knowledge",
    "methods",
    "metrics",
    "register",
    "register_knowledge",
    "register_metric",
    "register_task",
    "run_method",
    "tasks",
    "unregister",
    "unregister_knowledge",
]
