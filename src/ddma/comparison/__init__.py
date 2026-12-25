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
set, one-step invariance check); ``"online_control"`` drives the true system with a
learning controller through the entry's scenario and scores the run (unsafe steps, time
per step against the sampling period, steps per lap, prediction error at the visited
states; an open list, ``register_online_score``). They only use capabilities of the
result (``bounds``; ``contains`` and ``safe_input``; ``act`` and ``learn``), so a method
with other sets, no partition or no relation fits; these capabilities are optional
protocols (``BoxBounds``, ``Membership``, ``LearningController``,
``StaticController`` with its batched fast path ``BatchController``, with ``ValueSet``
and ``ControllerProvider`` reserved for general models and stateful controllers).

Ranking: every metric with a criterion family and an order is a *criterion*
(``criteria()``; the families, ``families()``, and the criteria are open registries:
``register_family``, ``register_criterion``). ``Results.dominance`` compares the methods
of one benchmark by Pareto dominance over these criteria, without weights, after a
soundness gate (refuted or vacuous runs are listed, never ranked), within groups of runs
(``GROUPINGS``: information track, guarantee kind, or any ``register_grouping``).
Stored results (:class:`ResultStore`): ``compare(..., store="results/")`` loads every run
already computed with the same method version, entry, budget and data instead of rerunning
it, and saves the new ones with their computed sets, so slow methods run once and figures
(:mod:`ddma.comparison.figures`) and new criteria need no rerun.

Command line: ``python -m ddma.comparison --help``.
"""

# registers the built-in tasks (the methods' recipes live next to the methods and are
# loaded by the catalogue, ddma.catalogue.BUILTIN_RECIPES)
from . import _samplers, _tasks, _verification, _reduced_control, _online  # noqa: F401, I001
from ._core import (
    ACCESS,
    COMPLEXITY_SYMBOLS,
    CRITERION_KINDS,
    EVALUATION_PURPOSES,
    POINTWISE,
    PRESETS,
    BatchController,
    BoxBounds,
    Budget,
    Citation,
    Complexity,
    ComplexityStep,
    Context,
    ControllerProvider,
    Criterion,
    Family,
    GuaranteeSummary,
    Membership,
    MethodContext,
    MethodEntry,
    MethodView,
    Metric,
    Outcome,
    Results,
    Run,
    Spread,
    Answering,
    StaticController,
    Task,
    ValueSet,
    compare,
    criteria,
    default_budget,
    with_sample_limit,
    families,
    get_method,
    methods,
    metrics,
    register,
    register_criterion,
    register_family,
    register_metric,
    register_sampler,
    register_task,
    retire_criterion,
    run_method,
    sampled_entry,
    tasks,
    unregister,
)
from ..catalogue import NotApplicable
from ._criteria import (
    GROUPINGS,
    CommonRegionCriterion,
    Dominance,
    PairVerdict,
    common_criteria,
    common_region_values,
    dominance,
    register_common_criterion,
    register_grouping,
)
from ..catalogue._knowledge import (
    FlowBounds,
    Knowledge,
    flips,
    knowledge,
    register_knowledge,
    unregister_knowledge,
)
from ._store import (
    EXECUTION_OPTIONS,
    LEVELS,
    STORE_FORMAT,
    Codec,
    GridWinningSet,
    ResultStore,
    StoredRun,
    codecs,
    key_components,
    provenance,
    register_codec,
    register_execution_option,
    run_key,
)
from ._between import (
    between_samples_checks,
    register_between_samples,
    register_stay_in,
    stay_in,
)
from ._tasks import answer_metrics, certified_inputs
from ._online import (
    ONLINE_SCORES,
    LearningController,
    OnlineScenario,
    OnlineScore,
    ScoreContext,
    online_scenario,
    register_online_score,
    retire_online_score,
    run_online,
    score_run,
)

__all__ = [
    "ONLINE_SCORES",
    "LearningController",
    "OnlineScenario",
    "OnlineScore",
    "ScoreContext",
    "online_scenario",
    "register_online_score",
    "retire_online_score",
    "run_online",
    "score_run",
    "Codec",
    "EXECUTION_OPTIONS",
    "GridWinningSet",
    "LEVELS",
    "ResultStore",
    "STORE_FORMAT",
    "StoredRun",
    "codecs",
    "key_components",
    "provenance",
    "register_codec",
    "register_execution_option",
    "run_key",
    "CommonRegionCriterion",
    "Complexity",
    "ComplexityStep",
    "COMPLEXITY_SYMBOLS",
    "common_criteria",
    "common_region_values",
    "register_common_criterion",
    "POINTWISE",
    "CRITERION_KINDS",
    "Criterion",
    "Dominance",
    "GROUPINGS",
    "register_grouping",
    "retire_criterion",
    "Family",
    "PairVerdict",
    "criteria",
    "dominance",
    "families",
    "register_criterion",
    "register_family",
    "ACCESS",
    "EVALUATION_PURPOSES",
    "MethodContext",
    "MethodView",
    "NotApplicable",
    "BatchController",
    "certified_inputs",
    "answer_metrics",
    "BoxBounds",
    "Budget",
    "ControllerProvider",
    "Membership",
    "Answering",
    "StaticController",
    "ValueSet",
    "Citation",
    "Context",
    "GuaranteeSummary",
    "FlowBounds",
    "Knowledge",
    "MethodEntry",
    "Metric",
    "Outcome",
    "PRESETS",
    "Results",
    "Run",
    "Spread",
    "Task",
    "compare",
    "default_budget",
    "with_sample_limit",
    "get_method",
    "flips",
    "knowledge",
    "methods",
    "metrics",
    "register",
    "register_knowledge",
    "register_metric",
    "register_sampler",
    "register_between_samples",
    "between_samples_checks",
    "register_stay_in",
    "stay_in",
    "register_task",
    "run_method",
    "sampled_entry",
    "tasks",
    "unregister",
    "unregister_knowledge",
]
