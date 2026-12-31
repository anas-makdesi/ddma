"""Outside reachability tools (CORA, JuliaReach) in the comparison harness, as successor
oracles turned into grid abstractions (catalogue #17).

- ``ddma.reach_tools.cora.reach`` and ``ddma.reach_tools.juliareach.reach`` (model track,
  ``reach_avoid``): the tool's box of the reachable set at the sampling time of each (cell,
  input point) of the reference's grid (the grid and input points of
  ``ddma.symbolic.flow_bound`` and ``ddma.interval_reachability.ct_mixed_monotone.reach``),
  the grid abstraction of :func:`ddma.core.bound.oracles.build_oracle_abstraction` and the
  reach-avoid fixed point. Both tools get the vector field itself (as expressions, checked against
  the entry's Python vector field), so the runs compare the reachability methods on one grid.

- ``ddma.reach_tools.cora.zonotope.reach`` and ``ddma.reach_tools.juliareach.zonotope.reach``:
  the same, but a successor cell is kept only if it also meets the tool's zonotope at the
  sampling time (CORA's time-point zonotope; the zonotope enclosure of JuliaReach's Taylor
  model), not just its box (:func:`ddma.core.bound.oracles.build_oracle_abstraction` with
  ``use_sets=True``); metric ``box_transitions`` gives the count with boxes only.

The tools are optional: without MATLAB + CORA or Julia + ReachabilityAnalysis.jl the runs
are reported as not applicable. Each (cell, input) pair is one reachability problem for the
tool (tenths of a second), so the default pair limit is small (option ``max_pairs``).
"""

from __future__ import annotations

from ...catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ...catalogue._helpers import CellSet, _summary
from ...catalogue._records import grid_record
from ...comparison._core import register
from ...core import Citation
from ...core.guarantee.builders import Scope

#: default most (cell, input) pairs (option ``max_pairs``; ``None``: no limit)
MAX_PAIRS = 2_000


def _entry_system(view):
    from ...benchmarks import get

    try:
        return get(view.id).system
    except Exception:
        return None


def _applies(view):
    from ...methods.interval_reachability_recipe import _ct_applies
    from . import known_expression

    why = _ct_applies(view)
    if why:
        return why
    sys_ = _entry_system(view)
    if sys_ is None or known_expression(sys_.vector_field) is None:
        return "needs the entry's vector field as expressions (only the bicycle entries so far)"
    link = getattr(view.time, "sampled_from", None)
    if getattr(link, "disturbance", None) == "varying":
        # JuliaReach's TMJets is run with the disturbance held over each period, and the
        # CORA entries share this predicate so that both tools are compared on one system
        return "the tools are run with the disturbance held over each sampling period"
    return None


def _run(view, ctx, tool, sets=False):
    from ...catalogue._reach import (
        _avoid_boxes,
        _cells_inside,
        _cells_meeting,
        is_clipped,
        reach_grid,
    )
    from ...core.bound.oracles import build_oracle_abstraction
    from ...methods.grid_reach import FlowBoundController
    from ...synthesis.controllers import reach_avoid
    from . import cora_available, juliareach_available, oracle_from_system

    Xp, inputs, (_, centred) = reach_grid(view, ctx)
    limit = ctx.budget.options.get("max_pairs", MAX_PAIRS)
    if limit is not None and Xp.n_cells * len(inputs) > int(limit):
        raise NotApplicable(
            f"{Xp.n_cells * len(inputs):,} (cell, input) pairs exceed this budget's limit for "
            f"the method ({int(limit):,}; budget option max_pairs, None for no limit)"
        )
    available = cora_available if tool == "cora" else juliareach_available
    if not available():
        raise NotApplicable(
            "needs MATLAB with CORA (MATLAB Engine for Python)"
            if tool == "cora"
            else "needs Julia with ReachabilityAnalysis.jl (ddma.tools.reach.setup_juliareach)"
        )
    X = view.sets["X"]
    kw = {} if tool == "cora" else {"constant_disturbance": True}
    if sets:
        kw["set_order"] = int(ctx.budget.options.get("set_order", 10))
    oracle = oracle_from_system(
        _entry_system(view), tool, float(view.time.period), check_box=X, **kw
    )
    abst = build_oracle_abstraction(
        oracle,
        X,
        inputs,
        Xp,
        cells_may_leave_X=bool(centred) and not is_clipped(Xp),
        use_sets=sets,
    )
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    ctrl = FlowBoundController(reach_avoid(abst, target, avoid), time=view.time)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
        "tool_failures": int(oracle.failures),
    }
    if sets:
        metrics["box_transitions"] = int(abst.box_transitions)
    dist = (
        "disturbance as a time-varying uncertain input (Lipschitz-continuous signals in W)"
        if tool == "cora"
        else "disturbance held constant over each period, as the entry's sampled system holds "
        "it (TMJets has no time-varying disturbance)"
    )
    notes = (
        f"{oracle.name}; {dist}; {oracle.failures} of {oracle.calls} pairs not finished by "
        "the tool (disabled)",
        "sound by the method's published result (see the assumption); the tool's "
        "implementation, rounding and output are trusted, not recomputed by ddma",
    )
    if sets:
        notes += (
            f"successor cells meet the tool's box and its zonotope (order {oracle.set_order}): "
            f"{abst.n_transitions():,} transitions instead of {abst.box_transitions:,} with "
            "the box alone",
        )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P|) reachability problems of the tool over one period (each: the tool's "
            "own cost in its time steps, Taylor/zonotope orders and n_x)",
            None,
            "one reachability problem per (cell, input point)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
            None,
            "derived for ddma.reach_avoid; T is at most the number of cells",
        ),
    )
)
_COMMON_SOURCES = [
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    Citation("meyer2021interval", "Sec. 10.1, eq. (10.2)"),
    Citation("tabuada2009verification", "Thm. 6.10"),
]
_PARAMETERS = {
    "cells": "as ddma.symbolic.flow_bound (options cells_per_axis, grid)",
    "inputs": "as ddma.symbolic.flow_bound (options input_axes or input_cells)",
    "max_pairs": f"most (cell, input) pairs (default {MAX_PAIRS:,}; None: no limit)",
}


@register(
    "ddma.reach_tools.cora.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_applies,
    sources=[
        Citation("althoff2015introduction", "the CORA toolbox (toolbox paper)"),
        Citation("althoff2008reachability", "Secs. II-V, Prop. 1 (conservative linearization)"),
        Citation("wetzlinger2021adaptive", "adaptive tuning (CORA algs lin-/poly-adaptive)"),
        *_COMMON_SOURCES,
    ],
    parameters={
        **_PARAMETERS,
        "tool": "CORA nonlinearSys reach, alg lin, time step tau/10, 4 Taylor terms, "
        "zonotope order 50, tensor order 2",
    },
    description="CORA (Althoff) as a successor oracle on the model track: box of the "
    "reachable set at the sampling time per (cell, input point), grid abstraction on the "
    "reference's grid, reach-avoid fixed point",
    access="model",
    complexity=COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _cora_reach(view, ctx):
    return _run(view, ctx, "cora")


@register(
    "ddma.reach_tools.juliareach.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_applies,
    sources=[
        Citation("bogomolov2019juliareach", "the JuliaReach toolbox (toolbox paper)"),
        Citation("benet2019taylormodels", "validated solutions of ODEs with Taylor models"),
        *_COMMON_SOURCES,
    ],
    parameters={
        **_PARAMETERS,
        "tool": "JuliaReach TMJets, defaults of ReachabilityAnalysis.jl 0.33 "
        "(orderT 8, orderQ 2, abstol 1e-10)",
    },
    description="JuliaReach (TMJets, Taylor models) as a successor oracle on the model "
    "track: box of the reachable set at the sampling time per (cell, input point), grid "
    "abstraction on the reference's grid, reach-avoid fixed point",
    access="model",
    complexity=COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _juliareach_reach(view, ctx):
    return _run(view, ctx, "juliareach")


_ZONOTOPE_PARAMETERS = {
    **_PARAMETERS,
    "set_order": "generators per dimension of the tool's zonotope (default 10; the tool's "
    "own order reduction)",
}
_ZONOTOPE_SOURCES = [Citation("althoff2021set", "Def. 3 (zonotope)")]


@register(
    "ddma.reach_tools.cora.zonotope.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_applies,
    sources=[
        Citation("althoff2015introduction", "the CORA toolbox (toolbox paper)"),
        Citation("althoff2008reachability", "Secs. II-V, Prop. 1 (conservative linearization)"),
        *_ZONOTOPE_SOURCES,
        *_COMMON_SOURCES,
    ],
    parameters={
        **_ZONOTOPE_PARAMETERS,
        "tool": "CORA nonlinearSys reach, alg lin, time step tau/10, 4 Taylor terms, "
        "zonotope order 50, tensor order 2; set at tau reduced with reduce(Z, 'girard', "
        "set_order)",
    },
    description="CORA as a successor oracle that keeps its zonotope: a successor cell must "
    "meet the time-point zonotope at the sampling time, not only its box; same grid and "
    "fixed point as ddma.reach_tools.cora.reach",
    access="model",
    complexity=COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _cora_zonotope_reach(view, ctx):
    return _run(view, ctx, "cora", sets=True)


@register(
    "ddma.reach_tools.juliareach.zonotope.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_applies,
    sources=[
        Citation("bogomolov2019juliareach", "the JuliaReach toolbox (toolbox paper)"),
        Citation("benet2019taylormodels", "validated solutions of ODEs with Taylor models"),
        *_ZONOTOPE_SOURCES,
        *_COMMON_SOURCES,
    ],
    parameters={
        **_ZONOTOPE_PARAMETERS,
        "tool": "JuliaReach TMJets, defaults of ReachabilityAnalysis.jl 0.33; zonotope "
        "enclosure of the Taylor model at tau, reduced with LazySets reduce_order(Z, "
        "set_order)",
    },
    description="JuliaReach as a successor oracle that keeps a zonotope: a successor cell "
    "must meet the zonotope enclosure of the Taylor model at the sampling time, not only its "
    "box; same grid and fixed point as ddma.reach_tools.juliareach.reach",
    access="model",
    complexity=COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _juliareach_zonotope_reach(view, ctx):
    return _run(view, ctx, "juliareach", sets=True)
