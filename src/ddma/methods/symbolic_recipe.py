"""Catalogue recipes of the symbolic abstractions of :mod:`ddma.methods.symbolic`.

``ddma.symbolic.monotone`` (safety, from a monotone model) and ``ddma.symbolic.flow_bound``,
the model-track reference of the ``reach_avoid`` task: a feedback-refinement abstraction from
the known sampled system and its flow bounds (Reissig et al. 2017, Defs. VIII.2-VIII.3,
Thm. VIII.4), the reach-avoid fixed point (Tabuada 2009, Thm. 6.10, avoid cells removed) and
the static refined controller (Reissig et al. 2017, Thm. VI.3).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import (
    Complexity,
    ComplexityStep,
    Outcome,
)
from ..catalogue._helpers import _SYMBOLIC_STEPS, TAC, CellSet, _needs, _summary, _symbolic
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    _avoid_boxes,
    _cells_inside,
    _cells_meeting,
    _needs_flow_and_boxes,
    is_clipped,
    reach_grid,
)
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
    Citation,
)
from ..core.guarantee.builders import Scope
from .grid_reach import (
    FRR_SOURCE,
    REACH_SOURCE,
    REFINE_SOURCE,
    FlowBoundController,
    build_flow_bound_abstraction,
)

COMPLEXITY = {
    "ddma.symbolic.monotone": Complexity(
        (
            ComplexityStep(
                "model",
                "O(K log(|Q||P|) + |Q||P|) per state coordinate",
                Citation(TAC, "Sec. II-C.2, Prop. 6; Sec. III-B"),
                "Prop. 6 on the partition of X x U (|Q||P| cells), as Sec. III-B builds it",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
}


@register(
    "ddma.symbolic.monotone",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.symbolic.monotone"],
    task="invariant_set",
    applies=_needs("safety", "signs", "grid", "w"),
    sources=[Citation(TAC, "Thm. 2, Thm. 3")],
    description="partitioned simulating map, symbolic abstraction, maximal safety controller",
)
def _sym_monotone(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)

    def model(X, U, Xn, joint):
        return PartitionedSimulatingMap.from_data(
            np.hstack([X, U]), Xn, joint, k.w_lo, k.w_hi, signs=k.signs
        )

    res, m, note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    return Outcome(g, res, m, "winning cells", note, record=record)


FLOW_BOUND_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| n_x^3 + |Q| |P| n_x) plus |Q| |P| simulations",
            None,
            "one matrix exponential per input point (growth bound of Thm. VIII.5), one "
            "successor of the cell centre per (cell, input) and its index box; derived "
            "(the source states run times only; docs/methods/reissig2017.md)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
            None,
            "derived for ddma.reach_avoid; T is at most the number of cells",
        ),
    )
)


@register(
    "ddma.symbolic.flow_bound",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_flow_and_boxes,
    sources=[FRR_SOURCE, REACH_SOURCE, REFINE_SOURCE],
    parameters={
        "cells": "per axis: options['cells_per_axis'] if given, else budget cells",
        "inputs": "product of options['input_axes'] (points per input axis) if given, else "
        "options['input_cells'] (default 7) points per input axis, ends included",
        "grid": "options['grid']: 'aligned' (default, cells tile X), 'centred' (cell "
        "centres on both ends of each axis, as Reissig et al. 2017, Sec. IX-A, face cells cut "
        "to X) or 'centred_unclipped' (the same lattice sticking out of X by half a cell)",
    },
    description="Reissig, Weber, Rungger 2017 on the model track (ddma.methods.symbolic): grid "
    "abstraction from the true sampled system and a growth bound (Thm. VIII.5 or another "
    "componentwise one if known, else from flow bounds), reach-avoid fixed point",
    access="model",
    complexity=FLOW_BOUND_COMPLEXITY,
    # 2: growth bound from ddma.methods.symbolic (Thm. VIII.5 widened by 1e-9; PR 67)
    # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _flow_bound_reach(view, ctx):
    from ..synthesis.controllers import reach_avoid

    F = knowledge(view).flow
    X = view.sets["X"]
    Xp, inputs, (cells, centred) = reach_grid(view, ctx)
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_center = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    G = knowledge(view).growth_bound
    # the step function, not the record: the abstraction is stored (pickled) with the run,
    # and the record's concrete side is given when the record is built (grid_record)
    abst = build_flow_bound_abstraction(
        view.system.step, X, inputs, F, cells, w_center, G, centred, clip=is_clipped(Xp)
    )
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    ctrl = FlowBoundController(reach_avoid(abst, target, avoid), time=view.time)
    metrics = {
        "n_samples": abst.n_states * abst.n_inputs,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    if G is None:
        how = (
            f"growth radius {abst.radius[0, 0]:.3g} in every coordinate (L_x = {F.L_x:.4g}, "
            f"L_w = {F.L_w:.4g})"
        )
    else:
        how = "componentwise growth bound per input, radii up to " + ", ".join(
            f"{r:.3g}" for r in abst.radius.max(axis=0)
        )
    notes = (f"{how}; flow bounds: {F.origin}",)
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
