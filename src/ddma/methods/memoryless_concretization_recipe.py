"""Grids whose abstract inputs are local feedbacks (Calbert, Mattenet, Girard and Jungers,
HSCC 2024) in the comparison harness (:mod:`ddma.methods.memoryless_concretization`).

- ``ddma.memoryless_concretization.safety`` (``invariant_set``) and
  ``ddma.memoryless_concretization.reach`` (``reach_avoid``): the grid, the input points and
  the box images of ``ddma.jacobian_image.safety`` and ``.reach``, but each input point is
  used three times: as a constant input, and with a feedback of half and of full size that
  pulls the states of a cell together. The constant inputs are always among them, so the
  winning set contains that of ``ddma.jacobian_image`` on the same grid; the difference
  measures what a memoryless concretization relation gains over a feedback refinement
  relation. With a finite input set only constant inputs are left.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Box, Citation
from ..core.builders import Scope
from .jacobian_image_recipe import _reach_applies, _safety_applies

_CALBERT = Citation("calbert2024memoryless", "Defs. 7 and 8, Sec. IV")
_IMAGE = Citation("makdesi2023thesis", "Sec. 3.1.2, Def. 8, Prop. 7, eqs. (3.10)-(3.11)")
_PARAMETERS = {
    "overlap": "option, default 0: share of its width by which a cell grows on each side",
    "points_per_axis": "option, default 3",
    "gains": "constant input, half and full least-squares gain (cancelling_gains)",
}


def _complexity(synthesis, source):
    return Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(G |P| (prod_j ((r - 1) K_j + 1) c_f + |Q| r^n_x n_x^2)): the box images of "
                "ddma.jacobian_image for each of G = 3 gains",
                None,
                "derived: one image per (cell, input point, gain)",
            ),
            ComplexityStep("synthesis", synthesis, None, source),
            ComplexityStep(
                "query",
                "O(sum_j log K_j + c (n_x + G |P|)) per state, c the number of cells that "
                "contain it",
                None,
                "derived: look up the cells, take a winning one",
            ),
        )
    )


def _abstraction(view, ctx, cells, inputs):
    from .memoryless_concretization import feedback_abstraction

    k, n, opts = knowledge(view), view.n_x, ctx.budget.options
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the step without disturbance; [w_lo, w_hi] bounds the difference
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    return feedback_abstraction(
        f,
        (k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:]),
        view.sets["X"],
        view.sets["U"],
        cells,
        inputs,
        overlap=float(opts.get("overlap", 0.0)),
        w_lo=k.w_lo,
        w_hi=k.w_hi,
        points_per_axis=int(opts.get("points_per_axis", 3)),
        origin=f"the entry's knowledge ({k.origin})",
        time=view.time,
    )


def _outcome(view, abst, ctrl, extra=()):
    on = abst.transitions.enabled_mask
    metrics = {
        "n_samples": abst.n_evaluations,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.transitions.n_transitions(),
    }
    used = ctrl.allowed[ctrl.domain].reshape(-1, len(abst.interface.gains), len(
        abst.interface.points)).any(axis=2)  # fmt: skip
    needs = 100 * float(np.mean(~used[:, 0] & used.any(axis=1))) if len(used) else 0.0
    notes = (
        f"{len(abst.interface.gains)} gains times {len(abst.interface.points)} input points; "
        f"{100 * float(on.mean()):.1f} % of (cell, input) pairs enabled",
        f"{needs:.1f} % of the winning cells have no allowed constant input",
        *extra,
    )
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning cells", notes,
        record=lambda: abst.as_abstraction(concrete_of(view, abst.cover.box)),
    )  # fmt: skip


@register(
    "ddma.memoryless_concretization.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_safety_applies,
    sources=[_CALBERT, _IMAGE, Citation("tabuada2009verification", "Thm. 6.6")],
    parameters={
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included (as ddma.jacobian_image.safety)",
        **_PARAMETERS,
    },
    description="local feedbacks as abstract inputs through a memoryless concretization "
    "relation, on the grid and with the box images of ddma.jacobian_image.safety",
    access="model",
    complexity=_complexity(
        "O(|Q| G |P| T) for T rounds of the fixed point", "derived for the safety fixed point"
    ),
    version="1",
)
def _safety(view, ctx):
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    abst = _abstraction(view, ctx, cells, input_points(view.sets["U"], k_u))
    S = view.spec.sets["safe"]
    return _outcome(view, abst, abst.safety(Box(S.lo, S.hi)))


@register(
    "ddma.memoryless_concretization.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_reach_applies,
    sources=[_CALBERT, _IMAGE, Citation("tabuada2009verification", "Thm. 6.10")],
    parameters={
        "grid, inputs": "those of ddma.jacobian_image.reach (budget options cells_per_axis, "
        "grid, input_axes)",
        **_PARAMETERS,
    },
    description="local feedbacks as abstract inputs through a memoryless concretization "
    "relation, on the grid and with the box images of ddma.jacobian_image.reach",
    access="model",
    complexity=_complexity(
        "O(|Q| G |P| T) for T rounds of the fixed point", "derived for the reach-avoid fixed point"
    ),
    version="1",
)
def _reach(view, ctx):
    from ..catalogue._reach import _avoid_boxes, reach_grid

    grid, inputs, _ = reach_grid(view, ctx)
    abst = _abstraction(view, ctx, grid, inputs)
    ctrl = abst.reach_avoid(view.spec.sets["target"], _avoid_boxes(view.spec.sets.get("avoid")))
    return _outcome(view, abst, ctrl)
