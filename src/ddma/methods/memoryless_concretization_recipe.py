"""Grids whose abstract inputs are local feedbacks (Calbert, Mattenet, Girard and Jungers,
HSCC 2024) in the comparison harness (:mod:`ddma.methods.memoryless_concretization`).

- ``ddma.memoryless_concretization.safety`` (``invariant_set``) and
  ``ddma.memoryless_concretization.reach`` (``reach_avoid``): the grid, the input points and
  the box images of ``ddma.jacobian_image.safety`` and ``.reach``, but each input point is
  used three times: as a constant input, and with a feedback of half and of full size that
  pulls the states of a cell together. The constant inputs are always among them, so the
  difference to ``ddma.jacobian_image`` measures what a memoryless concretization relation
  gains over a feedback refinement relation. Two things can make the winning set smaller
  instead: a cell overlap (option ``overlap``), and steps that may end exactly on the border
  of the grid, which are refused here and accepted there. With a finite input set only
  constant inputs are left.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..comparison._store import Codec, register_codec
from ..core import Box, Citation
from ..core.guarantee.builders import Scope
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


def _is_controller(result):
    from .memoryless_concretization import MemorylessController

    return isinstance(result, MemorylessController)


def _encode(c, level):
    """The plain arrays of a controller (:func:`_decode` lists what they mean)."""
    cover, inter = c.abstraction.cover, c.abstraction.interface
    arrays = {
        "X_lo": cover.box.lo,
        "X_hi": cover.box.hi,
        "domain": c.domain,
        "allowed_domain": c.allowed[c.domain],
        "points": inter.points,
        "gains": inter.gains,
        **{f"edges_{j}": np.asarray(e) for j, e in enumerate(cover.partition.edges)},
    }
    if inter.U is not None:
        arrays |= {"U_lo": np.asarray(inter.U.lo), "U_hi": np.asarray(inter.U.hi)}
    if c.value is not None:
        arrays["value_domain"] = c.value[c.domain]
    T = c.abstraction.transitions
    if level == "full" and T is not None:
        arrays |= {"enabled": T.enabled_mask, "first": T.first, "last": T.last}
    return arrays, {"type": type(c).__name__, "overlap": cover.overlap}


def _decode(arrays, meta):
    """The controller without its transitions (they are not stored at level ``"set"``) and
    so without a guarantee."""
    from ..core.finite_model.rectangular import RectangularPartition
    from .memoryless_concretization import BoxCover, CellFeedbacks, MemorylessController

    X = Box(arrays["X_lo"], arrays["X_hi"])
    edges = [np.asarray(arrays[f"edges_{j}"], float) for j in range(len(X.lo))]
    cover = BoxCover(RectangularPartition(edges), float(meta["overlap"]), X)
    U = Box(arrays["U_lo"], arrays["U_hi"]) if "U_lo" in arrays else None
    interface = CellFeedbacks(cover, arrays["points"], arrays["gains"], U)
    domain = np.asarray(arrays["domain"], bool)
    allowed = np.zeros((domain.size, interface.n_inputs), bool)
    allowed[domain] = arrays["allowed_domain"]
    value = None
    if "value_domain" in arrays:
        value = np.full(domain.size, np.inf)
        value[domain] = arrays["value_domain"]
    cells = SimpleNamespace(cover=cover, interface=interface, transitions=None)
    return MemorylessController(cells, domain, allowed, value)


register_codec(
    Codec(
        "cell_feedbacks",
        matches=_is_controller,
        encode=_encode,
        decode=_decode,
        description=(
            "winning cells of a controller with local feedbacks (R-0147): X_lo, X_hi, edges_i "
            "(cell edges per axis; every cell grows by the share 'overlap' of the metadata on "
            "each side, cut to X), domain (winning cells, C order), allowed_domain (allowed "
            "inputs, rows of the winning cells in order; input g * len(points) + i has the "
            "gain gains[g] and the input point points[i]), U_lo/U_hi (input box), "
            "value_domain (proven steps to the target, reach-avoid only). Level 'full' adds "
            "enabled, first and last (closed index box of the successor cells)."
        ),
    ),
    replace_existing=True,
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
