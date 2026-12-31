"""Optimized cell shapes (Weber, Rungger, Reissig 2017) in the comparison harness.

``ddma.cell_shape.flow_bound`` (model track, task ``reach_avoid``): the method
``ddma.symbolic.flow_bound`` with the same number of cells, but with the cell aspect ratio
chosen to minimise the predicted number of transitions ([weber2017optimized], eqs. (2),
(23)-(24)) for the entry's componentwise growth bound (needs one of the form
:math:`\\beta(r, u) = \\Phi(u) r + v(u)`, such as Thm. VIII.5 of [reissig2017feedback]).
Every width stays within a factor (``options['shape_ratio_bound']``, default 2) of the shared
grid's width (the source's example bounds every width by 0.17, about 1.75 times its naive
velocity width; without bounds the minimiser need not exist, Thm. V.2: for the vehicle the
heading axis has no growth and its optimal width tends to 0). The widths are rounded to
whole cell counts by :func:`ddma.methods.cell_shape.cells_for_widths` (ddma's rule).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import CellSet, _summary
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
from ..core import Citation
from ..core.guarantee.builders import Scope
from .grid_reach import (
    FRR_SOURCE,
    REACH_SOURCE,
    REFINE_SOURCE,
    FlowBoundController,
    build_flow_bound_abstraction,
)

SHAPE_SOURCE = Citation("weber2017optimized", "eqs. (2), (23)-(24), Thms. IV.1-V.4")


def _applies(view):
    why = _needs_flow_and_boxes(view)
    if why:
        return why
    G = knowledge(view).growth_bound
    if G is None or not callable(getattr(G, "matrices", None)):
        return "needs a componentwise growth bound affine in r (Phi(u) r + v(u))"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "cell shape",
            "O(|P| n_x^2) per solver iteration (one E per input point), the matrix exponentials "
            "once, plus 2^n_x roundings",
            None,
            "derived for ddma.methods.cell_shape (projected gradient in log widths)",
        ),
        ComplexityStep(
            "abstraction and synthesis",
            "O(|P| n_x^3 + |Q| |P| n_x) plus |Q| |P| simulations, then O(|Q| |P| T)",
            None,
            "derived: as ddma.symbolic.flow_bound on the chosen grid (T fixed-point rounds)",
        ),
    )
)


@register(
    "ddma.cell_shape.flow_bound",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies,
    sources=[SHAPE_SOURCE, FRR_SOURCE, REACH_SOURCE, REFINE_SOURCE],
    parameters={
        "cells": "the number of cells of the shared reach grid, aspect ratio optimised",
        "inputs": "the shared input points (as ddma.symbolic.flow_bound)",
        "shape_ratio_bound": "options['shape_ratio_bound'] (default 2): every width within "
        "this factor of the shared grid's width",
    },
    description="Weber, Rungger, Reissig 2017 on the model track (ddma.methods.cell_shape): the "
    "growth-bound abstraction of ddma.symbolic.flow_bound on a grid with the same cell "
    "volume whose aspect ratio minimises the predicted number of transitions",
    access="model",
    complexity=COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="2",
)
def _cell_shape_reach(view, ctx):
    from ..synthesis.controllers import reach_avoid
    from .cell_shape import (
        cells_for_widths,
        growth_bound_coefficients,
        optimal_cell_widths,
        predicted_transitions,
    )

    F = knowledge(view).flow
    G = knowledge(view).growth_bound
    X = view.sets["X"]
    grid, inputs, (cells0, centred) = reach_grid(view, ctx)
    clip = is_clipped(grid)
    lat = grid.lattice_edges if clip else grid.edges  # the lattice before clipping
    span = np.array([e[-1] - e[0] for e in lat])
    w0 = span / cells0
    k = float(ctx.budget.options.get("shape_ratio_bound", 2.0))
    if not k >= 1:
        raise ValueError("shape_ratio_bound must be at least 1")
    coefs = growth_bound_coefficients(G, inputs)
    growth = None
    if callable(getattr(G, "matrix", None)):  # Thm. V.4's condition is stated in L(u)
        growth = [(G.matrix(u), G.matrices(u)[1], None) for u in inputs]
    shape = optimal_cell_widths(
        coefs, float(np.prod(w0)), lower=w0 / k, upper=w0 * k, growth_matrices=growth
    )
    # cell counts on the box the grid is built from (X; for 'centred' the counts of centres)
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    cells = cells_for_widths(lo, hi, shape.widths, coefs) + (1 if centred else 0)
    cells = np.maximum(cells, 2 if centred else 1)
    if float(np.prod(cells.astype(float))) > 5e6:
        raise NotApplicable("the reshaped grid has too many cells")
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_center = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    abst = build_flow_bound_abstraction(
        view.system.step, X, inputs, F, cells, w_center, G, centred, clip=clip
    )
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target_cells = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    ctrl = FlowBoundController(reach_avoid(abst, target_cells, avoid), time=view.time)
    eta = abst.X.lattice()[1]  # the cell widths (of the lattice, before clipping)
    pred0 = float(predicted_transitions(w0, coefs, float(np.prod(cells0))))
    pred = float(predicted_transitions(eta, coefs, float(abst.n_states)))
    metrics = {
        "n_samples": abst.n_states * abst.n_inputs,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"cells {cells.tolist()} instead of {np.asarray(cells0).tolist()}; widths "
        + ", ".join(f"{v:.3g}" for v in eta)
        + f"; predicted transitions {pred:.3g} (shared grid {pred0:.3g}); unique optimum by "
        f"Thm. V.4: {shape.unique}; active width bounds {shape.active.tolist()}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
