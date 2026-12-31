"""Catalogue recipes of the controllers that read the state with an error, on the
``output_safety_control`` task (entries with a reading error ``sets["V"]``, batch H2 of the
comparison; :mod:`ddma.methods.measured_control`):

- ``ddma.measured.reading_cells.horizon``: no memory, acts on the cell of the current reading
  (Liu and Ozay 2016; Reissig, Weber and Rungger 2017, Sec. VI-B; R-0075);
- ``ddma.knowledge.horizon``: keeps a knowledge box of the states consistent with its readings
  (Majumdar, Ozay and Schmuck 2020; R-0076).

Anas Makdesi's reduced-model controller that measures the plant (R-0038, with reading errors
R-0083) is registered in :mod:`ddma.methods.reduced_control_recipe` and runs on the same
entries."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._reduced_control import TASK, reading_error
from ..comparison._verification import horizon_steps
from ..core import Box, NoRecord
from ..core.guarantee.builders import Scope
from .measured_control import LIU_OZAY, MAJUMDAR, REISSIG_VI
from .reduced_control import state_range

#: knowledge boxes grow like (cells^2 / 2)^n_x: not run above this state dimension
MAX_KNOWLEDGE_DIM = 3


def _needs_reading_error(view):
    if reading_error(view) is None:
        return "for entries whose controller reads the state with an error (sets['V'])"
    return None


def _knowledge_applies(view):
    why = _needs_reading_error(view)
    if why:
        return why
    if view.n_x > MAX_KNOWLEDGE_DIM:
        return (
            f"knowledge boxes grow like (cells^2 / 2)^n_x; not run above {MAX_KNOWLEDGE_DIM} "
            f"state dimensions (entry has {view.n_x})"
        )
    return None


def _inputs(view, ctx, option: str = "input_points", default: int = 8) -> np.ndarray:
    """``options[option]`` evenly spaced values per input axis of U, product grid."""
    U = view.sets["U"]
    k = int(ctx.budget.options.get(option, default))
    axes = [np.linspace(a, b, k) for a, b in zip(U.lo, U.hi)]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def _state_box(view, steps: int) -> Box:
    """The entry's box ``X`` when it is bounded, else the box hull of the states reachable in
    ``steps`` steps from ``X0`` (exact ranges, :func:`ddma.methods.reduced_control.state_range`),
    widened by 5 % (a choice of grid placement; pairs whose successors may leave it are
    disabled, which is sound)."""
    X = view.sets.get("X")
    if isinstance(X, Box) and np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi)):
        return X
    s = view.system
    E = s.E if s.E.shape[1] else None
    lo, hi = state_range(s.A, s.B, s.c, view.sets["X0"], view.sets["U"], steps=steps, E=E,
                         W=view.sets["W"])  # fmt: skip
    glo, ghi = lo.min(axis=0), hi.max(axis=0)
    w = np.maximum(ghi - glo, 1e-9)
    return Box(glo - 0.05 * w, ghi + 0.05 * w)


@register(
    "ddma.measured.reading_cells.horizon",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=_needs_reading_error,
    sources=(REISSIG_VI, LIU_OZAY),
    parameters={
        "reading cells per axis": "options['cells_reading'] (default options['cells_full'])",
        "inputs": "options['input_points'] evenly spaced values per input axis",
        "controller": "acts on the cell of the current reading; memory: the step only",
    },
    description="grid of reading cells on X + V; each cell's successors from every state that "
    "may be read there, widened by the error again (R-0075); robust safe labels; "
    "finite-horizon safety game",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(prod(K_i) P)",
                None,
                "derived: one box image per reading cell and input point",
            ),
            ComplexityStep(
                "synthesis", "O(N prod(K_i) P S)", None, "derived: S successor cells per pair"
            ),
        )
    ),
)
def _reading_cells(view, ctx):
    from .measured_control import reading_cell_horizon

    N = horizon_steps(view)
    opts = ctx.budget.options
    cells = tuple(opts.get("cells_reading", opts.get("cells_full", (3,) * view.n_x)))
    X = _state_box(view, N)
    res = reading_cell_horizon(
        view.system,
        X,
        view.sets["V"],
        view.sets["W"],
        view.spec.sets["safe_output"],
        N,
        inputs=_inputs(view, ctx),
        cells=cells,
    )
    hc = res.controller.controller
    return Outcome(
        _summary(res.guarantee),
        result=res,
        metrics={
            "representation_size": res.abstraction.n_states,
            "winning_cells_step0": float(hc.winning_fraction(0)),
        },
        representation="reading cells",
        record=res.abstraction.as_abstraction,
    )


@register(
    "ddma.knowledge.horizon",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=_knowledge_applies,
    sources=(MAJUMDAR, REISSIG_VI),
    parameters={
        "reading cells per axis": "options['cells_reading']",
        "knowledge cells per axis": "options['cells_knowledge'] (lined up with the readings)",
        "inputs": "options['input_points'] evenly spaced values per input axis",
        "controller": "keeps a knowledge box of the states consistent with its readings and "
        "inputs (R-0076), and the step",
    },
    description="knowledge boxes on a grid of X: start from the first reading's cell, after "
    "each input split the box into its cells, step them, keep those that may give the next "
    "reading (R-0076); robust safe labels; finite-horizon safety game",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(B P c)",
                None,
                "derived: B knowledge boxes reached (at most (K^2/2)^n_x), P inputs, c "
                "knowledge cells per box",
            ),
            ComplexityStep("synthesis", "O(N B P S)", None, "derived: S successor boxes per pair"),
        )
    ),
)
def _knowledge(view, ctx):
    from .measured_control import knowledge_horizon

    N = horizon_steps(view)
    opts = ctx.budget.options
    if "cells_reading" not in opts or "cells_knowledge" not in opts:
        raise ValueError("the budget must give options['cells_reading'] and ['cells_knowledge']")
    X = _state_box(view, N)
    res = knowledge_horizon(
        view.system,
        X,
        view.sets["V"],
        view.sets["W"],
        view.spec.sets["safe_output"],
        N,
        inputs=_inputs(view, ctx),
        reading_cells=tuple(opts["cells_reading"]),
        knowledge_cells=tuple(opts["cells_knowledge"]),
    )
    hc = res.controller.controller
    return Outcome(
        _summary(res.guarantee),
        result=res,
        metrics={
            "representation_size": res.abstraction.n_states,
            "winning_cells_step0": float(hc.winning_fraction(0)),
        },
        representation="knowledge boxes",
        record=NoRecord(
            "history_relation",
            "knowledge boxes abstract the system of reading histories (R-0076), whose record "
            "ddma does not build yet",
        ),
    )
