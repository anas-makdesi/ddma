"""Catalogue recipe of the controller whose readings are inexact, late and sometimes lost, on the
``output_safety_control`` task (entries with a reading error ``sets["V"]``):

- ``ddma.late_readings.knowledge.horizon``: knowledge boxes with a loss pattern, every reading
  one period late by default and one lost at times (:mod:`ddma.methods.late_readings`, R-0266).

The entries themselves have no network. The controller holds back and drops readings as the
worst network it was built for would, so its numbers show what late and lost readings cost
against ``ddma.knowledge.horizon``, which has the same grids unless they are halved here
(``MAX_CELLS``)."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._reduced_control import TASK
from ..comparison._verification import horizon_steps
from ..core import NoRecord, ReadingLosses
from ..core.guarantee.builders import Scope
from .late_readings import LATE_SOURCES
from .measured_control import MAJUMDAR, REISSIG_VI
from .measured_control_recipe import _inputs, _knowledge_applies, _state_box

#: largest number of pairs (state of the game, input)
MAX_PAIRS = 2e8
#: the shared grids are halved until they have at most this many knowledge cells: the number of
#: boxes grows with the square of the number of cells per axis, and each delay multiplies it by
#: the number of inputs
MAX_CELLS = 500


def _grids(opts) -> tuple:
    """``(reading cells, knowledge cells)``: the shared grids, both halved together, so that
    they stay lined up."""
    r, k = tuple(opts["cells_reading"]), tuple(opts["cells_knowledge"])
    while np.prod(k) > MAX_CELLS and all(c % 2 == 0 for c in r + k):
        r, k = tuple(c // 2 for c in r), tuple(c // 2 for c in k)
    return r, k


@register(
    "ddma.late_readings.knowledge.horizon",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=_knowledge_applies,
    sources=LATE_SOURCES + (MAJUMDAR, REISSIG_VI),
    parameters={
        "reading cells per axis": "options['cells_reading'], halved until at most 500 "
        "knowledge cells are left",
        "knowledge cells per axis": "options['cells_knowledge'], halved together with the readings",
        "inputs": "options['late_input_points'] (default 3) evenly spaced values per input axis",
        "delays": "options['late_delays'] = (reading, input), in periods (default (1, 0))",
        "losses": "options['late_losses'], most readings lost in a row (default 1)",
    },
    description="knowledge boxes joined with the state of the loss pattern; every packet held "
    "until its largest delay, which delays the inputs of the game (R-0266); robust safe "
    "labels; finite-horizon safety game",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(B P c)",
                None,
                "derived: B pairs of a knowledge box and a loss state, P inputs, c knowledge "
                "cells per box",
            ),
            ComplexityStep(
                "synthesis",
                "O(N B P^(d + 1) S)",
                None,
                "derived: S successors per pair, d periods of delay",
            ),
        )
    ),
)
def _late(view, ctx):
    from .late_readings import late_horizon
    from .networked_control import NetworkDelays

    N = horizon_steps(view)
    opts = ctx.budget.options
    if "cells_reading" not in opts or "cells_knowledge" not in opts:
        raise ValueError("the budget must give options['cells_reading'] and ['cells_knowledge']")
    reading_cells, knowledge_cells = _grids(opts)
    delays = NetworkDelays(*opts.get("late_delays", (1, 0)))
    inputs = _inputs(view, ctx, "late_input_points", 3)
    c = late_horizon(
        view.system,
        _state_box(view, N),
        view.sets["V"],
        view.sets["W"],
        view.spec.sets["safe_output"],
        N,
        delays,
        inputs=inputs,
        reading_cells=reading_cells,
        knowledge_cells=knowledge_cells,
        losses=ReadingLosses.in_a_row(int(opts.get("late_losses", 1))),
        max_states=int(
            MAX_PAIRS / len(inputs) ** (delays.sensor_steps + delays.actuator_steps + 1)
        ),
    )
    return Outcome(
        _summary(c.guarantee),
        result=c,
        metrics={
            "representation_size": c.game.n_states,
            "winning_cells_step0": float(c.controller.winning_fraction(0)),
        },
        notes=(
            f"readings {delays.sensor_steps} and inputs {delays.actuator_steps} periods late; "
            f"{c.model.losses.name}; {reading_cells} reading and {knowledge_cells} knowledge cells",
        ),
        representation="knowledge boxes, loss state and inputs on their way",
        record=NoRecord(
            "history_relation",
            "knowledge boxes abstract the system of reading histories (R-0076, R-0266), whose "
            "record ddma does not build yet",
        ),
    )
