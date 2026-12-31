"""Catalogue recipe of the partitioned simulating map (:mod:`ddma.methods.partitioned`)."""

from __future__ import annotations

from ..catalogue import Citation, Complexity, Outcome
from ..catalogue._helpers import _CELL_QUERY, _PSM_BUILD, TAC, _grid, _needs, _summary, _z_data
from ..catalogue._knowledge import knowledge
from ..catalogue._records import map_record
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
)
from ..core.guarantee.builders import Scope

COMPLEXITY = {
    "ddma.partitioned_simulating_map": Complexity((_PSM_BUILD, _CELL_QUERY)),
}


@register(
    "ddma.partitioned_simulating_map",
    scope=Scope(time=("static",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.partitioned_simulating_map"],
    task="model",
    applies=_needs("map", "signs", "w"),
    sources=[Citation(TAC, "Thm. 2")],
    description="minimal interval-valued simulating map on a rectangular partition",
)
def _psm(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = PartitionedSimulatingMap.from_data(Z, Y, P, k.w_lo, k.w_hi, signs=k.signs)
    g = _summary(m.guarantee)
    n = {"n_samples": len(Z), "representation_size": P.n_cells}
    rec = map_record(
        b, m, m.guarantee, name="ddma.PartitionedSimulatingMap", n_r=Y.shape[1],
        parameters={"cells": list(map(int, P.shape))}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, m, n, "cells", record=rec)
