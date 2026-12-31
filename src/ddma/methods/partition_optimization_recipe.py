"""Catalogue recipes of the optimised rectangular partition
(:mod:`ddma.methods.partition_optimization`): the partitioned simulating map and its symbolic
abstraction, with the same number of cells as the shared uniform grid but other cuts."""

from __future__ import annotations

import numpy as np

from ..catalogue import Citation, Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import (
    _CELL_QUERY,
    _PSM_BUILD,
    _SYMBOLIC_STEPS,
    TAC,
    _grid,
    _needs,
    _summary,
    _symbolic,
    _z_data,
)
from ..catalogue._knowledge import knowledge
from ..catalogue._records import map_record
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS
from ..core.guarantee.builders import Scope

CCTA = "makdesi2026rectangular"

#: data coordinates tried as cuts per coordinate (all of them up to this many samples)
MAX_POINTS = 20_000

_CUTS = ComplexityStep(
    "partition",
    "O(n K log K + T sum_j (K prod_{i != j} K_i + K_j K log K)) for T rounds, one output",
    Citation(CCTA, "Sec. V, after eq. (18)"),
    "K_j: cells along axis j; the source states it for one output",
)

COMPLEXITY = {
    "ddma.optimized_partition.map": Complexity((_CUTS, _PSM_BUILD, _CELL_QUERY)),
    "ddma.optimized_partition.symbolic": Complexity((_CUTS, _PSM_BUILD, *_SYMBOLIC_STEPS)),
}


def _optimized(b, Z, R, start):
    """The optimised partition with the cells and the box of ``start``. Several outputs are
    weighted by one over the range of their data."""
    from .partition_optimization import optimize_partition

    k = knowledge(b)
    spread = np.ptp(R, axis=0)
    weights = 1.0 / np.where(spread > 0, spread, 1.0)
    return optimize_partition(
        Z, R, start.shape, start.lo, start.hi, k.w_lo, k.w_hi, k.signs,
        start=start, output_weights=weights, max_points=MAX_POINTS,
    )  # fmt: skip


@register(
    "ddma.optimized_partition.map",
    scope=Scope(time=("static",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.optimized_partition.map"],
    task="model",
    applies=_needs("map", "signs", "w"),
    sources=[Citation(CCTA, "Algorithm 2"), Citation(TAC, "Thm. 2")],
    description="minimal interval-valued simulating map on a rectangular partition whose cuts "
    "are optimised for the volume, from the shared uniform grid",
)
def _optimized_map(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    D = b.sets["Z"]
    found = _optimized(b, Z, Y, _grid(D.lo, D.hi, ctx.budget.cells, ctx))
    P = found.partition
    m = PartitionedSimulatingMap.from_data(Z, Y, P, k.w_lo, k.w_hi, signs=k.signs)
    n = {"n_samples": len(Z), "representation_size": P.n_cells}
    rec = map_record(
        b, m, m.guarantee, name="ddma.PartitionedSimulatingMap", n_r=Y.shape[1],
        parameters={"cells": list(map(int, P.shape)), "cuts": "optimised"},
        w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    note = (_note(found),)
    return Outcome(_summary(m.guarantee), m, n, "cells", note, record=rec)


@register(
    "ddma.optimized_partition.symbolic",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.optimized_partition.symbolic"],
    task="invariant_set",
    applies=_needs("safety", "signs", "grid", "w"),
    sources=[Citation(CCTA, "Algorithm 2"), Citation(TAC, "Thm. 2, Thm. 3")],
    description="ddma.symbolic.monotone with the cuts of the state and input grid optimised "
    "for the volume of the model, same number of cells",
)
def _optimized_symbolic(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)
    notes = []

    def cuts(X, U, Xn, joint):
        found = _optimized(b, np.hstack([X, U]), Xn, joint)
        notes.append(_note(found))
        return found.partition

    def model(X, U, Xn, joint):
        return PartitionedSimulatingMap.from_data(
            np.hstack([X, U]), Xn, joint, k.w_lo, k.w_hi, signs=k.signs
        )

    res, m, note, record = _symbolic(b, ctx, model, cuts)
    return Outcome(_summary(res.guarantee), res, m, "winning cells", (*notes, *note), record=record)


def _note(found) -> str:
    drop = 1.0 - found.volume / found.history[0] if found.history[0] > 0 else 0.0
    return (
        f"cuts optimised in {len(found.history) - 1} updates: volume criterion "
        f"{100 * drop:.1f} % below the uniform grid"
    )
