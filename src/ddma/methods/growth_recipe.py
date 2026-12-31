"""Catalogue recipe of the growth map (:mod:`ddma.methods.growth`)."""

from __future__ import annotations

import numpy as np

from ..catalogue import Citation, Complexity, Outcome
from ..catalogue._helpers import (
    _CELL_QUERY,
    _GROWTH_BUILD,
    THESIS,
    _derived,
    _grid,
    _needs,
    _summary,
    _z_data,
)
from ..catalogue._knowledge import knowledge
from ..catalogue._records import map_record
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
)
from ..core.guarantee.builders import Scope

COMPLEXITY = {
    "ddma.growth_map": Complexity(
        (
            _GROWTH_BUILD,
            _derived(
                "slab step",
                "O(K n sum_j |Q| / K_j)",
                "ddma's default local='slab' refinement (not in the source), NumPy path; the "
                "compiled kernel costs O(n 3^n) per point plus O(n 3^n |Q|)",
            ),
            _CELL_QUERY,
        )
    ),
}


@register(
    "ddma.growth_map",
    scope=Scope(time=("static",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.growth_map"],
    task="model",
    applies=_needs("map", "jacobian", "w"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 7, Prop. 10")],
    parameters={"local": "slab", "final": "box"},
    description="GrowthMap: growth cones at the grid vertices and on the cells' slabs",
)
def _growth(b, ctx):
    from .. import GrowthMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    if Y.shape[1] != 1:
        raise ValueError("GrowthMap models one output")
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = GrowthMap.from_data(Z, Y[:, 0], P, k.J_lo[0], k.J_hi[0], k.w_lo[0], k.w_hi[0])
    g = _summary(m.guarantee)
    n = {"n_samples": len(Z), "representation_size": P.n_cells}
    res = _Scalar(m)
    rec = map_record(
        b, res, m.guarantee, name="ddma.GrowthMap", n_r=1,
        parameters={"cells": list(map(int, P.shape))}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, res, n, "cells", record=rec)


class _Scalar:
    """Adds the output axis to the bounds of a one-output model."""

    def __init__(self, m):
        self.m = m

    def bounds(self, Z):
        lo, hi = self.m.bounds(Z)
        return np.asarray(lo).reshape(-1, 1), np.asarray(hi).reshape(-1, 1)
