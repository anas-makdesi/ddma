"""Interpolation on a mesh (Asarin, Dang and Girard 2007) in the comparison harness.

The KNOWN map is interpolated at the corners of a simplicial mesh, the "affine hybridization" of
the source (Sec. 5.1), with an error per piece from affine bounds of the map on the piece's box
(:func:`ddma.methods.hybridization.affine_pieces`) instead of the source's formula (Prop. 2),
because the entries declare no bounds on second derivatives. The rest is that of
``ddma.neural_regions``, so the two differ only in where the pieces come from: a mesh here, a
trained network there.

- ``ddma.hybridization.map`` (``model`` task, static maps);
- ``ddma.hybridization.safety`` (``invariant_set`` task).

The source works in continuous time without inputs; steps with inputs as further coordinates are
ddma's use of the same interpolation. Its own result, reachable sets for all times
(:mod:`ddma.methods.hybridization`), has no benchmark in the harness.
Option: ``mesh_pieces`` (default 1500, at most so many pieces).
"""

from __future__ import annotations

import math

import numpy as np

from ..catalogue import Complexity, ComplexityStep
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .jacobian_image_recipe import _map_applies
from .neural_abstraction_recipe import _applies, known_bounds
from .neural_regions_recipe import _regions_map, _regions_safety

SOURCES = [
    Citation("asarin2007hybridization", "Sec. 5.1 (affine hybridization), Thm. 1"),
]
PARAMETERS = {
    "mesh_pieces": "options, largest number of simplices, default 1500; the same number of boxes "
    "on every axis",
}


def _mesh_pieces(f, lo, hi, k, ctx):
    """Interpolate ``f`` on a mesh, with a proven error for every piece."""
    from .hybridization import InfiniteBounds, affine_pieces
    from .neural_abstraction import JacobianMeanValueBounds

    exact, n_ev = f, 0

    def f(z):  # counts the points at which the map is evaluated (Taylor models: no points)
        nonlocal n_ev
        if isinstance(z, np.ndarray):
            n_ev += len(z)
        return exact(z)

    n = len(lo)
    limit = int(ctx.budget.options.get("mesh_pieces", 1500))
    cells = 1
    while (cells + 1) ** n * math.factorial(n) <= limit:
        cells += 1
    bounds, kind = known_bounds(f, lo, hi, k.J_lo.shape[0], k)
    how = {"continuous": False, "w_lo": k.w_lo, "w_hi": k.w_hi}
    try:
        A = affine_pieces(f, lo, hi, cells, bounds=bounds, **how)
    except InfiniteBounds:  # the Taylor enclosure fails on a cell of the mesh
        bounds, kind = JacobianMeanValueBounds(f, k.J_lo, k.J_hi), "Jacobian bounds"
        A = affine_pieces(f, lo, hi, cells, bounds=bounds, **how)
    top = A.errors.largest
    metrics = {
        "n_samples": n_ev,
        "n_regions": len(A.regions),
        "largest_error_bound": float(top.max()),
    }
    notes = (
        f"mesh of {cells} boxes per axis, {len(A.regions)} simplices, largest proven error per "
        f"output {np.array2string(top, precision=3)} (bounds of the map: {kind})",
        "n_samples counts the points at which the map was evaluated, w = 0",
    )
    return {"mesh_cells": cells}, A, metrics, notes


def _complexity(last):
    return Complexity(
        (
            ComplexityStep(
                "pieces",
                "O(n! c^n) for c boxes per axis, n states and inputs",
                None,
                "Sec. 5.1.1: each box is cut into n! simplices",
            ),
            ComplexityStep(
                "errors",
                "O(c^n) evaluations of the bounds of the map",
                None,
                "derived: one box per n! pieces",
            ),
            last,
        )
    )


@register(
    "ddma.hybridization.map",
    scope=Scope(time=("static",)),
    task="model",
    applies=_map_applies,
    sources=SOURCES,
    parameters={**PARAMETERS, "cells": "budget cells per axis of Z"},
    description="the KNOWN map interpolated on a simplicial mesh (Asarin, Dang and Girard 2007), "
    "each piece with its own proven error, and their hull on every cell",
    access="model",
    complexity=_complexity(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell")
    ),
    version="1",
)
def _mesh_map(view, ctx):
    return _regions_map(view, ctx, pieces=_mesh_pieces)


@register(
    "ddma.hybridization.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *SOURCES,
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={**PARAMETERS, "cells, inputs": "those of ddma.jacobian_image.safety"},
    description="the KNOWN map interpolated on a simplicial mesh of X x U (Asarin, Dang and "
    "Girard 2007), each piece with its own proven error; grid abstraction of the piecewise "
    "affine system, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(|Q| |P| (R p + T)) for T rounds of the fixed point",
            None,
            "derived: every piece is tested on every cell and input point; ddma.safety",
        )
    ),
    version="1",
)
def _mesh_safety(view, ctx):
    return _regions_safety(view, ctx, pieces=_mesh_pieces)
