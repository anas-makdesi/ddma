"""Gaussian processes of the whole map ([skovbekk2025formal]) in the comparison harness.

- ``ddma.gp_verification.safety`` (``invariant_set``): every coordinate of the map learned as a
  function of (x, u) with :class:`~ddma.numerics.gp_confidence.ConfidentGaussianProcess`
  (:class:`~ddma.methods.gp_verification.LearnedMap` with ``joint=True``), the grid abstraction and
  the maximal safety controller, on the grid and input points of the other box-image methods.

**What it is told.** No part of the map, only a kernel, 1.5 times the norm of a function of its
space, and how far the map is from it at most (``Knowledge.whole_map``).
``ddma.gp_abstraction.safety`` is told the affine part.

**Difference to the source.** The source verifies a system with finitely many actions; choosing the
input is ddma's use of the same boxes. The transitions of the entries have no measurement noise
(a noise scale of 0), so the answer has confidence 1.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _needs, _summary, ctx_cells, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Citation
from ..core.guarantee.builders import Scope

#: most transitions used (options["gp_data"]): the regression costs their cube
GP_DATA = 300


def _applies(view):
    why = _needs("safety", "bounded")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.whole_map is None:
        return "needs a norm bound and a misfit for the whole map (Assumption 1)"
    if k.w_lo is None or np.any(k.w_lo) or np.any(k.w_hi):
        return "needs a deterministic map (eq. (1))"
    if not hasattr(view.sets.get("U"), "lo"):
        return "needs a box input set"
    if float(ctx_cells(view)) ** view.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


@register(
    "ddma.gp_verification.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation("skovbekk2025formal", "Prop. 1, Algs. 1 and 2 (with the corrections of R-0124)"),
        Citation("whitehouse2023sublinear", "Cor. 1"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "data": f"options['gp_data'], default {GP_DATA}",
        "kernel": "Knowledge.whole_map: squared exponential, length scales 5 times the half-widths "
        "of X x U, 1.5 times the norm of a function close to the map",
        "regulariser": "1e-4 (exact data)",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included",
    },
    description="Skovbekk et al. 2025: the whole map learned by Gaussian processes, range of every "
    "coordinate over the cells, grid abstraction, maximal safety controller",
    complexity=Complexity(
        (
            ComplexityStep(
                "regression",
                "O(n T^3) for T transitions and n coordinates",
                None,
                "derived: one Cholesky factorisation per coordinate",
            ),
            ComplexityStep(
                "abstraction",
                "O(n |Q| |P| T^2)",
                None,
                "derived: triangular solves per cell and input point",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T') for T' rounds of the fixed point",
                None,
                "derived for ddma.safety; T' is at most the number of cells",
            ),
        )
    ),
    version="2",
)
def _gp_verification_safety(view, ctx):
    from ..core.bound.oracles import build_oracle_abstraction
    from ..numerics.gp_confidence import ConfidentGaussianProcess
    from ..numerics.rkhs_regression import RadialKernel
    from .gp_verification import LearnedMap
    from .mixed_monotone import safety_controller

    know = knowledge(view).whole_map
    n = min(int(ctx.budget.options.get("gp_data", GP_DATA)), ctx.budget.n_data)
    Xd, Ud, Xn = ctx.data(n)
    kernel = RadialKernel("squared_exponential", know.lengthscale)
    points = np.hstack([Xd, Ud])
    learned = LearnedMap(
        [
            ConfidentGaussianProcess(
                kernel, points, Xn[:, i] - c, B, 0.0, 0.05, regulariser=1e-4, misfit=z
            )
            for i, (c, B, z) in enumerate(zip(know.centre, know.norm_bound, know.misfit))
        ],
        joint=True,
        parts=2,
        offset=know.centre,
    )
    cells = int(ctx.budget.cells)
    inputs = input_points(view.sets["U"], int(ctx.budget.options.get("input_cells", cells)))
    abst = build_oracle_abstraction(
        learned,
        view.sets["X"],
        inputs,
        [cells] * view.n_x,
        method_name="ddma.gp_verification.safety",
    )
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": len(Xd),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"{len(Xd)} transitions; {abst.n_inputs} input points; kernel, norm bound and misfit from "
        "the entry's knowledge",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
