"""Gaussian process abstractions ([hashimoto2022learning]) in the comparison harness.

- ``ddma.gp_abstraction.safety`` (``invariant_set``): the unknown part of the entry learned
  from its transitions with :class:`~ddma.numerics.rkhs_regression.NoisyGaussianProcess`, the
  known part taken as it is (:class:`~ddma.methods.gp_abstraction.GPOracle`), the grid
  abstraction and the maximal safety controller, on the grid and input points of the other
  box-image methods.

**What it is told.** The affine part of the map, which coordinate the unknown part acts on and
depends on, a kernel and 1.5 times the exact norm of the unknown part
(``Knowledge.partly_known``). The bounded-derivative and monotone methods on the same entries
are told signs or derivative bounds of the whole map instead, and no affine part.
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
    if k.partly_known is None:
        return "needs a known affine part and a norm bound on the rest (Assumptions 1 and 2)"
    if k.w_lo is None:
        return "needs a box bound on the additive noise in state units"
    if not hasattr(view.sets.get("U"), "lo"):
        return "needs a box input set"
    if float(ctx_cells(view)) ** view.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


@register(
    "ddma.gp_abstraction.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation("hashimoto2022learning", "Lemma 2, Def. 5, Prop. 1, Alg. 1"),
        Citation("srinivas2012information", "proof of Lemma 7.2"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "data": f"options['gp_data'], default {GP_DATA}",
        "kernel": "Knowledge.partly_known: Matern 3/2, length scale 1, 1.5 times the exact norm",
        "regulariser": "the noise bound, at least 1e-3",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included",
        "noise": "the entry's noise box in state units",
    },
    description="Hashimoto et al. 2022: the unknown part learned by Gaussian processes with sure "
    "error bounds, known affine part, grid abstraction with one margin per coordinate, maximal "
    "safety controller",
    complexity=Complexity(
        (
            ComplexityStep(
                "regression",
                "O(T^3 + T^2 m) for T transitions and m points on the axes of the unknown part",
                None,
                "derived: one Cholesky factorisation, one triangular solve per point",
            ),
            ComplexityStep(
                "abstraction", "O(|Q| |P|)", None, "derived: one box per cell and input point"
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
def _gp_safety(view, ctx):
    from ..core.bound.oracles import build_oracle_abstraction
    from ..numerics.rkhs_regression import NoisyGaussianProcess, RadialKernel
    from .gp_abstraction import AffineImage, GPOracle, Residual
    from .mixed_monotone import safety_controller

    k = knowledge(view)
    X, U = view.sets["X"], view.sets["U"]
    known = AffineImage(k.partly_known.A, k.partly_known.B, k.partly_known.c)
    w_mid = (np.asarray(k.w_lo, float) + np.asarray(k.w_hi, float)) / 2
    noise = np.asarray(k.w_hi, float) - w_mid
    known = AffineImage(known.A, known.B, known.c + w_mid)
    n = min(int(ctx.budget.options.get("gp_data", GP_DATA)), ctx.budget.n_data)
    Xd, Ud, Xn = ctx.data(n)
    rest = Xn - known(Xd, Xd, Ud)[0]
    residuals = []
    for out, feats, name, scale, bound in k.partly_known.residuals:
        gp = NoisyGaussianProcess(
            RadialKernel(name, scale), Xd[:, list(feats)], rest[:, out], bound, noise[out]
        )
        residuals.append(Residual(out, tuple(feats), gp))
    oracle = GPOracle(known, residuals, noise, parts=20)
    cells = int(ctx.budget.cells)
    inputs = input_points(U, int(ctx.budget.options.get("input_cells", cells)))
    abst = build_oracle_abstraction(
        oracle, X, inputs, [cells] * view.n_x, method_name="ddma.gp_abstraction.safety"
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
        f"{len(Xd)} transitions; {abst.n_inputs} input points; affine part, kernel and norm "
        "bound from the entry's knowledge",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
