"""Catalogue recipe of conformant identification (Lützow, Kochenderfer and Althoff 2026,
:mod:`ddma.methods.conformant_identification`).

``ddma.conformance.lti.safety`` (``invariant_set``): the linear model and the smallest
disturbance box that conform to every transition
(:func:`~ddma.methods.conformant_identification.identify_step`), the one-step sets on the grid and
input points of the other box-image methods
(``ddma.matrix_zonotope.lti.safety``), and the maximal safety controller. Unlike the matrix
zonotopes it is told no noise bound. The price: the box covers a new transition only up to a
probability, so the result rests on an assumption that is not certified.
"""

from __future__ import annotations

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _needs, _summary, ctx_cells, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import INDEPENDENT_DRAWS, Citation
from ..core.guarantee.builders import Scope
from .conformant_identification import CONFID, REACHSET, identify_step

#: default number of transitions (options["conformance_data"])
N_DATA = 600


def _applies(view):
    import numpy as np

    why = _needs("safety", "bounded")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.J_lo is None or k.J_hi is None or not np.array_equal(k.J_lo, k.J_hi):
        return "needs a linear entry (the nominal model is linear)"
    if float(ctx_cells(view)) ** view.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


@register(
    "ddma.conformance.lti.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=INDEPENDENT_DRAWS,
    sources=[
        Citation(CONFID, "eq. (23), Thm. 4"),
        Citation(REACHSET, "Thm. 2, Lemma 3"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "data": f"options['conformance_data'], default {N_DATA} transitions",
        "beta": "options['beta'], default 0.01",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included (as ddma.matrix_zonotope.lti.safety)",
        "noise": "no bound is used: the disturbance box is identified",
    },
    description="Lützow et al. 2026: the linear model with the smallest disturbance box that "
    "conforms to every transition; grid abstraction, maximal safety controller. Right up to a "
    "probability per transition",
    complexity=Complexity(
        (
            ComplexityStep(
                "identification",
                "n_x linear programs with n_x + n_u + 2 unknowns and 2 M constraints",
                None,
                "derived for ddma",
            ),
            ComplexityStep(
                "abstraction", "O(|Q| |P| n_x^2): one box per (cell, input point)", None,
                "derived for ddma",
            ),
            ComplexityStep(
                "synthesis", "O(|Q| |P| T) for T rounds of the fixed point", None,
                "derived for ddma.safety; T is at most the number of cells",
            ),
        )
    ),
    version="2",
)  # fmt: skip
def _lti_safety(view, ctx):
    from ..core.bound.oracles import build_oracle_abstraction
    from .mixed_monotone import safety_controller

    options = ctx.budget.options
    X, U, Xn = ctx.data(min(int(options.get("conformance_data", N_DATA)), ctx.budget.n_data))
    oracle = identify_step(X, U, Xn, beta=float(options.get("beta", 0.01)))
    cells = int(ctx.budget.cells)
    inputs = input_points(view.sets["U"], int(options.get("input_cells", cells)))
    abst = build_oracle_abstraction(
        oracle, view.sets["X"], inputs, [cells] * view.n_x,
        method_name="ddma.conformance.lti.safety",
    )  # fmt: skip
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    zeta = oracle.identified.violation(oracle.beta)
    box = ", ".join(f"{s:.3g}" for s in oracle.identified.scales_u)
    return Outcome(
        _summary(res.guarantee),
        res,
        {
            "n_samples": len(X),
            "representation_size": int(ctrl.domain.sum()),
            "n_abstract_states": abst.n_states,
            "n_abstract_inputs": abst.n_inputs,
            "n_transitions": abst.n_transitions(),
        },
        "winning cells",
        (
            f"{len(X)} transitions; disturbance box with half widths {box}; "
            f"a new transition leaves it with probability at most {zeta:.3f} (confidence "
            f"{1 - oracle.beta:g})",
        ),
        record=grid_record(abst, view),
    )
