"""Mixed-monotone abstraction (Coogan and Arcak, HSCC 2015) in the comparison harness.

``ddma.mixed_monotone.sign_stable`` (model track, ``invariant_set`` task): on entries whose
state Jacobian has a constant sign pattern (known Jacobian bounds of one sign, or known
monotonicity signs), the decomposition function of Prop. 1 from the true system, the grid
abstraction of Thm. 2 (two evaluations of the decomposition function per cell and input
point, Thm. 1), and the maximal safety controller (Tabuada 2009, Thm. 6.6; refinement by
Reissig et al. 2017, Thm. VI.3). It is the model-based parent of Anas Makdesi's data-driven
monotone methods: on a monotone entry the decomposition function is the system itself
(Corollary 1).
"""

from __future__ import annotations

import numpy as np

from ..core import Citation
from ._builtin import CellSet, _needs, _summary
from ._core import Complexity, ComplexityStep, Outcome, register
from ._knowledge import knowledge

COOGAN = "coogan2015efficient"


def state_signs(b):
    """``(signs (n_x, n_x), origin)`` of the entry's state Jacobian, or ``(None, reason)``:
    from Jacobian bounds of one sign per entry, else from the known monotonicity signs."""
    from ..mixed_monotone import signs_from_jacobian_bounds

    k = knowledge(b)
    n = b.n_x
    if k.J_lo is not None:
        try:
            return signs_from_jacobian_bounds(k.J_lo[:, :n], k.J_hi[:, :n]), "Jacobian bounds"
        except ValueError as e:
            if k.signs is None:
                return None, f"the state Jacobian is not sign-stable (Prop. 1): {e}"
    if k.signs is not None:
        return np.asarray(k.signs)[:, :n].astype(int), "monotonicity signs"
    return None, "needs Jacobian bounds of one sign or monotonicity signs (Prop. 1)"


def _applies(b):
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    k = knowledge(b)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    signs, why = state_signs(b)
    if signs is None:
        return why
    n = b.n_x
    if float(_cells(b)) ** n > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


def _cells(b):
    from ._builtin import ctx_cells

    return ctx_cells(b)


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "2 L |Q| |P| evaluations of d (here n_x evaluations of F each) + |Q| |P| n_x",
            Citation(COOGAN, "Sec. 4.4"),
            "2 L evaluations of the decomposition function per (cell, mode), L disturbance "
            "boxes (here L = 1); gridded successors (Algorithm 3) in O(sum_i N_i); ddma's "
            "index arithmetic on a uniform grid is O(n_x) per box. The Prop. 1 decomposition "
            "evaluates F once per output",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
            None,
            "derived for ddma.safety; T is at most the number of cells",
        ),
    )
)


@register(
    "ddma.mixed_monotone.sign_stable",
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(COOGAN, "Prop. 1, Thm. 1, Thm. 2"),
        Citation("tabuada2009verification", "Thm. 6.6"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included (the modes of the source's switched system)",
    },
    description="Coogan and Arcak 2015 on the model track (ddma.mixed_monotone): "
    "decomposition function of Prop. 1 from the true system and the entry's Jacobian sign "
    "pattern, grid abstraction from two-point box images (Thm. 1-2), maximal safety "
    "controller",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _mixed_monotone_safety(view, ctx):
    from ..mixed_monotone import (
        build_mixed_monotone_abstraction,
        safety_controller,
        sign_stable_decomposition,
    )

    k = knowledge(view)
    n, m = view.n_x, view.n_u
    signs, origin = state_signs(view)
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    W = sysm.disturbance.support if getattr(sysm, "disturbance", None) is not None else None
    w_c = np.zeros(n_w) if W is None else (np.asarray(W.lo, float) + np.asarray(W.hi, float)) / 2

    def F(x, u, w):  # the entry's step at the centre of W, plus w in state units
        wc = np.broadcast_to(w_c, (x.shape[0], n_w))
        return np.asarray(sysm.step(x, u, wc), float) + w

    D = sign_stable_decomposition(
        F,
        signs,
        np.eye(n),
        W=[(np.asarray(k.w_lo, float), np.asarray(k.w_hi, float))],
        origin=f"Prop. 1 with the sign pattern of the entry's {origin} ({k.origin}); "
        "disturbance additive in state units within the entry's bounds",
    )
    X, U = view.sets["X"], view.sets["U"]
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    axes = [np.linspace(U.lo[j], U.hi[j], k_u) for j in range(m)]
    inputs = np.array(np.meshgrid(*axes, indexing="ij")).reshape(m, -1).T
    abst = build_mixed_monotone_abstraction(D, X, inputs, [cells] * n)
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (f"sign pattern from the entry's {origin}; {abst.n_inputs} input points",)
    return Outcome(_summary(res.guarantee), res, metrics, "winning cells", notes)
