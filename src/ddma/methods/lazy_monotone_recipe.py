"""Lazy safety synthesis for monotone systems (Ivanova, Saoud, Girard 2022) in the harness.

``ddma.lazy_monotone.safety`` (model track, ``invariant_set`` task): on entries with a
lower-closed safety specification of a monotone system (the directed specifications of the
source), the box abstraction from the corner images of the true system on a uniform grid
of the grid domain, and the maximal safety controller by Algorithms 1-3 (lazy predecessor
on the basis, domain with the minimal inputs, controller input by input). The disturbance
enters additively in state units within the entry's known bounds, as for
``ddma.mixed_monotone.sign_stable``. The certified set is the lower closure of the winning
cells when the grid is the data domain (R-0025, as for the other grid methods).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import (
    LowerClosure,
    _needs,
    _summary,
    grid_domain,
    input_points,
    lower_closed_order,
)
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope

IVANOVA = "ivanova2022lazy"


class _Closure(LowerClosure):
    """:class:`LowerClosure` whose cells own their upper face (this method's cell rule): a
    state that the controller certifies directly is its own witness."""

    def _witness(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        own = np.asarray(self.inner.contains(x), bool)
        found, y = super()._witness(x)
        y[own] = x[own]
        return own | found, y


def _applies(b):
    why = _needs("safety", "lower_closed", "grid")(b)
    if why:
        return why
    if knowledge(b).w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "synthesis",
            "O(|Q| |P|) evaluations of f (each pair at most once, cached) plus O(R |Q| n_x) "
            "mask operations per Pre call for R basis rounds; T Pre calls for the domain and "
            "|P| for Alg. 3; typically far fewer evaluations (basis cells only)",
            None,
            "derived for ddma.methods.lazy_monotone (the source gives no bounds); one "
            "evaluation of f per evaluated (cell, input) pair (upper corner, Sec. 7.3); "
            "Thm. 4 limits the domain to the minimal inputs",
        ),
    )
)


@register(
    "ddma.lazy_monotone.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(IVANOVA, "Thm. 2, Algs. 1-3, Thms. 4-5, Props. 6, 8"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "cells": "budget cells per state axis, uniform grid on the grid domain",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included",
    },
    description="Ivanova, Saoud and Girard 2022 on the model track (ddma.methods.lazy_monotone): "
    "corner-image box abstraction of the true system, lazy maximal safety controller for a "
    "lower-closed specification",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _lazy_monotone_safety(view, ctx):
    from .. import RectangularPartition
    from .lazy_monotone import LazyMonotoneSafety, MonotoneCornerModel

    k = knowledge(view)
    n = view.n_x
    sigma = np.asarray(lower_closed_order(view), float)
    sx, su = sigma[:n], sigma[n:]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def F(x, u, w):  # the entry's step without disturbance, plus w in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float) + w

    w_lo, w_hi = np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)
    input_monotone = bool(np.all(su != 0))
    model = MonotoneCornerModel(
        F, n, view.n_u, state_signs=sx, input_signs=np.where(su != 0, su, 1.0),
        w_lower=np.where(sx > 0, w_lo, w_hi), w_upper=np.where(sx > 0, w_hi, w_lo),
        origin=f"entry's known signs ({k.origin}); disturbance additive in state units",
    )  # fmt: skip
    G = grid_domain(view)
    cells = int(ctx.budget.cells)
    X = RectangularPartition.uniform(G.lo, G.hi, np.full(n, cells))
    inputs = input_points(view.sets["U"], int(ctx.budget.options.get("input_cells", cells)))
    S = view.spec.sets["safe"]
    solver = LazyMonotoneSafety(model, X, inputs, S.lo, S.hi, input_monotone=input_monotone)
    res = solver.solve()
    notes = [f"{len(inputs)} input points; transitions evaluated: "
             f"{res.stats['pairs_evaluated']} of {res.stats['pairs_total']}"]  # fmt: skip
    out = res
    if G is not view.sets.get("X"):
        q = np.flatnonzero(res.domain)
        out = _Closure(res, X.cell_boxes(q), sx, monotone_origin=k.origin)
        notes.append(
            "gridded on the data domain; successors leaving it through its lower sides are "
            "projected onto it and the certified set is the lower closure of the winning "
            "cells (new, unproven, R-0025)"
        )
    metrics = {
        "n_samples": 0,
        "representation_size": int(res.domain.sum()),
        "n_abstract_states": X.n_cells,
        "n_abstract_inputs": len(inputs),
        "n_transitions": int(res.stats["pairs_evaluated"]),
    }

    def rec():  # the box abstraction behind the upper-sparse one (Prop. 8), on p o F
        return solver.as_abstraction(solver.concrete_system(view.sets["U"], view.time))

    return Outcome(_summary(out.guarantee), out, metrics, "winning cells", tuple(notes), record=rec)
