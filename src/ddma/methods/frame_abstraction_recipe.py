"""Catalogue recipe of :mod:`ddma.methods.frame_abstraction` (Makdesi's data-driven monotone
abstraction in a linear frame, batch H1 of the comparison entries).

``ddma.frame.monotone`` (``invariant_set`` task): on an entry that declares an order cone
for which it is monotone (:class:`~ddma.catalogue.Knowledge` ``state_order``, a simplicial
cone :math:`\\{x : Mx \\ge 0\\}`, and ``input_order``, an orthant), the grid lives in the
coordinates :math:`\\xi = Mx` on the frame hull of :math:`MX`, its parallelogram cells are
cut to X, the shared data are read in the frame, and the maximal safety controller is
computed for the cells whose part in X lies in the safe set (TAC 2024 Thm. 1-3 and thesis
Thm. 3 in the frame, R-0056; new, unproven).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, Outcome
from ..catalogue._helpers import _SYMBOLIC_STEPS, TAC, THESIS, _grid, _needs, _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Citation
from ..core.guarantee.builders import Scope


class FrameCellSet:
    """The winning set of a safety controller on a frame grid, as a set with ``contains``
    and ``safe_input`` (the cell of a state is found through the frame:
    :meth:`~ddma.methods.frame_abstraction.FrameSymbolicAbstraction.cell_of`)."""

    def __init__(self, controller):
        self.controller = controller
        self.abstraction = controller.abstraction

    def contains(self, x):
        """Whether each row of ``x`` lies in X and in a winning cell."""
        q = self.abstraction.cell_of(x)
        out = q >= 0
        out[out] = self.controller.domain[q[out]]
        return out

    def safe_input(self, x):
        """The controller's input at ``x`` (centre of the first allowed input cell)."""
        return self.controller(np.asarray(x, float))

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x`` (the controller's batched path)."""
        return self.controller.inputs_at(x)

    @property
    def guarantee(self):
        """The controller's guarantee (it rests on the frame record, R-0056)."""
        return self.controller.guarantee


def _applies(b):
    why = _needs("safety", "w", "bounded")(b)
    if why:
        return why
    k = knowledge(b)
    K, P = k.state_order, k.input_order
    # a MethodView has the sizes (and hides the system on the data track); a Benchmark not
    n_x = getattr(b, "n_x", None)
    n_x, n_u = (n_x, b.n_u) if n_x is not None else (b.system.n_x, b.system.n_u)
    if K is None:
        return "needs an order cone for which the system is monotone (none declared)"
    if K.kind not in ("simplicial", "orthant") or K.facets is None:
        return f"needs a simplicial state cone (declared: {K.kind})"
    if K.dim != n_x:
        return f"the declared state cone has dimension {K.dim}, the entry {n_x} states"
    if n_u and (P is None or P.kind != "orthant"):
        return "needs an orthant order on the inputs"
    if n_u and P.dim != n_u:
        return f"the declared input order has dimension {P.dim}, the entry {n_u} inputs"
    U = b.sets.get("U")
    if n_u and not hasattr(U, "lo"):
        return "needs a box input set to grid"
    return None


COMPLEXITY = Complexity(_SYMBOLIC_STEPS)


@register(
    "ddma.frame.monotone",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY,
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(TAC, "Thm. 1, 2, 3 (in the frame coordinates)"),
        Citation(THESIS, "Prop. 15, Thm. 3"),
    ],
    parameters={
        "cells": "budget cells per frame coordinate, uniform on the frame hull of M X",
        "inputs": "options['input_cells'] (default: budget cells) cells per input axis",
    },
    description="Makdesi's data-driven monotone abstraction in the frame xi = M x of a "
    "declared simplicial order cone (ddma.methods.frame_abstraction): parallelogram cells "
    "cut to X, partitioned simulating map of the data read in the frame, maximal safety "
    "controller; new, unproven (R-0056)",
    version="1",
)
def _frame_monotone(view, ctx):
    from ..comparison._tasks import safe_box
    from ..synthesis.controllers import safety
    from .frame_abstraction import FrameSymbolicAbstraction

    k = knowledge(view)
    frame = k.state_order.frame()
    X, U, Xn = ctx.data()
    cells = int(ctx.budget.cells)
    inputs, signs = None, None
    if view.n_u:
        Us = view.sets["U"]
        inputs = _grid(Us.lo, Us.hi, ctx.budget.options.get("input_cells", cells), ctx)
        signs = np.diag(k.input_order.facets)
    ab = FrameSymbolicAbstraction.from_data(
        frame,
        view.sets["X"],
        cells,
        (X, U if view.n_u else None, Xn),
        k.w_lo,
        k.w_hi,
        inputs=inputs,
        input_signs=signs,
    )
    S = safe_box(view)
    ctrl = safety(ab, ab.safe_cells(S))
    first, last = ab.first.astype(np.int64), ab.last.astype(np.int64)
    sizes = np.prod(last - first + 1, axis=-1)
    metrics = {
        "n_samples": len(X),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": int(ab.in_domain.sum()),
        "n_abstract_inputs": ab.n_inputs,
        "n_transitions": int(sizes[ab.enabled].sum()),
    }
    M = np.asarray(frame.matrix)
    notes = (
        f"frame xi = M x with M = {np.round(M, 4).tolist()} (declared cone: {k.origin}); "
        f"{int(ab.in_domain.sum())} of {ab.X.n_cells} frame cells meet X",
    )
    return Outcome(
        _summary(ctrl.guarantee),
        FrameCellSet(ctrl),
        metrics,
        "winning cells",
        notes,
        record=ab.as_abstraction,
    )
