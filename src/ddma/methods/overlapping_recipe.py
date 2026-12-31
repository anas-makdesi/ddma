"""Safety control with overlapping subsystems (Meyer, Girard and Witrant 2018) in the comparison
harness.

``ddma.overlapping.safety`` (model track, ``invariant_set`` task): the state box is split into
subsystems, read from the entry's Jacobian bounds
(:func:`~ddma.methods.overlapping.decompose_by_influence`); each one is gridded and solved alone,
and the controller joins their choices. It applies to entries with at least two inputs, also when
the grid of the whole state box is far too large. Grid and input points per axis are those of
``ddma.jacobian_image.safety``, which solves the same problem on the whole grid.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary, ctx_cells
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.builders import NoRecord, Scope, no_record_kinds, register_no_record_kind
from .overlapping import (
    MGW,
    MixedMonotoneImage,
    decompose_by_influence,
    overlapping_abstraction,
)

COMPOSED_NOT_BUILT = "composed_system_not_built"
if COMPOSED_NOT_BUILT not in no_record_kinds():
    register_no_record_kind(
        COMPOSED_NOT_BUILT,
        "the controller comes from the abstractions of the subsystems, and their composition, "
        "to which "
        "the system is related, has too many cells to write down",
    )

#: largest number of pairs (cell, input point) of one subsystem; fewer states are modelled above it
MAX_PAIRS = 2e6
#: largest number of pairs of the composed abstraction in the record
MAX_RECORD_PAIRS = 2e6


def _split(k, X, U, cells, input_cells):
    """The decomposition of an entry, with as many modelled states as ``MAX_PAIRS`` allows; ``None``
    when even the smallest one has more pairs."""
    for m in range(X.dim, 0, -1):
        d = decompose_by_influence(k.J_lo, k.J_hi, X, U, max_modelled=m)
        if all(
            float(cells) ** len(s.modelled) * float(input_cells) ** len(s.inputs) <= MAX_PAIRS
            for s in d.subsystems
        ):
            return d
    return None


def _box(view):
    """The safe states of X as a box: domain and safe set of the method."""
    from ..core import Box

    X, S = view.sets["X"], view.spec.sets["safe"]
    return Box(np.maximum(X.lo, S.lo), np.minimum(X.hi, S.hi))


def _applies(b):
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    U = b.sets.get("U")
    if U is None or not hasattr(U, "lo") or len(U.lo) < 2:
        return "needs a box of at least two inputs, to be shared out among the subsystems"
    if k.J_lo.shape[1] != b.n_x + len(U.lo):
        return "needs Jacobian bounds in the inputs too"
    from ..comparison._core import default_budget

    k_u = int(default_budget(b.id).options.get("input_cells", ctx_cells(b)))
    if _split(k, _box(b), U, ctx_cells(b), k_u) is None:
        return "a subsystem has too many cells and input points"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(sum_s prod_(i in I_s) |P_i|^2 prod_(j in J_s) |V_j|)",
            Citation(MGW, "Sec. V-C (C_1)"),
            "|P_i|, |V_j| cells and input values per axis; one box image per (cell, input "
            "point) of a "
            "subsystem. ddma stores the successors as an index box, which removes the square",
        ),
        ComplexityStep(
            "synthesis",
            "O(sum_s prod_(i in I_s) |P_i|^3 prod_(j in J_s) |V_j|)",
            Citation(MGW, "Sec. V-C (C_2)"),
            "at most one round per cell; ddma does a round in O(pairs), by box sums",
        ),
        ComplexityStep(
            "query", "O(n_x) per state, on a uniform grid", None, "derived: locate the cell"
        ),
    )
)


@register(
    "ddma.overlapping.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(MGW, "(3)-(7), (10), Thms. 3, 5"),
        Citation("meyer2021interval", "Prop. 4.2"),
        Citation("tabuada2009verification", "Thm. 6.6"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "decomposition": "one subsystem per input with the states it influences most, which "
        "also models "
        "the states that act on them (decompose_by_influence; ddma's choice)",
        "cells": "budget cells per state axis, uniform grid on the safe states of X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included",
    },
    description="Meyer, Girard and Witrant 2018 on the model track "
    "(ddma.methods.overlapping): one small "
    "abstraction per subsystem, which may model states that other subsystems control, a maximal "
    "safety controller for each, and the controller that joins them",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _overlapping_safety(view, ctx):
    k = knowledge(view)
    n, sysm = view.n_x, view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the entry's step without disturbance; the knowledge's [w_lo, w_hi]
        # bounds step(x, u, w) - step(x, u, 0) in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    X, U = _box(view), view.sets["U"]
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    d = _split(k, X, U, cells, k_u)
    if d is None:
        raise ValueError("a subsystem has too many cells and input points for this budget")
    image = MixedMonotoneImage(
        f, k.J_lo, k.J_hi, k.w_lo, k.w_hi, origin=f"the entry's knowledge ({k.origin})"
    )
    abst = overlapping_abstraction(
        image,
        RectangularPartition.uniform(X.lo, X.hi, [cells] * n),
        U,
        [np.linspace(a, b, k_u) for a, b in zip(U.lo, U.hi)],
        d,
    )
    ctrl = abst.safety()
    metrics = {
        "n_samples": 0,
        "representation_size": sum(int(r.winning.sum()) for r in ctrl.results),
        "n_abstract_states": sum(p.n_states for p in abst.parts),
        "n_abstract_inputs": sum(len(p.points) for p in abst.parts),
        "n_transitions": abst.n_transitions(),
    }
    split = "; ".join(
        f"controls {list(s.controlled)}, models {list(s.modelled)}, inputs {list(s.inputs)}"
        for s in d.subsystems[:4]
    ) + (f"; and {len(d.subsystems) - 4} more" if len(d.subsystems) > 4 else "")
    notes = (
        f"{len(d.subsystems)} subsystems (states and inputs counted from 0): {split}",
        "cells, inputs, transitions and winning cells are sums over the subsystems",
    )
    if float(cells) ** n * float(k_u) ** d.n_u <= MAX_RECORD_PAIRS:

        def record():
            return grid_record(abst.compose(MAX_RECORD_PAIRS), view)()

    else:
        record = NoRecord(
            COMPOSED_NOT_BUILT,
            f"the composition would have {cells}^{n} cells and {k_u}^{d.n_u} inputs",
        )
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning cells of the subsystems", notes,
        record=record,
    )  # fmt: skip
