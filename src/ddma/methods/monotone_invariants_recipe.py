"""Largest invariant set of Saoud and Arcak 2023 in the comparison harness.

``ddma.monotone_invariants.largest`` (model track, ``invariant_set`` task): on entries with a
lower-closed safety specification of a monotone system, Algorithm 2 of
[saoud2023characterization] on the grid domain, with the box of one grid cell as precision. No grid
is built: the undecided boxes are halved. The certified set is checked once more, corner by corner
(yes); states from which no controller stays safe are reported as no. The disturbance enters
additively in state units within the entry's known bounds, as for ``ddma.lazy_monotone.safety``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary, grid_domain, input_points, lower_closed_order
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Box, Citation, FiniteSet
from ..core.guarantee.builders import NoRecord, Scope
from .sparse_monotone_recipe import _AdditiveStep

SAOUD = "saoud2023characterization"


def _applies(b):
    why = _needs("safety", "lower_closed", "grid")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    G = grid_domain(b)
    if G is None or not (np.all(np.isfinite(G.lo)) and np.all(np.isfinite(G.hi))):
        return "needs a bounded region to search"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "synthesis",
            "O(B N) evaluations of f for B undecided boxes and runs of N steps with a least "
            "input; B grows like (width / precision)^(n-1), the area of the boundary",
            None,
            "derived for ddma.methods.monotone_invariants",
        ),
        ComplexityStep(
            "check", "O(J) evaluations of f and O(J^2 n) comparisons for J corners", None,
            "derived for the rule 'pieces' of ddma.core.check_certificate",
        ),
    )
)  # fmt: skip


@register(
    "ddma.monotone_invariants.largest",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[Citation(SAOUD, "Props. 6, 7 and 10, Algs. 1 and 2")],
    parameters={
        "precision": "width of the region divided by the budget cells, per coordinate",
        "inputs": "the least input when the system is monotone in every input; otherwise "
        "options['input_cells'] (default: budget cells) points per input axis",
        "steps": "longest run looked at, options['steps'] (default 200)",
    },
    description="Saoud and Arcak 2023 on the model track (ddma.methods.monotone_invariants): "
    "bisection for the largest invariant set of a monotone system, from runs that come back "
    "below themselves; the answer is checked by the corner test",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _largest(view, ctx):
    from .monotone_invariants import MonotoneStep, largest_invariant

    k, n = knowledge(view), view.n_x
    sigma = np.asarray(lower_closed_order(view), float)
    sx, su = sigma[:n], sigma[n:]
    f = _AdditiveStep(view.system, int(getattr(view.system, "n_w", 0) or 0))
    w_lo, w_hi = np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)
    ordered = bool(np.all(su != 0))
    model = MonotoneStep(
        f, n, view.n_u, sx, su if ordered else None,
        np.where(sx > 0, w_lo, w_hi), np.where(sx > 0, w_hi, w_lo),
        origin=f"entry's known signs ({k.origin}); disturbance additive in state units",
    )  # fmt: skip
    cells = int(ctx.budget.cells)
    U = view.sets.get("U")
    if view.n_u == 0:
        inputs = None
    elif ordered and hasattr(U, "lo") and np.all(np.isfinite(np.where(su > 0, U.lo, U.hi))):
        inputs = Box(U.lo, U.hi)
    else:
        inputs = FiniteSet(input_points(U, int(ctx.budget.options.get("input_cells", cells))))
    S, X, G = view.spec.sets["safe"], view.sets["X"], grid_domain(view)
    safe = Box(np.maximum(S.lo, X.lo), np.minimum(S.hi, X.hi))
    F = largest_invariant(
        model, safe, G, inputs, (G.hi - G.lo) / cells, int(ctx.budget.options.get("steps", 200))
    )
    if isinstance(inputs, FiniteSet) and hasattr(U, "lo"):
        # a "no" and the distance to the largest set would be about the chosen input points only
        F = replace(F, lost=F.lost[:0], precision=np.full(n, np.inf))
    notes = (
        f"{len(F.corners)} corners kept, {len(F.lost)} lost, {len(F.open_lo)} boxes not decided; "
        f"{F.n_steps} steps of the system",
        "searched on the grid domain; the set is its lower closure",
        "a no counts on a disturbance that takes its extreme values",
    )
    metrics = {"n_samples": 0, "representation_size": len(F.corners), "n_transitions": F.n_steps}
    rec = NoRecord("no_abstract_system", "no state of the region was proven to be kept")
    if F.certificate is not None:
        rec = F.certificate.as_abstraction  # two cells: the set and the rest
    return Outcome(_summary(F.guarantee), F, metrics, "corners", notes, record=rec)
