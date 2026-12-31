"""Bounded-derivative over-approximation of a KNOWN map (thesis Ch. 3, model track) in the
comparison harness.

The model-based parent of Anas Makdesi's data-driven bounded-derivative methods: the true
map evaluated at r^n points of every cell (budget option ``points_per_axis``, default 3 per
axis: vertices, edge midpoints and centre), then the growth cones of the thesis (Sec.
3.1.2) with the entry's Jacobian bounds (:mod:`ddma.methods.jacobian_image`).

- ``ddma.jacobian_image.points`` / ``ddma.jacobian_image.lp`` (``model`` task, static
  maps): bounds of the map on every cell of the grid on Z from the cones of r^n points per
  cell (budget option ``points_per_axis``, default 3; eqs. (3.10)-(3.11)), and with the LP
  final step (3.24)-(3.25) on top. Parents of ``ddma.bounded_derivatives.growth`` /
  ``.lin_growth``.
- ``ddma.jacobian_image.safety`` (``invariant_set`` task): the grid abstraction of X at the
  input points (the same grid and input points as ``ddma.mixed_monotone.sign_stable``), and
  the maximal safety controller. Parent of ``ddma.symbolic.bounded_derivatives``; unlike
  the mixed-monotone method it needs no sign pattern.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _grid, _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record, map_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope

THESIS = "makdesi2023thesis"
_FINAL_LOC = {
    "vertices": "Sec. 3.1.2, Def. 8, Prop. 7, Prop. 10, eqs. (3.10)-(3.11), (3.26)-(3.27)",
    "lp": "Sec. 3.1.2, Def. 8, Prop. 7, eqs. (3.24)-(3.25)",
}


def _image(k, f, n_out, final, origin, ctx, default_points=3):
    from .jacobian_image import JacobianBoundImage

    n = n_out
    return JacobianBoundImage(
        f, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:], k.w_lo, k.w_hi,
        final=final, origin=origin,
        points_per_axis=int(ctx.budget.options.get("points_per_axis", default_points)),
    )  # fmt: skip


class _CellImage:
    """``bounds(Z)``: the box image of the grid cell of each point (static map, z = (x, u)
    split after the first ``n_out`` coordinates). Computed for all cells once."""

    def __init__(self, image, P, n_out):
        self.P, self.n = P, n_out
        lo, hi = P.cell_bounds(P.all_indices())
        n = n_out
        self.lo, self.hi = image.box_image(lo[:, :n], hi[:, :n], lo[:, n:], hi[:, n:])
        self.guarantee = image.guarantee

    def bounds(self, Z):
        idx = self.P.locate(np.atleast_2d(Z))
        flat = np.ravel_multi_index(tuple(idx.T), self.P.shape)
        return self.lo[flat], self.hi[flat]


def _map_applies(b):
    why = _needs("map", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds"
    if k.J_lo.shape[0] > k.J_lo.shape[1]:
        return "the map has more outputs than inputs"
    return None


def _map_complexity(final):
    steps = [
        ComplexityStep(
            "build",
            "O(prod_j ((r - 1) K_j + 1) c_f + |Q| r^n n m): f once per distinct grid "
            "point (r = points_per_axis, default 3; c_f the cost of one evaluation), the "
            "cones of r^n points per cell",
            None,
            "derived: the cone of each of the r^n evaluation points of a cell, bounded at "
            "the vertices (eqs. (3.10)-(3.11)); points shared between cells are evaluated "
            "once and spread, as the grid algorithm of thesis Sec. 2.2.1, Props. 5-6 does "
            "with data",
        )
    ]
    if final == "lp":
        steps.append(
            ComplexityStep(
                "final step",
                "2 m |Q| linear programs (n + 1 variables, 2^n constraints)",
                None,
                "one LP per cell, output and bound; each LP's cost depends on the solver",
            )
        )
    steps.append(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell")
    )
    return Complexity(tuple(steps))


def _map_applies_lp(b):
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return _map_applies(b)


def _register_map(final):
    @register(
        "ddma.jacobian_image.points" if final == "vertices" else "ddma.jacobian_image.lp",
        scope=Scope(time=("static",)),
        task="model",
        applies=_map_applies_lp if final == "lp" else _map_applies,
        sources=[Citation(THESIS, _FINAL_LOC[final])],
        parameters={
            "final": final,
            "cells": "budget cells per axis of Z",
            "points_per_axis": "options, default 3",
        },
        description="bounded-derivative over-approximation of the KNOWN map (thesis Ch. 3, "
        "model track): the map at r^n points of every cell (options points_per_axis, "
        f"default 3), growth cones, final step {final!r}; the parent of "
        "ddma.bounded_derivatives." + ("growth" if final == "vertices" else "lin_growth"),
        access="model",
        complexity=_map_complexity(final),
        version="3",
    )
    def run(view, ctx):
        k = knowledge(view)
        n_out = k.J_lo.shape[0]
        sysm = view.system
        n_w = int(getattr(sysm, "n_w", 0) or 0)

        def f(x, u):
            return sysm.evaluate(np.hstack([x, u]), np.zeros((1, n_w)))

        image = _image(k, f, n_out, final, f"the entry's knowledge ({k.origin})", ctx)
        D = view.sets["Z"]
        P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
        n0 = image.n_evaluations
        res = _CellImage(image, P, n_out)
        n_ev = image.n_evaluations - n0
        metrics = {
            "n_samples": n_ev,
            "points_per_cell": image.points_per_axis**P.ndim,
            "representation_size": P.n_cells,
        }
        notes = (
            f"the true map at {image.points_per_axis}^{P.ndim} points of every cell "
            "(points_per_cell); points shared by neighbouring cells are evaluated once, "
            "n_samples counts these evaluations, w = 0",
        )
        return Outcome(
            _summary(res.guarantee), res, metrics, "cells", notes,
            record=map_record(
                view, res, res.guarantee, name="ddma.JacobianBoundImage", n_r=n_out,
                parameters={
                    "final": final,
                    "points_per_axis": int(image.points_per_axis),
                    "cells": list(map(int, P.shape)),
                },
            ),
        )  # fmt: skip

    return run


for _final in ("vertices", "lp"):
    _register_map(_final)


def _safety_applies(b):
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    from ..catalogue._helpers import ctx_cells

    if float(ctx_cells(b)) ** b.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


SAFETY_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| (prod_j ((r - 1) K_j + 1) c_f + |Q| r^n_x n_x^2)): f once per distinct "
            "grid point and input point, the cones of r^n_x points per (cell, input point) "
            "(r = points_per_axis, default 3)",
            None,
            "derived: the point bound (3.10)-(3.11) per cell and input point; gridded "
            "successors as in ddma.methods.symbolic.build_box_abstraction, O(n_x) index arithmetic "
            "per box on a uniform grid",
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
    "ddma.jacobian_image.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_safety_applies,
    sources=[
        Citation(THESIS, _FINAL_LOC["vertices"]),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "final": "vertices (point bound, eqs. (3.10)-(3.11))",
        "points_per_axis": "options, default 3",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included (as ddma.mixed_monotone.sign_stable); a finite input set uses its own "
        "points",
    },
    description="bounded-derivative abstraction of the KNOWN system (thesis Ch. 3, model "
    "track; ddma.methods.jacobian_image): box images from the growth cones of exact values at r^n "
    "points of every cell (options points_per_axis, default 3) with the entry's state "
    "Jacobian bounds (any sign), grid abstraction, maximal safety controller",
    access="model",
    complexity=SAFETY_COMPLEXITY,
    version="3",
)
def _jacobian_safety(view, ctx):
    from .jacobian_image import build_jacobian_bound_abstraction, safety_controller

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the entry's step without disturbance; the knowledge's [w_lo, w_hi]
        # bounds step(x, u, w) - step(x, u, 0) in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    image = _image(k, f, n, "vertices", f"the entry's knowledge ({k.origin})", ctx)
    X, U = view.sets["X"], view.sets["U"]
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    inputs = input_points(U, k_u)
    n0 = image.n_evaluations
    abst = build_jacobian_bound_abstraction(image, X, inputs, [cells] * n)
    n_ev = image.n_evaluations - n0
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": n_ev,
        "points_per_cell": image.points_per_axis**n,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"state Jacobian bounds from the entry's knowledge; {abst.n_inputs} input points; "
        f"the true map at {image.points_per_axis}^{n} points per cell and input "
        "(points_per_cell); points shared by neighbouring cells are evaluated once, "
        "n_samples counts these evaluations",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


REACH_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| (prod_j ((r - 1) K_j + 1) c_f + |Q| r^n_x n_x^2)): f once per distinct "
            "grid point and input point, the cones of r^n_x points per (cell, input point) "
            "(r = points_per_axis, default 3)",
            None,
            "derived: the point bound (3.10)-(3.11) per cell and input point, on the grid of "
            "ddma.symbolic.flow_bound",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point",
            None,
            "derived for ddma.reach_avoid",
        ),  # fmt: skip
    )
)


def _reach_applies(view):
    from ..catalogue._reach import _avoid_boxes
    from ..core import Box

    # as ddma.catalogue._reach._needs_reach("jacobian"), without its SciPy gate (no LP here)
    if view.spec.kind != "reach_avoid" or "target" not in view.spec.sets:
        return "needs a reach-avoid specification with a target"
    if _avoid_boxes(view.spec.sets.get("avoid")) is None:
        return "needs an avoid set made of boxes"
    if not isinstance(view.spec.sets["target"], Box):
        return "needs a box target"
    if knowledge(view).J_lo is None:
        return "needs Jacobian bounds (none known for this entry)"
    if knowledge(view).w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    return None


@register(
    "ddma.jacobian_image.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_reach_applies,
    sources=[
        Citation(THESIS, _FINAL_LOC["vertices"]),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.10"),
    ],
    parameters={
        "final": "vertices (point bound, eqs. (3.10)-(3.11))",
        "points_per_axis": "options, default 3",
        "grid, inputs": "those of ddma.symbolic.flow_bound (budget options cells_per_axis, "
        "grid, input_axes)",
    },
    description="bounded-derivative abstraction of the KNOWN sampled system (thesis Ch. 3, "
    "model track): box images from the growth cones of exact values at r^n points of every "
    "cell (options points_per_axis, default 3) with the entry's Jacobian bounds (which hold "
    "on the whole centred grid), on the reference's grid, reach-avoid fixed point; the "
    "parent of ddma.symbolic.bounded_derivatives.reach",
    access="model",
    complexity=REACH_COMPLEXITY,
    # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="4",
)
def _jacobian_reach(view, ctx):
    from ..catalogue._reach import _metrics, _solve, is_clipped, reach_grid
    from .grid_reach import GridReachController
    from .jacobian_image import build_jacobian_bound_abstraction

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the true sampled map with w = 0; the knowledge's [w_lo, w_hi] bounds
        # step(x, u, w) - step(x, u, 0) in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    image = _image(k, f, n, "vertices", f"the entry's knowledge ({k.origin})", ctx)
    X = view.sets["X"]
    Xp, inputs, _ = reach_grid(view, ctx)
    n0 = image.n_evaluations
    # a clipped centred grid lies in X: the Jacobian bounds are needed on X only (FP-5)
    abst = build_jacobian_bound_abstraction(
        image, X, inputs, Xp, cells_may_leave_X=not is_clipped(Xp)
    )
    n_ev = image.n_evaluations - n0
    ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
    notes = (
        f"the true sampled map at {image.points_per_axis**n} points per (cell, input), points "
        "shared by neighbouring cells evaluated once (n_samples counts the evaluations); "
        "Jacobian bounds: "
        f"{k.origin}",
        f"{100 * float(np.mean(abst.enabled)):.1f} % of (cell, input) pairs enabled",
    )
    metrics = {**_metrics(abst, ctrl, n_ev), "points_per_cell": image.points_per_axis**n}
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells",
        notes, record=grid_record(abst, view),
    )  # fmt: skip
