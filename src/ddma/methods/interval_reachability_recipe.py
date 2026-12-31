"""Interval reachability (TIRA; Meyer, Devonport and Arcak, HSCC 2019 and book 2021) in the
comparison harness, as successor oracles turned into grid abstractions.

- ``ddma.interval_reachability.dt_mixed_monotone`` (model track, ``invariant_set``): the
  decomposition function of the entry's known step from its Jacobian bounds (book Prop. 4.2,
  [meyer2019tira] Prop. 11; any signs, unlike the sign-stable Coogan-Arcak method
  ``ddma.mixed_monotone.sign_stable``), two evaluations per cell and input point, the grid
  abstraction, the maximal safety controller. Same grid and input points as
  ``ddma.mixed_monotone.sign_stable`` and the embedding methods, so the box-image methods
  on known Jacobian bounds (including Anas Makdesi's bounded-derivative image
  ``ddma.jacobian_image.safety``) are compared on one abstraction.
- ``ddma.interval_reachability.ct_mixed_monotone.reach`` (model track, ``reach_avoid``):
  continuous-time mixed monotonicity (book Prop. 4.1, [meyer2019tira] Prop. 6) of the
  entry's vector field with the Jacobian bounds of the componentwise growth bound the
  reference ``ddma.symbolic.flow_bound`` uses (the Lipschitz matrix L(u) of Reissig et al.
  2017, Thm. VIII.5: |df_i/dx_j| <= L_ij(u) off the diagonal; the diagonal is not needed),
  on the reference's grid and input points, then the reach-avoid fixed point. Both methods
  get the same information, so the run isolates the reachability method.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import CellSet, _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope

BOOK = "meyer2021interval"
TIRA = "meyer2019tira"


def _cells(b):
    from ..catalogue._helpers import ctx_cells

    return ctx_cells(b)


def _dt_applies(b):
    why = _needs("safety", "bounded")(b) or _needs("jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    if float(_cells(b)) ** b.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


DT_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| n_x) evaluations of F: two evaluations of the decomposition function per "
            "(cell, input point), n_x evaluations of F each, + O(|Q| |P| n_x) indexing",
            Citation(BOOK, "Sec. 4.2, discussion of Prop. 4.2"),
            "two evaluations of g (book); ddma evaluates F once per output for each",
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
    "ddma.interval_reachability.dt_mixed_monotone",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_dt_applies,
    sources=[
        Citation(BOOK, "Assumption 4.2, eq. (4.5), Prop. 4.2"),
        Citation(TIRA, "eqs. (6), (8), Prop. 11"),
        Citation("tabuada2009verification", "Thm. 6.6"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ],
    parameters={
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included (as ddma.mixed_monotone.sign_stable); a finite input set uses its own "
        "points",
    },
    description="Meyer, Devonport and Arcak (TIRA) on the model track: discrete-time mixed "
    "monotonicity from the entry's Jacobian bounds (any signs), two-point box images per "
    "cell and input point, grid abstraction, maximal safety controller",
    access="model",
    complexity=DT_COMPLEXITY,
    version="2",
)
def _dt_mixed_monotone(view, ctx):
    from ..core.bound.oracles import build_oracle_abstraction
    from .interval_reachability import JacobianBounds, MixedMonotoneReachability
    from .mixed_monotone import safety_controller

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def F(x, u, w):  # the entry's step without disturbance, plus w in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float) + w

    J = JacobianBounds(
        k.J_lo[:, :n], k.J_hi[:, :n], np.eye(n), np.eye(n),
        origin=f"the entry's Jacobian bounds ({k.origin}); disturbance additive in state units",
    )  # fmt: skip
    oracle = MixedMonotoneReachability(F, J, (np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)))
    X, U = view.sets["X"], view.sets["U"]
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    inputs = input_points(U, k_u)
    abst = build_oracle_abstraction(oracle, X, inputs, [cells] * n)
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
    notes = (f"Jacobian bounds of the entry's knowledge; {abst.n_inputs} input points",)
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


# ------------------------------------------------------------------ continuous time, reach


def _vector_field(view):
    """The entry's continuous-time vector field ``f(x, u, w)`` (the entry before the harness
    sampled it), or None."""
    from ..benchmarks import get

    try:
        sys_ = get(view.id).system
    except Exception:
        return None
    f = getattr(sys_, "vector_field", None)
    return f if callable(f) else None


def _lipschitz(view):
    G = getattr(knowledge(view), "growth_bound", None)
    return G if G is not None and callable(getattr(G, "matrix", None)) else None


def _ct_applies(view):
    from ..catalogue._reach import _needs_flow_and_boxes

    why = _needs_flow_and_boxes(view)
    if why:
        return why
    if "sampled" not in view.tags:
        return "needs a sampled continuous-time entry"
    if _lipschitz(view) is None:
        return "needs a componentwise growth bound with its Lipschitz matrix L(u) (Thm. VIII.5)"
    if _vector_field(view) is None:
        return "needs the entry's continuous-time vector field"
    if _local_bounds_maker(view) is None:
        # the continuous-time method needs the bounds on the whole embedding box, which can
        # leave X; L(u) is known to bound the Jacobian everywhere only for the bicycle
        return "needs Jacobian bounds valid on all of R^n (only the bicycle entries so far)"
    return None


#: default most (cell, input) pairs (option ``max_pairs``; ``None``: no limit)
MAX_PAIRS = 200_000

CT_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P|) integrations of the 2 n_x embedding system (each right-hand side: "
            "2 n_x evaluations of f), + O(|Q| |P| n_x) indexing",
            Citation(BOOK, "Sec. 4.1, discussion of Prop. 4.1"),
            "one successor of the 2 n_x-dimensional system per (cell, input point)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
            None,
            "derived for ddma.reach_avoid; T is at most the number of cells",
        ),
    )
)


def _vehicle_local_bounds(G, w_lo, w_hi, tau):
    """Local Jacobian bounds for the bicycle of [reissig2017feedback] Sec. IX-A
    (``vehicle_maze.dynamics``): with s = u1 / cos(alpha), df1/dx3 = -s sin(alpha + x3),
    df2/dx3 = s cos(alpha + x3), other entries 0, dF/dw = I; sin and cos on the range of x3
    over the period, [x3_lo + tau min(0, omega + w3_lo), x3_hi + tau max(0, omega + w3_hi)]
    with omega = u1 tan(u2) [elementary: x3' = omega + w3 does not depend on the state; the
    same local bounds as the marine vessel of the book's Sec. 10.2]."""
    from ..numerics.interval import Interval
    from .interval_reachability import JacobianBounds

    def bounds(lo, hi, u):
        k = lo.shape[0]
        alpha = np.arctan(np.tan(u[:, 1]) / 2.0)
        s_ = u[:, 0] / np.cos(alpha)
        om = u[:, 0] * np.tan(u[:, 1])
        a = lo[:, 2] + np.minimum(0.0, tau * (om + w_lo[2]))
        z = hi[:, 2] + np.maximum(0.0, tau * (om + w_hi[2]))
        th = Interval(alpha + a, alpha + z)
        J13, J23 = np.sin(th) * (-s_), np.cos(th) * s_
        x_lo, x_hi = np.zeros((k, 3, 3)), np.zeros((k, 3, 3))
        x_lo[:, 0, 2], x_hi[:, 0, 2] = J13.lo, J13.hi
        x_lo[:, 1, 2], x_hi[:, 1, 2] = J23.lo, J23.hi
        eye = np.broadcast_to(np.eye(3), (k, 3, 3))
        return JacobianBounds(x_lo, x_hi, eye, eye)

    bounds.origin = (
        "local: derivatives of the bicycle (Reissig et al. 2017, Sec. IX-A) with sin and cos on "
        "the range of x3 over the period [elementary]"
    )
    bounds.certified = True
    return bounds


def _local_bounds_maker(view):
    """A maker of local Jacobian bounds for the entry, or None (only the bicycle entries of
    ``vehicle_maze`` so far)."""
    from ..benchmarks import get, vehicle_maze

    try:
        f = get(view.id).system.vector_field
    except Exception:
        return None
    return _vehicle_local_bounds if f is vehicle_maze.dynamics else None


def _ct_local_applies(view):
    why = _ct_applies(view)
    if why:
        return why
    if _local_bounds_maker(view) is None:
        return "needs local Jacobian bounds of the entry (only the bicycle entries so far)"
    return None


def _run_ct(view, ctx, local: bool):
    from ..catalogue._reach import (
        _avoid_boxes,
        _cells_inside,
        _cells_meeting,
        is_clipped,
        reach_grid,
    )
    from ..core.bound.oracles import build_oracle_abstraction
    from ..synthesis.controllers import reach_avoid
    from .grid_reach import FlowBoundController
    from .interval_reachability import JacobianBounds, MixedMonotoneReachability

    Xp, inputs, (cells, centred) = reach_grid(view, ctx)
    limit = ctx.budget.options.get("max_pairs", MAX_PAIRS)
    if limit is not None and Xp.n_cells * len(inputs) > int(limit):
        raise NotApplicable(
            f"{Xp.n_cells * len(inputs):,} (cell, input) pairs exceed this budget's limit for "
            f"the method ({int(limit):,}; budget option max_pairs, None for no limit)"
        )
    f = _vector_field(view)
    G = _lipschitz(view)
    n = view.n_x
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    n_w = int(getattr(view.system, "n_w", 0) or 0)
    if n_w != n:
        raise NotApplicable("needs an additive disturbance of the state's size")
    w = (
        (np.zeros(n_w), np.zeros(n_w))
        if W is None
        else (np.asarray(W.lo, float), np.asarray(W.hi, float))
    )
    tau = float(view.time.period)
    off = ~np.eye(n, dtype=bool)

    if local:
        bounds = _local_bounds_maker(view)(G, w[0], w[1], tau)
    else:

        def bounds(lo, hi, u):
            k = lo.shape[0]
            x_lo, x_hi = np.zeros((k, n, n)), np.zeros((k, n, n))
            for p in np.unique(u, axis=0):
                rows = np.all(u == p, axis=1)
                L = G.matrix(p)
                x_lo[rows] = np.where(off, -L, -np.inf)
                x_hi[rows] = np.where(off, L, np.inf)
            eye = np.broadcast_to(np.eye(n), (k, n, n))
            return JacobianBounds(x_lo, x_hi, eye, eye)

        bounds.origin = f"off-diagonal entries of the growth bound's Lipschitz matrix ({G.origin})"
        bounds.certified = bool(getattr(G, "certified", True))
    oracle = MixedMonotoneReachability(f, bounds, w, n_w=n_w, continuous=True, tau=tau)
    X = view.sets["X"]
    abst = build_oracle_abstraction(
        oracle, X, inputs, Xp, cells_may_leave_X=bool(centred) and not is_clipped(Xp)
    )
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    ctrl = FlowBoundController(reach_avoid(abst, target, avoid), time=view.time)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        "continuous-time mixed monotonicity (any disturbance signal in W); integration error "
        "not bounded (uncertified assumption, as in TIRA); Jacobian bounds: " + bounds.origin,
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


_CT_SOURCES = [
    Citation(BOOK, "Assumption 4.1, eqs. (4.1)-(4.2), Prop. 4.1, Sec. 10.1"),
    Citation(TIRA, "eqs. (5)-(7), Prop. 6"),
    Citation("tabuada2009verification", "Thm. 6.10"),
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
]
_CT_PARAMETERS = {
    "cells": "as ddma.symbolic.flow_bound (options cells_per_axis, grid)",
    "inputs": "as ddma.symbolic.flow_bound (options input_axes or input_cells)",
    "max_pairs": f"most (cell, input) pairs (default {MAX_PAIRS:,}; None: no limit)",
}


@register(
    "ddma.interval_reachability.ct_mixed_monotone.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_ct_applies,
    sources=_CT_SOURCES,
    parameters={
        **_CT_PARAMETERS,
        "jacobian": "off-diagonal |df_i/dx_j| <= L_ij(u) of the entry's growth bound (global)",
    },
    description="Meyer, Devonport and Arcak (TIRA) on the model track: continuous-time "
    "mixed monotonicity of the entry's vector field with the off-diagonal Jacobian bounds of "
    "the reference's Lipschitz matrix (the same knowledge as ddma.symbolic.flow_bound), on "
    "the reference's grid, reach-avoid fixed point",
    access="model",
    complexity=CT_COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _ct_mixed_monotone_reach(view, ctx):
    return _run_ct(view, ctx, local=False)


@register(
    "ddma.interval_reachability.ct_mixed_monotone.local.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_ct_local_applies,
    sources=_CT_SOURCES + [Citation(BOOK, "Sec. 10.2 (local Jacobian bounds per transition)")],
    parameters={
        **_CT_PARAMETERS,
        "jacobian": "local bounds per (cell, input) from the entry's model, over the range of "
        "the state over the period (bicycle entries)",
    },
    description="as ddma.interval_reachability.ct_mixed_monotone.reach, with Jacobian "
    "bounds per cell and input from the model (as the book's marine vessel, Sec. 10.2)",
    access="model",
    complexity=CT_COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _ct_mixed_monotone_local_reach(view, ctx):
    return _run_ct(view, ctx, local=True)
