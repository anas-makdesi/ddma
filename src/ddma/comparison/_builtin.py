"""ddma's own methods, registered in the comparison harness.

Each registration names the method's source and states the guarantee its result carries.
Tasks: ``"model"`` (set-valued models of static maps) and ``"invariant_set"`` (controlled
invariant sets for safety specifications).
"""

from __future__ import annotations

import numpy as np

from ..core import is_discrete_time, is_static_map
from ._core import Citation, GuaranteeSummary, Outcome, register
from ._knowledge import flips, knowledge
from ._tasks import safe_box

TAC = "makdesi2024datadriven"
THESIS = "makdesi2023thesis"
SYNTH = "makdesi2026synthesis"
EMBED = "makdesi2026embeddings"

# ----------------------------------------------------------------------------- applicability


def _needs(*what):
    """``applies`` predicate: task-level structure plus the knowledge the method needs."""

    def applies(b):
        if "map" in what and not is_static_map(b):
            return "needs a static map (the model task compares models of maps)"
        if "safety" in what:
            if not is_discrete_time(b):
                return "needs a discrete-time system"
            if b.spec.kind != "safety":
                return f"needs a safety specification (entry has {b.spec.kind!r})"
        k = knowledge(b)
        if "signs" in what and k.signs is None:
            return "needs monotonicity signs (entry is not known to be monotone)"
        if "jacobian" in what and k.J_lo is None:
            return "needs Jacobian bounds (none known for this entry)"
        if "grid" in what:
            n_x = b.system.n_x
            size = float(ctx_cells(b)) ** n_x
            if size > 5e6:
                return f"state grid too large for a symbolic abstraction ({size:.1e} cells)"
        if "lower_closed" in what:
            if k.signs is None:
                return "needs monotonicity signs"
            s = flips(k.signs, b.system.n_x)
            if s is None:
                return "the signs admit no coordinate flips that make the system monotone"
            safe = b.spec.sets["safe"]
            closed = np.where(s[: b.system.n_x] > 0, ~np.isfinite(safe.lo), ~np.isfinite(safe.hi))
            if not np.all(closed):
                return "needs a lower-closed safe set (only upper bounds, in the sign order)"
        return None

    return applies


def ctx_cells(b) -> int:
    """Cells per axis of the quick budget of ``b`` (applicability is decided per entry)."""
    from ._core import default_budget

    return default_budget(b.id).cells


def _z_data(ctx):
    X, U, Xn = ctx.data()
    return np.hstack([X, U]), Xn


def _grid(lo, hi, cells, ctx):
    """``cells`` cells per axis on [lo, hi], uniform; with ``options["margin"] = c > 0`` the
    two outer cells per axis have width c (hi - lo) and the others are uniform, as in the
    experiments of TAC 2024, Sec. V."""
    from .. import RectangularPartition

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cells = int(cells)
    c = float(ctx.budget.options.get("margin", 0.0))
    if c <= 0 or cells < 3:
        return RectangularPartition.uniform(lo, hi, np.full(lo.size, cells))
    w = hi - lo
    return RectangularPartition.with_margins(
        lo, hi, lo + c * w, hi - c * w, np.full(lo.size, cells - 2)
    )


def _sign_flips(signs, results=()) -> dict:
    """Summary fields for a sign pattern: one other than all +1 also rests on the change of
    variables of R-0019, as in :func:`ddma.core.model_guarantee`."""
    if signs is not None and np.any(np.asarray(signs) != 1):
        return {"results": tuple(results) + ("R-0019",)}
    return {"results": tuple(results)}


# ----------------------------------------------------------------------------- model task


@register(
    "ddma.minimal_simulating_map",
    task="model",
    applies=_needs("map", "signs"),
    sources=[Citation(TAC, "Thm. 1")],
    description="minimal (a.e.) simulating map of the samples used (pointwise, no partition); "
    "uses at most options['msm_points'] (default 20,000) samples, as each query costs "
    "O(samples)",
)
def _msm(b, ctx):
    from .. import MinimalSimulatingMap

    k = knowledge(b)
    X, U, Y = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("msm_points", 20_000)))
    Z = np.hstack([X, U])
    m = MinimalSimulatingMap(Z, Y, k.w_lo, k.w_hi, signs=k.signs)
    g = GuaranteeSummary(
        "model_containment",
        assumptions=("monotone", "disturbance_bounds"),
        sources=(Citation(TAC, "Thm. 1"),),
        **_sign_flips(k.signs, ("R-0023",)),
    )
    note = ("evaluated lazily: its cost is in query_time_s, not runtime_s",)
    n = {"n_samples": len(Z), "representation_size": len(Z)}
    return Outcome(g, m, n, "data points", note)


@register(
    "ddma.partitioned_simulating_map",
    task="model",
    applies=_needs("map", "signs"),
    sources=[Citation(TAC, "Thm. 2")],
    description="minimal interval-valued simulating map on a rectangular partition",
)
def _psm(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = PartitionedSimulatingMap.from_data(Z, Y, P, k.w_lo, k.w_hi, signs=k.signs)
    g = GuaranteeSummary(
        "model_containment",
        assumptions=("monotone", "disturbance_bounds"),
        sources=(Citation(TAC, "Thm. 2"),),
        **_sign_flips(k.signs, ("R-0024",)),
    )
    return Outcome(g, m, {"n_samples": len(Z), "representation_size": P.n_cells}, "cells")


class _MapBounds:
    """``bounds(z)`` of a BoundedDerivativeModel fitted to a static map (z split as x, u)."""

    def __init__(self, model, n_out):
        self.model, self.n_out = model, n_out

    def bounds(self, Z):
        return self.model.bounds(Z[:, : self.n_out], Z[:, self.n_out :])


_APPROACHES = {
    "two_matrix": (1, "Sec. 3.1.1, Prop. 9"),
    "all_matrix": (2, "Sec. 3.1.1, Prop. 9, Remark 5"),
    "lin_mono": (3, "Sec. 3.1.1, Prop. 9, Remark 5, eqs. (3.6)-(3.7)"),
    "growth": (4, "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.26)-(3.27)"),
    "lin_growth": (5, "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.24)-(3.25)"),
}


def _register_bdm(method, number, location):
    @register(
        f"ddma.bounded_derivatives.{method}",
        task="model",
        applies=_needs("map", "jacobian"),
        sources=[Citation(THESIS, location)],
        parameters={"method": method, "approach": number},
        description=f"bounded-derivative model, approach {number} of the thesis ({method})",
    )
    def _bdm(b, ctx):
        from .. import BoundedDerivativeModel

        k = knowledge(b)
        Z, Y = _z_data(ctx)
        n_out = Y.shape[1]
        if Z.shape[1] < n_out:
            raise ValueError("the map has more outputs than inputs")
        D = b.sets["Z"]
        P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
        J_lo, J_hi = k.J_lo, k.J_hi
        model = BoundedDerivativeModel.from_data(
            Z[:, :n_out], Z[:, n_out:], Y, P,
            J_lo[:, :n_out], J_hi[:, :n_out], J_lo[:, n_out:], J_hi[:, n_out:],
            k.w_lo, k.w_hi, method=method,
        )  # fmt: skip
        g = GuaranteeSummary(
            "model_containment",
            assumptions=("jacobian_bounds", "disturbance_bounds"),
            sources=(Citation(THESIS, location),),
        )
        n = {"n_samples": len(Z), "representation_size": P.n_cells}
        return Outcome(g, _MapBounds(model, n_out), n, "cells")


for _method, (_number, _loc) in _APPROACHES.items():
    _register_bdm(_method, _number, _loc)


@register(
    "ddma.growth_map",
    task="model",
    applies=_needs("map", "jacobian"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 7, Prop. 10")],
    parameters={"local": "slab", "final": "box"},
    description="GrowthMap: growth cones at the grid vertices and on the cells' slabs",
)
def _growth(b, ctx):
    from .. import GrowthMap

    k = knowledge(b)
    Z, Y = _z_data(ctx)
    if Y.shape[1] != 1:
        raise ValueError("GrowthMap models one output")
    D = b.sets["Z"]
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    m = GrowthMap.from_data(Z, Y[:, 0], P, k.J_lo[0], k.J_hi[0], k.w_lo[0], k.w_hi[0])
    g = GuaranteeSummary(
        "model_containment",
        assumptions=("jacobian_bounds", "disturbance_bounds"),
        sources=(Citation(THESIS, "Sec. 3.1.2, Prop. 7, Prop. 10"),),
    )
    return Outcome(g, _Scalar(m), {"n_samples": len(Z), "representation_size": P.n_cells}, "cells")


class _Scalar:
    """Adds the output axis to the bounds of a one-output model."""

    def __init__(self, m):
        self.m = m

    def bounds(self, Z):
        lo, hi = self.m.bounds(Z)
        return np.asarray(lo).reshape(-1, 1), np.asarray(hi).reshape(-1, 1)


# ----------------------------------------------------------------------------- invariant sets


class CellSet:
    """The winning set of a symbolic controller as a set with ``contains``/``safe_input``."""

    def __init__(self, controller):
        self.controller = controller
        self.X = controller.abstraction.X

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning cell."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.asarray(self.X.contains(x), bool).copy()
        if out.any():
            q = np.ravel_multi_index(tuple(self.X.locate(x[out]).T), self.X.shape)
            out[out] = self.controller.domain[q]
        return out

    def safe_input(self, x):
        """The controller's input at ``x`` (centre of the first allowed input cell)."""
        return self.controller(np.asarray(x, float))


def _abstraction_metrics(abst, ctrl, n_samples):
    first = abst.first.astype(np.int64)
    last = abst.last.astype(np.int64)
    sizes = np.prod(last - first + 1, axis=-1)
    return {
        "n_samples": n_samples,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": int(sizes[abst.enabled].sum()),
    }


def _symbolic(b, ctx, model_fn):
    from .. import RectangularPartition, SymbolicAbstraction, safety

    X, U, Xn = ctx.data()
    Xs, Us = b.sets["X"], b.sets["U"]
    cells = ctx.budget.cells
    Xp = _grid(Xs.lo, Xs.hi, cells, ctx)
    Up = _grid(Us.lo, Us.hi, ctx.budget.options.get("input_cells", cells), ctx)
    joint = RectangularPartition.product(Xp, Up)
    model = model_fn(X, U, Xn, joint)
    abst = SymbolicAbstraction(Xp, Up, model)
    S = safe_box(b)
    safe = abst.cells_inside(S.lo, S.hi)
    ctrl = safety(abst, safe)
    return CellSet(ctrl), _abstraction_metrics(abst, ctrl, len(X))


@register(
    "ddma.symbolic.monotone",
    task="invariant_set",
    applies=_needs("safety", "signs", "grid"),
    sources=[Citation(TAC, "Thm. 2, Thm. 3")],
    description="partitioned simulating map, symbolic abstraction, maximal safety controller",
)
def _sym_monotone(b, ctx):
    from .. import PartitionedSimulatingMap

    k = knowledge(b)

    def model(X, U, Xn, joint):
        return PartitionedSimulatingMap.from_data(
            np.hstack([X, U]), Xn, joint, k.w_lo, k.w_hi, signs=k.signs
        )

    res, m = _symbolic(b, ctx, model)
    g = GuaranteeSummary(
        "controlled_invariance",
        relation="alternating_simulation",
        relation_left="abstract",
        assumptions=("monotone", "disturbance_bounds"),
        sources=(Citation(TAC, "Thm. 2, Thm. 3"),),
        **_sign_flips(k.signs, ("R-0001", "R-0002", "R-0003", "R-0005", "R-0024")),
    )
    return Outcome(g, res, m, "winning cells")


@register(
    "ddma.symbolic.bounded_derivatives",
    task="invariant_set",
    applies=_needs("safety", "jacobian", "grid"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3")],
    parameters={"method": "growth"},
    description="bounded-derivative model (growth), symbolic abstraction, maximal safety "
    "controller",
)
def _sym_bdm(b, ctx):
    from .. import BoundedDerivativeModel

    k = knowledge(b)
    n = b.system.n_x

    def model(X, U, Xn, joint):
        return BoundedDerivativeModel.from_data(
            X, U, Xn, joint, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
            k.w_lo, k.w_hi, features=k.features, method="growth",
        )  # fmt: skip

    res, m = _symbolic(b, ctx, model)
    g = GuaranteeSummary(
        "controlled_invariance",
        relation="alternating_simulation",
        relation_left="abstract",
        assumptions=("jacobian_bounds", "disturbance_bounds"),
        sources=(Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3"),),
        unproven=True,
        results=("R-0002", "R-0005", "R-0010"),
    )
    notes = (
        "a model with successor_bounds is not a simulating map S = sigma o phi: the relation "
        "is new, unproven (R-0010)",
    )
    return Outcome(g, res, m, "winning cells", notes)


def _needs_scipy(b):
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return _needs("safety", "jacobian", "grid")(b)


@register(
    "ddma.symbolic.bounded_derivatives.estimated",
    task="invariant_set",
    applies=_needs_scipy,
    sources=[
        Citation(TAC, "Sec. IV, Prop. 9"),
        Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3"),
    ],
    parameters={
        "method": "growth",
        "n_lp_pairs": "options, default 5,000",
        "n_w_pairs": "options, default 100,000 (step-2 pairs in all; Prop. 9 counts only "
        "the disjoint matching, N = floor(K''/2))",
    },
    description="as ddma.symbolic.bounded_derivatives, with Jacobian and disturbance bounds "
    "estimated from the same data (TAC 2024, Sec. IV)",
)
def _sym_bdm_est(b, ctx):
    from .. import BoundedDerivativeModel, estimate_derivative_bounds

    n = b.system.n_x
    k = knowledge(b)
    X, U, Xn = ctx.data()
    opts = ctx.budget.options
    a_lo, a_hi, w = estimate_derivative_bounds(
        np.hstack([X, U]), Xn, int(opts.get("n_lp_pairs", 5_000)),
        int(opts.get("n_w_pairs", 100_000)), rng=ctx.rng("estimate-bounds"),
        w_weight=float(opts.get("w_weight", 50.0)),
    )  # fmt: skip

    def model(X, U, Xn, joint):
        return BoundedDerivativeModel.from_data(
            X, U, Xn, joint, a_lo[:, :n], a_hi[:, :n], a_lo[:, n:], a_hi[:, n:], -w, w,
            features=k.features, method="growth",
        )  # fmt: skip

    res, m = _symbolic(b, ctx, model)
    g = GuaranteeSummary(
        "controlled_invariance",
        relation="alternating_simulation",
        relation_left="abstract",
        confidence=None,
        conditional=True,
        assumptions=(
            "jacobian_bounds (estimated)",
            "disturbance_bounds (estimated)",
            "sparsity (prior: features)",
        ),
        sources=(
            Citation(TAC, "Sec. IV, Prop. 9"),
            Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3"),
        ),
        unproven=True,
        results=("R-0002", "R-0005", "R-0008", "R-0010", "R-0015"),
    )
    notes = (
        "worst-case claim conditional on estimated bounds: Prop. 9 bounds the probability "
        "that a fresh pair of samples violates the growth inequality, not the bounds "
        "everywhere; the bounds are estimated on a split of the model's own data (LP and "
        "w steps on disjoint points, Prop. 9 with N = floor(K''/2) independent pairs), "
        "assuming i.i.d. samples",
    )
    return Outcome(g, res, m, "winning cells", notes)


@register(
    "ddma.monotone_envelope",
    task="invariant_set",
    applies=_needs("safety", "signs", "lower_closed"),
    sources=[Citation(SYNTH, "Thm. 1")],
    description="gridless safe envelope of a monotone system (union of lower sets)",
)
def _mono_env(b, ctx):
    from ..invariance import monotone_envelope

    k = knowledge(b)
    n = b.system.n_x
    s = flips(k.signs, n)
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 5000)))
    safe, Us = b.spec.sets["safe"], b.sets["U"]
    env = monotone_envelope(
        X, Xn, U, k.w_lo, k.w_hi, x_lo=safe.lo, x_hi=safe.hi,
        state_signs=s[:n], input_signs=s[n:], u_lo=Us.lo, u_hi=Us.hi,
    )  # fmt: skip
    notes = ()
    if np.any(s != 1):
        notes = (
            "coordinate flips applied (the source treats a monotone increasing system): "
            "new, unproven (R-0022)",
        )
    g = GuaranteeSummary(
        "controlled_invariance",
        assumptions=("monotone", "disturbance_bounds"),
        sources=(Citation(SYNTH, "Thm. 1"),),
        unproven=bool(np.any(s != 1)),
        results=("R-0022",) if np.any(s != 1) else (),
    )
    return Outcome(
        g, env, {"n_samples": len(X), "representation_size": env.n_corners}, "corners", notes
    )


@register(
    "ddma.embedding_envelope",
    task="invariant_set",
    applies=_needs("safety", "jacobian"),
    sources=[Citation(EMBED, "Props. 1-3, Prop. 6, Sec. 6.2")],
    description="gridless safe envelope from monotone embeddings (union of invariant boxes)",
)
def _emb_env(b, ctx):
    from ..invariance import embedding_envelope

    k = knowledge(b)
    n = b.system.n_x
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 2000)))
    S = safe_box(b)
    env = embedding_envelope(
        X, Xn, U, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
        k.w_lo, k.w_hi, x_lo=S.lo, x_hi=S.hi,
    )  # fmt: skip
    disturbed = bool(np.any(k.w_lo != 0) or np.any(k.w_hi != 0))
    cite = (Citation(EMBED, "Props. 1-3, Prop. 6, Sec. 6.2"),)
    g = GuaranteeSummary(
        "controlled_invariance",
        relation="alternating_simulation",
        relation_left="abstract",
        assumptions=("jacobian_bounds", "disturbance_bounds")
        if disturbed
        else ("jacobian_bounds",),
        sources=() if disturbed else cite,
        results=("R-0018",) if disturbed else (),
    )
    notes = ()
    if disturbed:
        notes = (
            "robust version with disturbances: a ddma extension of the source, which has none "
            "(new, unproven, R-0018)",
        )
    n = {"n_samples": len(X), "representation_size": env.n_boxes}
    return Outcome(g, env, n, "boxes", notes)
