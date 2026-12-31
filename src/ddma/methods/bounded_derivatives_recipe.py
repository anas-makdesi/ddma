"""Catalogue recipes of the bounded-derivative models (:mod:`ddma.methods.bounded_derivatives`).

The five approaches of the thesis (Ch. 3) on the ``model`` task, the symbolic safety
abstraction with known and with estimated bounds (``invariant_set``), and the
bounded-derivative grid abstraction on the shared reach-avoid grid (``reach_avoid``).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import (
    Complexity,
    ComplexityStep,
    NotApplicable,
    Outcome,
)
from ..catalogue._helpers import (
    _CELL_QUERY,
    _GROWTH_BUILD,
    _SYMBOLIC_STEPS,
    _THESIS_GROWTH,
    TAC,
    THESIS,
    CellSet,
    _derived,
    _grid,
    _needs,
    _summary,
    _symbolic,
    _z_data,
)
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    SUBCELLS,
    _check_pairs,
    _metrics,
    _needs_reach,
    _radius_note,
    _samples_rng,
    _setup,
    _solve,
    fit_subcells,
)
from ..catalogue._records import grid_record, map_record
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
    INDEPENDENT_DRAWS,
    Citation,
)
from ..core.guarantee.builders import Scope
from .grid_reach import (
    FRR_SOURCE,
    REACH_SOURCE,
    GridReachController,
    bounded_derivative_abstraction,
)

COMPLEXITY = {
    "ddma.bounded_derivatives.two_matrix": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + K n m + n m |Q|)",
                "the data transformed by the two matrices of thesis Sec. 3.1.1, Prop. 9, then "
                "two partitioned maps (TAC Prop. 6) sharing one search",
            ),
            _derived(
                "query",
                "O(sum_j log K_j + n m) per point",
                "the cell, then the affine bounds of eqs. (3.8)-(3.9) on it",
            ),
        )
    ),
    "ddma.bounded_derivatives.all_matrix": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + m 2^n (K n + n |Q|))",
                "one partitioned map per slope choice, 2^n choices per output (thesis Sec. "
                "3.1.1, Remark 5), sharing one search",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.bounded_derivatives.lin_mono": Complexity(
        (
            _derived(
                "build",
                "O(K sum_j log K_j + m 2^n (K n + n |Q|)) + 2 m |Q| linear programs",
                "as all_matrix, then one linear program per cell, output and bound (eqs. "
                "(3.6)-(3.7), with one constraint per slope choice: n + 1 variables, 2^n "
                "constraints); each LP's cost depends on the solver",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.bounded_derivatives.growth": Complexity((_GROWTH_BUILD, _CELL_QUERY)),
    "ddma.bounded_derivatives.lin_growth": Complexity(
        (
            _GROWTH_BUILD,
            _derived(
                "final step",
                "2 m |Q| linear programs",
                "eqs. (3.24)-(3.25): one LP per cell, output and bound, counted as constant "
                "in the cited bound; each LP's cost depends on the solver",
            ),
            _CELL_QUERY,
        )
    ),
    "ddma.symbolic.bounded_derivatives": Complexity(
        (
            ComplexityStep(
                "model",
                "O(K log|V| + |V| (max_j K_j + 1)) per state coordinate",
                _THESIS_GROWTH,
                "on the grid of X x U; see the growth model for what the bound leaves out",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
    "ddma.symbolic.bounded_derivatives.estimated": Complexity(
        (
            _derived(
                "bound estimation",
                "n_x linear programs + O(N_w n n_x)",
                "TAC Sec. IV: step 1, one LP (32) per state coordinate over N_lp sampled pairs "
                "(2n + 1 variables, N_lp + n constraints); step 2, eq. (33) over N_w pairs",
            ),
            ComplexityStep(
                "model",
                "O(K log|V| + |V| (max_j K_j + 1)) per state coordinate",
                _THESIS_GROWTH,
                "on the grid of X x U; see the growth model for what the bound leaves out",
            ),
            *_SYMBOLIC_STEPS,
        )
    ),
}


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
        scope=Scope(time=("static",)),
        data_needs=ANY_TRUE_TRANSITIONS,
        complexity=COMPLEXITY[f"ddma.bounded_derivatives.{method}"],
        task="model",
        applies=_needs("map", "jacobian", "w"),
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
        g = _summary(model.guarantee)
        n = {"n_samples": len(Z), "representation_size": P.n_cells}
        res = _MapBounds(model, n_out)
        rec = map_record(
            b, res, model.guarantee, name="ddma.BoundedDerivativeModel", n_r=n_out,
            parameters={"method": method, "cells": list(map(int, P.shape))},
            w_lo=k.w_lo, w_hi=k.w_hi,
        )  # fmt: skip
        return Outcome(g, res, n, "cells", record=rec)


for _method, (_number, _loc) in _APPROACHES.items():
    _register_bdm(_method, _number, _loc)


@register(
    "ddma.symbolic.bounded_derivatives",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.symbolic.bounded_derivatives"],
    task="invariant_set",
    applies=_needs("safety", "jacobian", "grid", "w"),
    sources=[Citation(THESIS, "Sec. 3.1.2, Prop. 10; Sec. 4.4.1, Thm. 3")],
    parameters={"method": "growth"},
    description="bounded-derivative model (growth), symbolic abstraction, maximal safety "
    "controller",
)
def _sym_bdm(b, ctx):
    from .. import BoundedDerivativeModel

    k = knowledge(b)
    n = b.n_x

    def model(X, U, Xn, joint):
        return BoundedDerivativeModel.from_data(
            X, U, Xn, joint, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
            k.w_lo, k.w_hi, features=k.features, method="growth",
        )  # fmt: skip

    res, m, note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    notes = note + (
        "a model with successor_bounds is not a simulating map S = sigma o phi: the relation "
        "is new, unproven (R-0010)",
    )
    return Outcome(g, res, m, "winning cells", notes, record=record)


def _needs_scipy(b):
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return _needs("safety", "jacobian", "grid")(b)


@register(
    "ddma.symbolic.bounded_derivatives.estimated",
    scope=Scope(time=("discrete",)),
    data_needs=INDEPENDENT_DRAWS,
    complexity=COMPLEXITY["ddma.symbolic.bounded_derivatives.estimated"],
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
        "beta": "options, default 1e-3 (the confidence parameter of the estimated-bounds "
        "record, Prop. 9; it changes no table entry, since the claim is conditional)",
    },
    description="as ddma.symbolic.bounded_derivatives, with Jacobian and disturbance bounds "
    "estimated from the same data (TAC 2024, Sec. IV)",
)
def _sym_bdm_est(b, ctx):
    from .. import BoundedDerivativeModel, estimate_derivative_bounds
    from ..core import estimated_bounds_assumptions
    from ..core.guarantee._views import default_model_assumptions

    n = b.n_x
    k = knowledge(b)
    X, U, Xn = ctx.data()
    opts = ctx.budget.options
    a_lo, a_hi, w, info = estimate_derivative_bounds(
        np.hstack([X, U]), Xn, int(opts.get("n_lp_pairs", 5_000)),
        int(opts.get("n_w_pairs", 100_000)), rng=ctx.rng("estimate-bounds"),
        w_weight=float(opts.get("w_weight", 50.0)), full_output=True,
    )  # fmt: skip
    # the model carries the estimated-bounds records, so its guarantee (and the
    # controller's) is conditional, as the summary is (M1 review, H4 / D1)
    records = estimated_bounds_assumptions(
        info["n_scenarios"], float(opts.get("beta", 1e-3)), n, a_lo, a_hi, w
    )

    def model(X, U, Xn, joint):
        mdl = BoundedDerivativeModel.from_data(
            X, U, Xn, joint, a_lo[:, :n], a_hi[:, :n], a_lo[:, n:], a_hi[:, n:], -w, w,
            features=k.features, method="growth",
        )  # fmt: skip
        # the estimated records replace the given Jacobian and disturbance bounds; the
        # model's other assumptions (sparsity of features, a known part) stay
        given = default_model_assumptions(mdl)
        keep = tuple(a for a in given if a.name not in ("jacobian_bounds", "disturbance_bounds"))
        mdl.assumption_records = records + keep
        return mdl

    res, m, lc_note, record = _symbolic(b, ctx, model)
    g = _summary(res.guarantee)
    notes = lc_note + (
        "worst-case claim conditional on estimated bounds: Prop. 9 bounds the probability "
        "that a fresh pair of samples violates the growth inequality, not the bounds "
        "everywhere; the bounds are estimated on a split of the model's own data (LP and "
        "w steps on disjoint points, Prop. 9 with N = floor(K''/2) independent pairs), "
        "assuming i.i.d. samples",
    )
    return Outcome(g, res, m, "winning cells", notes, record=record)


BD_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(K n 3^n + V n 3^n): |Q| |P| (k^n_x + 1) simulations (the Ajeleye run's data, "
            "K = |Q| |P| k^n_x points) and the model fit on V joint-grid vertices",
            None,
            "derived for ddma's compiled growth kernel (thesis approach 4); n = n_x + n_u",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point",
            None,
            "derived for ddma.reach_avoid",
        ),
    )
)


def data_and_subcells(view, ctx):
    """``(n, k)``: rows of the recorded data for the estimated bounds and sub-cells per axis of
    the grid data. Both are the budget's when the sample limit allows it. Otherwise the grid
    data take at most half of the limit, and the recorded data what is left (a choice of
    ddma)."""
    k = int(ctx.budget.options.get("subcells", SUBCELLS))
    n = ctx.budget.n_data
    if ctx.samples_left is None:
        return n, k
    _X, Xp, inputs = _setup(view, ctx)
    pairs = Xp.n_cells * len(inputs)
    if n + pairs * (k**view.n_x + 1) <= ctx.samples_left:
        return n, k
    if ctx.samples_left < 4 * pairs:
        raise NotApplicable(
            f"sample limit: needs at least {4 * pairs:,} samples, half of them for one sub-cell "
            "and the centre of every (cell, input) pair"
        )
    k = fit_subcells(ctx, pairs, view.n_x, k, limit=ctx.samples_left // 2)
    return min(n, ctx.samples_left - pairs * (k**view.n_x + 1)), k


def _bd_run(view, ctx, J_lo, J_hi, w_lo, w_hi, records=None, k=None):
    """Bounded-derivative reach run. ``k``: sub-cells per axis (default: the budget's, fewer
    under a sample limit). ``records``: assumption records of estimated bounds;
    they replace the given Jacobian and disturbance bounds in the model's guarantee *before*
    the controller takes it (else a run on estimated bounds would read as deterministic)."""
    # the entry's sparsity (which coordinates each output depends on) is used by both
    # variants: it is structural knowledge, and without it the joint grid of the full maze
    # does not fit in memory
    from ..core.guarantee._views import default_model_assumptions
    from .growth_bound import growth_bound_samples, growth_bound_sampling

    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "bounded_derivatives")
    if k is None:
        k = int(opts.get("subcells", SUBCELLS))
        k = fit_subcells(ctx, Xp.n_cells * len(inputs), view.n_x, k)
    samples = growth_bound_samples(view.simulate, Xp, inputs, k, _samples_rng(ctx))
    abst = bounded_derivative_abstraction(
        X, view.sets["U"], Xp, inputs, samples, J_lo, J_hi, w_lo, w_hi,
        local=opts.get("bd_local", "slab"), features=knowledge(view).features,
        sampling=growth_bound_sampling(Xp, k, True, period=getattr(view.time, "period", None)),
    )  # fmt: skip
    if records is not None:
        given = default_model_assumptions(abst.model)
        keep = tuple(a for a in given if a.name not in ("jacobian_bounds", "disturbance_bounds"))
        abst.model.assumption_records = tuple(records) + keep
    abst.time = view.time
    ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
    n_sim = abst.n_states * abst.n_inputs * (k**view.n_x + 1)
    return abst, ctrl, n_sim


@register(
    "ddma.symbolic.bounded_derivatives.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_reach("jacobian", "w"),
    sources=[
        Citation(TAC, "Sec. III-C, Prop. 8"),
        Citation(THESIS, "Sec. 3.1.2, Prop. 10; Ch. 3, approach 4"),
        FRR_SOURCE,
        REACH_SOURCE,
    ],
    parameters={
        "method": "growth (thesis approach 4), local='slab' (options bd_local)",
        "data": "the Ajeleye run's data: k^n_x uniform sub-cell points per (cell, input) and "
        "their simulated successors (same points and simulator draws)",
        "grid, inputs": "those of ddma.symbolic.flow_bound; thin input cells around the "
        "input points",
    },
    description="bounded-derivative model with the entry's Jacobian bounds, learned from the "
    "Ajeleye run's data, on the reference's grid, reach-avoid fixed point",
    access="simulator",
    complexity=BD_COMPLEXITY,
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="2",
)
def _bd_reach(view, ctx):
    k = knowledge(view)
    abst, ctrl, n_sim = _bd_run(view, ctx, k.J_lo, k.J_hi, k.w_lo, k.w_hi)
    notes = (
        "same data as ddma.symbolic.growth_bound.reach; " + _radius_note(abst.radius, abst.enabled),
        f"Jacobian bounds: {k.origin}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=grid_record(abst, view),
    )  # fmt: skip


@register(
    "ddma.symbolic.bounded_derivatives.estimated.reach",
    scope=Scope(time=("discrete",)),
    data_needs=INDEPENDENT_DRAWS,
    task="reach_avoid",
    applies=_needs_reach(),
    sources=[
        Citation(TAC, "Sec. IV, Prop. 9"),
        Citation(TAC, "Sec. III-C, Prop. 8"),
        Citation(THESIS, "Ch. 3, approach 4"),
        FRR_SOURCE,
        REACH_SOURCE,
    ],
    parameters={
        "bounds": "Jacobian and disturbance bounds estimated from the entry's i.i.d. data "
        "(budget n_data; TAC 2024, Sec. IV), options n_lp_pairs (default 5,000), n_w_pairs "
        "(100,000), w_weight (50), beta (1e-3)",
        "data": "model learned from the Ajeleye run's grid data, as "
        "ddma.symbolic.bounded_derivatives.reach",
    },
    description="as ddma.symbolic.bounded_derivatives.reach, with the bounds estimated "
    "from data (TAC 2024, Sec. IV)",
    access="simulator",
    complexity=BD_COMPLEXITY,
    # 2: guarantee conditional on the estimated bounds
    # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
)
def _bd_est_reach(view, ctx):
    from .. import estimate_derivative_bounds
    from ..core import estimated_bounds_assumptions

    n_iid, k = data_and_subcells(view, ctx)
    Xd, Ud, Xn = ctx.data(n_iid)
    opts = ctx.budget.options
    J_lo, J_hi, w, info = estimate_derivative_bounds(
        np.hstack([Xd, Ud]), Xn, int(opts.get("n_lp_pairs", 5_000)),
        int(opts.get("n_w_pairs", 100_000)), rng=ctx.rng("estimate-bounds"),
        w_weight=float(opts.get("w_weight", 50.0)), full_output=True,
    )  # fmt: skip
    records = estimated_bounds_assumptions(
        info["n_scenarios"], float(opts.get("beta", 1e-3)), view.n_x, J_lo, J_hi, w
    )
    abst, ctrl, n_sim = _bd_run(view, ctx, J_lo, J_hi, -w, w, records, k)
    notes = (
        f"bounds estimated from {len(Xd)} i.i.d. transitions (Prop. 9 with N = "
        f"{info['n_scenarios']} independent pairs); the model is then learned from the "
        "Ajeleye run's grid data; " + _radius_note(abst.radius, abst.enabled),
        "worst-case claim conditional on the estimated bounds (Prop. 9 bounds the probability "
        "that a fresh pair violates them)",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim + len(Xd)),
        "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
