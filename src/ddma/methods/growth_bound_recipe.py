"""Catalogue recipes of the data-driven growth bounds of Ajeleye et al. 2023
(:mod:`ddma.methods.growth_bound`): safety (``invariant_set``, ddma's corrected bias and the
paper's bias) and reach-avoid on the shared grid (fixed and optimised grid)."""

from __future__ import annotations

import numpy as np

from ..catalogue import (
    Complexity,
    ComplexityStep,
    NotApplicable,
    Outcome,
)
from ..catalogue._helpers import (
    _SYMBOLIC_STEPS,
    AJELEYE,
    CellSet,
    _derived,
    _lower_closure,
    _needs,
    _summary,
    grid_domain,
)
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    MAX_PAIRS,
    SUBCELLS,
    _check_pairs,
    _lipschitz,
    _metrics,
    _needs_reach,
    _radius_note,
    _samples_rng,
    _setup,
    _solve,
    _workers,
    fit_subcells,
    is_clipped,
    reach_grid,
    reach_partition,
)
from ..catalogue._records import grid_record
from ..comparison._core import default_budget, register
from ..comparison._tasks import safe_box
from ..core import (
    Citation,
)
from ..core.guarantee.builders import Scope
from .grid_reach import FRR_SOURCE, REACH_SOURCE, GridReachController

COMPLEXITY = {
    "ddma.symbolic.growth_bound": Complexity(
        (
            _derived(
                "abstraction",
                "|Q| |P| (N + 1) simulations + |Q| |P| n_x linear programs (n_x variables, "
                "N (N + 1) / 2 constraints each)",
                "the source states no cost; one scenario program (13) per (cell, input), split "
                "by rows of Theta (docs/methods/ajeleye2023.md, Complexity); N = k^n_x samples "
                "per cell and input",
            ),
            _SYMBOLIC_STEPS[1],
        )
    ),
}


def _needs_flow(b):
    k = knowledge(b)
    if k.flow is None:
        return "needs Lipschitz bounds of the sampled flow (none known for this entry)"
    period = getattr(b.time, "period", None)
    if period is None or abs(float(period) - k.flow.tau) > 1e-12 * max(1.0, k.flow.tau):
        return "the flow bounds are for another sampling period"
    if not np.any(np.asarray(k.flow.w_bar, float) * k.flow.tau > 0):
        return (
            "needs a disturbance bound w_bar > 0 in some coordinate: with w_bar tau = 0 the "
            "pairs l = l' of program (13) are infeasible (ajeleye2023datadriven, Eq. (13); "
            "see ddma.methods.growth_bound.fit_growth_matrix)"
        )
    reason = _needs("grid")(b)
    if reason is not None:
        return reason
    # one Python-level step per (cell, input): n_x small linear programs and k^n_x + 1
    # simulations; keep the quick preset to minutes
    budget = default_budget(b.id)
    n_lp = budget.cells**b.n_x * int(budget.options.get("input_cells", budget.cells)) ** b.n_u
    n_lp *= b.n_x
    if n_lp > GROWTH_BOUND_MAX_LPS:
        return f"too many growth-bound linear programs for the quick budget ({n_lp:.1e})"
    return None


#: Most linear programs (cells x inputs x n_x) the growth-bound method accepts per run.
GROWTH_BOUND_MAX_LPS = 50_000


def _growth_bound_run(bias):
    def run(b, ctx):
        from .. import RectangularPartition
        from .growth_bound import LipschitzBounds, build_growth_bound_abstraction, safety_controller

        F = knowledge(b).flow
        Xs, Us = grid_domain(b), b.sets["U"]
        opts = ctx.budget.options
        cells = ctx.budget.cells
        Xp = RectangularPartition.uniform(Xs.lo, Xs.hi, np.full(b.n_x, cells))
        Up = RectangularPartition.uniform(
            Us.lo, Us.hi, np.full(b.n_u, int(opts.get("input_cells", cells)))
        )
        lo, hi = Up.cell_boxes(np.arange(Up.n_cells))
        inputs = (lo + hi) / 2  # abstract inputs: centres of the input grid
        L = LipschitzBounds(F.L_x, F.L_w, origin="given" if F.certified else "estimated")
        k = fit_subcells(ctx, Xp.n_cells * len(inputs), b.n_x, int(opts.get("subcells", 3)))
        abst = build_growth_bound_abstraction(
            b.simulate, Xp, inputs, F.w_bar, F.tau, L, k, bias=bias,
            rng=ctx.rng("growth-bound-samples"),
        )  # fmt: skip
        S = safe_box(b)
        ctrl = safety_controller(abst, S.lo, S.hi)
        n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1)
        metrics = {
            "n_samples": n_sim,
            "representation_size": int(ctrl.domain.sum()),
            "n_abstract_states": abst.n_states,
            "n_abstract_inputs": abst.n_inputs,
            "n_transitions": abst.n_transitions(),
        }
        notes = (
            f"{abst.n_samples} simulator queries per (cell, input) plus the cell centre; "
            f"Lipschitz bounds of the flow: {F.origin}",
        )
        if not abst.enabled.any():
            notes += (
                "every (cell, input) pair is disabled: the reach box of the growth bound "
                "leaves the state set (mean radius "
                + ", ".join(f"{r:.3g}" for r in abst.reach.reshape(-1, b.n_x).mean(axis=0))
                + ")",
            )
        res, lc_note = _lower_closure(b, CellSet(ctrl))
        if lc_note:
            lc_note = (
                "gridded on the data domain; successors that leave it disable their pair (no "
                "projection: the growth-bound abstraction has no projection box), and the "
                "certified set is the lower closure of the winning cells, by the order of "
                "the specification (new, unproven, R-0025)",
            )
        return Outcome(
            _summary(res.guarantee), res, metrics, "winning cells", lc_note + notes,
            record=grid_record(abst, b),
        )  # fmt: skip

    return run


for _name, _bias, _desc in (
    (
        "ddma.symbolic.growth_bound",
        "corrected",
        "data-driven growth bounds (Ajeleye et al. 2023) with ddma's corrected bias, "
        "feedback refinement abstraction, maximal safety controller",
    ),
    (
        "ddma.symbolic.growth_bound.paper_bias",
        "paper",
        "data-driven growth bounds (Ajeleye et al. 2023) with the bias of its Eq. (14), "
        "feedback refinement abstraction, maximal safety controller",
    ),
):
    register(
        _name,
        scope=Scope(time=("discrete",)),
        complexity=COMPLEXITY["ddma.symbolic.growth_bound"],
        task="invariant_set",
        applies=_needs_flow,
        sources=[Citation(AJELEYE, "Sec. III, Thm. 2, Alg. 1")],
        parameters={
            "bias": _bias,
            "subcells": "options, default 3 per axis (N = 3^n_x samples per cell and input)",
            "inputs": "centres of the input grid (options input_cells, else cells per axis)",
        },
        description=_desc,
        access="simulator",
        version="2",  # 2: ddma's small simplex instead of HiGHS (may pick another optimum)
    )(_growth_bound_run(_bias))


@register(
    "ddma.symbolic.growth_bound.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_reach("flow", "disturbance"),
    sources=[Citation(AJELEYE, "Sec. III, Thm. 2, Alg. 1"), FRR_SOURCE, REACH_SOURCE],
    parameters={
        "bias": "corrected",
        "subcells": f"options, default {SUBCELLS} per axis (N = k^n_x samples per cell and "
        "input, one uniform point per sub-cell)",
        "grid, inputs": "those of ddma.symbolic.flow_bound (cells_per_axis, grid, input_axes)",
        "workers": "options, default 1 (processes for the linear programs; 'auto': all cores)",
        "max_pairs": f"options, default {MAX_PAIRS['ajeleye']:,} (None: no limit)",
    },
    description="data-driven growth bounds (Ajeleye et al. 2023, ddma's corrected bias) on "
    "the reference's grid, reach-avoid fixed point",
    access="simulator",
    # 2: ddma's small simplex instead of HiGHS
    # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "|Q| |P| (N + 1) simulations + |Q| |P| n_x linear programs (n_x variables, "
                "N (N + 1) / 2 constraints each)",
                None,
                "derived (the source states no cost); N = k^n_x",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point",
                None,
                "derived for ddma.reach_avoid",
            ),
        )
    ),
)
def _ajeleye_reach(view, ctx):
    from .growth_bound import build_growth_bound_abstraction

    F = knowledge(view).flow
    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "ajeleye")
    k = int(opts.get("subcells", SUBCELLS))
    k = fit_subcells(ctx, Xp.n_cells * len(inputs), view.n_x, k)
    abst = build_growth_bound_abstraction(
        view.simulate, Xp, inputs, F.w_bar, F.tau, _lipschitz(view), k,
        rng=_samples_rng(ctx), domain=(X.lo, X.hi), workers=_workers(ctx),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
    n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1)
    notes = (
        f"{abst.n_samples} simulator queries per (cell, input) plus the cell centre; "
        + _radius_note(abst.reach, abst.enabled),
        f"Lipschitz bounds of the flow: {F.origin}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=grid_record(abst, view),
    )  # fmt: skip


# ----------------------------------------------------------------------------- Ajeleye, grid


@register(
    "ddma.symbolic.growth_bound.reach.optimised_grid",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_reach("flow", "disturbance"),
    sources=[
        Citation(AJELEYE, "Sec. III-D, Eq. (16), Thm. 3, Alg. 1"),
        Citation("weber2017optimized", "eqs. (2), (23)-(24), Thms. V.1, V.4"),
        FRR_SOURCE,
        REACH_SOURCE,
    ],
    parameters={
        "bias": "corrected",
        "subcells": f"options, default {SUBCELLS} per axis (as ddma.symbolic.growth_bound.reach)",
        "grid": "the shared grid's cell volume, aspect ratio from Eq. (16) with the matrices "
        "fitted on the shared grid; each width within options['shape_ratio_bound'] "
        "(default 2) of the shared width; whole counts by ddma.cell_shape.cells_for_widths",
        "shape_pairs": "options, default 64: (cell, input) pairs of the shared grid fitted for "
        "Eq. (16) (ddma's estimate of the sum over all pairs; None: all pairs, as the source)",
        "inputs, workers, max_pairs": "as ddma.symbolic.growth_bound.reach",
    },
    description="data-driven growth bounds (Ajeleye et al. 2023, ddma's corrected bias) on a "
    "grid with the shared grid's cell volume and the aspect ratio of the paper's grid "
    "optimisation (16), reach-avoid fixed point",
    access="simulator",
    # 2: ddma's small simplex instead of HiGHS
    # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="3",
    complexity=Complexity(
        (
            ComplexityStep(
                "grid optimisation",
                "m N simulations + m n_x linear programs (n_x variables, N (N + 1) / 2 "
                "constraints) for m fitted pairs, then O(m n_x^2) per solver iteration",
                None,
                "derived (the source states no cost); m = shape_pairs",
            ),
            ComplexityStep(
                "abstraction and synthesis",
                "|Q'| |P| (N + 1) simulations + |Q'| |P| n_x linear programs (n_x variables, "
                "N (N + 1) / 2 constraints each), then O(|Q'| |P| T) for T fixed-point rounds",
                None,
                "derived, as ddma.symbolic.growth_bound.reach; Q' = cells of the chosen grid",
            ),
        )
    ),
)
def _ajeleye_grid_reach(view, ctx):
    from .growth_bound import build_growth_bound_abstraction, optimise_grid

    F = knowledge(view).flow
    X = view.sets["X"]
    Xp, inputs, (cells0, centred) = reach_grid(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "ajeleye")
    k = int(opts.get("subcells", SUBCELLS))
    f = float(opts.get("shape_ratio_bound", 2.0))
    if not f >= 1:
        raise ValueError("shape_ratio_bound must be at least 1")
    m = opts.get("shape_pairs", 64)
    pairs = Xp.n_cells * len(inputs)
    n_fitted = pairs if m is None else min(int(m), pairs)
    # as if the reshaped grid had as many cells as the shared one
    k = fit_subcells(ctx, pairs, view.n_x, k, extra=lambda j: n_fitted * j**view.n_x)
    w0 = Xp.lattice()[1]  # the shared grid's cell widths (before clipping)
    rng = _samples_rng(ctx)
    choice = optimise_grid(
        view.simulate, Xp, inputs, F.w_bar, F.tau, _lipschitz(view), k, rng=rng,
        pairs=None if m is None else int(m), pair_rng=ctx.rng("growth-bound-grid-pairs"),
        lower=w0 / f, upper=w0 * f, box=(X.lo, X.hi),
    )  # fmt: skip
    cells = np.maximum(choice.cells + (1 if centred else 0), 2 if centred else 1)
    if float(np.prod(cells.astype(float))) > 5e6:
        raise NotApplicable("the reshaped grid has too many cells")
    Xg = reach_partition(X, cells, centred, is_clipped(Xp))
    _check_pairs(Xg, inputs, ctx, "ajeleye")
    n_fit = len(choice.theta) * k**view.n_x
    k = fit_subcells(ctx, Xg.n_cells * len(inputs), view.n_x, k)
    abst = build_growth_bound_abstraction(
        view.simulate, Xg, inputs, F.w_bar, F.tau, _lipschitz(view), k,
        rng=rng, domain=(X.lo, X.hi), workers=_workers(ctx),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
    n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1) + n_fit
    eta_g = Xg.lattice()[1]
    pred_g = choice.predicted(eta_g, n_pairs=Xg.n_cells * len(inputs))
    notes = (
        f"cells {cells.tolist()} instead of {np.asarray(cells0).tolist()}; widths "
        + ", ".join(f"{v:.3g}" for v in eta_g)
        + f"; Eq. (16) from {len(choice.theta)} fitted pairs; predicted transitions "
        f"{pred_g:.3g} (shared grid {choice.predicted(w0):.3g}); unique optimum "
        f"(Weber et al. Thm. V.1): {choice.shape.unique}; active width bounds "
        f"{choice.shape.active.tolist()}",
        _radius_note(abst.reach, abst.enabled),
        f"Lipschitz bounds of the flow: {F.origin}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=grid_record(abst, view),
    )  # fmt: skip
