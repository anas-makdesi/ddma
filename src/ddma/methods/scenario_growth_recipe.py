"""Catalogue recipe of the scenario growth bounds of Kazemi et al. 2024
(:mod:`ddma.methods.scenario_growth`) on the shared reach-avoid grid."""

from __future__ import annotations

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import KAZEMI, CellSet, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import _check_pairs, _metrics, _needs_reach, _radius_note, _setup, _solve
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import (
    Citation,
)
from ..core.guarantee.builders import Scope
from .grid_reach import FRR_SOURCE, REACH_SOURCE, GridReachController

# ----------------------------------------------------------------------------- Kazemi


@register(
    "ddma.symbolic.scenario_growth.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_reach("flow", "disturbance"),
    sources=[Citation(KAZEMI, "Sec. IV, Thm. 3, Cor. 1, Alg. 1"), FRR_SOURCE, REACH_SOURCE],
    parameters={
        "kind": "corrected (row-sum cap 0: a constant bound, new, reviewed (R-0028))",
        "zeta": "options, default 0.01 (violation level, the source's epsilon)",
        "beta": "options, default 0.01 (failure probability of the whole abstraction)",
        "lipschitz": "L = L_x + L_w of the entry's flow bounds, in (x, w) jointly [elementary]",
        "grid, inputs": "those of ddma.symbolic.flow_bound",
    },
    description="scenario growth bounds (Kazemi et al. 2024, ddma's corrected variant) on "
    "the reference's grid, reach-avoid fixed point",
    access="simulator",
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="2",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P| N n_x): |Q| |P| (N + 1) simulations, N = ceil(ln(n_x |Q| |P| / "
                "beta) / -ln(1 - zeta)), and a maximum over the N samples per pair",
                None,
                "derived (the source states no cost); the corrected variant with cap 0 "
                "takes a maximum instead of a linear program",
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
def _kazemi_reach(view, ctx):
    from .scenario_growth import (
        FlowLipschitz,
        build_scenario_abstraction,
        pair_sample_size,
        pair_violation_level,
    )

    F = knowledge(view).flow
    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "kazemi")
    L = FlowLipschitz(F.L_x + F.L_w, origin="given", certified=bool(F.certified))
    zeta, beta = float(opts.get("zeta", 0.01)), float(opts.get("beta", 0.01))
    if ctx.samples_left is not None:
        pairs = Xp.n_cells * len(inputs)
        most = ctx.samples_left // pairs - 1  # one more per pair: the nominal successor
        if pair_sample_size(zeta, beta / pairs, view.n_x) > most:
            least = pairs * (pair_sample_size(1.0 - 1e-12, beta / pairs, view.n_x) + 1)
            if least > ctx.samples_left:  # no violation level below 1 for so few samples
                raise NotApplicable(f"sample limit: needs at least {least:,} samples")
            zeta = pair_violation_level(most, beta / pairs, view.n_x)
    abst = build_scenario_abstraction(
        view.simulate, Xp, inputs, F.w_bar, F.tau, L,
        zeta, beta,
        rng=ctx.rng("scenario-growth-samples"), domain=(X.lo, X.hi),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
    n_sim = abst.X.n_cells * abst.U.n_cells * (abst.n_samples + 1)
    notes = (
        f"N = {abst.n_samples} simulations per (cell, input) with the disturbance chosen by "
        f"the method, plus the nominal one; margin gamma = {abst.gamma:.3g}; overall "
        f"confidence 1 - beta, beta = {abst.beta:.3g}; " + _radius_note(abst.reach, abst.enabled),
        f"Lipschitz constant of the flow in (x, w): L_x + L_w from {F.origin}",
    )
    if ctx.samples_left is not None:
        notes += (f"violation level zeta = {abst.zeta:.3g}",)
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=grid_record(abst, view),
    )  # fmt: skip
