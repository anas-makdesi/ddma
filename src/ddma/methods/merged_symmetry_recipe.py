"""Merged symmetric cells and guided synthesis (Sibai, Huriot, Martin, Arcak 2024) in the
comparison harness.

``ddma.merged_symmetry.reach`` (model track, task ``reach_avoid``, the bicycle entries): the
grid abstraction whose successor boxes are transported by rigid motions of the plane from one
representative start per input (:class:`ddma.core.SymmetricOracle`; base oracle: continuous-
time mixed monotonicity with local Jacobian bounds, as
``ddma.interval_reachability.ct_mixed_monotone.local.reach``), then
:func:`ddma.methods.merged_symmetry.guided_reach_avoid` with every input allowed. The winning
set is that of the transported grid abstraction; what the method adds is that the synthesis
examines fewer pairs (in the notes).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import CellSet, _summary
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .grid_reach import FRR_SOURCE, REACH_SOURCE, REFINE_SOURCE
from .interval_reachability_recipe import (
    _CT_PARAMETERS,
    BOOK,
    MAX_PAIRS,
    _ct_local_applies,
    _lipschitz,
    _local_bounds_maker,
    _vector_field,
)
from .merged_symmetry import MERGED_SOURCE

COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P|) reachability calls, then O(|Q| |P| n_x) transports",
            None,
            "derived: one representative start for rigid motions with any heading (Cor. 1)",
        ),
        ComplexityStep(
            "merged states",
            "O(|Q| |P| log |P|)",
            None,
            "derived for ddma.methods.merged_symmetry (inputs sorted by distance per cell)",
        ),
        ComplexityStep(
            "guided synthesis",
            "O(|Q| |P| T) pairs in the worst case (T rounds), as without guidance",
            None,
            "[sibai2024symmetry], end of Sec. 4: the same fixed point in another order",
        ),
    )
)


@register(
    "ddma.merged_symmetry.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_ct_local_applies,
    sources=[
        MERGED_SOURCE,
        Citation(BOOK, "Assumption 4.1, Prop. 4.1, Sec. 10.2"),
        FRR_SOURCE,
        REACH_SOURCE,
        REFINE_SOURCE,
    ],
    parameters={
        **_CT_PARAMETERS,
        "order": "inputs by score within the merged state, then by distance of the successor "
        "box to the relative target; every input is tried before a cell is given up",
    },
    description="Sibai, Huriot, Martin and Arcak 2024 on the model track: successor boxes "
    "transported by rigid motions of the plane from one start per input, cells merged by "
    "their best input in the vehicle's frame, and the reach-avoid fixed point on the grid "
    "guided by the merged states (ddma.methods.merged_symmetry)",
    access="model",
    complexity=COMPLEXITY,
    version="2",
)
def _merged_symmetry_reach(view, ctx):
    from ..catalogue._reach import (
        _avoid_boxes,
        _cells_inside,
        _cells_meeting,
        is_clipped,
        reach_grid,
    )
    from ..core.bound.oracles import build_oracle_abstraction
    from ..core.system.symmetry import PlanarRigidSymmetry, SymmetricOracle
    from .grid_reach import FlowBoundController
    from .interval_reachability import MixedMonotoneReachability
    from .merged_symmetry import guided_reach_avoid, merge_symmetric_cells

    Xp, inputs, (_, centred) = reach_grid(view, ctx)
    limit = ctx.budget.options.get("max_pairs", MAX_PAIRS)
    if limit is not None and Xp.n_cells * len(inputs) > int(limit):
        raise NotApplicable(
            f"{Xp.n_cells * len(inputs):,} (cell, input) pairs exceed this budget's limit for "
            f"the method ({int(limit):,}; budget option max_pairs, None for no limit)"
        )
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_lo = np.zeros(3) if W is None else np.asarray(W.lo, float)
    w_hi = np.zeros(3) if W is None else np.asarray(W.hi, float)
    # every turn of the disturbance's plane part lies in the square around its largest
    # length [elementary]
    r = np.hypot(*np.maximum(np.abs(w_lo[:2]), np.abs(w_hi[:2]))) * (1 + 1e-12)
    base_w = (np.array([-r, -r, w_lo[2]]), np.array([r, r, w_hi[2]]))
    tau = float(view.time.period)
    bounds = _local_bounds_maker(view)(_lipschitz(view), *base_w, tau)
    base = MixedMonotoneReachability(
        _vector_field(view), bounds, base_w, n_w=3, continuous=True, tau=tau
    )
    oracle = SymmetricOracle(
        base,
        PlanarRigidSymmetry(3, rotate_disturbance=True),
        disturbance=(w_lo, w_hi),
        base_disturbance=base_w,
    )
    abst = build_oracle_abstraction(
        oracle, view.sets["X"], inputs, Xp,
        cells_may_leave_X=bool(centred) and not is_clipped(Xp),
    )  # fmt: skip
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    T = view.spec.sets["target"]
    target = _cells_inside(abst, T) & ~avoid
    merged = merge_symmetric_cells(oracle, abst, target, avoid, (T.lo, T.hi), inputs=inputs)
    res = guided_reach_avoid(abst, target, avoid, merged=merged)
    ctrl = FlowBoundController(res.controller, time=view.time)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"{oracle.n_computed} reachability computations for {abst.n_states:,} cells; "
        f"{merged.n_merged} merged states; {res.pairs_examined:,} pairs examined in "
        f"{res.rounds} rounds; continuous-time mixed monotonicity, integration error not "
        "bounded (uncertified, as in TIRA); the symmetry is declared, not certified",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
