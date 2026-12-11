"""Reach-avoid methods of the comparison harness.

``ddma.symbolic.flow_bound`` (model track) is the reference method of the ``reach_avoid``
task: a feedback-refinement abstraction from the known sampled system and its flow bounds
(Reissig et al. 2017, Defs. VIII.2-VIII.3, Thm. VIII.4; growth bound: the entry's
componentwise one per input when known, else beta(r) = (L_x |r|_inf + L_w |w_bar|_inf) 1),
then the reach-avoid fixed point
(Tabuada 2009, Thm. 6.10, avoid cells removed) and the static refined controller (Reissig et
al. 2017, Thm. VI.3). It gives the model-based answer that the data-driven growth-bound
methods (Ajeleye et al. 2023, Kazemi et al. 2024) approximate from data.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..core import Box, Citation, Guarantee, SpecificationSatisfied, UnionSet
from . import _tasks  # noqa: F401  (the reach_avoid task must exist first)
from ._builtin import CellSet, _summary
from ._core import Complexity, ComplexityStep, NotApplicable, Outcome, register
from ._knowledge import knowledge
from ._records import grid_record

REISSIG = "reissig2017feedback"
TABUADA = "tabuada2009verification"
FRR_SOURCE = Citation(REISSIG, "Defs. VIII.2, VIII.3, Thm. VIII.4")
REFINE_SOURCE = Citation(REISSIG, "Thm. VI.3 (refined controller C o Q)")
REACH_SOURCE = Citation(TABUADA, "Thm. 6.10 (reachability; avoid states removed [elementary])")


class FlowBoundController:
    """Reach-avoid controller of a :class:`ddma.methods.symbolic.GridAbstraction` (wraps a
    :class:`ddma.Controller`)."""

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.abstraction = ctrl.abstraction
        self.domain = ctrl.domain
        self.allowed = ctrl.allowed
        self.value = ctrl.value

    def __call__(self, x):
        return self.ctrl(x)

    def inputs_at(self, x):
        """The wrapped controller's inputs at all rows of ``x``
        (:meth:`ddma.Controller.inputs_at`)."""
        batch = getattr(self.ctrl, "inputs_at", None)
        if batch is not None:
            return batch(x)
        from ._builtin import inputs_one_by_one

        return inputs_one_by_one(self.ctrl, x)

    @property
    def guarantee(self) -> Guarantee:
        """From every state of the domain the refined closed loop reaches the target cells
        (inside the target) without entering a cell that meets the avoid set: the
        reach-avoid fixed point solves the abstract game (Tabuada 2009, Thm. 6.10, avoid
        cells removed) and the refined controller C o Q solves the concrete problem
        (Reissig et al. 2017, Thm. VI.3) [elementary association of the specifications]."""
        return Guarantee(
            SpecificationSatisfied("reach_avoid"),
            sources=(REACH_SOURCE, REFINE_SOURCE),
            depends_on=(self.abstraction.guarantee,),
            note=(
                "static controller: the first allowed input point of the cell of x; target "
                "cells lie inside the target and avoid cells contain every cell meeting the "
                "avoid set, so the abstract specification is associated with the concrete "
                "one (Def. VI.2) [elementary]; the avoid set is met only at sampling instants"
            ),
        )


def _avoid_boxes(avoid):
    """The avoid set as a list of boxes (``None`` if it is not a box or union of boxes)."""
    if avoid is None:
        return []
    if isinstance(avoid, Box):
        return [avoid]
    if isinstance(avoid, UnionSet) and all(isinstance(m, Box) for m in avoid.members):
        return list(avoid.members)
    return None


def _needs_flow_and_boxes(view):
    if view.spec.kind != "reach_avoid" or "target" not in view.spec.sets:
        return "needs a reach-avoid specification with a target"
    F = knowledge(view).flow
    if F is None:
        return "needs flow bounds of the sampled system (none known for this entry)"
    if _avoid_boxes(view.spec.sets.get("avoid")) is None:
        return "needs an avoid set made of boxes"
    if not isinstance(view.spec.sets["target"], Box):
        return "needs a box target"
    d = view.system.disturbance if hasattr(view, "system") else None
    if d is not None and not isinstance(getattr(d, "support", None), Box):
        return "needs a box disturbance set"
    return None


def build_flow_bound_abstraction(
    step, X, inputs, flow, cells, w_center, growth_bound=None, centred=False, system=None
):
    """:func:`ddma.methods.symbolic.build_abstraction` with the growth bound of the harness's
    knowledge: ``growth_bound(r, u)`` (componentwise, per input; e.g. Thm. VIII.5 of
    [reissig2017feedback]) if given, else the scalar
    :func:`ddma.methods.symbolic.flow_bound_growth` of ``flow``. The cell centres' successors use
    the disturbance ``w_center``. The result has ``componentwise`` and ``flow`` set.
    ``system``: the concrete (sampled) system record, kept for ``as_abstraction``."""
    from ..core import Assumption
    from ..methods.symbolic import build_abstraction, flow_bound_growth

    if growth_bound is None:
        beta = flow_bound_growth(flow.L_x, flow.L_w, flow.w_bar)
        assumption = Assumption(
            name="flow_bounds",
            statement="|xi(x, u, w) - xi(x', u, w_c)|_inf <= L_x |x - x'|_inf + "
            "L_w |w_bar|_inf for the sampled flow xi and the centre w_c of W",
            parameters={"L_x": flow.L_x, "L_w": flow.L_w},
            certified=bool(flow.certified),
        )
        how = (
            "growth bound beta(r) = (L_x |r|_inf + L_w |w_bar|_inf) 1, input-independent; "
            "a growth bound in the sense of Def. VIII.2 when the flow bounds hold "
            "[elementary]"
        )
    else:
        beta = growth_bound
        make = getattr(growth_bound, "assumption", None)
        if callable(make):
            assumption = make()
            if flow is not None and not flow.certified:  # estimated knowledge: conditional
                assumption = dataclasses.replace(assumption, certified=False)
        else:
            assumption = Assumption(
                name="growth_bound",
                statement="the entry's componentwise growth bound beta(r, u) bounds "
                "|xi(x, u, w) - xi(c, u, w_c)| for |x - c| <= r and w in W (Def. VIII.2)",
                certified=bool(flow.certified) if flow is not None else False,
            )
        how = "componentwise growth bound per input point (from the entry's knowledge)"
    abst = build_abstraction(
        step,
        X,
        inputs,
        cells,
        beta,
        w_center=w_center,
        centred=centred,
        assumption=assumption,
        how=how,
        system=system,
        method_name="ddma.symbolic.flow_bound" if growth_bound is None else "ddma.symbolic",
    )
    if growth_bound is not None:  # record the radii the componentwise bound gave
        params = dict(abst.assumption.parameters)
        params["max_radius"] = [float(v) for v in abst.radius.max(axis=0)]
        abst.assumption = dataclasses.replace(abst.assumption, parameters=params)
    abst.componentwise = growth_bound is not None
    abst.flow = flow
    return abst


def reach_partition(X, cells, centred=False):
    """:func:`ddma.methods.symbolic.grid_partition` (the uniform state grid of the reach-avoid
    methods)."""
    from ..methods.symbolic import grid_partition

    return grid_partition(X, cells, centred)


def reach_grid(view, ctx):
    """``(partition, inputs, (cells, centred))`` of a reach-avoid run from the budget options
    ``cells_per_axis`` (else budget cells), ``grid`` ("aligned" or "centred") and
    ``input_axes`` (else ``input_cells`` points per input axis, ends included; default 7):
    the same grid and input points for every method of the task."""
    X, U = view.sets["X"], view.sets["U"]
    opts = ctx.budget.options
    cells = np.asarray(opts.get("cells_per_axis", [ctx.budget.cells] * view.n_x), int)
    if "input_axes" in opts:
        axes = [np.asarray(a, float) for a in opts["input_axes"]]
        if len(axes) != view.n_u:
            raise ValueError(f"input_axes needs {view.n_u} axes, got {len(axes)}")
        for j, a in enumerate(axes):
            if np.any(a < U.lo[j]) or np.any(a > U.hi[j]):
                raise ValueError(f"input_axes[{j}] leaves U")
    else:
        k = int(opts.get("input_cells", 7))
        axes = [np.linspace(U.lo[j], U.hi[j], k) for j in range(view.n_u)]
    centred = opts.get("grid", "aligned") == "centred"
    if cells.shape != (view.n_x,) or np.any(cells < (2 if centred else 1)):
        raise ValueError(
            f"cells must give {view.n_x} counts, each at least {2 if centred else 1}, got "
            f"{cells.tolist()}"
        )
    n_inputs = float(np.prod([len(a) for a in axes]))
    if n_inputs > 1e6 or float(np.prod(cells.astype(float))) > 5e6:
        raise NotApplicable(
            "state grid or input points too many for a symbolic abstraction "
            f"({float(np.prod(cells.astype(float))):.3g} cells, {n_inputs:.3g} input points)"
        )
    inputs = np.array(np.meshgrid(*axes, indexing="ij")).reshape(view.n_u, -1).T
    return reach_partition(X, cells, centred), inputs, (cells, centred)


def _cells_meeting(abst, boxes):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    out = np.zeros(abst.n_states, bool)
    for B in boxes:
        out |= np.all((lo <= B.hi) & (hi >= B.lo), axis=1)
    return out


def _cells_inside(abst, B):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    return np.all((lo >= B.lo) & (hi <= B.hi), axis=1)


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| n_x^3 + |Q| |P| n_x) plus |Q| |P| simulations",
            None,
            "one matrix exponential per input point (growth bound of Thm. VIII.5), one "
            "successor of the cell centre per (cell, input) and its index box; derived "
            "(the source states run times only; docs/methods/reissig2017.md)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
            None,
            "derived for ddma.reach_avoid; T is at most the number of cells",
        ),
    )
)


@register(
    "ddma.symbolic.flow_bound",
    task="reach_avoid",
    applies=_needs_flow_and_boxes,
    sources=[FRR_SOURCE, REACH_SOURCE, REFINE_SOURCE],
    parameters={
        "cells": "per axis: options['cells_per_axis'] if given, else budget cells",
        "inputs": "product of options['input_axes'] (points per input axis) if given, else "
        "options['input_cells'] (default 7) points per input axis, ends included",
        "grid": "options['grid']: 'aligned' (default, cells tile X) or 'centred' (cell "
        "centres on both ends of each axis, as Reissig et al. 2017, Sec. IX-A)",
    },
    description="Reissig, Weber, Rungger 2017 on the model track (ddma.methods.symbolic): grid "
    "abstraction from the true sampled system and a growth bound (Thm. VIII.5 or another "
    "componentwise one if known, else from flow bounds), reach-avoid fixed point",
    access="model",
    complexity=COMPLEXITY,
    # 2: growth bound from ddma.methods.symbolic (Thm. VIII.5 widened by 1e-9; PR 67)
    version="2",
)
def _flow_bound_reach(view, ctx):
    from ..synthesis.controllers import reach_avoid

    F = knowledge(view).flow
    X = view.sets["X"]
    _, inputs, (cells, centred) = reach_grid(view, ctx)
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_center = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    G = knowledge(view).growth_bound
    # the step function, not the record: the abstraction is stored (pickled) with the run,
    # and the record's concrete side is given when the record is built (grid_record)
    abst = build_flow_bound_abstraction(view.system.step, X, inputs, F, cells, w_center, G, centred)
    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    ctrl = FlowBoundController(reach_avoid(abst, target, avoid))
    metrics = {
        "n_samples": abst.n_states * abst.n_inputs,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    if G is None:
        how = (
            f"growth radius {abst.radius[0, 0]:.3g} in every coordinate (L_x = {F.L_x:.4g}, "
            f"L_w = {F.L_w:.4g})"
        )
    else:
        how = "componentwise growth bound per input, radii up to " + ", ".join(
            f"{r:.3g}" for r in abst.radius.max(axis=0)
        )
    notes = (f"{how}; flow bounds: {F.origin}",)
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip
