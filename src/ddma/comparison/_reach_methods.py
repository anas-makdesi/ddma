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

import numpy as np

from ..core import (
    Box,
    Citation,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
    UnionSet,
)
from . import _tasks  # noqa: F401  (the reach_avoid task must exist first)
from ._builtin import CellSet, _summary
from ._core import Complexity, ComplexityStep, Outcome, register
from ._knowledge import knowledge

REISSIG = "reissig2017feedback"
TABUADA = "tabuada2009verification"
FRR_SOURCE = Citation(REISSIG, "Defs. VIII.2, VIII.3, Thm. VIII.4")
GROWTH_SOURCE = Citation(REISSIG, "Thm. VIII.5 (componentwise growth bound)")
REFINE_SOURCE = Citation(REISSIG, "Thm. VI.3 (refined controller C o Q)")
REACH_SOURCE = Citation(TABUADA, "Thm. 6.10 (reachability; avoid states removed [elementary])")


class FlowBoundAbstraction:
    """Grid abstraction of a sampled system with a growth bound (componentwise per input,
    or input-independent from flow bounds).

    The fields are those :func:`ddma.reach_avoid` and :class:`ddma.Controller` read: ``X``
    (uniform state partition), ``U`` (input points), and per (cell, input) ``enabled``,
    ``first``, ``last`` (the index box of the successor cells, closed: cells that only touch
    the reach box count, Reissig et al. 2017, eq. (24)). A pair whose reach box leaves X is
    disabled (the overflow symbols of Def. VIII.3 (iv)).
    """

    lazy = False

    def __init__(self, X, U, enabled, first, last, radius, flow, relation, componentwise):
        self.X, self.U = X, U
        self.enabled, self.first, self.last = enabled, first, last
        self.radius, self.flow = radius, flow
        self.componentwise = componentwise
        self._relation = relation

    @property
    def n_states(self) -> int:
        """Number of state cells."""
        return self.X.n_cells

    @property
    def n_inputs(self) -> int:
        """Number of abstract inputs."""
        return self.U.n_cells

    def n_transitions(self) -> int:
        """Transitions of the enabled pairs."""
        k = np.prod(self.last.astype(np.int64) - self.first + 1, axis=-1)
        return int(k[self.enabled].sum())

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the sampled system to the abstraction, given the flow
        bounds (an assumption: certified or estimated, see ``flow.origin``)."""
        from ..core import Assumption

        if self.componentwise:
            assumption = Assumption(
                name="growth_bound",
                statement="the entry's componentwise growth bound beta(r, u) bounds "
                "|xi(x, u, w) - xi(c, u, w_c)| for |x - c| <= r and w in W (Def. VIII.2)",
                parameters={"max_radius": [float(v) for v in self.radius.max(axis=0)]},
                certified=bool(self.flow.certified),
            )
            how = (
                "componentwise growth bound per input point (from the entry's knowledge, "
                "Thm. VIII.5)"
            )
        else:
            assumption = Assumption(
                name="flow_bounds",
                statement="|xi(x, u, w) - xi(x', u, w_c)|_inf <= L_x |x - x'|_inf + "
                "L_w |w_bar|_inf for the sampled flow xi and the centre w_c of W",
                parameters={"L_x": self.flow.L_x, "L_w": self.flow.L_w},
                certified=bool(self.flow.certified),
            )
            how = (
                "growth bound beta(r) = (L_x |r|_inf + L_w |w_bar|_inf) 1, input-independent; "
                "a growth bound in the sense of Def. VIII.2 when the flow bounds hold "
                "[elementary]"
            )
        sources = (FRR_SOURCE, GROWTH_SOURCE) if self.componentwise else (FRR_SOURCE,)
        return Guarantee(
            RelationHolds(self._relation),
            (assumption,),
            sources=sources,
            note=(
                f"{how}. Each state is related to the one cell that locates it, a sub-relation "
                "of 'x in the closed cell', which is still a feedback refinement "
                "[elementary]; states outside the grid map to an implicit overflow symbol "
                "with no enabled input (Def. VIII.3 (iv)). The growth bound must hold for the "
                "sampled system the cell centres' successors come from (the harness's "
                "sampler; exact for the vehicle maze entries)"
            ),
        )


class FlowBoundController:
    """Reach-avoid controller of a :class:`FlowBoundAbstraction` (wraps a
    :class:`ddma.Controller`)."""

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.abstraction = ctrl.abstraction
        self.domain = ctrl.domain
        self.allowed = ctrl.allowed
        self.value = ctrl.value

    def __call__(self, x):
        return self.ctrl(x)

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
    step, X, inputs, flow, cells, w_center, growth_bound=None, centred=False
):
    """The abstraction of :class:`FlowBoundAbstraction` on a uniform grid of ``cells`` per
    axis of the box ``X``, for the input points ``inputs`` (p, m). ``step(x, u, w)`` is the
    sampled system; the cell centres' successors use the disturbance ``w_center``.

    The successor box of a cell is its centre's successor plus or minus a radius: with
    ``growth_bound(r, u)`` (componentwise, per input; Def. VIII.2 of [reissig2017feedback])
    the vector ``growth_bound(half widths, u_p)``, else the scalar
    ``L_x max(half widths) + L_w max(w_bar)`` of ``flow`` in every coordinate. ``radius``
    of the result is (p, n).

    With ``centred`` the cell centres include both ends of every axis of ``X`` (``cells``
    centres per axis, spacing ``(hi - lo) / (cells - 1)``), so the grid box sticks out of
    ``X`` by half a cell, as the grid of Reissig et al. 2017, Sec. IX-A; a pair is enabled
    only when its reach box lies in ``X``."""
    from .. import FinitePointPartition
    from ..core.relations import CellInputs, CellMembership, Relation

    cells = np.asarray(cells, int)
    if cells.shape != (X.dim,) or np.any(cells < (2 if centred else 1)):
        raise ValueError(
            f"cells must give {X.dim} counts, each at least {2 if centred else 1}, got "
            f"{cells.tolist()}"
        )
    Xp = reach_partition(X, cells, centred)
    lo_g = np.array([e[0] for e in Xp.edges])
    Up = FinitePointPartition(np.asarray(inputs, float))
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    centres = (lo + hi) / 2
    widths = hi[0] - lo[0]
    n_q, n_p, n = Xp.n_cells, Up.n_cells, X.dim
    if growth_bound is None:
        scalar = flow.L_x * float(np.max(widths / 2)) * (1 + 1e-9) + flow.L_w * float(
            np.max(flow.w_bar)
        )
        radius = np.full((n_p, n), scalar)
    else:
        # half widths widened by a rounding margin: cell lookup may place x a few ulp out
        r = widths / 2 * (1 + 1e-9)
        radius = np.array([growth_bound(r, Up.points[p]) for p in range(n_p)], float)
    enabled = np.zeros((n_q, n_p), bool)
    first = np.zeros((n_q, n_p, n), np.int32)
    last = np.zeros((n_q, n_p, n), np.int32)
    shape = np.asarray(Xp.shape)
    for p in range(n_p):
        u = np.broadcast_to(Up.points[p], (n_q, Up.points.shape[1]))
        w = np.broadcast_to(w_center, (n_q, len(w_center)))
        c = np.asarray(step(centres, u, w), float)
        blo, bhi = c - radius[p], c + radius[p]
        inside = np.all(blo >= X.lo, axis=1) & np.all(bhi <= X.hi, axis=1)
        enabled[:, p] = inside
        tol = 1e-9 * widths
        f = np.ceil((blo - lo_g - tol) / widths - 1).astype(np.intp)
        g = np.floor((bhi - lo_g + tol) / widths).astype(np.intp)
        first[:, p] = np.clip(f, 0, shape - 1)
        last[:, p] = np.clip(g, 0, shape - 1)
    relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=CellMembership(Xp),
        interface=CellInputs(Up),
    )
    return FlowBoundAbstraction(
        Xp, Up, enabled, first, last, radius, flow, relation, growth_bound is not None
    )


def reach_partition(X, cells, centred=False):
    """The uniform state grid of the reach-avoid methods: ``cells`` per axis on the box
    ``X``, or with ``centred`` cell centres on both ends of every axis (the grid box sticks
    out of ``X`` by half a cell, as Reissig et al. 2017, Sec. IX-A)."""
    from .. import RectangularPartition

    cells = np.asarray(cells, int)
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if centred:
        half = (hi - lo) / (cells - 1) / 2
        lo, hi = lo - half, hi + half
    return RectangularPartition.uniform(lo, hi, cells)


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
    inputs = np.array(np.meshgrid(*axes, indexing="ij")).reshape(view.n_u, -1).T
    centred = opts.get("grid", "aligned") == "centred"
    if cells.shape != (view.n_x,) or np.any(cells < (2 if centred else 1)):
        raise ValueError(
            f"cells must give {view.n_x} counts, each at least {2 if centred else 1}, got "
            f"{cells.tolist()}"
        )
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
            "O(|Q| |P| n_x) plus |Q| |P| simulations",
            None,
            "one successor of the cell centre per (cell, input) and its index box; derived "
            "(the source states no cost)",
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
    description="reference on the model track: grid abstraction from the true sampled system "
    "and a growth bound (componentwise if known, else from flow bounds), reach-avoid fixed "
    "point",
    access="model",
    complexity=COMPLEXITY,
)
def _flow_bound_reach(view, ctx):
    from ..synthesis import reach_avoid

    F = knowledge(view).flow
    X = view.sets["X"]
    _, inputs, (cells, centred) = reach_grid(view, ctx)
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_center = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    G = knowledge(view).growth_bound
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
    return Outcome(_summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes)
