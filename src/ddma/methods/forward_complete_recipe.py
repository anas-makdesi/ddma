"""Symbolic models of incrementally forward complete systems (Zamani, Pola, Mazo and Tabuada
2012) in the reach-avoid task (model track).

``ddma.forward_complete.reach``: the finite symbolic model :math:`S_{\\mathsf qD}(\\Sigma)` of
`zamani2012symbolic` on the shared grid of the task (lattice = the cell centres, per-axis
quantisation :math:`\\eta_i = \\varepsilon_i = \\theta_i` = the cell widths, the smallest values
Thm. 4.1 allows), the same input points as the reference ``ddma.symbolic.flow_bound``, the
reach-avoid fixed point and the static controller "input of the cell of x". The bound
:math:`\\beta` is the entry's componentwise growth bound when known (Remark 4.3: a box
over-approximation of the post of the :math:`\\theta`-box), else its flow bound
:math:`L_x \\max_i \\theta_i`; an additive disturbance enters as a radius
:math:`d` (the growth bound at radius 0, or :math:`L_w |\\bar w|_\\infty`). Per-axis
quantisation, the translated lattice, the disturbance term and the static controller are
ddma's [elementary] steps (R-0045 page), so the guarantee is ``new_unproven``.

The run differs from the reference only in the transition rule: the reference intersects the
growth box of the half-width with the cells (feedback refinement), this one makes a
successor of every centre within :math:`\\beta(\\theta, \\tau) + \\eta` of the centre
successor, with :math:`\\theta \\ge \\eta`, so its fans are wider: the price of the
approximate relation of the source (a ddma comparison design, no source).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import _metrics, _needs_flow_and_boxes, _solve, is_clipped, reach_grid
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .grid_reach import REACH_SOURCE, REFINE_SOURCE, GridReachController

ZPMT = "zamani2012symbolic"


def _model(view, ctx):
    """The symbolic model of a run (shared grid of the task)."""
    from ..core import Box
    from .forward_complete import build_symbolic_model

    Xp, inputs, _ = reach_grid(view, ctx)
    k = knowledge(view)
    F, G = k.flow, k.growth_bound
    # the lattice of the shared grid (a clipped centred grid: before clipping)
    lat = Xp.lattice_edges if is_clipped(Xp) else Xp.edges
    g_lo, g_hi = np.array([e[0] for e in lat]), np.array([e[-1] for e in lat])
    widths = (g_hi - g_lo) / np.asarray(Xp.shape)
    first_c = g_lo + widths / 2
    last_c = g_hi - widths / 2
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_c = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2

    def step(X, u):
        U = np.broadcast_to(u, (len(X), len(u)))
        return np.asarray(view.system.step(X, U, np.broadcast_to(w_c, (len(X), w_c.size))))

    if G is not None:
        d = np.max([np.asarray(G(np.zeros(view.n_x), u), float) for u in inputs], axis=0)

        def beta(r, t, u):
            r = np.broadcast_to(np.asarray(r, float), (view.n_x,))
            return np.maximum(np.asarray(G(r, u), float) - d, 0.0)

        make = getattr(G, "assumption", None)
        certified = bool(F.certified) and (bool(make().certified) if callable(make) else False)

        how = "componentwise growth bound of the entry (Remark 4.3)"
    else:
        w_inf = float(np.max(np.abs(F.w_bar))) if np.size(F.w_bar) else 0.0
        d = np.full(view.n_x, F.L_w * w_inf)
        certified = bool(F.certified)

        def beta(r, t, u):
            return np.full(view.n_x, F.L_x * float(np.max(r)))

        how = "flow bound L_x max(theta)"
    model = build_symbolic_model(
        step,
        Box(first_c, last_c),
        inputs,
        beta,
        eta=widths,
        tau=float(F.tau),
        lattice_origin=first_c,
        disturbance_radius=d,
        flow_certified=True,
        beta_certified=certified,
        clip_to=view.sets["X"] if is_clipped(Xp) else None,
    )
    return model, how, d


def _applies(view):
    why = _needs_flow_and_boxes(view)
    if why:
        return why
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return None


@register(
    "ddma.forward_complete.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies,
    sources=[
        Citation(ZPMT, "Def. 2.2, (4.1), Thm. 4.1, Remark 4.3, Sec. 4"),
        REACH_SOURCE,
        REFINE_SOURCE,
    ],
    parameters={
        "grid": "the task's shared grid (options cells_per_axis / grid, as "
        "ddma.symbolic.flow_bound); lattice = cell centres",
        "quantisation": "eta_i = eps_i = theta_i = cell width per axis (smallest allowed)",
        "beta": "entry's componentwise growth bound if known, else L_x max(theta); "
        "disturbance as an extra radius",
        "inputs": "the task's input points (options input_axes / input_cells)",
    },
    description="Zamani-Pola-Mazo-Tabuada 2012: lattice symbolic model of an incrementally "
    "forward complete system (no stability needed), transitions to every lattice point within "
    "beta(theta, tau) + eta of the centre successor, reach-avoid fixed point, static "
    "controller of the cell of x",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P|) flow evaluations plus |P| bound evaluations",
                None,
                "derived: one centre successor per (lattice point, input), its index box",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point",
                None,
                "derived for ddma.reach_avoid",
            ),
        )
    ),
    # 2: a centred grid's face cells are cut to X (final pass FP-5, F-63)
    version="2",
)
def _forward_complete_reach(view, ctx):
    model, how, d = _model(view, ctx)
    reach = _solve(view, model)
    ctrl = GridReachController(reach, model.cell_guarantee(), time=view.time)
    metrics = _metrics(model, ctrl, model.n_states * model.n_inputs)
    r = model.radius
    notes = (
        f"{how}; transition radius (beta + d + eta) up to "
        + ", ".join(f"{v:.3g}" for v in r.max(axis=0))
        + f"; {100 * float(np.mean(model.enabled)):.1f} % of pairs enabled",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), metrics, "winning cells", notes,
        record=grid_record(model, view),
    )  # fmt: skip
