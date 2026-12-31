"""Helpers shared by the recipes of the ``reach_avoid`` task (core change 7).

The grid and input points of the reference ``ddma.symbolic.flow_bound`` (budget options
``cells_per_axis``, ``grid``, ``input_axes``), the target and avoid cells of a grid
abstraction, the reach-avoid solve and its metrics, and the applicability checks of the
data-driven growth-bound methods, so that every reach-avoid method runs on the same grid and
the runs differ only in the method (a design of ddma for a fair head-to-head, no source).
"""

from __future__ import annotations

import numpy as np

from ..core import (
    Box,
    FiniteSet,
    UnionSet,
)
from . import NotApplicable
from ._knowledge import knowledge

#: options of the four methods (``Budget.options``), with their defaults
SUBCELLS = 3  # sub-cells per axis of the Ajeleye and bounded-derivative data (k^n per pair)


#: default most (cell, input) pairs per method (option ``max_pairs``; ``None``: no limit),
#: so that the quick preset stays fast; the full preset lifts the limit
MAX_PAIRS = {"ajeleye": 5_000, "kazemi": 50_000, "bounded_derivatives": 50_000, "pac": 50_000}


def _check_pairs(Xp, inputs, ctx, which):
    limit = ctx.budget.options.get("max_pairs", MAX_PAIRS[which])
    pairs = Xp.n_cells * len(inputs)
    if limit is not None and pairs > int(limit):
        raise NotApplicable(
            f"{pairs:,} (cell, input) pairs exceed this budget's limit for the method "
            f"({int(limit):,}; budget option max_pairs, None for no limit)"
        )


def fit_subcells(ctx, pairs: int, n_x: int, k: int, *, extra=None, limit=None) -> int:
    """Sub-cells per axis of a run that samples every (cell, input) pair at k^n_x points and at
    the cell centre: ``k``, or under a sample limit the largest smaller number whose
    ``pairs (k^n_x + 1)`` samples (plus ``extra(k)``) fit."""

    def cost(j):
        return pairs * (j**n_x + 1) + (0 if extra is None else extra(j))

    return ctx.fit_design(cost, range(int(k), 0, -1), limit=limit)


def _workers(ctx):
    import os

    w = ctx.budget.options.get("workers", 1)
    return (os.cpu_count() or 1) if w == "auto" else int(w)


def _setup(view, ctx):
    """Grid, input points and state set of a run (the reference's options)."""
    X = view.sets["X"]
    Xp, inputs, _ = reach_grid(view, ctx)
    return X, Xp, inputs


def _solve(view, abst):
    from ..synthesis.controllers import reach_avoid

    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    # an abstraction that is right for most states of a cell keeps no goal: its run reports what
    # holds for the model, and its own guarantee says for which share of the states it is right
    most = getattr(abst, "coverage", None) is not None
    return reach_avoid(abst, target, avoid, model_only=most)


def _metrics(abst, ctrl, n_samples):
    from ..core.finite_model.finite import as_finite

    return {
        "n_samples": int(n_samples),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        # the transitions synthesis read (exact rows or union of parts unless the hull was
        # chosen), not the index boxes around them
        "n_transitions": as_finite(abst).n_transitions(),
    }


def _radius_note(radius, enabled):
    r = np.asarray(radius).reshape(-1, radius.shape[-1])
    return (
        f"{100 * float(np.mean(enabled)):.1f} % of (cell, input) pairs enabled; mean successor "
        "radius " + ", ".join(f"{v:.3g}" for v in r.mean(axis=0))
    )


# ----------------------------------------------------------------------------- applicability


def _needs_reach(*what):
    def applies(view):
        try:
            import scipy  # noqa: F401
        except ImportError:
            return "needs SciPy (pip install ddma[lp])"
        if view.spec.kind != "reach_avoid" or "target" not in view.spec.sets:
            return "needs a reach-avoid specification with a target"
        if _avoid_boxes(view.spec.sets.get("avoid")) is None:
            return "needs an avoid set made of boxes"
        if not isinstance(view.spec.sets["target"], Box):
            return "needs a box target"
        k = knowledge(view)
        if "flow" in what:
            if k.flow is None:
                return "needs Lipschitz bounds of the sampled flow (none known for this entry)"
            period = getattr(view.time, "period", None)
            if period is None or abs(float(period) - k.flow.tau) > 1e-12 * max(1.0, k.flow.tau):
                return "the flow bounds are for another sampling period"
        if "disturbance" in what and (k.flow is None or not np.any(np.asarray(k.flow.w_bar) > 0)):
            # the scenario programs need w_bar tau > 0 (growth_bound.estimate_growth_rates)
            # or a disturbance input to set (scenario_growth)
            return "needs a disturbance on the vector field (none in this entry)"
        if "jacobian" in what and k.J_lo is None:
            return "needs Jacobian bounds (none known for this entry)"
        if "w" in what and k.w_lo is None:
            return "needs disturbance bounds (none known for this entry)"
        return None

    return applies


# ----------------------------------------------------------------------------- Ajeleye


def _lipschitz(view):
    from ..methods.growth_bound import LipschitzBounds

    F = knowledge(view).flow
    return LipschitzBounds(F.L_x, F.L_w, origin="given" if F.certified else "estimated")


def _samples_rng(ctx):
    return ctx.rng("growth-bound-samples")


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


def reach_partition(X, cells, centred=False, clip=False):
    """:func:`ddma.methods.symbolic.grid_partition` (the uniform state grid of the reach-avoid
    methods; ``clip``: a centred grid cut to ``X``)."""
    from ..methods.symbolic import grid_partition

    return grid_partition(X, cells, centred, clip)


#: values of the budget option ``grid``: aligned cells tiling X; cell centres on the faces
#: of X with the face cells cut to X (default for "centred" since final pass FP-5, F-63);
#: the same lattice not cut, sticking out of X by half a cell (a method's growth bound,
#: box images and data must then hold there too)
GRID_OPTIONS = ("aligned", "centred", "centred_unclipped")


def is_clipped(Xp) -> bool:
    """Whether a grid of :func:`reach_grid` is a centred grid cut to X
    (:class:`ddma.ClippedGrid`), so that recipes building their own grid clip it too."""
    from ..core.finite_model.rectangular import ClippedGrid

    return isinstance(Xp, ClippedGrid)


def reach_grid(view, ctx):
    """``(partition, inputs, (cells, centred))`` of a reach-avoid run from the budget options
    ``cells_per_axis`` (else budget cells), ``grid`` ("aligned" or "centred") and
    ``input_axes`` (else ``input_cells`` points per input axis, ends included; default 7; a
    finite input set is used as it is):
    the same grid and input points for every method of the task. ``grid="centred"`` gives a
    :class:`ddma.ClippedGrid` (the centred lattice cut to X: growth bounds, box images and data
    are taken on X only, final pass FP-5); ``"centred_unclipped"`` the lattice sticking out of X."""
    X, U = view.sets["X"], view.sets["U"]
    opts = ctx.budget.options
    cells = np.asarray(opts.get("cells_per_axis", [ctx.budget.cells] * view.n_x), int)
    finite = isinstance(U, FiniteSet)
    if finite:
        axes = [np.arange(len(U))]
    elif "input_axes" in opts:
        axes = [np.asarray(a, float) for a in opts["input_axes"]]
        if len(axes) != view.n_u:
            raise ValueError(f"input_axes needs {view.n_u} axes, got {len(axes)}")
        for j, a in enumerate(axes):
            if np.any(a < U.lo[j]) or np.any(a > U.hi[j]):
                raise ValueError(f"input_axes[{j}] leaves U")
    else:
        k = int(opts.get("input_cells", 7))
        axes = [np.linspace(U.lo[j], U.hi[j], k) for j in range(view.n_u)]
    grid = opts.get("grid", "aligned")
    if grid not in GRID_OPTIONS:
        raise ValueError(f"option grid must be one of {GRID_OPTIONS}, got {grid!r}")
    centred = grid != "aligned"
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
    if finite:
        inputs = np.asarray(U.points, float)
    else:
        inputs = np.array(np.meshgrid(*axes, indexing="ij")).reshape(view.n_u, -1).T
    return reach_partition(X, cells, centred, grid == "centred"), inputs, (cells, centred)


def _cells_meeting(abst, boxes):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    out = np.zeros(abst.n_states, bool)
    for B in boxes:
        out |= np.all((lo <= B.hi) & (hi >= B.lo), axis=1)
    return out


def _cells_inside(abst, B):
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    return np.all((lo >= B.lo) & (hi <= B.hi), axis=1)


# ----------------------------------------------------------------------------- lattice models


def lattice_reach(model, view):
    """Reach-avoid on a lattice model (Pola-Girard-Tabuada 2008, Pola-Tabuada 2009) through
    its ball relation (FP-7, F-61): target = abstract states whose ball lies in the target,
    avoid = states whose ball is not inside X or meets an avoid box
    (:func:`ddma.core.label_balls`), the reach-avoid fixed point on the model, and the
    controller that tracks a related abstract state (:func:`ddma.core.tracking_controller`,
    theory register R-0057, R-0058). Returns ``(abstract controller, tracking controller)``."""
    from ..core import UnionSet, label_balls, tracking_controller
    from ..synthesis.controllers import reach_avoid

    sets = {"t": view.spec.sets["target"], "x": view.sets["X"]}
    boxes = _avoid_boxes(view.spec.sets.get("avoid"))
    if boxes:
        sets["a"] = boxes[0] if len(boxes) == 1 else UnionSet(boxes)
    lab = label_balls(model.relation().witness, sets)
    avoid = ~lab.mask("x")
    if boxes:
        avoid |= ~lab.mask("!a")
    ctrl = reach_avoid(model, lab.mask("t"), avoid)
    return ctrl, tracking_controller(model, ctrl, sets=sets)


def lattice_reach_metrics(model, ctrl, n_inputs, n_transitions, eps, rate):
    """The metrics of a lattice reach-avoid run (as the safety runs report them)."""
    finite = ctrl.value[ctrl.domain]
    return {
        "n_samples": model.n_states * n_inputs,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": n_inputs,
        "n_transitions": int(n_transitions),
        "precision_eps": float(eps),
        "contraction_factor": float(rate),
    }, (int(finite.max()) if finite.size else 0)
