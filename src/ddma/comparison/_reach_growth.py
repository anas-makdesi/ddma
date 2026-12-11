"""Data-driven growth-bound methods on the ``reach_avoid`` task, on one shared grid.

Four methods build a grid abstraction of a sampled system from data and solve the
reach-avoid game on it, exactly as the model-based reference ``ddma.symbolic.flow_bound``
of :mod:`._reach_methods` does from the true system:

- ``ddma.symbolic.growth_bound.reach``: data-driven growth bounds of Ajeleye et al. 2023
  (ddma's corrected bias, the default of
  :func:`ddma.methods.growth_bound.build_growth_bound_abstraction`);
- ``ddma.symbolic.scenario_growth.reach``: scenario growth bounds of Kazemi et al. 2024
  (ddma's corrected variant, :func:`ddma.methods.scenario_growth.build_scenario_abstraction`);
- ``ddma.symbolic.bounded_derivatives.reach``: the bounded-derivative model (TAC 2024,
  Sec. III-C; thesis Ch. 3, approach 4 "growth") with the entry's known Jacobian bounds,
  learned from **the same data** as the Ajeleye run (same sub-cell points, same simulator
  draws, :func:`ddma.methods.growth_bound.growth_bound_samples`);
- ``ddma.symbolic.bounded_derivatives.estimated.reach``: as the previous one, with the
  Jacobian and disturbance bounds estimated (TAC 2024, Sec. IV) from the entry's i.i.d.
  data set (``ctx.data()``), which is independent of the grid data the model is learned from.

All four use the grid and the input points of the reference (budget options
``cells_per_axis``, ``grid``, ``input_axes``), so the runs differ only in the method. The
successor boxes, cell conventions and the enabled rule (a pair is enabled when its successor
box lies in X) follow each method's own builder; the target and avoid cells are those of
the reference. A design of ddma for a fair head-to-head (new, no source).
"""

from __future__ import annotations

import numpy as np

from ..core import (
    INDEPENDENT_DRAWS,
    Box,
    Citation,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
)
from ._builtin import CellSet, _summary
from ._core import Complexity, ComplexityStep, NotApplicable, Outcome, register
from ._knowledge import knowledge
from ._reach_methods import (
    FRR_SOURCE,
    REACH_SOURCE,
    REFINE_SOURCE,
    _avoid_boxes,
    _cells_inside,
    _cells_meeting,
    reach_grid,
    reach_partition,
)

AJELEYE = "ajeleye2023datadriven"
KAZEMI = "kazemi2024datadriven"
TAC = "makdesi2024datadriven"
THESIS = "makdesi2023thesis"

#: options of the four methods (``Budget.options``), with their defaults
SUBCELLS = 3  # sub-cells per axis of the Ajeleye and bounded-derivative data (k^n per pair)
#: default most (cell, input) pairs per method (option ``max_pairs``; ``None``: no limit),
#: so that the quick preset stays fast; the full preset lifts the limit
MAX_PAIRS = {"ajeleye": 5_000, "kazemi": 50_000, "bounded_derivatives": 50_000}


def _check_pairs(Xp, inputs, ctx, which):
    limit = ctx.budget.options.get("max_pairs", MAX_PAIRS[which])
    pairs = Xp.n_cells * len(inputs)
    if limit is not None and pairs > int(limit):
        raise NotApplicable(
            f"{pairs:,} (cell, input) pairs exceed this budget's limit for the method "
            f"({int(limit):,}; budget option max_pairs, None for no limit)"
        )


def _workers(ctx):
    import os

    w = ctx.budget.options.get("workers", 1)
    return (os.cpu_count() or 1) if w == "auto" else int(w)


class GridReachController:
    """Reach-avoid controller of a grid abstraction (wraps a :class:`ddma.Controller`); its
    guarantee depends on the abstraction's."""

    def __init__(self, ctrl, abstraction_guarantee):
        self.ctrl = ctrl
        self.abstraction = ctrl.abstraction
        self.domain = ctrl.domain
        self.allowed = ctrl.allowed
        self.value = ctrl.value
        self._abst_guarantee = abstraction_guarantee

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
        without entering a cell that meets the avoid set, if the abstraction's guarantee
        holds (Tabuada 2009, Thm. 6.10; Reissig et al. 2017, Thm. VI.3)."""
        return Guarantee(
            SpecificationSatisfied("reach_avoid"),
            sources=(REACH_SOURCE, REFINE_SOURCE),
            depends_on=(self._abst_guarantee,),
            note=(
                "static controller: the first allowed input point of the cell of x; target "
                "cells lie inside the target and avoid cells contain every cell meeting the "
                "avoid set [elementary]; the avoid set is met only at sampling instants"
            ),
        )


class ModelGridAbstraction:
    """Grid abstraction whose successor boxes come from a data-driven model: the box of
    pair (cell q, input u_p) is the model's bound on x+ over the cell and the input point
    (thin input cell), its index box the closed cells it meets (Reissig et al. 2017,
    eq. (24)). A pair whose box leaves the state set is disabled."""

    lazy = False

    def __init__(self, X, U, enabled, first, last, model, relation):
        self.X, self.U = X, U
        self.enabled, self.first, self.last = enabled, first, last
        self.model = model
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

    #: state set (a pair is enabled when its box lies in it), input set and time domain of
    #: the concrete system; set by :func:`bounded_derivative_abstraction` and the run
    state_set = None
    input_set = None
    time = None
    method_name = "ddma.comparison.bounded_derivative_grid"
    #: what the successor box of a pair is, for the guarantee's note
    model_description = (
        "the bounded-derivative model's box of x+ over the cell times a thin input cell "
        "around the point"
    )

    def as_abstraction(self, system=None):
        """The record: a :class:`ddma.core.Abstraction` from the concrete (sampled) system
        to this grid abstraction with :attr:`guarantee`'s feedback refinement, as
        :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`. ``system``: the concrete
        record (default an :class:`ddma.core.UnknownSystem` on :attr:`state_set` with
        :attr:`input_set` and :attr:`time`). Nothing is recomputed."""
        from ..core import Abstraction, Box, DiscreteTime, Method, UnknownSystem
        from ..core.systems import GridFiniteSystem

        if system is None:
            X = self.state_set
            system = UnknownSystem(
                Box(X.lo, X.hi),
                self.input_set if self.input_set is not None else self.U.set,
                time=self.time if self.time is not None else DiscreteTime(),
                name="T_sys",
            )
        g = self.guarantee
        abstract = GridFiniteSystem(abstraction=self, time=system.time)
        method = Method(self.method_name, tuple(g.sources), {"cells": list(self.X.shape)})
        return Abstraction(system, abstract, self._relation, (g,), method)

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the sampled system, if the model contains every
        successor: each pair's successors lie in the model's box, so the cells met by the
        box contain them (Reissig et al. 2017, Def. V.2, checked directly [elementary])."""
        return Guarantee(
            RelationHolds(self._relation),
            sources=(FRR_SOURCE,),
            depends_on=(self.model.guarantee,),
            note=(
                f"successor box of (cell, input point) = {self.model_description}; cells "
                "met by the box (closed cells) are the successors; a box leaving X disables "
                "the pair [elementary, as for ddma.symbolic.flow_bound]"
            ),
        )


def _setup(view, ctx):
    """Grid, input points and state set of a run (the reference's options)."""
    X = view.sets["X"]
    Xp, inputs, _ = reach_grid(view, ctx)
    return X, Xp, inputs


def _solve(view, abst):
    from ..synthesis.controllers import reach_avoid

    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    return reach_avoid(abst, target, avoid)


def _metrics(abst, ctrl, n_samples):
    first = np.asarray(abst.first, np.int64)
    last = np.asarray(abst.last, np.int64)
    sizes = np.prod(last - first + 1, axis=-1)
    return {
        "n_samples": int(n_samples),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": int(sizes[abst.enabled].sum()),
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
        if "jacobian" in what and k.J_lo is None:
            return "needs Jacobian bounds (none known for this entry)"
        return None

    return applies


# ----------------------------------------------------------------------------- Ajeleye


def _lipschitz(view):
    from ..methods.growth_bound import LipschitzBounds

    F = knowledge(view).flow
    return LipschitzBounds(F.L_x, F.L_w, origin="given" if F.certified else "estimated")


def _samples_rng(ctx):
    return ctx.rng("growth-bound-samples")


@register(
    "ddma.symbolic.growth_bound.reach",
    task="reach_avoid",
    applies=_needs_reach("flow"),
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
    version="2",  # 2: ddma's small simplex instead of HiGHS (may pick another optimum)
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
    from ..methods.growth_bound import build_growth_bound_abstraction

    F = knowledge(view).flow
    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "ajeleye")
    k = int(opts.get("subcells", SUBCELLS))
    abst = build_growth_bound_abstraction(
        view.simulate, Xp, inputs, F.w_bar, F.tau, _lipschitz(view), k,
        rng=_samples_rng(ctx), domain=(X.lo, X.hi), workers=_workers(ctx),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee)
    n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1)
    notes = (
        f"{abst.n_samples} simulator queries per (cell, input) plus the cell centre; "
        + _radius_note(abst.reach, abst.enabled),
        f"Lipschitz bounds of the flow: {F.origin}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=abst.as_abstraction,
    )  # fmt: skip


# ----------------------------------------------------------------------------- Ajeleye, grid


@register(
    "ddma.symbolic.growth_bound.reach.optimised_grid",
    task="reach_avoid",
    applies=_needs_reach("flow"),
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
    version="2",  # 2: ddma's small simplex instead of HiGHS (may pick another optimum)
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
    from ..methods.growth_bound import build_growth_bound_abstraction, optimise_grid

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
    w0 = np.array([e[1] - e[0] for e in Xp.edges])
    rng = _samples_rng(ctx)
    choice = optimise_grid(
        view.simulate, Xp, inputs, F.w_bar, F.tau, _lipschitz(view), k, rng=rng,
        pairs=None if m is None else int(m), pair_rng=ctx.rng("growth-bound-grid-pairs"),
        lower=w0 / f, upper=w0 * f, box=(X.lo, X.hi),
    )  # fmt: skip
    cells = np.maximum(choice.cells + (1 if centred else 0), 2 if centred else 1)
    if float(np.prod(cells.astype(float))) > 5e6:
        raise NotApplicable("the reshaped grid has too many cells")
    Xg = reach_partition(X, cells, centred)
    _check_pairs(Xg, inputs, ctx, "ajeleye")
    abst = build_growth_bound_abstraction(
        view.simulate, Xg, inputs, F.w_bar, F.tau, _lipschitz(view), k,
        rng=rng, domain=(X.lo, X.hi), workers=_workers(ctx),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee)
    n_fit = len(choice.theta) * abst.n_samples
    n_sim = abst.n_states * abst.n_inputs * (abst.n_samples + 1) + n_fit
    eta_g = np.array([e[1] - e[0] for e in Xg.edges])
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
        record=abst.as_abstraction,
    )  # fmt: skip


# ----------------------------------------------------------------------------- Kazemi


@register(
    "ddma.symbolic.scenario_growth.reach",
    task="reach_avoid",
    applies=_needs_reach("flow"),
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
    from ..methods.scenario_growth import FlowLipschitz, build_scenario_abstraction

    F = knowledge(view).flow
    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "kazemi")
    L = FlowLipschitz(F.L_x + F.L_w, origin="given", certified=bool(F.certified))
    abst = build_scenario_abstraction(
        view.simulate, Xp, inputs, F.w_bar, F.tau, L,
        float(opts.get("zeta", 0.01)), float(opts.get("beta", 0.01)),
        rng=ctx.rng("scenario-growth-samples"), domain=(X.lo, X.hi),
    )  # fmt: skip
    ctrl = GridReachController(_solve(view, abst), abst.guarantee)
    n_sim = abst.X.n_cells * abst.U.n_cells * (abst.n_samples + 1)
    notes = (
        f"N = {abst.n_samples} simulations per (cell, input) with the disturbance chosen by "
        f"the method, plus the nominal one; margin gamma = {abst.gamma:.3g}; overall "
        f"confidence 1 - beta, beta = {abst.beta:.3g}; " + _radius_note(abst.reach, abst.enabled),
        f"Lipschitz constant of the flow in (x, w): L_x + L_w from {F.origin}",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim), "winning cells",
        notes,
        record=abst.as_abstraction,
    )  # fmt: skip


# ----------------------------------------------------------------------------- bounded derivatives


def thin_input_partition(U: Box, axes, eps: float = 1e-9):
    """A rectangular partition of the box ``U`` with a thin cell (width ``2 eps`` times the
    axis length) around every point of each axis in ``axes``, and the gaps in between as
    further cells. Returns the partition and, per axis, the index of each point's cell."""
    from .. import RectangularPartition

    edges, where = [], []
    for j, a in enumerate(axes):
        lo, hi = float(U.lo[j]), float(U.hi[j])
        e = eps * (hi - lo)
        pts = np.sort(np.asarray(a, float))
        if np.any(np.diff(pts) <= 2 * e):
            raise ValueError("input points too close for thin cells")
        cuts = [lo]
        idx = []
        for p in pts:
            a_, b_ = max(lo, p - e), min(hi, p + e)
            if a_ > cuts[-1]:
                cuts.append(a_)
            idx.append(len(cuts) - 1)
            cuts.append(b_)
        if cuts[-1] < hi:
            cuts.append(hi)
        edges.append(np.array(cuts))
        where.append(np.array(idx, np.intp))
    return RectangularPartition(edges), where


def _input_axes(inputs):
    """The per-axis points of a product grid of inputs (rows), checked to be a product."""
    axes = [np.unique(inputs[:, j]) for j in range(inputs.shape[1])]
    if np.prod([len(a) for a in axes]) != len(inputs):
        raise ValueError("the bounded-derivative reach methods need a product grid of inputs")
    return axes


def bounded_derivative_abstraction(
    X, U, Xp, inputs, samples, J_lo, J_hi, w_lo, w_hi, local=None, features=None,
    batch=200_000,
):  # fmt: skip
    """:class:`ModelGridAbstraction` from a bounded-derivative model ("growth", thesis
    approach 4) learned from ``samples`` (an iterable of
    :func:`ddma.methods.growth_bound.growth_bound_samples` tuples) on the joint grid of ``Xp`` and
    thin input cells of the input set ``U`` around the input points (a product grid).
    ``X`` is the state set: a pair is enabled when its successor box lies in it.
    ``features``: per output, the coordinates of z = (x, u) it depends on (see
    :class:`ddma.BoundedDerivativeModel`; saves memory on large grids)."""
    from .. import BoundedDerivativeModel, RectangularPartition
    from ..core import FinitePointPartition
    from ..core.relations import CellInputs, CellMembership, Relation

    inputs = np.asarray(inputs, float)
    n, m = Xp.ndim, inputs.shape[1]
    axes = _input_axes(inputs)
    Up, where = thin_input_partition(U, axes)
    joint = RectangularPartition.product(Xp, Up)
    J_lo, J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
    model = None
    buf_x, buf_u, buf_y, count = [], [], [], 0

    def flush():
        nonlocal model, buf_x, buf_u, buf_y, count
        if not buf_x:
            return
        Xd, Ud, Yd = np.vstack(buf_x), np.vstack(buf_u), np.vstack(buf_y)
        if model is None:
            model = BoundedDerivativeModel.from_data(
                Xd, Ud, Yd, joint, J_lo[:, :n], J_hi[:, :n], J_lo[:, n:], J_hi[:, n:],
                w_lo, w_hi, method="growth", local=local, features=features,
            )  # fmt: skip
        else:
            model.update(Xd, Ud, Yd)
        buf_x, buf_u, buf_y, count = [], [], [], 0

    n_data = 0
    for _q, pts, _c, p, succ, _cs in samples:
        buf_x.append(pts)
        buf_u.append(np.broadcast_to(inputs[p], (len(pts), m)))
        buf_y.append(succ)
        count += len(pts)
        n_data += len(pts)
        if count >= batch:
            flush()
    flush()
    if model is None:
        raise ValueError("no data")
    # joint index of (cell q, input p): the cell's multi-index and the thin cell of u_p
    q_idx = np.array(np.unravel_index(np.arange(Xp.n_cells), Xp.shape)).T  # (Q, n)
    u_idx = np.array(
        [[where[j][np.searchsorted(axes[j], u[j])] for j in range(m)] for u in inputs]
    )  # (P, m)
    n_q, n_p = Xp.n_cells, len(inputs)
    J = np.hstack([np.repeat(q_idx, n_p, axis=0), np.tile(u_idx, (n_q, 1))])
    lo, hi = model.f_bounds_at(J)
    lo, hi = lo.reshape(n_q, n_p, n), hi.reshape(n_q, n_p, n)
    lo_g = np.array([e[0] for e in Xp.edges])
    widths = np.array([e[1] - e[0] for e in Xp.edges])
    shape = np.asarray(Xp.shape)
    enabled = np.all(np.isfinite(lo) & np.isfinite(hi), axis=-1)
    enabled &= np.all(lo >= X.lo, axis=-1) & np.all(hi <= X.hi, axis=-1)
    tol = 1e-9 * widths
    with np.errstate(invalid="ignore"):
        f = np.ceil((lo - lo_g - tol) / widths - 1)
        g = np.floor((hi - lo_g + tol) / widths)
    f = np.where(np.isfinite(f), f, 0).astype(np.int64)
    g = np.where(np.isfinite(g), g, 0).astype(np.int64)
    first = np.clip(f, 0, shape - 1).astype(np.int32)
    last = np.clip(g, 0, shape - 1).astype(np.int32)
    relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=CellMembership(Xp),
        interface=CellInputs(FinitePointPartition(inputs)),
    )
    abst = ModelGridAbstraction(
        Xp, FinitePointPartition(inputs), enabled, first, last, model, relation
    )
    abst.radius = (hi - lo) / 2
    abst.n_data = n_data
    abst.state_set, abst.input_set = X, U
    return abst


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


def _bd_run(view, ctx, J_lo, J_hi, w_lo, w_hi, records=None):
    """Bounded-derivative reach run. ``records``: assumption records of estimated bounds;
    they replace the given Jacobian and disturbance bounds in the model's guarantee *before*
    the controller takes it (else a run on estimated bounds would read as deterministic)."""
    # the entry's sparsity (which coordinates each output depends on) is used by both
    # variants: it is structural knowledge, and without it the joint grid of the full maze
    # does not fit in memory
    from ..core._views import default_model_assumptions
    from ..methods.growth_bound import growth_bound_samples

    X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    _check_pairs(Xp, inputs, ctx, "bounded_derivatives")
    k = int(opts.get("subcells", SUBCELLS))
    samples = growth_bound_samples(view.simulate, Xp, inputs, k, _samples_rng(ctx))
    abst = bounded_derivative_abstraction(
        X, view.sets["U"], Xp, inputs, samples, J_lo, J_hi, w_lo, w_hi,
        local=opts.get("bd_local", "slab"), features=knowledge(view).features,
    )  # fmt: skip
    if records is not None:
        given = default_model_assumptions(abst.model)
        keep = tuple(a for a in given if a.name not in ("jacobian_bounds", "disturbance_bounds"))
        abst.model.assumption_records = tuple(records) + keep
    abst.time = view.time
    ctrl = GridReachController(_solve(view, abst), abst.guarantee)
    n_sim = abst.n_states * abst.n_inputs * (k**view.n_x + 1)
    return abst, ctrl, n_sim


@register(
    "ddma.symbolic.bounded_derivatives.reach",
    task="reach_avoid",
    applies=_needs_reach("jacobian"),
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
        record=abst.as_abstraction,
    )  # fmt: skip


@register(
    "ddma.symbolic.bounded_derivatives.estimated.reach",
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
    version="2",  # 2: guarantee is conditional on the estimated bounds (was deterministic)
)
def _bd_est_reach(view, ctx):
    from .. import estimate_derivative_bounds
    from ..core import estimated_bounds_assumptions

    Xd, Ud, Xn = ctx.data()
    opts = ctx.budget.options
    J_lo, J_hi, w, info = estimate_derivative_bounds(
        np.hstack([Xd, Ud]), Xn, int(opts.get("n_lp_pairs", 5_000)),
        int(opts.get("n_w_pairs", 100_000)), rng=ctx.rng("estimate-bounds"),
        w_weight=float(opts.get("w_weight", 50.0)), full_output=True,
    )  # fmt: skip
    records = estimated_bounds_assumptions(
        info["n_scenarios"], float(opts.get("beta", 1e-3)), view.n_x, J_lo, J_hi, w
    )
    abst, ctrl, n_sim = _bd_run(view, ctx, J_lo, J_hi, -w, w, records)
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
        record=abst.as_abstraction,
    )  # fmt: skip
