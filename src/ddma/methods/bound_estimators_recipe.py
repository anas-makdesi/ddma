"""The estimated bounded-derivative method with other bound estimators (reach-avoid task).

``ddma.symbolic.bounded_derivatives.estimated.reach`` estimates the Jacobian and disturbance
bounds as the TAC paper does (Sec. IV). The methods here are the same run with another
estimator from :mod:`ddma.methods.bound_estimators`, on the same i.i.d. data set (``ctx.data()``),
grid, input points and grid data, so that only the estimator differs:

- ``...estimated.jacobian_box.reach``: Jacobian box of least summed width consistent with
  every pair of a disjoint matching, for the entry's known disturbance bound (set membership);
- ``...estimated.max_slope.reach``: largest observed slope per output (Lipschitz constant),
  the entry's known disturbance bound as noise margin;
- ``...estimated.evt.reach``: extreme-value (reverse Weibull) Lipschitz estimate on near
  pairs;
- ``...estimated.cells.reach``: the TAC estimate, with a model that compares each cell only
  with the grid data inside it (no growth across the grid) (**new, unproven**);
- ``...estimated.local_w.cells.reach``: as the previous one, with w taken from near pairs
  only (**new, unproven**).

The first three use the entry's disturbance bound as prior knowledge (as their sources
assume a known noise bound); the TAC estimate and its local variants do not. Option
``holdout`` (a fraction in (0, 1), default 0: off) gives the first three a confidence: they
are computed on the other part of the data and the disturbance bound is re-estimated on
this share (:func:`ddma.methods.bound_estimators.validate_on_holdout`; TAC 2024, Prop. 9, R-0008).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..catalogue import NotApplicable, Outcome
from ..catalogue._helpers import TAC, THESIS, CellSet, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    _check_pairs,
    _metrics,
    _needs_reach,
    _radius_note,
    _samples_rng,
    _setup,
    _solve,
)
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import INDEPENDENT_DRAWS, Citation, Guarantee, ModelContainment
from ..core.builders import Scope
from .bounded_derivatives_recipe import BD_COMPLEXITY, _bd_run, data_and_subcells
from .grid_reach import FRR_SOURCE, REACH_SOURCE, GridReachController, ModelGridAbstraction

PREFIX = "ddma.symbolic.bounded_derivatives.estimated"
BETA = 1e-3


def _records(est, m, beta):
    """Assumption records of a :class:`ddma.methods.bound_estimators.BoundEstimate`
    (:meth:`~ddma.methods.bound_estimators.BoundEstimate.as_assumption`)."""
    return (est.as_assumption(beta),)


def _estimate(name, view, ctx, n):
    """The bounds estimated from the first ``n`` recorded transitions, and ``n``."""
    from .. import estimate_derivative_bounds
    from . import bound_estimators as be

    Xd, Ud, Xn = ctx.data(n)
    Z = np.hstack([Xd, Ud])
    opts = ctx.budget.options
    rng = ctx.rng("estimate-bounds")
    noise = knowledge(view).w_hi
    if name in ("tac", "local_w"):
        if float(opts.get("holdout", 0.0)):
            raise ValueError(
                "option holdout is for jacobian_box, max_slope and evt (the TAC estimate "
                "already splits its data)"
            )
        J_lo, J_hi, w, info = estimate_derivative_bounds(
            Z, Xn, int(opts.get("n_lp_pairs", 5_000)), int(opts.get("n_w_pairs", 100_000)),
            rng=rng, w_weight=float(opts.get("w_weight", 50.0)), full_output=True,
        )  # fmt: skip
        est = be.BoundEstimate(
            J_lo, J_hi, w, "tac", "scenario", info["n_scenarios"], 1, "TAC 2024, Sec. IV",
            citation=("makdesi2024datadriven", "Prop. 9"), results=("R-0008",),
        )  # fmt: skip
        if name == "local_w":
            est = _near(
                be.local_disturbance, Z, Xn, J_lo, J_hi, _near_radius(view, ctx, Z), rng=rng
            )
        return est, len(Xd)
    if noise is None:
        raise ValueError("needs a known disturbance bound")
    noise = np.maximum(np.asarray(noise, float), -np.asarray(knowledge(view).w_lo, float))
    holdout = float(opts.get("holdout", 0.0))
    if not 0.0 <= holdout < 1.0:
        raise ValueError("option holdout must lie in [0, 1)")
    Z1, R1 = Z, Xn
    if holdout > 0:
        i1, i2 = be.split_data(len(Z), 1.0 - holdout, rng)
        Z1, R1 = Z[i1], Xn[i1]
    if name == "jacobian_box":
        est = be.estimate_jacobian_box(Z1, R1, noise, rng=rng)
    elif name == "max_slope":
        est = be.max_slope_lipschitz(Z1, R1, noise, rng=rng)
    elif name == "evt":
        est = _near(be.evt_lipschitz, Z1, R1, _near_radius(view, ctx, Z1), noise, rng=rng)
    else:
        raise ValueError(name)
    if holdout > 0:
        est = be.validate_on_holdout(est, Z[i2], Xn[i2], rng)
        est.info["n_estimate"], est.info["n_holdout"] = len(i1), len(i2)
    return est, len(Xd)


def _near(estimator, *args, **kwargs):
    """Run an estimator that needs near pairs of data points; too sparse data for the
    budget (no pair within the radius, e.g. a high-dimensional entry) makes the run not
    applicable rather than an error."""
    try:
        return estimator(*args, **kwargs)
    except ValueError as exc:
        if "within the radius" in str(exc):
            raise NotApplicable(f"{exc} (data too sparse for this budget)") from exc
        raise


def _near_radius(view, ctx, Z):
    """Per-coordinate radius of the near pairs: the grid's cell widths in x (option
    ``near_radius_x``, a factor, default 1) and a quarter of the spacing of the input
    points in u (option ``near_radius_u``, a factor of the spacing, default 0.25). The
    cell model compares points under the same input, so pairs with small input steps are
    the relevant ones; the data rarely hold pairs with equal inputs."""
    _X, Xp, inputs = _setup(view, ctx)
    opts = ctx.budget.options
    widths = Xp.lattice()[1]  # the cell widths (of the lattice, before clipping)
    du = []
    for j in range(inputs.shape[1]):
        v = np.unique(inputs[:, j])
        # one input value on this axis: no step, so no input radius beyond the data's spread
        du.append(np.min(np.diff(v)) if len(v) > 1 else (np.ptp(Z[:, Xp.ndim + j]) or 1.0))
    return np.concatenate(
        [
            float(opts.get("near_radius_x", 1.0)) * widths,
            float(opts.get("near_radius_u", 0.25)) * np.asarray(du),
        ]
    )


class CellConeModel:
    """Successor bounds of each (cell, input point) from the grid data inside the cell only:
    upper_i = min over the cell's data k of r_k,i + 2 w_i + max over the cell of the cone
    J_hi_i (x - x_k)^+ + J_lo_i (x - x_k)^- (thesis Ch. 3, eqs. 3.10-3.11, restricted to the
    cell; the input is the same point, so only the x columns enter; 2 w_i because both
    the data point and the successor carry a disturbance in [-w_i, w_i], as theta = w_hi -
    w_lo of the growth model). Only pairs within one
    cell are used, so the bounds need the estimate to hold for near pairs only (the
    restriction is new, unproven: R-0052)."""

    assumption_records = ()

    @property
    def guarantee(self) -> Guarantee:
        """Containment of every successor in the cell's box, if the estimated bounds hold for
        pairs within one cell."""
        return Guarantee(
            ModelContainment(),
            assumptions=tuple(self.assumption_records),
            sources=(Citation(THESIS, "Ch. 3, eqs. (3.10)-(3.11)"),),
            results=("R-0052",),
            note="cones of the data inside each cell only (new, unproven: R-0052)",
        )


def cell_cone_abstraction(X, Xp, inputs, samples, J_lo, J_hi, w):
    """:class:`ModelGridAbstraction` from :class:`CellConeModel` bounds (see there).

    ``samples``: :func:`ddma.methods.growth_bound.growth_bound_samples` tuples (cell q, points,
    centre, input p, successors, centre successor)."""
    from ..core import FinitePointPartition
    from ..core.relations import CellInputs, CellMembership, Relation

    n = Xp.ndim
    Jl, Jh = np.asarray(J_lo, float)[:, :n], np.asarray(J_hi, float)[:, :n]
    w = np.asarray(w, float)
    n_q, n_p = Xp.n_cells, len(inputs)
    lo = np.full((n_q, n_p, n), -np.inf)
    hi = np.full((n_q, n_p, n), np.inf)
    n_data = 0
    for q, pts, _c, p, succ, _cs in samples:
        cl, ch = Xp.cell_boxes([q])
        d_lo, d_hi = cl[0] - pts, ch[0] - pts  # (k, n): offsets to the cell's faces
        # max/min over the cell of J (x - x_k), per output: sum over coordinates of the
        # largest/smallest of J_lo, J_hi times the two face offsets
        cand = np.stack(
            [
                Jl[None] * d_lo[:, None],
                Jh[None] * d_lo[:, None],
                Jl[None] * d_hi[:, None],
                Jh[None] * d_hi[:, None],
            ],
            axis=0,
        )  # fmt: skip  (4, k, m, n)
        up = (succ + 2 * w + cand.max(axis=0).sum(axis=-1)).min(axis=0)
        dn = (succ - 2 * w + cand.min(axis=0).sum(axis=-1)).max(axis=0)
        lo[q, p], hi[q, p] = dn, up
        n_data += len(pts)
    lo_g, widths = Xp.lattice()  # index arithmetic (a clipped grid's lattice, FP-5)
    shape = np.asarray(Xp.shape)
    enabled = np.all(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi), axis=-1)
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
        Xp, FinitePointPartition(inputs), enabled, first, last, CellConeModel(), relation,
        domain=X,
    )  # fmt: skip
    abst.box_lo, abst.box_hi = lo, hi
    # pairs whose cones do not overlap: the cell's own data refute the estimated bounds
    abst.n_refuted = int(np.any(lo > hi, axis=-1).sum())
    abst.radius = (hi - lo) / 2
    abst.n_data = n_data
    abst.method_name = "ddma.comparison.cell_cone_grid"
    abst.model_description = (
        "the cell-cone model's box of x+ over the cell: the cones of the data inside that "
        "cell only, at the input point (CellConeModel; thesis eqs. (3.10)-(3.11) restricted "
        "to the cell's data, new)"
    )
    return abst


def _run(name, cells, view, ctx):
    from .growth_bound import growth_bound_samples, growth_bound_sampling

    n, k = data_and_subcells(view, ctx)
    est, n_iid = _estimate(name, view, ctx, n)
    beta = float(ctx.budget.options.get("beta", BETA))
    if cells:
        # the fresh-pair statement says nothing about the cell-local model (a fresh pair is
        # almost never inside one cell): no confidence is carried over to it
        est = dataclasses.replace(est, guarantee="none", n_scenarios=None, n_decision=None,
                                  citation=None, results=())  # fmt: skip
    records = _records(est, view.n_x, beta)
    if cells:
        X, Xp, inputs = _setup(view, ctx)
        _check_pairs(Xp, inputs, ctx, "bounded_derivatives")
        samples = growth_bound_samples(view.simulate, Xp, inputs, k, _samples_rng(ctx))
        abst = cell_cone_abstraction(X, Xp, inputs, samples, est.J_lo, est.J_hi, est.w)
        abst.model.assumption_records = records
        abst.input_set, abst.time = view.sets["U"], view.time
        abst.sampling = growth_bound_sampling(
            Xp, k, True, period=getattr(view.time, "period", None)
        )
        ctrl = GridReachController(_solve(view, abst), abst.guarantee, time=view.time)
        n_sim = abst.n_states * abst.n_inputs * (k**view.n_x + 1)
    else:
        abst, ctrl, n_sim = _bd_run(view, ctx, est.J_lo, est.J_hi, -est.w, est.w, records, k)
    eps = est.violation(beta)
    notes = (
        f"bounds: {est.method} estimate from {n_iid} i.i.d. transitions"
        + (
            f" ({est.info['n_estimate']} for the estimate, {est.info['n_holdout']} held out)"
            if "n_holdout" in est.info
            else ""
        )
        + f" ({est.source}); "
        + (
            f"scenario statement with N = {est.n_scenarios} pairs, d = {est.n_decision}: "
            f"violation <= {eps:.3g} per output at confidence 1 - {beta:g}"
            if eps is not None
            else f"no finite-sample statement ({est.guarantee})"
        ),
        (
            "a fresh-pair statement (TAC Prop. 9 for the TAC estimate) is about two independent "
            "samples, almost never inside one cell: it says nothing about the cell-local "
            "model, so none is carried over; "
            if cells
            else ""
        )
        + (
            f"{abst.n_refuted} (cell, input) pairs whose own data refute the bounds (disabled); "
            if cells
            else ""
        )
        + "w = "
        + ", ".join(f"{v:.3g}" for v in est.w)
        + "; "
        + _radius_note(abst.radius, abst.enabled),
        "worst-case claim conditional on the estimated bounds",
    )
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), _metrics(abst, ctrl, n_sim + n_iid),
        "winning cells", notes, record=grid_record(abst, view),
    )  # fmt: skip


VARIANTS = {
    # registered name suffix: (estimator, cell model, sources, description, applies needs)
    "jacobian_box": (
        "jacobian_box", False,
        [Citation("milanese2004set", "Sec. 3, Thm. 1 and Eq. (14)"),
         Citation("jin2022datadriven", "Eq. (17)"), Citation(TAC, "Eq. (32)")],
        "Jacobian box of least summed width consistent with a disjoint matching of the "
        "i.i.d. data, for the entry's known disturbance bound (set membership)", ("noise",),
    ),
    "max_slope": (
        "max_slope", False,
        [Citation("jin2020datadriven", "Eq. (12)"), Citation("calliess2020lazily", "Eq. (1)"),
         Citation("alanwar2023datadriven", "Rem. 9")],
        "Lipschitz constant per output = largest observed slope (noise margin removed), "
        "Jacobian box +-L", ("noise",),
    ),
    "evt": (
        "evt", False,
        [Citation("wood1996estimation", "reverse Weibull estimate (as cited by Kazemi et al. "
                  "2024, Sec. IV-C)"),
         Citation("kazemi2024datadriven", "Alg. 2")],
        "Lipschitz constant per output by a reverse Weibull fit of batch maxima of slopes "
        "of near pairs, Jacobian box +-L", ("noise",),
    ),
    "cells": (
        "tac", True, [Citation(TAC, "Sec. IV, Prop. 9")],
        "TAC estimate; model from the grid data inside each cell only (new, unproven)", (),
    ),
    "local_w.cells": (
        "local_w", True, [Citation(TAC, "Sec. IV, Eq. (33)")],
        "TAC Jacobian bounds, w from near pairs only; model from the grid data inside each "
        "cell only (new, unproven)", (),
    ),
}  # fmt: skip


def _applies(needs):
    base = _needs_reach()

    def applies(view):
        why = base(view)
        if why is None and "noise" in needs and knowledge(view).w_hi is None:
            return "needs a known disturbance bound (prior knowledge of these estimators)"
        return why

    return applies


def _register(suffix, spec):
    est, cells, sources, desc, needs = spec

    @register(
        f"{PREFIX}.{suffix}.reach",
        scope=Scope(time=("discrete",)),
        data_needs=INDEPENDENT_DRAWS,
        task="reach_avoid",
        applies=_applies(needs),
        sources=[*sources, Citation(THESIS, "Ch. 3, approach 4"), FRR_SOURCE, REACH_SOURCE],
        parameters={
            "bounds": desc,
            "data": "bounds from the entry's i.i.d. data (budget n_data); model from the "
            "Ajeleye run's grid data, as ddma.symbolic.bounded_derivatives.reach",
            "options": "beta (1e-3); near_radius_x (1 cell width), near_radius_u (0.25 of the "
            "input spacing); holdout (0: off; a share of the data on which the disturbance "
            "bound is re-estimated, TAC Prop. 9; jacobian_box, max_slope and evt only)",
        },
        description=f"as {PREFIX}.reach, bounds: {desc}",
        access="simulator",
        complexity=BD_COMPLEXITY,
        # 2: guarantee records from BoundEstimate.as_assumption
        # 3: a centred grid's face cells are cut to X (final pass FP-5, F-63)
        version="3",
    )
    def _method(view, ctx):
        return _run(est, cells, view, ctx)

    return _method


for _suffix, _spec in VARIANTS.items():
    _register(_suffix, _spec)
