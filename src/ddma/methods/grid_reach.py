"""Grid abstractions and reach-avoid controllers built from successor boxes.

- :func:`build_flow_bound_abstraction`: the feedback-refinement abstraction of a sampled
  system from its flow bounds (Reissig et al. 2017, Defs. VIII.2-VIII.3, Thm. VIII.4), the
  reference of the ``reach_avoid`` task;
- :class:`ModelGridAbstraction`: a grid abstraction whose successor boxes come from a
  data-driven model (Reissig et al. 2017, eq. (24)); :func:`bounded_derivative_abstraction`
  builds one from Anas Makdesi's bounded-derivative model (TAC 2024, Sec. III-C);
- :class:`FlowBoundController`, :class:`GridReachController`: the static refined reach-avoid
  controllers of these abstractions with their guarantees (Tabuada 2009, Thm. 6.10;
  Reissig et al. 2017, Thm. VI.3).

Used by the catalogue recipes of several methods; moved here from the comparison harness
(core change 7).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..core import (
    Box,
    Citation,
    FiniteSet,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
)
from .symbolic import GridAbstraction

REISSIG = "reissig2017feedback"
TABUADA = "tabuada2009verification"
FRR_SOURCE = Citation(REISSIG, "Defs. VIII.2, VIII.3, Thm. VIII.4")
REFINE_SOURCE = Citation(REISSIG, "Thm. VI.3 (refined controller C o Q)")
REACH_SOURCE = Citation(TABUADA, "Thm. 6.10 (reachability; avoid states removed [elementary])")


def sampled_scope(*sources):
    """The time scope (:class:`ddma.core.TimeScope`) of a controller guarantee: the first
    time domain among ``sources`` that is linked to a continuous-time system (a
    :class:`ddma.core.SampledFrom` link), e.g. "at sampling instants (tau = 0.3)", so the
    claim says that nothing is checked between the instants. A source is a time domain, or
    an object whose ``time`` or ``concrete.time`` is one (an abstraction). ``None`` when no
    source is linked (discrete time by nature, or no link recorded): the harness then
    still states the scope of a sampled entry (:func:`ddma.comparison.sampled_entry`)."""
    from ..core import DiscreteTime, time_scope

    for src in sources:
        concrete = getattr(src, "concrete", None)
        for t in (src, getattr(src, "time", None), getattr(concrete, "time", None)):
            if isinstance(t, DiscreteTime) and t.sampled_from is not None:
                return time_scope(t)
    return None


class GridReachController:
    """Reach-avoid controller of a grid abstraction (wraps a :class:`ddma.Controller`); its
    guarantee depends on the abstraction's."""

    def __init__(self, ctrl, abstraction_guarantee, time=None):
        self.ctrl = ctrl
        #: the concrete (sampled) system's time domain, for the guarantee's time scope
        self.time = time
        self.abstraction = ctrl.abstraction
        self.domain = ctrl.domain
        self.allowed = ctrl.allowed
        self.value = ctrl.value
        self._abst_guarantee = abstraction_guarantee

    def __call__(self, x):
        return self.ctrl(x)

    @property
    def proves_steps(self) -> bool:
        """Whether the wrapped controller's value is a proven step count
        (:attr:`ddma.Controller.proves_steps`)."""
        return bool(getattr(self.ctrl, "proves_steps", False))

    def steps_bound(self, x):
        """Proven worst-case number of steps to the target from each row of ``x``
        (:meth:`ddma.Controller.steps_bound`; ``inf`` where none)."""
        return self.ctrl.steps_bound(x)

    def inputs_at(self, x):
        """The wrapped controller's inputs at all rows of ``x``
        (:meth:`ddma.Controller.inputs_at`)."""
        batch = getattr(self.ctrl, "inputs_at", None)
        if batch is not None:
            return batch(x)
        from ..catalogue._helpers import inputs_one_by_one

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
                "avoid set [elementary]"
            ),
            time_scope=sampled_scope(self.time, self.abstraction),
        )


class ModelGridAbstraction(GridAbstraction):
    """Grid abstraction whose successor boxes come from a data-driven model: the box of
    pair (cell q, input u_p) is the model's bound on x+ over the cell and the input point
    (thin input cell), its index box the closed cells it meets (Reissig et al. 2017,
    eq. (24)). A pair whose box leaves the state set :attr:`domain` is disabled.

    A form of the shared grid abstraction :class:`ddma.methods.symbolic.GridAbstraction`
    (final pass FP-4): synthesis, the transition-system view and the record
    (:meth:`~ddma.methods.symbolic.GridAbstraction.as_abstraction`, with the concrete input
    set rule stated there) are the shared ones; this class adds the model and its
    :attr:`guarantee`."""

    def __init__(self, X, U, enabled, first, last, model, relation, *, domain=None,
                 input_set=None, time=None):  # fmt: skip
        self.X, self.U = X, U
        self.enabled, self.first, self.last = enabled, first, last
        self.model = model
        self._relation = relation
        if domain is not None:
            self.domain = Box(domain.lo, domain.hi)
        self.input_set = input_set
        self.time = time

    @property
    def state_set(self):
        """The state set on which pairs are enabled (:attr:`domain`; setting it sets
        :attr:`domain`)."""
        return self.domain

    @state_set.setter
    def state_set(self, X):
        self.domain = None if X is None else Box(X.lo, X.hi)

    def as_abstraction(self, system=None):
        """The shared record (:meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`);
        when :attr:`time` is not set, the abstract side takes the time domain of the given
        ``system``."""
        if self.time is None and system is not None:
            import copy

            view = copy.copy(self)
            view.time = system.time
            return GridAbstraction.as_abstraction(view, system)
        return GridAbstraction.as_abstraction(self, system)

    method_name = "ddma.comparison.bounded_derivative_grid"
    #: what the successor box of a pair is, for the guarantee's note
    model_description = (
        "the bounded-derivative model's box of x+ over the cell times a thin input cell "
        "around the point"
    )

    def method_parameters(self) -> dict:
        """Plain parameters of the method for the record (grid, inputs)."""
        return {"cells": [int(k) for k in self.X.shape], "n_inputs": int(self.n_inputs)}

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
    batch=200_000, sampling=None,
):  # fmt: skip
    """:class:`ModelGridAbstraction` from a bounded-derivative model ("growth", thesis
    approach 4) learned from ``samples`` (an iterable of
    :func:`ddma.methods.growth_bound.growth_bound_samples` tuples) on the joint grid of ``Xp`` and
    thin input cells of the input set ``U`` around the input points (a product grid).
    ``X`` is the state set: a pair is enabled when its successor box lies in it.
    ``features``: per output, the coordinates of z = (x, u) it depends on (see
    :class:`ddma.BoundedDerivativeModel`; saves memory on large grids). ``sampling``: how
    ``samples`` were drawn (a :class:`ddma.core.Sampling`, e.g.
    :func:`ddma.methods.growth_bound.growth_bound_sampling`), kept as ``sampling``."""
    from .. import BoundedDerivativeModel, RectangularPartition
    from ..core import FinitePointPartition
    from ..core.relations import CellInputs, CellMembership, Relation

    inputs = np.asarray(inputs, float)
    n, m = Xp.ndim, inputs.shape[1]
    axes = _input_axes(inputs)
    if isinstance(U, FiniteSet):  # the bounds are about the box around the points
        U = Box(inputs.min(axis=0), inputs.max(axis=0))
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
    lo_g, widths = Xp.lattice()  # index arithmetic (a clipped grid's lattice, FP-5)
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
        Xp, FinitePointPartition(inputs), enabled, first, last, model, relation,
        domain=X, input_set=U,
    )  # fmt: skip
    abst.radius = (hi - lo) / 2
    abst.n_data = n_data
    abst.sampling = sampling
    return abst


class FlowBoundController:
    """Reach-avoid controller of a :class:`ddma.methods.symbolic.GridAbstraction` (wraps a
    :class:`ddma.Controller`)."""

    def __init__(self, ctrl, time=None):
        self.ctrl = ctrl
        #: the concrete (sampled) system's time domain, for the guarantee's time scope
        self.time = time
        self.abstraction = ctrl.abstraction
        self.domain = ctrl.domain
        self.allowed = ctrl.allowed
        self.value = ctrl.value

    def __call__(self, x):
        return self.ctrl(x)

    @property
    def proves_steps(self) -> bool:
        """Whether the wrapped controller's value is a proven step count
        (:attr:`ddma.Controller.proves_steps`)."""
        return bool(getattr(self.ctrl, "proves_steps", False))

    def steps_bound(self, x):
        """Proven worst-case number of steps to the target from each row of ``x``
        (:meth:`ddma.Controller.steps_bound`; ``inf`` where none)."""
        return self.ctrl.steps_bound(x)

    def inputs_at(self, x):
        """The wrapped controller's inputs at all rows of ``x``
        (:meth:`ddma.Controller.inputs_at`)."""
        batch = getattr(self.ctrl, "inputs_at", None)
        if batch is not None:
            return batch(x)
        from ..catalogue._helpers import inputs_one_by_one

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
                "one (Def. VI.2) [elementary]"
            ),
            time_scope=sampled_scope(self.time, self.abstraction),
        )


def build_flow_bound_abstraction(
    step, X, inputs, flow, cells, w_center, growth_bound=None, centred=False, system=None,
    clip=False,
):  # fmt: skip
    """:func:`ddma.methods.symbolic.build_abstraction` with the growth bound of the harness's
    knowledge: ``growth_bound(r, u)`` (componentwise, per input; e.g. Thm. VIII.5 of
    [reissig2017feedback]) if given, else the scalar
    :func:`ddma.methods.symbolic.flow_bound_growth` of ``flow``. The cell centres' successors use
    the disturbance ``w_center``. The result has ``componentwise`` and ``flow`` set.
    ``system``: the concrete (sampled) system record, kept for ``as_abstraction``;
    ``clip``: cut a centred grid to ``X`` (see :func:`ddma.methods.symbolic.build_abstraction`)."""
    from ..core import Assumption
    from .symbolic import build_abstraction, flow_bound_growth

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
        clip=clip,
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
