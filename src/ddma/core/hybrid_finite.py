"""Finite models of hybrid systems with steps of fixed length.

:func:`build_hybrid_abstraction` turns a :class:`~ddma.core.HybridStep` into a finite system
whose states are pairs (mode, cell) and whose inputs are pairs (jump order, input point). "x
lies in the cell, same mode" is then a feedback refinement relation (Reissig, Weber and
Rungger 2017, Def. V.2) from the hybrid step to the finite system (theory register R-0181,
new, unproven): a controller found on the finite system works on the hybrid one.

**What the builder needs to know of the flow**: per mode an object that bounds it
(:class:`ModeFlowBounds`): for boxes of states and an input, a box that holds the states at the end
of the step, and a *tube*, a box that holds the states at all times of the step. The tube is
what makes the answer honest inside the step:

- a pair is refused when its tube leaves the mode's region, or when the surroundings could
  jump on the way, unless that jump is computed (``inside="tubes"``: the part of the tube in the
  guard, reset, and flowed on in the new mode for any remaining time);
- a pair is refused when the controller's jump and one of the surroundings could fall into the
  same step;
- where the jump of the surroundings is computed, a system in which a second one could follow
  in the same step is refused with an error.

:class:`RateFlow` bounds flows with constant rates (timers, tanks, integrators), exactly up to
outward rounding. :class:`OracleFlow` wraps any successor oracle of ddma.

Closest published work found: Zutshi, Sankaranarayanan and Tiwari 2012 (CAV, p. 350) over-
approximate a sampled hybrid system for *verification*, also with at most one jump of the plant
per sampling period (there from a least time between jumps). The version for controllers, with the
two kinds of choosers and the refusals above, was not found and is marked new.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from .finite import ExplicitTransitions
from .guarantees import Assumption, Citation, Guarantee, RelationHolds
from .hybrid import _CHOOSERS, _RULES, HYBRID_SOURCE, HybridStep, _sum_out
from .multiresolution import _check_fills, boxes_to_cells
from .rectangular import RectangularPartition
from .sets import Box, FiniteSet, UnionSet, boxes_inside, unwiden
from .systems import FiniteTransitionSystem
from .timedomain import TimeScope

__all__ = [
    "ModeFlowBounds",
    "ModeFlowBox",
    "HybridAbstraction",
    "JumpInputPoints",
    "ModeCellMembership",
    "OracleFlow",
    "RateFlow",
    "build_hybrid_abstraction",
]

#: theory-register ID: the finite model of a hybrid step is related to it (new)
HYBRID_RESULT = "R-0181"
FRR_SOURCE = Citation("reissig2017feedback", "Def. V.2 (feedback refinement relation)")


# -- bounds on flows ---------------------------------------------------------------------
class ModeFlowBox(NamedTuple):
    """What a :class:`ModeFlowBounds` returns for rows of boxes (all arrays (k, n)).

    ``lo, hi``: the states at the end of the step. ``open_hi``: True where the upper end is
    not reached (a half-open cell moved as a whole), False when not known. ``tube_lo,
    tube_hi``: the states at all times of the step, both ends included; None when there are no
    times between (discrete-time modes) or no tube is known."""

    lo: np.ndarray
    hi: np.ndarray
    open_hi: np.ndarray
    tube_lo: np.ndarray | None = None
    tube_hi: np.ndarray | None = None


@runtime_checkable
class ModeFlowBounds(Protocol):
    """Bounds on the flow of one mode over one step."""

    def flow_box(self, lo, hi, open_hi, u, duration) -> ModeFlowBox:
        """The :class:`ModeFlowBox` of the boxes ``[lo, hi]`` (k, n) under the input point ``u``
        and every disturbance; ``open_hi`` (k, n): upper ends that are not part of the box.
        ``duration``: the length of the step (None for discrete-time modes)."""
        ...

    def assumptions(self) -> tuple:
        """What the boxes rest on (:class:`~ddma.core.Assumption` records)."""
        ...


def _product_out(t: float, r: float) -> tuple[float, float]:
    """The numbers next below and above ``t * r`` (both equal to it when it is a number)."""
    p, exact = t * r, Fraction(t) * Fraction(r)
    lo = p if Fraction(p) <= exact else float(np.nextafter(p, -np.inf))
    hi = p if Fraction(p) >= exact else float(np.nextafter(p, np.inf))
    return lo, hi


class RateFlow:
    """Bounds on a flow with constant rates, :math:`\\dot x \\in [r_{lo}, r_{hi}]`: after a time
    :math:`t`, :math:`x(t) \\in x + t [r_{lo}, r_{hi}]` [elementary].

    ``rates``: one rate per coordinate, or a pair ``(r_lo, r_hi)`` for rates that are only
    known to lie between two values (they may vary with time), or a callable of the input
    point that returns either. A pair is a tuple of two sequences. Results are rounded
    outward, and exact when the sums are numbers. A flow with one rate per coordinate moves a
    half-open cell to a half-open box, which :attr:`ModeFlowBox.open_hi` keeps."""

    def __init__(self, rates):
        self.rates = rates
        if not callable(rates):
            self._bounds(None)

    def _bounds(self, u):
        r = self.rates(u) if callable(self.rates) else self.rates
        pair = isinstance(r, tuple) and len(r) == 2 and all(np.ndim(a) == 1 for a in r)
        lo, hi = r if pair else (r, r)
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        hi = np.atleast_1d(np.asarray(hi, dtype=float))
        if lo.ndim != 1 or lo.shape != hi.shape or not np.all(np.isfinite([lo, hi])):
            raise ValueError("rates must be finite, one per coordinate (or a pair of such rows)")
        if np.any(lo > hi):
            raise ValueError("rates need r_lo <= r_hi")
        return lo, hi

    def flow_box(self, lo, hi, open_hi, u, duration) -> ModeFlowBox:
        """See :meth:`ModeFlowBounds.flow_box`."""
        if duration is None:
            raise ValueError("RateFlow is a continuous-time flow: it needs a duration")
        r_lo, r_hi = self._bounds(u)
        if lo.shape[1] != r_lo.size:
            raise ValueError(f"{r_lo.size} rates for states with {lo.shape[1]} coordinates")
        c_lo = np.array([_product_out(float(duration), r)[0] for r in r_lo])
        c_hi = np.array([_product_out(float(duration), r)[1] for r in r_hi])
        end_lo = _sum_out(lo, c_lo, c_lo)[0]
        end_hi = _sum_out(hi, c_hi, c_hi)[1]
        return ModeFlowBox(
            end_lo, end_hi, np.asarray(open_hi, bool).copy(),
            np.minimum(lo, end_lo), np.maximum(hi, end_hi),
        )  # fmt: skip

    def system(self, state_space, input_space=None):
        """The continuous-time system :math:`\\dot x = r(u)` with these rates (exact rates
        only)."""
        return _rate_system(self, state_space, input_space)

    def flow(self, x, u, t, w=None) -> np.ndarray:
        """The exact solution at time ``t`` on rows (exact rates only), for
        :attr:`HybridSystem.flows <ddma.core.HybridSystem>`."""
        return np.asarray(x, float) + float(t) * self._point_rates(x, u)

    def _point_rates(self, x, u):
        x = np.atleast_2d(np.asarray(x, float))
        U = np.zeros((len(x), 0)) if u is None else np.atleast_2d(np.asarray(u, float))
        out = np.empty_like(x)
        for i in range(len(x)):
            lo, hi = self._bounds(U[i] if len(U) == len(x) else U[0])
            if not np.array_equal(lo, hi):
                raise ValueError("rates known only between bounds have no single solution")
            out[i] = lo
        return out

    def assumptions(self) -> tuple:
        """That the rates are the true ones."""
        r = None if callable(self.rates) else [b.tolist() for b in self._bounds(None)]
        return (
            Assumption(
                "constant_rates",
                "the flow satisfies x' in [r_lo, r_hi]",
                parameters={} if r is None else {"r_lo": r[0], "r_hi": r[1]},
            ),
        )


class _RateField:
    """The vector field of a :class:`RateFlow` (picklable)."""

    def __init__(self, flow):
        self.flow = flow

    def __call__(self, x, u, w=None):
        return self.flow._point_rates(x, u)


def _rate_system(flow, state_space, input_space):
    from .statespace import ContinuousTimeSystem

    none = Box(np.zeros(0), np.zeros(0))
    return ContinuousTimeSystem(
        _RateField(flow), state_space, none if input_space is None else input_space
    )


class OracleFlow:
    """Bounds on a flow from a successor oracle of ddma
    (:class:`~ddma.core.oracles.SuccessorOracle`, ``box_image``) or from a system with
    ``successor_box`` (a discrete-time :class:`~ddma.core.LinearSystem`).

    ``tube(lo, hi, u) -> (tube_lo, tube_hi)``: boxes that hold every state at every time of
    the step, the start and the end included; needed for continuous-time modes. ddma does not
    check a tube, so without a ``tube_assumption`` that says why it is right, the guarantee
    lists it as an assumption that is not certified. ``assumption``: replaces the oracle's own.

    The oracle must be about the period of the step. A period it states (``tau``, or the
    ``period`` of its time domain) is compared; for one that states none, the agreement is
    listed as an assumption. Boxes are as exact as the oracle: those of a
    :class:`~ddma.core.LinearSystem` are not rounded outward."""

    def __init__(
        self,
        oracle,
        tube: Callable | None = None,
        assumption: Assumption | None = None,
        tube_assumption: Assumption | None = None,
    ):
        if not (hasattr(oracle, "box_image") or hasattr(oracle, "successor_box")):
            raise TypeError("OracleFlow needs box_image(lo, hi, u) or successor_box")
        self.oracle, self.tube, self._assumption = oracle, tube, assumption
        self._tube_assumption = tube_assumption
        self.margin = float(getattr(oracle, "margin", 0.0) or 0.0)
        self.sources = tuple(getattr(oracle, "sources", ()) or ())

    def flow_box(self, lo, hi, open_hi, u, duration) -> ModeFlowBox:
        """See :meth:`ModeFlowBounds.flow_box`; upper ends are taken as reached."""
        own = self.period
        if duration is not None and own is not None and float(own) != float(duration):
            raise ValueError(f"the oracle is about a step of {own}, not {duration}")
        U = np.tile(np.asarray(u, float).reshape(1, -1), (len(lo), 1))
        if hasattr(self.oracle, "box_image"):
            a, b = self.oracle.box_image(lo, hi, U)
        else:
            a, b = self.oracle.successor_box(lo, hi, U, U)
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.ndim == 3:  # a union of boxes: its hull
            a, b = a.min(axis=0), b.max(axis=0)
        t_lo = t_hi = None
        if self.tube is not None:
            t_lo, t_hi = (np.asarray(t, float) for t in self.tube(lo, hi, U))
        return ModeFlowBox(a, b, np.zeros(a.shape, bool), t_lo, t_hi)

    @property
    def period(self) -> float | None:
        """The period the oracle states, None when it states none."""
        own = getattr(self.oracle, "tau", None)
        if own is None:
            own = getattr(getattr(self.oracle, "time", None), "period", None)
        return None if own is None else float(own)

    def assumptions(self) -> tuple:
        """The oracle's assumption (for a system record: that it is the true one), and that of
        the tube."""
        if self._assumption is not None:
            out = (self._assumption,)
        elif hasattr(self.oracle, "assumption"):
            out = (self.oracle.assumption(),)
        else:
            text = "the one-step map of each mode is that of its system record"
            out = (Assumption("mode_dynamics", text),)
        if self.tube is None:
            return out
        if self.period is None:
            text = "the oracle bounds the flow over one period of the hybrid step"
            out += (Assumption("oracle_period", text),)
        if self._tube_assumption is not None:
            return out + (self._tube_assumption,)
        text = "the tube holds the state at every time of the step (given, not checked)"
        return out + (Assumption("mode_tube", text, certified=False),)


# -- sets against boxes ------------------------------------------------------------------
def _inside(lo, hi, S, margin: float = 0.0) -> np.ndarray:
    """Per row: True only if the closed box lies in ``S`` (exact for a box; None: the whole
    space; a union: in one member; a polyhedron: the largest value per row of ``H``, up to
    rounding to nearest)."""
    k = len(lo)
    if S is None:
        return np.ones(k, bool)
    if isinstance(S, UnionSet):
        return np.any([_inside(lo, hi, M, margin) for M in S.members], axis=0)
    if hasattr(S, "lo") and hasattr(S, "hi"):
        return boxes_inside(lo, hi, S.lo, S.hi, margin)
    if hasattr(S, "H") and hasattr(S, "k"):
        H, b = np.asarray(S.H, float), np.asarray(S.k, float)
        He = getattr(S, "H_eq", None)
        if He is not None and len(He):
            He, be = np.asarray(He, float), np.asarray(S.k_eq, float)
            H, b = np.vstack([H, He, -He]), np.concatenate([b, be, -be])
        with np.errstate(invalid="ignore"):
            up = np.where(H[None] > 0, H[None] * hi[:, None, :], H[None] * lo[:, None, :])
        up = np.where(H[None] == 0, 0.0, up).sum(axis=2)
        return np.all(up <= b, axis=1)
    raise TypeError(
        f"cannot check that a box lies in a {type(S).__name__}: use a Box, a Polytope or a "
        "UnionSet of them for regions, for guards of the controller and for safe sets"
    )


def _meets(lo, hi, open_hi, S) -> np.ndarray:
    """Per row: False only if the box misses ``S`` (exact for a box, else it may say True for
    a box that misses it)."""
    if S is None:
        return np.ones(len(lo), bool)
    if isinstance(S, UnionSet):
        return np.any([_meets(lo, hi, open_hi, M) for M in S.members], axis=0)
    if hasattr(S, "lo") and hasattr(S, "hi"):
        up = (hi > S.lo) | ((hi == S.lo) & ~(open_hi & (hi > lo)))
        return np.all((lo <= S.hi) & up, axis=1)
    if hasattr(S, "meets_boxes"):
        return np.asarray(S.meets_boxes(lo, hi), bool)
    return np.ones(len(lo), bool)


def _clip(lo, hi, open_hi, S):
    """A box that holds every point of the box in ``S``: cut to the box ``S`` (or to the hull
    of ``S`` when it has one). Only for rows that meet ``S``."""
    if S is None:
        return lo, hi, open_hi
    if not (hasattr(S, "lo") and hasattr(S, "hi")):
        try:
            S = S.box_hull()
        except (AttributeError, TypeError, ValueError):  # no hull: nothing to cut
            return lo, hi, open_hi
    a, b = np.maximum(lo, S.lo), np.minimum(hi, S.hi)
    b = np.maximum(a, b)
    return a, b, open_hi & (b == hi) & (a < b)


def _covered(lo, hi, sets) -> bool:
    """Whether the closed box ``[lo, hi]`` lies in the union of ``sets``. Exact when they are
    boxes: the box is cut along all their faces, and each open piece lies in one box or in
    none; a point left out would have a neighbourhood in the box left out, hence a piece."""
    a, b = lo[None], hi[None]
    flat = [M for S in sets for M in (S.members if isinstance(S, UnionSet) else (S,))]
    if any(bool(_inside(a, b, S)[0]) for S in flat):
        return True
    if any(S is None for S in flat):
        return True
    boxes = [S for S in flat if hasattr(S, "lo") and hasattr(S, "hi")]
    if not boxes:
        return False
    axes = []
    for j in range(len(lo)):
        cuts = np.unique(
            [lo[j], hi[j]] + [c for S in boxes for c in (S.lo[j], S.hi[j]) if lo[j] < c < hi[j]]
        )
        axes.append(list(zip(cuts[:-1], cuts[1:])) if len(cuts) > 1 else [(lo[j], hi[j])])
    grid = np.stack(np.meshgrid(*[np.arange(len(x)) for x in axes], indexing="ij"), -1)
    grid = grid.reshape(-1, len(lo))
    p_lo = np.stack([np.array([c[0] for c in x])[grid[:, j]] for j, x in enumerate(axes)], 1)
    p_hi = np.stack([np.array([c[1] for c in x])[grid[:, j]] for j, x in enumerate(axes)], 1)
    return bool(np.all(np.any([_inside(p_lo, p_hi, S) for S in boxes], axis=0)))


# -- the relation ------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ModeCellMembership:
    """:math:`Q = \\{((m, x), (m, q)) : x \\in X^m_q\\}` on the states of the hybrid system
    (:math:`x \\in \\mathrm{In}_m`; not tested here): same mode, and :math:`x` lies in cell
    :math:`q` of that mode's partition. State number: the mode's offset plus the cell's flat
    index."""

    partitions: tuple
    offsets: tuple
    name: str = field(default="mode_cell_membership", init=False)

    def abstract_state(self, x_c) -> int:
        """The number of the state (mode, cell) of ``(m, x)``; ValueError outside the
        partition."""
        m, x = int(x_c[0]), np.atleast_2d(np.asarray(x_c[1], dtype=float))
        q = np.asarray(self.partitions[m].index_of(x)).reshape(-1) + self.offsets[m]
        return int(q[0]) if np.ndim(x_c[1]) <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """Whether ``(m, x)`` is related to the abstract state ``x_a``."""
        try:
            return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))
        except (ValueError, IndexError):
            return False

    def to_dict(self) -> dict:
        """Plain-data form."""
        shapes = [[int(k) for k in p.shape] for p in self.partitions]
        return {"type": "witness", "name": self.name, "shapes": shapes}


@dataclass(frozen=True, eq=False)
class JumpInputPoints:
    """Abstract input :math:`p` is answered by the single row :math:`(a, u)` in row ``p`` of
    ``rows``: :math:`a = 0` for no jump, :math:`a = e + 1` for jump number :math:`e`
    (:class:`~ddma.core.HybridInputs`)."""

    rows: Any
    name: str = field(default="jump_input_points", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one-point set of row ``u_a``."""
        return FiniteSet(self.rows[int(u_a)][None, :])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_inputs": int(len(self.rows))}


#: why a pair is disabled (:attr:`HybridAbstraction.reason`)
REASONS = (
    "possible",
    "the jump does not start in this mode, or the cell is not in its guard",
    "the input is not in the input set of the mode",
    "the state could leave the region of its mode",
    "the surroundings could jump during the step",
    "the surroundings could jump in the same step as the controller",
    "disabled by restrict",
)


class _Visits(NamedTuple):
    """Boxes the state may pass, beside the states at the step instants: ``pair`` (r,),
    ``between`` (r,) (True: a tube, False: a side of a jump), ``lo``, ``hi`` lists per row's
    mode."""

    pair: np.ndarray
    between: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


@dataclass(frozen=True, eq=False)
class HybridAbstraction:
    """The finite model of a :class:`~ddma.core.HybridStep`
    (:func:`build_hybrid_abstraction`). :func:`ddma.safety` and :func:`ddma.reach_avoid` read
    it as any finite system.

    - ``step``: the hybrid step; ``partitions``: one per mode;
    - ``rows`` (|P|, 1 + n_u): the inputs :math:`(a, u)`;
    - ``transitions``: the finite system on state numbers;
    - ``reason`` (|Q|, |P|): why a pair is disabled, an index into :attr:`reasons`;
    - ``visits``: per mode, the boxes passed during the steps (None when not kept).
    """

    step: HybridStep
    partitions: tuple
    rows: np.ndarray
    transitions: ExplicitTransitions
    reason: np.ndarray
    guarantee: Guarantee
    visits: tuple | None = None
    inside: str = "refuse"

    #: the meaning of the entries of ``reason``
    reasons = REASONS

    @property
    def relation(self):
        """The feedback refinement relation (:class:`ModeCellMembership`)."""
        return self.guarantee.claim.relation

    @property
    def offsets(self) -> np.ndarray:
        """First state number of each mode, and the number of states at the end."""
        return _offsets(self.partitions)

    @property
    def n_states(self) -> int:
        """Number of pairs (mode, cell)."""
        return int(self.transitions.n_states)

    @property
    def n_inputs(self) -> int:
        """Number of pairs (jump order, input point)."""
        return int(self.transitions.n_inputs)

    def finite_transitions(self) -> ExplicitTransitions:
        """The finite system (:func:`ddma.core.as_finite`)."""
        return self.transitions

    def state_of(self, m, x) -> int:
        """The state number of ``(m, x)``; ``m`` a mode number or name."""
        return self.relation.witness.abstract_state((self.step.hybrid.modes.index(m), x))

    def cell_of(self, q: int) -> tuple:
        """``(m, lo, hi)``: mode and cell corners of state number ``q``."""
        m = int(np.searchsorted(self.offsets, int(q), side="right") - 1)
        lo, hi = self.partitions[m].cell_boxes([int(q) - self.offsets[m]])
        return m, lo[0], hi[0]

    def states_inside(self, sets) -> np.ndarray:
        """Mask of the states whose cell lies in the set given for its mode: one set for all
        modes, or a sequence with one per mode (None: no condition)."""
        sets = _per_mode(sets, len(self.partitions))
        parts = []
        for X, S in zip(self.partitions, sets):
            lo, hi = X.cell_boxes(np.arange(X.n_cells))
            parts.append(_inside(lo, hi, S))
        return np.concatenate(parts)

    def restrict(self, safe, visits: str = "jump_sides") -> tuple:
        """``(model, scope)``: the model without the pairs whose steps could leave ``safe``
        between two step instants, and the :class:`~ddma.core.TimeScope` a safety guarantee
        for ``safe`` then has.

        ``safe``: as in :meth:`states_inside`. ``visits``: ``"end"`` (nothing is disabled),
        ``"jump_sides"`` (the states just before and just after every jump are checked) or
        ``"all_times"`` (the whole way; continuous-time modes). The states at the step
        instants themselves are the business of the controller:
        ``ddma.safety(model, model.states_inside(safe))``. Fewer pairs keep the feedback
        refinement (Reissig et al. 2017, Def. V.2 speaks of enabled inputs only
        [elementary])."""
        if visits not in ("end", "jump_sides", "all_times"):
            raise ValueError("visits must be 'end', 'jump_sides' or 'all_times'")
        time = self.step.time
        if visits == "end":
            from .timedomain import time_scope

            return self, time_scope(time)
        if visits == "all_times" and self.step.hybrid.discrete:
            raise ValueError("discrete-time modes have no times between their steps")
        if self.visits is None:
            raise ValueError("built with keep_visits=False: the boxes on the way are not kept")
        en = np.asarray(self.transitions.enabled_mask, bool)
        bad = np.zeros(en.size, bool)
        for v, S in zip(self.visits, _per_mode(safe, len(self.partitions))):
            use = ~v.between if visits == "jump_sides" else np.ones(len(v.pair), bool)
            bad[v.pair[use]] |= ~_inside(v.lo[use], v.hi[use], S)
        off = bad.reshape(en.shape) & en
        reason = np.where(off, REASONS.index("disabled by restrict"), self.reason)
        ptr, idx = self.transitions.rows()
        out = replace(
            self,
            transitions=ExplicitTransitions(en & ~off, ptr, idx, check=False),
            reason=reason.astype(np.int8),
        )
        if visits == "all_times":
            return out, TimeScope("all_times")
        return out, TimeScope(
            "jump_sides", getattr(time, "period", None), getattr(time, "sampled_from", None)
        )

    def as_abstraction(self):
        """The record view, an :class:`~ddma.core.Abstraction` from the hybrid step to the
        finite system, with :attr:`relation` and :attr:`guarantee`."""
        from .abstractions import Abstraction, Method

        params = {
            "cells": [[int(k) for k in p.shape] for p in self.partitions],
            "n_inputs": self.n_inputs,
            "rule": self.step.rule.to_dict(),
            "inside": self.inside,
        }
        abstract = FiniteTransitionSystem(model=self.transitions, time=self.step.time)
        method = Method("ddma.hybrid", tuple(self.guarantee.sources), params)
        return Abstraction(self.step, abstract, self.relation, (self.guarantee,), method)


def _offsets(partitions) -> np.ndarray:
    return np.concatenate([[0], np.cumsum([int(p.n_cells) for p in partitions])])


def _per_mode(sets, n: int) -> tuple:
    if isinstance(sets, (list, tuple)):
        if len(sets) != n:
            raise ValueError(f"give one set, or one per mode ({n})")
        return tuple(sets)
    return (sets,) * n


# -- the builder -------------------------------------------------------------------------
def build_hybrid_abstraction(
    step: HybridStep,
    partitions,
    inputs=None,
    flows=None,
    *,
    inside: str = "refuse",
    keep_visits: bool = True,
) -> HybridAbstraction:
    """The finite model of a hybrid step (module docstring; R-0181, new, unproven).

    Parameters
    ----------
    step : the :class:`~ddma.core.HybridStep` (a rule of fixed length with one jump at most).
    partitions : a :class:`~ddma.RectangularPartition` per mode, or one for all modes; each
        must cover the region of its mode (:class:`~ddma.UnboundedGrid` covers a region
        without end). Cells are cut to a region that is a box. Cells of different sizes
        (:class:`~ddma.AdaptiveBoxPartition`, :class:`~ddma.BoxPartition`) work too: the
        relation "x lies in the cell, same mode" asks for a partition into boxes only.
    inputs : the input points (k, n_u), shared by the modes; a pair is enabled only where the
        point lies in the input set of the mode that flows. None when ``n_u = 0``.
    flows : a :class:`ModeFlowBounds` per mode, or one for all modes. Default for discrete-time
        modes with ``successor_box``: :class:`OracleFlow` of each mode.
    inside : what to do when a region could be left, or the surroundings could jump, inside a
        step: ``"refuse"`` disables the pair, ``"tubes"`` computes the jump of the
        surroundings (continuous-time modes). Even then a pair is disabled when a region can
        be left at a point where no single jump of the surroundings is open.
    keep_visits : keep the boxes passed on the way, for :meth:`HybridAbstraction.restrict`.

    Raises ``ValueError`` when, in a step the model would allow, a jump of the surroundings
    could be followed by another one: at most one jump per step is covered. (With
    ``"refuse"`` in continuous time no pair allows even one, so it does not arise.)
    """
    return _Builder(step, partitions, inputs, flows, inside, keep_visits).build()


class _Builder:
    def __init__(self, step, partitions, inputs, flows, inside, keep_visits):
        if not isinstance(step, HybridStep):
            raise TypeError("build_hybrid_abstraction needs a HybridStep")
        H, rule = step.hybrid, step.rule
        if not _RULES[rule.order][0] or rule.order not in ("jump_first", "flow_first"):
            raise NotImplementedError(
                f"the general builder has no steps {rule.order!r}: {_RULES[rule.order][1]}"
            )
        if int(rule.max_jumps) != 1:
            raise NotImplementedError("only one jump per step is built (max_jumps=1)")
        for e in H.jumps:
            if e.chosen_by not in ("control", "environment"):
                raise NotImplementedError(
                    f"jumps chosen by {e.chosen_by!r} are not built: {_CHOOSERS[e.chosen_by][1]}"
                )
            if e.reset is not None and not hasattr(e.reset, "box_image"):
                raise TypeError("the finite model needs resets with box_image (AffineReset)")
        if inside not in ("refuse", "tubes"):
            raise ValueError("inside must be 'refuse' or 'tubes'")
        self.step, self.H, self.inside = step, H, inside
        self.first = rule.order == "jump_first"
        self.tau = None if H.discrete else float(rule.period)
        n = H.modes.n
        self.parts = _per_mode(partitions, n)
        for m, (X, R) in enumerate(zip(self.parts, H.regions)):
            if not getattr(X, "cells_are_boxes", False) or not hasattr(X, "cell_boxes"):
                raise TypeError("the cells of the partitions must be boxes (cells_are_boxes)")
            _check_fills(X, f"mode {H.modes.name(m)}")
            h = R if hasattr(R, "lo") and hasattr(R, "hi") else R.box_hull()
            if np.any(np.asarray(h.lo) < X.lo) or np.any(np.asarray(h.hi) > X.hi):
                raise ValueError(
                    f"the partition of mode {H.modes.name(m)} does not cover the mode's region "
                    "(give smaller regions, or an UnboundedGrid)"
                )
        self.offsets = _offsets(self.parts)
        if flows is None:
            if not (H.discrete and all(hasattr(s, "successor_box") for s in H.systems)):
                raise ValueError("give the bounds on the flow of each mode (flows=...)")
            flows = tuple(OracleFlow(s) for s in H.systems)
        self.flows = _per_mode(flows, n)
        if inputs is None:
            if H.n_u:
                raise ValueError(f"give the input points (k, {H.n_u})")
            pts = np.zeros((1, 0))
        else:
            pts = np.asarray(getattr(inputs, "points", inputs), dtype=float)
            pts = pts.reshape(-1, H.n_u) if pts.ndim <= 1 else pts
            if pts.shape[1] != H.n_u or not len(pts):
                raise ValueError(f"input points must be rows of {H.n_u} numbers")
        self.pts = pts
        self.point_ok = np.ones((n, len(pts)), bool)
        if H.n_u:
            for m, s in enumerate(H.systems):
                self.point_ok[m] = np.asarray(s.input_space.contains(pts), bool).reshape(-1)
                if H.input_space is not None:
                    self.point_ok[m] &= np.asarray(H.input_space.contains(pts), bool).reshape(-1)
            if not self.point_ok.any(axis=0).all():
                bad = pts[~self.point_ok.any(axis=0)][0].tolist()
                raise ValueError(f"input point {bad} is not an input of any mode")
        self.env = [
            [i for i, e in enumerate(H.jumps) if e.source == m and e.chosen_by == "environment"]
            for m in range(n)
        ]
        self.orders = step.input_space.orders
        self.n_p = len(self.orders) * len(pts)
        self.reason = np.zeros((int(self.offsets[-1]), self.n_p), np.int8)
        self.succ = []  # (pairs, target mode, first, last): index boxes on a grid
        self.succ_cells = []  # (pairs, target states): cells that form no grid
        self.twice = []  # (pairs, jump after which another one could follow)
        self.keep_visits = keep_visits
        # discrete-time modes: two jumps of the surroundings at one instant, unless excluded
        self.count_twice = (
            H.discrete and rule.environment == "anytime" and not H.one_jump_per_instant
        )
        self.seen = [[] for _ in range(n)]

    # -- small helpers --
    def _flow(self, m, B, j):
        """ModeFlowBox of the boxes ``B = (lo, hi, open_hi)`` in mode ``m`` under point ``j``."""
        F = self.flows[m].flow_box(*B, self.pts[j], self.tau)
        if self.tau is not None and F.tube_lo is None:
            raise ValueError(
                f"mode {self.H.modes.name(m)}: the bounds give no tube, so it is not known "
                "where the state is during the step (OracleFlow(oracle, tube=...))"
            )
        if self.tau is None:
            F = F._replace(tube_lo=None, tube_hi=None)
        else:
            # the end belongs to the tube; the margin of the end box is not the tube's
            a, b = (F.lo, F.hi) if not self._margin(m) else unwiden(F.lo, F.hi, self._margin(m))
            F = F._replace(tube_lo=np.minimum(F.tube_lo, a), tube_hi=np.maximum(F.tube_hi, b))
        if any(np.any(np.isnan(a)) for a in F if a is not None):
            raise ValueError("a bound on the flow is not a number")
        return F

    def _margin(self, m):
        return float(getattr(self.flows[m], "margin", 0.0) or 0.0)

    def _in_region(self, m, lo, hi, margin=0.0):
        return _inside(lo, hi, self.H.regions[m], margin)

    def _path_ok(self, m, F):
        """The state stays in the region of ``m``: over the tube, or at the end when there are
        no times between."""
        ok = self._in_region(m, F.lo, F.hi, self._margin(m))
        if F.tube_lo is not None:
            ok &= self._in_region(m, F.tube_lo, F.tube_hi)
        return ok

    def _reset(self, e, B, margin=0.0):
        """``(boxes after jump e, inside the target's region)``."""
        j = self.H.jumps[e]
        lo, hi, op = B
        if j.reset is not None:
            a, b = (np.asarray(t, float) for t in j.reset.box_image(lo, hi))
            f = getattr(j.reset, "open_image", None)
            op = np.zeros(a.shape, bool) if f is None else np.asarray(f(op), bool)
            lo, hi, margin = a, b, 0.0
        return (lo, hi, op), self._in_region(j.target, lo, hi, margin)

    def _env_meets(self, m, lo, hi, op=None):
        """Whether some jump of the surroundings is open in the boxes, in mode ``m``."""
        op = np.zeros(lo.shape, bool) if op is None else op
        out = np.zeros(len(lo), bool)
        for e in self.env[m]:
            out |= _meets(lo, hi, op, self.H.jumps[e].guard)
        return out

    def _add(self, pair, m, lo, hi, op):
        """The cells of mode ``m`` that meet the boxes are successors of the pairs."""
        X = self.parts[m]
        if not isinstance(X, RectangularPartition):
            lo, hi = np.clip(lo, X.lo, X.hi), np.clip(hi, X.lo, X.hi)
            ptr, idx = boxes_to_cells(X, lo, hi, open_hi=op)
            self.succ_cells.append((np.repeat(pair, np.diff(ptr)), self.offsets[m] + idx))
            return
        first, last = X.box_to_cells(lo, hi)
        for i in range(X.ndim):  # an upper end that is not reached opens no new cell
            up = X.search(i, hi[:, i], "left") - 1
            last[:, i] = np.where(op[:, i], np.minimum(last[:, i], up), last[:, i])
        self.succ.append((pair, m, first, np.maximum(first, last)))

    def _see(self, pair, m, lo, hi, between):
        if self.keep_visits and len(pair):
            self.seen[m].append((pair, np.full(len(pair), between), lo, hi))

    def _see_tube(self, pair, m, F):
        if F.tube_lo is not None:
            self._see(pair, m, F.tube_lo, F.tube_hi, True)

    # -- the pairs --
    def build(self) -> HybridAbstraction:
        for m, X in enumerate(self.parts):
            lo, hi = X.cell_boxes(np.arange(X.n_cells))
            op = hi < X.hi  # the uppermost cells are closed
            R = self.H.regions[m]
            exists = _meets(lo, hi, op, R)
            if hasattr(R, "lo") and hasattr(R, "hi"):  # only states of the region count
                lo, hi, op = _clip(lo, hi, op, R)
            cells = np.flatnonzero(exists)
            self.reason[self.offsets[m] : self.offsets[m + 1]][~exists] = 3
            B = (lo[cells], hi[cells], op[cells])
            for ia, a in enumerate(self.orders):
                for j in range(len(self.pts)):
                    p = ia * len(self.pts) + j
                    why = self._pairs(m, a, j, B, (self.offsets[m] + cells) * self.n_p + p)
                    self.reason[self.offsets[m] + cells, p] = why
        return self._finish()

    def _pairs(self, m, a, j, B, pair):
        """Reasons (0: possible) of the pairs of the cells ``B`` of mode ``m`` with jump order
        ``a`` and input point ``j``; successors and visits are added for all pairs and dropped
        at the end for the disabled ones."""
        why = np.zeros(len(pair), np.int8)

        def refuse(ok, code):
            why[(why == 0) & ~ok] = code

        if a == 0:
            refuse(np.full(len(pair), self.point_ok[m, j]), 2)
            if why.all():
                return why
            if not self.step.instants_only:
                self._stay_anytime(m, j, B, pair, refuse)
            elif self.first:
                self._stay_event_first(m, j, B, pair, refuse)
            else:
                self._stay_event_last(m, j, B, pair, refuse)
            return why
        e = a - 1
        jump = self.H.jumps[e]
        if jump.source != m:
            why[:] = 1
            return why
        flows_in = jump.target if self.first else m
        refuse(np.full(len(pair), self.point_ok[flows_in, j]), 2)
        if why.all():
            return why
        (self._ordered_first if self.first else self._ordered_last)(m, e, j, B, pair, refuse, why)
        return why

    def _ordered_first(self, m, e, j, B, pair, refuse, why):
        """The controller's jump, then flow in the target mode."""
        t = self.H.jumps[e].target
        refuse(_inside(B[0], B[1], self.H.jumps[e].guard), 1)
        refuse(~self._env_meets(m, *B), 5)
        live = why == 0  # bounds are asked only for boxes the state can be in
        r, ok = self._reset(e, tuple(b[live] for b in B))
        refuse(self._spread(live, ok), 3)
        r, live = tuple(b[ok] for b in r), why == 0
        F = self._flow(t, r, j)
        refuse(self._spread(live, self._path_ok(t, F)), 3)
        if self.step.instants_only:
            meets = self._env_meets(t, *r)
        else:
            meets = self._env_meets(t, F.tube_lo, F.tube_hi)
        refuse(self._spread(live, ~meets), 5)
        self._see(pair[live], m, B[0][live], B[1][live], False)
        self._see(pair[live], t, r[0], r[1], False)
        self._see_tube(pair[live], t, F)
        self._add(pair[live], t, F.lo, F.hi, F.open_hi)

    def _ordered_last(self, m, e, j, B, pair, refuse, why):
        """Flow, then the controller's jump."""
        t = self.H.jumps[e].target
        F = self._flow(m, B, j)
        refuse(self._path_ok(m, F), 3)
        refuse(_inside(F.lo, F.hi, self.H.jumps[e].guard, self._margin(m)), 1)
        if self.step.instants_only:
            refuse(~self._env_meets(m, F.lo, F.hi, F.open_hi), 5)
        else:
            refuse(~self._env_meets(m, F.tube_lo, F.tube_hi), 5)
        self._see_tube(pair, m, F)
        live = why == 0
        E = tuple(b[live] for b in F[:3])
        r, ok = self._reset(e, E, self._margin(m))
        refuse(self._spread(live, ok), 3)
        refuse(self._spread(live, ~self._env_meets(t, *r)), 5)
        self._see(pair[live], m, E[0], E[1], False)
        self._see(pair[live], t, r[0], r[1], False)
        self._add(pair[live], t, *r)

    def _event(self, m, e, B, pair, refuse, margin=0.0):
        """Jump ``e`` of the surroundings from the boxes ``B``: ``(pairs, boxes after it)`` for
        the rows where it is open and lands in the target's region (the others are refused)."""
        jump = self.H.jumps[e]
        hit = _meets(*B, jump.guard)
        E = _clip(*(b[hit] for b in B), jump.guard)
        r, ok = self._reset(e, E, margin)
        refuse(self._spread(hit, ok), 3)
        at = np.flatnonzero(hit)[ok]
        r = tuple(b[ok] for b in r)
        self._see(pair[at], m, E[0][ok], E[1][ok], False)
        self._see(pair[at], jump.target, r[0], r[1], False)
        if self.count_twice:  # at the same instant
            self.twice.append((pair[at][self._env_meets(jump.target, *r)], e))
        return at, r

    def _event_flow(self, e, at, r, j, n, refuse):
        """The flow after jump ``e`` of the surroundings, from the boxes ``r`` of rows ``at``."""
        t = self.H.jumps[e].target
        rows = np.zeros(n, bool)
        rows[at] = True
        refuse(~rows | self.point_ok[t, j], 2)
        if not self.point_ok[t, j]:
            return None
        G = self._flow(t, r, j)
        refuse(self._spread(rows, self._path_ok(t, G)), 3)
        return G

    def _stay_event_first(self, m, j, B, pair, refuse):
        """No order; the surroundings may jump at the start of the step; then flow."""
        F = self._flow(m, B, j)
        refuse(self._path_ok(m, F), 3)
        self._see_tube(pair, m, F)
        self._add(pair, m, F.lo, F.hi, F.open_hi)
        for e in self.env[m]:
            t = self.H.jumps[e].target
            at, r = self._event(m, e, B, pair, refuse)
            G = self._event_flow(e, at, r, j, len(pair), refuse) if len(at) else None
            if G is not None:
                self._see_tube(pair[at], t, G)
                self._add(pair[at], t, G.lo, G.hi, G.open_hi)

    def _stay_event_last(self, m, j, B, pair, refuse):
        """No order; flow; then the surroundings may jump. A discrete-time flow may end outside
        the region where jumps are open: then one of them is taken."""
        F = self._flow(m, B, j)
        E = F[:3]
        stays = self._path_ok(m, F)
        if self.tau is None and self.env[m]:
            sets = [self.H.regions[m]] + [self.H.jumps[e].guard for e in self.env[m]]
            for i in np.flatnonzero(~stays):
                stays[i] = _covered(F.lo[i], F.hi[i], sets)
        refuse(stays, 3)
        self._see_tube(pair, m, F)
        here = _meets(*E, self.H.regions[m])
        if here.any():
            self._add(pair[here], m, *_clip(*(b[here] for b in E), self.H.regions[m]))
        for e in self.env[m]:
            at, r = self._event(m, e, E, pair, refuse, self._margin(m))
            if len(at):
                self._add(pair[at], self.H.jumps[e].target, *r)

    def _stay_anytime(self, m, j, B, pair, refuse):
        """No order; the surroundings may jump at any time of the step."""
        F = self._flow(m, B, j)
        path = self._path_ok(m, F)
        T = (F.tube_lo, F.tube_hi, np.zeros(F.lo.shape, bool))
        if self.inside == "refuse":
            refuse(path, 3)
            refuse(~self._env_meets(m, *T), 4)
            self._see_tube(pair, m, F)
            self._add(pair, m, F.lo, F.hi, F.open_hi)
            return
        region = self.H.regions[m]
        boxy = hasattr(region, "lo") and hasattr(region, "hi")
        if boxy:  # where the region is left, a jump of the surroundings must be open
            T = _clip(*T, region)
            for i in range(F.lo.shape[1]):
                for wall, out in ((region.lo[i], F.tube_lo[:, i] < region.lo[i]),
                                  (region.hi[i], F.tube_hi[:, i] > region.hi[i])):  # fmt: skip
                    if not (out & ~path).any():
                        continue
                    a, b = T[0].copy(), T[1].copy()
                    a[:, i] = b[:, i] = wall
                    open_ = np.zeros(len(a), bool)
                    for e in self.env[m]:
                        open_ |= _inside(a, b, self.H.jumps[e].guard)
                    refuse(path | ~out | open_, 3)
        else:
            refuse(path, 3)
        self._see(pair, m, T[0], T[1], True)
        E = (F.lo, F.hi, F.open_hi)
        here = _meets(*E, region)
        if here.any():
            self._add(pair[here], m, *_clip(*(b[here] for b in E), region))
        for e in self.env[m]:
            t = self.H.jumps[e].target
            at, r = self._event(m, e, T, pair, refuse)
            G = self._event_flow(e, at, r, j, len(pair), refuse) if len(at) else None
            if G is not None:
                self.twice.append((pair[at][self._env_meets(t, G.tube_lo, G.tube_hi)], e))
                self._see_tube(pair[at], t, G)
                self._add(pair[at], t, G.tube_lo, G.tube_hi, np.zeros(G.lo.shape, bool))

    @staticmethod
    def _spread(hit, ok):
        """``ok`` of the rows ``hit``, True elsewhere."""
        out = np.ones(len(hit), bool)
        out[hit] = ok
        return out

    def _finish(self) -> HybridAbstraction:
        enabled = self.reason == 0
        on = enabled.reshape(-1)
        names = self.H.modes.name
        for pairs, e in self.twice:
            bad = pairs[on[pairs]]
            if len(bad):
                q, p = divmod(int(bad[0]), self.n_p)
                j = self.H.jumps[e]
                m = int(np.searchsorted(self.offsets, q, side="right") - 1)
                lo, hi = self.parts[m].cell_boxes([q - self.offsets[m]])
                raise ValueError(
                    "the surroundings could jump twice in one step, and at most one jump per "
                    f"step is covered: from mode {names(m)}, cell [{lo[0].tolist()}, "
                    f"{hi[0].tolist()}], input {p}, the jump to mode {names(j.target)} can be "
                    "followed by another one in the same step. Use a shorter period, or "
                    "environment='step_instants' if they jump at the step instants only and "
                    "at most once at each"
                )
        ptr, idx = self._rows(on)
        T = ExplicitTransitions(enabled, ptr, idx)
        rows = np.array([np.concatenate([[a], u]) for a in self.orders for u in self.pts])
        visits = None
        if self.keep_visits:
            visits = tuple(self._visits(m, on) for m in range(len(self.parts)))
        return HybridAbstraction(
            self.step, self.parts, rows, T, self.reason, self._guarantee(rows), visits, self.inside
        )

    def _rows(self, on):
        """Compressed rows: per enabled pair the sorted state numbers of its successors."""
        n_q = int(self.offsets[-1])
        keys = [np.zeros(0, np.int64)]
        for pair, m, first, last in self.succ:
            use = on[pair]
            pair, first, last = pair[use], first[use], last[use]
            widths = last - first + 1
            size = np.prod(widths, axis=1)
            at = np.repeat(np.arange(len(pair)), size)
            k = np.arange(len(at)) - np.repeat(np.cumsum(size) - size, size)
            cell = np.zeros(len(at), np.int64)
            step = 1
            for i in range(first.shape[1] - 1, -1, -1):
                k, r = np.divmod(k, widths[at, i])
                cell += (first[at, i] + r) * step
                step *= self.parts[m].shape[i]
            keys.append(pair[at].astype(np.int64) * n_q + self.offsets[m] + cell)
        for pair, state in self.succ_cells:
            use = on[pair]
            keys.append(pair[use].astype(np.int64) * n_q + state[use])
        key = np.unique(np.concatenate(keys))
        pair, idx = np.divmod(key, n_q)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(pair, minlength=len(on)))])
        return ptr, idx

    def _visits(self, m, on):
        n = self.parts[m].ndim
        got = self.seen[m]
        if not got:
            none = np.zeros((0, n))
            return _Visits(np.zeros(0, np.int64), np.zeros(0, bool), none, none)
        v = _Visits(*(np.concatenate([g[i] for g in got]) for i in range(4)))
        return _Visits(*(a[on[v.pair]] for a in v))

    def _guarantee(self, rows) -> Guarantee:
        from .relations import Relation

        witness = ModeCellMembership(self.parts, tuple(int(o) for o in self.offsets[:-1]))
        relation = Relation(
            "feedback_refinement", "concrete", witness=witness, interface=JumpInputPoints(rows)
        )
        assumptions, sources = [], [HYBRID_SOURCE, FRR_SOURCE]
        for f in dict.fromkeys(self.flows):
            assumptions += f.assumptions()
            sources += [c for c in getattr(f, "sources", ()) if c not in sources]
        assumptions += self.step.rule.assumptions(self.H)
        return Guarantee(
            RelationHolds(relation),
            tuple(assumptions),
            sources=tuple(sources),
            results=(HYBRID_RESULT,),
            note="finite model of a hybrid system with steps of fixed length: a pair is enabled "
            "only if every run over the step makes at most one jump and stays in the regions (a "
            "discrete-time flow may end outside its region where it must then jump)",
        )
