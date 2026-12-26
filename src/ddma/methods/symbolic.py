"""Model-based grid abstractions from growth bounds (Reissig, Weber, Rungger 2017).

The concrete system is the time-``tau`` sampled version of

.. math:: \\dot x \\in f(x, u) + W, \\qquad W = [-\\bar w, \\bar w],

with inputs held constant over the period ([reissig2017feedback], eq. (22), Def. VIII.1). A
*growth bound* ``beta(r, u)`` (Def. VIII.2) bounds, componentwise, how far a perturbed
solution from a state within ``r`` of ``p`` ends up from the unperturbed solution from
``p``: :math:`|\\xi(\\tau) - \\varphi(\\tau, p, u)| \\le \\beta(|\\xi(0) - p|, u)`. Given one,
the grid abstraction has a transition from cell ``q`` (centre ``c``, half-widths ``r``)
under input ``u`` to every cell met by the box
:math:`\\varphi(\\tau, c, u) + [-\\beta(r, u), \\beta(r, u)]` (Def. VIII.3, eq. (24)), and
the sampled system is related to it by the feedback refinement relation
"x lies in the cell" (Thm. VIII.4).

:class:`LipschitzGrowthBound` is the growth bound of Thm. VIII.5,

.. math:: \\beta(r, u) = e^{L(u) \\tau} r + \\int_0^\\tau e^{L(u) s} \\bar w \\, ds,

for a matrix :math:`L(u)` with :math:`L_{ii}(u) \\ge \\partial_i f_i(x, u)` and
:math:`L_{ij}(u) \\ge |\\partial_j f_i(x, u)|` (:math:`i \\ne j`) on a convex set that
contains every solution from the cells over :math:`[0, \\tau]`; :func:`lipschitz_matrix`
builds it from Jacobian bounds. :func:`build_abstraction` builds the grid abstraction for
any growth bound (any over-approximation of the attainable sets of the form
"centre successor plus a radius", Sec. VIII-C remark), so other growth bounds (estimated
ones, or the scalar bound of :func:`flow_bound_growth`) plug in unchanged.

:func:`build_box_abstraction` is the same construction for any box over-approximation of the
one-step reachable set of a cell (``box_image(lo, hi, u)``), for example the two-point bound
of mixed-monotone systems in :mod:`ddma.methods.mixed_monotone` (Coogan and Arcak 2015, Thm. 2);
a union of boxes (a disturbance set made of several boxes) is allowed.

**Cells of any size and place** (roadmap M3.2): both builders also take a partition into boxes
that is not a grid (:class:`ddma.AdaptiveBoxPartition`, :class:`ddma.BoxPartition`), so that a
corner of the space gets small cells and the rest stays coarse. Def. VIII.3 asks for a cover by
non-empty closed hyper-intervals (i) and uses the centre and the half-widths of each one (iii),
not equal sizes, so Thm. VIII.4 covers this case as it does a uniform grid (outside the box a
pair is disabled instead of using overflow cells, as for every grid here). The successor cells
of each pair are then stored one by one (:attr:`GridAbstraction.succ_ptr`), since they form no
index box.

Periodic coordinates (Thm. VIII.7, e.g. an angle) are an option of :func:`build_abstraction`
(``periodic``). Not yet covered (see docs/methods/reissig2017.md): measurement errors
(Sec. VI-B), finer covers of a cell (remark after Thm. VIII.4), periodic axes on
non-uniform grids (``AdaptiveBoxPartition(grid)`` takes them).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

from ..core import Assumption, Citation, Guarantee, RelationHolds
from ..core.exponential import ExponentialOutOfRange, linear_flow, rounding_margin
from ..core.sets import boxes_inside

__all__ = [
    "GridAbstraction",
    "LipschitzGrowthBound",
    "build_abstraction",
    "build_box_abstraction",
    "flow_bound_growth",
    "grid_partition",
    "lipschitz_matrix",
]

REISSIG = "reissig2017feedback"
FRR_SOURCE = Citation(REISSIG, "Defs. VIII.2, VIII.3, Thm. VIII.4")
GROWTH_SOURCE = Citation(REISSIG, "Thm. VIII.5 (growth bound from a Lipschitz matrix)")
PERIODIC_SOURCE = Citation(REISSIG, "Thm. VIII.7 (periodic dynamics)")

UNEVEN_PERIODIC = (
    "periodic axes need a uniform grid, or cells that form no grid: AdaptiveBoxPartition(grid) "
    "takes a grid with uneven edges"
)

# relative outward margin on computed radii and on cell half-widths (floating-point rounding
# of the matrix exponential, and cell lookup placing x a few ulp outside its cell)
_MARGIN = 1e-9


def lipschitz_matrix(A_lo, A_hi) -> np.ndarray:
    """The matrix :math:`L` of [reissig2017feedback], Thm. VIII.5, from bounds
    ``A_lo <= df/dx <= A_hi`` (elementwise, (n, n)) on the Jacobian of the vector field in
    the state: :math:`L_{ii} = (A_{hi})_{ii}` and
    :math:`L_{ij} = \\max(|(A_{lo})_{ij}|, |(A_{hi})_{ij}|)` for :math:`i \\ne j`.

    The bounds must hold on a convex set that contains every solution from the cells over
    one sampling period (the a priori enclosure :math:`K'` of the theorem)."""
    A_lo = np.asarray(A_lo, float)
    A_hi = np.asarray(A_hi, float)
    if A_lo.ndim != 2 or A_lo.shape[0] != A_lo.shape[1] or A_lo.shape != A_hi.shape:
        raise ValueError(
            f"A_lo and A_hi must be square and of the same shape, got {A_lo.shape}, {A_hi.shape}"
        )
    if np.any(A_lo > A_hi) or np.any(np.isnan(A_lo)) or np.any(np.isnan(A_hi)):
        raise ValueError("A_lo must not exceed A_hi")
    L = np.maximum(np.abs(A_lo), np.abs(A_hi))
    np.fill_diagonal(L, np.diag(A_hi))
    return L


class LipschitzGrowthBound:
    """Growth bound of [reissig2017feedback], Thm. VIII.5:
    :math:`\\beta(r, u) = e^{L(u)\\tau} r + \\int_0^\\tau e^{L(u)s}\\bar w\\,ds`.

    - ``L``: an (n, n) array, or a function ``L(u) -> (n, n)`` of one input point. Its
      off-diagonal entries must be nonnegative (then :math:`e^{L\\tau} \\ge 0` and
      :math:`\\beta` is increasing in ``r``); the diagonal may be negative.
    - ``tau``: the sampling period.
    - ``w_bar``: half-widths of the disturbance set :math:`W = [-\\bar w, \\bar w]` (length n;
      default 0). For :math:`W = [w_{lo}, w_{hi}]`, shift ``f`` by the centre of ``W``
      and pass the half-widths.
    - ``origin``: where ``L`` comes from; ``certified``: whether ``L`` is known to satisfy
      the theorem's hypothesis (False for estimated bounds; the guarantee is then
      conditional).

    Both terms come from :func:`~ddma.core.exponential.linear_flow`. Results are widened by
    a relative 1e-9 against rounding and cached per input point.
    """

    def __init__(
        self,
        L,
        tau: float,
        w_bar=None,
        origin: str = "",
        certified: bool = True,
    ):
        self.tau = float(tau)
        if not self.tau > 0:
            raise ValueError(f"tau must be positive, got {tau}")
        self._L = L if callable(L) else np.array(L, float)
        if not callable(L):
            self._check(self._L)
            n = self._L.shape[0]
        else:
            n = None
        if w_bar is None:
            self.w_bar = None if n is None else np.zeros(n)
        else:
            self.w_bar = np.asarray(w_bar, float).ravel()
            if np.any(self.w_bar < 0) or np.any(~np.isfinite(self.w_bar)):
                raise ValueError("w_bar must be finite and nonnegative")
            if n is not None and self.w_bar.size != n:
                raise ValueError(f"w_bar needs {n} entries, got {self.w_bar.size}")
        self.origin = origin
        self.certified = bool(certified)
        self._cache: dict = {}
        self._margins: dict = {}

    @staticmethod
    def _check(L):
        if L.ndim != 2 or L.shape[0] != L.shape[1]:
            raise ValueError(f"L must be a square matrix, got shape {L.shape}")
        if not np.all(np.isfinite(L)):
            raise ValueError("L must be finite")
        off = L[~np.eye(L.shape[0], dtype=bool)]
        if np.any(off < 0):
            raise ValueError(
                "the off-diagonal entries of L must be nonnegative (Thm. VIII.5 bounds "
                "|D_j f_i| there)"
            )

    def matrix(self, u=None) -> np.ndarray:
        """:math:`L(u)` (the constant matrix if ``L`` was given as an array)."""
        if not callable(self._L):
            return self._L
        L = np.array(self._L(np.asarray(u, float)), float)
        self._check(L)
        return L

    def matrices(self, u=None) -> tuple[np.ndarray, np.ndarray]:
        """``(Phi, psi)`` with :math:`\\Phi = e^{L(u)\\tau}` (clipped at 0) and
        :math:`\\psi = \\int_0^\\tau e^{L(u)s}\\bar w\\,ds`, so that
        :math:`\\beta(r, u) = \\Phi r + \\psi` up to the rounding margin."""
        key = None if not callable(self._L) else tuple(np.asarray(u, float).ravel())
        if key in self._cache:
            return self._cache[key]
        L = self.matrix(u)
        n = L.shape[0]
        w = np.zeros(n) if self.w_bar is None else self.w_bar
        if w.size != n:
            raise ValueError(f"w_bar has {w.size} entries but L(u) is {n} x {n}")
        Phi, _, psi = linear_flow(L, self.tau, c=w)
        out = (np.maximum(Phi, 0.0), np.maximum(psi, 0.0))
        self._cache[key] = out
        return out

    def _rounding(self, u) -> float:
        key = None if not callable(self._L) else tuple(np.asarray(u, float).ravel())
        if key not in self._margins:
            self._margins[key] = rounding_margin(self.matrix(u), self.tau)
        return self._margins[key]

    def __call__(self, r, u=None) -> np.ndarray:
        """:math:`\\beta(r, u)` for half-widths ``r`` (n,) and one input point ``u``;
        infinite when the exponential is out of range."""
        r = np.asarray(r, float)
        if np.any(r < 0):
            raise ValueError("r must be nonnegative")
        try:
            Phi, psi = self.matrices(u)
            rounding = self._rounding(u)
        except ExponentialOutOfRange:
            return np.full(r.shape, np.inf)
        # wider than _MARGIN only for very stiff systems: n tau |L| above about 7e4
        return (Phi @ r + psi) * (1 + max(_MARGIN, rounding))

    def assumption(self) -> Assumption:
        """The hypothesis of Thm. VIII.5 as an :class:`ddma.core.Assumption`."""
        params = {"tau": self.tau}
        if not callable(self._L):
            params["L"] = self._L.tolist()
        if self.w_bar is not None:
            params["w_bar"] = self.w_bar.tolist()
        return Assumption(
            name="lipschitz_matrix",
            statement="L_ii(u) >= D_i f_i(x, u) and L_ij(u) >= |D_j f_i(x, u)| (i != j) for "
            "all x in a convex set containing every solution from the cells over [0, tau], "
            "and W = [-w_bar, w_bar] (Thm. VIII.5)"
            + (f"; L from: {self.origin}" if self.origin else ""),
            origin="given" if self.certified else "estimated",
            parameters=params,
            certified=self.certified,
            source=GROWTH_SOURCE,
        )


def flow_bound_growth(L_x: float, L_w: float, w_bar) -> Callable:
    """The input-independent growth bound
    :math:`\\beta(r) = (L_x \\|r\\|_\\infty + L_w \\|\\bar w\\|_\\infty)\\mathbf 1` from flow
    bounds :math:`\\|\\xi(x, u, w) - \\xi(x', u, w_c)\\|_\\infty \\le L_x\\|x - x'\\|_\\infty +
    L_w \\|\\bar w\\|_\\infty` (a growth bound in the sense of Def. VIII.2 when those bounds
    hold [elementary]). Returns ``beta(r, u)``."""
    w_max = float(np.max(np.abs(np.asarray(w_bar, float)))) if np.size(w_bar) else 0.0

    def beta(r, u=None):
        r = np.asarray(r, float)
        return np.full(r.shape, (L_x * float(np.max(r)) + L_w * w_max) * (1 + _MARGIN))

    return beta


class GridAbstraction:
    """Grid abstraction of a sampled system built from a growth bound
    (:func:`build_abstraction`) or from any box image of the cells
    (:func:`build_box_abstraction`).

    Fields read by :func:`ddma.reach_avoid`, :func:`ddma.safety` and
    :class:`ddma.Controller`: ``X`` (uniform state partition), ``U`` (input points), and
    per (cell, input) ``enabled``, ``first``, ``last`` (the index box of the successor
    cells; cells are closed, so cells that only touch the reach box count, eq. (24)). A
    pair whose reach box leaves the state box is disabled: removing inputs keeps a feedback
    refinement relation (Def. V.2, Prop. VII.1; the source's footnote 2 allows an empty
    transition set) [elementary], and the overflow cells of Def. VIII.3 stay implicit, as in
    SCOTS. ``radius`` (p, n) is the growth radius per input point,
    ``centre_successors`` (n_q, p, n) the successors of the cell centres (both ``None`` for
    :func:`build_box_abstraction`).

    When the image of a pair is a union of L > 1 boxes (:func:`build_box_abstraction`),
    ``first``/``last`` hold the index box of their hull and ``parts_first``/``parts_last``
    (n_q, p, L, n) the index box of each part; :meth:`successor_cells` and
    :meth:`n_transitions` use the exact union. :attr:`successor_sets` says how synthesis
    (:func:`ddma.safety`, :func:`ddma.reach_avoid`, :func:`ddma.generalized_buchi`, the
    product game) and :meth:`finite_system` read such a pair: ``"union"`` (default) the
    exact union, ``"hull"`` the hull box (a superset of the successors, so still sound
    [elementary]; fewer, larger rows, faster and sparser, more conservative). Decision
    F-60 (2026-12-11): the exact union is the default everywhere.

    When a successor set finer than a box is known (for example a zonotope from CORA or
    JuliaReach, :func:`ddma.core.oracles.build_oracle_abstraction` with ``use_sets=True``),
    ``succ_ptr`` (n_q * p + 1) and ``succ_idx`` hold the exact successor cells of every pair
    in compressed rows (pair ``(q, p)`` is row ``q * n_p + p``; a disabled pair has an empty
    row); ``first``/``last`` still hold their index box (a superset, so code that reads only
    the boxes stays sound [elementary]). :meth:`successor_cells`, :meth:`n_transitions`,
    :func:`ddma.safety` and :func:`ddma.reach_avoid` then use the exact rows.

    On cells that form no grid (:class:`ddma.AdaptiveBoxPartition`, :class:`ddma.BoxPartition`)
    there are no index boxes: ``first`` and ``last`` are ``None``, ``succ_ptr`` and
    ``succ_idx`` hold the successors, ``X.shape`` is ``(n_cells,)``, and :attr:`radius` is
    the largest over the cells (:attr:`radius_patterns` has each cell's own).

    This is the one grid-abstraction class of ddma (final pass FP-4, 2026-12-12); every
    grid abstraction is a form of it:

    - :class:`ddma.methods.growth_bound.GrowthBoundAbstraction` (Ajeleye et al. 2023) and
      :class:`ddma.methods.scenario_growth.ScenarioGrowthAbstraction` (Kazemi et al. 2024)
      add their fitted data, their own :attr:`guarantee` and the record of the points they
      draw (``sampling``); they keep their per-pair radii and centre successors (n_q, p, n)
      under their own names (``reach``, ``center_succ`` / ``nominal_succ``), so ``radius``
      and ``centre_successors`` stay ``None`` there and keep the shape (p, n) and
      (n_q, p, n) wherever they are set;
    - :class:`ddma.SymbolicAbstraction` (Makdesi's data-driven abstraction, thesis Ch. 4) adds
      input cells that are boxes, transitions computed on demand (``lazy``) and its own
      record, the chain of thesis Thm. 3 (:meth:`ddma.SymbolicAbstraction.as_abstraction`);
    - :class:`ddma.methods.grid_reach.ModelGridAbstraction` takes its successor boxes from a
      data-driven model (the bounded-derivative grids).

    ``time`` is the sampling period when the builder knows it (the data-driven
    subclasses), else ``None`` (the default time domain of
    :class:`ddma.core.GridFiniteSystem`).

    The concrete input set (one rule for these forms; :class:`ddma.SymbolicAbstraction`'s
    chain record takes it from its input partition instead): the record's concrete system
    is the one given (``system=`` of the builder, or of :meth:`as_abstraction`); without one it is
    an :class:`ddma.core.UnknownSystem` whose input set is :attr:`input_set` when set (the
    input set :math:`U` of the system, of which the abstract inputs are a subset), else the
    abstract inputs themselves. The harness sets :attr:`input_set` to the entry's :math:`U`
    on every track (:func:`ddma.catalogue._records.grid_record`), so every grid record states
    the true input set, with :math:`U_a \\subseteq U_c` ([reissig2017feedback], Def. V.2).
    """

    lazy = False
    # defaults that subclasses (dataclasses with their own fields) may leave unset
    radius = None
    centre_successors = None
    parts_first = None
    parts_last = None
    #: how a union of successor boxes is read: "union" (exact, default) or "hull"
    successor_sets = "union"
    succ_ptr = None
    succ_idx = None
    #: periodic axes (Thm. VIII.7 of the source; :func:`build_abstraction` ``periodic``)
    periodic = ()
    time = None
    #: (``radius`` is a whole lattice cell's radius; on a clipped grid the face cells use
    #: their own, below)
    #: on a :class:`ddma.ClippedGrid` (:func:`build_abstraction` with ``clip=True``):
    #: the growth radii (k, p, n) of the k distinct cell shapes (row 0: a whole lattice
    #: cell, also :attr:`radius`) and the shape index (n_q,) of every cell. The same on cells
    #: of different sizes, where no row is special. None otherwise
    radius_patterns = None
    radius_pattern = None
    #: the box on which pairs are enabled (an enabled reach box lies in it), a
    #: :class:`ddma.core.Box`; None: the partition's box
    domain = None
    #: the input set of the concrete system of the default record (a set containing the
    #: abstract inputs); None: the abstract inputs themselves
    input_set = None
    #: how the data were drawn (a :class:`ddma.core.Sampling`), for builders that draw
    #: their own points (simulator track); None otherwise
    sampling = None
    #: the drawn transitions (a :class:`ddma.core.TransitionData`) when the builder was
    #: asked to keep them; None otherwise
    draws = None
    assumption = None
    how = ""
    _sources = None
    _note = None

    def __init__(
        self,
        X,
        U,
        enabled,
        first,
        last,
        radius,
        centre_successors,
        relation,
        assumption,
        how,
        *,
        sources=None,
        note=None,
        parts_first=None,
        parts_last=None,
    ):
        self.X, self.U = X, U
        self.enabled, self.first, self.last = enabled, first, last
        self.radius = radius
        self.centre_successors = centre_successors
        self._relation = relation
        self.assumption = assumption
        self.how = how
        self._sources = sources
        self._note = note
        self.parts_first, self.parts_last = parts_first, parts_last

    @property
    def relation(self):
        """The feedback refinement relation :math:`R = \\{(x, q) : x \\in X_q\\}` from the
        sampled system to the abstraction (concrete system on the left; abstract input
        ``p`` answered by the input point :math:`u_p`; no output condition,
        [reissig2017feedback] Def. V.2)."""
        return self._relation

    def finite_system(self):
        """The abstraction as a :class:`ddma.core.GridFiniteSystem` (one abstract step per
        sampling period when ``time`` is set)."""
        from ..core.systems import GridFiniteSystem

        if self.time is None:
            return GridFiniteSystem(abstraction=self)
        return GridFiniteSystem(abstraction=self, time=self.time)

    #: name of the method in the :class:`ddma.core.Method` of :meth:`as_abstraction`
    method_name = "ddma.symbolic"
    #: the concrete system record given to the builder (``system=``), else None
    concrete = None

    def method_parameters(self) -> dict:
        """Plain parameters of the method for :meth:`as_abstraction` (grid, inputs)."""
        return {
            "cells": [int(k) for k in self.X.shape],
            "n_inputs": int(self.n_inputs),
            "how": self.how,
        }

    def as_abstraction(self, system=None):
        """The record view: a :class:`ddma.core.Abstraction` from the concrete discrete-time
        system (the sampled system for a sampled ODE) to this grid abstraction, with the
        feedback refinement relation :attr:`relation` ([reissig2017feedback], Def. V.2) and
        :attr:`guarantee`. Nothing is recomputed.

        ``system``: the concrete discrete-time system record; default the one given to the
        builder, else an :class:`ddma.core.UnknownSystem` on :attr:`domain` with input set
        :attr:`input_set` (the abstract inputs when it is None) and the abstraction's time
        domain. Its state space
        must be the box :attr:`domain` on which pairs are enabled (else ValueError) and its
        input set must contain the input points (:math:`U_a \\subseteq U_c`); a
        continuous-time record raises ValueError (pass its sampled system, e.g.
        ``system.discretize(tau)``, whose solutions the growth bound or box image is about).

        The concrete side is the system restricted to that box (successors outside it
        dropped), with input set :attr:`input_set` or the input points, not Reissig's
        sampled system on :math:`\\mathbb{R}^n` with overflow cells (Def. VIII.1, VIII.3):
        the relation still is a feedback refinement [elementary]: inputs outside the input
        points add no obligation (conditions (i) and (ii) quantify over the enabled abstract
        inputs only), restricting successors only shrinks
        :math:`Q(F_1)` in condition (ii), and an enabled pair's reach box lies in the box,
        so the related states keep the input in condition (i); disabling pairs is allowed
        (Sec. VII, remark after Prop. VII.1). An enabled reach box, before it is widened
        against rounding, lies in the box (:func:`build_box_abstraction`).
        """
        from ..core import Box, DiscreteTime, Method, UnknownSystem
        from ..core.abstractions import Abstraction
        from ..core.timedomain import is_continuous_time

        box = self.domain if self.domain is not None else Box(self.X.lo, self.X.hi)
        concrete = self.concrete if system is None else system
        if concrete is None:
            concrete = UnknownSystem(
                box,
                self.U.set if self.input_set is None else self.input_set,
                time=self.time if self.time is not None else DiscreteTime(),
                name="T_sys",
            )
        elif is_continuous_time(concrete.time):
            raise ValueError(
                "the grid abstraction is related to the sampled system: pass a discrete-time "
                "record (for example system.discretize(tau))"
            )
        X1 = concrete.state_space
        lo, hi = getattr(X1, "lo", None), getattr(X1, "hi", None)
        if lo is None or not (np.array_equal(lo, box.lo) and np.array_equal(hi, box.hi)):
            raise ValueError(
                "the concrete state space must be the box on which pairs are enabled "
                f"([{box.lo.tolist()}, {box.hi.tolist()}]): pairs are enabled when their reach "
                "box lies in it, so a smaller state space breaks condition (i) of Def. V.2"
            )
        relation, g = self._record_relation()
        params = self.method_parameters()
        if self.sampling is not None:  # how the builder drew its data (simulator track)
            params = {**params, "sampling": self.sampling.to_dict()}
        method = Method(self.method_name, tuple(g.sources), params)
        return Abstraction(concrete, self.finite_system(), relation, (g,), method)

    def _record_relation(self):
        """``(relation, guarantee)`` of :meth:`as_abstraction` (subclasses whose
        :attr:`relation` is not the cell relation return their cell relation here)."""
        return self.relation, self.guarantee

    def wrap(self, x) -> np.ndarray:
        """States ``x`` (k, n) with the periodic coordinates reduced modulo their period
        into the grid's box (unchanged when no axis is periodic)."""
        x = np.array(x, float, ndmin=2)
        for j in self.periodic:
            lo, hi = float(self.X.lo[j]), float(self.X.hi[j])
            x[:, j] = lo + np.mod(x[:, j] - lo, hi - lo)
        return x

    def cell_of(self, x) -> np.ndarray:
        """Flat index of the cell that contains each state of ``x`` (k, n) after
        :meth:`wrap`; -1 outside the grid's box."""
        x = self.wrap(x)
        q = np.full(len(x), -1, np.int64)
        inside = np.flatnonzero(np.asarray(self.X.contains(x), bool))
        if inside.size:
            q[inside] = self.X.index_of(x[inside])
        return q

    def cells_inside(self, box_lo, box_hi) -> np.ndarray:
        """Flat mask of the state cells contained in the box ``[box_lo, box_hi]``."""
        lo, hi = self.X.cell_boxes(np.arange(self.n_states))
        return np.all((lo >= np.asarray(box_lo, float)) & (hi <= np.asarray(box_hi, float)), axis=1)

    @property
    def n_states(self) -> int:
        """Number of state cells."""
        return self.X.n_cells

    @property
    def n_inputs(self) -> int:
        """Number of abstract inputs."""
        return self.U.n_cells

    @property
    def has_exact_successors(self) -> bool:
        """True when the exact successor cells are stored (``succ_ptr``, ``succ_idx``)."""
        return self.succ_ptr is not None

    def n_transitions(self) -> int:
        """Transitions of the enabled pairs (the exact successor rows, else the exact union
        of the parts, if any), whatever :attr:`successor_sets` says. A lazy abstraction
        stores no transitions (ValueError)."""
        if self.lazy:
            raise ValueError("a lazy abstraction stores no transitions; build it eagerly")
        if self.succ_ptr is not None:
            return int(self.succ_ptr[-1])
        self._need_index_boxes()
        if self.parts_first is None:
            k = np.prod(self.last.astype(np.int64) - self.first + 1, axis=-1)
            return int(k[self.enabled].sum())
        return int(sum(self.successor_cells(q, p).size for q, p in zip(*np.nonzero(self.enabled))))

    def successor_cells(self, q: int, p: int) -> np.ndarray:
        """Flat indices (C order) of the successor cells of the pair ``(q, p)``, sorted;
        empty for a disabled pair. The exact rows when stored; with parts, the union of the
        parts' index boxes."""
        if not self.enabled[q, p]:
            return np.zeros(0, np.intp)
        if self.succ_ptr is not None:
            i = int(q) * self.n_inputs + int(p)
            return np.asarray(self.succ_idx[self.succ_ptr[i] : self.succ_ptr[i + 1]], np.intp)
        self._need_index_boxes()
        if self.parts_first is None:
            first, last = self.first[q, p][None], self.last[q, p][None]
        else:
            first, last = self.parts_first[q, p], self.parts_last[q, p]
            if len(first) > 4:  # builders repeat a part to give every pair equally many
                both = np.unique(np.concatenate([first, last], axis=1), axis=0)
                first, last = np.split(both, 2, axis=1)
        low = first.min(axis=0)  # mark the cells of the parts in the box around them
        mask = np.zeros(np.maximum(last.max(axis=0) - low + 1, 0), bool)
        for a, b in zip((first - low).tolist(), (last - low + 1).tolist()):
            mask[tuple(map(slice, a, b))] = True
        at = tuple(i + k for i, k in zip(np.nonzero(mask), low))
        return np.sort(np.ravel_multi_index(at, self.X.shape))

    def _need_index_boxes(self):
        if self.first is None:
            raise ValueError(
                "the cells form no grid, so there are no index boxes of successors: read "
                "successor_cells, or the rows succ_ptr and succ_idx"
            )

    def pair_boxes(self, q, p):
        """``(enabled, first, last)`` of the pairs ``(q[i], p[i])``."""
        self._need_index_boxes()
        q, p = np.asarray(q), np.asarray(p)
        return self.enabled[q, p], self.first[q, p], self.last[q, p]

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the concrete system to the abstraction
        ([reissig2017feedback], Thm. VIII.4, for a growth bound; the sources given by the
        builder otherwise), given the assumption."""
        sources = (FRR_SOURCE,) if self._sources is None else tuple(self._sources)
        if self.assumption.source is not None:
            sources = sources + (self.assumption.source,)
        note = self._note
        if note is None:
            note = (
                "Each state is related to the one cell that locates it, a "
                "sub-relation of 'x in the closed cell', which is still a feedback "
                "refinement [elementary]; pairs whose box leaves X are disabled, which keeps a "
                "feedback refinement (Def. V.2, Prop. VII.1) [elementary]; the overflow cells "
                "of Def. VIII.3 stay implicit. The growth bound must hold for the sampled "
                "system the centre successors come from (exact solutions, or an integration "
                "error the growth bound absorbs)"
            )
        return Guarantee(
            RelationHolds(self.relation),
            (self.assumption,),
            sources=sources,
            note=f"{self.how}. {note}",
        )


def _index_boxes(blo, bhi, lo_g, widths, shape, X_lo, X_hi):
    """``(enabled, first, last)`` for reach boxes ``[blo, bhi]`` (k, n) on a uniform grid:
    enabled when the box lies in ``[X_lo, X_hi]``; the index box of the closed cells it
    meets (cells only touching it count, up to a relative 1e-9 of the cell width)."""
    enabled = np.all(blo >= X_lo, axis=-1) & np.all(bhi <= X_hi, axis=-1)
    tol = 1e-9 * widths
    f = np.ceil((blo - lo_g - tol) / widths - 1).astype(np.intp)
    g = np.floor((bhi - lo_g + tol) / widths).astype(np.intp)
    return enabled, np.clip(f, 0, shape - 1), np.clip(g, 0, shape - 1)


def _periodic_note(abst) -> str:
    """Guarantee note of a grid abstraction with periodic axes.

    On a periodic axis ``j`` (the dynamics satisfy :math:`f(x + p_j, u) = f(x, u)`, with
    :math:`p_j` the grid's extent on that axis times the unit vector) a cell stands for all
    its shifted copies :math:`\\pi(\\Omega) = \\Omega + \\mathbb{Z} p_j`; a state is
    related to the cell containing it after reduction modulo the period, and a cell is a
    successor of a pair when one of its copies meets the pair's box. Then "x lies in
    :math:`\\pi(\\Omega)`" is a feedback refinement relation ([reissig2017feedback],
    Thm. VIII.7 with Thm. VIII.4), from the sampled system on the whole state space along
    that axis (the angle is not bounded)."""
    axes = ", ".join(str(j) for j in abst.periodic)
    return (
        f"Axes {axes} are periodic (the dynamics repeat with the grid's extent as period): "
        "each cell stands for its shifted copies, a state is related to the cell that "
        "contains it modulo the period, and a cell is a successor when one of its copies "
        "meets the box, a feedback refinement relation by Thm. VIII.7 with Thm. VIII.4 of "
        "reissig2017feedback; pairs whose box leaves X along the other axes are disabled "
        "(Def. V.2, Prop. VII.1) [elementary]. The growth bound must hold for the sampled "
        "system the centre successors come from (exact solutions, or an integration error "
        "the growth bound absorbs)"
    )


def _periodic_axes(periodic, n) -> np.ndarray:
    """Boolean mask (n,) of the periodic axes given as axis indices."""
    mask = np.zeros(n, bool)
    for j in periodic:
        j = int(j)
        if not 0 <= j < n:
            raise ValueError(f"periodic axis {j} is not an axis of the {n}-dimensional grid")
        mask[j] = True
    return mask


def _cell_witness(Xp, per):
    """The relation witness "x lies in the cell" (modulo the period on periodic axes)."""
    from ..core.relations import CellMembership, PeriodicCellMembership

    if per.any():
        return PeriodicCellMembership(Xp, tuple(int(j) for j in np.flatnonzero(per)))
    return CellMembership(Xp)


def _half_width_patterns(Xp, widths):
    """``(half_pat, pat)``: the distinct cell half-widths of a grid and, per cell, the row
    of ``half_pat`` it has. Row 0 is a whole lattice cell (``widths / 2``). For a uniform
    grid ``pat`` is None (every cell is row 0); for a :class:`ddma.ClippedGrid` the cells
    on clipped faces have their own half-widths (at most 3^n rows). ``widths`` None: cells of
    different sizes; sizes that agree up to rounding share a row, which holds the largest."""
    from .. import ClippedGrid

    if widths is None:
        lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
        half = (hi - lo) / 2
        unit = 10.0 ** (np.floor(np.log10(half)) - 11)
        _, pat = np.unique(np.rint(half / unit) * unit, axis=0, return_inverse=True)
        pat = np.asarray(pat).ravel()
        half_pat = np.zeros((int(pat.max()) + 1, half.shape[1]))
        np.maximum.at(half_pat, pat, half)
        return half_pat, pat
    widths = np.asarray(widths, float)
    if not isinstance(Xp, ClippedGrid):
        return (widths / 2)[None], None
    # per axis: 0 = whole lattice cell, 1 = first cell clipped, 2 = last cell clipped
    codes, halves = [], []
    for j, (e, lat) in enumerate(zip(Xp.edges, Xp.lattice_edges)):
        k = e.size - 1
        code = np.zeros(k, np.intp)
        h = [widths[j] / 2, (e[1] - e[0]) / 2, (e[-1] - e[-2]) / 2]
        if e[0] != lat[0]:
            code[0] = 1
        if e[-1] != lat[-1]:
            if k == 1 and code[0] == 1:  # one cell clipped on both sides
                h[1] = (e[1] - e[0]) / 2
            else:
                code[-1] = 2
        codes.append(code)
        halves.append(h)
    idx = Xp.all_indices()
    cell_codes = np.stack([codes[j][idx[:, j]] for j in range(len(codes))], axis=1)
    keys, pat = np.unique(cell_codes, axis=0, return_inverse=True)
    if not np.any(np.all(keys == 0, axis=1)):  # keep row 0 = a whole lattice cell
        keys = np.vstack([np.zeros((1, keys.shape[1]), np.intp), keys])
        pat = pat + 1
    half_pat = np.array([[halves[j][c] for j, c in enumerate(key)] for key in keys], float)
    return half_pat, np.asarray(pat).ravel()


def _check_period(Xp, X_lo, X_hi, per):
    """On a periodic axis the grid must cover exactly the box X (its extent is the
    period); a centred grid or a larger partition would change the period."""
    lat = getattr(Xp, "lattice_edges", None)  # a clipped grid: its lattice's extent
    if lat is None:
        lat = list(zip(Xp.lo, Xp.hi))
    for j in np.flatnonzero(per):
        tol = 1e-12 * (1 + abs(X_lo[j]) + abs(X_hi[j]))
        lo_j, hi_j = lat[j][0], lat[j][-1]
        if abs(lo_j - X_lo[j]) > tol or abs(hi_j - X_hi[j]) > tol:
            raise ValueError(
                f"periodic axis {j}: the grid must cover exactly X on that axis (its extent "
                "is the period); do not centre it or pass a larger partition"
            )


def _wrapped_index_boxes(blo, bhi, lo_g, widths, shape, X_lo, X_hi, per):
    """:func:`_index_boxes` with periodic axes ``per`` (mask (n,)): on a periodic axis the
    grid covers one period and a box is taken modulo the period ([reissig2017feedback],
    Thm. VIII.7: a cell is a successor when one of its shifted copies meets the box).
    Returns ``(enabled, start, count, first, last)``: enabled when the box lies in
    ``[X_lo, X_hi]`` on the other axes; per axis the first met cell (modulo the axis
    length on a periodic axis) and the number of met cells (at most the axis length);
    ``first``/``last`` the index box (the whole axis when the met cells wrap around)."""
    enabled = np.all(np.where(per, True, (blo >= X_lo) & (bhi <= X_hi)), axis=-1)
    shape = np.asarray(shape, np.int64)
    tol = 1e-9 * widths
    # a box that is not finite or spans a whole period meets every cell of a periodic axis
    full = ~np.isfinite(blo) | ~np.isfinite(bhi) | (bhi - blo >= shape * widths)
    blo_s = np.where(full, lo_g, blo)
    bhi_s = np.where(full, lo_g, bhi)
    big = 4.0 * shape * widths  # keep the casts below in range on the other axes too
    blo_s = np.clip(blo_s, lo_g - big, lo_g + big)
    bhi_s = np.clip(bhi_s, lo_g - big, lo_g + big)
    f = np.ceil((blo_s - lo_g - tol) / widths - 1).astype(np.int64)
    g = np.floor((bhi_s - lo_g + tol) / widths).astype(np.int64)
    fc, gc = np.clip(f, 0, shape - 1), np.clip(g, 0, shape - 1)
    count_p = np.where(full, shape, np.minimum(g - f + 1, shape))
    start_p = np.where(count_p >= shape, 0, np.mod(f, shape))
    start = np.where(per, start_p, fc)
    count = np.where(per, count_p, np.maximum(gc - fc + 1, 0))
    wraps = start + count > shape
    first = np.where(per & wraps, 0, start)
    last = np.where(per & wraps, shape - 1, start + count - 1)
    return enabled, start, count, first, last


def _wrapped_rows(start, count, shape, per):
    """Flat cell indices (C order) of the boxes ``start``/``count`` (k, n) of
    :func:`_wrapped_index_boxes`, one sorted row per box: ``(lens (k,), idx)``."""
    shape = np.asarray(shape, np.int64)
    lens = np.prod(count, axis=1)
    total = int(lens.sum())
    pair = np.repeat(np.arange(len(lens)), lens)
    local = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    idx = np.zeros(total, np.int64)
    stride = 1
    for j in range(shape.size - 1, -1, -1):
        c = count[pair, j]
        k = local % c
        local //= c
        s = start[pair, j]
        if per[j]:  # the met cells, sorted: [0, e] and [s, N - 1] when they wrap
            e = s + c - 1 - shape[j]  # last index of the wrapped low part (< 0: no wrap)
            k = np.where(e >= 0, np.where(k <= e, k, s + k - (e + 1)), s + k)
        else:
            k = s + k
        idx += k * stride
        stride *= int(shape[j])
    return lens, idx


def _attach_rows(abst, start, count, per):
    """Store the exact (wrapped) successor rows of every enabled pair in ``abst``
    (``succ_ptr``/``succ_idx``, disabled pairs empty). ``start``/``count`` (n_q, p, n)."""
    n_q, n_p, n = start.shape
    shape = np.asarray(abst.X.shape)
    lens = np.where(abst.enabled, np.prod(count, axis=-1), 0).reshape(-1)
    ptr = np.zeros(lens.size + 1, np.int64)
    np.cumsum(lens, out=ptr[1:])
    idx = np.empty(int(ptr[-1]), np.int64)
    for p in range(n_p):
        rows = np.flatnonzero(abst.enabled[:, p])
        if rows.size == 0:
            continue
        ln, ix = _wrapped_rows(start[rows, p], count[rows, p], shape, per)
        dst = ptr[rows * n_p + p]
        idx[np.repeat(dst, ln) + np.arange(ix.size) - np.repeat(np.cumsum(ln) - ln, ln)] = ix
    abst.succ_ptr, abst.succ_idx = ptr, idx
    abst.periodic = tuple(int(j) for j in np.flatnonzero(per))


def _even_lattice(Xp):
    """``(lo, widths)`` of a given grid whose edges are ``lo + j widths`` closely enough for
    index arithmetic (a quarter of its tolerance, a relative 1e-9 of a width); ValueError
    otherwise. Equal neighbouring widths are not enough: their errors add up along the axis."""
    from .. import ClippedGrid

    if isinstance(Xp, ClippedGrid):
        return Xp.lattice()
    width = (np.asarray(Xp.hi) - Xp.lo) / np.asarray(Xp.shape)
    for e, a, w in zip(Xp.edges, Xp.lo, width):
        if np.any(np.abs(e - (a + np.arange(len(e)) * w)) > 0.25e-9 * w):
            raise ValueError(UNEVEN_PERIODIC)
    return np.array(Xp.lo, float), width


def _is_free(cells) -> bool:
    """Whether ``cells`` is a partition into boxes that is not a product grid."""
    from .. import RectangularPartition

    return getattr(cells, "cells_are_boxes", False) and not isinstance(cells, RectangularPartition)


def _given_partition(cells, X_lo, X_hi, may_leave_X: bool):
    """Checks of a partition given instead of counts: it covers X (exactly, unless
    ``may_leave_X``), is bounded, and its cells fill its box."""
    from ..core.multiresolution import _check_fills

    if not np.all(np.isfinite([cells.lo, cells.hi])):
        raise ValueError("this builder needs bounded cells (UnboundedGrid is for hybrid models)")
    if may_leave_X:
        tol = 1e-12 * (1 + max(np.abs(X_lo).max(), np.abs(X_hi).max()))
        if (
            cells.ndim != X_lo.size
            or np.any(cells.lo > X_lo + tol)
            or np.any(cells.hi < X_hi - tol)
        ):
            raise ValueError("the partition's box must contain X")
    elif cells.ndim != X_lo.size or not (
        np.allclose(cells.lo, X_lo, rtol=0, atol=1e-12 * (1 + np.abs(X_lo)).max())
        and np.allclose(cells.hi, X_hi, rtol=0, atol=1e-12 * (1 + np.abs(X_hi)).max())
    ):
        raise ValueError("the partition's box must be X")
    if _is_free(cells):
        _check_fills(cells, "the state partition")
    return cells


def _border(Xp, X_lo, X_hi):
    """The box in which successors must lie: X and the cells. Where the cells end at X up to
    rounding of their edges, their end is the border: every state up to it has a cell."""
    size = 1 + np.maximum(np.abs(Xp.lo), np.abs(Xp.hi))  # per axis; an infinite X never fits
    lo = np.where(np.abs(Xp.lo - X_lo) <= 1e-12 * size, Xp.lo, np.maximum(X_lo, Xp.lo))
    hi = np.where(np.abs(Xp.hi - X_hi) <= 1e-12 * size, Xp.hi, np.minimum(X_hi, Xp.hi))
    return lo, hi


def _wrap_boxes(a, b, lo, hi, per):
    """The boxes ``[a, b]`` (k, n) modulo the period ``hi - lo`` on the axes ``per``:
    ``(row, a, b)``, up to two boxes per row and periodic axis."""
    row = np.arange(len(a))
    for j in np.flatnonzero(per):
        length = hi[j] - lo[j]
        whole = ~np.isfinite(a[:, j]) | ~np.isfinite(b[:, j]) | (b[:, j] - a[:, j] >= length)
        a_j, b_j = np.where(whole, lo[j], a[:, j]), np.where(whole, hi[j], b[:, j])
        turns = np.where(whole, 0.0, np.floor((a_j - lo[j]) / length)) * length
        a_j, b_j = a_j - turns, b_j - turns
        over = ~whole & (b_j >= hi[j])  # the top of the period is also its bottom
        a, b = np.vstack([a, a[over]]), np.vstack([b, b[over]])
        a[:, j] = np.concatenate([a_j, np.full(over.sum(), lo[j])])
        b[:, j] = np.concatenate([np.minimum(b_j, hi[j]), b_j[over] - length])
        row = np.concatenate([row, row[over]])
    return row, a, b


class _FreeRows:
    """Successor rows on cells that form no grid: per input the closed cells that meet the
    reach boxes (up to a relative 1e-9 of the smallest cell width of each axis, as on a
    grid, and at least a few units of the last place: next to a tiny cell the first is less
    than one, and a box that ends on the border of a period would miss its other side)."""

    def __init__(self, Xp, n_p, per):
        lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
        self.X, self.per, self.tol = Xp, per, 1e-9 * (hi - lo).min(axis=0)
        self.lens, self.idx = np.zeros((Xp.n_cells, n_p), np.int64), []

    def add(self, p, ok, ylo, yhi):
        """The successors of the pairs ``(q, p)`` with ``ok[q]``: the union over the boxes
        ``ylo``, ``yhi`` (L, n_q, n)."""
        from ..core.multiresolution import boxes_to_cells

        q = np.flatnonzero(ok)
        L, n = ylo.shape[0], ylo.shape[2]
        a, b = ylo[:, q].reshape(-1, n), yhi[:, q].reshape(-1, n)
        big = np.maximum(np.abs(self.X.lo), np.abs(self.X.hi))
        a, b = (
            c + s * np.maximum(self.tol, 4 * np.spacing(np.where(ok, np.maximum(abs(c), big), 0)))
            for c, s in ((a, -1), (b, 1))
            for ok in (np.isfinite(c),)
        )
        row, a, b = _wrap_boxes(a, b, self.X.lo, self.X.hi, self.per)
        ptr, idx = boxes_to_cells(self.X, a, b, closed=True)
        pair = np.tile(q, L)[np.repeat(row, np.diff(ptr))] if q.size else idx
        if len(row) > q.size:  # several boxes per pair: their union
            pair, idx = np.divmod(np.unique(pair * self.X.n_cells + idx), self.X.n_cells)
        self.lens[:, p] = np.bincount(pair, minlength=self.X.n_cells)
        if np.any(self.lens[q, p] == 0):  # cannot happen: the cells fill X
            raise RuntimeError("an enabled pair has no successor cell")
        self.idx.append(idx.astype(np.int32 if self.X.n_cells < 2**31 else np.int64))

    def store(self, abst):
        """Write ``succ_ptr`` and ``succ_idx`` of ``abst`` (pair ``q * n_p + p``)."""
        ptr = np.concatenate([[0], np.cumsum(self.lens.ravel())])
        out = np.empty(int(ptr[-1]), np.int64)
        for p, idx in enumerate(self.idx):
            size = self.lens[:, p]
            at = ptr[np.arange(len(size)) * self.lens.shape[1] + p]
            out[np.repeat(at - (np.cumsum(size) - size), size) + np.arange(idx.size)] = idx
        abst.succ_ptr, abst.succ_idx = ptr, out
        abst.first = abst.last = None
        abst.periodic = tuple(int(j) for j in np.flatnonzero(self.per))


def grid_partition(X, cells, centred=False, clip=False):
    """Uniform grid of ``cells`` per axis on the box ``X``; with ``centred`` the cell
    centres lie on both ends of every axis (spacing ``(hi - lo) / (cells - 1)``), so the
    grid box sticks out of ``X`` by half a cell, as the grid of [reissig2017feedback],
    Sec. IX-A. ``centred`` may also be one bool per axis (e.g. centred positions and a
    periodic angle whose cells cover exactly one period).

    ``clip=True`` cuts that grid to ``X`` (a :class:`ddma.ClippedGrid`: the cells on the
    faces become the parts of the lattice cells inside ``X``), so that the growth bound,
    box image or data a method uses on a cell are taken on ``X`` only (final pass FP-5);
    without ``centred`` the grid already tiles ``X`` and ``clip`` changes nothing."""
    from .. import ClippedGrid, RectangularPartition

    cells = np.asarray(cells, int)
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    c = np.broadcast_to(np.asarray(centred, bool), lo.shape)
    if cells.shape != lo.shape or np.any(cells < np.where(c, 2, 1)):
        raise ValueError(
            f"cells must give {lo.size} counts, each at least 1 (2 on a centred axis), got "
            f"{cells.tolist()}"
        )
    if clip and c.any():
        return ClippedGrid.centred(X, cells, c)
    if c.any():
        half = np.where(c, (hi - lo) / np.maximum(cells - 1, 1) / 2, 0.0)
        lo, hi = lo - half, hi + half
    return RectangularPartition.uniform(lo, hi, cells)


def build_abstraction(
    step,
    X,
    inputs,
    cells,
    growth_bound: Callable,
    *,
    w_center=None,
    centred=False,
    clip=False,
    periodic=(),
    assumption: Assumption | None = None,
    how: str = "",
    system=None,
    method_name: str | None = None,
) -> GridAbstraction:
    """The abstraction of [reissig2017feedback], Def. VIII.3, on a uniform grid or on any
    partition into boxes.

    - ``step(x, u, w)``: the sampled system's unperturbed successor
      :math:`\\varphi(\\tau, x, u)` for batches ``x`` (k, n), ``u`` (k, m), ``w`` (k, n_w);
      it is called with ``w = w_center`` (default zeros of length n; for
      :math:`W = [w_{lo}, w_{hi}]` pass its centre, with the growth bound built for the
      half-widths).
    - ``X``: the state box (:class:`ddma.core.Box` or anything with ``lo``, ``hi``,
      ``dim``); ``cells``: cells per axis; ``centred``: see :func:`grid_partition` (one
      bool, or one per axis). ``cells`` may also be a partition whose box contains ``X``:
      a :class:`ddma.RectangularPartition` with any edges, or boxes of any size and place
      (:class:`ddma.AdaptiveBoxPartition`, :class:`ddma.BoxPartition`); without ``centred``
      and ``clip``. The growth bound is then asked once per input and size of cell, and must
      hold on all cells, also outside ``X``.
    - ``clip``: cut a centred grid to ``X`` (:class:`ddma.ClippedGrid`): the cells are
      then a cover of ``X`` by closed boxes (Def. VIII.3 (i)), each with its own centre and
      half-widths, so the growth bound is needed on ``X`` only (Thm. VIII.4: a growth bound
      on the union of the cells). Without it a centred grid's cells stick out of ``X`` by
      half a cell and the growth bound must hold there too.
    - ``periodic``: indices of axes in which the dynamics are periodic (for example an
      angle): the caller claims :math:`f(x + p_j e_j, u) = f(x, u)` with :math:`p_j` the
      grid's extent on that axis, which must equal ``X`` there (no centring on that axis).
      A cell then stands for its
      shifted copies, a cell is a successor when one of its copies meets the box, no pair
      is disabled along such an axis, and the exact successor rows are stored
      (``succ_ptr``/``succ_idx``) ([reissig2017feedback], Thm. VIII.7). Locate concrete
      states with :meth:`GridAbstraction.cell_of`, which reduces them modulo the period.
    - ``inputs``: the input points (p, m).
    - ``growth_bound(r, u) -> (n,)``: a growth bound (Def. VIII.2) on the union of the
      cells, e.g. a :class:`LipschitzGrowthBound`.
    - ``assumption``: what the growth bound rests on (default: ``growth_bound.assumption()``
      if it has one, else an uncertified "growth_bound" assumption); ``how``: a phrase for
      the guarantee note.
    - ``system``: the concrete system record (a discrete-time :class:`ddma.core.System`,
      the sampled system), kept as the concrete side of
      :meth:`GridAbstraction.as_abstraction`. ``step`` may also be such a record with a
      ``step(x, u, w)`` method (for example a :class:`ddma.core.DiscreteTimeSystem` or the
      sampled record of a :class:`ddma.core.ContinuousTimeSystem`); then it is the system.
    - ``method_name``: the method's name in the record (default ``"ddma.symbolic"``).

    The successor box of a cell is its centre's successor plus or minus
    ``growth_bound(half widths, u)``; its successor cells are the closed cells it meets.
    A pair is enabled only when its box lies in ``X`` (disabling inputs keeps the relation
    a feedback refinement, Def. V.2 and Prop. VII.1 [elementary]; as in SCOTS).

    ``step`` must be the solution of :math:`\\dot x = f(x, u) + w` with ``w`` added to the
    vector field and held constant (eq. (22)), computed exactly or with an error that the
    growth bound absorbs: the guarantee does not account for integration error.
    """
    from .. import FinitePointPartition, RectangularPartition
    from ..core.relations import CellInputs, Relation

    if not callable(step) and hasattr(step, "state_space"):  # a system record
        _check_system(step)
        system = step if system is None else system
        step = step.step
    _check_system(system)
    n = int(np.asarray(X.lo).size)
    if w_center is None and system is not None and getattr(system, "n_w", None) is not None:
        w_center = np.zeros(int(system.n_w))  # the record's disturbance dimension
    X_lo, X_hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    free, given = _is_free(cells), _is_free(cells) or isinstance(cells, RectangularPartition)
    if given and (np.any(centred) or clip):
        raise ValueError("centred and clip are for cells given as counts per axis")
    if given:
        Xp = _given_partition(cells, X_lo, X_hi, may_leave_X=True)
    else:
        Xp = grid_partition(X, cells, centred, clip)
    per = _periodic_axes(periodic, n)
    _check_period(Xp, X_lo, X_hi, per)
    lo_g = widths = None  # a given partition: its own edges
    if not given:
        lo_g, widths = Xp.lattice()  # index arithmetic on the (unclipped) lattice
    elif per.any() and not free:
        lo_g, widths = _even_lattice(Xp)
    Up = FinitePointPartition(np.asarray(inputs, float))
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    centres = (lo + hi) / 2
    n_q, n_p = Xp.n_cells, Up.n_cells
    # half-widths: the lattice's, except on clipped faces (pattern 0 = a whole lattice cell)
    half_pat, pat = _half_width_patterns(Xp, widths)
    radius_pat = np.array(
        [[growth_bound(h * (1 + _MARGIN), Up.points[p]) for p in range(n_p)] for h in half_pat],
        float,
    )
    if (
        radius_pat.shape != (len(half_pat), n_p, n)
        or np.any(~np.isfinite(radius_pat))
        or np.any(radius_pat < 0)
    ):
        raise ValueError("growth_bound must return n finite nonnegative radii")
    radius = radius_pat[0] if widths is not None else radius_pat.max(axis=0)
    w_center = np.zeros(n) if w_center is None else np.asarray(w_center, float)
    enabled = np.zeros((n_q, n_p), bool)
    first, last = (None if free else np.zeros((n_q, n_p, n), np.int32) for _ in range(2))
    succ = np.zeros((n_q, n_p, n))
    shape = np.asarray(Xp.shape)
    in_lo, in_hi = _border(Xp, X_lo, X_hi) if given else (X_lo, X_hi)
    rows = _FreeRows(Xp, n_p, per) if free else None
    if per.any() and not free:
        start = np.zeros((n_q, n_p, n), np.int32)
        count = np.zeros((n_q, n_p, n), np.int32)
    for p in range(n_p):
        u = np.broadcast_to(Up.points[p], (n_q, Up.points.shape[1]))
        w = np.broadcast_to(w_center, (n_q, w_center.size))
        c = np.asarray(step(centres, u, w), float)
        succ[:, p] = c
        rad = radius[p] if pat is None else radius_pat[pat, p]
        blo, bhi = c - rad, c + rad
        if free:
            enabled[:, p] = np.all(per | ((blo >= in_lo) & (bhi <= in_hi)), axis=1)
            rows.add(p, enabled[:, p], blo[None], bhi[None])
        elif per.any():
            enabled[:, p], start[:, p], count[:, p], first[:, p], last[:, p] = _wrapped_index_boxes(
                blo, bhi, lo_g, widths, shape, in_lo, in_hi, per
            )
        elif widths is None:
            enabled[:, p], first[:, p], last[:, p] = _index_boxes_edges(
                blo, bhi, Xp.edges, in_lo, in_hi
            )
        else:
            enabled[:, p], first[:, p], last[:, p] = _index_boxes(
                blo, bhi, lo_g, widths, shape, in_lo, in_hi
            )
    if assumption is None:
        make = getattr(growth_bound, "assumption", None)
        assumption = (
            make()
            if callable(make)
            else Assumption(
                name="growth_bound",
                statement="growth_bound(r, u) bounds |xi(x, u, w) - phi(tau, c, u)| "
                "componentwise for |x - c| <= r and every disturbance (Def. VIII.2)",
                certified=False,
            )
        )
    if not how:
        how = (
            "growth bound of Thm. VIII.5"
            if isinstance(growth_bound, LipschitzGrowthBound)
            else "growth bound given by the caller"
        )
    relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=_cell_witness(Xp, per),
        interface=CellInputs(Up),
    )
    out = GridAbstraction(Xp, Up, enabled, first, last, radius, succ, relation, assumption, how)
    if pat is not None:  # per-cell radii: radius_patterns[pattern[q], p]
        out.radius_patterns, out.radius_pattern = radius_pat, pat
    # the enabling box X, within the partition (equal up to rounding of the grid edges)
    out.domain = (
        _box(in_lo, in_hi) if given else _box(np.maximum(X_lo, Xp.lo), np.minimum(X_hi, Xp.hi))
    )
    if free:
        rows.store(out)
    if per.any():
        if not free:
            _attach_rows(out, start, count, per)
        out._note = _periodic_note(out)
        out._sources = (FRR_SOURCE, PERIODIC_SOURCE)
    return _with_record(out, system, method_name)


def _box(lo, hi):
    """A :class:`ddma.core.Box` (the enabling domain of a grid abstraction), or None when
    ``lo > hi`` somewhere (no pair can be enabled)."""
    from ..core import Box

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return Box(lo, hi) if np.all(lo <= hi) else None


def _check_system(system) -> None:
    """A concrete system given to a grid builder must be a discrete-time record (the
    sampled system): the abstraction is related to it, not to a continuous-time one."""
    if system is None:
        return
    from ..core.timedomain import is_continuous_time

    if not hasattr(system, "state_space") or not hasattr(system, "input_space"):
        raise TypeError("system must be a ddma.core system record (state_space, input_space)")
    if is_continuous_time(getattr(system, "time", None)):
        raise ValueError(
            "pass the sampled (discrete-time) system, e.g. system.discretize(tau): the grid "
            "abstraction is related to it"
        )


def _with_record(abst, system, method_name):
    """Attach the concrete system record and the method name to a grid abstraction."""
    if system is not None:
        mine = getattr(abst.time, "period", None)
        theirs = getattr(system.time, "period", None)
        if mine is not None and theirs is not None and float(mine) != float(theirs):
            raise ValueError(
                f"the system's sampling period {theirs} is not the abstraction's period {mine}"
            )
        abst.concrete = system
        if abst.time is None:
            abst.time = system.time
    if method_name:
        abst.method_name = method_name
    return abst


def _index_boxes_edges(blo, bhi, edges, X_lo, X_hi):
    """:func:`_index_boxes` for any rectangular grid (``edges`` per axis): the closed cell
    ``[e_j, e_(j+1)]`` meets ``[blo, bhi]`` when ``e_j <= bhi`` and ``e_(j+1) >= blo`` (up
    to a relative 1e-9 of the smallest cell width of the axis)."""
    enabled = np.all(blo >= X_lo, axis=-1) & np.all(bhi <= X_hi, axis=-1)
    f = np.empty(blo.shape, np.intp)
    g = np.empty(bhi.shape, np.intp)
    for j, e in enumerate(edges):
        e = np.asarray(e, float)
        tol = 1e-9 * float(np.min(np.diff(e)))
        f[..., j] = np.searchsorted(e[1:], blo[..., j] - tol, side="left")
        g[..., j] = np.searchsorted(e[:-1], bhi[..., j] + tol, side="right") - 1
        f[..., j] = np.clip(f[..., j], 0, e.size - 2)
        g[..., j] = np.clip(g[..., j], 0, e.size - 2)
    return enabled, f, g


def build_box_abstraction(
    box_image: Callable,
    X,
    inputs,
    cells,
    *,
    assume_invariant: bool = False,
    assumption: Assumption | None = None,
    how: str = "",
    sources=None,
    note: str | None = None,
    cells_may_leave_X: bool = False,
    periodic=(),
    system=None,
    method_name: str | None = None,
    successor_sets: str = "union",
    margin: float = 0.0,
) -> GridAbstraction:
    """Grid abstraction from any over-approximation of the one-step reachable set of a cell
    by a box, or by a union of boxes.

    - ``box_image(lo, hi, u) -> (ylo, yhi)``: for cells ``[lo, hi]`` (k, n) and inputs ``u``
      (k, m; one input point repeated), arrays (k, n), or (L, k, n) for a union of L boxes,
      such that every successor of every state of the cell under ``u`` and every disturbance
      lies in the box (in one of the boxes). For example
      :meth:`ddma.methods.mixed_monotone.DecompositionFunction.box_image` (Coogan and Arcak 2015,
      Thm. 1).
    - ``X``: the state box; ``cells``: cells per axis of a uniform grid on ``X``, or a
      :class:`ddma.RectangularPartition` with any edges whose box is exactly ``X``, or boxes
      of any size and place that fill ``X`` (:class:`ddma.AdaptiveBoxPartition`,
      :class:`ddma.BoxPartition`, any partition with ``cells_are_boxes``). (No
      centred grid as in :func:`build_abstraction` by default: its cells stick out of ``X``,
      where ``box_image`` and ``assume_invariant`` need not hold; pass such a partition
      with ``cells_may_leave_X=True`` when ``box_image`` holds on all its cells.)
    - ``inputs``: the input points (p, m).
    - ``assume_invariant``: the caller knows that every successor of a state of ``X`` lies
      in ``X`` (F maps X into X, as [coogan2015efficient] assumes in Sec. 3.1). Then no
      pair is disabled and the successors are the cells of ``X`` that meet the box (the
      part outside ``X`` holds no successor); the assumption becomes part of the guarantee.
      Default False: a pair whose box leaves ``X`` is disabled.
    - ``cells_may_leave_X``: allow a partition whose box contains
      ``X`` (for example a centred grid), for a ``box_image`` that is valid on every cell of
      it, also outside ``X`` (for example from Jacobian bounds that hold everywhere). Pairs
      whose box leaves ``X`` stay disabled; not with ``assume_invariant``.
    - ``periodic``: periodic axes as in :func:`build_abstraction` (uniform grid on ``X``,
      or a uniform :class:`ddma.RectangularPartition` with ``cells_may_leave_X``, and one box
      per image; or cells that form no grid; not with ``assume_invariant``).
      ``box_image`` may return boxes outside the period along such an axis; they are taken
      modulo the period.
    - ``assumption``: what ``box_image`` rests on (default: an uncertified "box_image"
      assumption); ``how``: a phrase for the guarantee note; ``sources``: citations of the
      construction (default: [reissig2017feedback] Thm. VIII.4); ``note``: replaces the
      default guarantee note.
    - ``margin``: the relative margin against rounding by which ``box_image`` widened its
      boxes (:func:`ddma.core.sets.widen`), 0 when it did not. A box may pass ``X`` by this
      margin only.
    - ``system``: the concrete (discrete-time) system record, kept as the concrete side of
      :meth:`GridAbstraction.as_abstraction`; ``method_name``: the method's name in the
      record (default ``"ddma.symbolic"``).

    The successor cells of a pair are the closed cells that meet the box (the union of the
    cells meeting each box); a pair is enabled only when every box, as computed before
    it was widened by ``margin``, lies in ``X`` (unless ``assume_invariant``).
    Then "x lies in the cell" is a feedback refinement relation from
    the concrete system to the abstraction (Def. V.2 of [reissig2017feedback]: the
    successors of every related state are related only to successor cells) [elementary, as
    in Thm. VIII.4]. With L > 1 the pair's ``first``/``last`` hold the hull of the parts
    (see :class:`GridAbstraction`); ``successor_sets`` (``"union"``, default, or
    ``"hull"``) is stored as :attr:`GridAbstraction.successor_sets`, how synthesis reads
    such a union.
    """
    from .. import ClippedGrid, FinitePointPartition, RectangularPartition
    from ..core.relations import CellInputs, Relation

    _check_system(system)
    if successor_sets not in ("union", "hull"):
        raise ValueError("successor_sets must be 'union' or 'hull'")
    n = int(np.asarray(X.lo).size)
    X_lo, X_hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if cells_may_leave_X and assume_invariant:
        raise ValueError("cells_may_leave_X and assume_invariant exclude each other")
    free = _is_free(cells)
    uniform = not free and not isinstance(cells, RectangularPartition)
    if uniform:
        Xp = grid_partition(X, cells)
    else:
        Xp = _given_partition(cells, X_lo, X_hi, cells_may_leave_X)
    if isinstance(Xp, ClippedGrid):  # index arithmetic on its lattice (same cells in X)
        uniform = True
    Up = FinitePointPartition(np.asarray(inputs, float))
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    in_lo, in_hi = _border(Xp, X_lo, X_hi)
    n_q, n_p = Xp.n_cells, Up.n_cells
    shape = np.asarray(Xp.shape)
    enabled = np.zeros((n_q, n_p), bool)
    first, last = (None if free else np.zeros((n_q, n_p, n), np.int32) for _ in range(2))
    parts_first = parts_last = None
    per = _periodic_axes(periodic, n)
    _check_period(Xp, X_lo, X_hi, per)
    if per.any():
        if assume_invariant:
            raise ValueError("periodic axes and assume_invariant exclude each other")
    if per.any() and not free:
        even = None if uniform else _even_lattice(Xp)
        start = np.zeros((n_q, n_p, n), np.int32)
        count = np.zeros((n_q, n_p, n), np.int32)
    rows = _FreeRows(Xp, n_p, per) if free else None
    if per.any() and not free and not uniform:
        uniform, (lo_g, widths) = True, even
    elif uniform:
        lo_g, widths = Xp.lattice() if isinstance(Xp, ClippedGrid) else (lo[0], hi[0] - lo[0])
    for p in range(n_p):
        u = np.broadcast_to(Up.points[p], (n_q, Up.points.shape[1]))
        ylo, yhi = (np.asarray(a, float) for a in box_image(lo, hi, u))
        if ylo.ndim == 2:
            ylo, yhi = ylo[None], yhi[None]
        if ylo.shape != yhi.shape or ylo.shape[1:] != (n_q, n):
            raise ValueError(
                f"box_image must return two arrays of shape ({n_q}, {n}) or (L, {n_q}, {n}), "
                f"got {ylo.shape} and {yhi.shape}"
            )
        if np.any(np.isnan(ylo)) or np.any(np.isnan(yhi)) or np.any(ylo > yhi):
            raise ValueError("box_image returned an empty or undefined box")
        if assume_invariant:  # successors lie in X: keep the part of each box inside X
            ylo, yhi = np.maximum(ylo, X_lo), np.minimum(yhi, X_hi)
            if np.any(ylo > yhi):
                raise ValueError(
                    "a box image misses X although assume_invariant=True: F does not map X into X"
                )
        if free:
            ok = np.ones(ylo.shape[:2], bool)
        elif per.any():
            if ylo.shape[0] != 1:
                raise ValueError("periodic axes need one box per image")
            ok, st, ct, f, g = _wrapped_index_boxes(
                ylo[0], yhi[0], lo_g, widths, shape, X_lo, X_hi, per
            )
            start[:, p], count[:, p] = st, ct
            ok, f, g = ok[None], f[None], g[None]
        elif uniform:
            ok, f, g = _index_boxes(ylo, yhi, lo_g, widths, shape, X_lo, X_hi)
        else:
            ok, f, g = _index_boxes_edges(ylo, yhi, Xp.edges, X_lo, X_hi)
        if assume_invariant:
            ok = np.ones_like(ok)
        else:  # a state past the last cell has no cell and no input
            ok = boxes_inside(ylo[..., ~per], yhi[..., ~per], in_lo[~per], in_hi[~per], margin)
        if free:
            enabled[:, p] = ok.all(axis=0)
            if successor_sets == "hull":
                ylo, yhi = ylo.min(axis=0)[None], yhi.max(axis=0)[None]
            rows.add(p, enabled[:, p], ylo, yhi)
            continue
        L = ylo.shape[0]
        if L > 1 and parts_first is None:
            parts_first = np.zeros((n_q, n_p, L, n), np.int32)
            parts_last = np.zeros((n_q, n_p, L, n), np.int32)
        if parts_first is not None:
            if parts_first.shape[2] != L:
                raise ValueError("box_image must return the same number of boxes for every input")
            parts_first[:, p] = np.moveaxis(f, 0, 1)
            parts_last[:, p] = np.moveaxis(g, 0, 1)
        enabled[:, p] = ok.all(axis=0)
        first[:, p] = f.min(axis=0)
        last[:, p] = g.max(axis=0)
    if assumption is None:
        assumption = Assumption(
            name="box_image",
            statement="box_image(lo, hi, u) contains every successor of every state of the "
            "cell [lo, hi] under u and every disturbance",
            certified=False,
        )
    if assume_invariant:
        params = dict(assumption.parameters)
        params["X_invariant"] = True
        assumption = dataclasses.replace(
            assumption,
            statement=assumption.statement + "; and every successor of a state of X lies in X "
            "(F maps X into X, given by the caller)",
            parameters=params,
        )
    relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=_cell_witness(Xp, per),
        interface=CellInputs(Up),
    )
    if note is None:
        note = (
            "Each state is related to the one cell that locates it, a sub-relation of 'x in "
            "the closed cell', still a feedback refinement [elementary]; "
            + (
                "X is invariant by assumption, so the part of a box outside X holds no "
                "successor [elementary]"
                if assume_invariant
                else "pairs whose image leaves X are disabled, which keeps a feedback "
                "refinement (Def. V.2, Prop. VII.1 of reissig2017feedback) [elementary]"
            )
        )
    out = GridAbstraction(
        Xp,
        Up,
        enabled,
        first,
        last,
        None,
        None,
        relation,
        assumption,
        how or "box image given by the caller",
        sources=sources,
        note=note,
        parts_first=parts_first,
        parts_last=parts_last,
    )
    out.successor_sets = successor_sets
    # the enabling box X, within the partition (equal up to rounding of the grid edges)
    out.domain = _box(in_lo, in_hi)
    if free:
        rows.store(out)
    if per.any():
        if not free:
            _attach_rows(out, start, count, per)
        out._note = (note + "; " if note else "") + _periodic_note(out).replace(
            "The growth bound must hold for the sampled system the centre successors come "
            "from (exact solutions, or an integration error the growth bound absorbs)",
            "box_image must contain every successor of every state of the cell, and the "
            "map must commute with the period: F(x + p, u) is F(x, u) + p",
        )
        out._sources = tuple(out._sources or (FRR_SOURCE,)) + (PERIODIC_SOURCE,)
    return _with_record(out, system, method_name)
