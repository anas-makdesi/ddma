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
of mixed-monotone systems in :mod:`ddma.mixed_monotone` (Coogan and Arcak 2015, Thm. 2);
a union of boxes (a disturbance set made of several boxes) is allowed.

Not yet covered (see docs/methods/reissig2017.md): periodic coordinates (Thm. VIII.7),
measurement errors (Sec. VI-B), finer covers of a cell (remark after Thm. VIII.4).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

from .core import Assumption, Citation, Guarantee, RelationHolds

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

    Both terms come from one matrix exponential (Van Loan): the exponential of
    :math:`\\begin{pmatrix} L & \\bar w \\\\ 0 & 0 \\end{pmatrix}\\tau` holds
    :math:`e^{L\\tau}` and :math:`\\int_0^\\tau e^{Ls}\\bar w\\,ds`. Results are widened by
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
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = L
        M[:n, n] = w
        E = _expm(M * self.tau)
        out = (np.maximum(E[:n, :n], 0.0), np.maximum(E[:n, n], 0.0))
        self._cache[key] = out
        return out

    def __call__(self, r, u=None) -> np.ndarray:
        """:math:`\\beta(r, u)` for half-widths ``r`` (n,) and one input point ``u``."""
        Phi, psi = self.matrices(u)
        r = np.asarray(r, float)
        if np.any(r < 0):
            raise ValueError("r must be nonnegative")
        return (Phi @ r + psi) * (1 + _MARGIN)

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


def _expm(M) -> np.ndarray:
    """Matrix exponential by scaling and squaring with a degree-20 Taylor polynomial (numpy
    only; small matrices). Agrees with scipy.linalg.expm to about 1e-14 relative on the
    matrices of the tests."""
    M = np.asarray(M, float)
    norm = float(np.max(np.sum(np.abs(M), axis=0))) if M.size else 0.0
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    A = M / 2.0**s
    E = np.eye(M.shape[0])
    term = np.eye(M.shape[0])
    for k in range(1, 21):
        term = term @ A / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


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
    ``first``/``last`` hold the index box of their hull (what synthesis uses; sound, as the
    hull contains every successor [elementary]) and ``parts_first``/``parts_last``
    (n_q, p, L, n) the index box of each part; :meth:`successor_cells` and
    :meth:`n_transitions` use the exact union.

    When a successor set finer than a box is known (for example a zonotope from CORA or
    JuliaReach, :func:`ddma.oracles.build_oracle_abstraction` with ``use_sets=True``),
    ``succ_ptr`` (n_q * p + 1) and ``succ_idx`` hold the exact successor cells of every pair
    in compressed rows (pair ``(q, p)`` is row ``q * n_p + p``; a disabled pair has an empty
    row); ``first``/``last`` still hold their index box (a superset, so code that reads only
    the boxes stays sound [elementary]). :meth:`successor_cells`, :meth:`n_transitions`,
    :func:`ddma.safety` and :func:`ddma.reach_avoid` then use the exact rows.

    This is the one grid-abstraction class of ddma: the data-driven grid abstractions
    :class:`ddma.growth_bound.GrowthBoundAbstraction` (Ajeleye et al. 2023) and
    :class:`ddma.scenario_growth.ScenarioGrowthAbstraction` (Kazemi et al. 2024) are
    subclasses that add their fitted data and their own :attr:`guarantee`; they keep their
    per-pair radii and centre successors (n_q, p, n) under their own names (``reach``,
    ``center_succ`` / ``nominal_succ``), so ``radius`` and ``centre_successors`` stay
    ``None`` there and keep the shape (p, n) and (n_q, p, n) wherever they are set. ``time``
    is the sampling period when the builder knows it (the data-driven subclasses), else
    ``None`` (the default time domain of :class:`ddma.core.GridFiniteSystem`).
    """

    lazy = False
    # defaults that subclasses (dataclasses with their own fields) may leave unset
    radius = None
    centre_successors = None
    parts_first = None
    parts_last = None
    succ_ptr = None
    succ_idx = None
    time = None
    #: the box on which pairs are enabled (an enabled reach box lies in it), a
    #: :class:`ddma.core.Box`; None: the partition's box
    domain = None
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
        from .core.systems import GridFiniteSystem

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
        builder, else an :class:`ddma.core.UnknownSystem` on :attr:`domain` with the input
        points as its finite input set and the abstraction's time domain. Its state space
        must be the box :attr:`domain` on which pairs are enabled (else ValueError) and its
        input set must contain the input points (:math:`U_a \\subseteq U_c`); a
        continuous-time record raises ValueError (pass its sampled system, e.g.
        ``system.discretize(tau)``, whose solutions the growth bound or box image is about).

        The concrete side is the system restricted to that box (successors outside it
        dropped) and to the input points, not Reissig's sampled system on
        :math:`\\mathbb{R}^n` with overflow cells (Def. VIII.1, VIII.3): the relation still
        is a feedback refinement [elementary]: restricting successors only shrinks
        :math:`Q(F_1)` in condition (ii), and an enabled pair's reach box lies in the box,
        so the related states keep the input in condition (i); disabling pairs is allowed
        (Sec. VII, remark after Prop. VII.1). An enabled reach box may exceed the box by the
        rounding slack of :func:`build_box_abstraction` (a relative 2e-12).
        """
        from .core import Box, DiscreteTime, Method, UnknownSystem
        from .core.abstractions import Abstraction
        from .core.timedomain import is_continuous_time

        box = self.domain if self.domain is not None else Box(self.X.lo, self.X.hi)
        concrete = self.concrete if system is None else system
        if concrete is None:
            concrete = UnknownSystem(
                box,
                self.U.set,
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
        method = Method(self.method_name, tuple(g.sources), self.method_parameters())
        return Abstraction(concrete, self.finite_system(), relation, (g,), method)

    def _record_relation(self):
        """``(relation, guarantee)`` of :meth:`as_abstraction` (subclasses whose
        :attr:`relation` is not the cell relation return their cell relation here)."""
        return self.relation, self.guarantee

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
        of the parts, if any)."""
        if self.succ_ptr is not None:
            return int(self.succ_ptr[-1])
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
        if self.parts_first is None:
            boxes = [(self.first[q, p], self.last[q, p])]
        else:
            boxes = list(zip(self.parts_first[q, p], self.parts_last[q, p]))
        out = []
        for f, la in boxes:
            axes = [np.arange(a, b + 1) for a, b in zip(f, la)]
            grid = np.meshgrid(*axes, indexing="ij")
            out.append(np.ravel_multi_index(tuple(g.ravel() for g in grid), self.X.shape))
        return np.unique(np.concatenate(out))

    def pair_boxes(self, q, p):
        """``(enabled, first, last)`` of the pairs ``(q[i], p[i])``."""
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


def grid_partition(X, cells, centred: bool = False):
    """Uniform grid of ``cells`` per axis on the box ``X``; with ``centred`` the cell
    centres lie on both ends of every axis (spacing ``(hi - lo) / (cells - 1)``), so the
    grid box sticks out of ``X`` by half a cell, as the grid of [reissig2017feedback],
    Sec. IX-A."""
    from . import RectangularPartition

    cells = np.asarray(cells, int)
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if cells.shape != lo.shape or np.any(cells < (2 if centred else 1)):
        raise ValueError(
            f"cells must give {lo.size} counts, each at least {2 if centred else 1}, got "
            f"{cells.tolist()}"
        )
    if centred:
        half = (hi - lo) / (cells - 1) / 2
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
    centred: bool = False,
    assumption: Assumption | None = None,
    how: str = "",
    system=None,
    method_name: str | None = None,
) -> GridAbstraction:
    """The abstraction of [reissig2017feedback], Def. VIII.3, on a uniform grid.

    - ``step(x, u, w)``: the sampled system's unperturbed successor
      :math:`\\varphi(\\tau, x, u)` for batches ``x`` (k, n), ``u`` (k, m), ``w`` (k, n_w);
      it is called with ``w = w_center`` (default zeros of length n; for
      :math:`W = [w_{lo}, w_{hi}]` pass its centre, with the growth bound built for the
      half-widths).
    - ``X``: the state box (:class:`ddma.core.Box` or anything with ``lo``, ``hi``,
      ``dim``); ``cells``: cells per axis; ``centred``: see :func:`grid_partition`.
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
    from . import FinitePointPartition
    from .core.relations import CellInputs, CellMembership, Relation

    if not callable(step) and hasattr(step, "state_space"):  # a system record
        _check_system(step)
        system = step if system is None else system
        step = step.step
    _check_system(system)
    n = int(np.asarray(X.lo).size)
    if w_center is None and system is not None and getattr(system, "n_w", None) is not None:
        w_center = np.zeros(int(system.n_w))  # the record's disturbance dimension
    Xp = grid_partition(X, cells, centred)
    lo_g = np.array([e[0] for e in Xp.edges])
    Up = FinitePointPartition(np.asarray(inputs, float))
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    centres = (lo + hi) / 2
    widths = hi[0] - lo[0]
    n_q, n_p = Xp.n_cells, Up.n_cells
    r = widths / 2 * (1 + _MARGIN)
    radius = np.array([growth_bound(r, Up.points[p]) for p in range(n_p)], float)
    if radius.shape != (n_p, n) or np.any(~np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError("growth_bound must return n finite nonnegative radii")
    w_center = np.zeros(n) if w_center is None else np.asarray(w_center, float)
    enabled = np.zeros((n_q, n_p), bool)
    first = np.zeros((n_q, n_p, n), np.int32)
    last = np.zeros((n_q, n_p, n), np.int32)
    succ = np.zeros((n_q, n_p, n))
    shape = np.asarray(Xp.shape)
    X_lo, X_hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    for p in range(n_p):
        u = np.broadcast_to(Up.points[p], (n_q, Up.points.shape[1]))
        w = np.broadcast_to(w_center, (n_q, w_center.size))
        c = np.asarray(step(centres, u, w), float)
        succ[:, p] = c
        blo, bhi = c - radius[p], c + radius[p]
        enabled[:, p], first[:, p], last[:, p] = _index_boxes(
            blo, bhi, lo_g, widths, shape, X_lo, X_hi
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
        witness=CellMembership(Xp),
        interface=CellInputs(Up),
    )
    out = GridAbstraction(Xp, Up, enabled, first, last, radius, succ, relation, assumption, how)
    # the enabling box X, within the partition (equal up to rounding of the grid edges)
    out.domain = _box(np.maximum(X_lo, Xp.lo), np.minimum(X_hi, Xp.hi))
    return _with_record(out, system, method_name)


def _box(lo, hi):
    """A :class:`ddma.core.Box` (the enabling domain of a grid abstraction), or None when
    ``lo > hi`` somewhere (no pair can be enabled)."""
    from .core import Box

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return Box(lo, hi) if np.all(lo <= hi) else None


def _check_system(system) -> None:
    """A concrete system given to a grid builder must be a discrete-time record (the
    sampled system): the abstraction is related to it, not to a continuous-time one."""
    if system is None:
        return
    from .core.timedomain import is_continuous_time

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
    system=None,
    method_name: str | None = None,
) -> GridAbstraction:
    """Grid abstraction from any over-approximation of the one-step reachable set of a cell
    by a box, or by a union of boxes.

    - ``box_image(lo, hi, u) -> (ylo, yhi)``: for cells ``[lo, hi]`` (k, n) and inputs ``u``
      (k, m; one input point repeated), arrays (k, n), or (L, k, n) for a union of L boxes,
      such that every successor of every state of the cell under ``u`` and every disturbance
      lies in the box (in one of the boxes). For example
      :meth:`ddma.mixed_monotone.DecompositionFunction.box_image` (Coogan and Arcak 2015,
      Thm. 1).
    - ``X``: the state box; ``cells``: cells per axis of a uniform grid on ``X``, or a
      :class:`ddma.RectangularPartition` with any edges whose box is exactly ``X``. (No
      centred grid as in :func:`build_abstraction` by default: its cells stick out of ``X``,
      where ``box_image`` and ``assume_invariant`` need not hold; pass such a partition
      with ``cells_may_leave_X=True`` when ``box_image`` holds on all its cells.)
    - ``inputs``: the input points (p, m).
    - ``assume_invariant``: the caller knows that every successor of a state of ``X`` lies
      in ``X`` (F maps X into X, as [coogan2015efficient] assumes in Sec. 3.1). Then no
      pair is disabled and the successors are the cells of ``X`` that meet the box (the
      part outside ``X`` holds no successor); the assumption becomes part of the guarantee.
      Default False: a pair whose box leaves ``X`` is disabled.
    - ``cells_may_leave_X``: allow a :class:`ddma.RectangularPartition` whose box contains
      ``X`` (for example a centred grid), for a ``box_image`` that is valid on every cell of
      it, also outside ``X`` (for example from Jacobian bounds that hold everywhere). Pairs
      whose box leaves ``X`` stay disabled; not with ``assume_invariant``.
    - ``assumption``: what ``box_image`` rests on (default: an uncertified "box_image"
      assumption); ``how``: a phrase for the guarantee note; ``sources``: citations of the
      construction (default: [reissig2017feedback] Thm. VIII.4); ``note``: replaces the
      default guarantee note.
    - ``system``: the concrete (discrete-time) system record, kept as the concrete side of
      :meth:`GridAbstraction.as_abstraction`; ``method_name``: the method's name in the
      record (default ``"ddma.symbolic"``).

    The successor cells of a pair are the closed cells that meet the box (the union of the
    cells meeting each box); a pair is enabled only when every box lies in ``X`` up to a
    relative 2e-12 (the rounding margin of a box image; unless ``assume_invariant``).
    Then "x lies in the cell" is a feedback refinement relation from
    the concrete system to the abstraction (Def. V.2 of [reissig2017feedback]: the
    successors of every related state are related only to successor cells) [elementary, as
    in Thm. VIII.4]. With L > 1 the pair's ``first``/``last`` hold the hull of the parts
    (see :class:`GridAbstraction`).
    """
    from . import FinitePointPartition, RectangularPartition
    from .core.relations import CellInputs, CellMembership, Relation

    _check_system(system)
    n = int(np.asarray(X.lo).size)
    X_lo, X_hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    if cells_may_leave_X and assume_invariant:
        raise ValueError("cells_may_leave_X and assume_invariant exclude each other")
    if isinstance(cells, RectangularPartition) and cells_may_leave_X:
        Xp = cells
        tol = 1e-12 * (1 + max(np.abs(X_lo).max(), np.abs(X_hi).max()))
        if Xp.ndim != n or np.any(Xp.lo > X_lo + tol) or np.any(Xp.hi < X_hi - tol):
            raise ValueError("the partition's box must contain X")
        uniform = False
    elif isinstance(cells, RectangularPartition):
        Xp = cells
        if Xp.ndim != n or not (
            np.allclose(Xp.lo, X_lo, rtol=0, atol=1e-12 * (1 + np.abs(X_lo)).max())
            and np.allclose(Xp.hi, X_hi, rtol=0, atol=1e-12 * (1 + np.abs(X_hi)).max())
        ):
            raise ValueError("the partition's box must be X")
        uniform = False
    else:
        Xp = grid_partition(X, cells)
        uniform = True
    lo_g = np.array([e[0] for e in Xp.edges])
    Up = FinitePointPartition(np.asarray(inputs, float))
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    widths = hi[0] - lo[0]
    n_q, n_p = Xp.n_cells, Up.n_cells
    shape = np.asarray(Xp.shape)
    enabled = np.zeros((n_q, n_p), bool)
    first = np.zeros((n_q, n_p, n), np.int32)
    last = np.zeros((n_q, n_p, n), np.int32)
    parts_first = parts_last = None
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
        if uniform:
            ok, f, g = _index_boxes(ylo, yhi, lo_g, widths, shape, X_lo, X_hi)
        else:
            ok, f, g = _index_boxes_edges(ylo, yhi, Xp.edges, X_lo, X_hi)
        if assume_invariant:
            ok = np.ones_like(ok)
        else:  # a box that only reaches X's faces through the rounding margin of the
            # caller's box image (e.g. a relative 1e-12) stays enabled
            slack_lo = 2e-12 * (1 + np.abs(X_lo))
            slack_hi = 2e-12 * (1 + np.abs(X_hi))
            ok = np.all(ylo >= X_lo - slack_lo, axis=-1) & np.all(yhi <= X_hi + slack_hi, axis=-1)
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
        witness=CellMembership(Xp),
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
    # the enabling box X, within the partition (equal up to rounding of the grid edges)
    out.domain = _box(np.maximum(X_lo, Xp.lo), np.minimum(X_hi, Xp.hi))
    return _with_record(out, system, method_name)
