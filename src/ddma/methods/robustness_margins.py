"""How much extra disturbance a grid controller tolerates (Ait Si, Girard and Saoud 2026).

A controller made on a grid abstraction is proven for the disturbances the abstraction was
built with. It usually tolerates more. `aitsi2026specification` (arXiv:2606.28143v1) computes,
for every cell :math:`q` and input :math:`p`, a number :math:`\\gamma(q, p)` such that the same
controller still meets the same goal for every system

.. math:: x^+ \\in f(x, u, W) + \\{e : \\|e\\|_\\infty \\le \\varepsilon(x, u)\\}, \\qquad
          \\varepsilon(x, u) < \\gamma(q(x), u).

Nothing is synthesized again. The margin of one set :math:`A` of cells is the distance from the
box that bounds the successors of :math:`(q, p)` to the nearest cell outside :math:`A` (eq. (4),
the map :math:`\\eta`). The margin of a controller is the smallest margin over the sets
:math:`Z_i` of its fixed point that contain all successors of the pair (eq. (5), the map
:math:`\\gamma`; :math:`\\eta(q, p, A \\cap B) = \\min(\\eta(q, p, A), \\eta(q, p, B))`
[elementary]). Below it every step of the fixed point stays the same (Thm. 2), hence the
controller too.

- :class:`ReachBoxes`: a grid with one box (or a union of boxes) per cell and input that
  contains the successors, read as a finite transition system
  (:class:`ddma.core.FiniteTransitions`);
- :func:`layered_controller`: the controllers of Algorithms 1 to 4 (safety, reachability,
  persistence, recurrence) together with the sets of their fixed points;
- :func:`robustness_margins`: :math:`\\gamma` for the pairs the controller uses, for these
  controllers and for those of :func:`ddma.safety` and :func:`ddma.reach_avoid`;
- :func:`abstraction_margins`: :math:`\\eta(q, p, \\Delta(q, p))`, the margin below which the
  whole abstraction stays valid whatever the goal (`aitsi2025symbolic`, Thm. 3.2); never
  larger (Prop. 9);
- :func:`end_date`: until when a finished controller stays proven while the system changes at a
  limited speed: until the change can have used up the smallest margin (R-0358, new).

Theory: R-0148 (with corrections of Props. 5 and 7 of the source).
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Optional

import numpy as np

from ..core.bound.change import ChangeLimit, ValidDates
from ..core.finite_model.finite import FiniteTransitions, _mask
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.end_dates import with_end_date
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, SpecificationSatisfied

__all__ = [
    "GOALS",
    "EndDate",
    "LayeredController",
    "ReachBoxes",
    "RobustnessMargins",
    "abstraction_margins",
    "end_date",
    "layered_controller",
    "robustness_margins",
]

#: the goals of :func:`layered_controller`
GOALS = ("safety", "reachability", "persistence", "recurrence")

SOURCE = "aitsi2026specification"
_THEOREM = {"safety": "Thm. 4", "reachability": "Thm. 5", "persistence": "Thm. 6"}
_THEOREM["recurrence"] = "Thm. 7"
_CHUNK = 250_000  # pairs per vectorized step
_BOXES = Assumption(
    name="reach_boxes",
    statement="every box contains the successors of its cell and input for all disturbances of "
    "the model",
    certified=False,
)


class ReachBoxes(FiniteTransitions):
    """A grid and, per cell ``q`` and input ``p``, a box that contains every successor.

    - ``X``: the grid (:class:`ddma.RectangularPartition`, any edges).
    - ``lo``, ``hi``: (n_q, n_p, n), or (n_q, n_p, L, n) for a union of L boxes: closed boxes
      :math:`\\overline f(q, p)` with :math:`f(x, u_p, w) \\in \\overline f(q, p)` for all
      states ``x`` of the cell and all disturbances ``w`` of the model.
    - ``enabled`` (n_q, n_p): pairs that may be used (default all).
    - ``periodic``: axes on which the states repeat with the grid's extent (angles).
    - ``scale`` (n,): the added disturbance is bounded by
      :math:`|e_j| \\le \\varepsilon \\cdot` ``scale[j]`` (default 1: the source's maximum
      norm; other values are the same statement in rescaled coordinates [elementary]).
    - ``inputs``: the input points (n_p, m), used by :meth:`RobustnessMargins.__call__`.

    The successors of a pair are the closed cells that meet its box (Sec. II-D of the source;
    a cell nearer than 1e-9 of a cell width counts as met). Leaving the grid is the source's
    extra state :math:`q_0`: a pair whose box touches or leaves the border of ``X`` on an axis
    that is not periodic is disabled, because no goal here allows to leave ``X``.
    """

    explicit = False
    #: the abstraction the boxes were taken from (:meth:`from_abstraction`), else None
    abstraction = None

    def __init__(
        self,
        X: RectangularPartition,
        lo,
        hi,
        enabled=None,
        *,
        periodic=(),
        scale=None,
        inputs=None,
    ):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n = X.ndim
        if lo.shape != hi.shape or lo.ndim not in (3, 4) or lo.shape[-1] != n:
            raise ValueError("lo and hi must both have shape (n_q, n_p, n) or (n_q, n_p, L, n)")
        if lo.ndim == 3:
            lo, hi = lo[:, :, None], hi[:, :, None]
        if lo.shape[0] != X.n_cells:
            raise ValueError(f"lo needs one row per cell ({X.n_cells}), got {lo.shape[0]}")
        en = np.ones(lo.shape[:2], bool) if enabled is None else np.array(enabled, bool)
        if en.shape != lo.shape[:2]:
            raise ValueError("enabled must have shape (n_q, n_p)")
        bad = ~(np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)).all(axis=(2, 3))
        if np.any(bad & en):
            raise ValueError("the boxes of enabled pairs must be finite with lo <= hi")
        s = np.ones(n) if scale is None else np.asarray(scale, float)
        if s.shape != (n,) or not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("scale must hold n positive numbers")
        self.X, self.scale = X, s
        self.periodic = tuple(sorted({int(j) for j in periodic}))
        if any(not 0 <= j < n for j in self.periodic):
            raise ValueError("periodic must hold axis indices")
        self.inputs = None if inputs is None else np.asarray(inputs, float)
        if self.inputs is not None and self.inputs.shape[:1] != en.shape[1:]:
            raise ValueError("inputs needs one row per input")
        # Cells per axis with one cell "outside" at each end; a periodic axis is laid out
        # three times, so that a box around the middle copy can grow by a whole period.
        self._upper, self._lower, tol = [], [], []
        for j, e in enumerate(X.edges):
            tol.append(1e-9 * np.diff(e).min())
            if j in self.periodic:
                P = e[-1] - e[0]
                e = np.concatenate([e[:-1] - P, e, e[1:] + P])
            self._upper.append(np.append(e, np.inf))
            self._lower.append(np.insert(e, 0, -np.inf))
        for j in self.periodic:  # move the boxes so that their middle lies in the grid
            e = X.edges[j]
            P = e[-1] - e[0]
            with np.errstate(invalid="ignore"):
                shift = P * np.floor(((lo[..., j] + hi[..., j]) / 2 - e[0]) / P)
            lo, hi = lo.copy(), hi.copy()
            lo[..., j] -= shift
            hi[..., j] -= shift
        self._lo, self._hi = lo, hi
        sizes = [u.size for u in self._upper]
        self._table_shape = tuple(k + 1 for k in sizes)
        self._stride = np.array(
            [int(np.prod(self._table_shape[j + 1 :])) for j in range(n)], np.int64
        )
        first, last = np.empty(lo.shape, np.int32), np.empty(lo.shape, np.int32)
        for j in range(n):
            v = np.where(bad[:, :, None], 0.0, lo[..., j])
            first[..., j] = np.searchsorted(self._upper[j], v - tol[j], "left")
            v = np.where(bad[:, :, None], 0.0, hi[..., j])
            last[..., j] = np.searchsorted(self._lower[j], v + tol[j], "right") - 1
        self._first, self._last = first, last
        mid = [(first[..., j] + last[..., j]) // 2 for j in range(n)]
        self._middle = np.ravel_multi_index(tuple(mid), sizes, mode="clip").astype(np.int32)
        for j in range(n):
            if j not in self.periodic:
                inside = (first[..., j] >= 1) & (last[..., j] <= sizes[j] - 2)
                en &= inside.all(axis=2)
        self._enabled = en
        # taken off every margin: rounding in the distances
        self._slack = 1e-12 * max(1.0, max(np.abs(e).max() for e in X.edges)) / s.min()

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_box_image(cls, box_image, X, inputs, **kwargs) -> ReachBoxes:
        """From ``box_image(lo, hi, u) -> (ylo, yhi)``, as in
        :func:`ddma.methods.symbolic.build_box_abstraction`: for cells ``[lo, hi]`` (k, n) and
        inputs ``u`` (k, m), boxes (k, n) or (L, k, n) that contain every successor."""
        inputs = np.asarray(inputs, float)
        if inputs.ndim != 2:
            raise ValueError("inputs must have shape (n_p, m)")
        lo, hi = X.cell_boxes(np.arange(X.n_cells))
        out_lo, out_hi = [], []
        for u in inputs:
            a, b = box_image(lo, hi, np.broadcast_to(u, (len(lo), u.size)))
            a, b = np.asarray(a, float), np.asarray(b, float)
            if a.ndim == 3:
                a, b = np.moveaxis(a, 0, 1), np.moveaxis(b, 0, 1)
            out_lo.append(a)
            out_hi.append(b)
        return cls(X, np.stack(out_lo, 1), np.stack(out_hi, 1), inputs=inputs, **kwargs)

    @classmethod
    def from_abstraction(cls, abst, *, scale=None, boxes: str = "cells") -> ReachBoxes:
        """From a :class:`ddma.methods.symbolic.GridAbstraction` or a
        :class:`ddma.SymbolicAbstraction`.

        With a growth bound the boxes are the successors of the centres plus or minus the
        growth radii. An abstraction that does not store its boxes is read through its
        successor cells: the box is their hull. That is a larger box, so the margins are
        smaller, but valid (:meth:`on_cells`). (Periodic axes need the real boxes: use
        :meth:`from_box_image`.) ``boxes="model"`` asks the model of a
        :class:`ddma.SymbolicAbstraction` for its boxes again: larger margins, one more
        evaluation of the model per enabled pair. Without effect where there is no such model,
        and where the abstraction clips its boxes (``assumption``, ``projection``).

        Refused, because a distance on their grid is not a disturbance that may be added to
        the state: other classes (for example grids in a linear frame, or relations that hold
        for most states only), clipped grids, grids larger than the state set, and lists of
        successors without boxes."""
        from .data_abstraction import SymbolicAbstraction
        from .symbolic import GridAbstraction

        if type(abst) not in (GridAbstraction, SymbolicAbstraction):
            raise TypeError(
                f"margins of a {type(abst).__name__} are not supported; give the boxes "
                "themselves to ReachBoxes"
            )
        if boxes not in ("cells", "model"):
            raise ValueError('boxes must be "cells" or "model"')
        X = abst.X
        if type(X) is not RectangularPartition:
            raise ValueError("margins need a plain rectangular grid (no clipped cells)")
        if getattr(abst, "coverage", None) is not None:
            raise ValueError("the abstraction must hold for every state")
        if abst.domain is not None:
            for e, a, b in zip(X.edges, abst.domain.lo, abst.domain.hi):
                if max(abs(e[0] - a), abs(e[-1] - b)) > 1e-9 * np.diff(e).min():
                    raise ValueError("the grid must cover exactly the set of enabled states")
        kw = dict(periodic=getattr(abst, "periodic", ()), scale=scale)
        kw["inputs"] = getattr(abst.U, "points", None)
        centre = getattr(abst, "centre_successors", None)
        if centre is not None and getattr(abst, "radius", None) is not None:
            if getattr(abst, "radius_pattern", None) is None:
                r = abst.radius[None]
            else:
                r = abst.radius_patterns[abst.radius_pattern]
            out = cls(X, centre - r, centre + r, abst.enabled, **kw)
            out.abstraction = abst
            return out
        if kw["periodic"]:
            raise ValueError(
                "this abstraction has periodic axes and does not store its boxes: build "
                "ReachBoxes with from_box_image(..., periodic=...)"
            )
        if getattr(abst, "lazy", False) or getattr(abst, "first", None) is None:
            raise ValueError("the abstraction must hold its successor cells")
        if abst.succ_ptr is not None:
            raise ValueError("abstractions that store only successor lists are not supported")
        if boxes == "model" and hasattr(abst, "sim_map") and abst._assumption is None:
            lo = np.zeros((*abst.enabled.shape, X.ndim))
            hi = lo.copy()
            q, p = np.nonzero(abst.enabled)
            for a in range(0, q.size, _CHUNK):
                i = (q[a : a + _CHUNK], p[a : a + _CHUNK])
                lo[i], hi[i] = abst._successor_boxes(*i)
            out = cls(X, lo, hi, abst.enabled, **kw)
            out.abstraction = abst
            return out
        first, last = abst.first, abst.last
        if getattr(abst, "parts_first", None) is not None and abst.successor_sets == "union":
            first, last = abst.parts_first, abst.parts_last
        first, last = np.asarray(first), np.asarray(last)
        middle = [(e[1:] + e[:-1]) / 2 for e in X.edges]
        lo = np.stack([m[first[..., j]] for j, m in enumerate(middle)], -1)
        hi = np.stack([m[last[..., j]] for j, m in enumerate(middle)], -1)
        out = cls(X, lo, hi, abst.enabled, **kw).on_cells()
        out.abstraction = abst
        return out

    def on_cells(self) -> ReachBoxes:
        """The same transitions with every box enlarged to the cells it meets. The margins
        are then measured from the successor cells: smaller, but valid. They are sums of cell
        widths, and 0 when a neighbour of a successor cell is not allowed."""
        out = copy.copy(self)
        out._lo, out._hi = np.zeros(self._lo.shape), np.zeros(self._hi.shape)
        en = np.broadcast_to(self._enabled[:, :, None], self._lo.shape[:3])
        for j in range(self.X.ndim):
            out._lo[en, j] = self._lower[j][self._first[en, j]]
            out._hi[en, j] = self._upper[j][self._last[en, j]]
        return out

    # ------------------------------------------------------------------ finite contract
    @property
    def n_states(self) -> int:
        """Number of cells."""
        return self._enabled.shape[0]

    @property
    def n_inputs(self) -> int:
        """Number of inputs."""
        return self._enabled.shape[1]

    @property
    def enabled_mask(self) -> np.ndarray:
        """(n_q, n_p) bool: usable pairs whose box lies inside ``X``."""
        return self._enabled

    def successors(self, q: int, p: int) -> np.ndarray:
        """The cells that meet the box of the pair, sorted."""
        q, p = int(q), int(p)
        if not self._enabled[q, p]:
            return np.zeros(0, np.intp)
        out = []
        for f, la in zip(self._first[q, p], self._last[q, p]):
            axes = []
            for j, k in enumerate(self.X.shape):
                i = np.arange(f[j], la[j] + 1) - 1
                axes.append(np.unique(i % k) if j in self.periodic else i)
            grid = np.meshgrid(*axes, indexing="ij")
            out.append(np.ravel_multi_index(tuple(g.ravel() for g in grid), self.X.shape))
        return np.unique(np.concatenate(out))

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """(len(states), n_p): enabled and every successor in ``W``."""
        states = np.asarray(states, np.intp).ravel()
        bad = self._forbidden(W)
        table, bad = self._table(bad), bad.ravel()
        good = self._enabled[states]
        step = max(1, _CHUNK // max(1, self.n_inputs))
        for a in range(0, states.size, step):
            part = good[a : a + step]
            # most pairs fail already at the middle cell of a box
            i, p = np.nonzero(part & ~bad[self._middle[states[a : a + step]]].any(axis=2))
            q = states[a + i]
            part[:] = False
            part[i, p] = (self._count(table, self._first[q, p], self._last[q, p]) == 0).all(axis=1)
        return good

    # ------------------------------------------------------------------ geometry
    def cell_of(self, x) -> np.ndarray:
        """Cell index of each row of ``x`` (-1 outside), periodic axes reduced."""
        x = np.array(x, float, ndmin=2)
        for j in self.periodic:
            e = self.X.edges[j]
            x[:, j] = e[0] + np.mod(x[:, j] - e[0], e[-1] - e[0])
        q = np.full(len(x), -1, np.int64)
        ok = np.flatnonzero(self.X.contains(x))
        if ok.size:
            q[ok] = self.X.index_of(x[ok])
        return q

    def _forbidden(self, W) -> np.ndarray:
        """The cells outside W and those outside the grid, in the layout of the edges."""
        bad = ~_mask(W, self.n_states).reshape(self.X.shape)
        n = bad.ndim
        for j in sorted(range(n), key=lambda j: j not in self.periodic):  # periodic first
            pad = [(0, 0)] * n
            pad[j] = (1, 1)
            if j in self.periodic:
                bad = np.concatenate([bad] * 3, axis=j)
            bad = np.pad(bad, pad, constant_values=j not in self.periodic)
        return bad

    def _table(self, bad) -> np.ndarray:
        """Flat summed-area table of :meth:`_forbidden`."""
        n = bad.ndim
        table = np.zeros(self._table_shape, np.int32)
        table[(slice(1, None),) * n] = bad
        for j in range(n):
            np.cumsum(table, axis=j, out=table)
        return table.ravel()

    def _count(self, table, first, last) -> np.ndarray:
        """Number of forbidden cells in the index boxes (..., n)."""
        n = first.shape[-1]
        a = [first[..., j] * self._stride[j] for j in range(n)]
        b = [(last[..., j] + 1) * self._stride[j] for j in range(n)]
        out = np.zeros(first.shape[:-1], np.int64)
        for corner in itertools.product((0, 1), repeat=n):
            i = sum(b[j] if c else a[j] for j, c in enumerate(corner))
            t = table.take(i)
            if (n - sum(corner)) % 2:
                out -= t
            else:
                out += t
        return out

    def distance(self, q, p, W, bound=None) -> np.ndarray:
        """:math:`\\eta` of eq. (4) for the pairs ``(q[i], p[i])`` and the set of cells ``W``:
        the smallest growth at which a box of the pair touches a cell outside ``W`` or the
        border of ``X`` (``inf`` if that never happens, 0 when a successor cell is already
        outside ``W``). ``bound``: values known to be enough, the answer is the smaller of
        the two (saves work)."""
        q, p = np.asarray(q, np.intp).ravel(), np.asarray(p, np.intp).ravel()
        out = np.full(q.size, np.inf) if bound is None else np.array(bound, float)
        table = self._table(self._forbidden(W))
        for a in range(0, q.size, _CHUNK):
            r = slice(a, a + _CHUNK)
            for part in range(self._lo.shape[2]):
                i = (q[r], p[r], part)
                out[r] = self._grow(
                    table, self._lo[i], self._hi[i], self._first[i], self._last[i], out[r]
                )
        out[~self._enabled[q, p]] = 0.0
        return out

    def _touches(self, table, box, j, up, r, k):
        """The boxes ``r``, grown until they reach their ``k``-th next cell above (``up``) or
        below on axis ``j``: whether they touch a forbidden cell, and how much they grew."""
        lo, hi, first, last = (b[r] for b in box)
        if up:
            at = last[:, j] + k
            d = (self._lower[j][at] - hi[:, j]) / self.scale[j]
        else:
            at = first[:, j] - k
            d = (lo[:, j] - self._upper[j][at]) / self.scale[j]
        for i, s in enumerate(self.scale):
            a = np.searchsorted(self._upper[i], lo[:, i] - d * s, "left")
            b = np.searchsorted(self._lower[i], hi[:, i] + d * s, "right") - 1
            first[:, i] = np.minimum(first[:, i], a)
            last[:, i] = np.maximum(last[:, i], b)
        # the cell aimed at, whatever the rounding
        if up:
            last[:, j] = np.maximum(last[:, j], at)
        else:
            first[:, j] = np.minimum(first[:, j], at)
        return self._count(table, first, last) > 0, d

    def _grow(self, table, lo, hi, first, last, best):
        """:meth:`distance` for one box per row. The answer is a distance to a cell border on
        one of the 2n sides, and "touches a forbidden cell" is monotone in the growth: one
        bisection per side, over the borders nearer than the best value so far."""
        n = lo.shape[1]
        best = best.copy()
        best[self._count(table, first, last) > 0] = 0.0
        for j, up in itertools.product(range(n), (True, False)):
            s = self.scale[j]
            if up:  # the k-th next cell above has the lower edge _lower[last + k]
                with np.errstate(invalid="ignore"):
                    far = np.searchsorted(self._lower[j], hi[:, j] + best * s, "left") - 1
                most = far - last[:, j]
            else:
                with np.errstate(invalid="ignore"):
                    far = np.searchsorted(self._upper[j], lo[:, j] - best * s, "right")
                most = first[:, j] - far
            rows = np.flatnonzero(most > 0)
            if rows.size == 0:
                continue

            k_hi = most[rows]
            box = (lo, hi, first, last)
            hit, d = self._touches(table, box, j, up, rows, k_hi)
            rows, k_hi, d = rows[hit], k_hi[hit], d[hit]
            k_lo = np.zeros(rows.size, k_hi.dtype)  # not touching at k_lo, touching at k_hi
            open_ = np.flatnonzero(k_hi - k_lo > 1)
            while open_.size:
                mid = (k_lo[open_] + k_hi[open_]) // 2
                hit, dm = self._touches(table, box, j, up, rows[open_], mid)
                k_hi[open_[hit]], d[open_[hit]] = mid[hit], dm[hit]
                k_lo[open_[~hit]] = mid[~hit]
                open_ = open_[k_hi[open_] - k_lo[open_] > 1]
            best[rows] = np.minimum(best[rows], np.maximum(d, 0.0))
        return best


@dataclass
class LayeredController:
    """A controller on :class:`ReachBoxes` with the sets of its fixed point.

    ``allowed`` (n_q, n_p); ``domain`` (n_q,); ``layer`` (n_q,): the number of the round in
    which the cell was won (1 is the first, ``inf`` outside the domain; 1 everywhere for
    safety), the source's index :math:`j_L`. ``families``: lists of increasing sets of cells
    (masks) whose predecessors must not change; for recurrence one list per outer round.
    For reachability no input is prescribed in the target.
    """

    reach: ReachBoxes
    goal: str
    allowed: np.ndarray
    domain: np.ndarray
    layer: np.ndarray
    families: list = field(repr=False)
    #: the abstraction a :class:`ddma.Controller` was made on, else None
    source: object = field(default=None, repr=False)

    def allowed_inputs(self, q: int) -> np.ndarray:
        """Indices of the inputs allowed in cell ``q``."""
        return np.flatnonzero(self.allowed[int(q)])


def layered_controller(reach: FiniteTransitions, goal: str, target, safe=None):
    """Solve one of the four goals of the source and keep the sets of the fixed point.

    - ``"safety"`` (Alg. 1): stay in ``target`` for ever;
    - ``"reachability"`` (Alg. 2): enter ``target``; nothing is asked afterwards;
    - ``"persistence"`` (Alg. 3): from some time on, stay in ``target``;
    - ``"recurrence"`` (Alg. 4): visit ``target`` again and again.

    ``target``, ``safe``: masks over the cells. ``safe``: cells that may be used at all
    (for reachability: up to the visit); obstacles are left out here. The controller allows
    the inputs of the first round in which the cell is won (eqs. (6), (9), (11), (14)). The
    sets are those of the source's algorithms run without the other cells (their pairs are
    dropped, and recurrence starts from ``safe`` in place of ``X``). Any
    :class:`ddma.core.FiniteTransitions` can be solved; margins need
    :class:`ReachBoxes`."""
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}")
    n_q = reach.n_states
    target = _mask(target, n_q, "target")
    safe = np.ones(n_q, bool) if safe is None else _mask(safe, n_q, "safe")
    W = target & safe
    if goal == "safety":
        res = reach.safety(W)
        layer = np.where(res.winning, 1.0, np.inf)
        return LayeredController(
            reach, goal, res.allowed, res.winning, layer, [[res.winning.copy()]]
        )
    if goal == "reachability":
        res = reach.reach_avoid(W, ~safe)
        fam = _levels(res.value)
        return LayeredController(reach, goal, res.allowed, res.winning, res.value + 1, [fam])
    solve = _persistence if goal == "persistence" else _recurrence
    allowed, layer, families = solve(reach, W, safe)
    return LayeredController(reach, goal, allowed, np.isfinite(layer), layer, families)


def _levels(value) -> list:
    """The sets {value <= k} for the values k that occur."""
    ks = np.unique(value[np.isfinite(value)])
    return [value <= k for k in ks]


def _persistence(T, W, safe):
    """Alg. 3 on sets of cells (the predecessor of a set of pairs depends on its cells only)."""
    n_q = T.n_states
    allowed = np.zeros((n_q, T.n_inputs), bool)
    layer = np.full(n_q, np.inf)
    Z, family = np.zeros(n_q, bool), []
    while True:
        rest = np.flatnonzero(safe & ~Z)
        down = T.all_in_rows(rest, Z)  # all successors in the previous set
        base = Z.copy()
        base[rest[down.any(axis=1)]] = True
        new = base | (W & safe)  # largest set that is kept from W, or leads to Z
        while True:
            test = np.flatnonzero(new & ~base)
            lost = test[~T.all_in_rows(test, new).any(axis=1)]
            if lost.size == 0:
                break
            new[lost] = False
        won = new[rest]
        if not won.any():
            return allowed, layer, [family]
        r = rest[won]
        allowed[r] = down[won] | (W[r, None] & T.all_in_rows(r, new))
        layer[r] = len(family) + 1
        family.append(new)
        Z = new


def _recurrence(T, W, safe):
    """Alg. 4 on sets of cells; one family per outer round."""
    n_q = T.n_states
    outer, families = safe.copy(), []
    while True:
        allowed = np.zeros((n_q, T.n_inputs), bool)
        layer = np.full(n_q, np.inf)
        r = np.flatnonzero(W & outer)
        good = T.all_in_rows(r, outer)
        rest = np.flatnonzero(outer)
        Z, family = np.zeros(n_q, bool), []
        while True:
            won = good.any(axis=1)
            if not won.any():
                break
            allowed[r[won]] = good[won]
            layer[r[won]] = len(family) + 1
            Z = Z.copy()
            Z[r[won]] = True
            family.append(Z)
            r = rest = rest[~Z[rest]]
            good = T.all_in_rows(r, Z)
        families.append(family)
        if np.array_equal(Z, outer):
            return allowed, layer, families
        outer = Z


@dataclass
class RobustnessMargins:
    """What :func:`robustness_margins` returns.

    ``margin`` (n_q, n_p): :math:`\\gamma(q, p)` for the pairs the controller allows, 0 for
    the others. The added disturbance must stay strictly below the margin; where the margin
    is 0 nothing may be added.
    """

    controller: LayeredController
    margin: np.ndarray

    @cached_property
    def per_state(self) -> np.ndarray:
        """(n_q,): the margin under the best allowed input; ``nan`` outside the domain,
        ``inf`` in the target of a reachability controller."""
        c = self.controller
        out = np.where(c.domain, self.margin.max(axis=1), np.nan)
        if c.goal == "reachability":
            out[c.layer == 1] = np.inf
        return out

    @cached_property
    def best_input(self) -> np.ndarray:
        """(n_q,): the allowed input with the largest margin (the source's controller
        :math:`\\overline{\\mathcal C}`, Sec. IX); -1 where no input is prescribed."""
        m = np.where(self.controller.allowed, self.margin, -1.0)
        best = m.argmax(axis=1)
        return np.where(self.controller.allowed.any(axis=1), best, -1)

    @property
    def uniform(self) -> float:
        """A disturbance bound for all states at once (exclusive), when :attr:`best_input`
        is applied: the smallest :attr:`per_state` over the domain."""
        d = self.controller.domain
        return float(self.per_state[d].min()) if d.any() else 0.0

    def at(self, x) -> np.ndarray:
        """:attr:`per_state` for concrete states ``x`` (k, n); ``nan`` outside the grid."""
        q = self.controller.reach.cell_of(x)
        return np.where(q >= 0, self.per_state[q], np.nan)

    def __call__(self, x) -> Optional[np.ndarray]:
        """The input point with the largest margin at the state ``x``; None where no input
        is prescribed."""
        reach = self.controller.reach
        if reach.inputs is None:
            raise ValueError("ReachBoxes was built without its input points (inputs=)")
        q = int(reach.cell_of(x)[0])
        p = -1 if q < 0 else int(self.best_input[q])
        return None if p < 0 else reach.inputs[p].copy()

    @property
    def guarantee(self) -> Guarantee:
        """The goal is met for every added disturbance below the margin."""
        added = Assumption(
            name="added_disturbance",
            statement="in every step the added disturbance e satisfies |e_j| <= "
            "eps * scale_j with eps < margin(q(x), u), or e = 0",
            certified=False,
        )
        return self._guarantee((added,), self.controller.goal)

    def _guarantee(self, assumptions, claim: str) -> Guarantee:
        """The controller meets its goal, on the boxes and under ``assumptions``."""
        goal = self.controller.goal
        rests_on = []
        for a in (self.controller.reach.abstraction, self.controller.source):
            if a is None or any(a is b for b, _ in rests_on):
                continue
            g = getattr(a, "guarantee", None)
            if g is None:
                raise ValueError("the controller's abstraction carries no guarantee")
            rests_on.append((a, g))
        return Guarantee(
            SpecificationSatisfied(claim),
            assumptions=(_BOXES, *assumptions),
            depends_on=tuple(g for _, g in rests_on),
            sources=(Citation(SOURCE, f"Thm. 2, {_THEOREM[goal]}"),),
            note="the condition is needed only for the inputs the controller uses "
            "[elementary, R-0148]",
            results=("R-0148",),
        )


def robustness_margins(reach: ReachBoxes, controller) -> RobustnessMargins:
    """An added disturbance, per cell and allowed input, below which ``controller`` keeps its
    proof: :math:`\\gamma` of eq. (5). Larger ones may be harmless too (R-0148, item 7).

    ``controller``: a :class:`LayeredController` on ``reach`` (or on the ``reach`` whose
    :meth:`~ReachBoxes.on_cells` is given), or a :class:`ddma.Controller`
    made by :func:`ddma.safety` or :func:`ddma.reach_avoid` on the abstraction ``reach`` was
    made from (without progress facts). A pair of such a controller gets the margin 0 when its
    box touches the border of ``X``, or when ``reach`` has successors with which the
    controller's own argument does not work.

    For the safety, reachability and persistence controllers this is the value of Props. 3, 5
    and 7 of the source. (Props. 5 and 7 are printed for all winning pairs; they hold for the
    inputs the controller allows: R-0148.)"""
    if not isinstance(reach, ReachBoxes):
        raise TypeError("reach must be a ReachBoxes")
    if not isinstance(controller, LayeredController):
        controller = _from_controller(reach, controller)
    elif getattr(controller.reach, "_first", None) is not reach._first:
        raise ValueError("the controller was made on another ReachBoxes")
    else:  # reach itself, or the same transitions with other boxes (on_cells)
        controller = replace(controller, reach=reach)
    c = controller
    q, p = np.nonzero(c.allowed)
    value = np.full(q.size, np.inf)
    seen = np.zeros(q.size, bool)
    for family in c.families:
        # the smallest set of the family that contains the successors of the pair
        first = np.full(reach.n_states, len(family) + 1)
        for k in range(len(family), 0, -1):
            first[family[k - 1]] = k
        start = np.maximum(first[q] - 1, 1)  # a smaller set would have won the cell earlier
        left = np.arange(q.size)
        for k, Z in enumerate(family, 1):
            if c.goal == "reachability":  # only sets won before the cell itself: progress
                left = left[c.layer[q[left]] > k]
            now = left[start[left] <= k]
            if now.size == 0:
                continue
            ok = _pairs_in(reach, q[now], p[now], Z)
            hit = now[ok]
            value[hit] = reach.distance(q[hit], p[hit], Z, value[hit])
            seen[hit] = True
            done = np.zeros(q.size, bool)
            done[hit] = True
            left = left[~done[left]]
    value[~seen] = 0.0
    margin = np.zeros(c.allowed.shape)
    margin[q, p] = np.maximum(value - reach._slack, 0.0)
    return RobustnessMargins(c, margin)


def _pairs_in(reach, q, p, Z) -> np.ndarray:
    """Whether all successors of the pairs lie in Z (disabled pairs: False)."""
    table = reach._table(reach._forbidden(Z))
    out = np.empty(q.size, bool)
    for a in range(0, q.size, _CHUNK):
        r = slice(a, a + _CHUNK)
        n_bad = reach._count(table, reach._first[q[r], p[r]], reach._last[q[r], p[r]])
        out[r] = (n_bad == 0).all(axis=1)
    return out & reach._enabled[q, p]


def _same_cells(A, B) -> bool:
    """False when both are grids with different edges."""
    a, b = getattr(A, "edges", None), getattr(B, "edges", None)
    if a is None or b is None:
        return True
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def _same_inputs(cells, points, other_cells, other_points) -> bool:
    """False when input ``p`` means different inputs on the two sides; a point agrees with a
    cell that holds it."""
    if points is not None and other_points is not None:
        return np.array_equal(points, other_points)
    if points is None and other_points is None:
        return _same_cells(cells, other_cells)
    if points is None:
        points = other_points
    else:
        cells = other_cells
    if getattr(cells, "edges", None) is None:
        return True
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    pts = np.asarray(points, float)
    return pts.shape == lo.shape and bool(np.all((lo <= pts) & (pts <= hi)))


def _from_controller(reach, ctrl) -> LayeredController:
    """A :class:`ddma.Controller` with the sets of its fixed point."""
    from ..synthesis.controllers import Controller

    # other classes keep other fixed points (their values are costs or ranks)
    if type(ctrl) is not Controller or ctrl.allowed is None:
        raise TypeError("controller must come from layered_controller, safety or reach_avoid")
    if not ctrl.certifies_points or getattr(ctrl.abstraction, "frame", None) is not None:
        raise ValueError("the controller's abstraction must hold for every state, without a frame")
    if ctrl.progress:
        raise ValueError("margins of controllers that rely on progress facts are not known")
    src = ctrl.abstraction
    if getattr(src, "_first", None) is reach._first:
        src = None  # solved on reach itself: rests on its boxes only
    allowed, domain = np.asarray(ctrl.allowed, bool), np.asarray(ctrl.domain, bool)
    if allowed.shape != (reach.n_states, reach.n_inputs):
        raise ValueError("the controller and reach have different cells or inputs")
    points = getattr(src, "inputs", None) if isinstance(src, ReachBoxes) else None
    if isinstance(src, ReachBoxes) and src.abstraction is not None:
        src = src.abstraction
    U = getattr(src, "U", None)
    points = getattr(U, "points", None) if points is None else points
    if src is not None and not (
        _same_cells(getattr(src, "X", None), reach.X)
        and _same_inputs(U, points, getattr(reach.abstraction, "U", None), reach.inputs)
    ):
        raise ValueError("the controller was made on another grid or with other inputs")
    if ctrl.value is None:
        layer = np.where(domain, 1.0, np.inf)
        return LayeredController(reach, "safety", allowed, domain, layer, [[domain]], src)
    value = np.asarray(ctrl.value, float)
    return LayeredController(
        reach, "reachability", allowed, domain, value + 1, [_levels(value)], src
    )


def abstraction_margins(reach: ReachBoxes) -> np.ndarray:
    """(n_q, n_p): :math:`\\eta(q, p, \\Delta(q, p))`, the distance from the box of a pair to
    the nearest cell that is not a successor (`aitsi2025symbolic`, Thm. 3.2): below it the
    abstraction itself stays valid, for every goal and controller. 0 for disabled pairs. For
    a union of boxes the smallest distance of a box to a cell it does not meet itself (a lower
    bound)."""
    out = np.full(reach._enabled.shape, np.inf)
    for part in range(reach._lo.shape[2]):
        for j, s in enumerate(reach.scale):
            top = reach._upper[j].size - 1
            f, la = reach._first[:, :, part, j], reach._last[:, :, part, j]
            up = reach._lower[j][np.minimum(la + 1, top)] - reach._hi[:, :, part, j]
            down = reach._lo[:, :, part, j] - reach._upper[j][np.maximum(f - 1, 0)]
            with np.errstate(invalid="ignore"):
                out = np.fmin(out, np.minimum(up, down) / s)
    return np.where(reach._enabled, np.maximum(out - reach._slack, 0.0), 0.0)


@dataclass(frozen=True, eq=False)
class EndDate:
    """What :func:`end_date` returns.

    - ``guarantee``: the controller's claim with the dates for which it holds
      (:meth:`~ddma.core.Guarantee.valid_dates`); hand it to :func:`ddma.core.after_update`. For
      a controller made on boxes that you wrote down yourself it stays conditional on them, and
      the verdict after new data is then always "to_recompute".
    - ``controller``: the controller it speaks about. With ``inputs="best"`` it allows fewer
      inputs than the original.
    - ``room`` (n,): how much the next state may move per coordinate; the end is the last date at
      which the change since the proof is smaller.
    - ``margins``: the margins behind it (None when the system does not change).
    """

    guarantee: Guarantee
    controller: object
    room: Optional[np.ndarray] = None
    margins: Optional[RobustnessMargins] = field(default=None, repr=False)

    @property
    def dates(self) -> Optional[ValidDates]:
        """The dates for which the controller is proven; None: no end."""
        return self.guarantee.valid_dates()


def end_date(controller, change, *, since=None, inputs: str = "all", reach=None) -> EndDate:
    """Until when a finished controller stays proven while the system changes (R-0358, new,
    elementary). Nothing is synthesized or measured again.

    The controller has some room left, the smallest margin of :func:`robustness_margins`. The
    changed system is the old one plus a disturbance that grows with time, so the proof holds as
    long as the change is smaller than the room. Example: :math:`x^+ = 2x + u + w`,
    :math:`|w| \\le 0.9`, proven to stay in :math:`|x| \\le 4`. From 4 the input -5 leads to at
    most 3.9: room 0.1. With a change of at most 0.01 per step the first ten steps are covered.

    - ``controller``: a :class:`ddma.Controller` of :func:`ddma.safety` or
      :func:`ddma.reach_avoid`, or a :class:`LayeredController` for safety or reachability. A
      target counts only when it is reached with steps that start before the end.
    - ``change``: the limit on the change (:class:`~ddma.core.ChangeLimit` or a rate). It is about
      the whole step, known part and disturbances included, at every state of the grid and every
      input, not only at measured points. With the limit 0 the guarantee comes back unchanged.
    - ``since``: the date, or the period ``(first, last)``, for which the proof was made; only
      for results that do not name their dates.
    - ``inputs``: ``"all"`` keeps every input the controller allows, ``"best"`` drops those with
      less room than the best input of the tightest cell, which often gives a later end.
    - ``reach``: the boxes to measure from (default: those of the controller's abstraction, from
      its model where it has one, in units in which every coordinate changes about equally fast).
      When they are not from the controller's own abstraction, the result rests on them too.

    The end is safe, not exact: the controller may work longer. A cell whose successors touch
    the border of the grid or a cell that is not allowed has no room, and then the result ends
    where it ended before."""
    if inputs not in ("all", "best"):
        raise ValueError('inputs must be "all" or "best"')
    abst = getattr(controller, "abstraction", None)
    if isinstance(controller, LayeredController):
        abst = controller.reach
    free = reach is None  # the units may be chosen
    if free:
        reach = abst
        if not isinstance(abst, ReachBoxes):
            reach = ReachBoxes.from_abstraction(abst, boxes="model")
    limit = ChangeLimit.of(change)
    if limit is not None and free:
        reach = _in_units(reach, _speeds(limit, reach.X.ndim))
    margins = robustness_margins(reach, controller)
    c = margins.controller
    if c.goal not in ("safety", "reachability"):
        raise ValueError(f"an end date has no meaning for the goal {c.goal!r}")
    if reach.abstraction is abst and abst is not None:
        proof = controller.guarantee
        if proof is None:
            raise ValueError("nothing is proven about this controller")
    else:  # the boxes come from somewhere else: the result rests on both
        proof = margins._guarantee((), c.goal)
    if limit is None:
        return EndDate(proof, controller)
    if not c.domain.any():
        raise ValueError("the controller works nowhere")
    goal_cells = c.layer == 1 if c.goal == "reachability" else np.zeros(c.domain.shape, bool)
    if np.any(c.domain & ~goal_cells & ~c.allowed.any(axis=1)):
        raise ValueError("a cell of the controller has no input")

    def result(margins):
        """The end with these margins, and the pairs it covers."""
        good = c.allowed.copy()
        if inputs == "best":
            good &= margins.margin >= margins.uniform
        good[goal_cells] = False  # in the target: nothing left to prove
        room = (
            margins.margin[good].min() if good.any() else np.inf
        ) * margins.controller.reach.scale
        guarantee = with_end_date(
            proof,
            room,
            limit,
            since=since,
            sources=(Citation(SOURCE, f"eq. (5), {_THEOREM[c.goal]}"),),
            results=("R-0148",),
        )
        return guarantee, room, margins, good

    best = result(margins)
    if free and limit.jumps:  # which coordinate is the tightest depends on the date
        last = best[0].assumptions[-1].parameters["since"].last
        for _ in range(5):
            end = best[0].dates.last
            if not np.isfinite(end):
                break
            after = end + 1e-11 * (end - last) + 16 * np.spacing(max(abs(end), abs(last)))
            units = limit.between(last, after, reach.X.ndim)[0]  # with the jump that ends it
            if not units.any():
                break
            other = result(robustness_margins(_in_units(reach, units), controller))
            if not other[0].dates.last > end:
                break
            best = other
    guarantee, room, margins, good = best
    if inputs == "best":
        allowed = np.asarray(controller.allowed, bool) & (good | goal_cells[:, None])
        controller = replace(controller, allowed=allowed)
    return EndDate(guarantee, controller, room, margins)


def _in_units(reach: ReachBoxes, units) -> ReachBoxes:
    """The same boxes with margins measured in these units per coordinate (the largest is made 1,
    none is below 1e-3): in units of the change the margin is not spent on a coordinate that
    hardly changes."""
    out = copy.copy(reach)
    units = np.maximum(np.asarray(units, float) / np.max(units), 1e-3)
    out._slack = reach._slack * reach.scale.min() / units.min()
    out.scale = units
    return out


def _speeds(limit: ChangeLimit, n: int) -> np.ndarray:
    """The speed of every coordinate, or the sum of the jumps when there is no speed."""
    limit.outputs(n)
    speed = np.broadcast_to(limit.rate, (n,))
    if not speed.any():
        speed = sum(np.broadcast_to(size, (n,)) for _, size in limit.jumps)
    return speed
