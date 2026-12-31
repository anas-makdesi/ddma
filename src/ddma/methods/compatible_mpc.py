"""Compatible models approach to safe learning-based MPC, learnt online.

Sources: Makdesi, Girard, Fribourg, *Safe learning-based model predictive control using the
compatible models approach*, EJC 2023 (``makdesi2023safe``), and *Online learning for safe
model predictive control with the compatible models approach*, ADHS 2024
(``makdesi2024online``). The system is

.. math::

    x^+ = g(x, u) + f(x, u) + d, \\qquad d \\in W = [w_{lo}, w_{hi}],

with f unknown and with bounded partial derivatives, g known. Two models are learnt from the
same transitions:

1. an over-approximation :math:`F \\supseteq f + W`, piecewise interval-valued on a partition
   of (x, u) (here a :class:`ddma.BoundedDerivativeModel`, method ``"growth"``; ADHS 2024,
   Sec. 3.1, eqs. (7)-(10)); it gives a safety controller :math:`C_F` (Def. 2 of both
   papers);
2. a single-valued estimate :math:`\\hat f` that is *compatible*,
   :math:`\\hat f(z) + W \\subseteq F(z)` for every z (Def. 3 / ADHS Def. 3), here piecewise
   multi-affine on the same partition (:class:`CompatibleEstimate`; ADHS Sec. 4).

The MPC problem (EJC Thm. 1, ADHS Thm. 1) predicts with :math:`g + \\hat f`, keeps the
predicted states in the safe set and takes its first input from :math:`C_F(x(t))`; any
feasible solution keeps the true system in the domain of :math:`C_F` for ever, and the
problem stays feasible (:class:`CompatibleMPC`).

What this module adds to ddma:

- :func:`multiaffine_weights`: the vertex weights of a multi-affine function on a box
  (Belta and Habets 2006, Prop. 1, as restated in ADHS Prop. 4), valid outside the box too.
- :class:`CompatibleEstimate`: the online estimate of ADHS Sec. 4.2 for one output: per data
  point a weighted least-squares gradient step on the vertex values of the cells of a
  window around the point's cell (residuals of eq. (15) with the multi-affine function of
  each window cell evaluated at the point), then the projection (16) of each vertex value
  onto the compatible interval of the cells that share the vertex.
- :class:`CompatibleModel`: a :class:`ddma.BoundedDerivativeModel` together with one
  estimate per output, learnt together offline (:meth:`CompatibleModel.fit`) and online
  (:meth:`CompatibleModel.learn`, the windowed update of ADHS eqs. (9)-(10)).
- :class:`IncrementSafety`: the safety controller of the abstraction (ADHS eq. (11),
  Prop. 3) for systems whose successor box is the cell plus an increment box that does
  not depend on some state coordinates (here the position of a vehicle), with periodic
  axes (an angle), computed without storing the |Q| x |P| transitions; online growth of
  the controlled invariant set as in ADHS Alg. 1 (:meth:`IncrementSafety.grow`).
- :class:`CompatibleMPC`: the MPC problem of Thm. 1 solved by sampling (the sources do not
  name a solver); the safety argument holds for any feasible solution.
- :class:`LearningMPC`: the closed loop of ADHS Sec. 5 as a learning controller (act, then
  learn from the observed transition), or the same MPC frozen at the start data.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from ..core.finite_model.rectangular import RectangularPartition

__all__ = [
    "multiaffine_weights",
    "CompatibleEstimate",
    "CompatibleModel",
    "IncrementSafety",
    "CompatibleMPC",
    "MPCStep",
    "LearningMPC",
]


# --------------------------------------------------------------------------- multi-affine
def multiaffine_weights(z, lo, hi):
    """Weights of the vertices of the boxes ``[lo, hi]`` (rows) at the points ``z`` (rows).

    A multi-affine function g on a box with values :math:`y_v` at the vertices v equals
    :math:`g(z) = \\sum_v \\beta_v(z) y_v` with
    :math:`\\beta_v(z) = \\prod_i t_i^{\\xi_i(v)} (1 - t_i)^{1 - \\xi_i(v)}`,
    :math:`t_i = (z_i - lo_i) / (hi_i - lo_i)` and :math:`\\xi_i(v) = 1` on the upper face
    (Belta and Habets 2006, Prop. 1; ``makdesi2024online`` Prop. 4, eq. (14), which also
    allows z outside the box). Vertices are ordered as ``itertools.product((0, 1),
    repeat=n)`` (0 = lower edge). Inside the box the weights are non-negative and sum to
    one, so g(z) is a convex combination of the vertex values [elementary]. Returns an
    array (N, 2^n).
    """
    z, lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (z, lo, hi))
    t = (z - lo) / (hi - lo)
    n = z.shape[1]
    out = np.ones((z.shape[0], 2**n))
    for k, b in enumerate(itertools.product((0, 1), repeat=n)):
        for j in range(n):
            out[:, k] *= t[:, j] if b[j] else 1.0 - t[:, j]
    return out


class CompatibleEstimate:
    """Piecewise multi-affine estimate of one output, compatible with an over-approximation.

    ``component``: a growth component of a :class:`ddma.BoundedDerivativeModel` (one entry of
    ``model.components``), whose ``lower``/``upper`` (per cell) bound :math:`f_i + W_i` and
    whose ``w_lo``/``w_hi`` are :math:`W_i`. The estimate keeps one value per grid vertex of
    the component's partition; on each cell it is the multi-affine function with these
    vertex values (:func:`multiaffine_weights`), so it is continuous
    (``makdesi2023safe`` Prop. 4, ``makdesi2024online`` Prop. 5).

    Compatibility (``makdesi2024online`` Prop. 6, Def. 3): every vertex value is kept in
    :math:`\\bigcap_{r \\ni v} [F_{lo}(r) - w_{lo}, F_{hi}(r) - w_{hi}]` over the cells r
    that share the vertex. Inside a cell the estimate is a convex combination of its vertex
    values, so :math:`\\hat f(z) + W \\subseteq F(r)` for every z in the closed cell
    [elementary; ADHS Lemma 1 after Belta and Habets 2006, Lemma 2]. The intersection is
    never empty for a sound model: it contains :math:`f(v)`.

    Learning (:meth:`update`, ADHS Sec. 4.2): for each data point (z_k, y_k), with
    :math:`r_k` its cell and :math:`R_w(r_k)` the cells within ``window`` cells of it,
    one gradient step on :math:`S = \\sum_{r' \\in R_w} h_{r'} (y_k - \\hat f_{r'}(z_k))^2`,
    with :math:`\\hat f_{r'}` the multi-affine function of cell r' (evaluated at z_k, outside
    r' when r' != r_k), :math:`h_{r'} = \\exp(-|r' - r_k|^2 / (2 \\sigma^2))` (Gaussian weights
    in cell units, ADHS Sec. 5) and rate :math:`\\eta(k) = \\text{step} / k` (``schedule="1/k"``,
    as printed) or :math:`\\text{step} / \\sqrt{1 + k}` (``schedule="1/sqrt(1+k)"``, the
    authors' MATLAB code; paper erratum 21); then the projection (16) of the vertex values
    of the window onto their compatible intervals.

    Choices the sources leave open (ddma's, flagged in the method page): a vertex gets a
    value the first time its compatible interval is bounded on both sides, the interval's
    midpoint; vertices with an unbounded interval keep no value (NaN) and the estimate is
    NaN on their cells; :math:`\\sigma` defaults to ``max(window, 1) / 2`` cells; k counts
    every point the estimate has learnt (offline and online).
    """

    def __init__(
        self,
        component,
        window=5,
        step: float = 1e-3,
        sigma: Optional[float] = None,
        schedule: str = "1/k",
    ):
        if schedule not in ("1/k", "1/sqrt(1+k)"):
            raise ValueError("schedule must be '1/k' or '1/sqrt(1+k)'")
        self.schedule = schedule
        self.counts: dict = {}
        self.component = component
        self.partition: RectangularPartition = component.partition
        n = self.partition.ndim
        self.window = np.broadcast_to(np.asarray(window, np.intp), (n,)).copy()
        if np.any(self.window < 0):
            raise ValueError("window must be non-negative")
        self.step = float(step)
        self.sigma = float(max(int(self.window.max()), 1) / 2 if sigma is None else sigma)
        vshape = tuple(e.size for e in self.partition.edges)
        self.values = np.full(vshape, np.nan)
        self.lo = np.full(vshape, -np.inf)  # compatible interval at each vertex
        self.hi = np.full(vshape, np.inf)
        self.k = 0
        self._corners = np.array(list(itertools.product((0, 1), repeat=n)), np.intp)
        self.refresh()

    # ----------------------------------------------------------------- intervals
    def refresh(self, block=None) -> None:
        """Recompute the compatible intervals of the vertices of the cells ``block``
        (``(first, last)`` cell indices, inclusive; None: all cells) from the component's
        current cell bounds, give a value to the vertices whose interval just became
        bounded, and project the others onto their interval."""
        lo, hi, vs = self._intervals(block)
        self.lo[vs], self.hi[vs] = lo, hi
        vals = self.values[vs]
        bounded = np.isfinite(lo) & np.isfinite(hi)
        if np.any(bounded & (lo > hi + 1e-9 * (1 + np.abs(lo)))):
            raise ValueError(
                "empty compatible interval at a vertex: the over-approximation does not "
                "contain any function with these derivative bounds (data inconsistent with "
                "the assumed bounds)"
            )
        new = bounded & np.isnan(vals)
        vals[new] = 0.5 * (lo[new] + hi[new])
        np.clip(vals, lo, hi, out=vals)  # NaN stays NaN
        self.values[vs] = vals

    def _intervals(self, block=None):
        """Compatible intervals (lo, hi) of the vertices of the cells ``block`` from the
        component's current cell bounds, and the vertex slice they belong to."""
        P = self.partition
        n = P.ndim
        K = np.array(P.shape)
        first, last = (np.zeros(n, np.intp), K - 1) if block is None else block
        first, last = np.asarray(first, np.intp), np.asarray(last, np.intp)
        # vertices first..last+1; every cell sharing one of them: first-1 .. last+1
        cf = np.maximum(first - 1, 0)
        cl = np.minimum(last + 1, K - 1)
        vs = tuple(slice(first[j], last[j] + 2) for j in range(n))
        vshape = tuple(int(last[j] + 2 - first[j]) for j in range(n))
        lo = np.full(vshape, -np.inf)
        hi = np.full(vshape, np.inf)
        cells_lo = self.component.lower - self.component.w_lo
        cells_hi = self.component.upper - self.component.w_hi
        for b in self._corners:
            # vertex v = cell c + b, for cells c in cf..cl; keep those v inside the block
            v0 = cf + b
            v1 = cl + b
            a0 = np.maximum(v0, first)
            a1 = np.minimum(v1, last + 1)
            if np.any(a1 < a0):
                continue
            csl = tuple(slice(a0[j] - b[j], a1[j] - b[j] + 1) for j in range(n))
            vsl = tuple(slice(a0[j] - first[j], a1[j] - first[j] + 1) for j in range(n))
            np.maximum(lo[vsl], cells_lo[csl], out=lo[vsl])
            np.minimum(hi[vsl], cells_hi[csl], out=hi[vsl])
        return lo, hi, vs

    # ----------------------------------------------------------------- evaluation
    def _cells(self, Z):
        P = self.partition
        idx = np.empty(Z.shape, np.intp)
        for j, e in enumerate(P.edges):
            idx[:, j] = np.clip(P.search(j, Z[:, j], "right") - 1, 0, e.size - 2)
        return idx

    def __call__(self, Z) -> np.ndarray:
        """Estimate at the points ``Z`` (N, n) (points outside the grid use the nearest
        cell's multi-affine function); NaN on cells with a vertex without value."""
        Z = np.atleast_2d(np.asarray(Z, float))
        c = self._cells(Z)
        lo, hi = self.partition.cell_bounds(c)
        w = multiaffine_weights(Z, lo, hi)
        out = np.zeros(Z.shape[0])
        for k, b in enumerate(self._corners):
            v = self.values[tuple((c + b).T)]
            # a vertex with zero weight (a point on a face) does not count, even without value
            out += np.where(w[:, k] == 0.0, 0.0, w[:, k] * v)
        return out

    def is_compatible(self, tol: float = 1e-9) -> bool:
        """True when every vertex value lies in its compatible interval, computed afresh
        from the component's current bounds (then :math:`\\hat f + W \\subseteq F` on every
        cell whose vertices all have values). Changes nothing."""
        lo, hi, _ = self._intervals()
        v = self.values
        ok = np.isnan(v) | ((v >= lo - tol) & (v <= hi + tol))
        return bool(ok.all())

    # ----------------------------------------------------------------- learning
    def rate(self, k: int) -> float:
        """Learning rate of the k-th point of a count: ``step / k`` (ADHS Sec. 5 as printed)
        or ``step / sqrt(1 + k)`` (the authors' 2023 MATLAB code, paper erratum 21)."""
        return self.step / k if self.schedule == "1/k" else self.step / np.sqrt(1.0 + k)

    def update(self, Z, y, count=None) -> None:
        """Learn the points ``(Z, y)`` one at a time (gradient step, then projection).

        ``count``: the name of the point counter that sets the learning rate (None: the
        estimate's main counter ``k``). A fresh name starts a new count at 1, as the
        authors' code does for data outside the offline range."""
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        P = self.partition
        n = P.ndim
        K = np.array(P.shape)
        cells = self._cells(Z)
        for z, yk, c in zip(Z, y, cells):
            self.k += 1
            if count is None:
                kk = self.k
            else:
                kk = self.counts[count] = self.counts.get(count, 0) + 1
            first = np.maximum(c - self.window, 0)
            last = np.minimum(c + self.window, K - 1)
            self.refresh((first, last))
            cshape = tuple(int(b - a + 1) for a, b in zip(first, last))
            win = np.stack(
                np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(first, last)], indexing="ij"),
                axis=-1,
            ).reshape(-1, n)
            lo, hi = P.cell_bounds(win)
            beta = multiaffine_weights(np.broadcast_to(z, win.shape), lo, hi)  # (m, 2^n)
            vshape = tuple(s + 1 for s in cshape)
            vs = tuple(slice(first[j], last[j] + 2) for j in range(n))
            psi = self.values[vs].reshape(-1)
            cols = np.stack(
                [np.ravel_multi_index(tuple((win - first + b).T), vshape) for b in self._corners],
                axis=1,
            )  # (m, 2^n) flat vertex index (in the block) of each corner of each cell
            usable = ~np.isnan(psi[cols]).any(axis=1)
            if not usable.any():
                continue
            beta, cols, win = beta[usable], cols[usable], win[usable]
            h = np.exp(-np.sum((win - c) ** 2, axis=1) / (2.0 * self.sigma**2))
            resid = np.sum(beta * psi[cols], axis=1) - yk  # A psi - chi
            grad = np.zeros_like(psi)
            np.add.at(grad, cols.ravel(), (2.0 * (h * resid)[:, None] * beta).ravel())
            psi = psi - self.rate(kk) * grad
            self.values[vs] = psi.reshape(vshape)
            self.refresh((first, last))  # projection (16)


class CompatibleModel:
    """Over-approximation and compatible estimate learnt from the same transitions.

    ``model``: a :class:`ddma.BoundedDerivativeModel` with a method that keeps one
    component per output (``"growth"`` for the windowed online update of ADHS eqs.
    (9)-(10)). One :class:`CompatibleEstimate` per output, on that output's features.
    :meth:`predict` is the MPC prediction :math:`g(x, u) + \\hat f(x, u)`.
    """

    def __init__(
        self,
        model,
        window=5,
        step: float = 1e-3,
        sigma: Optional[float] = None,
        schedule: str = "1/k",
    ):
        if getattr(model, "components", None) is None:
            raise ValueError(
                "the model needs one component per output (method other than two_matrix)"
            )
        self.model = model
        self.window = window
        self.estimates = [
            CompatibleEstimate(comp, self._w(window, f), step, sigma, schedule)
            for f, comp in model.components
        ]

    @staticmethod
    def _w(window, f):
        return window if np.ndim(window) == 0 else np.asarray(window)[list(f)]

    def _targets(self, X, U, Xn):
        return self.model._component_data(
            np.atleast_2d(np.asarray(X, float)),
            np.atleast_2d(np.asarray(U, float)),
            np.atleast_2d(np.asarray(Xn, float)),
        )

    def fit(self, X, U, Xnext) -> CompatibleModel:
        """Learn the estimates from transitions the model already holds (offline stage)."""
        Z, Y = self._targets(X, U, Xnext)
        for i, ((f, _), est) in enumerate(zip(self.model.components, self.estimates)):
            est.refresh()
            est.update(Z[:, f], Y[:, i])
        return self

    def learn(self, X, U, Xnext, window=None, times=None) -> list:
        """Online step: windowed model update (``window`` cells, default the estimate's),
        then the estimates. Returns the model's changed cell blocks
        ``[(features, first, last), ...]`` (for :meth:`IncrementSafety.grow`). ``times``: the
        dates of the transitions, for a model with a limit on the change."""
        w = self.window if window is None else window
        before = len(self.model.changed_boxes)
        self.model.update_local(X, U, Xnext, w, times=times)
        changed = self.model.changed_boxes[before:]
        Z, Y = self._targets(X, U, Xnext)
        for i, ((f, _), est) in enumerate(zip(self.model.components, self.estimates)):
            est.update(Z[:, f], Y[:, i])
        self.refresh_changed(changed)
        return changed

    def refresh_changed(self, changed) -> None:
        """Project every estimate onto the bounds of the model's changed cell blocks
        (``model.changed_boxes`` entries), so that the estimates stay compatible however
        large the model's window is."""
        for f, first, last in changed:
            for (g, _), est in zip(self.model.components, self.estimates):
                if list(g) == list(f):
                    est.refresh((first, last))

    def estimate(self, X, U) -> np.ndarray:
        """:math:`\\hat f(x, u)` (rows), without g."""
        Z = np.hstack([np.atleast_2d(X), np.atleast_2d(U)])
        return np.stack(
            [est(Z[:, f]) for (f, _), est in zip(self.model.components, self.estimates)], 1
        )

    def predict(self, X, U) -> np.ndarray:
        """:math:`g(x, u) + \\hat f(x, u)` (rows)."""
        X, U = np.atleast_2d(np.asarray(X, float)), np.atleast_2d(np.asarray(U, float))
        g = 0.0 if self.model.g is None else self.model.g(X, U)
        return g + self.estimate(X, U)

    def is_compatible(self) -> bool:
        """Every estimate compatible with the model's current bounds (ADHS Prop. 6); changes
        nothing."""
        return all(est.is_compatible() for est in self.estimates)


# --------------------------------------------------------------------------- safety
def _uniform_widths(P: RectangularPartition) -> np.ndarray:
    w = []
    for j, e in enumerate(P.edges):
        d = np.diff(e)
        if not np.allclose(d, d[0], rtol=1e-9, atol=0):
            raise ValueError(f"state axis {j}: the grid must be uniform")
        w.append(d[0])
    return np.array(w)


def _box_any(cum, lo, cnt):
    """Any-count over boxes [lo, lo + cnt) of the inclusive prefix sums ``cum`` (one more
    entry than cells on every leading axis); ``lo``, ``cnt``: lists of index arrays, one
    per axis (broadcastable). Returns the count."""
    n = len(lo)
    total = 0
    for b in itertools.product((0, 1), repeat=n):
        idx = tuple(lo[j] + (cnt[j] if b[j] else 0) for j in range(n))
        sign = -1 if (n - sum(b)) % 2 else 1
        total = total + sign * cum[idx]
    return total


class IncrementSafety:
    """Safety controller on a uniform grid for increment dynamics (ADHS eq. (11), Def. 2).

    The abstraction of ADHS eq. (11) for systems :math:`x^+ \\in x + F(x_D, u)` whose
    increment box F (``increments(dep_idx, input_idx) -> (lo, hi)`` per dependent cell and
    input cell, :math:`f + W` included) depends only on the *dependent* state axes D: on the
    other (*free*) axes the dynamics are translation invariant, so the successor cells of
    a cell are those of a neighbour shifted by one cell. The successor cells of (q, p) are
    those that meet the box :math:`X_q + F(q_D, p)` (cells are closed, as in
    :class:`ddma.SymbolicAbstraction`); a pair whose box leaves X on a non-periodic axis is
    disabled; on a periodic axis (listed in ``periodic``, dependent axes only) the box is
    taken modulo the grid's extent ([reissig2017feedback] Thm. VIII.7, as in
    :func:`ddma.methods.symbolic.build_abstraction`).

    The maximal controlled invariant subset of ``safe`` is the greatest fixed point of
    :math:`W \\mapsto \\{q \\in W : \\exists p, \\text{Post}(q, p) \\subseteq W\\}` (the standard
    safety game; ADHS Sec. 3.2), computed with box sums over the current set instead of
    stored transitions. The controller :meth:`allowed` returns, for a cell of the domain,
    every input cell whose successors lie in the domain (the largest controller with that
    domain; Def. 2 of ``makdesi2024online``). Online, :meth:`grow` adds cells as in ADHS
    Alg. 1.
    """

    def __init__(
        self,
        state_partition: RectangularPartition,
        input_partition: RectangularPartition,
        increments: Callable,
        dependent: Sequence[int],
        safe,
        periodic: Sequence[int] = (),
        tol: float = 1e-9,
    ):
        self.X, self.U = state_partition, input_partition
        n = self.X.ndim
        self.dep = [int(j) for j in dependent]
        self.free = [j for j in range(n) if j not in self.dep]
        self.periodic = tuple(int(j) for j in periodic)
        if any(j not in self.dep for j in self.periodic):
            raise NotImplementedError("periodic axes must be dependent axes")
        self.widths = _uniform_widths(self.X)
        self.shape = np.array(self.X.shape, np.int64)
        self.increments = increments
        self.tol = tol
        self.safe = np.asarray(safe, bool).reshape(self.X.shape)
        self.dshape = tuple(int(self.shape[j]) for j in self.dep)
        self.n_dep = int(np.prod(self.dshape)) if self.dep else 1
        self.n_in = self.U.n_cells
        self._dep_idx = (
            np.stack(np.unravel_index(np.arange(self.n_dep), self.dshape), 1)
            if self.dep
            else np.zeros((1, 0), np.intp)
        )
        self.domain = self.safe.copy()
        self.n_rounds = 0
        self._set_offsets()
        self._fixed_point()

    @classmethod
    def from_model(
        cls, model, state_partition, input_partition, safe, periodic=(), check_g: bool = True
    ) -> IncrementSafety:
        """Build from a :class:`ddma.BoundedDerivativeModel` with ``g(x, u) = x`` (an Euler
        step or any increment form) whose outputs depend only on the state axes listed in
        its features (the dependent axes; the others are free) and on the inputs. The
        increment box of (q_D, p) is ``model.f_bounds_at`` (f + W, without g)."""
        n = state_partition.ndim
        joint = RectangularPartition.product(state_partition, input_partition)
        if not joint.same_as(model.partition):
            raise ValueError("the model's partition must be the state x input partition")
        feats = sorted({int(j) for f, _ in model.components for j in f})
        dependent = [j for j in feats if j < n]
        if check_g:
            rng = np.random.default_rng(0)
            Xs = state_partition.lo + rng.random((8, n)) * (state_partition.hi - state_partition.lo)
            Us = input_partition.lo + rng.random((8, input_partition.ndim)) * (
                input_partition.hi - input_partition.lo
            )
            if model.g is None or not np.allclose(model.g(Xs, Us), Xs):
                raise ValueError("the model's known part g must be g(x, u) = x (increment form)")

        def increments(dep_idx, input_idx):
            k = dep_idx.shape[0]
            joint = np.zeros((k, n + input_idx.shape[1]), np.intp)
            joint[:, dependent] = dep_idx
            joint[:, n:] = input_idx
            return model.f_bounds_at(joint)

        return cls(state_partition, input_partition, increments, dependent, safe, periodic)

    # ------------------------------------------------------------- offsets
    def _set_offsets(self, rows=None) -> None:
        """Cell offsets of the successor boxes for every (dependent cell, input cell)."""
        n = self.X.ndim
        S, P = self.n_dep, self.n_in
        if rows is None:
            self.oa = np.zeros((S, P, n), np.int64)  # first met cell = i + oa
            self.ob = np.zeros((S, P, n), np.int64)  # last met cell = i + ob
            self.ilo = np.zeros((S, P, n), np.int64)  # enabled for cells i in [ilo, ihi]
            self.ihi = np.zeros((S, P, n), np.int64)
            self.ok_pair = np.zeros((S, P), bool)
            rows = np.arange(S)
        rows = np.asarray(rows, np.intp)
        d = np.repeat(self._dep_idx[rows], P, axis=0)
        p = np.tile(np.arange(P), rows.size)
        lo, hi = self.increments(d, self.U.all_indices()[p])
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        w, N, tol = self.widths, self.shape, self.tol
        finite = np.all(np.isfinite(lo) & np.isfinite(hi), axis=1)
        lo_s = np.where(np.isfinite(lo), lo, 0.0)
        hi_s = np.where(np.isfinite(hi), hi, 0.0)
        oa = np.ceil((lo_s - tol * w) / w - 1).astype(np.int64)
        ob = 1 + np.floor((hi_s + tol * w) / w).astype(np.int64)
        # enabled on a non-periodic axis: i w + lo >= 0 and (i + 1) w + hi <= N w
        # X is closed: a box ending exactly on its face is enabled (as in ddma.safety)
        ilo = np.ceil(-lo_s / w).astype(np.int64)
        ihi = np.floor(N - 1 - hi_s / w).astype(np.int64)
        per = np.zeros(n, bool)
        per[list(self.periodic)] = True
        ilo = np.where(per, 0, np.maximum(ilo, 0))
        ihi = np.where(per, N - 1, np.minimum(ihi, N - 1))
        shp = (rows.size, P, n)
        self.oa[rows], self.ob[rows] = oa.reshape(shp), ob.reshape(shp)
        self.ilo[rows], self.ihi[rows] = ilo.reshape(shp), ihi.reshape(shp)
        ok = finite.reshape(rows.size, P)
        # the dependent cell itself must be enabled on its non-periodic dependent axes
        di = self._dep_idx[rows]
        for k, j in enumerate(self.dep):
            if j in self.periodic:
                continue
            ok &= (self.ilo[rows][:, :, j] <= di[:, k][:, None]) & (
                self.ihi[rows][:, :, j] >= di[:, k][:, None]
            )
        self.ok_pair[rows] = ok

    # ------------------------------------------------------------- box queries
    def _tables(self, W):
        """Prefix sums of the cells outside W: free axes first, dependent axes after
        (periodic dependent axes doubled), for box counts."""
        bad = ~W
        order = self.free + self.dep
        b = np.transpose(bad, order).astype(np.int32)
        nf = len(self.free)
        for k, j in enumerate(self.dep):
            if j in self.periodic:
                b = np.concatenate([b, b], axis=nf + k)
        cum = b
        for ax in range(cum.ndim):
            cum = np.cumsum(cum, axis=ax)
        cum = np.pad(cum, [(1, 0)] * cum.ndim)
        return cum

    def _dep_box(self, s, p):
        """Per dependent axis: start (in the doubled table) and count of the met cells."""
        starts, counts = [], []
        di = self._dep_idx[s]
        for k, j in enumerate(self.dep):
            i = di[..., k]
            a = i + self.oa[s, p, j]
            b = i + self.ob[s, p, j]
            N = self.shape[j]
            if j in self.periodic:
                cnt = np.minimum(b - a + 1, N)
                st = np.where(cnt >= N, 0, np.mod(a, N))
            else:
                a, b = np.clip(a, 0, N), np.minimum(b, N - 1)
                st, cnt = a, np.maximum(b - a + 1, 0)
            starts.append(st)
            counts.append(cnt)
        return starts, counts

    def _ok(self, cum, free_idx, s, p):
        """True where the pair (cell, p) has every successor in the set of ``cum``.

        ``free_idx``: list (one per free axis) of index arrays; ``s``, ``p``: arrays
        broadcastable with them."""
        ok = self.ok_pair[s, p].copy()
        lo, cnt = [], []
        for k, j in enumerate(self.free):
            i = free_idx[k]
            ok &= (i >= self.ilo[s, p, j]) & (i <= self.ihi[s, p, j])
            a = np.clip(i + self.oa[s, p, j], 0, self.shape[j])
            b = np.minimum(i + self.ob[s, p, j], self.shape[j] - 1)
            lo.append(a)
            cnt.append(np.maximum(b - a + 1, 0))
        st, ct = self._dep_box(s, p)
        return ok & (_box_any(cum, lo + st, cnt + ct) == 0)

    def _split(self, flat):
        """Free indices (list) and dependent flat index of state cells given by flat index."""
        sub = np.unravel_index(flat, self.X.shape)
        free = [sub[j] for j in self.free]
        if self.dep:
            s = np.ravel_multi_index(tuple(sub[j] for j in self.dep), self.dshape)
        else:
            s = np.zeros_like(flat)
        return free, s

    # ------------------------------------------------------------- fixed point
    def _fixed_point(self, batch: int = 64) -> None:
        """Greatest fixed point with a pointer per cell to its first input not ruled out
        (an input that fails once fails for ever, since the set only shrinks)."""
        W = self.domain
        flat_all = np.flatnonzero(W.ravel())
        ptr = np.zeros(W.size, np.int64)
        P = self.n_in
        while True:
            self.n_rounds += 1
            cum = self._tables(W)
            cand = np.flatnonzero(W.ravel())
            if cand.size == 0:
                break
            free, s = self._split(cand)
            good = np.zeros(cand.size, bool)
            todo = np.arange(cand.size)
            while todo.size:
                base = ptr[cand[todo]]
                offs = np.arange(batch)
                pp = base[:, None] + offs[None, :]
                inside = pp < P
                ppc = np.minimum(pp, P - 1)
                fr = [f[todo][:, None] for f in free]
                ok = self._ok(cum, fr, s[todo][:, None], ppc) & inside
                hit = ok.any(axis=1)
                first = np.where(hit, ok.argmax(axis=1), batch)
                ptr[cand[todo]] = np.minimum(base + first, P)
                good[todo[hit]] = True
                exhausted = ptr[cand[todo]] >= P
                todo = todo[~hit & ~exhausted]
            removed = cand[~good]
            if removed.size == 0:
                break
            W.ravel()[removed] = False
        del flat_all

    # ------------------------------------------------------------- controller
    def contains(self, x) -> np.ndarray:
        """True for states whose cell is in the domain (periodic axes reduced first)."""
        idx = self.index(x)
        return self.domain[tuple(idx.T)]

    def index(self, x) -> np.ndarray:
        """Cell index of states (rows), periodic axes reduced modulo the period."""
        x = np.atleast_2d(np.asarray(x, float)).copy()
        lo, hi = self.X.lo, self.X.hi
        for j in self.periodic:
            x[:, j] = lo[j] + np.mod(x[:, j] - lo[j], hi[j] - lo[j])
        idx = np.empty(x.shape, np.intp)
        for j, e in enumerate(self.X.edges):
            idx[:, j] = np.clip(self.X.search(j, x[:, j], "right") - 1, 0, e.size - 2)
        return idx

    def allowed(self, q) -> np.ndarray:
        """Boolean mask over input cells: allowed at the state cell ``q`` (index tuple or
        array); all False outside the domain."""
        q = np.asarray(q, np.intp).ravel()
        if not self.domain[tuple(q)]:
            return np.zeros(self.n_in, bool)
        flat = np.ravel_multi_index(tuple(q), self.X.shape)
        free, s = self._split(np.array([flat]))
        cum = self._tables(self.domain)
        p = np.arange(self.n_in)
        return self._ok(cum, [f[:, None] for f in free], s[:, None], p[None, :])[0]

    def allowed_at(self, x) -> np.ndarray:
        """:meth:`allowed` at the cell of the state ``x``."""
        return self.allowed(self.index(x)[0])

    def check(self) -> bool:
        """Every domain cell has an allowed input (the domain is controlled invariant)."""
        cum = self._tables(self.domain)
        cand = np.flatnonzero(self.domain.ravel())
        free, s = self._split(cand)
        good = np.zeros(cand.size, bool)
        for p0 in range(0, self.n_in, 64):
            p = np.arange(p0, min(p0 + 64, self.n_in))
            good |= self._ok(cum, [f[:, None] for f in free], s[:, None], p[None, :]).any(1)
        return bool(good.all())

    # ------------------------------------------------------------- online
    def changed_pairs(self, changed_boxes) -> list:
        """Blocks ``(dep_rows, input_cells)`` touched by a model's changed cell boxes
        (``model.changed_boxes`` entries ``(features, first, last)`` in joint (x, u)
        coordinates): the windows :math:`Q_w \\times P_w` of ADHS Alg. 1."""
        n = self.X.ndim
        blocks = []
        for f, first, last in changed_boxes:
            f = [int(j) for j in f]
            dep_ranges = []
            for j in self.dep:
                if j in f:
                    k = f.index(j)
                    dep_ranges.append(np.arange(first[k], last[k] + 1))
                else:
                    dep_ranges.append(np.arange(self.shape[j]))
            if self.dep:
                g = np.meshgrid(*dep_ranges, indexing="ij")
                rows = np.ravel_multi_index(tuple(a.ravel() for a in g), self.dshape)
            else:
                rows = np.zeros(1, np.intp)
            in_ranges = []
            for j in range(self.U.ndim):
                if n + j in f:
                    k = f.index(n + j)
                    in_ranges.append(np.arange(first[k], last[k] + 1))
                else:
                    in_ranges.append(np.arange(self.U.shape[j]))
            g = np.meshgrid(*in_ranges, indexing="ij")
            cells = np.ravel_multi_index(tuple(a.ravel() for a in g), self.U.shape)
            blocks.append((rows, cells))
        return blocks

    def grow(self, blocks=None, max_passes: Optional[int] = None) -> int:
        """ADHS Alg. 1 after a model update. ``blocks``: list of ``(dep_rows, input_cells)``
        (flat indices; :meth:`changed_pairs` makes them from a model's changed boxes; None:
        everything). The increments of those dependent cells are refreshed, then every safe
        cell outside the domain whose dependent index is in a block is added when one of the
        block's inputs keeps all its successors in the domain; passes repeat while cells
        are added (``max_passes=1`` is the single pass of Alg. 1). Returns the number of
        cells added. The domain stays controlled invariant: old cells keep inputs into it
        (boxes only shrink when the model only tightens) and each added cell has one."""
        if blocks is None:
            blocks = [(np.arange(self.n_dep), np.arange(self.n_in))]
        if len(blocks) == 0:
            return 0
        uniq = {}
        for r, c in blocks:
            r, c = np.unique(np.asarray(r, np.intp)), np.unique(np.asarray(c, np.intp))
            uniq.setdefault((r.tobytes(), c.tobytes()), (r, c))
        blocks = list(uniq.values())
        rows_all = np.unique(np.concatenate([r for r, _ in blocks]))
        self._set_offsets(rows_all)
        if self.dep:
            sub = np.unravel_index(np.arange(self.domain.size), self.X.shape)
            s_all = np.ravel_multi_index(tuple(sub[j] for j in self.dep), self.dshape)
        else:
            s_all = np.zeros(self.domain.size, np.intp)
        added = 0
        passes = 0
        while max_passes is None or passes < max_passes:
            passes += 1
            out = (self.safe & ~self.domain).ravel()
            cum = None
            new = np.zeros(self.domain.size, bool)
            for rows, cells in blocks:
                cand = np.flatnonzero(out & ~new & np.isin(s_all, rows))
                if cand.size == 0:
                    continue
                if cum is None:
                    cum = self._tables(self.domain)
                free, s = self._split(cand)
                good = np.zeros(cand.size, bool)
                for p0 in range(0, cells.size, 64):
                    p = cells[p0 : p0 + 64]
                    good |= self._ok(cum, [f[:, None] for f in free], s[:, None], p[None, :]).any(1)
                new[cand[good]] = True
            if not new.any():
                break
            self.domain.ravel()[new] = True
            added += int(new.sum())
        return added

    def recompute(self) -> int:
        """Greatest fixed point again (after model updates), from the safe set; the old
        domain stays inside it when the model only tightened. Returns the cells added."""
        old = int(self.domain.sum())
        self._set_offsets()
        self.domain = self.safe.copy()
        self._fixed_point()
        return int(self.domain.sum()) - old


# --------------------------------------------------------------------------- MPC
@dataclass
class MPCStep:
    """Result of :meth:`CompatibleMPC.solve`: the first input, its cost and prediction,
    and whether a sampled sequence beat the controller's feasible fallback."""

    u: np.ndarray
    cost: float
    predicted: np.ndarray
    from_samples: bool
    n_feasible: int = 0
    extra: dict = field(default_factory=dict)


class CompatibleMPC:
    """The MPC problem of ``makdesi2023safe`` Thm. 1 (``makdesi2024online`` Thm. 1):

    .. math::

        \\min_{u(0|t), \\ldots, u(N-1|t)} \\sum_{i=0}^{N-1} J_i(x(i|t), u(i|t)) + J_N(x(N|t))
        \\quad \\text{s.t.} \\quad x(i+1|t) = \\hat f(x(i|t), u(i|t)),\\;
        x(i|t) \\in X_s,\\; u(0|t) \\in C_F(x(t)),\\; x(0|t) = x(t).

    ``model``: a :class:`CompatibleModel` (prediction :math:`g + \\hat f`); ``controller``: an
    :class:`IncrementSafety` (its domain is inside :math:`X_s`); ``in_safe(X) -> bool``
    (rows) the safe set :math:`X_s`; ``cost(X, U) -> (M,)`` the total cost of M predicted
    runs (X (M, N + 1, n), U (M, N, m)); ``normalize`` maps predicted states back to the
    grid (e.g. an angle modulo 2 pi); ``sample_inputs(rng, M, N) -> (M, N, m)`` draws
    input sequences in U.

    Solver (ddma's; the sources name none): random shooting with ``n_samples`` sequences
    whose first input is drawn uniformly in a uniformly chosen allowed input cell, refined
    by ``n_iter`` rounds of cross-entropy updates around the best ``n_elite`` (first inputs
    kept inside their cells), plus the *fallback* sequence that applies, at every predicted
    state, an allowed input of :math:`C_F` (feasible by the proof of Thm. 1:
    :math:`\\hat f(x, u) \\in F(x, u) \\subseteq \\text{dom}(C_F) \\subseteq X_s`). The best
    feasible sequence wins. Safety of the closed loop needs only
    :math:`u(0|t) \\in C_F(x(t))` (proof of Thm. 1), which every candidate satisfies.
    """

    def __init__(
        self,
        model: CompatibleModel,
        controller: IncrementSafety,
        in_safe: Callable,
        cost: Callable,
        sample_inputs: Callable,
        horizon: int = 5,
        n_samples: int = 256,
        n_iter: int = 2,
        n_elite: int = 16,
        normalize: Optional[Callable] = None,
        input_box=None,
    ):
        self.model, self.controller = model, controller
        self.in_safe, self.cost = in_safe, cost
        self.sample_inputs = sample_inputs
        self.N = int(horizon)
        self.n_samples, self.n_iter, self.n_elite = int(n_samples), int(n_iter), int(n_elite)
        self.normalize = (lambda X: X) if normalize is None else normalize
        U = controller.U
        self.u_lo, self.u_hi = (U.lo, U.hi) if input_box is None else map(np.asarray, input_box)

    def rollout(self, x, Useq):
        """Predicted states (M, N + 1, n) and feasibility (M,) of input sequences."""
        M = Useq.shape[0]
        X = np.empty((M, self.N + 1, x.size))
        X[:, 0] = x
        feas = np.ones(M, bool)
        for i in range(self.N):
            X[:, i + 1] = self.normalize(self.model.predict(X[:, i], Useq[:, i]))
            feas &= np.all(np.isfinite(X[:, i + 1]), axis=1)
            Xi = np.where(np.isfinite(X[:, i + 1]), X[:, i + 1], 0.0)
            feas &= self.in_safe(Xi)
        return X, feas

    def _first_inputs(self, rng, cells, M):
        """Uniform points in uniformly chosen allowed input cells."""
        pick = cells[rng.integers(0, cells.size, M)]
        lo, hi = self.controller.U.cell_bounds(self.controller.U.all_indices()[pick])
        return np.minimum(lo + rng.random(lo.shape) * (hi - lo), np.nextafter(hi, lo)), pick

    def fallback(self, x, rng=None):
        """A feasible sequence: at each predicted state an allowed input (cell centre of
        the allowed cell nearest to the cell of the previous input)."""
        U = self.controller.U
        centres = U.cell_centers(U.all_indices())
        seq = np.empty((self.N, centres.shape[1]))
        xi = np.asarray(x, float)
        prev = None
        for i in range(self.N):
            mask = self.controller.allowed_at(xi)
            if not mask.any():
                return None
            cand = np.flatnonzero(mask)
            k = cand[0] if prev is None else cand[np.argmin(np.sum((centres[cand] - prev) ** 2, 1))]
            seq[i] = prev = centres[k]
            xi = self.normalize(self.model.predict(xi[None], seq[i][None]))[0]
        return seq

    def solve(self, x, rng) -> MPCStep:
        """One MPC step at the state ``x``: the first input of the best feasible sequence."""
        x = np.asarray(x, float)
        mask = self.controller.allowed_at(x)
        if not mask.any():
            raise ValueError("the state is outside the domain of the safety controller")
        cells = np.flatnonzero(mask)
        best_u, best_c, best_X, from_samples, n_feas = None, np.inf, None, False, 0
        fb = self.fallback(x, rng)
        if fb is not None:
            X, feas = self.rollout(x, fb[None])
            if feas[0]:
                best_u, best_c, best_X = fb, float(self.cost(X, fb[None])[0]), X[0]
        Useq = self.sample_inputs(rng, self.n_samples, self.N)
        Useq[:, 0], pick = self._first_inputs(rng, cells, self.n_samples)
        for it in range(self.n_iter + 1):
            X, feas = self.rollout(x, Useq)
            c = np.where(feas, self.cost(X, Useq), np.inf)
            n_feas += int(feas.sum())
            k = int(np.argmin(c))
            if c[k] < best_c:
                best_u, best_c, best_X, from_samples = Useq[k].copy(), float(c[k]), X[k], True
            if it == self.n_iter or not np.isfinite(c).any():
                break
            elite = np.argsort(c)[: self.n_elite]
            elite = elite[np.isfinite(c[elite])]
            mu, sd = Useq[elite].mean(0), Useq[elite].std(0) + 1e-3 * (self.u_hi - self.u_lo)
            new = mu + sd * rng.standard_normal((self.n_samples,) + mu.shape)
            new = np.clip(new, self.u_lo, self.u_hi)
            # first inputs stay inside the allowed cells: perturb an elite's first input
            # inside its own cell
            src = elite[rng.integers(0, elite.size, self.n_samples)]
            lo, hi = self.controller.U.cell_bounds(self.controller.U.all_indices()[pick[src]])
            u0 = Useq[src, 0] + sd[0] * rng.standard_normal(lo.shape)
            new[:, 0] = np.clip(u0, lo, np.nextafter(hi, lo))  # stay in the half-open cell
            Useq, pick = new, pick[src]
        if best_u is None:
            raise RuntimeError("no feasible sequence found (the fallback should be feasible)")
        return MPCStep(best_u[0], best_c, best_X, from_samples, n_feas)


# --------------------------------------------------------------------------- learning loop
class LearningMPC:
    """The online scheme of ADHS 2024 (``makdesi2024online``, Sec. 4-5) as a *learning
    controller*: at each step :meth:`act` solves the MPC problem of Thm. 1 towards a goal,
    and :meth:`learn` takes the observed transition into both models and grows the safety
    controller (Alg. 1). With ``learning=False`` it is the same MPC with both models and
    the controller frozen at the start data (the baseline of the online comparison).

    - ``mpc``: a :class:`CompatibleMPC` (its ``model`` and ``controller`` are updated in
      place when learning);
    - ``cost_for(goal) -> cost``: the MPC cost towards a goal set (``cost(X, U) -> (M,)`` as
      :class:`CompatibleMPC` takes it);
    - ``rng``: the generator of the sampling solver;
    - ``count_outside(u) -> str | None``: the name of a separate learning-rate count for a
      transition (the authors' code restarts it for inputs outside the offline data; see
      :meth:`CompatibleEstimate.update`), ``None`` for the main count;
    - ``input_floor``: lower bounds applied to the MPC's input (e.g. a speed kept above 0
      when the source's input set is open at 0); ``None``: none.

    It has the capabilities the ``online_control`` comparison task uses: ``act(x, goal)``,
    ``learn(x, u, x_next)`` and ``predict(X, U)`` (:meth:`CompatibleModel.predict`, the
    MPC's prediction). ``timings`` holds the wall time of the last step's parts (s):
    ``mpc``, ``model``, ``estimate``, ``grow``; ``cells_added`` counts the cells Alg. 1 added.
    """

    def __init__(
        self,
        mpc: CompatibleMPC,
        cost_for: Callable,
        rng: np.random.Generator,
        learning: bool = True,
        count_outside: Optional[Callable] = None,
        input_floor=None,
    ):
        self.mpc = mpc
        self.input_floor = None if input_floor is None else np.asarray(input_floor, float)
        self.model = mpc.model
        self.controller = mpc.controller
        self.cost_for = cost_for
        self.rng = rng
        self.learning = bool(learning)
        self.count_outside = count_outside
        self.timings: dict = {}
        self.cells_added = 0
        self.n_learnt = 0
        #: why the last :meth:`act` gave no input (the solver's message), else ""
        self.failure = ""

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in the domain of the safety controller."""
        return self.controller.contains(x)

    def act(self, x, goal) -> Optional[np.ndarray]:
        """The MPC input at the state ``x`` towards ``goal`` (a set); ``None`` outside the
        domain of the safety controller or when the solver finds no feasible sequence (then
        no input is certified; :attr:`failure` says why)."""
        import time

        x = np.asarray(x, float).reshape(-1)
        if not self.controller.contains(x[None])[0]:
            return None
        self.mpc.cost = self.cost_for(goal)
        t0 = time.perf_counter()
        try:
            step = self.mpc.solve(x, self.rng)
        except (RuntimeError, ValueError) as exc:  # no feasible sequence: no input certified
            self.timings = {"mpc": time.perf_counter() - t0}
            self.failure = str(exc)
            return None
        self.timings = {"mpc": time.perf_counter() - t0}
        u = np.asarray(step.u, float)
        return u if self.input_floor is None else np.maximum(u, self.input_floor)

    def learn(self, x, u, x_next, times=None) -> None:
        """Take the transition ``(x, u, x_next)`` into the over-approximation (windowed
        update, ADHS eqs. (9)-(10)) and the estimate (Sec. 4.2), then grow the safety
        controller (Alg. 1). ``x_next`` as observed, before any reduction of periodic
        coordinates. ``times``: its date, for a model with a limit on the change. Does nothing
        when ``learning`` is off."""
        import time

        if not self.learning:
            return
        x, u, xn = (np.atleast_2d(np.asarray(a, float)) for a in (x, u, x_next))
        cm, model = self.model, self.model.model
        t0 = time.perf_counter()
        before = len(model.changed_boxes)
        model.update_local(x, u, xn, cm.window, times=times)
        changed = model.changed_boxes[before:]
        t1 = time.perf_counter()
        Z, Y = model._component_data(x, u, xn)
        count = None if self.count_outside is None else self.count_outside(u[0])
        for i, ((f, _), est) in enumerate(zip(model.components, cm.estimates)):
            est.update(Z[:, f], Y[:, i], count=count)
        cm.refresh_changed(changed)
        t2 = time.perf_counter()
        self.cells_added += self.controller.grow(self.controller.changed_pairs(changed))
        t3 = time.perf_counter()
        self.timings.update(model=t1 - t0, estimate=t2 - t1, grow=t3 - t2)
        self.n_learnt += 1

    def predict(self, X, U) -> np.ndarray:
        """The model's one-step prediction :math:`g(x, u) + \\hat f(x, u)` (rows; NaN where
        the estimate is not yet defined)."""
        return self.model.predict(X, U)

    @property
    def relation(self):
        """The finite-state model of ADHS eq. (11) (the controller's grid) is alternatingly
        simulated by the system (ADHS Prop. 3, from TAC 2024 Thm. 3): cell membership
        (periodic axes reduced), any input of an input cell answers it."""
        from ..core.relation.relations import (
            CellInputs,
            CellMembership,
            Equal,
            PeriodicCellMembership,
            Relation,
        )

        c = self.controller
        witness = (
            PeriodicCellMembership(c.X, axes=c.periodic) if c.periodic else CellMembership(c.X)
        )
        return Relation(
            "alternating_simulation", "abstract", Equal(), witness=witness,
            interface=CellInputs(c.U),
        )  # fmt: skip

    @property
    def guarantee(self):
        """What the closed loop is worth (a :class:`ddma.core.Guarantee`): safety of the
        closed loop from the controller's domain (ADHS Thm. 1, EJC Thm. 1: any feasible MPC
        solution whose first input the safety controller allows), resting on the relation
        of :attr:`relation`, which rests on the over-approximation's own guarantee (the
        derivative and disturbance bounds). With learning, the domain only grows and every
        old input keeps its successors in it (Alg. 1; the model only tightens), so the
        induction of Thm. 1 still holds [elementary; method page]."""
        from ..core import Citation, Guarantee, RelationHolds, SpecificationSatisfied

        rel = Guarantee(
            RelationHolds(self.relation),
            sources=(
                Citation("makdesi2024online", "Prop. 3"),
                Citation("makdesi2024datadriven", "Thm. 3"),
            ),
            depends_on=(self.model.model.guarantee,),
            note="the abstraction of ADHS eq. (11) on the controller's grid, increment "
            "boxes from the over-approximation (f + W)",
        )
        how = "learning online (Alg. 1)" if self.learning else "frozen at the start data"
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(
                Citation("makdesi2024online", "Thm. 1, Alg. 1"),
                Citation("makdesi2023safe", "Thm. 1 and its proof"),
            ),
            depends_on=(rel,),
            note=f"MPC whose first input the safety controller allows; {how}. Safety while "
            "learning online is ddma's own argument, not a theorem of the sources: the "
            "over-approximation only tightens (eqs. (9)-(10) are min/max over more data), "
            "Alg. 1 only adds cells, and the estimate is projected again (16), so the "
            "induction of Thm. 1 still holds [elementary; method page]",
        )
