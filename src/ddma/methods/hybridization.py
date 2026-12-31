"""A nonlinear system replaced by simple ones on the cells of a mesh (Asarin, Dang, Girard 2007).

Source: `asarin2007hybridization` (Acta Informatica 43, 2007), read in full on 2026-12-25 in the
copy on Thao Dang's page; its numbering is used here. Theory register: R-0218.

**Idea** (Sec. 3). The system :math:`\\dot x = f(x)` on a box :math:`\\Omega` is replaced, on each
cell :math:`M_l` of a mesh, by :math:`\\dot x = f_l(x) + u`, :math:`u \\in U_l`, where :math:`f_l`
interpolates :math:`f` at the corners of the cell and :math:`U_l` holds the error. The mode
changes when the state crosses into another cell, so the result is a hybrid system, the
*hybridization*. Every trajectory of the system is one of the hybridization (Thm. 1).

Two shapes of cell (Sec. 5), both with an error that shrinks with the square of the mesh size:

- ``shape="simplices"``: every box of a grid is cut into :math:`n!` simplices, :math:`f_l` is
  affine (Sec. 5.1, Props. 1 and 2);
- ``shape="boxes"``: the boxes themselves, :math:`f_l` is multi-affine, i.e. affine in each
  coordinate (Sec. 5.2). The bound that the source prints here (Prop. 3) is not valid in
  general; ddma uses the classical one (R-0218, item 3).

Cells are computed when a set reaches them, never the whole mesh (the "dynamical construction" of
Sec. 6). :class:`MeshHybridization` holds the model, :func:`reachable_cells` computes a set that
no trajectory leaves, for all times when it closes. :func:`trace_distance` and
:func:`attractor_precision` are the source's error bounds over time (Thms. 2 and 4); the second
needs an attractor that attracts *uniformly*, which the source does not say (R-0218, item 8).

The source computes with polyhedra in the tool d/dt; here a grid of start cells and zonotopes do
that work. Rounding: ordinary floating point with a relative margin of 1e-12.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import (
    Assumption,
    Box,
    Citation,
    ContinuousTimeSystem,
    Guarantee,
    HybridSystem,
    ModeJump,
    ModelContainment,
    ReachSetInclusion,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.polytope import Polytope
from ..core.system.timedomain import TimeScope
from .inclusion_tube import inclusion_tube
from .neural_abstraction import _MARGIN, TaylorBounds, _bounds_or_split
from .neural_network import LinearBounds, _boxes
from .neural_regions import PiecewiseAffineAbstraction, RegionErrors, mesh_regions

__all__ = [
    "MeshHybridization",
    "ReachableCells",
    "affine_pieces",
    "attractor_precision",
    "curvature_error",
    "lipschitz_error",
    "multiaffine_error",
    "reachable_cells",
    "trace_distance",
]

SOURCE = "asarin2007hybridization"
RESULT = "R-0218"


# ----------------------------------------------------------------------------- error bounds


def lipschitz_error(n: int, h: float, lipschitz: float) -> float:
    """Prop. 1: affine interpolation of a function with Lipschitz constant ``lipschitz``
    (infinity norm) on simplices of size ``h`` in ``n`` dimensions errs by at most
    :math:`2 n \\lambda h / (n + 1)`."""
    return 2 * n * lipschitz / (n + 1) * h


def curvature_error(hessian, widths) -> np.ndarray:
    """Prop. 2, per component and with one width per axis (R-0218, item 2): affine interpolation
    on a simplex inside a box of sides ``widths`` errs by at most
    :math:`\\frac{n^2}{2 (n+1)^2} \\sum_{p,q} |\\partial_p \\partial_q f^i| h_p h_q`.

    ``hessian`` (..., m, n, n): bounds on the absolute second derivatives of the ``m`` components.
    With equal widths ``h`` the largest component is the source's :math:`K n^2 h^2 / (2 (n+1)^2)`.
    """
    H, h = np.asarray(hessian, float), np.asarray(widths, float)
    n = h.size
    return n**2 / (2 * (n + 1) ** 2) * np.einsum("...pq,p,q->...", H, h, h)


def multiaffine_error(hessian, widths) -> np.ndarray:
    """Multi-affine interpolation on a box of sides ``widths`` errs by at most
    :math:`\\frac18 \\sum_p |\\partial_p^2 f^i| h_p^2` (R-0218, item 3). It replaces Prop. 3 of
    the source, which squares the norms of the derivatives. ``hessian`` as in
    :func:`curvature_error`; only its diagonal counts."""
    H, h = np.asarray(hessian, float), np.asarray(widths, float)
    return np.einsum("...pp,p->...", H, h**2) / 8


class InfiniteBounds(ValueError):
    """The bounds of f are not finite on a cell of the mesh; smaller cells may help."""


def affine_pieces(
    f: Callable,
    lo,
    hi,
    cells,
    *,
    bounds: Callable | None = None,
    continuous: bool = True,
    w_lo=0.0,
    w_hi=0.0,
) -> PiecewiseAffineAbstraction:
    """The affine hybridization of the whole mesh (Sec. 5.1) as the record that ddma's other
    piecewise affine models use, for a vector field or an update map ``f``, also with inputs as
    further coordinates. No bound on second derivatives is needed: on a box where
    :math:`S x + b^- \\le f \\le S x + b^+`, the interpolation satisfies the same bounds, so it
    errs by at most :math:`b^+ - b^-` (R-0218, item 4).

    ``bounds(lo, hi)`` gives such bounds (:class:`~ddma.methods.neural_network.LinearBounds` with
    one slope; default :class:`~ddma.methods.neural_abstraction.TaylorBounds` of ``f``)."""
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = lo.size
    regions = mesh_regions(f, lo, hi, cells)
    q = np.broadcast_to(np.asarray(cells, int), (n,))
    width = (hi - lo) / q
    low = lo + width * np.array(list(itertools.product(*map(range, q))))
    pad = 1e-12 * (1 + np.maximum(np.abs(lo), np.abs(hi)))  # rounding of the corners
    user = TaylorBounds(f) if bounds is None else bounds
    # a cell on which the enclosure fails gets infinite bounds and is refused below
    B = _bounds_or_split(user, low - pad, low + width + pad, regions[0].b.size)
    if np.any(B.A_lo != B.A_hi):
        raise ValueError("bounds must have the same slope below and above")
    size = np.abs(B.b_lo) + np.abs(B.b_hi) + np.abs(B.A_lo).sum(axis=-1)
    eps = np.repeat(B.b_hi - B.b_lo + _MARGIN * (1 + size), math.factorial(n), axis=0)
    if not np.all(np.isfinite(eps)):
        raise InfiniteBounds("the bounds of f are not finite on a cell: take more cells")
    m, none = eps.shape[1], np.zeros(0, int)
    errors = RegionErrors(
        eps, np.ones(eps.shape, bool), np.zeros((0, n)), none, none, np.zeros(0), len(low),
        tuple(regions), getattr(user, "source", None), getattr(user, "statement", ""),
    )  # fmt: skip
    assert len(regions) == len(eps) and regions[0].b.size == m
    return PiecewiseAffineAbstraction(
        regions, errors, lo, hi, continuous=continuous, w_lo=w_lo, w_hi=w_hi, check_cover=False
    )


def trace_distance(precision: float, lipschitz: float, t) -> np.ndarray:
    """Thm. 2: at time ``t`` a trajectory of the hybridization and the trajectory of the system
    from the same state differ by at most :math:`\\frac{\\pi}{\\lambda} (e^{\\lambda t} - 1)`
    (infinity norm), with ``precision`` :math:`\\pi`
    (:meth:`MeshHybridization.precision`) and ``lipschitz`` the constant :math:`\\lambda` of f
    on the domain, in which both must stay.

    With an outside input V it compares trajectories with the same input. If the inputs may differ,
    add the largest width of V to ``precision``."""
    if not lipschitz > 0:
        raise ValueError("the Lipschitz constant must be positive")
    return precision / lipschitz * np.expm1(lipschitz * np.asarray(t, float))


def attractor_precision(epsilon: float, lipschitz: float, settling_time: float) -> float:
    """The precision :math:`\\nu = \\varepsilon \\lambda / (2 (e^{2 \\lambda T} - 1))` of Thm. 4: a
    hybridization at least this precise has an attractor within ``epsilon`` of the system's
    attractor A.

    Needs, beside the source's conditions 1 and 2 (Sec. 4.2; ``epsilon`` at most the source's
    :math:`\\delta`), that *every* trajectory from the compact set B is within ``epsilon / 2`` of A
    from the time T = ``settling_time`` on. The source derives such a T from the
    convergence of each trajectory by itself, which is not enough (R-0218, item 8). An outside input
    V counts as in :func:`trace_distance`. The result is 0 when no positive number of floating
    point is small enough: no mesh is then proven to be fine enough."""
    if not (epsilon > 0 and lipschitz > 0 and settling_time > 0):
        raise ValueError("epsilon, lipschitz and settling_time must be positive")
    decay = math.exp(-2 * lipschitz * settling_time)
    return epsilon * lipschitz * decay / (2 * -math.expm1(-2 * lipschitz * settling_time))


# --------------------------------------------------------------------------- hybridization


class MeshHybridization:
    """The hybridization of :math:`\\dot x \\in f(x) + V` on a uniform mesh of the box
    ``[lo, hi]`` (`asarin2007hybridization`, Defs. 5 to 7, Sec. 5).

    Parameters
    ----------
    f : rows (k, n) to rows (k, n), twice continuously differentiable.
    lo, hi : the domain :math:`\\Omega`.
    cells : boxes per axis (a number, or one per axis).
    hessian : bounds on the absolute second derivatives, an array (n, n, n), component first, that
        holds on the whole domain, or a function ``(lo, hi) -> (k, n, n, n)`` of rows of boxes
        that holds on each box. ddma does not check them: they are an assumption of every
        guarantee. :meth:`violation` tests them at random points.
    shape : ``"simplices"`` (affine pieces) or ``"boxes"`` (multi-affine pieces).
    v_lo, v_hi : the box V of an outside input, added to every :math:`U_l` (Sec. 3, "Extension to
        continuous systems with input").
    """

    def __init__(
        self, f: Callable, lo, hi, cells, hessian, *, shape: str = "simplices", v_lo=0.0, v_hi=0.0
    ):
        self.f = f
        self.domain = Box(lo, hi)
        n = self.domain.lo.size
        q = np.broadcast_to(np.asarray(cells), (n,))
        if np.any(self.domain.lo >= self.domain.hi) or np.any(q < 1) or np.any(q != np.floor(q)):
            raise ValueError("give lo < hi and a whole number of cells per axis, at least one")
        if shape not in ("simplices", "boxes"):
            raise ValueError("shape must be 'simplices' or 'boxes'")
        self.shape, self.cells = shape, q.astype(int)
        self.widths = (self.domain.hi - self.domain.lo) / q
        self._hessian = hessian
        if not callable(hessian):
            H = np.asarray(hessian, float)
            if H.shape != (n, n, n) or not np.all(H >= 0):
                raise ValueError(f"hessian must be ({n}, {n}, {n}) bounds that are not negative")
            self._hessian = H
        self.v_lo = np.broadcast_to(np.asarray(v_lo, float), (n,)).copy()
        self.v_hi = np.broadcast_to(np.asarray(v_hi, float), (n,)).copy()
        if np.any(self.v_lo > self.v_hi):
            raise ValueError("v_lo must be <= v_hi")
        #: the corners of a box in cell coordinates, (2^n, n), last axis fastest
        self._corners = np.array(list(itertools.product((0, 1), repeat=n)))
        self._orders = list(itertools.permutations(range(n)))
        weight = 2 ** np.arange(n)[::-1]
        # per order of the axes: the corners passed on the way from the lowest to the highest one
        self._paths = np.array([
            [0, *np.cumsum([weight[a] for a in order])] for order in self._orders
        ])  # fmt: skip

    @property
    def n(self) -> int:
        """Number of state variables."""
        return self.widths.size

    @property
    def n_pieces(self) -> int:
        """Number of cells :math:`M_l` in the whole mesh."""
        per_box = len(self._orders) if self.shape == "simplices" else 1
        return int(np.prod(self.cells, dtype=object)) * per_box

    def error(self, box) -> np.ndarray:
        """The bound :math:`\\bar\\varepsilon` per component (k, n) on the boxes with the grid
        indices ``box`` (k, n), without V: the half widths of :math:`U_l`."""
        box = np.atleast_2d(box)
        if callable(self._hessian):
            lo = self.domain.lo + self.widths * box
            H = np.asarray(self._hessian(lo, lo + self.widths), float)
            if H.shape != (len(box),) + (self.n,) * 3 or not np.all(H >= 0):
                raise ValueError("hessian must return (k, n, n, n) bounds that are not negative")
        else:
            H = np.broadcast_to(self._hessian, (len(box),) + (self.n,) * 3)
        rule = curvature_error if self.shape == "simplices" else multiaffine_error
        return rule(H, self.widths)

    def precision(self, batch: int = 100_000) -> float:
        """Thm. 5: twice the largest error bound, an upper bound on the source's
        :math:`\\pi(F, f)` (infinity norm). V is not counted. Goes through the whole mesh unless
        ``hessian`` is an array."""
        if not callable(self._hessian):
            return 2 * float(self.error(np.zeros((1, self.n))).max())
        total, worst = int(np.prod(self.cells)), 0.0
        for s in range(0, total, batch):
            box = np.unravel_index(np.arange(s, min(s + batch, total)), tuple(self.cells))
            worst = max(worst, float(self.error(np.stack(box, axis=1)).max()))
        return 2 * worst

    def _values(self, box):
        """f at the corners of the boxes: (k, 2^n, n)."""
        x = self.domain.lo + self.widths * (np.asarray(box)[:, None, :] + self._corners)
        F = np.asarray(self.f(x.reshape(-1, self.n)), float)
        if F.shape != (x.size // self.n, self.n) or not np.all(np.isfinite(F)):
            raise ValueError(f"f must return finite rows of {self.n} values on the domain")
        return F.reshape(x.shape)

    def _affine(self, box):
        """The affine pieces in cell coordinates :math:`t \\in [0, 1]^n`: slopes
        (k, n!, n, n) and values at the lowest corner (k, n)."""
        F = self._values(box)
        G = np.empty((len(F), len(self._orders), self.n, self.n))
        for o, (order, path) in enumerate(zip(self._orders, self._paths)):
            G[:, o][:, :, list(order)] = np.swapaxes(np.diff(F[:, path], axis=1), 1, 2)
        return G, F[:, 0]

    def __call__(self, x) -> np.ndarray:
        """The interpolation :math:`f_l(x)` (rows), the same from every cell a point lies in."""
        x = np.atleast_2d(np.asarray(x, float))
        s = (x - self.domain.lo) / self.widths
        if np.any(s < -1e-9) or np.any(s > self.cells + 1e-9):
            raise ValueError("a point lies outside the domain")
        box = np.clip(np.floor(s), 0, self.cells - 1).astype(int)
        t = s - box
        if self.shape == "boxes":
            w = np.prod(np.where(self._corners, t[:, None], 1 - t[:, None]), axis=2)
            return np.einsum("kc,kcm->km", w, self._values(box))
        # the simplex whose order sorts the coordinates downwards
        G, base = self._affine(box)
        which = {order: o for o, order in enumerate(self._orders)}
        o = [which[tuple(r)] for r in np.argsort(-t, axis=1, kind="stable").tolist()]
        return base + np.einsum("kmp,kp->km", G[np.arange(len(x)), o], t)

    def linear_bounds(self, lo, hi) -> LinearBounds:
        """Affine functions below and above every speed that the hybridization allows on the boxes
        ``[lo, hi]`` (rows, inside the domain), what
        :func:`ddma.methods.inclusion_tube.inclusion_tube` reads.

        The slope is the mean over the pieces that the box meets. The difference between a piece
        and an affine function is multi-affine, so on a box it is largest at a corner
        (R-0218, item 5)."""
        lo, hi = _boxes(lo, hi, self.n)
        X = self.domain
        tol = 1e-12 * np.maximum(np.abs(X.lo), np.abs(X.hi))
        if np.any(lo < X.lo - tol) or np.any(hi > X.hi + tol):
            raise ValueError("a box leaves the domain")
        parts = [self._bounds_one(a, b) for a, b in zip(lo, hi)]
        A, b_lo, b_hi = (np.stack(p) for p in zip(*parts))
        return LinearBounds(A, b_lo, A, b_hi)

    def _bounds_one(self, lo, hi):
        s_lo, s_hi = (lo - self.domain.lo) / self.widths, (hi - self.domain.lo) / self.widths
        near = 1e-9  # in cells: a box that ends on a border meets the cells on both sides
        first = np.clip(np.floor(s_lo - near), 0, self.cells - 1).astype(int)
        last = np.clip(np.floor(s_hi + near), 0, self.cells - 1).astype(int)
        box = np.indices(tuple(last - first + 1)).reshape(self.n, -1).T + first
        # the part of the box in each cell, in cell coordinates
        t_lo, t_hi = np.clip(s_lo - box, 0, 1), np.clip(s_hi - box, 0, 1)
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        at = t_lo[:, None] + (t_hi - t_lo)[:, None] * self._corners  # (k, 2^n, n)
        eps = self.error(box)
        if self.shape == "simplices":
            G, base = self._affine(box)
            on = np.ones(G.shape[:2], bool)  # t[order[0]] >= t[order[1]] >= ...
            for o, order in enumerate(self._orders):
                for a, b in itertools.pairwise(order):
                    on[:, o] &= t_hi[:, a] >= t_lo[:, b] - near
            k, o = np.nonzero(on)
            slopes = G[k, o]
            Y = base[k][:, None] + np.einsum("kmp,kcp->kcm", slopes, at[k])
        else:
            F, k = self._values(box), np.arange(len(box))
            w = np.where(self._corners[:, None], at[:, None], 1 - at[:, None])  # (k, grid, at, n)
            Y = np.einsum("kgc,kgm->kcm", np.prod(w, axis=3), F)
            slopes = self._mean_slopes(F, 0.5 * (t_lo + t_hi))
        S = slopes.mean(axis=0) / self.widths
        x = self.domain.lo + self.widths * (box[k][:, None] + at[k])
        gap = Y - (x - c) @ S.T
        size = 1 + np.abs(Y).max(axis=(0, 1)) + np.abs(S) @ r
        b_lo = (gap.min(axis=1) - eps[k]).min(axis=0) - _MARGIN * size + self.v_lo
        b_hi = (gap.max(axis=1) + eps[k]).max(axis=0) + _MARGIN * size + self.v_hi
        return S * r, b_lo, b_hi

    def _mean_slopes(self, F, t):
        """The derivatives (k, n, n) of the multi-affine pieces at the cell coordinates ``t``."""
        out = np.empty((len(F), self.n, self.n))
        w = np.where(self._corners, t[:, None], 1 - t[:, None])  # (k, 2^n, n)
        for p in range(self.n):
            rest = np.prod(np.delete(w, p, axis=2), axis=2) * (2 * self._corners[:, p] - 1)
            out[:, :, p] = np.einsum("kc,kcm->km", rest, F)
        return out

    def violation(self, rng, k: int = 10_000) -> float:
        """The largest amount by which :math:`|f - f_l|` exceeds the error bound at ``k`` random
        points (0 or less: no violation met). A test of ``hessian``, not a proof."""
        x = rng.uniform(self.domain.lo, self.domain.hi, (k, self.n))
        box = np.clip((x - self.domain.lo) // self.widths, 0, self.cells - 1).astype(int)
        gap = np.abs(np.asarray(self.f(x), float) - self(x))
        return float((gap - self.error(box)).max())

    def hybrid_system(self, max_pieces: int = 2000) -> HybridSystem:
        """The whole mesh as a hybrid system of the core (Def. 6): one mode per cell, the cell as
        its region, and between cells with a common point a jump that keeps the state. The
        surroundings choose the jumps: a trajectory on a border may go on in any of the cells.
        Refused above ``max_pieces`` modes."""
        if self.n_pieces > max_pieces:
            raise ValueError(f"{self.n_pieces} pieces, more than max_pieces = {max_pieces}")
        n, w = self.n, self.widths
        box = np.indices(tuple(self.cells)).reshape(n, -1).T
        eps, low = self.error(box), self.domain.lo + w * box
        top = self.domain.lo + w * (box + 1)  # the same numbers as the lower ends of the neighbours
        none = Box(np.zeros(0), np.zeros(0))
        systems, regions, where = [], [], []
        F = self._values(box)
        G, base = self._affine(box)
        if self.shape == "simplices":
            pieces = [(k, o) for k in range(len(box)) for o in range(len(self._orders))]
        else:
            pieces = [(k, None) for k in range(len(box))]
        for k, o in pieces:
            if o is None:
                P = Box(low[k], top[k])
                where.append(box[k] + self._corners)
                rhs = self._multiaffine(low[k], F[k])
            else:
                P = _simplex(low[k], w, self._orders[o])
                where.append(box[k] + self._corners[self._paths[o]])
                rhs = _affine_field(G[k, o] / w, base[k] - G[k, o] / w @ low[k])
            D = Box(self.v_lo - eps[k], self.v_hi + eps[k])
            systems.append(ContinuousTimeSystem(rhs, P, none, disturbance=D))
            regions.append(P)
        names = [{tuple(v) for v in np.asarray(p).tolist()} for p in where]
        jumps = [
            ModeJump(a, b, regions[b], chosen_by="environment")
            for a in range(len(pieces))
            for b in range(len(pieces))
            if a != b and names[a] & names[b]
        ]
        return HybridSystem(
            modes=len(pieces), systems=tuple(systems), regions=tuple(regions), jumps=tuple(jumps),
            name="hybridization",
        )  # fmt: skip

    def _multiaffine(self, low, F):
        w, corners = self.widths, self._corners

        def rhs(x, u, d):
            t = (np.atleast_2d(x) - low) / w
            weight = np.prod(np.where(corners, t[:, None], 1 - t[:, None]), axis=2)
            return weight @ F + d

        return rhs

    @property
    def guarantee(self) -> Guarantee:
        """Every trajectory of the system is one of the hybridization while it stays in the domain
        (Thm. 1), if the bounds on the second derivatives hold and it changes cells finitely often
        in finite time. The affine bounds of :meth:`linear_bounds` do not need the latter."""
        rule = "Prop. 2" if self.shape == "simplices" else "Sec. 5.2, with the bound of R-0218"
        return Guarantee(
            ModelContainment(),
            assumptions=(
                Assumption(
                    "second_derivatives",
                    "f is twice continuously differentiable and |d_p d_q f_i| <= hessian[i, p, q] "
                    "on the domain (on each box, when hessian is a function)",
                    parameters={"lo": self.domain.lo.tolist(), "hi": self.domain.hi.tolist()},
                    certified=False,
                ),
                Assumption(
                    "finitely_many_crossings",
                    "a trajectory changes cells finitely often in finite time (Assumption 1); "
                    "needed for the hybrid system only, not for reachable_cells",
                    certified=False,
                ),
            ),
            sources=(Citation(SOURCE, f"Thm. 1; {rule}"),),
            results=(RESULT,),
            note="in the domain only; floating point, not outward rounded",
        )

    def __repr__(self) -> str:
        return f"MeshHybridization({self.n_pieces} {self.shape}, widths {self.widths.tolist()})"


def _affine_field(A, b):
    return lambda x, u, d: np.atleast_2d(x) @ A.T + b + d


def _simplex(low, w, order) -> Polytope:
    """The simplex 1 >= t[order[0]] >= ... >= t[order[-1]] >= 0, x = low + w t."""
    n = len(w)
    H, k = np.zeros((n + 1, n)), np.zeros(n + 1)
    H[0, order[0]], k[0] = 1.0, 1.0
    for i, (a, b) in enumerate(itertools.pairwise(order)):
        H[i + 1, b], H[i + 1, a] = 1.0, -1.0
    H[n, order[-1]] = -1.0
    H = H / w
    size = np.linalg.norm(H, axis=1)
    return Polytope(H / size[:, None], (k + H @ low) / size)


# --------------------------------------------------------------------------- reachable set


@dataclass(frozen=True, eq=False)
class ReachableCells:
    """What :func:`reachable_cells` found, as cells of ``grid`` (flat numbers in C order).

    ``at_steps`` (N,): whether a trajectory may be in the cell at a time k ``period``;
    ``visited`` (N,): or at any time in between; ``steps``: rounds computed; ``closed``: no new
    cell was left, so the sets hold for all times; ``inside``: no trajectory can have left the
    domain (False: not decided, for example when a visited cell touches the border)."""

    grid: RectangularPartition
    at_steps: np.ndarray
    visited: np.ndarray
    period: float
    steps: int
    closed: bool
    inside: bool
    guarantee: Guarantee

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in a visited cell."""
        x = np.atleast_2d(np.asarray(x, float))
        ok = np.asarray(self.grid.covers(x), bool)
        ok[ok] = self.visited[np.asarray(self.grid.index_of(x[ok]), int)]
        return ok

    def hull(self) -> Box:
        """The smallest box around the visited cells."""
        lo, hi = self.grid.cell_boxes(np.flatnonzero(self.visited))
        return Box(lo.min(axis=0), hi.max(axis=0))

    def __repr__(self) -> str:
        end = "all times" if self.closed else f"up to {self.steps * self.period:g}"
        return f"ReachableCells({int(self.visited.sum())} cells, {end})"


def _in_box(S, X) -> bool:
    """Whether the set ``S`` lies in the box ``X`` up to rounding."""
    if isinstance(S, Box):
        return bool(np.all(S.lo >= X.lo) and np.all(S.hi <= X.hi))
    tol = 1e-9 * (1 + np.maximum(np.abs(X.lo), np.abs(X.hi)))
    eye = np.eye(X.lo.size)
    top = np.array([float(np.max(S.support(e))) for e in eye])
    low = np.array([-float(np.max(S.support(-e))) for e in eye])
    return bool(np.all(low >= X.lo - tol) and np.all(top <= X.hi + tol))


def reachable_cells(
    model, initial, cells, *, period: float, step: float, max_steps: int = 10_000, order: int = 10
) -> ReachableCells:
    """Cells of a grid that contain every trajectory of ``model`` from ``initial``.

    From each cell reached so far the trajectories are followed for one ``period``
    (:func:`~ddma.methods.inclusion_tube.inclusion_tube`); the cells that the end set meets are
    followed next, until there is no new one. Then the sets hold for all times. This closes when
    the system contracts faster than the rounding to cells adds, about one cell per period
    (R-0218, item 6).

    Parameters
    ----------
    model : a :class:`MeshHybridization`, or any object with ``domain``, ``linear_bounds`` and
        ``guarantee``.
    initial : a set that :meth:`ddma.RectangularPartition.cells_meeting` accepts (a Box), or
        an array with the numbers of the cells that cover the initial set, or a mask of cells.
    cells : cells per axis of the grid on the domain (its own grid, not the mesh).
    period, step : length of a round, and of one step of the tube in it.
    max_steps : most rounds; what is left then holds up to that time only.
    order : generators per state in the zonotopes.
    """
    X = model.domain
    grid = RectangularPartition.uniform(X.lo, X.hi, cells)
    shape = np.array(grid.shape)
    if isinstance(initial, np.ndarray):
        if initial.dtype == bool:
            if initial.shape != (grid.n_cells,):
                raise ValueError(f"a mask of cells must have {grid.n_cells} entries")
            initial = np.flatnonzero(initial)
        elif initial.ndim != 1 or not np.issubdtype(initial.dtype, np.integer):
            raise ValueError("an array must hold whole cell numbers, or a mask of cells")
        start = np.unique(initial)
        if start.size and (start[0] < 0 or start[-1] >= grid.n_cells):
            raise ValueError("initial has cell numbers that are not in the grid")
    else:
        if not _in_box(initial, X):
            raise ValueError("the initial set leaves the domain")
        start = np.asarray(grid.cells_meeting(initial))
        start = np.flatnonzero(start) if start.dtype == bool else start
    if not start.size:
        raise ValueError("the initial set meets no cell")
    at, seen = np.zeros(grid.n_cells, bool), np.zeros(grid.n_cells, bool)
    at[start] = seen[start] = True
    todo, inside, k = start, True, 0
    width = (X.hi - X.lo) / shape

    def met(Z):
        c, r = Z.center, np.abs(Z.generators).sum(axis=1)
        first = np.clip(np.floor((c - r - X.lo) / width - 1e-9), 0, shape - 1).astype(int)
        last = np.clip(np.floor((c + r - X.lo) / width + 1e-9), 0, shape - 1).astype(int)
        idx = np.indices(tuple(last - first + 1)).reshape(len(shape), -1) + first[:, None]
        q = np.ravel_multi_index(tuple(idx), tuple(shape))
        return q[Z.meets_boxes(*grid.cell_boxes(q))]

    while todo.size and k < max_steps:
        new = np.zeros(grid.n_cells, bool)
        for lo, hi in zip(*grid.cell_boxes(todo)):
            tube = inclusion_tube(
                model.linear_bounds, Box(lo, hi), X, period, step=step, order=order
            )
            inside &= tube.inside
            for sets in tube.sets:
                if sets[0] is not None:
                    seen[met(sets[0])] = True
            for Z in tube.final:
                new[met(Z)] = True
        todo = np.flatnonzero(new & ~at)
        at |= new
        k += 1
    closed = not todo.size
    guarantee = Guarantee(
        ReachSetInclusion(horizon=None if closed else k),
        sources=(Citation(SOURCE, "Thm. 1, Sec. 6"),),
        results=(RESULT, "R-0112"),
        depends_on=(model.guarantee,),
        time_scope=TimeScope(
            "all_times",
            note="every time t >= 0" if closed else f"every time in [0, {k * period:g}]",
        ),
        note=("" if inside else "for trajectories while they stay in the domain; ")
        + "floating point, not outward rounded",
    )
    return ReachableCells(grid, at, seen | at, float(period), k, closed, bool(inside), guarantee)
