"""Networks as piecewise affine or constant systems (Abate, Edwards and Giacobbe 2022, 2023).

A network with ReLU (or leaky ReLU) hidden layers is affine on polyhedral regions: each
region is the set of points at which every neuron keeps its sign, and on it the network is
:math:`A_C x + b_C` ([abate2022neural], Sec. 4.1, eqs. (7)-(12), and App. C.1, eqs. (19)-(23);
:math:`C` is the sign pattern of the neurons). A neural abstraction
:math:`\\dot x = N(x) + d`, :math:`|d_j| \\le \\varepsilon_j`, is therefore a piecewise affine
system with a bounded disturbance, or a hybrid automaton whose modes are the regions.

- :func:`linear_regions` finds the regions by the source's tree search over the neurons
  (Sec. 4.2, App. C.2): a neuron splits a region only if its hyperplane cuts it.
  With a step as last hidden layer the pieces are constant ([edwards2023tradeoff], Sec. 2.5).
- :func:`certify_region_errors` proves an error bound per region, which is often much smaller
  than the bound on the whole domain ([edwards2023tradeoff], Sec. 3.3, eq. (11)).
- :func:`mesh_regions` gives the same kind of pieces without a network, by interpolation on a
  simplicial mesh ([asarin2007hybridization]), the source's baseline;
  :func:`grid_regions` gives constant pieces on a grid.
- :class:`PiecewiseAffineAbstraction` holds the regions with their proven errors, as a
  :class:`ddma.core.PiecewiseSystem` (:meth:`~PiecewiseAffineAbstraction.system`), as affine
  bounds on boxes (:meth:`~PiecewiseAffineAbstraction.linear_bounds`, what
  :func:`ddma.methods.inclusion_tube.inclusion_tube` reads), and as a SpaceEx model
  (:func:`write_spaceex`).

Regions here are closed, cover the domain and overlap on their boundaries only, where affine
pieces of a network agree up to rounding (constant ones do not). The errors are proven for the
pieces themselves, on closed regions, not for the network, so the claim about f does not depend
on how well a piece matches the network.

Theory register: R-0112. Rounding: ordinary floating point with a relative margin of 1e-12, not
outward rounded.
"""

from __future__ import annotations

import itertools
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core import (
    Assumption,
    Box,
    Citation,
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    Guarantee,
    ModelContainment,
    PiecewiseSystem,
)
from ..core.polytope import Polytope, _lp
from .neural_abstraction import _MARGIN, TaylorBounds, _bounds_or_split, _halves
from .neural_network import LinearBounds, NeuralNetwork, _boxes

__all__ = [
    "LinearRegion",
    "PiecewiseAffineAbstraction",
    "RegionErrors",
    "certify_region_errors",
    "grid_regions",
    "linear_regions",
    "mesh_regions",
    "read_spaceex",
    "write_spaceex",
]

REGIONS = Citation("abate2022neural", "Sec. 4.1, eqs. (7)-(12); Sec. 4.2; App. C, eqs. (19)-(23)")
REGION_ERRORS = Citation("edwards2023tradeoff", "Sec. 3.3, eq. (11)")
RESULT = "R-0112"


@dataclass(frozen=True, eq=False)
class LinearRegion:
    """One affine piece: :math:`N(x) = A x + b` on ``polytope``.

    ``pattern``: the sign of every hidden neuron, layer after layer (True: active), or an empty
    tuple when unknown. ``center``, ``radius``: the largest ball inside the polytope."""

    polytope: Polytope
    A: np.ndarray
    b: np.ndarray
    pattern: tuple = ()
    center: np.ndarray | None = None
    radius: float = 0.0

    def __call__(self, x) -> np.ndarray:
        """:math:`A x + b` for rows ``x``."""
        return np.atleast_2d(x) @ self.A.T + self.b


def _ball(H, k):
    """Largest ball in ``{H x <= k}`` (rows of unit length): (centre, radius), radius negative
    when the set is empty (how far the rows must move to meet)."""
    n = H.shape[1]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    status, z, _ = _lp(c, np.hstack([H, np.ones((len(H), 1))]), k)
    if status != 0:  # the caller's regions are bounded
        raise ValueError("the regions need a bounded domain")
    return z[:-1], float(z[-1])


def linear_regions(
    network: NeuralNetwork, lo, hi, *, min_radius: float | None = None, max_regions: int = 100_000
) -> list[LinearRegion]:
    """The regions of ``network`` in the box ``[lo, hi]`` and its affine map on each
    ([abate2022neural], Secs. 4.1-4.2, App. C).

    Neurons are taken in order. In a region found so far a neuron is an affine function of x
    (the pre-image of eq. (20)), so it cuts the region along a hyperplane, or keeps one sign on
    it. A cut counts when the largest balls of both sides have a radius above ``min_radius``
    (default 1e-6 times the largest half-width of the box, above the tolerance of the linear
    programs); otherwise the region stays whole, so the regions always cover the box. Raises
    ``ValueError`` above ``max_regions``.

    With a step as last hidden layer the pieces are constant ([edwards2023tradeoff], Secs. 2.5 and
    4): ``A`` is zero. The network jumps between them; on a common face it may have the value of one
    side or another one, while the closed pieces here each carry their own.
    """
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = network.n_in
    if network.activation not in ("relu", "step"):
        raise ValueError(f"a {network.activation} network has no linear pieces")
    _boxes(lo, hi, n)
    if np.any(lo >= hi):
        raise ValueError("the domain needs lo < hi on every axis")
    if min_radius is None:
        min_radius = 1e-6 * float(np.max(hi - lo)) / 2
    eye = np.eye(n)
    H0, k0 = np.vstack([eye, -eye]), np.concatenate([hi, -lo])
    c0, r0 = _ball(H0, k0)
    # rows, offsets, pattern, ball, and the affine map from x to the current layer's input
    todo = [(H0, k0, (), c0, r0, eye, np.zeros(n))]
    for layer, (W, w) in enumerate(zip(network.weights[:-1], network.biases[:-1])):
        step = network._kind(layer) == "step"
        done = []
        for H, k, sign, c, r, M, m in todo:
            G, g = W @ M, W @ m + w  # the layer's neurons as functions of x, on this region
            pieces = [(H, k, (), c, r)]
            for a, d in zip(G, g):
                size = float(np.linalg.norm(a))
                if size <= 1e-14 * (1 + abs(d)):  # constant on the region
                    pieces = [(*p[:2], (*p[2], bool(d > 0)), *p[3:]) for p in pieces]
                    continue
                a, d = a / size, d / size
                new = []
                for Hp, kp, sp, cp, rp in pieces:
                    at = float(a @ cp + d)
                    on = (np.vstack([Hp, -a]), np.append(kp, d))
                    off = (np.vstack([Hp, a]), np.append(kp, -d))
                    # when the whole ball lies on one side it stays the largest one there
                    b_on = (cp, rp) if at >= rp else _ball(*on)
                    b_off = (cp, rp) if at <= -rp else _ball(*off)
                    if min(b_on[1], b_off[1]) > min_radius:
                        new += [(*on, (*sp, True), *b_on), (*off, (*sp, False), *b_off)]
                    else:  # not cut (or only a sliver): the region stays whole
                        new.append((Hp, kp, (*sp, b_on[1] > b_off[1]), cp, rp))
                pieces = new
                if len(done) + len(pieces) > max_regions:
                    raise ValueError(f"more than {max_regions} regions")
            for Hp, kp, sp, cp, rp in pieces:
                if step:  # the layer's output is its pattern
                    done.append((Hp, kp, sign + sp, cp, rp, 0.0 * G, np.array(sp, float)))
                    continue
                D = np.where(np.array(sp, bool), 1.0, network.slope)
                done.append((Hp, kp, sign + sp, cp, rp, D[:, None] * G, D * g))
        todo = done
    W, w = network.weights[-1], network.biases[-1]
    return [
        LinearRegion(Polytope(H, k), W @ M, W @ m + w, sign, c, r)
        for H, k, sign, c, r, M, m in todo
    ]


def mesh_regions(f: Callable, lo, hi, cells) -> list[LinearRegion]:
    """Affine pieces without a network: the box is cut into ``cells`` equal boxes per axis (a
    number, or one per axis), each into n! simplices, one per order of the coordinates (Kuhn's
    triangulation), and f is interpolated at the vertices ([asarin2007hybridization],
    "simplicial" hybridization). The pieces cover the box and agree on common faces. The
    baseline of [abate2022neural], App. B.1; errors come from :func:`certify_region_errors`."""
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = lo.size
    q = np.broadcast_to(np.asarray(cells, int), (n,))
    if np.any(lo >= hi) or np.any(q < 1):
        raise ValueError("give lo < hi and at least one cell per axis")
    size = (hi - lo) / q
    out = []
    for cell in itertools.product(*map(range, q)):
        o = lo + size * np.array(cell)
        for order in itertools.permutations(range(n)):
            # in cell coordinates t: 1 >= t[order[0]] >= ... >= t[order[-1]] >= 0
            corners = np.zeros((n + 1, n))
            for i, axis in enumerate(order):
                corners[i + 1 :, axis] = 1.0
            V = o + size * corners
            Y = np.asarray(f(V), float).reshape(n + 1, -1)
            A = np.zeros((Y.shape[1], n))
            A[:, list(order)] = np.diff(Y, axis=0).T / size[list(order)]
            H, k = np.zeros((n + 1, n)), np.zeros(n + 1)
            H[0, order[0]], k[0] = 1.0, 1.0
            for i in range(n - 1):
                H[i + 1, order[i + 1]], H[i + 1, order[i]] = 1.0, -1.0
            H[n, order[-1]] = -1.0
            H = H / size
            k = k + H @ o
            norm = np.linalg.norm(H, axis=1)
            H, k = H / norm[:, None], k / norm
            out.append(LinearRegion(Polytope(H, k), A, Y[0] - A @ V[0], (), *_ball(H, k)))
    return out


def grid_regions(f: Callable, lo, hi, cells) -> list[LinearRegion]:
    """Constant pieces without a network: ``cells`` equal boxes per axis (a number, or one per
    axis), each with the middle of the values of f at its corners and centre. The simplest
    hybridization with constant flows, a baseline for the networks with a step
    [elementary]; errors come from :func:`certify_region_errors`."""
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = lo.size
    q = np.broadcast_to(np.asarray(cells, int), (n,))
    if np.any(lo >= hi) or np.any(q < 1):
        raise ValueError("give lo < hi and at least one cell per axis")
    cuts = [np.linspace(a, b, int(c) + 1) for a, b, c in zip(lo, hi, q)]
    signs = np.array([*itertools.product((-1.0, 1.0), repeat=n), (0.0,) * n])
    eye = np.eye(n)
    H = np.vstack([eye, -eye])
    out = []
    for cell in itertools.product(*map(range, q)):
        a = np.array([c[i] for c, i in zip(cuts, cell)])
        b = np.array([c[i + 1] for c, i in zip(cuts, cell)])
        points = np.clip(0.5 * (a + b) + 0.5 * (b - a) * signs, a, b)
        Y = np.asarray(f(points), float).reshape(len(points), -1)
        value = 0.5 * (Y.min(axis=0) + Y.max(axis=0))
        P = Polytope(H, np.concatenate([b, -a]))
        A = np.zeros((value.size, n))
        out.append(LinearRegion(P, A, value, (), 0.5 * (a + b), 0.5 * float(np.min(b - a))))
    return out


def _max_on_cut_box(g, H, room):
    """An upper bound of ``g @ y`` over y in :math:`[-1, 1]^n` with ``H y <= room``, and a point
    (None when there is none); minus infinity when there is provably no such y.

    The bound is ``room @ v + |g - H' v|_1`` for the solver's multipliers :math:`v \\ge 0`: by weak
    duality it holds however inexact they are. Likewise "no such y" is only believed with
    :math:`v \\ge 0` such that ``room @ v + |H' v|_1 < 0``, which no y can satisfy (the solver
    alone may err on tiny boxes)."""
    from scipy.optimize import linprog

    res = linprog(-g, A_ub=H, b_ub=room, bounds=(-1, 1), method="highs")
    if res.status != 0:
        # the smallest s with H y <= room + s, whose multipliers prove that there is no y
        n = len(g)
        res = linprog(
            np.r_[np.zeros(n), 1.0], A_ub=np.hstack([H, -np.ones((len(H), 1))]), b_ub=room,
            bounds=[(-1, 1)] * n + [(None, None)], method="highs",
        )  # fmt: skip
        if res.status == 0:
            v = np.maximum(-res.ineqlin.marginals, 0.0)
            size = np.abs(room) @ v + np.abs(H).sum(axis=1) @ v
            if room @ v + np.abs(v @ H).sum() < -1e-14 * size:
                return -np.inf, None
        return float(np.abs(g).sum()), None  # the bound without the faces
    v = np.maximum(-res.ineqlin.marginals, 0.0)
    return float(room @ v + np.abs(g - v @ H).sum()), res.x


def _hull(P, scale=1e-9):
    """A box around the bounded polytope P: its box hull by linear programs, widened by a
    relative ``scale`` for their tolerance, but not beyond faces of P parallel to the axes."""
    n = P.dim
    lo, hi = np.empty(n), np.empty(n)
    for j in range(n):
        for sign, out in ((1.0, lo), (-1.0, hi)):
            c = np.zeros(n)
            c[j] = sign
            status, x, _ = _lp(c, P.H, P.k)
            if status != 0:
                raise ValueError("a region is empty or unbounded")
            out[j] = x[j]
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    pad = scale * (1e-3 + np.maximum(np.abs(lo), np.abs(hi)))
    a, b = lo - pad, hi + pad
    for h, k in zip(P.H, P.k):
        axis = np.flatnonzero(h)
        if axis.size == 1:
            j = axis[0]
            if h[j] > 0:
                b[j] = min(b[j], k / h[j])
            else:
                a[j] = max(a[j], k / h[j])
    return a, np.maximum(a, b)


def _stack_rows(regions):
    """The rows of all regions in one array: H (R, p, n), k (R, p), short ones padded with
    rows that always hold."""
    n = regions[0].polytope.dim
    p = max(r.polytope.n_rows for r in regions)
    H, k = np.zeros((len(regions), p, n)), np.ones((len(regions), p))
    for i, r in enumerate(regions):
        q = r.polytope.H.shape[0]
        H[i, :q], k[i, :q] = r.polytope.H, r.polytope.k
    return H, k


@dataclass(frozen=True, eq=False)
class RegionErrors:
    """What :func:`certify_region_errors` found.

    ``epsilon`` (R, m): the bound per region and output; ``proven`` (R, m): where it is proven;
    ``counterexamples`` (c, n), ``regions`` (c,), ``outputs`` (c,), ``errors`` (c,): points of a
    region with a larger error (given bounds only); ``n_boxes``: boxes examined;
    ``pieces``: the regions the errors belong to."""

    epsilon: np.ndarray
    proven: np.ndarray
    counterexamples: np.ndarray
    regions: np.ndarray
    outputs: np.ndarray
    errors: np.ndarray
    n_boxes: int
    pieces: tuple = ()
    bounds_source: Citation | None = None
    bounds_statement: str = ""

    @property
    def holds(self) -> bool:
        """Every bound is proven."""
        return bool(np.all(self.proven))

    @property
    def largest(self) -> np.ndarray:
        """The largest bound per output: a bound on the whole domain."""
        return self.epsilon.max(axis=0)

    def __repr__(self) -> str:
        eps = np.array2string(self.largest, precision=4, separator=", ")
        return (
            f"RegionErrors({'holds' if self.holds else 'does not hold'}, {len(self.epsilon)} "
            f"regions, largest epsilon={eps}, {self.outputs.size} counterexamples, "
            f"{self.n_boxes} boxes)"
        )


def certify_region_errors(
    f: Callable,
    regions: Sequence[LinearRegion],
    epsilon=None,
    *,
    bounds: Callable | None = None,
    slack: float = 0.1,
    max_boxes: int = 2_000_000,
    batch: int = 1024,
) -> RegionErrors:
    """Prove :math:`|f_j(x) - (A_i x + b_i)_j| \\le \\varepsilon_{ij}` for all x in region i
    ([edwards2023tradeoff], Sec. 3.3, eq. (11)), by splitting boxes.

    The source asks an SMT solver; here the box hull of each region is split until, on every box
    that meets the region, the difference of affine bounds of f and the affine piece stays
    within the bound (the test of [mathiesen2025certified], Thm. 1, as in
    :func:`ddma.methods.neural_abstraction.certify_error`). A box is dropped when it lies
    beyond one face of the region.

    ``epsilon``: the bound to prove, a number, one per output or (regions, outputs). None: find
    one per region and output, at most ``1 + slack`` times the largest error met there, but
    not below ``slack`` times the largest bound of that output over all regions.
    ``bounds``: ``(lo, hi) -> LinearBounds`` of f (default ``TaylorBounds(f)``). ``max_boxes``:
    budget; what is left then is not proven.
    """
    regions = list(regions)
    if not regions:
        raise ValueError("give at least one region")
    n, m, R = regions[0].polytope.dim, regions[0].b.size, len(regions)
    user = TaylorBounds(f) if bounds is None else bounds
    A = np.stack([r.A for r in regions])
    b = np.stack([r.b for r in regions])
    Hs, ks = _stack_rows(regions)
    centers = np.stack([
        r.center if r.center is not None else r.polytope.chebyshev_ball()[0] for r in regions
    ])  # fmt: skip
    find = epsilon is None
    if find:
        if not slack > 0:
            raise ValueError("slack must be positive")
        eps = np.zeros((R, m))
    else:
        eps = np.broadcast_to(np.asarray(epsilon, float), (R, m)).copy()
        if np.any(~(eps > 0)):
            raise ValueError("epsilon must be positive")

    def error(x, i):
        v = np.asarray(f(x), float)
        if v.shape != (len(x), m) or not np.all(np.isfinite(v)):
            raise ValueError(f"f must return finite rows of {m} values on the regions")
        return np.abs(v - np.einsum("kij,kj->ki", A[i], x) - b[i])

    L0, U0 = (np.stack(v) for v in zip(*(_hull(r.polytope) for r in regions)))
    # faces whose hull is flat (rounding of thin regions) get a little width
    flat = ~(U0 > L0)
    U0 = np.where(flat, L0 + 1e-12 * (1 + np.abs(L0)), U0)
    if find:
        size = np.abs(b) + np.einsum("rij,rj->ri", np.abs(A), np.maximum(np.abs(L0), np.abs(U0)))
        eps = np.maximum((1 + slack) * error(centers, np.arange(R)), 10 * _MARGIN * (1 + size))
        np.maximum(eps, slack * eps.max(axis=0), out=eps)
    Q = np.repeat(np.arange(R), m)
    J = np.tile(np.arange(m), R)
    L, U = L0[Q], U0[Q]
    left = np.zeros((R, m), bool)
    cex: list = []
    n_boxes = 0
    while len(J) and n_boxes < max_boxes:
        lo, hi, i, j = L[-batch:], U[-batch:], Q[-batch:], J[-batch:]
        L, U, Q, J = L[:-batch], U[:-batch], Q[:-batch], J[:-batch]
        n_boxes += len(j)
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        # does the box meet the region? (beyond one face: no)
        near = np.einsum("kpn,kn->kp", Hs[i], c) - np.einsum("kpn,kn->kp", np.abs(Hs[i]), r)
        meets = np.all(near <= ks[i] + 1e-12 * (1 + np.abs(ks[i])), axis=1)
        lo, hi, i, j, c, r = (a[meets] for a in (lo, hi, i, j, c, r))
        if not len(j):
            continue
        q = np.arange(len(j))
        F = _bounds_or_split(user, lo, hi, m)
        a = A[i, j] * r
        mid = np.einsum("kn,kn->k", A[i, j], c) + b[i, j]
        up, dn = F.A_hi[q, j] - a, F.A_lo[q, j] - a
        top = F.b_hi[q, j] - mid + np.abs(up).sum(-1)
        bot = F.b_lo[q, j] - mid - np.abs(dn).sum(-1)
        size = np.abs(mid) + np.abs(a).sum(-1)
        ok = np.maximum(top, -bot) + _MARGIN * (1 + size) <= eps[i, j]
        # a box cut by the region's faces: the same affine functions, on the part inside, once
        # the bounds of f are tight (else a thin slanted region needs boxes of its width)
        reach = np.einsum("kpn,kn->kp", Hs[i], c) + np.einsum("kpn,kn->kp", np.abs(Hs[i]), r)
        width = F.b_hi[q, j] - F.b_lo[q, j] + np.abs(F.A_hi[q, j] - F.A_lo[q, j]).sum(-1)
        cut = ~ok & np.any(reach > ks[i], axis=1) & (width <= 0.5 * eps[i, j])
        extra = np.repeat(c[None], 2, axis=0)
        for v in np.flatnonzero(cut):
            H = Hs[i[v]]
            room = ks[i[v]] + 1e-12 * (1 + np.abs(ks[i[v]])) - H @ c[v]
            limit = eps[i[v], j[v]] - _MARGIN * (1 + size[v])
            ok[v] = True
            for w, (g, off) in enumerate([
                (up[v], F.b_hi[v, j[v]] - mid[v]), (-dn[v], mid[v] - F.b_lo[v, j[v]])
            ]):  # fmt: skip
                if off + np.abs(g).sum() <= limit:
                    continue
                best, y = _max_on_cut_box(g, H * r[v], room)
                ok[v] &= off + best <= limit
                if y is not None:
                    extra[w, v] = c[v] + r[v] * y
        rest = np.flatnonzero(~ok)
        if not rest.size:
            continue
        # points of the region: the corners where the bounds are largest and the centre, moved
        # towards the region's centre until they lie inside
        o = centers[i[rest]]
        dirs = np.stack([
            c[rest], c[rest] + r[rest] * np.sign(up[rest]), c[rest] - r[rest] * np.sign(dn[rest]),
            *extra[:, rest],
        ]) - o  # fmt: skip
        Hi, room = Hs[i[rest]], ks[i[rest]] - np.einsum("kpn,kn->kp", Hs[i[rest]], o)
        go = np.einsum("kpn,skn->skp", Hi, dirs)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(go > 0, np.maximum(room, 0) / go, np.inf).min(axis=2)
        pts = o + np.minimum(t, 1.0)[..., None] * dirs
        pts = np.clip(pts, L0[i[rest]], U0[i[rest]])
        err = np.stack([error(p, i[rest])[np.arange(rest.size), j[rest]] for p in pts])
        worst = err.argmax(axis=0)
        err = err[worst, np.arange(rest.size)]
        ir, jr = i[rest], j[rest]
        if find:
            late = err > (1 + 0.5 * slack) / (1 + slack) * eps[ir, jr]
            np.maximum.at(eps, (ir[late], jr[late]), (1 + slack) * err[late])
            np.maximum(eps, slack * eps.max(axis=0), out=eps)
            split = np.ones(rest.size, bool)
        else:
            bad = err > eps[ir, jr]
            if bad.any():
                cex.append((pts[worst, np.arange(rest.size)][bad], ir[bad], jr[bad], err[bad]))
                left[ir[bad], jr[bad]] = True
            split = ~left[ir, jr]  # a refuted bound is not examined further
        tiny = np.all(hi[rest] - lo[rest] <= 1e-9 * (U0[ir] - L0[ir]) + 1e-15, axis=1)
        left[ir[tiny & split], jr[tiny & split]] = True
        split &= ~tiny
        g = rest[split]
        if not g.size:
            continue
        gap = np.nan_to_num((F.b_hi - F.b_lo)[g, j[g]], nan=np.inf)
        steep = np.where((top > -bot)[g, None], np.abs(up[g]), np.abs(dn[g]))
        # where the bounds of f are wide, or nothing is steep: along the longest side
        side = r[g] / (U0[i[g]] - L0[i[g]])
        plain = (gap > 0.5 * eps[i[g], j[g]]) | ~np.isfinite(steep).all(axis=1)
        plain |= steep.max(axis=1) <= 0
        axis = np.where(plain, side.argmax(axis=1), steep.argmax(axis=1))
        one, two = _halves(lo[g], hi[g], axis)
        L, U = np.vstack([L, one[0], two[0]]), np.vstack([U, one[1], two[1]])
        Q, J = np.concatenate([Q, i[g], i[g]]), np.concatenate([J, j[g], j[g]])
    left[Q, J] = True
    z, ci, cj, ce = (
        (np.concatenate([p[v] for p in cex]) for v in range(4))
        if cex
        else (np.zeros((0, n)), np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    )
    return RegionErrors(
        eps, ~left, z, ci, cj, ce, n_boxes, tuple(regions),
        getattr(user, "source", None), getattr(user, "statement", ""),
    )  # fmt: skip


def _same_piece(a, b):
    return all(
        np.array_equal(x, y)
        for x, y in ((a.A, b.A), (a.b, b.b), (a.polytope.H, b.polytope.H),
                     (a.polytope.k, b.polytope.k))
    )  # fmt: skip


class PiecewiseAffineAbstraction:
    """The piecewise affine system :math:`\\dot x = A_i z + b_i + d` for z in region i,
    :math:`|d_j| \\le \\varepsilon_{ij}` ([abate2022neural], eq. (10); one error per region:
    [edwards2023tradeoff], Sec. 3.3), or the same for an update map :math:`x^+`. The sources
    have z = x; ddma also allows inputs, z = (x, u), as [mathiesen2025certified] does.

    Every run of :math:`\\dot x \\in f(z) + W` that stays in the domain is a run of this system
    with W added to the disturbance ([abate2022neural], Thm. 1; R-0112), when the regions cover
    the domain, as those of :func:`linear_regions` and :func:`mesh_regions` do. Other
    regions are checked by volume (``check_cover``) and must not overlap.

    Parameters
    ----------
    regions, errors : the pieces and their proven :class:`RegionErrors`; unproven ones are
        refused.
    lo, hi : the domain of z, a box.
    continuous : the pieces describe a vector field (True) or an update map (False).
    w_lo, w_hi : the additive disturbance box W of the original system.
    check_cover : refuse regions whose :meth:`volume_gap` exceeds 1e-6 in size.
    """

    name = "ddma.neural_regions"
    sources = (REGIONS, REGION_ERRORS)

    def __init__(
        self, regions, errors: RegionErrors, lo, hi, *, continuous: bool = True, w_lo=0.0,
        w_hi=0.0, check_cover: bool = True,
    ):  # fmt: skip
        self.regions = list(regions)
        if not errors.holds:
            raise ValueError(f"the error bounds are not proven: {errors!r}")
        if len(errors.pieces) != len(self.regions) or not all(
            a is b or _same_piece(a, b) for a, b in zip(errors.pieces, self.regions)
        ):
            raise ValueError("the errors were proven for other regions")
        self.errors = errors
        self.domain = Box(lo, hi)
        self.continuous = bool(continuous)
        self._A = np.stack([r.A for r in self.regions])
        self._b = np.stack([r.b for r in self.regions])
        self._H, self._k = _stack_rows(self.regions)
        self.n_x = self._b.shape[1]
        self.n_u = self.domain.lo.size - self.n_x
        self.w_lo = np.broadcast_to(np.asarray(w_lo, float), (self.n_x,)).copy()
        self.w_hi = np.broadcast_to(np.asarray(w_hi, float), (self.n_x,)).copy()
        if np.any(self.w_lo > self.w_hi):
            raise ValueError("w_lo must be <= w_hi")
        if check_cover and abs(self.volume_gap()) > 1e-6:
            raise ValueError(
                f"the volumes of the regions and of the domain differ by {self.volume_gap():.3g} "
                "of the domain: the regions do not cover it, or overlap"
            )

    @classmethod
    def from_network(
        cls, f, network, lo, hi, *, continuous=True, w_lo=0.0, w_hi=0.0, **options
    ) -> PiecewiseAffineAbstraction:
        """The regions of ``network`` on ``[lo, hi]`` with errors against ``f`` found by
        :func:`certify_region_errors` (``options`` go there)."""
        regions = linear_regions(network, lo, hi)
        errors = certify_region_errors(f, regions, **options)
        return cls(
            regions, errors, lo, hi, continuous=continuous, w_lo=w_lo, w_hi=w_hi,
            check_cover=False,  # they cover by construction
        )  # fmt: skip

    @property
    def epsilon(self) -> np.ndarray:
        """The error bound per region and output (R, m), without W."""
        return self.errors.epsilon

    @property
    def guarantee(self) -> Guarantee:
        """The proven errors as a claim: piece plus error (plus W) contains f (plus W)."""
        return Guarantee(
            ModelContainment(),
            assumptions=(self.assumption(),),
            sources=self.sources,
            results=(RESULT,),
            note="on the regions only; floating point, not outward rounded",
        )

    def assumption(self) -> Assumption:
        """What the bounds rest on: the proven error per region."""
        return Assumption(
            "piecewise_affine_error",
            "|f_j(z) - (A_i z + b_i)_j| <= epsilon_ij on region i, proven by box splitting; "
            + self.errors.bounds_statement,
            parameters={
                "n_regions": len(self.regions),
                "largest_epsilon": self.errors.largest.tolist(),
                "n_boxes": self.errors.n_boxes,
            },
            source=REGION_ERRORS,
            results=(RESULT,),
        )

    def volume_gap(self) -> float:
        """One minus the total volume of the regions over that of the domain: 0 up to rounding
        when closed regions with disjoint interiors cover it. Overlaps can hide gaps."""
        X = self.domain
        return 1.0 - sum(r.polytope.volume() for r in self.regions) / float(np.prod(X.hi - X.lo))

    def meets(self, lo, hi) -> np.ndarray:
        """(k, R): False only where the closed box ``[lo, hi]`` lies beyond a face of the
        region."""
        lo, hi = _boxes(lo, hi, self.domain.lo.size)
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        near = np.einsum("rpn,kn->krp", self._H, c) - np.einsum("rpn,kn->krp", np.abs(self._H), r)
        return np.all(near <= self._k + 1e-12 * (1 + np.abs(self._k)), axis=2)

    def _batches(self, lo, hi):
        """Centre, half widths and regions met, for batches of boxes in the domain."""
        lo, hi = _boxes(lo, hi, self.domain.lo.size)
        X = self.domain
        tol = 1e-12 * np.maximum(np.abs(X.lo), np.abs(X.hi))  # rounding of a grid's corners
        if np.any(lo < X.lo - tol) or np.any(hi > X.hi + tol):
            raise ValueError("a box leaves the domain on which the errors are proven")
        q = max(1, int(1e7) // self._H.size)
        for s in range(0, max(len(lo), 1), q):
            a, b = lo[s : s + q], hi[s : s + q]
            on = self.meets(a, b)
            if not np.all(on.any(axis=1)):
                raise ValueError("a box meets no region: the regions do not cover the domain")
            yield 0.5 * (a + b), 0.5 * (b - a), on

    def linear_bounds(self, lo, hi) -> LinearBounds:
        """Affine functions below and above every value of :math:`f(z) + w` on boxes in the
        domain: on a box inside one region its piece minus and plus its error; else the mean of
        the pieces that meet the box, moved down and up until it is beyond each of them with
        its error [elementary]."""
        parts = []
        for c, r, on in self._batches(lo, hi):
            w = on / on.sum(axis=1, keepdims=True)
            A = np.einsum("rij,kj->krij", self._A, r)
            mid = np.einsum("rij,kj->kri", self._A, c) + self._b
            slope = np.einsum("kr,krij->kij", w, A)
            off = np.abs(A - slope[:, None]).sum(-1) + self.epsilon
            off = off + _MARGIN * (1 + np.abs(mid) + np.abs(A).sum(-1))
            hide = ~on[..., None]
            b_lo = np.where(hide, np.inf, mid - off).min(axis=1) + self.w_lo
            b_hi = np.where(hide, -np.inf, mid + off).max(axis=1) + self.w_hi
            parts.append((slope, b_lo, b_hi))
        slope, b_lo, b_hi = (np.concatenate(p) for p in zip(*parts))
        return LinearBounds(slope, b_lo, slope, b_hi)

    def box_bounds(self, z_lo, z_hi) -> tuple:
        """Rows ``(lo, hi)`` containing :math:`f(z) + w` for z in the boxes and w in W (the
        contract :class:`ddma.core.IntervalMap`): the hull over the regions a box meets."""
        parts = []
        for c, r, on in self._batches(z_lo, z_hi):
            mid = np.einsum("rij,kj->kri", self._A, c) + self._b
            off = np.einsum("rij,kj->kri", np.abs(self._A), r) + self.epsilon
            off = off + _MARGIN * (1 + np.abs(mid) + off)
            hide = ~on[..., None]
            lo = np.where(hide, np.inf, mid - off).min(axis=1) + self.w_lo
            parts.append((lo, np.where(hide, -np.inf, mid + off).max(axis=1) + self.w_hi))
        return tuple(np.concatenate(p) for p in zip(*parts))

    def box_image(self, lo, hi, u) -> tuple:
        """``(ylo, yhi)`` containing every successor of the cells ``[lo, hi]`` (k, n_x) under
        the input points ``u`` (the contract :class:`ddma.core.oracles.SuccessorOracle`)."""
        if self.continuous:
            raise ValueError("box images are one-step images: the pieces are a vector field")
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        u = np.broadcast_to(np.atleast_2d(np.asarray(u, float)), (len(lo), self.n_u))
        return self.box_bounds(np.hstack([lo, u]), np.hstack([hi, u]))

    def system(self, name: str = "piecewise affine neural abstraction") -> PiecewiseSystem:
        """The abstraction as a record, for pieces without inputs: one affine system per region
        with its own disturbance box, W included. The disturbance varies along a run (it stands
        for f minus the piece)."""
        if self.n_u:
            raise ValueError("the record needs one output per state and no inputs")
        X = self.domain
        cls = ContinuousTimeSystem if self.continuous else DiscreteTimeSystem
        none = Box(np.zeros(0), np.zeros(0))

        def affine(A, b):
            return lambda x, u, d: x @ A.T + b + d

        systems = [
            cls(
                affine(r.A, r.b),
                X,
                none,
                disturbance=Box(self.w_lo - e, self.w_hi + e),
                name=f"region {i}",
            )
            for i, (r, e) in enumerate(zip(self.regions, self.epsilon))
        ]
        top = self.errors.largest
        return PiecewiseSystem(
            modes=len(systems), regions=tuple(r.polytope for r in self.regions),
            systems=tuple(systems), domain=X, input_space=none,
            disturbance=Box(self.w_lo - top, self.w_hi + top), name=name,
        )  # fmt: skip

    def neighbors(self, tol: float = 1e-9) -> list[tuple[int, int]]:
        """Pairs i < j of regions with a common point: where the source puts a switch in both
        directions (Sec. 4.1, "share at least a vertex"; more pairs than runs can use)."""
        out = []
        slack = tol * (1 + np.abs(self._k))
        for i in range(len(self.regions)):
            for j in range(i + 1, len(self.regions)):
                H = np.vstack([self._H[i], self._H[j]])
                k = np.concatenate([self._k[i] + slack[i], self._k[j] + slack[j]])
                keep = np.any(H != 0, axis=1)
                if _lp(np.zeros(H.shape[1]), H[keep], k[keep])[0] == 0:
                    out.append((i, j))
        return out

    def __repr__(self) -> str:
        eps = np.array2string(self.errors.largest, precision=4, separator=", ")
        return f"PiecewiseAffineAbstraction({len(self.regions)} regions, largest epsilon={eps})"


# ------------------------------------------------------------------------------- SpaceEx
_XMLNS = "http://www-verimag.imag.fr/xml-namespaces/sspaceex"


def _affine_text(a, c, extra=""):
    return " + ".join([*(f"{float(v)!r} * x{i}" for i, v in enumerate(a)), repr(float(c))]) + extra


def write_spaceex(abstraction: PiecewiseAffineAbstraction, path, *, horizon=None) -> None:
    """Write the abstraction as a hybrid automaton in SpaceEx's XML format (version 0.2), laid
    out as the models the source publishes: component ``NA``, states ``x0, x1, ...``,
    disturbances ``u0, u1, ...`` bounded in every location by the errors of its region, the
    region as invariant and as the guard of each switch into it (Sec. 4.1). With ``horizon`` a
    clock ``t`` runs up to it. ddma has not run SpaceEx on these files."""
    A = abstraction
    if not A.continuous:
        raise ValueError("SpaceEx locations hold vector fields")
    if A.n_u:
        raise ValueError("the pieces must depend on the state only")
    n = A.n_x
    root = ET.Element("sspaceex", {"xmlns": _XMLNS, "version": "0.2", "math": "SpaceEx"})
    comp = ET.SubElement(root, "component", {"id": "NA"})
    ET.SubElement(comp, "note").text = f"Model error = {A.errors.largest.tolist()}"
    names = [(f"x{i}", "true") for i in range(n)] + [(f"u{i}", "false") for i in range(n)]
    if horizon is not None:
        names.append(("t", "true"))
    for v, controlled in names:
        ET.SubElement(comp, "param", {
            "name": v, "type": "real", "d1": "1", "d2": "1", "local": "false",
            "dynamics": "any", "controlled": controlled,
        })  # fmt: skip

    def inside(P):
        return [_affine_text(-h, k) + " >= 0" for h, k in zip(P.H, P.k)]

    clock = [] if horizon is None else [f"t <= {float(horizon)!r}"]
    for i, (r, e) in enumerate(zip(A.regions, A.epsilon)):
        loc = ET.SubElement(comp, "location", {"id": str(i), "name": f"P{i}"})
        flow = [f"x{q}' == " + _affine_text(r.A[q], r.b[q], f" + u{q}") for q in range(n)]
        ET.SubElement(loc, "flow").text = " &\n".join(flow + (["t' == 1"] if clock else []))
        dist = []
        for q in range(n):
            dist += [f"u{q} <= {float(A.w_hi[q] + e[q])!r}", f"u{q} >= {float(A.w_lo[q] - e[q])!r}"]
        ET.SubElement(loc, "invariant").text = " &\n".join(inside(r.polytope) + dist + clock)
    for i, j in A.neighbors():
        for a, b in ((i, j), (j, i)):
            tr = ET.SubElement(comp, "transition", {"source": str(a), "target": str(b)})
            ET.SubElement(tr, "guard").text = " &\n".join(inside(A.regions[b].polytope) + clock)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _affine_of(text, n):
    a, c = np.zeros(n), 0.0
    for term in re.split(r"\+\s+", text.strip()):
        term = term.strip()
        hit = re.fullmatch(r"(\S+)\s*\*\s*x(\d+)", term)
        if hit:
            a[int(hit[2])] += float(hit[1])
        elif term and not re.fullmatch(r"u\d+", term):
            c += float(term)
    return a, c


def read_spaceex(path, lo, hi):
    """``(regions, epsilon, switches)`` of a file by :func:`write_spaceex` or by the authors'
    code: the affine pieces that meet the box ``[lo, hi]``, cut to it, the error bounds (R, n; the
    larger side when the file bounds a disturbance unevenly), and the
    pairs (source, target) of their switches as positions in ``regions``. Locations named
    ``Init`` and ``End`` (the authors' start and end of time) are left out."""
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    n = lo.size
    comp = ET.parse(path).getroot().find(f"{{{_XMLNS}}}component")
    regions, eps, where = [], [], {}
    for loc in comp.findall(f"{{{_XMLNS}}}location"):
        if loc.get("name") in ("Init", "End"):
            continue
        A, b, e = np.zeros((n, n)), np.zeros(n), np.zeros(n)
        for part in loc.find(f"{{{_XMLNS}}}flow").text.split("&"):
            hit = re.fullmatch(r"x(\d+)'\s*==\s*(.*)", part.strip(), re.S)
            if hit:
                A[int(hit[1])], b[int(hit[1])] = _affine_of(hit[2], n)
        H, k = [np.eye(n), -np.eye(n)], [hi, -lo]
        for part in loc.find(f"{{{_XMLNS}}}invariant").text.split("&"):
            part = part.strip()
            hit = re.fullmatch(r"u(\d+)\s*[<>]=\s*(\S+)", part)
            if hit:
                e[int(hit[1])] = max(e[int(hit[1])], abs(float(hit[2])))
            elif "x" in part and part.endswith(">= 0"):
                a, c = _affine_of(part[: -len(">= 0")], n)
                size = float(np.linalg.norm(a))
                if size > 0:
                    H.append(-a[None] / size)
                    k.append(np.array([c / size]))
        P = Polytope(np.vstack(H), np.concatenate(k))
        if P.is_empty():
            continue
        where[loc.get("id")] = len(regions)
        regions.append(LinearRegion(P, A, b, (), *P.chebyshev_ball()))
        eps.append(e)
    switches = [
        (where[t.get("source")], where[t.get("target")])
        for t in comp.findall(f"{{{_XMLNS}}}transition")
        if t.get("source") in where and t.get("target") in where
    ]
    return regions, np.array(eps), switches
