"""Reach a target and stay in it by control from simplex to simplex (Girard and Martin 2012).

Source: `girard2012synthesis` (IEEE TAC 57(4), 2012), read in full as arXiv:1103.2612v3 on
2026-12-25; its numbering is used here. Theory register: R-0183.

**System** (Sec. 2): :math:`\\dot x = f(x) + g(x) u`, :math:`x \\in X`, :math:`u \\in U`, with
:math:`U` a polytope and :math:`X` a union of simplices (:class:`Triangulation`). **Goal**
(Problem 2.2): from every state of the controller's domain, reach a polytope :math:`X_T` in
finite time, stay in it for ever, and never leave :math:`X`.

**Hybridization** (Sec. 3, :class:`Hybridization`). On each simplex :math:`S_p` the system is
replaced by :math:`\\dot x = A_p x + B_p u + a_p + w`, :math:`w \\in W_p`, with
:math:`f(x) + g(x)u - A_p x - B_p u - a_p \\in W_p` for all :math:`x \\in S_p, u \\in U` (3.1).
:math:`A_p, a_p` interpolate :math:`f` at the vertices. For :math:`B_p` the source prints the
mean of :math:`g` over the vertices (``input_matrix="mean"``); the default ``"midrange"`` takes
the middle between its smallest and largest value, entry by entry, which Def. 3.2 allows too.
With it Table 1 of the source is reproduced; with the printed mean two entries come out
differently.

**Feedback on one simplex** (Sec. 4, :func:`simplex_feedback`). An affine feedback is fixed by
its values :math:`u_i` at the vertices. It must *block* every facet that is not an exit,
:math:`m_j \\cdot (A v_i + B u_i + a) \\le -\\max_w m_j \\cdot w` at the vertices of facet
:math:`j` (Prop. 4.1), and drive every state out in finite time: some :math:`\\xi` has
:math:`\\xi \\cdot (A v_i + B u_i + a + w) > 0` for all :math:`i, w` (Prop. 4.4).

**Controller** (Sec. 5, Alg. 5.4, :func:`synthesize`). Starting from the target, made invariant
by one continuous piecewise affine feedback (Prop. 5.3, :func:`invariance_feedback`), simplices
are added whose feedback leads into those already there. The result is a hybrid system whose mode
changes when the state reaches a cell border: the steps have no fixed length (step rule
``"until_event"`` of :class:`ddma.core.StepRule`) and the state does not jump.

Taken from the source's example (Sec. 6) and made general here: opposite sides of :math:`X` may be
glued together (an angle), and the way a block is cut into simplices may be left open and
decided by the algorithm.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..core import (
    AffineReset,
    Assumption,
    Box,
    Citation,
    ContinuousTime,
    ContinuousTimeSystem,
    Guarantee,
    HybridStep,
    HybridSystem,
    ModeJump,
    SpecificationSatisfied,
    StepRule,
    TimeScope,
    VectorField,
    has,
)
from ..core.geometry.polytope import Polytope, as_polytope

__all__ = [
    "AffineCell",
    "DerivativeBounds",
    "Hybridization",
    "SimplexController",
    "Triangulation",
    "grid_triangulation",
    "invariance_feedback",
    "simplex_feedback",
    "synthesize",
]

SOURCE = "girard2012synthesis"

#: Every feedback returned is checked against the inequalities it must satisfy: they may be missed
#: by this much of the size of the vector field on the simplex, and an input may leave :math:`U` by
#: this much of its largest value (rounding). The strict exit condition needs a margin of
#: ``EXIT_TOL``.
TOL = 1e-11
EXIT_TOL = 1e-9
#: used while solving, so that the final check has room
_FINE = 1e-12


# ------------------------------------------------------------------------- triangulations


class Triangulation:
    """Simplices that share whole facets (`girard2012synthesis`, Def. 3.1).

    - ``points`` (P, n): the vertices; ``simplices`` (S, n + 1): rows of point numbers;
    - ``glue`` (P,): points with the same number are the same state (default: all different).
      The two copies of a glued facet must differ by a shift, and the system must take the same
      values on both, as for an angle at 0 and :math:`2\\pi`;
    - ``block``, ``option`` (S,): a block may list several ways to cut it into simplices, its
      options 0, 1, ...; a controller uses one of them. Default: one block with one option.

    That the simplices of one choice of options cover :math:`X` without overlap is the caller's
    to ensure; :func:`grid_triangulation` does. Checked here: every simplex has positive volume,
    a facet belongs to at most two simplices of one option, these lie on its two sides, and glued
    facets are shifted copies.
    """

    def __init__(self, points, simplices, glue=None, block=None, option=None):
        self.points = np.atleast_2d(np.asarray(points, float))
        self.simplices = np.atleast_2d(np.asarray(simplices, int))
        P, n = self.points.shape
        S = len(self.simplices)
        if self.simplices.shape[1] != n + 1:
            raise ValueError(f"a simplex in {n} dimensions has {n + 1} vertices")
        if self.simplices.min() < 0 or self.simplices.max() >= P:
            raise ValueError("simplices must be rows of point numbers")

        def ints(a, size, name):
            a = np.zeros(size, int) if a is None else np.asarray(a, int).reshape(-1)
            if a.size != size:
                raise ValueError(f"{name} needs {size} entries")
            return a

        self.glue = np.arange(P) if glue is None else ints(glue, P, "glue")
        self.block, self.option = ints(block, S, "block"), ints(option, S, "option")
        V = self.points[self.simplices]  # (S, n + 1, n)
        M = np.concatenate([V, np.ones((S, n + 1, 1))], axis=2)
        size = np.abs(V - V[:, :1]).max(axis=(1, 2))
        if np.any(np.abs(np.linalg.det(M)) <= 1e-12 * size**n):
            raise ValueError("a simplex has no volume")
        #: barycentric coordinates: ``lam = grad @ x + off``
        inv = np.linalg.inv(M)  # rows (coordinates, 1), columns: vertices
        self._grad = np.swapaxes(inv[:, :n, :], 1, 2)  # (S, n + 1, n)
        self._off = inv[:, n, :]
        norm = np.linalg.norm(self._grad, axis=2, keepdims=True)
        self.normals = -self._grad / norm  # outward, facet j opposite vertex j
        self._facet: dict = {}
        for s, row in enumerate(self.simplices):
            for j in range(n + 1):
                key = tuple(sorted(self.glue[np.delete(row, j)].tolist()))
                self._facet.setdefault(key, []).append((s, j))
        self._key = {sj: key for key, sjs in self._facet.items() for sj in sjs}
        for sjs in self._facet.values():
            for s, j in sjs:
                mates = [(t, i) for t, i in sjs if t != s and self.compatible(s, t)]
                per_block: dict = {}
                for t, _ in mates:
                    k = (self.block[t], self.option[t])
                    per_block[k] = per_block.get(k, 0) + 1
                if len({b for b, _ in per_block}) > 1 or any(c > 1 for c in per_block.values()):
                    raise ValueError("a facet belongs to more than two simplices")
                for t, i in mates:
                    self._shift((s, j), (t, i))
                    if self.normals[s, j] @ self.normals[t, i] > -1 + 1e-9:
                        raise ValueError("two simplices lie on the same side of a facet")

    @property
    def n(self) -> int:
        """Dimension of the state."""
        return self.points.shape[1]

    @property
    def n_simplices(self) -> int:
        """Number of simplices, over all options."""
        return len(self.simplices)

    def vertices(self, s: int) -> np.ndarray:
        """The vertices (n + 1, n) of simplex ``s``."""
        return self.points[self.simplices[s]]

    def compatible(self, s: int, t: int) -> bool:
        """Whether two simplices can be used together (not two options of one block)."""
        return self.block[s] != self.block[t] or self.option[s] == self.option[t]

    def neighbours(self, s: int, j: int) -> list[tuple[int, int]]:
        """``(t, i)`` for every simplex ``t`` whose facet ``i`` is facet ``j`` of ``s``."""
        return [(t, i) for t, i in self._facet[self._key[s, j]] if t != s and self.compatible(s, t)]

    def _shift(self, a, b) -> np.ndarray:
        """The vector to add to a point of facet ``a = (s, j)`` to get its copy in ``b``."""
        (s, j), (t, i) = a, b
        ps, pt = np.delete(self.simplices[s], j), np.delete(self.simplices[t], i)
        ps, pt = ps[np.argsort(self.glue[ps])], pt[np.argsort(self.glue[pt])]
        if np.array_equal(ps, pt):
            return np.zeros(self.n)
        d = self.points[pt] - self.points[ps]
        size = 1.0 + np.abs(self.points[ps]).max()
        if np.abs(d - d[0]).max() > 1e-9 * size:
            raise ValueError("glued facets must be shifted copies of each other")
        return d[0]

    def barycentric(self, x, s) -> np.ndarray:
        """Barycentric coordinates of the point ``x`` in the simplices ``s``."""
        return self._grad[s] @ np.asarray(x, float) + self._off[s]

    def inside(self, P: Polytope) -> np.ndarray:
        """The simplices that lie in the polytope ``P``, with one option per block: the one that
        covers most of it (the lowest number at a tie). Raises when they do not fill ``P``."""
        return next(self._fillings(P))

    def _fillings(self, P: Polytope):
        """The ways to fill ``P``: that of :meth:`inside`, then the other tied options."""
        ok = np.asarray(P.contains(self.points), bool)[self.simplices].all(axis=1)
        vol = np.abs(np.linalg.det(np.diff(self.points[self.simplices], axis=1)))
        cover: dict = {}
        for s in np.flatnonzero(ok):
            d = cover.setdefault(int(self.block[s]), {})
            d[int(self.option[s])] = d.get(int(self.option[s]), 0.0) + vol[s]
        ties = [
            sorted(o for o in d if d[o] >= (1 - 1e-9) * max(d.values())) for d in cover.values()
        ]
        fact = float(np.prod(np.arange(1, self.n + 1)))
        for choice in itertools.product(*ties):
            pick = dict(zip(cover, choice))
            out = [s for s in np.flatnonzero(ok) if pick[int(self.block[s])] == self.option[s]]
            if not out or not np.isclose(vol[out].sum() / fact, P.volume(), rtol=1e-9, atol=0):
                raise ValueError("the target is not a union of simplices of the triangulation")
            yield np.array(out, int)


def grid_triangulation(edges, periodic=(), free: bool = False) -> Triangulation:
    """The boxes of a grid, each cut into :math:`n!` simplices.

    ``edges``: the grid points per axis. ``periodic``: axes whose two ends are glued. Every box
    is cut along the paths from its lowest to its highest corner (one simplex per order of the
    axes), which fits together from box to box. ``free=True`` (two dimensions only): the
    diagonal of each rectangle is left open, option 0 with a rising and option 1 with a falling
    one, as in the source's example (Sec. 6)."""
    edges = [np.asarray(e, float).reshape(-1) for e in edges]
    n = len(edges)
    if any(e.size < 2 or np.any(np.diff(e) <= 0) for e in edges):
        raise ValueError("each axis needs increasing grid points")
    if free and n != 2:
        raise ValueError("a free cut is for two dimensions")
    periodic = tuple(int(a) for a in periodic)
    if any(edges[a].size < 4 for a in periodic):
        raise ValueError("a glued axis needs at least three boxes")
    shape = tuple(e.size for e in edges)
    idx = np.indices(shape).reshape(n, -1)
    points = np.stack([e[i] for e, i in zip(edges, idx)], axis=1)
    glued = idx.copy()
    for a in periodic:
        glued[a] %= shape[a] - 1
    glue = np.ravel_multi_index(glued, shape)
    paths = []
    for order in itertools.permutations(range(n)):
        corner = np.zeros((n + 1, n), int)
        for k, a in enumerate(order):
            corner[k + 1 :, a] = 1
        paths.append(corner)
    cuts = [np.array(paths)]
    if free:
        flip = cuts[0].copy()
        flip[..., 0] = 1 - flip[..., 0]
        cuts.append(flip)
    boxes = np.indices(tuple(k - 1 for k in shape)).reshape(n, -1).T
    simplices, block, option = [], [], []
    for o, cut in enumerate(cuts):
        corners = boxes[:, None, None, :] + cut[None]  # (boxes, simplices, n + 1, n)
        simplices.append(
            np.ravel_multi_index(np.moveaxis(corners, -1, 0), shape).reshape(-1, n + 1)
        )
        block.append(np.repeat(np.arange(len(boxes)), len(cut)))
        option.append(np.full(len(boxes) * len(cut), o))
    return Triangulation(
        points, np.concatenate(simplices), glue, np.concatenate(block), np.concatenate(option)
    )


# -------------------------------------------------------------------------- hybridization


@dataclass(frozen=True)
class AffineCell:
    """:math:`\\dot x = A x + B u + a + w`, :math:`w \\in W`, on one simplex; :math:`W` is the
    hull of the rows of ``W``."""

    A: np.ndarray
    B: np.ndarray
    a: np.ndarray
    W: np.ndarray


@dataclass(frozen=True)
class DerivativeBounds:
    """The disturbance box of Prop. 3.3: :math:`|w_l| \\le \\alpha_l \\delta^2 + \\beta_l \\delta
    \\max_{u \\in U} \\|u\\|` with :math:`\\delta` the diameter of the simplex.

    ``hessian(V)``: for each component :math:`l`, a bound on the spectral radius of the Hessian
    of :math:`f_l` on the simplex with vertices ``V`` (:math:`2\\alpha_l`); ``jacobian(V)``: a
    bound :math:`\\beta_l` on the norm of the Jacobian of row :math:`l` of :math:`g`
    (:math:`f` twice, :math:`g` once continuously differentiable). Needs
    ``input_matrix="mean"``."""

    hessian: object
    jacobian: object

    def __call__(self, V, A, B, a, U_vertices):
        """``(lo, hi)`` of the box."""
        d = max(float(np.linalg.norm(p - q)) for p in V for q in V)
        size = np.linalg.norm(U_vertices, axis=1).max()
        r = np.asarray(self.hessian(V), float) / 2 * d**2
        r = r + np.asarray(self.jacobian(V), float) * d * size
        return -r, r


class Hybridization:
    """The affine systems with disturbances that contain ``system`` on each simplex
    (`girard2012synthesis`, Def. 3.2), computed when first asked for.

    - ``system``: a continuous-time system without disturbance whose right side is affine in
      the input (checked at random points only), with a polytope or box as input set and a convex
      state space that contains the triangulation;
    - ``bounds(V, A, B, a, U_vertices) -> (lo, hi)``: a box that contains
      :math:`f(x) + g(x)u - A x - B u - a` for all :math:`x` in the simplex with vertices ``V``
      and :math:`u \\in U`. ddma does not check it: every guarantee names it. Use
      :class:`DerivativeBounds` when bounds on the derivatives are known;
    - ``input_matrix``: ``"midrange"`` or ``"mean"`` (module docstring).
    """

    def __init__(self, system, triangulation: Triangulation, bounds, input_matrix="midrange"):
        if not (has(system, VectorField) and isinstance(system.time, ContinuousTime)):
            raise TypeError("needs a continuous-time system with a vector field")
        if getattr(system, "n_w", 0):
            raise ValueError("the source's system has no disturbance input")
        if system.n_x != triangulation.n:
            raise ValueError("the system and the triangulation differ in dimension")
        X, used = system.state_space, triangulation.points[np.unique(triangulation.simplices)]
        X = Polytope.from_box(X) if isinstance(X, Box) else X
        if not np.all(X.contains(used)):
            raise ValueError("the triangulation leaves the state space of the system")
        if input_matrix not in ("midrange", "mean"):
            raise ValueError("input_matrix must be 'midrange' or 'mean'")
        if isinstance(bounds, DerivativeBounds) and input_matrix != "mean":
            raise ValueError("Prop. 3.3 is stated for input_matrix='mean'")
        self.system, self.triangulation = system, triangulation
        self.bounds, self.input_matrix = bounds, input_matrix
        U = system.input_space
        self.U = U if isinstance(U, Box) else as_polytope(U, system.n_u)
        if isinstance(U, Box):  # its corners, exact in any unit
            if not np.all(np.isfinite([U.lo, U.hi])) or np.any(U.lo > U.hi):
                raise ValueError("the input set must be a non-empty bounded polytope")
            axes = [(p,) if p == q else (p, q) for p, q in zip(U.lo, U.hi)]
            self.U_vertices = np.array(list(itertools.product(*axes)), float)
        else:
            if self.U.is_empty() or not self.U.is_bounded():
                raise ValueError("the input set must be a non-empty bounded polytope")
            if self.U.H_eq.shape[0]:
                raise ValueError("an input set with equality rows is not supported")
            self.U_vertices = np.asarray(self.U.vertices(), float)
        self._fit()
        self._cells: dict = {}

    def _fit(self):
        """:math:`f` and :math:`g` at the points, from the inputs at the vertices of ``U`` only; and
        a test, there and at random inputs, that the right side is affine in the input."""
        X, Uv = self.triangulation.points, self.U_vertices
        c = np.where(np.abs(Uv).max(axis=0) > 0, np.abs(Uv).max(axis=0), 1.0)

        def rhs(x, u):
            return np.asarray(self.system.rhs(x, np.broadcast_to(u, (len(x), len(c)))), float)

        F = np.stack([rhs(X, u) for u in Uv])  # (vertices of U, points, n)
        fit = np.linalg.pinv(np.hstack([np.ones((len(Uv), 1)), Uv / c]))
        coef = np.tensordot(fit, F, axes=1)
        self._f = coef[0]
        self._g = np.moveaxis(coef[1:], 0, 2) / c  # (points, n, m)
        rng = np.random.default_rng(0)
        k = rng.integers(len(X), size=20)
        u = rng.dirichlet(np.ones(len(Uv)), 20) @ Uv
        size = np.abs(F).max(axis=(0, 1))  # per component, so that no unit matters
        for i, v, got in [(slice(None), w, F[q]) for q, w in enumerate(Uv)] + [
            (k, u, rhs(X[k], u))
        ]:
            want = self._f[i] + np.einsum(
                "kij,kj->ki", self._g[i], np.broadcast_to(v, (len(got), len(c)))
            )
            if np.any(np.abs(got - want) > 1e-9 * size):
                raise ValueError("the right side of the system is not affine in the input")

    def cell(self, s: int) -> AffineCell:
        """The affine system on simplex ``s``."""
        if s not in self._cells:
            T = self.triangulation
            idx, V = T.simplices[s], T.vertices(s)
            A = self._f[idx].T @ T._grad[s]
            a = self._f[idx].T @ T._off[s]
            g = self._g[idx]
            B = g.mean(axis=0) if self.input_matrix == "mean" else (g.min(0) + g.max(0)) / 2
            lo, hi = (np.asarray(b, float).reshape(-1)
                      for b in self.bounds(V, A, B, a, self.U_vertices))  # fmt: skip
            if lo.shape != (T.n,) or hi.shape != (T.n,) or not np.all(lo <= hi):
                raise ValueError("bounds must return lo <= hi with one entry per state")
            axes = [(p,) if p == q else (p, q) for p, q in zip(lo, hi)]
            self._cells[s] = AffineCell(A, B, a, np.array(list(itertools.product(*axes))))
        return self._cells[s]

    def violation(self, rng, k: int = 1000) -> float:
        """The largest distance by which the error leaves :math:`W_p` in ``k`` random triples of
        a simplex, a state in it and an input: a test of ``bounds``, not a proof."""
        T, worst = self.triangulation, 0.0
        for s in rng.integers(T.n_simplices, size=k):
            c = self.cell(int(s))
            x = rng.dirichlet(np.ones(T.n + 1)) @ T.vertices(s)
            u = self.U_vertices[rng.integers(len(self.U_vertices))]
            e = self.system.rhs(x, u) - c.A @ x - c.B @ u - c.a
            worst = max(worst, float(np.max([c.W.min(0) - e, e - c.W.max(0)])))
        return worst


# --------------------------------------------------------------- feedback on one simplex


def _exit_direction(Y):
    """``xi`` of length 1 with ``Y @ xi > EXIT_TOL`` for all rows, or None: the direction of the
    point of the hull of the rows of ``Y`` (of size 1) that is nearest to 0 (R-0183, item 7)."""
    from scipy.optimize import nnls

    k, n = Y.shape
    lam, _ = nnls(np.vstack([Y.T, np.ones(k)]), np.append(np.zeros(n), 1.0))
    xi = lam @ Y
    size = np.linalg.norm(xi)
    if size == 0:
        return None
    xi = xi / size
    return xi if (Y @ xi).min() > EXIT_TOL else None


def _unit_inputs(U):
    """``(c, H, k)``: the largest absolute value ``c`` of each input on ``U`` (1 for an input that
    is always 0), and ``U`` as unit rows ``H v <= k`` in ``v = u / c``."""
    if isinstance(U, Box):
        lo, hi = np.asarray(U.lo, float), np.asarray(U.hi, float)
        c = np.maximum(np.abs(lo), np.abs(hi))
        c, eye = np.where(c > 0, c, 1.0), np.eye(len(c))
        return c, np.vstack([eye, -eye]), np.concatenate([hi / c, -lo / c])
    c = np.abs(np.asarray(U.vertices(), float)).max(axis=0)
    c = np.where(c > 0, c, 1.0)
    H = U.H * c
    size = np.linalg.norm(H, axis=1)
    keep = size > 0
    return c, H[keep] / size[keep, None], U.k[keep] / size[keep]


def _unit_cell(V, cell: AffineCell, c):
    """``(drift, B, W)`` at the vertices ``V`` for the inputs ``v = u / c``, divided by the size of
    the vector field, so that one tolerance serves every system of units."""
    drift, B = V @ cell.A.T + cell.a, cell.B * c
    scale = np.abs(drift).max() + np.abs(B).sum(axis=1).max() + np.abs(cell.W).max()
    scale = scale if scale > 0 else 1.0
    return drift / scale, B / scale, cell.W / scale


def _facet_rows(normals, drift, B, W):
    """The inequalities ``rows[j] @ v <= rhs[j, i]`` that block facet ``j`` at vertex ``i``, each
    facet divided by the size of the speed across it (at least 1e-4 of the whole field, below which
    rounding decides)."""
    rows, at, push = normals @ B, normals @ drift.T, normals @ W.T
    size = np.abs(rows).sum(axis=1) + np.abs(at).max(axis=1) + np.abs(push).max(axis=1)
    size = np.maximum(size, 1e-4)[:, None]
    return rows / size, -(at + push.max(axis=1)[:, None]) / size


def _input_polytope(H, k, rows, rhs):
    """``{v : H v <= k, rows v <= rhs}`` as (H, k), or None when a row without ``v`` fails."""
    keep = np.abs(rows).sum(axis=1) > _FINE  # else at most _FINE, since |v| <= 1
    if np.any(rhs[~keep] < -_FINE):
        return None
    return np.vstack([H, rows[keep]]), np.concatenate([k, rhs[keep]])


def _vertices(H, k):
    """The vertices of ``{v : H v <= k}`` (inside the unit box), or None when it is empty."""
    m = H.shape[1]
    if m == 1:
        h = H[:, 0]
        hi, lo = (k[h > 0] / h[h > 0]).min(), (k[h < 0] / h[h < 0]).max()
        if lo > hi + _FINE:
            return None
        return np.array([[lo], [hi]]) if lo < hi else np.array([[(lo + hi) / 2]])
    pick = np.array(list(itertools.combinations(range(len(H)), m)))
    M = H[pick]  # every vertex solves m of the rows with equality
    size = np.linalg.norm(H, axis=1)
    regular = np.abs(np.linalg.det(M)) > 1e-12 * size[pick].prod(axis=1)
    V = np.linalg.solve(M[regular], k[pick[regular]][..., None])[..., 0]
    V = V[np.all(V @ H.T <= k + _FINE, axis=1)]
    return np.unique(np.round(V, 13), axis=0) if len(V) else None


def simplex_feedback(V, normals, cell: AffineCell, U, exits) -> np.ndarray | None:
    """Inputs (n + 1, m) at the vertices ``V`` of a simplex whose affine interpolation solves
    Problem 4.5 of `girard2012synthesis`: every facet that is not in ``exits`` is blocked and
    every trajectory leaves the simplex in finite time. None when there are none (Prop. 4.7).

    ``normals``: outward unit normals, facet ``j`` opposite vertex ``j``. ``U``: a bounded box,
    or polytope without equality rows. As in the source (Sec. 6) a constant input is taken when
    one works; else the inputs are moved towards each other as far as the exit direction found
    allows, keeping half of its margin."""
    V, normals = np.asarray(V, float), np.asarray(normals, float)
    n1 = len(V)
    c, HU, kU = _unit_inputs(U)
    drift, B, W = _unit_cell(V, cell, c)
    block, rhs = _facet_rows(normals, drift, B, W)
    sets, corners, must = [], [], []
    for i in range(n1):
        j = [q for q in range(n1) if q != i and q not in exits]
        Hk = _input_polytope(HU, kU, block[j], rhs[j, i])
        verts = None if Hk is None else _vertices(*Hk)
        if verts is None:
            return None
        sets.append(Hk)
        corners.append(verts)
        must.append((np.vstack([HU, block[j]]), np.concatenate([kU, rhs[j, i]])))

    def valid(vs):  # all conditions of Prop. 4.6, with every row
        if not all(np.all(H @ v <= k + TOL) for (H, k), v in zip(must, vs)):
            return None
        Y = drift + vs @ B.T
        return _exit_direction((Y[:, None, :] + W[None]).reshape(-1, V.shape[1]))

    # a constant input: the exit condition holds for some u iff it holds at a vertex
    common = _vertices(np.vstack([H for H, _ in sets]), np.concatenate([k for _, k in sets]))
    if common is not None:
        for v in np.vstack([common.mean(axis=0), common]):
            if valid(np.tile(v, (n1, 1))) is not None:
                return np.tile(v, (n1, 1)) * c
    for vs in itertools.product(*corners):  # Prop. 4.7
        vs = np.array(vs)
        xi = valid(vs)
        if xi is not None:
            closer = _closer(vs, sets, drift, B, W, xi)
            return (vs if closer is None or valid(closer) is None else closer) * c
    return None


def _closer(us, sets, drift, B, W, xi):
    """The inputs of least spread in ``sets`` that keep half the margin of ``xi``."""
    from scipy.optimize import linprog

    n1, m = us.shape
    b = -xi @ B
    base = drift @ xi + (W @ xi).min()
    margin = (base - us @ b).min() / 2
    nv = n1 * m + 2 * m  # inputs, then per input its lowest and highest value
    A, k = [], []
    for i in range(n1):
        Hi, ki = sets[i]
        R = np.zeros((len(Hi) + 1 + 2 * m, nv))
        R[: len(Hi), i * m : (i + 1) * m] = Hi
        R[len(Hi), i * m : (i + 1) * m] = b
        for q in range(m):
            R[len(Hi) + 1 + q, [i * m + q, n1 * m + q]] = -1.0, 1.0
            R[len(Hi) + 1 + m + q, [i * m + q, n1 * m + m + q]] = 1.0, -1.0
        A.append(R)
        k.append(np.concatenate([ki, [base[i] - margin], np.zeros(2 * m)]))
    c = np.concatenate([np.zeros(n1 * m), -np.ones(m), np.ones(m)])
    A, k = np.vstack(A), np.concatenate(k)
    size = np.maximum(np.abs(A).max(axis=1), 1e-300)  # the solver ignores tiny coefficients
    res = linprog(c, A_ub=A / size[:, None], b_ub=k / size, bounds=(None, None))
    if res.status != 0:
        return None
    out = res.x[: n1 * m].reshape(n1, m)
    # the solver may miss a row by its own tolerance: step back towards the exact point
    for t in (0.0, 1e-6, 1e-3, 0.5):
        cand = (1 - t) * out + t * us
        if all(np.all(Hi @ c_i <= ki + _FINE) for (Hi, ki), c_i in zip(sets, cand)):
            return cand
    return None


class _NoFeedback(ValueError):
    """The linear program of Prop. 5.3 has no solution."""


def invariance_feedback(H: Hybridization, target) -> np.ndarray:
    """Inputs (P, m) at the points of the triangulation that keep the union of the simplices
    ``target`` (a convex polytope) invariant (`girard2012synthesis`, Prop. 5.3); NaN at points
    that are not in it. One linear program: least total spread of the inputs over the simplices.
    Raises ``ValueError`` when the inequalities have no solution."""
    from scipy.optimize import linprog

    T, m = H.triangulation, H.system.n_u
    target = [int(s) for s in target]
    members = set(target)
    names = np.unique(T.glue[T.simplices[target]])
    pos = {int(g): k for k, g in enumerate(names)}
    nu = len(names) * m
    nv = nu + 2 * m * len(target)
    c, HU, kU = _unit_inputs(H.U)
    A, k, spread = [], [], []  # inequalities to satisfy; rows that only measure the spread
    for q, s in enumerate(target):
        V = T.vertices(s)
        block, rhs = _facet_rows(T.normals[s], *_unit_cell(V, H.cell(s), c))
        at = [pos[int(g)] * m for g in T.glue[T.simplices[s]]]
        for j in range(T.n + 1):
            inside = [t for t, i in T.neighbours(s, j) if t in members]
            if any(np.any(T._shift((s, j), ti)) for ti in T.neighbours(s, j) if ti[0] in members):
                raise ValueError("a target glued to itself (all round a circle) is not supported")
            if inside:
                continue
            for i in range(T.n + 1):
                if i != j:
                    row = np.zeros(nv)
                    row[at[i] : at[i] + m] = block[j]
                    A.append(row)
                    k.append(rhs[j, i])
        for i in range(T.n + 1):
            for p in range(m):
                lo, hi = np.zeros(nv), np.zeros(nv)
                lo[[at[i] + p, nu + 2 * m * q + p]] = -1.0, 1.0
                hi[[at[i] + p, nu + 2 * m * q + m + p]] = 1.0, -1.0
                spread += [lo, hi]
    for p in range(len(names)):
        for h, b in zip(HU, kU):
            row = np.zeros(nv)
            row[p * m : (p + 1) * m] = h
            A.append(row)
            k.append(b)
    A, k, spread = np.array(A), np.array(k), np.array(spread)
    cost = np.concatenate([np.zeros(nu), np.tile(np.repeat([-1.0, 1.0], m), len(target))])
    # rows without an unknown decide themselves; the final check looks at them
    solve = np.abs(A).sum(axis=1) > _FINE
    # the solver misses a row by up to about 1e-7: ask for more first, then without room; it also
    # ignores tiny coefficients, so it gets rows of size 1
    size = np.abs(A[solve]).max(axis=1)
    A1, k1 = A[solve] / size[:, None], k[solve] / size
    for room in (1e-6, 0.0):
        res = linprog(cost, A_ub=np.vstack([A1, spread]), bounds=(None, None),
                      b_ub=np.concatenate([k1 - room, np.zeros(len(spread))]))  # fmt: skip
        if res.status == 0 and np.all(A @ res.x <= k + TOL):
            break
    else:
        raise _NoFeedback("no feedback of this form keeps the target invariant (Prop. 5.3)")
    v = res.x[:nu].reshape(-1, m) * c
    out = np.full((len(T.points), m), np.nan)
    for p, g in enumerate(T.glue):
        if int(g) in pos:
            out[p] = v[pos[int(g)]]
    return out


# ------------------------------------------------------------------------------ controller


def _invariant_target(H: Hybridization, P: Polytope):
    """The simplices of the target and their inputs, for the first cut that has a feedback."""
    for inner in itertools.islice(H.triangulation._fillings(P), 64):
        try:
            return inner, invariance_feedback(H, inner)
        except _NoFeedback as e:
            failed = e
    raise failed


def synthesize(system, triangulation: Triangulation, target, bounds, input_matrix="midrange"):
    """Algorithm 5.4 of `girard2012synthesis`: a :class:`SimplexController` that brings every
    state of its domain into the polytope ``target`` in finite time and keeps it there.

    ``target`` must be a convex union of simplices of ``triangulation``, not glued to itself;
    ``bounds`` and
    ``input_matrix`` are those of :class:`Hybridization`. In each round, a block whose cut is
    still open gets the option with the most simplices that can be added in this round (the
    lowest number at a tie). Raises ``ValueError`` when no feedback for the
    target is found; where its blocks have several cuts, up to 64 choices are tried."""
    T = triangulation
    H = Hybridization(system, T, bounds, input_matrix)
    P = as_polytope(target, T.n)
    inner, h_target = _invariant_target(H, P)
    level = np.full(T.n_simplices, -1)
    level[inner] = 0
    chosen = {int(T.block[s]): int(T.option[s]) for s in inner}
    inputs, exits = {}, {}
    fresh, rounds = [int(s) for s in inner], 0
    while fresh:
        rounds += 1
        # only simplices next to one added in the last round have a new exit
        near = sorted({t for s in fresh for j in range(T.n + 1) for t, _ in T.neighbours(s, j)})
        found = {}
        for t in near:
            if level[t] >= 0 or chosen.get(int(T.block[t]), T.option[t]) != T.option[t]:
                continue
            ex = [j for j in range(T.n + 1) if any(level[q] >= 0 for q, _ in T.neighbours(t, j))]
            u = simplex_feedback(T.vertices(t), T.normals[t], H.cell(t), H.U, ex)
            if u is not None:
                found[t] = (u, tuple(ex))
        votes: dict = {}
        for t in found:
            d = votes.setdefault(int(T.block[t]), {})
            d[int(T.option[t])] = d.get(int(T.option[t]), 0) + 1
        for b, d in votes.items():
            chosen.setdefault(b, min(d, key=lambda o: (-d[o], o)))
        fresh = [t for t in found if chosen[int(T.block[t])] == T.option[t]]
        for t in fresh:
            level[t] = rounds
            inputs[t], exits[t] = found[t]
    return SimplexController(H, P, inner, h_target, level, inputs, exits)


@dataclass(eq=False)
class SimplexController:
    """The hybrid controller of Alg. 5.4 (`girard2012synthesis`, Thm. 5.5).

    - ``target``: the polytope :math:`X_T`; ``target_simplices``; ``target_inputs`` (P, m): the
      inputs at the points of the triangulation inside it;
    - ``level`` (S,): 0 in the target, :math:`k` for a simplex added in round :math:`k` (at most
      :math:`k` borders to cross), -1 for one that is not in the domain;
    - ``inputs[s]`` (n + 1, m): the inputs at the vertices of simplex ``s``; ``exits[s]``: the
      facets through which it is left.

    Modes: one per simplex outside the target, and one for the target.
    """

    hybridization: Hybridization
    target: Polytope
    target_simplices: np.ndarray
    target_inputs: np.ndarray
    level: np.ndarray
    inputs: dict
    exits: dict
    _order: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        s = np.flatnonzero(self.level >= 0)
        self._order = s[np.argsort(self.level[s], kind="stable")]

    @property
    def triangulation(self) -> Triangulation:
        """The triangulation."""
        return self.hybridization.triangulation

    def locate(self, x, tol: float = 1e-9) -> int:
        """The simplex of the domain that contains ``x``, of lowest level; -1 outside. ``tol``
        allows for rounding (in barycentric coordinates)."""
        lam = self.triangulation.barycentric(x, self._order).min(axis=1)
        hit = np.flatnonzero(lam >= -tol)
        return int(self._order[hit[0]]) if hit.size else -1

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in the domain."""
        return np.array([self.locate(r) >= 0 for r in np.atleast_2d(np.asarray(x, float))])

    def input(self, s: int, x) -> np.ndarray:
        """The input at ``x`` in simplex ``s`` (affine in ``x``)."""
        T = self.triangulation
        at = self.target_inputs[T.simplices[s]] if self.level[s] == 0 else self.inputs[s]
        return T.barycentric(x, s) @ at

    def _next(self, s: int, j: int):
        """The simplex of the domain behind facet ``j`` of ``s`` and the shift to it."""
        T = self.triangulation
        t, i = next((t, i) for t, i in T.neighbours(s, j) if 0 <= self.level[t] < self.level[s])
        return t, T._shift((s, j), (t, i))

    def _target_input(self, x) -> np.ndarray:
        lam = self.triangulation.barycentric(x, self.target_simplices).min(axis=1)
        return self.input(int(self.target_simplices[int(np.argmax(lam))]), x)

    def simulate(self, x0, t_end: float = 100.0, rtol: float = 1e-9):
        """One closed-loop trajectory of the system from ``x0`` (SciPy's RK45): ``(t, x,
        cells)`` with the simplices visited, the last one a simplex of the target when it was
        reached. At a glued facet ``x`` moves to the other copy. Raises ``RuntimeError`` when the
        state leaves a simplex through a facet that should be blocked, or leaves the target."""
        from scipy.integrate import solve_ivp

        T, f = self.triangulation, self.hybridization.system.rhs
        x = np.asarray(x0, float).copy()
        s = self.locate(x)
        if s < 0:
            raise ValueError("x0 is not in the domain of the controller")
        rounding = 1e-14 * np.abs(T.points).max()
        t, ts, xs, cells = 0.0, [0.0], [x.copy()], [s]
        while self.level[s] > 0 and t < t_end:
            ex = self.exits[s]
            point = T.vertices(s)
            size = np.abs(point - point[0]).max()

            def gap(j, z, s=s, point=point):
                return T.normals[s, j] @ (z - point[(j + 1) % (T.n + 1)])

            def rhs(_, z, s=s):
                return f(z, self.input(s, z))

            hit = [
                j
                for j in ex
                if gap(j, x) >= -1e-12 * size - rounding and T.normals[s, j] @ rhs(0, x) > 0
            ]
            if not hit:
                events = [lambda _, z, j=j: gap(j, z) for j in ex]
                for e in events:
                    e.terminal, e.direction = True, 1.0
                # small steps: an exit that is crossed and crossed back in one step is not seen
                speed = max(np.linalg.norm(rhs(0, v)) for v in point)
                height = 1 / np.linalg.norm(T._grad[s], axis=1).max()
                sol = solve_ivp(rhs, (t, t_end), x, events=events, rtol=rtol,
                                atol=rtol * size / 100, max_step=0.02 * height / speed)  # fmt: skip
                if sol.status == -1:
                    raise RuntimeError(f"the integration failed: {sol.message}")
                blocked = [j for j in range(T.n + 1) if j not in ex]
                if any(max(gap(j, z) for z in sol.y.T) > 1e-6 * size + rounding for j in blocked):
                    raise RuntimeError(f"simplex {s} was left through a blocked facet")
                ts.extend(sol.t[1:])
                xs.extend(sol.y.T[1:])
                t, x = float(sol.t[-1]), sol.y[:, -1].copy()
                hit = [j for j, e in zip(ex, sol.t_events) if len(e)]
                if not hit:
                    break  # t_end
            s, shift = self._next(s, hit[0])
            if np.any(shift):
                x = x + shift
                ts.append(t)
                xs.append(x.copy())
            cells.append(s)
        if self.level[s] == 0 and t < t_end:
            V = self.target.vertices()
            size = np.abs(V - V[0]).max()
            sol = solve_ivp(lambda _, z: f(z, self._target_input(z)), (t, t_end), x, rtol=rtol,
                            atol=rtol * 1e-2 * size, max_step=(t_end - t) / 20)  # fmt: skip
            over = sol.y.T @ self.target.H.T - self.target.k
            if np.any(over > (1e-6 * size + rounding) * np.linalg.norm(self.target.H, axis=1)):
                raise RuntimeError("the target was left")
            ts.extend(sol.t[1:])
            xs.extend(sol.y.T[1:])
        return np.array(ts), np.array(xs), cells

    def closed_loop(self) -> HybridStep:
        """The closed loop as a hybrid system of the core with the step rule ``"until_event"``
        (Defs. in Sec. 2 and Alg. 5.4 of the source): one mode per simplex, called by its number,
        and ``"target"``. A jump is possible on the whole shared facet; whoever takes it, Thm. 5.5
        holds, so it is given to the surroundings. ``x`` stays, but for the shift at a glued
        facet."""
        T, sysm = self.triangulation, self.hybridization.system
        cells = [int(s) for s in self._order if self.level[s] > 0]
        none = Box(np.zeros(0), np.zeros(0))

        def closed(feedback, region):
            def field_(X, U, W=None):
                return np.array([sysm.rhs(x, feedback(x)) for x in X])

            return ContinuousTimeSystem(
                vector_field=field_, state_space=region, input_space=none, name=sysm.name
            )

        systems = [closed(self._target_input, self.target)]
        jumps = []
        for s in cells:
            region = Polytope.from_vertices(T.vertices(s))
            systems.append(closed(lambda x, s=s: self.input(s, x), region))
            for j in self.exits[s]:
                t, shift = self._next(s, j)
                jumps.append(ModeJump(
                    str(s),
                    "target" if self.level[t] == 0 else str(t),
                    guard=Polytope.from_vertices(np.delete(T.vertices(s), j, axis=0)),
                    reset=AffineReset(np.eye(T.n), shift) if np.any(shift) else None,
                    chosen_by="environment",
                ))  # fmt: skip
        modes = ["target"] + [str(s) for s in cells]
        H = HybridSystem(modes=modes, systems=tuple(systems), jumps=tuple(jumps), name=sysm.name)
        return HybridStep(H, StepRule("until_event"))

    @property
    def guarantee(self) -> Guarantee:
        """Thm. 5.5: from every state of the domain the closed loop runs for ever, stays in
        :math:`X`, reaches the target in finite time and never leaves it again."""
        T = self.triangulation
        assumptions = [
            Assumption(
                "disturbance_bounds",
                "f(x) + g(x) u - A_p x - B_p u - a_p lies in the box W_p for all x in S_p and "
                "u in U (3.1), as given by the user's bounds; f and g are Lipschitz; the system "
                "is affine in u (checked at random points)",
            ),
            Assumption(
                "floating_point",
                "the inequalities at the vertices are decided in floating point: they may be "
                f"missed by {TOL:g} of the size of the vector field on the simplex, and the "
                f"inputs may leave U by {TOL:g} of their largest value; not certified",
                certified=False,
            ),
        ]
        if len(np.unique(T.glue)) < len(T.points):
            assumptions.append(
                Assumption(
                    "glued_facets",
                    "f and g take the same values on both copies of a "
                    "glued facet, which are one set of states",
                )  # fmt: skip
            )
        return Guarantee(
            SpecificationSatisfied("reach the target in finite time and stay in it, inside X"),
            assumptions=tuple(assumptions),
            sources=(Citation(SOURCE, "Thm. 5.5, Alg. 5.4, Defs. 2.1, 3.2, Props. 4.1-4.7, 5.3"),),
            results=("R-0183",),
            time_scope=TimeScope("all_times"),
            note="a glued facet, cuts chosen by the algorithm and the numerical exit test are "
            "elementary additions (R-0183)",
        )
