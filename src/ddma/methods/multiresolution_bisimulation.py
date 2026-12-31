"""Finite deterministic models whose error bound changes from place to place (Coppola,
Schnitzer, Giacobbe, Abate and Mazo 2025, multi-resolution approximate bisimulations).

Catalogue #136 of ddma's abstraction plan (wave 10, roadmap M2.42). The system
:math:`x^+ = f(x)` has no inputs and :math:`f` is known (linear, polynomial, or polynomial in
pieces). The user says how large the error may be near each point; the method looks for few
abstract states, and for each of them the set of states that it stands for. These sets may
overlap, and they are not translates of each other.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`X`: a box of states; :math:`\\xi_q` [:math:`\\hat x_i`]: the point of abstract state
  :math:`q`; :math:`M_q` [:math:`C_i`]: its cell in a mesh that covers :math:`X`,
  :math:`M_q = \\{x \\in X : \\mathsf{H}_q (x - \\xi_q) \\le \\mathsf{s}_q\\}`,
  :math:`\\mathsf{s}_q > 0`;
- :math:`\\delta(q)` [:math:`g(i)`]: the cell that contains :math:`f(\\xi_q)`;
- :math:`\\theta_q \\ge 1`: the scales, one number per row of :math:`\\mathsf{H}_q` (Remark 3 of
  the source) or the same number for all rows (its (17));
  :math:`R_q = \\{x \\in X : \\mathsf{H}_q (x - \\xi_q) \\le \\theta_q \\circ \\mathsf{s}_q\\}`
  [:math:`\\mathcal L_{\\theta_i}(\\hat x_i)`]: the states related to :math:`q`;
- :math:`\\varepsilon_q` [:math:`\\hat\\epsilon_i`]: the error bound at :math:`q`, the largest
  distance of a point of :math:`R_q` from :math:`\\xi_q`; :math:`\\varepsilon(\\xi)`: the bound
  asked for (Euclidean distance).

What is proven
--------------

:math:`R = \\{(x, q) : x \\in R_q\\}` satisfies (i) every :math:`x \\in X` is related to some
:math:`q`; (ii) :math:`x \\in R_q` gives :math:`f(x) \\in R_{\\delta(q)}`; (iii)
:math:`\\|x - \\xi_q\\|_2 \\le \\varepsilon_q \\le \\varepsilon(\\xi_q)` (Defs. 7 and 8 of the
source). (i) holds by construction, in exact arithmetic: the mesh is a Voronoi diagram, or comes
from one by cutting cells in two, and leaving out rows only makes sets larger. (ii) and (iii) are
proven by the solver Z3 on exact numbers (:meth:`MultiresolutionBisimulation.verify`).

When :math:`f(X) \\subseteq X` (proven by Z3 too) the relation is a bisimulation. Otherwise ddma
reads the system as one that stops when it leaves :math:`X`: (ii) is asked for steps that stay in
:math:`X`, and the relation is a simulation of the system by the model, not the reverse (R-0152).

How it is found
---------------

Clusters of sampled pairs :math:`(x, f(x))` give the points :math:`\\xi_q` (K-means, Sec. V-C).
For a given mesh all conditions (ii) are monotone in :math:`\\theta`, so there is a least solution
on every graph, also one with cycles (R-0152; Prop. 2 and Cor. 2 of the source for graphs without
cycles). It is computed on finitely many points of each set, made larger by a small margin, and
handed to Z3; a state that Z3 finds against it joins the points. Where the least solution exceeds
the bound asked for, that cell and all cells that lead to it are cut in two (Sec. V-F); a cell that
is too large by itself is cut alone.

Limits: no inputs, no disturbance; the box and the map are exact; Z3 may fail to decide polynomials
of high degree or dimension (then an error, never a claim). The search can fail to end near an
equilibrium when no scaled cell is mapped into itself (Sec. VIII of the source).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.statespace import LinearSystem
from ..core.system.systems import identity_output
from .integer_program import SolverUndecided, _z3, no_python_branches

__all__ = [
    "LeastScales",
    "LocalDistance",
    "Mesh",
    "MeshTooCoarse",
    "MultiresolutionBisimulation",
    "ScaledCells",
    "cluster_points",
    "least_scales",
    "multiresolution_bisimulation",
    "piecewise",
]

PAPER = "coppola2025existence"
BOOK = "tabuada2009verification"
RADIUS_MARGIN = 1e-9


def piecewise(value, negative, otherwise):
    """``negative`` where ``value`` < 0 and ``otherwise`` elsewhere, for the step map of a system
    with pieces: works on numbers, on arrays and on solver terms (``np.where`` does not take
    terms). Example, :math:`|y| < 1/2`: ``piecewise(y * y - 0.25, a, b)``."""
    v = np.asarray(value)
    if v.dtype != object:
        return np.where(v < 0, negative, otherwise)
    z3 = _z3()
    v, a, b = np.broadcast_arrays(v, np.asarray(negative, object), np.asarray(otherwise, object))
    out = np.empty(v.shape, object)
    for i in np.ndindex(v.shape):
        out[i] = z3.If(v[i] < 0, a[i], b[i])
    return out


# -------------------------------------------------------------------------------- the system


def _decimal(v) -> Fraction:
    """The number a float is written as: 0.4 is 4/10 (as Z3 reads it)."""
    return Fraction(repr(float(v)))


class _StepMap:
    """The step map of a system without inputs, on rows of floats and on solver terms."""

    def __init__(self, system):
        if int(getattr(system, "n_w", 0) or 0) or getattr(system, "disturbance", None) is not None:
            raise ValueError("the method is for systems without a disturbance")
        if int(system.n_u):
            raise ValueError(
                "the method is for systems without inputs (an input set of dimension 0)"
            )
        if not hasattr(system, "step") or getattr(system, "is_discrete_time", True) is False:
            raise ValueError("the method needs a system in discrete time")
        if getattr(system, "output_map", None) not in (None, identity_output):
            raise ValueError("the output of the system must be its state")
        if getattr(system, "measurement_noise", None) is not None:
            raise ValueError("the output of the system must be its state, without noise")
        self.system, self.n = system, int(system.n_x)

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, float).reshape(-1, self.n)
        return np.asarray(self.system.step(x, np.zeros((len(x), 0))), float)

    def terms(self, x) -> list:
        """:math:`f` of a list of solver terms, with every constant as it is written."""
        z3 = _z3()
        s = self.system
        if isinstance(s, LinearSystem):
            c = np.zeros(self.n) if getattr(s, "c", None) is None else np.ravel(s.c)
            return [
                z3.Sum([z3.Q(*_decimal(a).as_integer_ratio()) * v for a, v in zip(row, x)])
                + z3.Q(*_decimal(b).as_integer_ratio())
                for row, b in zip(np.asarray(s.A, float), c)
            ]
        X = np.empty((1, self.n), object)
        X[0] = x
        try:
            with no_python_branches():
                out = np.asarray(s.dynamics(X, np.zeros((1, 0)), np.zeros((1, 0))), object)
        except TypeError as e:
            raise ValueError(
                "the step map must be written with +, -, * and whole powers (and piecewise), so "
                "that the solver can read it; for a linear map use LinearSystem"
            ) from e
        if out.shape != (1, self.n):
            raise ValueError(f"the dynamics returned shape {out.shape}, expected {(1, self.n)}")
        return [v if hasattr(v, "sexpr") else z3.RealVal(repr(float(v))) for v in out[0]]

    def compare_readings(self, x) -> None:
        """The floats and the solver terms describe one map: compared at the rows ``x``."""
        z3 = _z3()
        v = [z3.Real(f"x{i}") for i in range(self.n)]
        f = self.terms(v)
        for row, y in zip(np.asarray(x, float), self(x)):
            at = [(a, _val(Fraction(float(b)))) for a, b in zip(v, row)]
            for t, yi in zip(f, y):
                e = z3.simplify(z3.substitute(t, *at))
                if not z3.is_rational_value(e):
                    raise ValueError("the step map must be a polynomial, or polynomials in pieces")
                if abs(float(e.as_fraction()) - yi) > 1e-9 * max(1.0, abs(yi)):
                    raise ValueError(f"the step map reads differently on floats and terms at {row}")


def _val(q):
    """A solver number from an exact fraction."""
    q = Fraction(q)
    return _z3().Q(q.numerator, q.denominator)


# ---------------------------------------------------------------------------------- the mesh


def _snap(x, size: float = 1.0) -> np.ndarray:
    """``x`` rounded to multiples of a power of 2, about ``size`` / 2**24, so that the exact
    fractions stay short."""
    unit = 2.0 ** (np.floor(np.log2(size)) - 24)
    return np.round(np.asarray(x, float) / unit) * unit


def _size(X: Box) -> float:
    return 0.5 * float(np.min(X.hi - X.lo))


def _frac(v) -> list:
    return [Fraction(float(a)) for a in np.ravel(v)]


def _dot(a, b) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


@dataclass(frozen=True, eq=False)
class Mesh:
    """Cells :math:`M_q = \\{x \\in X : \\mathsf{H}_q (x - \\xi_q) \\le \\mathsf{s}_q\\}` with a
    point :math:`\\xi_q` inside each. Build it with :meth:`voronoi`; :meth:`split` cuts cells in
    two; both cover the box ``X``. ``rows[q]`` holds the exact rows ``(h, s)`` as fractions, without
    the sides of the box. Whoever writes the rows by hand answers for the cover."""

    X: Box
    points: np.ndarray
    rows: tuple

    @classmethod
    def voronoi(cls, X: Box, points) -> Mesh:
        """The Voronoi cells of ``points`` (N, n) in the box ``X``: :math:`x` is closer to
        :math:`\\xi_q` than to its neighbours, :math:`(\\xi_j - \\xi_q)^\\top (x - \\xi_q) \\le
        \\tfrac12 \\|\\xi_j - \\xi_q\\|^2`. Rows are exact fractions, so the cells cover ``X``: a
        row that is left out by a rounding error in the list of neighbours makes a cell larger,
        never smaller. First the points are rounded, to about :math:`2^{-24}` times half the
        shortest side of the box."""
        P = np.atleast_2d(np.asarray(points, float))
        P = np.unique(_snap(P, _size(X)), axis=0)
        if P.shape[1] != X.dim or not (np.all(P > X.lo) and np.all(P < X.hi)):
            raise ValueError("the points must lie in the interior of the box")
        exact = [_frac(p) for p in P]
        rows = []
        for q, near in enumerate(_neighbours(P)):
            own = []
            for j in near:
                h = [b - a for a, b in zip(exact[q], exact[j])]
                own.append((h, _dot(h, h) / 2))
            rows.append(tuple(own))
        return cls(X, P, tuple(rows))

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self.points)

    def halfspaces(self, q: int, scale=1.0) -> np.ndarray:
        """Rows ``[H, -k]`` of :math:`R_q` for :math:`\\theta_q` = ``scale``, sides of the box
        included, as floats."""
        n, x = self.X.dim, self.points[q]
        H = np.array([[float(a) for a in h] for h, _ in self.rows[q]]).reshape(-1, n)
        s = np.array([float(s) for _, s in self.rows[q]])
        eye = np.eye(n)
        return np.vstack([
            np.column_stack([H, -(H @ x + scale * s)]),
            np.column_stack([eye, -np.asarray(self.X.hi, float)]),
            np.column_stack([-eye, np.asarray(self.X.lo, float)]),
        ])  # fmt: skip

    def vertices(self, q: int, scale=1.0) -> np.ndarray:
        """Vertices of :math:`R_q` for the given scale (floats)."""
        hs = self.halfspaces(q, scale)
        if self.X.dim == 1:
            t = -hs[:, 1] / hs[:, 0]
            return np.array([[t[hs[:, 0] < 0].max()], [t[hs[:, 0] > 0].min()]])
        from scipy.spatial import HalfspaceIntersection

        return HalfspaceIntersection(hs, self.points[q]).intersections

    def index_of(self, x) -> np.ndarray:
        """A cell that contains each row of ``x`` (the one in which the row lies deepest when
        rounding leaves a choice). For a point outside the box: by the rows alone."""
        x = np.atleast_2d(np.asarray(x, float))
        H, s, at = self._stack
        out = np.empty(len(x), np.int64)
        for a in range(0, len(x), 512):
            b = x[a : a + 512]
            v = (np.einsum("rn,rn->r", H, self.points[at]) + s)[None] - b @ H.T
            v /= np.linalg.norm(H, axis=1)
            slack = np.full((len(b), self.n_cells), np.inf)
            np.minimum.at(slack, (slice(None), at), v)
            out[a : a + 512] = np.argmax(slack, axis=1)
        return out

    @property
    def first(self) -> np.ndarray:
        """``first[q]`` to ``first[q + 1]``: the rows of cell ``q`` in the list of all rows."""
        f = self.__dict__.get("_first")
        if f is None:
            f = np.concatenate([[0], np.cumsum([len(r) for r in self.rows])]).astype(np.int64)
            object.__setattr__(self, "_first", f)
        return f

    @property
    def _stack(self):
        c = self.__dict__.get("_stacked")
        if c is None:
            n = self.X.dim
            H = np.array([[float(a) for a in h] for r in self.rows for h, _ in r]).reshape(-1, n)
            s = np.array([float(v) for r in self.rows for _, v in r])
            at = np.repeat(np.arange(self.n_cells), [len(r) for r in self.rows])
            c = (H, s, at)
            object.__setattr__(self, "_stacked", c)
        return c

    def split(self, cells) -> tuple[Mesh, np.ndarray]:
        """Cut each cell of ``cells`` in two by the hyperplane through its point across its longest
        direction (Sec. V-F.2 of the source), with a new point in the middle of each half. Returns
        the new mesh and the old index of each new cell; the first half keeps the old index, the
        second halves come last."""
        points, rows = list(self.points), list(self.rows)
        old = list(range(self.n_cells))
        for q in sorted({int(c) for c in np.ravel(cells)}):
            V = self.vertices(q)
            i, j = np.unravel_index(np.argmax(_pairwise(V)), (len(V), len(V)))
            d = V[i] - V[j]
            h = _frac(_snap(d / np.max(np.abs(d))))
            x = _frac(self.points[q])
            halves = []
            for sign in (1, -1):
                g = [sign * a for a in h]
                part = [*self.rows[q], (g, Fraction(0))]  # rows around the old point
                gf = np.array([float(a) for a in g])
                W = _cut(V, gf, float(gf @ self.points[q]))
                y = _snap(_centroid(W), _size(self.X))
                shift = [b - a for a, b in zip(x, _frac(y))]
                moved = tuple((a, s - _dot(a, shift)) for a, s in part)
                if any(s <= 0 for _, s in moved) or not (
                    np.all(y > self.X.lo) and np.all(y < self.X.hi)
                ):
                    raise ValueError(f"cell {q} is too small to be cut in two")
                halves.append((y, moved))
            (points[q], rows[q]), last = halves
            points.append(last[0])
            rows.append(last[1])
            old.append(q)
        return Mesh(self.X, np.array(points), tuple(rows)), np.array(old)


def _pairwise(V) -> np.ndarray:
    return np.linalg.norm(V[:, None] - V[None], axis=2)


def _cut(V, g, c) -> np.ndarray:
    """Points whose hull is the part :math:`g^\\top x \\le c` of the hull of ``V``."""
    v = V @ g - c
    v[np.abs(v) < 1e-12 * np.max(np.abs(v))] = 0.0
    inside, outside = V[v <= 0], V[v > 0]
    a, b = v[v <= 0], v[v > 0]
    t = b[None, :, None] / (b[None, :, None] - a[:, None, None])
    cross = t * inside[:, None] + (1 - t) * outside[None]
    return np.vstack([inside, cross.reshape(-1, V.shape[1])])


def _centroid(W) -> np.ndarray:
    """Centre of mass of the hull of ``W`` (the mean of ``W`` for a flat hull)."""
    if W.shape[1] == 1:
        return 0.5 * (W.min(axis=0) + W.max(axis=0))
    from scipy.spatial import Delaunay, QhullError

    try:
        T = W[Delaunay(W).simplices]
    except QhullError:
        return W.mean(axis=0)
    vol = np.abs(np.linalg.det(T[:, 1:] - T[:, :1]))
    return vol @ T.mean(axis=1) / vol.sum() if vol.sum() > 0 else W.mean(axis=0)


def _neighbours(P) -> list:
    """The Voronoi neighbours of each point (all others when there are few or on a line)."""
    N, n = P.shape
    if N <= n + 2:
        return [[j for j in range(N) if j != q] for q in range(N)]
    if n == 1:
        order = np.argsort(P[:, 0])
        near = [[] for _ in range(N)]
        for a, b in itertools.pairwise(order):
            near[a].append(int(b))
            near[b].append(int(a))
        return near
    from scipy.spatial import Delaunay, QhullError

    try:
        ptr, idx = Delaunay(P).vertex_neighbor_vertices
    except QhullError:
        return [[j for j in range(N) if j != q] for q in range(N)]
    return [[int(j) for j in idx[ptr[q] : ptr[q + 1]]] for q in range(N)]


def cluster_points(system, X: Box, n_points: int, *, resolution=None, samples: int = 5000,
                   seed: int = 0, iterations: int = 100) -> np.ndarray:  # fmt: skip
    """``n_points`` points in ``X`` for :meth:`Mesh.voronoi`: K-means on the pairs
    :math:`(x, f(x))` of ``samples`` uniform states (Sec. V-C), so that states that
    are close and stay close share a cell. ``resolution`` (rows to bounds) weights a sample by
    :math:`1 / \\varepsilon(x)`: more points where the error must be small."""
    rng = np.random.default_rng(seed)
    x = X.lo + (X.hi - X.lo) * rng.random((int(samples), X.dim))
    f = system if isinstance(system, _StepMap) else _StepMap(system)
    z = np.column_stack([x, f(x)])
    w = np.ones(len(x)) if resolution is None else 1.0 / _bounds(resolution, x)
    if not 1 <= n_points <= len(x):
        raise ValueError("need 1 <= n_points <= samples")
    # k-means++ start, then Lloyd's steps
    c = np.empty((n_points, z.shape[1]))
    c[0] = z[rng.choice(len(z), p=w / w.sum())]
    d = np.sum((z - c[0]) ** 2, axis=1)
    for k in range(1, n_points):
        p = w * d
        c[k] = z[rng.choice(len(z), p=p / p.sum())]
        d = np.minimum(d, np.sum((z - c[k]) ** 2, axis=1))
    from scipy.spatial import cKDTree

    label = None
    for _ in range(iterations):
        new = cKDTree(c).query(z)[1]
        if label is not None and np.array_equal(new, label):
            break
        label = new
        mass = np.bincount(label, w, n_points)
        for i in range(z.shape[1]):
            total = np.bincount(label, w * z[:, i], n_points)
            c[:, i] = np.where(mass > 0, total / np.where(mass > 0, mass, 1.0), c[:, i])
    return c[:, : X.dim]


def _bounds(resolution, points) -> np.ndarray:
    """The bound asked for at each row of ``points``."""
    e = resolution(points) if callable(resolution) else resolution
    e = np.broadcast_to(np.asarray(e, float), (len(points),)).copy()
    if not np.all(np.isfinite(e)) or np.any(e <= 0):
        raise ValueError("the bound asked for must be positive and finite everywhere")
    return e


# ------------------------------------------------------------------------------ least scales


@dataclass(frozen=True, eq=False)
class LeastScales:
    """The answer of :func:`least_scales`: ``scale`` one number per row of the mesh (nan where not
    computed), ``radius`` (N,) of the sets :math:`R_q`, ``failed`` the states whose bound was not
    met with the margins and the number of passes, before any state behind them was looked at."""

    scale: np.ndarray
    radius: np.ndarray
    failed: np.ndarray

    @property
    def ok(self) -> bool:
        """Whether every state meets its bound."""
        return not len(self.failed)


def _probe(V, x, straight: bool) -> np.ndarray:
    """Points of the hull of ``V``, a set around ``x``: its vertices, and for a map that is not
    affine also points between pairs of vertices and towards ``x``."""
    if straight:
        return V
    i, j = np.triu_indices(len(V), 1)
    t = np.array([0.25, 0.5, 0.75])[:, None, None]
    edge = np.vstack([V, (t * V[i] + (1 - t) * V[j]).reshape(-1, V.shape[1])])
    return np.vstack([x + r * (edge - x) for r in (1.0, 2 / 3, 1 / 3)] + [x[None]])


def least_scales(mesh: Mesh, f, successor, asked, *, template: str = "rows",
                 straight: bool = False, stops: bool = False, extra=None,
                 margin: float = 1e-6, max_passes: int = 300) -> LeastScales:  # fmt: skip
    """The least scales :math:`\\theta \\ge 1` with :math:`f(R_q) \\subseteq R_{\\delta(q)}` at the
    probed points, made larger by ``margin`` (R-0152, item 2).

    ``f`` maps rows to rows; ``successor`` is :math:`\\delta`; ``asked`` the bound asked for per
    state; ``template``: ``"rows"`` (each side of a cell moves on its own) or ``"cell"`` (one factor
    per cell); ``straight``: :math:`f` is affine, so the vertices of :math:`R_q` suffice;
    ``stops``: only steps that stay in ``mesh.X`` count; ``extra``: more points, used in every set
    that contains them. States are taken in the order of the graph; the states of a cycle are
    repeated until nothing changes; a cycle still growing after ``max_passes`` rounds counts as
    failed."""
    if template not in ("rows", "cell"):
        raise ValueError("template must be 'rows' or 'cell'")
    N, X = mesh.n_cells, mesh.X
    d = np.asarray(successor, np.int64)
    H, s, _ = mesh._stack
    first = mesh.first
    E = np.zeros((0, X.dim)) if extra is None else np.atleast_2d(np.asarray(extra, float))
    fE = f(E) if len(E) else E
    # a state on a side of a set may be rounded out of it; adding points is always allowed
    reach = 16 * np.finfo(float).eps * np.maximum(np.abs(X.lo), np.abs(X.hi))
    near = 1e-9 * (X.hi - X.lo) + reach
    slack = 1e-12 + np.abs(H) @ reach / s

    def ratio(q, y):
        r = slice(first[q], first[q + 1])
        return (y - mesh.points[q]) @ H[r].T / s[r]

    def step(q, V):
        """Scales that the successor of ``q`` needs when ``V`` are the vertices of :math:`R_q`."""
        y = f(_probe(V, mesh.points[q], straight))
        if len(E):
            r = slice(first[q], first[q + 1])
            y = np.vstack([y, fE[np.all(ratio(q, E) <= theta[r] + slack[r], axis=1)]])
        if stops:
            y = y[np.all((y >= X.lo - near) & (y <= X.hi + near), axis=1)]
        v = ratio(d[q], y)
        v = v.max(axis=0) if len(v) else np.zeros(v.shape[1])
        return np.full(len(v), v.max(initial=0.0)) if template == "cell" else v

    asked = np.asarray(asked, float)
    theta = np.ones(len(H))
    radius = np.full(N, np.nan)
    waiting = np.bincount(d, minlength=N)
    failed, lost, done = [], np.zeros(N, bool), np.zeros(N, bool)

    def fits(q):
        V = mesh.vertices(q, theta[first[q] : first[q + 1]])
        radius[q] = np.max(np.linalg.norm(V - mesh.points[q], axis=1)) * (1 + RADIUS_MARGIN)
        if radius[q] > asked[q]:
            failed.append(q)
            return None
        return V

    ready = [q for q in range(N) if waiting[q] == 0]
    while ready:
        q = ready.pop()
        done[q] = True
        r = slice(first[d[q]], first[d[q] + 1])
        V = None if lost[q] else fits(q)
        if V is None:
            lost[q] = lost[d[q]] = True
        else:
            theta[r] = np.maximum(theta[r], (1 + margin) * step(q, V))
        waiting[d[q]] -= 1
        if waiting[d[q]] == 0:
            ready.append(d[q])
    for q in range(N):  # what is left are cycles
        cycle = []
        while not done[q]:
            done[q] = True
            cycle.append(q)
            q = d[q]
        if not cycle or lost[cycle].any():
            lost[cycle] = True
            continue
        moved, passes = True, 0
        while moved:
            moved, passes = False, passes + 1
            # leave room for rounding, unless that alone keeps the scales growing (isometries)
            room = margin / 2 if passes <= 50 else -1e-12
            if passes > max_passes:
                failed.append(cycle[0])
                lost[cycle] = True
                break
            for q in cycle:
                V = fits(q)
                if V is None:
                    lost[cycle] = True
                    moved = False
                    break
                v, r = step(q, V), slice(first[d[q]], first[d[q] + 1])
                more = v * (1 + room) > theta[r]
                if more.any():
                    theta[r] = np.where(more, np.maximum(theta[r], v * (1 + margin)), theta[r])
                    moved = True
    theta[np.repeat(lost, np.diff(first))] = np.nan
    return LeastScales(theta, radius, np.array(sorted(failed), np.int64))


# --------------------------------------------------------------------------------- the proof


class _Verifier:
    """Questions to Z3 about one system and box, with exact numbers."""

    def __init__(self, f: _StepMap, X: Box, timeout: float):
        z3 = _z3()
        self.z3, self.X, self.timeout = z3, X, float(timeout)
        self.x = [z3.Real(f"x{i}") for i in range(f.n)]
        self.y = f.terms(self.x)
        self.solver = z3.Solver()
        self.solver.set("timeout", max(1, int(1000 * timeout)))
        self.solver.add(*self.inside(self.x))
        self.asked = 0

    def inside(self, v) -> list:
        lo, hi = _frac(self.X.lo), _frac(self.X.hi)
        return [c for t, a, b in zip(v, lo, hi) for c in (t >= _val(a), t <= _val(b))]

    def row(self, h, point, v):
        """:math:`h^\\top (v - \\xi)` as a term."""
        return self.z3.Sum([_val(a) * t for a, t in zip(h, v)]) - _val(_dot(h, point))

    def cell(self, mesh, q, scale, v) -> list:
        """The rows of :math:`R_q` for ``v``; ``scale`` for all rows of the mesh, None for 1."""
        point, rows = _frac(mesh.points[q]), mesh.rows[q]
        a = mesh.first[q]
        t = [1] * len(rows) if scale is None else _frac(scale[a : a + len(rows)])
        return [self.row(h, point, v) <= _val(k * s) for k, (h, s) in zip(t, rows)]

    def find(self, *conditions):
        """A state of the box with these properties, or None (proven)."""
        self.asked += 1
        self.solver.push()
        try:
            self.solver.add(*conditions)
            answer = self.solver.check()
            if answer == self.z3.unsat:
                return None
            if answer != self.z3.sat:
                raise SolverUndecided(
                    f"Z3 could not decide a question ({self.solver.reason_unknown()})"
                )
            m = self.solver.model()
            return np.array([_number(m.eval(v, model_completion=True)) for v in self.x])
        finally:
            self.solver.pop()

    def leaves(self):
        """A state whose next state lies outside the box, or None."""
        z3 = self.z3
        return self.find(z3.Not(z3.And(*self.inside(self.y))))

    def outside_radius(self, mesh, q, scale, radius):
        """A state of :math:`R_q` further from its point than ``radius``, or None."""
        point = [_val(a) for a in _frac(mesh.points[q])]
        d2 = self.z3.Sum([(v - a) * (v - a) for v, a in zip(self.x, point)])
        return self.find(*self.cell(mesh, q, scale, self.x), d2 > _val(Fraction(radius) ** 2))

    def breaks(self, mesh, q, to, scale, stops: bool) -> list:
        """States of :math:`R_q` whose next state is not in :math:`R_{to}`: at most one per row."""
        z3, out = self.z3, []
        self.solver.push()
        try:
            self.solver.add(*self.cell(mesh, q, scale, self.x))
            if stops:
                self.solver.add(*self.inside(self.y))
            for keep in self.cell(mesh, to, scale, self.y):
                x = self.find(z3.Not(keep))
                if x is not None:
                    out.append(x)
        finally:
            self.solver.pop()
        return out


def _number(v) -> float:
    if hasattr(v, "as_fraction"):
        return float(v.as_fraction())
    return float(v.approx(20).as_fraction())  # an algebraic number


# --------------------------------------------------------------------------------- relation


@dataclass(frozen=True, eq=False)
class ScaledCells:
    """The witness :math:`R = \\{(x, q) : x \\in X, \\mathsf{H}_q (x - \\xi_q) \\le \\theta_q
    \\circ \\mathsf{s}_q\\}`, ``scale`` one number per row of the mesh. The sets overlap, so a state
    can be related to several abstract states."""

    mesh: Mesh
    scale: np.ndarray
    name: str = field(default="scaled_cells", init=False)

    def related(self, x_c) -> np.ndarray:
        """All abstract states related to ``x_c``."""
        x, X = np.asarray(x_c, float).reshape(-1), self.mesh.X
        H, s, at = self.mesh._stack
        tol = 1e-12
        if np.any(x < X.lo - tol) or np.any(x > X.hi + tol):
            return np.zeros(0, np.int64)
        v = np.einsum("rn,rn->r", H, x - self.mesh.points[at])
        bad = v > self.scale * s + tol * np.linalg.norm(H, axis=1)
        return np.flatnonzero(np.bincount(at, bad, self.mesh.n_cells) == 0)

    def contains(self, x_c, x_a) -> bool:
        """Whether ``x_c`` lies in the set of the abstract state ``x_a``."""
        return int(np.asarray(x_a).reshape(-1)[0]) in self.related(x_c)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.mesh.n_cells,
                "scale": [float(v) for v in self.scale]}  # fmt: skip


@dataclass(frozen=True, eq=False)
class LocalDistance(Distance):
    """Outputs match when their Euclidean distance is at most the bound of the abstract state:
    :math:`\\|y_c - \\xi_q\\|_2 \\le \\varepsilon_q` (condition 3 of Def. 7 of the source).
    ``points`` (N, n) are the outputs of the abstract states and ``bounds`` (N,) their bounds. The
    precision of the relation is the largest bound, so whoever reads only that number reads a true,
    coarser statement."""

    points: Any = None
    bounds: Any = None

    def __post_init__(self):
        object.__setattr__(self, "norm", "2")
        super().__post_init__()
        p = np.atleast_2d(np.asarray(self.points, float))
        e = np.asarray(self.bounds, float).reshape(-1)
        if len(p) != len(e):
            raise ValueError("one bound per point")
        object.__setattr__(self, "points", p)
        object.__setattr__(self, "bounds", e)
        object.__setattr__(self, "_at", {r.tobytes(): i for i, r in enumerate(p + 0.0)})

    def matches(self, y_concrete, y_abstract, precision=None) -> bool:
        """True when ``y_concrete`` is within the bound of the abstract state with output
        ``y_abstract``. The bound of the relation (``precision``) is never smaller."""
        y = np.asarray(y_abstract, float).reshape(-1) + 0.0
        q = self._at.get(y.tobytes())
        if q is None:
            raise ValueError("not the output of an abstract state")
        d = float(np.linalg.norm(np.asarray(y_concrete, float).reshape(-1) - y))
        return d <= self.bounds[q] * (1 + 1e-12)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**super().to_dict(), "name": "local_distance",
                "bounds": [float(v) for v in self.bounds]}  # fmt: skip


# ----------------------------------------------------------------------------------- result


class MeshTooCoarse(RuntimeError):
    """No scales meet the bound asked for within the limits of the search. ``mesh`` is the last
    mesh, ``failed`` its states that fail first."""

    def __init__(self, message, mesh=None, failed=()):
        super().__init__(message)
        self.mesh, self.failed = mesh, np.asarray(failed, np.int64)


@dataclass(frozen=True, eq=False)
class MultiresolutionBisimulation:
    """A finite deterministic model with one error bound per state, and its relation to the
    system (module docstring). Made by :func:`multiresolution_bisimulation`.

    ``mesh``, ``successor`` (N,), ``scale`` :math:`\\theta`, one number per row of the mesh,
    ``bounds`` (N,) the proven error bounds :math:`\\varepsilon_q`, ``asked`` (N,) those asked for,
    ``leaves`` a state whose next state is outside the box (None: proven that there is none),
    ``rounds`` the number of states of every mesh tried, ``counterexamples`` how many Z3 found,
    ``seconds`` of the search."""

    system: Any
    mesh: Mesh
    successor: np.ndarray
    scale: np.ndarray
    bounds: np.ndarray
    asked: np.ndarray
    leaves: np.ndarray | None
    rounds: tuple = ()
    counterexamples: int = 0
    seconds: float = 0.0

    @property
    def n_states(self) -> int:
        """Number of abstract states."""
        return self.mesh.n_cells

    @property
    def points(self) -> np.ndarray:
        """The point :math:`\\xi_q` of each abstract state."""
        return self.mesh.points

    @property
    def two_sided(self) -> bool:
        """Whether the relation is a bisimulation: no step leaves the box."""
        return self.leaves is None

    def run(self, x0, steps: int) -> np.ndarray:
        """Abstract states of the run from the cell of ``x0``: at every step :math:`k` the true
        state is within ``bounds[q_k]`` of ``points[q_k]``, as long as it has not left the box."""
        x0 = np.asarray(x0, float).reshape(-1)
        X = self.mesh.X
        if x0.shape != (X.dim,) or not (np.all(x0 >= X.lo) and np.all(x0 <= X.hi)):
            raise ValueError("the run must start in the box of the model")
        q = [int(self.mesh.index_of(x0)[0])]
        for _ in range(int(steps)):
            q.append(int(self.successor[q[-1]]))
        return np.array(q)

    def verify(self, timeout: float = 60.0) -> None:
        """Prove the claim again with Z3, on exact numbers, from the stored numbers: whether steps
        leave the box, every radius, every limit and condition (ii) for every abstract state. That
        the cells cover the box holds by the way :class:`Mesh` builds them. Raises ``ValueError``
        when it is false and :class:`SolverUndecided` when Z3 does not answer."""
        v = _Verifier(_StepMap(self.system), self.mesh.X, timeout)
        if self.leaves is None and v.leaves() is not None:
            raise ValueError("a step leaves the box")
        if not np.all(self.scale >= 1):
            raise ValueError("a scale is below 1, so the sets need not cover the box")
        if np.any(self.bounds > self.asked):
            raise ValueError("a bound is larger than asked for")
        for q in range(self.n_states):
            if any(s <= 0 for _, s in self.mesh.rows[q]):
                raise ValueError(f"the point of state {q} is not inside its cell")
            if v.outside_radius(self.mesh, q, self.scale, self.bounds[q]) is not None:
                raise ValueError(f"the set of state {q} is larger than its bound")
            bad = v.breaks(self.mesh, q, self.successor[q], self.scale, not self.two_sided)
            if bad:
                raise ValueError(f"state {q}: the next state of {bad[0]} is not related")

    def avoids(self, unsafe: Box, start: Box | None = None, timeout: float = 60.0) -> bool:
        """True when it is proven that no run from ``start`` (default: every state of the box)
        meets the box ``unsafe`` before it leaves :math:`X`: no abstract state that is reached
        from a cell that meets ``start`` has a set :math:`R_q` that meets ``unsafe``. False means
        not proven, not that a run meets it. ``start`` must lie in :math:`X`;
        a part of ``unsafe`` outside :math:`X` is not looked at."""
        X = self.mesh.X
        if any(S is not None and S.dim != X.dim for S in (unsafe, start)):
            raise ValueError(f"the start set and the unsafe set need dimension {X.dim}")
        if start is not None and (np.any(start.lo < X.lo) or np.any(start.hi > X.hi)):
            raise ValueError("the start set must lie in the box of the model")
        v = _Verifier(_StepMap(self.system), self.mesh.X, timeout)

        def meets(q, S, scale):
            side = [t >= _val(float(a)) for t, a in zip(v.x, S.lo) if np.isfinite(a)]
            side += [t <= _val(float(a)) for t, a in zip(v.x, S.hi) if np.isfinite(a)]
            return v.find(*v.cell(self.mesh, q, scale, v.x), *side) is not None

        todo = [q for q in range(self.n_states) if start is None or meets(q, start, None)]
        seen = np.zeros(self.n_states, bool)
        while todo:
            q = todo.pop()
            if seen[q]:
                continue
            seen[q] = True
            if meets(q, unsafe, self.scale):
                return False
            todo.append(int(self.successor[q]))
        return True

    def finite_transitions(self) -> DeterministicTransitions:
        """The model on the shared finite contract: one input, one next state. Only when no step
        leaves the box: the model does not show where runs leave it, so an answer such as "every
        state stays in the box" would be false for the system."""
        self._needs_closed_box()
        return DeterministicTransitions(self.successor[:, None])

    def _needs_closed_box(self):
        if not self.two_sided:
            raise ValueError(
                "steps can leave the box, so the model speaks about runs only until they leave it; "
                "take a box that no step leaves, or use run() and avoids()"
            )

    def relation(self) -> Relation:
        """The core relation: an approximate simulation of the system by the model, two-sided
        (a bisimulation) when no step leaves the box. Output match :class:`LocalDistance`, witness
        :class:`ScaledCells`."""
        return Relation(
            "simulation",
            "concrete",
            LocalDistance(points=self.points, bounds=self.bounds),
            Precision(float(self.bounds.max())),
            ScaledCells(self.mesh, self.scale),
            two_sided=self.two_sided,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0152)."""
        return self._guarantee(self.relation())

    def _guarantee(self, relation) -> Guarantee:
        domain = (
            "no step leaves the box (proven)"
            if self.two_sided
            else "the run has not left the box: steps can leave it, and nothing is said about a "
            "run after that"
        )
        return Guarantee(
            RelationHolds(relation),
            assumptions=(
                Assumption("known_map", "the step map is exact, with constants as written in "
                           "decimals", certified=False),
                Assumption("domain", domain, certified=True if self.two_sided else False),
                Assumption("solver", "answers 'no such state' of Z3 are trusted"),
            ),
            sources=(Citation(PAPER, "Defs. 5, 7, 8, Sec. V"),
                     Citation(BOOK, "Def. 9.2, Prop. 9.4")),
            results=("R-0152",),
            note="one error bound per abstract state; the precision is the largest one",
        )  # fmt: skip

    def as_abstraction(self):
        """The record: a :class:`ddma.core.Abstraction` from the system on the box to the model
        (outputs: the points), related by :meth:`relation`. Only when no step leaves the box."""
        self._needs_closed_box()
        from ..core import Abstraction, Method
        from ..core.system.systems import FiniteTransitionSystem, PointOutput

        concrete = replace(self.system, state_space=self.mesh.X, initial=self.mesh.X)
        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=concrete.output_space,
            output_map=PointOutput(self.points), time=concrete.time, name="T_multiresolution",
        )  # fmt: skip
        method = Method("ddma.methods.multiresolution_bisimulation", (Citation(PAPER, "Sec. V"),),
                        {"n_states": self.n_states, "rounds": list(self.rounds)})  # fmt: skip
        rel = self.relation()
        return Abstraction(concrete, abstract, rel, (self._guarantee(rel),), method)

    def describe(self) -> str:
        """One line for a report."""
        kind = "bisimulation" if self.two_sided else "simulation until the box is left"
        return (f"{kind}, {self.n_states} states, bounds {self.bounds.min():.3g} to "
                f"{self.bounds.max():.3g}, meshes tried {list(self.rounds)}")  # fmt: skip


def multiresolution_bisimulation(
    system,
    resolution,
    n_states: int | None = None,
    *,
    X: Box | None = None,
    points=None,
    template: str = "rows",
    refine: str = "voronoi",
    samples: int = 5000,
    seed: int = 0,
    max_refinements: int = 20,
    max_states: int = 20_000,
    max_repairs: int = 50,
    max_passes: int = 300,
    margin: float | None = None,
    timeout: float = 60.0,
) -> MultiresolutionBisimulation:
    """Search a finite model of ``system`` (no inputs, no disturbance) on the box ``X`` (default:
    its state space) whose error near :math:`\\xi` is at most ``resolution`` (a number, or a
    function of rows of points), and prove it (module docstring).

    The first mesh has ``n_states`` clusters (:func:`cluster_points` with ``samples`` states and
    ``seed``) or the given ``points``. ``template``: each side of a cell gets a factor of its own
    (``"rows"``, Remark 3 of the source) or a cell gets one factor (``"cell"``, (17) of the source;
    it needs many more states). ``refine``: cells that fail are cut in two (``"cut"``, as in the
    source), or cut and replaced by the Voronoi cells of the new points (``"voronoi"``).
    ``margin``: how much larger the scales are than the probed points ask (default :math:`10^{-6}`
    for a linear map, 1 % otherwise), ten times more after every ten repairs of a mesh (at most
    :math:`10^5` times more). A mesh is
    cut at most ``max_refinements`` times, up to ``max_states`` cells; Z3 may send back states at
    most ``max_repairs`` times per mesh; ``max_passes``: see :func:`least_scales`; ``timeout`` in
    seconds is per question to Z3.

    Raises :class:`MeshTooCoarse` when no model was found within the limits, and
    :class:`SolverUndecided` when Z3 cannot decide a question."""
    begin = time.perf_counter()
    if refine not in ("voronoi", "cut"):
        raise ValueError("refine must be 'voronoi' or 'cut'")
    f = _StepMap(system)
    X = system.state_space if X is None else X
    if not isinstance(X, Box) or not (np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
        raise ValueError("the method needs a bounded box of states")
    if (n_states is None) == (points is None):
        raise ValueError("give either n_states or points")
    if points is None:
        points = cluster_points(f, X, n_states, resolution=resolution, samples=samples, seed=seed)
    straight = isinstance(system, LinearSystem)
    margin = (1e-6 if straight else 1e-2) if margin is None else float(margin)
    rng = np.random.default_rng(seed)
    f.compare_readings(X.lo + (X.hi - X.lo) * rng.random((20, X.dim)))
    v = _Verifier(f, X, timeout)
    leaves = v.leaves()
    stops = leaves is not None
    mesh, extra, rounds, n_bad = Mesh.voronoi(X, points), np.zeros((0, X.dim)), [], 0
    while True:
        rounds.append(mesh.n_cells)
        asked = _bounds(resolution, mesh.points)
        successor = mesh.index_of(f(mesh.points))
        proven, before = np.zeros(mesh.n_cells, bool), np.full(mesh.first[-1], np.nan)
        for k in range(max_repairs + 1):
            least = least_scales(mesh, f, successor, asked, template=template, straight=straight,
                                 stops=stops, extra=extra, margin=margin * 10.0 ** min(k // 10, 5),
                                 max_passes=max_passes)  # fmt: skip
            if not least.ok:
                break
            scale, bounds = least.scale, least.radius
            changed = np.bincount(mesh._stack[2], scale != before, mesh.n_cells) > 0
            proven &= ~changed & ~changed[successor]
            before, new = scale, []
            for q in np.flatnonzero(~proven):
                bad = v.breaks(mesh, q, successor[q], scale, stops)
                proven[q] = not bad
                new += bad
            if new:
                n_bad += len(new)
                extra = np.vstack([extra, new])
                continue
            for q in range(mesh.n_cells):
                while v.outside_radius(mesh, q, scale, bounds[q]) is not None:
                    bounds[q] *= 1 + 1e-6
            if np.any(bounds > asked):
                raise MeshTooCoarse("a bound is exceeded by rounding", mesh)
            return MultiresolutionBisimulation(
                system, mesh, successor, scale, bounds, asked, leaves, tuple(rounds), n_bad,
                time.perf_counter() - begin,
            )  # fmt: skip
        else:
            raise MeshTooCoarse(
                f"Z3 still finds states after {max_repairs} repairs; take a larger margin", mesh
            )
        large = [q for q in least.failed if _radius(mesh, q) > asked[q]]
        cut = _with_ancestors(np.setdiff1d(least.failed, large), successor)
        cut = np.union1d(cut, large).astype(np.int64)
        if len(rounds) > max_refinements or mesh.n_cells + len(cut) > max_states:
            raise MeshTooCoarse(
                f"no model found: {mesh.n_cells} cells after {len(rounds) - 1} refinements",
                mesh,
                least.failed,
            )
        try:
            mesh, _ = mesh.split(cut)
        except ValueError as e:
            raise MeshTooCoarse(f"no model found: {e}", mesh, least.failed) from e
        if refine == "voronoi":
            mesh = Mesh.voronoi(X, mesh.points)


def _radius(mesh, q) -> float:
    return float(np.max(np.linalg.norm(mesh.vertices(q) - mesh.points[q], axis=1)))


def _with_ancestors(states, successor) -> np.ndarray:
    """``states`` and every state from which one of them is reached."""
    hit = np.zeros(len(successor), bool)
    hit[states] = True
    while True:
        new = hit | hit[successor]
        if np.array_equal(new, hit):
            return np.flatnonzero(hit)
        hit = new
