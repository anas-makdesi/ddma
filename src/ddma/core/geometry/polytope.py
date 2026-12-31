"""Polytopes, the third instance of the core set protocol (roadmap M3.1b).

A (convex) polyhedron in H-representation is

.. math:: \\{x \\in \\mathbb{R}^n : \\mathsf{H} x \\le \\mathsf{k},\\;
          \\mathsf{H}_{=} x = \\mathsf{k}_{=}\\},

the intersection of finitely many closed half-spaces and hyperplanes; a bounded one is a
polytope, and is also the convex hull of its vertices :math:`V(X)` (V-representation)
([belta2017formal], App. A.1, Def. A.5 and eqs. (A.1)-(A.3); the source writes
:math:`H, K` and asks for full dimension, ddma allows lower-dimensional sets through the
equality rows and unbounded ones through missing rows). The sans-serif
:math:`\\mathsf{H}, \\mathsf{k}` keep apart the output map :math:`H` and the number of data
points :math:`K` of the notation table.

What wave 5 needs (checked against the sources, see the docs page *Polytopes in the core*):
piecewise-affine abstractions (Yordanov et al. 2012, as in [belta2017formal], Ch. 7-9) use
affine images and pre-images, Minkowski sums, intersections, emptiness and inclusion tests,
set differences (as unions of polytopes) and the Chebyshev ball; control to facets
(Kloetzer and Belta 2008) uses vertices and facets; Tabuada and Pappas 2006 use semi-linear
sets, which can be unbounded. All of these are here, with the cells of a hyperplane
arrangement inside a polytope (:func:`arrangement_cells`) and triangulations on a polytope's
own vertices (:meth:`Polytope.triangulation`), both added for Kloetzer and Belta 2008. Open
(strict) inequalities, rays of unbounded sets, and Fourier-Motzkin projection of unbounded
sets are not. Constrained and matrix zonotopes (Alanwar et al. 2023) live next to this
class (:mod:`ddma.core.geometry.constrained_zonotope`, :mod:`ddma.core.geometry.matrix_zonotope`)
and convert to it exactly.

Numerics: floating point, linear programs by SciPy's HiGHS and vertex/facet enumeration by
Qhull (SciPy, the optional ``lp`` extra). Every method says which way its rounding can err;
the tests check exact cases and compare with linear programs. The answers that guarantees rest
on (:meth:`Polytope.box_hull`, :meth:`Polytope.support`, "empty" and "does not meet the box")
are checked in exact arithmetic (:mod:`ddma.core.geometry._lp_bounds`).
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from math import factorial

import numpy as np

from ._lp_bounds import _up, largest_on_points, proven_empty, upper_bounds
from .sets import Box, Euclidean, Sampleable, SupportFunction
from .zonotope import MeetsBoxes

__all__ = ["Polytope", "as_polytope", "arrangement_cells"]

#: relative tolerance of the geometric tests (scaled by the size of the data)
TOL = 1e-9
#: most generators a zonotope may have to be turned into a polytope (2**p vertex candidates)
MAX_ZONOTOPE_GENERATORS = 16
#: a coordinate in which a set is narrower than this times its largest coordinate is flat: computed
#: points carry rounding errors of that kind
FLAT = 1e-11
#: the same for a direction that is not along an axis, measured by the widths of the coordinates
FLAT_DIRECTION = 1e-10
#: widths that differ from each other or from the largest coordinate by more than this are scaled
UNEVEN = 1e4


def _scipy():
    try:
        import scipy.optimize
        import scipy.spatial
    except ImportError as err:  # pragma: no cover - scipy is in the dev extras
        raise ImportError(
            "polytope operations need SciPy (linear programs, Qhull): pip install ddma[lp]"
        ) from err
    return scipy


def _lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None):
    """Minimize ``c @ x``; returns (status, x, value). Status 0 optimal, 2 infeasible,
    3 unbounded (SciPy's codes)."""
    sp = _scipy()
    n = len(c)
    kw = {}
    if A_ub is not None and len(A_ub):
        kw["A_ub"], kw["b_ub"] = A_ub, b_ub
    if A_eq is not None and len(A_eq):
        kw["A_eq"], kw["b_eq"] = A_eq, b_eq
    res = sp.optimize.linprog(c, bounds=[(None, None)] * n, method="highs", **kw)
    if res.status == 0:
        return 0, res.x, float(res.fun)
    if res.status in (2, 3):
        return res.status, None, None
    # HiGHS may answer "unbounded or infeasible" (status 4 with that message); only then
    # decide feasibility with a zero objective. Iteration limits and numerical trouble raise:
    # reading them as "unbounded" would make bounded sets look unbounded.
    msg = str(getattr(res, "message", "")).lower()
    if res.status == 4 and "unbounded or infeasible" in msg and np.any(c):
        st, _, _ = _lp(np.zeros(n), A_ub, b_ub, A_eq, b_eq)
        return (3, None, None) if st == 0 else (2, None, None)
    raise RuntimeError(f"linear program failed: {res.message}")  # pragma: no cover


def _no_point(H, k, H_eq, k_eq) -> bool:
    """Whether the rows have no point: the solver finds none, and there is a proof."""
    try:
        st, _, _ = _lp(np.zeros(H.shape[1]), H, k, H_eq, k_eq)
    except RuntimeError:  # the solver failed: only the proof counts
        st = 2
    return st == 2 and proven_empty(H, k, H_eq, k_eq)


def _largest(d, H, k, H_eq, k_eq):
    """The solver's ``(status, value)`` of the largest ``d @ x``; status ``None`` when it
    fails."""
    try:
        st, _, val = _lp(-np.asarray(d, float), H, k, H_eq, k_eq)
    except RuntimeError:
        return None, None
    return st, (None if val is None else -val)


def _nullspace(E, n, tol=1e-10):
    """Orthonormal basis (n, d) of the null space of ``E`` (rows)."""
    if E.shape[0] == 0:
        return np.eye(n)
    _, s, Vt = np.linalg.svd(E)
    rank = int(np.sum(s > tol * max(1.0, s.max(initial=0.0))))
    return Vt[rank:].T.copy()


def _widths(size, far, always=False):
    """Per coordinate the number to divide by before Qhull or the solver sees the data, or ``None``
    when they can take it as it is (never with ``always``). ``size``: the widths of a set, ``far``:
    its largest coordinate.
    Coordinates that are flat (``FLAT``) are not enlarged: they get a width next to which the
    rounding of ``far`` stays below 1e-10."""
    wide = size > FLAT * far
    if not always and (not wide.any() or size[wide].min() * UNEVEN >= far):
        return None
    return np.where(wide, size, max(size.max(), 1e-5 * far))


def _hull_rep(V):
    """``(H, k, H_eq, k_eq, vertices)`` of the convex hull of the rows of ``V`` (m, n), m >= 1.
    Lower-dimensional hulls get equality rows for their affine hull; the hull inside it comes
    from Qhull (or an interval in one dimension).

    When the widths of the coordinates differ from each other or from the largest coordinate by
    more than ``UNEVEN``, the points are divided by their width in each coordinate first. An
    invertible affine map keeps which points are vertices and which of them lie on a common facet
    [elementary], and Qhull, whose tolerances are relative to the largest coordinate, would drop
    vertices of a long thin set. The right side of each row is then the largest value over the
    points, so every point given satisfies the rows up to the rounding of one scalar product.

    A direction in which the (divided) points spread by less than ``FLAT_DIRECTION`` times their
    largest coordinate counts as flat, more if the points are far from the origin: a computed
    coordinate is taken to be known up to 1e-13 of itself. So a set that is thin in a slanted
    direction is flat below 1e-10 of its length, one that is thin along an axis below ``FLAT``."""
    V = np.asarray(V, float)
    far = np.abs(V).max(axis=0, initial=0.0)
    lo, size = V.min(axis=0), np.ptp(V, axis=0)
    w = _widths(size, float(far.max(initial=0.0)))
    if w is None:
        return _hull_rows(V, FLAT_DIRECTION)
    Z = (V - lo) / w
    noise = max(1e-13 * float((far / w).max()), 1e-15 * float(far.max() / w.min()))
    H, _, H_eq, _, corners = _hull_rows(Z, max(FLAT_DIRECTION, noise), numbers=True)

    def unit(M):
        M = M / w
        return M / np.linalg.norm(M, axis=1, keepdims=True)

    H = unit(H)
    k = (H @ V.T).max(axis=1)
    if len(H_eq):  # the division can make the normals nearly parallel
        H_eq = np.linalg.qr(unit(H_eq).T)[0].T
    return H, k, H_eq, H_eq @ lo + H_eq @ (V - lo).mean(axis=0), V[corners]


def _hull_rows(V, flat, numbers=False):
    """:func:`_hull_rep` for points of one size; ``flat``: the relative thickness below which a
    direction is flat; ``numbers``: give the numbers of the vertices instead of the points.

    Where the spreads along the principal directions differ by more than ``UNEVEN``, Qhull gets
    the points divided by them.

    Qhull repeats a facet it cut into simplices. Of the rows (h, k), with ``h`` of unit length,
    that agree to 10 digits, ``k`` measured by the largest coordinate ``s`` of ``V``, one is
    kept: a point x of the kept rows violates a dropped one by at most
    ``1e-10 * (|x|_1 + s)`` [elementary]. This bounds each row, not the distance to the hull:
    the tip of a needle can move by more. On divided points the rows are compared there, where
    no set is a needle, and up to 1e-9 or the rounding of the points, which the division enlarges:
    a corner cut off by less than that is not cut off in the rows. All points still satisfy them.

    There is no absolute smallest size: points that should all be 0 and differ by rounding give a
    tiny full-dimensional set."""
    m, n = V.shape
    c = V.mean(axis=0)
    W = V - c
    scale = float(np.abs(V).max(initial=0.0))
    _, s, Vt = np.linalg.svd(W, full_matrices=True) if m > 0 else (None, np.zeros(0), np.eye(n))
    r = int(np.sum(s > flat * scale * np.sqrt(m)))
    U = Vt[:r].T  # (n, r) directions of the affine hull
    N = Vt[r:].T  # (n, n - r) normals of the affine hull
    H_eq, k_eq = N.T.copy(), N.T @ c
    if r == 0:
        at = np.array([0])
        return np.zeros((0, n)), np.zeros(0), H_eq, k_eq, at if numbers else V[:1].copy()
    T = W @ U
    if r == 1:
        t = T[:, 0]
        H = np.vstack([U.T, -U.T])
        k = np.array([t.max() + U[:, 0] @ c, -t.min() - U[:, 0] @ c])
        # keep points of V as the ends: they lie on the affine hull exactly as given
        at = np.array([int(np.argmin(t)), int(np.argmax(t))])
        return H, k, H_eq, k_eq, at if numbers else V[at]
    sp = _scipy()
    uneven = s[0] > UNEVEN * s[r - 1]
    hull = sp.spatial.ConvexHull(T / s[:r] if uneven else T)
    a, d = hull.equations[:, :-1], hull.equations[:, -1]  # a t + d <= 0 inside
    if uneven:
        H = (a / s[:r]) @ U.T
        H /= np.linalg.norm(H, axis=1, keepdims=True)
        k = (H @ V.T).max(axis=1)
        keep = _distinct(hull.equations, max(1e-9, 2e-15 * scale / s[r - 1]))
    else:
        H = a @ U.T
        H[np.abs(H) < 1e-15] = 0.0  # round-off of the change of coordinates
        k = -d + H @ c
        # only k grows with the set: dividing the directions too would make all of them equal
        Hk = np.round(np.hstack([H, k[:, None] / scale]), 10)
        _, keep = np.unique(Hk, axis=0, return_index=True)
        keep = np.sort(keep)
    at = np.sort(hull.vertices)
    return H[keep], k[keep], H_eq, k_eq, at if numbers else V[at]


def _distinct(rows, tol) -> np.ndarray:
    """The numbers of ``rows`` that differ by more than ``tol`` from every one kept before."""
    keep = []
    for i, row in enumerate(rows):
        if not keep or np.abs(rows[keep] - row).max(axis=1).min() > tol:
            keep.append(i)
    return np.array(keep, int)


def _principal(V):
    """``(Z, S, det)``: the points ``V`` (rows) with ``Z = (V - mean) S^T``, ``S`` invertible, of
    size near 1 in every direction, and ``|det S^-1|``, when their spreads differ a lot; else
    ``(V, None, 1.0)``. For Qhull and absolute tolerances, on full-dimensional sets."""
    size, far = np.ptp(V, axis=0), float(np.abs(V).max())
    if size.min() <= 0:
        return V, None, 1.0
    W = (V - V.mean(axis=0)) / size
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    if min(size.min(), s[-1] * size.min()) * UNEVEN >= max(1.0, far) or s[-1] <= 0:
        return V, None, 1.0
    return W @ Vt.T / s, (Vt / s[:, None]) / size, float(np.prod(s) * np.prod(size))


class Polytope:
    """A convex polyhedron :math:`\\{x : \\mathsf{H} x \\le \\mathsf{k}, \\mathsf{H}_{=} x =
    \\mathsf{k}_{=}\\}` in :math:`\\mathbb{R}^n` ([belta2017formal], App. A.1).

    - ``H`` (m, n), ``k`` (m,): inequality rows; ``m = 0`` is allowed (pass ``H`` with shape
      (0, n), or use :meth:`full`);
    - ``H_eq`` (p, n), ``k_eq`` (p,): optional equality rows, for lower-dimensional sets.

    The set may be unbounded (a polyhedron); methods that need a bounded set (vertices,
    Minkowski sums, images under singular maps, sampling, volume) raise ``ValueError`` then.
    Build from vertices with :meth:`from_vertices` (V-representation), or exactly from a
    :class:`~ddma.core.Box` or a :class:`~ddma.core.Zonotope`. The vertices are computed on
    first use and cached; the rows given are kept as they are (:meth:`minimal` removes
    redundant ones).

    Capabilities: :class:`~ddma.core.Euclidean`, :class:`~ddma.core.SupportFunction`,
    :class:`~ddma.core.MeetsBoxes`; :class:`~ddma.core.BoxBounded` when non-empty;
    :class:`~ddma.core.Sampleable` when non-empty and bounded.

    >>> P = Polytope.from_vertices([[0, 0], [1, 0], [0, 1]])
    >>> bool(P.contains([0.25, 0.25])), bool(P.contains([1, 1]))
    (True, False)
    >>> P.box_hull()
    Box(lo=[0.0, 0.0], hi=[1.0, 1.0])
    """

    def __init__(self, H, k, H_eq=None, k_eq=None):
        H = np.asarray(H, float)
        k = np.atleast_1d(np.asarray(k, float)).reshape(-1)
        if H.ndim == 1:
            H = H.reshape(1, -1) if k.size == 1 else H.reshape(-1, 1)
        if H.ndim != 2 or H.shape[0] != k.size:
            raise ValueError(f"H must be (m, n) with m = len(k) = {k.size}, got {H.shape}")
        n = H.shape[1]
        if H_eq is None:
            H_eq, k_eq = np.zeros((0, n)), np.zeros(0)
        H_eq = np.asarray(H_eq, float)
        k_eq = np.atleast_1d(np.asarray(k_eq, float)).reshape(-1)
        if H_eq.ndim == 1:
            H_eq = H_eq.reshape(1, -1) if k_eq.size == 1 else H_eq.reshape(-1, n)
        if H_eq.ndim != 2 or H_eq.shape != (k_eq.size, n):
            raise ValueError(f"H_eq must be (p, {n}) with p = len(k_eq), got {H_eq.shape}")
        if n == 0:
            raise ValueError("a polytope needs dimension n >= 1")
        for a in (H, k, H_eq, k_eq):
            if not np.all(np.isfinite(a)):
                raise ValueError("polytope data must be finite (drop a row for no bound)")
        self.H, self.k, self.H_eq, self.k_eq = H.copy(), k.copy(), H_eq.copy(), k_eq.copy()
        for a in (self.H, self.k, self.H_eq, self.k_eq):
            a.setflags(write=False)
        self._vertices = None
        self._points = None  # the points given to from_vertices
        self._hull = None
        self._empty = None
        self._bounded = None

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_vertices(cls, V) -> Polytope:
        """The convex hull of the rows of ``V`` (m, n), m >= 1 ([belta2017formal], Def. A.3
        and eq. (A.1)). Facets come from Qhull; a hull of lower dimension gets equality rows
        for its affine hull. The vertices (the points not in the hull of the others) are
        cached."""
        V = np.atleast_2d(np.asarray(V, float))
        if V.shape[0] == 0 or V.shape[1] == 0:
            raise ValueError("from_vertices needs at least one point of dimension >= 1")
        if not np.all(np.isfinite(V)):
            raise ValueError("vertices must be finite")
        H, k, H_eq, k_eq, verts = _hull_rep(V)
        P = cls(H, k, H_eq, k_eq)
        P._vertices = verts.copy()
        P._vertices.setflags(write=False)
        P._points = V.copy()
        P._empty, P._bounded = False, True
        return P

    @classmethod
    def from_box(cls, box) -> Polytope:
        """The box ``[lo, hi]`` as rows :math:`\\pm e_j^\\top x \\le \\dots`; infinite
        bounds give no row (exact)."""
        lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
        n = lo.size
        eye = np.eye(n)
        up, dn = np.isfinite(hi), np.isfinite(lo)
        H = np.vstack([eye[up], -eye[dn]])
        k = np.concatenate([hi[up], -lo[dn]])
        return cls(H.reshape(-1, n), k)

    @classmethod
    def from_zonotope(cls, Z) -> Polytope:
        """The zonotope :math:`\\{c + G a : a \\in [-1, 1]^p\\}` as the hull of the
        :math:`2^p` points :math:`c + G s`, :math:`s \\in \\{-1, 1\\}^p`: the image of the
        cube under an affine map is the hull of the images of its vertices
        ([belta2017formal], eq. (A.4)). Exact; ``p`` is limited to
        ``MAX_ZONOTOPE_GENERATORS`` (reduce the order first)."""
        c, G = np.asarray(Z.center, float), np.asarray(Z.generators, float)
        p = G.shape[1]
        if p > MAX_ZONOTOPE_GENERATORS:
            raise ValueError(
                f"zonotope has {p} generators; at most {MAX_ZONOTOPE_GENERATORS} are converted"
            )
        if p == 0:
            return cls.from_vertices(c[None, :])
        S = np.array(list(itertools.product((-1.0, 1.0), repeat=p)))
        return cls.from_vertices(c + S @ G.T)

    @classmethod
    def full(cls, n: int) -> Polytope:
        """The whole space :math:`\\mathbb{R}^n` (no rows)."""
        return cls(np.zeros((0, int(n))), np.zeros(0))

    @classmethod
    def empty(cls, n: int) -> Polytope:
        """The empty set of :math:`\\mathbb{R}^n` (the row :math:`0 \\le -1`)."""
        P = cls(np.zeros((1, int(n))), [-1.0])
        P._empty = True
        return P

    # ------------------------------------------------------------------ basic members
    @property
    def dim(self) -> int:
        """Dimension n of the ambient space."""
        return int(self.H.shape[1])

    @property
    def n_rows(self) -> int:
        """Number of inequality rows."""
        return int(self.H.shape[0])

    def _scale(self) -> float:
        return max(
            1.0, float(np.abs(self.k).max(initial=0.0)), float(np.abs(self.k_eq).max(initial=0.0))
        )

    def _row_tolerance(self, k, H, reach) -> np.ndarray:
        """What counts as rounding, per row ``(h, k)``: 1e-9 of the largest right side of the
        set. If that is large (above ``UNEVEN``) it would swallow the short sides of a set, so
        then each row has its own: 1e-9 of :math:`\\max(1, |k|, |h|^\\top |x|)` as in
        :meth:`contains`, with ``reach()`` the largest :math:`|x_j|` per coordinate (infinite
        ones do not count)."""
        scale = self._scale()
        if scale <= UNEVEN:
            return np.full(len(k), scale)
        far = np.asarray(reach(), float)
        far = np.where(np.isfinite(far), far, 0.0)
        return np.minimum(scale, np.maximum(np.maximum(1.0, np.abs(k)), np.abs(H) @ far))

    def _reach(self) -> np.ndarray:
        """The largest :math:`|x_j|` per coordinate, from :meth:`box_hull`."""
        b = self.box_hull()
        return np.maximum(np.abs(b.lo), np.abs(b.hi))

    def _lp_rows(self):
        return self.H, self.k, self.H_eq, self.k_eq

    def capabilities(self):
        """The capabilities this set offers (see :func:`ddma.core.has`)."""
        from .sets import BoxBounded

        caps = [Euclidean, SupportFunction, MeetsBoxes]
        if not self.is_empty():
            caps.append(BoxBounded)
            if self.is_bounded():
                caps.append(Sampleable)
        return tuple(caps)

    def contains(self, x, tol: float = TOL):
        """Membership of points (one boolean per row; a single point gives one boolean).

        Row :math:`i` counts as satisfied when :math:`h_i^\\top x \\le k_i + \\epsilon_i`
        with :math:`\\epsilon_i = \\mathrm{tol} \\cdot \\max(1, |k_i|, |h_i|^\\top |x|)`, so
        rounding errs towards True. ``tol=0`` gives the plain test; a negative ``tol`` errs
        towards False: inequality rows must then hold with a margin, and an equality row
        only holds when its residual is exactly 0."""
        a = np.asarray(x, float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        if self._empty:
            ok = np.zeros(a.shape[0], bool)
            return bool(ok[0]) if single else ok
        absa = np.abs(a)
        eps = tol * np.maximum(np.maximum(1.0, np.abs(self.k)), absa @ np.abs(self.H).T)
        ok = np.all(a @ self.H.T <= self.k + eps, axis=1)
        if self.H_eq.shape[0]:
            eps_eq = tol * np.maximum(
                np.maximum(1.0, np.abs(self.k_eq)), absa @ np.abs(self.H_eq).T
            )
            ok &= np.all(np.abs(a @ self.H_eq.T - self.k_eq) <= np.maximum(eps_eq, 0.0), axis=1)
        return bool(ok[0]) if single else ok

    def is_empty(self) -> bool:
        """Whether the set, with the numbers as stored, has no point; cached. "Empty" only
        with a proof checked in exact arithmetic (:mod:`ddma.core.geometry._lp_bounds`): a linear
        program that finds no point is not enough, since the solver takes tiny coefficients for
        zero. A set that is empty by less than the solver's tolerance (about 1e-7) can count as not
        empty."""
        if self._empty is None:
            self._empty = _no_point(*self._lp_rows())
        return self._empty

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = \\sup_{x} d^\\top x` for each row of ``D``
        (capability :class:`~ddma.core.SupportFunction`); ``+inf`` where unbounded, ``-inf``
        for every direction of the empty set. Never below :math:`d^\\top x` for a point of the
        set, whatever the size of the coefficients, and above the largest one by no more than
        the solver's accuracy: linear programs propose the bound, exact arithmetic evaluates
        it, as in :meth:`box_hull`."""
        D = np.atleast_2d(np.asarray(D, float))
        if D.shape[1] != self.dim:
            raise ValueError(f"directions must have {self.dim} coordinates")
        if self.is_empty():
            return np.full(D.shape[0], -np.inf)
        return self._upper_bounds(D)

    def box_hull(self) -> Box:
        """The smallest box containing the set, up to the solver's accuracy; infinite where
        the set is unbounded. Raises ``ValueError`` for the empty set, by the answer of
        :meth:`is_empty`. Cached.

        Every side is a bound that holds for every point of the set as stored, with
        coefficients of any size: 2n linear programs propose it and it is evaluated in exact
        arithmetic (:mod:`ddma.core.geometry._lp_bounds`), so an inaccurate solver can only make the
        box larger, or infinite. For a set built with :meth:`from_vertices` it is the
        smallest box around the points given; copies and images of the set keep the points,
        :meth:`to_dict` keeps the rows only."""
        if self._hull is None:
            if self.is_empty():
                raise ValueError("the empty set has no box hull")
            if self._points is not None:
                self._hull = Box(self._points.min(axis=0) + 0.0, self._points.max(axis=0) + 0.0)
            else:
                eye = np.eye(self.dim)
                up = self._upper_bounds(np.vstack([eye, -eye]))
                lo, hi = -up[self.dim :] + 0.0, up[: self.dim] + 0.0
                # a set that is empty by less than the solver's tolerance can have lo > hi
                self._hull = Box(np.minimum(lo, hi), np.maximum(lo, hi))
        return self._hull

    def _upper_bounds(self, D, rounded=False) -> np.ndarray:
        """Per row ``d`` of ``D`` a number that :math:`d^\\top x` never exceeds on the
        (non-empty) set (:mod:`ddma.core.geometry._lp_bounds`): :meth:`support` without its checks.
        ``rounded``: see :func:`ddma.core.geometry._lp_bounds.upper_bounds`; for tests
        with a tolerance only."""
        D = np.atleast_2d(np.asarray(D, float))
        if self._points is None:
            return upper_bounds(D, *self._lp_rows(), rounded=rounded)
        return largest_on_points(D, self._points)

    def is_bounded(self) -> bool:
        """Whether the set is bounded (the empty set is). Cached."""
        if self._bounded is None:
            if self.is_empty():
                self._bounded = True
            else:
                b = self.box_hull()
                self._bounded = bool(np.all(np.isfinite(b.lo)) and np.all(np.isfinite(b.hi)))
        return self._bounded

    def _need_bounded(self, what: str):
        if not self.is_bounded():
            raise ValueError(f"{what} needs a bounded polytope (this polyhedron is unbounded)")

    # ------------------------------------------------------------------ representations
    def _affine_hull(self):
        """(x0, N, Hr, kr): the set is ``{x0 + N z : Hr z <= kr}`` with the reduced set
        full-dimensional in z (implicit equalities found by linear programs). None when
        empty."""
        if self.is_empty():
            return None
        n = self.dim
        H, k = self.H, self.k
        E, f = self.H_eq, self.k_eq
        tol = 1e-9 * self._scale()
        implicit = np.zeros(H.shape[0], bool)
        while True:
            Eall = np.vstack([E, H[implicit]])
            fall = np.concatenate([f, k[implicit]])
            x0 = np.linalg.lstsq(Eall, fall, rcond=None)[0] if Eall.shape[0] else np.zeros(n)
            N = _nullspace(Eall, n)
            rest = ~implicit
            Hr, kr = H[rest] @ N, k[rest] - H[rest] @ x0
            live = np.linalg.norm(Hr, axis=1) > 1e-12 * max(1.0, float(np.abs(Hr).max(initial=0.0)))
            Hr, kr = Hr[live], kr[live]  # rows constant on the affine hull hold there
            if N.shape[1] == 0:
                return x0, N, Hr, kr
            # Chebyshev ball of the reduced set
            norms = np.linalg.norm(Hr, axis=1)
            c = np.zeros(N.shape[1] + 1)
            c[-1] = -1.0
            A = np.hstack([Hr, norms[:, None]])
            st, sol, _ = _lp(c, A, kr) if A.shape[0] else (3, None, None)
            if st == 3 or (st == 0 and sol[-1] > tol):
                return x0, N, Hr, kr
            # radius zero: some inequality rows hold with equality on the whole set. One
            # pass over the remaining rows with the constraints of this pass fixed (the set
            # itself: remaining rows as inequalities, known equalities as equalities)
            found = np.zeros_like(implicit)
            for i in np.flatnonzero(rest):
                st, _, val = _lp(H[i], H[rest], k[rest], Eall, fall)
                if st == 0 and k[i] - val <= tol:  # min of h_i x over the set is k_i
                    found[i] = True
            if not found.any():
                U = self._unit_rows()
                if U is not None:  # the solver takes small coefficients for zero
                    return U._affine_hull()
                raise RuntimeError(
                    "could not find the affine hull of this polytope (numerically degenerate)"
                )
            implicit |= found

    def _unit_rows(self) -> Polytope | None:
        """The same set with rows of unit length (up to rounding), for the solver; ``None``
        when they have it."""
        out, change = [], False
        for M, v in ((self.H, self.k), (self.H_eq, self.k_eq)):
            r = np.linalg.norm(M, axis=1)
            r[r == 0] = 1.0
            change = change or bool(np.any(np.abs(r - 1.0) > 1e-9))
            out += [M / r[:, None], v / r]
        if not change:
            return None
        U = Polytope(*out)
        U._empty = self._empty
        return U

    def vertices(self) -> np.ndarray:
        """The vertices :math:`V(X)` (one per row), so that the set is their convex hull
        ([belta2017formal], eq. (A.1)); an empty array (0, n) for the empty set. Computed
        once with Qhull's half-space intersection inside the affine hull and cached. Raises
        ``ValueError`` for an unbounded set.

        A set given by rows is computed on scaled coordinates, so a side along an axis may be up
        to 1e11 times shorter than the longest one. A set that is thin in a slanted direction is
        computed on coordinates stretched along it. Below about 1e-10 times its length it counts
        as flat, as for points (:meth:`from_vertices`), and with equality rows below 1e-9."""
        if self._vertices is not None:
            return self._vertices
        if self.is_empty():
            self._vertices = np.zeros((0, self.dim))
            self._vertices.setflags(write=False)
            return self._vertices
        self._need_bounded("vertices()")
        even = self._even()
        Q, c, w = (self, 0.0, 1.0) if even is None else even
        try:
            X = c + w * Q._corners()
        except (RuntimeError, np.linalg.LinAlgError):
            # numerically degenerate: the rows as they are may still do
            if even is None:
                raise
            X = self._corners()
        self._vertices = X.copy()
        self._vertices.setflags(write=False)
        return self._vertices

    def _even(self):
        """``(Q, c, w)`` with the set equal to :math:`\\{c + w z : z \\in Q\\}` up to the
        rounding below, :math:`Q` inside the cube :math:`[-1, 1]^n` and with rows of length near 1;
        ``None`` when the data are of one size already. The set must be non-empty and bounded.

        The linear programs and Qhull have absolute tolerances: next to a side of length 1e9 a
        side of length 1 looks flat, and rows of length 1e-9 look like zero rows. The proven box
        of the set (:meth:`box_hull`) gives ``c`` and the widths ``w`` (powers of two). A coordinate
        narrower than ``FLAT`` times the largest one is rounding and is not enlarged: two rows
        that should be equal and differ in the last digit would become contradictory.
        A row that holds on a cube of twice that size is dropped. The right sides are computed in
        exact arithmetic; those of inequality rows are rounded upwards, so they lose no point,
        those of equality rows to the nearest number."""
        b = self.box_hull()
        size = b.hi - b.lo
        far = float(max(np.abs(b.lo).max(), np.abs(b.hi).max()))
        some = size[size > FLAT * far]
        if not some.size:
            return None  # a point, up to rounding
        norms = np.r_[np.linalg.norm(self.H, axis=1), np.linalg.norm(self.H_eq, axis=1)]
        norms = norms[norms > 0]
        if (
            some.min() * UNEVEN >= max(self._scale(), far)
            and norms.min(initial=1.0) * UNEVEN >= 1.0
            and norms.max(initial=1.0) <= UNEVEN
        ):
            return None
        w = np.exp2(np.ceil(np.log2(_widths(size, far, always=True)) - 1))
        c = b.lo + 0.5 * size
        exact_c = [Fraction(float(v)) for v in c]

        def rows(M, v, round_):
            A = M * w
            big = np.abs(A).max(axis=1, initial=0.0)
            unit = np.exp2(-np.round(np.log2(np.where(big > 0, big, 1.0))))
            q = [
                (Fraction(float(vi)) - sum(Fraction(float(h)) * x for h, x in zip(row, exact_c)))
                * Fraction(float(t))
                for row, vi, t in zip(M, v, unit)
            ]
            return A * unit[:, None], np.array([round_(x) for x in q], float)

        H, k = rows(self.H, self.k, _up)
        # rows that hold on the cube of twice the size are not needed: the others bound the
        # set there, and a convex set cannot continue beyond a cube around it that it never meets
        cut = 2 * np.abs(H).sum(axis=1) > k
        H_eq, k_eq = rows(self.H_eq, self.k_eq, float)
        Q = Polytope(H[cut], k[cut], H_eq, k_eq)
        Q._empty, Q._bounded = False, True
        return Q, c, w

    def _stretched(self):
        """``(Q, c, S)`` with the set equal to :math:`\\{c + S z : z \\in Q\\}` up to rounding
        and :math:`Q` thick in every direction, for a non-empty bounded set without equality rows
        that is thin across some of its rows; ``None`` when it is flat (thinner than
        ``FLAT_DIRECTION`` times its size).

        The set is stretched along the row across which it is thinnest, again and again, until no
        row is left across which it is thin. The widths are proven bounds. The rows of ``Q`` are
        computed from the first ones in exact arithmetic and rounded once: the entries of a thin
        row nearly cancel along the set."""
        n = self.dim
        b = self.box_hull()
        size = float((b.hi - b.lo).max())
        if size <= 0:
            return None
        some = np.abs(self.H).max(axis=1) > 0
        H0 = [[Fraction(float(v)) for v in row] for row in self.H[some]]
        k0 = [Fraction(float(v)) for v in self.k[some]]
        c, S, Q = b.lo + (b.hi - b.lo) / 2, size * np.eye(n), None
        for _ in range(4 * n + 1):
            exact_c, columns = [Fraction(float(v)) for v in c], [
                [Fraction(float(v)) for v in col] for col in S.T
            ]  # fmt: skip
            A, r = [], []
            for h, k in zip(H0, k0):
                a = [sum(x * y for x, y in zip(h, col)) for col in columns]
                unit = max(abs(x) for x in a)
                if unit > 0:  # a row that is constant on the coordinates holds
                    A.append([float(x / unit) for x in a])
                    r.append(float((k - sum(x * y for x, y in zip(h, exact_c))) / unit))
            A, r = np.array(A), np.array(r)
            length = np.linalg.norm(A, axis=1)
            D = A / length[:, None]
            Q = Polytope(D, r / length)
            Q._empty, Q._bounded = False, True
            up = Q._upper_bounds(np.vstack([D, -D]))
            hi, lo = up[: len(D)], -up[len(D) :]
            i = int(np.argmin(hi - lo))
            width = float(hi[i] - lo[i])
            # across the same row in the first coordinates
            if width <= FLAT_DIRECTION * size * np.linalg.norm(np.linalg.solve(S.T, D[i])):
                return None
            if width >= 1.0 / UNEVEN:
                return Q, c, S
            d = D[i]
            c = c + S @ (d * (hi[i] + lo[i]) / 2)
            S = S + np.outer(S @ d, d) * (width - 1.0)
        return None

    def _corners(self, stretch=True) -> np.ndarray:
        """:meth:`vertices` of a non-empty bounded set, computed from its rows as they are, or
        with ``stretch`` from stretched ones where the set looks flat (:meth:`_stretched`)."""
        try:
            hull = self._affine_hull()
        except (RuntimeError, np.linalg.LinAlgError):
            hull = None
        looks_flat = hull is None or hull[1].shape[1] < self.dim
        if stretch and looks_flat and not self.H_eq.shape[0]:
            thick = self._stretched()
            if thick is not None:
                Q, c, S = thick
                return c + Q._corners(stretch=False) @ S.T
        x0, N, Hr, kr = self._affine_hull() if hull is None else hull
        d = N.shape[1]
        if d == 0:
            Z = np.zeros((1, 0))
        elif d == 1:
            lo, hi = -np.inf, np.inf
            for h, kk in zip(Hr[:, 0], kr):
                if h > 0:
                    hi = min(hi, kk / h)
                elif h < 0:
                    lo = max(lo, kk / h)
            Z = np.array([[lo], [hi]]) if hi > lo else np.array([[lo]])
        else:
            sp = _scipy()
            norms = np.linalg.norm(Hr, axis=1)
            c = np.zeros(d + 1)
            c[-1] = -1.0
            _, sol, _ = _lp(c, np.hstack([Hr, norms[:, None]]), kr)
            if sol is None:
                raise RuntimeError("the linear program for a point inside this polytope failed")
            hs = sp.spatial.HalfspaceIntersection(np.hstack([Hr, -kr[:, None]]), sol[:-1])
            Z = hs.intersections
        X = x0 + Z @ N.T
        # keep extreme points only (Qhull repeats degenerate vertices)
        return _hull_rep(X)[4] if X.shape[0] > 1 else X

    def minimal(self) -> Polytope:
        """The same set with redundant inequality rows removed (one linear program per row:
        a row is dropped when the other rows already keep :math:`h_i^\\top x \\le k_i`, up to
        the tolerance; at the end the rows kept must prove that of every row dropped) and
        independent equality rows; rows are scaled to unit length."""
        if self.is_empty():
            return Polytope.empty(self.dim)
        n = self.dim
        E, f = self.H_eq, self.k_eq
        if E.shape[0]:
            # keep the first linearly independent equality rows (the set is non-empty, so
            # the dropped ones are implied by the kept ones)
            nE = np.linalg.norm(E, axis=1)
            E, f = E[nE > 0] / nE[nE > 0, None], f[nE > 0] / nE[nE > 0]
            rows, basis = [], np.zeros((0, n))
            for i in range(E.shape[0]):
                cand = np.vstack([basis, E[i]])
                if np.linalg.matrix_rank(cand, tol=1e-10) > basis.shape[0]:
                    basis = cand
                    rows.append(i)
            E, f = E[rows], f[rows]
        nrm = np.linalg.norm(self.H, axis=1)
        some = nrm > 0
        H, k, nrm = self.H[some] / nrm[some, None], self.k[some] / nrm[some], nrm[some]
        tol = 1e-9 * self._row_tolerance(k, H, self._reach)
        keep = nrm > 1e-14  # smaller rows are mostly rounding; the proof below decides
        for i in np.flatnonzero(keep):
            keep[i] = False
            st, val = _largest(H[i], H[keep], k[keep], E, f)
            keep[i] = st not in (0, 2) or (st == 0 and val > k[i] + tol[i])
        # the solver can miss the use of a row: what it dropped needs a proof
        gone = np.flatnonzero(~keep)
        if gone.size:
            up = upper_bounds(H[gone], H[keep], k[keep], E, f, rounded=True)
            keep[gone[up > k[gone] + tol[gone]]] = True
        P = Polytope(H[keep], k[keep], E, f)
        P._empty, P._bounded, P._vertices = False, self._bounded, self._vertices
        P._points = self._points
        return P

    def facets(self) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """The facets of a bounded, full-dimensional polytope: ``(h, k, V)`` per facet
        :math:`X \\cap \\{h^\\top x = k\\}` with unit normal ``h`` and the vertices ``V`` on
        it ([belta2017formal], App. A.1)."""
        P = self.minimal()
        if P.H_eq.shape[0] or self.chebyshev_ball()[1] <= 0:
            raise ValueError("facets() needs a full-dimensional polytope")
        V = self.vertices()
        _, S, _ = _principal(V)
        if S is None:
            tol = np.full(P.n_rows, 1e-9 * max(P._scale(), float(np.abs(V).max(initial=0.0))))
        else:  # relative to the width of the set in the direction of the facet, plus rounding
            tol = 1e-9 * np.linalg.norm(P.H @ np.linalg.inv(S), axis=1)
            tol += 1e-13 * (np.abs(P.H) @ np.abs(V).max(axis=0))
        return [(h, float(kk), V[np.abs(V @ h - kk) <= t]) for h, kk, t in zip(P.H, P.k, tol)]

    def triangulation(self) -> np.ndarray:
        """A triangulation of a bounded, full-dimensional polytope on its own vertices:
        simplices :math:`S_1, \\dots, S_L` with :math:`X = \\bigcup_i S_i`, any two meeting
        in a common face or not at all, and the vertices of every :math:`S_i` among those of
        :math:`X` (`kloetzer2008fully`, Sec. II-A; used in eqs. (7)-(8) of Sec. IV-A). Returned
        as an integer array (L, n + 1) of row indices into :meth:`vertices`.

        Built as the pulling triangulation (`deloera2010triangulations`, Sec. 4.3.2): pull
        the vertex of lowest index, cone it with a pulling triangulation of every facet not
        containing it, recursively down to simplices. Any two simplices then meet in a common
        face (the facet triangulations agree on shared faces because every face is pulled at
        its own lowest vertex). Facets and incidences in floating point (Qhull), tolerance
        :math:`10^{-9}` of the polytope's size (more far from the origin, where vertices are
        known less well; the volumes of the simplices are checked to add up), in every
        direction when its sides differ a lot (a triangulation keeps its properties under an
        invertible affine map [elementary])."""
        X = np.asarray(self.vertices(), float)
        V, S, _ = _principal(X)
        n = self.dim
        if V.shape[0] < n + 1 or self.chebyshev_ball()[1] <= 0:
            raise ValueError("triangulation() needs a full-dimensional polytope")
        tol = 1e-9 * max(1.0, float(np.abs(V).max()))
        if S is not None:  # the rounding of the vertices, enlarged by S
            tol = max(tol, 1e-12 * float((np.abs(S) @ np.abs(X).max(axis=0)).max()))
        out = np.array(sorted(_pull(V, tuple(range(V.shape[0])), n, tol)), int).reshape(-1, n + 1)
        parts = np.abs(np.linalg.det(V[out[:, 1:]] - V[out[:, :1]])).sum() / factorial(n)
        whole = np.ptp(V) if n == 1 else _scipy().spatial.ConvexHull(V).volume
        if abs(parts - whole) > 1e-6 * whole:
            raise RuntimeError("the triangulation failed: its simplices do not fill the polytope")
        return out

    def chebyshev_ball(self) -> tuple[np.ndarray, float]:
        """Centre and radius of the largest Euclidean ball inside the set
        ([belta2017formal], Def. A.9), by the linear program: maximize :math:`r` subject to
        :math:`h_i^\\top x_c + r \\lVert h_i \\rVert_2 \\le k_i` and the equality rows
        [elementary: a ball of radius r about x_c lies in :math:`h^\\top x \\le k` exactly
        when that inequality holds]. A set with equality rows of rank >= 1 has radius 0 (a
        point of it as centre); an unbounded radius is ``inf``. Raises ``ValueError`` for the
        empty set."""
        if self.is_empty():
            raise ValueError("the empty set has no Chebyshev ball")
        n = self.dim
        norms = np.linalg.norm(self.H, axis=1)
        some = norms[norms > 0]
        if some.size and (some.min() * UNEVEN < 1.0 or some.max() > UNEVEN):
            U = self._unit_rows()  # the solver takes small coefficients for zero
            if U is not None:
                return U.chebyshev_ball()
        A = np.hstack([self.H, norms[:, None]])
        A = np.vstack([A, np.append(np.zeros(n), -1.0)])  # r >= 0
        b = np.append(self.k, 0.0)
        Aeq = np.hstack([self.H_eq, np.zeros((self.H_eq.shape[0], 1))])
        c = np.zeros(n + 1)
        c[-1] = -1.0
        flat = self.H_eq.shape[0] > 0 and np.linalg.matrix_rank(self.H_eq, tol=1e-12) > 0
        if flat:
            st, x, _ = _lp(np.zeros(n), *self._lp_rows())
        else:
            st, sol, _ = _lp(c, A, b, Aeq, self.k_eq)
        if st == 2:  # the solver finds no point, and there is no proof that there is none
            U = self._unit_rows()
            if U is None:
                raise RuntimeError("the linear program of the Chebyshev ball finds no point")
            return U.chebyshev_ball()
        if flat:
            return x, 0.0
        if st == 3:
            _, x, _ = _lp(np.zeros(n), *self._lp_rows())
            return x, float("inf")
        return sol[:-1], max(float(sol[-1]), 0.0) + 0.0

    def volume(self) -> float:
        """n-dimensional volume of a bounded set, from Qhull; 0 for a lower-dimensional one, also
        one thinner than about 1e-10 of its size or 1e-13 of its distance from the origin."""
        self._need_bounded("volume()")
        if self.is_empty():
            return 0.0
        V = self.vertices()
        if V.shape[0] <= self.dim:
            return 0.0
        if _hull_rep(V)[2].shape[0]:  # flat, or only thin next to its distance from the origin
            size = np.ptp(V, axis=0).max()
            noise = 1e-13 * np.abs(V).max() / size if size > 0 else 1.0
            if _hull_rows(V - V.min(axis=0), max(FLAT_DIRECTION, noise))[2].shape[0]:
                return 0.0
        if self.dim == 1:
            return float(V.max() - V.min())
        Z, _, det = _principal(V)
        return float(_scipy().spatial.ConvexHull(Z).volume * det)

    def sample(self, rng, n: int):
        """``n`` random convex combinations of the vertices (Dirichlet weights): points of
        the set, not uniform on it (as :meth:`ddma.core.Zonotope.sample`). Needs a
        non-empty bounded set."""
        if self.is_empty():
            raise ValueError("cannot sample the empty set")
        self._need_bounded("sample()")
        V = self.vertices()
        w = rng.dirichlet(np.ones(V.shape[0]), size=int(n))
        return w @ V

    # ------------------------------------------------------------------ operations
    def intersection(self, other) -> Polytope:
        """:math:`X \\cap Y` (rows stacked; exact). ``other``: a polytope, box or zonotope
        (:func:`as_polytope`)."""
        Q = as_polytope(other, self.dim)
        return Polytope(
            np.vstack([self.H, Q.H]),
            np.concatenate([self.k, Q.k]),
            np.vstack([self.H_eq, Q.H_eq]),
            np.concatenate([self.k_eq, Q.k_eq]),
        )

    def affine_preimage(self, A, b=None) -> Polytope:
        """:math:`\\{x : A x + b \\in X\\}` for ``A`` (n, m), ``b`` (n,): rows
        :math:`h_i^\\top A x \\le k_i - h_i^\\top b` ([belta2017formal], eqs. (A.6)-(A.7);
        exact, also for unbounded sets and any ``A``)."""
        A = np.atleast_2d(np.asarray(A, float))
        if A.shape[0] != self.dim:
            raise ValueError(f"A must have {self.dim} rows")
        b = np.zeros(self.dim) if b is None else np.asarray(b, float).reshape(-1)
        return Polytope(self.H @ A, self.k - self.H @ b, self.H_eq @ A, self.k_eq - self.H_eq @ b)

    def affine_image(self, A, b=None) -> Polytope:
        """:math:`\\{A x + b : x \\in X\\}` for ``A`` (m, n), ``b`` (m,).

        Square ``A`` with condition number below 1e10: the rows become
        :math:`h_i^\\top A^{-1} y \\le k_i + h_i^\\top A^{-1} b` (exact for any polyhedron
        [elementary: the pre-image under the
        inverse map]). Otherwise the set must be bounded and the image is the hull of the
        images of the vertices ([belta2017formal], eq. (A.4), stated there for
        full-dimensional sets; for lower-dimensional ones it holds by the same argument
        [elementary: an affine map sends convex combinations to convex combinations])."""
        A = np.atleast_2d(np.asarray(A, float))
        if A.shape[1] != self.dim:
            raise ValueError(f"A must have {self.dim} columns")
        m = A.shape[0]
        b = np.zeros(m) if b is None else np.asarray(b, float).reshape(-1)
        if self.is_empty():
            return Polytope.empty(m)
        if m == self.dim and np.linalg.cond(A) < 1e10:
            Ainv = np.linalg.inv(A)
            H, k = self.H @ Ainv, self.k + self.H @ Ainv @ b
            H_eq, k_eq = self.H_eq @ Ainv, self.k_eq + self.H_eq @ Ainv @ b
            if np.abs(Ainv).max() > 1e6:
                # a nearly singular map gives huge rows that the LP solver cannot handle;
                # dividing a row and its bound by the row's norm is exact [elementary]
                # (only then, so that well-conditioned images are computed as before)
                for M, v in ((H, k), (H_eq, k_eq)):
                    if len(M):
                        r = np.linalg.norm(M, axis=1)
                        r[r == 0] = 1.0
                        M /= r[:, None]
                        v /= r
            return Polytope(H, k, H_eq, k_eq)._with_points(self, lambda V: V @ A.T + b)
        self._need_bounded("affine_image() with a singular or non-square map")
        return Polytope.from_vertices(self._spanning() @ A.T + b)

    def translate(self, v) -> Polytope:
        """:math:`X + v` (exact)."""
        v = np.asarray(v, float).reshape(-1)
        P = Polytope(self.H, self.k + self.H @ v, self.H_eq, self.k_eq + self.H_eq @ v)
        return P._with_points(self, lambda V: V + v)

    def reflect(self) -> Polytope:
        """:math:`-X = \\{-x : x \\in X\\}` (exact). The "Minkowski difference" of
        [belta2017formal], Def. A.8, is ``X.minkowski_sum(Y.reflect())``; the Pontryagin
        difference is :meth:`pontryagin_difference`."""
        P = Polytope(-self.H, self.k, -self.H_eq, self.k_eq)
        return P._with_points(self, lambda V: -V)

    def minkowski_sum(self, other) -> Polytope:
        """:math:`X \\oplus Y = \\{x + y\\}` ([belta2017formal], Def. A.7) of two bounded
        sets: the hull of all sums of vertices [elementary: the sum of two convex hulls is
        the hull of the pairwise sums]. ``other``: a polytope, box, zonotope or a point
        (vector, then a translation)."""
        if not hasattr(other, "dim") and np.ndim(other) <= 1:
            return self.translate(other)
        Q = as_polytope(other, self.dim)
        if self.is_empty() or Q.is_empty():
            return Polytope.empty(self.dim)
        self._need_bounded("minkowski_sum()")
        Q._need_bounded("minkowski_sum()")
        V, W = self._spanning(), Q._spanning()
        S = (V[:, None, :] + W[None, :, :]).reshape(-1, self.dim)
        return Polytope.from_vertices(S)

    def pontryagin_difference(self, W) -> Polytope:
        """:math:`X \\ominus W = \\{x : x + w \\in X \\text{ for all } w \\in W\\}` for a
        bounded non-empty ``W`` that has a support function (box, zonotope, polytope): rows
        :math:`h_i^\\top x \\le k_i - h_W(h_i)`; an equality row survives only if
        :math:`h^\\top w` is constant on :math:`W`, else the result is empty [elementary:
        :math:`h^\\top (x + w) \\le k` for all :math:`w \\in W` iff :math:`h^\\top x + h_W(h)
        \\le k`]. Exact up to the support values."""
        if not hasattr(W, "support"):
            raise TypeError("pontryagin_difference needs a set with a support function")
        if getattr(W, "dim", self.dim) != self.dim:
            raise ValueError("dimensions differ")
        if self.H.shape[0]:
            hk = np.asarray(W.support(self.H), float)
            if np.any(np.isinf(hk)):
                if np.any(hk == -np.inf):
                    raise ValueError("W is empty: X - W is the whole space")
                raise ValueError("W must be bounded")
        else:
            hk = np.zeros(0)
        k_eq = self.k_eq
        if self.H_eq.shape[0]:
            up = np.asarray(W.support(self.H_eq), float)
            dn = -np.asarray(W.support(-self.H_eq), float)
            if np.any(np.isinf(up)) or np.any(np.isinf(dn)):
                if np.any(up == -np.inf):
                    raise ValueError("W is empty: X - W is the whole space")
                raise ValueError("W must be bounded")
            tol = 1e-9 * max(self._scale(), float(np.abs(up).max()), float(np.abs(dn).max()))
            if np.any(up - dn > tol):
                return Polytope.empty(self.dim)
            k_eq = self.k_eq - 0.5 * (up + dn)
        return Polytope(self.H, self.k - hk, self.H_eq, k_eq)

    def contains_set(self, other, tol: float = TOL) -> bool:
        """Whether ``other`` (any set with a support function) is a subset: every row
        satisfies :math:`h_{Y}(h_i) \\le k_i` and every equality row holds on all of
        ``other`` [elementary]. Each comparison allows ``tol`` times the size of the data
        (of the row's own data where that size is above 1e4, so that the short side of a long set
        counts), so rounding errs towards True by that much; the support values of a polytope
        ``other`` are proven bounds (:meth:`support`), never too small, except that in a direction
        without a bound two rows that are parallel up to rounding count as parallel. A
        negative ``tol`` asks for a margin: then a set with equality rows contains
        nothing but sets on which those rows hold exactly (in practice: no inclusion is
        certified). The empty set is a subset of everything."""
        if not hasattr(other, "support"):
            raise TypeError("contains_set needs a set with a support function")
        if getattr(other, "is_empty", None) is not None and callable(other.is_empty):
            if other.is_empty():
                return True
        support = other.support
        if isinstance(other, Polytope) and tol >= 0:

            def support(D):
                return other._upper_bounds(D, rounded=True)

        def reach():
            eye = np.eye(self.dim)
            ends = np.abs(np.asarray(support(np.vstack([eye, -eye])), float))
            return np.maximum(ends[: self.dim], ends[self.dim :])

        if self.H.shape[0]:
            h = np.asarray(support(self.H), float)
            if np.all(h == -np.inf):
                return True
            if np.any(h > self.k + tol * self._row_tolerance(self.k, self.H, reach)):
                return False
        if self.H_eq.shape[0]:
            up = np.asarray(support(self.H_eq), float)
            dn = -np.asarray(support(-self.H_eq), float)
            e = max(tol, 0.0) * self._row_tolerance(
                self.k_eq, self.H_eq, reach
            )  # a negative tol asks equality rows to hold exactly
            if np.any(up > self.k_eq + e) or np.any(dn < self.k_eq - e):
                return False
        return True

    def meets_boxes(self, lo, hi, tol: float = TOL) -> np.ndarray:
        """One boolean per row of the closed boxes ``[lo, hi]`` (k, n): False only when the
        set and the box are disjoint (capability :class:`~ddma.core.MeetsBoxes`). A box is
        first dropped when one row of the polytope separates it, then a linear program
        and a proof as in :meth:`is_empty` decide the rest. Both steps err only towards True (by
        ``tol`` and by the linear program's feasibility tolerance, about 1e-7 in HiGHS), the
        safe side for a test of which cells a successor set may reach. Boxes
        with an infinite bound answer True unless a row separates them."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.dim:
            raise ValueError(f"boxes must be rows of {self.dim} bounds")
        if self.is_empty():
            return np.zeros(lo.shape[0], bool)
        eps = tol * max(
            self._scale(), float(np.abs(np.where(np.isfinite(lo), lo, 0)).max(initial=0.0))
        )
        out = np.ones(lo.shape[0], bool)
        if self.H.shape[0]:
            # min over the box of h_i x, coordinate by coordinate
            with np.errstate(invalid="ignore"):
                a = np.where(self.H[None] == 0, 0.0, self.H[None] * lo[:, None, :])
                b = np.where(self.H[None] == 0, 0.0, self.H[None] * hi[:, None, :])
            low = np.minimum(a, b)
            mins = low.sum(axis=2)  # (k, m)
            with np.errstate(invalid="ignore"):
                room = 4 * (self.dim + 1) * np.finfo(float).eps * np.abs(low).sum(axis=2)
                out &= ~np.any(mins - room > self.k + eps, axis=1)
        n = self.dim
        eye = np.eye(n)
        for i in np.flatnonzero(out):
            fin_hi, fin_lo = np.isfinite(hi[i]), np.isfinite(lo[i])
            A = np.vstack([self.H, eye[fin_hi], -eye[fin_lo]])
            b = np.concatenate([self.k + eps, hi[i][fin_hi] + eps, -lo[i][fin_lo] + eps])
            out[i] = not _no_point(A, b, self.H_eq, self.k_eq)
        return out

    def projection(self, dims) -> Polytope:
        """The projection onto the coordinates ``dims`` of a bounded set (the linear image
        under the selection matrix, :meth:`affine_image`). Unbounded sets would need
        Fourier-Motzkin elimination (not implemented)."""
        dims = list(np.atleast_1d(dims).astype(int))
        return self.affine_image(np.eye(self.dim)[dims])

    def difference(self, other, tol: float = TOL) -> list[Polytope]:
        """:math:`X \\setminus Y` as a list of closed polytopes ([belta2017formal], Def. A.6:
        the difference is not convex in general). With the rows :math:`h_j^\\top x \\le k_j`
        of ``other`` (equalities as two rows), piece :math:`j` is :math:`X \\cap \\{h_j^\\top x
        \\ge k_j\\} \\cap \\{h_i^\\top x \\le k_i, i < j\\}`; pieces on which :math:`h_j^\\top x
        - k_j` never exceeds 0 are dropped. Then [elementary, new statement]: the pieces cover
        :math:`X \\setminus Y`, each lies in its closure, and two pieces meet only on a
        hyperplane of ``other``; an empty list means :math:`X \\subseteq Y`. Numerically, a
        piece is dropped when :math:`h_j^\\top x - k_j` stays below ``tol`` times
        :math:`\\max(1, |k_j|, \\lVert h_j \\rVert)` (linear-program round-off would otherwise
        keep flat pieces on shared faces), so the cover holds up to slivers of that width."""
        Q = as_polytope(other, self.dim)
        if self.is_empty():
            return []
        if Q.is_empty():
            return [self]
        Hq = np.vstack([Q.H, Q.H_eq, -Q.H_eq])
        kq = np.concatenate([Q.k, Q.k_eq, -Q.k_eq])
        hull = self.box_hull()
        pieces = []
        for j in range(Hq.shape[0]):
            P = Polytope(
                np.vstack([self.H, -Hq[j : j + 1], Hq[:j]]),
                np.concatenate([self.k, [-kq[j]], kq[:j]]),
                self.H_eq,
                self.k_eq,
            )
            thr = tol * max(1.0, abs(kq[j]), float(np.linalg.norm(Hq[j])))
            # dropped only with a proof that h_j x - k_j <= thr on the rest of the set
            rest = (np.vstack([self.H, Hq[:j]]), np.r_[self.k, kq[:j]], self.H_eq, self.k_eq)
            st, val = _largest(Hq[j], *rest)
            if st in (0, 2) and not (st == 0 and val - kq[j] > thr):
                up = upper_bounds(Hq[j], *rest, box=(hull.lo, hull.hi), rounded=True)[0]
                if up - kq[j] <= thr or _no_point(*rest):
                    continue
            pieces.append(P)
        return pieces

    # ------------------------------------------------------------------ records
    def __eq__(self, other) -> bool:
        """Equal representations (same rows in the same order); use :meth:`contains_set`
        both ways to compare the sets themselves."""
        return (
            isinstance(other, Polytope)
            and np.array_equal(self.H, other.H)
            and np.array_equal(self.k, other.k)
            and np.array_equal(self.H_eq, other.H_eq)
            and np.array_equal(self.k_eq, other.k_eq)
        )

    __hash__ = None

    def _with_points(self, source, f) -> Polytope:
        """This set, with the points of ``source`` (see :meth:`from_vertices`) mapped by ``f``:
        the box of an image is then still the one around the points."""
        if source._points is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                V = f(source._points) + 0.0
            if np.all(np.isfinite(V)):
                self._points, self._empty, self._bounded = V, False, True
        return self

    def _spanning(self) -> np.ndarray:
        """Points whose hull is the (bounded) set: the vertices, with the points given that
        Qhull dropped although they lie outside the rows by more than rounding (a set it took
        for flat), or that the box of the set needs."""
        V, given = self.vertices(), self._points
        if given is None:
            return V
        H, k = np.vstack([self.H, self.H_eq, -self.H_eq]), np.r_[self.k, self.k_eq, -self.k_eq]
        with np.errstate(over="ignore", invalid="ignore"):
            room = 64 * np.finfo(float).eps * (np.abs(given) @ np.abs(H).T + np.abs(k))
            add = ~np.all(given @ H.T - k <= room, axis=1)
        for end in (np.min, np.max):
            side = end(given, axis=0)
            missed = side != end(V, axis=0)
            add |= np.any((given == side) & missed, axis=1)
        return np.vstack([V, np.unique(given[add], axis=0)]) if add.any() else V

    def __reduce__(self):
        return (
            type(self),
            (np.array(self.H), np.array(self.k), np.array(self.H_eq), np.array(self.k_eq)),
            None
            if self._points is None
            else {"_points": self._points, "_empty": False, "_bounded": True},
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity: MPT's ``Polyhedron('A', H, 'b', k, 'Ae', H_eq,
        'be', k_eq)``)."""
        return {
            "type": "polytope",
            "H": self.H.tolist(),
            "k": self.k.tolist(),
            "H_eq": self.H_eq.tolist(),
            "k_eq": self.k_eq.tolist(),
            "n": self.dim,
        }

    @classmethod
    def from_dict(cls, d) -> Polytope:
        """Inverse of :meth:`to_dict`."""
        n = int(d["n"])
        H = np.asarray(d["H"], float).reshape(-1, n)
        H_eq = np.asarray(d.get("H_eq", []), float).reshape(-1, n)
        return cls(H, d["k"], H_eq, d.get("k_eq", []))

    def __repr__(self) -> str:
        return f"Polytope(dim={self.dim}, rows={self.n_rows}, equalities={self.H_eq.shape[0]})"


def _pull(V, idx, k, tol):
    """Pulling triangulation (list of sorted index tuples) of the k-dimensional convex hull
    of the points ``V[idx]`` (all of them vertices)."""
    if len(idx) == k + 1:
        return [tuple(sorted(idx))]
    if k == 1:
        P = V[list(idx)]
        t = (P - P[0]) @ (P[-1] - P[0])
        return [tuple(sorted((idx[int(np.argmin(t))], idx[int(np.argmax(t))])))]
    P = V[list(idx)]
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c)
    T = (P - c) @ Vt[:k].T  # local coordinates in the affine hull
    eq = _scipy().spatial.ConvexHull(T).equations
    v0 = 0  # position of the lowest index in idx (idx is sorted)
    out, seen = [], set()
    for a in eq:
        on = np.flatnonzero(np.abs(T @ a[:-1] + a[-1]) <= tol)
        face = tuple(sorted(idx[j] for j in on))
        if v0 in on or face in seen:
            continue
        seen.add(face)
        for S in _pull(V, face, k - 1, tol):
            out.append(tuple(sorted((idx[v0], *S))))
    return out


def arrangement_cells(P, C, d, min_radius: float | None = None):
    """The full-dimensional cells cut out of the polytope ``P`` by the hyperplanes
    :math:`c_i^\\top x + d_i = 0` (rows of ``C`` (p, n), entries of ``d`` (p,)).

    Every cell is the closure of a non-empty set :math:`\\{x \\in \\operatorname{int} P :
    (-1)^{j_i}(c_i^\\top x + d_i) < 0,\\ i = 1, \\dots, p\\}`, :math:`j \\in \\{0, 1\\}^p`
    (`kloetzer2008fully`, Sec. IV-B: the states of the generator transition system); the
    cells cover ``P`` and their interiors are disjoint. They are found as the source's
    implementation does (Sec. VII): split the cells found so far by one hyperplane at a time,
    keeping a piece when its Chebyshev radius exceeds ``min_radius`` (default
    :math:`10^{-9}` times the size of ``P``), so far fewer than :math:`2^p` sign patterns
    are tried.

    Returns ``(cells, signs)``: a list of :class:`Polytope` (rows of ``P`` then the cutting
    rows, not reduced) and a boolean array (len(cells), p) with ``signs[g, i]`` true when
    :math:`c_i^\\top x + d_i < 0` inside cell ``g``. A hyperplane that does not cut the
    interior of a cell only fixes its sign. Needs a bounded, full-dimensional ``P``.
    """
    P = as_polytope(P)
    C = np.atleast_2d(np.asarray(C, float))
    d = np.atleast_1d(np.asarray(d, float)).reshape(-1)
    if C.shape != (d.size, P.dim):
        raise ValueError(f"C must be (p, {P.dim}) with p = len(d), got {C.shape}")
    if not P.is_bounded():
        raise ValueError("arrangement_cells needs a bounded polytope")
    _, r0 = P.chebyshev_ball()
    if r0 <= 0:
        raise ValueError("arrangement_cells needs a full-dimensional polytope")
    if min_radius is None:
        min_radius = 1e-9 * max(1.0, P._scale())
    cells = [(P.H, P.k, ())]
    for i in range(d.size):
        c, di = C[i], d[i]
        if not np.any(c):
            raise ValueError(f"hyperplane {i} has a zero normal")
        nxt = []
        for H, k, sg in cells:
            for neg in (True, False):  # c x + d <= 0 (the open half-space side), then >= 0
                row, rhs = (c, -di) if neg else (-c, di)
                Q = Polytope(np.vstack([H, row]), np.append(k, rhs))
                if not Q.is_empty() and Q.chebyshev_ball()[1] > min_radius:
                    nxt.append((Q.H, Q.k, (*sg, neg)))
        cells = nxt
    polys = [Polytope(H, k) for H, k, _ in cells]
    signs = np.array([sg for *_, sg in cells], bool).reshape(len(cells), d.size)
    return polys, signs


def as_polytope(S, dim: int | None = None) -> Polytope:
    """``S`` as a :class:`Polytope` when that is exact: a polytope itself, a
    :class:`~ddma.core.Box`, a :class:`~ddma.core.Zonotope` or a
    :class:`~ddma.core.ConstrainedZonotope` (other sets raise
    ``TypeError``; a finite set of points is not its convex hull)."""
    from .constrained_zonotope import ConstrainedZonotope
    from .zonotope import Zonotope

    if isinstance(S, Polytope):
        P = S
    elif isinstance(S, Box):
        P = Polytope.from_box(S)
    elif isinstance(S, Zonotope):
        P = Polytope.from_zonotope(S)
    elif isinstance(S, ConstrainedZonotope):
        P = S.to_polytope()
    else:
        raise TypeError(f"cannot convert {type(S).__name__} to a polytope exactly")
    if dim is not None and P.dim != dim:
        raise ValueError(f"dimensions differ ({P.dim} and {dim})")
    return P
