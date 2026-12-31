"""Model-based box images and grid abstractions from Jacobian bounds of any sign.

The model-based form of Anas Makdesi's bounded-derivative over-approximation (thesis,
Chapter 3, Sec. 3.1.2). The concrete system is

.. math:: x^+ \\in f(x, u) + W, \\qquad W = [\\underline w, \\overline w],

with :math:`f` *known* (it can be evaluated) and its partial derivatives in known intervals
(the Concepts page's Jacobian bounds, of any sign),

.. math:: \\partial f/\\partial x \\in [\\underline A, \\overline A], \\qquad
          \\partial f/\\partial u \\in [\\underline B, \\overline B] \\quad
          \\text{(entrywise, on every box used)}.

On a box :math:`[\\underline z, \\overline z]` of :math:`z = (x, u)` (the input part may be a
single point), the exact value :math:`f(p)` at any point :math:`p` of the box gives the growth
cone of [makdesi2023thesis] Def. 8 with apex :math:`p`, which contains :math:`f` (Prop. 7).
Its largest value over the box is at a vertex (eq. (3.10)): coordinate by coordinate the
vertex lies above or below :math:`p`, whichever rises more,

.. math:: \\overline y_i = \\min_p \\Big( f_i(p) + \\sum_j \\max\\big(
          \\max(\\overline J_{ij}, 0)(\\overline z_j - p_j),\\
          \\max(-\\underline J_{ij}, 0)(p_j - \\underline z_j) \\big) \\Big)

(the lower bound :math:`\\underline y_i` is eq. (3.11), the same with the roles of
:math:`\\underline J` and :math:`\\overline J` swapped). ``points_per_axis`` chooses the
points: a uniform grid of that many per axis, ends included (2 = the vertices, where the
formula is eqs. (3.26)-(3.27) with exact vertex values; 3, the default, adds the edge
midpoints and the centre, which halves the spread of an entry with symmetric bounds). Two
final steps:

- ``final="vertices"``: the formula above. No optimisation; :math:`r^d` evaluation points
  per box (:math:`r` points per axis, :math:`d` non-degenerate coordinates).
- ``final="lp"`` (thesis eqs. (3.24)-(3.25)): the exact maximum over the box of the
  minimum of the :math:`2^d` vertex cones, which are affine on the box (one small linear
  program per output and box; certified through its dual,
  :func:`ddma.numerics._box_lp.max_min_affine`), capped by the point bound. Never looser.

Soundness: the values :math:`(p, f(p))` are exact data of the map (noise set
:math:`D = \\{0\\}` in the thesis' (3.1)-(3.2)), so [makdesi2023thesis] Prop. 10 with these
points as the data set gives the point bound, which is (3.10)-(3.11) for this data set,
and Prop. 7 (each cone contains :math:`f`) gives the ``"lp"`` bound (3.24)-(3.25); adding
:math:`W` is a Minkowski sum [elementary]. The thesis states these for data; ddma evaluates
the known map at chosen points instead of using measured data (the model-based use is
ddma's, the bounds are the thesis').

Shared points: the boxes of one :meth:`JacobianBoundImage.box_image` call that touch share
evaluation points (the vertices, and for ``points_per_axis`` >= 3 the points on shared
faces). As in Anas's grid algorithm for data ([makdesi2023thesis] Sec. 2.2.1, Props. 5-6,
eqs. (2.16)-(2.19); TAC 2024 Sec. II-C, Props. 5-6: each data point updates the corners of
its own cell, then one sweep spreads the values), the distinct points are found first, f is
evaluated once at each and the values are spread to every box that uses them: on a grid
with :math:`K_j` cells per axis, :math:`\\prod_j ((r-1) K_j + 1)` evaluations instead of
:math:`r^d \\prod_j K_j`. Every box sees the same values as when evaluated on its own, so
the bounds do not change (``f`` must act row by row, as a map does).

Relations to other methods (docs/methods/makdesi2023bounded.md):

- TAC 2024 Sec. III-C / thesis Prop. 9 ("two matrix", approach 1) with exact data uses
  only the two corners :math:`\\underline z` and :math:`\\overline z`; its bound is the
  point bound restricted to those two vertices, so never tighter when the points include
  the vertices (``points_per_axis`` >= 2) [elementary].
- When every Jacobian entry has one sign (a sign-stable system), each output's best vertex
  is the corner of Coogan and Arcak 2015, Prop. 1, and the point bound (``points_per_axis``
  >= 2) *equals* their two-point bound (Thm. 1), which is the tightest box (their Prop. 2)
  (new, elementary; tested in tests/test_jacobian_image.py).

:func:`build_jacobian_bound_abstraction` builds the grid abstraction with
:func:`ddma.methods.symbolic.build_box_abstraction` (feedback refinement, [reissig2017feedback]
Def. V.2, as in Thm. VIII.4 [elementary]).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core import Assumption, Citation, Guarantee, ModelContainment
from ..core.geometry.sets import widen

try:  # the compiled kernel is optional
    from .. import _core
except ImportError:  # pragma: no cover - depends on the build
    _core = None

__all__ = [
    "JacobianBoundImage",
    "build_jacobian_bound_abstraction",
    "safety_controller",
]

THESIS = "makdesi2023thesis"
CONE_SOURCE = Citation(
    THESIS,
    "Def. 8, Prop. 7 (growth cones of a bounded-derivative map; with the sign "
    "convention of the proof, eqs. (3.3)-(3.5) as printed hold for symmetric bounds only)",
)
VERTEX_SOURCE = Citation(
    THESIS, "Sec. 3.1.2, Prop. 10, eqs. (3.10)-(3.11); with the vertices, (3.26)-(3.27)"
)
LP_SOURCE = Citation(THESIS, "Sec. 3.1.2, eqs. (3.24)-(3.25)")

#: the one-line argument behind every bound (the thesis' cone with the sign of its proof)
CONE_NOTE = (
    "for each evaluation point p of a box, the mean value theorem along the segment from p "
    "gives f_i(z) <= f_i(p) + sum_j (J_hi_ij (z_j - p_j) if z_j >= p_j else J_lo_ij "
    "(z_j - p_j)), separable in z, so its maximum over the box is the sum over j of the "
    "larger end term (the thesis' Prop. 7 and eq. (3.10) for the exact data (p, f(p)), noise "
    "set {0}; the thesis prints the cone with a sign convention that is right only for "
    "symmetric bounds) [elementary]; adding W is a Minkowski sum [elementary]; values hold "
    "up to floating-point rounding (outward margin 1e-12 relative)"
)
FRR_DEF = Citation("reissig2017feedback", "Def. V.2 (feedback refinement relation)")

FINALS = ("vertices", "lp")
BACKENDS = ("auto", "cpp", "numpy")


def _use_kernel(backend: str) -> bool:
    """Whether the point bounds run in the compiled kernel (``backend`` "auto" or "cpp")."""
    has = _core is not None and hasattr(_core, "cone_bounds")
    if backend == "cpp" and not has:
        raise RuntimeError("compiled kernel ddma._core (with cone_bounds) is not installed")
    return backend != "numpy" and has


# relative outward margin on the box image (rounding in the evaluations of f), as in
# ddma.methods.mixed_monotone
_MARGIN = 1e-12


def _bounds(lo, hi, shape, name):
    lo = np.array(lo, float, ndmin=2)
    hi = np.array(hi, float, ndmin=2)
    if lo.shape != shape or hi.shape != shape:
        raise ValueError(f"{name} bounds must have shape {shape}, got {lo.shape}, {hi.shape}")
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(f"{name} bounds must be finite with lower <= upper")
    return lo, hi


def _bits(a):
    """The float64 array ``a`` as int64 bit patterns (distinct points compare bit for bit,
    so -0.0 and 0.0 stay apart and every value keeps its exact identity)."""
    return np.ascontiguousarray(a, dtype=float).view(np.int64)


class JacobianBoundImage:
    """Box over-approximation of :math:`f([\\underline x, \\overline x], u) + W` from a known
    map :math:`f` and bounds on its Jacobian (thesis Sec. 3.1.2, used with exact values at
    the vertices; see the module docstring).

    - ``f(x, u) -> (k, n_x)``: the map, for batches ``x`` (k, n_x), ``u`` (k, n_u).
    - ``A_lo``, ``A_hi`` (n_x, n_x): bounds of :math:`\\partial f/\\partial x`, any sign.
    - ``B_lo``, ``B_hi`` (n_x, n_u): bounds of :math:`\\partial f/\\partial u`; needed only
      for input boxes (``u_hi`` in :meth:`box_image`); input points need none.
    - ``w_lo``, ``w_hi`` (n_x,): the additive disturbance box (default 0).
    - ``points_per_axis``: where :math:`f` is evaluated in each box: a uniform grid of this
      many points per (non-degenerate) axis, ends included (2: the vertices; 3: vertices,
      edge midpoints and centre, the default; 1: the centre only). The bound of each point's
      cone at the box's vertices is kept when it is the best (eqs. (3.10)-(3.11), Prop. 10
      for that data set).
    - ``final``: ``"vertices"`` (eqs. (3.26)-(3.27) / (3.10)-(3.11), default) or ``"lp"``
      (eqs. (3.24)-(3.25) on the vertex cones, capped by the point bound; needs SciPy).
    - ``origin``: where the bounds come from (for the assumption record); ``certified``:
      whether they are known to hold (the guarantee is conditional otherwise).
    - ``backend``: where the point bounds are computed: ``"auto"`` (the compiled kernel
      ``ddma._core`` on all cores if built, else NumPy), ``"cpp"`` or ``"numpy"``. Both do
      the same operations in the same order, so the bounds are identical.

    The bounds must hold on every box passed to :meth:`box_image` (for an abstraction: on
    X times the input points or boxes).
    """

    #: relative margin against rounding on every box (:func:`ddma.core.geometry.sets.widen`)
    margin = _MARGIN

    def __init__(
        self,
        f: Callable,
        A_lo,
        A_hi,
        B_lo=None,
        B_hi=None,
        w_lo=0.0,
        w_hi=0.0,
        *,
        final: str = "vertices",
        points_per_axis: int = 3,
        origin: str = "",
        certified: bool = True,
        backend: str = "auto",
    ):
        A_lo = np.array(A_lo, float, ndmin=2)
        n = A_lo.shape[0]
        self.A_lo, self.A_hi = _bounds(A_lo, A_hi, (n, n), "A")
        if (B_lo is None) != (B_hi is None):
            raise ValueError("give both B_lo and B_hi, or neither")
        if B_lo is not None:
            B_lo = np.array(B_lo, float, ndmin=2)
            self.B_lo, self.B_hi = _bounds(B_lo, B_hi, (n, B_lo.shape[1]), "B")
        else:
            self.B_lo = self.B_hi = None
        self.w_lo = np.broadcast_to(np.asarray(w_lo, float), (n,)).copy()
        self.w_hi = np.broadcast_to(np.asarray(w_hi, float), (n,)).copy()
        if np.any(self.w_lo > self.w_hi):
            raise ValueError("w_lo must be <= w_hi")
        if final not in FINALS:
            raise ValueError(f"final must be one of {FINALS}, got {final!r}")
        self.f = f
        self.n_x = n
        self.final = final
        self.points_per_axis = int(points_per_axis)
        if self.points_per_axis < 1:
            raise ValueError("points_per_axis must be at least 1")
        self.origin = origin
        self.certified = bool(certified)
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.backend = backend
        _use_kernel(backend)  # "cpp" without the compiled kernel fails here
        #: evaluations of ``f`` by this object so far, over all :meth:`box_image` calls
        #: (cumulative; each distinct point of a call once)
        self.n_evaluations = 0

    def box_image(self, lo, hi, u, u_hi=None):
        """``(ylo, yhi)`` (k, n_x): boxes that contain :math:`f(x, u') + w` for all ``x`` in
        ``[lo, hi]`` (k, n_x), ``w`` in W and ``u'`` equal to ``u`` (k, n_u), or in
        ``[u, u_hi]`` when ``u_hi`` is given (then ``B_lo``, ``B_hi`` are needed). Widened by
        a relative 1e-12 against rounding (:attr:`margin`)."""
        return widen(*self.computed_box(lo, hi, u, u_hi), self.margin)

    def computed_box(self, lo, hi, u, u_hi=None):
        """The boxes of :meth:`box_image` before they are widened against rounding."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u = np.atleast_2d(np.asarray(u, float))
        k, n = lo.shape
        if hi.shape != lo.shape or n != self.n_x or np.any(lo > hi):
            raise ValueError(f"lo and hi must have shape (k, {self.n_x}) with lo <= hi")
        if u.shape[0] == 1 and k > 1:
            u = np.broadcast_to(u, (k, u.shape[1]))
        if u_hi is None:
            z_lo, z_hi = lo, hi
            J_lo, J_hi = self.A_lo, self.A_hi
        else:
            if self.B_lo is None:
                raise ValueError("input boxes need the input Jacobian bounds B_lo, B_hi")
            u_hi = np.broadcast_to(np.atleast_2d(np.asarray(u_hi, float)), u.shape)
            if np.any(u > u_hi):
                raise ValueError("u must be <= u_hi")
            z_lo, z_hi = np.hstack([lo, u]), np.hstack([hi, u_hi])
            J_lo = np.hstack([self.A_lo, self.B_lo])
            J_hi = np.hstack([self.A_hi, self.B_hi])
        u_fixed = u if u_hi is None else None
        # only coordinates with a non-zero width anywhere need several sample positions
        free = np.flatnonzero(np.any(z_hi - z_lo > 0, axis=0))
        # boxes in chunks, so that the r^d points of the boxes of one chunk stay small in
        # memory (points shared across two chunks are evaluated in both; same values)
        step = max(1, self.CHUNK_POINTS // self.points_per_axis**free.size)
        parts = []
        for s in range(0, k, step):
            uf = None if u_fixed is None else u_fixed[s : s + step]
            parts.append(
                self._cone_bounds(z_lo[s : s + step], z_hi[s : s + step], J_lo, J_hi, uf, free)
            )
        if not parts:
            ylo = yhi = np.empty((0, self.n_x))
        else:
            ylo = np.vstack([p[0] for p in parts])
            yhi = np.vstack([p[1] for p in parts])
            verts = parts[0][3]
            if self.final == "lp" and verts:  # one call for all boxes, as without chunks
                vals = [np.vstack([p[2][c] for p in parts]) for c in range(len(verts))]
                yhi, ylo = self._lp(z_lo, z_hi, J_lo, J_hi, vals, verts, yhi, ylo)
            # rounding of p +- rise, or of the LP, can miss the values found by a digit
            ylo, yhi = self._hold(ylo, yhi, *(np.vstack([p[i] for p in parts]) for i in (4, 5)))
        ylo = ylo + self.w_lo
        yhi = yhi + self.w_hi
        return ylo, yhi

    def _hold(self, lower, upper, found_lo, found_hi):
        """The boxes made to hold the values found on them. A lower bound above the upper one
        by more than rounding shows that the derivative bounds are wrong for ``f``: such a row
        is left as it is, and the builders refuse it unless a wide disturbance box hides it.
        (Bounds that are wrong by less are not noticed: they are the caller's assumption.)"""
        size = 1 + np.maximum(np.abs(found_lo), np.abs(found_hi))
        size = size + np.abs(lower) + np.abs(upper)
        ok = lower - upper <= self.margin * size
        return (
            np.where(ok, np.minimum(lower, found_lo), lower),
            np.where(ok, np.maximum(upper, found_hi), upper),
        )

    #: evaluation points (boxes times points per box) handled at once by :meth:`box_image`
    CHUNK_POINTS = 2_000_000

    def _eval(self, z, u_fixed):
        n = self.n_x
        if u_fixed is not None:
            out = self.f(z, u_fixed)
        else:
            out = self.f(z[:, :n], z[:, n:])
        out = np.asarray(out, float)
        if out.shape != (z.shape[0], n):
            raise ValueError(f"f must return shape {(z.shape[0], n)}, got {out.shape}")
        return out

    def _eval_shared(self, cand, choice, u_fixed):
        """Values of f at the evaluation points of every box, each distinct point evaluated
        once.

        Point ``c`` of box ``i`` has coordinate ``cand[j][i, choice[c, j]]`` on axis ``j``
        (``cand[j]`` (k, n_j): the positions used on axis j by each box, computed exactly as
        the coordinates of the points; ``choice`` (T, d)). Neighbouring boxes share points
        (vertices, and for ``points_per_axis`` >= 3 the points on shared faces), so the
        distinct points (equal bit for bit, with the input point when it is fixed) are
        found axis by axis, f is evaluated once on them, and the values are spread back to
        every box that uses them. This is the evaluation-side form of the thesis' grid
        algorithm (Sec. 2.2.1, Props. 5-6; Sec. 3.1.2, Props. 11-12): work once per grid
        point, then distribute. Every box sees the same values as when it is evaluated on
        its own, so the bounds do not change. Returns the values at the distinct points
        (M, n_x) and, for every point of every box, the row of its value (T, k)."""
        T, d = choice.shape
        k = cand[0].shape[0]
        if k == 0:
            return np.empty((0, self.n_x)), np.zeros((T, 0), np.intp)
        axes = [(cand[j], choice[:, j]) for j in range(d)]
        same_u = u_fixed is None or k == 0 or np.all(_bits(u_fixed) == _bits(u_fixed[:1]))
        if not same_u:  # the input point is part of the evaluated point
            axes += [(u_fixed[:, j : j + 1], np.zeros(T, np.intp)) for j in range(u_fixed.shape[1])]
        code = np.zeros((T, k), np.int64)
        size = 1
        for vals, pick in axes:
            uniq, col = np.unique(_bits(vals), return_inverse=True)
            col = col.reshape(vals.shape)
            if size * uniq.size >= 2**62:  # too many combinations for one integer key
                _, dense = np.unique(code, return_inverse=True)
                code, size = dense.reshape(T, k).astype(np.int64), int(dense.max()) + 1
            code = code * uniq.size + col.T[pick]
            size *= uniq.size
        flat = code.reshape(-1)
        if size <= 4 * flat.size + 1024:  # dense key range (a grid): mark, no sorting
            used = np.zeros(size, bool)
            used[flat] = True
            ids = np.cumsum(used) - 1
            inverse = ids[flat]
            rep = np.empty(int(ids[-1]) + 1, np.intp)
            rep[inverse] = np.arange(flat.size)
        else:
            _, rep, inverse = np.unique(flat, return_index=True, return_inverse=True)
            inverse = inverse.reshape(-1)
        c_of, box = np.divmod(rep, k)
        z = np.empty((rep.size, d))
        for j in range(d):
            z[:, j] = cand[j][box, choice[c_of, j]]
        if u_fixed is None:
            uu = None
        elif same_u:  # one input point for all boxes (an abstraction's input)
            uu = np.broadcast_to(u_fixed[:1], (rep.size, u_fixed.shape[1]))
        else:
            uu = u_fixed[box]
        vals = self._eval(z, uu)
        self.n_evaluations += rep.size
        return vals, inverse.reshape(T, k)

    def _cone_bounds(self, z_lo, z_hi, J_lo, J_hi, u_fixed, free):
        """Point bounds (3.10)-(3.11) of the boxes, the vertex values for the LP final step,
        and the smallest and largest value found per box; ``free``: the coordinates with
        several sample positions."""
        k, d = z_lo.shape
        width = z_hi - z_lo
        r = self.points_per_axis
        t1 = np.linspace(0.0, 1.0, r) if r > 1 else np.array([0.5])
        if free.size:
            grid = np.array(np.meshgrid(*([t1] * free.size), indexing="ij"))
            grid = grid.reshape(free.size, -1).T
        else:  # every box is a point: one evaluation
            grid = np.zeros((1, 0))
        fracs = []
        for t in grid:
            frac = np.zeros(d)
            frac[free] = t
            fracs.append(frac)
        # the LP uses the (affine) cones of the vertices; with one point per axis they are
        # not among the evaluation points
        lp_vertices = []
        if self.final == "lp" and free.size and r == 1:
            for b in (np.arange(2**free.size)[:, None] >> np.arange(free.size)) & 1:
                at_hi = np.zeros(d, bool)
                at_hi[free] = b.astype(bool)
                lp_vertices.append(at_hi)
        # the data points of the boxes, axis by axis: point c of box i is z_lo + frac_c *
        # width (and the LP vertices np.where(at_hi, z_hi, z_lo)), coordinate by coordinate
        cand, choice = [], np.zeros((len(fracs) + len(lp_vertices), d), np.intp)
        for j in range(d):
            ts = np.unique([f[j] for f in fracs])
            cols = [z_lo[:, j] + t * width[:, j] for t in ts]
            for c, f in enumerate(fracs):
                choice[c, j] = int(np.searchsorted(ts, f[j]))
            if lp_vertices:
                cols += [z_lo[:, j], z_hi[:, j]]
                for c, at_hi in enumerate(lp_vertices):
                    choice[len(fracs) + c, j] = len(ts) + int(at_hi[j])
            cand.append(np.stack(cols, axis=1))
        fvals, row = self._eval_shared(cand, choice, u_fixed)  # exact values f(p)
        pos_hi = np.maximum(J_hi, 0.0)  # rise of the upper cone towards the upper end
        neg_lo = np.maximum(-J_lo, 0.0)  # rise of the upper cone towards the lower end
        if _use_kernel(self.backend) and k:
            # the same arithmetic in C++ (cpp/ddma_cones.hpp), on all cores; identical bounds
            lower, upper = _core.cone_bounds(
                z_lo,
                z_hi,
                np.array(fracs, float).reshape(len(fracs), d),
                fvals,
                np.ascontiguousarray(row[: len(fracs)], dtype=np.int64),
                np.ascontiguousarray(pos_hi),
                np.ascontiguousarray(neg_lo),
            )
        else:
            upper = np.full((k, self.n_x), np.inf)
            lower = np.full((k, self.n_x), -np.inf)
            for c, frac in enumerate(fracs):
                p = z_lo + frac * width  # a data point of the box (exact value f(p))
                fp = fvals[row[c]]
                above, below = z_hi - p, p - z_lo  # room above and below p, per coordinate
                # eqs. (3.10)-(3.11): the cone of p is largest (smallest) at a vertex of the
                # box; per coordinate the vertex lies above or below p, whichever rises
                # (falls) more
                rise = np.maximum(above[:, None, :] * pos_hi, below[:, None, :] * neg_lo).sum(-1)
                fall = np.maximum(above[:, None, :] * neg_lo, below[:, None, :] * pos_hi).sum(-1)
                upper = np.minimum(upper, fp + rise)
                lower = np.maximum(lower, fp - fall)
        found_lo = np.full((k, self.n_x), np.inf)
        found_hi = np.full((k, self.n_x), -np.inf)
        for r_c in row:
            found_lo = np.minimum(found_lo, fvals[r_c])
            found_hi = np.maximum(found_hi, fvals[r_c])
        vals, verts = [], []
        for c, (t, frac) in enumerate(zip(grid, fracs)):
            if np.all((t == 0.0) | (t == 1.0)):
                vals.append(fvals[row[c]])
                verts.append(frac == 1.0)
        if self.final != "lp" or not free.size:
            return lower, upper, [], [], found_lo, found_hi
        if lp_vertices:
            vals = [fvals[row[c]] for c in range(len(fracs), row.shape[0])]
            verts = lp_vertices
        # the vertex values and positions for the LP final step (run by computed_box)
        return lower, upper, vals, verts, found_lo, found_hi

    def _lp(self, z_lo, z_hi, J_lo, J_hi, vals, verts, upper, lower):
        from ..numerics._box_lp import max_min_affine

        k, d = z_lo.shape
        V = len(vals)
        upper, lower = upper.copy(), lower.copy()
        for i in range(self.n_x):
            # upper cone of vertex v: f_i(v) + a . (z - v), a_j = J_hi (v_j low), J_lo (v_j high)
            a = np.array([np.where(h, J_lo[i], J_hi[i]) for h in verts])  # (V, d)
            b = np.array([np.where(h, J_hi[i], J_lo[i]) for h in verts])  # lower cones
            off_u = np.empty((k, V))
            off_l = np.empty((k, V))
            for c, h in enumerate(verts):
                v = np.where(h, z_hi, z_lo)
                off_u[:, c] = vals[c][:, i] - v @ a[c]
                off_l[:, c] = -(vals[c][:, i] - v @ b[c])
            upper[:, i] = max_min_affine(off_u, a, z_lo, z_hi, fallback=upper[:, i])
            lower[:, i] = -max_min_affine(off_l, -b, z_lo, z_hi, fallback=-lower[:, i])
        return upper, lower

    @property
    def guarantee(self) -> Guarantee:
        """What :meth:`box_image` is worth: a :class:`ddma.core.Guarantee` with claim
        ``ModelContainment`` (every value of :math:`f + W` on a box lies in its image), under
        :meth:`assumption`, from the thesis' growth cones (Prop. 7) and final step."""
        final = VERTEX_SOURCE if self.final == "vertices" else LP_SOURCE
        return Guarantee(
            ModelContainment(),
            assumptions=(self.assumption(),),
            sources=(CONE_SOURCE, final),
            note=f"the map is evaluated at {self.points_per_axis} points per axis of each box; "
            + CONE_NOTE,
        )

    def assumption(self, domain: str = "X times the inputs used") -> Assumption:
        """That the Jacobian bounds hold on ``domain`` (and W bounds the disturbance), as
        an :class:`ddma.core.Assumption`."""
        return Assumption(
            name="jacobian_bounds",
            statement="x+ in f(x, u) + [w_lo, w_hi] with f known and differentiable, "
            "df/dx in [A_lo, A_hi]"
            + (" and df/du in [B_lo, B_hi]" if self.B_lo is not None else "")
            + f" entrywise on {domain}"
            + (f"; bounds from: {self.origin}" if self.origin else ""),
            origin="given",
            parameters={
                "final": self.final,
                "points_per_axis": self.points_per_axis,
                "n_x": self.n_x,
            },
            certified=self.certified,
            source=CONE_SOURCE,
        )


def build_jacobian_bound_abstraction(
    image: JacobianBoundImage,
    X,
    inputs,
    cells,
    *,
    assume_invariant: bool = False,
    cells_may_leave_X: bool = False,
    system=None,
):
    """Grid abstraction of :math:`x^+ \\in f(x, u) + W` from Jacobian bounds: for each cell
    of a uniform grid of ``cells`` per axis of the box ``X`` (or a
    :class:`ddma.RectangularPartition`, :class:`ddma.AdaptiveBoxPartition` or
    :class:`ddma.BoxPartition` of exactly ``X``) and each input point of ``inputs``
    (p, n_u), the box :meth:`JacobianBoundImage.box_image` of the cell; the successors are the
    closed cells meeting it; a pair whose box leaves ``X`` is disabled (unless
    ``assume_invariant``, see :func:`ddma.methods.symbolic.build_box_abstraction`; with
    ``cells_may_leave_X`` the partition may stick out of ``X``, for example a centred grid,
    when the Jacobian bounds hold on all its cells). "x lies in the
    cell" is a feedback refinement relation from the concrete system to the result
    ([reissig2017feedback] Def. V.2, as in Thm. VIII.4 [elementary]). Returns a
    :class:`ddma.methods.symbolic.GridAbstraction` (accepted by :func:`ddma.safety`,
    :func:`ddma.reach_avoid` and :func:`safety_controller`).
    ``system``: the concrete (discrete-time) system record, the concrete side of
    :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`."""
    from .symbolic import build_box_abstraction

    srcs = (CONE_SOURCE, VERTEX_SOURCE if image.final == "vertices" else LP_SOURCE, FRR_DEF)
    domain = "X times the inputs used"
    if cells_may_leave_X and hasattr(cells, "cell_boxes"):
        domain = (
            f"the partition box [{np.round(cells.lo, 12).tolist()}, "
            f"{np.round(cells.hi, 12).tolist()}] (which contains X) times the inputs used"
        )
    return build_box_abstraction(
        image.box_image,
        X,
        inputs,
        cells,
        assume_invariant=assume_invariant,
        cells_may_leave_X=cells_may_leave_X,
        margin=image.margin,
        assumption=image.assumption(domain),
        how=(
            "box images from the growth cones of exact values of f at "
            f"{image.points_per_axis} points per axis of each cell (thesis Sec. 3.1.2, "
            f"final step {image.final!r})"
        ),
        sources=srcs,
        note=(
            CONE_NOTE + "; each state related to the cell that "
            "locates it gives the feedback refinement condition of Def. V.2 of "
            "reissig2017feedback for the shared input points [elementary]; "
            + (
                "X is invariant by assumption, so the part of a box outside X holds no successor"
                if assume_invariant
                else "pairs whose image leaves X are disabled (Def. V.2, Prop. VII.1 of "
                "reissig2017feedback) [elementary]"
            )
        ),
        system=system,
        method_name="ddma.jacobian_image",
    )


def safety_controller(abstraction, safe_lo, safe_hi):
    """Maximal safety controller for the box ``[safe_lo, safe_hi]`` on a
    :func:`build_jacobian_bound_abstraction` result (Tabuada 2009, Thm. 6.6; refinement by
    [reissig2017feedback] Thm. VI.3): the same construction as
    :func:`ddma.methods.mixed_monotone.safety_controller`, which it calls."""
    from .mixed_monotone import safety_controller as _sc

    return _sc(abstraction, safe_lo, safe_hi)
