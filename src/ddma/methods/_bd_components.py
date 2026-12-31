"""One-output building blocks of :class:`ddma.BoundedDerivativeModel`.

Each component learns, on a rectangular partition of its input coordinates z, interval
bounds of f_i(z) + [w_lo, w_hi] per cell, for a scalar function f_i whose partial
derivatives lie in [J_lo_j, J_hi_j]. Data are pairs (z_k, y_k) with
y_k in f_i(z_k) + [w_lo, w_hi]. Thesis, Chapter 3 (Section 3.4 numbers the approaches).

* :class:`SignMatrixComponent` (approaches 2 and 3, "All matrix" and "Lin + Mono").
  For every slope vector a with a_j in {min(J_lo_j, 0), max(J_hi_j, 0)}, the function
  h = f_i - a . z is monotone: non-decreasing in z_j when a_j is the lower choice,
  non-increasing when it is the upper one (Remark 5: a coordinate flip). Its
  simulating map sigma_a is learned from y_k - a . z_k, and f_i + D lies in
  a . z + sigma_a for every a (Prop. 9, all matrices). Final step: "box" takes
  the intersection of the interval hulls per cell (eqs. 3.8-3.9), "lp" the interval
  hull of the intersection (eqs. 3.6-3.7).

* :class:`GrowthComponent` (approaches 4 and 5, "Growth" and "Lin + Growth").
  Every data point gives the growth cone (Def. 8)

      y_k - theta + phi_lo(z - z_k)  <=  f_i(z) + d  <=  y_k + theta + phi_hi(z - z_k),
      phi_hi(t) = sum_j max(J_hi_j t_j, J_lo_j t_j),  phi_lo(t) = sum_j min(...),

  theta = w_hi - w_lo. The tightest bounds at the grid vertices (eqs. 3.20-3.21) are
  computed exactly: each point is written to the 2^n vertices of its cell, then a
  running min/max along every axis spreads it over the grid. This is the fixed point
  of Prop. 11 (thesis Sec. 3.1.2, eqs. (3.22)-(3.23), Algorithm 1), reached in one pass
  per axis because phi is a sum of one-dimensional
  terms, each linear on either side of 0 (cost O(|K| 2^n + |V| n), cf. Prop. 12).
  Cell bounds then follow from the vertex values: "box" = eqs. 3.26-3.27,
  "lp" = eqs. 3.24-3.25 (the slopes are those of the cone from each vertex, which are
  fixed inside the cell). :meth:`GrowthComponent.update_local` is the windowed update
  of Section 3.2 (Prop. 13).
"""

from __future__ import annotations

import itertools

import numpy as np

from .._deprecation import deprecated_attribute, renamed_keywords
from ..numerics._box_lp import max_min_affine
from .partitioned import PartitionedSimulatingMap, _core

__all__ = ["SignMatrixComponent", "GrowthComponent", "sign_patterns"]


@renamed_keywords(g_lo="J_lo", g_hi="J_hi")
def sign_patterns(J_lo, J_hi, which: str = "all"):
    """Slope vectors a (L, n) and sign patterns s (L, n) of the monotone transforms.

    ``which="all"``: every combination (2^n, less for coordinates with J_lo = J_hi = 0,
    which get one choice a_j = 0, s_j = 0). ``which="two"``: only the all-lower and
    all-upper choices (approach 1).
    """
    J_lo, J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
    choices = []
    for lo, hi in zip(J_lo, J_hi):
        if lo == 0.0 and hi == 0.0:
            choices.append([(0.0, 0)])
        else:
            choices.append([(min(lo, 0.0), 1), (max(hi, 0.0), -1)])
    if which == "two":
        combos = [tuple(c[0] for c in choices), tuple(c[-1] for c in choices)]
        combos = list(dict.fromkeys(combos))
    elif which == "all":
        combos = list(itertools.product(*choices))
    else:
        raise ValueError("which must be 'all' or 'two'")
    a = np.array([[c[0] for c in combo] for combo in combos], float)
    s = np.array([[c[1] for c in combo] for combo in combos], np.int8)
    return a, s


def _grid_corners(partition):
    lo, hi = partition.grid_bounds()
    return lo, hi


def _check_bounds(J_lo, J_hi):
    J_lo = np.asarray(J_lo, float).ravel()
    J_hi = np.asarray(J_hi, float).ravel()
    if J_lo.shape != J_hi.shape or np.any(J_lo > J_hi):
        raise ValueError("derivative bounds must satisfy J_lo <= J_hi")
    if not (np.all(np.isfinite(J_lo)) and np.all(np.isfinite(J_hi))):
        raise ValueError("derivative bounds must be finite")
    return J_lo, J_hi


class SignMatrixComponent:
    """Approaches 2 ("box") and 3 ("lp"); approach 1 with ``which="two"``."""

    # deprecated names (roadmap M1.6)
    g_lo = deprecated_attribute("g_lo", "J_lo")
    g_hi = deprecated_attribute("g_hi", "J_hi")
    d_lo = deprecated_attribute("d_lo", "w_lo")
    d_hi = deprecated_attribute("d_hi", "w_hi")

    @renamed_keywords(g_lo="J_lo", g_hi="J_hi", d_lo="w_lo", d_hi="w_hi")
    def __init__(
        self,
        partition,
        J_lo,
        J_hi,
        w_lo,
        w_hi,
        final="box",
        which="all",
        backend="auto",
        compact=False,
    ):
        self.partition = partition
        self.J_lo, self.J_hi = _check_bounds(J_lo, J_hi)
        self.w_lo, self.w_hi = float(w_lo), float(w_hi)
        self.final = final
        self.slopes, self.signs = sign_patterns(self.J_lo, self.J_hi, which)
        self.backend, self.compact = backend, compact
        self.map = None
        self.lower = self.upper = None

    @property
    def n_patterns(self) -> int:
        return self.slopes.shape[0]

    def update(self, Z, y):
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        self._absorb(self._fit(Z, y))

    def update_sides(self, Z_up, y_up, Z_lo, y_lo):
        """Add data whose upper bounds come from the points ``(Z_up, y_up)`` and whose lower
        bounds come from ``(Z_lo, y_lo)`` (readings with an error, R-0206)."""
        new = self._fit(Z_up, y_up)
        new.lower = self._fit(Z_lo, y_lo).lower
        self._absorb(new)

    def _fit(self, Z, y):
        """The maps of all patterns from the data (Z, y) alone."""
        L = self.n_patterns
        return PartitionedSimulatingMap.from_data(
            Z,
            y[:, None] - Z @ self.slopes.T,
            self.partition,
            np.full(L, self.w_lo),
            np.full(L, self.w_hi),
            signs=self.signs,
            backend=self.backend,
            compact=self.compact,
            record=False,
        )

    def _absorb(self, new):
        self.map = new if self.map is None else self.map.intersect_(new)
        self._finalize()

    def _finalize(self):
        clo, chi = _grid_corners(self.partition)  # (*shape, n)
        a = self.slopes  # (L, n)
        # interval of a . z over each cell, per pattern: (*shape, L)
        az_lo = np.einsum("...j,lj->...l", clo, np.maximum(a, 0)) + np.einsum(
            "...j,lj->...l", chi, np.minimum(a, 0)
        )
        az_hi = np.einsum("...j,lj->...l", chi, np.maximum(a, 0)) + np.einsum(
            "...j,lj->...l", clo, np.minimum(a, 0)
        )
        s_lo = self.map.lower.astype(float)
        s_hi = self.map.upper.astype(float)
        with np.errstate(invalid="ignore"):
            upper = np.min(az_hi + s_hi, axis=-1)
            lower = np.max(az_lo + s_lo, axis=-1)
        if self.final == "lp":
            shape, n = self.partition.shape, self.partition.ndim
            lo2, hi2 = clo.reshape(-1, n), chi.reshape(-1, n)
            upper = max_min_affine(
                s_hi.reshape(-1, self.n_patterns), a, lo2, hi2, upper.ravel()
            ).reshape(shape)
            lower = -max_min_affine(
                -s_lo.reshape(-1, self.n_patterns), -a, lo2, hi2, -lower.ravel()
            ).reshape(shape)
            if self.upper is not None:
                # the earlier bounds stay valid on more data; a re-solved LP is exact only
                # up to the solver's accuracy and falls back to the box bound on failure,
                # so keep the tighter of the two (more data never loosen the model, CR-11)
                upper = np.minimum(upper, self.upper)
                lower = np.maximum(lower, self.lower)
        self.lower, self.upper = lower, upper


class GrowthComponent:
    """Approaches 4 ("box") and 5 ("lp"): growth cones evaluated at the grid vertices.

    ``local`` (optional) intersects the result with a map built directly from the cones
    of some data points, evaluated on each cell (max of the cone over the cell's
    vertices): ``"cell"`` uses the points inside the cell, ``"slab"`` the points whose
    coordinate lies in the cell's range on at least one axis. With ``"slab"`` the
    bounds are at least as tight as min over all data of the max of the cone over the
    cell's vertices (eqs. 3.10-3.11): a point outside the slabs is dominated by the
    vertex values, because a vertex of the cell lies between it and the cell on every
    axis. Cost per point: O(n) for "cell", O(sum_j |Q| / K_j) for "slab" (NumPy); the
    compiled kernel computes both in O(n 3^n) per point plus O(|Q| n 3^n), independent
    of the slab size.

    ``backend``: "auto" (compiled kernel for batch fits if installed, else NumPy), "cpp"
    or "numpy". Same model either way (equal up to floating-point rounding, ~1e-15
    relative).
    """

    # deprecated names (roadmap M1.6)
    g_lo = deprecated_attribute("g_lo", "J_lo")
    g_hi = deprecated_attribute("g_hi", "J_hi")
    d_lo = deprecated_attribute("d_lo", "w_lo")
    d_hi = deprecated_attribute("d_hi", "w_hi")

    @renamed_keywords(g_lo="J_lo", g_hi="J_hi", d_lo="w_lo", d_hi="w_hi")
    def __init__(self, partition, J_lo, J_hi, w_lo, w_hi, final="box", local=None, backend="auto"):
        self.partition = partition
        self.J_lo, self.J_hi = _check_bounds(J_lo, J_hi)
        self.w_lo, self.w_hi = float(w_lo), float(w_hi)
        self.theta = self.w_hi - self.w_lo
        self.final = final
        vshape = tuple(e.size for e in partition.edges)
        self.v_upper = np.full(vshape, np.inf)  # tightest bounds of f_i + D at vertices
        self.v_lower = np.full(vshape, -np.inf)
        self.lower = np.full(partition.shape, -np.inf)
        self.upper = np.full(partition.shape, np.inf)
        if local not in (None, "cell", "slab"):
            raise ValueError("local must be None, 'cell' or 'slab'")
        self.local = local
        if backend not in ("auto", "cpp", "numpy"):
            raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
        if backend == "cpp" and _core is None:
            raise RuntimeError("compiled kernel ddma._core is not installed")
        self.backend = backend
        if local is not None:
            self.loc_upper = np.full(partition.shape, np.inf)
            self.loc_lower = np.full(partition.shape, -np.inf)
        n = partition.ndim
        self._corners = np.array(list(itertools.product((0, 1), repeat=n)), np.intp)

    # -------------------------------------------------------------- cone helpers
    def _phi(self, dz):
        hi = np.maximum(self.J_hi * dz, self.J_lo * dz).sum(axis=-1)
        lo = np.minimum(self.J_hi * dz, self.J_lo * dz).sum(axis=-1)
        return lo, hi

    def _cells(self, Z):
        idx = np.empty(Z.shape, np.intp)
        for j, e in enumerate(self.partition.edges):
            idx[:, j] = np.clip(self.partition.search(j, Z[:, j], "right") - 1, 0, e.size - 2)
        return idx

    def _axis_terms(self, z, j, first, last):
        """Max / min over the two edges of each cell first..last on axis j of the cone
        terms phi_hi_j(e - z), phi_lo_j(e - z), for points z (N,). Returns (N, cells)."""
        e = self.partition.edges[j][first : last + 2]
        t = e[None, :] - z[:, None]
        gl, gh = self.J_lo[j], self.J_hi[j]
        ph = np.maximum(gh * t, gl * t)
        pl = np.minimum(gh * t, gl * t)
        return np.maximum(ph[:, :-1], ph[:, 1:]), np.minimum(pl[:, :-1], pl[:, 1:])

    def point_bounds(self, Z) -> tuple:
        """``(lo, hi)`` of f_i(z) + [w_lo, w_hi] at the rows ``z`` of ``Z``, points of the grid's
        box: the growth cones from the vertices of the cell of z (the constraints of eqs. 3.24-3.25
        with the vertex values of eqs. 3.20-3.21), cut with the bounds of the cell."""
        Z = np.atleast_2d(np.asarray(Z, float))
        cell = self._cells(Z)
        at = tuple(cell.T)
        lo, hi = self.lower[at].copy(), self.upper[at].copy()
        for b in self._corners:
            vi = cell + b
            v = np.stack([e[vi[:, j]] for j, e in enumerate(self.partition.edges)], axis=1)
            p_lo, p_hi = self._phi(Z - v)
            vi = tuple(vi.T)
            np.minimum(hi, self.v_upper[vi] + p_hi, out=hi)
            np.maximum(lo, self.v_lower[vi] + p_lo, out=lo)
        return lo, hi

    @property
    def _use_cpp(self) -> bool:
        return self.backend != "numpy" and _core is not None

    def _local_update(self, Z, y, block=None, extra=0.0):
        """Min/max-scatter the per-cell cone bounds of the points into loc_upper/lower.
        ``extra`` (blocks only): how much looser the points are on both sides."""
        P = self.partition
        if block is None and self._use_cpp:
            lo, up = _core.growth_local(
                Z, y, P.edges, self.J_lo, self.J_hi, self.theta, self.local == "slab"
            )
            np.minimum(self.loc_upper, up, out=self.loc_upper)
            np.maximum(self.loc_lower, lo, out=self.loc_lower)
            return
        n = P.ndim
        K = np.array(P.shape)
        first, last = (np.zeros(n, np.intp), K - 1) if block is None else block
        cshape = tuple(int(b - a + 1) for a, b in zip(first, last))
        sl = tuple(slice(first[j], last[j] + 1) for j in range(n))
        lu, ll = self.loc_upper[sl], self.loc_lower[sl]  # views
        cells = self._cells(Z) - first  # cell index relative to the block
        inside = np.all((cells >= 0) & (cells < np.array(cshape)), axis=1)
        Z, y, cells = Z[inside], y[inside], cells[inside]
        if Z.shape[0] == 0:
            return
        terms = [self._axis_terms(Z[:, j], j, first[j], last[j]) for j in range(n)]
        base_u = y + (self.theta + extra)
        base_l = y - (self.theta + extra)
        if self.local == "cell":
            tu = base_u + sum(terms[j][0][np.arange(len(y)), cells[:, j]] for j in range(n))
            tl = base_l + sum(terms[j][1][np.arange(len(y)), cells[:, j]] for j in range(n))
            flat = np.ravel_multi_index(tuple(cells.T), cshape)
            fu, fl = lu.reshape(-1).copy(), ll.reshape(-1).copy()
            np.minimum.at(fu, flat, tu)
            np.maximum.at(fl, flat, tl)
            lu[...] = fu.reshape(cshape)
            ll[...] = fl.reshape(cshape)
            return
        # slabs: for axis j, all cells of the block with index_j = cell_j of the point
        other = int(np.prod(cshape))
        chunk = max(1, 5_000_000 // max(1, other))
        for j in range(n):
            for s0 in range(0, len(y), chunk):
                r = slice(s0, s0 + chunk)
                N = len(y[r])
                ix = np.arange(N)
                vu = base_u[r] + terms[j][0][r][ix, cells[r, j]]
                vl = base_l[r] + terms[j][1][r][ix, cells[r, j]]
                shp_u, shp_l = vu.reshape(N, *([1] * n)), vl.reshape(N, *([1] * n))
                for i in range(n):
                    if i == j:
                        continue
                    sh = [N] + [1] * n
                    sh[1 + i] = cshape[i]
                    shp_u = shp_u + terms[i][0][r].reshape(sh)
                    shp_l = shp_l + terms[i][1][r].reshape(sh)
                # shp_*: (N, ..., 1 on axis j, ...); reduce per slab index along axis j
                for c in np.unique(cells[r, j]):
                    m = cells[r, j] == c
                    idx = [slice(None)] * n
                    idx[j] = slice(int(c), int(c) + 1)
                    idx = tuple(idx)
                    np.minimum(lu[idx], shp_u[m].min(axis=0), out=lu[idx])
                    np.maximum(ll[idx], shp_l[m].max(axis=0), out=ll[idx])

    # -------------------------------------------------------------- full fit
    def vertex_values(self, Z, y):
        """Exact bounds at all vertices from the data (Z, y) alone (eqs. 3.20-3.21)."""
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        P = self.partition
        if self._use_cpp:
            return _core.growth_vertices(Z, y, P.edges, self.J_lo, self.J_hi, self.theta)
        vshape = self.v_upper.shape
        up = np.full(int(np.prod(vshape)), np.inf)
        lo = np.full(up.size, -np.inf)
        cell = self._cells(Z)
        for b in self._corners:
            vi = cell + b
            v = np.stack([e[vi[:, j]] for j, e in enumerate(P.edges)], axis=1)
            plo, phi = self._phi(v - Z)
            flat = np.ravel_multi_index(tuple(vi.T), vshape)
            np.minimum.at(up, flat, y + self.theta + phi)
            np.maximum.at(lo, flat, y - self.theta + plo)
        up, lo = up.reshape(vshape), lo.reshape(vshape)
        for j, e in enumerate(P.edges):
            sh = [1] * len(vshape)
            sh[j] = e.size
            e = e.reshape(sh)
            gl, gh = self.J_lo[j], self.J_hi[j]
            # upper: forward (moving up costs J_hi per unit), backward (-J_lo per unit)
            w = up - gh * e
            np.minimum.accumulate(w, axis=j, out=w)
            np.minimum(up, w + gh * e, out=up)
            w = np.flip(up - gl * e, j)
            np.minimum.accumulate(w, axis=j, out=w)
            np.minimum(up, np.flip(w, j) + gl * e, out=up)
            # lower: forward (+J_lo per unit), backward (-J_hi per unit)
            w = lo - gl * e
            np.maximum.accumulate(w, axis=j, out=w)
            np.maximum(lo, w + gl * e, out=lo)
            w = np.flip(lo - gh * e, j)
            np.maximum.accumulate(w, axis=j, out=w)
            np.maximum(lo, np.flip(w, j) + gh * e, out=lo)
        return lo, up

    #: batches up to this size use the per-point path of :meth:`update` (same result)
    FAST_BATCH = 32

    def update(self, Z, y):
        """Add data. Exact: equals a refit on all data seen so far.

        Small batches (online use, one measurement at a time) evaluate each new cone
        directly at all vertices and on its slabs, which gives the same vertex values as
        :meth:`vertex_values` without the running min/max sweeps."""
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        self._absorb(Z, y)
        self._finalize()

    def update_sides(self, Z_up, y_up, Z_lo, y_lo):
        """Add data whose upper bounds come from the points ``(Z_up, y_up)`` and whose lower
        bounds come from ``(Z_lo, y_lo)`` (readings with an error, R-0206)."""
        for Z, y, other in (
            (Z_up, y_up, ("v_lower", "loc_lower")),
            (Z_lo, y_lo, ("v_upper", "loc_upper")),
        ):
            keep = {a: getattr(self, a).copy() for a in other if hasattr(self, a)}
            self._absorb(Z, y)
            for a, v in keep.items():
                setattr(self, a, v)
        self._finalize()

    def _absorb(self, Z, y):
        """Tighten the vertex values (and local bounds) with the data, without the final
        step."""
        if y.size <= self.FAST_BATCH:
            for z, yk in zip(Z, y):
                self._add_point(z, float(yk))
        else:
            lo, up = self.vertex_values(Z, y)
            np.minimum(self.v_upper, up, out=self.v_upper)
            np.maximum(self.v_lower, lo, out=self.v_lower)
            if self.local is not None:
                self._local_update(Z, y)

    def _add_point(self, z, y):
        """One point: its cone at every vertex (separable outer sum) and on its slabs."""
        P = self.partition
        n = P.ndim
        up = y + self.theta
        lo = y - self.theta
        cu, cl = [], []
        for j, e in enumerate(P.edges):
            t = e - z[j]
            sh = [1] * n
            sh[j] = e.size
            up = up + np.maximum(self.J_hi[j] * t, self.J_lo[j] * t).reshape(sh)
            lo = lo + np.minimum(self.J_hi[j] * t, self.J_lo[j] * t).reshape(sh)
            if self.local is not None:
                tu, tl = self._axis_terms(z[j : j + 1], j, 0, e.size - 2)
                cu.append(tu[0])
                cl.append(tl[0])
        np.minimum(self.v_upper, up, out=self.v_upper)
        np.maximum(self.v_lower, lo, out=self.v_lower)
        if self.local is None:
            return
        cell = self._cells(z[None])[0]
        if self.local == "cell":
            idx = tuple(cell)
            self.loc_upper[idx] = min(
                self.loc_upper[idx], y + self.theta + sum(cu[j][cell[j]] for j in range(n))
            )
            self.loc_lower[idx] = max(
                self.loc_lower[idx], y - self.theta + sum(cl[j][cell[j]] for j in range(n))
            )
            return
        for j in range(n):  # slab j: all cells whose index on axis j is the point's
            su = y + self.theta + cu[j][cell[j]]
            sl_ = y - self.theta + cl[j][cell[j]]
            for i in range(n):
                if i != j:
                    sh = [1] * n
                    sh[i] = cu[i].size
                    su = su + cu[i].reshape(sh)
                    sl_ = sl_ + cl[i].reshape(sh)
            idx = [slice(None)] * n
            idx[j] = slice(int(cell[j]), int(cell[j]) + 1)
            idx = tuple(idx)
            np.minimum(self.loc_upper[idx], su, out=self.loc_upper[idx])
            np.maximum(self.loc_lower[idx], sl_, out=self.loc_lower[idx])

    # -------------------------------------------------------------- final step
    def _finalize(self, block=None):
        """Cell bounds from vertex values, on all cells or on a block of cells.

        ``block`` = (first, last) cell index arrays (inclusive)."""
        P = self.partition
        n = P.ndim
        if block is None:
            first, last = np.zeros(n, np.intp), np.array(P.shape) - 1
        else:
            first, last = block
        cshape = tuple(int(b - a + 1) for a, b in zip(first, last))
        if block is None and self.final == "box":
            self._finalize_full_box()
            return
        h = []
        clo = []
        for j, e in enumerate(P.edges):
            sh = [1] * n
            sh[j] = cshape[j]
            seg = e[first[j] : last[j] + 2]
            h.append(np.diff(seg).reshape(sh))
            clo.append(seg[:-1].reshape(sh))
        gl, gh = self.J_lo, self.J_hi
        upper = np.full(cshape, np.inf)
        lower = np.full(cshape, -np.inf)
        offs_u, offs_l = [], []
        for b in self._corners:
            sl = tuple(slice(first[j] + b[j], last[j] + b[j] + 1) for j in range(n))
            vu, vl = self.v_upper[sl], self.v_lower[sl]
            ru = sum(np.maximum(0.0, (gh[j] if b[j] == 0 else -gl[j]) * h[j]) for j in range(n))
            rl = sum(np.minimum(0.0, (gl[j] if b[j] == 0 else -gh[j]) * h[j]) for j in range(n))
            with np.errstate(invalid="ignore"):
                np.minimum(upper, vu + ru, out=upper)
                np.maximum(lower, vl + rl, out=lower)
            if self.final == "lp":
                # cone from vertex v, inside the cell: slope J_hi_j (upper) / J_lo_j (lower)
                # where v_j is the lower edge, the other bound where it is the upper edge
                su = np.where(b == 0, gh, gl)
                sl_ = np.where(b == 0, gl, gh)
                vcoord = [clo[j] + b[j] * h[j] for j in range(n)]
                offs_u.append(vu - sum(su[j] * vcoord[j] for j in range(n)))
                offs_l.append(vl - sum(sl_[j] * vcoord[j] for j in range(n)))
        if self.final == "lp":
            lo_c = np.stack(np.broadcast_arrays(*clo), axis=-1).reshape(-1, n)
            hi_c = lo_c + np.stack(np.broadcast_arrays(*h), axis=-1).reshape(-1, n)
            su = np.where(self._corners == 0, gh, gl)
            sl_ = np.where(self._corners == 0, gl, gh)
            ou = np.stack([o.ravel() for o in offs_u], axis=1)
            ol = np.stack([o.ravel() for o in offs_l], axis=1)
            upper = max_min_affine(ou, su, lo_c, hi_c, upper.ravel()).reshape(cshape)
            lower = -max_min_affine(-ol, -sl_, lo_c, hi_c, -lower.ravel()).reshape(cshape)
        sl = tuple(slice(first[j], last[j] + 1) for j in range(n))
        if self.final == "lp":
            # as in SignMatrixComponent._finalize: never looser than the earlier bounds
            upper = np.minimum(upper, self.upper[sl])
            lower = np.maximum(lower, self.lower[sl])
        if self.local is not None:
            upper = np.minimum(upper, self.loc_upper[sl])
            lower = np.maximum(lower, self.loc_lower[sl])
        self.upper[sl] = upper
        self.lower[sl] = lower

    def _finalize_full_box(self):
        """Same as ``_finalize()`` with the box final step on all cells, with the per-corner
        offsets (which depend only on the grid and the slopes) computed once."""
        P = self.partition
        n = P.ndim
        if getattr(self, "_full_box_cache", None) is None:
            h = []
            for j, e in enumerate(P.edges):
                sh = [1] * n
                sh[j] = e.size - 1
                h.append(np.diff(e).reshape(sh))
            gl, gh = self.J_lo, self.J_hi
            cache = []
            for b in self._corners:
                sl = tuple(slice(int(b[j]), int(b[j]) + P.shape[j]) for j in range(n))
                ru = sum(np.maximum(0.0, (gh[j] if b[j] == 0 else -gl[j]) * h[j]) for j in range(n))
                rl = sum(np.minimum(0.0, (gl[j] if b[j] == 0 else -gh[j]) * h[j]) for j in range(n))
                cache.append((sl, np.broadcast_to(ru, P.shape), np.broadcast_to(rl, P.shape)))
            self._full_box_cache = cache
        upper = np.full(P.shape, np.inf)
        lower = np.full(P.shape, -np.inf)
        with np.errstate(invalid="ignore"):
            for sl, ru, rl in self._full_box_cache:
                np.minimum(upper, self.v_upper[sl] + ru, out=upper)
                np.maximum(lower, self.v_lower[sl] + rl, out=lower)
        if self.local is not None:
            np.minimum(upper, self.loc_upper, out=upper)
            np.maximum(lower, self.loc_lower, out=lower)
        self.upper[...] = upper
        self.lower[...] = lower

    # -------------------------------------------------------------- local update
    def update_local(self, Z, y, window, extra=None):
        """Windowed update (Section 3.2, Prop. 13): each new point tightens the vertex
        values of the cells within ``window`` cells of its own cell (per axis), and only
        those cells are recomputed. Sound, cheaper than :meth:`update`, and never
        tighter than it. ``extra`` (one number per point): how much further the value may have
        moved up or down since it was measured (R-0248)."""
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        P = self.partition
        n = P.ndim
        w = np.broadcast_to(np.asarray(window, np.intp), (n,))
        K = np.array(P.shape)
        cells = self._cells(Z)
        changed = []
        extra = np.zeros(y.size) if extra is None else np.asarray(extra, float)
        for z, yk, c, e in zip(Z, y, cells, extra):
            theta = self.theta + e
            first = np.maximum(c - w, 0)
            last = np.minimum(c + w, K - 1)
            changed.append((first, last))
            axes = [P.edges[j][first[j] : last[j] + 2] for j in range(n)]
            V = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            plo, phi = self._phi(V - z)
            sl = tuple(slice(first[j], last[j] + 2) for j in range(n))
            np.minimum(self.v_upper[sl], yk + theta + phi, out=self.v_upper[sl])
            np.maximum(self.v_lower[sl], yk - theta + plo, out=self.v_lower[sl])
            if self.local is not None:
                self._local_update(z[None], np.array([yk]), (first, last), e)
            self._finalize((first, last))
        return changed
