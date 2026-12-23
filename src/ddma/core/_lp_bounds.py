"""Upper bounds of linear functions on a polyhedron that are proven, not only computed.

For :math:`X = \\{x : \\mathsf{H} x \\le \\mathsf{k}, \\mathsf{H}_= x = \\mathsf{k}_=\\}` and a
direction :math:`d`, every :math:`y \\ge 0` and every :math:`\\mu` give, with
:math:`r = d - \\mathsf{H}^\\top y - \\mathsf{H}_=^\\top \\mu`,

.. math:: d^\\top x \\le y^\\top \\mathsf{k} + \\mu^\\top \\mathsf{k}_= + r^\\top x
          \\qquad \\text{for all } x \\in X

(`guilbeau2017review`, eqs. (2) and (5), a review of safe bounds from floating-point solvers;
[elementary: linear programming duality]). A linear program proposes :math:`y, \\mu`; the right
side is evaluated on the data, so an inaccurate solver can make a bound larger, never too
small. The source evaluates in interval arithmetic or with directed rounding; here all
numbers are exact fractions, and only the result is rounded, upwards.

The term :math:`r^\\top x` needs bounds of the coordinates. The source assumes them, and
`keil2006computational`, Thm. 2, asks for :math:`r_j = 0` where there is none on either
side. Here they are themselves among the bounds asked for, and are found together. Let the
coordinates :math:`G` have proposals for both :math:`\\pm e_j` whose remainders vanish
outside :math:`G`. With :math:`R_{ji}` the larger :math:`|r_i|` of the two and :math:`v_j \\ge
0` at least the two constants, every :math:`x \\in X` has :math:`|x| \\le v + R |x|` on
:math:`G`. If a vector :math:`z > 0` has :math:`R z < z` and :math:`v + R z \\le z`, then
:math:`|x| \\le z` [elementary: let :math:`t = \\max_j |x_j| / z_j`, attained at :math:`j`, and
suppose :math:`t > 1`. Then :math:`t z_j \\le v_j + t (R z)_j \\le z_j + (t - 1)(R z)_j`, so
:math:`(t - 1) z_j \\le (t - 1)(R z)_j`, against :math:`R z < z`]. No bound on :math:`X` has to
be known before. ddma has not found this step in a source.
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction

import numpy as np

__all__ = ["fixed_by_equations", "largest_on_points", "proven_empty", "upper_bounds"]

#: a bound further than this above the solver's own value (relative, at least 1) is tried again
_GAP = 1e-7
#: right sides all below this are near the solver's absolute tolerance (1e-7)
_SMALL = 1e-4
#: coefficients below this (or above its inverse) are near those the solver drops or refuses
_ROUGH = 1e-7
#: remainders below this (relative) are of rounding size
_TINY = 1e-13
#: right sides beyond this many units are cut in the proposals for an emptiness proof
_FAR = 1e8


def _up(q: Fraction) -> float:
    """The smallest float at least ``q``."""
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q > 0 else -np.finfo(float).max
    if math.isinf(f):  # pragma: no cover - float(Fraction) raises instead
        return f
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)


class _Rows:
    """The rows of the polyhedron as floats, scaled floats and fractions."""

    def __init__(self, H, k, H_eq, k_eq):
        self.H, self.k, self.H_eq, self.k_eq = H, k, H_eq, k_eq
        self.m, self.n = H.shape
        self.M = np.vstack([H, H_eq])
        self.b = np.concatenate([k, k_eq])
        self._scaled = None

    @functools.cached_property
    def exact(self):
        """Per row its non-zero entries as (coordinate, fraction)."""
        return [[(int(j), Fraction(float(r[j]))) for j in np.flatnonzero(r)] for r in self.M]

    @functools.cached_property
    def rhs(self):
        return [Fraction(float(v)) for v in self.b]

    def scaled(self):
        """Powers of two ``(row, col, size)`` that bring the entries of ``M`` and ``b`` near 1
        (rows and columns in turn divided by the geometric mean of their extreme entries), and
        the scaled data; empty when the numbers leave the range of floats. HiGHS drops entries
        below 1e-9 and has absolute tolerances."""
        if self._scaled is None:
            A = np.abs(self.M)
            A[A == 0] = np.nan
            row, col = np.zeros(A.shape[0]), np.zeros(self.n)
            L = np.log2(A) if A.size else A

            def middle(B, axis):
                some = ~np.all(np.isnan(B), axis=axis)
                out = np.zeros(some.size)
                part = B[some] if axis == 1 else B[:, some]
                if part.size:
                    out[some] = 0.5 * (np.nanmin(part, axis=axis) + np.nanmax(part, axis=axis))
                return out

            for _ in range(10):
                row = -middle(L + col[None, :], 1)
                col = -middle(L + row[:, None], 0)
            row, col = np.round(row), np.round(col)
            with np.errstate(over="ignore"):
                M = np.ldexp(np.ldexp(self.M, row[:, None].astype(int)), col[None, :].astype(int))
                b = np.ldexp(self.b, row.astype(int))
            top = np.abs(b).max(initial=0.0)
            if np.isfinite(top) and np.all(np.isfinite(M)):
                size = int(np.round(np.log2(top))) if top > 0 else 0
                self._scaled = M, np.ldexp(b, -size), row.astype(int), col.astype(int)
            else:
                self._scaled = ()
        return self._scaled


def _solve(rows: _Rows, d, scaled: bool):
    """Multipliers of :math:`\\max d^\\top x` as (state, y, value): state "optimal", "none"
    (unbounded, or no answer that helps) or "failed: ..."."""
    from scipy.optimize import linprog

    m = rows.m
    if scaled:
        if not rows.scaled():
            return "none", None, None
        M, b, row, col = rows.scaled()
        with np.errstate(over="ignore"):
            c = np.ldexp(d, col)
        if not np.all(np.isfinite(c)):
            return "none", None, None
        shift = int(np.round(np.log2(np.abs(c).max()))) if np.any(c) else 0
        c = np.ldexp(c, -shift)
    else:
        M, b, c = rows.M, rows.b, d
    kw = {}
    if m:
        kw["A_ub"], kw["b_ub"] = M[:m], b[:m]
    if len(b) > m:
        kw["A_eq"], kw["b_eq"] = M[m:], b[m:]
    res = linprog(-c, bounds=[(None, None)] * rows.n, method="highs", **kw)
    if res.status == 0:
        y = np.zeros(len(b))
        if m:
            y[:m] = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
        if len(b) > m:
            y[m:] = -np.asarray(res.eqlin.marginals, float)
        if scaled:
            y = np.ldexp(y, row + shift)
        if np.all(np.isfinite(y)):
            return "optimal", y, (None if scaled else -float(res.fun))
    if res.status in (0, 2, 3) or "unbounded or infeasible" in str(res.message).lower():
        return "none", None, None
    return f"failed: {res.message}", None, None


def _evaluate(rows: _Rows, d, y):
    """``(v, r)`` in exact arithmetic for the multipliers ``y`` (floats or fractions):
    :math:`d^\\top x \\le v + r^\\top x` on the polyhedron; ``r`` as a dict without zeros."""
    v = Fraction(0)
    r = {int(j): Fraction(float(d[j])) for j in np.flatnonzero(d)}
    for i, yi in enumerate(y):
        if yi == 0:
            continue
        yi = Fraction(yi)
        v += yi * rows.rhs[i]
        for j, a in rows.exact[i]:
            r[j] = r.get(j, 0) - yi * a
    return v, {j: q for j, q in r.items() if q != 0}


def _without_remainder(rows: _Rows, d, y, use=None):
    """Multipliers near ``y`` with remainder exactly zero (Gaussian elimination in fractions
    on the rows ``use``, default those with a multiplier that is not tiny), or ``None``. Needed
    where a coordinate has no bound: there any remainder, however small, gives no bound at
    all."""
    y = [Fraction(float(v)) for v in y]
    if use is None:
        top = max((abs(v) for v in y), default=Fraction(0))
        use = [i for i, v in enumerate(y) if i >= rows.m or v > top * Fraction(1, 10**9)]
    use = list(use)
    use.sort(key=lambda i: -abs(y[i]))
    y = [v if i in set(use) else Fraction(0) for i, v in enumerate(y)]
    _, r = _evaluate(rows, d, y)
    # unknown changes z of the multipliers in use: sum_i z_i a_i = r, one equation per coordinate
    entries = [dict(rows.exact[i]) for i in use]
    T = [[e.get(j, Fraction(0)) for e in entries] + [r.get(j, Fraction(0))] for j in range(rows.n)]
    pivots, at = [], 0
    for c in range(len(use)):
        p = next((q for q in range(at, rows.n) if T[q][c] != 0), None)
        if p is None:
            continue
        T[at], T[p] = T[p], T[at]
        piv = T[at][c]
        T[at] = [t / piv for t in T[at]]
        for q in range(rows.n):
            if q != at and T[q][c] != 0:
                f = T[q][c]
                T[q] = [t - f * s for t, s in zip(T[q], T[at])]
        pivots.append(c)
        at += 1
    if any(T[q][-1] != 0 for q in range(at, rows.n)):
        return None
    for q, c in enumerate(pivots):
        y[use[c]] += T[q][-1]
    return y if all(v >= 0 for v in y[: rows.m]) else None


def _rays(rows: _Rows, scaled: bool):
    """Proposals ``(y, size, miss)`` for a proof that the polyhedron is empty: ``y`` are the
    multipliers of the smallest :math:`s \\ge 0` for which some point misses no row by more than
    :math:`s`, ``size`` compares the entries of ``y``, and ``miss`` holds :math:`s` in the
    units of each row.

    The solver's tolerance is absolute, so next to right sides of 1e8 it overlooks a gap of 1.
    Each further proposal therefore comes from the same program with the origin moved to the
    point found last, in the unit of what that point still misses (the refinement step of
    `gleixner2016iterative`, Thm. 3.1, here for proposals only)."""
    from scipy.optimize import linprog

    if scaled:
        if not rows.scaled():
            return
        M, _, row, _ = rows.scaled()
    else:
        # every row divided by a power of two near its largest entry
        top = np.abs(rows.M).max(axis=1, initial=0.0)
        row = np.zeros(len(top), int)
        row[top > 0] = -np.round(np.log2(top[top > 0])).astype(int)
        with np.errstate(over="ignore"):
            M = np.ldexp(rows.M, row[:, None])
    with np.errstate(over="ignore"):
        b = np.ldexp(rows.b, row)
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(M))):
        return
    m, n = rows.m, rows.n
    A = np.hstack([np.vstack([M, -M[m:]]), -np.ones((2 * len(b) - m, 1))])
    top = np.abs(b).max(initial=0.0)
    for _ in range(4):
        unit = int(np.round(np.log2(top))) if top > 0 else 0  # one unit for all right sides
        with np.errstate(over="ignore"):
            c = np.clip(np.ldexp(b, -unit), -_FAR, _FAR)  # a row far away takes no part
        res = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=A,
            b_ub=np.r_[c, -c[m:]],
            bounds=[(None, None)] * n + [(0, None)],
            method="highs",
        )
        if res.status != 0:
            return
        w = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
        size = np.r_[w[:m], w[m : len(b)] - w[len(b) :]]
        with np.errstate(over="ignore", invalid="ignore"):
            y = np.ldexp(size, row)
            miss = np.ldexp(np.full(len(b), max(float(res.fun), 0.0)), unit - row)
            b = b - M @ np.ldexp(res.x[:n], unit)
        if np.all(np.isfinite(y)) and np.all(np.isfinite(miss)):
            yield y, np.abs(size), miss
        if not np.all(np.isfinite(b)):
            return
        before, top = top, max((-b[:m]).max(initial=0.0), np.abs(b[m:]).max(initial=0.0))
        if not 0 < top < before / 4:
            return


def proven_empty(H, k, H_eq, k_eq) -> bool:
    """Whether a proof is found that :math:`\\{\\mathsf{H} x \\le \\mathsf{k}, \\mathsf{H}_= x =
    \\mathsf{k}_=\\}` (the numbers as stored) has no point: multipliers :math:`y \\ge 0`,
    :math:`\\mu` and :math:`r = -\\mathsf{H}^\\top y - \\mathsf{H}_=^\\top \\mu` with

    .. math:: y^\\top \\mathsf{k} + \\mu^\\top \\mathsf{k}_= + \\sup_x r^\\top x < 0,

    because every point has :math:`0 \\le y^\\top \\mathsf{k} + \\mu^\\top \\mathsf{k}_= +
    r^\\top x` [elementary; the easy half of Farkas' lemma with an inexact multiplier. Checking
    such a certificate after the solver is known from `neumaier2004safe`]. A linear program
    proposes the multipliers; then :math:`r` is brought to 0, or :math:`r^\\top x` is bounded by
    :func:`upper_bounds` on a larger set that has points (the same rows, each moved outward).
    All of it is evaluated in exact arithmetic, so a failing solver can only cause a wrong
    False."""
    rows = _Rows(H, k, H_eq, k_eq)
    if any(
        not e and (q < 0 or (i >= rows.m and q != 0))
        for i, (e, q) in enumerate(zip(rows.exact, rows.rhs))
    ):
        return True  # a row 0 <= -1
    # rows that bound one coordinate, from above (True) or below
    axis: dict = {}
    for i, e in enumerate(rows.exact):
        if len(e) == 1:
            j, a = e[0]
            for up in (True, False) if i >= rows.m else (a > 0,):
                axis.setdefault((j, up), (i, a))
    d = np.zeros(rows.n)
    for y, size, miss in itertools.chain(_rays(rows, False), _rays(rows, True)):
        v, r = _evaluate(rows, d, y.tolist())
        if not r and v < 0:
            return True
        # cancel r with rows that bound single coordinates
        parts = [(axis.get((j, q > 0)), q) for j, q in r.items()]
        if all(p is not None for p, _ in parts):
            if v + sum((q / a * rows.rhs[i] for (i, a), q in parts), Fraction(0)) < 0:
                return True
        # or by a small change of the multipliers
        for small in (1e-9, 1e-6, 1e-12):
            use = [int(i) for i in np.flatnonzero(size > small * size.max(initial=0.0))]
            z = _without_remainder(rows, d, y, use) if use else None
            if z is not None and _evaluate(rows, d, z)[0] < 0:
                return True
        # or bound it: rows that are parallel only up to rounding meet far away
        if v >= 0:
            continue
        sides = np.array([[math.copysign(1.0, q) if i == j else 0.0 for i in range(rows.n)]
                          for j, q in r.items()])  # fmt: skip
        m = rows.m
        with np.errstate(over="ignore"):
            out, wide, low = (
                rows.k + 2 * miss[:m],
                rows.k_eq + 2 * miss[m:],
                2 * miss[m:] - rows.k_eq,
            )
        if not all(np.all(np.isfinite(a)) for a in (out, wide, low)):
            continue
        none = np.zeros((0, rows.n))
        try:
            top = upper_bounds(
                sides, np.vstack([rows.H, rows.H_eq, -rows.H_eq]), np.r_[out, wide, low],
                none, np.zeros(0),
            )  # fmt: skip
        except RuntimeError:
            continue
        if np.all(np.isfinite(top)):
            if (
                v + sum((abs(q) * Fraction(float(t)) for q, t in zip(r.values(), top)), Fraction(0))
                < 0
            ):
                return True
    return False


def fixed_by_equations(H_eq) -> np.ndarray:
    """Per coordinate ``j``: whether the equations :math:`H_{eq} x = k_{eq}` leave one value of
    :math:`x_j`, that is, whether :math:`e_j` is a combination of the rows (exact)."""
    H_eq = np.atleast_2d(np.asarray(H_eq, float))
    m, n = H_eq.shape
    rows = _Rows(np.zeros((0, n)), np.zeros(0), H_eq, np.zeros(m))
    return np.array([_without_remainder(rows, e, np.zeros(m)) is not None for e in np.eye(n)])


def _coordinate_bounds(proposals, n):
    """Bounds ``z`` of :math:`|x_j|` (fractions; the vector of the module's argument) for the
    coordinates that have one; ``proposals[j]`` holds the pairs ``(v, r)`` for :math:`e_j` and
    ``proposals[n + j]`` those for :math:`-e_j`."""

    def least(ps):
        return min(ps, key=lambda p: sum(abs(q) for q in p[1].values()), default=None)

    pick = {j: (least(proposals[j]), least(proposals[n + j])) for j in range(n)}
    G = {j for j, p in pick.items() if None not in p}
    while True:
        out = {j for j in G if any(i not in G for p in pick[j] for i in p[1])}
        if not out:
            break
        G -= out
    if not G:
        return {}
    order = sorted(G)
    v = [max(pick[j][0][0], pick[j][1][0], Fraction(0)) for j in order]
    R = [[max(abs(p[1].get(i, Fraction(0))) for p in pick[j]) for i in order] for j in order]
    top = max(v) or Fraction(1)
    slack = [a + top / 2**60 for a in v]
    try:
        A = np.eye(len(order)) - np.array([[float(q) for q in row] for row in R])
        z = np.linalg.solve(A, np.array([float(a) for a in slack]))
    except (np.linalg.LinAlgError, OverflowError):
        return {}
    if not (np.all(np.isfinite(z)) and np.all(z > 0)):
        return {}
    for wider in (1e-12, 1e-6, 1.0):
        zz = [Fraction(float(a)) * Fraction(1.0 + wider) for a in z]
        Rz = [sum((a * b for a, b in zip(row, zz) if a), Fraction(0)) for row in R]
        if all(b < a and c + b <= a for a, b, c in zip(zz, Rz, v)):
            return dict(zip(order, zz))
    return {}


def largest_on_points(D, V) -> np.ndarray:
    """For each row ``d`` of ``D`` the largest :math:`d^\\top x` over the rows of ``V``, in
    exact arithmetic and rounded upwards."""
    V = np.asarray(V, float)
    out = []
    for d in np.atleast_2d(np.asarray(D, float)):
        # only the points that can be the largest, up to the rounding of a scalar product
        with np.errstate(over="ignore", invalid="ignore"):
            value, room = V @ d, 4 * (d.size + 1) * np.finfo(float).eps * (np.abs(V) @ np.abs(d))
            near = value + room >= np.max(value - room)
        # with overflow or underflow the floats say nothing
        if not (np.all(np.isfinite(value) & np.isfinite(room)) and room.min() > 1e-280):
            near = np.full(len(V), True)
        points = [[Fraction(float(a)) for a in x] for x in np.unique(V[near], axis=0)]
        use = [(int(j), Fraction(float(d[j]))) for j in np.flatnonzero(d)]
        out.append(_up(max(sum((q * x[j] for j, q in use), Fraction(0)) for x in points)))
    return np.array(out)


def upper_bounds(D, H, k, H_eq, k_eq, *, box=None, rounded=False) -> np.ndarray:
    """For each row ``d`` of ``D`` a float that is at least :math:`d^\\top x` for every
    :math:`x` of the non-empty polyhedron :math:`\\{\\mathsf{H} x \\le \\mathsf{k}, \\mathsf{H}_=
    x = \\mathsf{k}_=\\}` (the numbers as stored), and equal to the largest value up to the
    solver's accuracy; ``inf`` where the set is unbounded or no bound was found.

    One linear program per row, two per coordinate when a remainder needs its bound, and a
    second one on scaled data where the first gives no bound or a loose one, or where numbers
    are so small or large that the solver may solve another problem. Raises ``RuntimeError``
    when the solver fails and leaves a row without a bound.

    ``box = (lo, hi)``: bounds of the coordinates known to hold on the set; they save the
    programs per coordinate. ``rounded``: a remainder of rounding size (``_TINY`` relative to
    the direction and to the terms it is left from) counts as 0 in a coordinate without a bound.
    Rows that are parallel only up to rounding then bound each other, as a test with a tolerance
    expects, but such a bound is not proven."""
    D = np.atleast_2d(np.asarray(D, float))
    rows = _Rows(H, k, H_eq, k_eq)
    n, K = rows.n, D.shape[0]
    # the coordinates' own directions first; rows of D that are among them share the work
    units = np.vstack([np.eye(n), -np.eye(n)]) + 0.0  # no -0.0: rows are looked up by bytes
    where = {units[i].tobytes(): i for i in range(2 * n)}
    dirs = list(units)
    index = []
    for d in D:
        d = d + 0.0
        i = where.get(d.tobytes())
        if i is None:
            i = where[d.tobytes()] = len(dirs)
            dirs.append(d)
        index.append(i)
    asked = sorted(set(index))
    proposals = [[] for _ in dirs]
    multipliers = [[] for _ in dirs]
    small = [[] for _ in dirs]
    values = [None] * len(dirs)
    failures = [None] * len(dirs)
    solved = set()

    def propose(i, scaled):
        if (i, scaled) in solved:
            return
        solved.add((i, scaled))
        state, y, value = _solve(rows, dirs[i], scaled)
        if y is not None:
            proposals[i].append(_evaluate(rows, dirs[i], y.tolist()))
            multipliers[i].append(y)
            small[i].append(tiny(i, y) if rounded else None)
            failures[i] = None
            if value is not None:
                values[i] = value
        elif state != "none" and not proposals[i]:
            failures[i] = state

    known = np.full(2 * n, np.inf)  # of x_j, then of -x_j
    if box is not None:
        known = np.concatenate([np.asarray(box[1], float), -np.asarray(box[0], float)])

    def tiny(i, y):
        """Per coordinate what counts as a remainder of rounding size. Not more than that of
        the direction itself: nearly parallel rows have huge multipliers."""
        terms = np.abs(dirs[i]) + np.abs(np.asarray(y, float)) @ np.abs(rows.M)
        return _TINY * np.minimum(terms, np.abs(dirs[i]).max(initial=0.0))

    def complete(ids):
        """Proposals for the coordinates that remainders of ``ids`` use, and theirs."""
        todo, seen = list(ids), set(ids)
        while todo:
            i = todo.pop()
            for _, r in proposals[i]:
                for j in r:
                    for q in (j, n + j):
                        if q not in seen and np.isinf(known[q]):
                            seen.add(q)
                            todo.append(q)
                            propose(q, False)
                            if rough:
                                propose(q, True)
        return seen

    def combine(ids):
        z = _coordinate_bounds(proposals, n)
        up = [_up(z[j]) if j in z else math.inf for j in range(n)] * 2  # of x_j, then of -x_j
        up = [min(a, float(b)) for a, b in zip(up, known)]
        out = dict.fromkeys(ids, math.inf)
        for i in range(2 * n):
            if i in out:
                out[i] = up[i]
        for _ in range(n + 2):
            before = dict(out)
            for i in ids:
                for (v, r), least in zip(proposals[i], small[i]):
                    total = v
                    for j, q in r.items():
                        # q x_j is largest at the upper bound of x_j, or of -x_j when q < 0
                        side = up[j] if q > 0 else up[n + j]
                        if math.isinf(side):
                            if least is not None and abs(q) <= least[j]:
                                continue
                            total = None
                            break
                        total += abs(q) * Fraction(side)
                    if total is not None:
                        out[i] = min(out[i], _up(total))
                if i < 2 * n:
                    up[i] = min(up[i], out[i])
            if out == before:
                break
        return out

    top = float(np.abs(rows.b).max(initial=0.0))
    entries = np.abs(rows.M[rows.M != 0])
    rough = 0.0 < top < _SMALL or bool(np.any((entries < _ROUGH) | (entries > 1.0 / _ROUGH)))
    for i in asked:
        propose(i, False)
        if rough:
            propose(i, True)
    ids = complete(asked)
    out = combine(ids)

    def loose(i):
        if math.isinf(out[i]):
            return True
        return values[i] is not None and out[i] - values[i] > _GAP * max(1.0, abs(values[i]))

    again = [i for i in ids if loose(i)]
    if again:
        for i in again:
            propose(i, True)
        ids = complete(ids)
        out = combine(ids)
        open_ = [i for i in ids if math.isinf(out[i]) and multipliers[i]]
        if open_:
            for i in open_:
                for y in list(multipliers[i]):
                    y = _without_remainder(rows, dirs[i], y)
                    if y is not None:
                        proposals[i].append(_evaluate(rows, dirs[i], y))
                        small[i].append(None)
            out = combine(ids)
    for i in asked:
        if math.isinf(out[i]) and failures[i] is not None:
            raise RuntimeError(f"linear program {failures[i]}")
    return np.array([out[i] for i in index]).reshape(K)
