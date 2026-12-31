"""Order reduction of zonotopes and constrained zonotopes: interchangeable methods behind one
interface.

Set propagation (Minkowski sums, products with matrix zonotopes) adds generators at every
step, so reachability with zonotopes over-approximates a set by one with fewer generators
([kopetzki2017methods], Sec. I). Every method here returns a **superset** of its input.

Zonotopes (:func:`reduce_zonotope`, :meth:`Zonotope.reduce <ddma.core.Zonotope.reduce>`).
A method maps a centred generator matrix :math:`G \\in \\mathbb{R}^{n \\times p}` and a
target number :math:`m \\ge n` of generators to a matrix :math:`\\tilde G` with at most
:math:`m` columns and :math:`\\{G a\\} \\subseteq \\{\\tilde G a\\}`; the centre is kept.
Registered methods (:data:`ZONOTOPE_REDUCTION_METHODS`; add more with
:func:`register_zonotope_reduction`):

- ``"girard"`` (default): [girard2005reachability], Sec. 3.4 (read in the archived open copy,
  2026-12-21): when a zonotope of order :math:`m + 1` must become one of order :math:`m`, the
  :math:`2n` generators with the smallest :math:`\\|g\\|_1 - \\|g\\|_\\infty` are replaced by
  their interval hull, :math:`n` generators :math:`\\mathrm{diag}(\\sum_i |g_i|)`. ddma uses
  the general form of [kopetzki2017methods], Sec. II-A, eqs. (2)-(4): keep the :math:`m - n`
  generators with the largest :math:`\\|g\\|_1 - \\|g\\|_\\infty` and box all the others; for
  one step from :math:`m + n` to :math:`m` generators the two coincide.
- ``"combastel"``: the same split with the generators sorted by their Euclidean norm
  ([combastel2003state], Sec. 3.2, eqs. (18)-(22): sort on decreasing Euclidean norm and
  replace the last two blocks of n generators by their interval hull, one step from order
  d to d - 1; the general target as in [kopetzki2017methods], Sec. II-A, last paragraph).
- ``"pca"``: the boxed part :math:`Z_1` is over-approximated by :math:`U\\,
  \\mathrm{IH}(U^\\top Z_1)`, :math:`U` the left singular vectors of the covariance
  :math:`X^\\top X`, :math:`X = [G_1\\ {-G_1}]^\\top` ([kopetzki2017methods], Sec. III-A,
  Algorithm 2). Reductions to an order above 1 split the generators as the box method does
  ([kopetzki2017methods], Sec. I: "each method can be easily extended to reduce to a higher
  order", described in Sec. II-A).

Constrained zonotopes (:func:`reduce_constrained_zonotope`,
:meth:`ConstrainedZonotope.reduce <ddma.core.ConstrainedZonotope.reduce>`) follow the three
steps of [scott2016constrained], Sec. 4: rescaling (Sec. 4.1, Prop. 4, eq. (24); exact),
elimination of constraints (Sec. 4.2, Prop. 5, eqs. (27)-(29); a superset, exact when the
eliminated factor's bound is implied), and generator reduction by any zonotope method above
applied to the lifted zonotope :math:`\\langle [c; -b], [G; A] \\rangle` (Sec. 4.3, eq.
(30), Prop. 3). The interval bounds that drive the first two steps come from the
interval-arithmetic sweep of [scott2016constrained], Appendix, Algorithm 1, eqs. (A.1)-(A.2).

Not here: the exhaustive-search and optimisation methods of [kopetzki2017methods], and the
Chisci-based reduction of [scott2016constrained], Appendix; [yang2018comparison] compares
the latter with Combastel's and Girard's methods (only its abstract was read).
"""

from __future__ import annotations

from collections.abc import Callable
from math import floor

import numpy as np

from .constrained_zonotope import EQUATION_TOL, ROUNDING, ROW_ROUNDING

__all__ = [
    "ZONOTOPE_REDUCTION_METHODS",
    "register_zonotope_reduction",
    "reduce_generators",
    "reduce_zonotope",
    "reduce_constrained_zonotope",
    "rescale_constrained_zonotope",
    "eliminate_constraints",
    "factor_intervals",
    "zonotope_volume",
]

#: name -> (function(G, m) -> reduced G, source key). Each function returns a generator
#: matrix with at most ``m`` columns whose zonotope contains that of ``G`` (both centred).
ZONOTOPE_REDUCTION_METHODS: dict[str, tuple[Callable, str]] = {}

#: relative tolerance below which an entry counts as zero (rows, columns, pivots)
ZERO_TOL = 1e-12
#: half-width of a factor's interval below which the factor counts as fixed
FIXED_TOL = 1e-11
#: most rounding a constraint may carry, relative to its largest entry, to be solved for a factor
MAX_ROW_ERROR = 1e-7
#: a constraint that depends on the others up to this (relative) counts as a repetition
DEPENDENT_TOL = 1e-10
#: pivots that differ by less than this (relative) count as equal, and the first one is taken
TIE_TOL = 1e-9


def register_zonotope_reduction(name: str, fn: Callable, source: str) -> None:
    """Add a zonotope order-reduction method under ``name``.

    ``fn(G, m)`` takes a generator matrix ``G`` (n, p) with ``p > m >= n`` and returns a
    matrix with at most ``m`` columns whose (centred) zonotope contains that of ``G``;
    ``source`` is the bibliography key of the method. Re-registering a name replaces it."""
    if not callable(fn):
        raise TypeError("a reduction method must be callable")
    ZONOTOPE_REDUCTION_METHODS[str(name)] = (fn, str(source))


def _nonzero_columns(L: np.ndarray) -> np.ndarray:
    """Which columns of a generator matrix are more than rounding: the others together make
    up at most 1e-14 of the sum of each row."""
    total = np.abs(L).sum(axis=1, keepdims=True)
    share = np.abs(L) / np.where(total > 0, total, 1.0)
    order = np.argsort(share.max(axis=0, initial=0.0), kind="stable")
    keep = np.ones(L.shape[1], bool)
    keep[order] = np.any(np.cumsum(share[:, order], axis=1) > ROW_ROUNDING, axis=0)
    return keep


def _drop_zero_columns(G: np.ndarray) -> np.ndarray:
    """``G`` without its zero columns (the same zonotope) [elementary]."""
    return G[:, _nonzero_columns(G)]


def _split(G: np.ndarray, m: int, key: np.ndarray):
    """(boxed part, kept part): the ``m - n`` generators with the largest ``key`` are kept,
    the rest go to the boxed part ([kopetzki2017methods], Sec. II-A). Stable order."""
    n, p = G.shape
    keep = max(m - n, 0)
    order = np.argsort(key, kind="stable")  # ascending: smallest first
    return G[:, order[: p - keep]], G[:, order[p - keep :]]


def _interval_hull(G1: np.ndarray) -> np.ndarray:
    """Generators of the interval hull of the centred zonotope of ``G1``:
    :math:`\\mathrm{diag}(\\sum_i |g_i|)` ([kopetzki2017methods], eq. (3))."""
    return np.diag(np.abs(G1).sum(axis=1))


def _girard(G: np.ndarray, m: int) -> np.ndarray:
    key = np.abs(G).sum(axis=0) - np.abs(G).max(axis=0)  # ||g||_1 - ||g||_inf, eq. (2)
    G1, G2 = _split(G, m, key)
    return np.hstack([_interval_hull(G1), G2])  # eq. (4)


def _combastel(G: np.ndarray, m: int) -> np.ndarray:
    G1, G2 = _split(G, m, np.linalg.norm(G, axis=0))
    return np.hstack([_interval_hull(G1), G2])


def _pca(G: np.ndarray, m: int) -> np.ndarray:
    key = np.abs(G).sum(axis=0) - np.abs(G).max(axis=0)
    G1, G2 = _split(G, m, key)
    X = np.hstack([G1, -G1]).T  # Algorithm 2, line 1 (mean zero)
    U, _, _ = np.linalg.svd(X.T @ X)  # lines 2-3
    r = np.abs(U.T @ G1).sum(axis=1)  # IH(U^T Z_1), line 4
    return np.hstack([U * r, G2])  # U diag(r)


register_zonotope_reduction("girard", _girard, "girard2005reachability")
register_zonotope_reduction("combastel", _combastel, "combastel2003state")
register_zonotope_reduction("pca", _pca, "kopetzki2017methods")


def _target(n: int, order, max_generators) -> int:
    if (order is None) == (max_generators is None):
        raise ValueError("give exactly one of order and max_generators")
    m = floor(float(order) * n + 1e-9) if max_generators is None else int(max_generators)
    if m < n:
        raise ValueError(
            f"a reduced zonotope of dimension {n} needs at least {n} generators (order >= 1)"
        )
    return m


def reduce_generators(G, m: int, method: str = "girard") -> np.ndarray:
    """A generator matrix with at most ``m`` columns whose centred zonotope contains that
    of ``G`` (n, p), by the registered ``method``. Zero generators are dropped first
    (exact); nothing else changes when at most ``m`` remain."""
    G = _drop_zero_columns(np.asarray(G, float))
    n = G.shape[0]
    if m < n:
        raise ValueError(f"need at least {n} generators")
    if G.shape[1] <= m:
        return G
    try:
        fn, _ = ZONOTOPE_REDUCTION_METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown reduction method {method!r}; known: {sorted(ZONOTOPE_REDUCTION_METHODS)}"
        ) from None
    out = _drop_zero_columns(np.asarray(fn(G, int(m)), float))
    if out.shape[0] != n or out.shape[1] > m:
        raise RuntimeError(f"reduction method {method!r} returned shape {out.shape}")
    return out


def reduce_zonotope(Z, order=None, *, max_generators=None, method: str = "girard"):
    """A zonotope containing ``Z`` with at most ``max_generators`` generators, or at most
    :math:`\\lfloor \\text{order} \\cdot n \\rfloor` (give one of the two; order >= 1).

    ``method``: a key of :data:`ZONOTOPE_REDUCTION_METHODS` (``"girard"``,
    ``"combastel"``, ``"pca"``; default ``"girard"``). The centre is kept. Sound for every
    registered method (each returns a superset, see the module notes); ``Z`` is returned as
    it is when it already has few enough generators."""
    from .zonotope import Zonotope

    m = _target(Z.dim, order, max_generators)
    if Z.n_generators <= m:
        return Z
    return Zonotope(Z.center, reduce_generators(Z.generators, m, method))


def zonotope_volume(Z, max_terms: int = 2_000_000) -> float:
    """Volume of a zonotope, :math:`2^n \\sum |\\det [g_{j_1} \\dots g_{j_n}]|` over all
    n-subsets of the generators ([gover2014congruence], Prop. 3.1, for segments
    :math:`[0, g]`; the factor :math:`2^n` for :math:`[-g, g]` is a scaling
    [elementary]; for :math:`p = n` this is [kopetzki2017methods], eq. (7)).

    Exact up to rounding; refuses more than ``max_terms`` subsets (the count grows like
    :math:`\\binom{p}{n}`)."""
    from math import comb

    G = np.asarray(Z.generators, float)
    n, p = G.shape
    if p < n:
        return 0.0
    if comb(p, n) > max_terms:
        raise ValueError(f"{comb(p, n)} determinants exceed max_terms={max_terms}")
    import itertools

    total = 0.0
    chunk = []
    for combo in itertools.combinations(range(p), n):
        chunk.append(combo)
        if len(chunk) == 50_000:
            total += float(np.abs(np.linalg.det(np.moveaxis(G[:, chunk], 1, 0))).sum())
            chunk = []
    if chunk:
        total += float(np.abs(np.linalg.det(np.moveaxis(G[:, chunk], 1, 0))).sum())
    return 2.0**n * total


# ---------------------------------------------------------------- constrained zonotopes
def _rref(A: np.ndarray, b: np.ndarray, base: np.ndarray, T: np.ndarray | None = None):
    """Row operations on ``[A | b]`` (Gauss-Jordan; pivot = entry largest relative to the
    infinity norm of its row, as [scott2016constrained], Appendix), with an estimate of the
    rounding in each row.

    The estimate: each row is a combination :math:`t [A_0 | b_0]` of rows with the rounding
    ``base`` (kept by the set), so it carries :math:`\\sum_k |t_k|\\,\\mathrm{base}_k`.
    ``T`` holds the combinations of the given rows (default: they are the rows with rounding
    ``base``).

    Returns ``(A, b, T, weak)`` without redundant rows, or ``None`` when a row says that the
    set is empty. Row operations keep the solution set of :math:`A \\xi = b` [elementary].
    Dividing a row by a pivot also divides its rounding, so when a row nearly depends on the
    others its reduced form can cut off points of the set (finding F-284). Hence:

    - a row whose remaining entries are all below its rounding, or below ``DEPENDENT_TOL``
      (1e-10) times the rows it was computed from, is dropped (a superset); what remains of
      its right-hand side proves the set empty only when it is more than the error 1e-7
      allowed in each constraint;
    - a row whose rounding is above ``MAX_ROW_ERROR`` times its largest remaining entry is
      not reduced: it is returned as it was given, after the others, with ``weak`` True."""
    nc = A.shape[0]
    given = np.eye(nc) if T is None else T  # the combinations of the rows given here
    A0, b0 = A, b
    size = np.abs(A0).max(axis=1, initial=0.0)
    A, b, T = A.astype(float).copy(), b.astype(float).copy(), given.copy()
    S = np.eye(nc)  # the same row operations, on the rows given here
    err = np.abs(T) @ base
    used_cols: list[int] = []
    solved: set[int] = set()
    free = set(range(nc))
    while free:
        best, bi, bj = 0.0, -1, -1
        for i in free:
            rn = np.abs(A[i]).max(initial=0.0)
            if rn == 0.0:
                continue
            cand = np.abs(A[i]) / rn
            cand[used_cols] = -1.0
            # the first of (nearly) equal entries: rounding must not choose the pivot
            j = int(np.argmax(cand >= (1 - TIE_TOL) * cand.max()))
            if err[i] <= MAX_ROW_ERROR * np.abs(A[i, j]) and cand[j] * (1 - TIE_TOL) > best:
                best, bi, bj = cand[j], i, j
        if bi < 0:
            break
        piv = A[bi, bj]
        A[bi] /= piv
        b[bi] /= piv
        T[bi] /= piv
        S[bi] /= piv
        A[bi, bj] = 1.0
        for i in range(nc):
            if i != bi and A[i, bj] != 0.0:
                f = A[i, bj]
                A[i] -= f * A[bi]
                b[i] -= f * b[bi]
                T[i] -= f * T[bi]
                S[i] -= f * S[bi]
                A[i, bj] = 0.0
        err = np.abs(T) @ base
        solved.add(bi)
        used_cols.append(bj)
        free.discard(bi)
    dependent = DEPENDENT_TOL * (np.abs(S) @ size)
    allowed = err + EQUATION_TOL * np.abs(S).sum(axis=1)
    strong, weak = [], []
    for i in range(nc):
        if i in solved:
            strong.append(i)
            # the smallest entries, together at most err[i], are rounding only
            order = np.argsort(np.abs(A[i]), kind="stable")
            A[i, order[np.cumsum(np.abs(A[i, order])) <= err[i]]] = 0.0
        elif np.abs(A[i]).max(initial=0.0) > max(err[i], dependent[i]):
            weak.append(i)
        elif abs(b[i]) > np.abs(A[i]).sum() + allowed[i]:
            return None
    return (
        np.vstack([A[strong], A0[weak]]),
        np.concatenate([b[strong], b0[weak]]),
        np.vstack([T[strong], given[weak]]),
        np.arange(len(strong) + len(weak)) >= len(strong),
    )


def factor_intervals(A, b, sweeps: int = 1, err=None):
    """Interval enclosures of the factors from the constraints, by interval arithmetic
    ([scott2016constrained], Appendix, Algorithm 1, eq. (A.2)).

    Returns ``(E, R)``, arrays (p, 2), or ``None`` when an intersection is empty, which
    proves the set empty.

    - ``E[j]`` encloses :math:`\\xi_j` over the set's factors :math:`\\{\\xi : \\|\\xi\\|_\\infty
      \\le 1, A \\xi = b\\}`: Algorithm 1's sweep, which visits every pair (i, j) with
      :math:`a_{ij} \\ne 0` and sets :math:`E_j \\leftarrow E_j \\cap (b_i - \\sum_{k \\ne j}
      a_{ik} E_k) / a_{ij}`; ``sweeps > 1`` repeats it (each sweep keeps the enclosures
      valid).
    - ``R[j]`` encloses :math:`\\{\\xi_j : A \\xi = b, |\\xi_i| \\le 1\\ \\forall i \\ne j\\}`
      (eq. (A.1)); :math:`[-\\infty, \\infty]` when no constraint involves :math:`\\xi_j`.
      ddma computes it from eq. (A.2) with :math:`[-1, 1]` for the other factors, not with
      the tightened :math:`E_k` as Algorithm 1 does (as read): those may have been
      tightened through :math:`|\\xi_j| \\le 1` itself, and then :math:`R_j` can miss
      points of (A.1) (for :math:`\\xi_1 + \\xi_3 = 0.5` the sweep gives
      :math:`R_3 = [-0.5, 1]`, while (A.1) is :math:`[-0.5, 1.5]`; finding F-187).

    Rounding: bounds are widened outward by a relative 1e-12, and by the error ``err`` of
    each constraint (one number per row, default 0), so that they stay enclosures."""
    E, R, consistent = _intervals(A, b, sweeps, err)
    return (E, R) if consistent else None


def _intervals(A, b, sweeps: int = 1, err=None):
    """``(E, R, consistent)`` of :func:`factor_intervals`. When an intersection is empty
    ``consistent`` is False and the affected intervals have their ends in the wrong order."""
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    nc, p = A.shape
    err = np.zeros(nc) if err is None else np.asarray(err, float)

    def row_interval(i, j, Ek):
        ai = A[i]
        others = np.delete(np.arange(p), j)
        coef = -ai[others] / ai[j]
        lo_k, hi_k = Ek[others, 0], Ek[others, 1]
        base = b[i] / ai[j]
        lo = base + np.where(coef > 0, coef * lo_k, coef * hi_k).sum()
        hi = base + np.where(coef > 0, coef * hi_k, coef * lo_k).sum()
        pad = 1e-12 * max(1.0, abs(lo), abs(hi)) + err[i] / abs(ai[j])
        return lo - pad, hi + pad

    def sweep_ends(E):
        """Whether the sweeps end without an empty intersection."""
        for _ in range(int(sweeps)):
            for i in range(nc):
                for j in np.nonzero(A[i])[0]:
                    lo, hi = row_interval(i, j, E)
                    E[j, 0], E[j, 1] = max(E[j, 0], lo), min(E[j, 1], hi)
                    if E[j, 0] > E[j, 1]:
                        return False
        return True

    E = np.tile([-1.0, 1.0], (p, 1))
    consistent = sweep_ends(E)
    R = np.tile([-np.inf, np.inf], (p, 1))
    unit = np.tile([-1.0, 1.0], (p, 1))
    for i in range(nc):
        for j in np.nonzero(A[i])[0]:
            lo, hi = row_interval(i, j, unit)
            R[j, 0], R[j, 1] = max(R[j, 0], lo), min(R[j, 1], hi)
    return E, R, consistent and not np.any(R[:, 0] > R[:, 1])


def rescale_constrained_zonotope(Z):
    """The same set with its factors rescaled to the interval enclosure
    :math:`[\\xi^L, \\xi^U] \\supseteq B_\\infty(A, b)` of :func:`factor_intervals`:
    :math:`\\langle G\\,\\mathrm{diag}(\\xi_r), c + G \\xi_m, A\\,\\mathrm{diag}(\\xi_r),
    b - A \\xi_m \\rangle` with :math:`\\xi_m, \\xi_r` the midpoints and radii
    ([scott2016constrained], Sec. 4.1, Prop. 4, eq. (24); exact). The constraints are
    brought to reduced row-echelon form first (exact, except that rows at rounding level are
    dropped, a superset; constraints that nearly depend on the others are kept as they are
    and give no interval; see ``_rref``). Factors fixed to a point (:math:`\\xi_r` at most
    1e-11, or a constraint with this factor only) are replaced by it as long as all of them
    together move no point by more than 1 % of the slack of a membership test; what this
    adds to a constraint counts as its rounding. When the row reduction or the sweep finds the
    set empty, a linear program on ``Z`` decides: rounding can make the sweep's intervals miss
    each other when the constraints leave almost a single point, and then ``Z`` is returned as
    it is."""
    from .constrained_zonotope import ConstrainedZonotope

    if Z.n_constraints == 0:
        return Z

    def empty_or_unchanged():
        return ConstrainedZonotope.empty(Z.dim) if Z.is_empty() else Z

    base = Z._rounding
    red = _rref(Z.A, Z.b, base)
    if red is None:
        return empty_or_unchanged()
    A, b, T, weak = red
    err = np.abs(T) @ base
    fi = factor_intervals(A[~weak], b[~weak], err=err[~weak])
    if fi is None:
        return empty_or_unchanged()
    E, _ = fi
    xm, xr = 0.5 * (E[:, 1] + E[:, 0]), 0.5 * (E[:, 1] - E[:, 0])
    alone = np.count_nonzero(A[~weak], axis=1) == 1
    fixed = xr <= FIXED_TOL
    fixed[np.nonzero(A[~weak][alone])[1]] = True
    allowed = EQUATION_TOL + ROUNDING * (np.abs(Z.generators).sum(axis=1) + np.abs(Z.center))
    order = np.flatnonzero(fixed)[np.argsort(xr[fixed], kind="stable")]
    moved = np.cumsum(np.abs(Z.generators[:, order]) * xr[order], axis=1)
    fixed[order[np.any(moved > 1e-2 * allowed[:, None], axis=0)]] = False
    G, c = Z.generators * xr, Z.center + Z.generators @ xm
    A2, b2 = A * xr, b - A @ xm
    err = err + np.abs(A2[:, fixed]).sum(axis=1)
    err = err + ROW_ROUNDING * (np.abs(b) + np.abs(A) @ np.abs(xm))
    out = _clean(c, G[:, ~fixed], A2[:, ~fixed], b2, err)
    return empty_or_unchanged() if out.is_empty() else out


def _clean(c, G, A, b, rounding):
    """The set without zero rows of [A | b] (or the empty set if one has b != 0) and zero
    columns of [G; A] (exact) [elementary]. A row counts as zero when its entries are below
    its ``rounding`` or 1e-12 times the largest entry of ``A`` (dropping one gives a
    superset), a column when each entry is rounding in its own row."""
    from .constrained_zonotope import ConstrainedZonotope

    if A.shape[0]:
        scale = max(1.0, float(np.abs(A).max(initial=0.0)))
        zr = np.abs(A).max(axis=1, initial=0.0) <= np.maximum(ZERO_TOL * scale, rounding)
        slack = np.abs(A[zr]).sum(axis=1) + rounding[zr]
        slack = slack + 1e-10 * max(1.0, float(np.abs(b).max(initial=0.0)))
        if np.any(np.abs(b[zr]) > slack):
            return ConstrainedZonotope.empty(c.size)  # |a_i xi| <= ||a_i||_1 < |b_i|
        A, b, rounding = A[~zr], b[~zr], rounding[~zr]
    keep = _nonzero_columns(np.vstack([G, A]))
    return ConstrainedZonotope._with_rounding(c, G[:, keep], A[:, keep], b, rounding)


def _hausdorff_estimate(G, A, j, r):
    """:math:`H_j^* = \\min\\{\\|G d\\|_2^2 + \\|d\\|_2^2 : A d = 0, d_j = r\\}`, solved
    through its optimality system ([scott2016constrained], Appendix, eq. (A.7)); least
    squares when that system is singular."""
    p = G.shape[1]
    nc = A.shape[0]
    K = np.zeros((p + nc + 1, p + nc + 1))
    K[:p, :p] = G.T @ G + np.eye(p)
    K[:p, p : p + nc] = A.T
    K[p : p + nc, :p] = A
    K[:p, -1] = 0.0
    K[j, -1] = 1.0
    K[-1, j] = 1.0
    rhs = np.zeros(p + nc + 1)
    rhs[-1] = r
    sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    d = sol[:p]
    return float(d @ (G.T @ G) @ d + d @ d)


def eliminate_constraints(Z, max_constraints: int = 0):
    """A constrained zonotope containing ``Z`` with at most ``max_constraints``
    constraints, removing one factor per constraint ([scott2016constrained], Sec. 4.2).

    Each step brings ``[A | b]`` to reduced row-echelon form, computes the enclosures
    ``R`` of :func:`factor_intervals` and :math:`r_j = \\max(0, \\max(|\\rho^L_j|,
    |\\rho^U_j|) - 1)` (eq. (A.6)), picks a factor :math:`\\xi_j` with :math:`r_j = 0` if
    there is one (then the step is exact) and otherwise the one with the smallest
    :math:`H_j^*` (eq. (A.7)), solves the constraint row :math:`i` with the largest
    :math:`|a_{ij}|` for it (eq. (28)) and substitutes, i.e. applies Prop. 5, eq. (27) with
    the multipliers of eq. (29). The result is the set with the bound
    :math:`|\\xi_j| \\le 1` dropped, a superset of ``Z`` (Prop. 5). Factors that appear in
    no constraint are never picked. "Exact" is up to rounding: :math:`r_j \\le 10^{-9}`
    counts as zero. When the rounding of the constraint would move points by more than the
    slack of a membership test, one generator of that size, along :math:`g_j`, is added. A
    constraint that nearly depends on the others is not solved for a factor,
    because its rounding would dominate it (``_rref``): when no exact step is left, it is
    dropped (a superset). When the row reduction or the enclosures find the set empty, a
    linear program on ``Z`` decides. If it does not (rounding), the elimination goes on after
    the enclosures; after the row reduction only the first ``max_constraints`` constraints
    are kept (a superset)."""
    from .constrained_zonotope import ConstrainedZonotope

    def empty_or_dropped():
        if Z.is_empty():
            return ConstrainedZonotope.empty(n)
        k = max_constraints
        rounding = np.abs(T[:k]) @ base
        return ConstrainedZonotope._with_rounding(c, G, A[:k], b[:k], rounding)

    if max_constraints < 0:
        raise ValueError("max_constraints must be >= 0")
    n = Z.dim
    c, G, A, b = Z.center.copy(), Z.generators.copy(), Z.A.copy(), Z.b.copy()
    base, T = Z._rounding, np.eye(A.shape[0])
    while A.shape[0] > max_constraints:
        red = _rref(A, b, base, T)
        if red is None:
            return empty_or_dropped()
        A, b, T, weak = red
        if A.shape[0] <= max_constraints:
            break
        err = np.abs(T) @ base
        As, bs = A[~weak], b[~weak]
        _, R, consistent = _intervals(As, bs, err=err[~weak])
        if not consistent and Z.is_empty():
            return ConstrainedZonotope.empty(n)
        largest = np.abs(As).max(axis=0, initial=0.0)
        rj = np.maximum(0.0, np.maximum(np.abs(R[:, 0]), np.abs(R[:, 1])) - 1.0)
        cand = np.nonzero(largest > ZERO_TOL * max(1.0, float(largest.max(initial=0.0))))[0]
        # solving row i for factor j moves the points by at most g_j err_i / a_ij. Factors for
        # which this is within the rounding that a membership test allows (1e-12 of the set's
        # numbers) come first; for the others a generator of this size is added
        row = np.argmax(np.abs(As), axis=0) if As.shape[0] else np.zeros(As.shape[1], int)
        allowed = 1e-2 * EQUATION_TOL + ROUNDING * (np.abs(G).sum(axis=1) + np.abs(c))
        moved = np.zeros_like(G)
        moved[:, cand] = np.abs(G[:, cand]) * err[row[cand]] / largest[cand]
        quiet = np.all(moved <= allowed[:, None], axis=0)
        cand = np.concatenate([cand[quiet[cand]], cand[~quiet[cand]]])
        exact = cand[rj[cand] <= 1e-9]  # above the 1e-12 outward padding of R
        if exact.size:
            j = int(exact[0])
        elif weak.any() or not cand.size:
            keep_r = np.arange(A.shape[0]) != (A.shape[0] - 1 if weak.any() else np.argmax(err))
            A, b, T = A[keep_r], b[keep_r], T[keep_r]
            continue
        else:
            H = [_hausdorff_estimate(G, A, int(k), rj[k]) for k in cand]
            j = int(cand[int(np.argmin(H))])
        i = int(row[j])
        a_ij = A[i, j]
        extra = None if quiet[j] else G[:, j] * err[i] / abs(a_ij)
        gj, Aj = G[:, j].copy(), A[:, j].copy()
        # eq. (27) with Lambda_G = G E_ji / a_ij, Lambda_A = A E_ji / a_ij (eq. (29), row i)
        G = G - np.outer(gj, A[i]) / a_ij
        c = c + gj * b[i] / a_ij
        A_new = A - np.outer(Aj, A[i]) / a_ij
        b_new = b - Aj * b[i] / a_ij
        T = T - np.outer(Aj, T[i]) / a_ij
        keep_c = np.arange(G.shape[1]) != j
        keep_r = np.arange(A.shape[0]) != i
        G = G[:, keep_c]
        A, b, T = A_new[keep_r][:, keep_c], b_new[keep_r], T[keep_r]
        if extra is not None:
            G = np.hstack([G, extra[:, None]])
            A = np.hstack([A, np.zeros((A.shape[0], 1))])
    out = _clean(c, G, A, b, np.abs(T) @ base)
    if out.is_empty() and not Z.is_empty():
        return ConstrainedZonotope(c, G)  # rounding: drop the constraints (a superset)
    return out


def reduce_constrained_zonotope(
    Z,
    order=None,
    *,
    max_generators=None,
    max_constraints=None,
    method: str = "girard",
    rescale: bool = True,
):
    """A constrained zonotope containing ``Z`` with fewer constraints and generators
    ([scott2016constrained], Sec. 4: rescale, eliminate constraints, reduce generators).

    - ``max_constraints``: eliminate constraints down to this many
      (:func:`eliminate_constraints`); ``None`` keeps them all.
    - ``order`` or ``max_generators`` (at most one): the target degrees-of-freedom order
      :math:`(p - n_c)/n` (the :attr:`~ddma.core.ConstrainedZonotope.order` property), or the
      number of generators; ``None`` for both skips generator reduction. Generators are
      reduced by ``method`` (any key of :data:`ZONOTOPE_REDUCTION_METHODS`) on the lifted
      zonotope :math:`\\langle [c; -b], [G; A] \\rangle` (eq. (30)); since the lifted
      zonotope has dimension :math:`n + n_c`, at least :math:`n + n_c` generators remain.
    - ``rescale``: apply the exact rescaling of Sec. 4.1 first (default True).

    Every step returns a superset (rescaling is exact up to rounding), so the result
    contains ``Z``."""
    from .zonotope import Zonotope

    out = rescale_constrained_zonotope(Z) if rescale else Z
    if out._empty is True:
        return out
    if max_constraints is not None and out.n_constraints > max_constraints:
        out = eliminate_constraints(out, max_constraints)
    if order is None and max_generators is None:
        return out
    if order is not None and max_generators is not None:
        raise ValueError("give at most one of order and max_generators")
    n, nc = out.dim, out.n_constraints
    m = int(max_generators) if max_generators is not None else nc + floor(float(order) * n + 1e-9)
    if m < n + nc:
        raise ValueError(
            f"generator reduction keeps at least n + n_c = {n + nc} generators (order >= 1)"
        )
    if out.n_generators <= m:
        return out
    lifted = Zonotope(np.concatenate([out.center, -out.b]), np.vstack([out.generators, out.A]))
    Lg = reduce_generators(lifted.generators, m, method)
    from .constrained_zonotope import ConstrainedZonotope

    return ConstrainedZonotope._with_rounding(out.center, Lg[:n], Lg[n:], out.b, out._rounding)
