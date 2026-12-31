"""Constrained zonotopes, a core set representation for exact polytope operations in
generator form (needed by Alanwar et al. 2023, roadmap M3.3).

A constrained zonotope is

.. math:: Z = \\{c + G \\xi : \\|\\xi\\|_\\infty \\le 1,\\; A \\xi = b\\}

with centre :math:`c \\in \\mathbb{R}^n`, generator matrix :math:`G \\in \\mathbb{R}^{n \\times
p}` and constraints :math:`A \\in \\mathbb{R}^{n_c \\times p}`, :math:`b \\in \\mathbb{R}^{n_c}`
([scott2016constrained], Def. 3, eq. (9); [alanwar2023datadriven], Def. 3 writes the same
set with :math:`\\beta` for :math:`\\xi`). Every bounded convex polytope is one and vice versa
([scott2016constrained], Thm. 1). Constrained zonotopes are closed under linear maps,
Minkowski sums and (generalized) intersections, all computed exactly on the representation
([scott2016constrained], Prop. 1, eqs. (11)-(13); restated in
[raghuraman2022setoperations], eqs. (1)-(3)).

Tests that need the set itself (emptiness, membership, support function, box hull, factor
bounds) are linear programs ([scott2016constrained], Prop. 2 eqs. (19)-(20), eqs. (25)-(26),
Sec. 5), solved with SciPy's HiGHS (the optional extra ``ddma[lp]``). Their answers carry the
solver's feasibility tolerance (about 1e-7); every method says which way it can err. Membership,
emptiness and the test against a box are checked beyond that: they exclude a point, the whole
set or a box only with a proof evaluated on the data (``_excluded``).

Order reduction (rescaling, constraint elimination, generator reduction;
[scott2016constrained], Sec. 4) is :meth:`ConstrainedZonotope.reduce`, in
:mod:`ddma.core.geometry.zonotope_reduction`. Not here yet: the exact redundancy removal and the
inner approximations of [raghuraman2022setoperations], Secs. 4-5, the convex hull of a union
([raghuraman2022setoperations], Thm. 5), sampling.
"""

from __future__ import annotations

import numpy as np

from .sets import Box, Euclidean, SupportFunction
from .zonotope import MeetsBoxes, Zonotope

__all__ = ["ConstrainedZonotope", "as_constrained_zonotope"]

#: tolerance of membership and inclusion answers (relative, scaled by the data)
TOL = 1e-9
#: absolute error allowed in each equation of the membership test (the feasibility
#: tolerance of linear-program solvers)
EQUATION_TOL = 1e-7
#: rounding allowed in each equation of the membership test, relative to its numbers
ROUNDING = 1e-12
#: rounding assumed in a row, relative to the numbers it was computed from
ROW_ROUNDING = 1e-14
#: most generators a constrained zonotope may have to be turned into an H-polytope
MAX_POLYTOPE_GENERATORS = 16


def _scipy_linprog():
    """SciPy's ``linprog``, with a hint when SciPy is missing."""
    try:
        from scipy.optimize import linprog
    except ImportError as err:  # pragma: no cover - scipy is in the dev extras
        raise ImportError(
            "constrained zonotope operations need SciPy (linear programs): pip install ddma[lp]"
        ) from err
    return linprog


def _linprog(
    cost, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(-1.0, 1.0), multipliers=False
):
    """Minimize ``cost @ x``; returns (status, x, value): 0 optimal, 2 infeasible,
    3 unbounded (SciPy's codes). Other solver failures raise. With ``multipliers`` the
    multipliers of the equations come fourth."""
    linprog = _scipy_linprog()
    kw = {}
    if A_ub is not None and len(A_ub):
        kw["A_ub"], kw["b_ub"] = A_ub, b_ub
    if A_eq is not None and len(A_eq):
        kw["A_eq"], kw["b_eq"] = A_eq, b_eq
    res = linprog(cost, bounds=bounds, method="highs", **kw)
    if res.status == 0:
        y = (np.asarray(res.eqlin.marginals, float),) if multipliers else ()
        return 0, res.x, float(res.fun), *y
    none = (None,) * (3 if multipliers else 2)
    if res.status in (2, 3):
        return res.status, *none
    msg = str(getattr(res, "message", "")).lower()
    if res.status == 4 and "infeasible" in msg:
        if not np.any(cost):
            return 2, *none  # still undecided without a cost: callers do not rely on it
        st, x, _ = _linprog(np.zeros(len(cost)), A_ub, b_ub, A_eq, b_eq, bounds)
        return (3 if st == 0 else 2), *none
    raise RuntimeError(f"linear program failed: {res.message}")  # pragma: no cover


def _separating_row(M, lo, hi, bound: float):
    """A row vector :math:`y`, :math:`|y_i| \\le 1`, that makes :math:`\\min \\{y r : l \\le r
    \\le u\\} - \\beta \\|y M\\|_1` as large as possible (``bound`` is :math:`\\beta`), up to
    the solver's accuracy; ``None`` when the solver fails. Each row of ``lo``, ``hi`` needs a
    finite bound.

    It is the dual solution of :math:`\\min \\{\\|M \\xi - r\\|_1 : \\|\\xi\\|_\\infty \\le
    \\beta,\\ l \\le r \\le u\\}` [elementary: linear programming duality]. That program
    always has a solution, so the solver never has to decide whether equations with rounding
    errors are feasible. Factors with coefficients above 1 are measured in smaller units, so
    that the solver's tolerance on their bounds stays small in every equation. Callers check
    the inequality they need on their own data."""
    linprog = _scipy_linprog()
    m, p = M.shape
    unit = np.maximum(1.0, np.abs(M).max(axis=0, initial=0.0))
    # r = base + s with s between 0 and the other bound; no s where r is fixed
    base = np.where(np.isfinite(lo), lo, hi)
    free = np.flatnonzero(lo < hi)
    # the solver's smallest tolerance first: a row y that is not quite the best one can miss
    # a proof
    for tol in (1e-10, 1e-7):
        res = linprog(
            np.concatenate([np.zeros(p), np.ones(2 * m), np.zeros(free.size)]),
            A_eq=np.hstack([M / unit, np.eye(m), -np.eye(m), -np.eye(m)[:, free]]),
            b_eq=base,
            bounds=[(-bound * k, bound * k) for k in unit]
            + [(0.0, None)] * (2 * m)
            + [(lo[i] - base[i], hi[i] - base[i]) for i in free],
            method="highs",
            options={"primal_feasibility_tolerance": tol, "dual_feasibility_tolerance": tol},
        )
        if res.status == 0:
            return np.asarray(res.eqlin.marginals, float)
    return None


def _linear_bound(g, A, b, rounding) -> float:
    """An upper bound of :math:`\\max \\{g \\xi : \\|\\xi\\|_\\infty \\le 1, A \\xi = b\\}`,
    equal to it up to the solver's accuracy: :math:`y b + \\|g - y A\\|_1 + \\sum_i |y_i|
    e_i`, which bounds :math:`g \\xi = y A \\xi + (g - y A) \\xi` for every row vector
    :math:`y` and every :math:`\\xi` that meets constraint :math:`i` up to :math:`e_i`
    (``rounding``) [elementary: linear programming duality]. The solver only proposes
    :math:`y`; the bound is evaluated here, on the data, so an inaccurate solver can make it
    larger but never too small. When the solver gives no :math:`y`, it is
    :math:`\\|g\\|_1`, the bound without constraints."""
    best = float(np.abs(g).sum())
    if A.shape[0] == 0 or best == 0.0:
        return best
    linprog = _scipy_linprog()
    m, p = A.shape
    accuracy = 1e-9 * best
    # second try: the errors e as variables, so the program has a solution whenever a point
    # meets the constraints up to e, and y takes the last term into account
    for errors in (False, True):
        for tol in (1e-10, 1e-7):
            res = linprog(
                np.concatenate([-g, np.zeros(m)]) if errors else -g,
                A_eq=np.hstack([A, np.eye(m)]) if errors else A,
                b_eq=b,
                bounds=[(-1.0, 1.0)] * p + ([(-e, e) for e in rounding] if errors else []),
                method="highs",
                options={"primal_feasibility_tolerance": tol, "dual_feasibility_tolerance": tol},
            )
            if res.status == 0:
                y = -np.asarray(res.eqlin.marginals, float)
                extra = float(np.abs(y) @ rounding)
                best = min(best, float(y @ b + np.abs(g - y @ A).sum()) + extra)
                if extra <= accuracy:
                    return best
                break
    return best


def _excluded(M, lo, hi, slack, bound: float = 1.0) -> bool:
    """Whether a proof is found that no :math:`\\xi` with :math:`\\|\\xi\\|_\\infty \\le
    \\beta` has :math:`l \\le M \\xi \\le u` (``bound`` is :math:`\\beta`; entries of ``lo``
    and ``hi`` may be infinite; equations have :math:`l_i = u_i`).

    The proof is a row vector :math:`y` with

    .. math:: \\min \\{y r : l \\le r \\le u\\} > \\beta \\|y M\\|_1 + \\sum_i |y_i| \\epsilon_i,

    because such a :math:`\\xi` gives :math:`y M \\xi \\le \\beta \\|y M\\|_1` and :math:`r = M
    \\xi` is one of the points on the left [elementary]. ``slack`` is :math:`\\epsilon > 0`, the
    error allowed in each row. A linear program proposes :math:`y`
    (:func:`_separating_row`); the inequality is evaluated here, on the data, so an
    inaccurate or failing solver can only cause a wrong False."""
    use = np.isfinite(lo) | np.isfinite(hi)
    if not use.any():
        return False
    # scaled so that each row's slack is the solver's own tolerance
    d = slack[use] / EQUATION_TOL
    M, lo, hi = M[use] / d[:, None], lo[use] / d, hi[use] / d
    y = _separating_row(M, lo, hi, bound)
    if y is None:
        return False
    end = np.where(y > 0, lo, hi)
    y = np.where(np.isfinite(end), y, 0.0)  # a side without a bound proves nothing
    end = np.where(np.isfinite(end), end, 0.0)
    return bool(y @ end > bound * np.abs(y @ M).sum() + EQUATION_TOL * np.abs(y).sum())


def _constraint_slack(A, b, largest: float) -> np.ndarray:
    """Error allowed in each constraint :math:`A \\xi = b`: 1e-7, plus 1e-12 times its
    numbers and 1e-14 times ``largest``, the largest number of the set (constraints such as
    :math:`h (c_Y - c_Z)` can hold the rounding of larger numbers)."""
    # absolute on purpose, also for equations with tiny numbers: translate(), linear_map()
    # and cuts can leave equations made of rounding only
    return EQUATION_TOL + ROUNDING * (np.abs(A).sum(axis=1) + np.abs(b)) + 1e-2 * ROUNDING * largest


def _row_errors(A, b) -> np.ndarray:
    """Rounding assumed in each constraint :math:`A \\xi = b` as given: 1e-14 times its
    numbers."""
    return ROW_ROUNDING * (np.abs(A).sum(axis=1) + np.abs(b))


def constraints_infeasible(A, b, largest: float = 0.0, rounding=0.0) -> bool:
    """Whether a proof is found that no :math:`\\|\\xi\\|_\\infty \\le 1` satisfies :math:`A
    \\xi = b` ([scott2016constrained], Prop. 2, eq. (19), is this question; the proof is the
    one of :func:`_excluded`). ``largest``: the largest other number of the set, for the
    rounding allowed; ``rounding``: more error allowed, per constraint."""
    if A.shape[0] == 0:
        return False
    largest = max(largest, np.abs(A).max(initial=0.0), np.abs(b).max(initial=0.0))
    return _excluded(A, b, b, _constraint_slack(A, b, largest) + rounding)


#: outward margin added to linear-program factor bounds where soundness needs an enclosure
#: (the solver's feasibility and optimality tolerances are about 1e-7)
FACTOR_MARGIN = 1e-6


def factor_bounds(A, b, p: int, margin: float = 0.0, largest: float = 0.0, rounding=0.0):
    """Tightest interval :math:`[\\xi^L, \\xi^U]` of each factor over
    :math:`\\{\\xi : \\|\\xi\\|_\\infty \\le 1, A \\xi = b\\}` (``2p`` linear programs;
    [scott2016constrained], eqs. (25)-(26)). Without constraints the answer is
    :math:`[-1, 1]^p` with no linear program. Returns ``None`` when the set is proven empty
    (:func:`constraints_infeasible`, which takes ``largest`` and ``rounding``); a bound whose
    program the solver calls infeasible is -1 or 1.

    Rounding: each bound is the solver's optimum, accurate to its tolerance (about 1e-7),
    so it may lie inside the true bound by that much. ``margin`` widens every bound outward
    (callers that need an enclosure pass ``FACTOR_MARGIN``); the result is clipped to
    :math:`[-1, 1]`, which is exact since every factor lies there. With a margin, a bound that
    changes by more than a tenth of it when the constraints change by ``rounding`` is replaced
    by one that holds for all these changes (:func:`_linear_bound`)."""
    A = np.asarray(A, float)
    b = np.asarray(b, float).reshape(-1)
    if p == 0:
        empty = constraints_infeasible(
            np.zeros((b.size, 0)), b, largest, rounding
        )  # constraints 0 = b
        return None if empty else (np.zeros(0), np.zeros(0))
    A = A.reshape(-1, p)
    if A.shape[0] == 0:
        return -np.ones(p), np.ones(p)
    if constraints_infeasible(A, b, largest, rounding):
        return None
    lo, hi = np.empty(p), np.empty(p)
    rounding = np.broadcast_to(np.asarray(rounding, float), b.shape)
    e = np.zeros(p)

    def smallest(cost):
        st, _, v, y = _linprog(cost, A_eq=A, b_eq=b, multipliers=True)
        if st != 0:
            return -1.0  # not proven empty: an infeasible answer is the solver's tolerance
        if margin > 0 and np.abs(y) @ rounding > 0.1 * margin:
            return -_linear_bound(-cost, A, b, rounding)
        return v

    for j in range(p):
        e[:] = 0.0
        e[j] = 1.0
        lo[j], hi[j] = smallest(e), -smallest(-e)
    return np.clip(lo - margin, -1.0, 1.0), np.clip(hi + margin, -1.0, 1.0)


class ConstrainedZonotope:
    """The constrained zonotope :math:`\\{c + G \\xi : \\|\\xi\\|_\\infty \\le 1, A \\xi = b\\}`
    ([scott2016constrained], Def. 3; [alanwar2023datadriven], Def. 3).

    - ``center``: :math:`c` (n,);
    - ``generators``: :math:`G` (n, p);
    - ``A``: (n_c, p) and ``b``: (n_c,), the constraints on the factors (none by default:
      then the set is the zonotope :math:`\\{c + G \\xi\\}`).

    Capabilities: :class:`~ddma.core.Euclidean`, :class:`~ddma.core.SupportFunction`,
    :class:`~ddma.core.MeetsBoxes`, and :class:`~ddma.core.BoxBounded` when not empty.

    Rounding: a set keeps an estimate of the rounding in each of its constraints, and every
    operation passes it on. A constraint can be the small difference of large numbers (a cut
    far from the origin, two constraints that nearly depend on each other), and then its own
    entries do not show how accurate it is. The tests, :meth:`box_hull` and :meth:`reduce`
    allow for it.
    """

    def __init__(self, center, generators=None, A=None, b=None):
        c = np.atleast_1d(np.asarray(center, float)).reshape(-1)
        n = c.size
        G = np.zeros((n, 0)) if generators is None else np.asarray(generators, float)
        if G.ndim == 1 and n == 1:
            G = G.reshape(1, -1)
        if G.ndim != 2 or G.shape[0] != n:
            raise ValueError(f"generators must be a matrix with {n} rows, got shape {G.shape}")
        p = G.shape[1]
        A = np.zeros((0, p)) if A is None else np.asarray(A, float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        if A.ndim != 2 or A.shape[1] != p:
            raise ValueError(f"A must have {p} columns (one per generator), got shape {A.shape}")
        b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, float)).reshape(-1)
        if b.size != A.shape[0]:
            raise ValueError(f"b must have {A.shape[0]} entries (one per row of A)")
        if not all(np.all(np.isfinite(v)) for v in (c, G, A, b)):
            raise ValueError("a constrained zonotope needs finite data")
        self.center, self.generators, self.A, self.b = c.copy(), G.copy(), A.copy(), b.copy()
        for v in (self.center, self.generators, self.A, self.b):
            v.setflags(write=False)
        self._empty = None if A.shape[0] else False
        self._factor_bounds = None
        self._rounding = _row_errors(self.A, self.b)

    @classmethod
    def _with_rounding(cls, center, generators, A, b, rounding) -> ConstrainedZonotope:
        """The set with the rounding of its constraints given (one number per row; not below
        the default, 1e-14 times the numbers of the row)."""
        Z = cls(center, generators, A, b)
        Z._rounding = np.maximum(Z._rounding, rounding)
        return Z

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_zonotope(cls, Z) -> ConstrainedZonotope:
        """The zonotope :math:`\\{c + G \\xi\\}` with no constraints (exact)."""
        return cls(Z.center, Z.generators)

    @classmethod
    def from_box(cls, box) -> ConstrainedZonotope:
        """The bounded box ``[lo, hi]`` as centre and diagonal generators (exact)."""
        return cls.from_zonotope(Zonotope.from_box(box))

    @classmethod
    def from_polytope(cls, P) -> ConstrainedZonotope:
        """A bounded polytope :math:`\\{x : \\mathsf{H} x \\le \\mathsf{k}, \\mathsf{H}_= x =
        \\mathsf{k}_=\\}` as a constrained zonotope (exact; [scott2016constrained], Thm. 1,
        construction (21)).

        With a box :math:`\\{c + G \\xi\\}` containing the polytope (its box hull, widened
        by a relative 1e-7 against linear-program rounding) and
        :math:`\\sigma_i = \\min_{\\|\\xi\\|_\\infty \\le 1} h_i^\\top (c + G \\xi)`, the rows
        :math:`\\sigma \\le \\mathsf{H} x \\le \\mathsf{k}` become one new factor each:
        :math:`\\mathsf{H} G \\xi + \\mathrm{diag}((\\sigma - \\mathsf{k})/2) \\eta =
        (\\mathsf{k} + \\sigma)/2 - \\mathsf{H} c`. Rows that hold on the whole box hull are
        left out (exact: the polytope lies in the box). Equality rows become constraints
        :math:`\\mathsf{H}_= G \\xi = \\mathsf{k}_= - \\mathsf{H}_= c` (eq. (13) of the same
        source with a point as the second set). The empty polytope gives an empty set."""
        from .polytope import Polytope

        if not isinstance(P, Polytope):
            raise TypeError("from_polytope() takes a Polytope")
        n = P.dim
        if P.is_empty():
            return cls.empty(n)
        if not P.is_bounded():
            raise ValueError("only a bounded polytope is a constrained zonotope")
        B = P.box_hull()
        # the box hull comes from linear programs; widening it keeps the construction exact
        # (any box containing P works) and guards against a hull a little too small
        pad = 1e-7 * np.maximum(1.0, np.maximum(np.abs(B.lo), np.abs(B.hi)))
        lo, hi = B.lo - pad, B.hi + pad
        c = 0.5 * (lo + hi)
        G = np.diag(0.5 * (hi - lo))
        H, k = P.H, P.k
        sigma = H @ c - np.abs(H) @ np.diag(G)
        top = H @ c + np.abs(H) @ np.diag(G)
        keep = top > k
        H, k, sigma = H[keep], k[keep], sigma[keep]
        m = H.shape[0]
        Gx = np.hstack([G, np.zeros((n, m))])
        A = np.hstack([H @ G, np.diag(0.5 * (sigma - k))]) if m else np.zeros((0, n))
        b = 0.5 * (k + sigma) - H @ c
        size = np.abs(k) + np.abs(H) @ (np.abs(c) + np.diag(G))
        if P.H_eq.shape[0]:
            Aeq = np.hstack([P.H_eq @ G, np.zeros((P.H_eq.shape[0], m))])
            A = np.vstack([A, Aeq])
            b = np.concatenate([b, P.k_eq - P.H_eq @ c])
            size_eq = np.abs(P.k_eq) + np.abs(P.H_eq) @ (np.abs(c) + np.diag(G))
            size = np.concatenate([size, size_eq])
        return cls._with_rounding(c, Gx, A, b, 2 * ROW_ROUNDING * size)

    @classmethod
    def empty(cls, n: int) -> ConstrainedZonotope:
        """An empty set of :math:`\\mathbb{R}^n` (one factor with the constraint
        :math:`0 \\cdot \\xi = 1`)."""
        Z = cls(np.zeros(int(n)), np.zeros((int(n), 1)), np.zeros((1, 1)), [1.0])
        Z._empty = True
        return Z

    # ------------------------------------------------------------------ basic members
    @property
    def dim(self) -> int:
        """Dimension n."""
        return int(self.center.size)

    @property
    def n_generators(self) -> int:
        """Number p of generators (factors)."""
        return int(self.generators.shape[1])

    @property
    def n_constraints(self) -> int:
        """Number n_c of equality constraints on the factors."""
        return int(self.A.shape[0])

    @property
    def order(self) -> float:
        """Degrees-of-freedom order :math:`(p - n_c) / n` ([raghuraman2022setoperations],
        Sec. 2)."""
        return (self.n_generators - self.n_constraints) / self.dim

    def capabilities(self):
        """The capabilities this set offers (see :func:`ddma.core.has`)."""
        from .sets import BoxBounded

        caps = [Euclidean, SupportFunction, MeetsBoxes]
        if not self.is_empty():
            caps.append(BoxBounded)
        return tuple(caps)

    def is_empty(self) -> bool:
        """Whether no factor satisfies the constraints ([scott2016constrained], Prop. 2,
        eq. (19)): one linear program, cached. True only with a proof checked on the data
        (:func:`constraints_infeasible`), so it errs only towards False: a set that misses
        being non-empty by less than the slack of :meth:`contains` counts as non-empty."""
        if self._empty is None:
            self._empty = constraints_infeasible(self.A, self.b, self._largest(), self._rounding)
        return self._empty

    def factor_bounds(self):
        """``(lo, hi)``: the tightest interval of each factor :math:`\\xi_j` on the
        constraints (cached; :func:`factor_bounds`), or ``None`` for the empty set."""
        if self._factor_bounds is None:
            if self.is_empty():
                return None
            self._factor_bounds = factor_bounds(
                self.A,
                self.b,
                self.n_generators,
                largest=self._largest(),
                rounding=self._rounding,
            )
        return self._factor_bounds

    def _largest(self) -> float:
        """The largest number of the set, for the rounding allowed in its constraints."""
        parts = (self.center, self.generators, self.A, self.b)
        return float(max(np.abs(v).max(initial=0.0) for v in parts))

    def _rows(self):
        """``M = [G; A]`` and the error allowed in each row, without the part that comes from
        the point or box a test adds."""
        M = np.vstack([self.generators, self.A])
        largest = self._largest()
        size = np.abs(self.generators).sum(axis=1) + np.abs(self.center)
        return M, np.concatenate(
            [
                EQUATION_TOL + ROUNDING * size,
                _constraint_slack(self.A, self.b, largest) + self._rounding,
            ]
        )

    def contains(self, x, tol: float = TOL):
        """Membership of points (one boolean per row; a single point gives one boolean).

        The point is in the set when :math:`M \\xi = r` has a solution with
        :math:`\\|\\xi\\|_\\infty \\le 1`, where :math:`M = [G; A]` and :math:`r = [x - c; b]`
        ([scott2016constrained], Prop. 2, eq. (20)). The answer False is given only with a
        proof, a row vector :math:`y` with

        .. math:: y r > (1 + \\mathrm{tol}) \\, \\|y M\\|_1 + \\sum_i |y_i| \\epsilon_i,

        because every :math:`\\xi` with :math:`M \\xi = r` and :math:`\\|\\xi\\|_\\infty \\le
        1` has :math:`y r = y M \\xi \\le \\|y M\\|_1` [elementary]. A linear program proposes
        :math:`y`; the inequality is then evaluated on the data of the set (:func:`_excluded`),
        so an inaccurate or failing solver can only cause a wrong True.

        The slack :math:`\\epsilon_i` is the error allowed in equation :math:`i`: 1e-7, plus
        1e-12 times the equation's numbers (with :math:`|x_i| + |c_i|` for the rows of
        :math:`G`) and, for constraints, 1e-14 times the largest number of the set and the
        rounding estimated for it when the set was computed. So the test errs only towards
        True, for the set as stored; rounding in earlier operations is covered up to this
        slack. Three limits of a True answer:

        - a set whose numbers are near 1e-7 or smaller accepts nearby points of its own size:
          scale the set and the points up first;
        - the slack is in the equations, not a distance: when equations nearly depend on each
          other, or large generators cancel, an accepted point can lie further away;
        - in rare cases within the slack a set that :meth:`is_empty` calls empty contains
          points: ``tol`` applies here only.

        ``tol`` (finite, at least -1) changes the bound on the factors to :math:`1 + \\mathrm{tol}`;
        a generator :math:`g_j` then moves the boundary by up to :math:`\\mathrm{tol} |g_j|`.
        With a negative ``tol`` True means inside with that margin, up to the slack, and
        False proves nothing about the set itself."""
        if not -1.0 <= tol < np.inf:
            raise ValueError("tol must be finite and at least -1")
        a = np.asarray(x, float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        M, slack = self._rows()
        out = np.ones(a.shape[0], bool)
        for i, xi in enumerate(a):
            r = np.concatenate([xi - self.center, self.b])
            eps = slack.copy()
            eps[: self.dim] += ROUNDING * np.abs(xi)
            out[i] = not _excluded(M, r, r, eps, 1.0 + tol)
        return bool(out[0]) if single else out

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = d^\\top c + \\max \\{d^\\top G \\xi :
        \\|\\xi\\|_\\infty \\le 1, A \\xi = b\\}` for each row of ``D``: one linear program
        per direction [elementary: the definition]; ``-inf`` for the empty set. Without
        constraints it is :math:`d^\\top c + \\sum_i |d^\\top g_i|` (no linear program).

        The solver's tolerance is absolute, so for generators of size 1e-7 its answer can be too
        small. It is checked against the bound that its multipliers prove, and replaced by a
        proven bound (:func:`_linear_bound`) when the two differ."""
        D = np.atleast_2d(np.asarray(D, float))
        if D.shape[1] != self.dim:
            raise ValueError(f"directions must have {self.dim} coordinates")
        if self.is_empty():
            return np.full(D.shape[0], -np.inf)
        base = D @ self.center
        if self.n_constraints == 0:
            return base + np.abs(D @ self.generators).sum(axis=1)
        out = np.empty(D.shape[0])
        for i, d in enumerate(D):
            g = d @ self.generators
            size, most = float(np.abs(g).max(initial=0.0)), float(np.abs(g).sum())
            st, _, v, y = _linprog(-g, A_eq=self.A, b_eq=self.b, multipliers=True)
            # the set is not empty (checked above); if the solver still calls this program
            # infeasible (constraints met only up to its tolerance), bound it by the zonotope
            # without the constraints, a superset
            out[i] = base[i] - v if st == 0 else base[i] + most
            if st == 0 and size > 0 and np.abs(g + y @ self.A).sum() - y @ self.b + v > 1e-8 * most:
                bound = _linear_bound(g / size, self.A, self.b, self._rounding)
                out[i] = base[i] + max(-v, size * bound)
        return out

    def box_hull(self) -> Box:
        """The smallest box containing the set, up to the solver's accuracy (2n linear
        programs, [scott2016constrained], Sec. 5). Each side is a bound that holds for every
        point of the set as stored, evaluated on the data (:func:`_linear_bound`), so an
        inaccurate or failing solver can only make the box larger. Raises ``ValueError`` for
        the empty set."""
        if self.is_empty():
            raise ValueError("the empty set has no box hull")
        G = self.generators
        A, b, e = self.A, self.b, self._rounding
        hi = np.array([_linear_bound(g, A, b, e) for g in G])
        lo = np.array([-_linear_bound(-g, A, b, e) for g in G])
        lo, hi = self.center + lo, self.center + hi
        # the two bounds of a set that is almost a point can cross by rounding
        return Box(np.minimum(lo, hi), np.maximum(lo, hi))

    def meets_boxes(self, lo, hi) -> np.ndarray:
        """One boolean per row of the closed boxes ``[lo, hi]`` (k, n): whether some
        :math:`\\xi` with :math:`\\|\\xi\\|_\\infty \\le 1`, :math:`A \\xi = b` puts
        :math:`c + G \\xi` in the box (at most one linear program per box; [elementary: the
        definition]). False only with a proof checked on the data (:func:`_excluded` for
        :math:`l - c \\le G \\xi \\le u - c`, :math:`A \\xi = b`, with the slack of
        :meth:`contains`), so it errs only towards True. Bounds that the zonotope without
        constraints cannot reach are left out. A box with ``lo > hi`` is empty and gives
        False."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.dim:
            raise ValueError(f"boxes must be rows of {self.dim} bounds")
        n = self.dim
        M, slack = self._rows()
        size = np.abs(self.generators).sum(axis=1)
        out = np.zeros(lo.shape[0], bool)
        for i in range(lo.shape[0]):
            if np.any(lo[i] > hi[i]):
                continue
            low, high = lo[i] - self.center, hi[i] - self.center
            low = np.where(low > -size, low, -np.inf)
            high = np.where(high < size, high, np.inf)
            if np.all(np.isinf(low) & np.isinf(high)):
                out[i] = not self.is_empty()
                continue
            eps = slack.copy()
            for given, kept in ((lo[i], low), (hi[i], high)):
                eps[:n] += ROUNDING * np.where(np.isfinite(kept), np.abs(given), 0.0)
            out[i] = not _excluded(
                M, np.concatenate([low, self.b]), np.concatenate([high, self.b]), eps
            )
        return out

    # ------------------------------------------------------------------ operations
    def linear_map(self, R) -> ConstrainedZonotope:
        """:math:`R Z = \\{R G, R c, A, b\\}` for a matrix ``R`` (m, n) or a scalar
        ([scott2016constrained], Prop. 1, eq. (11); exact)."""
        if np.ndim(R) == 0:
            R = float(R) * np.eye(self.dim)
        R = np.atleast_2d(np.asarray(R, float))
        if R.shape[1] != self.dim:
            raise ValueError(f"the map must have {self.dim} columns")
        out = ConstrainedZonotope(R @ self.center, R @ self.generators, self.A, self.b)
        out._rounding = self._rounding
        out._empty, out._factor_bounds = self._empty, self._factor_bounds
        return out

    def affine_map(self, R, t=None) -> ConstrainedZonotope:
        """:math:`R Z + t` (exact)."""
        out = self.linear_map(R)
        return out if t is None else out.translate(t)

    def translate(self, v) -> ConstrainedZonotope:
        """:math:`Z + v` (exact); ``v`` must have ``dim`` entries."""
        v = np.asarray(v, float).reshape(-1)
        if v.size != self.dim:
            raise ValueError(f"the shift must have {self.dim} entries, got {v.size}")
        out = ConstrainedZonotope(self.center + v, self.generators, self.A, self.b)
        out._rounding = self._rounding
        out._empty, out._factor_bounds = self._empty, self._factor_bounds
        return out

    def reflect(self) -> ConstrainedZonotope:
        """:math:`-Z` (exact)."""
        return self.linear_map(-1.0)

    def minkowski_sum(self, other) -> ConstrainedZonotope:
        """:math:`Z \\oplus W = \\{[G_Z\\ G_W], c_Z + c_W, \\mathrm{blkdiag}(A_Z, A_W),
        [b_Z; b_W]\\}` ([scott2016constrained], Prop. 1, eq. (12); exact). ``other``: a
        constrained zonotope, zonotope, bounded box, or a point (a translation)."""
        if not hasattr(other, "dim") and np.ndim(other) <= 1:
            return self.translate(other)
        W = as_constrained_zonotope(other, self.dim)
        if self.is_empty() or W.is_empty():
            return ConstrainedZonotope.empty(self.dim)
        A = _blkdiag(self.A, W.A)
        return ConstrainedZonotope._with_rounding(
            self.center + W.center,
            np.hstack([self.generators, W.generators]),
            A,
            np.concatenate([self.b, W.b]),
            np.concatenate([self._rounding, W._rounding]),
        )

    def cartesian_product(self, other) -> ConstrainedZonotope:
        """:math:`Z \\times W = \\{(z, w)\\}` = centre :math:`(c_Z, c_W)`, generators
        :math:`\\mathrm{blkdiag}(G_Z, G_W)`, constraints :math:`\\mathrm{blkdiag}(A_Z, A_W)`,
        :math:`(b_Z, b_W)` (exact; [alanwar2023datadriven], eq. (3) for zonotopes; with
        constraints [elementary: the factors of the two sets are independent])."""
        W = as_constrained_zonotope(other)
        return ConstrainedZonotope._with_rounding(
            np.concatenate([self.center, W.center]),
            _blkdiag(self.generators, W.generators),
            _blkdiag(self.A, W.A),
            np.concatenate([self.b, W.b]),
            np.concatenate([self._rounding, W._rounding]),
        )

    def intersection(self, other, R=None) -> ConstrainedZonotope:
        """The generalized intersection :math:`Z \\cap_R Y = \\{z \\in Z : R z \\in Y\\}`
        (``R`` defaults to the identity, the plain intersection; exact).

        ``other`` a constrained zonotope, zonotope or bounded box: generators
        :math:`[G_Z\\ 0]`, centre :math:`c_Z`, constraints
        :math:`\\begin{bmatrix} A_Z & 0 \\\\ 0 & A_Y \\\\ R G_Z & -G_Y \\end{bmatrix} \\xi =
        \\begin{bmatrix} b_Z \\\\ b_Y \\\\ c_Y - R c_Z \\end{bmatrix}`
        ([scott2016constrained], Prop. 1, eq. (13)). ``other`` a
        :class:`~ddma.core.Polytope` (bounded or not): one half-space at a time
        (:meth:`intersect_halfspace` with :math:`R^\\top h_i`) and each equality row
        :math:`h^\\top R z = f` as the constraint :math:`h^\\top R G \\xi = f - h^\\top R c`
        (eq. (13) with the point :math:`f` as :math:`Y` and :math:`h^\\top R` as the map)."""
        from .polytope import Polytope

        Rm = np.eye(self.dim) if R is None else np.atleast_2d(np.asarray(R, float))
        if Rm.shape[1] != self.dim:
            raise ValueError(f"R must have {self.dim} columns")
        if isinstance(other, Polytope):
            if other.dim != Rm.shape[0]:
                raise ValueError("dimensions differ")
            if other.is_empty():
                return ConstrainedZonotope.empty(self.dim)
            out = self
            for h, f in zip(other.H, other.k):
                # the entries of R^T h can cancel: their rounding goes with them
                out = out._cut(Rm.T @ h, float(f), ROW_ROUNDING * (np.abs(Rm.T) @ np.abs(h)))
            if other.H_eq.shape[0]:
                HR = other.H_eq @ Rm
                reach = np.abs(out.center) + np.abs(out.generators).sum(axis=1)
                size = np.abs(other.k_eq) + np.abs(other.H_eq) @ np.abs(Rm) @ reach
                out = ConstrainedZonotope._with_rounding(
                    out.center,
                    out.generators,
                    np.vstack([out.A, HR @ out.generators]),
                    np.concatenate([out.b, other.k_eq - HR @ out.center]),
                    np.concatenate([out._rounding, ROW_ROUNDING * size]),
                )
            return out
        Y = as_constrained_zonotope(other, Rm.shape[0])
        pz, py = self.n_generators, Y.n_generators
        A = np.vstack(
            [
                np.hstack([self.A, np.zeros((self.n_constraints, py))]),
                np.hstack([np.zeros((Y.n_constraints, pz)), Y.A]),
                np.hstack([Rm @ self.generators, -Y.generators]),
            ]
        )
        b = np.concatenate([self.b, Y.b, Y.center - Rm @ self.center])
        size = np.abs(Y.center) + np.abs(Y.generators).sum(axis=1)
        size = size + np.abs(Rm) @ (np.abs(self.center) + np.abs(self.generators).sum(axis=1))
        return ConstrainedZonotope._with_rounding(
            self.center,
            np.hstack([self.generators, np.zeros((self.dim, py))]),
            A,
            b,
            np.concatenate([self._rounding, Y._rounding, ROW_ROUNDING * size]),
        )

    def intersect_halfspace(self, h, f) -> ConstrainedZonotope:
        """:math:`Z \\cap \\{x : h^\\top x \\le f\\}` with one new generator and one new
        constraint ([raghuraman2022setoperations], Thm. 1, eq. (5) for zonotopes and
        eq. (10) for constrained zonotopes): with
        :math:`d_m = f - h^\\top c + \\sum_i |h^\\top g_i|`, generators :math:`[G\\ 0]` and the
        new constraint :math:`h^\\top G \\xi + \\tfrac{d_m}{2} \\xi_{p+1} = f - h^\\top c -
        \\tfrac{d_m}{2}`. Exact. The source asks that the zonotope :math:`\\{c + G\\xi\\}`
        meets the hyperplane; its proof uses this only to have :math:`d_m \\ge 0`, so ddma
        applies the formula whenever :math:`d_m \\ge 0` [elementary: the proof unchanged] and
        returns the empty set when :math:`d_m < 0` (then even the unconstrained zonotope lies
        in :math:`h^\\top x > f`).

        Rounding: :math:`h^\\top c` can be a sum of large terms that cancel. The rounding of
        these terms is stored with the new constraint. A negative :math:`d_m` that such
        rounding or the slack of :meth:`contains` in the coordinates explains can come from a
        plane that only touches the set: the plane is moved to where it touches, and the
        shift counts as rounding of the constraint."""
        h = np.asarray(h, float).reshape(-1)
        if h.size != self.dim:
            raise ValueError(f"h must have {self.dim} entries")
        return self._cut(h, float(f), np.zeros(self.dim))

    def _cut(self, h, f: float, h_rounding) -> ConstrainedZonotope:
        """:meth:`intersect_halfspace` for an ``h`` with the given rounding in its entries."""
        hG = h @ self.generators
        hc, spread = h @ self.center, np.abs(hG).sum()
        dm = f - hc + spread
        reach = np.abs(self.center) + np.abs(self.generators).sum(axis=1)
        rounding = ROW_ROUNDING * (abs(f) + np.abs(h) @ reach) + h_rounding @ reach
        if dm < -(np.abs(h) @ (EQUATION_TOL + ROUNDING * reach) + rounding):
            return ConstrainedZonotope.empty(self.dim)
        rounding += max(-dm, 0.0)
        right = f - hc - 0.5 * dm if dm >= 0 else -spread  # moved onto the touching plane
        dm = max(dm, 0.0)
        A = np.vstack(
            [
                np.hstack([self.A, np.zeros((self.n_constraints, 1))]),
                np.concatenate([hG, [0.5 * dm]])[None, :],
            ]
        )
        b = np.concatenate([self.b, [right]])
        G = np.hstack([self.generators, np.zeros((self.dim, 1))])
        rounding = np.concatenate([self._rounding, [rounding]])
        return ConstrainedZonotope._with_rounding(self.center, G, A, b, rounding)

    def reduce(
        self,
        order=None,
        *,
        max_generators=None,
        max_constraints=None,
        method: str = "girard",
        rescale: bool = True,
    ) -> ConstrainedZonotope:
        """A constrained zonotope containing this one with fewer constraints and
        generators ([scott2016constrained], Sec. 4; see
        :func:`~ddma.core.geometry.zonotope_reduction.reduce_constrained_zonotope`)."""
        from .zonotope_reduction import reduce_constrained_zonotope

        return reduce_constrained_zonotope(
            self,
            order,
            max_generators=max_generators,
            max_constraints=max_constraints,
            method=method,
            rescale=rescale,
        )

    def to_polytope(self):
        """The same set as a :class:`~ddma.core.Polytope` (exact): the image under
        :math:`\\xi \\mapsto c + G\\xi` of the factor polytope :math:`\\{\\xi :
        \\|\\xi\\|_\\infty \\le 1, A\\xi = b\\}` (:meth:`Polytope.affine_image`, whose
        source and limits apply). At most ``MAX_POLYTOPE_GENERATORS`` generators."""
        from .polytope import Polytope

        p = self.n_generators
        if self.is_empty():
            return Polytope.empty(self.dim)
        if p > MAX_POLYTOPE_GENERATORS:
            raise ValueError(
                f"{p} generators; at most {MAX_POLYTOPE_GENERATORS} are converted to a polytope"
            )
        if p == 0:
            return Polytope.from_vertices(self.center[None, :])
        Ip = np.eye(p)
        F = Polytope(np.vstack([Ip, -Ip]), np.ones(2 * p), self.A, self.b)
        return F.affine_image(self.generators, self.center)

    # ------------------------------------------------------------------ plain data
    def __eq__(self, other) -> bool:
        return (
            isinstance(other, ConstrainedZonotope)
            and np.array_equal(self.center, other.center)
            and np.array_equal(self.generators, other.generators)
            and np.array_equal(self.A, other.A)
            and np.array_equal(self.b, other.b)
        )

    __hash__ = None

    def __reduce__(self):
        return (
            type(self),
            (np.array(self.center), np.array(self.generators), np.array(self.A), np.array(self.b)),
            {"_rounding": np.array(self._rounding)},
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity: CORA's ``conZonotope(c, G, A, b)``), with the
        rounding of the constraints as ``rounding`` when it is above the default."""
        out = {
            "type": "constrained_zonotope",
            "center": self.center.tolist(),
            "generators": self.generators.tolist(),
            "A": self.A.tolist(),
            "b": self.b.tolist(),
        }
        if np.any(self._rounding > _row_errors(self.A, self.b)):
            out["rounding"] = self._rounding.tolist()
        return out

    @classmethod
    def from_dict(cls, d) -> ConstrainedZonotope:
        """Inverse of :meth:`to_dict`."""
        c = np.atleast_1d(np.asarray(d["center"], float))
        G = np.asarray(d.get("generators") or np.zeros((c.size, 0)), float).reshape(c.size, -1)
        A = d.get("A") or None
        A = None if A is None else np.asarray(A, float).reshape(-1, G.shape[1])
        b = d.get("b") or None
        return cls._with_rounding(c, G, A, b, d.get("rounding", 0.0))

    def __repr__(self) -> str:
        return (
            f"ConstrainedZonotope(dim={self.dim}, n_generators={self.n_generators}, "
            f"n_constraints={self.n_constraints})"
        )


def _blkdiag(X, Y) -> np.ndarray:
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    out = np.zeros((X.shape[0] + Y.shape[0], X.shape[1] + Y.shape[1]))
    out[: X.shape[0], : X.shape[1]] = X
    out[X.shape[0] :, X.shape[1] :] = Y
    return out


def as_constrained_zonotope(S, dim: int | None = None) -> ConstrainedZonotope:
    """``S`` as a :class:`ConstrainedZonotope` when that is exact: a constrained zonotope,
    a :class:`~ddma.core.Zonotope`, a bounded :class:`~ddma.core.Box` or a bounded
    :class:`~ddma.core.Polytope` (other sets raise ``TypeError``)."""
    from .polytope import Polytope

    if isinstance(S, ConstrainedZonotope):
        Z = S
    elif isinstance(S, Zonotope):
        Z = ConstrainedZonotope.from_zonotope(S)
    elif isinstance(S, Box):
        Z = ConstrainedZonotope.from_box(S)
    elif isinstance(S, Polytope):
        Z = ConstrainedZonotope.from_polytope(S)
    else:
        raise TypeError(f"cannot convert {type(S).__name__} to a constrained zonotope exactly")
    if dim is not None and Z.dim != dim:
        raise ValueError(f"dimensions differ ({Z.dim} and {dim})")
    return Z
