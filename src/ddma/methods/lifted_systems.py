"""Affine models in a larger space (Koopman-like lifted systems) and a way to compare them
(Aspeel and Ozay 2024, `aspeel2024simulation`; R-0156).

A nonlinear system :math:`x^+ = f(x, u)` can be over-approximated by an affine one with more
states, :math:`y^+ \\in A y + B u \\oplus W`, started at :math:`y(0) = \\psi(x(0))` and read
through :math:`x = [I\\ 0]\\, y`. The lifting :math:`\\psi(x) = (x, \\bar\\psi(x))` adds chosen
functions of the state as coordinates. This module

- finds such a model for a polynomial system and proves that it contains the system
  (:func:`fit_lifted_system`, :func:`check_lifted_system`; Thm. 6, Sec. 4.1);
- compares two lifted models of any dimensions (:func:`find_refinement`; Def. 9, Thm. 7): when
  :math:`Y \\preceq Z`, every behaviour of :math:`Y` is one of :math:`Z` (Thm. 3), and a
  controller that reads the outputs :math:`x(0), \\dots, x(t)` and works for :math:`Z` works
  unchanged for :math:`Y` (Thm. 4, Cor. 5);
- proves that :math:`Y \\preceq Z` is false by one run of :math:`Y` that :math:`Z` does not have
  (:func:`find_counterexample`; the contrapositive of Thm. 3);
- puts the two together (:func:`compare_lifted_systems`).

Every yes and every no is checked in exact arithmetic on the numbers as stored; solvers only
propose. "Undecided" means that neither was found.

Restrictions: the output set :math:`X`, the input set :math:`U` and the sets :math:`W` are boxes
(the paper: polytopes, and semialgebraic :math:`X \\times U` in Sec. 4.1).
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    Equal,
    Guarantee,
    LinearSystem,
    Method,
    Relation,
    RelationHolds,
    SameInput,
)
from ..core.system.statespace import DiscreteTimeSystem
from ..numerics.polynomials import (
    Polynomial,
    as_polynomial,
    polynomial_range,
    polynomial_variables,
)

__all__ = [
    "PolynomialSystem",
    "AffineLiftedSystem",
    "LiftedStates",
    "LiftingWitness",
    "RefinementWitness",
    "FitReport",
    "Refinement",
    "Counterexample",
    "Comparison",
    "fit_lifted_system",
    "check_lifted_system",
    "find_refinement",
    "find_counterexample",
    "compare_lifted_systems",
    "lifted_abstraction",
    "refinement_abstraction",
]

SOURCE = "aspeel2024simulation"
_TIGHT = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
_ZERO = Fraction(0)


def _finite_box(S, what) -> Box:
    if not isinstance(S, Box):
        raise TypeError(f"{what} must be a Box")
    if not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
        raise ValueError(f"{what} must be bounded")
    return S


def _exact(M) -> np.ndarray:
    """The entries as fractions (a float stands for exactly itself)."""
    M = np.asarray(M)
    out = np.empty(M.shape, dtype=object)
    for i in np.ndindex(M.shape):
        v = M[i]
        out[i] = v if isinstance(v, Fraction) else Fraction(float(v))
    return out


def _frozen(M) -> np.ndarray:
    out = _exact(M)
    out.setflags(write=False)
    return out


def _dot(A, B) -> np.ndarray:
    """Matrix product of arrays of fractions, also when a dimension is 0."""
    if A.shape[1] == 0 or 0 in (A.shape[0], *B.shape[1:]):
        return np.full((A.shape[0], *B.shape[1:]), _ZERO, dtype=object)
    return A.dot(B)


def _rows(v, dim, what) -> tuple:
    """(rows, whether ``v`` was one point). A flat list must be exactly one point."""
    v = np.asarray(v, float)
    if v.ndim <= 1:
        if v.size != dim:
            raise ValueError(f"{what} needs {dim} coordinates, or one row per point")
        return v.reshape(1, dim), True
    if v.ndim != 2 or v.shape[1] != dim:
        raise ValueError(f"{what} needs rows of {dim} coordinates")
    return v, False


# ----------------------------------------------------------------------------- systems


@dataclass(frozen=True, eq=False)
class PolynomialSystem:
    """:math:`x^+ = f(x, u)` with polynomial :math:`f` on boxes :math:`X`, :math:`U` (an
    unlifted system, single-valued; Sec. 4.1, Assumption 1).

    ``dynamics(x, u)`` takes the lists of coordinates and returns the list of next coordinates,
    written with ``+ - *`` and integer powers. Numbers in it are read as the floats they are.
    """

    dynamics: Callable
    X: Box
    U: Box
    name: str = ""
    polynomials: tuple = field(init=False)

    def __post_init__(self):
        _finite_box(self.X, "X")
        _finite_box(self.U, "U")
        n, m = self.X.dim, self.U.dim
        v = polynomial_variables(n + m)
        f = tuple(as_polynomial(p, n + m) for p in self.dynamics(v[:n], v[n:]))
        if len(f) != n:
            raise ValueError(f"dynamics must return {n} coordinates, got {len(f)}")
        object.__setattr__(self, "polynomials", f)

    def step(self, x, u) -> np.ndarray:
        """:math:`f(x, u)` for rows of ``x`` and ``u``; one point of either goes with all rows
        of the other."""
        (x, one_x), (u, one_u) = _rows(x, self.X.dim, "x"), _rows(u, self.U.dim, "u")
        if len(x) != len(u) and 1 not in (len(x), len(u)):
            raise ValueError("x and u need the same number of rows")
        N = len(u) if len(x) == 1 else len(x)
        z = np.hstack([np.broadcast_to(a, (N, a.shape[1])) for a in (x, u)])
        out = np.stack([p(z) for p in self.polynomials], axis=1)
        return out[0] if one_x and one_u else out

    def as_system(self) -> DiscreteTimeSystem:
        """The ddma system with state set :math:`X` and output :math:`x` (one object, so that
        :func:`ddma.core.compose` recognises it)."""
        if "_system" not in self.__dict__:
            t = DiscreteTimeSystem(
                lambda x, u, w=None: self.step(x, u), self.X, self.U, name=self.name
            )
            object.__setattr__(self, "_system", t)
        return self._system


def _lifting(extra, n) -> tuple:
    if extra is None:
        return ()
    if callable(extra):
        extra = extra(polynomial_variables(n))
    return tuple(as_polynomial(p, n) for p in extra)


@dataclass(frozen=True, eq=False)
class LiftedStates:
    """:math:`\\psi(X) = \\{(x, \\bar\\psi(x)) : x \\in X\\}`, the initial states of a lifted
    system."""

    X: Box
    extra: tuple

    @property
    def dim(self) -> int:
        """Dimension of the lifted space."""
        return self.X.dim + len(self.extra)

    def lift(self, x) -> np.ndarray:
        """:math:`\\psi(x)` for rows of ``x`` (or one point)."""
        x, single = _rows(x, self.X.dim, "x")
        out = np.column_stack([x, *(p(x) for p in self.extra)])
        return out[0] if single else out

    def contains(self, y):
        """Boolean per row: the point is :math:`\\psi(x)` of its own first coordinates (as
        computed by :meth:`lift`), and they lie in :math:`X`."""
        Y = np.atleast_2d(np.asarray(y, float))
        x = Y[:, : self.X.dim]
        out = self.X.contains(x.reshape(-1, self.X.dim)) & np.all(self.lift(x) == Y, axis=1)
        return bool(out[0]) if np.ndim(y) <= 1 else out

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` lifted points of uniform samples of :math:`X`."""
        return self.lift(self.X.sample(rng, n))


@dataclass(frozen=True, eq=False)
class AffineLiftedSystem:
    """:math:`y^+ \\in A y + B u \\oplus W`, :math:`y(0) = \\psi(x(0))`, output
    :math:`x = [I\\ 0]\\, y` (Def. 5 with Assumption 2 of the paper).

    - ``X``, ``U``: boxes of outputs and inputs; runs are considered while :math:`x \\in X`;
    - ``extra``: the coordinates that :math:`\\psi` adds to :math:`x`, as a function of the list
      of coordinates of :math:`x` that returns a list, as polynomials, or None (no lifting);
    - ``A``, ``B``, ``W``: matrices and a box in the lifted space.
    """

    X: Box
    U: Box
    extra: Any
    A: Any
    B: Any
    W: Box
    name: str = ""

    def __post_init__(self):
        _finite_box(self.X, "X")
        _finite_box(self.U, "U")
        _finite_box(self.W, "W")
        object.__setattr__(self, "extra", _lifting(self.extra, self.X.dim))
        n = self.n
        for k, cols in (("A", n), ("B", self.U.dim)):
            M = np.array(getattr(self, k), dtype=float)
            if M.shape != (n, cols) or not np.all(np.isfinite(M)):
                raise ValueError(f"{k} must be a finite matrix of shape {(n, cols)}")
            M.setflags(write=False)
            object.__setattr__(self, k, M)
        if self.W.dim != n:
            raise ValueError(f"W must have dimension {n}")

    @property
    def n_x(self) -> int:
        """Number of outputs."""
        return self.X.dim

    @property
    def n(self) -> int:
        """Dimension of the lifted system."""
        return self.X.dim + len(self.extra)

    @property
    def lifted_states(self) -> LiftedStates:
        """The initial states :math:`\\psi(X)`."""
        return LiftedStates(self.X, self.extra)

    def lift(self, x) -> np.ndarray:
        """:math:`\\psi(x)`."""
        return self.lifted_states.lift(x)

    def inflate(self, by) -> AffineLiftedSystem:
        """The same system with every bound of ``W`` moved outwards by ``by`` (a number or one
        per coordinate), as in Sec. 5 of the paper."""
        by = np.broadcast_to(np.asarray(by, float), (self.n,))
        if np.any(by < 0):
            raise ValueError("by must not be negative")
        return AffineLiftedSystem(self.X, self.U, self.extra, self.A, self.B,
                                  Box(self.W.lo - by, self.W.hi + by), self.name)  # fmt: skip

    def relevant(self) -> np.ndarray:
        """Indices of the coordinates that can influence an output at some later step. Leaving
        the others out changes no behaviour (R-0156, item 5)."""
        keep = set(range(self.n_x))
        while True:
            more = {j for j in range(self.n) if np.any(self.A[sorted(keep), j] != 0)} | keep
            if more == keep:
                return np.array(sorted(keep), dtype=int)
            keep = more

    def as_system(self) -> LinearSystem:
        """The ddma system: states :math:`X \\times \\mathbb{R}^{n - n_x}` (the domain of the
        paper), initial states :math:`\\psi(X)`, outputs in :math:`X`; one object, so that
        :func:`ddma.core.compose` recognises it."""
        if "_system" not in self.__dict__:
            inf = np.full(self.n - self.n_x, np.inf)
            t = LinearSystem(
                A=self.A, B=self.B, E=np.eye(self.n), C=np.eye(self.n)[: self.n_x],
                state_space=Box(np.r_[self.X.lo, -inf], np.r_[self.X.hi, inf]),
                input_space=self.U, disturbance=self.W, output_space=self.X,
                initial=self.lifted_states, name=self.name,
            )  # fmt: skip
            object.__setattr__(self, "_system", t)
        return self._system


# --------------------------------------------------- a lifted system that contains a given one


@dataclass(frozen=True, eq=False)
class FitReport:
    """What :func:`fit_lifted_system` returns: ``model`` contains ``system`` (proven).

    ``objective`` is the paper's cost :math:`\\sum_i |h_i|` (absolute values of all bounds of
    ``model.W``); ``solver_objective`` the value the solver claimed (smaller than
    ``objective`` when a side of ``W`` does not contain 0, see :func:`fit_lifted_system`);
    ``exact_rows`` the rows that hold without any error term but a constant."""

    system: PolynomialSystem
    model: AffineLiftedSystem
    objective: float
    solver_objective: float
    exact_rows: tuple
    method: str


def _residuals(system, model) -> list:
    """The polynomials :math:`\\psi(f(x, u)) - A \\psi(x) - B u`, exactly."""
    n, m = system.X.dim, system.U.dim
    v = polynomial_variables(n + m)
    target = [*system.polynomials, *(p.compose(system.polynomials) for p in model.extra)]
    basis = [*v[:n], *(p.compose(v[:n]) for p in model.extra), *v[n:]]
    out = []
    for t, a in zip(target, np.hstack([model.A, model.B]), strict=True):
        for c, q in zip(a, basis, strict=True):
            t = t - q * float(c)
        out.append(t)
    return out


def _have_same_sets(a, b) -> bool:
    return all(
        np.array_equal(p.lo, q.lo) and np.array_equal(p.hi, q.hi)
        for p, q in ((a.X, b.X), (a.U, b.U))
    )


def _same_sets(a, b):
    if not _have_same_sets(a, b):
        raise ValueError("the two systems need the same sets X and U")


def check_lifted_system(system: PolynomialSystem, model: AffineLiftedSystem) -> bool:
    """Whether :math:`\\psi(f(x, u)) \\in A \\psi(x) + B u \\oplus W` is proven for all
    :math:`x \\in X`, :math:`u \\in U` (Thm. 6, eq. (4a)): then ``model`` simulates ``system``.
    False means not proven: the bounds used are within about 1e-9 of the exact ones, or wider
    when the subdivision reaches its limit (:func:`ddma.numerics.polynomials.polynomial_range`)."""
    _same_sets(system, model)
    lo = np.r_[system.X.lo, system.U.lo]
    hi = np.r_[system.X.hi, system.U.hi]
    for i, r in enumerate(_residuals(system, model)):
        a, b = polynomial_range(r, lo, hi)
        if a < model.W.lo[i] or b > model.W.hi[i]:
            return False
    return True


def _solve_exactly(M, b):
    """One solution of :math:`M z = b` and a basis of the kernel over the fractions, or None."""
    rows, cols = M.shape
    T = np.empty((rows, cols + 1), dtype=object)
    T[:, :cols], T[:, cols] = M, b
    pivots, r = [], 0
    for j in range(cols):
        k = next((i for i in range(r, rows) if T[i, j] != 0), None)
        if k is None:
            continue
        T[[r, k]] = T[[k, r]]
        T[r] = T[r] / T[r, j]
        for i in range(rows):
            if i != r and T[i, j] != 0:
                T[i] = T[i] - T[r] * T[i, j]
        pivots.append(j)
        r += 1
        if r == rows:
            break
    if any(T[i, cols] != 0 for i in range(r, rows)):
        return None
    z = np.full(cols, _ZERO, dtype=object)
    z[pivots] = T[:r, cols]
    kernel = []
    for j in sorted(set(range(cols)) - set(pivots)):
        k = np.full(cols, _ZERO, dtype=object)
        k[j] = Fraction(1)
        k[pivots] = -T[:r, j]
        kernel.append(k)
    return z, kernel


def _combination(target: Polynomial, basis):
    """Coefficients with ``target = sum of coefficients * basis + constant``, or None."""
    zero = (0,) * target.n
    mono = sorted(set().union(target.terms, *(q.terms for q in basis)) - {zero})
    if not mono:
        return np.full(len(basis), _ZERO, dtype=object)
    M = np.array([[q.terms.get(e, _ZERO) for q in basis] for e in mono], dtype=object)
    sol = _solve_exactly(
        M.reshape(len(mono), len(basis)),
        np.array([target.terms.get(e, _ZERO) for e in mono], dtype=object),
    )
    return None if sol is None else sol[0]


def _linprog(c, A_ub, b_ub, bounds, what, options=None):
    try:
        from scipy.optimize import linprog
    except ImportError as e:  # pragma: no cover
        raise ImportError(f"{what} needs SciPy") from e
    return linprog(c, A_ub, b_ub, bounds=bounds, method="highs", options=options or {})


def _fit_cutting(target, basis, lo, hi, tie_break, tol, max_rounds):
    """One row: minimise |b| + |a| + tie_break * sum |c| max |q| with target - c basis in [a, b]
    on the box, in units of the largest |target|, by a linear program on points; the points
    where the result is worst are added."""
    d = len(lo)
    per_axis = next(k for k in (9, 5, 3, 2, 1) if k**d <= 3000 or k == 1)
    if per_axis > 1:
        s = (1 - np.cos(np.pi * np.arange(per_axis) / (per_axis - 1))) / 2
        pts = np.array(list(itertools.product(s, repeat=d)))
    else:
        rng = np.random.default_rng(0)
        pts = np.r_[rng.random((1500, d)), rng.integers(0, 2, (1500, d))]
    pts = lo + pts * (hi - lo)
    k = len(basis)
    scale = np.array([max(1e-12, np.abs(q(pts)).max()) for q in basis])
    unit = np.abs(target(pts)).max() or 1.0
    cost = np.r_[np.zeros(k), 1.0, 1.0, tie_break * np.ones(k)]  # c, |b|, |a|, |c|, all scaled
    bounds = [(None, None)] * k + [(0, None)] * (2 + k)
    level = max(tol, 1e-3)  # the search for the worst points starts coarse
    for _ in range(max_rounds):
        P, t = np.stack([q(pts) for q in basis], axis=1) / scale, target(pts) / unit
        one, zero, Z = np.ones((len(t), 1)), np.zeros((len(t), 1)), np.zeros((len(t), k))
        eye, z2 = np.eye(k), np.zeros((k, 2))
        G = np.block([[-P, -one, zero, Z], [P, zero, -one, Z],
                      [eye, z2, -np.eye(k)], [-eye, z2, -np.eye(k)]])  # fmt: skip
        res = _linprog(cost, G, np.r_[-t, t, np.zeros(2 * k)], bounds, "the fit", _TIGHT)
        if res.x is None:  # pragma: no cover - the program always has a solution
            raise RuntimeError(f"the linear program failed: {res.message}")
        c, value = res.x[:k] * unit / scale, res.x[k : k + 2] * unit
        r = target
        for a, q in zip(c, basis, strict=True):
            r = r - q * float(a)
        *_, xa, xb = polynomial_range(r, lo, hi, tol=level * unit / 4, max_boxes=2000, points=True)
        worst = np.vstack([xa, xb])
        e = r(worst)
        miss = max(e.max() - value[0], -e.min() - value[1]) / unit
        if miss <= tol and level <= tol:
            break
        if miss <= level:
            level = max(tol, level / 10)
        pts = np.vstack([pts, worst])
    else:
        warnings.warn(
            f"the fit stopped after {max_rounds} rounds; its error box is proven but may be "
            "larger than the smallest one",
            stacklevel=3,
        )
    return c, float(value.sum())


def _fit_sos(target, basis, lo, hi, solver):
    """One row by sums of squares (eq. (6), (7) of the paper, for a box template): both
    b - r and r - a equal s_0 + sum_j s_j (1 - t_j^2) with s_0, s_j sums of squares, t the
    variables scaled to [-1, 1]. Returns the coefficients and the solver's cost."""
    try:
        import cvxpy as cp
    except ImportError as e:
        raise ImportError("method='sos' needs cvxpy (pip install 'ddma[sdp]')") from e
    d = len(lo)
    t = polynomial_variables(d)
    to_box = [t[i] * ((hi[i] - lo[i]) / 2) + (lo[i] + hi[i]) / 2 for i in range(d)]
    target, basis = target.compose(to_box), [q.compose(to_box) for q in basis]
    unit = max([abs(float(a)) for a in target.terms.values()], default=0.0) or 1.0
    target = target / unit
    scale = np.array([_size(q, -np.ones(d), np.ones(d)) for q in basis])
    basis = [q / s for q, s in zip(basis, scale, strict=True)]
    half = max(1, (max(q.degree for q in (target, *basis)) + 1) // 2)

    def monomials(k):
        return [e for e in itertools.product(range(k + 1), repeat=d) if sum(e) <= k]

    rows = {e: i for i, e in enumerate(monomials(2 * half))}

    def gram(k, shift):
        """matrix that maps vec(G) to the coefficients of z' G z * (1 - t_shift^2)"""
        z = monomials(k)
        M = np.zeros((len(rows), len(z) ** 2))
        for (i, e), (j, f) in itertools.product(enumerate(z), repeat=2):
            g = tuple(a + b for a, b in zip(e, f, strict=True))
            M[rows[g], i * len(z) + j] += 1
            if shift is not None:
                h = tuple(a + 2 * (q == shift) for q, a in enumerate(g))
                M[rows[h], i * len(z) + j] -= 1
        return M, len(z)

    def vector(q):
        out = np.zeros(len(rows))
        for e, c in q.terms.items():
            out[rows[e]] = float(c)
        return out

    c, h = cp.Variable(len(basis)), cp.Variable(2)
    r = vector(target) - np.stack([vector(q) for q in basis], axis=1) @ c
    one = np.zeros(len(rows))
    one[rows[(0,) * d]] = 1
    cons = []
    for sign, bound in ((1, h[0]), (-1, h[1])):
        total = 0
        for shift in (None, *range(d)):
            M, k = gram(half - (shift is not None), shift)
            G = cp.Variable((k, k), PSD=True)
            total = total + M @ cp.vec(G, order="C")
        cons.append(one * bound - sign * r == total)
    prob = cp.Problem(cp.Minimize(cp.norm1(h)), cons)
    prob.solve(solver=solver)
    if c.value is None:
        raise RuntimeError(f"the semidefinite program failed: {prob.status}")
    return np.array(c.value) * unit / scale, float(prob.value) * unit


def _size(q, lo, hi) -> float:
    """A bound on the absolute value on the box, about 1 % exact; a power of 2 for rounding."""
    a, b = polynomial_range(q, lo, hi, tol=1e-300, max_boxes=1)
    return float(2.0 ** np.frexp(max(abs(a), abs(b)))[1]) if (a, b) != (0, 0) else 1.0


def fit_lifted_system(
    system: PolynomialSystem,
    extra=None,
    *,
    method: str = "cutting",
    tie_break: float = 1e-6,
    exact_rows: bool = True,
    digits: int | str | None = "auto",
    tol: float = 1e-8,
    max_rounds: int = 50,
    solver: str = "CLARABEL",
    name: str = "",
) -> FitReport:
    """An affine lifted system that contains ``system``, with a small error box ``W``
    (Sec. 4.1): :math:`A`, :math:`B` and :math:`W` minimise :math:`\\sum_i |h_i|`, eq. (7), over
    the bounds :math:`h` of ``W``.

    - ``extra``: the coordinates added to :math:`x` (:class:`AffineLiftedSystem`);
    - ``method``: ``"cutting"`` (linear programs on points, points added where the error is
      largest; SciPy) or ``"sos"`` (the paper's sums of squares; cvxpy). For a box the problem
      splits into one per row;
    - ``tie_break``: the best :math:`A` is often not unique (R-0156, item 7). ``"cutting"`` adds
      this multiple of the sum of the absolute entries to the cost (each times the largest
      absolute value of its basis function), so it takes small entries;
      ``"sos"`` takes what the solver returns;
    - ``exact_rows``: a row that a combination of the basis meets without error (up to a
      constant) is taken from exact arithmetic;
    - ``digits``: the entries of the other rows are rounded to multiples of ``2**-digits``, in
      units of the size of the row's target over the size of the basis function (powers of 2)
      (``"auto"``: 36 for ``"cutting"``, 24 for ``"sos"``, whose solver is less accurate; None:
      not rounded). Rounding mostly makes equal rows of two models equal numbers and removes solver
      noise where the best entry is 0; both decide comparisons, because (8d) is an equality;
    - ``tol``: accepted distance to the optimum in ``"cutting"``, relative to the largest absolute
      value of the row's target.

    Whatever the solver returns, ``W`` is computed afterwards as the proven range of
    :math:`\\psi(f(x, u)) - A \\psi(x) - B u` on :math:`X \\times U`.
    When 0 lies outside of a side of this range (a constant drift), ``W`` is smaller than the set
    that minimises the paper's cost, but :math:`\\sum_i |h_i|` is larger. Ranges are computed to
    about 1e-9, so states should not be measured in units that make them that small.
    """
    if method not in ("cutting", "sos"):
        raise ValueError("method must be 'cutting' or 'sos'")
    if tie_break < 0 or not tol > 0 or max_rounds < 1:
        raise ValueError("tie_break must be >= 0, tol > 0 and max_rounds >= 1")
    if digits == "auto":
        digits = 36 if method == "cutting" else 24
    n, m = system.X.dim, system.U.dim
    extra = _lifting(extra, n)
    v = polynomial_variables(n + m)
    targets = [*system.polynomials, *(p.compose(system.polynomials) for p in extra)]
    basis = [*v[:n], *(p.compose(v[:n]) for p in extra), *v[n:]]
    lo, hi = np.r_[system.X.lo, system.U.lo], np.r_[system.X.hi, system.U.hi]
    size = np.array([_size(q, lo, hi) for q in basis])
    rows, exact, claimed = [], [], 0.0
    for i, t in enumerate(targets):
        c = _combination(t, basis) if exact_rows else None
        if c is not None:
            exact.append(i)
            rows.append([float(a) for a in c])
            claimed += abs(float(t.terms.get((0,) * t.n, 0)))
            continue
        if method == "cutting":
            c, value = _fit_cutting(t, basis, lo, hi, tie_break, tol, max_rounds)
        else:
            c, value = _fit_sos(t, basis, lo, hi, solver)
        claimed += value
        if digits is not None:
            unit = np.ldexp(_size(t, lo, hi) / size, -digits)
            c = np.round(c / unit) * unit
        rows.append(c)
    AB, k = np.array(rows, float), len(targets)
    trial = AffineLiftedSystem(system.X, system.U, extra, AB[:, :k], AB[:, k:],
                               Box(np.zeros(k), np.zeros(k)), name)  # fmt: skip
    ranges = np.array([polynomial_range(r, lo, hi) for r in _residuals(system, trial)])
    model = AffineLiftedSystem(system.X, system.U, extra, trial.A, trial.B,
                               Box(ranges[:, 0], ranges[:, 1]), name)  # fmt: skip
    return FitReport(system, model, float(np.abs(ranges).sum()), claimed, tuple(exact), method)


# ------------------------------------------------------------- comparing two lifted systems


@dataclass(frozen=True, eq=False)
class _Reduced:
    """A lifted system without the coordinates that influence no output, as fractions."""

    n_x: int
    A: np.ndarray
    B: np.ndarray
    W: list
    extra: tuple
    index: np.ndarray


def _reduce(s: AffineLiftedSystem) -> _Reduced:
    j = s.relevant()
    return _Reduced(
        s.n_x, _exact(s.A[np.ix_(j, j)]), _exact(s.B[j]), _box(s.W, j),
        tuple(s.extra[i - s.n_x] for i in j[s.n_x :]), j,
    )  # fmt: skip


def _box(S, index=None) -> list:
    index = range(S.dim) if index is None else index
    return [(Fraction(float(S.lo[i])), Fraction(float(S.hi[i]))) for i in index]


def _range(coef, boxes, const=_ZERO):
    """Exact range of a linear function on a box."""
    lo = hi = const
    for c, (a, b) in zip(coef, boxes, strict=True):
        lo += c * (a if c >= 0 else b)
        hi += c * (b if c >= 0 else a)
    return lo, hi


@dataclass(frozen=True, eq=False)
class Refinement:
    """A proven :math:`Y \\preceq Z`. ``theorem`` names the theorem of the paper that gives the
    refinement map.

    ``theorem = 7``: an affine map,

    .. math:: \\rho(z) = \\{z_x\\} \\times (R z \\oplus W_\\rho),

    where the coordinates of ``Y`` that influence no output (:meth:`AffineLiftedSystem.relevant`)
    are left free: ``kept`` lists the extra coordinates of ``Y`` that :math:`R` and
    :math:`W_\\rho` speak of, one row of ``R`` (columns: coordinates of ``Z``) and one side of
    ``W_rho`` each. ``R`` holds fractions, because condition (8d) needs an exact equality.
    ``margin`` is the room left in every inclusion, as the linear program reports it.

    ``theorem = 6``: the outputs of ``Y`` do not depend on its extra coordinates, so ``Y`` is an
    unlifted system with set-valued dynamics, and :math:`\\rho = \\psi_Z^{-1}`: :math:`y` is related
    to :math:`z` when :math:`y_x = z_x` and :math:`z = \\psi_Z(z_x)` (in the coordinates of ``Z``
    that influence an output). Then ``R``, ``W_rho`` and ``selection`` are None."""

    Y: AffineLiftedSystem
    Z: AffineLiftedSystem
    R: np.ndarray
    W_rho: Any
    kept: np.ndarray
    margin: float
    selection: Any = field(repr=False)
    theorem: int = 7

    def __post_init__(self):
        # exact numbers, so that check() never compares rounded products
        if self.R is not None:
            object.__setattr__(self, "R", _frozen(self.R))
        if self.selection is not None:
            object.__setattr__(self, "selection", tuple(_frozen(a) for a in self.selection))

    def contains(self, y, z, tol: float = 0.0) -> bool:
        """Whether :math:`y \\in \\rho(z)` for two points, up to ``tol``, in floating point."""
        y, z = np.asarray(y, float).reshape(-1), np.asarray(z, float).reshape(-1)
        if y.size != self.Y.n or z.size != self.Z.n:
            raise ValueError(f"expected points with {self.Y.n} and {self.Z.n} coordinates")
        k = self.Y.n_x
        if np.any(np.abs(y[:k] - z[:k]) > tol):
            return False
        if self.theorem == 6:
            j = self.Z.relevant()
            return bool(np.all(np.abs(self.Z.lift(z[:k])[j] - z[j]) <= tol))
        if not len(self.kept):
            return True
        d = y[self.kept] - self.R.astype(float) @ z
        return bool(np.all(d >= self.W_rho.lo - tol) and np.all(d <= self.W_rho.hi + tol))

    def check(self) -> bool:
        """The conditions of the theorem again, in exact arithmetic. False also when ``Y`` and
        ``Z`` have different sets :math:`X` or :math:`U`, or when a field has the wrong shape."""
        if not _have_same_sets(self.Y, self.Z) or self.theorem not in (6, 7):
            return False
        Y, Z = _reduce(self.Y), _reduce(self.Z)
        k, kz = len(Y.extra), len(Z.extra)
        if not np.array_equal(self.kept, Y.index[Y.n_x :]):
            return False
        if self.theorem == 6:
            return _inverse_lifting_margin(Y, Z, self.Y) is not None
        gens = self.Y.n_x + self.Y.U.dim + k + Y.n_x + k
        if (
            self.R is None
            or self.R.shape != (k, self.Z.n)
            or (0 if self.W_rho is None else self.W_rho.dim) != k
            or self.selection is None
            or [a.shape for a in self.selection] != [(kz,), (kz, gens)]
        ):
            return False
        rest = np.setdiff1d(np.arange(self.Z.n), Z.index)
        if len(rest) and np.any(self.R[:, rest] != 0):
            return False
        W = [] if self.W_rho is None else _box(self.W_rho)
        R, selection = _exact(self.R), tuple(_exact(a) for a in self.selection)
        return _refines(Y, Z, self.Y, R[:, Z.index], W, selection)


def _inverse_lifting_margin(Y, Z, full: AffineLiftedSystem) -> float | None:
    """The room left in (4a) of Thm. 6 for the unlifted system :math:`f_Y(x, u) = A x + B u
    \\oplus W`: :math:`\\psi_Z(f_Y(x, u)) \\subseteq f_Z(\\psi_Z(x), u)` on :math:`X \\times U`, by
    proven ranges over :math:`(x, u, w)`. None when it is not proven. (4b) holds because no
    system here blocks."""
    n, m = Y.n_x, full.U.dim
    if len(Y.extra):
        return None
    v = polynomial_variables(2 * n + m)
    x, u, w = v[:n], v[n : n + m], v[n + m :]
    nxt = []
    for i in range(n):
        p = w[i]
        for c, q in zip([*Y.A[i], *Y.B[i]], [*x, *u], strict=True):
            p = p + q * c
        nxt.append(p)
    basis = [*x, *(p.compose(x) for p in Z.extra), *u]
    box = np.array([*_box(full.X), *_box(full.U), *Y.W], dtype=object)
    room = np.inf
    for i, p in enumerate([*nxt, *(q.compose(nxt) for q in Z.extra)]):
        for c, q in zip([*Z.A[i], *Z.B[i]], basis, strict=True):
            p = p - q * c
        a, b = polynomial_range(p, box[:, 0], box[:, 1], tol=1e-6, max_boxes=2000)
        lo, hi = Z.W[i]
        if a < lo or b > hi:
            return None
        room = min(room, float(a - lo), float(hi - b))
    return room


def _refines(Y, Z, full: AffineLiftedSystem, R, W_rho, selection) -> bool:
    """Exact check of (8b)-(8d) for :math:`\\hat R = [I\\ 0; R]` and a box ``W_rho``.

    With :math:`p = (A_Y \\hat R - \\hat R A_Z)^{:x} x + (B_Y - \\hat R B_Z) u + A_Y^{:\\bar x} r
    + w_Y` (left side of (8c)), a point :math:`w_Z = (p_x, \\bar w)` with :math:`\\bar w` an
    affine function (``selection``) of :math:`(x, u, r, w_Y)` is proposed; (8c) holds if
    :math:`w_Z \\in W_Z` and :math:`p_{\\bar x} - R w_Z \\in W_\\rho` on the whole box.
    """
    n, k, kz = Y.n_x, len(Y.extra), len(Z.extra)
    Rh = np.vstack([_exact(np.eye(n, n + kz)), R.reshape(k, n + kz)])
    M = _dot(Y.A, Rh) - _dot(Rh, Z.A)
    if np.any(M[:, n:] != 0):  # (8d)
        return False
    box = [*_box(full.X), *_box(full.U), *W_rho, *Y.W]
    P = np.hstack([M[:, :n], Y.B - _dot(Rh, Z.B), Y.A[:, n:], _exact(np.eye(n + k))])
    const, S = selection
    for i in range(n):
        a, b = _range(P[i], box)
        if a < Z.W[i][0] or b > Z.W[i][1]:
            return False
    for i in range(kz):
        a, b = _range(S[i], box, const[i])
        if a < Z.W[n + i][0] or b > Z.W[n + i][1]:
            return False
    Q = P[n:] - _dot(Rh[n:, :n], P[:n]) - _dot(Rh[n:, n:], S)
    q0 = -_dot(Rh[n:, n:], const.reshape(-1, 1))[:, 0]
    for i in range(k):
        a, b = _range(Q[i], box, q0[i])
        if a < W_rho[i][0] or b > W_rho[i][1]:
            return False
        a, b = _psi_range(Y, Z, full.X, R[i], i)  # (8b)
        if a < W_rho[i][0] or b > W_rho[i][1]:
            return False
    return True


def _psi_range(Y, Z, X, row, i):
    """Proven range of :math:`\\bar\\psi_{Y,i}(x) - R_i \\psi_Z(x)` on :math:`X`."""
    v = polynomial_variables(X.dim)
    p = Y.extra[i]
    for c, q in zip(row, [*v, *Z.extra], strict=True):
        p = p - q * c
    return polynomial_range(p, X.lo, X.hi)


class _Program:
    """The linear program of (8b), (8c) for one ``R``: the box ``W_rho`` (centre, half widths),
    an affine choice of :math:`\\bar w_Z` and the smallest slack ``s`` with every inclusion met
    up to ``s``. ``s < 0`` is room to spare."""

    def __init__(self, Y, Z, X, U):
        self.Y, self.Z, self.X = Y, Z, X
        self.n, self.k, self.kz = Y.n_x, len(Y.extra), len(Z.extra)
        W = np.array(Y.W, float).reshape(-1, 2)
        lo, hi = np.r_[X.lo, U.lo], np.r_[X.hi, U.hi]
        self.c_v, self.r_v = (lo + hi) / 2, (hi - lo) / 2
        self.c_w, self.r_w = W.mean(axis=1), (W[:, 1] - W[:, 0]) / 2
        self.WZ = np.array(Z.W, float).reshape(-1, 2)
        self.f = [M.astype(float) for M in (Y.A, Y.B, Z.A, Z.B)]
        side = max(2, int(2000 ** (1 / X.dim)))
        if X.dim <= 3:
            g = np.array(list(itertools.product(np.linspace(0, 1, min(side, 21)), repeat=X.dim)))
        else:
            g = np.random.default_rng(0).random((3000, X.dim))
        g = X.lo + g * (X.hi - X.lo)
        self.psi_y = np.column_stack([np.zeros((len(g), 0)), *(p(g) for p in Y.extra)])
        self.psi_z = np.column_stack([g, *(p(g) for p in Z.extra)])

    def solve(self, R, psi=None):
        """(s, W_rho, selection) for the extra rows ``R``; ``psi``: proven ranges for (8b)."""
        n, k, kz = self.n, self.k, self.kz
        A_Y, B_Y, A_Z, B_Z = self.f
        R = np.asarray(R, float).reshape(k, n + kz)
        Rh = np.vstack([np.eye(n, n + kz), R])
        if psi is None:
            d = self.psi_y - self.psi_z @ R.T
            psi = np.stack([d.min(axis=0), d.max(axis=0)], axis=1)
        PV = np.hstack([(A_Y @ Rh - Rh @ A_Z)[:, :n], B_Y - Rh @ B_Z])
        mv, mw = len(self.c_v), len(self.c_w)
        gens = mv + k + mw
        # variables: s, centre and half width of W_rho, offset and generators of the selection
        nv = 1 + 2 * k + kz * (1 + gens)
        cen, wid = 1 + np.arange(k), 1 + k + np.arange(k)
        off = 1 + 2 * k + np.arange(kz)
        gen = 1 + 2 * k + kz + np.arange(kz * gens).reshape(kz, gens)
        G, h, n_aux = [], [], 0

        def include(centre, c0, coefs, lo, hi):
            """centre + c0 +- sum |coefs| within [lo, hi] (+ slack); rows over the variables"""
            nonlocal n_aux
            total = np.zeros(nv)
            fixed, aux = 0.0, []
            for row, const in coefs:
                nz = np.flatnonzero(row)
                if len(nz) == 0:
                    fixed += abs(const)
                elif len(nz) == 1 and const == 0 and nz[0] in wid:
                    total[nz[0]] += abs(row[nz[0]])
                else:
                    aux.append((row, const, n_aux))
                    n_aux += 1
            for sign, (row_b, b) in ((1, hi), (-1, lo)):
                line = sign * centre + total - sign * row_b
                line[0] -= 1
                G.append((line, [a[2] for a in aux]))
                h.append(sign * b - sign * c0 - fixed)
            for row, const, a in aux:
                for sign in (1, -1):
                    G.append((sign * row, [a, -1]))
                    h.append(-sign * const)

        def unit(i, v=1.0):
            e = np.zeros(nv)
            e[i] = v
            return e

        zero = np.zeros(nv)

        def rows_of(T, S):
            """centre and generator rows of T p-part - S * selection"""
            centre = T @ A_Y[:, n:] @ np.array([unit(j) for j in cen]).reshape(k, nv)
            centre = centre - S @ np.array([unit(j) for j in off]).reshape(kz, nv)
            c0 = T @ (PV @ self.c_v + self.c_w)
            coefs = []
            for g in range(gens):
                row = zero - S @ np.array([unit(j) for j in gen[:, g]]).reshape(kz, nv)
                const = 0.0
                if g < mv:
                    const = T @ PV[:, g] * self.r_v[g]
                elif g < mv + k:
                    row = row + unit(wid[g - mv], T @ A_Y[:, n + g - mv])
                else:
                    const = T[g - mv - k] * self.r_w[g - mv - k]
                coefs.append((row, const))
            return centre, c0, coefs

        none = np.zeros(kz)
        for i in range(n):
            T = np.eye(n + k)[i]
            include(*rows_of(T, none), (zero, self.WZ[i, 0]), (zero, self.WZ[i, 1]))
        for i in range(kz):
            T = np.zeros(n + k)
            include(*rows_of(T, -np.eye(kz)[i]), (zero, self.WZ[n + i, 0]),
                    (zero, self.WZ[n + i, 1]))  # fmt: skip
        for i in range(k):
            T = np.r_[-R[i, :n], np.eye(k)[i]]
            lo, hi = unit(cen[i]) - unit(wid[i]), unit(cen[i]) + unit(wid[i])
            include(*rows_of(T, R[i, n:]), (lo, 0.0), (hi, 0.0))
            G.append((lo, []))
            h.append(psi[i, 0])
            G.append((-hi, []))
            h.append(-psi[i, 1])
        A = np.zeros((len(G), nv + n_aux))
        for i, (row, aux) in enumerate(G):
            A[i, :nv] = row
            if len(aux) == 2 and aux[1] == -1:
                A[i, nv + aux[0]] = -1
            else:
                A[i, [nv + a for a in aux]] = 1
        bounds = [(None, None)] * (nv + n_aux)
        bounds[0] = (-1.0, None)
        for j in wid:
            bounds[j] = (0, None)
        # a small price on the size of W_rho keeps the solution bounded
        cost = np.zeros(nv + n_aux)
        cost[0], cost[wid] = 1.0, 1e-9
        res = _linprog(cost, A, np.array(h), bounds, "find_refinement")
        if res.x is None or res.status != 0:
            return np.inf, None, None
        z = res.x
        W_rho = np.stack([z[cen] - z[wid], z[cen] + z[wid]], axis=1)
        # the selection as a function of (x, u, r, w) instead of the unit generators
        rad = np.r_[self.r_v, z[wid], self.r_w]
        mid = np.r_[self.c_v, z[cen], self.c_w]
        S = np.divide(z[gen], rad, out=np.zeros_like(z[gen]), where=rad > 0)
        return float(z[0]), W_rho, (z[off] - S @ mid, S)


def _equation_8d(Y, Z):
    """All ``R`` with (8d): one solution and a basis, as fractions, or None."""
    n, k, kz = Y.n_x, len(Y.extra), len(Z.extra)
    nz = n + kz

    def var(i, j):
        return i * nz + j

    M = np.full(((n + k) * kz, k * nz), _ZERO, dtype=object)
    b = np.full((n + k) * kz, _ZERO, dtype=object)
    for r, c in itertools.product(range(n + k), range(kz)):
        e = r * kz + c
        for i in range(k):  # A_Y R^ : the extra rows of R^
            M[e, var(i, n + c)] += Y.A[r, n + i]
        if r < n:  # - R^ A_Z : R^ = [I 0] in the first rows
            b[e] += Z.A[r, n + c]
        else:
            for j in range(nz):
                M[e, var(r - n, j)] -= Z.A[j, n + c]
    if M.size == 0:
        return None if np.any(b != 0) else (np.full(k * nz, _ZERO, dtype=object), [
            _exact(np.eye(k * nz)[i]) for i in range(k * nz)])  # fmt: skip
    return _solve_exactly(M, b)


def find_refinement(
    Y: AffineLiftedSystem, Z: AffineLiftedSystem, *, max_programs: int = 400
) -> Refinement | None:
    """Look for a proof that :math:`Y \\preceq Z` (every behaviour of ``Y`` is one of ``Z``): with
    an affine refinement map (Thm. 7), and if that fails and ``Y`` is in effect unlifted, with
    :math:`\\psi_Z^{-1}` (Thm. 6). None when none was found, which says nothing.

    Thm. 7. For a fixed :math:`R` the conditions are a linear program. :math:`R` ranges over the
    solutions of (8d), which are computed exactly; the search starts from the best fit of the
    extra coordinates of ``Y`` by those of ``Z`` and from small :math:`R`, and goes on with
    a derivative-free descent, for about ``max_programs`` programs. Instead of one free point
    of :math:`W_Z` per vertex of the left side of (8c) (App. A of the paper) the point is an
    affine function of the left side's variables: fewer unknowns, but possibly no answer where
    the paper's program has one.

    Thm. 6 is needed when the outputs of ``Z`` depend on an extra coordinate that no function of
    the state of ``Y`` follows linearly: then (8d) has no solution (R-0156, item 8).
    """
    _same_sets(Y, Z)
    y, z = _reduce(Y), _reduce(Z)
    found = _affine_refinement(Y, Z, y, z, max_programs)
    if found is None:
        room = _inverse_lifting_margin(y, z, Y)
        if room is not None:
            return Refinement(Y, Z, None, None, y.index[y.n_x :], room, None, theorem=6)
    return found


def _affine_refinement(Y, Z, y, z, max_programs):
    """The search of :func:`find_refinement` with Thm. 7; ``y``, ``z`` are the reduced systems."""
    n, k, kz = y.n_x, len(y.extra), len(z.extra)
    sol = _equation_8d(y, z)
    if sol is None:
        return None
    base, kernel = sol
    kernel = np.array(kernel, dtype=object).reshape(len(kernel), k * (n + kz))
    prog = _Program(y, z, Y.X, Y.U)
    count = 0

    def matrix(theta):
        theta = _exact(theta).reshape(1, -1)
        return (base + _dot(theta, kernel)[0]).reshape(k, n + kz)

    def finish(theta):
        """The proof for this R or None, and the slack: ranges proven, program solved again,
        exact check."""
        nonlocal count
        count += 1
        R = matrix(theta)
        psi = [_psi_range(y, z, Y.X, R[i], i) for i in range(k)]
        s, W, sel = prog.solve(R, np.array(psi, float).reshape(k, 2))
        if W is None or s > 1e-7:
            return None, s
        for bits in (None, 30, 20):  # a solution without room may be exact after rounding

            def r(a, bits=bits):
                return a if bits is None else np.ldexp(np.round(np.ldexp(a, bits)), -bits)

            W2, sel2 = r(W), (_exact(r(sel[0])), _exact(r(sel[1])))
            if np.any(W2[:, 0] > W2[:, 1]):
                continue
            if _refines(y, z, Y, R, _box(Box(W2[:, 0], W2[:, 1])) if k else [], sel2):
                full = np.full((k, Z.n), _ZERO, dtype=object)
                full[:, z.index] = R
                return Refinement(Y, Z, full, Box(W2[:, 0], W2[:, 1]) if k else None,
                                  y.index[n:], -s, sel2), s  # fmt: skip
        return None, s

    best = {"s": np.inf, "theta": None, "proof": None, "failed": 0}

    class _Stop(Exception):
        pass

    def slack(theta):
        nonlocal count
        count += 1
        s = prog.solve(matrix(theta).astype(float))[0]
        if s < -1e-6:  # the program sees (8b) at sampled points only
            best["proof"], s = finish(theta)
            best["failed"] += 1
            if best["proof"] is not None or best["failed"] >= 20:
                raise _Stop
            s = max(s, 1e-6)
        if s < best["s"]:
            best.update(s=s, theta=np.array(theta, float))
        if count >= max_programs:
            raise _Stop
        return min(s, 1e6)

    K, b0 = kernel.astype(float), base.astype(float)

    def nearest(target):
        if not len(K):
            return np.zeros(0)
        return np.linalg.lstsq(K.T, (target - b0).reshape(-1), rcond=None)[0]

    fit = np.linalg.lstsq(prog.psi_z, prog.psi_y, rcond=None)[0].T.reshape(-1)
    fit = np.round(fit, 12)
    try:
        starts = [nearest(fit), nearest(np.zeros(k * (n + kz)))]
        slacks = [slack(t) for t in starts]
        if len(K):
            from scipy.optimize import minimize

            for t in [starts[i] for i in np.argsort(slacks, kind="stable")]:
                minimize(slack, t, method="Nelder-Mead",
                         options={"maxfev": max(1, (max_programs - count) // 2),
                                  "initial_simplex": np.vstack([t, t + 0.25 * np.eye(len(t))])},
                         )  # fmt: skip
    except _Stop:
        pass
    if best["proof"] is not None or best["theta"] is None or best["s"] > 1e-7:
        return best["proof"]
    return finish(best["theta"])[0]


@dataclass(frozen=True, eq=False)
class Counterexample:
    """A run of ``Y`` whose outputs and inputs are not those of any run of ``Z``: so
    :math:`Y \\preceq Z` is false for every refinement map (Thm. 3).

    ``x0``, ``inputs`` (one row per step) and ``errors`` (:math:`w_Y`, one row per step) define
    the run; ``outputs`` are its outputs (rounded for display) and ``gap`` is how far the last
    one is outside of what ``Z`` allows, given the outputs before."""

    Y: AffineLiftedSystem
    Z: AffineLiftedSystem
    x0: np.ndarray
    inputs: np.ndarray
    errors: np.ndarray
    outputs: np.ndarray
    gap: float

    def check(self) -> bool:
        """In exact arithmetic: the run is one of ``Y`` inside :math:`X`, and at some step the
        next output differs from every one that ``Z`` can have after the same outputs. False
        also when ``Y`` and ``Z`` have different sets :math:`X` or :math:`U`, or when a field has
        the wrong shape. ``outputs`` and ``gap`` are for display and not looked at."""
        T = len(self.inputs)
        shapes = ((self.x0, (self.Y.n_x,)), (self.inputs, (T, self.Y.U.dim)),
                  (self.errors, (T, self.Y.n)))  # fmt: skip
        if not _have_same_sets(self.Y, self.Z) or any(np.shape(a) != b for a, b in shapes):
            return False
        return _separates(self.Y, self.Z, self.x0, self.inputs, self.errors) > 0


def _separates(Y, Z, x0, inputs, errors) -> Fraction:
    """Largest exact distance of an output of the run from the outputs of ``Z``; -1 if the run is
    not one of ``Y`` inside X. The extra states of ``Z`` are enclosed by a box."""
    n = Y.n_x
    X, U, WY, WZ = _box(Y.X), _box(Y.U), _box(Y.W), _box(Z.W)
    A_Y, B_Y, A_Z, B_Z = (_exact(M) for M in (Y.A, Y.B, Z.A, Z.B))

    def inside(v, box):
        return all(a <= c <= b for c, (a, b) in zip(v, box, strict=True))

    x = list(_exact(np.asarray(x0, float).reshape(-1)))
    if len(x) != n or not inside(x, X):
        return Fraction(-1)
    y = np.array([*x, *(p.exact(x) for p in Y.extra)], dtype=object)
    zb = [(q, q) for q in (p.exact(x) for p in Z.extra)]
    gap = _ZERO
    for u, w in zip(_exact(inputs), _exact(errors), strict=True):
        if not inside(u, U) or not inside(w, WY):
            return Fraction(-1)
        z = [(q, q) for q in y[:n]] + zb
        y = A_Y.dot(y) + B_Y.dot(u) + w
        if not inside(y[:n], X):
            return Fraction(-1)
        nxt = []
        for i in range(Z.n):
            a, b = _range(A_Z[i], z, B_Z[i].dot(u))
            nxt.append((a + WZ[i][0], b + WZ[i][1]))
        for i in range(n):
            gap = max(gap, y[i] - nxt[i][1], nxt[i][0] - y[i])
        zb = nxt[n:]
    return gap


def find_counterexample(
    Y: AffineLiftedSystem, Z: AffineLiftedSystem, *, steps: int = 3, runs: int = 20000, rng=0
) -> Counterexample | None:
    """Look for a run of ``Y`` with at most ``steps`` steps that ``Z`` does not have, among
    ``runs`` random runs with errors mostly at corners of :math:`W_Y`; None when none was found,
    which says nothing. A run found is proven (:meth:`Counterexample.check`)."""
    _same_sets(Y, Z)
    if steps < 1 or runs < 1:
        raise ValueError("steps and runs must be positive")
    rng = np.random.default_rng(rng)
    n = Y.n_x
    N = int(runs)
    corner = rng.random((N, n)) < 0.3
    x = np.where(corner, np.where(rng.random((N, n)) < 0.5, Y.X.lo, Y.X.hi), Y.X.sample(rng, N))
    x0, y = x, Y.lift(x)
    ze = Z.lift(x)[:, n:]
    zl, zh = ze, ze
    alive = np.ones(N, bool)
    us, ws, best = [], [], (0.0, None)
    pos, neg = np.maximum(Z.A[:, n:], 0), np.minimum(Z.A[:, n:], 0)
    for _ in range(steps):
        u, w, y2 = np.zeros((N, Y.U.dim)), np.zeros((N, Y.n)), y.copy()
        todo = alive.copy()
        for _try in range(20):  # draw again where the next output leaves X
            j = np.flatnonzero(todo)
            if not len(j):
                break
            u[j] = Y.U.sample(rng, len(j))
            c = np.where(rng.random((len(j), Y.n)) < 0.5, Y.W.lo, Y.W.hi)
            w[j] = np.where(rng.random((len(j), 1)) < 0.9, c, Y.W.sample(rng, len(j)))
            y2[j] = y[j] @ Y.A.T + u[j] @ Y.B.T + w[j]
            todo[j] = ~Y.X.contains(y2[j, :n].reshape(-1, n))
        alive &= ~todo
        base = y[:, :n] @ Z.A[:, :n].T + u @ Z.B.T
        nl = base + zl @ pos.T + zh @ neg.T + Z.W.lo
        nh = base + zh @ pos.T + zl @ neg.T + Z.W.hi
        gap = np.maximum(y2[:, :n] - nh[:, :n], nl[:, :n] - y2[:, :n]).max(axis=1)
        gap[~alive] = -np.inf
        us.append(u)
        ws.append(w)
        for i in np.argsort(-gap)[:5]:
            # prefer short runs: a later step must be clearly better
            if gap[i] > max(1.05 * best[0], 0.0):
                U1, W1 = np.array([a[i] for a in us]), np.array([a[i] for a in ws])
                g = _separates(Y, Z, x0[i], U1, W1)
                if g > 0 and g > best[0]:
                    best = (float(g), (x0[i], U1, W1))
        y, zl, zh = y2, nl[:, n:], nh[:, n:]
    if best[1] is None:
        return None
    x0, U1, W1 = best[1]
    out, y = [x0], Y.lift(x0)
    for u, w in zip(U1, W1, strict=True):
        y = Y.A @ y + Y.B @ u + w
        out.append(y[:n])
    return Counterexample(Y, Z, x0, U1, W1, np.array(out), best[0])


@dataclass(frozen=True, eq=False)
class Comparison:
    """Whether :math:`Y \\preceq Z`: ``answer`` is ``"yes"`` (with ``refinement``), ``"no"``
    (with ``counterexample``) or ``"undecided"``."""

    answer: str
    refinement: Refinement | None = None
    counterexample: Counterexample | None = None


def compare_lifted_systems(Y, Z, *, max_programs: int = 400, steps: int = 3, runs: int = 20000,
                           rng=0) -> Comparison:  # fmt: skip
    """Decide whether ``Z`` simulates ``Y``, :math:`Y \\preceq Z`: first a counterexample
    (:func:`find_counterexample`), then a proof (:func:`find_refinement`)."""
    c = find_counterexample(Y, Z, steps=steps, runs=runs, rng=rng)
    if c is not None:
        return Comparison("no", counterexample=c)
    r = find_refinement(Y, Z, max_programs=max_programs)
    return Comparison("undecided") if r is None else Comparison("yes", refinement=r)


# ------------------------------------------------------------------------- records of ddma


@dataclass(frozen=True, eq=False)
class LiftingWitness:
    """:math:`\\{(x, \\psi(x))\\}`, the refinement map :math:`\\psi^{-1}` of Thm. 6 as a
    relation."""

    states: LiftedStates
    name: str = field(default="lifting", init=False)

    def abstract_state(self, x_c):
        """:math:`\\psi(x)`; a point outside :math:`X` raises ValueError ("outside")."""
        if not np.all(self.states.X.contains(x_c)):
            raise ValueError("the state lies outside X")
        return self.states.lift(x_c)

    def contains(self, x_c, x_a) -> bool:
        """Whether ``x_a`` is :math:`\\psi` of ``x_c``, as computed, with ``x_c`` in X."""
        return bool(np.all(self.states.X.contains(x_c))) and bool(
            np.array_equal(self.states.lift(x_c), np.asarray(x_a, float))
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n": int(self.states.dim)}


@dataclass(frozen=True, eq=False)
class RefinementWitness:
    """:math:`\\{(y, z) : y \\in \\rho(z), z_x \\in X\\}` for a :class:`Refinement`."""

    refinement: Refinement
    name: str = field(default="refinement_map", init=False)

    def contains(self, x_c, x_a) -> bool:
        """Whether the pair is related, in floating point (:meth:`Refinement.contains`)."""
        r = self.refinement
        z = np.asarray(x_a, float).reshape(-1)
        return bool(r.Z.X.contains(z[: r.Z.n_x])) and r.contains(x_c, z)

    def to_dict(self) -> dict:
        """Plain-data form."""
        r = self.refinement
        return {
            "type": "witness", "name": self.name, "theorem": r.theorem,
            "R": None if r.R is None else r.R.astype(float).tolist(),
            "kept": [int(i) for i in r.kept],
            "W_rho": None if r.W_rho is None else [r.W_rho.lo.tolist(), r.W_rho.hi.tolist()],
        }  # fmt: skip


_WHILE_INSIDE = Assumption(
    "inside_X",
    "the moves are related while the output lies in X; a controller has to keep it there",
)


def _abstraction(concrete, abstract, witness, sources, note, assumptions, parameters):
    rel = Relation("alternating_simulation", left="abstract", output_match=Equal(),
                   witness=witness, interface=SameInput())  # fmt: skip
    g = Guarantee(RelationHolds(rel), assumptions=(_WHILE_INSIDE, *assumptions), sources=sources,
                  results=("R-0156",), note=note)  # fmt: skip
    return Abstraction(
        concrete, abstract, rel, (g,), Method("ddma.lifted_systems", parameters=parameters)
    )


def lifted_abstraction(system: PolynomialSystem, model: AffineLiftedSystem) -> Abstraction:
    """The record "``model`` simulates ``system``" (Thm. 6) as an alternating simulation with the
    model on the left, the same input on both sides and equal outputs (R-0156, item 3), so that
    controllers transfer. :func:`check_lifted_system` must hold; ValueError otherwise."""
    if not check_lifted_system(system, model):
        raise ValueError("the model is not proven to contain the system")
    return _abstraction(
        system.as_system(), model.as_system(), LiftingWitness(model.lifted_states),
        (Citation(SOURCE, "Thm. 6; Thm. 4 and Cor. 5 for controllers"),),
        "the error box contains the proven range of the error polynomials",
        (Assumption("dynamics", "the system is exactly the given polynomial map"),),
        {"dimension": model.n},
    )  # fmt: skip


def refinement_abstraction(refinement: Refinement) -> Abstraction:
    """The record "``Z`` simulates ``Y``" of a :class:`Refinement` (Thm. 7), as an alternating
    simulation with ``Z`` on the left. The proof is checked again; ValueError if it fails."""
    if not refinement.check():
        raise ValueError("the refinement does not pass its check")
    return _abstraction(
        refinement.Y.as_system(), refinement.Z.as_system(), RefinementWitness(refinement),
        (Citation(SOURCE, f"Def. 9, Thm. {refinement.theorem}; Thm. 4, Cor. 5 (controllers)"),),
        "checked in exact arithmetic", (), {"dimensions": (refinement.Y.n, refinement.Z.n)},
    )  # fmt: skip
