"""Barrier functions and controllers for polynomial systems, known or learned from noisy data
(roadmap M4.43; Samari, Akbarzadeh, Zaker and Lavaei 2024, `samari2024trajectory`; Oumer, Alanwar
and Zamani 2025, `oumer2025datadriven`).

Three steps that work alone or one after the other:

- :func:`model_from_data`: all polynomial systems that explain noisy transitions, as *one*
  :class:`~ddma.core.PolynomialSystem` :math:`x^+ = C h(x, u) + e` whose error :math:`e` is small
  where the data were and larger elsewhere, :math:`e_i^2 \\le \\rho_i(x, u)` (R-0315).
  :func:`model_from_intervals` does the same for coefficients known up to intervals.
- :func:`find_barrier`: a polynomial :math:`B` with :math:`B \\le 0` on the first states,
  :math:`B > 0` on the states to avoid, and :math:`B(x^+) \\le B(x)`
  (`oumer2025datadriven`, Lem. 2).
- :func:`find_controller`: :math:`V(x) = x^\\top P x` and a polynomial :math:`u = K(x) x` that keep
  runs inside :math:`\\{V \\le 1\\}` (`samari2024trajectory`, Thm. 3.5, with an input limit and a
  disturbance).

Every result is proven afterwards by :func:`ddma.core.check_certificate`, rule ``"sos"``, in exact
arithmetic. That check also asks something the two papers do not: that the next state stays in the
state set, because outside of it nothing is known about :math:`B` (R-0315, item 3). The searches
need CVXPY (``pip install ddma[sdp]``)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..core import (
    Assumption,
    Box,
    Certificate,
    CertificateNotProven,
    Citation,
    Decrease,
    Evidence,
    Guarantee,
    ModelContainment,
    PolynomialFeedback,
    PolynomialFunction,
    PolynomialSystem,
    Polytope,
    Quadratic,
    UnionSet,
    barrier_decrease,
    check_certificate,
)
from ..core.certificate.certificates import _hrep
from ..core.certificate.polynomial_check import set_sides
from ..core.certificate.sum_of_squares import (
    _bases,
    _integers,
    _Program,
    _run,
    _scaling,
    monomials_up_to,
    solver_available,
)
from ..core.geometry._exact_matrices import is_psd
from ..core.geometry._outward import outward
from ..numerics.polynomials import Polynomial, as_polynomial, polynomial_variables
from .matrix_zonotope_nonlinear import MonomialBasis
from .matrix_zonotope_reachability import data_columns

__all__ = [
    "PolynomialModel",
    "find_barrier",
    "find_controller",
    "model_from_data",
    "model_from_intervals",
]

SAMARI = "samari2024trajectory"
OUMER = "oumer2025datadriven"
RESULT = "R-0315"
NONE = Box(np.zeros(0), np.zeros(0))


# ------------------------------------------------------------------------- models from data


@dataclass(frozen=True, eq=False)
class PolynomialModel:
    """A set of polynomial systems :math:`x^+ = \\Theta h(x, u) + w` as one system with an error.

    ``system``: :math:`x^+ = C h(x, u) + e`, :math:`e_i^2 \\le \\rho_i(x, u)`, a
    :class:`~ddma.core.PolynomialSystem`; ``basis``: the monomials :math:`h`; ``center``:
    :math:`C`; ``error``: the polynomials :math:`\\rho_i = h^\\top Z_i h + c_i` with the matrices
    ``spread`` :math:`Z_i` and the numbers ``floor`` :math:`c_i`; ``lo``, ``hi``: bounds of every
    coefficient on its own."""

    system: PolynomialSystem
    basis: MonomialBasis
    center: np.ndarray
    error: tuple
    spread: np.ndarray
    floor: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @property
    def guarantee(self) -> Guarantee | None:
        """What the model says about the real system."""
        return self.system.guarantee


def _monomial(e, x) -> Polynomial:
    out = as_polynomial(1, x[0].n)
    for v, k in zip(x, e):
        if k:
            out = out * v ** int(k)
    return out


def _exact_rows(basis, Z) -> list:
    """The monomials at the rows of ``Z`` (floats), in fractions."""
    out = []
    for z in Z:
        z = [Fraction(float(v)) for v in z]
        out.append([math.prod((v ** int(k) for v, k in zip(z, e) if k), start=Fraction(1))
                    for e in basis.exponents])  # fmt: skip
    return out


def _inverse(M) -> list:
    """The inverse of a square matrix of fractions; ValueError when there is none."""
    n = len(M)
    A = [list(r) + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(M)]
    for i in range(n):
        j = max(range(i, n), key=lambda k: abs(A[k][i]))
        if A[j][i] == 0:
            raise ValueError("the data do not determine the coefficients")
        A[i], A[j] = A[j], A[i]
        top = A[i][i]
        A[i] = [a / top for a in A[i]]
        for k in range(n):
            if k != i and A[k][i] != 0:
                f = A[k][i]
                A[k] = [a - f * b for a, b in zip(A[k], A[i])]
    return [r[n:] for r in A]


def _dot(a, b) -> Fraction:
    return sum((x * y for x, y in zip(a, b) if x and y), Fraction(0))


class _Regression:
    """The coefficients :math:`\\theta` of one state with :math:`lo_t \\le \\theta h_t \\le hi_t`
    for every transition, bounded along directions. Linear programs propose multipliers; the bounds
    are computed from them in fractions."""

    def __init__(self, rows, unit):
        self.rows, self.unit = rows, unit  # fractions; powers of two near the size of each column
        self.H = np.array([[float(a / u) for a, u in zip(r, unit)] for r in rows])
        m = len(unit)
        if len(rows) < m or np.linalg.matrix_rank(self.H) < m:
            raise ValueError(
                f"the data must determine all {m} coefficients: the matrix of monomials has "
                f"{len(rows)} columns and rank {np.linalg.matrix_rank(self.H)}"
            )
        from scipy.linalg import qr

        self.some = qr(self.H.T, pivoting=True, mode="r")[1][:m]
        self.inverse = _inverse([rows[t] for t in self.some])

    def crude(self, lo, hi) -> list:
        """Bounds of every :math:`|\\theta_j|` from as many transitions as coefficients."""
        size = [max(abs(lo[t]), abs(hi[t])) for t in self.some]
        return [_dot([abs(a) for a in row], size) for row in self.inverse]

    def room(self, lo, hi) -> np.ndarray:
        """The sides of the linear programs around the least-squares solution and in units of the
        noise, so that the solver sees it. The differences are taken in fractions, because the noise
        can be as small as the last digits of the data."""
        middle = [float(a + b) / 2 for a, b in zip(lo, hi)]
        near = np.linalg.lstsq(self.H, np.array(middle), rcond=None)[0]
        near = [Fraction(float(a)) / u for a, u in zip(near, self.unit)]
        for _ in range(2):  # the same once more for what is left
            left = [(a + b) / 2 - _dot(r, near) for a, b, r in zip(lo, hi, self.rows)]
            more = np.linalg.lstsq(self.H, np.array([float(a) for a in left]), rcond=None)[0]
            near = [a + Fraction(float(b)) / u for a, b, u in zip(near, more, self.unit)]
        at = [_dot(r, near) for r in self.rows]
        gap = max(b - a for a, b in zip(lo, hi))
        return np.array([float((b - c) / gap) for b, c in zip(hi, at)]
                        + [float((c - a) / gap) for a, c in zip(lo, at)])  # fmt: skip

    def bound(self, v, lo, hi, crude, room) -> Fraction:
        """At least the largest :math:`v \\theta` (``v``: fractions)."""
        from ..numerics._linprog import linprog_twice

        cost = np.array([float(a / u) for a, u in zip(v, self.unit)])
        sides = np.vstack([self.H, -self.H])
        r = linprog_twice(-cost, A_ub=sides, b_ub=room, bounds=(None, None))
        if r.status == 2:
            raise ValueError(
                "the solver found no coefficients that explain the data: a monomial is missing or "
                "the noise is larger than the bound"
            )
        if r.status != 0:  # the solver gave up: the crude bound is proven too
            return _dot([abs(a) for a in v], crude)
        y = [Fraction(max(-float(a), 0.0)) for a in r.ineqlin.marginals]
        T = len(lo)
        out, left = Fraction(0), list(v)
        for t in range(T):
            a = y[t] - y[T + t]
            if a:
                left = [x - a * h for x, h in zip(left, self.rows[t])]
            out += y[t] * hi[t] - y[T + t] * lo[t]
        return out + _dot([abs(x) for x in left], crude)


def _up_matrix(M) -> np.ndarray:
    """Floats ``Z`` with ``Z - M`` positive semidefinite, proven, for a matrix of fractions."""
    F = np.array([[float(a) for a in r] for r in M])
    d = np.sqrt(np.maximum(np.diag(F), 1e-300))
    for more in (1e-9, 1e-7, 1e-5, 1e-3):
        Z = 0.5 * (F + F.T) + more * np.diag(d**2)
        gap = [[Fraction(float(a)) - b for a, b in zip(x, y)] for x, y in zip(Z, M)]
        gap = [[(gap[i][j] + gap[j][i]) / 2 for j in range(len(gap))] for i in range(len(gap))]
        if is_psd(_integers(gap)):
            return Z
    raise ValueError("the error bound could not be rounded")  # pragma: no cover


def _model(basis, V, parts, W, state_space, input_space, guarantee, name) -> PolynomialModel:
    """``V``: an invertible matrix of fractions (rows: directions); ``parts``: per state the pairs
    (lower, upper) of :math:`V \\theta`; ``W``: the box of the noise."""
    n, m = basis.n_x, len(basis)
    U = _inverse(V)  # theta = U (V theta): column k belongs to direction k
    box = _hull(state_space), _hull(input_space)
    lo, hi = np.r_[box[0].lo, box[1].lo], np.r_[box[0].hi, box[1].hi]
    if not np.all(np.isfinite(np.r_[lo, hi])):
        raise ValueError("a model from data needs bounded sets of states and inputs")
    H = basis.evaluate(np.random.default_rng(0).uniform(lo, hi, (2000, len(lo))))
    UF = np.array([[float(a) for a in r] for r in U])
    use = np.sqrt(np.mean((H @ UF) ** 2, axis=0))  # how much direction k matters on the sets
    z = polynomial_variables(basis.n_z + n)
    mono = [_monomial(e, z[: basis.n_z]) for e in basis.exponents]
    maps, error, center, c_lo, c_hi, spread, floor = [], [], [], [], [], [], []
    for i, ends in enumerate(parts):
        mid = [(a + b) / 2 for a, b in ends]
        rad = [(b - a) / 2 for a, b in ends]
        exact = [_dot(row, mid) for row in U]
        wide = [_dot([abs(a) for a in row], rad) for row in U]
        c_lo.append([float(a - b) for a, b in zip(exact, wide)])
        c_hi.append([float(a + b) for a, b in zip(exact, wide)])
        c = [Fraction(float(a)) for a in exact]
        center.append([float(a) for a in c])
        # |sum_k d_k (u_k h)|^2 <= sum_k (r_k^2 / q_k) (u_k h)^2 for weights q_k with sum 1
        q = np.array([float(a) for a in rad]) * use
        q = np.maximum(q, 1e-9 * max(q.max(), 1e-300))
        q = [Fraction(float(a)).limit_denominator(10**6) + Fraction(1, 10**6) for a in q / q.sum()]
        q = [a / sum(q) for a in q]
        off = [a - b for a, b in zip(exact, c)]
        eps = Fraction(1, 2**20)
        scale = [r * r / a * (1 + eps) for r, a in zip(rad, q)]
        M = [[sum((U[a][k] * U[b][k] * scale[k] for k in range(m)), Fraction(0))
              + (1 + 1 / eps) * off[a] * off[b] for b in range(m)] for a in range(m)]  # fmt: skip
        rho = as_polynomial(0, len(z))
        w_lo, w_hi = Fraction(float(W.lo[i])), Fraction(float(W.hi[i]))
        w_rad, w_mid = (w_hi - w_lo) / 2, (w_hi + w_lo) / 2
        if any(any(r) for r in M):
            Z = _up_matrix(M)
            for a, b in itertools.product(range(m), repeat=2):
                if Z[a, b]:
                    rho = rho + mono[a] * mono[b] * float(Z[a, b])
            # (|d| + |w|)^2 <= (1 + eta) d^2 + (1 + 1 / eta) w^2
            usual = math.sqrt(float(np.mean(np.sum((H @ Z) * H, axis=1))))
            eta = Fraction(max(float(w_rad) / max(usual, 1e-300), 1e-6)).limit_denominator(10**6)
            eta = min(max(eta, Fraction(1, 10**6)), Fraction(10**6))
            eta = eta if w_rad else Fraction(0)
            low = (1 + 1 / eta) * w_rad**2 if w_rad else Fraction(0)
            rho = rho * (1 + eta) + low
            Z = Z * float(1 + eta)
        else:
            low, Z = w_rad**2, np.zeros((m, m))
            rho = as_polynomial(low, len(z))
        spread.append(Z)
        floor.append(float(low))
        nominal = sum((h * a for h, a in zip(mono, c) if a), as_polynomial(w_mid, len(z)))
        maps.append(nominal + z[basis.n_z + i])
        error.append(rho)
    outer = [Polynomial(basis.n_z, {e[: basis.n_z]: c for e, c in r.terms.items()}) for r in error]
    size = [PolynomialFunction(r).bounds(lo[None], hi[None])[1][0] if r.n else 0.0 for r in outer]
    r = np.sqrt(np.maximum(size, 0.0)) * (1 + 1e-12)
    system = PolynomialSystem(
        maps=tuple(maps), limits=tuple(rho - z[basis.n_z + i] ** 2 for i, rho in enumerate(error)),
        state_space=state_space, input_space=input_space, disturbance=Box(-r, r),
        guarantee=guarantee, name=name,
    )  # fmt: skip
    return PolynomialModel(system, basis, np.array(center), tuple(outer), np.array(spread),
                           np.array(floor), np.array(c_lo), np.array(c_hi))  # fmt: skip


def _hull(S) -> Box:
    return S if isinstance(S, Box) else outward(S).box_hull()


def _noise_box(W, n: int) -> Box:
    if not isinstance(W, Box):
        if np.ndim(W) == 0 and not hasattr(W, "box_hull"):
            W = Box(np.full(n, -float(W)), np.full(n, float(W)))
        else:
            W = _hull(W)
    if W.dim != n or not np.all(np.isfinite(np.r_[W.lo, W.hi])):
        raise ValueError("the noise needs a bounded box with one side per state")
    return W


def model_from_data(
    data, W, basis: MonomialBasis, state_space, input_space=None, *, inputs=None, successors=None,
) -> PolynomialModel:  # fmt: skip
    """All systems :math:`x^+ = \\Theta h(x, u) + w`, :math:`w \\in W`, that explain the transitions
    ``data``, as one polynomial system with an error (R-0315, items 1 and 2).

    ``data``: a :class:`~ddma.core.TransitionData`, or states with ``inputs`` and ``successors`` as
    rows. ``W``: a box, or one number for :math:`|w_i| \\le W`; it must not be 0, because stored
    data are rounded. For rounded data without noise it has to cover the last digit of the next
    state and also how far the last digit of the state and the input moves the next state (slope
    times digit). ``basis``: monomials that include all
    of the real system, for example ``MonomialBasis.up_to_degree(n_x, n_u, 3)``. The coefficients
    of each state are bounded by linear programs along as many directions as there are monomials,
    namely those in which the data vary, and the proven bounds give :math:`\\rho_i`."""
    if inputs is None and successors is not None:
        inputs = np.zeros((len(np.atleast_2d(data)), 0))
    Xm, Um, Xp = data_columns(data, inputs, successors)
    input_space = NONE if input_space is None else input_space
    n = basis.n_x
    if Xm.shape[0] != n or Um.shape[0] != basis.n_u:
        raise ValueError(f"the data have {Xm.shape[0]} states and {Um.shape[0]} inputs, the "
                         f"monomials {n} and {basis.n_u}")  # fmt: skip
    W = _noise_box(W, n)
    if not np.all(W.hi > W.lo):
        raise ValueError("give a noise bound above 0: stored data are rounded at least")
    rows = _exact_rows(basis, np.vstack([Xm, Um]).T)
    unit = [Fraction(2) ** math.frexp(max(float(max(abs(r[j]) for r in rows)), 1e-300))[1]
            for j in range(len(basis))]  # fmt: skip
    reg = _Regression(rows, unit)
    turn = np.linalg.svd(reg.H, full_matrices=False)[2]
    V = [[Fraction(round(float(a) * 2**24), 2**24) * u for a, u in zip(r, unit)] for r in turn]
    parts = []
    for i in range(n):
        y = [Fraction(float(a)) for a in Xp[i]]
        lo = [a - Fraction(float(W.hi[i])) for a in y]
        hi = [a - Fraction(float(W.lo[i])) for a in y]
        crude, room = reg.crude(lo, hi), reg.room(lo, hi)
        ends = []
        for v in V:
            top = reg.bound(v, lo, hi, crude, room)
            low = -reg.bound([-a for a in v], lo, hi, crude, room)
            if low > top:
                raise ValueError("no coefficients explain the data within the noise bound")
            ends.append((low, top))
        parts.append(ends)
    guarantee = Guarantee(
        ModelContainment(),
        assumptions=(
            Assumption(
                "polynomial_system",
                "x+ = Theta h(x, u) + w with unknown Theta and the given monomials h, for the data "
                "and for the analysis",
                parameters={"monomials": basis.names()},
                certified=False,
            ),
            Assumption(
                "disturbance_bounds",
                "w lies in this box at every step of the data and of the analysis",
                parameters={"lo": W.lo.tolist(), "hi": W.hi.tolist()},
            ),
        ),
        sources=(Citation(OUMER, "Lem. 1, Def. 4, for linear systems and one fixed error box"),),
        results=(RESULT,),
        note=f"{len(rows)} transitions, {len(basis)} monomials; bounds of the coefficients proven "
        "in fractions",
    )
    return _model(basis, V, parts, W, state_space, input_space, guarantee, "model from data")


def model_from_intervals(
    lo, hi, W, basis: MonomialBasis, state_space, input_space=None
) -> PolynomialModel:
    """All systems :math:`x^+ = \\Theta h(x, u) + w` with ``lo`` :math:`\\le \\Theta \\le` ``hi``
    entry by entry (one row per state, one column per monomial), as in
    :func:`model_from_data`. The bound on :math:`\\Theta` is the user's."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if lo.shape != (basis.n_x, len(basis)) or hi.shape != lo.shape or not np.all(lo <= hi):
        raise ValueError(f"lo <= hi need the shape {(basis.n_x, len(basis))}")
    if not np.all(np.isfinite([lo, hi])):
        raise ValueError("every coefficient needs a finite interval")
    V = [[Fraction(int(i == j)) for j in range(len(basis))] for i in range(len(basis))]
    parts = [[(Fraction(float(a)), Fraction(float(b))) for a, b in zip(*r)] for r in zip(lo, hi)]
    input_space = NONE if input_space is None else input_space
    guarantee = Guarantee(
        ModelContainment(),
        assumptions=(
            Assumption("coefficient_bounds", "every coefficient lies in its interval",
                       certified=False),
            Assumption("disturbance_bounds", "w lies in the given box at every step"),
        ),
        results=(RESULT,),
    )  # fmt: skip
    W = _noise_box(W, basis.n_x)
    return _model(basis, V, parts, W, state_space, input_space, guarantee, "interval model")


# ------------------------------------------------------------------------ search for a barrier


def _sets(S) -> list:
    """A set or a list of sets as a list, unions as their parts."""
    parts = [S] if hasattr(S, "contains") else list(S)
    return [m for p in parts for m in (_sets(p.members) if isinstance(p, UnionSet) else [p])]


class _Condition:
    """``sum_k c_k polys[k] + constant - margin * weight`` is a sum of squares plus
    multipliers times ``sides``."""

    def __init__(self, polys, sides, margin: float, degree: int, scale: float = 1.0):
        n = polys[0].n
        everything = Polynomial(n, {e: 1 for q in polys for e in q.terms} | {(0,) * n: 1})
        top = max([everything.degree, *(g.degree for g in sides)])
        d = max(degree, 2 * ((top + 1) // 2))
        self.program = _Program(everything, sides, _bases(everything, sides, d))
        self.margin = margin
        self.polys, self.sides = polys, sides
        self.scale = scale

    def constraint(self, c, t):
        import cvxpy as cp
        from scipy.sparse import csc_matrix

        prog = self.program
        rows = {}
        # the rows of the program are in the order of its dictionary: rebuild the index
        for basis, g in zip(prog.bases, [as_polynomial(1, prog.n), *self.sides]):
            for a, b in itertools.product(basis, repeat=2):
                for e in g.terms:
                    rows.setdefault(tuple(i + j + k for i, j, k in zip(a, b, e)), len(rows))
        rows.setdefault((0,) * prog.n, len(rows))
        at, col, val = [], [], []
        for k, q in enumerate(self.polys):
            for e, v in q.terms.items():
                at.append(rows[e])
                col.append(k)
                val.append(float(v))
        M = csc_matrix((val, (at, col)), (len(rows), len(self.polys)))
        Q = [cp.Variable((len(b), len(b)), PSD=True) if len(b) > 1 else cp.Variable((1, 1))
             for b in prog.bases if b]  # fmt: skip
        maps = [A for A, b in zip(prog.maps, prog.bases) if b]
        lhs = sum(A @ cp.vec(X, order="F") for A, X in zip(maps, Q))
        return [lhs == M @ c - self.margin * t * prog.unit,
                *(X >= 0 for X in Q if X.shape[0] == 1)]  # fmt: skip


def _unit_sides(sides) -> list:
    """Each side divided by its largest coefficient."""
    return [g / max(abs(c) for c in g.terms.values()) for g in sides if g.terms]


def find_barrier(
    system, start, avoid=(), *, degree: int = 2, controller=None,
    kappas=(0.95, 0.9, 0.98, 0.8, 0.5, 1.0), multiplier_degree: int = 0,
) -> Certificate:  # fmt: skip
    """A polynomial :math:`B` of the given degree that proves: no run from ``start`` ever enters a
    set of ``avoid`` or leaves the state set.

    ``system``: a :class:`~ddma.core.PolynomialSystem` or a :class:`PolynomialModel`. ``start``,
    ``avoid``: a set or a list of sets (boxes, polytopes, ellipsoids). ``controller``: a
    :class:`~ddma.core.PolynomialFeedback`; without one the proof is for every input in the input
    set. The search asks for :math:`B \\le -t` on ``start``, :math:`B \\ge t` on ``avoid`` and at
    all states from which the next state may lie outside the state set, and
    :math:`B(x^+) \\le \\kappa B(x)`, and makes :math:`t` as large as possible for coefficients in
    [-1, 1] (one semidefinite program for each value in ``kappas``, until one is proven). The
    condition of `oumer2025datadriven`, Def. 4, is :math:`\\kappa = 1`. With a disturbance it often
    has no solution (R-0317). ``multiplier_degree``: smallest total degree of the
    terms in the sums of squares; a larger one finds more and costs more.

    The result is proven again as a certificate with the weaker inequality "from :math:`B \\le
    \\ell` to :math:`B \\le \\ell`"; ``certificate.safety(start=..., avoid=...)`` gives the
    guarantee. Raises :class:`~ddma.core.CertificateNotProven` when nothing was found: this does
    not mean that the system is unsafe."""
    if not solver_available():
        raise ImportError("the search needs CVXPY: pip install ddma[sdp]")
    import cvxpy as cp

    from ..core.certificate.certificates import CertificateProblem
    from ..core.certificate.polynomial_check import _Problem, _row, _rows

    if isinstance(system, PolynomialModel):
        system = system.system
    start, avoid = _sets(start), _sets(avoid)
    if not start:
        raise ValueError("give at least one set of first states")
    n = system.n_x
    # V plays no role here: the problem is only read for its sets and the closed loop
    p = _Problem(CertificateProblem(system, PolynomialFunction(as_polynomial(0, n)),
                                    Decrease(1.0), controller))  # fmt: skip
    q, r = _scaling(p.N, *p.box)
    t = polynomial_variables(p.N)
    xi = [b * v + a for v, a, b in zip(t, q, r)]
    sides = _unit_sides([g.compose(xi) for g in p.sides])
    nxt = [f.compose(xi) for f in p.next]
    scaled_next = [(f - a) / b for f, a, b in zip(nxt, q, r)]
    basis = monomials_up_to([degree] * n, degree)
    small = polynomial_variables(n)
    x_small = [b * v + a for v, a, b in zip(small, q, r)]
    own = [_monomial(e, small) for e in basis]
    here, there = [_monomial(e, t[:n]) for e in basis], [_monomial(e, scaled_next) for e in basis]
    d = int(multiplier_degree)
    conditions = [
        _Condition([-v for v in own], _unit_sides(set_sides(S, x_small)), 1.0, d) for S in start
    ]
    inside = set_sides(system.state_space, x_small)
    conditions += [
        _Condition(own, _unit_sides([*set_sides(S, x_small), *inside]), 1.0, d) for S in avoid
    ]
    H, k = _rows(p.p.domain)
    stay = []  # the next state is in the state set, where that is not clear
    for h, b in zip(H, k):
        out = _row(h, nxt) - float(b)
        if out.terms and _may_be_positive(out, p.box, q, r):
            conditions.append(_Condition(here, _unit_sides([*sides, out]), 1.0, d))
            stay.append(out * -1)
    c, margin, factor = cp.Variable(len(basis)), cp.Variable(), cp.Parameter()
    cons = [cp.abs(c) <= 1, margin <= 1]
    for cond in conditions:
        cons += cond.constraint(c, margin)
    moves = _Condition([*here, *(b * -1 for b in there)], _unit_sides([*sides, *stay]), 0.0, d)
    cons += moves.constraint(cp.hstack([factor * c, c]), margin)
    program = cp.Problem(cp.Maximize(margin), cons)
    back = [(v - a) / b for v, a, b in zip(small, q, r)]
    evidence = Evidence(sources=(Citation(OUMER, "Def. 4, Lem. 2"),))
    why = f"no barrier function of degree {degree} was found"
    for kappa in np.atleast_1d(kappas):
        factor.value = float(kappa)
        if not _run(program) or margin.value is None or not margin.value > 1e-6:
            continue
        values = np.where(np.abs(c.value) < 1e-9, 0.0, c.value) / margin.value
        B = sum((m * float(v) for m, v in zip(own, values) if v), as_polynomial(0, n))
        B = B.compose(back)
        V = PolynomialFunction(Polynomial(n, {e: float(v) for e, v in B.terms.items()}))
        for level in (0.0, 0.5, -0.5):
            try:
                found = check_certificate(system, V, barrier_decrease(level), controller,
                                          rule="sos", evidence=evidence)  # fmt: skip
                for S in start:
                    found.safety(start=S, avoid=avoid)
                return found
            except CertificateNotProven as err:
                why = f"the function that was found is not proven: {err}"
    raise CertificateNotProven(why)


def _may_be_positive(poly, box, q, r) -> bool:
    """Whether interval arithmetic allows a positive value (``poly`` in the scaled variables)."""
    lo = np.array([float((Fraction(float(a)) - c) / s) if math.isfinite(a) else -np.inf
                   for a, c, s in zip(box[0], q, r)])  # fmt: skip
    hi = np.array([float((Fraction(float(b)) - c) / s) if math.isfinite(b) else np.inf
                   for b, c, s in zip(box[1], q, r)])  # fmt: skip
    return not PolynomialFunction(poly).bounds(lo[None], hi[None])[1][0] < 0


# --------------------------------------------------------------------- search for a controller


class _Plant:
    """:math:`x^+ = A(x) x + B(x) u + c + \\sum_k e_k d_k` with :math:`e_k^2 \\le
    \\|R_k(x) (x, 1, u)\\|^2`: the matrices at given states."""

    def __init__(self, system):
        if isinstance(system, PolynomialModel):
            self.E, C = system.basis.exponents, system.center
            self.C = C
            W = system.system.disturbance.support
            self.shift = np.zeros(system.basis.n_x)
            # the middle of the noise is part of the maps, not of the center
            for i, f in enumerate(system.system.maps):
                self.shift[i] = float(f.terms.get((0,) * f.n, 0)) - self._constant(C[i])
            self.spread, self.floor, self.D = system.spread, system.floor, np.eye(len(W.lo))
            self.n, self.m = system.basis.n_x, system.basis.n_u
        else:
            if system.limits:
                raise TypeError("a system with its own limits is not taken; use a PolynomialModel")
            n, m = system.n_x, system.n_u
            self.n, self.m = n, m
            exps = sorted({e[: n + m] for f in system.maps for e in f.terms})
            at = {e: j for j, e in enumerate(exps)}
            self.E, self.C = np.array(exps, int).reshape(-1, n + m), np.zeros((n, len(exps)))
            W = None if system.disturbance is None else _hull(system.disturbance.support)
            n_w = 0 if W is None else W.dim
            self.D, self.shift = np.zeros((n, n_w)), np.zeros(n)
            for i, f in enumerate(system.maps):
                for e, c in f.terms.items():
                    if any(e[n + m :]):
                        if sum(e) > 1:
                            raise TypeError("the disturbance must enter linearly, with a constant "
                                            "gain")  # fmt: skip
                        self.D[i, e[n + m :].index(1)] = float(c)
                    else:
                        self.C[i, at[e[: n + m]]] = float(c)
            if n_w:
                self.shift = self.D @ ((W.lo + W.hi) / 2)
            self.floor = np.zeros(0) if W is None else ((W.hi - W.lo) / 2) ** 2
            self.spread = np.zeros((n_w, len(exps), len(exps)))
        self.roots = []
        for Z in self.spread:
            val, vec = np.linalg.eigh(Z) if Z.size else (np.zeros(0), Z)
            self.roots.append(np.sqrt(np.maximum(val, 0.0))[:, None] * vec.T)

    def _constant(self, row) -> float:
        k = np.flatnonzero(self.E.sum(axis=1) == 0)
        return float(row[k[0]]) if len(k) else 0.0

    def at(self, x) -> tuple:
        """``A, B, c`` and per disturbance the rows ``R`` at the state ``x``."""
        n, m = self.n, self.m
        H = np.zeros((len(self.E), n + 1 + m))  # h(x, u) = H (x, 1, u)
        for j, e in enumerate(self.E):
            ex, eu = e[:n], e[n:]
            if eu.sum() > 1:
                continue  # left to the check
            if eu.any():
                H[j, n + 1 + int(np.argmax(eu))] = np.prod(x**ex)
            elif not ex.any():
                H[j, n] = 1.0
            else:  # x^a = sum_i (a_i / |a|) x^(a - e_i) x_i
                for i in np.flatnonzero(ex):
                    less = ex.copy()
                    less[i] -= 1
                    H[j, i] = ex[i] / ex.sum() * np.prod(x**less)
        F = self.C @ H
        F[:, n] += self.shift
        rows = []
        for L, c in zip(self.roots, self.floor):
            R = np.vstack([L @ H, np.eye(n + 1 + m)[n] * math.sqrt(max(c, 0.0))])
            R = np.linalg.qr(R, mode="r")
            rows.append(R[np.abs(R).max(axis=1) > 1e-12 * max(np.abs(R).max(), 1e-300)])
        return F, rows


def _split_off(P, sets, X) -> list:
    """Per set (cut to the box ``X``) the row ``(h, k)`` with ``h x >= k`` on the set that touches
    the level set of ``x' P x`` first; ValueError when the set contains 0."""
    from scipy.optimize import LinearConstraint, minimize

    out = []
    for S in sets:
        S, one = _hrep(S), np.eye(len(X.lo))
        S = Polytope(np.vstack([S.H, one, -one]), np.r_[S.k, X.hi, -X.lo], S.H_eq, S.k_eq)
        if S.is_empty():
            continue
        H, k = np.vstack([S.H, S.H_eq, -S.H_eq]), np.r_[S.k, S.k_eq, -S.k_eq]
        if np.all(k >= 0):
            raise ValueError("a set to avoid contains the origin, where the controller settles")
        L = np.linalg.cholesky(P).T
        x0 = 0.5 * (_hull(S).lo + _hull(S).hi)
        r = minimize(lambda x: x @ P @ x, x0, jac=lambda x: 2 * P @ x, method="SLSQP",
                     constraints=[LinearConstraint(H, -np.inf, k)],
                     options={"ftol": 1e-12})  # fmt: skip
        h = P @ r.x
        size = np.linalg.norm(L @ r.x)
        if not np.all(np.isfinite(r.x)) or not size > 1e-9:
            raise RuntimeError(f"no plane between a set to avoid and the origin: {r.message}")
        # the smallest h x on the set, by its corners
        out.append((h, float((S.vertices() @ h).min())))
    return out


def find_controller(
    system, start=None, avoid=(), *, degree: int = 1,
    kappas=(0.9, 0.99, 0.999, 0.9995, 0.9999, 0.5),
    rounds: int = 12, samples: int = 4000, seed: int = 0,
) -> Certificate:  # fmt: skip
    """A controller :math:`u = K(x) x` with polynomials :math:`K` of the given ``degree`` and
    :math:`V(x) = x^\\top P x`, such that runs from ``start`` stay in :math:`\\{V \\le 1\\}`, a set
    inside the state set that meets no set of ``avoid``, with inputs in the input set. Without
    ``start`` the largest such set is searched, over all ``kappas``.

    ``system``: a :class:`~ddma.core.PolynomialSystem` in which the disturbance enters with a
    constant gain, or a :class:`PolynomialModel` from data. Terms with products of inputs are left
    out of the search, not of the proof. ``start``: boxes or polytopes. The conditions are those of
    `samari2024trajectory`, Thm. 3.5, extended by the error of the model, the input set and the
    state set (R-0316). At a fixed state :math:`x` they are matrix inequalities in
    :math:`Q = P^{-1}` and :math:`K(x) Q`. The search asks for them at a few states, looks for
    states in the level set where they fail, adds them, and repeats (at most ``rounds`` times, with
    ``samples`` drawn states). So the search itself proves nothing between those states; the result
    is proven afterwards for every state, by rule ``"sos"`` of
    :func:`ddma.core.check_certificate`. ``kappas``: factors :math:`\\kappa` of
    :math:`V(x^+) \\le \\kappa V(x) + 1 - \\kappa`, tried in this order; for a short step take
    values near 1.

    Raises :class:`~ddma.core.CertificateNotProven` when nothing was found."""
    if not solver_available():
        raise ImportError("the search needs CVXPY: pip install ddma[sdp]")
    from ..core.certificate.polynomial_check import _rows

    plant = _Plant(system)
    if isinstance(system, PolynomialModel):
        system = system.system
    start, avoid = [] if start is None else _sets(start), _sets(avoid)
    X = _hull(system.state_space)
    if not (np.all(X.lo < 0) and np.all(X.hi > 0) and np.all(np.isfinite(np.r_[X.lo, X.hi]))):
        raise ValueError("the state set must be bounded with 0 inside, where the runs settle")
    try:
        corners = np.vstack([np.zeros((0, plant.n)), *(_hrep(S).vertices() for S in start)])
    except (AttributeError, TypeError):
        raise TypeError("first states: give boxes or polytopes") from None
    rows_x = _rows(_hrep(system.state_space))
    if system.n_u == 0:
        raise ValueError("the system has no input; use find_barrier")
    rows_u = _rows(_hrep(system.input_space))
    if np.any(rows_u[1] <= 0) or np.any(rows_x[1] <= 0):
        raise ValueError("0 must be inside the state set and the input set")
    why, best = "the conditions have no solution", None
    for kappa in np.atleast_1d(kappas):
        away = []
        for _ in range(4 if avoid else 1):
            for ends in (True, False):  # no controller may be able to do it at the far corners
                got = _search_feedback(plant, X, corners, rows_x, rows_u, away, float(kappa),
                                       degree, rounds, samples, seed, ends)  # fmt: skip
                if got is not None:
                    break
            if got is None:
                break
            P, feedback = got
            new = _split_off(P, avoid, X)
            if all(k > 0 and h @ np.linalg.solve(P, h) < k * k for h, k in new):
                break
            away, got = new, None
        if got is None:
            continue
        V = Quadratic(P)
        exact = not plant.floor.any() and not plant.shift.any()
        tries = [Decrease(float(kappa), level=1.0)] if exact else []
        tries += [Decrease(float(kappa), 1.0 - float(kappa), level=1.0), barrier_decrease(1.0)]
        for d in tries:
            try:
                found = check_certificate(system, V, d, feedback, rule="sos", evidence=Evidence(
                    sources=(Citation(SAMARI, "Thm. 3.5"),)))  # fmt: skip
                for S in start:
                    found.safety(start=S, avoid=avoid)
                if start:
                    return found
                found.safety(avoid=avoid)
                if best is None or np.linalg.det(P) < np.linalg.det(best.V.M):
                    best = found
                break
            except CertificateNotProven as err:
                why = f"the controller that was found is not proven: {err}"
    if best is not None:
        return best
    raise CertificateNotProven(f"no controller of degree {degree} was found: {why}")


def _search_feedback(
    plant, X, corners, rows_x, rows_u, away, kappa, degree, rounds, samples, seed, with_ends
):
    """``(P, feedback)`` or None: the matrix inequalities at states that are added as needed. They
    are asked from the start at the corners of the state set (``with_ends``), or only at those of
    the first states."""
    import cvxpy as cp

    n, m = plant.n, plant.m
    s = np.maximum(-X.lo, X.hi)  # states in units of the state set
    exps = [e for e in monomials_up_to([degree] * n, degree)]
    Q = cp.Variable((n, n), symmetric=True)
    Y = [cp.Variable((m, n)) for _ in exps]
    lam = cp.Variable(max(len(plant.floor), 1), nonneg=True)
    r_u = np.array([max(float(k / np.abs(h).max()), 1e-300) for h, k in zip(*rows_u)])
    top = np.ones(m)
    if len(r_u):
        for j in range(m):
            on = rows_u[0][:, j] != 0
            top[j] = r_u[on].max() if on.any() else 1.0
    size = cp.Variable()  # the slack of the conditions, in units of (1 - kappa)
    cons = [Q >> 1e-6 * np.eye(n), size <= 1]
    for v in corners:
        g = v / s * (1 + 1e-4)
        cons.append(cp.bmat([[np.eye(1), g[None]], [g[:, None], Q]]) >> 0)
    for h, k in [*zip(*rows_x), *away]:
        g = h * s / k
        cons.append(g @ Q @ g <= 1 - 1e-4)

    def blocks(x, Q_, Y_, lam_):
        F, R = plant.at(x)
        v = [np.prod((x / s) ** np.array(e)) for e in exps]
        K = sum(a * b for a, b in zip(v, Y_))  # u = diag(top) K Q^-1 (x / s)
        F = F / s[:, None]
        A, c, B = F[:, :n] * s, F[:, [n]], F[:, n + 1 :] * top
        parts = []
        for r in R:  # in units of the sets; directions that hardly count are left out
            _, size_, turn = np.linalg.svd(r * np.r_[s, 1.0, top], full_matrices=False)
            r = (size_[:, None] * turn)[size_ > 1e-3 * size_[:1]]
            parts.append((r[:, :n], r[:, [n]], r[:, n + 1 :]))
        return A, B, c, K, parts

    def conditions(x):
        A, B, c, K, R = blocks(x, Q, Y, lam)
        D = plant.D / s[:, None]
        inner = Q - sum((lam[k] * np.outer(D[:, k], D[:, k]) for k in range(len(R))),
                        np.zeros((n, n)))  # fmt: skip
        left = cp.vstack([A @ Q + B @ K, *[a @ Q + b @ K for a, _, b in R]])
        mid = np.vstack([c, *[e for _, e, _ in R]])
        sizes = [n, *[len(a) for a, _, _ in R]]
        diag = [[inner if i == j == 0 else
                 (lam[i - 1] * np.eye(sizes[i]) if i == j else np.zeros((sizes[i], sizes[j])))
                 for j in range(len(sizes))] for i in range(len(sizes))]  # fmt: skip
        big = cp.bmat([
            [kappa * Q, np.zeros((n, 1)), left.T],
            [np.zeros((1, n)), np.array([[1.0 - kappa]]), mid.T],
            [left, mid, cp.bmat(diag)],
        ])  # fmt: skip
        dim = n + 1 + sum(sizes)
        slack = np.zeros((dim, dim))
        slack[:n, :n] = np.eye(n) * (1 - kappa) * 1e-3
        out = [0.5 * (big + big.T) - size * slack >> 0]
        for h, k in zip(*rows_u):
            g = (h * top / k)[None] @ K
            M = cp.bmat([[(1 - 1e-4) * np.eye(1), g], [g.T, Q]])
            out.append(0.5 * (M + M.T) >> 0)
        return out

    rng = np.random.default_rng(seed)
    pool = rng.uniform(X.lo, X.hi, (samples, n))
    ends = np.array(list(itertools.product(*zip(X.lo, X.hi)))) if n <= 6 else pool[:50]
    pool = np.vstack([ends, pool[np.all(pool @ rows_x[0].T <= rows_x[1], axis=1)]])
    chosen = [np.zeros(n), *(ends if with_ends else corners)]
    for x in chosen:
        cons += conditions(x)
    for _ in range(rounds):
        # the safest controller for the first states, or the largest set without them
        goal = size - 1e-3 * cp.trace(Q) if len(corners) else cp.log_det(Q)
        problem = cp.Problem(cp.Maximize(goal), cons + ([] if len(corners) else [size >= 0.1]))
        if not _run(problem, ("CLARABEL",)) or Q.value is None or not size.value > 0:
            return None
        P = np.linalg.inv(Q.value)
        P = 0.5 * (P + P.T)
        G = [y.value @ P for y in Y]
        # where the conditions fail most, by their Schur complement
        P_real = P / np.outer(s, s)
        near = pool[np.einsum("ij,jk,ik->i", pool, P_real, pool) <= 1.0]
        if len(near) < 500 and not with_ends:  # the level set is small: draw in it
            ball = np.random.default_rng(seed + 1).normal(size=(500, n))
            ball /= np.linalg.norm(ball, axis=1)[:, None]
            ball[::2] *= rng.random((250, 1)) ** (1 / n)
            near = np.vstack([near, np.linalg.solve(np.linalg.cholesky(P_real).T, ball.T).T])
            near = near[np.all(near @ rows_x[0].T <= rows_x[1], axis=1)]
        near = near if len(near) else pool[:1]
        gaps, points = [], near[:: max(1, len(near) // 500)]
        lam_v = np.maximum(np.zeros(1) if lam.value is None else lam.value, 1e-300)
        for x in points:
            A, B, c, K, R = blocks(x, Q.value, [y.value for y in Y], lam_v)
            D = plant.D / s[:, None]
            inner = Q.value - sum((lam_v[k] * np.outer(D[:, k], D[:, k]) for k in range(len(R))),
                                  np.zeros((n, n)))  # fmt: skip
            z = np.r_[x / s, 1.0]
            KP = K @ P
            full = [np.hstack([a + b @ KP, e]) @ z for a, e, b in [(A, c, B), *R]]
            gap = kappa * (z[:n] @ P @ z[:n]) + 1 - kappa
            if np.linalg.eigvalsh(inner)[0] <= 0:
                gap = -np.inf
            else:
                gap -= full[0] @ np.linalg.solve(inner, full[0])
                gap -= sum(f @ f / lam_v[k] for k, f in enumerate(full[1:]))
            u = KP @ z[:n]
            over = min([1 - (h * top / k) @ u for h, k in zip(*rows_u)], default=1.0)
            gaps.append(min(gap / (1 - kappa) if kappa < 1 else gap, over))
        added = []
        for i in np.argsort(gaps):  # the worst states, not too close to each other
            if gaps[i] >= -1e-9 or len(added) == 3:
                break
            if all(np.abs((points[i] - y) / s).max() > 0.3 for y in added):
                added.append(points[i])
                cons += conditions(points[i])
        if not added:
            break
    small = polynomial_variables(n)
    maps = []
    for i in range(m):
        poly = as_polynomial(0, n)
        for e, g in zip(exps, G):
            for j in range(n):
                value = top[i] * g[i, j] / (s[j] * np.prod(s ** np.array(e)))
                if value:
                    poly = poly + _monomial(e, small) * small[j] * float(value)
        maps.append(poly)
    return P_real, PolynomialFeedback(tuple(maps))
