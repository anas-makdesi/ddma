"""Is a polynomial nonnegative on a set? A sum of squares, found by a solver and proven exactly.

A polynomial :math:`p` is nonnegative on :math:`\\{x : g_1(x) \\ge 0, \\dots, g_k(x) \\ge 0\\}` if

.. math:: p = \\sigma_0 + \\sigma_1 g_1 + \\dots + \\sigma_k g_k, \\qquad
          \\sigma_j = m_j^\\top Q_j\\, m_j, \\quad Q_j \\succeq 0,

with vectors of monomials :math:`m_j`: each :math:`\\sigma_j` is a sum of squares, so every term
is nonnegative on the set. Example: :math:`3 - x \\ge 0` for :math:`4 - x^2 \\ge 0`, because
:math:`3 - x = \\frac14 (4 - x^2) + \\frac14 (x - 2)^2 + 1`.

Finding the matrices :math:`Q_j` is a semidefinite program (CVXPY, optional: ``pip install
ddma[sdp]``). **Its answer is only a proposal.** :func:`lower_bound` takes :math:`Q_1, \\dots, Q_k`
as they are stored, computes :math:`p - s - \\sum_j \\sigma_j g_j` in fractions, changes the
entries of :math:`Q_0` so that :math:`m_0^\\top Q_0\\, m_0` is *equal* to it, and checks all
matrices in whole-number arithmetic (``ddma.core.geometry._exact_matrices``). This is the
rounding and projection of Peyrl and Parrilo (2008), in the form with several :math:`g_j` of
`magron2021exact`, Alg. 7 (R-0314). A solver that is wrong can make the proof fail, never make it
wrong."""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...numerics.polynomials import Polynomial, as_polynomial, polynomial_variables
from ..geometry._exact_matrices import Dyadic, _zeros, is_psd

__all__ = ["SumOfSquares", "lower_bound", "solver_available"]


def solver_available() -> bool:
    """Whether CVXPY is installed with a solver for semidefinite programs."""
    try:
        import cvxpy as cp
    except ImportError:
        return False
    return bool({"CLARABEL", "SCS"} & set(cp.installed_solvers()))


@dataclass(frozen=True, eq=False)
class SumOfSquares:
    """A proof of :math:`p \\ge` ``bound`` on a set. In the scaled variables :math:`t`,
    :math:`x_i = q_i + r_i t_i` (``center``, ``radius``), :math:`p - ` ``bound`` is the sum of
    :math:`m_j^\\top Q_j m_j\\, g_j`: ``bases`` holds the exponents of :math:`m_j`, ``grams`` the
    matrices :math:`Q_j` in fractions; the first pair belongs to :math:`g_0 = 1`."""

    bound: Fraction
    center: tuple
    radius: tuple
    bases: tuple
    grams: tuple

    def verify(self, p: Polynomial, sides: Sequence[Polynomial]) -> bool:
        """Checks the whole identity again from the start, in fractions."""
        t = polynomial_variables(p.n)
        x = [r * v + q for v, r, q in zip(t, self.radius, self.center)]
        total = as_polynomial(self.bound, p.n)
        one = as_polynomial(1, p.n)
        for basis, Q, g in zip(self.bases, self.grams, [one, *sides], strict=True):
            if not is_psd(_integers(Q)):
                return False
            total = total + _square(basis, Q, p.n) * g.compose(x)
        return not (p.compose(x) - total).terms


# ----------------------------------------------------------------------------- helpers


def _add(a, b) -> tuple:
    return tuple(i + j for i, j in zip(a, b))


def _square(basis, Q, n: int) -> Polynomial:
    out: dict = {}
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            if Q[i][j]:
                k = _add(a, b)
                out[k] = out.get(k, 0) + Q[i][j]
    return Polynomial(n, out)


def _integers(Q) -> np.ndarray:
    """The fractions ``Q`` times their common denominator."""
    den = math.lcm(*(q.denominator for row in Q for q in row)) if len(Q) else 1
    out = _zeros((len(Q), len(Q)))
    for i, row in enumerate(Q):
        for j, q in enumerate(row):
            out[i, j] = q.numerator * (den // q.denominator)
    return out


def _power_of_two(v) -> Fraction:
    v = float(v)
    if v <= 0 or not math.isfinite(v):
        return Fraction(1)
    return Fraction(2) ** (math.frexp(v)[1] - 1)


def _size(p: Polynomial) -> Fraction:
    """A power of two near the largest coefficient."""
    return _power_of_two(max((abs(c) for c in p.terms.values()), default=0))


def monomials_up_to(caps, degree: int) -> list:
    """All exponents with entry ``i`` at most ``caps[i]`` and sum at most ``degree``."""
    out: list = [()]
    for c in caps:
        out = [e + (k,) for e in out for k in range(min(c, degree - sum(e)) + 1)]
    return sorted(out, key=lambda e: (sum(e), e))


def _bases(p, sides, degree) -> list:
    """The monomials of every :math:`\\sigma_j` for the total degree ``degree`` (even)."""
    polys = [p, *sides]
    top = [max((e[i] for q in polys for e in q.terms), default=0) for i in range(p.n)]
    extra = max(0, degree - 2 * ((max(q.degree for q in polys) + 1) // 2))
    caps = [(t + 1) // 2 + extra // 2 if t else 0 for t in top]
    out = [monomials_up_to(caps, degree // 2)]
    for g in sides:
        own = [max((e[i] for e in g.terms), default=0) for i in range(p.n)]
        left = [(2 * c - o) // 2 for c, o in zip(caps, own)]
        room = (degree - g.degree) // 2
        out.append(monomials_up_to(left, room) if room >= 0 and min(left) >= 0 else [])
    return out


class _Program:
    """Matching of coefficients: ``sum_j maps[j] vec(Q_j) + s e_0 = rhs``."""

    def __init__(self, p, sides, bases):
        from scipy.sparse import csc_matrix

        self.n, self.sides, self.bases = p.n, sides, bases
        rows: dict = {}
        one = as_polynomial(1, p.n)
        data = []
        for basis, g in zip(bases, [one, *sides]):
            at, col, val = [], [], []
            k = len(basis)
            terms = [(e, float(c)) for e, c in g.terms.items()]
            for (i, a), (j, b) in itertools.product(enumerate(basis), repeat=2):
                ab = _add(a, b)
                for e, c in terms:
                    at.append(rows.setdefault(_add(ab, e), len(rows)))
                    col.append(i + k * j)
                    val.append(c)
            data.append((at, col, val, k * k))
        zero = (0,) * p.n
        rows.setdefault(zero, len(rows))
        self.possible = all(e in rows for e in p.terms)
        self.rhs = np.zeros(len(rows))
        for e, c in p.terms.items():
            if e in rows:
                self.rhs[rows[e]] = float(c)
        self.unit = np.zeros(len(rows))
        self.unit[rows[zero]] = 1.0
        self.maps = [csc_matrix((v, (a, c)), (len(rows), m)) for a, c, v, m in data]

    def solve(self, s=None):
        """``(s, [Q_j])``: the largest ``s``; for a given ``s`` the matrices that are as far
        from singular as possible. None when the solver finds nothing."""
        import cvxpy as cp

        Q = [cp.Variable((len(b), len(b)), PSD=True) if s is None and len(b) > 1
             else cp.Variable((len(b), len(b)), symmetric=len(b) > 1)
             for b in self.bases if b]  # fmt: skip
        maps = [M for M, b in zip(self.maps, self.bases) if b]
        lhs = sum(M @ cp.vec(X, order="F") for M, X in zip(maps, Q))
        if s is None:
            goal = cp.Variable()
            cons = [lhs + goal * self.unit == self.rhs, goal <= 1e6]
            cons += [X >= 0 for X in Q if X.shape[0] == 1]
        else:
            goal = cp.Variable()
            cons = [lhs == self.rhs - float(s) * self.unit, goal <= 1]
            cons += [X - goal * np.eye(X.shape[0]) >> 0 if X.shape[0] > 1 else X >= goal
                     for X in Q]  # fmt: skip
        if not _run(cp.Problem(cp.Maximize(goal), cons)):
            return None
        found = iter(Q)
        out = [np.atleast_2d(next(found).value) if b else np.zeros((0, 0)) for b in self.bases]
        return float(goal.value), out


def _run(problem, solvers=("CLARABEL", "SCS")) -> bool:
    """Whether some solver gives an answer (accurate or not: it is checked afterwards)."""
    import cvxpy as cp

    for solver in solvers:
        if solver not in cp.installed_solvers():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # SCS steps in where CLARABEL fails, and may go on for minutes on such a problem
                problem.solve(solver=solver, **({"max_iters": 5000} if solver == "SCS" else {}))
        except Exception:  # noqa: BLE001 - a solver that fails proposes nothing
            continue
        if problem.status in ("optimal", "optimal_inaccurate"):
            return all(np.all(np.isfinite(v.value)) for v in problem.variables())
        if problem.status in ("infeasible", "infeasible_inaccurate"):
            return False
    return False


def _repair(p, sides, bases, found, s: Fraction):
    """The matrices as fractions with ``p - s = sum m_j' Q_j m_j g_j`` exactly, or None."""
    grams, rest = [], p - s
    for basis, X, g in zip(bases[1:], found[1:], sides):
        X = 0.5 * (X + X.T)
        if len(X) == 1:
            X = np.maximum(X, 0.0)
        if len(X) and not is_psd(Dyadic.of(X).ints, quick=len(X) > 1):
            low = float(np.linalg.eigvalsh(X)[0])
            X = X + (2 * max(-low, 0.0) + 1e-13 * (1 + np.abs(X).max())) * np.eye(len(X))
            if not is_psd(Dyadic.of(X).ints):
                return None
        Q = [[Fraction(float(v)) for v in row] for row in X]
        grams.append(Q)
        rest = rest - _square(basis, Q, p.n) * g
    basis = bases[0]
    X = 0.5 * (found[0] + found[0].T)
    Q = [[Fraction(float(v)) for v in row] for row in X]
    places: dict = {}
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            places.setdefault(_add(a, b), []).append((i, j))
    if any(e not in places for e in rest.terms):
        return None
    for e, at in places.items():
        miss = (rest.terms.get(e, Fraction(0)) - sum(Q[i][j] for i, j in at)) / len(at)
        for i, j in at:
            Q[i][j] += miss
    if len(Q) and not is_psd(_integers(Q)):
        return None
    return [Q, *grams]


# --------------------------------------------------------------------------- the bound


def _scaling(n: int, lo, hi) -> tuple:
    """Fractions ``(q, r)`` for :math:`x = q + r t`, with t of size about 1 on the box. The centre
    stays at 0 when 0 is in the box, because many conditions are tight there."""
    q, r = [Fraction(0)] * n, [Fraction(1)] * n
    for i in range(n):
        a, b = float(lo[i]), float(hi[i])
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        if a <= 0 <= b:
            r[i] = Fraction(max(-a, b)) or Fraction(1)
        else:
            q[i] = (Fraction(a) + Fraction(b)) / 2
            r[i] = (Fraction(b) - Fraction(a)) / 2 or Fraction(1)
        r[i] = _power_of_two(r[i]) * Fraction(round(float(r[i] / _power_of_two(r[i])) * 64), 64)
    return q, r


#: size up to which a second, larger degree is tried without being asked for (some seconds)
MOST = 6000


def lower_bound(
    p: Polynomial, sides: Sequence[Polynomial] = (), *, box=None, degree: int | None = None,
    enough: float | None = None, tol: float = 0.0,
) -> SumOfSquares | None:  # fmt: skip
    """A proven number :math:`s \\le p(x)` for all :math:`x` with :math:`g_j(x) \\ge 0`, ``sides``
    :math:`= (g_1, g_2, \\dots)`, with its proof; None when none is found, which says nothing about
    :math:`p`.

    ``box``: ``(lo, hi)`` around the set, used only to scale the variables. ``degree``: the
    largest total degree of the terms :math:`\\sigma_j g_j`; a larger one can give a larger
    :math:`s` and costs more. Default the smallest that is possible, then the next one if its
    matrices together have at most ``MOST`` entries. ``enough``:
    any proven bound of at least this size will do. ``tol``: when the best bound misses 0 (or
    ``enough``) only by rounding, a bound that misses it by at most ``tol`` is also looked for."""
    if not solver_available():
        raise ImportError("sums of squares need CVXPY: pip install ddma[sdp]")
    if any(g.n != p.n for g in sides):
        raise ValueError("all polynomials must have the same variables")
    lo, hi = box if box is not None else (np.full(p.n, -np.inf), np.full(p.n, np.inf))
    q, r = _scaling(p.n, lo, hi)
    x = [b * v + a for v, a, b in zip(polynomial_variables(p.n), q, r)]
    scaled = p.compose(x)
    size = _size(scaled)
    scaled = scaled / size
    g = [s.compose(x) for s in sides]
    units = [_size(s) for s in g]
    g = [s / k for s, k in zip(g, units)]
    least = 2 * max((max([scaled.degree, *(s.degree for s in g)]) + 1) // 2, 1)
    any_bound = enough is not None and math.isinf(enough)
    want = Fraction(-(10**12)) if any_bound else Fraction(enough or 0) / size
    best = None
    for d in [least, least + 2] if degree is None else [max(2 * (int(degree) // 2), least)]:
        bases = _bases(scaled, g, d)
        if degree is None and d > least and sum(len(b) ** 2 for b in bases) > MOST:
            break
        found = _bound(scaled, g, bases, want, Fraction(float(tol)) / size)
        if found is not None and (best is None or found[0] > best[0]):
            best = found
        if best is not None and best[0] >= want:
            break
    if best is None:
        return None
    s, bases, grams = best
    grams = [grams[0], *([[v / k for v in row] for row in Q] for Q, k in zip(grams[1:], units))]
    grams = tuple(tuple(tuple(v * size for v in row) for row in Q) for Q in grams)
    bases = tuple(tuple(b) for b in bases)
    return SumOfSquares(s * size, tuple(q), tuple(r), bases, grams)


def _bound(p, sides, bases, want: Fraction, tol: Fraction):
    """``(s, bases, matrices)`` for the scaled problem, or None."""
    zero = (0,) * p.n

    def attempt(program, s):
        found = program.solve(s)
        if found is None or found[0] < -1e-6:
            return None
        done = _repair(p, sides, program.bases, found[1], Fraction(s))
        return None if done is None else (Fraction(s), program.bases, done)

    if want == 0 and p.terms.get(zero, 0) == 0:
        # p(0) = 0 on the set: then sigma_j(0) g_j(0) = 0, so no constant in m_j where g_j(0) > 0
        at_zero = [1, *(g.terms.get(zero, 0) for g in sides)]
        if min(at_zero) >= 0:
            fewer = [[e for e in b if e != zero] if v > 0 else b for b, v in zip(bases, at_zero)]
            program = _Program(p, sides, fewer)
            done = attempt(program, Fraction(0)) if program.possible else None
            if done is not None:
                return done
    program = _Program(p, sides, bases)
    if not program.possible:
        return None
    first = program.solve()
    if first is None:
        return None
    s = first[0]
    gap = max(abs(s), 1e-6)
    done = None
    for less in (1e-5 * gap, 1e-3 * gap, 0.03 * gap, 0.5 * gap, 1e-4 + 0.5 * gap, 1e-2 + 0.5 * gap):
        done = attempt(program, Fraction(s - less))
        if done is not None and done[0] >= want:
            return done
        if done is not None:
            break
    if tol > 0 and s >= float(want - tol):
        close = attempt(program, want - tol)
        if close is not None and (done is None or close[0] > done[0]):
            return close
    return done
