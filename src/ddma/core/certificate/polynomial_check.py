"""The rule ``"sos"`` of :func:`~ddma.core.check_certificate`: polynomial systems with a polynomial
function, by sums of squares proven in exact arithmetic (R-0314).

Write :math:`\\xi = (z, v, w)` for the state (or the pair), the free input and the disturbances.
Then :math:`z^+ = f(\\xi)` is a polynomial, and so is everything that has to be shown, for example
:math:`\\kappa V(z) + c - V(f(\\xi)) \\ge 0`. It is asked on the set where the level, the state
set, the input set and the disturbance set hold, and these are inequalities of polynomials too:
:math:`(w - a)(b - w) \\ge 0` for :math:`w \\in [a, b]`.
:func:`ddma.core.certificate.sum_of_squares.lower_bound` gives a proven slack for every condition.
For linear systems with a quadratic :math:`V` this is the rule ``"matrix"`` with the same
multipliers; that rule is faster and is used there."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from ...numerics.polynomials import (
    Polynomial,
    as_polynomial,
    polynomial_variables,
    round_down,
    round_up,
)
from ..geometry._lp_bounds import upper_bounds
from ..geometry._outward import outward
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polytope import Polytope, as_polytope
from ..geometry.sets import Box
from ..system.polynomial_system import PolynomialFeedback, PolynomialFunction, PolynomialSystem
from ..system.statespace import LinearSystem
from ..system.stochastic_ct import Quadratic
from .sum_of_squares import lower_bound, solver_available


def as_polynomial_function(V) -> Polynomial | None:
    """The polynomial of a :class:`PolynomialFunction` or :class:`~ddma.core.Quadratic`."""
    if isinstance(V, PolynomialFunction):
        return V.polynomial
    if isinstance(V, Quadratic):
        return _quadratic(V.M, [0.0] * V.dim, polynomial_variables(V.dim))
    return None


def _quadratic(M, center, x) -> Polynomial:
    d = [v - float(c) for v, c in zip(x, center)]
    out = as_polynomial(0, x[0].n)
    for i, row in enumerate(np.asarray(M, float)):
        for j, m in enumerate(row):
            if m:
                out = out + d[i] * d[j] * float(m)
    return out


def set_sides(S, x) -> list:
    """Polynomials in the variables ``x`` that are all :math:`\\ge 0` on the set ``S`` (and only
    there, if ``S`` is a box, polytope or ellipsoid; else on a set that contains it)."""
    if not x:
        return []
    S = outward(S)
    if isinstance(S, Ellipsoid):
        return [1 - _quadratic(S.shape, S.center, x)]
    try:
        P = as_polytope(S)
    except TypeError:
        P = Polytope.from_box(S if isinstance(S, Box) else S.box_hull())
    out, lo, hi = [], {}, {}
    for h, b in zip(*_rows(P)):
        on = np.flatnonzero(h)
        if len(on) != 1:
            if len(on) or b < 0:  # 0 <= b < 0 says that the set is empty
                out.append(float(b) - _row(h, x))
            continue
        i, end = int(on[0]), Fraction(float(b)) / Fraction(float(h[on[0]]))
        if h[i] > 0:
            hi[i] = min(end, hi.get(i, end))
        else:
            lo[i] = max(end, lo.get(i, end))
    for i, v in enumerate(x):  # two ends in one product of degree 2
        if i in lo and i in hi and lo[i] <= hi[i]:
            out.append((v - lo[i]) * (hi[i] - v))
            continue
        out += [v - lo[i]] if i in lo else []
        out += [hi[i] - v] if i in hi else []
    return out


def _rows(P) -> tuple:
    """The rows with a finite bound of a polytope, equations as two rows."""
    H, k = np.vstack([P.H, P.H_eq, -P.H_eq]), np.concatenate([P.k, P.k_eq, -P.k_eq])
    return H[np.isfinite(k)], k[np.isfinite(k)]


def _affine_rows(S, x) -> list:
    """The rows of a set as affine polynomials that are :math:`\\ge 0` on it."""
    try:
        return [float(b) - _row(h, x) for h, b in zip(*_rows(as_polytope(outward(S))))]
    except TypeError:
        return []


def _row(h, x) -> Polynomial:
    return sum((v * float(a) for v, a in zip(x, h) if a), as_polynomial(0, x[0].n))


def _applies(p) -> bool:
    from .certificates import AffineFeedback

    d = p.decrease
    return (
        as_polynomial_function(p.V) is not None
        and all(isinstance(s, (PolynomialSystem, LinearSystem)) for s in p.systems)
        and (p.controller is None or isinstance(p.controller, (AffineFeedback, PolynomialFeedback)))
        and not callable(d.gain)
        and d.form == "sum"
        and solver_available()
    )


class _Problem:
    """The polynomials of a certificate problem in the variables :math:`\\xi = (z, v, w)`."""

    def __init__(self, p):
        n, q = p.n, p.n_free
        self.p, self.n = p, n
        self.N = N = n + q + sum(s.n_w for s in p.systems)
        xi = polynomial_variables(N)
        z, v = xi[:n], xi[n : n + q]
        self.z, self.v = z, v
        i = p._answering()
        self.u = None if i is None or not p.answer_set.dim else self._answer(z, v)
        lo, hi = [p.domain_box.lo], [p.domain_box.hi]
        self.sides = set_sides(p.domain, z)
        self.rows = _affine_rows(p.domain, z)
        if q:
            self.sides += set_sides(p.free_set, v)
            self.rows += _affine_rows(p.free_set, v)
            hull = p.free_set if isinstance(p.free_set, Box) else p.free_set.box_hull()
            lo.append(hull.lo)
            hi.append(hull.hi)
        self.next, x_at, w_at = [], 0, n + q
        for j, s in enumerate(p.systems):
            if isinstance(s, LinearSystem):
                s = PolynomialSystem.from_linear(s)
            x, w = z[x_at : x_at + s.n_x], xi[w_at : w_at + s.n_w]
            u = (self.u or []) if j == i else v
            inner = [*x, *u, *w]
            self.next += [f.compose(inner) for f in s.maps]
            if s.n_w:
                support = None if s.disturbance is None else s.disturbance.support
                if support is None:
                    raise TypeError("the disturbance needs a set that contains it")
                self.sides += set_sides(support, w)
                self.rows += _affine_rows(support, w)
                hull = support.box_hull() if not isinstance(support, Box) else support
                lo.append(hull.lo)
                hi.append(hull.hi)
            self.sides += [g.compose(inner) for g in s.limits]
            x_at += s.n_x
            w_at += s.n_w
        self.box = (np.concatenate(lo), np.concatenate(hi))
        V = as_polynomial_function(p.V)
        self.V = V
        self.V_here = V.compose(z)
        self.V_next = V.compose(self.next)
        if math.isfinite(p.decrease.level):
            self.sides.insert(0, float(p.decrease.level) - self.V_here)

    def sides_for(self, poly) -> list:
        """The sides without those of disturbances that ``poly`` does not contain."""
        first = self.N - sum(s.n_w for s in self.p.systems)

        def disturbances(q):
            return {i for e in q.terms for i in range(first, self.N) if e[i]}

        own = disturbances(poly)
        return [g for g in self.sides if disturbances(g) <= own]

    def _answer(self, z, v) -> list:
        F = self.p.controller
        if isinstance(F, PolynomialFeedback):
            if len(F.maps) != self.p.answer_set.dim or F.maps[0].n != self.n:
                raise ValueError("the controller needs one polynomial in the state per input")
            return [k.compose(z) for k in F.maps]
        L = F.L if F.L.shape[1] else np.zeros((len(F.K), len(v)))
        return [_row(np.r_[a, b], [*z, *v]) + float(c) for a, b, c in zip(F.K, L, F.k0)]

    def decrease(self) -> Polynomial:
        """Right side less left side of the inequality."""
        d, p = self.p.decrease, self.p
        out = self.V_here * d.kappa + d.c - self.V_next
        if d.gain and self.v and p.nu:
            # |v|^2 / (q nu) summed over the inputs is at most the largest |v_i|
            share = Fraction(d.gain) / Fraction(p.nu) / len(self.v)
            out = out + sum((a * a for a in self.v), as_polynomial(0, self.N)) * share
        return out


def _affine_bound(poly: Polynomial, sides) -> float:
    """A proven lower bound of a polynomial of degree 0 or 1 where all ``sides`` of degree 1 are
    :math:`\\ge 0`, by one linear program; ``-inf`` for other polynomials, or when none is found.
    A sum of squares can't show an inequality of this kind that is tight on an unbounded set after
    rounding."""
    if poly.degree > 1:
        return -math.inf
    zero = (0,) * poly.n
    if poly.degree == 0:
        return round_down(poly.terms.get(zero, Fraction(0)))

    def row(q) -> tuple | None:
        """``(a, b)`` with ``q = a x + b``; None when a number is no float."""
        a, b = np.zeros(q.n), q.terms.get(zero, Fraction(0))
        for e, c in q.terms.items():
            if any(e):
                a[e.index(1)] = float(c)
                if Fraction(a[e.index(1)]) != c:
                    return None
        return a, b

    try:
        own = row(poly)
        given = [row(g) for g in sides if g.n == poly.n and g.degree == 1]
        given = [(-a, round_up(b)) for a, b in filter(None, given)]  # -a x <= b
        if own is None or not given:
            return -math.inf
        H, k = np.array([a for a, _ in given]), np.array([b for _, b in given])
        none = np.zeros((0, poly.n)), np.zeros(0)
        top = float(upper_bounds(-own[0][None], H, k, *none)[0])
    except (OverflowError, RuntimeError):
        return -math.inf
    return round_down(own[1] - Fraction(top)) if math.isfinite(top) else -math.inf


def _sos_rule(p, degree: int | None = None):
    """:func:`_conditions`; numbers that no float holds are a proof that fails."""
    from .certificates import CertificateNotProven

    try:
        return _conditions(p, degree)
    except OverflowError as e:
        raise CertificateNotProven(f"not proven: a number is too large ({e})") from e


def _conditions(p, degree: int | None):
    """The conditions one after the other. ``degree``: the largest total degree of the terms in the
    sums of squares; default the smallest that is possible, then two more if that stays small."""
    from .certificates import (
        RuleResult,
        _by_condition,
        _decrease_size,
        _hull,
        _row_sizes,
        _rows_of,
    )

    q = _Problem(p)
    size = _decrease_size(p)
    names, slacks, sizes = ["decrease"], [], [size]

    def bound(poly, sides, box, room, rows=()) -> float:
        """``rows``: affine sides that hold in the variables of ``poly``. The rows of the state set
        speak about the state now, so they must not be given for a question about the next one."""
        low = _affine_bound(poly, [*rows, *sides])
        if low >= 0:
            return low
        room = 0.5 * p.tol * float(room)
        tol = room if math.isfinite(room) else 0.0  # an infinite allowance proves nothing
        try:
            found = lower_bound(poly, sides, box=box, degree=degree, tol=tol)
        except OverflowError:  # a number that no float holds: the solver can't be asked
            found = None
        return low if found is None else max(low, round_down(found.bound))

    slacks.append(bound(q.decrease(), q.sides_for(q.decrease()), q.box, size[0], q.rows))
    H, k = _rows_of(p.domain)
    if len(k):
        room = _row_sizes(H, k, p.domain_box)
        # the next state has V at most this large (where the first condition holds)
        d = p.decrease
        inner = None
        if math.isfinite(d.level) and not _by_condition(names, slacks, size, p.tol)[1]:
            most = Fraction(d.kappa) * Fraction(d.level) + Fraction(p.numbers.c)
            inner = most + Fraction(max(0.0, -slacks[0])) - q.V
        z = polynomial_variables(q.n)
        for h, b, r in zip(H, k, room):
            out = float(b) - _row(h, q.next)
            s = _affine_bound(out, [*q.rows, *q.sides_for(out)])  # one linear program first
            if not s >= 0 and inner is not None:
                s = max(
                    s, bound(float(b) - _row(h, z), [inner], (p.domain_box.lo, p.domain_box.hi), r)
                )
            if not s >= 0:
                s = max(s, bound(out, q.sides_for(out), q.box, r, q.rows))
            slacks.append(s)
        names += ["stays"] * len(k)
        sizes.append(room)
    if q.u is not None:
        G, h = _rows_of(as_polytope(p.answer_set))
        if len(h):
            room = _row_sizes(G, h, _hull(p.answer_set))
            for a, b, r in zip(G, h, room):
                out = float(b) - _row(a, q.u)
                slacks.append(bound(out, q.sides_for(out), q.box, r, q.rows))
            names += ["input"] * len(h)
            sizes.append(room)
    least, failed = _by_condition(names, slacks, np.concatenate(sizes), p.tol)
    note = "sums of squares, proven in exact arithmetic on the stored numbers"
    return RuleResult(least, False, note, failed)


def bounds_on_set(V, S) -> tuple:
    """Proven ``(low, high)`` of a polynomial :math:`V` on the set ``S`` itself, by sums of squares;
    infinite where none is found."""
    poly = as_polynomial_function(V)
    if not solver_available():
        return -math.inf, math.inf
    sides, hull = set_sides(S, polynomial_variables(poly.n)), outward(S).box_hull()
    flat = [g for g in sides if g.degree == 1]
    if len(flat) <= 10:  # products of two rows bound what no single row does, |x| + |y| <= 1 say
        sides += [a * b for a, b in itertools.combinations(flat, 2)]
    out = []
    for q in (poly, -poly):
        try:
            found = lower_bound(q, sides, box=(hull.lo, hull.hi), enough=-math.inf)
        except OverflowError:
            found = None
        low = _affine_bound(q, sides)
        out.append(low if found is None else max(low, round_down(found.bound)))
    return out[0], -out[1]


def largest_on_level(V, level: float, rows, domain, box) -> np.ndarray:
    """Per row ``h`` a proven bound of :math:`h z` over the states of ``domain`` with
    :math:`V(z) \\le` ``level`` (inf: none was found; the bound over the whole state set is used
    when it is smaller)."""
    rows = np.atleast_2d(np.asarray(rows, float))
    P = as_polytope(domain)
    out = upper_bounds(rows, P.H, P.k, P.H_eq, P.k_eq)
    if not solver_available() or not math.isfinite(level):
        return out
    z = polynomial_variables(rows.shape[1])
    sides = [float(level) - as_polynomial_function(V), *set_sides(domain, z)]
    for i, h in enumerate(rows):
        try:
            found = lower_bound(-_row(h, z), sides, box=(box.lo, box.hi), enough=-math.inf)
        except OverflowError:
            found = None
        if found is not None:
            out[i] = min(out[i], -round_down(found.bound))
    return out
