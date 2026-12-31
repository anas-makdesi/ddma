"""The rule ``"matrix"`` of :func:`~ddma.core.check_certificate`: linear systems with a quadratic
function, by one matrix inequality in exact arithmetic (R-0307).

For :math:`x^+ = A x` and :math:`V(x) = x^\\top P x` the inequality :math:`V^+ \\le \\kappa V` holds
at every state exactly if :math:`\\kappa P - A^\\top P A` has no negative eigenvalue: one matrix for
the whole space, in any dimension. A disturbance, a level, inputs and a bounded state set enter
through multipliers (the *S-procedure*). Write :math:`\\xi = (1, z, v, w)` for the state, the free
input and the disturbance. Every set gives functions :math:`\\xi^\\top S_j \\xi \\ge 0` on the
set, for example :math:`(w - a)(b - w) \\ge 0` for :math:`w \\in [a, b]`. If numbers
:math:`\\mu_j \\ge 0` make

.. math:: \\big(\\text{right side}\\big) - V(z^+) - \\sum_j \\mu_j\\, \\xi^\\top S_j \\xi - s

a quadratic form in :math:`\\xi` without a negative eigenvalue, the inequality holds with the slack
:math:`s` [elementary].

**What is trusted.** The multipliers come from a formula or, when that is not enough, from a
semidefinite solver (CVXPY, optional: ``pip install ddma[sdp]``). They are only proposals. The
matrix is formed from the stored numbers in whole-number arithmetic and the largest :math:`s` is
computed by elimination without rounding (``ddma.core.geometry._exact_matrices``). A wrong
proposal can make the proof fail, never make it wrong.

The conditions "stays" and "input" are bounds of linear functions on the ellipsoid
:math:`\\{V \\le \\ell\\}` and on the state set, exact up to the last digit."""

from __future__ import annotations

import math
import warnings
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..geometry._exact_matrices import Dyadic, combine, quadratic_forms, schur_value, sqrt_up
from ..geometry._lp_bounds import upper_bounds
from ..geometry._outward import outward
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polytope import as_polytope
from ..geometry.sets import Box
from ..system.stochastic_ct import Quadratic

__all__ = ["largest_on_ellipsoid", "largest_quadratic", "largest_quadratic_at"]

#: matrices with more rows than this are proven with a little room first (seconds, not minutes)
LARGE = 40


def _down(q: Fraction) -> float:
    """The largest float at most ``q``."""
    try:
        f = float(q)
    except OverflowError:
        return -math.inf if q < 0 else np.finfo(float).max
    return f if Fraction(f) <= q else math.nextafter(f, -math.inf)


# ------------------------------------------------------------------- linear functions on sets


def _box_top(S: Box, a: list) -> Fraction | None:
    out = Fraction(0)
    for v, lo, hi in zip(a, S.lo, S.hi):
        if v != 0:
            end = float(hi if v > 0 else lo)
            if not math.isfinite(end):
                return None
            out += v * Fraction(end)
    return out


def _top(S, a: Dyadic) -> list:
    """Per row of ``a`` a fraction at least the largest :math:`a^\\top x` on the set ``S`` (None:
    no bound)."""
    if a.shape[1] == 0:
        return [Fraction(0)] * a.shape[0]
    if isinstance(S, Box):
        return [_box_top(S, a.row(i)) for i in range(a.shape[0])]
    if isinstance(S, Ellipsoid):
        return S._support(a)
    S = outward(S)
    try:
        P = as_polytope(S)
    except TypeError:
        return _top(S.box_hull(), a)
    D = a.floats()
    top = upper_bounds(D, P.H, P.k, P.H_eq, P.k_eq)
    left = a - Dyadic.of(D)  # what the floats of the direction leave out
    more = [Fraction(0)] * len(D) if not np.any(left.ints != 0) else _top(P.box_hull(), left)
    return [None if not math.isfinite(t) or m is None else Fraction(float(t)) + m
            for t, m in zip(top, more)]  # fmt: skip


@lru_cache(maxsize=32)
def _forms_cached(P: bytes, R: bytes, k: int) -> tuple:
    R = np.frombuffer(R, float).reshape(k, -1)
    n = R.shape[1]
    return tuple(quadratic_forms(Dyadic.of(np.frombuffer(P, float).reshape(n, n)), Dyadic.of(R)))


@lru_cache(maxsize=32)
def _domain_cached(R: bytes, H: bytes, k: bytes, H_eq: bytes, k_eq: bytes, n: int) -> tuple:
    a = [np.frombuffer(x, float) for x in (R, H, k, H_eq, k_eq)]
    return tuple(upper_bounds(a[0].reshape(-1, n), a[1].reshape(-1, n), a[2],
                              a[3].reshape(-1, n), a[4]))  # fmt: skip


def largest_on_ellipsoid(V: Quadratic, level: float, rows, domain=None) -> np.ndarray:
    """Per row ``h`` a proven bound of :math:`h z` over the ellipsoid
    :math:`\\{z : z^\\top P z \\le \\ell\\}` and, when given, over the polytope ``domain``: the
    smaller of the two bounds, rounded upwards (:math:`-\\infty` for a negative level when :math:`P`
    has no negative eigenvalue: no such :math:`z`). :math:`\\sqrt{\\ell\\, h P^{-1} h^\\top}` is the
    largest value on the ellipsoid [elementary: Cauchy-Schwarz]; for a
    :math:`P` with zero eigenvalues :math:`P^+` takes its place, where there is a bound."""
    from ..geometry._lp_bounds import _up

    rows = np.atleast_2d(np.asarray(rows, float)) + 0.0
    if level < 0 and V.is_semidefinite:
        return np.full(len(rows), -np.inf)
    out = np.full(len(rows), np.inf)
    try:
        if level < 0:
            raise ValueError("no bound from a function with negative values")
        q = _forms_cached(V.M.tobytes(), rows.tobytes(), len(rows))
        out = np.array([math.inf if a is None else _up(sqrt_up(Fraction(float(level)) * a))
                        for a in q])  # fmt: skip
    except ValueError:
        pass  # a negative eigenvalue: the level set has no bound
    if domain is not None and domain.n_rows:
        keep = np.isfinite(domain.k)
        parts = (domain.H[keep], domain.k[keep], domain.H_eq, domain.k_eq)
        out = np.minimum(out, _domain_cached(rows.tobytes(), *(p.tobytes() for p in parts), V.dim))
    return out


def largest_quadratic_at(V: Quadratic, x) -> float:
    """:math:`x^\\top P x` at one point, rounded upwards."""
    from ..geometry._lp_bounds import _up

    y = Dyadic.of(np.asarray(x, float)[None])
    return _up((y @ Dyadic.of(V.M) @ y.T).row(0)[0])


def _interval_top(V: Quadratic, S: Box) -> float:
    """Interval arithmetic on a bounded box, with room for the rounding of a few n operations."""
    with np.errstate(over="ignore", invalid="ignore"):
        top = float(V.bounds(S.lo[None], S.hi[None])[1][0])
        r = np.maximum(np.abs(S.lo), np.abs(S.hi))
        lost = 5e-324 * (4 * (V.dim + 4) ** 2 * (1 + float(r.sum())))  # products that underflow
        top += 1e-15 * (V.dim + 4) * float(r @ np.abs(V.M) @ r) + lost
    return math.inf if math.isnan(top) else math.nextafter(top, math.inf)


def largest_quadratic(V: Quadratic, S) -> float | None:
    """A bound on :math:`z^\\top P z` over the set ``S``, rounded upwards (None: no bound).

    For a :math:`P` without negative eigenvalues: exact, at a corner, for a box with at most 10
    sides of positive length; else by :math:`P \\preceq t S` for the ellipsoid ``S`` (centre 0)
    or one around the box, or by interval
    arithmetic [elementary]. For other :math:`P`: interval arithmetic on a box."""
    from ..geometry._lp_bounds import _up

    P = Dyadic.of(V.M)
    if not V.is_semidefinite:
        if not isinstance(S, Box) or not np.all(np.isfinite(np.r_[S.lo, S.hi])):
            return None
        return _interval_top(V, S)
    if isinstance(S, Ellipsoid):
        if np.any(S.center):
            return None
        return _scaled_bound(V.M, P, S.shape, 1.0)
    if not isinstance(S, Box) or not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
        return None
    free = np.flatnonzero(S.hi > S.lo)
    if len(free) <= 10:
        X = np.tile(S.lo, (2 ** len(free), 1))
        for bit, j in enumerate(free):
            X[(np.arange(len(X)) >> bit) & 1 == 1, j] = S.hi[j]
        with np.errstate(over="ignore", invalid="ignore"):
            v = V(X)
        if not np.all(np.isfinite(v)):
            return math.inf
        # corners that can be the largest, up to the rounding of the products
        size = np.sum((np.abs(X) @ np.abs(V.M)) * np.abs(X), axis=1)
        near = X[v + 1e-14 * V.dim * size >= np.max(v - 1e-14 * V.dim * size)]
        used = np.abs(np.concatenate([S.lo, S.hi, V.M.ravel()]))
        used = used[used > 0]
        if np.any((used < 1e-60) | (used > 1e60)):  # products can underflow: no choice by floats
            near = X
        out = None
        for x in near:
            y = Dyadic.of(x[None])
            q = (y @ P @ y.T).row(0)[0]
            out = q if out is None else max(out, q)
        return _up(out)
    r = np.maximum(np.abs(S.lo), np.abs(S.hi))
    if not np.all((r > 1e-100) & (r < 1e100)):  # else the squares leave the range of floats
        return _interval_top(V, S)
    top = _scaled_bound(V.M, P, np.diag(1.0 / r**2 / len(r)), 1.0 + 1e-12)
    return _interval_top(V, S) if top is None else min(top, _interval_top(V, S))


def _scaled_bound(M, P: Dyadic, shape, room: float) -> float | None:
    """The smallest found ``t`` with ``M <= t shape``, proven; ``room`` for a rounded ``shape``."""
    from ..geometry._exact_matrices import is_psd

    L = np.linalg.inv(np.linalg.cholesky(shape))
    t = float(np.linalg.eigvalsh(L @ M @ L.T)[-1])
    S = Dyadic.of(shape)
    for more in (0.0, 1e-15, 1e-13, 1e-10, 1e-7):
        a = t * (1 + more)
        if is_psd(combine([(Fraction(a), S), (Fraction(-1), P)])[0]):
            return a * room
    return None


# --------------------------------------------------------------------------- the maps of a step


class _Step:
    """The next state :math:`z^+ = M \\xi` and the answer :math:`u = F \\xi` of a linear problem as
    exact matrices, :math:`\\xi = (1, z, v, w)`."""

    def __init__(self, p):
        self.p, self._sets = p, None
        n, q = p.n, p.n_free
        n_w = sum(s.n_w for s in p.systems)
        self.n, self.q, self.N = n, q, 1 + n + q + n_w
        i = p._answering()
        m = 0 if i is None else p.answer_set.dim
        one = Dyadic.of
        if m:
            F = p.controller
            self.F = one(np.hstack([F.k0[:, None], F.K])).place(m, self.N, (0, 0))
            if F.L.shape[1]:
                self.F = self.F + one(F.L).place(m, self.N, (0, 1 + n))
        else:
            self.F = None
        rows, x, w = None, 0, 1 + n + q
        for j, s in enumerate(p.systems):
            k = s.n_x
            M = one(s.c[:, None]).place(k, self.N, (0, 0)) + one(s.A).place(k, self.N, (0, 1 + x))
            if s.n_w:
                M = M + one(s.E).place(k, self.N, (0, w))
            if s.n_u:
                B = one(s.B)
                M = M + (B @ self.F if j == i else B.place(k, self.N, (0, 1 + n)))
            M = M.place(n, self.N, (x, 0))
            rows = M if rows is None else rows + M
            x += k
            w += s.n_w
        self.M = rows

    def sets(self) -> list:
        """The sets of the free input and of the disturbances, with their first column."""
        if self._sets is not None:
            return self._sets
        p, out, at = self.p, [], 1 + self.n
        if self.q:
            out.append((outward(p.free_set), at))
            at += self.q
        for s in p.systems:
            if s.n_w:
                support = None if s.disturbance is None else s.disturbance.support
                if support is None:
                    raise TypeError("the disturbance needs a set that contains it")
                out.append((outward(support), at))
                at += s.n_w
        self._sets = out
        return out


# ------------------------------------------------------------------------------- multipliers


class _Terms:
    """The matrices :math:`S_j` of the sets, and the matrix of the inequality."""

    def __init__(self, step: _Step):
        p, N, n = step.p, step.N, step.n
        d = p.decrease
        self.p, self.step, self.N, self.n = p, step, N, n
        P = Dyadic.of(p.V.M)
        self.one = Dyadic.of([[1.0]]).place(N, N, (0, 0))
        self.V = P.place(N, N, (1, 1))
        self.M = _without_fixed(step)
        self.next = self.M.T @ P @ self.M
        self.sides = []  # (kind, matrix, data for the formula)
        if math.isfinite(d.level):
            level = Dyadic.of([[d.level]]).place(N, N, (0, 0))
            self.sides.append(("level", level - self.V, None))
        for S, at in step.sets():
            if isinstance(S, Ellipsoid):
                k = S.dim
                G = (-Dyadic.of(S.center[:, None])).place(k, N, (0, 0))
                G = G + Dyadic.of(np.eye(k)).place(k, N, (0, at))
                form = self.one - G.T @ Dyadic.of(S.shape) @ G
                self.sides.append(("ball", form, (at, S)))
                continue
            box = S if isinstance(S, Box) else S.box_hull()
            self._slabs("box", np.eye(box.dim), box.lo, box.hi, at)
            self._rows(S, at)
        self.n_outer = len(self.sides)
        hull = p.domain_box
        self._slabs("state", np.eye(n), hull.lo, hull.hi, 1)
        for s, at in zip(p.systems, np.cumsum([1] + [s.n_x for s in p.systems])):
            self._rows(s.state_space, int(at))
        self.gains = []
        if step.q and d.gain:
            for i in range(step.q):
                a = _zero_matrix(N)
                a.ints[1 + n + i, 1 + n + i] = 1
                self.gains.append(a)
        self.unit = Fraction(0) if not self.gains or p.nu == 0 else (
            Fraction(float(d.gain)) / Fraction(p.nu)
        )  # fmt: skip

    def _slabs(self, kind, H, lo, hi, at):
        """:math:`(h z - a)(b - h z)` per row ``h`` with two finite bounds."""
        for h, a, b in zip(H, lo, hi):
            if math.isfinite(a) and math.isfinite(b):
                row = Dyadic.of(h[None]).place(1, self.N, (0, at))
                end = [Dyadic.of([[v]]).place(1, self.N, (0, 0)) for v in (float(a), float(b))]
                form = ((row - end[0]).T @ (end[1] - row)).half_sum()
                j = int(np.argmax(np.abs(h))) if kind == "box" else 0
                self.sides.append((kind, form, (at + j, float(a), float(b))))

    def _rows(self, S, at):
        """The rows of a polytope that is no box, each with the opposite bound."""
        if isinstance(S, (Box, Ellipsoid)):
            return
        try:
            P = as_polytope(S)
        except TypeError:
            return
        keep = np.isfinite(P.k) & (np.count_nonzero(P.H, axis=1) > 1)
        if keep.any():
            low = -upper_bounds(-P.H[keep], P.H, P.k, P.H_eq, P.k_eq)
            self._slabs("row", P.H[keep], low, P.k[keep], at)

    def slack(self, mu, theta=None, share=(), quick=False) -> Fraction | None:
        """The exact slack for multipliers ``mu`` (one per side), the weight ``theta`` of
        :math:`\\kappa V` in the form with a maximum, and the shares of the input gain."""
        d = self.p.decrease
        share = [Fraction(m) for m in share] or [Fraction(0)] * len(self.gains)
        if d.form == "sum":
            first = last = Fraction(1)
            if sum(share, Fraction(0)) > 1:
                total = sum(share, Fraction(0))
                share = [m / total for m in share]
        else:
            first = min(max(Fraction(theta), Fraction(0)), Fraction(1))
            total = sum(share, Fraction(0))
            if first + total > 1:
                share = [m * (1 - first) / total for m in share]
            last = 1 - first - sum(share, Fraction(0))
        terms = [(first * Fraction(d.kappa), self.V), (last * Fraction(d.c), self.one),
                 (Fraction(-1), self.next)]  # fmt: skip
        terms += [(m * self.unit, G) for m, G in zip(share, self.gains)]
        terms += [(-Fraction(m), S) for m, (_, S, _) in zip(mu, self.sides) if m > 0]
        return schur_value(*combine(terms), quick)


def _without_fixed(step: _Step) -> Dyadic:
    """The map of the step with the outer variables that have one value only put into its first
    column (no multiplier can do that exactly)."""
    M = Dyadic(step.M.ints.copy(), step.M.e)
    for S, at in step.sets():
        if isinstance(S, Ellipsoid):
            continue
        box = S if isinstance(S, Box) else S.box_hull()
        for j in np.flatnonzero(box.lo == box.hi):
            col = Dyadic(M.ints[:, [at + j]], M.e)
            M.ints[:, at + j] = 0
            M = M + (col @ Dyadic.of([[box.lo[j]]])).place(*M.shape, (0, 0))
    return M


def _zero_matrix(N: int) -> Dyadic:
    out = np.empty((N, N), dtype=object)
    out.fill(0)
    return Dyadic(out, 0)


def _range(P) -> tuple:
    """``(L, Li)`` with :math:`P = L^\\top L` and :math:`L L_i = I` on the range of ``P``; None when
    ``P`` has a negative eigenvalue (in floats)."""
    d = np.sqrt(np.maximum(np.diag(P), 0.0))  # the units of the states do not matter
    d[d <= 1e-150] = 1.0
    w, U = np.linalg.eigh(P / d / d[:, None])
    top = max(float(w[-1]), 0.0)
    if w[0] < -1e-10 * top or top == 0:
        return None
    keep = w > 1e-12 * top
    r = np.sqrt(w[keep])
    return (U[:, keep] * r).T * d, U[:, keep] / r / d[:, None]


def _least_diagonal(Z, at, rounds: int = 300) -> np.ndarray:
    """One number :math:`m_j` per block of columns of ``Z`` (block ``j``: ``at[j]:at[j+1]``) with
    :math:`Z^\\top Z \\preceq \\operatorname{diag}(m_j I)` and a small sum.

    The start is the sum of the norms along a row of blocks. For the least sum, :math:`V_j`
    of Frobenius length 1 make :math:`\\|\\sum_j Z_j V_j^\\top\\|` large, all replaced
    in each round by their best answer; at a fixed point :math:`m_j` is the length of the answer.
    What is missing at the end is added as a common factor [elementary: duality]."""
    blocks = [slice(a, b) for a, b in zip(at[:-1], at[1:])]
    X = Z.T @ Z
    if len(blocks) == len(X):
        size = np.abs(X)
    else:
        size = np.array([[np.linalg.norm(X[a, b], 2) for b in blocks] for a in blocks])
    rows = size.sum(axis=1)
    live = rows > 1e-14 * rows.max(initial=0.0)
    if (
        len(blocks) < 2
        or not rows.max() < 1e100
        or not live.any()
        or np.count_nonzero(size) == np.count_nonzero(rows)
    ):
        return rows
    first, width = np.asarray(at[:-1]), np.diff(at)
    V, before = Z, 0.0
    m = np.sqrt(np.add.reduceat(np.sum(V**2, axis=0), first))
    for _ in range(rounds):
        V = V / np.repeat(np.maximum(m, 1e-300), width) @ X
        m = np.sqrt(np.add.reduceat(np.sum(V**2, axis=0), first))
        if m.sum() <= before * (1 + 1e-13):
            break
        before = m.sum()
    m = np.where(live, np.maximum(m, 1e-12 * m.max()), rows)
    r = 1 / np.sqrt(np.repeat(np.where(live, m, 1.0), np.diff(at)))
    keep = np.repeat(live, np.diff(at))
    m = m * max(np.linalg.eigvalsh((X * r[:, None] * r)[np.ix_(keep, keep)])[-1], 1e-300)
    return m if m.sum() < rows.sum() else rows


def _by_formula(t: _Terms):
    """Multipliers without a solver, as ``(mu, theta, share)`` in floats, or None.

    Completing the square: with :math:`K = k P - A^\\top P A \\succ 0` the cross terms of the outer
    variables :math:`p` (offset, inputs, disturbance, each scaled to length 1) cost
    :math:`p^\\top X p` with :math:`X = G^\\top P G + G^\\top P A K^{-1} A^\\top P G`, and
    :math:`X \\preceq \\operatorname{diag}(\\mu)` with a small sum (:func:`_least_diagonal`)."""
    p, step, n = t.p, t.step, t.n
    d = p.decrease
    root = _range(p.V.M)
    if root is None:
        return None
    L, Li = root
    M = t.M.floats()
    F = L @ M[:, 1 : 1 + n]
    if np.linalg.norm(F - F @ Li @ L) > 1e-9 * max(np.linalg.norm(F), 1e-300):
        return None  # V+ grows in a direction that V does not see
    F = F @ Li
    blocks, offset, fixed = [], M[:, 0].copy(), 0
    for j, (kind, _, data) in enumerate(t.sides[: t.n_outer]):
        if kind == "ball":
            at, S = data
            cols = slice(at, at + S.dim)
            offset += M[:, cols] @ S.center
            blocks.append((j, M[:, cols] @ np.linalg.inv(np.linalg.cholesky(S.shape)).T, 1.0, None))
        elif kind == "box":
            at, a, b = data
            r = 0.5 * (b - a)
            offset += M[:, at] * 0.5 * (a + b)
            if r > 0:
                blocks.append((j, M[:, [at]] * r, r, at if a == -b else None))
            else:
                fixed += 1  # already in the first column (_without_fixed)
    known = sum(b[1].shape[1] for b in blocks) + fixed
    if known < t.N - 1 - n:
        return None  # an outer variable without two bounds
    has_offset = bool(np.any(offset))
    parts = ([L @ offset[:, None]] if has_offset else []) + [L @ b[1] for b in blocks]
    G = np.hstack(parts) if parts else np.zeros((len(L), 0))
    at = np.cumsum([0] + [b.shape[1] for b in parts])
    w, U = np.linalg.eigh(F.T @ F)
    grow = max(float(w[-1]), 0.0)
    C = U.T @ (F.T @ G)

    def costs(k, rounds=20):
        Z = np.vstack([G, C / np.sqrt(np.maximum(k - w, 1e-300))[:, None]])
        return _least_diagonal(Z, at, rounds)

    gain = float(d.gain)
    sym = {j: b[3] - 1 - n for j, b in enumerate(blocks) if b[3] and b[3] - 1 - n < step.q}

    def split(k, rounds=20):
        """Costs per block after the input gain has paid its part, and the shares."""
        c = costs(k, rounds)[int(has_offset) :] if parts else np.zeros(0)
        share = np.zeros(step.q)
        if gain and d.form == "sum" and p.nu > 0:
            left = 1.0
            for j in sorted(sym, key=lambda j: -blocks[j][2]):
                worth = gain * blocks[j][2] ** 2 / p.nu  # what a share of 1 pays
                m = min(left, c[j] / worth) if worth > 0 else 0.0
                share[sym[j]] = m
                c[j] = max(c[j] - m * worth, 0.0)
                left -= m
        return c, share

    def total(k):
        return float(np.sum(split(k)[0])) + (float(costs(k)[0]) if has_offset else 0.0)

    kappa = float(d.kappa)
    if d.form == "max":
        if kappa == 0:
            lo, hi, price = 0.0, 0.0, 0.0
        else:
            lo, hi, price = 0.0, kappa, float(d.c) / kappa
    elif math.isfinite(d.level):
        price = float(d.level)
        lo = kappa
        hi = max(kappa + max(float(d.c), 0.0) / price, grow) if price > 0 else 1e6 * (1 + grow)
    else:
        lo, hi, price = kappa, kappa, 0.0
    outer = any(np.any(b) for b in parts)
    if grow > hi * (1 + 1e-12):
        return None
    if lo >= grow and not outer:
        k = lo if d.form == "sum" else max(lo, grow)
    elif not outer:
        k = grow
    elif hi == lo:
        k = lo
    else:
        # one search in k: what the level (or the constant) pays against the costs
        a = max(lo, grow)
        ks = a + (hi - a) * np.r_[0.0 if a > grow else 1e-9, np.geomspace(1e-9, 1, 60)]
        value = [total(k) + price * k for k in ks]
        i = int(np.argmin(value))
        a, b = ks[max(i - 1, 0)], ks[min(i + 1, len(ks) - 1)]
        for _ in range(60):
            c, e = a + 0.382 * (b - a), a + 0.618 * (b - a)
            if total(c) + price * c <= total(e) + price * e:
                b = e
            else:
                a = c
        k = 0.5 * (a + b)
        if value[i] < total(k) + price * k:
            k = ks[i]
    if outer and k <= grow:
        return None
    mu = np.zeros(len(t.sides))
    c, share = split(k, 300)
    for (j, _, r, _), m in zip(blocks, c):
        mu[j] = m / r**2
    theta = None
    if d.form == "max":
        theta = k / kappa if kappa else 0.0
    elif math.isfinite(d.level):
        mu[0] = k - kappa
    return mu, theta, share


def _by_solver(t: _Terms):
    """Multipliers of the largest slack from a semidefinite program in scaled coordinates, or
    None."""
    import cvxpy as cp

    p, n, N = t.p, t.n, t.N
    d = p.decrease
    size = math.sqrt(abs(d.level)) if math.isfinite(d.level) and d.level != 0 else 1.0
    w, U = np.linalg.eigh(p.V.M)
    T = np.eye(N)
    big = max(abs(w[0]), abs(w[-1]), 1e-300)
    T[1 : 1 + n, 1 : 1 + n] = U * (size / np.sqrt(np.maximum(np.abs(w), 1e-9 * big)))
    for kind, _, data in t.sides[: t.n_outer]:
        if kind == "ball":
            at, S = data
            cols = slice(at, at + S.dim)
            T[cols, cols] = np.linalg.inv(np.linalg.cholesky(S.shape)).T
            T[cols, 0] = S.center
        elif kind == "box":
            at, a, b = data
            T[at, at] = 0.5 * (b - a) or 1.0
            T[at, 0] = 0.5 * (a + b)

    def form(X):
        with np.errstate(over="ignore", invalid="ignore"):  # only a proposal
            return T.T @ X.floats() @ T

    sides = [form(S) for _, S, _ in t.sides]
    unit = np.array([max(np.abs(S).max(), 1e-300) for S in sides])
    mu = cp.Variable(len(sides), nonneg=True) if sides else None
    share = cp.Variable(len(t.gains), nonneg=True) if t.gains else None
    one, V, nxt = form(t.one), form(t.V), form(t.next)
    top = max(np.abs(nxt).max(), d.kappa * np.abs(V).max(), abs(d.c), 1e-300)
    s = cp.Variable()
    cons, theta = [], None
    if d.form == "sum":
        X = d.kappa * V + d.c * one
        if share is not None:
            cons.append(cp.sum(share) <= 1)
    else:
        theta = cp.Variable(nonneg=True)
        rest = 1 - theta - (cp.sum(share) if share is not None else 0)
        X = theta * d.kappa * V + rest * d.c * one
        cons.append(rest >= 0)
    X = X - nxt
    for i, G in enumerate(t.gains):
        X = X + share[i] * float(t.unit) * form(G)
    for i, S in enumerate(sides):
        X = X - mu[i] * (top / unit[i]) * S
    X = X / top - s * one
    cons.append(0.5 * (X + X.T) >> 0)
    program = cp.Problem(cp.Maximize(s), cons)
    for solver in ("CLARABEL", "SCS"):
        if solver not in cp.installed_solvers():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # an inaccurate answer is a proposal like others
                program.solve(solver=solver)
        except Exception:  # noqa: BLE001 - a solver that fails proposes nothing
            continue
        if s.value is not None and program.status in ("optimal", "optimal_inaccurate"):
            m = np.zeros(0) if mu is None else np.maximum(mu.value, 0.0)
            m = np.where(m > 1e-7 * max(m.max(initial=0.0), 1e-300), m, 0.0) * top / unit
            g = np.zeros(0) if share is None else np.maximum(share.value, 0.0)
            return m, None if theta is None else float(theta.value), g
        if program.status in ("infeasible", "infeasible_inaccurate"):
            return None  # another solver would look for the same thing in vain
    return None


def _nice(x, digits: int) -> Fraction:
    """A fraction with few digits near ``x`` (relative)."""
    x = float(x)
    if x == 0:
        return Fraction(0)
    unit = Fraction(2) ** math.frexp(x)[1]
    return (Fraction(x) / unit).limit_denominator(digits) * unit


def _variants(found, large: bool):
    """Proposals near the one that was found, each with a flag for the fast proof only: the
    proposal, the same with fewer digits, then a little enlarged. In a ``large`` problem the
    enlarged ones come first, because the proof without any room takes long there."""
    mu, theta, share = found
    enlarged = [(np.asarray(mu) * (1 + more), theta, share, large)
                for more in (1e-12, 1e-9, 1e-7, 1e-5, 1e-3)]  # fmt: skip
    if large:
        yield from enlarged[1:]
    yield mu, theta, share, False
    if not large:
        for digits in (48, 1000, 10**6):
            yield ([_nice(m, digits) for m in mu],
                   None if theta is None else _nice(theta, digits),
                   [_nice(m, digits) for m in share], False)  # fmt: skip
        yield from enlarged


def _solver_there() -> bool:
    try:
        import cvxpy as cp
    except ImportError:
        return False
    return bool({"CLARABEL", "SCS"} & set(cp.installed_solvers()))


def _decrease_slack(t: _Terms, multipliers: str) -> tuple:
    """The best exact slack that was found (None: none), and where its multipliers come from."""
    best, how = None, ""
    ways = []
    if multipliers in ("auto", "formula"):
        ways.append(("a formula", _by_formula))
    if multipliers == "solver" or (multipliers == "auto" and _solver_there()):
        ways.append(("a semidefinite solver", _by_solver))
    for name, way in ways:
        found = way(t)
        if found is None:
            continue
        for variant in _variants(found, t.N > LARGE):
            if t.N > LARGE and not variant[-1] and best is not None:
                if best < -1e-8 * abs(t.p.decrease.c):
                    continue  # too far off for the slow proof without room to help
            s = t.slack(*variant)
            if s is not None and (best is None or s > best):
                best, how = s, name
            if best is not None and best >= 0:
                return best, how
    return best, how


# --------------------------------------------------------------------------------- the rule


def _matrix_applies(p) -> bool:
    from ..system.statespace import LinearSystem
    from .certificates import AffineFeedback

    return (
        isinstance(p.V, Quadratic)
        and all(isinstance(s, LinearSystem) for s in p.systems)
        and (p.controller is None or isinstance(p.controller, AffineFeedback))
        and not callable(p.decrease.gain)
    )


def _next_level(p) -> Fraction | None:
    """The largest right side of the inequality on the level set."""
    d = p.decrease
    if not math.isfinite(d.level):
        return None
    a = Fraction(d.kappa) * Fraction(d.level)
    c, g = Fraction(d.c), Fraction(float(d.gain)) * Fraction(p.nu) if d.gain else Fraction(0)
    if d.form == "sum":
        return a + c + g
    return max(a, c, g) if d.gain else max(a, c)


def _row_slacks(p, step: _Step, H, k, X: Dyadic, inner: bool) -> list:
    """Per row the exact slack of :math:`h X \\xi \\le k` over all :math:`\\xi`. ``inner``: the rows
    bound the next state, of which :math:`V(z^+)` is known to be small."""
    n, level = step.n, p.decrease.level
    R = Dyadic.of(H) @ X
    cols = lambda a, b: Dyadic(R.ints[:, a:b], R.e)  # noqa: E731
    outer = [_top(S, cols(at, at + S.dim)) for S, at in step.sets()]
    fixed = [Fraction(int(a), 1 << R.e) for a in R.ints[:, 0]]
    A = cols(1, 1 + n)

    def add(tops):
        out = []
        for i, a in enumerate(tops):
            others = [o[i] for o in outer]
            if a is None or None in others:
                out.append(None)
            else:
                out.append(Fraction(float(k[i])) - fixed[i] - a - sum(others, Fraction(0)))
        return out

    def better(a, b):
        return [y if x is None else x if y is None else max(x, y) for x, y in zip(a, b)]

    def done(slacks):
        return all(s is not None and s >= 0 for s in slacks)

    # over the state set, system by system
    parts, at = [], 1
    for s in p.systems:
        parts.append(_top(s.state_space, cols(at, at + s.n_x)))
        at += s.n_x
    best = add([None if None in r else sum(r, Fraction(0)) for r in zip(*parts)])
    if done(best) or not math.isfinite(level):
        return best
    P = Dyadic.of(p.V.M)
    try:
        if inner:
            q = quadratic_forms(P, Dyadic.of(H))
            top = _next_level(p)
            if top >= 0:
                best = better(best, [None if a is None else Fraction(float(b)) - sqrt_up(top * a)
                                     for a, b in zip(q, k)])  # fmt: skip
        if not done(best):
            q = quadratic_forms(P, A)
            best = better(best, add([None if a is None else sqrt_up(Fraction(level) * a)
                                     for a in q]))  # fmt: skip
        if p.is_pair and not done(best):
            for keep in _splits(p, P, A):
                best = better(best, add(_split_top(p, P, A, keep, Fraction(level))))
    except ValueError:
        pass  # V has negative values: its level sets have no bound
    return best


def _splits(p, P: Dyadic, A: Dyadic):
    """Per system of a pair a matrix ``Y`` with :math:`A - Y P` near 0 on the coordinates of the
    other system."""
    X, a, at = P.floats(), A.floats(), 0
    for s in p.systems:
        other = np.r_[0:at, at + s.n_x : p.n]
        at += s.n_x
        yield Dyadic.of(np.linalg.lstsq(X[:, other].T, a[:, other].T, rcond=1e-10)[0].T)


def _split_top(p, P: Dyadic, A: Dyadic, Y: Dyadic, level: Fraction) -> list:
    """Per row :math:`a z = y P z + (a - y P) z \\le \\sqrt{\\ell\\, y P y^\\top} + \\sup_D (a - y
    P) z` for any :math:`y`: a pair stays close together, and one of the two in its state set."""
    B = Y @ P
    left, size, at, parts = A - B, B @ Y.T, 0, []
    for s in p.systems:
        parts.append(_top(s.state_space, Dyadic(left.ints[:, at : at + s.n_x], left.e)))
        at += s.n_x
    return [None if None in r else sum(r, sqrt_up(level * size.row(i)[i]))
            for i, r in enumerate(zip(*parts))]  # fmt: skip


def _matrix_rule(p, multipliers: str = "auto"):
    """The three conditions; ``multipliers``: ``"formula"``, ``"solver"`` or ``"auto"`` (the
    formula, then the solver if that is not enough and CVXPY is installed)."""
    from .certificates import (
        CertificateNotProven,
        RuleResult,
        _by_condition,
        _decrease_size,
        _hull,
        _row_sizes,
        _rows_of,
    )

    if multipliers not in ("auto", "formula", "solver"):
        raise ValueError("multipliers must be 'auto', 'formula' or 'solver'")
    if p.decrease.level < 0 and p.V.is_semidefinite:
        raise CertificateNotProven("no state of the domain has V below the level")
    step = _Step(p)
    s, how = _decrease_slack(_Terms(step), multipliers)
    names, slacks, sizes = ["decrease"], [s], [_decrease_size(p)]
    H, k = _rows_of(p.domain)
    if len(k):
        slacks += _row_slacks(p, step, H, k, step.M, s is not None and s >= 0)
        names += ["stays"] * len(k)
        sizes.append(_row_sizes(H, k, p.domain_box))
    if step.F is not None:
        G, h = _rows_of(as_polytope(p.answer_set))
        if len(h):
            slacks += _row_slacks(p, step, G, h, step.F, False)
            names += ["input"] * len(h)
            sizes.append(_row_sizes(G, h, _hull(p.answer_set)))
    slacks = [-math.inf if a is None else _down(a) for a in slacks]
    least, failed = _by_condition(names, slacks, np.concatenate(sizes), p.tol)
    note = "one matrix inequality, proven in exact arithmetic on the stored numbers" + (
        f"; multipliers from {how}" if how else ""
    )
    return RuleResult(least, False, note, failed)
