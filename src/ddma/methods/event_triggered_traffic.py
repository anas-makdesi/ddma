"""When will an event-triggered controller sample next? Finite models of the sampling times of
linear periodic event-triggered control, and their smallest average (Gleizer and Mazo 2021).

Sources: `gleizer2021computing` ("Computing the sampling performance of event-triggered control",
HSCC 2021, read as arXiv:2103.00919: Defs. 6-9, Props. 1-5, Alg. 1) and `gleizer2021towards`
("Towards traffic bisimulation of linear periodic event-triggered controllers", L-CSS 2021, read
as arXiv:2005.14504: Defs. 4-6, Thms. 1-2, Props. 4-5). The check of a cycle uses the basic
invariant subspaces of the journal version `gleizer2023computing` (read as arXiv:2109.14391:
Thm. 5, Alg. 2 and the footnotes before it). Theory register: R-0182.

**System.** The plant :math:`\\dot\\xi = A \\xi + B K \\hat\\xi` holds the last sample
:math:`\\hat\\xi`. A condition is checked every :math:`h` time units; the state is sampled again
at the first check :math:`k` with :math:`x^\\top N_k x > 0`, and at the latest at check
:math:`\\bar k`. Here :math:`x` is the last sample, :math:`M_k` maps it to the state :math:`k`
checks later, and :math:`N_k` is the triggering condition written in :math:`x`. So the samples
follow :math:`x^+ = M_{\\kappa(x)} x` with :math:`\\kappa(x)` the number of checks until the next
sample (:class:`PeriodicEventTriggering`). Each abstract step is one sampling interval: its
duration is decided by the state, not by the controller.

**Models.** States are strings of the next numbers of checks.

- :func:`traffic_model`: strings of fixed length :math:`l`; it simulates the sampling times, and
  a longer :math:`l` never adds behaviours.
- :func:`decay_model`: strings that end when a Lyapunov function has fallen by the factor
  :math:`r`; it gives a guaranteed decay rate and a bound on the sampling frequency.
- :func:`mixed_traffic_model`: the controller samples periodically once the Lyapunov function has
  fallen to :math:`r V_0`; the model is then an exact bisimulation.

**Smallest average.** :func:`sampling_performance` lengthens the strings until a cycle of smallest
average in the model is a cycle of the real system. Before that it returns bounds from both sides.

**Which strings occur.** All conditions are homogeneous, so only the direction of :math:`x`
counts. In the plane (``solver="planar"``) the directions form a circle, the strings change at
finitely many angles, and ddma computes these angles (R-0182, item 6), with no solver. A string
that rounding cannot decide is kept and reported in ``undecided``: the relation still holds and the
model is only larger. In any dimension ``solver="z3"`` asks the solver Z3, as the sources do, on
the exact values of the floating-point matrices. ``solver="relaxation"`` (the default beyond the
plane; needs cvxpy) uses the S-procedure (the semidefinite relaxation of `gleizer2020scalable`,
(10), here with a check of the answer): it drops a string only with a checked certificate and keeps
the others. In three dimensions this takes milliseconds per string where Z3 often gives no answer
in seconds, and the smallest average is still exact once a cycle is verified.

The origin is left out of the state set: from there the string is :math:`\\bar k \\bar k \\dots`
(first source, Remark 2).

The class structure is a software design (new; no published source)."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import scipy.linalg

from ..core import Citation, Guarantee
from ..core.guarantee.guarantees import Assumption, RelationHolds
from ..core.system.exponential import linear_flow
from ..synthesis.mean_cycle import largest_mean_cycle, smallest_mean_cycle, smallest_mean_cycles

__all__ = [
    "AverageCycle",
    "DecayModel",
    "MixedTrafficModel",
    "NonzeroStates",
    "PeriodicEventTriggering",
    "PeriodicPattern",
    "SamplingPerformance",
    "StringMembership",
    "SublevelSet",
    "TrafficModel",
    "contraction_factor",
    "decay_model",
    "decrease_rate_trigger",
    "mixed_traffic_model",
    "periodic_pattern",
    "relative_error_trigger",
    "sampling_performance",
    "traffic_model",
]

PAPER = "gleizer2021computing"
LETTER = "gleizer2021towards"
JOURNAL = "gleizer2023computing"
EPS = float(np.finfo(float).eps)
#: directions closer than this (radians) are not told apart
ANGLE_TOL = 1e-12
MAX_ROWS = 200_000


class _TooShort(RuntimeError):
    """A direction needs more samples than were followed."""


class _TooMany(RuntimeError):
    """The directions cannot be told apart."""


# ----------------------------------------------------------------------------- the system


def _symmetric(S, n: int, name: str) -> np.ndarray:
    S = np.asarray(S, float)
    if S.shape != (n, n) or not np.isfinite(S).all():
        raise ValueError(f"{name} must be a finite {n} x {n} matrix")
    if not np.allclose(S, S.T, rtol=1e-9, atol=1e-12 * max(1.0, np.abs(S).max(initial=0.0))):
        raise ValueError(f"{name} must be symmetric")
    return (S + S.T) / 2


def _positive(P, n: int) -> np.ndarray:
    P = _symmetric(P, n, "P")
    values = np.linalg.eigvalsh(P)
    if values[0] <= 1e-12 * values[-1]:
        raise ValueError("P must be positive definite (and not singular up to rounding)")
    return P


@dataclass(frozen=True, eq=False)
class PeriodicEventTriggering:
    """Linear periodic event-triggered control, seen from sample to sample:
    :math:`x^+ = M_{\\kappa(x)} x`, :math:`\\kappa(x) = \\min\\{k : x^\\top N_k x > 0
    \\text{ or } k = \\bar k\\}` (`gleizer2021computing`, (3)-(4)).

    ``M``: the matrices :math:`M_1, \\dots, M_{\\bar k}`; ``N``: the symmetric matrices
    :math:`N_1, \\dots, N_{\\bar k - 1}`; ``h``: the time between two checks. Build one from a
    plant with :meth:`from_plant`."""

    M: np.ndarray
    N: np.ndarray
    h: float = 1.0

    def __post_init__(self):
        M = np.array(self.M, float)
        if M.ndim != 3 or M.shape[1] != M.shape[2] or not len(M) or not M.shape[1]:
            raise ValueError("M must hold one n x n matrix per number of checks")
        if not np.isfinite(M).all():
            raise ValueError("M must be finite")
        n = M.shape[1]
        N = np.array(self.N, float).reshape(-1, n, n)
        if len(N) != len(M) - 1:
            raise ValueError(
                f"N must hold {len(M) - 1} matrices, one per check before the last (at the last "
                "check the state is always sampled)"
            )
        N = np.array([_symmetric(S, n, "each N") for S in N]).reshape(-1, n, n)
        if not (np.isfinite(self.h) and self.h > 0):
            raise ValueError("h must be positive")
        M.setflags(write=False)
        N.setflags(write=False)
        object.__setattr__(self, "M", M)
        object.__setattr__(self, "N", N)
        object.__setattr__(self, "h", float(self.h))

    @classmethod
    def from_plant(cls, A, B, K, Q, h: float, max_checks: int) -> PeriodicEventTriggering:
        """The loop :math:`\\dot\\xi = A\\xi + BK\\hat\\xi` that samples at the first check with
        :math:`(\\xi, \\hat\\xi)^\\top Q (\\xi, \\hat\\xi) > 0`, and at check ``max_checks``
        (:math:`\\bar k`) at the latest (`gleizer2021computing`, (1)-(3))."""
        A = np.atleast_2d(np.asarray(A, float))
        n = len(A)
        B = np.asarray(B, float).reshape(n, -1)
        K = np.asarray(K, float).reshape(B.shape[1], n)
        Q = _symmetric(Q, 2 * n, "Q")
        if int(max_checks) != max_checks or max_checks < 1:
            raise ValueError("max_checks must be a whole number of at least 1")
        M = []
        for k in range(1, int(max_checks) + 1):
            E, _, D = linear_flow(A, h * k, c=np.eye(n))
            M.append(E + D @ B @ K)
        W = [np.vstack([m, np.eye(n)]) for m in M[:-1]]
        N = [(S + S.T) / 2 for S in (w.T @ Q @ w for w in W)]
        return cls(np.array(M), np.array(N).reshape(-1, n, n), h)

    @property
    def n(self) -> int:
        """Number of state variables."""
        return self.M.shape[1]

    @property
    def max_checks(self) -> int:
        """:math:`\\bar k`: the largest number of checks between two samples."""
        return len(self.M)

    def checks(self, x) -> np.ndarray:
        """:math:`\\kappa(x)` for each row of ``x`` (an int for one point)."""
        X = np.atleast_2d(np.asarray(x, float))
        if X.shape[1] != self.n:
            raise ValueError(f"states have {self.n} entries")
        size = np.abs(X).max(axis=1, keepdims=True)
        X = X / np.where(size > 0, size, 1.0)
        fires = np.ones((len(X), self.max_checks), bool)
        fires[:, :-1] = np.einsum("pi,kij,pj->pk", X, self.N, X) > 0
        k = fires.argmax(axis=1) + 1
        return int(k[0]) if np.ndim(x) <= 1 else k

    def step(self, x) -> np.ndarray:
        """The next sample :math:`M_{\\kappa(x)} x` (one point or rows)."""
        X = np.atleast_2d(np.asarray(x, float))
        out = np.einsum("pij,pj->pi", self.M[np.atleast_1d(self.checks(X)) - 1], X)
        return out[0] if np.ndim(x) <= 1 else out

    def trace(self, x, length: int) -> tuple:
        """The numbers of checks before the next ``length`` samples from the state ``x``."""
        x, out = np.asarray(x, float).reshape(-1), []
        for _ in range(int(length)):
            out.append(self.checks(x))
            x = self.step(x)
            size = np.abs(x).max()
            x = x / size if size > 0 else x
        return tuple(out)

    def product(self, string) -> np.ndarray:
        """:math:`M_{k_m} \\cdots M_{k_1}` for the string :math:`k_1 \\dots k_m`."""
        P = np.eye(self.n)
        for k in string:
            P = self.M[k - 1] @ P
        return P

    def as_system(self):
        """The samples as a :class:`ddma.core.DiscreteTimeSystem` on the nonzero states, one step
        per sample, whose output is the number of checks until the next sample."""
        from ..core import DiscreteTimeSystem

        _needs_invertible(self)
        return DiscreteTimeSystem(
            dynamics=lambda x, u, w: self.step(x), state_space=NonzeroStates(self.n),
            input_space=_no_input(), output_space=_counts(self),
            output_map=lambda x: _column(self.checks(np.atleast_2d(x)), x), name="T_samples",
        )  # fmt: skip


def relative_error_trigger(sigma: float, n: int) -> np.ndarray:
    """:math:`Q` of the condition :math:`|\\xi - \\hat\\xi| > \\sigma |\\xi|` for :math:`n` state
    variables (`gleizer2021computing`, Sec. 5; from Tabuada 2007)."""
    if not 0 < sigma < 1:
        raise ValueError("sigma must lie between 0 and 1")
    eye = np.eye(int(n))
    return np.block([[(1 - sigma**2) * eye, -eye], [-eye, eye]])


def decrease_rate_trigger(A, B, K, P, R, rho: float, h: float) -> np.ndarray:
    """:math:`Q` of the predictive condition :math:`\\dot V(\\zeta) > -\\rho\\, \\zeta^\\top R
    \\zeta`, where :math:`\\zeta` is the state one check later under the held input,
    :math:`V(x) = x^\\top P x` and :math:`\\dot V(\\zeta) = 2 \\zeta^\\top P (A \\zeta + B K
    \\hat\\xi)` (`gleizer2021towards`, Sec. V). The source prints :math:`V` in place of
    :math:`\\dot V`; only :math:`\\dot V` gives its numbers (method page, Known issues)."""
    A = np.atleast_2d(np.asarray(A, float))
    n = len(A)
    B = np.asarray(B, float).reshape(n, -1)
    BK = B @ np.asarray(K, float).reshape(B.shape[1], n)
    P, R = _positive(P, n), _symmetric(R, n, "R")
    E, _, D = linear_flow(A, h, c=np.eye(n))
    Z = np.hstack([E, D @ BK])
    dZ = A @ Z + np.hstack([np.zeros((n, n)), BK])
    S = Z.T @ P @ dZ
    return S + S.T + rho * Z.T @ R @ Z


# ----------------------------------------------------------------------------- sets


@dataclass(frozen=True)
class NonzeroStates:
    """:math:`\\mathbb{R}^n \\setminus \\{0\\}`."""

    dim: int

    def contains(self, x):
        """Whether each row of ``x`` is a finite nonzero vector."""
        x = np.asarray(x, float)
        out = np.isfinite(x).all(axis=-1) & (x != 0).any(axis=-1)
        return bool(out) if x.ndim <= 1 else out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "nonzero_states", "dim": self.dim}


@dataclass(frozen=True, eq=False)
class SublevelSet:
    """:math:`\\{x : x^\\top P x \\le c\\}` with ``level`` :math:`c > 0`."""

    P: np.ndarray
    level: float = 1.0

    @property
    def dim(self) -> int:
        """Number of state variables."""
        return len(self.P)

    def contains(self, x):
        """Whether each row of ``x`` lies in the set."""
        x = np.asarray(x, float)
        out = np.einsum("...i,ij,...j->...", x, self.P, x) <= self.level
        return bool(out) if x.ndim <= 1 else out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "sublevel_set", "P": np.asarray(self.P).tolist(), "level": self.level}


def _no_input():
    from ..core.geometry.sets import FiniteSet

    return FiniteSet([[0.0]])


def _counts(loop):
    from ..core.geometry.sets import FiniteSet

    return FiniteSet(np.arange(1, loop.max_checks + 1, dtype=float).reshape(-1, 1))


def _column(values, x) -> np.ndarray:
    out = np.asarray(values, float).reshape(-1, 1)
    return out[0] if np.ndim(x) <= 1 else out


def _needs_invertible(loop) -> None:
    sv = np.linalg.svd(loop.M, compute_uv=False)
    if (sv[:, -1] <= 1e-12 * sv[:, 0]).any():
        raise ValueError(
            "a matrix M_k is singular: a nonzero state can jump to the origin, which this "
            "model leaves out"
        )


# ----------------------------------------------------------------------------- following directions


def _follow(loop, x, err, steps: int, P=None, ratio: float = 0.0):
    """The strings of the directions within the angle ``err`` of the unit vectors ``x``.

    Returns ``(owner, strings, sure)``: the row of ``x``, the string, and whether no comparison
    was closer than ``err`` and rounding allow. Where one is, both outcomes are followed. With
    ``P`` a string ends once :math:`V(x_i) \\le \\text{ratio} \\cdot V(x_0)`; without, at
    ``steps`` symbols."""
    x0 = np.asarray(x, float)
    n, kbar = loop.n, loop.max_checks
    size = np.abs(np.linalg.eigvalsh(loop.N)).max(axis=1) if kbar > 1 else np.zeros(0)
    top = np.linalg.svd(loop.M, compute_uv=False)[:, 0]
    det = np.abs(np.linalg.det(loop.M))
    owner = np.arange(len(x0))
    cur, e = x0.copy(), np.broadcast_to(np.asarray(err, float), len(x0)).copy()
    e0 = e.copy()
    sure = np.ones(len(x0), bool)
    strings = np.zeros((len(x0), 0), np.int64)
    Phi = np.broadcast_to(np.eye(n), (len(x0), n, n)).copy() if P is not None else None
    done = ([], [], [])
    for _ in range(int(steps)):
        value = np.einsum("pi,kij,pj->pk", cur, loop.N, cur)
        # a unit vector turned by e changes x'Nx by at most 2 |N| e
        slack = (2 * e[:, None] + 8 * n * EPS) * size
        yes, no = value > slack, (value < -slack) | (size == 0)
        may = np.ones((len(cur), kbar), bool)
        may[:, :-1] = ~no
        before = np.cumsum(yes, axis=1) > 0
        may[:, 1:] &= ~before
        row, k = np.nonzero(may)
        if len(row) > MAX_ROWS:
            raise _TooMany("too many undecided strings: the directions cannot be told apart")
        count = may.sum(axis=1)
        y = np.einsum("pij,pj->pi", loop.M[k], cur[row])
        length = np.linalg.norm(y, axis=1)
        e = _spread(e[row], length, top[k], det[k] if n == 2 else None)
        safe = np.where(length > 0, length, 1.0)
        cur = y / safe[:, None]
        owner, sure = owner[row], sure[row] & (count[row] == 1)
        strings = np.hstack([strings[row], k[:, None] + 1])
        e0 = e0[row]
        if P is None:
            continue
        Phi = np.einsum("pij,pjk->pik", loop.M[k], Phi[row])
        S = np.einsum("pji,jk,pkl->pil", Phi, P, Phi)
        W = S - ratio * P
        v = np.einsum("pi,pij,pj->p", x0[owner], W, x0[owner])
        big = np.linalg.norm(S, axis=(1, 2)) + ratio * np.linalg.norm(P)
        s = (2 * e0 + 16 * n * EPS) * big
        stop, go = v <= s, v >= -s
        both = stop & go
        for store, a in zip(done, (owner, strings, sure & ~both)):
            store.extend(a[stop].tolist() if a.ndim == 1 else map(tuple, a[stop].tolist()))
        owner, strings, cur, e, e0, Phi = (a[go] for a in (owner, strings, cur, e, e0, Phi))
        sure = (sure & ~both)[go]
        if not len(owner):
            break
    if P is not None:
        if len(owner):
            raise _TooShort(f"the Lyapunov function did not fall by the factor in {steps} samples")
        return done
    return owner.tolist(), list(map(tuple, strings.tolist())), sure.tolist()


def _spread(e, length, top, det) -> np.ndarray:
    """How far apart directions within the angle ``e`` of a unit vector ``x`` can be after a step
    ``M`` with ``length`` :math:`|Mx|`, largest singular value ``top`` and, in the plane,
    ``det`` :math:`|\\det M|`: the angle turns at the rate :math:`|\\det M| / |Mx|^2` there, at most
    :math:`|M| / |Mx|` in general, and :math:`|Mx|` falls by at most :math:`|M| e` on the way."""
    least = length - top * e
    bad = least <= 1e-6 * length
    least = np.where(bad, 1.0, least)
    out = e * (top / least if det is None else det / least**2) + 8 * EPS * top / least
    return np.where(bad, np.pi, np.minimum(out, np.pi))


def _unit(t) -> np.ndarray:
    return np.stack([np.cos(t), np.sin(t)], axis=-1)


def _angle(v) -> np.ndarray:
    return np.arctan2(v[..., 1], v[..., 0]) % np.pi


def _zeros(S, size: float = 0.0) -> list:
    """Angles in :math:`[0, \\pi)` at which :math:`x^\\top S x = 0`, with an error bound each. A
    matrix that touches zero up to rounding counts as touching it. ``size``: that of the terms
    whose difference ``S`` is."""
    mean, a, b = (S[0, 0] + S[1, 1]) / 2, (S[0, 0] - S[1, 1]) / 2, S[0, 1]
    r = float(np.hypot(a, b))
    noise = 8 * EPS * max(abs(S[0, 0]), abs(S[1, 1]), abs(S[0, 1]), size)
    if r <= noise or abs(mean) > r + noise:
        return []
    d = float(np.arccos(np.clip(-mean / r, -1.0, 1.0)))
    err = min(4 * noise / r / max(np.sin(d), 1e-300), 4 * np.sqrt(noise / r)) + 4 * EPS
    phi = float(np.arctan2(b, a))
    return [(((phi + s * d) / 2) % np.pi, err) for s in (1, -1)]


class _Circle:
    """The directions of the plane cut at every angle at which the next strings change."""

    def __init__(self, loop):
        if loop.n != 2:
            raise ValueError('solver "planar" needs two state variables; use "z3" or "relaxation"')
        _needs_invertible(loop)
        self.loop = loop
        self.models = {}
        cuts = [z for S in loop.N for z in _zeros(S)]
        self.layers = [np.array(sorted(cuts)).reshape(-1, 2)]

    def cuts(self, length: int) -> np.ndarray:
        """(angle, error) of the cuts for strings of ``length`` symbols: the zeros of the
        :math:`N_k` and their preimages under the steps before."""
        while len(self.layers) < length:
            old, new = self.layers[-1], []
            x = _unit(old[:, 0])
            for k, M in enumerate(self.loop.M):
                if not len(old):
                    break
                y = np.linalg.solve(M, x.T).T
                size = np.linalg.norm(y, axis=1)
                sv = np.linalg.svd(M, compute_uv=False)
                e = _spread(old[:, 1], size, 1 / sv[1], 1 / (sv[0] * sv[1]))
                e = e + 16 * EPS * sv[0] / sv[1]
                y = y / size[:, None]
                owner, first, _ = _follow(self.loop, y, e + ANGLE_TOL, 1)
                keep = sorted({o for o, s in zip(owner, first) if s[0] == k + 1})
                new.append(np.column_stack([_angle(y[keep]), e[keep]]))
            self.layers.append(np.vstack(new) if new else np.zeros((0, 2)))
        return np.vstack(self.layers[:length])

    def strings(self, length: int, P=None, ratio: float = 0.0, extra=()):
        """``(sure, all)`` strings: those of an open cell between two cuts, decided beyond
        rounding, and those together with every string that may occur within ANGLE_TOL (or the
        error) of a cut."""
        if P is None and length in self.models:
            return self.models[length]
        cuts = np.vstack([self.cuts(length), np.array(list(extra)).reshape(-1, 2)])
        if len(cuts):
            cuts = cuts[np.argsort(cuts[:, 0])]
            ends = np.append(cuts[1:, 0], cuts[0, 0] + np.pi)
            wide = ends - cuts[:, 0] > ANGLE_TOL
            t = np.concatenate([((cuts[:, 0] + ends) / 2)[wide], cuts[:, 0]])
            err = np.concatenate([np.full(wide.sum(), 4 * EPS), cuts[:, 1] + 2 * ANGLE_TOL])
            inner = int(wide.sum())
        else:
            t, err, inner = np.zeros(1), np.full(1, 4 * EPS), 1
        owner, found, ok = _follow(self.loop, _unit(t), err, length, P, ratio)
        sure = {s for o, s, g in zip(owner, found, ok) if g and o < inner}
        found = sure | set(found)
        if P is None:
            if length > 1 and len(found) > len(sure):
                # both ends of a string that occurs are strings that occur
                _, old = self.strings(length - 1)
                found = sure | {s for s in found if s[1:] in old and s[:-1] in old}
            self.models[length] = sure, found
        return sure, found


# ----------------------------------------------------------------------------- one string at a time


def _conditions(loop, string, P=None, ratio: float = 0.0, whole: bool = True):
    """``(strict, weak)``: matrices with :math:`x^\\top S x > 0`, respectively :math:`\\ge 0`, that
    say that ``x`` has this string (R-0182, items 1 and 4), as exact fractions. With ``P``:
    :math:`V > \\text{ratio} \\cdot V(x)` before the last sample, and :math:`\\le` at the last one
    when ``whole``."""

    def exact(A):
        return [[Fraction(float(v)) for v in row] for row in A]

    def mul(A, B):
        cols = list(zip(*B))
        return [[sum(a * b for a, b in zip(row, c)) for c in cols] for row in A]

    def pulled(S, F):
        return mul([list(c) for c in zip(*F)], mul(S, F))

    def minus(A, B, c=1):
        return [[a - c * b for a, b in zip(r, s)] for r, s in zip(A, B)]

    zero = exact(np.zeros((loop.n, loop.n)))
    strict, weak, Phi = [], [], exact(np.eye(loop.n))
    for i, k in enumerate(string):
        for j in range(1, k):
            weak.append(minus(zero, pulled(exact(loop.N[j - 1]), Phi)))
        if k < loop.max_checks:
            strict.append(pulled(exact(loop.N[k - 1]), Phi))
        Phi = mul(exact(loop.M[k - 1]), Phi)
        if P is not None and (whole or i + 1 < len(string)):
            W = minus(pulled(exact(P), Phi), exact(P), Fraction(float(ratio)))
            if i + 1 < len(string):
                strict.append(W)
            else:
                weak.append(minus(zero, W))
    return strict, weak


def _ask_z3(strict, weak, n: int, timeout: float) -> bool | None:
    """Whether a nonzero ``x`` meets the conditions; None when Z3 cannot tell. By homogeneity the
    first nonzero entry of ``x`` is 1."""
    from .integer_program import _z3

    z3 = _z3()

    def form(S, x):
        terms = [
            (S[i][j] + S[j][i] if i != j else S[i][i], x[i], x[j])
            for i in range(n) for j in range(i, n)
        ]  # fmt: skip
        big = max((abs(c) for c, _, _ in terms), default=0) or 1
        return z3.Sum([z3.Q((c / big).numerator, (c / big).denominator) * a * b
                       for c, a, b in terms])  # fmt: skip

    unknown = False
    for lead in range(n):
        x = (
            [z3.RealVal(0)] * lead
            + [z3.RealVal(1)]
            + [z3.Real(f"x{i}") for i in range(lead + 1, n)]
        )
        solver = z3.Solver()
        solver.set("timeout", max(1, int(1000 * timeout)))
        solver.add([form(S, x) > 0 for S in strict] + [form(S, x) >= 0 for S in weak])
        answer = solver.check()
        if answer == z3.sat:
            return True
        unknown |= answer != z3.unsat
    return None if unknown else False


def _refuted(strict, weak) -> bool:
    """The S-procedure (R-0182, item 7): True when nonnegative multipliers make the sum of the
    matrices negative definite, so that no nonzero ``x`` meets all conditions. The multipliers come
    from a semidefinite program; the answer rests only on the eigenvalues of the sum."""
    import cvxpy as cp

    if any(not any(map(any, s)) for s in strict):
        return True  # 0 > 0
    S = [np.array(s, float) for s in strict + weak]
    S = [s / size for s in S if (size := np.abs(s).max()) > 0]
    if not S:
        return False
    n = len(S[0])
    lam, t = cp.Variable(len(S), nonneg=True), cp.Variable()
    problem = cp.Problem(
        cp.Minimize(t),
        [sum(lam[i] * s for i, s in enumerate(S)) << t * np.eye(n), cp.sum(lam) == 1],
    )
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return False
    if lam.value is None:
        return False
    total = sum(max(float(v), 0.0) * s for v, s in zip(lam.value, S))
    return bool(np.linalg.eigvalsh((total + total.T) / 2).max() < -1e-9)


class _Search:
    """Strings found one symbol at a time (`gleizer2021towards`, Remark 3): first by following
    sampled directions, then by asking the solver about the rest."""

    def __init__(self, loop, solver: str, samples: int, seed: int, timeout: float):
        self.loop, self.solver, self.timeout = loop, solver, timeout
        x = np.random.default_rng(seed).standard_normal((int(samples), loop.n))
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.models = {}

    def sampled(self, length, P=None, ratio=0.0) -> set:
        _, found, ok = _follow(self.loop, self.x, 1e-12, length, P, ratio)
        return {s for s, g in zip(found, ok) if g}

    def ask(self, string, P=None, ratio=0.0, whole=True) -> bool | None:
        strict, weak = _conditions(self.loop, string, P, ratio, whole)
        if self.solver == "z3":
            return _ask_z3(strict, weak, self.loop.n, self.timeout)
        return False if _refuted(strict, weak) else None

    def strings(self, length: int):
        """``(sure, all)`` strings of ``length`` symbols."""
        if length in self.models:
            return self.models[length]
        if length == 1:
            todo = {(k,) for k in range(1, self.loop.max_checks + 1)}
        else:
            _, old = self.strings(length - 1)
            tails = {}
            for s in old:
                tails.setdefault(s[:-1], []).append(s[-1])
            todo = {s + (k,) for s in old for k in tails.get(s[1:], ())}
        sure = self.sampled(length)
        keep = set(sure)
        for s in sorted(todo - sure):
            answer = self.ask(s)
            if answer is not False:
                keep.add(s)
            if answer:
                sure.add(s)
        self.models[length] = sure, keep
        return sure, keep

    def first_passages(self, P, ratio, steps, enough: bool):
        """``(sure, all)`` strings that end when :math:`V` has fallen by ``ratio``. ``enough``: no
        string can be longer than ``steps``."""
        sure = self.sampled(steps, P, ratio)
        alive = {s[:i] for s in sure for i in range(1, len(s))}
        keep, layer = set(sure), [()]
        for _ in range(steps):
            grown = []
            for s in layer:
                for k in range(1, self.loop.max_checks + 1):
                    t = s + (k,)
                    if t not in alive and self.ask(t, P, ratio, whole=False) is False:
                        continue
                    if t not in sure:
                        answer = self.ask(t, P, ratio)
                        if answer is not False:
                            keep.add(t)
                        if answer:
                            sure.add(t)
                    grown.append(t)
            layer = grown
            if not layer:
                break
        if layer and not enough:
            raise _TooShort(f"max_steps = {steps} is too small: V may need more samples to fall")
        return sure, keep


def _solver(loop, solver, samples, seed, timeout):
    if solver == "auto":
        solver = "planar" if loop.n == 2 else "relaxation"
    if solver == "planar":
        return _Circle(loop)
    if solver not in ("z3", "relaxation"):
        raise ValueError('solver must be "auto", "planar", "z3" or "relaxation"')
    _needs_invertible(loop)
    return _Search(loop, solver, samples, seed, timeout)


def _solver_name(engine) -> str:
    return "planar" if isinstance(engine, _Circle) else engine.solver


# ----------------------------------------------------------------------------- models


@dataclass(frozen=True)
class AverageCycle:
    """A cycle of a model: the numbers of checks along it and their average."""

    string: tuple
    average: Fraction


def _primitive(string) -> tuple:
    m = len(string)
    for p in range(1, m + 1):
        if m % p == 0 and string[:p] * (m // p) == string:
            return string[:p]
    return string


@dataclass(frozen=True, eq=False)
class _StringModel:
    loop: PeriodicEventTriggering
    strings: tuple
    undecided: tuple = ()
    solver: str = "planar"

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.strings)

    @property
    def exact(self) -> bool:
        """True when every string of the model is known to occur."""
        return not self.undecided

    def index_of(self, string) -> int:
        """The state of a string (-1 when it is none)."""
        index = self.__dict__.get("_index")
        if index is None:
            index = {s: i for i, s in enumerate(self.strings)}
            object.__setattr__(self, "_index", index)
        return index.get(tuple(string), -1)

    def successors(self, q: int) -> list:
        """The states that can follow state ``q``: those that start with the rest of its
        string."""
        starts = self.__dict__.get("_starts")
        if starts is None:
            starts = {}
            for i, s in enumerate(self.strings):
                for j in range(len(s) + 1):
                    starts.setdefault(s[:j], []).append(i)
            object.__setattr__(self, "_starts", starts)
        return starts.get(self.strings[q][1:], [])

    def finite_transitions(self):
        """The model as :class:`ddma.core.ExplicitTransitions` with one input."""
        from ..core import ExplicitTransitions

        succ = [self.successors(q) for q in range(self.n_states)]
        ptr = np.concatenate([[0], np.cumsum([len(s) for s in succ])]).astype(np.int64)
        idx = np.array([p for s in succ for p in s], np.int64)
        enabled = np.array([[bool(s)] for s in succ], bool).reshape(-1, 1)
        return ExplicitTransitions(enabled, ptr, idx)

    def _cycle(self, find, several: bool = False):
        edges = [(q, p) for q in range(self.n_states) for p in self.successors(q)]
        s, t = np.array(edges, np.intp).reshape(-1, 2).T
        found = find(s, t, [self.strings[q][0] for q in s], self.n_states)
        return [self._read(c) for c in found] if several else self._read(found)

    def _read(self, cycle) -> AverageCycle:
        string = _primitive(tuple(self.strings[q][0] for q in cycle.states))
        return AverageCycle(string, Fraction(sum(string), len(string)))

    def smallest_average_cycle(self) -> AverageCycle:
        """A cycle with the smallest average number of checks
        (:func:`ddma.synthesis.mean_cycle.smallest_mean_cycle`). Times :math:`h` it bounds the
        average time between samples of every run from below (`gleizer2021computing`,
        Prop. 1)."""
        return self._cycle(smallest_mean_cycle)

    def smallest_average_cycles(self, limit: int = 32) -> list:
        """Up to ``limit`` cycles with the smallest average, the one of
        :meth:`smallest_average_cycle` first. Different cycles can share it, and only some of
        them may occur in the real system."""
        return self._cycle(lambda *graph: smallest_mean_cycles(*graph, limit=limit), several=True)

    def largest_average_cycle(self) -> AverageCycle:
        """A cycle with the largest average number of checks: an upper bound in the same way."""
        return self._cycle(largest_mean_cycle)

    def _assumptions(self) -> tuple:
        how = {
            "planar": "angles are computed in floating point; strings closer to a cut than the "
            "error estimate are kept",
            "z3": "answers 'no such state' of Z3 are trusted",
            "relaxation": "a string is dropped on a matrix whose largest eigenvalue is below "
            "-1e-9 in floating point",
        }[self.solver]
        return (
            Assumption("known_model", "the matrices M_k and N_k are exact: no disturbance, and "
                       "the rounding of the matrix exponential is left out", certified=False),
            Assumption("solver", how),
        )  # fmt: skip

    def _outputs(self) -> np.ndarray:
        return np.array([[float(s[0])] for s in self.strings])

    def _record(self, concrete, outputs, relation, guarantee, name, parameters):
        from ..core import Abstraction, Method
        from ..core.system.systems import FiniteTransitionSystem, PointOutput

        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=concrete.output_space,
            output_map=PointOutput(outputs), time=concrete.time, name=name,
        )  # fmt: skip
        method = Method(
            "ddma.methods.event_triggered_traffic",
            guarantee.sources,
            {"n_states": self.n_states, "solver": self.solver, **parameters},
        )
        return Abstraction(concrete, abstract, relation, (guarantee,), method)

    def _relation(self, two_sided: bool = False):
        from ..core.relation.relations import Equal, Relation

        return Relation("simulation", "concrete", Equal(), witness=StringMembership(self),
                        two_sided=two_sided)  # fmt: skip


@dataclass(frozen=True, eq=False)
class StringMembership:
    """The relation between a state and the string of its next sampling intervals."""

    model: _StringModel
    name: str = field(default="string_membership", init=False)

    def abstract_state(self, x_c) -> int:
        """The abstract state of the state ``x_c``. Raises ValueError outside the model."""
        q = self.model.state_of(x_c)
        if q < 0:
            raise ValueError("the state is outside the model")
        return q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` has the string of the abstract state ``x_a``."""
        q = self.model.state_of(x_c)
        return q >= 0 and q == int(np.asarray(x_a).reshape(-1)[0])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.model.n_states}


@dataclass(frozen=True, eq=False)
class TrafficModel(_StringModel):
    """The model of :func:`traffic_model`. ``strings``: the states, each the next ``length``
    numbers of checks, of which the first is the output; ``undecided``: the strings among them
    that may not occur."""

    length: int = 1

    def state_of(self, x) -> int:
        """The state of ``x``: its next ``length`` numbers of checks (-1 at the origin)."""
        if not np.any(np.asarray(x, float)):
            return -1
        return self.index_of(self.loop.trace(x, self.length))

    def as_abstraction(self):
        """The record: the samples (:meth:`PeriodicEventTriggering.as_system`) are simulated by
        this model (`gleizer2021computing`, Prop. 3). Every step is one sampling interval and the
        output is its number of checks."""
        rel = self._relation()
        g = Guarantee(
            RelationHolds(rel), assumptions=self._assumptions(),
            sources=(Citation(PAPER, "Defs. 7, 8, Prop. 3"),), results=("R-0182",),
            note=f"strings of {self.length} sampling intervals",
        )  # fmt: skip
        return self._record(self.loop.as_system(), self._outputs(), rel, g, "T_strings",
                            {"length": self.length})  # fmt: skip


def traffic_model(loop: PeriodicEventTriggering, length: int, *, solver: str = "auto",
                  samples: int = 20_000, seed: int = 0,
                  timeout: float = 60.0) -> TrafficModel:  # fmt: skip
    """The model whose states are the strings of the next ``length`` (:math:`l`) numbers of checks
    that occur from some nonzero state (`gleizer2021computing`, Defs. 7 and 8: the strongest
    :math:`l`-complete approximation). String :math:`k \\sigma` moves to every string
    :math:`\\sigma k'`.

    ``solver``: ``"planar"`` (two state variables), ``"z3"`` or ``"relaxation"`` (see the module);
    ``"auto"`` takes the first for two state variables and the last otherwise. ``samples`` and
    ``seed``: directions followed before a solver is asked; ``timeout``: seconds per question to
    Z3."""
    return _traffic_model(loop, _length(length), _solver(loop, solver, samples, seed, timeout))


def _length(length) -> int:
    if int(length) != length or length < 1:
        raise ValueError("the length must be a whole number of at least 1")
    return int(length)


def _traffic_model(loop, length, engine) -> TrafficModel:
    sure, found = engine.strings(length)
    return TrafficModel(loop, tuple(sorted(found)), tuple(sorted(found - sure)),
                        _solver_name(engine), length)  # fmt: skip


# ----------------------------------------------------------------------------- smallest average


@dataclass(frozen=True, eq=False)
class PeriodicPattern:
    """Proof that the string ``string`` repeats for ever: every nonzero state of the span of the
    columns of ``basis`` has it, and the span is invariant (`gleizer2021computing`, Prop. 4)."""

    string: tuple
    basis: np.ndarray


def periodic_pattern(loop: PeriodicEventTriggering, string, tol: float = 1e-9):
    """A :class:`PeriodicPattern` for ``string``, or None when no line or plane passes the check.

    The candidates are the lines of the real eigenvectors and the planes of the complex pairs of
    :math:`M_{k_m} \\cdots M_{k_1}`; larger invariant subspaces need no check, since they contain
    one of these (`gleizer2023computing`, Alg. 2 and the footnotes before it). On the candidate with
    orthonormal basis :math:`V` every condition :math:`x^\\top S x > 0` or :math:`\\ge 0` becomes
    :math:`V^\\top S V \\succ 0` or :math:`\\succeq 0` (first source, Prop. 5); ddma asks for more
    than ``tol`` times the size of :math:`S` in both cases, so a pattern on the edge of a condition
    is not found. The product is formed exactly and rounded once; the margins also cover the
    estimated error of the subspace. Repeated and nearly repeated eigenvalues are not tried, because
    rounding cannot tell them from a complex pair. Only ``string`` itself is tried, not its
    powers."""
    string = tuple(int(k) for k in string)
    if not string or min(string) < 1 or max(string) > loop.max_checks:
        raise ValueError(f"a string has entries 1 to {loop.max_checks}")
    M = _exact_product(loop, string)
    M = M / np.abs(M).max()
    values, left, right = scipy.linalg.eig(M, left=True)
    noise = 16 * loop.n * EPS * np.linalg.norm(M)
    for i, lam in enumerate(values):
        if lam.imag < 0 or (loop.n == 2 and lam.imag > 0 and len(set(string)) > 1):
            continue  # the conjugate; and the whole plane has one symbol at most
        # noise / angle bounds the error of the eigenvalue, noise / (angle * gap) that of its space
        angle = abs(np.vdot(left[:, i], right[:, i]))
        gap = np.abs(np.delete(values, i) - lam).min(initial=np.linalg.norm(M))
        if angle * gap <= 1e4 * noise:
            continue  # real or complex cannot be told apart
        v, e = right[:, i], (noise / (angle * gap) if loop.n > 1 else 0.0)
        V = np.linalg.qr(np.column_stack([v.real, v.imag] if lam.imag > 0 else [v.real]))[0]
        start = V
        for k in string:
            signs = [(-1.0, S) for S in loop.N[: k - 1] if S.any()]
            signs += [(1.0, S) for S in loop.N[k - 1 : k]]
            if any(
                np.linalg.eigvalsh(sign * V.T @ S @ V).min() <= (tol + 4 * e) * np.linalg.norm(S)
                for sign, S in signs
            ):
                break
            V, R = np.linalg.qr(loop.M[k - 1] @ V)
            top = np.linalg.norm(loop.M[k - 1], 2)
            least = np.linalg.svd(R, compute_uv=False).min() - top * e
            if least <= 1e-9 * top:
                break  # not known well enough to go on
            e = (top * e + 8 * EPS * top) / least
        else:
            if np.linalg.norm(V - start @ (start.T @ V)) <= 1e-6 + 4 * e:
                return PeriodicPattern(string, start)
    return None


def _exact_product(loop, string) -> np.ndarray:
    """:meth:`PeriodicEventTriggering.product` up to a common factor, rounded once at the end."""
    P = [[Fraction(int(i == j)) for j in range(loop.n)] for i in range(loop.n)]
    for k in string:
        M = [[Fraction(v) for v in row] for row in loop.M[k - 1].tolist()]
        cols = list(zip(*P))
        P = [[sum(a * b for a, b in zip(row, c)) for c in cols] for row in M]
    big = max(abs(v) for row in P for v in row)
    return np.array([[float(v / big) for v in row] for row in P])


@dataclass(frozen=True, eq=False)
class SamplingPerformance:
    """The smallest average time between samples over all nonzero initial states lies in
    ``[lower, upper]``. ``pattern``: the proof that ``cycle`` repeats in the real system (then both
    ends agree), or None; ``model``: the last model; ``history``: per length the length, the number
    of states and the smallest average number of checks."""

    lower: float
    upper: float
    cycle: AverageCycle
    pattern: PeriodicPattern | None
    model: TrafficModel
    history: tuple

    @property
    def exact(self) -> bool:
        """True when the smallest average is known."""
        return self.pattern is not None

    def describe(self) -> str:
        """One line for a report."""
        c = self.cycle.string
        what = f"cycle of {len(c)} samples" if len(c) > 12 else "cycle " + ",".join(map(str, c))
        if self.exact:
            return f"smallest average {self.lower:.6g} ({what}, strings of {self.model.length})"
        return (f"smallest average in [{self.lower:.6g}, {self.upper:.6g}] "
                f"(no cycle verified, strings of {self.model.length})")  # fmt: skip


def sampling_performance(loop: PeriodicEventTriggering, max_length: int = 50, *,
                         max_states: int = 5000, solver: str = "auto",
                         samples: int = 20_000, seed: int = 0,
                         timeout: float = 60.0) -> SamplingPerformance:  # fmt: skip
    """The smallest long-run average time between samples (`gleizer2021computing`, Alg. 1).

    For :math:`l = 1, 2, \\dots` the smallest average cycle of :func:`traffic_model` bounds it from
    below; once :func:`periodic_pattern` finds such a cycle in the real system, the bound is exact
    (Prop. 2). Definition 6 of the source asks for *one* smallest average cycle that occurs, so all
    of :meth:`TrafficModel.smallest_average_cycles` are tried (the source's algorithm takes one).
    It need not happen: the real system may have no periodic pattern (Remark 4). The bounds so far
    are returned after ``max_length``, when a model has more than ``max_states`` states, and when
    rounding leaves too many strings undecided; the upper one comes from the largest average cycle
    (Sec. 5 of the source). The origin, where every interval is :math:`\\bar
    k h`, is left out; it never matters for the smallest average. Other arguments:
    :func:`traffic_model`."""
    max_length = _length(max_length)
    engine = _solver(loop, solver, samples, seed, timeout)
    history, best, model = [], Fraction(0), None
    for length in range(1, max_length + 1):
        try:
            longer = _traffic_model(loop, length, engine)
        except _TooMany:
            if model is None:
                raise
            break
        if model is not None and longer.n_states > max_states:
            break
        model = longer
        cycles = model.smallest_average_cycles()
        cycle, pattern = cycles[0], None
        history.append((length, model.n_states, cycle.average))
        best = max(best, cycle.average)
        for c in cycles:
            pattern = periodic_pattern(loop, c.string)
            if pattern is not None:
                cycle = c
                break
        if pattern is not None:
            break
    lower = loop.h * float(best)
    upper = lower if pattern else loop.h * float(model.largest_average_cycle().average)
    return SamplingPerformance(lower, upper, cycle, pattern, model, tuple(history))


# ----------------------------------------------------------------------------- Lyapunov function


def contraction_factor(loop: PeriodicEventTriggering, P) -> float:
    """A number :math:`a` with :math:`V(x^+) \\le a V(x)` for :math:`V(x) = x^\\top P x` from every
    sample to the next (`gleizer2021towards`, Assumption 1).

    In the plane it is the smallest one up to rounding: the largest quotient over the ends of the
    cells of each :math:`k` and the stationary directions inside. In higher dimension it comes
    from the S-procedure (Remark 1 there; needs cvxpy) and can be too large; the multipliers are
    checked by eigenvalues."""
    P = _positive(P, loop.n)
    if loop.n == 2:
        circle = _Circle(loop)
        t = circle.cuts(1)
        back = np.linalg.inv(np.linalg.cholesky(P)).T
        pull = np.einsum("kji,jl,klm->kim", loop.M, P, loop.M)
        inner = np.concatenate([(back @ np.linalg.eigh(back.T @ S @ back)[1]).T for S in pull])
        inner = inner / np.linalg.norm(inner, axis=1, keepdims=True)
        x = np.vstack([_unit(t[:, 0]), inner])
        err = np.concatenate([t[:, 1] + ANGLE_TOL, np.full(len(inner), ANGLE_TOL)])
        owner, first, _ = _follow(loop, x, err, 1)
        x, S = x[owner], pull[np.array(first)[:, 0] - 1]
        top = np.einsum("pi,pij,pj->p", x, S, x) / np.einsum("pi,ij,pj->p", x, P, x)
        return float(top.max())
    import cvxpy as cp

    root = np.linalg.inv(np.linalg.cholesky(P))
    worst = 0.0
    for k in range(1, loop.max_checks + 1):
        S = root @ loop.M[k - 1].T @ P @ loop.M[k - 1] @ root.T
        cuts = [root @ s @ root.T for s in loop.N[:k]]
        if k < loop.max_checks:
            cuts[-1] = -cuts[-1]
        cuts = [c / max(np.abs(c).max(), 1e-300) for c in cuts]
        bound = float(np.linalg.eigvalsh(S).max())
        if cuts:
            # x'(cut)x <= 0 on the cell, so S <= a I + sum(lam cut) proves the factor a
            lam, a = cp.Variable(len(cuts), nonneg=True), cp.Variable()
            total = sum(lam[i] * c for i, c in enumerate(cuts))
            problem = cp.Problem(cp.Minimize(a), [S - total << a * np.eye(loop.n)])
            try:
                problem.solve(solver=cp.CLARABEL)
            except cp.error.SolverError:  # pragma: no cover - the bound without cuts stays
                lam.value = None
            if lam.value is not None:
                total = sum(max(float(v), 0.0) * c for v, c in zip(lam.value, cuts))
                bound = min(bound, float(np.linalg.eigvalsh(S - total).max()))
        worst = max(worst, bound)
    return worst


def _first_passages(loop, P, ratio, solver, samples, seed, timeout, max_steps):
    P = _positive(P, loop.n)
    if not 0 < ratio < 1:
        raise ValueError("ratio must lie between 0 and 1")
    a = contraction_factor(loop, P)
    if not a < 1:
        raise ValueError(
            f"the Lyapunov function may grow from one sample to the next (factor {a:.4g}); the "
            "model needs a factor below 1 (assumption 1 of the source)"
        )
    need = (int(np.ceil(np.log(ratio) / np.log(a))) if a > 0 else 1) + 1
    steps = max(1, min(need, int(max_steps)))
    engine = _solver(loop, solver, samples, seed, timeout)
    if isinstance(engine, _Search):
        return P, a, engine, *engine.first_passages(P, ratio, steps, steps >= need)
    # cut where V falls to the ratio along each string found, with strings as long as needed
    length, seen, cuts = 1, set(), []
    while True:
        try:
            sure, found = engine.strings(length, P, ratio, cuts)
        except _TooShort:
            if length >= steps:
                raise
            length = min(steps, 2 * length)
            continue
        new = {s[:i] for s in found for i in range(1, len(s) + 1)} - seen
        if not new:
            break
        for s in new:
            Phi = loop.product(s)
            S = Phi.T @ P @ Phi
            cuts += _zeros(S - ratio * P, len(s) * np.abs(S).max() + np.abs(P).max())
        seen |= new
    return P, a, engine, sure, found


@dataclass(frozen=True, eq=False)
class DecayModel(_StringModel):
    """The model of :func:`decay_model`. ``strings``: for each state the numbers of checks until
    :math:`V` has fallen to ``ratio`` times its value; ``P``: the matrix of :math:`V`;
    ``contraction``: the factor :math:`a` of :func:`contraction_factor`."""

    P: np.ndarray = None
    ratio: float = 0.1
    contraction: float = 1.0

    def state_of(self, x) -> int:
        """The state of ``x`` (-1 at the origin)."""
        x = np.asarray(x, float).reshape(-1)
        if not np.any(x):
            return -1
        x = x / np.abs(x).max()
        return self.index_of(_passage(self.loop, x, self.P, self.ratio * (x @ self.P @ x)))

    @property
    def longest_time(self) -> float:
        """:math:`T^*`: the longest time any state needs for the fall."""
        return self.loop.h * max(map(sum, self.strings))

    @property
    def decay_rate(self) -> float:
        """:math:`b^* = -\\log(r) / (2 T^*)`: :math:`|\\xi(t)| \\le M e^{-b^* t} |\\xi(0)|` for some
        :math:`M` (`gleizer2021towards`, Prop. 5)."""
        return float(-np.log(self.ratio) / (2 * self.longest_time))

    @property
    def frequency_bound(self) -> float:
        """:math:`f^*`: no run samples more often on average (`gleizer2021towards`, Prop. 4).
        ``1 / (h * smallest_average_cycle().average)`` is a bound too, and never a larger one
        (R-0182, item 5)."""
        return max(len(s) / (self.loop.h * sum(s)) for s in self.strings)

    def as_abstraction(self):
        """The record: the samples are simulated by this model (`gleizer2021towards`, Thm. 2)."""
        rel = self._relation()
        g = Guarantee(
            RelationHolds(rel),
            assumptions=(*self._assumptions(),
                         Assumption("contraction", f"V falls by the factor {self.contraction:.6g} "
                                    "from each sample to the next", certified=False)),
            sources=(Citation(LETTER, "Def. 6, Thm. 2"),), results=("R-0182",),
            note=f"strings until V has fallen by the factor {self.ratio:g}",
        )  # fmt: skip
        return self._record(self.loop.as_system(), self._outputs(), rel, g, "T_decay",
                            {"ratio": self.ratio})  # fmt: skip


def _passage(loop, x, P, level) -> tuple:
    out = []
    while x @ P @ x > level:
        out.append(loop.checks(x))
        x = loop.step(x)
    return tuple(out)


def decay_model(loop: PeriodicEventTriggering, P, ratio: float, *, solver: str = "auto",
                samples: int = 20_000, seed: int = 0, timeout: float = 60.0,
                max_steps: int = 1000) -> DecayModel:  # fmt: skip
    """The model whose states are the strings of the sampling intervals until
    :math:`V(x) = x^\\top P x` has fallen to ``ratio`` (:math:`r`) times its first value
    (`gleizer2021towards`, Def. 6, Thm. 2). String :math:`k\\sigma` moves to every string that
    starts with :math:`\\sigma`. Needs :math:`V` to fall at every sample
    (:func:`contraction_factor` below 1, else ValueError). Other arguments:
    :func:`traffic_model`; ``max_steps`` limits the length of a string."""
    P, a, engine, sure, found = _first_passages(
        loop, P, ratio, solver, samples, seed, timeout, max_steps
    )
    return DecayModel(loop, tuple(sorted(found)), tuple(sorted(found - sure)),
                      _solver_name(engine), P, float(ratio), a)  # fmt: skip


@dataclass(frozen=True, eq=False)
class MixedTrafficModel(_StringModel):
    """The model of :func:`mixed_traffic_model`. State 0 is the empty string: periodic sampling
    has begun. ``period``: the period then; ``level``: :math:`V_0`, the runs start with
    :math:`V \\le V_0`; ``period_map``: the state one period later."""

    P: np.ndarray = None
    ratio: float = 0.1
    contraction: float = 1.0
    period: float = 1.0
    period_map: np.ndarray = None
    level: float = 1.0

    def state_of(self, x) -> int:
        """The state of ``x`` (-1 when :math:`V(x) > V_0`)."""
        x = np.asarray(x, float).reshape(-1)
        if x @ self.P @ x > self.level:
            return -1
        return self.index_of(_passage(self.loop, x, self.P, self.ratio * self.level))

    def successors(self, q: int) -> list:
        """The one state after ``q``: its string without the first symbol."""
        return [self.index_of(self.strings[q][1:])]

    @property
    def longest_time(self) -> float:
        """The longest time until periodic sampling begins."""
        return self.loop.h * max(map(sum, self.strings))

    def _cycle(self, find, several: bool = False):
        raise ValueError("every run of this model ends in periodic sampling")

    def as_system(self):
        """The samples of the mixed controller on :math:`\\{V \\le V_0\\}` as a
        :class:`ddma.core.DiscreteTimeSystem`; the output is the time to the next sample."""
        from ..core import DiscreteTimeSystem
        from ..core.geometry.sets import FiniteSet

        h, kbar = self.loop.h, self.loop.max_checks

        def slow(x):
            return np.einsum("pi,ij,pj->p", x, self.P, x) <= self.ratio * self.level

        def step(x, u, w):
            return np.where(slow(x)[:, None], x @ self.period_map.T, self.loop.step(x))

        def output(x):
            X = np.atleast_2d(np.asarray(x, float))
            return _column(np.where(slow(X), self.period, h * self.loop.checks(X)), x)

        domain = SublevelSet(self.P, self.level)
        times = np.unique(np.append(h * np.arange(1, kbar + 1), self.period))
        return DiscreteTimeSystem(
            dynamics=step, state_space=domain, input_space=_no_input(),
            output_space=FiniteSet(times), output_map=output, name="T_mixed",
        )  # fmt: skip

    def as_abstraction(self):
        """The record: an exact bisimulation between the mixed controller's samples and this model
        (`gleizer2021towards`, Thm. 1), or a simulation while ``undecided`` strings are kept."""
        rel = self._relation(two_sided=self.exact)
        g = Guarantee(
            RelationHolds(rel),
            assumptions=(*self._assumptions(),
                         Assumption("contraction", f"V falls by the factor {self.contraction:.6g} "
                                    "from each sample to the next and does not grow over one "
                                    "period", certified=False)),
            sources=(Citation(LETTER, "Defs. 4, 5, Thm. 1"),), results=("R-0182",),
            note="event-triggered until V has fallen to ratio * level, periodic afterwards",
        )  # fmt: skip
        out = np.array([[self.loop.h * s[0] if s else self.period] for s in self.strings])
        return self._record(self.as_system(), out, rel, g, "T_mixed_strings",
                            {"ratio": self.ratio, "period": self.period})  # fmt: skip


def mixed_traffic_model(loop: PeriodicEventTriggering, P, ratio: float, period: float, period_map,
                        *, level: float = 1.0, solver: str = "auto", samples: int = 20_000,
                        seed: int = 0, timeout: float = 60.0,
                        max_steps: int = 1000) -> MixedTrafficModel:  # fmt: skip
    """The bisimulation of a controller that samples by events while :math:`V(x) > r V_0` and every
    ``period`` time units afterwards, for runs from :math:`V(x) \\le V_0` (``level``;
    `gleizer2021towards`, (4), Defs. 4 and 5, Thm. 1).

    ``period_map``: the matrix that takes a sample to the state one period later; :math:`V` must
    not grow under it (Assumption 2). The states are the empty string and all nonempty beginnings
    of the strings of :func:`decay_model`: a smaller start value of :math:`V` only ends a string
    earlier (R-0182, item 4). Other arguments: :func:`decay_model`."""
    period_map = np.asarray(period_map, float)
    if period_map.shape != (loop.n, loop.n):
        raise ValueError(f"period_map must be a {loop.n} x {loop.n} matrix")
    if not (np.isfinite(period) and period > 0 and np.isfinite(level) and level > 0):
        raise ValueError("period and level must be positive")
    P = _positive(P, loop.n)
    root = np.linalg.inv(np.linalg.cholesky(P))
    if np.linalg.eigvalsh(root @ period_map.T @ P @ period_map @ root.T).max() > 1 + 1e-12:
        raise ValueError("the Lyapunov function may grow over one period (assumption 2)")
    P, a, engine, sure, found = _first_passages(
        loop, P, ratio, solver, samples, seed, timeout, max_steps
    )
    known = {s[:i] for s in sure for i in range(len(s) + 1)}
    # with every state its successor: the rest of its string
    all_ = known | {s[i:j] for s in found for j in range(len(s) + 1) for i in range(j + 1)}
    return MixedTrafficModel(loop, tuple(sorted(all_)), tuple(sorted(all_ - known)),
                             _solver_name(engine), P, float(ratio), a, float(period), period_map,
                             float(level))  # fmt: skip
