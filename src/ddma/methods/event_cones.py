"""How long until an event-triggered controller measures again? Cones of states as cells, and a
timed automaton (Sharifi Kolarijani and Mazo 2018).

Source: `sharifikolarijani2018formal` ("Formal traffic characterization of LTI event-triggered
control systems", read as arXiv:1503.05816v3: (5) to (25), Lemmas 1 to 3, Thms. 1 to 3), with two
remarks of the later chapter `mazo2018abstracted` (10.5 and 10.7). Theory register: R-0277.

**System.** The plant :math:`\\dot\\xi = A \\xi + B K x` holds the state :math:`x` measured last.
The state is measured again as soon as :math:`z^\\top Q z \\ge 0`, :math:`z = (\\xi, x)`. In the
source the condition is :math:`|x - \\xi|^2 \\ge \\alpha |\\xi|^2`. After the time :math:`\\sigma`
the state is :math:`\\Lambda(\\sigma) x`, and the condition reads
:math:`x^\\top \\Phi(\\sigma) x \\ge 0`. So the waiting time :math:`\\tau(x)`, the first such
:math:`\\sigma`, is the same for all states on a line through the origin.

**Cells** are therefore cones (:class:`ConeCover`). For each cone :math:`R_s` the model
(:func:`cone_model`) knows

- an interval :math:`[\\underline\\tau_s, \\bar\\tau_s]` that contains :math:`\\tau(x)` for every
  :math:`x \\in R_s`,
- the cones that can hold the state at the next measurement: those that meet
  :math:`\\Lambda(\\sigma) R_s` for some :math:`\\sigma` in the interval.

**From below** (Lemma 2, Thm. 1). The time is cut into pieces. On a piece :math:`\\Phi` is a
polynomial plus a small rest, and lies in the convex hull of a few matrices. When each of them,
raised by the rest, is negative on the cone, no event happens in the piece. "Negative on the cone"
is one matrix inequality (S-procedure). For two state variables it has a formula; otherwise a
semidefinite solver proposes the multipliers and ddma checks them (needs cvxpy).

**From above.** The source asks for :math:`x^\\top \\Phi(\\sigma) x \\ge 0` at *all* times from
:math:`\\bar\\tau_s` to a last time (Lemma 3, Thm. 2). The single time :math:`\\bar\\tau_s` is
enough, because :math:`\\tau(x)` is the *first* time [elementary]; this is one matrix, and never a
larger bound than Thm. 2 with its condition (21) corrected (R-0277).

**Timed automaton** (Sec. IV-B, :meth:`ConeModel.timed_automaton`): one location per cone, one
clock, and an edge per successor that may be taken while the clock is in the interval. It can be
checked with :func:`ddma.methods.timed_automata.check`.

The origin is left out: there the condition says nothing. For checks at fixed instants and the
exact smallest average see :mod:`ddma.methods.event_triggered_traffic`; for steps that end at an
event on boxes, with inputs to choose, :mod:`ddma.methods.event_steps`.

The class structure is a software design (new; no published source)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, factorial, floor

import numpy as np

from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.system.exponential import linear_flow, rounding_margin
from ..synthesis.mean_cycle import largest_mean_cycle, smallest_mean_cycle
from .event_triggered_traffic import NonzeroStates, _symmetric, relative_error_trigger

__all__ = [
    "ConeCover",
    "ConeMembership",
    "ConeModel",
    "HeldLinearLoop",
    "cone_model",
    "faces_cover",
    "planar_cover",
]

PAPER = "sharifikolarijani2018formal"
CHAPTER = "mazo2018abstracted"
THEORY = "R-0277"
#: cones closer than this (for unit vectors) are taken to touch
TOUCH = 1e-9


# ----------------------------------------------------------------------------- the loop


@dataclass(frozen=True, eq=False)
class HeldLinearLoop:
    """A linear loop with a held measurement: :math:`\\dot\\xi = A \\xi + F x`, where :math:`x` is
    the state measured last, measured again as soon as :math:`z^\\top Q z \\ge 0` with
    :math:`z = (\\xi, x)`, and at the latest after the time ``cap`` when that is given
    (`mazo2018abstracted`, Remark 10.5). ``F`` is :math:`B K`. Right after a measurement the
    condition must be false for every state: :math:`Q` is negative on :math:`(x, x)`."""

    A: np.ndarray
    F: np.ndarray
    Q: np.ndarray
    cap: float | None = None

    def __post_init__(self):
        A = np.atleast_2d(np.array(self.A, float))
        n = len(A)
        F = np.array(self.F, float)
        if A.shape != (n, n) or F.shape != (n, n):
            raise ValueError("A and F must be square matrices of the same size")
        if not (np.isfinite(A).all() and np.isfinite(F).all()):
            raise ValueError("A and F must be finite")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "F", F)
        object.__setattr__(self, "Q", _symmetric(self.Q, 2 * n, "Q"))
        if np.linalg.eigvalsh(self.form(0.0)).max() >= 0:
            raise ValueError("the condition must be false right after a measurement")
        if self.cap is not None:
            if not 0 < float(self.cap) < np.inf:
                raise ValueError("cap must be a positive number")
            object.__setattr__(self, "cap", float(self.cap))

    @classmethod
    def relative_error(cls, A, B, K, alpha: float, cap: float | None = None) -> HeldLinearLoop:
        """The loop of the source, (3) to (5): :math:`u = K x`, measured again when
        :math:`|x - \\xi|^2 \\ge \\alpha |\\xi|^2`, :math:`0 < \\alpha < 1`."""
        A = np.atleast_2d(np.asarray(A, float))
        n = len(A)
        B, K = np.asarray(B, float), np.asarray(K, float)
        B = B if B.ndim == 2 else B.reshape(n, -1)
        K = K if K.ndim == 2 else K.reshape(-1, n)
        if len(B) != n or K.shape != (B.shape[1], n):
            raise ValueError(
                f"B must have a row per state variable and K a row per input, got {B.shape} and "
                f"{K.shape} for {n} state variables"
            )
        return cls(A, B @ K, relative_error_trigger(float(alpha) ** 0.5, n), cap)

    @property
    def n(self) -> int:
        """Number of state variables."""
        return len(self.A)

    def flow(self, t: float) -> np.ndarray:
        """:math:`\\Lambda(t)`: the state after the time ``t`` is :math:`\\Lambda(t) x` ((8))."""
        E, _, D = linear_flow(self.A, t, c=np.eye(self.n))
        return E + D @ self.F

    def form(self, t: float) -> np.ndarray:
        """:math:`\\Phi(t)`: the condition holds after the time ``t`` when
        :math:`x^\\top \\Phi(t) x \\ge 0` ((10))."""
        P = np.vstack([self.flow(t), np.eye(self.n)])
        S = P.T @ self.Q @ P
        return (S + S.T) / 2

    def waiting_time(self, x, longest: float | None = None, resolution: int = 1000) -> np.ndarray:
        """:math:`\\tau(x)` for each row of ``x``, for simulation: the time up to ``longest``
        (default ``cap``) is cut into ``resolution`` parts and the first one in which the
        condition becomes true is halved. An event shorter than a part can be missed. ``inf``
        when there is no event."""
        return self._events(x, longest, resolution)[0]

    def step(self, x, longest: float | None = None, resolution: int = 1000) -> np.ndarray:
        """The states at the next measurement, for each row of ``x``."""
        t, y = self._events(x, longest, resolution)
        if not np.isfinite(t).all():
            raise ValueError("no event was found for one of the states")
        return y

    def _events(self, x, longest, resolution, also=()) -> tuple[np.ndarray, np.ndarray]:
        """Waiting times and states at the next measurement (``nan`` without an event). The
        condition is looked at at the times ``also`` too."""
        x = np.atleast_2d(np.asarray(x, float))
        end = self.cap if longest is None else float(longest)
        if end is None:
            raise ValueError("say how long to look for an event")
        end = end if self.cap is None else min(end, self.cap)
        size = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.all(np.isfinite(size) & (size > 0)):
            raise ValueError("the states must be finite and not zero")
        x = x / size
        times = np.linspace(0, end, int(resolution) + 1)
        times = np.unique(np.concatenate([times, [t for t in also if 0 < t < end]]))
        out, y, live = np.full(len(x), np.inf), np.full(x.shape, np.nan), np.arange(len(x))
        series = _Pieces(self, 12)
        for a, b in zip(times[:-1], times[1:]):
            i = live[_at(self.form(b), x[live]) >= 0]
            if not i.size:
                continue
            terms = np.einsum("kij,rj->kri", series.flow(a)[0], x[i])
            lo, hi = np.zeros(len(i)), np.full(len(i), b - a)
            for _ in range(50):
                mid = (lo + hi) / 2
                z = np.hstack([_horner(terms, mid), x[i]])
                yes = _at(self.Q, z) >= 0
                lo, hi = np.where(yes, lo, mid), np.where(yes, mid, hi)
            out[i], y[i] = a + hi, _horner(terms, hi)
            live = live[~np.isin(live, i)]
            if not live.size:
                break
        if self.cap is not None and end == self.cap and live.size:
            out[live], y[live] = end, x[live] @ self.flow(end).T
        return out, y * size

    def describe(self) -> str:
        """The condition in words."""
        end = "" if self.cap is None else f", at the latest after {self.cap:g}"
        return f"(xi, x)' Q (xi, x) >= 0 with x the state measured last{end}"


def _horner(terms, s) -> np.ndarray:
    """The sum of ``terms[k] * s**k``, one ``s`` per row."""
    out = terms[-1]
    for c in terms[-2::-1]:
        out = c + out * s[:, None]
    return out


def _at(S, x) -> np.ndarray:
    return np.einsum("ki,ij,kj->k", x, S, x)


# ----------------------------------------------------------------------------- the cones


@dataclass(frozen=True, eq=False)
class ConeCover:
    """Convex polyhedral cones that cover the space, given in pairs: cone :math:`i + q/2` is
    :math:`-R_i`, and both have the same waiting times (Remark 1 of the source).

    ``generators`` (q/2, g, n): unit vectors that span the first half of the cones; ``facets``
    (q/2, p, n): rows of unit length with :math:`R_i = \\{x : E_i x \\ge 0\\}` ((11)). The two
    must describe the same cones and together cover the space: :func:`planar_cover` and
    :func:`faces_cover` build such records."""

    generators: np.ndarray
    facets: np.ndarray

    @property
    def dim(self) -> int:
        """Number of state variables."""
        return self.generators.shape[2]

    def __len__(self) -> int:
        """:math:`q`, the number of cones."""
        return 2 * len(self.generators)

    def depth(self, x) -> np.ndarray:
        """Per row of ``x`` and per cone the smallest entry of :math:`E_s x / |x|`: nonnegative
        inside the cone."""
        x = np.atleast_2d(np.asarray(x, float))
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        v = np.einsum("spn,kn->ksp", self.facets, x)
        return np.concatenate([v.min(axis=2), (-v).min(axis=2)], axis=1)

    def locate(self, x) -> np.ndarray:
        """For each row of ``x`` a cone that contains it (on a border: one of them)."""
        return np.argmax(self.depth(x), axis=1)


def planar_cover(m: int) -> ConeCover:
    """The source's cones for two state variables: ``m`` cones of equal angle per half plane.
    They are numbered as in its Fig. 3 (there from 1): clockwise from the axis of
    :math:`x_2`."""
    if int(m) != m or m < 1:
        raise ValueError("m must be a positive whole number")
    if m == 1:
        raise ValueError("use at least two cones per half plane: a half plane is not pointed")
    a = np.arange(int(m) + 1) * np.pi / int(m)
    g = np.stack([np.sin(a), np.cos(a)], axis=1)
    g[-1] = -g[0]
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])  # a quarter of a turn against the clock
    E = np.stack([g[:-1] @ -turn.T, g[1:] @ turn.T], axis=1)
    return ConeCover(np.stack([g[:-1], g[1:]], axis=1), E)


def faces_cover(n: int, m: int) -> ConeCover:
    """Cones for any number ``n`` of state variables: each face of the cube
    :math:`[-1, 1]^n` is cut into :math:`m^{n-1}` equal boxes, and a cone is all that lies on
    rays through a box. There are :math:`2 n m^{n-1}` cones with :math:`2n - 2` facets each. The
    source's cones for :math:`n \\ge 3` come from angles; any cover by polyhedral cones will do in
    its Thms. 1 to 3 [elementary]."""
    if int(n) != n or n < 2 or int(m) != m or m < 1:
        raise ValueError("n >= 2 and m >= 1 must be whole numbers")
    cut = np.linspace(-1.0, 1.0, int(m) + 1)
    G, E = [], []
    for k in range(n):
        rest = [i for i in range(n) if i != k]
        for box in itertools.product(range(m), repeat=n - 1):
            corners = []
            for ends in itertools.product((0, 1), repeat=n - 1):
                v = np.ones(n)
                v[rest] = [cut[b + e] for b, e in zip(box, ends)]
                corners.append(v)
            rows = np.zeros((2 * (n - 1), n))
            for r, (i, b) in enumerate(zip(rest, box)):
                rows[2 * r, [i, k]] = 1.0, -cut[b]
                rows[2 * r + 1, [i, k]] = -1.0, cut[b + 1]
            G.append(corners)
            E.append(rows)
    G, E = np.array(G), np.array(E)
    return ConeCover(
        G / np.linalg.norm(G, axis=2, keepdims=True), E / np.linalg.norm(E, axis=2, keepdims=True)
    )


# ----------------------------------------------------------------------------- one sign on a cone


class _SignTest:
    """Is a quadratic form negative on a cone? True only with a proof (up to rounding)."""

    def __init__(self, G, E):
        self.G, self.E, self.n = G, E, G.shape[1]
        self._problem = None

    def negative(self, S, slack: float) -> bool:
        """For all matrices of the stack ``S``: :math:`x^\\top S x + slack |x|^2 < 0` for every
        nonzero ``x`` of the cone."""
        S = np.atleast_3d(S) if np.ndim(S) == 3 else np.asarray(S)[None]
        if not np.isfinite(slack):
            return False
        S = S + slack * np.eye(self.n)
        size = np.abs(S).max(axis=(1, 2))
        if not np.all((size > 0) & np.isfinite(size)):
            return False
        S = S / size[:, None, None]
        # x = sum a_j g_j, a >= 0: enough that every entry of G S G' is negative
        M = self.G @ S @ self.G.T
        room = 64 * self.n * np.finfo(float).eps
        if np.any(np.diagonal(M, axis1=1, axis2=2) > -room):
            return False  # not negative at a generator
        rest = M.max(axis=(1, 2)) > -room
        if not rest.any():
            return True
        if self.n == 2:  # exact: a^2 p + 2 a b r + b^2 q < 0 for a, b >= 0
            p, q, r = M[rest, 0, 0], M[rest, 1, 1], M[rest, 0, 1]
            return bool(np.all(r < np.sqrt(p * q) * (1 - room) - room))
        return all(self._multipliers(s) for s in S[rest])

    def _multipliers(self, S) -> bool:
        """Thm. 1, (19): a symmetric :math:`U` with entries :math:`\\ge 0` and
        :math:`S + E^\\top U E \\prec 0`. The solver proposes :math:`U`, the eigenvalues of the
        sum decide."""
        import cvxpy as cp

        if self._problem is None:
            p = len(self.E)
            U, t = cp.Variable((p, p), symmetric=True), cp.Variable()
            data = cp.Parameter((self.n, self.n), symmetric=True)
            limits = [data + self.E.T @ U @ self.E << t * np.eye(self.n), U >= 0, t >= -1]
            self._problem = cp.Problem(cp.Minimize(t), limits), data, U
        problem, data, U = self._problem
        data.value = (S + S.T) / 2
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            return False
        if U.value is None:
            return False
        W = np.maximum((U.value + U.value.T) / 2, 0.0)
        total = S + self.E.T @ W @ self.E
        room = 1e-12 * (1 + float(np.abs(W).sum()))
        return bool(np.linalg.eigvalsh((total + total.T) / 2).max() < -room)


# ----------------------------------------------------------------------------- pieces of time


class _Pieces:
    """:math:`\\Lambda` and :math:`\\Phi` on pieces of time (Lemma 2, (12) to (17)).

    With :math:`t = t_0 + s`: :math:`\\Lambda(t) = \\Lambda(t_0) + \\sum_{k \\ge 1}
    \\frac{A^{k-1}}{k!} (A \\Lambda(t_0) + F) s^k`. The terms up to ``order`` are kept; the rest
    has a proven bound (the source takes the largest eigenvalue of the rest, (16), and does not say
    how it finds the maximum)."""

    def __init__(self, loop: HeldLinearLoop, order: int):
        self.loop, self.order = loop, int(order)
        n = loop.n
        self.powers = [np.eye(n)]
        for k in range(1, self.order):
            self.powers.append(self.powers[-1] @ loop.A / (k + 1))
        self.a = float(np.linalg.norm(loop.A, 2))
        self.q = float(np.linalg.norm(loop.Q, 2))

    def flow(self, t0: float) -> tuple[np.ndarray, float]:
        """Coefficients (order + 1, n, n) of :math:`\\Lambda` around ``t0``, and the norm of the
        first derivative there."""
        L = self.loop.flow(t0)
        D = self.loop.A @ L + self.loop.F
        return np.stack([L] + [P @ D for P in self.powers]), float(np.linalg.norm(D, 2))

    def rest(self, speed: float, h: float) -> float:
        """A bound on what the coefficients of :meth:`flow` leave out up to ``s = h``:
        :math:`\\sum_{k > N} |A|^{k-1} |D| h^k / k! \\le |D| h (|A| h)^N e^{|A| h} / (N+1)!`."""
        x = self.a * h
        with np.errstate(over="ignore"):
            return speed * h * x**self.order * np.exp(x) / factorial(self.order + 1)

    def form(self, t0: float, h: float) -> tuple[np.ndarray, float]:
        """Matrices whose convex hull contains :math:`\\Phi(t)` for :math:`t_0 \\le t \\le
        t_0 + h` up to the returned number in norm. The matrices are the sums of the first
        :math:`i + 1` terms at :math:`s = h` (Lemma 2; R-0277, item 2)."""
        n, N = self.loop.n, self.order
        C, speed = self.flow(t0)
        P = np.zeros((N + 1, 2 * n, n))
        P[:, :n] = C
        P[0, n:] = np.eye(n)
        S = np.zeros((2 * N + 1, n, n))
        for i, j in itertools.product(range(N + 1), repeat=2):
            S[i + j] += P[i].T @ self.loop.Q @ P[j]
        S = (S + S.transpose(0, 2, 1)) / 2
        S *= h ** np.arange(2 * N + 1)[:, None, None]
        r = self.rest(speed, h)
        size = float(sum(np.linalg.norm(p, 2) * h**k for k, p in enumerate(P)))
        with np.errstate(over="ignore"):  # too large: nothing is proven
            rest = self.q * r * (2 * size + r)
        rest += float(sum(np.linalg.norm(s, 2) for s in S[N + 1 :]))
        return np.cumsum(S[: N + 1], axis=0), rest + self.rounding(t0 + h, size)

    def rounding(self, t: float, size: float) -> float:
        """Room for rounding in a matrix :math:`\\Phi` (an estimate, not a proof)."""
        with np.errstate(over="ignore"):  # too large: nothing is proven
            return float(4 * rounding_margin(self.loop.A, t) * self.q * np.square(1 + size))


def _lower(pieces: _Pieces, test: _SignTest, end: float, count: int, tol: float) -> float:
    """The largest time found up to which no state of the cone has an event."""
    h = end / count
    for j in range(count):
        S, rest = pieces.form(j * h, h)
        if test.negative(S, rest):
            continue
        a, b = 0.0, h
        while b - a > tol:
            c = (a + b) / 2
            a, b = (c, b) if test.negative(*pieces.form(j * h, c)) else (a, c)
        return j * h + a
    return end


def _upper(pieces: _Pieces, test: _SignTest, start: float, end: float, h: float, tol: float):
    """A time by which every state of the cone has had an event, or None. The steps are at most
    ``h`` and a twentieth of the time reached, so that a large ``end`` makes no coarser bounds."""

    def holds(t):
        S = pieces.loop.form(t)
        return test.negative(-S, pieces.rounding(t, float(np.linalg.norm(pieces.loop.flow(t), 2))))

    a, b = start, start
    while not holds(b):
        if b >= end:
            return None
        a, b = b, min(b + min(h, b / 20), end)
    while b - a > tol:
        c = (a + b) / 2
        a, b = (a, c) if holds(c) else (c, b)
    return b


# ----------------------------------------------------------------------------- successors


def _planar_hits(points, spread: float, facets) -> np.ndarray:
    """Which cones of a planar cover meet the cone spanned by ``points`` (k, 2), widened by
    ``spread``. ``facets``: those of all cones."""
    mean = points.sum(axis=0)
    size = np.linalg.norm(points, axis=1).min()
    if size <= spread or np.linalg.norm(mean) == 0:
        return np.ones(len(facets), bool)
    turn = np.stack([mean, [-mean[1], mean[0]]]) / np.linalg.norm(mean)
    a = np.arctan2(points @ turn[1], points @ turn[0])
    lo, hi = a.min(), a.max()
    near = size * np.cos((hi - lo) / 2)  # the hull stays this far from the origin
    if hi - lo >= np.pi / 2 or near <= spread:
        return np.ones(len(facets), bool)
    room = np.arcsin(spread / near) + TOUCH
    if hi - lo + 2 * room >= np.pi - TOUCH:
        return np.ones(len(facets), bool)  # too wide for the test below
    ends = np.array([lo - room, hi + room])
    dirs = np.stack([np.cos(ends), np.sin(ends)], axis=1) @ turn
    # two cones narrower than half a turn meet iff an edge of one lies in the other
    inside = (np.einsum("spn,kn->ksp", facets, dirs).min(axis=2) >= 0).any(axis=0)
    first = np.stack([facets[:, 0, 1], -facets[:, 0, 0]], axis=1)  # along the first facet
    first *= np.where(np.einsum("sn,sn->s", first, facets[:, 1]) >= 0, 1.0, -1.0)[:, None]
    normals = np.array([[-dirs[0, 1], dirs[0, 0]], [dirs[1, 1], -dirs[1, 0]]])
    return inside | (first @ normals.T >= 0).all(axis=1)


def _cone_hits(points, spread: float, facets) -> np.ndarray:
    """The same for any dimension: a linear program per cone asks for the point of the hull of
    ``points`` that lies deepest in it ((25) of the source)."""
    from scipy.optimize import linprog

    values = np.einsum("spn,kn->spk", facets, points)
    room = spread + TOUCH * (1 + np.abs(points).max())
    out = (values.max(axis=2) >= -room).all(axis=1)
    k = len(points)
    for s in np.flatnonzero(out):
        if (values[s] >= -room).all(axis=0).any():
            continue  # one of the points lies in the cone
        A = np.hstack([-values[s], np.ones((len(values[s]), 1))])
        best = linprog(
            np.r_[np.zeros(k), -1.0], A_ub=A, b_ub=np.zeros(len(A)),
            A_eq=[np.r_[np.ones(k), 0.0]], b_eq=[1.0], bounds=[(0, None)] * k + [(None, None)],
        )  # fmt: skip
        out[s] = best.status != 0 or -best.fun >= -room
    return out


def _successors(pieces, cones, i: int, lower: float, upper: float, step: float) -> np.ndarray:
    """The cones that can hold the state at the next measurement, from cone ``i``: the states
    reached between ``lower`` and ``upper`` in slices of at most ``step`` ((24))."""
    facets = np.concatenate([cones.facets, -cones.facets])
    hits = _planar_hits if cones.dim == 2 else _cone_hits
    out = np.zeros(len(facets), bool)
    parts = max(1, ceil((upper - lower) / step))
    h = (upper - lower) / parts
    for f in range(parts):
        t0 = lower + f * h
        C, speed = pieces.flow(t0)
        V = np.cumsum(C * h ** np.arange(len(C))[:, None, None], axis=0)
        points = (V @ cones.generators[i].T).transpose(0, 2, 1).reshape(-1, cones.dim)
        size = float(np.abs(points).max())
        spread = pieces.rest(speed, h) + rounding_margin(pieces.loop.A, t0 + h) * (1 + size)
        out |= hits(points, spread, facets)
    return np.flatnonzero(out)


# ----------------------------------------------------------------------------- the model


@dataclass(frozen=True, eq=False)
class ConeMembership:
    """The relation between a nonzero state and the cones that contain it."""

    cones: ConeCover
    name: str = field(default="cone_membership", init=False)

    def abstract_state(self, x_c) -> int:
        """A cone that contains ``x_c``."""
        x = np.asarray(x_c, float).reshape(-1)
        if not (np.isfinite(x).all() and x.any()):
            raise ValueError("the origin and infinite states are outside the model")
        return int(self.cones.locate(x)[0])

    def contains(self, x_c, x_a) -> bool:
        """Whether ``x_c`` lies in the cone ``x_a`` (up to rounding)."""
        x = np.asarray(x_c, float).reshape(-1)
        if not (np.isfinite(x).all() and x.any()):
            return False
        q = int(np.asarray(x_a).reshape(-1)[0])
        return 0 <= q < len(self.cones) and bool(self.cones.depth(x)[0, q] >= -1e-12)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": len(self.cones)}


class _Intervals:
    """The output of a cone: its interval of waiting times, as a box."""

    __name__ = "waiting_interval"

    def __init__(self, lower, upper):
        self.lower, self.upper = lower, upper

    def __call__(self, q):
        from ..core.geometry.sets import Box

        q = int(np.asarray(q).reshape(-1)[0])
        return Box([self.lower[q]], [self.upper[q]])


@dataclass(frozen=True, eq=False)
class ConeModel:
    """The finite model of :func:`cone_model`. ``lower``, ``upper``: bounds on the waiting time
    per cone; ``successors``: per cone the numbers of the cones at the next measurement;
    ``parameters``: how it was computed."""

    loop: HeldLinearLoop
    cones: ConeCover
    lower: np.ndarray
    upper: np.ndarray
    successors: tuple
    parameters: dict

    @property
    def n_states(self) -> int:
        """:math:`q`, the number of cones."""
        return len(self.cones)

    @property
    def precision(self) -> float:
        """:math:`\\epsilon = \\max_s (\\bar\\tau_s - \\underline\\tau_s)`: the model
        approximately simulates the waiting times with this error (Thm. 3)."""
        return float((self.upper - self.lower).max())

    def interval_of(self, x) -> tuple[float, float]:
        """Bounds on the waiting time after measuring the state ``x``."""
        q = ConeMembership(self.cones).abstract_state(x)
        return float(self.lower[q]), float(self.upper[q])

    def average_waiting_time(self) -> tuple[float, float]:
        """Bounds on the long-run average time between two measurements, for every initial state:
        the smallest average of ``lower`` and the largest average of ``upper`` over the cycles of
        the model. A run of the loop is a run of the model, and a long run of a finite graph splits
        into cycles and a rest of bounded length [elementary]; the same argument is used in
        `gleizer2021computing`, Prop. 1."""
        s = np.repeat(np.arange(self.n_states), [len(p) for p in self.successors])
        t = np.concatenate(self.successors)
        low = smallest_mean_cycle(s, t, self.lower[s], self.n_states).value
        high = largest_mean_cycle(s, t, self.upper[s], self.n_states).value
        return float(low), float(high)

    def finite_transitions(self):
        """The model as :class:`ddma.core.ExplicitTransitions` with one input."""
        from ..core import ExplicitTransitions

        ptr = np.concatenate([[0], np.cumsum([len(s) for s in self.successors])])
        return ExplicitTransitions(
            np.ones((self.n_states, 1), bool),
            ptr.astype(np.int64),
            np.concatenate(self.successors).astype(np.int64),
        )

    def as_system(self):
        """The loop from one measurement to the next as a discrete-time system: state
        :math:`x \\ne 0`, output :math:`\\tau(x)`. By the bounds of the model a step lasts at least
        ``lower.min()`` and at most ``upper.max()``, so its time domain is an
        :class:`~ddma.core.EventTime` although the source has no shortest and no longest wait."""
        from ..core import DiscreteTimeSystem
        from ..core.geometry.sets import Box, FiniteSet
        from ..core.system.timedomain import EventTime

        lo, hi = float(self.lower.min()), float(self.upper.max())
        # by upper[s] the event of a state in cone s has come, so no first event is passed over
        look = dict(longest=hi, resolution=1000, also=np.unique(self.upper))

        def wait(x):
            t = self.loop._events(x, **look)[0].reshape(-1, 1)
            return t[0] if np.ndim(x) <= 1 else t

        return DiscreteTimeSystem(
            dynamics=lambda x, u, w: self.loop._events(x, **look)[1],
            state_space=NonzeroStates(self.loop.n),
            input_space=FiniteSet([[0.0]]),
            output_space=Box([lo], [hi]),
            output_map=wait,
            time=EventTime(shortest=lo, longest=hi, condition=self.loop.describe()),
            name="T_measurements",
        )

    def as_abstraction(self):
        """The record: the loop is simulated by the model, and the waiting time lies in the
        interval of the cone (Lemma 1 and Thm. 3 of the source; stated here with sets as outputs,
        which says more than one error :attr:`precision` for all cones)."""
        from ..core import Abstraction, Method
        from ..core.geometry.sets import BoxSubsets
        from ..core.relation.relations import OutputInclusion, Relation
        from ..core.system.systems import FiniteTransitionSystem

        concrete = self.as_system()
        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=BoxSubsets(concrete.output_space),
            output_map=_Intervals(self.lower, self.upper), time=concrete.time, name="T_cones",
        )  # fmt: skip
        relation = Relation(
            "simulation", "concrete", OutputInclusion(), witness=ConeMembership(self.cones)
        )
        sources = (
            Citation(PAPER, "Lemmas 1 and 2, Thms. 1 and 3, (24), (25)"),
            Citation(CHAPTER, "Remark 10.5 (a longest wait)"),
        )
        assumptions = (
            Assumption("known_model", "A, B K and Q are exact and there is no disturbance"),
            Assumption(
                "solver",
                "matrix exponentials, eigenvalues and linear programs are computed in floating "
                "point with margins that are estimates, not proofs",
                certified=False,
            ),
        )
        g = Guarantee(
            RelationHolds(relation), assumptions=assumptions, sources=sources, results=(THEORY,),
            note=f"{self.n_states} cones, waiting time known up to {self.precision:.3g}",
        )  # fmt: skip
        method = Method(
            "ddma.methods.event_cones", sources, {"n_states": self.n_states, **self.parameters}
        )
        return Abstraction(concrete, abstract, relation, (g,), method)

    def timed_automaton(self, digits: int = 3, event: str = "measure", clock: str = "c",
                        initial=None):  # fmt: skip
        """The timed automaton of the source (Sec. IV-B): location ``R1`` to ``Rq`` per cone, one
        clock that is set back at each measurement, and an edge to each successor that may be taken
        while the clock lies in the interval of the cone.

        The bounds are rounded outward to ``digits`` decimals, because the number of clock regions
        grows with them. The source also bounds the clock in each location ("forced to leave at
        :math:`\\bar\\tau_s`"). Here the guards do this: a run that waits longer has no edge
        left, and only endless runs count [elementary]. ``initial``: numbers of the cones of the
        first state (default all)."""
        from .timed_automata import ClockConstraint, TimedAutomaton, TimedEdge

        unit = 10 ** int(digits)
        # the shortest decimal of each number, so that a cap of 0.3 stays 0.3
        lo = [Fraction(floor(Fraction(repr(float(t))) * unit), unit) for t in self.lower]
        hi = [Fraction(ceil(Fraction(repr(float(t))) * unit), unit) for t in self.upper]
        names = tuple(f"R{q + 1}" for q in range(self.n_states))
        edges = []
        for q, succ in enumerate(self.successors):
            guard = ClockConstraint(">=", clock=clock, value=lo[q])
            guard = guard & ClockConstraint("<=", clock=clock, value=hi[q])
            edges += [TimedEdge(names[q], names[p], event, guard, clock) for p in succ]
        first = range(self.n_states) if initial is None else np.atleast_1d(initial)
        return TimedAutomaton(
            names, tuple(names[int(q)] for q in first), (clock,), tuple(edges),
            name="measurements",
        )  # fmt: skip


def _check_origin(pieces: _Pieces, start: float, end: float, slice_length: float) -> None:
    """Raise when some state may be at the origin at an event, where no cone describes it."""
    count = max(int(np.ceil((end - start) / slice_length)), 1)
    h = (end - start) / count
    for j in range(count):
        C, speed = pieces.flow(start + j * h)
        moved = sum(np.linalg.norm(c, 2) * h**k for k, c in enumerate(C[1:], 1))
        if np.linalg.svd(C[0], compute_uv=False)[-1] <= moved + pieces.rest(speed, h) + TOUCH:
            raise ValueError(
                "a state may be at the origin when it is measured, and the model does not cover "
                "the origin; this can not happen when the lower right block of Q is positive "
                "definite (a shorter slice_length can help)"
            )


def cone_model(
    loop: HeldLinearLoop,
    cones: ConeCover,
    longest: float | None = None,
    *,
    pieces: int = 100,
    order: int = 5,
    tol: float = 1e-6,
    slice_length: float = 0.01,
) -> ConeModel:
    """The finite model of the waiting times of ``loop`` on ``cones`` (module docstring).

    - ``longest`` (:math:`\\bar\\sigma`): the times up to here are looked at; default ``loop.cap``.
      An error is raised when some cone has no proven event by then and the loop has no ``cap``
      (more cones, more pieces or a longer time can help; some loops have states that never
      trigger);
    - ``pieces`` (:math:`l`), ``order`` (:math:`N_{conv}`): pieces of the time up to ``longest``
      and degree of the polynomials for the lower bounds;
    - ``tol``: the bounds are searched up to this time;
    - ``slice_length``: longest slice of time for the reachable states."""
    if cones.dim != loop.n:
        raise ValueError(f"cones for {cones.dim} state variables, the loop has {loop.n}")
    end = loop.cap if longest is None else float(longest)
    if end is None:
        raise ValueError("say up to which time to look for events (longest)")
    if loop.cap is not None and end < loop.cap:
        raise ValueError("longest must not be shorter than the cap of the loop")
    end = end if loop.cap is None else loop.cap
    if not (0 < end < np.inf and tol > 0 and slice_length > 0):
        raise ValueError("longest, tol and slice_length must be positive numbers")
    if int(pieces) < 1 or int(order) < 1:
        raise ValueError("pieces and order must be at least 1")
    flow, h = _Pieces(loop, order), end / int(pieces)
    half = len(cones) // 2
    lower, upper = np.empty(half), np.empty(half)
    succ = []
    for i in range(half):
        test = _SignTest(cones.generators[i], cones.facets[i])
        lower[i] = _lower(flow, test, end, int(pieces), tol)
        if lower[i] <= 0:
            raise ValueError(f"no time without an event was proven for cone {i}; try more pieces")
        late = _upper(flow, test, lower[i], end, h, tol)
        if late is None:
            if loop.cap is None:
                raise ValueError(
                    f"no event was proven by the time {end:g} for cone {i}: take a longer time, "
                    "more cones, more pieces, or a loop with a cap"
                )
            late = end
        upper[i] = late
        succ.append(_successors(flow, cones, i, lower[i], upper[i], float(slice_length)))
    if np.linalg.eigvalsh(loop.Q[loop.n :, loop.n :]).min() <= 0:
        # else the condition holds at the origin, so the event comes before it (R-0277, item 6)
        _check_origin(flow, lower.min(), upper.max(), float(slice_length))
    # -x behaves as x: the other half of the cones is the mirror image
    q = 2 * half
    mirrored = [np.sort((s + half) % q) for s in succ]
    return ConeModel(
        loop, cones, np.tile(lower, 2), np.tile(upper, 2), tuple(succ + mirrored),
        {"longest": end, "pieces": int(pieces), "order": int(order), "tol": float(tol),
         "slice_length": float(slice_length)},
    )  # fmt: skip
