"""Certificate functions found on whole recorded runs, for one new run (R-0322; Rickard, Abate and
Margellos 2026, `rickard2026datadriven`).

The system is unknown. :math:`N` runs of :math:`T` steps were recorded, from first states drawn
independently from one law. A function :math:`V` explains a good run when it changes slowly enough
along it (:class:`RunCertificate`): it is low where runs begin, high on the sets to avoid, and
cannot climb from low to high within :math:`T` steps. The facts about the sets are proven for every
state; the change along a run is checked run by run. With confidence :math:`1 - \\beta` over the
recorded runs, one new run is explained, and so good, with probability at least :math:`1 -
\\varepsilon`.

Three ways to the number :math:`\\varepsilon`:

- :func:`find_run_certificate`: a polynomial. Pick-to-Learn (`paccagnan2025pick`, Theorems 1
  and 2) begins without runs, adds the run that is explained worst, solves a linear program for
  those that were added, and so on. All runs are used, and :math:`\\varepsilon` depends on how many
  were added (:func:`~ddma.core.compression_bound`);
- :func:`train_run_certificate`: a small network by the subgradient method of the source
  (Algorithms 1 and 2);
- :func:`check_run_certificate`: a function that was chosen *without* these runs, for example on
  other ones. The runs it doesn't explain are counted.

Every result carries :attr:`FoundRunCertificate.count`, the plain count of good runs. It is the
better number: a run that is explained is good, so the count never has more bad runs."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import (
    Box,
    CertificateNotProven,
    Citation,
    ConstrainedZonotope,
    Ellipsoid,
    PolynomialFunction,
    Polytope,
    ProductSet,
    RunCount,
    RunGoal,
    Zonotope,
    as_runs,
    compression_bound,
    count_bound,
    count_runs,
)
from ..core.certificate.whole_runs import flat_sets, inside, new_run_guarantee
from ..numerics.polynomials import Polynomial, polynomial_variables
from .neural_network import NeuralNetwork

__all__ = [
    "FoundRunCertificate",
    "RunCertificate",
    "check_run_certificate",
    "find_run_certificate",
    "train_run_certificate",
]

SOURCE = "rickard2026datadriven"
PICK = "paccagnan2025pick"
COMPRESSION = "campi2023compression"


# ------------------------------------------------------------------------- facts about sets
def _value_bounds(V, lo, hi) -> tuple:
    if hasattr(V, "bounds"):
        a, b = V.bounds(lo, hi)
    else:
        a, b = V.box_bounds(lo, hi)
    return np.asarray(a, float).reshape(-1), np.asarray(b, float).reshape(-1)


def _values(V, X) -> np.ndarray:
    P = X.reshape(-1, X.shape[-1])
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(V(P), float).reshape(X.shape[:-1])


def _hull(S) -> Box:
    return S if isinstance(S, Box) else S.box_hull()


def _convex(S) -> bool:
    """Whether the set is known to be convex."""
    if isinstance(S, ProductSet):
        return all(map(_convex, S.factors))
    return isinstance(S, (Box, ConstrainedZonotope, Ellipsoid, Polytope, Zonotope))


def _pieces(lo, hi, without) -> tuple:
    """The box, cut along the faces of the boxes in ``without``: then no small box lies across the
    border of two of them. One piece when there would be too many."""
    axes = []
    for j, (a, b) in enumerate(zip(lo, hi)):
        faces = [v for W in without if isinstance(W, Box) for v in (W.lo[j], W.hi[j]) if a < v < b]
        axes.append(np.unique([a, *faces, b]) if b > a else np.array([a, b]))
    if np.prod([float(len(e) - 1) for e in axes]) > 4096:
        return lo[None], hi[None]
    ends = [np.stack(np.meshgrid(*part, indexing="ij"), axis=-1).reshape(-1, len(lo))
            for part in ([e[:-1] for e in axes], [e[1:] for e in axes])]  # fmt: skip
    return ends[0], ends[1]


def _corners(lo, hi) -> np.ndarray:
    pick = np.array(list(itertools.product([False, True], repeat=lo.shape[1])))
    return np.where(pick[None], hi[:, None, :], lo[:, None, :])


def least_value(V, S, without=(), *, sign: float = 1.0, tol: float = 1e-3,
                max_boxes: int = 20_000, level: float = np.nan) -> tuple:  # fmt: skip
    """``(low, x)``: a proven lower bound of ``sign`` times :math:`V` on the box around the set
    ``S``, without the convex sets ``without``, and the best point seen (None: none).

    Boxes are halved, those with the lowest bounds first, until the bound is within ``tol`` of a
    value that is taken, or ``max_boxes`` boxes were used, or it is known on which side of
    ``level`` the least value lies."""
    if not all(map(_convex, without)):
        raise ValueError("a target must be convex, or a list or union of convex sets")
    box = _hull(S)
    lo, hi = np.array(box.lo, float)[None], np.array(box.hi, float)[None]
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("the sets must be bounded")
    side = np.where(hi[0] > lo[0], hi[0] - lo[0], 1.0)
    lo, hi = _pieces(lo[0], hi[0], without)

    def low(lo, hi):
        a, b = _value_bounds(V, lo, hi)
        out = a if sign > 0 else -b
        return np.where(np.isnan(out), -np.inf, out)  # an overflow bounds nothing

    def keep(lo, hi):
        out = np.zeros(len(lo), bool)
        for W in without:  # a convex set holds a box when it holds the corners
            C = _corners(lo, hi)
            held = np.asarray(W.contains(C.reshape(-1, lo.shape[1])), bool)
            out |= held.reshape(C.shape[:2]).all(axis=1)
        return ~out

    k = keep(lo, hi)
    lo, hi = lo[k], hi[k]
    if not len(lo):
        return np.inf, None
    bound, taken, at, used = low(lo, hi), np.inf, None, 1
    while True:
        mid = 0.5 * (lo + hi)
        free = ~inside(without, mid) if without else np.ones(len(mid), bool)
        if free.any():
            here = np.where(free, sign * _values(V, mid), np.inf)
            i = int(np.argmin(here))
            if here[i] < taken:
                taken, at = float(here[i]), mid[i]
        least = float(bound.min())
        if taken - least <= tol or used >= max_boxes or least >= level or taken < level:
            return least, at
        worst = np.argsort(bound, kind="stable")[: max(1, min(256, len(bound) // 4))]
        cut = np.argmax((hi[worst] - lo[worst]) / side, axis=1)
        rows = np.arange(len(worst))
        lo2, hi2 = lo[worst].copy(), hi[worst].copy()
        lo2[rows, cut] = hi1 = mid[worst][rows, cut]
        up = hi[worst].copy()
        up[rows, cut] = hi1
        new_lo, new_hi = np.vstack([lo[worst], lo2]), np.vstack([up, hi2])
        k = keep(new_lo, new_hi)
        new_lo, new_hi = new_lo[k], new_hi[k]
        used += len(new_lo)
        lo = np.vstack([np.delete(lo, worst, axis=0), new_lo])
        hi = np.vstack([np.delete(hi, worst, axis=0), new_hi])
        bound = np.r_[np.delete(bound, worst), low(new_lo, new_hi)] if len(new_lo) else np.delete(
            bound, worst)  # fmt: skip
        if not len(lo):
            return np.inf, None


# ------------------------------------------------------------------------------ the function
@dataclass(frozen=True, eq=False)
class RunCertificate:
    """A function :math:`V` that explains good runs of the :class:`~ddma.core.RunGoal` ``goal`` that
    begin in ``start`` (`rickard2026datadriven`, Propositions 1 to 3).

    Proven for every state when it is made (:meth:`of`; for a network up to the rounding of its
    values, about 1e-14): :math:`V \\le a` on ``start``
    (``start_high``), :math:`V \\ge b` on the sets to avoid (``avoid_low``), and
    :math:`V > -\\delta` in the state set outside the target (``delta``, only with a target).

    A run is **explained** (:meth:`explains`) when

    - without a target, every step has :math:`V(x(k+1)) - V(x(k)) < (b - a) / T`;
    - with a target, every step before :math:`k_G`, the first time with :math:`V \\le -\\delta`, has
      :math:`V(x(k+1)) - V(x(k)) < -(a + \\delta) / T`, and with sets to avoid every later step has
      :math:`V(x(k+1)) - V(x(k)) < (b + \\delta) / T`;
    - it begins in ``start`` and stays in the state set of the goal.

    Then the run is good. The source asks for :math:`V > 0` outside the state set instead of the
    last line, which is not enough after :math:`k_G` (R-0323, new, proof not public)."""

    V: Any
    start: tuple
    goal: RunGoal
    start_high: float
    avoid_low: float = np.inf
    delta: float = np.nan

    @classmethod
    def of(cls, V, start, goal: RunGoal, *, accuracy: float = 1e-3,
           max_boxes: int = 20_000) -> RunCertificate:  # fmt: skip
        """With proven numbers :math:`a, b, \\delta` for ``V``: a
        :class:`~ddma.core.PolynomialFunction`, a
        :class:`~ddma.methods.neural_network.NeuralNetwork` or any function with ``bounds(lo, hi)``
        on boxes.

        The proof halves boxes until the numbers are off by at most ``accuracy`` times the
        difference of :math:`V` between the sets, or ``max_boxes`` were used; they hold in
        any case. Raises
        :class:`~ddma.core.CertificateNotProven` when :math:`V` does not separate the sets."""
        start = flat_sets(start)
        if not start:
            raise ValueError("give at least one set of first states")
        if goal.target and goal.state_set is None:
            raise ValueError("a goal with a target needs a bounded state set")
        # how far apart the levels of the sets are, by some points; the proof is this accurate
        top = max(_values(V, _grid(S, 200)).max(initial=-np.inf) for S in start)
        others = [_grid(S, 200) for S in goal.avoid]
        if goal.target:
            others += [_grid(S, 200, goal.target) for S in flat_sets(goal.state_set)]
        gaps = [abs(_values(V, P).min() - top) for P in others if len(P)]
        tol = accuracy * min((float(g) for g in gaps if np.isfinite(g)), default=0.0)
        options = {"tol": tol, "max_boxes": max_boxes}
        a = -min(least_value(V, S, sign=-1.0, **options)[0] for S in start)
        b = min((least_value(V, S, **options)[0] for S in goal.avoid), default=np.inf)
        delta = np.nan
        if goal.target:
            low = min(least_value(V, S, goal.target, **options)[0]
                      for S in flat_sets(goal.state_set))  # fmt: skip
            delta = -float(np.nextafter(low, -np.inf))
            if not b > -delta or not np.isfinite(delta):
                raise CertificateNotProven("V is not low in the target only")
        if not np.isfinite(a) or np.isnan(b) or not b > a:
            raise CertificateNotProven(f"V is up to {a:g} on the start and from {b:g} to avoid")
        return cls(V, start, goal, float(a), float(b), delta)

    def excess(self, runs) -> np.ndarray:
        """Per run how much its worst step is above what is allowed; negative for a run whose steps
        are all fine, infinite for one that leaves the finite numbers."""
        X, T = as_runs(runs, self.goal.steps), self.goal.steps
        v = _values(self.V, np.where(np.isfinite(X), X, 0.0))
        rise = np.diff(v, axis=1)
        if self.goal.target:
            low = v <= -self.delta
            first = np.where(low.any(axis=1), low.argmax(axis=1), T)
            before = np.arange(T)[None] < first[:, None]
            fall = -(self.start_high + self.delta) / T
            later = (self.avoid_low + self.delta) / T
            out = np.max(rise - np.where(before, fall, later), axis=1)
        elif self.goal.avoid:
            out = np.max(rise, axis=1) - (self.avoid_low - self.start_high) / T
        else:
            out = np.full(len(X), -np.inf)
        return np.where(np.all(np.isfinite(X), axis=(1, 2)) & ~np.isnan(out), out, np.inf)

    def explains(self, runs) -> np.ndarray:
        """Per run whether it is explained. The goal itself is checked too, so an explained run is
        good whatever the rounding of the values of :math:`V` does."""
        X = as_runs(runs, self.goal.steps)
        return (self.excess(X) < 0) & inside(self.start, X[:, 0]) & self.goal.met(X)


@dataclass(frozen=True, eq=False)
class FoundRunCertificate:
    """A :class:`RunCertificate` and what the recorded runs say about it.

    - ``used``: numbers of the runs that the search used; ``missed``: numbers of the others that are
      not explained;
    - ``risk``: with confidence :math:`1 - \\beta` a new run is not explained with at most this
      probability;
    - ``count``: the plain count for the same runs and the same :math:`\\beta`, without any
      function.
    """

    certificate: RunCertificate
    n_runs: int
    beta: float
    used: tuple
    missed: tuple
    risk: float
    count: RunCount
    how: str
    sources: tuple = field(repr=False, default=())

    @property
    def V(self):
        """The function."""
        return self.certificate.V

    @property
    def guarantee(self):
        """The statement about one new run as a :class:`~ddma.core.Guarantee`."""
        goal = self.certificate.goal
        note = (
            f"{self.how}; {len(self.used)} runs used, {len(self.missed)} others not explained; "
            f"the plain count gives {self.count.risk:.4g} instead of {self.risk:.4g}"
        )
        return new_run_guarantee(goal, self.risk, self.beta, self.n_runs, self.sources, note)


def check_run_certificate(certificate: RunCertificate, runs, beta: float = 1e-5):
    """Count the runs that ``certificate`` does not explain. The certificate must have been chosen
    without these runs, for example on other ones (the test-set approach,
    `paccagnan2025pick`, sidebar; the limit is `clopper1934use`). Returns a
    :class:`FoundRunCertificate`."""
    X = as_runs(runs, certificate.goal.steps)
    missed = tuple(int(i) for i in np.flatnonzero(~certificate.explains(X)))
    return FoundRunCertificate(
        certificate, len(X), float(beta), (), missed, count_bound(len(missed), len(X), beta),
        count_runs(X, certificate.goal, beta), "chosen without these runs",
        (Citation(SOURCE, "Prop. 1 to 3"), Citation("clopper1934use")),
    )  # fmt: skip


# -------------------------------------------------------------------- polynomials, run by run
def _grid(S, most: int, without=()) -> np.ndarray:
    box = _hull(S)
    k = 2
    while (k + 1) ** box.lo.size <= most and k < 41:
        k += 1
    P = np.stack(np.meshgrid(*(np.linspace(a, b, k) for a, b in zip(box.lo, box.hi)),
                             indexing="ij"), axis=-1).reshape(-1, box.lo.size)  # fmt: skip
    P = P[np.asarray(S.contains(P), bool).reshape(-1)]
    if not len(P):  # all corners of the box are outside S: its middle, or some points of the box
        some = np.random.default_rng(0).uniform(box.lo, box.hi, (20_000, box.lo.size))
        P = np.vstack([0.5 * (box.lo + box.hi), some])
        P = P[np.asarray(S.contains(P), bool).reshape(-1)][:most]
    return P[~inside(without, P)]


class _Program:
    """The linear program for a polynomial and a list of runs."""

    def __init__(self, start, goal: RunGoal, degree: int, n: int, points: int, options: dict):
        self.start, self.goal, self.options = start, goal, options
        if n > 12:
            raise ValueError("at most 12 states")
        if goal.target and goal.state_set is None:
            raise ValueError("a goal with a target needs a bounded state set")
        self.powers = np.array([e for e in itertools.product(range(degree + 1), repeat=n)
                                if 0 < sum(e) <= degree])  # fmt: skip
        every = (*start, *goal.avoid, *goal.target, *flat_sets(goal.state_set))
        hulls = [_hull(S) for S in every]
        lo = np.min([b.lo for b in hulls], axis=0)
        hi = np.max([b.hi for b in hulls], axis=0)
        self.mid, self.half = 0.5 * (lo + hi), np.where(hi > lo, 0.5 * (hi - lo), 1.0)
        self.low = [_grid(S, points) for S in start]
        self.high = [_grid(S, points) for S in goal.avoid]
        self.outer = []
        if goal.target:
            self.outer = [_grid(S, points, goal.target) for S in flat_sets(goal.state_set)]

    def terms(self, X) -> np.ndarray:
        Z = (X - self.mid) / self.half
        out = np.ones((*X.shape[:-1], len(self.powers)))
        for j in range(X.shape[-1]):
            table = Z[..., j, None] ** np.arange(self.powers.max() + 1)
            out *= table[..., self.powers[:, j]]
        return out

    def polynomial(self, c, c0) -> PolynomialFunction:
        n = len(self.mid)
        z = [(v - float(m)) / float(h) for v, m, h in zip(polynomial_variables(n), self.mid,
                                                          self.half)]  # fmt: skip
        out = Polynomial(n, {(0,) * n: float(c0)})
        for e, a in zip(self.powers, c):
            one = Polynomial(n, {(0,) * n: 1})
            for v, k in zip(z, e):
                one = one * v ** int(k)
            out = out + one * float(a)
        return PolynomialFunction(Polynomial(n, {e: float(a) for e, a in out.terms.items()}))

    def solve(self, runs) -> list:
        """Candidates for a list of good runs."""
        waits = (0,) if not self.goal.target or not len(runs) else (0, 1, 2, 4, 8, 16, 32)
        found = [self._solve_one(runs, w) for w in waits]
        return [f for f in found if f is not None]

    def _solve_one(self, runs, wait: int, rounds: int = 20):
        """Variables: coefficients, the constant, the margin t, one slack per run. V is at most 0
        on the start, at least 1 on the sets to avoid, above -1 outside the target. With a target
        the run is asked to be low ``wait`` steps after it first came there."""
        from scipy.optimize import linprog

        T, C, m = self.goal.steps, len(self.powers), len(runs)
        rows, right = [], []

        def add(A, b, margin, const, slack=None):
            block = np.zeros((len(A), C + 2 + m))
            block[:, :C], block[:, C], block[:, C + 1] = A, const, margin
            if slack is not None:
                block[:, C + 2 + slack] = -1.0
            rows.append(block)
            right.append(np.broadcast_to(np.asarray(b, float), len(A)))

        add(self.terms(np.vstack(self.low)), 0.0, 0.0, 1.0)
        for P in self.high:
            add(-self.terms(P), -1.0, 0.0, -1.0)
        for P in self.outer:
            add(-self.terms(P), 1.0, 0.0, -1.0)
        for i, X in enumerate(runs):
            F = self.terms(X)
            D = np.diff(F, axis=0)
            if self.goal.target:
                g = min(T, int(inside(self.goal.target, X).argmax()) + wait)
                add(F[g : g + 1], -1.0, 1.0, 1.0, i)
                add(D[:g], -1.0 / T, 1.0, 0.0, i)
                if self.goal.avoid:
                    add(D[g:], 2.0 / T, 1.0, 0.0, i)
            elif self.goal.avoid:
                add(D, 1.0 / T, 1.0, 0.0, i)
        # first few unexplained runs, then a margin, then small coefficients (c = c+ - c-); the
        # least margin leaves room for what the points of the sets don't see
        A = np.vstack(rows)
        A = np.hstack([A, -A[:, :C]])
        cost = np.r_[np.full(C, 1e-7), 0.0, -1e-3, np.ones(m), np.full(C, 1e-7)]
        bounds = [(0, 1e3)] * C + [(None, None), (0.1 / T, 1.0 / T)] + [(0, None)] * m
        out = linprog(cost, A_ub=A, b_ub=np.concatenate(right), bounds=bounds + [(0, 1e3)] * C,
                      method="highs")  # fmt: skip
        if out.status != 0:
            return None
        V = self.polynomial(out.x[:C] - out.x[-C:], out.x[C])
        if rounds > 0 and self._cut(V):
            return self._solve_one(runs, wait, rounds - 1)
        try:
            return RunCertificate.of(V, self.start, self.goal, **self.options)
        except CertificateNotProven:
            return None

    def _cut(self, V) -> bool:
        """Add the points of the sets where V breaks a condition by more than a little."""
        found = False
        wanted = [(S, (), -1.0, 0.0, self.low) for S in self.start]
        wanted += [(S, (), 1.0, 1.0, self.high) for S in self.goal.avoid]
        if self.goal.target:
            sets = flat_sets(self.goal.state_set)
            wanted += [(S, self.goal.target, 1.0, -1.0, self.outer) for S in sets]
        for S, without, sign, level, points in wanted:
            low, x = least_value(V, S, without, sign=sign, tol=0.01, max_boxes=20000,
                                 level=level - 0.02)  # fmt: skip
            if x is not None and sign * float(_values(V, x[None])[0]) < level - 0.02:
                points.append(x[None])
                found = True
        return found

    def learn(self, runs) -> RunCertificate | None:
        """The candidate that explains most runs of the list, then the one with the least excess.
        It depends on the list only."""
        best, key = None, None
        for c in self.solve(runs):
            e = np.sort(c.excess(runs))[::-1] if len(runs) else np.zeros(1)
            k = (int(np.sum(~c.explains(runs))) if len(runs) else 0, float(e[0]))
            if key is None or k < key:
                best, key = c, k
        return best


def _worst(score, X, left) -> int:
    """The run left with the largest score; equal ones by their numbers, never by their place."""
    at = np.flatnonzero(left)
    top = at[score[at] == score[at].max()]
    if len(top) > 1:
        flat = X[top].reshape(len(top), -1)
        top = top[np.lexsort(flat.T[::-1])]
    return int(top[0])


def find_run_certificate(
    runs, start, goal: RunGoal, *, degree=2, beta: float = 1e-5, most: int = 100,
    points: int = 200, **options,
) -> FoundRunCertificate:  # fmt: skip
    """A polynomial that explains the recorded runs, and the chance that it explains a new one.

    Pick-to-Learn (`paccagnan2025pick`): the function for no runs comes first. While a run
    is not explained, the worst one joins the list and a linear program finds the function for the
    list. It ends when all other good runs are explained, or after ``most`` runs; those still not
    explained, and the bad ones, count like runs of the list (their Theorem 2,
    `campi2023compression`, Theorem 17).

    ``runs``: :math:`N` independent runs, as in :func:`~ddma.core.as_runs`. ``start``: a set or a
    list of sets that all first states lie in. ``goal``: the :class:`~ddma.core.RunGoal`; its sets
    must be bounded. ``degree``: of the polynomial, or several, for example ``(2, 4)``: then each
    gets an equal share of :math:`\\beta` and the best result is returned. Choosing the degree by
    trying on the same runs without this share breaks the guarantee. ``points``: about how many
    points per set the linear program sees. ``options``: ``accuracy`` and ``max_boxes`` for
    :meth:`RunCertificate.of`.

    Raises :class:`~ddma.core.CertificateNotProven` when no function separates the sets; this says
    nothing about the system. Needs SciPy."""
    X = as_runs(runs, goal.steps)
    start = flat_sets(start)
    if not start:
        raise ValueError("give at least one set of first states")
    degrees = tuple(int(d) for d in np.atleast_1d(degree))
    if min(degrees) < 1 or int(most) < 0:
        raise ValueError("degree must be at least 1 and most at least 0")
    share, best, good = float(beta) / len(degrees), None, goal.met(X)
    for d in degrees:
        program = _Program(start, goal, d, X.shape[2], int(points), options)
        # a bad run is never explained: it counts, but it can't teach anything
        used, left, c = [], good.copy(), None
        while True:
            new = program.learn(X[used])
            c = c if new is None else new  # the last one that was proven
            score = np.full(len(X), np.inf) if c is None else c.excess(X)
            open_ = left & (True if c is None else ~c.explains(X))
            # hopeless when hardly any run of the list itself is explained; every reason to end
            # depends on the list only
            lost = 0 if c is None or not used else int(np.sum(~c.explains(X[used])))
            hopeless = len(used) >= 8 and lost > 0.9 * len(used)
            if not open_.any() or len(used) >= int(most) or hopeless:
                break
            i = _worst(score, X, open_)
            used.append(i)
            left[i] = False
        if c is None:
            continue
        missed = tuple(int(i) for i in np.flatnonzero(open_ | ~good))
        risk = compression_bound(len(used) + len(missed), len(X), share)
        if best is None or risk < best.risk:
            best = FoundRunCertificate(
                c, len(X), float(beta), tuple(used), missed, risk, count_runs(X, goal, beta),
                f"polynomial of degree {d}, found run by run",
                (Citation(SOURCE, "Prop. 1 to 3"), Citation(PICK, "Thm. 1 and 2"),
                 Citation(COMPRESSION, "Thm. 4 and 17")),
            )  # fmt: skip
    if best is None:
        raise CertificateNotProven(f"no polynomial of degree {degree} separates the sets")
    return best


# --------------------------------------------------------------- networks, by subgradient steps
class _Net:
    """A network with sigmoid layers as one vector of parameters."""

    def __init__(self, sizes, mid, half):
        self.sizes, self.mid, self.half = tuple(sizes), mid, half
        self.shapes = [((b, a), (b,)) for a, b in zip(sizes, sizes[1:])]
        self.size = sum(b * a + b for a, b in zip(sizes, sizes[1:]))

    def split(self, p):
        out, at = [], 0
        for (b, a), _ in self.shapes:
            out.append((p[at : at + a * b].reshape(b, a), p[at + a * b : at + a * b + b]))
            at += a * b + b
        return out

    def network(self, p) -> NeuralNetwork:
        """The same function of the state itself (the layers above see scaled states)."""
        layers = self.split(p)
        W, b = layers[0]
        first = W / self.half
        weights = [first] + [w for w, _ in layers[1:]]
        biases = [b - first @ self.mid] + [c for _, c in layers[1:]]
        return NeuralNetwork(weights, biases, activation="sigmoid")

    def forward(self, p, X) -> list:
        tape = [(X - self.mid) / self.half]
        layers = self.split(p)
        for k, (W, b) in enumerate(layers):
            y = tape[-1] @ W.T + b
            tape.append(y if k == len(layers) - 1 else 0.5 + 0.5 * np.tanh(0.5 * y))
        return tape

    def values(self, p, X) -> np.ndarray:
        shape = X.shape[:-1]
        return self.forward(p, X.reshape(-1, X.shape[-1]))[-1].reshape(shape)

    def gradients(self, p, X) -> np.ndarray:
        """Per point the gradient of the value with respect to the parameters."""
        tape, layers = self.forward(p, X), self.split(p)
        g, parts = np.ones((len(X), 1)), []
        for k in range(len(layers) - 1, -1, -1):
            if k < len(layers) - 1:
                s = tape[k + 1]
                g = g * s * (1.0 - s)
            parts.append((g[:, :, None] * tape[k][:, None, :]).reshape(len(X), -1))
            parts.append(g)
            g = g @ layers[k][0]
        return np.hstack([a for k in range(len(parts) - 2, -1, -2) for a in parts[k : k + 2]])

    def along(self, p, d, X) -> np.ndarray:
        """Per point the product of :meth:`gradients` with the direction ``d``."""
        tape, layers = self.forward(p, X), self.split(p)
        t = np.zeros_like(tape[0])
        for k, ((W, _), (dW, db)) in enumerate(zip(layers, self.split(d))):
            t = t @ W.T + tape[k] @ dW.T + db
            if k < len(layers) - 1:
                t = t * tape[k + 1] * (1.0 - tape[k + 1])
        return t[:, 0]


class _Loss:
    """The losses of the source: one of the sets, one per run."""

    def __init__(self, net: _Net, X, start, goal: RunGoal, points: int, margin: float):
        self.net, self.X, self.goal, self.margin = net, X, goal, margin
        self.low = np.vstack([_grid(S, points) for S in start])
        high = [_grid(S, points) for S in goal.avoid]
        self.high = np.vstack(high) if high else None
        self.outer = self.edge = self.middle = None
        if goal.target:
            sets = flat_sets(goal.state_set)
            self.outer = np.vstack([_grid(S, points, goal.target) for S in sets])
            hull = [_hull(S) for S in sets]
            lo, hi = np.min([b.lo for b in hull], axis=0), np.max([b.hi for b in hull], axis=0)
            on = np.any((self.outer == lo) | (self.outer == hi), axis=1)
            self.edge = self.outer[on]
            self.middle = np.array([0.5 * (b.lo + b.hi) for b in map(_hull, goal.target)])

    def of_sets(self, p) -> tuple:
        """Value and gradient of the loss that has nothing to do with the runs."""
        total, grad = 0.0, np.zeros(self.net.size)
        wanted = [(self.low, 1.0, -self.margin), (self.high, -1.0, self.margin)]
        # delta = 1; the last two only give V its shape: high on the edge of the state set, as the
        # source asks, and low in the middle of the target. Without them a constant V is a trap
        wanted += [(self.outer, -1.0, self.margin - 1.0), (self.edge, -1.0, self.margin),
                   (self.middle, 1.0, -1.0 - 3.0 * self.margin)]  # fmt: skip
        for P, sign, level in wanted:
            if P is None or not len(P):
                continue
            over = sign * (self.net.values(p, P) - level)
            bad = over > 0
            if bad.any():
                weight = 10.0 / len(P)
                total += weight * float(over[bad].sum())
                grad += weight * sign * self.net.gradients(p, P[bad]).sum(axis=0)
        return total, grad

    def apart(self, p) -> bool:
        """Whether V is clearly lower on the start than on the sets to avoid."""
        if self.high is None:
            return True
        low, high = self.net.values(p, self.low).max(), self.net.values(p, self.high).min()
        return bool(high - low > self.margin)

    def of_runs(self, p) -> tuple:
        """Per run ``steps`` times the loss before it is cut off at 0, and a function for its
        gradients, or for their products with a direction."""
        X, T, net = self.X, self.goal.steps, self.net
        v = net.values(p, X)
        rise = np.diff(v, axis=1)
        lows = net.values(p, self.low)
        i_low = self.low[int(lows.argmax())][None]
        a = float(lows.max())
        if self.high is not None:
            highs = net.values(p, self.high)
            i_high, b = self.high[int(highs.argmin())][None], float(highs.min())
        if self.goal.target:
            outs = net.values(p, self.outer)
            i_out = self.outer[int(outs.argmin())][None]
            delta = self.margin - float(outs.min())  # room for what the points don't see
            is_low = v <= -delta
            first = np.where(is_low.any(axis=1), is_low.argmax(axis=1), T)
            before = np.arange(T)[None] < first[:, None]
            later = (b + delta - 2.0 * self.margin) / T if self.high is not None else np.inf
            over = rise - np.where(before, -(a + delta) / T, later)
        else:
            over = rise - (b - a - self.margin) / T
        k = over.argmax(axis=1)
        rows = np.arange(len(X))

        def gradient(which, d=None):
            def of(P):
                return net.gradients(p, P) if d is None else net.along(p, d, P)[:, None]

            i, j = rows[which], k[which]
            g = T * (of(X[i, j + 1]) - of(X[i, j]))
            g_b = of(i_high) if self.high is not None else 0.0
            if self.goal.target:
                g = g + np.where(before[i, j][:, None], of(i_low) - of(i_out), of(i_out) - g_b)
            else:
                g = g + of(i_low) - g_b
            return g if d is None else g[:, 0]

        return T * over[rows, k], gradient


class _Adam:
    """The usual step sizes per parameter, from the size of the last gradients."""

    def __init__(self, size: int, rate: float):
        self.m, self.v, self.k, self.rate = np.zeros(size), np.zeros(size), 0, rate

    def step(self, g) -> np.ndarray:
        self.k += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        a, b = self.m / (1 - 0.9**self.k), self.v / (1 - 0.999**self.k)
        return self.rate * a / (np.sqrt(b) + 1e-8)


def _subgradient_steps(loss: _Loss, p, left, adam: _Adam, iterations: int):
    """Algorithm 1 of the source on the runs ``left``: parameters and the runs that shaped them.
    Whether it goes on depends on these runs only."""
    chosen: list = []
    best, best_loss = p, np.inf
    for _ in range(iterations):
        s, g_sets = loss.of_sets(p)
        over, gradient = loss.of_runs(p)
        if chosen:
            top = chosen[int(np.argmax(over[chosen]))]
            now = s + max(0.0, float(over[top]))
            if now < best_loss:
                best, best_loss = p, now
            if now <= 0.0:
                break
            g_top = gradient([top])[0] + g_sets if over[top] > 0 else g_sets
            others = np.flatnonzero(left & (over >= over[top]) & (over > 0))
            others = others[~np.isin(others, chosen)]
            g = g_top
            if len(others):  # the worst one that pulls the other way
                against = others[gradient(others, g_top) + g_sets @ g_top <= 0]
                if len(against):
                    chosen.append(int(against[np.argmax(over[against])]))
                    best, best_loss = p, np.inf  # the losses before were of fewer runs
                    g = gradient(chosen[-1:])[0] + g_sets
        else:
            i = int(np.argmax(np.where(left, over, -np.inf)))
            chosen.append(i)
            g = gradient([i])[0] + g_sets if over[i] > 0 else g_sets
        p = p - adam.step(g)
    return best, sorted(chosen)


def train_run_certificate(
    runs, start, goal: RunGoal, *, hidden=(5, 5), beta: float = 1e-5, seed: int = 0,
    rate: float = 0.02, iterations: int = 1000, rounds: int = 200, points: int = 400,
    margin: float = 0.05, **options,
) -> FoundRunCertificate:  # fmt: skip
    """A network with sigmoid layers that explains the runs, by the subgradient method of
    `rickard2026datadriven`, Algorithms 1 and 2.

    Algorithm 1 follows the run with the largest loss among those it has chosen, and chooses another
    run when that one is worse and pulls the other way. Algorithm 2 sets the chosen runs aside and
    begins again from there, until all runs that are left are explained; the size for
    :func:`~ddma.core.compression_bound` is the number of runs set aside. A run that was never
    chosen has no influence on the function, and this is what the bound needs. As in the source the
    steps are those of Adam. Unlike in the source, bad runs are counted at once and never
    chosen, the facts about the sets are proven for every
    state at the end, and runs that they leave unexplained count as well.

    ``hidden``: widths of the layers; ``seed``: of the first parameters, chosen without the runs;
    ``rate``, ``iterations``: of one call of Algorithm 1; ``rounds``: most calls; ``points``: about
    how many points per set stand for the integrals of the loss; ``margin``: added to the
    conditions on the sets during the search. The other arguments and the errors are those of
    :func:`find_run_certificate`, which is much faster and mostly gives a better number."""
    X = as_runs(runs, goal.steps)
    if not np.all(np.isfinite(X)):
        raise ValueError("a run has a state that is not a finite number")
    if not (goal.avoid or goal.target):
        raise ValueError("needs sets to avoid or a target")
    if goal.target and goal.state_set is None:
        raise ValueError("a goal with a target needs a bounded state set")
    start = flat_sets(start)
    hulls = [_hull(S)
             for S in (*start, *goal.avoid, *goal.target, *flat_sets(goal.state_set))]  # fmt: skip
    lo, hi = np.min([b.lo for b in hulls], axis=0), np.max([b.hi for b in hulls], axis=0)
    net = _Net((X.shape[2], *hidden, 1), 0.5 * (lo + hi), np.where(hi > lo, 0.5 * (hi - lo), 1.0))
    loss = _Loss(net, X, start, goal, int(points), float(margin))
    p = np.random.default_rng(seed).normal(0.0, 1.0, net.size)
    adam = _Adam(net.size, float(rate))
    for _ in range(10 * int(iterations)):  # first the sets alone, as in the source
        s, g = loss.of_sets(p)
        if s <= 0.0:
            break
        p = p - adam.step(g)
    good = goal.met(X)
    left, used = good.copy(), []  # a bad run counts, but it can't teach anything
    for _ in range(int(rounds)):
        if not left.any():
            break
        p, chosen = _subgradient_steps(loss, p, left, adam, int(iterations))
        used += chosen
        left[chosen] = False
        over, _ = loss.of_runs(p)
        if not left.any() or (np.max(over[left]) < 0.0 and loss.apart(p)):
            break
    c = RunCertificate.of(net.network(p), start, goal, **options)
    missed = tuple(int(i) for i in np.flatnonzero(~good | (left & ~c.explains(X))))
    return FoundRunCertificate(
        c, len(X), float(beta), tuple(sorted(used)), missed,
        compression_bound(len(used) + len(missed), len(X), beta), count_runs(X, goal, beta),
        "network, by subgradient steps",
        (Citation(SOURCE, "Thm. 1, Prop. 4 and 5"), Citation(COMPRESSION, "Thm. 4 and 17")),
    )  # fmt: skip
