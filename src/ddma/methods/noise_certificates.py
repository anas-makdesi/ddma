"""Safe for k steps with a stated chance, when the equation is known and the noise only from samples
(Wu, Wagner, Ong and Xue 2026, R-0325).

:math:`x^+ = f(x, w)` is a polynomial system, :math:`w` is drawn anew at every step from an unknown
law, and independent draws of it are given. Wanted: a set :math:`S` inside the safe set :math:`X`
that is seldom left, from any of its states.

1. *Search* (:func:`find_barrier`; `wu2026pac`, program (4)): a polynomial :math:`h` with
   :math:`h \\le 0` outside :math:`X` and :math:`h(f(x, w_j)) \\ge \\gamma\\, h(x)` for every
   :math:`x \\in X` and every search sample :math:`w_j`, as large as possible on average. The paper
   gives all samples to the solver at once. Only a few of them matter (often two), so ddma starts
   with the extreme ones and adds a sample only where the inequality fails.
2. *Count* (:func:`~ddma.core.check_with_noise_samples`): :math:`S = \\{h \\ge \\eta\\}` is fixed,
   and other samples are tried, each with a proof in exact arithmetic that no state of :math:`S`
   leaves it. The share of samples without such a proof bounds the chance of leaving per step.

:func:`find_safe_set` does both. The paper draws its bound from the search itself (its Lemma 2,
:func:`scenario_steps_bound`). That needs the exact optimum of the search, which a solver does not
give, and more samples: for :math:`\\zeta = 0.01`, confidence 0.999 and 15 coefficients 4,382
instead of 688 fresh ones and the search samples."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.certificate.certificates import CertificateNotProven
from ..core.certificate.noise_check import SeldomLeft, _exact_sides, check_with_noise_samples
from ..core.certificate.polynomial_check import set_sides
from ..core.certificate.sum_of_squares import _run, monomials_up_to, solver_available
from ..core.system.noise import SampledNoise
from ..core.system.polynomial_system import PolynomialFunction, PolynomialSystem
from ..numerics.polynomials import Polynomial, as_polynomial, polynomial_variables
from .polynomial_certificates import _Condition, _unit_sides
from .scenario_growth import binomial_tail

__all__ = ["NoiseBarrier", "find_barrier", "find_safe_set", "scenario_steps_bound"]


@dataclass(frozen=True, eq=False)
class NoiseBarrier:
    """A proposal of :func:`find_barrier`. The set is :math:`\\{V \\le \\ell\\}` with :math:`V = -h`
    and ``level`` :math:`\\ell = -\\eta`. ``h``: the polynomial as the solver gave it; ``value``:
    its average over the points of the safe set; ``used``: the samples that the solver was given;
    ``n``: the number of search samples; ``share``: the share of the safe set where :math:`h > 0`,
    from the points. Nothing is proven yet."""

    V: PolynomialFunction
    level: float
    h: Polynomial
    value: float
    used: tuple
    n: int
    share: float


def _points(safe, n: int, seed: int = 0) -> np.ndarray:
    """``n`` points of the set, drawn uniformly."""
    hull, rng, out, have = safe.box_hull(), np.random.default_rng(seed), [], 0
    for _ in range(1000):
        X = rng.uniform(hull.lo, hull.hi, (4 * n, len(hull.lo)))
        X = X[np.asarray(safe.contains(X), bool)]
        out.append(X)
        have += len(X)
        if have >= n:
            return np.vstack(out)[:n]
    raise ValueError("the safe set fills too little of the box around it")


def _extremes(W) -> list:
    """The samples with the smallest and the largest value of each coordinate."""
    return sorted({int(i) for i in (*W.argmin(axis=0), *W.argmax(axis=0))})


def find_barrier(
    system: PolynomialSystem, samples, safe, *, degree: int = 4, gamma: float = 0.99,
    multiplier_degree: int = 0, room: float = 0.05,
    points: int = 3000, rounds: int = 25,
) -> NoiseBarrier:  # fmt: skip
    """A polynomial :math:`h` of the given degree with a large set :math:`\\{h > 0\\}` inside
    ``safe`` that no search sample leads out of (`wu2026pac`, program (4), with one multiplier for
    each sample).

    ``system``: without inputs; its state set is a box that contains ``safe`` and the states one
    step after it (the :math:`\\widehat{\\mathbb X}` of the paper). ``samples``: draws of the noise,
    (N, n_w), used only for the search: any choice is allowed, for example without the rarest ones,
    which gives a larger set that is left more often. ``room``: the samples are first moved away
    from their median by this share, because the count needs a set with some room. ``safe``: a box,
    a polytope or an ellipsoid.
    ``multiplier_degree``: as for :func:`ddma.methods.polynomial_certificates.find_barrier`.

    Raises :class:`~ddma.core.CertificateNotProven` when only :math:`h = 0` was found, which does
    not say that the system is unsafe."""
    if not solver_available():
        raise ImportError("the search needs CVXPY: pip install ddma[sdp]")
    import cvxpy as cp

    if not isinstance(system, PolynomialSystem) or system.n_u or system.limits:
        raise TypeError("needs a PolynomialSystem without inputs and without limits")
    if not 0 < gamma <= 1:
        raise ValueError("gamma must lie in (0, 1]")
    W = SampledNoise(getattr(samples, "samples", samples)).samples
    if W.shape[1] != system.n_w:
        raise ValueError(f"samples have {W.shape[1]} coordinates, the noise has {system.n_w}")
    middle = np.median(W, axis=0)
    W = middle + (1 + float(room)) * (W - middle)
    n, hull, whole = system.n_x, safe.box_hull(), system.state_space.box_hull()
    if np.any(hull.lo < whole.lo) or np.any(hull.hi > whole.hi):
        raise ValueError("the safe set must lie in the state set of the system")
    # z = (x - q) / r runs over about [-1, 1] on the safe set
    q, r = 0.5 * (hull.lo + hull.hi), 0.5 * (hull.hi - hull.lo)
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("the safe set must be bounded and have an inside")
    z = polynomial_variables(n)
    x = [v * float(b) + float(a) for v, a, b in zip(z, q, r)]
    sides = _unit_sides([g.compose(x) for g in _exact_sides(safe, polynomial_variables(n))])
    around = _unit_sides([g.compose(x) for g in set_sides(whole, polynomial_variables(n))])
    basis = monomials_up_to([degree] * n, degree)
    terms = [Polynomial(n, {e: 1}) for e in basis]

    def values(X):
        out = np.ones((len(X), len(basis)))
        for k, e in enumerate(basis):
            for i, p in enumerate(e):
                if p:
                    out[:, k] *= X[:, i] ** p
        return out

    def step(w):
        inner = [*x, *(as_polynomial(float(v), n) for v in w)]
        return [(f.compose(inner) - float(a)) / float(b) for f, a, b in zip(system.maps, q, r)]

    a = cp.Variable(len(basis))
    X = _points(safe, points)
    here = values((X - q) / r)
    average = here.mean(axis=0)
    fixed = [cp.abs(a) <= 1]
    for g in sides:
        fixed += _Condition([-p for p in terms], [-g, *around], 0.0, multiplier_degree).constraint(
            a, 0.0
        )

    def condition(j):
        after = step(W[j])
        polys = [p.compose(after) - p * gamma for p in terms]
        return _Condition(polys, sides, 0.0, multiplier_degree).constraint(a, 0.0)

    some = min(len(X), 600)
    none = np.zeros((some, 0))

    def slack(c, j) -> float:
        after = system.dynamics(X[:some], none, np.tile(W[j], (some, 1)))
        return float(np.min(values((after - q) / r) @ c - gamma * (here[:some] @ c)))

    used = {j: condition(j) for j in _extremes(W)}
    best = None
    for _ in range(rounds):
        problem = cp.Problem(cp.Maximize(average @ a), fixed + sum(used.values(), []))
        if not _run(problem):
            break
        c = np.array(a.value, float)
        best = c, float(average @ c)
        size = max(float(np.max(np.abs(here @ c))), 1e-300)
        rest = [j for j in range(len(W)) if j not in used]
        found = np.array([slack(c, j) for j in rest])
        bad = [rest[i] for i in np.argsort(found)[:3] if found[i] < -1e-6 * size]
        if not bad:
            break
        used.update({j: condition(j) for j in bad})
    top = 0.0 if best is None else float(np.max(here @ best[0]))
    if best is None or top <= 1e-5:  # coefficients up to 1 are allowed: this is a solver's zero
        raise CertificateNotProven("only h = 0 was found; this does not say that it is unsafe")
    c, value = best
    back = [(v - float(m)) / float(s) for v, m, s in zip(polynomial_variables(n), q, r)]
    in_z = Polynomial(n, {e: float(v) for e, v in zip(basis, c)})
    h = in_z.compose(back)
    h = Polynomial(n, {e: float(v) for e, v in h.terms.items()})
    at = here @ c
    level = _level(at, [values((system.dynamics(X, np.zeros((len(X), 0)),
                    np.tile(W[j], (len(X), 1))) - q) / r) @ c for j in used])  # fmt: skip
    return NoiseBarrier(PolynomialFunction(-h), -level, h, value, tuple(sorted(used)), len(W),
                        float(np.mean(at > 0)))  # fmt: skip


#: levels that are tried, as shares of the largest value of h
_LEVELS = (1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def _level(at, after) -> float:
    """The level :math:`\\eta` with the most room at the points: from :math:`h \\ge \\eta` the next
    :math:`h` is at least :math:`\\eta` plus some room, relative to :math:`\\eta`; the first one
    with a room of 1 %, else the best."""
    top, best = float(at.max()), None
    low = np.min(after, axis=0)
    for share in _LEVELS:
        eta = share * top
        room = float(np.min(low[at >= eta], initial=np.inf)) / eta - 1
        if room >= 0.01:
            return eta
        if best is None or room > best[0]:
            best = room, eta
    return best[1]


def find_safe_set(
    system: PolynomialSystem, samples, safe, *, beta: float = 1e-3, search: float | int = 0.2,
    max_boxes: int = 200, **options,
) -> SeldomLeft:  # fmt: skip
    """:func:`find_barrier` with the first part of the samples, then
    :func:`~ddma.core.check_with_noise_samples` with the rest, so that no sample does both.

    ``search``: how many samples the search gets, the first ones, as a number or a share (samples in
    random order, not sorted). More of them give a set
    that is left less often, and leave fewer for the count. ``options`` go to :func:`find_barrier`.
    The result is proven to lie in ``safe``; :meth:`~ddma.core.SeldomLeft.safety` gives the
    guarantee for a number of steps."""
    W = SampledNoise(getattr(samples, "samples", samples)).samples
    k = int(search) if search >= 1 else math.ceil(search * len(W))
    if not 1 <= k < len(W):
        raise ValueError("both the search and the count need samples")
    found = find_barrier(system, W[:k], safe, **options)
    out = check_with_noise_samples(system, found.V, found.level, W[k:], beta=beta,
                                   max_boxes=max_boxes)  # fmt: skip
    if not out.inside(safe):
        raise CertificateNotProven("the set found is not proven to lie in the safe set")
    return out


def scenario_steps_bound(n: int, coefficients: int, zeta: float) -> float:
    """The :math:`\\delta` of `wu2026pac`, Lemma 2, for ``n`` samples that were all given to the
    search: the probability that its exact and unique optimum fails for more than a share ``zeta``
    of new samples (`campi2008exact`, Thm. 1). The paper's sufficient number is
    :math:`(2 / \\zeta)(\\ln(1/\\delta) + m)`. With the same multiplier for all samples, as printed
    in the paper's program (12), its coefficients count as well."""
    return binomial_tail(int(n), float(zeta), int(coefficients))
