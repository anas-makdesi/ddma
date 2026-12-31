"""A set that random steps seldom leave, when the law of the noise is only known from samples
(R-0325).

The system :math:`x^+ = f(x, w)` is known. The noise :math:`w` is drawn anew at every step from a
law that nobody knows; what is given are independent draws :math:`w_1, \\dots, w_M` of it. Take a
set :math:`S = \\{V \\le \\ell\\}` and call a noise value *good* if no state of :math:`S` leaves
:math:`S` under it: :math:`f(S, w) \\subseteq S`. Whether a value is good is one question about all
states and has nothing to do with chance; :func:`~ddma.core.check_certificate` answers it. If a new
draw is good with probability at least :math:`1 - \\zeta`, then from **every** state of :math:`S`
the next :math:`k` steps stay in :math:`S` with probability at least :math:`(1 - \\zeta)^k`
(`wu2026pac`, Thm. 2).

:math:`\\zeta` comes from counting: :math:`V` and :math:`\\ell` are fixed first, then the samples
are tried, and the bound of Clopper and Pearson for the number of samples not proven good is used (a
test set of fresh samples, "holdout": `dietrich2025datadriven`, Thm. 1). Example: 688 samples, all
good, give :math:`\\zeta = 0.01` with confidence 0.999, so ten steps are safe with probability at
least 0.904, from every state of the set.

This is not a :class:`~ddma.core.Certificate`: that one speaks about every disturbance and all
times."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np

from ...numerics.polynomials import Polynomial, as_polynomial, polynomial_variables, round_down
from ..geometry._outward import outward
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polytope import Polytope
from ..geometry.sets import Box, UnionSet
from ..guarantee.guarantees import Assumption, Citation, Guarantee, SatisfiedWithProbability
from ..system.noise import SampledNoise, beta_quantile_above
from ..system.polynomial_system import PolynomialSystem
from ..system.timedomain import time_scope
from .certificates import (
    Certificate,
    CertificateNotProven,
    CertificateProblem,
    Evidence,
    _model_guarantees,
    check_certificate,
)
from .decrease import Decrease
from .polynomial_check import as_polynomial_function, set_sides
from .sample_check import SystemFromSamples
from .sum_of_squares import lower_bound, solver_available

__all__ = ["SeldomLeft", "check_with_noise_samples", "failure_bound", "noise_samples_needed"]

RESULT = "R-0325"


def failure_bound(failed: int, n: int, beta: float) -> float:
    """The largest probability of failure that fits ``failed`` failures in ``n`` independent trials:
    with probability at least :math:`1 - \\beta` over the trials the true one is not larger
    (`clopper1934use`, one side). Without failures it is :math:`1 - \\beta^{1/n}`."""
    if not 0 < float(beta) < 1:
        raise ValueError("beta must lie strictly between 0 and 1")
    failed, n = int(failed), int(n)
    if n < 1 or not 0 <= failed <= n:
        raise ValueError("needs n >= 1 trials and 0 <= failed <= n")
    if failed == n:
        return 1.0
    if failed == 0:
        out = -math.expm1(math.log(beta) / n)
    else:
        out = float(beta_quantile_above(failed + 1, n - failed, float(beta)))
    return min(1.0, out * (1 + 1e-12))


def noise_samples_needed(zeta: float, beta: float, failed: int = 0) -> int:
    """The least number of samples with :func:`failure_bound` at most ``zeta`` when ``failed`` of
    them are not good."""
    if not 0 < float(zeta) < 1:
        raise ValueError("zeta must lie strictly between 0 and 1")
    lo, hi = int(failed), int(failed) + 1
    while failure_bound(failed, hi, beta) > zeta:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if failure_bound(failed, mid, beta) <= zeta else (mid, hi)
    return hi


@dataclass(frozen=True, eq=False)
class SeldomLeft:
    """The set :math:`S = \\{V \\le \\ell\\}` (inside the state set) and what noise samples say
    about leaving it (:func:`check_with_noise_samples`).

    ``n``: samples tried; ``failed``: how many were not proven good (a sample whose proof was not
    found counts as failed); ``zeta``: with confidence ``confidence`` over the samples, one step
    leaves :math:`S` with at most this probability, from every state of :math:`S`. ``proofs``: boxes
    of noise values, each with the :class:`~ddma.core.Certificate` that no value in it leads out of
    :math:`S`; one proof usually covers many samples."""

    system: Any
    V: Any
    level: float
    n: int
    failed: int
    zeta: float
    confidence: float
    proofs: tuple = ()

    def chance(self, steps: int) -> float:
        """Lower bound of the probability that the next ``steps`` steps stay in the set, from every
        state of it: :math:`(1 - \\zeta)^k`."""
        if int(steps) != steps or steps < 0:
            raise ValueError("steps must be a whole number >= 0")
        if self.zeta >= 1:
            return 1.0 if steps == 0 else 0.0
        out = math.exp(int(steps) * math.log1p(-self.zeta))
        return 1.0 if steps == 0 else max(0.0, out * (1 - 1e-12))

    def steps(self, probability: float) -> int:
        """The largest number of steps with :meth:`chance` at least ``probability``."""
        if not 0 < probability < 1:
            raise ValueError("probability must lie strictly between 0 and 1")
        if self.zeta >= 1:
            return 0
        k = int(math.log(probability) / math.log1p(-self.zeta)) + 1
        while k > 0 and self.chance(k) < probability:
            k -= 1
        return k

    def contains(self, x):
        """Whether a state (or each row) is in the set :math:`S`."""
        X = np.atleast_2d(np.asarray(x, float))
        out = self.proofs[0][1].contains(X, self.level) if self.proofs else np.zeros(len(X), bool)
        return bool(out[0]) if np.ndim(x) == 1 else out

    def inside(self, safe) -> bool:
        """Whether the whole set :math:`S` is proven to lie in ``safe`` (a box, a polytope or an
        ellipsoid; polynomial :math:`V`, or what :meth:`~ddma.core.Certificate.inside` takes)."""
        if not self.proofs:
            return False
        if safe.dim != self.system.n_x:
            raise ValueError(f"dimensions differ: {safe.dim} and {self.system.n_x} states")
        poly = as_polynomial_function(self.V)
        if poly is None or not solver_available():
            return self.proofs[0][1].inside(safe, self.level)
        X = self.system.state_space
        hull, x = X.box_hull(), polynomial_variables(poly.n)
        for g in _exact_sides(safe, x):
            found = lower_bound(poly - float(self.level), [-g, *set_sides(X, x)],
                                box=(hull.lo, hull.hi), enough=1e-300)  # fmt: skip
            if found is None or not found.bound > 0:
                return False
        return True

    def safety(self, steps: int, safe=None, *, start=None, avoid=()) -> Guarantee:
        """From every state of :math:`S` the next ``steps`` steps stay in :math:`S`, and so in
        ``safe``, with probability at least :meth:`chance`; the confidence is about the samples.
        ``start``: a set of first states that must lie in :math:`S`. ``avoid``: a set or a list of
        sets that :math:`S` does not touch. Raises :class:`~ddma.core.CertificateNotProven` when one
        of these is not shown."""
        if not self.proofs:
            raise CertificateNotProven("no noise sample was proven good, so nothing is known")
        one: Certificate = self.proofs[0][1]
        # checks that S is not empty, start and avoid; it also names what the proofs rest on
        base = one.safety(level=self.level, start=start, avoid=avoid)
        models = []
        for _, proof in self.proofs:
            models += [g for g in proof.evidence.depends_on if not any(g is m for m in models)]
        if safe is not None and not self.inside(safe):
            raise CertificateNotProven(f"the states with V <= {self.level:g} may not all be safe")
        return Guarantee(
            SatisfiedWithProbability("safety", self.chance(steps), int(steps)),
            assumptions=(
                Assumption(
                    "independent_noise",
                    "the noise of every step and the samples are independent draws of one law, and "
                    "V and the level were chosen without looking at the samples that are counted",
                ),
                *base.assumptions,
            ),
            confidence=self.confidence,
            depends_on=tuple(models),
            sources=(
                Citation("wu2026pac", "Thm. 2, for the step from one step to k steps"),
                Citation("clopper1934use", "one side"),
                Citation("dietrich2025datadriven", "Thm. 1, fresh samples"),
            ),
            results=(RESULT,),
            time_scope=time_scope(self.system),
            note=f"from every state with V <= {self.level:g}; {self.n} noise samples, "
            f"{self.failed} not proven good, so a step leaves the set with probability at most "
            f"{self.zeta:.3g}",
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "seldom_left", "level": float(self.level), "n": self.n,
                "failed": self.failed, "zeta": self.zeta, "confidence": self.confidence,
                "proofs": len(self.proofs)}  # fmt: skip


def _exact_sides(S, x) -> list:
    """Polynomials whose common set :math:`\\ge 0` is ``S`` itself."""
    if not isinstance(S, (Box, Ellipsoid, Polytope)):
        raise TypeError("the safe set must be a box, a polytope or an ellipsoid")
    return set_sides(S, x)


def _fractions_around(lo, hi) -> tuple:
    """Short fractions a bit outside of the ends of a box, so that exact arithmetic stays fast."""
    out = []
    for a, b in zip(lo, hi):
        a, b = Fraction(float(a)), Fraction(float(b))
        if a == b:
            out.append((a, b))
            continue
        unit = Fraction(2) ** (math.frexp(float(b - a))[1] - 12)
        out.append((math.floor(a / unit) * unit, math.ceil(b / unit) * unit))
    return tuple(out)


def _bernstein_in_noise(p: Polynomial, n: int, ends):
    """Polynomials in the first ``n`` variables; for every :math:`w` in the box ``ends``, the value
    of ``p`` is a mean of theirs with weights :math:`\\ge 0`."""
    z = polynomial_variables(p.n)
    p = p.compose([*z[:n], *(v * (b - a) + a for v, (a, b) in zip(z[n:], ends))])
    parts: dict = {}
    for e, c in p.terms.items():
        parts.setdefault(e[n:], {})[e[:n]] = c
    parts = {e: Polynomial(n, t) for e, t in parts.items()}
    top = [max((e[i] for e in parts), default=0) for i in range(p.n - n)]
    for i in itertools.product(*(range(m + 1) for m in top)):
        out = as_polynomial(0, n)
        for e, q in parts.items():
            if all(a <= b for a, b in zip(e, i)):
                weight = Fraction(1)
                for a, b, m in zip(e, i, top):
                    weight *= Fraction(math.comb(b, a), math.comb(m, a))
                out = out + q * weight
        yield out


def _prove(system, V, level: float, options: dict) -> Certificate:
    """The certificate that no disturbance of ``system`` leads out of the level set."""
    decrease = Decrease(0.0, level, level=level)
    poly = as_polynomial_function(V)
    polynomial = poly is not None and isinstance(system, PolynomialSystem)
    if options or not polynomial or not solver_available():
        proof = check_certificate(system, V, decrease, tol=0.0, **options)
        if min(proof.slacks.values(), default=0.0) < 0:
            raise CertificateNotProven("proven only up to a rounding error", dict(proof.slacks))
        return proof
    n, X = system.n_x, system.state_space
    box = system.disturbance.support
    ends = _fractions_around(box.lo, box.hi)
    x, hull = polynomial_variables(n), X.box_hull()
    sides = [level - poly, *set_sides(X, x)]
    least = {}

    def show(name, p):
        for q in _bernstein_in_noise(p, n, ends):
            found = lower_bound(q, sides, box=(hull.lo, hull.hi))
            low = -math.inf if found is None else round_down(found.bound)
            least[name] = min(least.get(name, math.inf), low)
            if not low >= 0:
                raise CertificateNotProven(f"not proven: {name} (slack {low:.3g})", least)

    show("decrease", level - poly.compose(system.maps))
    for g in set_sides(X, system.maps):
        show("stays", g)
    note = "sums of squares for the Bernstein coefficients in the noise, in exact arithmetic"
    problem = CertificateProblem(system, V, decrease, None, 0.0)
    evidence = Evidence(depends_on=_model_guarantees(problem))
    return Certificate(problem, evidence, least, "sos", note)


def check_with_noise_samples(
    system, V, level: float, samples, *, beta: float = 1e-3, max_boxes: int = 200, **options,
) -> SeldomLeft:  # fmt: skip
    """How seldom does the noise lead out of :math:`S = \\{V \\le \\ell\\}`, from any state of it?

    ``system``: a discrete-time system without free inputs, with its noise as the disturbance (its
    law, or a set for it, is not used and may be missing). ``V``, ``level``: **chosen before**
    looking at ``samples``, for example with other samples
    (:func:`ddma.methods.noise_certificates.find_barrier`). ``samples``: independent draws of the
    noise, (M, n_w) or a :class:`~ddma.core.SampledNoise`. ``beta``: one minus the confidence.
    ``options`` go to :func:`~ddma.core.check_certificate` (``rule``, for example);
    ``tol`` stays 0, so that no sample passes with a small miss.

    For a :class:`~ddma.core.PolynomialSystem` with a polynomial ``V`` and no options, a box of
    noise values is proven through its Bernstein coefficients: on a box, a polynomial in :math:`w`
    is a mean of finitely many numbers with weights :math:`\\ge 0`, here polynomials in :math:`x`,
    and each of them gets a sum of squares.

    All samples are first tried at once, by a proof for the whole box around them. Where that fails,
    the samples are cut into two halves, at most ``max_boxes`` proofs in total. What is left without
    a proof counts as failed, so a short search gives a larger :math:`\\zeta`, never a wrong one."""
    if getattr(system, "n_u", 0):
        raise ValueError("the system has free inputs: put the controller into it first")
    W = SampledNoise(samples if not isinstance(samples, SampledNoise) else samples.samples).samples
    if W.shape[1] != system.n_w:
        raise ValueError(f"samples have {W.shape[1]} coordinates, the noise has {system.n_w}")
    level = float(level)
    if not math.isfinite(level):
        raise ValueError("the level must be finite")
    if isinstance(system, SystemFromSamples):
        raise TypeError(
            "the recorded steps of a SystemFromSamples hold for its own disturbance set, so noise "
            "samples can't replace that set"
        )
    if getattr(system, "limits", ()):
        raise TypeError("the noise of a system with limits is not drawn from one law")
    X = system.state_space
    if isinstance(X, (UnionSet, Ellipsoid)) or outward(X) is not X:
        raise TypeError("the state set must be a box or a polytope given by its rows")
    if options.pop("tol", 0.0) != 0:
        raise ValueError("tol must be 0: a sample that misses a condition is not a good one")
    if "evidence" in options:
        raise TypeError("evidence is not taken here: the proofs must hold without a condition")
    failure_bound(0, len(W), beta)  # refuses a wrong beta before the work
    order = itertools.count()
    todo = [(-len(W), next(order), np.arange(len(W)))]
    proofs, good, tried = [], 0, 0
    while todo and tried < max_boxes:
        _, _, at = heapq.heappop(todo)
        lo, hi = W[at].min(axis=0), W[at].max(axis=0)
        if np.all(lo == hi):  # one value: a box around it, so that the box has an inside
            room = 1e-9 * np.abs(W).max(axis=0)
            lo, hi = lo - room, hi + room
        box = Box(lo, hi)
        tried += 1
        try:
            proof = _prove(replace(system, disturbance=box), V, level, options)
        except (CertificateNotProven, OverflowError):
            size = np.ptp(W[at], axis=0)
            if not np.any(size > 0):
                continue
            i = int(np.argmax(size / np.maximum(np.ptp(W, axis=0), 1e-300)))
            cut = 0.5 * (W[at, i].min() + W[at, i].max())
            low = W[at, i] <= cut
            if low.all():  # two neighbouring numbers
                low = W[at, i] < W[at, i].max()
            for part in (at[low], at[~low]):
                heapq.heappush(todo, (-len(part), next(order), part))
            continue
        proofs.append((box, proof))
        good += len(at)
    failed = len(W) - good
    zeta = failure_bound(failed, len(W), beta)
    return SeldomLeft(system, V, level, len(W), failed, zeta, 1.0 - float(beta), tuple(proofs))
