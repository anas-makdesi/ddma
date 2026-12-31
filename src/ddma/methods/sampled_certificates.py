"""Certificates searched for and proven from single steps of an unknown system (R-0319).

The system is a :class:`~ddma.core.SystemFromSamples`: its map is unknown, but limits of its slopes
are known, and steps were recorded or can be asked for. :func:`~ddma.core.check_certificate` proves
a given function with the rule ``"samples"``. This module looks for the function:

- :func:`find_barrier`: a polynomial that separates first states from states to avoid. A linear
  program asks for the conditions at the steps that are known, the check asks for more steps where
  they are missing, and so on until everything is proven. The program is the one of
  `nejati2023formal` and `aminzadeh2024physics`, (4), with the check in place of one slope for all
  states;
- :func:`largest_level`: the largest set :math:`\\{V \\le \\ell\\}` for a given :math:`V`;
- :func:`find_controller`: a quadratic :math:`V` and :math:`u = K x` from a linear model that is
  fitted to the steps, and then the largest level that is proven for the *real* system.

What a search returns is always proven by the check. The search itself proves nothing, and finding
nothing says nothing about the system."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from ..core import (
    AffineFeedback,
    Box,
    Certificate,
    CertificateNotProven,
    Citation,
    Evidence,
    LinearSystem,
    PolynomialFunction,
    Quadratic,
    SystemFromSamples,
    TransitionData,
    barrier_decrease,
    check_certificate,
)
from ..core.geometry.sets import UnionSet
from ..numerics.polynomials import Polynomial, polynomial_variables

__all__ = ["find_barrier", "find_controller", "largest_level", "recording"]


def recording(system: SystemFromSamples) -> tuple:
    """``(system, steps)``: the same system, and a function that returns all steps that are known or
    were asked for since, as a :class:`~ddma.core.TransitionData`. A second check or search with
    these steps does not ask for them again."""
    X, U, Y = (np.zeros((0, k)) for k in (system.n_x, system.n_u, system.n_x))
    if system.data is not None:
        X, U, Y = system.data.arrays()
    seen = [(X, U, Y)]

    def ask(x, u):
        # copies: a simulator may change its arguments in place
        x, u = np.array(x, float), np.array(u, float)
        y = np.array(system.ask(x.copy(), u.copy()), float)
        seen.append((x, u, y))
        return y.copy()

    def steps():
        return TransitionData(*(np.vstack([s[k] for s in seen]) for k in range(3)))

    return replace(system, ask=None if system.ask is None else ask), steps


def _box(S) -> Box:
    return S if isinstance(S, Box) else S.box_hull()


def _sets(S) -> list:
    parts = [S] if hasattr(S, "contains") else list(S)
    return [m for p in parts for m in (_sets(p.members) if isinstance(p, UnionSet) else [p])]


def _grid(S, k: int) -> np.ndarray:
    """``k`` points per side of the box around ``S``, those that lie in ``S``."""
    b = _box(S)
    P = np.array(list(itertools.product(*(np.linspace(a, c, k) for a, c in zip(b.lo, b.hi)))))
    return P[np.asarray(S.contains(P), bool).reshape(-1)]


def find_barrier(
    system: SystemFromSamples, start, avoid=(), *, degree: int = 2, controller=None,
    kappas=(0.95, 0.9, 0.8, 0.5, 0.98), rounds: int = 8, points: int = 5, **options,
) -> Certificate:  # fmt: skip
    """A polynomial :math:`B` of the given degree that proves: no run from ``start`` ever enters a
    set of ``avoid`` or leaves the state set.

    ``start``, ``avoid``: a set or a list of sets. ``controller``: an affine or polynomial feedback;
    without one the proof is for every input. For each :math:`\\kappa` a linear program looks for
    coefficients in [-1, 1] (in coordinates where the state set has size 1) with the largest
    :math:`t` such that :math:`B \\le -t` at points of ``start``, :math:`B \\ge t` at points of
    ``avoid`` and where a step left the state set, and :math:`\\kappa B(x) - B(x^+) \\ge t` at the
    other steps. Then the weaker claim "from :math:`B \\le \\ell` to :math:`B \\le \\ell`" is
    checked for all states; steps that the check asked for go into the next program, at most
    ``rounds`` times. ``points``: points per side of a grid with which the search begins.
    ``options``: for the rule ``"samples"`` (``max_samples``, ``max_boxes``, ``near``).

    ``certificate.safety(start=..., avoid=...)`` gives the guarantee. Raises
    :class:`~ddma.core.CertificateNotProven` when nothing was found."""
    from scipy.optimize import linprog

    start, avoid = _sets(start), _sets(avoid)
    if not start:
        raise ValueError("give at least one set of first states")
    n, hull = system.n_x, _box(system.state_space)
    mid, half = 0.5 * (hull.lo + hull.hi), 0.5 * (hull.hi - hull.lo)
    if not np.all(np.isfinite(mid)) or not np.all(half > 0):
        raise ValueError("the state set must be bounded, with room on every side")
    powers = np.array([e for e in itertools.product(range(degree + 1), repeat=n)
                       if sum(e) <= degree])  # fmt: skip

    def terms(X):
        T = (np.atleast_2d(X) - mid) / half
        return np.prod(T[:, None, :] ** powers[None], axis=2)

    def own_input(X):
        return np.asarray(controller.answer(X), float).reshape(len(X), system.n_u)

    system, steps = recording(system)
    if system.ask is not None:
        X = _grid(system.state_space, points)
        if controller is not None:
            V = own_input(X)
            allowed = np.ones(len(X), bool)
            if system.n_u:
                allowed = np.asarray(system.input_space.contains(V), bool).reshape(-1)
            if allowed.any():
                system.ask(X[allowed], V[allowed])
        elif system.n_u:
            V = _grid(system.input_space, 2)
            system.ask(np.repeat(X, len(V), axis=0), np.tile(V, (len(X), 1)))
        else:
            system.ask(X, np.zeros((len(X), 0)))
    evidence = Evidence(
        sources=(Citation("nejati2023formal"), Citation("aminzadeh2024physics", "(4)"))
    )
    why = f"no function of degree {degree} fits the steps"
    for kappa in np.atleast_1d(kappas):
        for r in range(rounds):
            X, U, Y = steps().arrays()
            keep = np.asarray(system.state_space.contains(X), bool).reshape(-1)
            if controller is not None and system.n_u:  # other steps say nothing at this input
                keep &= np.all(np.abs(own_input(X) - U) <= 1e-9 * (1 + np.abs(U)), axis=1)
            X, Y = X[keep], Y[keep]
            leaves = ~np.asarray(system.state_space.contains(Y), bool).reshape(-1)
            low = np.vstack([_grid(S, points + r) for S in start])
            high = [_grid(S, points + r) for S in avoid]
            high = np.vstack([*(P for P in high if len(P)), X[leaves]])
            rows = [terms(low), -terms(high), terms(Y[~leaves]) - kappa * terms(X[~leaves])]
            A = np.vstack(rows)
            size = len(powers)
            found = linprog(
                np.r_[np.zeros(size), -1.0], A_ub=np.c_[A, np.ones(len(A))], b_ub=np.zeros(len(A)),
                bounds=[(-1, 1)] * size + [(None, 1)], method="highs",
            )  # fmt: skip
            if found.status != 0 or not found.x[-1] > 1e-7:
                break
            c = found.x[:-1] / found.x[-1]
            x = [(v - float(a)) / float(b) for v, a, b in zip(polynomial_variables(n), mid, half)]
            B = Polynomial(n, {})
            for e, a in zip(powers, c):
                one = Polynomial(n, {(0,) * n: 1})
                for v, k in zip(x, e):
                    one = one * v ** int(k)
                B = B + one * float(a)
            V = PolynomialFunction(Polynomial(n, {e: float(a) for e, a in B.terms.items()}))
            known = replace(system, data=steps())
            before = len(steps())
            for level in (0.0, 0.5, -0.5):
                try:
                    d = barrier_decrease(level)
                    proof = check_certificate(
                        known, V, d, controller, rule="samples", evidence=evidence, **options
                    )
                    for S in start:
                        proof.safety(start=S, avoid=avoid)
                    return proof
                except CertificateNotProven as err:
                    why = f"the function that was found is not proven: {err}"
                known = replace(system, data=steps())
            if system.ask is None or len(steps()) == before:
                break
    raise CertificateNotProven(why)


def largest_level(
    system: SystemFromSamples, V, high: float, controller=None, *, low: float = 0.0,
    accuracy: float = 0.02, evidence: Evidence | None = None, **options,
) -> Certificate:  # fmt: skip
    """The certificate of the largest level :math:`\\ell \\in` (``low``, ``high``] for which "from
    :math:`V \\le \\ell` to :math:`V \\le \\ell`" was proven, by halving down to ``accuracy`` times
    ``high - low``. The levels that can be proven need not form an interval, so a larger one may
    exist.
    ``options``: for the rule ``"samples"``."""
    system, steps = recording(system)

    def attempt(level):
        known = replace(system, data=steps() if len(steps()) else None)
        return check_certificate(known, V, barrier_decrease(level), controller, rule="samples",
                                 evidence=evidence, **options)  # fmt: skip

    best, a, b, why = None, float(low), float(high), None
    level = b
    while True:
        try:
            best, a = attempt(level), level
        except CertificateNotProven as err:
            b, why = level, err
        level = 0.5 * (a + b)
        if b - a <= accuracy * (high - low) or not a < level < b:
            break
    if best is None:
        raise CertificateNotProven(f"no level was proven; the last attempt: {why}")
    return best


def find_controller(system: SystemFromSamples, *, accuracy: float = 0.02, **options) -> Certificate:
    """:math:`V = x^\\top P x` and :math:`u = K x` with a set :math:`\\{V \\le \\ell\\}` that is
    never left, from recorded steps.

    A linear model is fitted to ``system.data`` by least squares, with a box around what it does not
    explain as its disturbance. For it :func:`ddma.methods.invariant_ellipsoids.largest_ellipsoid`
    gives :math:`P` and :math:`K`; if there is no solution the box is made smaller. This is only a
    proposal. Then :func:`largest_level` proves the largest level for the system itself. The state
    set and the input set must have 0 inside. Needs CVXPY."""
    from .invariant_ellipsoids import largest_ellipsoid

    if system.data is None:
        raise ValueError("the search needs recorded steps")
    X, U, Y = system.data.arrays()
    n, m = system.n_x, system.n_u
    Z = np.hstack([X, U])
    fit = np.linalg.lstsq(Z, Y, rcond=None)[0].T
    left = Y - Z @ fit.T
    spread = np.max(np.abs(left), axis=0) + 1e-9
    why = None
    for share in (1.0, 0.5, 0.25, 0.1, 0.02):
        W = Box(-share * spread, share * spread)
        model = LinearSystem(
            fit[:, :n], fit[:, n:] if m else None, system.state_space, system.input_space,
            E=np.eye(n), disturbance=W,
        )  # fmt: skip
        try:
            guess = largest_ellipsoid(model, design=bool(m))
            K = AffineFeedback(guess.K) if m else None
            return largest_level(system, Quadratic(guess.P), 1.0, K, accuracy=accuracy, **options)
        except CertificateNotProven as err:
            why = err
    raise CertificateNotProven(f"no controller was proven; the last attempt: {why}")
