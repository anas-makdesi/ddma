"""Nonlinear systems given by implicit equations, semi-explicit and of index 1 (core
requirement 14, CR-3b).

:class:`SemiExplicitSystem` holds

.. math::

    x^+ = f(x, \\xi, u, w) \\;\\text{(discrete time)} \\quad\\text{or}\\quad
    \\dot x = f(x, \\xi, u, w) \\;\\text{(continuous time)}, \\qquad
    0 = g(x, \\xi, u, w), \\qquad \\xi \\in \\Xi,

with state :math:`x \\in X`, **algebraic variables** :math:`\\xi \\in \\Xi \\subseteq
\\mathbb{R}^{n_\\xi}` (no derivative and no successor of their own), input :math:`u` and
disturbance :math:`w`. :math:`g` has :math:`n_\\xi` components. In a circuit, :math:`x` holds
capacitor voltages and coil currents, :math:`\\xi` the other branch currents and voltages, and
:math:`g` Kirchhoff's laws and the device laws (a diode's current against its voltage). This
is the semi-explicit form treated by Althoff and Krogh 2014 (``althoff2014reachability``).
ddma keeps :math:`y` for outputs and :math:`z = (x, u)` for regressors, so it writes
:math:`\\xi`.

**Index 1.** Althoff and Krogh 2014 treat semi-explicit systems of index 1 (their abstract;
the section structure of the paper was not re-read for ddma). The differentiation index
counts how often the equations must be differentiated to fix the derivatives of all unknowns,
here :math:`\\dot x` and :math:`\\dot \\xi` (Kunkel and Mehrmann 2006, Sec. 1.2,
``kunkel2006differential``, where :math:`x` denotes all unknowns); with
:math:`\\partial g / \\partial \\xi` invertible, one differentiation of :math:`0 = g` gives
:math:`\\dot \\xi`, so the index is 1 (their Example 1.3.1
is a circuit of index one, solved for the algebraic variables to leave an ordinary differential
equation). ddma works where :math:`\\partial g / \\partial \\xi` is invertible: there
:math:`0 = g` fixes :math:`\\xi = h(x, u, w)` near each solution (implicit function theorem),
and the system is the ordinary one :math:`x^+ = f(x, h(x, u, w), u, w)` (or
:math:`\\dot x = \\dots`) [elementary]. Anas decided on 14 Dec 2026 that ddma handles index 1
only for now; systems whose constraint cannot be solved for :math:`\\xi` (higher index) are
refused when the solver meets a singular Jacobian, and nothing in the record blocks a
higher-index form later.

What the record offers:

* :meth:`~SemiExplicitSystem.solve` (:math:`\\xi = h(x, u, w)` by Newton's method inside
  :math:`\\Xi`, on rows), :meth:`~SemiExplicitSystem.is_consistent`,
  :meth:`~SemiExplicitSystem.index_one_at` (a numerical check at points, not a proof);
* :func:`unique_algebraic_solution`: a proof (up to the rounding of two sums) that
  :math:`0 = g` has at most one solution :math:`\\xi \\in \\Xi` for every
  :math:`(x, u, w) \\in X \\times U \\times W`, and that :math:`\\partial g / \\partial \\xi`
  is invertible on the whole region, from interval bounds on
  :math:`\\partial g / \\partial \\xi` [elementary, proof on the guide page *Implicit
  equations*];
* :meth:`~SemiExplicitSystem.step` / :meth:`~SemiExplicitSystem.simulate` (discrete time),
  :meth:`~SemiExplicitSystem.rhs` and :meth:`~SemiExplicitSystem.discretize` (continuous
  time);
* :meth:`~SemiExplicitSystem.as_explicit_system`: the ordinary
  :class:`~ddma.core.DiscreteTimeSystem` or :class:`~ddma.core.ContinuousTimeSystem` in
  :math:`x`, on which every method of ddma that covers ordinary systems runs.

Methods refuse the record itself unless their :class:`~ddma.core.Scope` says
``equations="any"`` (the attribute ``implicit`` is True); give them
:meth:`~SemiExplicitSystem.as_explicit_system` instead. Existence of a solution in
:math:`\\Xi` for every :math:`(x, u, w)` is not proved by the record: the solver raises where
it finds none, and :meth:`~SemiExplicitSystem.is_consistent` reports it point by point.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry.sets import Box
from .statespace import (
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    _batch,
    _checked,
    _labels,
    _PointSystem,
    _rows,
)
from .timedomain import ContinuousTime, DiscreteTime

__all__ = ["NotIndexOneError", "SemiExplicitSystem", "unique_algebraic_solution"]

#: condition number of dg/dxi above which ddma calls it singular (not index 1 there)
COND_MAX = 1e13


class NotIndexOneError(ValueError):
    """The Jacobian :math:`\\partial g / \\partial \\xi` is singular at a point the solver met:
    the constraint cannot be solved for the algebraic variables there (index above 1 or a
    singular point), which ddma does not handle yet."""


def unique_algebraic_solution(J_lo, J_hi) -> bool:
    """True when interval bounds on :math:`\\partial g / \\partial \\xi` prove that
    :math:`0 = g(x, \\xi, u, w)` has at most one solution :math:`\\xi` in a convex
    :math:`\\Xi` for every :math:`(x, u, w) \\in X \\times U \\times W`, and that
    :math:`\\partial g / \\partial \\xi` is invertible at every point of the region.

    ``J_lo`` and ``J_hi`` (:math:`n_\\xi \\times n_\\xi`) must bound every entry of
    :math:`\\partial g / \\partial \\xi` at every point of :math:`X \\times \\Xi \\times U
    \\times W` (with :math:`g` continuously differentiable in :math:`\\xi`). With midpoint
    :math:`J_c`, radius :math:`\\Delta` and any matrix :math:`P` (a computed inverse of
    :math:`J_c`), the test is

    .. math::

        \\| I - P J_c \\|_\\infty + \\big\\| |P| \\, \\Delta \\big\\|_\\infty < 1,

    which makes every matrix of the interval :math:`[J_{lo}, J_{hi}]` invertible whatever the
    error of :math:`P`; with :math:`P = J_c^{-1}` exactly it is the classical sufficient
    condition :math:`\\| |J_c^{-1}| \\Delta \\|_\\infty < 1` for a regular interval matrix.
    Two solutions :math:`\\xi_1, \\xi_2` would give :math:`\\bar J (\\xi_1 - \\xi_2) = 0` with
    :math:`\\bar J` the mean of :math:`\\partial g / \\partial \\xi` on the segment, a matrix of
    the interval [elementary; proof on the guide page *Implicit equations*]. False means "not
    proved", not "two solutions". The two norms are computed in floating point with a margin
    of :math:`10^{-9}` below 1 (a proof up to the rounding of these sums, not exact
    arithmetic).
    """
    lo = np.atleast_2d(np.asarray(J_lo, float))
    hi = np.atleast_2d(np.asarray(J_hi, float))
    if lo.shape != hi.shape or lo.shape[0] != lo.shape[1]:
        raise ValueError("J_lo and J_hi must be square matrices of the same shape")
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("J_lo must be finite and at most J_hi entrywise")
    Jc, D = (lo + hi) / 2.0, (hi - lo) / 2.0
    try:
        P = np.linalg.inv(Jc)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(P)):
        return False
    R = np.eye(Jc.shape[0]) - P @ Jc
    bound = np.max(np.sum(np.abs(R), axis=1)) + np.max(np.sum(np.abs(P) @ D, axis=1))
    return bool(bound < 1.0 - 1e-9)


class _Reduced:
    """:math:`(x, u, w) \\mapsto f(x, h(x, u, w), u, w)` of a :class:`SemiExplicitSystem`
    (module level, so the explicit system pickles)."""

    __name__ = "reduced_dynamics"

    def __init__(self, system):
        self.system = system

    def __call__(self, X, U, W):
        return self.system._reduced(X, U, W)


@dataclass(frozen=True, eq=False)
class SemiExplicitSystem(_PointSystem):
    """:math:`x^+ = f(x, \\xi, u, w)` or :math:`\\dot x = f(x, \\xi, u, w)` with
    :math:`0 = g(x, \\xi, u, w)`, :math:`\\xi \\in \\Xi`, of index 1 (the semi-explicit form
    of Althoff and Krogh 2014).

    Parameters
    ----------
    dynamics : callable ``f(x, xi, u, w)`` on rows (2-D arrays: ``x`` (k, n_x), ``xi``
        (k, n_xi), ``u`` (k, n_u), ``w`` (k, n_w)); returns (k, n_x): the successor in
        discrete time, the derivative in continuous time.
    constraint : callable ``g(x, xi, u, w)`` on rows; returns (k, n_xi).
    state_space, input_space : Euclidean sets (their ``dim`` gives n_x and n_u).
    algebraic_space : :class:`~ddma.core.Box` :math:`\\Xi` where the algebraic variables
        live (n_xi = its dimension); solutions are searched in it. Infinite bounds are allowed.
    constraint_jacobian : optional ``dg/dxi(x, xi, u, w)`` on rows, (k, n_xi, n_xi); central
        differences are used when it is not given.
    disturbance, n_w, output_space, output_map, initial, time, measurement_noise, name,
    state_names, input_names, disturbance_names : as in
        :class:`~ddma.core.DiscreteTimeSystem` (``time`` may be discrete or continuous;
        default discrete). The output map reads the state :math:`x` only.
    algebraic_names : labels of the algebraic variables.
    xtol : relative step size at which Newton's method stops (default 1e-12).
    ftol : a point is accepted as a solution when Newton's estimate of its distance to the
        solution, :math:`\\|(\\partial g / \\partial \\xi)^{-1} g\\|_\\infty`, is at most
        ``ftol`` times :math:`1 + \\|\\xi\\|_\\infty` (default 1e-8; independent of the
        units of :math:`g`).
    max_iter : Newton iterations per solve (default 100).

    Capabilities: point dynamics in discrete time, a vector field in continuous time, both
    defined where :math:`0 = g` has a solution in :math:`\\Xi` (:meth:`step` and :meth:`rhs`
    raise elsewhere). Methods accept the record only when their scope says
    ``equations="any"``; the others take :meth:`as_explicit_system`.
    """

    dynamics: Callable = None
    constraint: Callable = None
    state_space: Any = None
    input_space: Any = None
    algebraic_space: Any = None
    disturbance: Any = None
    n_w: int | None = None
    constraint_jacobian: Callable | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()
    algebraic_names: tuple = ()
    xtol: float = 1e-12
    ftol: float = 1e-8
    max_iter: int = 100

    #: marks a system given by implicit equations (read by :class:`~ddma.core.Scope`)
    implicit = True

    def __post_init__(self):
        if not callable(self.dynamics):
            raise TypeError("dynamics must be callable f(x, xi, u, w)")
        if not callable(self.constraint):
            raise TypeError("constraint must be callable g(x, xi, u, w)")
        if not isinstance(self.algebraic_space, Box):
            raise TypeError("algebraic_space must be a Box (where the algebraic variables live)")
        if not isinstance(self.time, (DiscreteTime, ContinuousTime)):
            raise TypeError("time must be DiscreteTime or ContinuousTime")
        object.__setattr__(self, "algebraic_names", _labels(self.algebraic_names))
        super().__post_init__()

    # ------------------------------------------------------------------ basics
    @property
    def n_xi(self) -> int:
        """Number of algebraic variables (and of constraint equations)."""
        return int(self.algebraic_space.dim)

    @property
    def is_discrete_time(self) -> bool:
        """True when the time domain is discrete."""
        return isinstance(self.time, DiscreteTime)

    def capabilities(self) -> tuple:
        """Point dynamics (discrete time) or a vector field (continuous time)."""
        from ..bound.dynamics import PointDynamics, VectorField

        return (PointDynamics,) if self.is_discrete_time else (VectorField,)

    def _xi_rows(self, xi, k: int) -> np.ndarray:
        return _rows(xi, k, self.n_xi, "xi")

    def residual(self, x, xi, u, w=None) -> np.ndarray:
        """:math:`g(x, \\xi, u, w)` for one point or rows."""
        X, U, W, single = _batch(self, x, u, w)
        Xi = self._xi_rows(xi, X.shape[0])
        out = _checked(self.constraint(X, Xi, U, W), X.shape[0], self.n_xi)
        return out[0] if single else out

    def jacobian(self, x, xi, u, w=None) -> np.ndarray:
        """:math:`\\partial g / \\partial \\xi` for one point (:math:`n_\\xi \\times n_\\xi`) or
        rows (k, n_xi, n_xi): the given ``constraint_jacobian``, else central differences."""
        X, U, W, single = _batch(self, x, u, w)
        Xi = self._xi_rows(xi, X.shape[0])
        J = self._jac(X, Xi, U, W)
        return J[0] if single else J

    def _g(self, X, Xi, U, W):
        return _checked(self.constraint(X, Xi, U, W), X.shape[0], self.n_xi)

    def _jac(self, X, Xi, U, W) -> np.ndarray:
        k, m = X.shape[0], self.n_xi
        if self.constraint_jacobian is not None:
            J = np.asarray(self.constraint_jacobian(X, Xi, U, W), float)
            if J.shape != (k, m, m):
                raise ValueError(
                    f"constraint_jacobian must return shape {(k, m, m)}, got {J.shape}"
                )
            return J
        # differences that stay inside Xi (one-sided next to a bound), so g is only
        # evaluated where it is defined
        lo, hi = self._bounds()
        J = np.empty((k, m, m))
        h = 1e-6 * np.maximum(1.0, np.abs(Xi))
        for j in range(m):
            up = np.minimum(Xi[:, j] + h[:, j], hi[j])
            down = np.maximum(Xi[:, j] - h[:, j], lo[j])
            width = up - down
            width = np.where(width > 0, width, 1.0)
            A, B = Xi.copy(), Xi.copy()
            A[:, j], B[:, j] = up, down
            J[:, :, j] = (self._g(X, A, U, W) - self._g(X, B, U, W)) / width[:, None]
        return J

    # ------------------------------------------------------------------ solving
    def _bounds(self):
        return (
            np.asarray(self.algebraic_space.lo, float),
            np.asarray(self.algebraic_space.hi, float),
        )

    def _start(self, k: int) -> np.ndarray:
        lo, hi = self._bounds()
        finite = np.isfinite(lo) & np.isfinite(hi)
        mid = np.zeros_like(lo)
        mid[finite] = (lo[finite] + hi[finite]) / 2.0
        mid = np.clip(mid, lo, hi)
        return np.tile(mid, (k, 1))

    def _accept(self, X, Xi, U, W, G):
        """(ok, singular) at final points: singular where the Jacobian is (condition number
        above :data:`COND_MAX` or not finite); ok where Newton's estimate of the distance to
        the solution, |J^{-1} g|, is at most ftol (1 + |xi|)."""
        k = X.shape[0]
        ok, singular = np.zeros(k, bool), np.zeros(k, bool)
        if k == 0:
            return ok, singular
        J = self._jac(X, Xi, U, W)
        with np.errstate(all="ignore"):
            cond = np.linalg.cond(J)
        singular = ~np.isfinite(cond) | (cond > COND_MAX)
        fine = np.flatnonzero(~singular)
        if fine.size:
            d = np.linalg.solve(J[fine], G[fine][:, :, None])[:, :, 0]
            dist = np.max(np.abs(d), axis=1)
            ok[fine] = dist <= self.ftol * (1.0 + np.max(np.abs(Xi[fine]), axis=1))
        return ok, singular

    def _solve_rows(self, X, U, W, guess=None):
        """(xi rows, ok mask, singular mask). One finite-bounded algebraic variable: a
        Newton step kept inside a sign-change bracket (bisection otherwise) where g changes
        sign over Xi; projected damped Newton everywhere else. Singularity is judged at the
        final point only."""
        k, m = X.shape[0], self.n_xi
        lo, hi = self._bounds()
        Xi = self._start(k) if guess is None else np.clip(self._xi_rows(guess, k), lo, hi)
        ok, singular = np.zeros(k, bool), np.zeros(k, bool)
        rest = np.arange(k)
        if m == 1 and np.isfinite(lo[0]) and np.isfinite(hi[0]):
            br = self._bracketed(X, U, W, lo[0], hi[0])
            b = np.flatnonzero(br)
            if b.size:
                Xi[b], ok[b], singular[b] = self._solve_scalar(
                    X[b], U[b], W[b], Xi[b, 0], lo[0], hi[0]
                )
            rest = np.flatnonzero(~br)
        if rest.size:
            Xi[rest], ok[rest], singular[rest] = self._solve_newton(
                X[rest], U[rest], W[rest], Xi[rest], lo, hi
            )
        return Xi, ok, singular

    def _bracketed(self, X, U, W, lo, hi):
        k = X.shape[0]
        g_lo = self._g(X, np.full((k, 1), lo), U, W)[:, 0]
        g_hi = self._g(X, np.full((k, 1), hi), U, W)[:, 0]
        return np.sign(g_lo) * np.sign(g_hi) <= 0

    def _solve_newton(self, X, U, W, Xi, lo, hi):
        """Projected damped Newton inside the box [lo, hi], on rows. Where the Jacobian is
        singular at an iterate the iterate is moved a little (into the box) and Newton goes
        on; singularity is only reported at the final point."""
        k = X.shape[0]
        Xi = Xi.copy()
        G = self._g(X, Xi, U, W)
        active = np.ones(k, bool)
        for _ in range(int(self.max_iter)):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            J = self._jac(X[idx], Xi[idx], U[idx], W[idx])
            with np.errstate(all="ignore"):
                cond = np.linalg.cond(J)
            bad = ~np.isfinite(cond) | (cond > COND_MAX)
            if bad.any():
                # move off the singular point: a small step towards the inside of the box
                b = idx[bad]
                d = 1e-3 * np.maximum(1.0, np.abs(Xi[b]))
                room_up = hi - Xi[b]
                Xi[b] = np.clip(Xi[b] + np.where(room_up >= d, d, -d), lo, hi)
                G[b] = self._g(X[b], Xi[b], U[b], W[b])
            idx, J = idx[~bad], J[~bad]
            if idx.size == 0:
                continue
            g0 = G[idx]
            step = np.linalg.solve(J, -g0[:, :, None])[:, :, 0]
            n0 = np.max(np.abs(g0), axis=1)
            t = np.ones(idx.size)
            new = np.clip(Xi[idx] + step, lo, hi)
            Gn = self._g(X[idx], new, U[idx], W[idx])
            for _ in range(30):  # backtrack until the residual falls
                with np.errstate(invalid="ignore"):
                    worse = ~(np.max(np.abs(Gn), axis=1) < n0) & (n0 > 0)
                if not worse.any():
                    break
                t[worse] /= 2.0
                new[worse] = np.clip(Xi[idx[worse]] + t[worse, None] * step[worse], lo, hi)
                Gn[worse] = self._g(X[idx[worse]], new[worse], U[idx[worse]], W[idx[worse]])
            moved = np.max(np.abs(new - Xi[idx]), axis=1)
            Xi[idx], G[idx] = new, Gn
            done = moved <= self.xtol * (1.0 + np.max(np.abs(new), axis=1))
            done |= np.max(np.abs(Gn), axis=1) == 0
            active[idx[done]] = False
        ok, singular = self._accept(X, Xi, U, W, G)
        ok |= np.max(np.abs(G), axis=1) == 0
        ok &= ~singular
        return Xi, ok, singular

    def _solve_scalar(self, X, U, W, xi, lo, hi):
        """Bracketed Newton-bisection on [lo, hi] for one algebraic variable, on rows whose
        g changes sign (or vanishes) at the ends."""
        k = X.shape[0]
        xi = xi.copy()

        def col(v):
            return v[:, None]

        g_lo = self._g(X, np.full((k, 1), lo), U, W)[:, 0]
        g = self._g(X, col(xi), U, W)[:, 0]
        a, b = np.full(k, lo), np.full(k, hi)
        s_a = np.sign(g_lo)
        active = g != 0
        for _ in range(int(self.max_iter) + 60):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            gi = g[idx]
            # keep the bracket: replace the end with the sign of g
            same = np.sign(gi) == s_a[idx]
            a[idx[same]] = xi[idx[same]]
            b[idx[~same]] = xi[idx[~same]]
            J = self._jac(X[idx], col(xi[idx]), U[idx], W[idx])[:, 0, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                newton = xi[idx] - gi / J
            inside = np.isfinite(newton) & (newton > a[idx]) & (newton < b[idx])
            new = np.where(inside, newton, (a[idx] + b[idx]) / 2.0)
            moved = np.abs(new - xi[idx])
            xi[idx] = new
            g[idx] = self._g(X[idx], col(new), U[idx], W[idx])[:, 0]
            tol = self.xtol * (1.0 + np.abs(new))
            done = (moved <= tol) | (b[idx] - a[idx] <= tol) | (g[idx] == 0)
            active[idx[done]] = False
        Xi = col(xi)
        ok, singular = self._accept(X, Xi, U, W, col(g))
        ok |= g == 0
        ok &= ~singular
        return Xi, ok, singular

    def solve(self, x, u, w=None, *, guess=None) -> np.ndarray:
        """The algebraic variables :math:`\\xi = h(x, u, w) \\in \\Xi` with
        :math:`g(x, \\xi, u, w) = 0`, for one point or rows.

        Newton's method inside :math:`\\Xi` (one algebraic variable with finite bounds: a
        Newton step kept inside a sign-change bracket, else bisection; several: damped Newton
        projected onto the box), from ``guess`` or the centre of :math:`\\Xi`. Raises
        :class:`NotIndexOneError` where :math:`\\partial g / \\partial \\xi` is singular, and
        ``ValueError`` where no solution in :math:`\\Xi` is found. A numerical solution, not a
        proof: :func:`unique_algebraic_solution` proves there is at most one.
        """
        X, U, W, single = _batch(self, x, u, w)
        Xi, ok, singular = self._solve_rows(X, U, W, guess)
        if singular.any():
            i = int(np.flatnonzero(singular)[0])
            raise NotIndexOneError(
                f"dg/dxi is singular where the solver stopped for row {i}: the constraint "
                "cannot be solved for the algebraic variables there (index above 1, a "
                "singular point, or no solution nearby; ddma handles index 1 only)"
            )
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            raise ValueError(
                f"no solution of 0 = g(x, xi, u, w) with xi in the algebraic space was found "
                f"for row {i} ({int((~ok).sum())} of {len(ok)} rows): the state is not "
                "consistent for this input and disturbance, or the solver failed"
            )
        return Xi[0] if single else Xi

    def is_consistent(self, x, u, w=None) -> np.ndarray | bool:
        """True where :meth:`solve` finds :math:`\\xi \\in \\Xi` with
        :math:`g(x, \\xi, u, w) = 0` and an invertible :math:`\\partial g / \\partial \\xi`
        (numerical, point by point)."""
        X, U, W, single = _batch(self, x, u, w)
        _, ok, _ = self._solve_rows(X, U, W)
        return bool(ok[0]) if single else ok

    def index_one_at(self, x, u, w=None, xi=None):
        """True where :math:`\\partial g / \\partial \\xi` is invertible at the solution
        :math:`\\xi`, judged by its condition number (at most :data:`COND_MAX`, the threshold
        :meth:`solve` uses). With ``xi`` given, the Jacobian is judged there; without it, at the
        solution found by :meth:`solve`, and rows where no solution is found are False. A
        numerical check at points, not a proof over a region
        (:func:`unique_algebraic_solution` gives one)."""
        X, U, W, single = _batch(self, x, u, w)
        if xi is None:
            Xi, ok, _ = self._solve_rows(X, U, W)
        else:
            Xi, ok = self._xi_rows(xi, X.shape[0]), np.ones(X.shape[0], bool)
        with np.errstate(all="ignore"):
            c = np.linalg.cond(self._jac(X, Xi, U, W))
        out = ok & np.isfinite(c) & (c <= COND_MAX)
        return bool(out[0]) if single else out

    # ------------------------------------------------------------------ dynamics
    def _reduced(self, X, U, W) -> np.ndarray:
        X = np.asarray(X, float)
        U = np.asarray(U, float).reshape(X.shape[0], self.n_u)
        W = np.asarray(W, float).reshape(X.shape[0], self.n_w)
        Xi = self.solve(X, U, W)
        return _checked(self.dynamics(X, Xi, U, W), X.shape[0], self.n_x)

    def step(self, x, u, w=None) -> np.ndarray:
        """:math:`x^+ = f(x, h(x, u, w), u, w)` (discrete time), for one point or rows."""
        if not self.is_discrete_time:
            raise TypeError("step is for discrete time; use rhs")
        X, U, W, single = _batch(self, x, u, w)
        out = self._reduced(X, U, W)
        return out[0] if single else out

    def rhs(self, x, u, w=None) -> np.ndarray:
        """:math:`\\dot x = f(x, h(x, u, w), u, w)` (continuous time), for one point or rows."""
        if self.is_discrete_time:
            raise TypeError("rhs is for continuous time; use step")
        X, U, W, single = _batch(self, x, u, w)
        out = self._reduced(X, U, W)
        return out[0] if single else out

    def simulate(self, x0, inputs, disturbances=None) -> np.ndarray:
        """Trajectory :math:`x_0, \\dots, x_N` (discrete time), as
        :meth:`~ddma.core.DiscreteTimeSystem.simulate`."""
        return self.as_explicit_system().simulate(x0, inputs, disturbances)

    def as_explicit_system(self, name: str | None = None):
        """The ordinary system in :math:`x`: a :class:`~ddma.core.DiscreteTimeSystem` with
        step :math:`f(x, h(x, u, w), u, w)`, or a :class:`~ddma.core.ContinuousTimeSystem`
        with that vector field, on the same sets, time domain, outputs and names.

        Where exactly one :math:`\\xi \\in \\Xi` solves :math:`0 = g` for every
        :math:`(x, u, w)` (uniqueness from :func:`unique_algebraic_solution`, existence
        assumed), its runs are the runs of the implicit system with
        :math:`\\xi_k = h(x_k, u_k, w_k)` (in continuous time,
        :math:`\\xi(t) = h(x(t), u(t), w(t))`, which may jump: ddma's solution notion) [new,
        elementary; guide page *Implicit equations*, which also states what holds with
        uniqueness only or without it]. Its step or vector field raises where :meth:`solve`
        finds no :math:`\\xi \\in \\Xi`, and it uses :math:`h` to the solver's tolerance.
        """
        common = dict(
            state_space=self.state_space,
            input_space=self.input_space,
            disturbance=self.disturbance,
            n_w=self.n_w,
            output_space=self.output_space,
            initial=self.initial,
            time=self.time,
            measurement_noise=self.measurement_noise,
            output_map=self.output_map,
            name=self.name if name is None else name,
            state_names=self.state_names,
            input_names=self.input_names,
            disturbance_names=self.disturbance_names,
        )
        if self.is_discrete_time:
            return DiscreteTimeSystem(dynamics=_Reduced(self), **common)
        return ContinuousTimeSystem(vector_field=_Reduced(self), **common)

    def discretize(self, tau: float, substeps: int = 10, name: str | None = None):
        """The sampled system of the explicit form (continuous time only):
        :meth:`~ddma.core.ContinuousTimeSystem.discretize` of :meth:`as_explicit_system`
        (input and disturbance held over each period, so :math:`\\xi` follows :math:`x`)."""
        if self.is_discrete_time:
            raise TypeError("discretize is for continuous time")
        return self.as_explicit_system().discretize(tau, substeps, name)

    # ------------------------------------------------------------------ data
    def to_dict(self) -> dict:
        """Plain-data form: the signature, ``n_xi``, the algebraic space and ``implicit``."""
        out = super().to_dict()
        out["n_xi"] = self.n_xi
        out["algebraic_space"] = {
            "lo": np.asarray(self.algebraic_space.lo).tolist(),
            "hi": np.asarray(self.algebraic_space.hi).tolist(),
        }
        out["implicit"] = True
        return out
