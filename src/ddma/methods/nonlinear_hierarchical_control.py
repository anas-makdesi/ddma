"""Hierarchical control of nonlinear systems through a smaller model (Niu, Girard, Scarciotti 2026).

A concrete system :math:`\\dot x = f(x, u)`, :math:`y = C x`, and a smaller abstract one,

.. math::

   \\dot{\\hat x} = \\bar\\phi(\\hat x) + \\delta(\\hat x)\\, \\hat u, \\qquad
   \\hat y = C\\, p(\\hat x),

(source notation :math:`\\xi, v, \\psi` for :math:`\\hat x, \\hat u, \\hat y`) are tied by an
**invariance equation**: the map :math:`p` and the input :math:`l` satisfy
:math:`Dp(\\hat x)\\, \\bar\\phi(\\hat x) = f(p(\\hat x), l(\\hat x))` on a box :math:`V`
(`niu2026approximate` (14a)), so that the concrete system can follow :math:`p(\\hat x)` without
error while :math:`\\hat u = 0`. The controller works on the small system, the **interface**

.. math:: u = l(\\hat x) + K (x - p(\\hat x)) + s

runs the concrete one, and :math:`\\|x - p(\\hat x)\\|_M` bounds the output error. For linear
systems with :math:`p(\\hat x) = P \\hat x` this is :mod:`ddma.methods.hierarchical_control`
(Girard and Pappas 2009).

What is used, with the numbers of theory register R-0172:

- **item 1** (`niu2026approximate` Thms. 2 and 4): the simulation function and the error bound;
- **item 2**: the bound for quadratic functions without the factor :math:`\\sqrt 2` of the source:
  if :math:`f(x, l + K e) - f(p, l) = A e` for :math:`e = x - p(\\hat x)` and some :math:`A` in the
  convex hull of finitely many **vertex matrices**, all with :math:`M \\succeq C^\\top C` and
  :math:`A_j^\\top M + M A_j \\preceq -2 \\lambda M`, then :math:`w = \\|e\\|_M` obeys
  :math:`\\dot w \\le -\\lambda w + \\|Dp(\\hat x)\\, \\delta(\\hat x)\\, \\hat u\\|_M`;
- **item 3**: systems whose state matrix depends affinely on the input (:class:`BilinearSystem`,
  for example averaged power converters) have such maps in closed form, the curve (or surface) of
  steady states: :math:`\\bar\\phi = 0`, :math:`l(\\hat x) = \\hat x`
  (:func:`equilibrium_abstraction`; Remark 5 of the source), and
  :math:`G(\\hat x) = \\|Dp(\\hat x)\\|_M` is bounded *between* grid points too;
- **item 4**: a bound for one planned motion (:meth:`NonlinearDesign.plan_error`), usually far
  smaller than the bound for all inputs of a given size;
- **item 5**: with :math:`\\delta = 1 / G` the error is at most
  :math:`\\|\\hat u\\|_\\infty / \\lambda` everywhere, and no other :math:`\\delta` moves the
  small system faster under the same bound;
- **item 6**: the correction :math:`s` that shrinks the error rate most, scaled back so that
  :math:`u` stays in :math:`U`, never makes the bound worse.

Rounding is not certified: checks are in double precision with relative tolerances, listed as an
uncertified assumption on every guarantee.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.statespace import ContinuousTimeSystem
from ..numerics.certificates import (
    TOL,
    CertificateError,
    QuadraticCertificate,
    check_quadratic_decay,
    sdp_available,
)
from .approximate_bisimulation import LevelSetWitness

__all__ = [
    "BilinearSystem",
    "SmoothAbstraction",
    "NonlinearInterface",
    "NonlinearDesign",
    "NonlinearSimulationFunction",
    "PlanError",
    "equilibrium_abstraction",
    "linear_abstraction",
    "jacobian_vertices",
    "vertex_certificate",
    "design_interface",
    "moment",
]

NGS26 = "niu2026approximate"
NSS25 = "niu2025bridging"
#: at most this many grid points are used to bound a gain over the abstract state set
MAX_POINTS = 2_000_000
#: relative slack of the certificate checks in the norm of M (rounding)
SLACK = 1e-7
#: at most this many entries of a Jacobian may vary (2^k vertex matrices)
MAX_VARYING = 12


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _finite_box(X, name: str) -> Box:
    if not isinstance(X, Box) or not np.all(np.isfinite(np.r_[X.lo, X.hi])):
        raise ValueError(f"{name} must be a bounded ddma.core.Box")
    return X


# ----------------------------------------------------------------------------- systems


@dataclass(frozen=True, eq=False)
class BilinearSystem:
    """:math:`\\dot x = (A + \\sum_i u_i N_i) x + B u + c`, :math:`y = C x`, inputs in a box.

    ``A`` (n, n), ``N`` (m matrices of shape (n, n)), ``B`` (n, m), ``c`` (n,), ``C`` (q, n),
    ``input_space`` a bounded :class:`~ddma.core.Box`. With every ``N_i = 0`` it is a linear
    system."""

    A: np.ndarray
    N: Sequence
    B: np.ndarray
    c: np.ndarray
    C: np.ndarray
    input_space: Box
    name: str = ""

    def __post_init__(self):
        A = np.atleast_2d(np.asarray(self.A, float))
        n = A.shape[0]
        N = np.asarray(self.N, float)
        B = np.asarray(self.B, float).reshape(n, -1)
        c = np.asarray(self.c, float).ravel()
        C = np.atleast_2d(np.asarray(self.C, float))
        m = B.shape[1]
        if A.shape != (n, n) or N.shape != (m, n, n) or c.shape != (n,) or C.shape[1] != n:
            raise ValueError("shapes must be A (n, n), N (m, n, n), B (n, m), c (n,), C (q, n)")
        U = _finite_box(self.input_space, "input_space")
        if U.dim != m:
            raise ValueError(f"input_space must have {m} dimensions")
        for k, v in (("A", A), ("N", N), ("B", B), ("c", c), ("C", C)):
            if not np.all(np.isfinite(v)):
                raise ValueError(f"{k} must be finite")
            object.__setattr__(self, k, v)

    @property
    def n(self) -> int:
        """Number of states."""
        return self.A.shape[0]

    @property
    def m(self) -> int:
        """Number of inputs."""
        return self.B.shape[1]

    def state_matrix(self, u) -> np.ndarray:
        """:math:`A + \\sum_i u_i N_i`."""
        u = np.atleast_1d(np.asarray(u, float))
        return self.A + (u @ self.N.reshape(self.m, -1)).reshape(self.n, self.n)

    def rhs(self, x, u) -> np.ndarray:
        """:math:`\\dot x` at one state and input."""
        u = np.atleast_1d(np.asarray(u, float))
        return self.state_matrix(u) @ np.asarray(x, float) + self.B @ u + self.c

    def input_matrix(self, x) -> np.ndarray:
        """:math:`g(x) = \\partial \\dot x / \\partial u`, columns :math:`N_i x + B_i`."""
        return (self.N @ np.asarray(x, float)).T + self.B

    def steady_state(self, u) -> np.ndarray:
        """The state at rest under the constant input ``u``."""
        u = np.atleast_1d(np.asarray(u, float))
        return -np.linalg.solve(self.state_matrix(u), self.B @ u + self.c)

    def steady_state_slope(self, u) -> np.ndarray:
        """The derivative (n, m) of :meth:`steady_state`."""
        return -np.linalg.solve(self.state_matrix(u), self.input_matrix(self.steady_state(u)))

    def vertices(self, inputs: Box | None = None) -> list:
        """State matrices at the corners of a box of inputs (default: all inputs). Every
        :math:`A + \\sum_i u_i N_i` with ``u`` in the box is a convex combination of them."""
        box = _finite_box(self.input_space if inputs is None else inputs, "inputs")
        varying = [i for i in range(self.m) if np.any(self.N[i])]
        if len(varying) > MAX_VARYING:
            raise ValueError(f"more than {MAX_VARYING} inputs change the state matrix")
        out = []
        for corner in itertools.product(*((box.lo[i], box.hi[i]) for i in varying)):
            u = np.array(box.lo, float)
            u[varying] = corner
            out.append(self.state_matrix(u))
        return out

    def as_system(self) -> ContinuousTimeSystem:
        """The :class:`~ddma.core.ContinuousTimeSystem` with the same dynamics and output."""

        def field_(x, u, w):
            return x @ self.A.T + np.einsum("ki,iab,kb->ka", u, self.N, x) + u @ self.B.T + self.c

        return ContinuousTimeSystem(
            field_,
            _whole(self.n),
            self.input_space,
            output_space=_whole(self.C.shape[0]),
            output_map=lambda x: np.asarray(x, float) @ self.C.T,
            name=self.name,
        )


# ----------------------------------------------------------------------------- abstractions


@dataclass(frozen=True, eq=False)
class SmoothAbstraction:
    """An abstract system on the box ``states`` with the maps of `niu2026approximate` (14a).

    - ``p``: abstract state (r,) to concrete state (n,); ``slope``: its derivative (n, r);
    - ``feed``: :math:`l`, abstract state to concrete input (m,);
    - ``drift``: :math:`\\bar\\phi`, abstract state to (r,);
    - ``exact``: True when the invariance equation holds by construction; otherwise
      :meth:`residual` checks it at points and guarantees say so;
    - ``growth``: ``None`` or a function of ``(M, rate)`` that returns a number :math:`a` with
      :math:`G(\\hat x') \\le G(\\hat x)\\, e^{a \\|\\hat x' - \\hat x\\|_2}` for
      :math:`G = \\|Dp\\|_M` on the box, or ``None`` when it knows no such number for ``M``;
    - ``feeds``: ``None`` or a box that contains every ``feed`` value."""

    p: Callable
    slope: Callable
    feed: Callable
    drift: Callable
    states: Box
    exact: bool = False
    growth: Callable | None = None
    feeds: Box | None = None
    name: str = "abstraction"

    def __post_init__(self):
        _finite_box(self.states, "states")

    @property
    def r(self) -> int:
        """Number of abstract states."""
        return self.states.dim

    def residual(self, rhs: Callable, points) -> float:
        """Largest relative residual of
        :math:`Dp\\, \\bar\\phi = f(p, l)` over the rows of ``points``, for ``rhs(x, u)``.
        Each residual is divided by the largest of 1, the norms of both sides and
        :math:`\\|p\\|`."""
        worst = 0.0
        for z in np.atleast_2d(np.asarray(points, float)):
            x = np.asarray(self.p(z), float)
            a = np.asarray(self.slope(z), float) @ np.atleast_1d(self.drift(z))
            b = np.asarray(rhs(x, np.atleast_1d(self.feed(z))), float)
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError(f"the maps or the dynamics are not finite at x_hat = {z}")
            scale = max(1.0, np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(x))
            worst = max(worst, float(np.linalg.norm(a - b) / scale))
        return worst


def equilibrium_abstraction(system: BilinearSystem, states: Box | None = None) -> SmoothAbstraction:
    """The steady states of ``system`` as the abstract system: :math:`p(\\hat x)` is the state at
    rest under the constant input :math:`\\hat x`, :math:`l(\\hat x) = \\hat x`,
    :math:`\\bar\\phi = 0` (`niu2026approximate` Remark 5 and (31)).

    ``states``: a box inside the input set (default: the input set). The invariance equation holds
    by construction. For the growth of :math:`G` between grid points see R-0172, item 3."""
    V = _finite_box(system.input_space if states is None else states, "states")
    if V.dim != system.m:
        raise ValueError("the abstract states of the steady-state map are the inputs")
    if np.any(V.lo < system.input_space.lo) or np.any(V.hi > system.input_space.hi):
        raise ValueError("states must lie inside the input set")

    def growth(M, rate):
        # the bound needs the decay of the state matrices themselves, not of a closed loop
        if not np.any(system.N):
            return 0.0  # Dp is constant
        L = QuadraticCertificate(M, rate, "continuous", "given", ()).factor()
        Li = np.linalg.inv(L)
        rate = min(_decay_rate(L @ Ai @ Li) for Ai in system.vertices(V)) * (1 - 1e-9)
        if not rate > 0:
            return None
        return 2.0 * np.sqrt(sum(np.linalg.norm(L @ Ni @ Li, 2) ** 2 for Ni in system.N)) / rate

    return SmoothAbstraction(
        p=system.steady_state,
        slope=system.steady_state_slope,
        feed=lambda z: np.atleast_1d(np.asarray(z, float)),
        drift=lambda z: np.zeros(system.m),
        states=V,
        exact=True,
        growth=growth,
        feeds=V,
        name="steady states",
    )


def linear_abstraction(P, Q, F, states: Box) -> SmoothAbstraction:
    """The linear maps of `girard2009hierarchical` Thm. 2: :math:`p = P \\hat x`,
    :math:`l = Q \\hat x`, :math:`\\bar\\phi = F \\hat x`; :math:`G` is constant."""
    P, Q, F = (np.atleast_2d(np.asarray(a, float)) for a in (P, Q, F))
    return SmoothAbstraction(
        p=lambda z: P @ np.atleast_1d(z),
        slope=lambda z: P,
        feed=lambda z: Q @ np.atleast_1d(z),
        drift=lambda z: F @ np.atleast_1d(z),
        states=states,
        growth=lambda M, rate: 0.0,
        name="linear maps",
    )


# ----------------------------------------------------------------------------- certificates


def jacobian_vertices(lower, upper) -> list:
    """All matrices whose entries are the lower or the upper bound of a Jacobian matrix. When
    :math:`\\partial f / \\partial x \\in [` ``lower``, ``upper`` :math:`]` on a convex set, then
    :math:`f(x) - f(z) = A (x - z)` with :math:`A` in their convex hull (mean value theorem in
    integral form, [elementary])."""
    lo, hi = np.atleast_2d(np.asarray(lower, float)), np.atleast_2d(np.asarray(upper, float))
    if lo.shape != hi.shape or not np.all(np.isfinite(lo) & np.isfinite(hi)) or np.any(lo > hi):
        raise ValueError("lower and upper must be finite matrices with lower <= upper")
    idx = np.argwhere(lo < hi)
    if len(idx) > MAX_VARYING:
        raise ValueError(f"more than {MAX_VARYING} varying entries: too many vertex matrices")
    out = []
    for pick in itertools.product((0, 1), repeat=len(idx)):
        J = lo.copy()
        for (i, j), k in zip(idx, pick):
            if k:
                J[i, j] = hi[i, j]
        out.append(J)
    return out


def _decay_rate(F) -> float:
    """The largest :math:`a` with :math:`z^\\top F z \\le -a \\|z\\|^2`."""
    return -float(np.linalg.eigvalsh(0.5 * (F + F.T))[-1])


def _checked(M, vertices, C, rate, how) -> QuadraticCertificate:
    """The certificate if every vertex passes the eigenvalue check, else an error."""
    if not rate > 0:
        raise ValueError("rate must be positive")
    M = 0.5 * (np.asarray(M, float) + np.asarray(M, float).T)
    margins = []
    for A in vertices:
        ok, mar = check_quadratic_decay(M, A, C, rate, "continuous")
        if not ok:
            raise CertificateError(
                f"M fails M >= C^T C or the decay at rate {rate:g} for a vertex matrix "
                f"(margins {mar[0]:.3g}, {mar[1]:.3g})"
            )
        margins.append(mar)
    ev = np.linalg.eigvalsh(M)
    if not ev[0] > 1e-12 * ev[-1]:
        raise CertificateError("M must be positive definite")
    worst = tuple(float(min(col)) for col in zip(*margins))
    # the same two conditions in the norm of M: the tolerance above is relative to the largest
    # entries, which hides a failure when the entries of A or M differ by many orders of magnitude
    L = np.linalg.cholesky(M).T
    Li = np.linalg.inv(L)
    if np.linalg.norm(C @ Li, 2) > 1 + SLACK or any(
        _decay_rate(L @ A @ Li) < rate * (1 - SLACK) for A in vertices
    ):
        raise CertificateError(f"M fails M >= C^T C or the decay at rate {rate:g} (badly scaled)")
    return QuadraticCertificate(M, float(rate), "continuous", how, worst)


def vertex_certificate(
    vertices, C, rate: float, *, M=None, slopes=None, margin: float = 1e-6
) -> QuadraticCertificate:
    """One matrix :math:`M \\succeq C^\\top C` with
    :math:`A_j^\\top M + M A_j \\preceq -2 \\lambda M` for all ``vertices`` :math:`A_j` and
    :math:`\\lambda =` ``rate``.

    ``M`` given: only checked. Otherwise a semidefinite program (CVXPY) finds it; ``slopes`` is a
    list of matrices :math:`S_k` (typically :math:`Dp\\, \\delta` at a few abstract states) and the
    program makes the largest :math:`\\|S_k\\|_M` small (default: the trace of :math:`M`). The
    returned matrix has passed eigenvalue checks that do not trust the solver. ``margin``: relative
    slack asked from the solver."""
    vertices = [np.atleast_2d(np.asarray(A, float)) for A in vertices]
    if not vertices:
        raise ValueError("at least one vertex matrix is needed")
    C = np.atleast_2d(np.asarray(C, float))
    rate = float(rate)
    if not rate > 0:
        raise ValueError("rate must be positive")
    if M is not None:
        return _checked(M, vertices, C, rate, "given")
    if not sdp_available():
        raise ImportError("finding M needs CVXPY with Clarabel or SCS: pip install ddma[sdp]")
    import cvxpy as cp

    n = C.shape[1]
    X = cp.Variable((n, n), symmetric=True)
    size = max(1.0, float(np.linalg.norm(C, 2)) ** 2)
    cons = [X >> C.T @ C + margin * size * np.eye(n)]
    for A in vertices:
        D = A.T @ X + X @ A + 2 * rate * X
        cons.append(0.5 * (D + D.T) << -margin * size * np.eye(n))
    if slopes is None:
        goal = cp.trace(X)
    else:
        S = [np.asarray(s, float).reshape(n, -1) for s in slopes]
        big = max(float(np.linalg.norm(s, 2)) for s in S) or 1.0
        goal = cp.Variable()
        cons += [(s / big).T @ X @ (s / big) << goal * np.eye(s.shape[1]) for s in S]
    prob = cp.Problem(cp.Minimize(goal), cons)
    installed = cp.installed_solvers()
    for solver in ("CLARABEL", "SCS"):
        if solver not in installed:
            continue
        try:
            prob.solve(solver=solver)
        except (cp.SolverError, ValueError):
            continue
        if X.value is not None and np.all(np.isfinite(X.value)):
            try:
                return _checked(X.value, vertices, C, rate, "sdp")
            except CertificateError:
                continue
    raise CertificateError(f"no common M found at rate {rate:g}")


# ----------------------------------------------------------------------------- design


@dataclass(frozen=True, eq=False)
class NonlinearInterface:
    """The interface :math:`u = l(\\hat x) + K(x - p(\\hat x)) + s` (`niu2026approximate` (15)).

    ``input_matrix``: ``None`` (then :math:`s = 0`) or :math:`x \\mapsto g(x)`; then :math:`s`
    minimises :math:`\\|g(x) s - Dp(\\hat x) \\delta(\\hat x) \\hat u\\|_M` (the source's (43)) and
    is shortened, keeping its direction, until :math:`u` is in ``input_space`` (R-0172, item 6; for
    one input this is the source's saturation (44)). Implements :class:`ddma.core.Interface`."""

    abstraction: SmoothAbstraction
    K: np.ndarray
    factor: np.ndarray
    delta: Callable
    input_matrix: Callable | None = None
    input_space: Box | None = None
    name: str = field(default="nonlinear_interface", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The concrete input answering ``u_a`` at the pair ``(x_c, x_a)``."""
        x, z = np.asarray(x_c, float), np.atleast_1d(np.asarray(x_a, float))
        a = self.abstraction
        u = np.atleast_1d(a.feed(z)) + self.K @ (x - a.p(z))
        if self.input_matrix is None:
            return u
        target = self.factor @ np.asarray(a.slope(z)) @ (self.delta(z) * np.atleast_1d(u_a))
        s = np.linalg.lstsq(self.factor @ self.input_matrix(x), target, rcond=None)[0]
        if self.input_space is None:
            return u + s
        lo, hi = self.input_space.lo, self.input_space.hi
        if np.any(u < lo) or np.any(u > hi):
            return u  # the input without the correction is already outside: nothing to scale
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(s > 0, (hi - u) / s, np.where(s < 0, (lo - u) / s, np.inf))
        return np.clip(u + min(1.0, float(np.min(room))) * s, lo, hi)

    def to_dict(self) -> dict:
        """Plain-data form (the maps are functions and appear by name only)."""
        return {
            "type": "interface",
            "name": self.name,
            "abstraction": self.abstraction.name,
            "K": self.K.tolist(),
            "correction": self.input_matrix is not None,
        }


@dataclass(frozen=True, eq=False)
class NonlinearSimulationFunction:
    """:math:`W(\\hat x, x) = \\|x - p(\\hat x)\\|_M`, the square root of the source's quadratic
    simulation function (`niu2026approximate` Thm. 4)."""

    abstraction: SmoothAbstraction
    certificate: QuadraticCertificate

    def value(self, x_c, x_a) -> float:
        """:math:`\\|x - p(\\hat x)\\|_M`, at least the output distance."""
        return float(self.certificate.norm(np.asarray(x_c, float) - self.abstraction.p(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "nonlinear_simulation_function",
            "abstraction": self.abstraction.name,
            "certificate": self.certificate.to_dict(),
        }


@dataclass(frozen=True, eq=False)
class PlanError:
    """The proven error along one planned motion (:meth:`NonlinearDesign.plan_error`).

    ``bounds[k]`` bounds :math:`\\|x - p(\\hat x)\\|_M`, hence the output error, at ``times[k]``;
    between two times the larger neighbour holds. ``largest``: the maximum. ``certified``: False
    when the gain between the points or the region of the vertex matrices was only sampled. The
    assumptions listed by :meth:`NonlinearDesign.as_abstraction` apply in either case."""

    times: np.ndarray
    bounds: np.ndarray
    certified: bool

    @property
    def largest(self) -> float:
        """Largest bound over the plan."""
        return float(np.max(self.bounds))


@dataclass(frozen=True, eq=False)
class NonlinearDesign:
    """A concrete system, its smaller abstract system, the certificate and the interface
    (:func:`design_interface`).

    The abstract input is :math:`\\hat u` with
    :math:`\\dot{\\hat x} = \\bar\\phi(\\hat x) + \\delta(\\hat x) \\hat u`; ``delta`` is a positive
    scalar function, or the string ``"unit_gain"`` for :math:`1 / G(\\hat x)` (R-0172, item 5)."""

    concrete: ContinuousTimeSystem
    C: np.ndarray
    abstraction: SmoothAbstraction
    certificate: QuadraticCertificate
    K: np.ndarray
    interface: NonlinearInterface
    unit_gain: bool
    delta: Callable
    region: Box | None
    residual: float
    assumed: tuple = ()

    @property
    def rate(self) -> float:
        """The decay rate :math:`\\lambda`."""
        return self.certificate.rate

    @property
    def function(self) -> NonlinearSimulationFunction:
        """The simulation function."""
        return NonlinearSimulationFunction(self.abstraction, self.certificate)

    def gain(self, x_hat) -> float:
        """:math:`G(\\hat x) = \\|Dp(\\hat x)\\|_M`: how fast the target :math:`p(\\hat x)` moves
        per unit of speed of the abstract state."""
        S = np.asarray(self.abstraction.slope(np.atleast_1d(x_hat)), float)
        if not np.all(np.isfinite(S)):
            raise ValueError(f"the slope of p is not finite at x_hat = {x_hat}")
        return float(np.linalg.norm(self.certificate.factor() @ S, 2))

    def _growth(self):
        g = self.abstraction.growth
        a = None if g is None else g(self.certificate.M, self.rate)
        if a is not None and not (np.isfinite(a) and a >= 0):
            raise ValueError("growth must return None or a finite number that is not negative")
        return None if a is None else float(a)

    def _largest_gain(self, points: int):
        """``(sup of G delta over the abstract states, proven)``. Without ``unit_gain`` the bound
        is proven only for a constant ``delta`` and a known growth of ``G``."""
        if self.unit_gain:
            return 1.0, True
        V = self.abstraction.states
        k = max(2, int(round(points ** (1 / V.dim))))
        if k**V.dim > MAX_POINTS:
            raise ValueError("too many abstract dimensions for a grid of gains")
        axes = [np.linspace(a, b, k) for a, b in zip(V.lo, V.hi)]
        half = 0.5 * float(np.linalg.norm((np.asarray(V.hi) - np.asarray(V.lo)) / (k - 1)))
        Z = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=1)
        value = float(np.max([self.gain(z) * float(self.delta(z)) for z in Z]))
        if not np.isfinite(value):
            raise ValueError("delta is not finite on the abstract states")
        a = self._growth()
        if a is None or self.delta is not _one:
            return value, False
        return value * float(np.exp(a * half)), True

    def output_bound(self, nu: float, w0: float = 0.0, points: int = 2001) -> float:
        """Bound on :math:`\\|\\hat y - y\\|` for all abstract inputs with
        :math:`\\|\\hat u\\|_2 \\le` ``nu`` and a start with :math:`W \\le` ``w0``:
        :math:`\\max(w_0, \\nu \\sup G \\delta / \\lambda)` (R-0172, item 2), under the
        assumptions that :meth:`as_abstraction` lists. With a ``delta`` of the user the supremum is
        the largest value on a grid of about ``points`` points and not a proven bound. The
        correction is not used: it can only make the error smaller. Refused when the error can leave
        the region of the vertex matrices."""
        if not (nu >= 0 and w0 >= 0):
            raise ValueError("nu and w0 must be nonnegative")
        eps = max(float(w0), self._largest_gain(points)[0] * float(nu) / self.rate)
        self._check_region(eps)
        return eps

    def input_bound(self, error: float) -> float:
        """Bound on :math:`\\|u - l(\\hat x)\\|_2` while :math:`W \\le` ``error``, without the
        correction :math:`s`: :math:`\\|K M^{-1/2}\\|` times ``error``."""
        return float(np.linalg.norm(self.K @ np.linalg.inv(self.certificate.factor()), 2)) * error

    def travel_time(self, start: float, end: float, error: float, points: int = 20001) -> float:
        """Time in which one abstract state can move from ``start`` to ``end`` when the error must
        stay below ``error``: :math:`\\int G / (\\lambda\\, \\mathrm{error})` (R-0172, item 5;
        trapezoidal rule; needs zero drift and one abstract state)."""
        V = self.abstraction.states
        if self.abstraction.r != 1:
            raise ValueError("travel_time needs one abstract state")
        if not (error > 0 and np.isfinite(error)):
            raise ValueError("error must be positive")
        if not (V.lo[0] <= min(start, end) and max(start, end) <= V.hi[0]):
            raise ValueError("the motion leaves the abstract state set")
        z = np.linspace(float(start), float(end), int(points))
        if any(np.any(self.abstraction.drift(np.array([t]))) for t in (z[0], z[-1], z.mean())):
            raise ValueError("travel_time needs an abstract system without drift")
        G = np.array([self.gain([t]) for t in z])
        area = float(abs(np.sum(0.5 * (G[1:] + G[:-1]) * np.diff(z))))
        return area / (self.rate * float(error))

    def plan_error(self, times, states, w0: float = 0.0, refine: int = 50) -> PlanError:
        """The error along the motion that joins the abstract ``states`` (k, r) at ``times`` (k,)
        by straight lines (R-0172, item 4), under the assumptions that :meth:`as_abstraction` lists.
        Needs zero drift, so that every such motion can be commanded. Each segment is cut into
        ``refine`` pieces."""
        t = np.asarray(times, float).ravel()
        Z = np.asarray(states, float).reshape(len(t), -1)
        V = self.abstraction.states
        if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.all(np.isfinite(t)):
            raise ValueError("times must increase strictly")
        if not np.all(np.isfinite(Z)) or np.any(Z < V.lo) or np.any(Z > V.hi):
            raise ValueError("the plan leaves the abstract state set")
        if not (w0 >= 0 and int(refine) >= 1):
            raise ValueError("w0 must be nonnegative and refine positive")
        a, lam, w = self._growth(), self.rate, float(w0)
        T, B, path = [t[0]], [w], [Z[0]]
        for k in range(len(t) - 1):
            h = (t[k + 1] - t[k]) / refine
            step = (Z[k + 1] - Z[k]) / refine
            speed = float(np.linalg.norm(step)) / h
            decay = float(np.exp(-lam * h))
            for i in range(refine):
                mid = Z[k] + (i + 0.5) * step
                if np.any(self.abstraction.drift(mid)):
                    raise ValueError("plan_error needs an abstract system without drift")
                push = 0.0
                if speed > 0:
                    grow = 1.0 if a is None else np.exp(0.5 * a * np.linalg.norm(step))
                    push = self.gain(mid) * float(grow) * speed / lam
                w = decay * w + (1.0 - decay) * push
                T.append(t[k] + (i + 1) * h)
                B.append(w)
                path.append(Z[k] + (i + 1) * step)
        self._check_region(max(B), np.array(path))
        return PlanError(np.array(T), np.array(B), a is not None and self.region is None)

    def abstract_system(self) -> ContinuousTimeSystem:
        """The abstract system :math:`\\dot{\\hat x} = \\bar\\phi + \\delta \\hat u`,
        :math:`\\hat y = C p(\\hat x)`, as a record of the core."""
        a = self.abstraction

        def field_(z, v, w):
            return np.array([a.drift(zi) + self.delta(zi) * vi for zi, vi in zip(z, v)])

        def out(z):
            z = np.asarray(z, float)
            if z.ndim == 1:
                return self.C @ a.p(z)
            return np.array([self.C @ a.p(zi) for zi in z])

        return ContinuousTimeSystem(
            field_,
            a.states,
            _whole(a.r),
            output_space=self.concrete.output_space,
            output_map=out,
            name=f"{a.name} of {self.concrete.name}".strip(),
        )

    def simulate(
        self, x0, x_hat0, u_hat, t_end: float, *, breaks=(), n_eval=2001, rtol=1e-9, max_step=None
    ) -> dict:
        """Joint run of both systems for ``u_hat(t, x_hat)`` (numerical; ``breaks``:
        times where ``u_hat`` jumps; ``max_step``: longest step of the solver, default
        ``t_end`` / 500, so that short pulses are not skipped). Returns ``t``, ``x``, ``x_hat``,
        ``u``, ``y``, ``y_hat``, ``W``."""
        from scipy.integrate import solve_ivp

        a, n = self.abstraction, self.C.shape[1]
        cuts = [0.0, *sorted({float(b) for b in breaks if 0 < b < t_end}), float(t_end)]
        T = np.linspace(0.0, float(t_end), int(n_eval))
        s = np.r_[np.ravel(x0), np.ravel(x_hat0)].astype(float)
        ts, xs, zs, us = [], [], [], []
        for t0, t1 in zip(cuts[:-1], cuts[1:]):
            inside = t1 - 1e-12 * max(1.0, t1)  # the input just before a jump, not after it

            def abstract_input(t, z, last=inside):
                return np.atleast_1d(u_hat(min(t, last), z))

            def rhs(t, q):
                x, z = q[:n], q[n:]
                v = abstract_input(t, z)
                u = self.interface.concrete_inputs(x, z, v)
                return np.r_[self.concrete.rhs(x, u), a.drift(z) + self.delta(z) * v]

            keep = T[(T >= t0) & ((T < t1) | (t1 == cuts[-1]))]
            grid = keep if t1 in keep else np.r_[keep, t1]
            sol = solve_ivp(
                rhs,
                (t0, t1),
                s,
                method="DOP853",
                t_eval=grid,
                rtol=rtol,
                atol=0.1 * rtol,
                max_step=float(t_end) / 500 if max_step is None else max_step,
            )
            if not sol.success:
                raise RuntimeError(f"the integration failed: {sol.message}")
            s = sol.y[:, -1]
            for tk, q in zip(sol.t[: len(keep)], sol.y.T):
                ts.append(tk)
                xs.append(q[:n])
                zs.append(q[n:])
                us.append(self.interface.concrete_inputs(q[:n], q[n:], abstract_input(tk, q[n:])))
        X, Z = np.array(xs), np.array(zs)
        return {
            "t": np.array(ts),
            "x": X,
            "x_hat": Z,
            "u": np.array(us),
            "y": X @ self.C.T,
            "y_hat": np.array([self.C @ a.p(z) for z in Z]),
            "W": np.array([self.function.value(x, z) for x, z in zip(X, Z)]),
        }

    def _check_region(self, eps: float, Z=None, points: int = 2001) -> None:
        """Refuse an error ``eps`` with which the concrete state can leave ``region`` around the
        abstract states ``Z`` (default: samples of all of them)."""
        if self.region is None:
            return
        half = eps * np.sqrt(np.diag(np.linalg.inv(self.certificate.M)))
        if Z is None:
            V = self.abstraction.states
            Z = V.lo + (V.hi - V.lo) * np.random.default_rng(0).random((points, V.dim))
            Z = np.vstack([V.lo, V.hi, Z])
        X = np.array([self.abstraction.p(z) for z in Z])
        if np.any(X - half < self.region.lo) or np.any(X + half > self.region.hi):
            raise CertificateError(
                f"with an error up to {eps:.3g} the concrete state can leave the region where the "
                "vertex matrices hold; use smaller inputs or a smaller start error"
            )

    def as_abstraction(self, nu: float, w0: float = 0.0) -> Abstraction:
        """The :class:`ddma.core.Abstraction` for abstract inputs with
        :math:`\\|\\hat u\\|_2 \\le` ``nu`` and starts with :math:`W \\le` ``w0``: relation kind
        ``simulation_function``, abstract system on the left, precision :meth:`output_bound`."""
        sup, proven = self._largest_gain(2001)
        eps = self.output_bound(nu, w0)
        relation = Relation(
            "simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(eps),
            witness=LevelSetWitness(self.function, eps),
            interface=self.interface,
        )
        a = self.abstraction
        assumptions = [
            Assumption(
                "invariance_equation",
                "Dp phi = f(p, l) on the abstract states, with Dp the derivative of p: "
                + ("holds by construction" if a.exact else "checked at sampled points only")
                + f" (relative residual {self.residual:.1e})",
                certified=a.exact,
            ),
            Assumption(
                "certificate",
                "one M >= C^T C decays at the rate lambda for every vertex matrix (eigenvalues, "
                f"relative tolerance {TOL:g}; margins {self.certificate.margins[0]:.3g}, "
                f"{self.certificate.margins[1]:.3g})",
                parameters={"rate": self.rate},
            ),
            Assumption(
                "gain",
                f"||Dp delta||_M <= {sup:.6g} on the abstract states"
                + ("" if proven else " (largest value on a grid, not a proven bound)"),
                certified=proven,
            ),
            Assumption(
                "abstract_controller",
                f"the abstract controller keeps ||u_hat|| <= {nu:g} and the abstract state in its "
                "box at all times",
                parameters={"nu": float(nu)},
                certified=False,
            ),
            Assumption(
                "rounding",
                "floating-point rounding in the checks is not certified",
                certified=False,
            ),
        ]
        assumptions += [Assumption(k, text, certified=False) for k, text in self.assumed]
        if np.any(self.K) or not a.exact:
            assumptions.append(
                Assumption(
                    "concrete_inputs",
                    "the interface values are admissible inputs; "
                    f"|K (x - p(x_hat))| <= {self.input_bound(eps):.3g}",
                    certified=False,
                )
            )
        if self.interface.input_matrix is not None:
            assumptions.append(
                Assumption(
                    "solutions",
                    "the closed loop has solutions although the correction s can jump where the "
                    "input matrix g(x) loses rank",
                    certified=False,
                )
            )
        if self.region is not None:
            assumptions.append(
                Assumption(
                    "region",
                    "the error ellipsoids around p(x_hat) stay in the region where the vertex "
                    "matrices hold (checked at sampled points)",
                    certified=False,
                )
            )
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=tuple(assumptions),
            sources=(Citation(NGS26, "Def. 3, Thms. 2 and 4"),),
            results=("R-0172",),
            note="quadratic simulation function and nonlinear interface",
        )
        g_err = Guarantee(
            ErrorBound(
                metric="||y_hat(t) - y(t)||_2 for all t along the joint runs through the interface",
                value=eps,
            ),
            depends_on=(g_rel,),
            sources=(Citation(NGS26, "Thm. 2"),),
            results=("R-0172",),
        )
        method = Method(
            "ddma.nonlinear_hierarchical_control",
            sources=(Citation(NGS26, "Thm. 4"),),
            parameters={"rate": self.rate, "nu": float(nu), "w0": float(w0)},
        )
        return Abstraction(self.concrete, self.abstract_system(), relation, (g_rel, g_err), method)

    def follow_output(self, x, u) -> tuple:
        """The abstract state with the output of the concrete state ``x`` and the abstract input
        that keeps the outputs equal under the concrete input ``u`` (the link (22) of
        `niu2026approximate`; R-0172, item 7). For one output and one abstract state, where the
        output :math:`C p` is strictly monotone on the abstract states."""
        if self.abstraction.r != 1 or self.C.shape[0] != 1:
            raise ValueError("follow_output needs one output and one abstract state")
        from scipy.optimize import brentq

        a, V = self.abstraction, self.abstraction.states
        y = float(self.C[0] @ np.asarray(x, float))

        def gap(z):
            return float(self.C[0] @ a.p(np.array([z]))) - y

        lo, hi = float(V.lo[0]), float(V.hi[0])
        glo, ghi = gap(lo), gap(hi)
        if glo * ghi > 0:
            raise ValueError("no abstract state in the box has this output")
        z = lo if glo == 0 else hi if ghi == 0 else brentq(gap, lo, hi, xtol=1e-13, rtol=1e-13)
        zz = np.array([z])
        slope = float(self.C[0] @ np.asarray(a.slope(zz))[:, 0])
        if slope == 0:
            raise ValueError("the output does not change with the abstract state here")
        speed = float(self.C[0] @ self.concrete.rhs(x, np.atleast_1d(u))) / slope
        return zz, np.array([(speed - float(a.drift(zz)[0])) / float(self.delta(zz))])


def _one(z) -> float:
    return 1.0


def design_interface(
    system,
    abstraction: SmoothAbstraction,
    *,
    rate: float,
    M=None,
    C=None,
    K=None,
    vertices=None,
    delta="unit_gain",
    correction: bool = False,
    input_matrix: Callable | None = None,
    region: Box | None = None,
    slopes_at: int = 21,
) -> NonlinearDesign:
    """The interface and the error certificate for ``abstraction`` (R-0172; `niu2026approximate`
    Thm. 4 with a quadratic function).

    ``system``: a :class:`BilinearSystem`, or a :class:`~ddma.core.ContinuousTimeSystem` without
    disturbance; the latter needs the output matrix ``C`` and the ``vertices`` whose convex hull
    contains the matrices :math:`A` of R-0172, item 2 (for example :func:`jacobian_vertices` of the
    closed loop with ``K``), valid on the convex box ``region`` (``None``: everywhere; a bounded
    state set of the system is always part of it). ddma cannot prove that the vertices are right:
    it refuses those that fail for some sampled errors and lists the rest as an assumption.
    The output map must be :math:`x \\mapsto C x`.

    - ``rate``: the decay rate :math:`\\lambda` to certify; ``M``: given or found
      (:func:`vertex_certificate`, with the slopes at ``slopes_at`` abstract states per axis);
    - ``K``: feedback gain (m, n), default 0. For a :class:`BilinearSystem` only when the state
      matrix does not depend on the input;
    - ``delta``: ``"unit_gain"``, or a positive function of the abstract state, or ``None`` for 1;
    - ``correction``: use the least-squares correction :math:`s` of the source; needs
      ``input_matrix`` (:math:`g(x)`) for a general system, which must then be affine in the
      input."""
    V = abstraction.states
    bilinear = isinstance(system, BilinearSystem)
    if bilinear:
        if vertices is not None or C is not None or region is not None:
            raise ValueError("vertices, C and region follow from a BilinearSystem")
        C = system.C
        concrete, m, U = system.as_system(), system.m, system.input_space
        input_matrix = system.input_matrix
    else:
        if not isinstance(system, ContinuousTimeSystem):
            raise TypeError("system must be a BilinearSystem or a ddma.core.ContinuousTimeSystem")
        if system.disturbance is not None or system.n_w:
            raise ValueError("disturbances are not covered (R-0172)")
        if C is None or vertices is None:
            raise ValueError("a general system needs C and vertices")
        concrete, m, U = system, system.n_u, system.input_space
        if correction and not isinstance(U, Box):
            raise TypeError("the correction needs a Box as input set")
        if correction and input_matrix is None:
            raise ValueError("the correction needs input_matrix")
        X = system.state_space
        if isinstance(X, Box) and np.any(np.isfinite(np.r_[X.lo, X.hi])):
            region = X if region is None else Box(
                np.maximum(region.lo, X.lo), np.minimum(region.hi, X.hi)
            )  # fmt: skip
    C = np.atleast_2d(np.asarray(C, float))
    n = C.shape[1]
    K = np.zeros((m, n)) if K is None else np.asarray(K, float).reshape(m, n)
    axes = [np.linspace(a, b, slopes_at) for a, b in zip(V.lo, V.hi)]
    if slopes_at**V.dim > MAX_POINTS:
        raise ValueError("too many abstract dimensions: lower slopes_at")
    grid = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=1)
    points = [np.asarray(abstraction.p(z), float).ravel() for z in grid]
    decided = _check_maps(abstraction, grid, points, U)
    assumed = []
    if not (decided or abstraction.exact):
        assumed.append(("slope", "the given slope is the derivative of p (rounding hides it)"))
    if bilinear:
        if np.any(K) and np.any(system.N):
            raise ValueError("a gain K needs a state matrix that does not depend on the input")
        inputs = U if abstraction.feeds is None else abstraction.feeds
        vertices = [A + system.B @ K for A in system.vertices(inputs)]
        residual = abstraction.residual(system.rhs, grid)
    else:
        residual = abstraction.residual(concrete.rhs, grid)
        vertices = [np.atleast_2d(np.asarray(A, float)) for A in vertices]
        for x in points:
            y = np.ravel(concrete.output_map(x[None, :])) if concrete.output_map else x
            if y.shape != (C.shape[0],) or not np.allclose(y, C @ x, rtol=1e-9, atol=1e-9):
                raise ValueError(
                    "the output map of the system is not x -> C x (without an output map the "
                    "output is the state)"
                )
        where = "everywhere" if region is None else "on the region"
        assumed.append(("vertices", "the hull of the vertex matrices contains the matrices A with "
                        f"f(x, l + K e) - f(p, l) = A e {where} (R-0172, item 2)"))  # fmt: skip
        assumed.append(("output", "the output is C x (checked at p of sampled abstract states)"))
        if not isinstance(X, Box):
            assumed.append(("state_set", "the concrete state stays in the state set"))
        if correction:
            assumed.append(("input_matrix", "f is affine in u with the given input matrix g(x)"))
    if residual > 1e-7:
        raise ValueError(f"the invariance equation fails: relative residual {residual:.2g}")
    unit = isinstance(delta, str)
    if unit and delta != "unit_gain":
        raise ValueError("delta must be 'unit_gain', a function or None")
    if unit or delta is None:
        scale = _one
    else:

        def scale(z):
            return float(np.squeeze(delta(z)))

    slopes = [np.asarray(abstraction.slope(z), float) * float(scale(z)) for z in grid]
    cert = vertex_certificate(vertices, C, rate, M=M, slopes=slopes)
    L = cert.factor()
    if not bilinear:
        _check_decay(concrete, abstraction, grid, points, K, cert, region, X)
    if unit:

        def scale(z):
            G = float(np.linalg.norm(L @ np.asarray(abstraction.slope(z), float), 2))
            if not G > 0:
                raise ValueError(f"delta = 1 / G is not defined where Dp is zero (x_hat = {z})")
            return 1.0 / G

    if not all(np.isfinite(d) and d > 0 for d in (float(scale(z)) for z in grid)):
        raise ValueError("delta must be positive and finite on the abstract states")
    itf = NonlinearInterface(
        abstraction, K, L, scale, input_matrix if correction else None, U if correction else None
    )
    return NonlinearDesign(
        concrete,
        C,
        abstraction,
        cert,
        K,
        itf,
        unit,
        scale,
        region,
        float(residual),
        tuple(assumed),
    )


def _check_maps(a: SmoothAbstraction, grid, points, U) -> bool:
    """Refuse maps that are not finite, whose inputs leave ``U`` or the box ``feeds``, or whose
    slope is not the derivative of ``p``, at the abstract states ``grid``. The slope is compared row
    by row with central differences for several steps; False when rounding leaves a row open."""
    F = np.array([np.atleast_1d(a.feed(z)) for z in grid], float)
    S = np.array([np.asarray(a.slope(z), float).reshape(-1, a.r) for z in grid])
    if not all(np.all(np.isfinite(v)) for v in (F, S, np.array(points))):
        raise ValueError("p, its slope and l must be finite on the abstract states")
    tol = 1e-12 * (1 + np.abs(F))
    boxes = [(a.feeds, "its box feeds"), (U, "the input set")]
    for box, name in boxes:
        if isinstance(box, Box):
            bad = np.any(F < box.lo - tol) or np.any(F > box.hi + tol)
        else:
            bad = box is not None and not np.all(box.contains(F))
        if bad:
            raise ValueError(f"the abstraction feeds inputs outside {name}")
    V, eps = a.states, np.finfo(float).eps
    width = np.asarray(V.hi) - np.asarray(V.lo)
    sizes = np.abs(S).max(axis=0)
    decided = True

    def compare(z, i, h):
        """Per row: the step can decide, and the difference quotient contradicts the slope."""
        z = np.array(z, float)
        z[i] = np.clip(z[i], V.lo[i] + h, V.hi[i] - h)
        up, down = z.copy(), z.copy()
        up[i] += h
        down[i] -= h
        P, Q = np.ravel(a.p(up)), np.ravel(a.p(down))
        fd = (P - Q) / (2 * h)
        col = np.asarray(a.slope(z), float).reshape(-1, a.r)[:, i]
        size = np.maximum(sizes[:, i], np.maximum(np.abs(col), np.abs(fd)))
        noise = (1e-13 * np.abs(P) + 8 * eps * abs(z[i]) * size) / h
        return noise <= 1e-3 * size, np.abs(fd - col) > 1e-3 * size + noise

    for i in np.flatnonzero(width):
        for z in grid:
            told = [compare(z, i, h * width[i]) for h in (1e-3, 1e-5, 1e-7, 1e-9)]
            good = np.any([sharp & ~off for sharp, off in told], axis=0)
            if np.any(~good & np.any([off for _, off in told], axis=0)):
                raise ValueError(f"slope is not the derivative of p at x_hat = {z}")
            decided = decided and bool(np.all(good))
    return decided


def _check_decay(system, a: SmoothAbstraction, grid, points, K, cert, region, states) -> None:
    """Refuse vertex matrices that clearly miss the system. R-0172, item 2 asks for
    :math:`e^\\top M (f(x, l + K e) - f(p, l)) \\le -\\lambda \\|e\\|_M^2` with
    :math:`x = p + e`; this is tried for some :math:`e`, small and large, with ``x`` in the region
    and the state set and the input in the input set: along the axes, at random, and along the
    worst directions of a difference quotient. Differentiability is not needed. Passing is not a
    proof."""
    L, P, U = cert.factor(), np.array(points), system.input_space
    Li = np.linalg.inv(L)
    n = P.shape[1]
    size = np.maximum(np.ptp(P, axis=0), 1e-3 * np.abs(P).max(axis=0))
    size[size == 0] = 1.0
    rng = np.random.default_rng(0)
    axes = np.diag(size)
    fixed = np.vstack([axes, -axes, rng.normal(size=(2 * n, n)) * size])

    def room(box, q, d):
        """The largest t <= 1 with q + t d in the box."""
        if not isinstance(box, Box) or not np.any(d):
            return 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d > 0, box.hi - q, box.lo - q) / d
        return max(0.0, min(1.0, float(np.min(t[d != 0]))))

    for z, x in zip(grid, P):
        feed = np.atleast_1d(np.asarray(a.feed(z), float))
        f0 = np.asarray(system.rhs(x, feed), float)

        def change(d, t, x=x, feed=feed, f0=f0):
            """``(e, f(x + e, l + K e) - f(x, l), f(x + e, ...))`` for e = t d cut to the sets."""
            t = t * min(room(region, x, d), room(U, feed, K @ d))
            e = (x + t * d) - x
            u = feed + K @ e
            if not np.any(e):
                return None
            if isinstance(U, Box):
                u = np.clip(u, U.lo, U.hi)
            elif np.any(K) and not np.all(U.contains(u[None, :])):
                return None
            if not isinstance(states, Box) and not np.all(states.contains((x + e)[None, :])):
                return None
            f1 = np.asarray(system.rhs(x + e, u), float)
            if not np.all(np.isfinite(f1)):
                raise ValueError(f"the dynamics are not finite at x = {x + e}")
            return e, f1 - f0, f1

        J = np.zeros((n, n))
        for i, d in enumerate(axes):
            got = change(d, 1e-5) or change(-d, 1e-5)
            if got:
                J[:, i] = got[1] / got[0][i]
        F = L @ J @ Li
        worst = (Li @ np.linalg.eigh(0.5 * (F + F.T))[1]).T
        worst = worst / np.max(np.abs(worst) / size, axis=1, keepdims=True)
        for d in np.vstack([fixed, worst, -worst]):
            for t in (1.0, 1e-3):
                got = change(d, t)
                if got is None:
                    continue
                e, df, f1 = got
                w = float(np.linalg.norm(L @ e))
                noise = sum(np.linalg.norm(L @ v) for v in (f0, f1, cert.rate * x))
                if (L @ e) @ (L @ df) > -cert.rate * w**2 * (1 - 1e-6) + 1e-9 * w * noise:
                    raise CertificateError(
                        f"at x_hat = {z} the error e = {e} does not shrink at the rate "
                        f"{cert.rate:g}: the vertex matrices do not describe the system (with K)"
                    )


# ----------------------------------------------------------------------------- moments


def moment(A, B, C, S, L) -> tuple:
    """The moment :math:`C \\Pi` of :math:`(A, B, C)` at :math:`(S, L)` and the matrix
    :math:`\\Pi` with :math:`\\Pi S = A \\Pi + B L` (`niu2025bridging` Def. 1, (3)). ``S`` and
    ``A`` must have no common eigenvalue. The columns of :math:`\\Pi` are the abstraction map of
    `girard2009hierarchical` (8) for :math:`F = S`, :math:`Q = L` (`niu2025bridging` Thm. 4)."""
    from scipy.linalg import solve_sylvester

    A, B, C, S, L = (np.atleast_2d(np.asarray(a, float)) for a in (A, B, C, S, L))
    ea, es = np.linalg.eigvals(A), np.linalg.eigvals(S)
    if np.min(np.abs(ea[:, None] - es[None])) <= 1e-9 * max(1.0, np.max(np.abs(np.r_[ea, es]))):
        raise ValueError("A and S have a common eigenvalue: the moment is not defined")
    Pi = solve_sylvester(A, -S, -B @ L)
    return C @ Pi, Pi
