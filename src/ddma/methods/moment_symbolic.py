"""Grid abstraction of a random differential equation by its flow without noise (Zamani,
Mohajerin Esfahani, Majumdar, Abate and Lygeros 2014, `zamani2014symbolic`).

Catalogue #32 (wave 6). A random system whose runs forget where they started, on average, is
followed by a finite system **without** randomness: a grid point moves to the grid point nearest
to where the noise-free flow takes it after one period :math:`\\tau`. At every sampling instant the
average distance between the two is at most :math:`\\varepsilon`
(:class:`~ddma.core.MomentDistance`, relation kind ``"moment_simulation"``).

Notation (ddma notation table; source symbols in brackets)
----------------------------------------------------------

- :math:`dx = f(x, u)\\,dt + \\sum_i (F_i x + G_i)\\,dB_i`: the random system
  (:class:`~ddma.core.JumpDiffusionSystem` or :class:`~ddma.core.LinearJumpDiffusion`);
  :math:`\\bar\\xi_{x u}(t)`: the flow of :math:`\\dot x = f(x, u)`, without noise.
- :math:`\\|e\\|_M^2 = e^\\top M e` with :math:`M \\succ 0` (:math:`P` in the source);
  :math:`|x|_M = (E\\|x\\|_M^2)^{1/2}` for a random variable.
- :math:`\\kappa`: decay of the average squared gap of two runs with the same noise;
  :math:`\\rho = e^{-\\kappa\\tau/2}`; :math:`a` with
  :math:`\\sum_i F_i^\\top M F_i \\preceq a M`: how strongly the noise grows with the state.
- :math:`h` (:math:`h(\\sigma, \\tau)`): a bound on :math:`E\\|\\xi_{q u}(\\tau) -
  \\bar\\xi_{q u}(\\tau)\\|_M^2` over the grid points and inputs, what the noise does in one
  period; :math:`\\eta_M`: the largest :math:`\\|\\cdot\\|_M` of a rounding error.
- :math:`\\varepsilon`: precision of the relation; :math:`\\underline\\alpha`:
  :math:`\\underline\\alpha\\|e\\| \\le \\|e\\|_M`.

The result (theory register R-0109)
-----------------------------------

If :math:`\\varepsilon_M (1 - \\rho) \\ge \\sqrt h + \\eta_M`, then
:math:`R = \\{(q, x) : |x - q|_M \\le \\varepsilon_M\\}` is an approximate simulation relation from
the grid system to the sampled random system, with precision
:math:`\\varepsilon = \\varepsilon_M / \\underline\\alpha` for the distance
:math:`(E\\|x - q\\|^2)^{1/2}`. This is `zamani2014symbolic`, Thm. 5.1, with two changes: the
triangle inequality is used for :math:`|\\cdot|_M` itself, so no bound on the slope of the
Lyapunov function is needed, and the constants are ddma's, because the printed
:math:`h` and input term are too small (R-0107, item 4; R-0109). :math:`h` is exact for a linear
system and a bound for a nonlinear one.

What it is good for
-------------------

The abstraction has no randomness, so a controller made on it is a **plan**: a list of inputs
(:class:`MomentPlan`). Along the plan the real state is near the planned grid point

- on average at each instant (:attr:`MomentPlan.average_gap`),
- with a probability at one instant (:meth:`MomentPlan.probability_at`), or
- with a probability at all instants together (:meth:`MomentPlan.probability_all`).

The plan is applied without looking at the state. A controller that measures the real state and
picks another grid point is not covered.

Not covered: random jumps, worst-case disturbances, measurement noise, noise that is not affine in
the state, inputs that change the noise.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from ..core import Abstraction, Box, Citation, FiniteSet, Guarantee, LinearJumpDiffusion
from ..core.certificate.supermartingale import LargestOutput, OutputMoment, exceedance_bound
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.abstractions import Method
from ..core.guarantee.builders import Scope
from ..core.guarantee.guarantees import Assumption, RelationHolds
from ..core.relation.moments import KIND, MomentBall, MomentDistance, moment_tail
from ..core.relation.relations import InputPoints, Precision, Relation
from ..core.system.exponential import linear_flow, rounding_margin
from ..core.system.stochastic_ct import Generator
from ..core.system.systems import FiniteTransitionSystem, PointOutput
from ..core.system.timedomain import DiscreteTime, TimeScope
from .incremental_stability import (
    MAX_CUBE_DIM,
    _alphas,
    _check_distance,
    _cube_vertices,
    _gain,
    _sym,
    interval_vertices,
)

__all__ = [
    "MomentCertificate",
    "MomentModel",
    "MomentPlan",
    "build_moment_model",
    "moment_certificate",
]

ZAMANI = "zamani2014symbolic"
SCOPE = Scope(
    time=("continuous",),
    disturbance="none",
    outputs="state",
    random_noise="any",
    needs=(Generator,),
)
_THETAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
_SLACK = 1e-9
_CHUNK = 4096


def _affine_noise(system) -> tuple:
    """``(F, G)`` with column i of the noise matrix :math:`F_i x + G_i`; ValueError when the
    noise is not of this form or depends on the input (read at a few points for a system given by
    functions)."""
    n, m = system.n_x, system.n_u
    if isinstance(system, LinearJumpDiffusion):
        return np.asarray(system.F, float), np.asarray(system.G, float)
    zero = np.zeros(m) if m else None
    G = system.diffusion_at(np.zeros(n), zero)
    F = np.stack([system.diffusion_at(e, zero) - G for e in np.eye(n)], axis=2)
    F = np.moveaxis(F, 1, 0)  # (noise, state row, state column)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, n)) * 10.0 ** rng.integers(-1, 3, size=(64, 1))
    U = rng.normal(size=(64, m)) if m else None
    want = np.einsum("iab,kb->kai", F, X) + G
    if not np.allclose(system.diffusion_at(X, U), want, rtol=1e-8, atol=1e-10):
        raise ValueError("the noise must be affine in the state and must not depend on the input")
    return F, G


def _top(M, S) -> float:
    """The largest eigenvalue of :math:`M^{-1} S` for symmetric S."""
    from scipy.linalg import eigh

    return float(eigh(_sym(S), M, eigvals_only=True)[-1])


def _balance(M) -> np.ndarray:
    """Powers of two d such that diag(d) M diag(d) has a diagonal between 1/2 and 2: a change of
    units without rounding, so that units far apart do not count as an ill-conditioned M."""
    return 2.0 ** -np.round(np.log2(np.diag(M)) / 2)


def _rounding(M) -> float:
    """Relative size of the rounding errors when an eigenvalue or an inverse of M is used."""
    return 10 * len(M) * float(np.finfo(float).eps * np.linalg.cond(M))


def _top_above(M, J=None, F=None) -> float:
    """A number above the largest eigenvalue of
    :math:`M^{-1} (J^\\top M + M J + \\sum_i F_i^\\top M F_i)`: the eigenvalue in balanced units
    plus the rounding, which grows with the condition of M."""
    d = _balance(M)
    M = _sym(M * np.outer(d, d))
    S, size = np.zeros_like(M), 0.0
    if J is not None:
        J = J * d / d[:, None]
        S, size = S + J.T @ M + M @ J, 2 * float(np.linalg.norm(J, 2))
    if F is not None:
        F = F * d / d[:, None]
        S, size = S + np.einsum("iba,bc,icd->ad", F, M, F), size + float(np.sum(F**2))
    top = _top(M, S)
    return top + _rounding(M) * (size + abs(top))


@dataclass(frozen=True, eq=False)
class MomentCertificate:
    """:math:`\\|x - x'\\|_M^2` decays on average along two runs with the same noise and input
    (:func:`moment_certificate`), at the rate ``kappa``.

    ``kappa_flow`` is the rate without noise; ``noise_share`` is :math:`a`; ``input_gain``
    bounds :math:`\\|M^{1/2} \\partial f / \\partial u\\|` for the ``distance`` on inputs (None:
    not known). ``F``, ``G`` describe the noise. ``region`` is the box where the bounds on the
    Jacobian hold (None: everywhere).
    """

    M: np.ndarray
    kappa: float
    kappa_flow: float
    noise_share: float
    F: np.ndarray
    G: np.ndarray
    input_gain: float | None = None
    region: Box | None = None
    distance: str = "inf"
    n_vertices: int = 1

    def norm(self, e) -> np.ndarray:
        """:math:`\\|e\\|_M` per row."""
        e = np.asarray(e, dtype=float)
        return np.sqrt(np.maximum(np.sum((e @ self.M) * e, axis=-1), 0.0))

    @property
    def alpha_lo(self) -> float:
        """:math:`\\underline\\alpha` with :math:`\\underline\\alpha\\|e\\| \\le \\|e\\|_M` for the
        norm ``distance``."""
        return _alphas(self.M, self.distance)[0]

    def rounding(self, spacing) -> float:
        """:math:`\\eta_M`: the largest :math:`\\|e\\|_M` of a rounding error on a grid,
        :math:`|e_i| \\le` ``spacing[i]`` / 2 (over the corners; above 16 states a bound)."""
        n = len(self.M)
        half = np.broadcast_to(np.asarray(spacing, dtype=float), (n,)) / 2
        if n > MAX_CUBE_DIM:
            return float(np.linalg.norm(half) * np.sqrt(np.linalg.eigvalsh(self.M)[-1]))
        return float(np.max(self.norm(_cube_vertices(n) * half)))

    def radius(self, tau: float, noise_gap: float, rounding: float, input_error=0.0) -> float:
        """The smallest :math:`\\varepsilon_M`:
        :math:`(\\sqrt h + \\eta_M) / (1 - \\rho) + 2 s \\omega / \\kappa`, with the input gain
        :math:`s` and an input error :math:`\\omega`."""
        extra = 0.0
        if input_error > 0:
            if self.input_gain is None:
                raise ValueError("an input error needs a certificate with an input Jacobian")
            extra = 2 * self.input_gain * float(input_error) / self.kappa
        return float((np.sqrt(noise_gap) + rounding) / -np.expm1(-self.kappa * tau / 2) + extra)

    def max_spacing(self, eps: float, tau: float, noise_gap: float) -> float:
        """The largest equal grid spacing for the precision ``eps`` (0 or less: none; then only a
        longer period or less noise helps)."""
        room = self.alpha_lo * eps * -np.expm1(-self.kappa * tau / 2) - np.sqrt(noise_gap)
        return float(room / self.rounding(1.0))

    def noise_power(self, x) -> np.ndarray:
        """:math:`s(x) = \\sum_i \\|F_i x + G_i\\|_M^2` per row."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        Q, q, c = self._power
        return np.maximum(np.sum((x @ Q + 2 * q) * x, axis=1) + c, 0.0)

    @cached_property
    def _power(self) -> tuple:
        """``(Q, q, c)`` with :math:`s(x) = x^\\top Q x + 2 q^\\top x + c`."""
        MG = self.M @ self.G  # (n, noise)
        Q = np.einsum("iba,bc,icd->ad", self.F, self.M, self.F)
        return Q, np.einsum("iba,bi->a", self.F, MG), float(np.sum(self.G * MG))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "moment_certificate",
            "M": self.M.tolist(),
            "kappa": self.kappa,
            "kappa_flow": self.kappa_flow,
            "noise_share": self.noise_share,
            "input_gain": self.input_gain,
            "region": None if self.region is None else self.region.to_dict(),
            "distance": self.distance,
        }


def moment_certificate(
    system,
    *,
    jacobian=None,
    input_jacobian=None,
    region: Box | None = None,
    M=None,
    share: float = 0.9,
    distance: str = "inf",
    solver: str | None = None,
) -> MomentCertificate:
    """Find or check :math:`M` with
    :math:`J^\\top M + M J + \\sum_i F_i^\\top M F_i \\preceq -\\kappa M` for every Jacobian
    :math:`J = \\partial f / \\partial x`, and return the best :math:`\\kappa` for it.

    A linear system needs nothing else. For another system give ``jacobian = (lo, hi)``, bounds
    that hold entry by entry on ``region`` (None: everywhere), and for an input error
    ``input_jacobian``. The inequality is affine in J, so the corners of the bounds suffice.

    ``M`` given: it is checked. Otherwise a semidefinite program looks for the fastest decay
    :math:`\\kappa^*` and then for the best conditioned M with decay ``share`` times
    :math:`\\kappa^*` (needs cvxpy). ValueError when the average gap does not decay.
    `zamani2014symbolic`, eq. (III.7) in Remark 3.7 (from Lemma 3.4), states the condition
    with the source's constants; the corner check is elementary (R-0109).
    """
    SCOPE.require(system)
    _check_distance(distance)
    if getattr(system, "jumps", ()):
        raise ValueError("random jumps are not covered by this method")
    F, G = _affine_noise(system)
    if isinstance(system, LinearJumpDiffusion):
        if jacobian is not None or input_jacobian is not None or region is not None:
            raise ValueError("a linear system brings its own Jacobians, valid everywhere")
        Vx, Vu = system.A[None], system.B[None]
    else:
        if jacobian is None:
            raise ValueError("give bounds on the Jacobian of the drift: jacobian=(lo, hi)")
        Vx = interval_vertices(*jacobian)
        Vu = None if input_jacobian is None else interval_vertices(*input_jacobian)
    n = system.n_x
    if Vx.shape[1:] != (n, n):
        raise ValueError(f"the Jacobian of the drift is {n} x {n}")
    if M is None:
        if not 0 < share < 1:
            raise ValueError("share must lie between 0 and 1")
        M = _find_matrix(Vx, F, share, solver)
    else:
        M = _sym(np.atleast_2d(np.asarray(M, dtype=float)))
        w = np.linalg.eigvalsh(M)
        if M.shape != (n, n) or not w[0] > 1e-12 * w[-1]:
            raise ValueError(f"M must be a positive definite {n} x {n} matrix")
    kappa = -max(_top_above(M, J, F) for J in Vx)
    flow = -max(_top_above(M, J) for J in Vx)
    if not kappa > 0:
        raise ValueError(
            f"the average gap of two runs does not decay with this M (rate {kappa:.4g}): "
            "give another M, tighter Jacobian bounds, or a smaller region"
        )
    gain = None if Vu is None else _gain(M, Vu, distance)
    return MomentCertificate(
        M,
        kappa,
        flow,
        max(_top_above(M, None, F), 0.0),
        F,
        G,
        gain,
        region,
        distance,
        len(Vx),
    )


def _find_matrix(Vx, F, share, solver) -> np.ndarray:
    """M for the fastest decay, then the best conditioned one for ``share`` of it."""
    try:
        import cvxpy as cp
    except ImportError as e:
        raise ImportError("finding M needs cvxpy (pip install 'ddma[sdp]'), or give M") from e
    if solver is None and "CLARABEL" in cp.installed_solvers():
        solver = "CLARABEL"  # cvxpy's own choice takes seconds per problem here
    n = Vx.shape[1]

    def solve(rate, best):
        P, t = cp.Variable((n, n), symmetric=True), cp.Variable()
        cons = [P >> np.eye(n)]
        noise = sum(f.T @ P @ f for f in F) if len(F) else 0
        cons += [_sym_cp(J.T @ P + P @ J + noise + rate * P) << 0 for J in Vx]
        if best:
            cons.append(P << t * np.eye(n))
        prob = cp.Problem(cp.Minimize(t if best else 0), cons)
        try:
            with warnings.catch_warnings():  # the matrix is checked by eigenvalues afterwards
                warnings.simplefilter("ignore")
                prob.solve(solver=solver)
        except cp.SolverError:
            return None
        ok = prob.status in ("optimal", "optimal_inaccurate") and P.value is not None
        return _sym(P.value) if ok and np.linalg.eigvalsh(_sym(P.value))[0] > 0 else None

    lo, hi = 0.0, 2 * max(float(np.max(np.abs(np.linalg.eigvals(J).real))) for J in Vx)
    if solve(1e-9 * max(hi, 1.0), False) is None:
        raise ValueError("no M was found for which the average gap of two runs decays")
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if solve(mid, False) is not None else (lo, mid)
    M = solve(share * lo, True)
    if M is None:
        raise ValueError("the semidefinite program failed; give M")
    return M


def _sym_cp(X):
    return (X + X.T) / 2


def _along_flow(system, cert, X, u, tau, substeps) -> tuple:
    """Per row of ``X``: the end of the noise-free flow, a bound on
    :math:`E\\|\\xi_{x u}(\\tau) - \\bar\\xi_{x u}(\\tau)\\|_M^2`, the largest noise power on the
    way, and whether the flow stayed in the region of the certificate. The flow of a linear system
    is exact at the nodes; otherwise Runge-Kutta steps of order 4. The integral of the bound uses
    the trapezoid rule. Neither has an error bound. ValueError when a flow is not finite."""
    k, N = len(X), int(substeps)
    if k > _CHUNK:  # small blocks stay in the processor's cache
        parts = [
            _along_flow(system, cert, X[i : i + _CHUNK], u, tau, N) for i in range(0, k, _CHUNK)
        ]
        return tuple(np.concatenate(p) for p in zip(*parts))
    U = None if system.n_u == 0 else np.broadcast_to(u, (k, system.n_u))
    dt, Y = tau / N, np.array(X, dtype=float)
    # 2 sqrt(a s v) <= theta v + a s / theta for every theta in (0, kappa) (R-0109, item 2)
    a = cert.noise_share
    theta = _THETAS * cert.kappa if a > 0 else np.zeros(1)
    factor = 1 + a / theta if a > 0 else np.ones(1)
    decay = cert.kappa - theta
    s = cert.noise_power(Y)
    top, total = s.copy(), np.zeros((k, len(theta)))
    reg = cert.region
    inside = np.ones(k, bool)

    if isinstance(system, LinearJumpDiffusion):
        E, shift = _linear_step(system, None if U is None else u, dt)

        def advance(Z):
            return Z @ E.T + shift

    else:

        def f(Z):
            return system.drift_at(Z, U)

        def advance(Z):
            k1 = f(Z)
            k2 = f(Z + dt / 2 * k1)
            k3 = f(Z + dt / 2 * k2)
            return Z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + f(Z + dt * k3))

    fade = np.exp(-decay * dt)
    for _ in range(N):
        with np.errstate(over="ignore", invalid="ignore"):  # looked at below
            Y = advance(Y)
            new = cert.noise_power(Y)
        total = total * fade + dt / 2 * (s[:, None] * fade + new[:, None])
        s, top = new, np.maximum(top, new)
        if reg is not None:
            inside &= np.all((Y >= reg.lo) & (Y <= reg.hi), axis=1)
    gap = np.min(factor * total, axis=1)
    bad = inside & ~(np.isfinite(Y).all(axis=1) & np.isfinite(gap) & np.isfinite(top))
    if bad.any():
        raise ValueError(
            f"the flow from the point {np.asarray(X)[bad][0].tolist()} could "
            f"not be computed with {N} Runge-Kutta steps per period: increase substeps"
        )
    return Y, gap, top, inside


def _slack(system, tau) -> float:
    """The relative margin for rounding: larger than ``_SLACK`` only for very fast linear
    systems."""
    if not isinstance(system, LinearJumpDiffusion):
        return _SLACK
    return max(_SLACK, rounding_margin(system.A, tau))


def _linear_step(system, u, dt) -> tuple:
    """``(E, shift)``: the flow of a linear system after ``dt`` is :math:`E x + shift`."""
    E, _, shift = linear_flow(system.A, dt, c=system._affine_part(u, None))
    return E, shift


def _check_substeps(system, cert, X, u, tau, substeps, allowed) -> None:
    """Compare the flow from a few rows of ``X`` with the one of twice as many steps; ValueError
    when they differ by more than ``allowed`` (M norm). A test, not an error bound."""
    pick = np.unique(np.linspace(0, len(X) - 1, 65).astype(int))
    end, _, _, inside = _along_flow(system, cert, X[pick], u, tau, substeps)
    fine, _, _, also = _along_flow(system, cert, X[pick], u, tau, 2 * substeps)
    both = inside & also
    if np.any(cert.norm(end[both] - fine[both]) > allowed):
        raise ValueError(
            f"{substeps} Runge-Kutta steps per period are too few for this system: "
            "increase substeps"
        )


def _linear_gap(system, cert, X, u, tau) -> np.ndarray:
    """The exact :math:`E\\|\\xi_{x u}(\\tau) - \\bar\\xi_{x u}(\\tau)\\|_M^2` per row: the mean of
    a linear system follows the flow without noise, so this is :math:`tr(M\\,Cov)`."""
    u = None if system.n_u == 0 else u
    return np.array([np.sum(cert.M * system.moments(x, tau, u=u)[1]) for x in np.atleast_2d(X)])


class _NoInput(InputPoints):
    """The interface for a system without inputs: the answer is the point of
    :math:`\\mathbb{R}^0`."""

    def concrete_inputs(self, x_c, x_a, u_a):
        """The only input there is."""
        return Box(np.zeros(0), np.zeros(0))


@dataclass(eq=False)
class MomentModel:
    """The grid system without noise, related to the sampled random system on average
    (:func:`build_moment_model`).

    ``points`` (N, n_x), ``inputs`` (k, n_u), ``successor`` (N, k) with -1 where the flow leaves
    the domain; ``noise_gap`` is :math:`h`; ``radius`` is :math:`\\varepsilon_M` and ``epsilon``
    the precision in the norm of the certificate.
    """

    system: Any
    certificate: MomentCertificate
    points: np.ndarray
    inputs: np.ndarray
    successor: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    shape: tuple
    domain: Box
    tau: float
    noise_gap: float
    radius: float
    input_error: float = 0.0
    substeps: int = 0

    @property
    def epsilon(self) -> float:
        """The precision :math:`\\varepsilon = \\varepsilon_M / \\underline\\alpha`: at every
        sampling instant :math:`(E\\|x - q\\|^2)^{1/2} \\le \\varepsilon`."""
        return self.radius / self.certificate.alpha_lo

    @property
    def n_states(self) -> int:
        """Number of grid points."""
        return len(self.points)

    @property
    def n_inputs(self) -> int:
        """Number of inputs."""
        return len(self.inputs)

    def index_of(self, x) -> np.ndarray:
        """The index of the grid point nearest to each row (-1 outside the grid)."""
        return _nearest(x, self.spacing, self.origin, self.shape)

    def finite_transitions(self) -> DeterministicTransitions:
        """The finite system as ddma's shared finite contract."""
        return self._ft

    @cached_property
    def _ft(self):
        return DeterministicTransitions(self.successor)

    def cells_in(self, box: Box, margin: float = 0.0) -> np.ndarray:
        """Which grid points lie in ``box`` made smaller by ``margin`` on every side."""
        m = float(margin) - 1e-12
        return np.all(
            (self.points >= np.asarray(box.lo) + m) & (self.points <= np.asarray(box.hi) - m), 1
        )

    @cached_property
    def _relation(self) -> Relation:
        c = self.certificate
        all_inputs = self.input_error > 0 or _finite_inputs(self.system, self.inputs)
        return Relation(
            KIND,
            left="abstract",
            output_match=MomentDistance(c.distance, 2.0),
            precision=Precision(self.epsilon),
            witness=MomentBall(self.points, self.radius, c.M),
            interface=(InputPoints if self.system.n_u else _NoInput)(self.inputs),
            two_sided=bool(all_inputs and np.all(self.successor >= 0) and self._starts_covered()),
        )

    @cached_property
    def _starts(self) -> np.ndarray:
        """Which grid points are related to a start of the system. For a box of starts the
        nearest point in the maximum norm is tried, so a point at the edge can be missed."""
        X0 = self.system.initial
        if isinstance(X0, Box):
            near = np.clip(self.points, X0.lo, X0.hi)
            return self.certificate.norm(self.points - near) <= self.radius
        out = np.asarray(X0.contains(self.points), bool) * np.ones(self.n_states, bool)
        if isinstance(X0, FiniteSet):
            for x in X0.points:
                out |= self.certificate.norm(self.points - x) <= self.radius
        return out

    def _starts_covered(self) -> bool:
        """Whether every start of the system lies in the cell of a grid point (False when this
        is not known)."""
        X0 = self.system.initial
        if isinstance(X0, FiniteSet):
            return bool(np.all(self.index_of(X0.points) >= 0))
        if not isinstance(X0, Box):
            return False
        half = self.spacing / 2
        return bool(
            np.all(X0.lo >= self.points[0] - half) and np.all(X0.hi <= self.points[-1] + half)
        )

    def relation(self) -> Relation:
        """The relation of kind ``"moment_simulation"``, two-sided when the inputs stand for
        the whole input set, no transition leaves the domain and every start of the system lies
        in the cell of a grid point."""
        return self._relation

    def _assumptions(self) -> tuple:
        c, linear = self.certificate, isinstance(self.system, LinearJumpDiffusion)
        out = [
            Assumption(
                "average_decay",
                f"two runs with the same noise: L V <= -{c.kappa:.6g} V for V = ||x - x'||_M^2, "
                f"checked at {c.n_vertices} Jacobian(s)",
            ),
            Assumption("rounding", "floating-point rounding is not bounded", certified=False),
        ]
        if not linear:
            where = "everywhere" if c.region is None else "on the region box"
            out += [
                Assumption(
                    "jacobian_bounds",
                    f"the Jacobian of the drift lies in the given bounds {where}",
                    certified=False,
                ),
                Assumption(
                    "affine_noise",
                    "the noise is affine in the state and does not depend "
                    "on the input (checked at sample points)",
                    certified=False,
                ),
                Assumption(
                    "flow_error",
                    f"the flow and the noise gap come from {self.substeps} "
                    "Runge-Kutta steps without an error bound",
                    certified=False,
                ),
            ]
        if c.region is not None:
            out.append(
                Assumption(
                    "region",
                    "the random runs stay in the region of the Jacobian bounds at all "
                    "times, which Brownian noise does not make sure (the flow without "
                    "noise is checked)",
                    certified=False,
                )
            )
        if self.input_error > 0:
            out.append(
                Assumption(
                    "input_grid",
                    f"every input is within {self.input_error:.6g} of a grid input",
                    certified=False,
                )
            )
        return tuple(out)

    @cached_property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation`, at the sampling instants."""
        return Guarantee(
            RelationHolds(self._relation),
            assumptions=self._assumptions(),
            sources=(Citation(ZAMANI, "Def. 4.2, Thm. 5.1 (corrected)"),),
            results=("R-0109",),
            status="new_unproven",  # corrected constants, elementary steps of ddma
            time_scope=TimeScope("sampling_instants", self.tau),
            note="holds for inputs that do not react to the noise: the plan of a controller of "
            "the grid system. The average is taken at one instant at a time",
        )

    def as_abstraction(self) -> Abstraction:
        """The record: the random system, the grid system, the relation and its guarantee. The
        grid system starts at the points related to a start of the random system."""
        s = self.system
        starts = np.flatnonzero(self._starts)
        if len(starts) == 0:
            raise ValueError("no grid point is related to a start of the system")
        every = len(starts) == self.n_states
        grid = FiniteTransitionSystem(
            self._ft,
            output_space=s.output_space,
            output_map=PointOutput(self.points),
            initial=None if every else FiniteSet(starts.astype(float)),
            time=DiscreteTime(period=self.tau),
            name="T_grid",
        )
        method = Method(
            "ddma.moment_symbolic",
            self.guarantee.sources,
            {
                "epsilon": self.epsilon,
                "tau": self.tau,
                "spacing": self.spacing.tolist(),
                "noise_gap": self.noise_gap,
                "n_points": self.n_states,
            },
        )
        return Abstraction(s, grid, self._relation, (self.guarantee,), method)

    # ------------------------------------------------------------------ plans
    def plan(self, x0, inputs) -> MomentPlan:
        """The plan that applies the inputs with the indices ``inputs`` from ``x0``."""
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        q = int(self.index_of(x0)[0])
        if q < 0:
            raise ValueError("the start lies outside the grid")
        states = [q]
        for p in np.asarray(inputs, dtype=int).reshape(-1):
            q = int(self.successor[q, p])
            if q < 0:
                raise ValueError(f"the plan leaves the domain at step {len(states)}")
            states.append(q)
        return MomentPlan(self, x0, np.array(states), np.asarray(inputs, dtype=int).reshape(-1))

    def plan_visits(self, x0, visits, *, stay=None, safe=None, stay_steps: int = 0) -> MomentPlan:
        """A plan that visits the sets ``visits`` in this order, then reaches ``stay`` and stays
        there for ever on the grid; ``stay_steps`` steps of it are listed. The sets are masks
        over the grid points; ``safe`` holds at every instant. ValueError when no plan exists
        from the grid point of ``x0``.

        The visits are solved backwards, each as a reach-avoid problem of the grid system, so a
        set is only entered where the rest can still be done [elementary].
        """
        ft, N = self._ft, self.n_states
        good = np.ones(N, bool) if safe is None else np.asarray(safe, bool)
        targets = [np.asarray(v, bool) & good for v in visits]
        stay_inputs = None
        if stay is not None:
            res = ft.safety(np.asarray(stay, bool) & good)
            stay_inputs = np.where(res.allowed.any(1), res.allowed.argmax(1), -1)
            targets.append(np.asarray(res.winning, bool))
        if not targets:
            raise ValueError("give at least one set to visit or to stay in")
        legs = []
        for target in reversed(targets):
            if legs:
                target = target & legs[0][1].winning
            legs.insert(0, (target, ft.reach_avoid(target, ~good)))
        q = int(self.index_of(np.asarray(x0, dtype=float))[0])
        if q < 0 or not legs[0][1].winning[q]:
            raise ValueError("there is no such plan from the start on this grid")
        used = []
        for target, res in legs:
            while not target[q]:
                used.append(int(np.argmax(res.allowed[q])))
                q = int(self.successor[q, used[-1]])
        if stay_inputs is not None:
            for _ in range(int(stay_steps)):
                used.append(int(stay_inputs[q]))
                q = int(self.successor[q, used[-1]])
        return self.plan(x0, used)


def _finite_inputs(system, inputs) -> bool:
    """Whether the input set of the system is finite and every element is among ``inputs``."""
    U = system.input_space
    if system.n_u == 0:
        return True
    elements = getattr(U, "elements", None)
    if elements is None:
        return False
    return all(
        np.any(np.all(np.isclose(inputs, np.reshape(u, -1), rtol=0, atol=1e-12), axis=1))
        for u in elements()
    )


def _check_input_error(U, inputs, input_error) -> None:
    """For an interval of inputs: every input is within ``input_error`` of one of ``inputs``.
    Other input sets are not checked (the model lists the assumption)."""
    if not isinstance(U, Box) or inputs.shape[1] != 1:
        return
    v = np.sort(inputs[:, 0])
    far = max(v[0] - U.lo[0], U.hi[0] - v[-1], float(np.max(np.diff(v), initial=0.0)) / 2)
    if far > input_error * (1 + 1e-9):
        raise ValueError(
            f"input_error is {input_error:.6g}, but some input is {far:.6g} from the nearest one "
            "of inputs"
        )


def _nearest(x, spacing, origin, shape) -> np.ndarray:
    k = np.rint(np.atleast_2d(np.asarray(x, dtype=float)) / spacing) - origin
    ok = np.all((k >= 0) & (k < np.array(shape)), axis=1)
    out = np.full(len(k), -1, dtype=np.int64)
    if ok.any():
        out[ok] = np.ravel_multi_index(tuple(k[ok].astype(np.int64).T), shape)
    return out


def build_moment_model(
    system,
    certificate: MomentCertificate,
    inputs,
    domain: Box,
    *,
    tau: float,
    spacing,
    input_error: float = 0.0,
    substeps: int = 50,
    max_states: int = 2_000_000,
) -> MomentModel:
    """The grid system on the points :math:`k_i \\cdot` ``spacing[i]`` of ``domain`` with the
    inputs ``inputs`` (rows), held for one period ``tau``, and the smallest precision for it.

    For a wanted precision use :meth:`MomentCertificate.max_spacing`. ``input_error`` says that
    every input of the system is that near to one of ``inputs``; only the other direction of the
    relation needs it. ``substeps``: Runge-Kutta steps per period for a system that is not
    linear. A transition whose flow without noise leaves the domain, or the region of the
    certificate on the way, is left out, so no plan uses it.
    """
    SCOPE.require(system)
    c, tau, substeps = certificate, float(tau), int(substeps)
    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    if not (tau > 0 and np.isfinite(tau)):
        raise ValueError("tau must be positive")
    n = system.n_x
    lo, hi = np.asarray(domain.lo, float), np.asarray(domain.hi, float)
    if c.M.shape != (n, n) or lo.shape != (n,):
        raise ValueError("the system, the certificate and the domain have different dimensions")
    if c.region is not None and (np.any(lo < c.region.lo) or np.any(hi > c.region.hi)):
        raise ValueError("the domain must lie in the region of the certificate")
    d = np.array(np.broadcast_to(np.asarray(spacing, dtype=float), (n,)))
    if not np.all(d > 0):
        raise ValueError("the spacing must be positive")
    inputs = np.atleast_2d(np.asarray(inputs, dtype=float))
    if inputs.shape[1] != system.n_u:
        raise ValueError(f"inputs must be rows of length {system.n_u}")
    if system.n_u:
        for u in inputs:
            if not np.all(system.input_space.contains(u)):
                raise ValueError(f"the input {u.tolist()} is not in the input set of the system")
        if input_error > 0:
            _check_input_error(system.input_space, inputs, input_error)
    k_lo = np.ceil(lo / d - 1e-9).astype(np.int64)
    shape = tuple(int(v) for v in np.maximum(np.floor(hi / d + 1e-9) - k_lo + 1, 0))
    N = int(np.prod([float(s) for s in shape]))
    if not 0 < N <= max_states:
        raise ValueError(f"{N} grid points (allowed: 1 to {max_states})")
    points = (np.stack(np.unravel_index(np.arange(N), shape), axis=1) + k_lo) * d
    successor = np.empty((N, len(inputs)), dtype=np.int64)
    gap = 0.0
    linear = isinstance(system, LinearJumpDiffusion)
    if linear:
        # the gap is a convex function of (q, u): largest at a corner of the box of grid points
        ends = np.stack([points[0], points[-1]])
        corners = np.array([ends[b, np.arange(n)] for b in np.ndindex(*(2,) * n)])
    for j, u in enumerate(inputs):
        if linear:
            E, shift = _linear_step(system, u if system.n_u else None, tau)
            end = points @ E.T + shift
            h = _linear_gap(system, c, corners, u, tau)
        else:
            _check_substeps(system, c, points, u, tau, substeps, 0.01 * c.rounding(d))
            end, h, _, inside = _along_flow(system, c, points, u, tau, substeps)
        successor[:, j] = _nearest(end, d, k_lo, shape)
        if not linear and c.region is not None:
            successor[~inside, j] = -1
            h = h[inside]
        if not np.all(np.isfinite(h)):  # max() would pass over a NaN
            raise ValueError("the noise of one period could not be computed: use a shorter tau")
        gap = max(gap, float(np.max(h, initial=0.0)))
    radius = c.radius(tau, gap, c.rounding(d), input_error) * (1 + _slack(system, tau))
    return MomentModel(
        system,
        c,
        points,
        inputs,
        successor,
        d,
        k_lo,
        shape,
        domain,
        tau,
        gap,
        radius,
        float(input_error),
        0 if linear else substeps,
    )


@dataclass(eq=False)
class MomentPlan:
    """A list of inputs for the random system, made on the grid system, and how near the random
    runs stay to the planned points.

    ``states``: indices of the planned grid points (steps + 1); ``choices``: indices of the
    inputs (steps). The bounds are computed along the plan, step by step, so they are at most
    the precision of the model:
    :math:`e_{k+1} = \\rho e_k + \\sqrt{h_k} + r_k` with the noise gap :math:`h_k` and the
    rounding error :math:`r_k` of the step [elementary, R-0109].
    """

    model: MomentModel
    x0: np.ndarray
    states: np.ndarray
    choices: np.ndarray
    _steps: dict = field(default_factory=dict, repr=False)

    @property
    def points(self) -> np.ndarray:
        """The planned grid points, one row per instant."""
        return self.model.points[self.states]

    @property
    def inputs(self) -> np.ndarray:
        """The inputs, one row per step."""
        return self.model.inputs[self.choices]

    @property
    def times(self) -> np.ndarray:
        """The instants :math:`k\\tau`."""
        return self.model.tau * np.arange(len(self.states))

    def signal(self, t, X=None) -> np.ndarray:
        """The input at time ``t``, in the form that ``simulate(inputs=...)`` takes."""
        if len(self.choices) == 0:
            raise ValueError("the plan has no steps, so it has no input")
        k = int(np.clip(np.floor(t / self.model.tau + 1e-9), 0, len(self.choices) - 1))
        u = self.inputs[k]
        return u if X is None else np.broadcast_to(u, (len(X), len(u)))

    @cached_property
    def _bounds(self) -> tuple:
        """Per instant the average gap and the gap of the noise-free run, both in the M norm, and
        the largest noise power on the way."""
        m, c = self.model, self.model.certificate
        rho = np.exp(-c.kappa * m.tau / 2)
        rho_flow = np.exp(-c.kappa_flow * m.tau / 2)
        linear = isinstance(m.system, LinearJumpDiffusion)
        start = float(c.norm(self.x0 - self.points[0]))
        avg, flow, power = [start], [start], 0.0
        for q, p, nxt in zip(self.states[:-1], self.choices, self.states[1:]):
            if (q, p) not in self._steps:
                x, u = m.points[[q]], m.inputs[p]
                end, h, top, _ = _along_flow(m.system, c, x, u, m.tau, m.substeps or 50)
                if linear:
                    v = u if m.system.n_u else None
                    end = m.system.moments(x[0], m.tau, u=v)[0][None]
                    h = _linear_gap(m.system, c, x, u, m.tau)
                if not (np.isfinite(end).all() and np.isfinite(h[0]) and np.isfinite(top[0])):
                    raise ValueError("a step of the plan could not be computed")
                self._steps[q, p] = (end[0], float(h[0]), float(top[0]))
            end, h, top = self._steps[q, p]
            r = float(c.norm(end - m.points[nxt]))
            avg.append(rho * avg[-1] + np.sqrt(h) + r)
            flow.append(rho_flow * flow[-1] + r)
            power = max(power, top)
        slack = 1 + _slack(m.system, m.tau)
        return np.array(avg) * slack, np.array(flow) * slack, power

    @property
    def average_gap(self) -> np.ndarray:
        """Per instant a bound on :math:`(E\\|x(k\\tau) - q_k\\|^2)^{1/2}`."""
        return self._bounds[0] / self.model.certificate.alpha_lo

    @property
    def flow_gap(self) -> np.ndarray:
        """Per instant a bound on the gap between the noise-free run from ``x0`` and the plan."""
        return self._bounds[1] / self.model.certificate.alpha_lo

    def probability_at(self, level: float) -> np.ndarray:
        """For each instant on its own, a lower bound on the probability that
        :math:`\\|x(k\\tau) - q_k\\| <` ``level`` (Markov's inequality)."""
        return 1.0 - np.asarray(moment_tail(self.average_gap, level))

    def probability_all(self, level: float) -> float:
        """A lower bound on the probability that :math:`\\|x(k\\tau) - q_k\\| <` ``level`` at
        **all** instants of the plan together. The better of two bounds: the sum of the
        single-instant bounds, and Kushner's bound for the gap between the run and the noise-free
        run (`zamani2014symbolic`, Prop. 5.9, with corrected constants)."""
        added = float(np.sum(moment_tail(self.average_gap, level)))
        return max(0.0, 1.0 - min(added, self._kushner(float(level))))

    def _kushner(self, level: float) -> float:
        c, T = self.model.certificate, self.times[-1]
        flow, power = self._bounds[1], self._bounds[2]
        room = c.alpha_lo * level - float(np.max(flow))
        if room <= 0:
            return 1.0
        if T == 0:
            return 0.0
        a = c.noise_share
        # the noise-free run is within the flow gap of the flows from the planned points
        s = (np.sqrt(power) + np.sqrt(a) * float(np.max(flow))) ** 2
        theta = _THETAS * c.kappa if a > 0 else np.zeros(1)
        factor = 1 + a / theta if a > 0 else np.ones(1)
        return min(
            float(exceedance_bound(0.0, room**2, c.kappa - th, f * s, T))
            for th, f in zip(theta, factor)
        )

    def _guarantee(self, claim, sources, *more) -> Guarantee:
        return Guarantee(
            claim,
            assumptions=(*self.model._assumptions(), *more),
            sources=sources,
            results=("R-0109",),
            status="new_unproven",  # corrected constants, elementary steps of ddma
            time_scope=TimeScope("sampling_instants", self.model.tau),
            note="for the random system under this fixed list of inputs, from the plan's start",
        )

    def average_guarantee(self) -> Guarantee:
        """The guarantee on :attr:`average_gap`, for every instant of the plan."""
        c = self.model.certificate
        what = f"{c.distance}-norm of the gap to the plan at the sampling instants"
        return self._guarantee(
            OutputMoment(2.0, float(np.max(self.average_gap)), None, what),
            (Citation(ZAMANI, "Thm. 5.1 (corrected)"),),
        )

    def run_guarantee(self, level: float) -> Guarantee:
        """The guarantee on :meth:`probability_all` for one ``level``."""
        c = self.model.certificate
        what = f"{c.distance}-norm of the gap to the plan at the sampling instants"
        p = 1.0 - self.probability_all(level)
        claim = LargestOutput(float(level), p, float(self.times[-1]), what)
        nodes = Assumption(
            "noise_power",
            "the largest noise along the flow is read at the Runge-Kutta nodes",
            certified=False,
        )
        sources = (
            Citation(ZAMANI, "Prop. 5.9 (corrected)"),
            Citation("kushner1967stochastic", "Ch. III, Thm. 1"),
        )
        return self._guarantee(claim, sources, nodes)
