"""Reduced models of large linear systems with a small nonlinear part in the loop (Lur'e-type and
convergent systems), with a bound on the output error (Besselink, van de Wouw and Nijmeijer).

.. math::

    \\dot x = A x + B_u u + B_v v, \\quad y = C_y x, \\quad w = C_w x, \\qquad
    \\dot z = g(z, w), \\quad v = h(z, w),

with a stable linear part of many states and a nonlinear part of few states (or none:
:math:`v = \\varphi(w)`, a Lur'e-type system). Only the linear part is reduced, by balanced
truncation with the inputs :math:`(u, v)` and the outputs :math:`(y, w)`; the nonlinear part is put
back unchanged. If the loop gain stays below one, the reduced system is stable and its output
error is bounded.

Sources: the method and the bound for the largest value of the signals are
[besselink2012model], Thm. 3.6 and Cor. 3.8, read in the thesis [besselink2012thesis], Ch. 3
(the numbering used here), of which the journal paper is an abridged version; the bound for signal
energies is Thm. 4.4 of the thesis (Ch. 4, which contains the conference paper
[besselink2009error]). ddma has not read the two papers themselves. Theory register: R-0171, with
the proofs of what ddma adds:

- bounds per output and per channel instead of one norm, in discrete time as well;
- the bound is computed as the solution of the loop inequality itself, so the free functions
  :math:`\\rho_i` of Thm. 3.6 are not needed;
- upper bounds of the peak gains :math:`\\int_0^\\infty |C e^{At} B| dt` that converge
  (:func:`peak_gains`);
- a slope bound of :math:`\\varphi` that holds only on a range of :math:`w`.

Both systems start at rest (:math:`x = 0`, and the same :math:`z`, 0) and receive the same input.
Floating-point rounding is not bounded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize_scalar

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.exponential import linear_flow
from ..core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem, LinearSystem
from ..core.system.timedomain import ContinuousTime, is_continuous_time
from .reduction import balanced_truncation

__all__ = [
    "LocalNonlinearity",
    "slope_restricted",
    "dynamic_block",
    "LureSystem",
    "lure_system",
    "LureReduction",
    "reduce_lure",
    "SmallGainError",
    "PeakGains",
    "peak_gains",
    "energy_gain",
    "LureErrorBound",
    "peak_error_from_gains",
    "energy_error_from_gains",
]

THESIS = "besselink2012thesis"
PAPER = "besselink2012model"
LAM = "lam1992l1"
RESULT = "R-0171"


class SmallGainError(ValueError):
    """The loop gain is not below one, so no error bound follows (it does not prove that the
    system is unstable)."""


# ----------------------------------------------------------------------------- nonlinear part


@dataclass(frozen=True, eq=False)
class LocalNonlinearity:
    """The nonlinear part :math:`\\dot z = g(z, w)` (or :math:`z^+`), :math:`v = h(z, w)`, with the
    bounds that the method uses. The bounds are the user's claim; ddma does not check them.

    - ``output(z, w)``: v, on rows; ``flow(z, w)``: :math:`\\dot z` or :math:`z^+`, or None
      without states. Both vanish at 0.
    - ``peak_gain(r)``: for two inputs with :math:`|w_1 - w_2| \\le r` at all times (per channel)
      and the same :math:`z(0)`, a bound on :math:`|v_1 - v_2|` per channel. Nondecreasing.
    - ``slope``: a matrix M with ``peak_gain(r) <= M r``, for every r.
    - ``energy_gain``: a number :math:`\\mu` with
      :math:`\\|v_1 - v_2\\|_2 \\le \\mu \\|w_1 - w_2\\|_2`, or None.
    - ``domain``: the bounds hold only while :math:`|w| \\le` ``domain`` (per channel; parts without
      states only), or None for all w.
    - ``slopes``: for :math:`v_i = \\varphi_i(w_i)`, the smallest and the largest slope.
    """

    n_w: int
    n_v: int
    output: Callable
    slope: np.ndarray
    peak_gain: Callable | None = None
    flow: Callable | None = None
    n_z: int = 0
    energy_gain: float | None = None
    domain: np.ndarray | None = None
    slopes: tuple | None = None
    name: str = ""

    def __post_init__(self):
        M = np.asarray(self.slope, float)
        if M.shape != (self.n_v, self.n_w) or not np.all(np.isfinite(M)) or np.any(M < 0):
            raise ValueError(f"slope must be a nonnegative {self.n_v} x {self.n_w} matrix")
        object.__setattr__(self, "slope", M)
        if (self.flow is None) != (self.n_z == 0):
            raise ValueError("a part with states needs both flow and n_z")
        if self.domain is not None:
            d = np.broadcast_to(np.asarray(self.domain, float), (self.n_w,)).copy()
            if self.n_z:
                raise ValueError("a domain is only supported for a part without states")
            if not np.all(d > 0):
                raise ValueError("domain must be positive")
            object.__setattr__(self, "domain", d)
        if self.energy_gain is not None and not 0 <= self.energy_gain < np.inf:
            raise ValueError("energy_gain must be nonnegative and finite")

    def gain(self, r) -> np.ndarray:
        """The smaller of ``peak_gain(r)`` and ``slope @ r``."""
        r = np.asarray(r, float)
        line = self.slope @ r
        if self.peak_gain is None:
            return line
        g = np.asarray(self.peak_gain(r), float).reshape(self.n_v)
        if not np.all(g >= 0):
            raise ValueError("peak_gain must return nonnegative numbers")
        return np.minimum(line, g)


def slope_restricted(phi: Callable, lo, hi, *, domain=None, name: str = "") -> LocalNonlinearity:
    """:math:`v_i = \\varphi_i(w_i)` with slopes in ``[lo_i, hi_i]`` (the incremental sector
    condition, thesis Remark 3.2) and :math:`\\varphi(0) = 0`. ``phi`` maps rows of w to rows of v.
    With ``domain`` the slopes need to hold only for :math:`|w_i| \\le` ``domain``."""
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    if lo.shape != hi.shape or np.any(lo > hi):
        raise ValueError("need lo <= hi, one pair per channel")
    m = len(lo)
    if np.any(np.abs(np.asarray(phi(np.zeros((1, m))), float)) > 0):
        raise ValueError("phi(0) must be 0")
    s = np.maximum(np.abs(lo), np.abs(hi))
    return LocalNonlinearity(
        m, m, lambda z, w: np.asarray(phi(w), float).reshape(len(w), m), np.diag(s),
        energy_gain=float(s.max()), domain=domain, slopes=(lo, hi), name=name,
    )  # fmt: skip


def dynamic_block(
    flow: Callable, output: Callable, n_z: int, slope, *, peak_gain=None, energy_gain=None,
    name: str = "",
) -> LocalNonlinearity:  # fmt: skip
    """A nonlinear part with ``n_z`` states (:class:`LocalNonlinearity`), input-to-state convergent
    as in thesis Ass. 3.1, or with a bounded incremental energy gain as in Ass. 4.2."""
    slope = np.atleast_2d(np.asarray(slope, float))
    return LocalNonlinearity(
        slope.shape[1], slope.shape[0], output, slope, peak_gain, flow, int(n_z), energy_gain,
        name=name,
    )  # fmt: skip


# ----------------------------------------------------------------------------- the systems


@dataclass(frozen=True, eq=False)
class LureSystem:
    """A stable linear system with inputs :math:`(u, v)` and outputs :math:`(y, w)`, closed through
    a :class:`LocalNonlinearity` (thesis, Fig. 3.1). Build it with :func:`lure_system`."""

    linear: LinearSystem
    block: LocalNonlinearity
    n_u: int
    n_y: int

    @property
    def continuous(self) -> bool:
        """True in continuous time."""
        return is_continuous_time(self.linear.time)

    @property
    def n_x(self) -> int:
        """States of the linear part."""
        return int(self.linear.A.shape[0])

    def system(self, input_space: Box | None = None):
        """The closed loop as a :class:`ddma.core.ContinuousTimeSystem` or
        :class:`ddma.core.DiscreteTimeSystem` with the state :math:`(x, z)`, started at rest."""
        A, B, C = self.linear.A, self.linear.B, self.linear.C
        n, mu, py, b = self.n_x, self.n_u, self.n_y, self.block

        def rhs(s, u, d=None):
            x, z = s[:, :n], s[:, n:]
            w = x @ C[py:].T
            dx = x @ A.T + u @ B[:, :mu].T + b.output(z, w) @ B[:, mu:].T
            return np.hstack([dx, b.flow(z, w)]) if b.n_z else dx

        def out(s):
            return np.asarray(s, float)[..., :n] @ C[:py].T

        N = n + b.n_z
        space = Box(np.full(N, -np.inf), np.full(N, np.inf))
        U = input_space or Box(np.full(mu, -np.inf), np.full(mu, np.inf))
        cls = ContinuousTimeSystem if self.continuous else DiscreteTimeSystem
        return cls(
            rhs, space, U, initial=Box(np.zeros(N), np.zeros(N)), time=self.linear.time,
            output_map=out, output_space=Box(np.full(py, -np.inf), np.full(py, np.inf)),
            name=self.linear.name,
        )  # fmt: skip

    def shifted(self, K) -> LureSystem:
        """The same closed loop, written with :math:`v = v' + K w`: the linear part becomes
        :math:`A + B_v K C_w` and the nonlinear part gives :math:`v' = v - K w` (the loop
        transformation of thesis Sec. 5.7). Only for :func:`slope_restricted` parts and a diagonal
        ``K`` (or its diagonal), whose slopes move by :math:`-K`."""
        b = self.block
        if b.slopes is None:
            raise ValueError("a shift needs a slope_restricted nonlinear part")
        k = np.broadcast_to(np.asarray(K, float), (b.n_w,)) if np.ndim(K) < 2 else np.diag(K)
        if np.ndim(K) == 2 and np.any(np.asarray(K) != np.diag(k)):
            raise ValueError("K must be diagonal")
        L = self.linear
        A = L.A + (L.B[:, self.n_u :] * k) @ L.C[self.n_y :]
        _check_stable(A, self.continuous)
        block = slope_restricted(
            lambda w: b.output(np.zeros((len(w), 0)), w) - w * k, b.slopes[0] - k,
            b.slopes[1] - k, domain=b.domain, name=b.name,
        )  # fmt: skip
        return replace(self, linear=replace(L, A=A), block=block)

    def centred(self) -> LureSystem:
        """:meth:`shifted` by the middle of the slope range, which makes the largest absolute slope
        as small as possible."""
        if self.block.slopes is None:
            raise ValueError("a shift needs a slope_restricted nonlinear part")
        return self.shifted((self.block.slopes[0] + self.block.slopes[1]) / 2)


def lure_system(A, B_u, B_v, C_y, C_w, block: LocalNonlinearity, *, time=None, name=""):
    """The :class:`LureSystem` with these matrices; ``time`` defaults to continuous time.
    ``ValueError`` if the linear part is not stable. Then write the system with
    :math:`v = v' + K w` and a gain K that makes :math:`A + B_v K C_w` stable, and pass that
    form."""
    A = np.atleast_2d(np.asarray(A, float))
    n = len(A)
    Bu, Bv = (np.asarray(M, float).reshape(n, -1) for M in (B_u, B_v))
    Cy, Cw = (np.asarray(M, float).reshape(-1, n) for M in (C_y, C_w))
    if Bv.shape[1] != block.n_v or Cw.shape[0] != block.n_w:
        raise ValueError("B_v and C_w do not match the nonlinear part")
    B, C = np.hstack([Bu, Bv]), np.vstack([Cy, Cw])
    m = B.shape[1]
    linear = LinearSystem(
        A, B, Box(np.full(n, -np.inf), np.full(n, np.inf)),
        Box(np.full(m, -np.inf), np.full(m, np.inf)), C=C,
        time=ContinuousTime() if time is None else time, name=name,
    )  # fmt: skip
    _check_stable(A, is_continuous_time(linear.time))
    return LureSystem(linear, block, Bu.shape[1], Cy.shape[0])


def _check_stable(A, ct):
    ev = la.eigvals(A)
    if not (np.max(ev.real) < 0 if ct else np.max(np.abs(ev)) < 1):
        raise ValueError("the linear part is not asymptotically stable")
    return ev


# ----------------------------------------------------------------------------- gains


@dataclass(frozen=True, eq=False)
class PeakGains:
    """``upper`` and ``lower`` bounds of the peak-to-peak gain of every input-output pair."""

    upper: np.ndarray
    lower: np.ndarray


def _metric(P, C):
    """The Cholesky factor L of P, and for each row c of C the smallest number b with
    :math:`|c x| \\le b \\sqrt{x^\\top P x}` for all x."""
    L = la.cholesky((P + P.T) / 2, lower=True)
    return L, np.linalg.norm(la.solve_triangular(L, C.T, lower=True), axis=0)


def _step_factor(A, c, h):
    """A matrix R with :math:`|R x|^2 = \\int_0^h (c e^{As} x)^2 ds`. Computed without squaring c,
    so that small values of an error system keep their digits: Gauss quadrature on a short step
    (:math:`h \\|A\\| \\le 1/16`, where its error is below rounding), then doubling."""
    n = len(A)
    m = max(0, int(np.ceil(np.log2(max(16 * h * np.linalg.norm(A, 2), 1.0)))))
    b = h / 2**m
    nodes, weights = np.polynomial.legendre.leggauss(8)
    R = np.array(
        [
            np.sqrt(b * w / 2) * (c @ linear_flow(A, b * (1 + s) / 2)[0])
            for s, w in zip(nodes, weights)
        ]
    )
    for i in range(m):
        R = np.vstack([R, R @ linear_flow(A, b * 2.0**i)[0]])
        if len(R) > n:
            R = np.linalg.qr(R, mode="r")
    return R


def peak_gains(
    A, B, C, *, continuous: bool = True, rtol: float = 1e-3, max_refine: int = 9
) -> PeakGains:
    """Bounds of :math:`\\int_0^\\infty |C_i e^{At} B_j| dt` (discrete time:
    :math:`\\sum_t |C_i A^t B_j|`), the largest :math:`|y_i|` per unit :math:`|u_j|` from rest.

    On a time step of length h starting in the state x, with
    :math:`g(s) = C_i e^{As} x`,

    .. math::

        \\Big| \\int_0^h g \\Big| \\le \\int_0^h |g| \\le \\sqrt{h \\int_0^h g^2}
        = \\sqrt{h\\, x^\\top Q_i x}, \\qquad Q_i = \\int_0^h e^{A^\\top s} C_i^\\top C_i e^{As} ds,

    and both sides are computed without sampling g. The rest after the last step is bounded by a
    Lyapunov function (R-0171, item 4; elementary). The steps are refined until the two bounds
    agree within ``rtol``; after ``max_refine`` refinements the bounds reached are returned.
    The bounds are widened by 1e-13 plus 1e-15 per step of the terms before cancellation, an
    allowance for rounding, not a proof.
    """
    A, B, C = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C))
    ev = _check_stable(A, continuous)
    n, eye = len(A), np.eye(len(A))
    if not continuous:
        rho = float(np.max(np.abs(ev)))
        rho = rho + 0.1 * (1 - rho)
        P = la.solve_discrete_lyapunov((A / rho).T, eye)
        L, dual = _metric(P, C)
        S, X = np.zeros((len(C), B.shape[1])), B.copy()
        pad = np.zeros_like(S)
        for k in range(10_000_000):
            S += np.abs(C @ X)
            pad += (1e-13 + 1e-15 * k) * (np.abs(C) @ np.abs(X))
            X = A @ X
            tail = np.outer(dual, np.linalg.norm(L.T @ X, axis=0)) / (1 - rho)
            if np.all(tail <= 1e-3 * rtol * S + 1e-12 * S.max()):
                break
        return PeakGains(S + tail + pad, np.maximum(S - pad, 0.0))
    a = 0.9 * float(-np.max(ev.real))
    P = la.solve_continuous_lyapunov((A + a * eye).T, -eye)
    L, dual = _metric(P, C)
    steps, h0 = 128, 0.5 / float(np.max(np.abs(ev)))
    best_up, best_lo = None, None
    for _ in range(max_refine + 1):
        up, lo = np.zeros((len(C), B.shape[1])), np.zeros((len(C), B.shape[1]))
        X, h, pad, done = B.copy(), h0, np.zeros((len(C), B.shape[1])), 0
        for _block in range(200):
            E, _, J = linear_flow(A, h, c=eye)
            R = [_step_factor(A, c, h) for c in C]
            Xs = np.empty((steps, n, B.shape[1]))
            for k in range(steps):
                Xs[k] = X
                X = E @ X
            for i, Ri in enumerate(R):
                size = np.linalg.norm(np.einsum("rn,knj->krj", Ri, Xs, optimize=True), axis=1)
                up[i] += np.sqrt(h) * size.sum(axis=0)
            weights = 1e-13 + 1e-15 * (done + np.arange(steps))
            pad += h * (np.abs(C) @ np.einsum("k,knj->nj", weights, np.abs(Xs)))
            done += steps
            lo += np.abs(np.einsum("in,knj->kij", C @ J, Xs, optimize=True)).sum(axis=0)
            tail = np.outer(dual, np.linalg.norm(L.T @ X, axis=0)) / a
            if np.all(tail <= 0.1 * rtol * up + 1e-12 * up.max()):
                break
            h *= 2
        up, lo = up + tail + pad, np.maximum(lo - pad, 0.0)
        best_up = up if best_up is None else np.minimum(best_up, up)
        best_lo = lo if best_lo is None else np.maximum(best_lo, lo)
        if np.all(best_up - best_lo <= rtol * best_up + 2 * pad + 1e-11 * best_up.max()):
            break
        steps, h0 = 2 * steps, h0 / 2
    if np.any(best_up < best_lo):
        raise RuntimeError("the bounds of the peak gains cross: rounding errors are too large")
    return PeakGains(best_up, best_lo)


def energy_gain(A, B, C, *, continuous: bool = True, rtol: float = 1e-6) -> float:
    """An upper bound, within about 11 ``rtol``, of the :math:`H_\\infty` norm of
    :math:`C (sI - A)^{-1} B`, the largest output energy per unit input energy (square roots). Level
    sets of the Hamiltonian matrix (the standard method of [bruinsma1990fast]); discrete time by the
    bilinear change of variable, which keeps the norm."""
    A, B, C = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C))
    _check_stable(A, continuous)
    n, D = len(A), np.zeros((C.shape[0], B.shape[1]))
    if not continuous:
        R = la.inv(A + np.eye(n))
        A, B, C, D = (
            R @ (A - np.eye(n)), np.sqrt(2) * R @ B, np.sqrt(2) * C @ R, -C @ R @ B
        )  # fmt: skip
    if not np.any(B) or not np.any(C):
        return 0.0

    def size(w):
        G = C @ np.linalg.solve(1j * w * np.eye(n) - A, B.astype(complex)) + D
        return float(np.linalg.norm(G, 2))

    ev = la.eigvals(A)
    low = max([size(w) for w in np.unique(np.concatenate([[0.0], np.abs(ev), np.abs(ev.imag)]))])
    low = max(low, float(np.linalg.norm(D, 2)))
    if low == 0:
        return 0.0
    for _ in range(100):
        g = low * (1 + rtol)
        R = la.inv(g * g * np.eye(B.shape[1]) - D.T @ D)
        F = A + B @ R @ D.T @ C
        # columns scaled by g, so that B B^T and C^T C enter with the same size
        H = np.block([[F, g * B @ R @ B.T], [-C.T @ (np.eye(len(C)) + D @ R @ D.T) @ C / g, -F.T]])
        lam = la.eigvals(H)
        # candidates for crossings: a wide net, since every candidate is checked by its value; the
        # rounding error of an eigenvalue grows with the size of H
        net = 1e-3 * np.abs(lam) + 1e3 * np.finfo(float).eps * np.linalg.norm(H, 2)
        w = np.unique(np.abs(lam[np.abs(lam.real) <= net].imag))
        if not len(w):
            return g
        w = np.concatenate([w, (w[1:] + w[:-1]) / 2])
        values = [size(x) for x in w]
        new, at = max(values), w[int(np.argmax(values))]
        if new <= g and at > 0:  # inaccurate candidates: climb the nearest peak
            climb = minimize_scalar(lambda x: -size(x), bounds=(at / 1.5, at * 1.5),
                                    method="bounded", options={"xatol": 1e-10 * at})  # fmt: skip
            new = max(new, -climb.fun)
        if new <= g:
            return g * (1 + 10 * rtol)
        low = new
    raise RuntimeError("the energy gain did not converge")


# ----------------------------------------------------------------------------- the bounds


@dataclass(frozen=True, eq=False)
class LureErrorBound:
    """A bound on the output error of a reduced :class:`LureSystem`.

    ``kind`` "peak": :math:`|y_i(t) - \\hat y_i(t)| \\le` ``epsilon[i]`` at all times, for inputs
    with :math:`|u_j(t)| \\le` ``u_max[j]``. ``kind`` "energy": ``epsilon`` is a number with
    :math:`\\|y - \\hat y\\|_2 \\le \\varepsilon \\|u\\|_2`. ``w``, ``v``, ``w_reduced``,
    ``v_reduced``: bounds of the inner signals of the two systems; ``dw``, ``dv``: of their
    differences. ``loop_gain``, ``loop_gain_reduced``: the numbers that are below one.
    ``mode``: how the gains were found.
    """

    kind: str
    epsilon: Any
    u_max: Any
    w: Any
    v: Any
    w_reduced: Any
    v_reduced: Any
    dw: Any
    dv: Any
    loop_gain: float
    loop_gain_reduced: float
    mode: str
    a_priori_error: float | None = None
    reduction: Any = field(default=None, repr=False)


def _split(G, n_u, n_y):
    G = np.atleast_2d(np.asarray(G, float))
    return G[:n_y, :n_u], G[:n_y, n_u:], G[n_y:, :n_u], G[n_y:, n_u:]


def _loop(c, N, block):
    """The largest s with s <= c + N gain(s), from above, and the spectral radius of N M."""
    M = N @ block.slope
    rad = float(np.max(np.abs(la.eigvals(M)))) if M.size else 0.0
    if not rad < 1:
        raise SmallGainError(
            f"the loop gain is {rad:.4g}, not below 1: no bound. For a nonlinearity with slopes in "
            "[lo, hi] try LureSystem.centred(); for the reduced system try a larger order"
        )
    s = np.maximum(la.solve(np.eye(len(M)) - M, c), 0.0)
    if block.peak_gain is not None:
        for _ in range(10_000):
            new = np.minimum(s, c + N @ block.gain(s))
            if np.all(s - new <= 1e-13 * s):
                break
            s = new
    return s, rad


def peak_error_from_gains(
    gains, errors, block: LocalNonlinearity, u_max, *, reduced_gains=None, mode: str = "given"
) -> LureErrorBound:
    """The bound of thesis Thm. 3.6 from the peak gains of the linear part (``gains``), of the
    error system (``errors``) and, if known, of the reduced linear part (``reduced_gains``; without
    them ``gains + errors``, as in the theorem). Each matrix has the rows (y, w) and the columns
    (u, v). ``u_max``: the largest :math:`|u_j|`.

    The bounds on w and on the error of w are the largest solutions of the loop inequalities, so
    no functions :math:`\\rho_i` have to be chosen (R-0171, items 1 and 2). With ``reduced_gains``
    the error is also bounded through the reduced system (thesis Remark 3.4) and the smaller bound
    is kept.
    """
    u = np.atleast_1d(np.asarray(u_max, float))
    n_u = len(u)
    G = np.atleast_2d(np.asarray(gains, float))
    n_y = G.shape[0] - block.n_w
    if G.shape[1] != n_u + block.n_v or n_y < 1:
        raise ValueError("gains needs the rows (y, w) and the columns (u, v)")
    if not (np.all(np.isfinite(u)) and np.all(u >= 0)):
        raise ValueError("u_max must be nonnegative and finite")
    _, Gyv, Gwu, Gwv = _split(G, n_u, n_y)
    Eyu, Eyv, Ewu, Ewv = _split(errors, n_u, n_y)
    given = reduced_gains is not None
    _, Ryv, Rwu, Rwv = _split(reduced_gains if given else G + np.asarray(errors, float), n_u, n_y)
    w, rad = _loop(Gwu @ u, Gwv, block)
    wr, rad_r = _loop(Rwu @ u, Rwv, block)
    if block.domain is not None and np.any(np.maximum(w, wr) > block.domain):
        raise SmallGainError(
            f"w can reach {np.maximum(w, wr)}, beyond the domain {block.domain} of the slope bounds"
        )
    v, vr = block.gain(w), block.gain(wr)
    # E(u, v) + reduced part driven by dv
    dw, _ = _loop(Ewu @ u + Ewv @ v, Rwv, block)
    dv = block.gain(dw)
    eps = Eyu @ u + Eyv @ v + Ryv @ dv
    if given:
        # E(u, v_reduced) + full part driven by dv
        dw2, _ = _loop(Ewu @ u + Ewv @ vr, Gwv, block)
        dw = np.minimum(dw, dw2)
        dv = block.gain(dw)
        eps = np.minimum(Eyu @ u + Eyv @ v + Ryv @ dv, Eyu @ u + Eyv @ vr + Gyv @ dv)
    return LureErrorBound("peak", eps, u, w, v, wr, vr, dw, dv, rad, rad_r, mode)


def energy_error_from_gains(
    gains, errors, mu: float, *, reduced_gains=None, mode: str = "given"
) -> LureErrorBound:
    """The bound :math:`\\|y - \\hat y\\|_2 \\le \\varepsilon \\|u\\|_2` of thesis Thm. 4.4,
    eq. (4.26), from 2 x 2 matrices of energy gains (rows y, w; columns u, v) and the incremental
    energy gain ``mu`` of the nonlinear part. ``reduced_gains`` as in
    :func:`peak_error_from_gains` (thesis Remark 4.2)."""
    ((_, _), (gwu, gwv)) = np.asarray(gains, float)
    ((eyu, eyv), (ewu, ewv)) = np.asarray(errors, float)
    R = np.asarray(gains, float) + np.asarray(errors, float)
    ((_, ryv), (rwu, rwv)) = R if reduced_gains is None else np.asarray(reduced_gains, float)
    for name, g in (("full", gwv * mu), ("reduced", rwv * mu)):
        if not g < 1:
            raise SmallGainError(f"the loop gain of the {name} system is {g:.4g}, not below 1")
    w, wr = gwu / (1 - gwv * mu), rwu / (1 - rwv * mu)
    v = mu * w
    dw = (ewu + ewv * v) / (1 - rwv * mu)
    eps = eyu + eyv * v + ryv * mu * dw
    return LureErrorBound(
        "energy", float(eps), None, w, v, wr, mu * wr, dw, mu * dw, gwv * mu, rwv * mu, mode
    )


@dataclass(frozen=True, eq=False)
class LureReduction:
    """The result of :func:`reduce_lure`: ``full``, ``reduced`` (:class:`LureSystem`), and
    ``truncation``, the :class:`~ddma.methods.reduction.BalancedTruncation` of the linear part with
    its channels scaled by ``out_scale`` (rows) and ``in_scale`` (columns)."""

    full: LureSystem
    reduced: LureSystem
    truncation: Any
    in_scale: np.ndarray
    out_scale: np.ndarray
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def order(self) -> int:
        """States kept of the linear part."""
        return self.truncation.order

    def _error_matrices(self):
        f, r = self.full.linear, self.reduced.linear
        return la.block_diag(f.A, r.A), np.vstack([f.B, r.B]), np.hstack([f.C, -r.C])

    def _gains(self, kind):
        if kind not in self._cache:
            ct = self.full.continuous
            f, r = self.full.linear, self.reduced.linear
            parts = {"full": (f.A, f.B, f.C), "reduced": (r.A, r.B, r.C)}
            parts["error"] = self._error_matrices()
            if kind == "peak":
                got = {k: peak_gains(*p, continuous=ct).upper for k, p in parts.items()}
            else:
                nu, ny = self.full.n_u, self.full.n_y
                got = {
                    k: np.array(
                        [
                            [energy_gain(A, b, c, continuous=ct) for b in (B[:, :nu], B[:, nu:])]
                            for c in (C[:ny], C[ny:])
                        ]
                    )
                    for k, (A, B, C) in parts.items()
                }
            self._cache[kind] = got
        return self._cache[kind]

    def _a_priori(self, weights) -> np.ndarray:
        """2 sum weights_i sigma_i over the discarded values, per pair of channels."""
        s, k = self.truncation.hsv, self.order
        total = 2.0 * float(np.sum(weights(np.arange(k + 1, len(s) + 1)) * s[k:]))
        return total / np.outer(self.out_scale, self.in_scale)

    def peak_error_bound(self, u_max, *, errors: str = "computed") -> LureErrorBound:
        """:func:`peak_error_from_gains` for this reduction and inputs :math:`|u_j| \\le`
        ``u_max[j]``. ``errors="computed"``: the gains of the error system and of the reduced linear
        part are computed; ``"a_priori"``: they are bounded by
        :math:`2 \\sum_{i > k} (4i - 3) \\sigma_i` ([lam1992l1], Cor. 3.1; continuous time only).
        Thesis eq. (3.34) quotes this without the factor 2, which is too small (R-0171, item 6)."""
        g = self._gains("peak") if errors == "computed" else None
        if errors == "computed":
            b = peak_error_from_gains(
                g["full"], g["error"], self.full.block, u_max, reduced_gains=g["reduced"],
                mode="computed",
            )  # fmt: skip
        elif errors == "a_priori":
            if not self.full.continuous:
                raise ValueError("the a priori peak bound is for continuous time")
            f = self.full.linear
            E = self._a_priori(lambda i: 4 * i - 3)
            G = peak_gains(f.A, f.B, f.C).upper
            b = peak_error_from_gains(G, E, self.full.block, u_max, mode="a_priori")
            b = replace(b, a_priori_error=float(np.max(E)))
        else:
            raise ValueError("errors must be 'computed' or 'a_priori'")
        return replace(b, reduction=self)

    def energy_error_bound(self, *, errors: str = "computed") -> LureErrorBound:
        """:func:`energy_error_from_gains` for this reduction; ``errors`` as in
        :meth:`peak_error_bound`, with :math:`2 \\sum_{i > k} \\sigma_i` (thesis Thm. 2.9 and
        eq. (4.41); continuous time only) as the a priori bound."""
        mu = self.full.block.energy_gain
        if mu is None:
            raise ValueError("the nonlinear part has no energy_gain")
        if self.full.block.domain is not None:
            raise ValueError("an energy bound does not keep w inside the domain of the slopes")
        if errors == "computed":
            g = self._gains("energy")
            b = energy_error_from_gains(
                g["full"], g["error"], mu, reduced_gains=g["reduced"], mode="computed"
            )
        elif errors == "a_priori":
            if not self.full.continuous:
                raise ValueError("the a priori energy bound is for continuous time")
            nu, ny, f = self.full.n_u, self.full.n_y, self.full.linear
            G = [[energy_gain(f.A, b, c) for b in (f.B[:, :nu], f.B[:, nu:])]
                 for c in (f.C[:ny], f.C[ny:])]  # fmt: skip
            E = self._a_priori(lambda i: np.ones(len(i)))
            E = np.array([[E[:ny, :nu].max(), E[:ny, nu:].max()],
                          [E[ny:, :nu].max(), E[ny:, nu:].max()]])  # fmt: skip
            b = energy_error_from_gains(G, E, mu, mode="a_priori")
            b = replace(b, a_priori_error=float(np.max(E)))
        else:
            raise ValueError("errors must be 'computed' or 'a_priori'")
        return replace(b, reduction=self)

    def guarantee(self, bound: LureErrorBound) -> Guarantee:
        """The error bound as a :class:`ddma.core.Guarantee` (R-0171)."""
        if bound.reduction is not self:
            raise ValueError("the bound was computed for another reduction")
        peak = bound.kind == "peak"
        sources = (Citation(THESIS, "Thm. 3.6, Cor. 3.8" if peak else "Thm. 4.4"),)
        if peak:
            sources += (Citation(PAPER, "journal version, not read by ddma"),)
            if bound.mode == "a_priori":
                sources += (Citation(LAM, "Cor. 3.1"),)
        return Guarantee(
            ErrorBound(
                metric="|y_i - y_r,i| for all times, per output"
                if peak
                else "||y - y_r||_2 / ||u||_2 (signal energies)",
                value=bound.epsilon,
            ),
            assumptions=_assumptions(self, bound),
            sources=sources,
            results=(RESULT,),
            status="new_unproven",
            note="linear part reduced, nonlinear part kept; loop gains "
            f"{bound.loop_gain:.4g} (full) and {bound.loop_gain_reduced:.4g} (reduced) below 1",
        )

    def as_abstraction(self, bound: LureErrorBound) -> Abstraction:
        """The :class:`ddma.core.Abstraction` from the full to the reduced closed loop, both at
        rest at the start: with the same input on both sides, the pairs reached together form an
        approximate bisimulation whose precision is the peak bound (R-0030, Cor. 2). The relation
        is not computable as a set."""
        if bound.kind != "peak":
            raise ValueError("a relation needs a peak bound")
        g_err = self.guarantee(bound)
        U = Box(-np.asarray(bound.u_max), np.asarray(bound.u_max))
        relation = Relation(
            "simulation", left="concrete", output_match=Distance(),
            precision=Precision(np.asarray(bound.epsilon, float)), witness=None,
            interface=SameInput(), two_sided=True,
        )  # fmt: skip
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=g_err.assumptions,
            sources=g_err.sources,
            results=(RESULT, "R-0030"),
            note="a bound on the output error at all times under shared inputs gives an "
            "approximate bisimulation on the pairs reached together (R-0030, Cor. 2)",
        )
        method = Method(
            "ddma.lure_reduction",
            sources=(Citation(THESIS, "Sec. 3.5"),),
            parameters={"order": self.order, "bound": bound.mode},
        )
        return Abstraction(
            self.full.system(U), self.reduced.system(U), relation, (g_rel, g_err), method
        )


def _assumptions(red: LureReduction, bound: LureErrorBound) -> tuple:
    b = red.full.block
    where = "" if b.domain is None else f" while |w| <= {b.domain.tolist()}"
    out = [
        Assumption(
            "nonlinear_part",
            ("the slopes of phi lie in the stated range" if b.slopes is not None
             else "the stated incremental gain of the nonlinear part holds") + where,
            certified=False,
        ),
        Assumption("stable", "both linear parts are asymptotically stable (eigenvalues)"),
        Assumption("at_rest", "x(0) = 0 and x_r(0) = 0, and the same z(0) = 0 in both systems"),
        Assumption(
            "shared_inputs", "both systems receive the same input",
            parameters={} if bound.u_max is None else {"u_max": bound.u_max},
        ),
        Assumption(
            "floating_point",
            "Lyapunov equations, matrix exponentials, eigenvalues and sums in floating point; "
            "rounding errors are not bounded",
            certified=False,
        ),
    ]  # fmt: skip
    if red.full.continuous and bound.kind == "peak":
        out.append(
            Assumption(
                "continuous_time",
                "the bound holds at every time; as a relation it is read on the systems sampled at "
                "any period, inputs being curves on one sampling interval (R-0030)",
                results=("R-0030",),
            )
        )
    return tuple(out)


def reduce_lure(system: LureSystem, order: int, *, v_weight=1.0, w_weight=1.0) -> LureReduction:
    """Reduce the linear part of ``system`` to ``order`` states by balanced truncation with the
    inputs (u, v) and outputs (y, w), and put the nonlinear part back (thesis Sec. 3.5).

    ``v_weight``, ``w_weight``: factors on :math:`B_v` and :math:`C_w` before the truncation (undone
    afterwards); larger values make the channels of the loop more accurate at the cost of y (thesis
    Remark 3.5)."""
    n_v, n_w = system.block.n_v, system.block.n_w
    si = np.concatenate([np.ones(system.n_u), np.broadcast_to(np.asarray(v_weight, float), n_v)])
    so = np.concatenate([np.ones(system.n_y), np.broadcast_to(np.asarray(w_weight, float), n_w)])
    if not (np.all(si > 0) and np.all(so > 0)):
        raise ValueError("weights must be positive")
    L = system.linear
    bt = balanced_truncation(replace(L, B=L.B * si, C=L.C * so[:, None]), order)
    r = replace(bt.reduced, B=bt.reduced.B / si, C=bt.reduced.C / so[:, None])
    return LureReduction(system, replace(system, linear=r), bt, si, so)
