"""Symbolic control of an unknown polynomial system from one short recording (Samari, Zaker and
Lavaei, L4DC 2025, `samari2025abstraction`, "just two trajectories").

The system is discrete time and noise free, with unknown matrices,

.. math::

    x^+ = A\\,\\mathcal M(x) + B u, \\qquad u \\in U \\text{ (a box)},

where :math:`\\mathcal M(x)` is a known list of monomials that contains every term of the system.
The method finds, from recorded transitions, a feedback :math:`k` that turns the system
into a contraction, and relates the system to a finite model on a lattice:

- **simulation function** :math:`S(x, \\hat x) = (x - \\hat x)^\\top P (x - \\hat x)`;
- **interface** :math:`u = \\hat u + k(x) - k(\\hat x)` (eq. (12) of the source), which answers the
  model's input :math:`\\hat u` at the state pair :math:`(x, \\hat x)`;
- **closed form** :math:`A\\mathcal M(x) + Bk(x) = Fx + \\text{const}`, so the difference of the two
  successors is :math:`F (x - \\hat x)` (Lemma 1 and (14b) of the source, :math:`F = \\Theta P`).

What ddma does differently (theory register R-0154, where each point is proven):

- *the input stays in U.* The source's Theorem 2 does not ask for it, and is false without it. Here
  a pair (lattice point, input) is enabled only if the interface keeps the real input in :math:`U`
  for every related state;
- *one recording is enough.* The second trajectory of the source may be the first one;
- *no further experiments.* The source builds the model by starting the real system at every
  lattice point under every input. If the monomials and the inputs of the recording have full row
  rank together, the recording already gives every successor (:meth:`Recording.step`). Otherwise
  ``step`` must be given;
- *smaller precision.* The triangle inequality in the norm of :math:`P` gives the source's bound at
  its best :math:`\\mu`, without the need to choose :math:`\\mu`, :math:`\\gamma`, :math:`\\eta_1`.

The conditions can be met exactly when the input can cancel every nonlinear term and the linear
rest can be stabilised (R-0154 item 3; `depersis2023learning`, Thm. 2, for the "if").
A recording that contradicts the monomial list or has noise is refused, if it is longer than
the number of unknowns per row.

Use::

    rec = record(X, U, Xnext, MonomialBasis.up_to_degree(2, 0, 2))
    des = design_interface(rec)
    model = build_interface_model(rec, des, inputs, domain=X_box, input_set=U_box, eta=0.005)
    ctrl = interface_safety_controller(model, safe_box)
    u = ctrl.safe_input(x)

Reach-avoid and automaton goals use :func:`ddma.core.tracking_controller` on the model.
Rounding is not certified (an uncertified assumption on every guarantee).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import Box
from ..core.geometry.sets import FiniteSet
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import BallWitness, Distance, Precision, Relation
from .incremental_stability import (
    IncrementalCertificate,
    SafetyController,
    SymbolicModel,
    build_symbolic_model,
    incremental_certificate,
)
from .matrix_zonotope_nonlinear import MonomialBasis
from .matrix_zonotope_reachability import data_columns, right_inverse

__all__ = [
    "SOURCE",
    "FeedbackInterface",
    "InterfaceDesign",
    "InterfaceModel",
    "InterfaceSafetyController",
    "MatchingError",
    "Recording",
    "build_interface_model",
    "design_interface",
    "given_interface",
    "interface_safety_controller",
    "record",
    "source_conditions",
    "source_precision",
]

SOURCE = "samari2025abstraction"
CANCEL = "depersis2023learning"
RESULT = "R-0154"
#: relative tolerance of the data equations (recording against its monomials, cancelled terms)
EQ_TOL = 1e-7
#: share of eta that is reserved for the error of the identified system on the domain
ERROR_SHARE = 1e-3
#: relative widening of the bound on the interface's correction (rounding headroom)
WIDEN = 1e-9


class MatchingError(ValueError):
    """No feedback found in the recording cancels the nonlinear terms, so the conditions of the
    source have no solution (R-0154 item 3)."""


# ----------------------------------------------------------------------------- the recording


@dataclass(frozen=True, eq=False)
class Recording:
    """Recorded transitions of :math:`x^+ = A\\mathcal M(z) + Bu`, :math:`z = (x - c) / s`
    (:func:`record`).

    ``closed``, ``gain`` (n or m, M): the coefficients on the monomials of :math:`x^+` and of
    :math:`u` for one feedback in the recording's span; ``closed_free``, ``gain_free`` (n or m, r):
    the directions in which both can be changed together, :math:`r = m` when ``complete``. In the
    source's notation :math:`\\mathbb M \\bar G = I`, ``closed`` :math:`= \\mathcal O^+\\bar G`,
    ``gain`` :math:`= \\mathcal I\\bar G`, and :math:`\\mathcal G_1(x) = \\bar G \\Upsilon(x)`.
    ``fit`` (n, M + r): the coefficients on the monomials and on r combinations ``directions``
    (r, m) of the inputs, and ``error`` (same shape) an estimate of their largest error, from the
    misfit, the stated ``data_error`` and the rounding of the data.
    ``coefficients``: :math:`[A, B]` when ``complete`` (monomials and inputs have full row rank
    together), else None. ``residual``: largest relative misfit; ``spare``: transitions
    beyond the rank (0: the misfit is always 0 and proves nothing); ``data_error``: the stated
    bound on the errors of ``successors``."""

    basis: MonomialBasis
    center: np.ndarray
    scale: np.ndarray
    states: np.ndarray
    inputs: np.ndarray
    successors: np.ndarray
    closed: np.ndarray
    gain: np.ndarray
    closed_free: np.ndarray
    gain_free: np.ndarray
    fit: np.ndarray
    directions: np.ndarray
    error: np.ndarray
    coefficients: np.ndarray | None
    residual: float
    spare: int
    data_error: float = 0.0

    @property
    def n_x(self) -> int:
        """Number of states."""
        return self.states.shape[1]

    @property
    def n_u(self) -> int:
        """Number of inputs."""
        return self.inputs.shape[1]

    @property
    def complete(self) -> bool:
        """Whether the recording gives the successor of every state and input."""
        return self.coefficients is not None

    def monomials(self, x) -> np.ndarray:
        """:math:`\\mathcal M((x - c) / s)` for the rows of ``x``."""
        return self.basis.evaluate((np.atleast_2d(np.asarray(x, float)) - self.center) / self.scale)

    def step(self, x, u) -> np.ndarray:
        """The successors of the rows of ``x`` under ``u`` (rows, or one input for all), from the
        recording alone (R-0154 item 2)."""
        if not self.complete:
            raise ValueError(
                "the recording does not determine the successor: its monomials and inputs do not "
                "have full row rank together; record with varied inputs or give step"
            )
        M = self.monomials(x)
        V = np.broadcast_to(np.asarray(u, float).reshape(-1, self.n_u), (len(M), self.n_u))
        return np.hstack([M, V]) @ self.coefficients.T


def record(
    data, inputs=None, successors=None, basis: MonomialBasis | None = None, *, center=None,
    scale=None, tol: float = EQ_TOL, data_error: float = 0.0,
) -> Recording:  # fmt: skip
    """The :class:`Recording` of noise-free transitions: a :class:`~ddma.core.TransitionData` or
    three arrays with one transition per row. The transitions may come from one trajectory, from
    several, or be single steps; the two trajectories of the source can be passed together.

    ``basis``: the monomials of the state (``n_u = 0``), with every state itself among them. A
    constant monomial is allowed (the source has none; it cancels in the interface).
    ``center``, ``scale``: the monomials are taken in :math:`(x - c) / s`, for better conditioning.
    A shift needs a list closed under it, such as ``MonomialBasis.up_to_degree``.

    ``data_error``: a bound you know on the error of each entry of ``successors``. It enters the
    check of a model's domain (:meth:`InterfaceDesign.step_error`). Without it the check estimates
    the error from the misfit, which sees nothing if there are no spare transitions and little if
    there are one or two: record at least three more than monomials and inputs. An error that is
    itself a combination of the monomials and inputs is never visible. ``data_error`` does not
    change ``tol``: raise ``tol`` as well if the stated errors are larger.

    ``ValueError`` if the monomials do not have full row rank on the data (source, Remark 5), or if
    the transitions do not fit any :math:`A, B` within ``tol``, relative to their size (noise, or
    a missing monomial that is visible in this recording)."""
    X, U, Xn = (a.T for a in data_columns(data, inputs, successors))
    if not all(np.all(np.isfinite(a)) for a in (X, U, Xn)):
        raise ValueError("the recording has entries that are not finite")
    data_error = float(data_error)
    if not (np.isfinite(data_error) and data_error >= 0):
        raise ValueError("data_error must be finite and not negative")
    n, m = X.shape[1], U.shape[1]
    if m == 0:
        raise ValueError("the recording has no input")
    if basis is None:
        raise ValueError("give the monomials (basis), e.g. MonomialBasis.up_to_degree(n_x, 0, d)")
    if basis.n_x != n or basis.n_u != 0:
        raise ValueError(f"the basis must be in the {n} states only")
    _linear_rows(basis)
    c = np.zeros(n) if center is None else np.asarray(center, float).reshape(-1)
    s = np.ones(n) if scale is None else np.asarray(scale, float).reshape(-1)
    if c.shape != (n,) or s.shape != (n,) or not np.all(s > 0):
        raise ValueError("center and scale need one entry per state, scale positive")
    if np.any(c != 0) and not _shift_closed(basis):
        raise ValueError(
            "center needs a list of monomials that is closed under shifts (with every divisor of "
            "each monomial, the constant included)"
        )
    D = basis.evaluate((X - c) / s).T  # (M, T)
    Di = right_inverse(D, "the monomials of the recorded states", "the number of monomials")
    # everything the free part of the data can do to (x+, u), reduced to its rank
    scale_u = np.maximum(np.abs(U).max(axis=0), 1e-300)
    Us = (U / scale_u).T
    Uf = Us - (Us @ Di) @ D
    left, sv, right = np.linalg.svd(Uf, full_matrices=False)
    r = int(np.sum(sv > 1e-9 * np.sqrt(len(X))))
    Z = right[:r].T / sv[:r]
    Z = Z - Di @ (D @ Z)  # Uf Z = left[:, :r]
    directions = left[:, :r].T / scale_u
    H = np.vstack([D, directions @ U.T])
    Hi = right_inverse(H, "monomials and inputs", "their number") if r else Di
    C = Xn.T @ Hi
    miss = np.max(np.abs(C @ H - Xn.T), axis=1)
    size = np.maximum(np.abs(Xn).max(axis=0), 1e-300)
    residual = float(np.max(miss / size))
    if residual > tol:
        raise ValueError(
            f"no A, B explain the recording (relative misfit {residual:.2g}): it has noise or a "
            "disturbance, or the system has a term outside the monomial list"
        )
    spare = len(X) - len(H)
    if spare:  # the fit hides part of the data's error; three standard deviations of what is left
        rms = np.sqrt(np.sum((C @ H - Xn.T) ** 2, axis=1) / spare)
        miss = np.maximum(miss, 3 * rms)
    # error of C if every transition is off by that much and by a few roundings of its terms
    unit = 8 * np.finfo(float).eps
    off = (
        miss + data_error + unit * (np.abs(Xn).max(axis=0) + np.max(np.abs(C) @ np.abs(H), axis=1))
    )
    error = off[:, None] * np.sum(np.abs(Hi), axis=0) + np.abs(C) @ (
        np.abs(H @ Hi - np.eye(len(H))) + unit
    )
    coeff = np.hstack([C[:, : len(basis)], C[:, len(basis) :] @ directions]) if r == m else None
    return Recording(
        basis, c, s, X, U, Xn, Xn.T @ Di, U.T @ Di, Xn.T @ Z, U.T @ Z, C, directions, error,
        coeff, residual, spare, data_error,
    )  # fmt: skip


def _linear_rows(basis) -> np.ndarray:
    """The position of the monomial :math:`x_i` for each state."""
    E = basis.exponents
    out = []
    for i in range(basis.n_x):
        hit = np.flatnonzero((E.sum(axis=1) == 1) & (E[:, i] == 1))
        if not len(hit):
            raise ValueError(f"the monomials must contain every state; x{i + 1} is missing")
        out.append(int(hit[0]))
    return np.array(out)


def _constant_rows(basis) -> np.ndarray:
    """The positions of the constant monomial (none or one)."""
    return np.flatnonzero(basis.exponents.sum(axis=1) == 0)


def _nonlinear_rows(basis) -> np.ndarray:
    return np.flatnonzero(basis.exponents.sum(axis=1) >= 2)


def _shift_closed(basis) -> bool:
    have = {tuple(e) for e in basis.exponents}
    for e in basis.exponents:
        for i in np.flatnonzero(e):
            low = e.copy()
            low[i] -= 1
            if tuple(low) not in have:
                return False
    return True


# ----------------------------------------------------------------------------- the design


@dataclass(frozen=True, eq=False)
class InterfaceDesign:
    """A feedback :math:`k(x) = K x + K_{nl}\\mathcal M_{nl}(z)` with
    :math:`A\\mathcal M(z) + Bk(x) = Fx + \\text{const}` and a metric in which :math:`F` contracts
    (:func:`design_interface`, :func:`given_interface`).

    ``certificate``: ``P`` and the contraction factor :math:`c = \\|P^{1/2}FP^{-1/2}\\|`
    (recomputed); ``K`` (m, n) in the units of the state; ``K_nl`` (m, number of nonlinear
    monomials); ``left_over``: size of the nonlinear terms that are not cancelled, relative to
    the data (rounding only)."""

    recording: Recording
    K: np.ndarray
    K_nl: np.ndarray
    F: np.ndarray
    certificate: IncrementalCertificate
    left_over: float
    info: dict = field(default_factory=dict)

    @property
    def P(self) -> np.ndarray:
        """The matrix of the simulation function."""
        return self.certificate.P

    @property
    def nonlinear(self) -> MonomialBasis | None:
        """The nonlinear monomials (None if there are none)."""
        b = self.recording.basis
        j = _nonlinear_rows(b)
        return MonomialBasis(b.exponents[j], b.n_x) if len(j) else None

    def feedback(self, x) -> np.ndarray:
        """:math:`k(x)` for the rows of ``x``."""
        x = np.atleast_2d(np.asarray(x, float))
        r = self.recording
        out = x @ self.K.T
        nl = self.nonlinear
        if nl is not None:
            out = out + nl.evaluate((x - r.center) / r.scale) @ self.K_nl.T
        return out

    def correction_bound(self, points, level: float) -> np.ndarray:
        """``(k, m)``: a bound on :math:`|k_j(x) - k_j(q)|` over all :math:`x` with
        :math:`\\|x - q\\|_P \\le` ``level``, for the rows q of ``points`` (R-0154 item 1): mean
        value theorem, with the gradient of :math:`k_j` enclosed on the box around the ball."""
        q = np.atleast_2d(np.asarray(points, float))
        Pinv = np.linalg.inv(self.P)
        half = level * np.sqrt(np.diag(Pinv))
        mid = np.broadcast_to(self.K, (len(q), *self.K.shape))
        rad = np.zeros_like(mid)
        nl = self.nonlinear
        if nl is not None:
            r = self.recording
            z = (q - r.center) / r.scale
            dlo, dhi = nl.derivative_interval(z - half / r.scale, z + half / r.scale)
            dm, dr = (dlo + dhi) / 2 / r.scale, (dhi - dlo) / 2 / r.scale
            mid = mid + np.einsum("jl,kli->kji", self.K_nl, dm)
            rad = np.einsum("jl,kli->kji", np.abs(self.K_nl), dr)
        tight = level * np.sqrt(np.maximum(np.einsum("kji,il,kjl->kj", mid, Pinv, mid), 0.0))
        return (tight + rad @ half) * (1 + WIDEN)

    def step_error(self, domain: Box, inputs, eps: float, exact_step: bool = False) -> np.ndarray:
        """``(n,)``: a bound on what the errors of the identified system (``recording.error``) and
        the terms that are not cancelled exactly add to one step, for lattice points in ``domain``,
        model inputs among the rows of ``inputs`` and states within ``eps`` (R-0154 item 7).
        ``exact_step``: the model's successors do not come from the recording."""
        r = self.recording
        M = len(r.basis)
        lin, nl = _linear_rows(r.basis), _nonlinear_rows(r.basis)
        lo = (np.asarray(domain.lo, float) - eps - r.center) / r.scale
        hi = (np.asarray(domain.hi, float) + eps - r.center) / r.scale
        big = np.prod(np.maximum(np.abs(lo), np.abs(hi)) ** r.basis.exponents, axis=1)
        gain = np.zeros((r.n_u, M))  # of the feedback, on the monomials
        gain[:, lin], gain[:, nl] = self.K * r.scale, self.K_nl
        # closed loop of the identified system, minus F x: what should be zero
        reduced = r.directions @ gain
        rest = r.fit[:, :M] + r.fit[:, M:] @ reduced
        rest[:, lin] -= self.F * r.scale
        rest[:, _constant_rows(r.basis)] = 0.0  # cancels in the difference
        loop = r.error[:, :M] + r.error[:, M:] @ np.abs(reduced) + np.abs(rest)
        out = 2 * loop @ big
        if not exact_step:
            v = np.max(np.abs(np.atleast_2d(inputs) @ r.directions.T), axis=0, initial=0.0)
            out = out + r.error[:, :M] @ big + r.error[:, M:] @ v
        return out


def _finish(rec: Recording, K, P, distance, tol, info) -> InterfaceDesign:
    """Matching check, exact recomputation of F for the gain ``K`` and of the contraction factor."""
    lin, nl = _linear_rows(rec.basis), _nonlinear_rows(rec.basis)
    a, k = rec.closed[:, lin] / rec.scale, rec.gain[:, lin] / rec.scale
    E, L = rec.closed_free, rec.gain_free
    W, *_ = np.linalg.lstsq(L, K - k, rcond=None)
    inside = L @ W + k
    # per input, in units that its own gain and record give
    unit = np.abs(rec.inputs).max(axis=0) / np.maximum(np.abs(rec.states).max(), 1e-300)
    ref = np.max([np.abs(K).max(axis=1), np.abs(k).max(axis=1), unit], axis=0)
    if L.shape[1] == 0 or np.any(np.abs(inside - K) > tol * ref[:, None]):
        raise ValueError("the recording does not contain this gain (its inputs vary too little)")
    K = inside
    F = a + E @ W
    size = np.maximum(np.abs(rec.successors).max(axis=0), 1e-300)
    K_nl, left = np.zeros((rec.n_u, 0)), 0.0
    if len(nl):
        an = rec.closed[:, nl]
        V, *_ = np.linalg.lstsq(E / size[:, None], -an / size[:, None], rcond=None)
        big = np.maximum(np.abs(rec.monomials(rec.states)[:, nl]).max(axis=0), 1e-300)
        left = float(np.max(np.abs(an + E @ V) * big / size[:, None]))
        if left > tol:
            names = rec.basis.names()
            miss = np.max(np.abs(an + E @ V) * big / size[:, None], axis=0) > tol
            raise MatchingError(
                "the input cannot cancel these nonlinear terms: "
                + ", ".join(names[nl[i]] for i in np.flatnonzero(miss))
                + " (R-0154 item 3: the method needs every nonlinear term in the range of B)"
            )
        K_nl = rec.gain[:, nl] + L @ V
    cert = incremental_certificate(F, F, time="discrete", P=P, distance=distance)
    return InterfaceDesign(rec, np.asarray(K, float), K_nl, F, cert, left, info)


def given_interface(
    rec: Recording, K, P, *, distance: str = "2", tol: float = EQ_TOL
) -> InterfaceDesign:
    """The design with the given linear gain ``K`` and metric ``P``, checked on the recording (the
    nonlinear part of the feedback is fixed by the cancellation)."""
    K = np.asarray(K, float).reshape(rec.n_u, rec.n_x)
    return _finish(rec, K, np.asarray(P, float), distance, tol, {"method": "given"})


def design_interface(
    rec: Recording, *, distance: str = "2", rates=None, input_weights=(0.0,),
    objective: Callable | None = None, solver: str | None = None, tol: float = EQ_TOL,
) -> InterfaceDesign:  # fmt: skip
    """Gain and metric from the recording, by semidefinite programs (needs CVXPY, ``ddma[sdp]``).

    For each contraction factor c in ``rates`` (default: 12 values from 0.1 to 0.98) and each
    weight w in ``input_weights``: the :math:`\\Xi = P^{-1} \\succeq I` and gain with
    :math:`\\begin{bmatrix} c\\Xi & F\\Xi \\\\ \\star & c\\Xi \\end{bmatrix} \\succeq 0` that
    minimise :math:`t + w g`, where :math:`\\Xi \\preceq tI` and :math:`\\|KP^{-1/2}\\|^2 \\le g`.
    This is (14c) of the source with :math:`c^2 = \\gamma / (1 + \\mu)`. A larger weight makes the
    interface use less input. Kept: the design of largest ``objective(design)``, by default the
    smallest precision for a given lattice. Matching and contraction are recomputed from the
    result, whatever the solver did.

    :class:`MatchingError` if the nonlinear terms cannot be cancelled; ``ValueError`` if no
    contraction is found."""
    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError("the design needs CVXPY: pip install ddma[sdp]") from exc
    solver = solver or next((s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()), None)
    n, m = rec.n_x, rec.n_u
    r = rec.closed_free.shape[1]
    if r == 0:
        raise ValueError("the inputs of the recording depend on the states: no freedom to design")
    lin = _linear_rows(rec.basis)
    a, k = rec.closed[:, lin] / rec.scale, rec.gain[:, lin] / rec.scale
    E, L = rec.closed_free, rec.gain_free
    rates = np.linspace(0.1, 0.98, 12) if rates is None else np.atleast_1d(rates)
    if np.any(rates <= 0) or np.any(rates >= 1):
        raise ValueError("rates must lie strictly between 0 and 1")

    def score(d):
        c = d.certificate
        return -c.alpha_hi / (c.alpha_lo * (1 - c.rate))

    score = objective or score
    best, value, tried = None, -np.inf, 0
    for c in rates:
        for w in input_weights:
            Xi = cp.Variable((n, n), symmetric=True)
            W = cp.Variable((r, n))
            t, g = cp.Variable(), cp.Variable()
            FX, KX = a @ Xi + E @ W, k @ Xi + L @ W
            cons = [
                Xi >> np.eye(n),
                Xi << t * np.eye(n),
                cp.bmat([[c * Xi, FX], [FX.T, c * Xi]]) >> 0,
            ]
            goal = t
            if w > 0:
                cons.append(cp.bmat([[g * np.eye(m), KX], [KX.T, Xi]]) >> 0)
                goal = t + float(w) * g
            try:
                cp.Problem(cp.Minimize(goal), cons).solve(solver=solver)
            except cp.error.SolverError:
                continue
            if Xi.value is None or W.value is None:
                continue
            X0 = (Xi.value + Xi.value.T) / 2
            if np.linalg.eigvalsh(X0)[0] <= 0:
                continue
            P = np.linalg.inv(X0)
            info = {"method": "sdp", "solver": solver, "rate": float(c), "weight": float(w)}
            try:
                d = _finish(rec, k + L @ W.value @ P, (P + P.T) / 2, distance, tol, info)
            except MatchingError:
                raise
            except ValueError:  # the recomputed factor is not below 1
                continue
            tried += 1
            v = float(score(d))
            if best is None or v > value:
                best, value = d, v
    if best is None:
        # say which condition fails: the cancellation does not depend on the gain
        _finish(rec, k, np.eye(n), distance, tol, {})
        raise ValueError("no gain in the recording's span makes the linear part a contraction")
    best.info["n_tried"] = tried
    return best


# ----------------------------------------------------------------------------- the source's numbers


def source_precision(P, delta: float, gamma: float, mu: float, eta1: float) -> dict:
    """:math:`\\psi`, :math:`\\bar\\psi`, :math:`\\varepsilon` of the source (Theorem 2, Remark 4)
    for the quantisation :math:`\\delta`: :math:`\\psi = (1 + 1/\\mu)\\lambda_{\\max}(P)\\delta^2`,
    :math:`\\bar\\psi = \\psi / ((1 - \\gamma)\\eta_1)`, :math:`\\varepsilon^2 = \\bar\\psi /
    \\lambda_{\\min}(P)`."""
    ev = np.linalg.eigvalsh(np.asarray(P, float))
    psi = (1 + 1 / mu) * ev[-1] * delta**2
    bar = psi / ((1 - gamma) * eta1)
    return {
        "alpha": float(ev[0]), "psi": float(psi), "psi_bar": float(bar),
        "epsilon": float(np.sqrt(bar / ev[0])),
    }  # fmt: skip


def source_conditions(
    design: InterfaceDesign, gamma: float, mu: float, second: Recording | None = None
) -> dict:
    """Conditions (14a)-(14c) of the source for ``design``, evaluated literally at the recorded
    states: relative residuals of the equations for the first recording and for ``second``
    (default: the first one again, R-0154 item 2), and the smallest eigenvalue of the matrix in
    (14c). Needs complete recordings, monomials of the state itself (no center or scale) and no
    constant."""
    first = design.recording
    second = first if second is None else second
    Xi = np.linalg.inv(design.P)
    Theta = design.F @ Xi
    lin, nl = _linear_rows(first.basis), _nonlinear_rows(first.basis)
    if len(lin) + len(nl) != len(first.basis):
        raise ValueError("the source has no constant monomial")
    out = {}
    for name, r in (("first", first), ("second", second)):
        if (
            not r.complete
            or np.any(r.center != 0)
            or np.any(r.scale != 1)
            or r.basis != first.basis
        ):
            raise ValueError("needs complete recordings on the same, unscaled monomials")
        M = r.monomials(r.states).T
        H = np.vstack([M, r.inputs.T])
        Hi = right_inverse(H, "monomials and inputs", "their number")
        Kbar = np.zeros((r.n_u, len(r.basis)))
        Kbar[:, lin], Kbar[:, nl] = design.K, design.K_nl
        Gbar = Hi @ np.vstack([np.eye(len(r.basis)), Kbar])
        worst = {"monomials": 0.0, "closed_loop": 0.0}
        for x in first.states:
            Ups = _upsilon(r.basis, x)
            Y = Gbar @ Ups @ Xi
            for key, lhs, rhs in (
                ("monomials", M @ Y, Ups @ Xi),
                ("closed_loop", r.successors.T @ Y, Theta),
            ):
                err = np.max(np.abs(lhs - rhs)) / max(1.0, np.max(np.abs(rhs)))
                worst[key] = max(worst[key], float(err))
        out[name] = worst
    S = np.block([[Xi / (1 + mu), Theta], [Theta.T, gamma * Xi]])
    out["min_eigenvalue"] = float(np.linalg.eigvalsh(S)[0])
    return out


def _upsilon(basis, x) -> np.ndarray:
    """A matrix with :math:`\\mathcal M(x) = \\Upsilon(x)x` (source, (10)): each monomial divided
    by its first variable, in that variable's column."""
    out = np.zeros((len(basis), basis.n_x))
    for j, e in enumerate(basis.exponents):
        i = int(np.flatnonzero(e)[0])
        low = e.copy()
        low[i] -= 1
        out[j, i] = np.prod(np.asarray(x, float) ** low)
    return out


# ----------------------------------------------------------------------------- the model


@dataclass(frozen=True, eq=False)
class FeedbackInterface:
    """The interface :math:`u = \\hat u_p + k(x) - k(q)` for the lattice point ``q`` and the
    symbolic input ``p`` (indices), a :class:`ddma.core.Interface`."""

    design: InterfaceDesign
    points: np.ndarray
    inputs: np.ndarray
    name: str = field(default="feedback_difference", init=False)
    #: the real input differs from the model's: goals that limit the input are refused
    inputs_follow_abstract_input = False

    def concrete_inputs(self, x_c, x_a, u_a) -> FiniteSet:
        """The one concrete input, as a :class:`~ddma.core.FiniteSet`."""
        k = self.design.feedback(np.vstack([np.asarray(x_c, float), self.points[int(x_a)]]))
        return FiniteSet((self.inputs[int(u_a)] + k[0] - k[1])[None, :])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface", "name": self.name, "K": self.design.K.tolist(),
            "K_nl": self.design.K_nl.tolist(), "n_inputs": len(self.inputs),
        }  # fmt: skip


@dataclass(eq=False)
class InterfaceModel(SymbolicModel):
    """The finite model on the lattice, related to the system through the interface
    (:func:`build_interface_model`). As :class:`~ddma.methods.incremental_stability.SymbolicModel`,
    with ``design``, ``input_set``, ``n_blocked`` (the pairs disabled because the interface could
    leave the input set) and ``step_error`` (:meth:`InterfaceDesign.step_error`)."""

    design: Any = None
    input_set: Any = None
    n_blocked: int = 0
    from_recording: bool = True
    step_error: float = 0.0

    def is_published(self) -> bool:
        """False: the source's theorem had to be corrected (R-0154)."""
        return False

    def as_abstraction(self, system=None):
        """The model as a :class:`ddma.core.Abstraction` of ``system``, with :meth:`relation` and
        :attr:`guarantee`. ``system`` must be the recorded system; this is not checked. Default: an
        :class:`~ddma.core.UnknownSystem` on the model's domain with its input set."""
        from ..core import UnknownSystem
        from ..core.guarantee._views import lattice_as_abstraction

        if system is None:
            if self.input_set is None:
                raise ValueError("a model without input_set needs the concrete system")
            system = UnknownSystem(self.domain, self.input_set)
        rec = lattice_as_abstraction(
            self, system, points=self.points, inputs=self.inputs, name="ddma.data_interface",
            parameters={"eps": float(self.eps), "eta": float(self.eta),
                        "n_points": int(self.n_states), "n_inputs": int(self.n_inputs)},
        )  # fmt: skip
        g = self.guarantee
        return dataclasses.replace(rec, relation=g.claim.relation, guarantees=(g,))

    def relation(self) -> Relation:
        """The set of pairs with :math:`\\|x - q\\|_P \\le \\underline\\alpha\\varepsilon`, an
        :math:`\\varepsilon`-approximate alternating simulation of the model by the system, with
        the interface :class:`FeedbackInterface`."""
        c = self.certificate
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm=c.distance),
            precision=Precision(float(self.eps)),
            witness=BallWitness(self.points, c.alpha_lo * self.eps, P=c.P),
            interface=FeedbackInterface(self.design, self.points, self.inputs),
            two_sided=False,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0154 item 1)."""
        c, rec = self.certificate, self.design.recording
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=(
                Assumption(
                    "polynomial_system",
                    f"x+ = A M(x) + B u with the {len(rec.basis)} listed monomials, for all states "
                    "and all inputs in U, without disturbance",
                    certified=False,
                ),
                Assumption(
                    "exact_data",
                    f"the {len(rec.states)} recorded transitions have "
                    + (
                        f"errors of at most {rec.data_error:.2g} in each entry of the successors "
                        if rec.data_error
                        else "no measurement error "
                    )
                    + f"(relative misfit {rec.residual:.2g}, {rec.spare} transitions to spare"
                    + (")" if rec.spare >= 3 else ", too few to test this)"),
                    certified=False,
                ),
                Assumption(
                    "certificate",
                    f"F contracts with factor {c.rate:.6g} in the metric P (singular values)",
                    parameters={"method": self.design.info.get("method", "given")},
                ),
                Assumption(
                    "identification_error",
                    "rounding, the misfit, stated data errors and terms not cancelled exactly "
                    "add at most "
                    f"{self.step_error:.2g} to a step on the domain (an estimate; "
                    f"{self.flow_error:.2g} is allowed for)",
                    certified=False,
                ),
                Assumption(
                    "input_set",
                    "a pair (lattice point, input) is enabled only if the interface keeps the "
                    f"input in U for every related state ({self.n_blocked} pairs disabled)",
                ),
                Assumption(
                    "model_successors",
                    "successors of the lattice points from "
                    + ("the recording" if self.from_recording else "the given step function"),
                    certified=self.from_recording,
                ),
                Assumption("rounding", "floating-point rounding is not certified", certified=False),
            ),
            sources=(
                Citation(SOURCE, "Lemma 1, Thm. 1, Thm. 2, Remark 4"),
                Citation(CANCEL, "Lemma 1, Thm. 2"),
            ),
            results=(RESULT,),
            status="new_unproven",
            note="alternating simulation through the interface u = u_hat + k(x) - k(q) designed "
            "from data; the source's Theorem 2 corrected for the input set (R-0154)",
        )


def build_interface_model(
    rec: Recording, design: InterfaceDesign, inputs, domain: Box, input_set: Box | None, *,
    eps: float | None = None, eta: float | None = None, step: Callable | None = None,
    max_states: int = 2_000_000,
) -> InterfaceModel:  # fmt: skip
    """The finite model on a lattice of ``domain``: the successor of the lattice point q under the
    input :math:`\\hat u` is the lattice point nearest to :math:`A\\mathcal M(q) + B\\hat u`.

    ``inputs`` (k, m): the symbolic inputs; ``input_set``: the box U that the real input must
    stay in (``None``: no limit). ``eta``: distance to the nearest lattice point (the source's
    :math:`\\delta`), ``eps``: precision; give one, the other is the best possible.
    ``step(X, u)``: successors of the rows of ``X`` for one input, for a recording that is not
    complete (the source's experiments at every lattice point).

    The share :data:`ERROR_SHARE` of ``eta`` is reserved for the numerical error of the identified
    system on ``domain`` (:meth:`InterfaceDesign.step_error`). ``ValueError`` if the error may be
    larger: the recording is too small, or too poor, for a domain of this size. The model's ``eta``
    includes that share."""
    if design.recording is not rec:
        raise ValueError("the design was made from another recording")
    inputs = np.atleast_2d(np.asarray(inputs, float))
    if inputs.shape[1] != rec.n_u:
        raise ValueError(f"the inputs need {rec.n_u} columns")
    if step is None and not rec.complete:
        rec.step(rec.states[:1], rec.inputs[:1])  # raises with the reason
    cert = design.certificate
    if eps is None and eta is None:
        raise ValueError("give eps or eta")
    if eps is not None:
        total = cert.max_eta(eps, None, 0.0, 0.0)
        if eta is not None and eta * (1 + ERROR_SHARE) > total * (1 + 1e-12):
            raise ValueError(f"eta = {eta:g} is too large for eps = {eps:g}")
        if eta is None:
            eta = total / (1 + ERROR_SHARE)
    share = ERROR_SHARE * eta
    base = build_symbolic_model(
        rec.step if step is None else step, cert, inputs, domain,
        eps=eps, eta=eta + share, flow_error=share, max_states=max_states,
    )  # fmt: skip
    norm = np.inf if cert.distance == "inf" else 2
    # eps bounds the Euclidean or the largest difference, so every coordinate's
    error = float(
        np.linalg.norm(design.step_error(domain, inputs, base.eps, step is not None), norm)
    )
    if not error <= share:
        raise ValueError(
            "the recording is too small for this domain: the errors of the identified system may "
            f"add {error:.2g} to a step, more than {share:.2g} (= {ERROR_SHARE:g} eta); record "
            "transitions from states of the size of the domain"
        )
    kw = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    blocked = 0
    if input_set is not None:
        level = design.certificate.alpha_lo * base.eps
        lo, hi = np.asarray(input_set.lo, float), np.asarray(input_set.hi, float)
        for a in range(0, base.n_states, 100_000):
            part = slice(a, a + 100_000)
            b = design.correction_bound(base.points[part], level)[:, None, :]
            ok = np.all((inputs[None] - b >= lo) & (inputs[None] + b <= hi), axis=2)
            blocked += int(np.sum(~ok & (base.successor[part] >= 0)))
            base.successor[part][~ok] = -1
    return InterfaceModel(
        **kw,
        design=design,
        input_set=input_set,
        n_blocked=blocked,
        from_recording=step is None,
        step_error=error,
    )


@dataclass(eq=False)
class InterfaceSafetyController(SafetyController):
    """The safety controller of an :class:`InterfaceModel` for the real system: as
    :class:`~ddma.methods.incremental_stability.SafetyController`, with the input passed through the
    interface."""

    def _through(self, x, q) -> np.ndarray:
        m = self.model
        out = np.full((len(x), m.inputs.shape[1]), np.nan)
        ok = q >= 0
        if ok.any():
            k = m.design.feedback
            out[ok] = m.inputs[self._first[q[ok]]] + k(x[ok]) - k(m.points[q[ok]])
        return out

    def safe_input(self, x) -> np.ndarray:
        """The concrete input at each row of ``x`` (NaN where the state is not related to a winning
        lattice point)."""
        x = np.atleast_2d(np.asarray(x, float))
        return self._through(x, self._witness(x))

    def safe_inputs(self, x):
        """``(u, has)``: :meth:`safe_input` and whether each row has a winning lattice point."""
        x = np.atleast_2d(np.asarray(x, float))
        q = np.concatenate([self._witness(x[a : a + 64]) for a in range(0, len(x), 64)] or [[]])
        q = q.astype(np.int64)
        return self._through(x, q), q >= 0

    @property
    def guarantee(self) -> Guarantee:
        """Safety from every state in :meth:`contains`, depending on the model's guarantee."""
        from ..core.guarantee.guarantees import SpecificationSatisfied

        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(SOURCE, "Thm. 1, Sec. 4"),),
            depends_on=(self.model.guarantee,),
            results=(RESULT, "R-0042"),
            status="new_unproven",
            note="any related winning lattice point gives an input through the interface; the "
            "successor is related to the (winning) successor of that point",
        )


def interface_safety_controller(model: InterfaceModel, safe: Box) -> InterfaceSafetyController:
    """The largest safety controller of ``model`` for the lattice points whose
    :math:`\\varepsilon`-ball lies in the box ``safe``."""
    e = model.eps
    W = np.all((model.points - e >= safe.lo) & (model.points + e <= safe.hi), axis=1)
    ask_carry_over("safety", model)
    res = model.finite_transitions().safety(W)
    return InterfaceSafetyController(model, safe, res.winning, res.allowed, res.iterations)
